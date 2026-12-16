"""session.py -- ephemeral in-memory sessions, rolling summary, wipe-on-exit (Task 0.8).

Everything a live product session holds -- chat turns, transient results,
and a rolling summary -- lives ONLY in memory and is NEVER written to disk
or logs (01_PROJECT_DESIGN.md Appendix A "Privacy & Ephemeral Sessions" and
"Backend (in detail) -> Keeps everything ephemeral"). The single on-disk
foothold is a per-session temp-uploads folder (files a user drops into a
chat), which is **securely deleted** on wipe. Nothing session-related
survives a wipe or a server restart.

Four pieces:

1. **SessionStore** -- an in-memory store keyed by product id. Each product
   gets a `ProductSession` holding its `turns` (chat messages), a rolling
   `summary` string, a `results` dict of transient outputs, and a lazily
   created temp-uploads directory. All access is behind one re-entrant lock
   (FastAPI runs the sync route handlers in a thread pool).

2. **Temp uploads** -- `save_upload()` writes a dropped file into
   `SESSION_TMP_DIR/<product_id>/`; `wipe()` securely deletes that folder.
   The temp root is the only place session data ever touches disk.

3. **Rolling summary** -- once a product's history crosses the turn OR
   estimated-token threshold (`config.SESSION_MAX_TURNS` /
   `SESSION_MAX_TOKENS`), `maybe_roll_summary()` compresses the oldest
   turns into a summary string via the VLM (`backend/vlm.py`), keeping the
   most recent `config.SESSION_KEEP_RECENT_TURNS` turns verbatim. What the
   user said about themselves is not left to the VLM: those sentences are
   kept word for word beside the summary (`backend/chat_memory.py`, KI-182).
   The VLM
   is the established mock/real interface -- in the sandbox the mock
   produces a deterministic summary, so the trigger + plumbing are fully
   testable; only summary *quality* is deferred to Phase 8.

4. **Wipe** -- `wipe(product_id)` first cancels the product's running jobs
   (`backend/job_context.py`, KI-002: a cancelled job can no longer write to
   the session store, and whatever it leaves in the product's temp folder is
   deleted when it ends), then drops the in-memory session and securely
   deletes its temp folder, then runs the wipe hooks: product modules that
   keep session-derived state of their own (Virtual Staging's cache of VLM
   descriptions, KI-137) register one with `add_wipe_hook()`.
   `POST /api/session/wipe` (backend/main.py)
   calls this and then the idle policy's `product_left()`, which unloads
   service-style models immediately (Task 0.5). The browser triggers the
   wipe on page-leave via `navigator.sendBeacon` (frontend/js/session_wipe.js).

Honest limit on "securely deleted" (same spirit as Appendix B): the file
bytes are overwritten with random data before the file is unlinked, which
defeats casual recovery, but on wear-levelling SSDs / copy-on-write
filesystems an in-place overwrite does not guarantee the original blocks
are gone. The guarantee this module *does* make is that after a wipe the
in-memory state is cleared and the temp folder no longer exists.

Sandbox note (dev_phases/01_SANDBOX_WORKFLOW.md sec 2): the store, the
temp-file lifecycle, the token estimator, and the summary trigger are ALL
pure Python and run for real in mock mode; only the VLM call underneath
`maybe_roll_summary()` is the sandbox mock.
"""

from __future__ import annotations

import itertools
import logging
import math
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from backend import chat_memory, config, job_context, vlm

log = logging.getLogger("offline_ai.session")

# Product ids are known slugs (text_hub, image_studio, ...), but temp
# folders are named from them, so we sanitize defensively -- a session's
# on-disk footprint must never escape SESSION_TMP_DIR via a crafted id.
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_-]+")
# Upload file names keep their extension (dots) but nothing that could
# form a path segment -- combined with Path().name this blocks traversal.
_SAFE_FILE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_upload_name(filename: str) -> str:
    """A collision-free-later, traversal-proof upload file name: strip any
    directory parts, keep only `[A-Za-z0-9._-]`, and never let it start with
    a dot (no hidden / `..` files). Preserves the extension."""
    name = Path(filename or "").name  # drops POSIX directory parts
    name = _SAFE_FILE_RE.sub("_", name).lstrip(".")
    return name or "upload"


# -----------------------------------------------------------------------------
# Wipe hooks: per-product state kept outside the store (KI-137)
# -----------------------------------------------------------------------------
# Some product modules keep session-derived state of their own (Virtual
# Staging's cache of VLM descriptions of the user's photos). They register a
# hook here; `SessionStore.wipe(product_id)` calls every hook with that id
# after the store's own wipe, and `wipe_all()` calls them with None ("every
# product"). A hook decides for itself whether the id concerns it. A failing
# hook is logged and never stops the wipe or the other hooks.

WipeHook = Callable[[Optional[str]], None]
_wipe_hooks: Dict[str, WipeHook] = {}
_wipe_hooks_lock = threading.Lock()


def add_wipe_hook(name: str, hook: WipeHook) -> None:
    """Register `hook` under `name` (re-registering a name replaces it, so a
    module reloaded in dev mode doesn't add a second copy)."""
    with _wipe_hooks_lock:
        _wipe_hooks[name] = hook


def remove_wipe_hook(name: str) -> None:
    with _wipe_hooks_lock:
        _wipe_hooks.pop(name, None)


def run_wipe_hooks(product_id: Optional[str]) -> None:
    """Call every registered hook with `product_id` (None = every product)."""
    with _wipe_hooks_lock:
        hooks = list(_wipe_hooks.items())
    for name, hook in hooks:
        try:
            hook(product_id)
        except Exception:  # noqa: BLE001 -- one hook must not stop the wipe
            log.exception("session wipe hook '%s' failed (product %r)", name, product_id)


class SessionError(RuntimeError):
    """Base class for everything raised by this module."""


class UnsafeProductIdError(SessionError, ValueError):
    """A product id that would not survive path sanitization (empty, or
    nothing but unsafe characters) was used where a temp folder is needed."""


# -----------------------------------------------------------------------------
# Token estimation (pure Python -- feeds the SESSION_MAX_TOKENS trigger)
# -----------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """A dependency-free rough token count: ceil(chars / chars-per-token).

    Only needs to be monotonic in length to drive the rolling-summary
    token threshold -- it is deliberately not a real tokenizer (the app
    stays importable before any model/tokenizer package exists)."""
    if not text:
        return 0
    per = max(1, config.SESSION_CHARS_PER_TOKEN)
    return int(math.ceil(len(text) / per))


# -----------------------------------------------------------------------------
# Secure delete (the temp folder is the only on-disk session foothold)
# -----------------------------------------------------------------------------


_OVERWRITE_CHUNK = 4 * 1024 * 1024
# How many files wait for the disk at the same time. It writes what they all wait for
# in one go, where one file after the other took a second each on a busy disk (KI-235).
_FLUSHES_AT_ONCE = 16


def _overwrite(path: Path) -> None:
    """Overwrite a file's bytes with random data (best effort), and let the disk start
    on it. Symlinks are never followed."""
    if path.is_symlink():
        return
    try:
        left = path.stat().st_size
        with open(path, "r+b", buffering=0) as handle:
            while left > 0:
                left -= handle.write(os.urandom(min(left, _OVERWRITE_CHUNK)))
            if hasattr(os, "posix_fadvise"):  # Linux: don't wait with it until `_flush_and_unlink`
                os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError:
        log.debug("secure overwrite skipped for a temp file (unlinking anyway)")


def _flush_and_unlink(path: Path) -> None:
    """Wait until the disk has the overwritten bytes, then delete the file: deleted any
    earlier, the old bytes would stay where they are."""
    try:
        if not path.is_symlink():
            with open(path, "r+b", buffering=0) as handle:
                os.fsync(handle.fileno())
    except OSError:
        log.debug("secure overwrite not confirmed for a temp file (unlinking anyway)")
    finally:
        try:
            path.unlink()
        except OSError:
            pass


def secure_delete_files(paths: Sequence[Path]) -> None:
    """Overwrite ALL of `paths`, then wait for the disk and delete them. Nothing is
    deleted before it has been overwritten on the disk, and all of it is overwritten
    before the first wait. Errors are swallowed -- teardown must not raise; the wipe's
    real guarantee is that the files are gone, not that the blocks are unrecoverable on
    every storage medium (see the module docstring's honest limit)."""
    for path in paths:
        _overwrite(path)
    if len(paths) > 1:
        try:
            with ThreadPoolExecutor(min(_FLUSHES_AT_ONCE, len(paths)), thread_name_prefix="wipe") as pool:
                list(pool.map(_flush_and_unlink, paths))
        except RuntimeError:  # the interpreter is shutting down: no new threads
            log.debug("no threads left for the wipe; going on one by one")
    for path in paths:
        if path.is_symlink() or path.exists():
            _flush_and_unlink(path)


def secure_delete_file(path: Path) -> None:
    """`secure_delete_files` for one file. Also used for the app's files in ComfyUI's
    folders (KI-003)."""
    secure_delete_files([path])


def secure_delete_tree(root: Path) -> None:
    """Securely delete every file under `root` and remove the (now empty)
    directory tree. A no-op if `root` does not exist. Symlinks are unlinked,
    never followed (temp uploads are plain files we wrote, but be safe)."""
    if not root.exists() and not root.is_symlink():
        return
    if root.is_symlink() or root.is_file():
        secure_delete_file(root)
        return
    secure_delete_files([Path(dirpath) / name for dirpath, _, filenames in os.walk(root) for name in filenames])
    for dirpath, dirnames, _ in os.walk(root, topdown=False):
        base = Path(dirpath)
        for name in dirnames:
            child = base / name
            try:
                if child.is_symlink():
                    child.unlink()
                else:
                    child.rmdir()
            except OSError:
                pass
    try:
        root.rmdir()
    except OSError:
        pass


# -----------------------------------------------------------------------------
# In-memory session model
# -----------------------------------------------------------------------------


@dataclass
class ChatTurn:
    """One chat message (a "turn") kept verbatim in memory. `content` is
    plain text -- images a user drops into a chat go to the temp-uploads
    folder and are referenced by feature handlers, not stored inline."""

    role: str  # "user" | "assistant" | "system"
    content: str
    # The chat it was added to (`ProductSession.chat_epoch`), so a reply can
    # be kept out of a chat that replaced this one (`add_reply`, KI-015).
    chat_epoch: int = field(default=0, repr=False, compare=False)


_chat_numbers = itertools.count(1)


@dataclass
class ProductSession:
    """All live state for one product's session. In memory only."""

    product_id: str
    turns: List[ChatTurn] = field(default_factory=list)
    summary: str = ""  # rolling summary of turns already compressed out
    # What the user said in those turns, word for word (KI-182).
    user_facts: List[chat_memory.UserFact] = field(default_factory=list)
    results: Dict[str, Any] = field(default_factory=dict)
    temp_dir: Optional[Path] = None  # created lazily on first upload
    # Identifies this chat: no other chat gets the same number, whether it
    # follows a `clear_chat()` or a wipe. A summary or a reply that belongs to
    # an earlier chat is discarded instead of landing in this one.
    chat_epoch: int = field(default_factory=lambda: next(_chat_numbers))

    def is_empty(self) -> bool:
        return not (self.turns or self.summary or self.user_facts or self.results or self.temp_dir)


@dataclass(frozen=True)
class _SummaryPlan:
    """What `plan_summary()` hands to `maybe_roll_summary()`: the session to
    mutate, a snapshot of the oldest turns to compress, the prior summary,
    and how many oldest turns will be removed once the new summary lands."""

    session: ProductSession
    old_turns: List[ChatTurn]
    prior_summary: str
    n_old: int
    chat_epoch: int = 0  # the session's chat_epoch when the plan was taken
    user_facts: Sequence[chat_memory.UserFact] = ()  # kept from the turns before these


# -----------------------------------------------------------------------------
# The store
# -----------------------------------------------------------------------------


class SessionStore:
    """Ephemeral, in-memory, per-product session store.

    Thresholds and the temp root are injectable (tests exercise the
    rolling-summary trigger with tiny thresholds and a throwaway temp dir;
    the defaults are the `config.SESSION_*` constants). Nothing here is ever
    persisted; the only disk writes are temp-upload files under `tmp_root`.
    """

    def __init__(
        self,
        *,
        tmp_root: Optional[Path] = None,
        max_turns: Optional[int] = None,
        max_tokens: Optional[int] = None,
        keep_recent_turns: Optional[int] = None,
        summary_max_tokens: Optional[int] = None,
    ) -> None:
        self.tmp_root = Path(tmp_root) if tmp_root is not None else config.SESSION_TMP_DIR
        self.max_turns = (
            config.SESSION_MAX_TURNS if max_turns is None else int(max_turns)
        )
        self.max_tokens = (
            config.SESSION_MAX_TOKENS if max_tokens is None else int(max_tokens)
        )
        keep = (
            config.SESSION_KEEP_RECENT_TURNS
            if keep_recent_turns is None
            else int(keep_recent_turns)
        )
        # Keep at least one recent turn, and always fewer than the turn cap
        # so each summarization pass removes something (progress guarantee).
        self.keep_recent_turns = max(1, min(keep, max(1, self.max_turns - 1)))
        self.summary_max_tokens = (
            config.SESSION_SUMMARY_MAX_TOKENS
            if summary_max_tokens is None
            else int(summary_max_tokens)
        )
        self._lock = threading.RLock()
        self._sessions: Dict[str, ProductSession] = {}

    # -- identity / lookup ----------------------------------------------------

    @staticmethod
    def _safe_folder_name(product_id: str) -> str:
        name = _SAFE_ID_RE.sub("_", product_id or "").strip("_")
        if not name:
            raise UnsafeProductIdError(
                f"product id {product_id!r} has no filesystem-safe characters "
                f"-- cannot create a temp-uploads folder for it"
            )
        return name

    def get_or_create(self, product_id: str) -> ProductSession:
        """The `ProductSession` for `product_id`, created empty on first use.
        Every write goes through here, so a job a wipe cancelled stops here
        (`JobCancelledError`) instead of writing into the next session
        (KI-002)."""
        job_context.check_cancelled()
        with self._lock:
            session = self._sessions.get(product_id)
            if session is None:
                session = ProductSession(product_id=product_id)
                self._sessions[product_id] = session
                log.info("session: opened ephemeral session for '%s'", product_id)
            return session

    def has_session(self, product_id: str) -> bool:
        with self._lock:
            return product_id in self._sessions

    def product_ids(self) -> List[str]:
        with self._lock:
            return list(self._sessions.keys())

    # -- chat turns -----------------------------------------------------------

    def add_turn(self, product_id: str, role: str, content: str) -> ChatTurn:
        """Append a chat message. Returns the stored `ChatTurn`. Content is
        never logged (privacy) -- only the turn count is."""
        turn = ChatTurn(role=role, content=content)
        with self._lock:
            session = self.get_or_create(product_id)
            turn.chat_epoch = session.chat_epoch
            session.turns.append(turn)
            count = len(session.turns)
        log.info("session '%s': +1 %s turn (now %d verbatim)", product_id, role, count)
        return turn

    def add_reply(self, product_id: str, message: ChatTurn, content: str) -> Optional[ChatTurn]:
        """Append the assistant's reply to `message` (the object `add_turn`
        returned), only if its chat is still the current one. If the session
        was wiped or the chat cleared while the reply was being written, the
        reply is dropped and None returned (KI-015): it must not show up in the
        chat that replaced it, nor open a session of its own."""
        with self._lock:
            session = self._sessions.get(product_id)
            if session is not None and session.chat_epoch == message.chat_epoch:
                return self.add_turn(product_id, "assistant", content)
        log.info("session '%s': a reply was dropped, its chat is gone", product_id)
        return None

    def drop_turn(self, product_id: str, turn: ChatTurn) -> bool:
        """Remove `turn` (the object `add_turn` returned) from the verbatim
        history if it is still there: a chat message that got no reply
        (KI-011). Never creates a session. True iff it was removed."""
        with self._lock:
            session = self._sessions.get(product_id)
            if session is None:
                return False
            for index in range(len(session.turns) - 1, -1, -1):
                if session.turns[index] is turn:
                    del session.turns[index]
                    break
            else:
                return False
            count = len(session.turns)
        log.info("session '%s': -1 %s turn, it got no reply (now %d verbatim)",
                 product_id, turn.role, count)
        return True

    def get_turns(self, product_id: str) -> List[ChatTurn]:
        """A copy of the verbatim turns (empty if no session)."""
        with self._lock:
            session = self._sessions.get(product_id)
            return list(session.turns) if session else []

    def get_summary(self, product_id: str) -> str:
        with self._lock:
            session = self._sessions.get(product_id)
            return session.summary if session else ""

    # -- transient results ----------------------------------------------------

    def record_result(self, product_id: str, key: str, value: Any) -> None:
        """Stash a transient result (in memory only -- wiped on exit)."""
        with self._lock:
            self.get_or_create(product_id).results[key] = value

    def get_result(self, product_id: str, key: str, default: Any = None) -> Any:
        with self._lock:
            session = self._sessions.get(product_id)
            return session.results.get(key, default) if session else default

    def list_results(self, product_id: str) -> List[Any]:
        """The product's transient results, oldest first (empty if no session)."""
        with self._lock:
            session = self._sessions.get(product_id)
            return list(session.results.values()) if session else []

    # -- temp uploads ---------------------------------------------------------

    def temp_dir(self, product_id: str) -> Path:
        """The per-session temp-uploads folder, created on first request
        (mkdir -p). The one place a session touches disk."""
        with self._lock:
            session = self.get_or_create(product_id)
            if session.temp_dir is None:
                folder = self.tmp_root / self._safe_folder_name(product_id)
                folder.mkdir(parents=True, exist_ok=True)
                session.temp_dir = folder
                log.info("session '%s': temp-uploads folder ready", product_id)
            return session.temp_dir

    def save_upload(self, product_id: str, filename: str, data: bytes) -> Path:
        """Write a file dropped into a chat into the session's temp folder,
        under a sanitized, collision-free name. Returns the path. The file
        name and bytes are never logged."""
        safe_name = _safe_upload_name(filename)
        folder = self.temp_dir(product_id)
        target = folder / safe_name
        # Avoid clobbering an earlier upload of the same name.
        if target.exists():
            stem, suffix = target.stem, target.suffix
            i = 1
            while target.exists():
                target = folder / f"{stem}_{i}{suffix}"
                i += 1
        target.write_bytes(data)
        log.info(
            "session '%s': stored 1 temp upload (%d bytes)", product_id, len(data)
        )
        return target

    # -- rolling summary ------------------------------------------------------

    def needs_summary(self, product_id: str) -> bool:
        """True iff `product_id`'s history has crossed the turn OR token
        threshold and there are older turns that could be compressed."""
        with self._lock:
            session = self._sessions.get(product_id)
            return session is not None and self._needs_summary_locked(session)

    def _needs_summary_locked(self, session: ProductSession) -> bool:
        if len(session.turns) <= self.keep_recent_turns:
            return False  # nothing old enough to compress yet
        if len(session.turns) > self.max_turns:
            return True
        total = (
            estimate_tokens(session.summary)
            + estimate_tokens(chat_memory.render(session.user_facts))
            + sum(estimate_tokens(t.content) for t in session.turns)
        )
        return total > self.max_tokens

    def plan_summary(self, product_id: str) -> Optional[_SummaryPlan]:
        """If a summarization pass is due, snapshot the oldest turns to
        compress (everything except the most recent `keep_recent_turns`) and
        the prior summary. Returns None when nothing is due. Taking the
        snapshot under the lock lets the (async) VLM call run lock-free."""
        with self._lock:
            session = self._sessions.get(product_id)
            if session is None or not self._needs_summary_locked(session):
                return None
            n_old = len(session.turns) - self.keep_recent_turns
            if n_old <= 0:
                return None
            return _SummaryPlan(
                session=session,
                old_turns=list(session.turns[:n_old]),
                prior_summary=session.summary,
                n_old=n_old,
                chat_epoch=session.chat_epoch,
                user_facts=tuple(session.user_facts),
            )

    def apply_summary(
        self, product_id: str, plan: _SummaryPlan, new_summary: str,
        user_facts: Optional[Sequence[chat_memory.UserFact]] = None,
    ) -> bool:
        """Replace the oldest `plan.n_old` turns with `new_summary` and
        `user_facts`, what the user said in them (None = leave the list as it is).

        Guarded against a wipe (or a new session) that happened while the
        VLM was summarizing: if the live session is no longer the one the
        plan captured, or its chat was cleared since (`clear_chat`), the
        summary is discarded (the wipe wins -- ephemeral state must not
        resurrect). New turns appended during the await sit at the END, so
        removing the first `n_old` turns is always correct."""
        with self._lock:
            current = self._sessions.get(product_id)
            if (
                current is None
                or current is not plan.session
                or current.chat_epoch != plan.chat_epoch
            ):
                log.info(
                    "session '%s': summary discarded -- session was wiped/"
                    "replaced/cleared during summarization", product_id
                )
                return False
            if plan.n_old <= 0 or len(current.turns) < plan.n_old:
                return False
            del current.turns[: plan.n_old]
            current.summary = new_summary
            if user_facts is not None:
                current.user_facts = list(user_facts)
            kept = len(current.turns)
        log.info(
            "session '%s': rolled %d oldest turn(s) into the summary "
            "(%d kept verbatim)", product_id, plan.n_old, kept,
        )
        return True

    # -- message assembly (shows the summary is actually used) ----------------

    def build_chat_messages(
        self, product_id: str, *, system: Optional[str] = None
    ) -> List[dict]:
        """Assemble the OpenAI-format message list a chat feature handler
        sends to the VLM: an optional system/persona prompt, then (as system
        context) what the user said earlier and the rolling summary, when
        present, then the verbatim turns.
        This is what makes the summary useful -- the bot can synthesize
        earlier answers from it without re-sending the whole history."""
        messages: List[dict] = []
        if system:
            messages.append(vlm.make_text_message("system", system))
        with self._lock:
            session = self._sessions.get(product_id)
            summary = session.summary if session else ""
            user_facts = list(session.user_facts) if session else []
            turns = list(session.turns) if session else []
        earlier = [chat_memory.render(user_facts)] if user_facts else []
        if summary:
            earlier.append(f"Summary of earlier conversation:\n{summary}")
        if earlier:
            messages.append(vlm.make_text_message("system", "\n\n".join(earlier)))
        for turn in turns:
            messages.append(vlm.make_text_message(turn.role, turn.content))
        return messages

    # -- clear the chat only ----------------------------------------------------

    def clear_chat(self, product_id: str) -> int:
        """Drop the verbatim turns and the rolling summary, and nothing else:
        transient results (e.g. background jobs) and the temp folder stay,
        until the full `wipe()` on page exit. Returns how many turns were
        dropped. Used when a chat restarts inside a live product (Text Hub's
        persona switch, KI-010)."""
        with self._lock:
            session = self._sessions.get(product_id)
            if session is None:
                return 0
            dropped = len(session.turns)
            session.turns.clear()
            session.summary = ""
            session.user_facts.clear()
            session.chat_epoch = next(_chat_numbers)
        log.info("session '%s': chat cleared (dropped %d turn(s))", product_id, dropped)
        return dropped

    # -- wipe -----------------------------------------------------------------

    def wipe(self, product_id: str) -> Dict[str, int]:
        """Full per-product wipe: cancel the product's running jobs (KI-002),
        drop the in-memory session and securely delete its temp-uploads
        folder. Returns a small stats dict (counts only -- never content) for
        the caller to log. Idempotent."""
        cancelled = job_context.cancel_product(product_id)
        if cancelled:
            log.info("session '%s': wipe cancelled %d running job(s)", product_id, len(cancelled))
        with self._lock:
            session = self._sessions.pop(product_id, None)
            temp_dir = session.temp_dir if session else None
            stats = {
                "turns": len(session.turns) if session else 0,
                "results": len(session.results) if session else 0,
                "had_temp_dir": 1 if temp_dir else 0,
            }
            if session is not None:
                # Best-effort scrub of the in-memory strings before dropping
                # the references (defence in depth; GC frees them anyway).
                session.turns.clear()
                session.summary = ""
                session.user_facts.clear()
                session.results.clear()
        # Secure-delete outside the lock: file I/O must not stall other
        # products' session access.
        if temp_dir is not None:
            secure_delete_tree(temp_dir)
        run_wipe_hooks(product_id)
        log.info(
            "session '%s': WIPED (dropped %d turn(s), %d result(s); temp "
            "folder %s)", product_id, stats["turns"], stats["results"],
            "securely deleted" if stats["had_temp_dir"] else "none",
        )
        return stats

    def wipe_all(self) -> int:
        """Wipe every session (memory + temp folders) and remove the temp
        root itself. Belt-and-suspenders for a page-leave beacon that
        carried no product id, and for server shutdown. Returns the number
        of sessions wiped."""
        cancelled = job_context.cancel_product(None)  # KI-002: every product's jobs
        if cancelled:
            log.info("session: full wipe cancelled %d running job(s)", len(cancelled))
        with self._lock:
            product_ids = list(self._sessions.keys())
        for product_id in product_ids:
            self.wipe(product_id)
        # Remove the root too, so after a full wipe NOTHING session-related
        # remains on disk (the "temp folder empty after wipe" guarantee).
        secure_delete_tree(self.tmp_root)
        run_wipe_hooks(None)
        if product_ids:
            log.info("session: wiped ALL %d session(s)", len(product_ids))
        return len(product_ids)

    def clean_after_cancelled_job(self, product_id: str) -> None:
        """A job a wipe cancelled has ended: delete whatever it left in the
        product's temp folder (results it wrote before it reached a
        checkpoint), unless a new session of the product has started since
        -- then the files stay until that session's own wipe (KI-002)."""
        try:
            folder = self.tmp_root / self._safe_folder_name(product_id)
        except UnsafeProductIdError:
            return
        with self._lock:
            if product_id in self._sessions or not folder.exists():
                return
            # Move it aside under the lock (a new session's temp_dir() can't
            # race it), then delete it outside.
            doomed = folder.with_name(f".{folder.name}.cancelled-{os.getpid()}-{id(folder)}")
            try:
                folder.rename(doomed)
            except OSError:
                return
        secure_delete_tree(doomed)
        log.info("session '%s': removed what a cancelled job left behind", product_id)


# -----------------------------------------------------------------------------
# Rolling-summary driver (async -- calls the VLM through backend/vlm.py)
# -----------------------------------------------------------------------------

_SUMMARY_SYSTEM_PROMPT = (
    "You keep the notes of a conversation, so that the assistant can go on "
    "without the full transcript. Compress the new excerpt into a compact "
    "summary. What the user says about themselves matters most: names, "
    "numbers, dates, amounts, and what they chose (say what it was, not "
    "\"the second one\"). Then what the assistant answered or advised, as short "
    "as you can, and any open questions. If there is a summary so far, start "
    "from it and keep every fact in it that still holds. Never write that "
    "something is unknown, and never write a placeholder. Write a few tight "
    "sentences, no preamble."
)

# The assistant's answers are long and the user's messages short. At full length
# the answers are nearly all the model sees, and all it keeps (KI-182).
_SUMMARY_ANSWER_CHARS = 1200
# A pasted document must not fill the model's context window either.
_SUMMARY_MESSAGE_CHARS = 4000


def _render_turns(turns: Sequence[ChatTurn]) -> str:
    return "\n".join(
        f"{turn.role}: " + chat_memory.clip(
            turn.content, _SUMMARY_ANSWER_CHARS if turn.role == "assistant" else _SUMMARY_MESSAGE_CHARS)
        for turn in turns
    )


def _build_summary_prompt(
    prior_summary: str, old_turns: Sequence[ChatTurn],
    facts_without_room: Sequence[chat_memory.UserFact] = (),
) -> str:
    parts: List[str] = []
    if prior_summary:
        parts.append(f"Summary so far:\n{prior_summary}")
    if facts_without_room:
        parts.append("The user also said earlier (keep what matters of it):\n"
                     + "\n".join(chat_memory.lines(facts_without_room)))
    parts.append(f"New conversation excerpt to fold in:\n{_render_turns(old_turns)}")
    return "\n\n".join(parts)


async def maybe_roll_summary(
    product_id: str,
    *,
    store: Optional[SessionStore] = None,
    client: Optional[vlm.ChatClient] = None,
) -> bool:
    """If `product_id`'s history is over threshold, compress its oldest
    turns into the rolling summary via the VLM. Returns True iff a
    summarization pass actually ran and was applied. What the user said in
    those turns is kept word for word beside the summary (KI-182).

    Call this after appending a chat turn (a chat feature handler does
    `store.add_turn(...)` then `await maybe_roll_summary(...)`). The VLM
    goes through `backend/vlm.py`'s mock/real interface, so this is fully
    exercised in the sandbox with a deterministic mock summary."""
    store = store or get_store()
    plan = store.plan_summary(product_id)
    if plan is None:
        return False
    client = client or vlm.get_client()
    user_facts, without_room = chat_memory.remember(plan.user_facts, plan.old_turns)

    messages = [
        vlm.make_text_message("system", _SUMMARY_SYSTEM_PROMPT),
        vlm.make_text_message(
            "user", _build_summary_prompt(plan.prior_summary, plan.old_turns, without_room)
        ),
    ]
    log.info(
        "session '%s': history over threshold -- summarizing %d oldest "
        "turn(s) via the VLM", product_id, plan.n_old,
    )
    new_summary = (await client.chat(
        messages, max_tokens=store.summary_max_tokens, temperature=0.3
    ) or "").strip()
    if not new_summary:
        # Nothing to put in their place: the turns and the old summary stay, and
        # the next message tries again.
        log.warning("session '%s': the summary came back empty, nothing was changed", product_id)
        return False
    return store.apply_summary(product_id, plan, new_summary, user_facts)


# -----------------------------------------------------------------------------
# Module-level singleton -- what main.py and feature handlers talk to
# -----------------------------------------------------------------------------

_store: Optional[SessionStore] = None
_store_guard = threading.Lock()


def _clean_after_cancelled_job(product_id: str) -> None:
    store = _store
    if store is not None:
        store.clean_after_cancelled_job(product_id)


job_context.add_after_cancelled(_clean_after_cancelled_job)


def get_store() -> SessionStore:
    """The app-wide SessionStore (created lazily, thread-safe)."""
    global _store
    with _store_guard:
        if _store is None:
            _store = SessionStore()
        return _store


def wipe_on_app_start_or_stop(reason: str) -> int:
    """KI-149: the server's own wipe, at start and at stop (`backend/main.py`'s
    lifespan). Each page wipes its product when it is left, but a Ctrl+C or a
    crash with a page open skips that, and the product's uploads and results
    would stay in the temp root until the product was next opened and left.
    This runs `wipe_all()` on the app-wide store (the one the routes use, so a
    test that points its `tmp_root` elsewhere is wiped there): every running
    job is cancelled, every session dropped, and the whole temp root securely
    deleted, `comfy_results/` included. At start it is the crash safety net,
    like the Knowledge Base's. Returns how many files it deleted; logged, and
    never raises, so a failed wipe can't stop the app starting or stopping."""
    try:
        store = get_store()
        leftovers = sum(len(files) for _dir, _dirs, files in os.walk(store.tmp_root))
        sessions = store.wipe_all()
    except Exception:  # noqa: BLE001 -- start and stop must go on
        log.exception("session: the %s wipe failed", reason)
        return 0
    log.info("session: %s wipe -- %d session(s) dropped, %d file(s) in the temp "
             "folder securely deleted", reason, sessions, leftovers)
    return leftovers
