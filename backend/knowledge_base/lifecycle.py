"""lifecycle.py -- the Knowledge Base is ephemeral across restarts (Task 0.9).

`01_PROJECT_DESIGN.md` §8.2 / Appendix A: the KB "is kept on disk only
while the server runs ... wiped when the server stops and again when it
starts (the start-time wipe is a safety net after a crash). Nothing in the
KB survives a restart."

`wipe_store()` deletes everything under `store/` EXCEPT the committed
`store/README.md` (the FAISS index, its metadata sidecar, the per-document
manifest, and every original file), recreates the empty `index/` and
`originals/` subdirectories, and resets the in-memory singletons
(`retrieve.get_retriever()` / `kb_service.get_kb()`) so the next request
rebuilds them from the now-empty store.

`backend/main.py` calls `wipe_store()` from BOTH ends of the FastAPI
lifespan -- once on startup (the crash safety net) and once on shutdown --
so the two hooks the task asks for are both registered there. The shutdown
one first waits for the documents still being indexed (KI-034): they would
write the index back after the wipe.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Callable, List, Optional

from backend import config

log = logging.getLogger("offline_ai.kb.lifecycle")

# The one tracked file inside store/ -- explains the folder and is the only
# thing the wipe preserves. Everything else there is runtime-only.
_KEEP = {"README.md"}


# A file another program holds open (Windows) is tried again this often.
_DELETE_TRIES = 3
_DELETE_RETRY_S = 0.2


def _delete_once(path: Path) -> List[Path]:
    """One pass of `remove_tree`: what could not be deleted."""
    left: List[Path] = []

    def attempt(delete: Callable[[], None], target: Path) -> None:
        try:
            delete()
        except FileNotFoundError:
            pass  # gone already: a running ingest renames its temp files (KI-145)
        except OSError as exc:
            log.debug("could not delete %s: %s", target, exc)
            left.append(target)

    if path.is_symlink() or not path.is_dir():
        attempt(path.unlink, path)
        return left
    for folder, subfolders, files in os.walk(path, topdown=False):
        for name in files:
            attempt((Path(folder) / name).unlink, Path(folder) / name)
        for name in subfolders:
            child = Path(folder) / name
            attempt(child.unlink if child.is_symlink() else child.rmdir, child)
    attempt(path.rmdir, path)
    return left


def remove_tree(path: Path) -> List[Path]:
    """Delete a file or a folder with everything in it, and return what is still
    there (KI-035: `rmtree(ignore_errors=True)` left files behind without a word).
    What vanishes meanwhile counts as deleted; what can't be deleted is tried
    again for a moment, since a lock is often short."""
    left = _delete_once(Path(path))
    for _ in range(_DELETE_TRIES - 1):
        if not left:
            break
        time.sleep(_DELETE_RETRY_S)
        left = _delete_once(Path(path))
    return left


def wipe_store(store_dir: Optional[Path] = None, *, reason: str = "") -> List[Path]:
    """Delete all runtime KB data under `store_dir` (default
    `config.KB_STORE_DIR`), preserving only the committed README, then
    recreate the empty index/ and originals/ subdirectories and reset the
    KB singletons. Safe to call when the store does not exist yet. Returns
    what could not be deleted (the next start or stop tries again)."""
    root = Path(store_dir) if store_dir is not None else config.KB_STORE_DIR
    tag = f" ({reason})" if reason else ""
    root.mkdir(parents=True, exist_ok=True)

    removed = 0
    left: List[Path] = []
    for child in list(root.iterdir()):
        if child.name in _KEEP:
            continue
        stuck = remove_tree(child)
        left += stuck
        removed += not stuck
    if left:
        log.error("KB wipe%s: %d item(s) could not be deleted, because another program has "
                  "them open or they are write-protected; the next start or stop tries "
                  "again: %s", tag, len(left), ", ".join(str(p) for p in left[:5]))

    # Recreate the empty layout so the first add/query has somewhere to write.
    (root / config.KB_INDEX_DIR.name).mkdir(parents=True, exist_ok=True)
    (root / config.KB_ORIGINALS_DIR.name).mkdir(parents=True, exist_ok=True)

    _reset_singletons()
    log.info("KB store wiped%s: removed %d item(s) under %s", tag, removed, root)
    return left


def _reset_singletons() -> None:
    """Drop the cached Retriever / KnowledgeBase so they rebuild from the
    freshly-wiped store. Imported lazily to keep this module free of the
    faiss/fastapi import chain (and any import cycle) until a wipe runs."""
    try:
        from backend.knowledge_base import retrieve
        retrieve.reset()
        # Task 0.13: the optional SigLIP-2 visual store singleton is ephemeral
        # too -- drop it so it rebuilds from the freshly-wiped store.
        retrieve.reset_siglip_store()
    except Exception:  # pragma: no cover - defensive; a reset must never crash boot
        log.exception("KB wipe: retriever reset failed (continuing)")
    try:
        from backend.knowledge_base import kb_service
        kb_service.reset()
    except Exception:  # pragma: no cover - defensive
        log.exception("KB wipe: kb_service reset failed (continuing)")
    try:
        # Task 0.13: the optional ColQwen page-store + model singletons are
        # ephemeral -- reset them so a restart starts with no visual-PDF state.
        from backend.knowledge_base import colqwen_index
        colqwen_index.reset_colqwen_store()
    except Exception:  # pragma: no cover - defensive
        log.exception("KB wipe: colqwen reset failed (continuing)")
    try:
        # Task 0.10: the pollable ingestion progress + the whisper
        # transcriber are ephemeral too -- clear them so a restart starts
        # with no in-flight/complete ingest state.
        from backend.knowledge_base import ingest
        ingest.reset_progress()
        ingest.reset_transcriber()
    except Exception:  # pragma: no cover - defensive
        log.exception("KB wipe: ingest reset failed (continuing)")


# Counts the app's starts, so that a wipe still owed from the last stop can't
# reach into the next start's store (tests start the app many times over).
_starts = 0


def on_startup() -> None:
    """FastAPI startup hook: the crash safety-net wipe."""
    global _starts
    _starts += 1
    wipe_store(reason="server startup -- crash safety net")


def on_shutdown() -> None:
    """FastAPI shutdown hook: leave nothing behind. First stop the documents
    still being indexed or waiting and wait for them (KI-034), so the wipe is the
    last thing that touches the store. One that can't stop in time (a long
    whisper pass) is followed by a second wipe when it ends, before the process
    does."""
    from backend.knowledge_base import kb_service

    this_start = _starts

    def wipe_again() -> None:
        if _starts == this_start:
            wipe_store(reason="server shutdown, after the last document")

    late = kb_service.stop_ingests(when_late_ones_end=wipe_again)
    if late:
        log.warning("KB shutdown: %d document(s) still processing; the store is wiped "
                    "again when they end", late)
    wipe_store(reason="server shutdown")
