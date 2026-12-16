"""kb_service.py -- the shared Knowledge Base API + facade (Task 0.9).

`01_PROJECT_DESIGN.md` §8 "Knowledge Base". This module ties the pieces
together and exposes the FastAPI router the frontend (Task 0.11) drives:

    POST   /api/kb/add          multipart upload -> ingest -> index
    GET    /api/kb/list         the managed item list
    POST   /api/kb/query        retrieve the top-k chunks for a text query
    DELETE /api/kb/{doc_id}     remove from the index AND delete the original
    POST   /api/kb/clear        empty the whole store
    GET    /api/kb/file/{doc_id}  serve the original (backend/file_server.py)

**Pluggable ingestion.** Turning an uploaded file into indexable chunks is
done by an `Ingestor` (protocol below). Task 0.9 ships ONE -- the
`PlainTextIngestor` for `.txt` -- and registers it in `INGESTORS`. Task
0.10 (full multi-modal ingestion: PDF/DOCX parsing, VLM image captioning,
faster-whisper video/audio transcription) adds its ingestors behind the
same interface with `register_ingestor()`; nothing else here changes. An
upload whose extension no ingestor claims is refused with a clear 415.

**Ephemeral, and conversation text never enters.** The store lives only
while the server runs and is wiped on start and stop (`lifecycle.py`). The
ONLY way anything reaches the index is an explicit file upload through
`POST /api/kb/add`; there is deliberately no code path from a chat/session
to the KB, so conversation text is never written to it (Appendix A).
"""

from __future__ import annotations

import asyncio
import errno
import io
import json
import logging
import os
import re
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO, Callable, List, Optional, Protocol, Sequence, Tuple

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

from backend import config, idle_policy, job_context, job_names, uploads
from backend.knowledge_base import colqwen_index, file_server, retrieve
from backend.knowledge_base.lifecycle import remove_tree
from backend.knowledge_base.retrieve import Chunk

log = logging.getLogger("offline_ai.kb.service")

# Idle-policy feature name for ingestion (KI-142): service-style, under
# config.KB_INGEST_PRODUCT_ID, held (busy) while a document processes.
KB_INGEST_FEATURE = "kb_ingest"


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class KBServiceError(RuntimeError):
    """Base class for KB-service errors."""


class UnsupportedMediaTypeError(KBServiceError):
    """No registered ingestor handles this upload's file type."""


class DocumentNotFoundError(KBServiceError):
    """No document with the given id exists in the KB."""


class FilesInUseError(KBServiceError):
    """A document's files could not be deleted (on Windows, a program that has one
    open locks it). The document stays listed, so it can be tried again. The text
    is for the user."""


# ---------------------------------------------------------------------------
# The pluggable ingest interface (Task 0.10 extends it)
# ---------------------------------------------------------------------------


@dataclass
class IngestResult:
    """What an ingestor returns: the indexable chunks plus the document-
    level media type recorded in the manifest, and a note for the user
    ("no speech was found")."""

    chunks: List[Chunk]
    media_type: str = "text"
    note: str = ""


class Ingestor(Protocol):
    """Turns one uploaded file into indexable `Chunk`s. Implementations are
    registered in `INGESTORS`; `find_ingestor()` picks the first that
    `supports()` a given upload."""

    name: str

    def supports(self, *, filename: str, content_type: Optional[str]) -> bool: ...

    def ingest(self, *, doc_id: str, path: Path, filename: str) -> IngestResult: ...


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def chunk_text(
    text: str,
    *,
    max_chars: Optional[int] = None,
    overlap: Optional[int] = None,
) -> List[str]:
    """Split `text` into overlapping, roughly paragraph-aligned chunks of at
    most `max_chars` characters (defaults from config).

    Paragraphs (blank-line separated) are packed greedily up to the budget;
    a single paragraph longer than the budget is hard-split with a small
    overlap so a fact straddling a boundary is still retrievable. Char-based
    so it needs no tokenizer -- Task 0.10 refines this to ~500 tokens with
    page/timecode metadata behind the same interface.
    """
    max_chars = config.KB_CHUNK_CHARS if max_chars is None else int(max_chars)
    overlap = config.KB_CHUNK_OVERLAP_CHARS if overlap is None else int(overlap)
    max_chars = max(1, max_chars)
    overlap = max(0, min(overlap, max_chars - 1))

    text = text.strip()
    if not text:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: List[str] = []
    buffer = ""
    for para in paragraphs:
        if len(para) > max_chars:
            if buffer:
                chunks.append(buffer)
                buffer = ""
            chunks.extend(_hard_split(para, max_chars, overlap))
            continue
        if buffer and len(buffer) + 2 + len(para) > max_chars:
            chunks.append(buffer)
            buffer = para
        else:
            buffer = f"{buffer}\n\n{para}" if buffer else para
    if buffer:
        chunks.append(buffer)
    return chunks


def _hard_split(text: str, max_chars: int, overlap: int) -> List[str]:
    step = max(1, max_chars - overlap)
    pieces: List[str] = []
    start = 0
    length = len(text)
    while start < length:
        pieces.append(text[start:start + max_chars])
        if start + max_chars >= length:
            break
        start += step
    return pieces


def chunk_document_text(
    text: str,
    *,
    max_tokens: Optional[int] = None,
    overlap_tokens: Optional[int] = None,
) -> List[str]:
    """Chunk document text at ~`max_tokens` tokens with overlap (Task 0.10
    "~500 tokens with overlap"). Token budgets are converted to a character
    budget via `config.KB_CHARS_PER_TOKEN` so no tokenizer is needed, then
    delegated to the paragraph-aware `chunk_text`. Shared by every document
    ingestor (TXT/PDF/DOCX) so chunk sizing lives in exactly one place."""
    max_tokens = config.KB_CHUNK_TOKENS if max_tokens is None else int(max_tokens)
    overlap_tokens = (
        config.KB_CHUNK_OVERLAP_TOKENS if overlap_tokens is None else int(overlap_tokens)
    )
    chars_per_token = max(1, config.KB_CHARS_PER_TOKEN)
    return chunk_text(
        text,
        max_chars=max_tokens * chars_per_token,
        overlap=overlap_tokens * chars_per_token,
    )


class PlainTextIngestor:
    """TXT documents: read a `.txt` file and chunk it at ~500 tokens (Task
    0.9's original ingestor, upgraded to the shared token-budget chunker in
    Task 0.10)."""

    name = "plain-text"
    extensions: Tuple[str, ...] = (".txt",)
    media_type = "text"

    def supports(self, *, filename: str, content_type: Optional[str]) -> bool:
        return Path(filename).suffix.lower() in self.extensions

    def ingest(self, *, doc_id: str, path: Path, filename: str) -> IngestResult:
        text = path.read_text(encoding="utf-8", errors="replace")
        pieces = chunk_document_text(text)
        chunks = [Chunk(text=p, media_type=self.media_type) for p in pieces]
        return IngestResult(chunks=chunks, media_type=self.media_type)


def ensure_media_ingestors() -> None:
    """Register Task 0.10's multi-modal ingestors (PDF/DOCX/image/video/
    audio) with `INGESTORS`, once. Imported lazily to keep `ingest` (which
    imports this module) out of `kb_service`'s import chain and idempotent
    so it is safe to call on every upload."""
    from backend.knowledge_base import ingest

    ingest.register_all()


# The registry. Task 0.10 appends its ingestors via register_ingestor().
INGESTORS: List[Ingestor] = [PlainTextIngestor()]


def register_ingestor(ingestor: Ingestor) -> None:
    """Add an ingestor (Task 0.10). First-registered wins on ties, so more
    specific handlers should be registered before broad fallbacks."""
    INGESTORS.append(ingestor)


def find_ingestor(*, filename: str, content_type: Optional[str]) -> Optional[Ingestor]:
    for ingestor in INGESTORS:
        if ingestor.supports(filename=filename, content_type=content_type):
            return ingestor
    return None


def supported_extensions() -> List[str]:
    exts: List[str] = []
    for ingestor in INGESTORS:
        exts.extend(getattr(ingestor, "extensions", ()))
    return sorted(set(exts))


# ---------------------------------------------------------------------------
# The document manifest
# ---------------------------------------------------------------------------


@dataclass
class DocRecord:
    """One managed item: the original file registry entry.

    `status` / `num_chunks` are mutated once background ingestion (Task
    0.10) finishes -- `num_chunks` is 0 while an upload is still `queued`
    / `processing` and becomes the real count on `complete`. `status`
    defaults to `complete` so a manifest written by the synchronous
    `add()` path (tests / internal callers) and any pre-0.10 manifest read
    back are treated as done.
    """

    doc_id: str
    filename: str            # sanitized name as stored on disk
    original_filename: str   # exactly as uploaded (for the download name)
    media_type: str          # document-level media type (text/image/...)
    content_type: str        # MIME type used to serve it
    disposition: str         # "inline" (open in tab) | "attachment" (download)
    size_bytes: int
    num_chunks: int
    added_at: str
    stored_path: str         # store-relative: "originals/<doc_id>/<file>"
    status: str = "complete"  # queued | processing | complete | error | stopped
    note: str = ""           # shown beside the finished document

    def to_public(self) -> dict:
        data = asdict(self)
        # A ready-to-use link + a boolean the frontend uses to label the
        # button "Open" (inline) vs "Download" (attachment).
        data["url"] = f"/api/kb/file/{self.doc_id}"
        data["openable_in_tab"] = self.disposition == "inline"
        return data


_UNSAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_stored_name(original: str) -> str:
    """A filesystem-safe basename: drop any directory components (both `/`
    and `\\`, since production is Windows), collapse unsafe characters, and
    never yield an empty or dot-only name. The stem and the extension are
    sanitized separately, so a stem with no usable characters (`отчёт.pdf`)
    becomes `file.pdf` instead of losing its extension (KI-031)."""
    path = Path(original.replace("\\", "/"))
    stem = _UNSAFE_NAME_RE.sub("_", path.stem).strip("._") or "file"
    ext = _UNSAFE_NAME_RE.sub("_", path.suffix).strip("._")
    return f"{stem}.{ext}" if ext else stem


class KnowledgeBase:
    """Facade over the originals-on-disk, the document manifest, and the
    FAISS `Retriever`. Thread-safe; the manifest is persisted to
    `store/index/kb_docs.json` on every mutation.

    `store_dir` / `retriever` are injectable so tests run against an
    isolated temp store; the app singleton (`get_kb()`) uses the config
    defaults and the shared retriever.
    """

    def __init__(
        self,
        *,
        store_dir: Optional[Path] = None,
        retriever: Optional[retrieve.Retriever] = None,
        siglip_store: Optional[retrieve.SiglipVisualStore] = None,
        colqwen_store: Optional[colqwen_index.ColqwenPageStore] = None,
    ) -> None:
        self.store_dir = Path(store_dir) if store_dir is not None else config.KB_STORE_DIR
        self.originals_dir = self.store_dir / config.KB_ORIGINALS_DIR.name
        self.index_dir = self.store_dir / config.KB_INDEX_DIR.name
        self.docs_path = self.index_dir / config.KB_DOCS_PATH.name
        self._explicit_retriever = retriever
        self._explicit_siglip = siglip_store
        self._explicit_colqwen = colqwen_store
        self._siglip_local: Optional[retrieve.SiglipVisualStore] = None
        self._colqwen_local: Optional[colqwen_index.ColqwenPageStore] = None
        self._lock = threading.RLock()
        self._closed = False  # the app stopped: nothing is kept or written (KI-034)
        self._docs: dict = {}
        self._load_docs()

    @property
    def retriever(self) -> retrieve.Retriever:
        if self._explicit_retriever is not None:
            return self._explicit_retriever
        return retrieve.get_retriever()

    # Optional visual packs (Task 0.13). Both resolve to an injected store, the
    # app-wide singleton (default store), or a per-instance store bound to this
    # KB's own index/store dir (tests using a custom store_dir). All three
    # no-op when the pack's feature flag is off.
    @property
    def siglip_store(self) -> retrieve.SiglipVisualStore:
        if self._explicit_siglip is not None:
            return self._explicit_siglip
        if self.store_dir == config.KB_STORE_DIR:
            return retrieve.get_siglip_store()
        if self._siglip_local is None:
            self._siglip_local = retrieve.SiglipVisualStore(index_dir=self.index_dir)
        return self._siglip_local

    @property
    def colqwen_store(self) -> colqwen_index.ColqwenPageStore:
        if self._explicit_colqwen is not None:
            return self._explicit_colqwen
        if self.store_dir == config.KB_STORE_DIR:
            return colqwen_index.get_colqwen_store()
        if self._colqwen_local is None:
            self._colqwen_local = colqwen_index.ColqwenPageStore(
                index_dir=self.index_dir, store_dir=self.store_dir
            )
        return self._colqwen_local

    # -- manifest persistence -------------------------------------------------

    def _load_docs(self) -> None:
        if not self.docs_path.is_file():
            return
        try:
            raw = json.loads(self.docs_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            log.warning("KB docs manifest unreadable (%s) -- starting empty",
                        self.docs_path)
            return
        self._docs = {
            rec["doc_id"]: DocRecord(**rec) for rec in raw.get("documents", [])
        }
        log.info("KB manifest loaded: %d document(s)", len(self._docs))

    def _persist_docs_locked(self) -> None:
        if self._closed:
            return
        self.index_dir.mkdir(parents=True, exist_ok=True)
        payload = {"documents": [asdict(rec) for rec in self._docs.values()]}
        tmp = self.docs_path.with_suffix(self.docs_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        os.replace(tmp, self.docs_path)

    # -- operations -----------------------------------------------------------

    def close(self) -> None:
        """The app is stopping and its store is about to be wiped (KI-034): forget
        every document. One still being indexed then finds it was removed, keeps
        nothing and writes nothing more."""
        with self._lock:
            self._closed = True
            self._docs.clear()

    def stage_upload(
        self, *, filename: str, content_type: Optional[str],
        data: Optional[bytes] = None, stream: Optional[BinaryIO] = None,
        max_bytes: Optional[int] = None,
    ) -> DocRecord:
        """The FAST, synchronous half of ingestion (Task 0.10): validate the
        type, store the original, register a `queued` manifest entry, and
        open a progress record. Heavy work (parsing/captioning/transcribing/
        embedding) is `run_ingest`, run in the background by the route so
        `POST /api/kb/add` returns immediately. The file comes as `data` or as a
        `stream`, which is copied to disk in pieces (KI-033). Raises
        `UnsupportedMediaTypeError` if no ingestor handles the type, and
        `uploads.UploadTooLargeError` past `max_bytes`."""
        ensure_media_ingestors()
        ingestor = find_ingestor(filename=filename, content_type=content_type)
        if ingestor is None:
            raise UnsupportedMediaTypeError(
                f"unsupported file type for '{filename}'. The Knowledge Base "
                f"ingests {supported_extensions()} (documents PDF/DOCX/TXT, "
                f"images, video, and audio)."
            )
        doc_id = uuid.uuid4().hex
        safe_name = _safe_stored_name(filename)
        doc_dir = self.originals_dir / doc_id
        doc_dir.mkdir(parents=True, exist_ok=True)
        try:
            size = uploads.save_stream(
                stream if stream is not None else io.BytesIO(data or b""),
                doc_dir / safe_name, limit=max_bytes, name=filename,
            )
        except BaseException:
            remove_tree(doc_dir)  # refused, or the disk is full: leave nothing
            raise

        stored_path = f"{self.originals_dir.name}/{doc_id}/{safe_name}"
        media_type = getattr(ingestor, "media_type", "text")
        mime, disposition = file_server.content_type_and_disposition(safe_name)
        record = DocRecord(
            doc_id=doc_id,
            filename=safe_name,
            original_filename=filename,
            media_type=media_type,
            content_type=mime,
            disposition=disposition,
            size_bytes=size,
            num_chunks=0,
            added_at=_now_iso(),
            stored_path=stored_path,
            status="queued",
        )
        with self._lock:
            self._docs[doc_id] = record
            self._persist_docs_locked()
        from backend.knowledge_base import ingest

        ingest.get_progress().start(doc_id, filename=filename, media_type=media_type)
        log.info("KB stage: '%s' -> doc %s (%s, %d bytes) queued for ingestion",
                 filename, doc_id, media_type, size)
        return record

    def open_ingest_ticket(self, doc_id: str) -> job_context.JobTicket:
        """A document waiting for its turn is a running job too: Release VRAM
        stops it before it starts. A session wipe stops neither (background
        work, KI-142)."""
        ticket = job_context.open_ticket(
            config.KB_INGEST_PRODUCT_ID, job_id=doc_id, cancel_on_wipe=False,
            cancel_job=lambda: self._mark_stopped(doc_id, ticket.why),
            label=job_names.plain_name("knowledge_base", "ingest"), lease_on_start=False,
        )
        return ticket

    def _mark_stopped(self, doc_id: str, why: str) -> None:
        """The document was cancelled, running or waiting: the list says so at once. Its
        file stays, until the user deletes it."""
        from backend.knowledge_base import ingest

        with self._lock:
            record = self._docs.get(doc_id)
            if record is None:
                return
            record.status = ingest.STATE_STOPPED
            record.note = why
            self._persist_docs_locked()
        ingest.get_progress().stop(doc_id, why)

    def run_ingest(self, doc_id: str, ticket: Optional[job_context.JobTicket] = None) -> DocRecord:
        """The heavy, background half of ingestion: run the matched ingestor
        (parse/caption/transcribe -> chunks), embed + index them, and mark
        the document `complete`. Updates the pollable progress record
        throughout; on failure marks the document `error` and records the
        message instead of raising (it runs detached in a worker)."""
        from backend.knowledge_base import ingest

        progress = ingest.get_progress()
        record = self.get_doc(doc_id)
        if record is None:
            log.warning("run_ingest: no manifest entry for '%s' -- skipping", doc_id)
            if ticket is not None:
                job_context.close_ticket(ticket)
            return record  # type: ignore[return-value]
        # KI-142: ingestion's models (the VLM, whisper) follow the service
        # idle rule like any product's: held while a document processes, then
        # unloaded once the window has passed since the last document ended.
        policy = idle_policy.get_policy()
        policy.register_feature(config.KB_INGEST_PRODUCT_ID, KB_INGEST_FEATURE,
                                idle_policy.STYLE_SERVICE)
        policy.register_background(config.KB_INGEST_PRODUCT_ID)
        policy.touch(config.KB_INGEST_PRODUCT_ID, feature=KB_INGEST_FEATURE)
        # KI-001: while a document processes, the models it loads are leased,
        # so another product's request is refused ("Busy: ... is still running")
        # instead of unloading them. Only what it loads: a text document uses
        # none, so it holds back nothing a previous image left resident.
        ticket = ticket or self.open_ingest_ticket(doc_id)
        with job_context.bound(ticket), policy.busy(config.KB_INGEST_PRODUCT_ID):
            return self._run_ingest_held(doc_id, record, progress)

    def _run_ingest_held(self, doc_id: str, record: "DocRecord", progress) -> "DocRecord":
        """`run_ingest`'s body, run while the idle policy holds the KB."""
        from backend.knowledge_base import ingest

        try:
            job_context.check_cancelled()  # stopped while it waited
            path = file_server.safe_resolve(self.store_dir, record.stored_path)
            progress.update(doc_id, state=ingest.STATE_PROCESSING, stage="starting",
                            progress=0.02)
            ingestor = find_ingestor(
                filename=record.filename, content_type=record.content_type
            )
            if ingestor is None:  # pragma: no cover - staged => an ingestor matched
                raise UnsupportedMediaTypeError(
                    f"no ingestor for staged file '{record.filename}'"
                )
            result = ingestor.ingest(
                doc_id=doc_id, path=path, filename=record.original_filename
            )
            job_context.check_cancelled()  # an ingestor may have gone on without its model
            progress.update(doc_id, stage="indexing", progress=0.95)
            # Embed outside the lock (slow), then index under it only if the
            # doc still exists: delete()/clear() hold the same lock, so a doc
            # removed mid-ingest can never get its chunks back (KI-030).
            objs, vectors = self.retriever.embed_chunks(
                result.chunks, media_type=result.media_type,
            )
            with self._lock:
                if not self._is_current_locked(doc_id, record):
                    return self._discard_ingest_locked(doc_id)
                ids = self.retriever.add_embedded(
                    doc_id, objs, vectors, source_file=record.stored_path,
                )
            # Optional visual packs (Task 0.13): SigLIP-2 visual embeddings for
            # images/keyframes, ColQwen2.5 page-as-image indexing for PDFs.
            # Both no-op when their flag is off; a failure never fails the base
            # ingest, which is already indexed above. Skipped if the doc was
            # deleted meanwhile (ColQwen would unload the VLM for nothing).
            if self.get_doc(doc_id) is record:
                self._index_visual_packs(doc_id, record, result, progress)
            with self._lock:
                if not self._is_current_locked(doc_id, record):
                    # Removed while the visual packs ran: delete()/clear() took
                    # the text chunks; drop whatever a pack added after them.
                    self.retriever.remove_doc(doc_id)
                    self.siglip_store.remove_doc(doc_id)
                    self.colqwen_store.remove_doc(doc_id)
                    return self._discard_ingest_locked(doc_id)
                record.num_chunks = len(ids)
                record.media_type = result.media_type
                record.note = result.note
                record.status = "complete"
                self._persist_docs_locked()
            progress.complete(doc_id, num_chunks=len(ids))
            log.info("KB ingest: doc %s complete (%d chunk(s), %s)",
                     doc_id, len(ids), result.media_type)
        except job_context.JobCancelledError as exc:
            log.info("KB ingest: doc %s ended: %s", doc_id, exc)
            with self._lock:
                if not self._is_current_locked(doc_id, record):
                    return self._discard_ingest_locked(doc_id)
                # Nothing of a half-read document is found in a search.
                self.retriever.remove_doc(doc_id)
                self.siglip_store.remove_doc(doc_id)
                self.colqwen_store.remove_doc(doc_id)
            self._mark_stopped(doc_id, str(exc))
        except Exception as exc:  # noqa: BLE001 - detached worker; never propagate
            with self._lock:
                current = self._is_current_locked(doc_id, record)
                if current:
                    if record.status != ingest.STATE_STOPPED:
                        record.status = "error"
                    self._persist_docs_locked()
                else:
                    # Expected: the original vanished under a running ingestor.
                    return self._discard_ingest_locked(doc_id)
            why = job_context.why_stopped()
            if why:
                log.info("KB ingest: doc %s ended: %s", doc_id, why)
            else:
                log.exception("KB ingest failed for doc %s", doc_id)
            progress.fail(doc_id, why or str(exc))
        return self.get_doc(doc_id)  # type: ignore[return-value]

    def _is_current_locked(self, doc_id: str, record: DocRecord) -> bool:
        """Is `record` still the live manifest entry for `doc_id`? False once
        delete()/clear() removed it. Call with `self._lock` held."""
        return self._docs.get(doc_id) is record

    def _discard_ingest_locked(self, doc_id: str) -> None:
        """The doc was deleted (or the KB cleared) while it was ingesting:
        keep nothing. Removes any folder an ingestor wrote after the delete
        (keyframes, ColQwen pages). Call with `self._lock` held; returns None,
        run_ingest's result for a document that no longer exists."""
        try:
            left = remove_tree(file_server.safe_resolve(self.originals_dir, doc_id))
            if left:
                log.error("KB ingest: %d file(s) of the deleted doc %s could not be deleted; "
                          "the wipe at the next start or stop tries again", len(left), doc_id)
        except file_server.PathTraversalError:  # pragma: no cover - doc_id is ours
            pass
        log.info("KB ingest: doc %s was deleted during ingestion -- results "
                 "discarded", doc_id)
        return None

    # -- optional visual packs (Task 0.13, §8.3) -----------------------------

    @staticmethod
    def _is_pdf(record: DocRecord) -> bool:
        return Path(record.filename).suffix.lower() == ".pdf"

    def _index_visual_packs(
        self, doc_id: str, record: DocRecord, result: IngestResult, progress
    ) -> None:
        """Run the optional SigLIP-2 / ColQwen2.5 indexing for this doc. Each
        pack is gated by its OWN store's enabled state (off by default -> a
        pure no-op) and isolated in its own try/except so a visual-pack failure
        never fails the base bge-m3 ingest, which has already succeeded."""
        if self.siglip_store.available:
            try:
                self._siglip_index_doc(doc_id, record, result, progress)
            except Exception:  # noqa: BLE001 - optional pack; base ingest stands
                log.exception("SigLIP visual indexing failed for doc %s "
                              "(continuing; base ingest complete)", doc_id)
        if self.colqwen_store.enabled and self._is_pdf(record):
            try:
                self._colqwen_index_pdf(doc_id, record, progress)
            except Exception:  # noqa: BLE001 - optional pack; base ingest stands
                log.exception("ColQwen visual-PDF indexing failed for doc %s "
                              "(continuing; base ingest complete)", doc_id)

    def _siglip_index_doc(
        self, doc_id: str, record: DocRecord, result: IngestResult, progress
    ) -> None:
        """Visually embed a doc's image original / video keyframes into the
        SigLIP index. No-op unless the pack is available (flag on + weights)."""
        store = self.siglip_store
        if not store.available:
            return
        items: List[dict] = []
        if result.media_type == "image":
            data = file_server.safe_resolve(self.store_dir, record.stored_path).read_bytes()
            caption = result.chunks[0].text if result.chunks else ""
            items.append({
                "image_bytes": data,
                "source_file": record.stored_path,
                "media_type": "image",
                "chunk_index": 0,
                "chunk_text": caption,
                "metadata": {"caption": caption,
                             "source_filename": record.original_filename},
            })
        elif result.media_type == "video":
            for chunk in result.chunks:
                if chunk.media_type != "video_keyframe":
                    continue
                frame_rel = (chunk.metadata or {}).get("frame_path")
                if not frame_rel:
                    continue
                try:
                    data = file_server.safe_resolve(self.store_dir, frame_rel).read_bytes()
                except (file_server.PathTraversalError, OSError):
                    continue
                items.append({
                    "image_bytes": data,
                    "source_file": record.stored_path,
                    "media_type": "video_keyframe",
                    "chunk_index": int((chunk.metadata or {}).get("frame_index", 0)),
                    "chunk_text": chunk.text,
                    "metadata": {
                        "frame_path": frame_rel,
                        "timecode": (chunk.metadata or {}).get("timecode"),
                    },
                })
        if items:
            progress.update(doc_id, stage="visual embedding (SigLIP-2)")
            store.index_images(doc_id, items)

    def _colqwen_index_pdf(self, doc_id: str, record: DocRecord, progress) -> None:
        """Index a PDF's pages as images via the ColQwen VLM-unload swap. No-op
        unless the pack is enabled (flag on). The swap ordering is logged by
        the Model Manager."""
        store = self.colqwen_store
        if not store.enabled:
            return
        progress.update(doc_id, stage="visual-PDF indexing (ColQwen swap)")
        pdf_path = file_server.safe_resolve(self.store_dir, record.stored_path)
        store.ingest_pdf(doc_id, pdf_path, source_file=record.stored_path)

    def add(self, *, filename: str, content_type: Optional[str], data: bytes) -> DocRecord:
        """Synchronous ingest end-to-end: `stage_upload` then `run_ingest`.
        Used by the pytest suite and internal callers that want a finished
        record; the HTTP route stages then runs `run_ingest` in the
        background for async, pollable progress."""
        record = self.stage_upload(
            filename=filename, content_type=content_type, data=data
        )
        return self.run_ingest(record.doc_id)

    def list_docs(self) -> List[DocRecord]:
        with self._lock:
            return sorted(self._docs.values(), key=lambda r: r.added_at)

    def get_doc(self, doc_id: str) -> Optional[DocRecord]:
        with self._lock:
            return self._docs.get(doc_id)

    def resolve_original(self, doc_id: str) -> Tuple[Path, DocRecord]:
        """The absolute path of a document's original, validated to be
        inside `store/`. Raises `DocumentNotFoundError` (unknown id) or
        `file_server.PathTraversalError` (path escapes the store)."""
        record = self.get_doc(doc_id)
        if record is None:
            raise DocumentNotFoundError(f"no document with id '{doc_id}'")
        path = file_server.safe_resolve(self.store_dir, record.stored_path)
        return path, record

    def delete(self, doc_id: str) -> bool:
        """Remove a document from the index AND delete its original from
        disk. Returns False if the id is unknown.

        Its record goes last (KI-036): if the index or the files can't be
        cleared, the document stays listed and can be deleted again. A file that
        another program holds open raises `FilesInUseError` (KI-035)."""
        with self._lock:
            record = self._docs.get(doc_id)
            if record is None:
                return False
            self.retriever.remove_doc(doc_id)
            # Optional visual packs: drop the doc's visual/page vectors too
            # (no-op when the pack was never used -- the index is simply absent).
            self.siglip_store.remove_doc(doc_id)
            self.colqwen_store.remove_doc(doc_id)
            left: List[Path] = []
            try:
                # Containment check before deleting (doc_id is ours, but be safe).
                left = remove_tree(file_server.safe_resolve(self.originals_dir, doc_id))
            except file_server.PathTraversalError:
                log.warning("KB delete: refused to remove out-of-store dir "
                            "for '%s'", doc_id)
            # A document still being indexed reads its own file; its worker
            # deletes the rest when it finds the record gone (KI-030).
            if left and doc_id not in self._indexing_now():
                record.num_chunks = 0
                self._persist_docs_locked()
                log.error("KB delete: %d file(s) of doc %s could not be deleted", len(left), doc_id)
                raise FilesInUseError(
                    f"'{record.original_filename}' can no longer be searched, but its file "
                    f"couldn't be deleted: another program has it open. Close it and delete "
                    f"it again."
                )
            self._docs.pop(doc_id, None)
            self._persist_docs_locked()
        from backend.knowledge_base import ingest

        ingest.get_progress().remove(doc_id)
        log.info("KB delete: doc %s removed (index + original)", doc_id)
        return True

    def clear(self) -> int:
        """Empty the entire KB: the index, every original, and the manifest.
        Returns the number of documents removed. Documents whose files another
        program holds open stay listed, and `FilesInUseError` names them
        (KI-035)."""
        with self._lock:
            self.retriever.clear()
            # Optional visual packs: empty their indexes too (no-op if unused).
            self.siglip_store.clear()
            self.colqwen_store.clear()
            left = remove_tree(self.originals_dir)
            self.originals_dir.mkdir(parents=True, exist_ok=True)
            holders = {p.relative_to(self.originals_dir).parts[0]
                       for p in left if p != self.originals_dir}
            stuck = {doc_id: rec for doc_id, rec in self._docs.items()
                     if doc_id in holders - self._indexing_now()}
            for record in stuck.values():
                record.num_chunks = 0
            count = len(self._docs) - len(stuck)
            self._docs = stuck
            self._persist_docs_locked()
        from backend.knowledge_base import ingest

        ingest.get_progress().clear()
        log.info("KB clear: removed %d document(s)", count)
        if stuck:
            log.error("KB clear: %d file(s) could not be deleted", len(left))
            names = ", ".join(f"'{rec.original_filename}'" for rec in stuck.values())
            raise FilesInUseError(
                f"Everything else was removed, but another program has {names} open. "
                f"Close it and clear the Knowledge Base again."
            )
        return count

    @staticmethod
    def _indexing_now() -> set:
        """The ids of the documents being indexed or waiting for their turn."""
        return {t.job_id for t in job_context.open_tickets(config.KB_INGEST_PRODUCT_ID)}

    def query(self, text: str, k: Optional[int] = None) -> List[dict]:
        """Retrieve the top-k chunks for `text`.

        With BOTH visual packs off (the default), this is exactly the
        Retriever's bge-m3 text search -- nothing changes. With SigLIP-2
        and/or ColQwen2.5 on, the text hits are BLENDED (rank fusion) with the
        visual-similarity hits (images found by look; PDF pages found as
        images), so a query can surface a hit the text index alone would miss.
        Each hit carries a `score`, source references, and
        `metadata.retrieval_sources`. Blended hits' `score` is a fused RANK
        score; their bge-m3 cosine is in `cosine` (None for a hit only a
        visual pack found). Without blending, `score` is the cosine."""
        siglip_on = self.siglip_store.available
        colqwen_on = self.colqwen_store.enabled
        if not (siglip_on or colqwen_on):
            return self.retriever.query(text, k)
        top_k = config.KB_DEFAULT_QUERY_K if k is None else int(k)
        # A deeper text slice gives the rank fusion more material to blend.
        text_hits = self.retriever.query(text, max(top_k, config.KB_VISUAL_QUERY_K))
        visual_lists: List[Tuple[str, List[dict]]] = []
        if siglip_on:
            visual_lists.append(("siglip", self.siglip_store.query_text(text)))
        if colqwen_on:
            visual_lists.append(("colqwen", self.colqwen_store.query_text(text)))
        return retrieve.blend_hits(text_hits, visual_lists, k=top_k)

    def resolve_media(self, hits: Sequence[dict]) -> List[dict]:
        """Attach the original on-disk `media_path` to image / video-keyframe
        query hits so a caller can feed the ACTUAL pixels (not just the
        caption) to the VLM at answer time (01_PROJECT_DESIGN.md §8.2).
        Delegates to `ingest.resolve_media` with this KB's store dir."""
        from backend.knowledge_base import ingest

        return ingest.resolve_media(hits, store_dir=self.store_dir)

    def status(self, doc_id: str) -> Optional[dict]:
        """The pollable ingestion status of `doc_id` (Task 0.10). Reads the
        live progress registry first; falls back to the manifest record's
        terminal status once the progress entry has aged out."""
        from backend.knowledge_base import ingest

        job = ingest.get_progress().get(doc_id)
        if job is not None:
            return job.to_public()
        record = self.get_doc(doc_id)
        if record is None:
            return None
        return {
            "doc_id": doc_id,
            "filename": record.original_filename,
            "media_type": record.media_type,
            "state": record.status,
            "stage": record.status,
            "progress": 1.0 if record.status == "complete" else 0.0,
            "detail": "",
            "num_chunks": record.num_chunks,
            "error": None,
            "updated_at": record.added_at,
        }

    def stats(self) -> dict:
        with self._lock:
            base = {"documents": len(self._docs), **self.retriever.stats()}
        # Surface the visual-pack index sizes when a pack is enabled (the
        # frontend/demo can show them; both keys are absent when off).
        if self.siglip_store.enabled_flag:
            base["siglip_vectors"] = self.siglip_store.count()
        if self.colqwen_store.enabled:
            base["colqwen_pages"] = self.colqwen_store.count()
        return base


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_kb: Optional[KnowledgeBase] = None
_kb_guard = threading.Lock()


def get_kb() -> KnowledgeBase:
    """The app-wide KnowledgeBase (created lazily). Rebuilt after a store
    wipe via `reset()`."""
    global _kb
    with _kb_guard:
        if _kb is None:
            _kb = KnowledgeBase()
        return _kb


def reset() -> None:
    """Drop the cached KnowledgeBase so the next `get_kb()` rebuilds it from
    the (freshly wiped) store on disk. Called by lifecycle.wipe_store()."""
    global _kb
    with _kb_guard:
        _kb = None


# ---------------------------------------------------------------------------
# Background ingestion executor (Task 0.10)
# ---------------------------------------------------------------------------
# `POST /api/kb/add` stages the upload (fast) then submits `run_ingest` here
# so the request returns immediately and the frontend polls
# `GET /api/kb/status/{doc_id}`. A small pool -- KB ingestion is heavy
# (whisper/VLM) and the Model Manager serializes model access anyway. The
# executor lives for the process; the store wipe clears the *state* it
# writes into, not the pool.

_ingest_executor = None
_executor_guard = threading.Lock()
_pending_futures: set = set()


def get_ingest_executor():
    global _ingest_executor
    with _executor_guard:
        if _ingest_executor is None:
            import concurrent.futures

            _ingest_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=max(1, config.KB_INGEST_MAX_WORKERS),
                thread_name_prefix="kb-ingest",
            )
        return _ingest_executor


def schedule_ingest(kb: "KnowledgeBase", doc_id: str) -> None:
    """Run `kb.run_ingest(doc_id)` in the background pool (fire-and-forget;
    `run_ingest` records its own errors into the progress registry)."""
    future = get_ingest_executor().submit(kb.run_ingest, doc_id, kb.open_ingest_ticket(doc_id))
    _pending_futures.add(future)
    future.add_done_callback(_pending_futures.discard)


# How long the app's stop waits for the documents it has stopped (KI-034). They
# end at their next step: a page, a caption, a stretch of audio.
STOP_WAIT_S = 10.0


def stop_ingests(*, wait_s: Optional[float] = None,
                 when_late_ones_end: Optional[Callable[[], None]] = None) -> int:
    """The app is stopping (KI-034): cancel the documents being indexed and those
    waiting, wait for them up to `wait_s`, and close the Knowledge Base so that
    a late one keeps nothing. Returns how many are still running;
    `when_late_ones_end` is then called once the last of them ends."""
    import concurrent.futures

    job_context.cancel_all(job_context.CLOSED, "app stop")
    with _kb_guard:
        kb = _kb
    late = set(_pending_futures.copy())
    if late:
        _done, late = concurrent.futures.wait(
            late, timeout=STOP_WAIT_S if wait_s is None else wait_s)
    if kb is not None:
        kb.close()
    if late and when_late_ones_end is not None:
        remaining = len(late)
        guard = threading.Lock()

        def one_ended(_future) -> None:
            nonlocal remaining
            with guard:
                remaining -= 1
                last = remaining == 0
            if last:
                when_late_ones_end()

        for future in late:
            future.add_done_callback(one_ended)
    return len(late)


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class QueryRequest(BaseModel):
    text: str
    k: Optional[int] = None


class QueryHit(BaseModel):
    score: float
    cosine: Optional[float] = None  # blended hits only: the bge-m3 cosine (KI-032)
    doc_id: str
    source_file: Optional[str] = None
    chunk_index: int
    chunk_text: str
    media_type: str
    added_at: str
    metadata: dict = {}


class QueryResponse(BaseModel):
    hits: List[QueryHit]


class AddResponse(BaseModel):
    status: str
    document: dict


class ListResponse(BaseModel):
    documents: List[dict]
    stats: dict
    max_upload_bytes: int  # the page refuses a larger file before sending it (KI-033)


class DeleteResponse(BaseModel):
    status: str
    doc_id: str


class ClearResponse(BaseModel):
    status: str
    removed: int


class StatusResponse(BaseModel):
    doc_id: str
    filename: str
    media_type: str
    state: str          # queued | processing | complete | error | stopped
    stage: str          # short human label ("captioning keyframes", ...)
    progress: float     # 0.0 - 1.0
    detail: str = ""
    num_chunks: int = 0
    error: Optional[str] = None
    updated_at: str


# ---------------------------------------------------------------------------
# The FastAPI router
# ---------------------------------------------------------------------------

router = APIRouter(prefix="/api/kb", tags=["knowledge_base"])
# The upload has a route class of its own, which caps it before its body is read.
_add_router = APIRouter(
    route_class=uploads.capped_route(lambda: config.KB_MAX_UPLOAD_MB * 1024 * 1024)
)


@_add_router.post("/add", response_model=AddResponse)
async def kb_add(file: UploadFile = File(...)) -> AddResponse:
    # Async ingestion (Task 0.10): stage the upload (validate type, store the
    # original, register a `queued` record) and return; the heavy
    # parse/caption/transcribe/embed work runs in the background pool. The
    # frontend polls GET /api/kb/status/{doc_id} for progress through
    # captioning/transcription. KI-033: the body was spooled to disk as it came
    # in, and is copied into the store in pieces, off the event loop.
    filename = file.filename or "upload"
    kb = get_kb()
    try:
        record = await asyncio.to_thread(
            kb.stage_upload, filename=filename, content_type=file.content_type,
            stream=file.file, max_bytes=config.KB_MAX_UPLOAD_MB * 1024 * 1024,
        )
    except UnsupportedMediaTypeError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except uploads.UploadTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except OSError as exc:
        if exc.errno == errno.ENOSPC:
            raise HTTPException(status_code=507, detail=uploads.DISK_FULL) from exc
        raise
    schedule_ingest(kb, record.doc_id)
    return AddResponse(status="queued", document=record.to_public())


@router.get("/status/{doc_id}", response_model=StatusResponse)
def kb_status(doc_id: str) -> StatusResponse:
    status = get_kb().status(doc_id)
    if status is None:
        raise HTTPException(status_code=404, detail=f"no document with id '{doc_id}'")
    return StatusResponse(**status)


@router.get("/list", response_model=ListResponse)
def kb_list() -> ListResponse:
    kb = get_kb()
    return ListResponse(
        documents=[rec.to_public() for rec in kb.list_docs()],
        stats=kb.stats(),
        max_upload_bytes=config.KB_MAX_UPLOAD_MB * 1024 * 1024,
    )


@router.post("/query", response_model=QueryResponse)
def kb_query(payload: QueryRequest) -> QueryResponse:
    if not payload.text.strip():
        raise HTTPException(status_code=422, detail="query text must not be empty")
    hits = get_kb().query(payload.text, payload.k)
    return QueryResponse(hits=[QueryHit(**hit) for hit in hits])


@router.delete("/{doc_id}", response_model=DeleteResponse)
def kb_delete(doc_id: str) -> DeleteResponse:
    try:
        found = get_kb().delete(doc_id)
    except FilesInUseError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not found:
        raise HTTPException(status_code=404, detail=f"no document with id '{doc_id}'")
    return DeleteResponse(status="ok", doc_id=doc_id)


@router.post("/clear", response_model=ClearResponse)
def kb_clear() -> ClearResponse:
    try:
        removed = get_kb().clear()
    except FilesInUseError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return ClearResponse(status="ok", removed=removed)


router.include_router(_add_router)
# Mount the file server (GET /api/kb/file/{doc_id}) under the same prefix.
router.include_router(file_server.router)
