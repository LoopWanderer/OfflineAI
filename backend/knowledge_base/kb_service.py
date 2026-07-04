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

import json
import logging
import os
import re
import shutil
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Protocol, Sequence, Tuple

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

from backend import config
from backend.knowledge_base import file_server, retrieve
from backend.knowledge_base.retrieve import Chunk

log = logging.getLogger("offline_ai.kb.service")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class KBServiceError(RuntimeError):
    """Base class for KB-service errors."""


class UnsupportedMediaTypeError(KBServiceError):
    """No registered ingestor handles this upload's file type."""


class DocumentNotFoundError(KBServiceError):
    """No document with the given id exists in the KB."""


# ---------------------------------------------------------------------------
# The pluggable ingest interface (Task 0.10 extends it)
# ---------------------------------------------------------------------------


@dataclass
class IngestResult:
    """What an ingestor returns: the indexable chunks plus the document-
    level media type recorded in the manifest."""

    chunks: List[Chunk]
    media_type: str = "text"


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


class PlainTextIngestor:
    """Task 0.9's only ingestor: read a `.txt` file and chunk it."""

    name = "plain-text"
    extensions: Tuple[str, ...] = (".txt",)
    media_type = "text"

    def supports(self, *, filename: str, content_type: Optional[str]) -> bool:
        return Path(filename).suffix.lower() in self.extensions

    def ingest(self, *, doc_id: str, path: Path, filename: str) -> IngestResult:
        text = path.read_text(encoding="utf-8", errors="replace")
        pieces = chunk_text(text)
        chunks = [Chunk(text=p, media_type=self.media_type) for p in pieces]
        return IngestResult(chunks=chunks, media_type=self.media_type)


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
    """One managed item: the original file registry entry."""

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
    never yield an empty or dot-only name."""
    base = Path(original.replace("\\", "/")).name
    base = _UNSAFE_NAME_RE.sub("_", base).strip("._")
    return base or "file"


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
    ) -> None:
        self.store_dir = Path(store_dir) if store_dir is not None else config.KB_STORE_DIR
        self.originals_dir = self.store_dir / config.KB_ORIGINALS_DIR.name
        self.index_dir = self.store_dir / config.KB_INDEX_DIR.name
        self.docs_path = self.index_dir / config.KB_DOCS_PATH.name
        self._explicit_retriever = retriever
        self._lock = threading.RLock()
        self._docs: dict = {}
        self._load_docs()

    @property
    def retriever(self) -> retrieve.Retriever:
        if self._explicit_retriever is not None:
            return self._explicit_retriever
        return retrieve.get_retriever()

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
        self.index_dir.mkdir(parents=True, exist_ok=True)
        payload = {"documents": [asdict(rec) for rec in self._docs.values()]}
        tmp = self.docs_path.with_suffix(self.docs_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        os.replace(tmp, self.docs_path)

    # -- operations -----------------------------------------------------------

    def add(self, *, filename: str, content_type: Optional[str], data: bytes) -> DocRecord:
        """Ingest an uploaded file: store the original, chunk+embed it into
        the index, and register it in the manifest. Raises
        `UnsupportedMediaTypeError` if no ingestor handles the type."""
        ingestor = find_ingestor(filename=filename, content_type=content_type)
        if ingestor is None:
            raise UnsupportedMediaTypeError(
                f"unsupported file type for '{filename}'. Task 0.9 indexes "
                f"only {supported_extensions()} (full multi-modal ingestion "
                f"-- PDF/DOCX/images/video/audio -- lands in Task 0.10)."
            )
        doc_id = uuid.uuid4().hex
        safe_name = _safe_stored_name(filename)
        doc_dir = self.originals_dir / doc_id
        doc_dir.mkdir(parents=True, exist_ok=True)
        dest = doc_dir / safe_name
        dest.write_bytes(data)

        result = ingestor.ingest(doc_id=doc_id, path=dest, filename=filename)
        stored_path = f"{self.originals_dir.name}/{doc_id}/{safe_name}"
        ids = self.retriever.add_chunks(
            doc_id,
            result.chunks,
            source_file=stored_path,
            media_type=result.media_type,
        )
        media_type_mime, disposition = file_server.content_type_and_disposition(safe_name)
        record = DocRecord(
            doc_id=doc_id,
            filename=safe_name,
            original_filename=filename,
            media_type=result.media_type,
            content_type=media_type_mime,
            disposition=disposition,
            size_bytes=len(data),
            num_chunks=len(ids),
            added_at=_now_iso(),
            stored_path=stored_path,
        )
        with self._lock:
            self._docs[doc_id] = record
            self._persist_docs_locked()
        log.info("KB add: '%s' -> doc %s (%d chunk(s), %d bytes)",
                 filename, doc_id, record.num_chunks, record.size_bytes)
        return record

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
        disk. Returns False if the id is unknown."""
        with self._lock:
            record = self._docs.pop(doc_id, None)
            if record is None:
                return False
            self.retriever.remove_doc(doc_id)
            try:
                # Containment check before rmtree (doc_id is ours, but be safe).
                safe_dir = file_server.safe_resolve(self.originals_dir, doc_id)
                if safe_dir.is_dir():
                    shutil.rmtree(safe_dir, ignore_errors=True)
            except file_server.PathTraversalError:
                log.warning("KB delete: refused to remove out-of-store dir "
                            "for '%s'", doc_id)
            self._persist_docs_locked()
        log.info("KB delete: doc %s removed (index + original)", doc_id)
        return True

    def clear(self) -> int:
        """Empty the entire KB: the index, every original, and the manifest.
        Returns the number of documents removed."""
        with self._lock:
            count = len(self._docs)
            self._docs.clear()
            self.retriever.clear()
            if self.originals_dir.exists():
                shutil.rmtree(self.originals_dir, ignore_errors=True)
            self.originals_dir.mkdir(parents=True, exist_ok=True)
            self._persist_docs_locked()
        log.info("KB clear: removed %d document(s)", count)
        return count

    def query(self, text: str, k: Optional[int] = None) -> List[dict]:
        """Retrieve the top-k chunks for `text` (delegates to the
        Retriever). Each hit carries a `score` and source references."""
        return self.retriever.query(text, k)

    def stats(self) -> dict:
        with self._lock:
            return {"documents": len(self._docs), **self.retriever.stats()}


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
# Request / response models
# ---------------------------------------------------------------------------


class QueryRequest(BaseModel):
    text: str
    k: Optional[int] = None


class QueryHit(BaseModel):
    score: float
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


class DeleteResponse(BaseModel):
    status: str
    doc_id: str


class ClearResponse(BaseModel):
    status: str
    removed: int


# ---------------------------------------------------------------------------
# The FastAPI router
# ---------------------------------------------------------------------------

router = APIRouter(prefix="/api/kb", tags=["knowledge_base"])


@router.post("/add", response_model=AddResponse)
async def kb_add(file: UploadFile = File(...)) -> AddResponse:
    filename = file.filename or "upload"
    data = await file.read()
    try:
        record = get_kb().add(
            filename=filename, content_type=file.content_type, data=data
        )
    except UnsupportedMediaTypeError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except retrieve.EmbeddingModelMissingError as exc:  # pragma: no cover - real path
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return AddResponse(status="ok", document=record.to_public())


@router.get("/list", response_model=ListResponse)
def kb_list() -> ListResponse:
    kb = get_kb()
    return ListResponse(
        documents=[rec.to_public() for rec in kb.list_docs()],
        stats=kb.stats(),
    )


@router.post("/query", response_model=QueryResponse)
def kb_query(payload: QueryRequest) -> QueryResponse:
    if not payload.text.strip():
        raise HTTPException(status_code=422, detail="query text must not be empty")
    hits = get_kb().query(payload.text, payload.k)
    return QueryResponse(hits=[QueryHit(**hit) for hit in hits])


@router.delete("/{doc_id}", response_model=DeleteResponse)
def kb_delete(doc_id: str) -> DeleteResponse:
    if not get_kb().delete(doc_id):
        raise HTTPException(status_code=404, detail=f"no document with id '{doc_id}'")
    return DeleteResponse(status="ok", doc_id=doc_id)


@router.post("/clear", response_model=ClearResponse)
def kb_clear() -> ClearResponse:
    removed = get_kb().clear()
    return ClearResponse(status="ok", removed=removed)


# Mount the file server (GET /api/kb/file/{doc_id}) under the same prefix.
router.include_router(file_server.router)
