"""colqwen_index.py -- optional page-as-image visual-PDF indexing (Task 0.13).

`01_PROJECT_DESIGN.md` §8.3 "Using SigLIP-2 AND ColQwen2.5". The default
caption-and-index pipeline already does multi-modal RAG; ColQwen2.5 is an
OPTIONAL upgrade for **visually-dense PDFs** (charts/tables/layout that plain
text parsing loses). It is ~16GB and **cannot co-reside with the VLM**, so it
is used only as an **ingestion-time load-swap** orchestrated by the Model
Manager:

    VLM-unload  ->  load ColQwen  ->  index each page as an image  ->
    unload ColQwen  ->  reload nothing (the VLM lazy-reloads on next use)

`ingest_pdf()` performs exactly that swap. Because the swap acquires ColQwen
under a DISTINCT product id (`config.KB_COLQWEN_PRODUCT_ID`), the Model
Manager's one-product-at-a-time rule unloads whatever the KB currently holds
(the VLM, resident under `config.KB_INGEST_PRODUCT_ID`) BEFORE loading
ColQwen -- and the server log shows that ordering (the task's "Done when").
At query time the page index is searched WITHOUT a swap: encoding one short
query is light (a CPU text pass in the real model), so it never evicts the
VLM. Page hits merge into KB queries via `retrieve.blend_hits`.

**Degrades to a clean no-op** when the flag is OFF (default) OR the weights
are absent: `ingest_pdf` indexes nothing and the swap never runs, and
`query_text` returns []. The KB works fully without this pack.

**Sandbox (`dev_phases/01_SANDBOX_WORKFLOW.md`).** The Model-Manager swap
ordering, the second FAISS page index, page rendering/storage, `query_text`,
and `resolve_media` grounding all run **for real** in mock mode; only the
ColQwen embedding vectors and real PDF-page raster decode are mocked
(`MockColqwenEmbedder` feature-hashes each page's extracted text into the
page space; pages are rendered to deterministic labelled placeholder images
when no real PDF rasteriser is present). Real ColQwen multi-vector page
embeddings, real page raster, and the real GPU swap are deferred to Phase 8
(`docs/DEFERRED_VERIFICATION.md`).
"""

from __future__ import annotations

import io
import logging
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from backend import config, model_manager
from backend.knowledge_base.retrieve import VisualIndex, _feature_hash

log = logging.getLogger("offline_ai.kb.colqwen")

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class ColqwenError(RuntimeError):
    """Base class for everything raised by this module."""


class ColqwenWeightsMissingError(ColqwenError, FileNotFoundError):
    """vidore/colqwen2.5-* weights / colpali-engine are absent. Never downloads."""


# ---------------------------------------------------------------------------
# Page rendering (real PDF raster -> images; deterministic fallback in sandbox)
# ---------------------------------------------------------------------------


@dataclass
class PageRender:
    """One rendered PDF page: its 1-based number, extracted text (for the mock
    embedding + a human snippet), and the raster image bytes (for grounding)."""

    page: int
    text: str
    image_bytes: bytes


def _extract_pdf_page_texts(path: Path) -> List[str]:
    """Per-page text (pdfplumber first, pypdf fallback). Reused from the same
    parsers `ingest.py` uses so a visual PDF's text is consistent."""
    try:
        import pdfplumber

        with pdfplumber.open(str(path)) as pdf:
            pages = [(pg.extract_text() or "") for pg in pdf.pages]
        if pages:
            return pages
    except Exception:  # noqa: BLE001 - fall back to pypdf
        log.debug("pdfplumber failed on %s; trying pypdf", path, exc_info=True)
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return [(pg.extract_text() or "") for pg in reader.pages]
    except Exception:  # noqa: BLE001 - undecodable -> a single empty page
        log.debug("pypdf failed on %s", path, exc_info=True)
        return [""]


def _render_pages_pymupdf(path: Path, max_pages: int):  # pragma: no cover - Phase 8
    """REAL page raster via PyMuPDF (fitz). Deferred to Phase 8 -- pymupdf is
    not in the sandbox; the fallback synthesises deterministic pages."""
    import fitz  # PyMuPDF

    doc = fitz.open(str(path))
    out: List[PageRender] = []
    for i, page in enumerate(doc):
        if i >= max_pages:
            break
        pix = page.get_pixmap(dpi=150)
        out.append(PageRender(page=i + 1, text=page.get_text() or "",
                              image_bytes=pix.tobytes("png")))
    return out


def _synth_page_image(page_no: int, text: str) -> bytes:
    """A deterministic labelled placeholder page image for the sandbox: the
    page number + a text snippet on white. The page-as-image PLUMBING (render
    -> store -> ground) runs end-to-end without a real PDF rasteriser."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (612, 792), (250, 250, 250))
    draw = ImageDraw.Draw(img)
    draw.text((36, 36), f"[visual PDF page {page_no}]", fill=(20, 20, 20))
    snippet = (text or "(no extractable text -- chart/figure page)")[:600]
    y = 72
    for line in snippet.splitlines() or [snippet]:
        draw.text((36, y), line[:80], fill=(60, 60, 60))
        y += 16
        if y > 760:
            break
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def render_pdf_pages(path: Path, *, max_pages: Optional[int] = None) -> List[PageRender]:
    """Render a PDF's pages to `(page, text, image_bytes)`, capped at
    `max_pages`. Tries a real rasteriser (PyMuPDF) first; falls back to
    deterministic synthetic page images (the sandbox has no rasteriser). Page
    TEXT is always extracted for the mock embedding + a readable snippet."""
    cap = int(max_pages if max_pages is not None else config.KB_COLQWEN_MAX_PAGES)
    try:
        pages = _render_pages_pymupdf(path, cap)
        if pages:
            return pages
    except Exception:  # noqa: BLE001 - no pymupdf / undecodable -> synthesise
        log.info("no real PDF rasteriser (PyMuPDF) for '%s' -- synthesising "
                 "deterministic page images (sandbox)", Path(path).name)
    texts = _extract_pdf_page_texts(path)[:cap]
    return [
        PageRender(page=i + 1, text=text, image_bytes=_synth_page_image(i + 1, text))
        for i, text in enumerate(texts)
    ]


# ---------------------------------------------------------------------------
# The ColQwen embedder (real, Phase 8) + the deterministic sandbox mock
# ---------------------------------------------------------------------------


class MockColqwenEmbedder:
    """Deterministic, CPU-only, download-free sandbox page embedder. Embeds a
    page from its EXTRACTED TEXT (feature-hashed into the page space) so a
    text query retrieves the pages whose content matches -- the "page hits
    return" plumbing runs for real. NOT the learned ColQwen multi-vector
    late-interaction space (that needs the weights + a GPU; Phase 8).
    `load`/`unload` are logged no-ops standing in for the GPU load-swap."""

    name = "mock-colqwen-texthash"

    def __init__(self, dim: Optional[int] = None) -> None:
        self.dim = int(dim if dim is not None else config.KB_COLQWEN_DIM)

    def load(self) -> None:
        log.info("[mock colqwen] loaded (no real ~16GB model in mock mode)")

    def unload(self) -> None:
        log.info("[mock colqwen] unloaded")

    def embed_pages(self, pages: Sequence[PageRender]) -> "np.ndarray":
        if not pages:
            return np.zeros((0, self.dim), dtype="float32")
        return np.stack([
            _feature_hash(_TOKEN_RE.findall((p.text or "").lower()), self.dim)
            for p in pages
        ])

    def embed_query(self, text: str) -> "np.ndarray":
        return _feature_hash(_TOKEN_RE.findall(text.lower()), self.dim).reshape(1, -1)


class ColqwenEmbedder:
    """REAL vidore/colqwen2.5-* via colpali-engine. Deferred to Phase 8 --
    never exercised in the sandbox. The GPU page encoder is loaded via the
    Model-Manager swap (`load`/`unload`); query encoding is a light CPU text
    pass, so it does not evict the VLM. A missing model/library surfaces as
    `ColqwenWeightsMissingError` pointing at `download_all.py --packs`."""

    name = "colqwen2.5"

    def __init__(self, dim: Optional[int] = None) -> None:
        self.model_id = config.KB_COLQWEN_MODEL
        self.dim = int(dim if dim is not None else config.KB_COLQWEN_DIM)
        self._model = None
        self._processor = None
        self._lock = threading.Lock()

    def load(self) -> None:  # pragma: no cover - real path (Phase 8)
        with self._lock:
            if self._model is not None:
                return
            try:
                import torch  # noqa: F401
                from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor
            except ImportError as exc:
                raise ColqwenWeightsMissingError(
                    "colpali-engine/torch are not installed -- cannot load "
                    f"'{self.model_id}'. Install requirements + the visual pack "
                    "(scripts/download_all.py --packs), or run in "
                    "EXECUTION_MODE='mock' in the sandbox."
                ) from exc
            device = config.KB_COLQWEN_DEVICE
            log.info("loading ColQwen '%s' (device=%s) from the offline HF cache",
                     self.model_id, device)
            try:
                self._model = ColQwen2_5.from_pretrained(
                    self.model_id, device_map=device
                ).eval()
                self._processor = ColQwen2_5_Processor.from_pretrained(self.model_id)
            except Exception as exc:
                raise ColqwenWeightsMissingError(
                    f"could not load '{self.model_id}' ({exc}). No download is "
                    f"attempted (this machine may be offline). Run "
                    f"scripts/download_all.py --packs on the DEV machine "
                    f"(Task 0.13) to populate the shared HF_HOME cache."
                ) from exc

    def unload(self) -> None:  # pragma: no cover - real path (Phase 8)
        with self._lock:
            self._model = None
            self._processor = None
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - best-effort VRAM release
            pass
        log.info("ColQwen unloaded")

    def embed_pages(self, pages: Sequence[PageRender]) -> "np.ndarray":  # pragma: no cover - Phase 8
        self.load()  # first: converts a missing colpali-engine/torch to
        import torch  # ColqwenWeightsMissingError (caught by the store/swap)
        from PIL import Image

        if not pages:
            return np.zeros((0, self.dim), dtype="float32")
        images = [Image.open(io.BytesIO(p.image_bytes)).convert("RGB") for p in pages]
        batch = self._processor.process_images(images).to(self._model.device)
        with torch.no_grad():
            embeddings = self._model(**batch)
        # Mean-pool the multi-vector page representation to one vector for the
        # simplified FAISS index (real MaxSim late interaction: Phase 8).
        pooled = torch.nn.functional.normalize(embeddings.mean(dim=1), dim=-1)
        return pooled.cpu().numpy().astype("float32")

    def embed_query(self, text: str) -> "np.ndarray":  # pragma: no cover - Phase 8
        # Query encoding is light; run it without holding the GPU page encoder.
        self.load()  # converts missing colpali-engine/torch to the pack error
        import torch
        batch = self._processor.process_queries([text]).to(self._model.device)
        with torch.no_grad():
            embeddings = self._model(**batch)
        pooled = torch.nn.functional.normalize(embeddings.mean(dim=1), dim=-1)
        return pooled.cpu().numpy().astype("float32")


def build_colqwen_embedder():
    """The ColQwen embedder for the current `colqwen` component mode. Real →
    colpali-engine (loads on the swap); mock → deterministic text-hash."""
    if config.component_mode("colqwen") == "real":
        log.info("KB ColQwen2.5: REAL %s", config.KB_COLQWEN_MODEL)
        return ColqwenEmbedder()
    log.info("KB ColQwen2.5: MOCK text-hash (dim=%d)", config.KB_COLQWEN_DIM)
    return MockColqwenEmbedder()


# The ColQwen model/embedder singleton (the Model Manager's inprocess loader/
# unloader drive its load()/unload(); the store uses it to embed pages/queries).
_colqwen_model = None
_colqwen_model_guard = threading.Lock()


def get_colqwen_model():
    global _colqwen_model
    with _colqwen_model_guard:
        if _colqwen_model is None:
            _colqwen_model = build_colqwen_embedder()
        return _colqwen_model


def reset_colqwen_model() -> None:
    global _colqwen_model
    with _colqwen_model_guard:
        _colqwen_model = None


def register_colqwen_with_manager(manager: "model_manager.ModelManager") -> None:
    """Register the ColQwen (`colqwen`) in-process loader/unloader pair so the
    Model Manager owns its GPU lifecycle for the swap. Idempotent."""
    manager.register_inprocess(
        config.KB_COLQWEN_KEY,
        loader=lambda spec: get_colqwen_model().load(),
        unloader=lambda spec: get_colqwen_model().unload(),
    )


# ---------------------------------------------------------------------------
# ColqwenPageStore -- the page index + the ingestion-time load-swap
# ---------------------------------------------------------------------------


class ColqwenPageStore:
    """The ColQwen2.5 visual-PDF pack: a second FAISS index of page-as-image
    embeddings, populated by the ingestion-time VLM-unload swap and searched
    (swap-free) at query time. Degrades to a no-op when the flag is OFF or the
    weights are absent."""

    def __init__(
        self,
        *,
        index_dir: Optional[Path] = None,
        store_dir: Optional[Path] = None,
        faiss_path: Optional[Path] = None,
        meta_path: Optional[Path] = None,
        embedder=None,
        manager: Optional["model_manager.ModelManager"] = None,
        enabled: Optional[bool] = None,
    ) -> None:
        # None -> follow config.KB_COLQWEN_ENABLED DYNAMICALLY; an explicit bool
        # overrides (tests inject an enabled store without touching config).
        self._enabled_override = enabled
        self.store_dir = Path(store_dir) if store_dir is not None else config.KB_STORE_DIR
        index_dir = Path(index_dir) if index_dir is not None else config.KB_INDEX_DIR
        self.faiss_path = (
            Path(faiss_path) if faiss_path is not None
            else index_dir / config.KB_COLQWEN_FAISS_PATH.name
        )
        self.meta_path = (
            Path(meta_path) if meta_path is not None
            else index_dir / config.KB_COLQWEN_META_PATH.name
        )
        self._explicit_embedder = embedder
        self._explicit_manager = manager
        self._index: Optional[VisualIndex] = None
        self._lock = threading.RLock()
        # Serialises the whole load-swap so two concurrent visual-PDF ingests
        # (KB ingest pool) can't have one unload ColQwen while the other is
        # still indexing pages against it.
        self._swap_lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        if self._enabled_override is not None:
            return self._enabled_override
        return config.KB_COLQWEN_ENABLED

    def _embedder(self):
        return self._explicit_embedder if self._explicit_embedder is not None else get_colqwen_model()

    def _manager(self) -> "model_manager.ModelManager":
        return self._explicit_manager if self._explicit_manager is not None else model_manager.get_manager()

    def _ensure_index(self) -> VisualIndex:
        if self._index is None:
            self._index = VisualIndex(
                dim=int(self._embedder().dim), faiss_path=self.faiss_path,
                meta_path=self.meta_path, name="colqwen",
            )
        return self._index

    # -- the ingestion-time load-swap ----------------------------------------

    def ingest_pdf(self, doc_id: str, pdf_path: Path, *, source_file: Optional[str] = None) -> int:
        """Index a visually-dense PDF's pages as images via the VLM-unload
        swap. No-op (returns 0) when the pack is OFF. Returns the page count.

        Swap ordering (proven in the server log by the Model Manager):
          1. acquire ColQwen under `KB_COLQWEN_PRODUCT_ID` -> one-product-at-
             a-time unloads the VLM (held by the KB) FIRST, then loads ColQwen;
          2. render + embed + index each page (image stored for grounding);
          3. unload ColQwen (unload_product) -- reload nothing; the VLM
             lazy-reloads on next use.
        ColQwen is unloaded in a `finally` so a mid-ingest failure never leaves
        ~16GB resident.
        """
        if not self.enabled:
            return 0
        pdf_path = Path(pdf_path)
        manager = self._manager()
        register_colqwen_with_manager(manager)

        with self._swap_lock:  # one visual-PDF swap at a time
            log.info("visual-PDF ingest: swapping the VLM out for ColQwen2.5 to "
                     "index '%s' page-as-image", pdf_path.name)
            try:
                manager.acquire(config.KB_COLQWEN_PRODUCT_ID, [config.KB_COLQWEN_KEY])
            except ColqwenWeightsMissingError as exc:
                log.warning("ColQwen pack ON but weights unavailable (%s) -- "
                            "visual-PDF indexing disabled (no-op)", exc)
                return 0
            try:
                pages = render_pdf_pages(pdf_path)
                if not pages:
                    log.info("visual-PDF ingest: '%s' produced no pages", pdf_path.name)
                    return 0
                return self._index_pages(doc_id, pages, source_file=source_file)
            except ColqwenWeightsMissingError as exc:  # embed_pages may fail late (real)
                log.warning("ColQwen weights unavailable mid-ingest (%s) -- no-op", exc)
                return 0
            finally:
                # Unload ColQwen; reload NOTHING (the VLM lazy-reloads on next use).
                manager.unload_product(config.KB_COLQWEN_PRODUCT_ID)
                log.info("visual-PDF ingest: ColQwen unloaded -- VLM will "
                         "lazy-reload on next use")

    def _index_pages(self, doc_id: str, pages: Sequence[PageRender], *,
                     source_file: Optional[str]) -> int:
        embedder = self._embedder()
        vectors = embedder.embed_pages(pages)
        # Persist each rendered page image next to the original so resolve_media
        # can hand the VLM the exact retrieved page at answer time.
        pages_dir = self.store_dir / config.KB_ORIGINALS_DIR.name / doc_id / "pages"
        pages_dir.mkdir(parents=True, exist_ok=True)
        originals_name = config.KB_ORIGINALS_DIR.name
        stamped = _now_iso()
        records = []
        for page in pages:
            page_name = f"page_{page.page:04d}.jpg"
            (pages_dir / page_name).write_bytes(page.image_bytes)
            page_rel = f"{originals_name}/{doc_id}/pages/{page_name}"
            snippet = (page.text or "").strip().replace("\n", " ")[:200]
            records.append({
                "doc_id": doc_id,
                "source_file": source_file,
                "chunk_index": int(page.page),
                "chunk_text": f"[visual PDF page {page.page}] {snippet}".strip(),
                "media_type": "pdf_page",
                "added_at": stamped,
                "metadata": {
                    "page": page.page,
                    "page_path": page_rel,
                    "retrieval_source": "colqwen-visual",
                },
            })
        with self._lock:
            self._ensure_index().add(vectors, records)
        log.info("ColQwen: indexed %d page(s) of doc %s as images", len(pages), doc_id)
        return len(pages)

    # -- query (no swap: light query encode) ---------------------------------

    def query_text(self, text: str, k: Optional[int] = None) -> List[dict]:
        """Retrieve visually-indexed PDF pages matching `text`. No swap -- the
        query encode is light. No-op ([]) when OFF or the weights are absent."""
        if not self.enabled:
            return []
        top_k = int(k if k is not None else config.KB_VISUAL_QUERY_K)
        with self._lock:
            index = self._ensure_index()
            if index.count() == 0:
                return []
            try:
                vector = self._embedder().embed_query(text)
            except ColqwenWeightsMissingError as exc:
                log.warning("ColQwen query encode unavailable (%s) -- no-op", exc)
                return []
            hits = index.search(vector, top_k)
        for hit in hits:
            hit.setdefault("metadata", {})
            hit["metadata"]["visual_score"] = hit["score"]
            hit["metadata"]["retrieval_source"] = "colqwen-visual"
        return hits

    # -- maintenance (loads the on-disk index WITHOUT the ~16GB embedder) ----

    def _index_for_maintenance(self) -> Optional[VisualIndex]:
        if self._index is None:
            self._index = VisualIndex.open_if_present(
                self.faiss_path, self.meta_path, name="colqwen"
            )
        return self._index

    def remove_doc(self, doc_id: str) -> int:
        index = self._index_for_maintenance()
        return index.remove_doc(doc_id) if index is not None else 0

    def clear(self) -> None:
        index = self._index_for_maintenance()
        if index is not None:
            index.clear()

    def count(self, doc_id: Optional[str] = None) -> int:
        index = self._index_for_maintenance()
        return index.count(doc_id) if index is not None else 0


# ---------------------------------------------------------------------------
# Module-level singleton -- what kb_service.py talks to
# ---------------------------------------------------------------------------

_colqwen_store: Optional[ColqwenPageStore] = None
_colqwen_store_guard = threading.Lock()


def get_colqwen_store() -> ColqwenPageStore:
    """The app-wide ColQwen page store. Cheap to construct even when the pack
    is OFF (the embedder + index are built lazily only when used)."""
    global _colqwen_store
    with _colqwen_store_guard:
        if _colqwen_store is None:
            _colqwen_store = ColqwenPageStore()
        return _colqwen_store


def reset_colqwen_store() -> None:
    """Drop the cached ColQwen store + model so the next access rebuilds from
    the (freshly wiped) store on disk. Called by lifecycle.wipe_store()."""
    global _colqwen_store
    with _colqwen_store_guard:
        _colqwen_store = None
    reset_colqwen_model()
