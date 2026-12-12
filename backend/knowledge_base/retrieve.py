"""retrieve.py -- the Knowledge Base retrieval core (Task 0.9).

Two pieces (01_PROJECT_DESIGN.md §8 "Knowledge Base"):

1. **The embedder** -- turns chunk/query text into a fixed-width, L2-
   normalized vector. `get_embedder()` picks the implementation from
   `config.component_mode("embeddings")`:
     - `BGEM3Embedder` (real) -- `BAAI/bge-m3` on CPU via
       sentence-transformers. Model files are NEVER downloaded here (the
       production box is offline; `HF_HUB_OFFLINE=1` is set in config); a
       missing model raises a clear `EmbeddingModelMissingError`.
     - `MockEmbedder` (sandbox, dev_phases/01_SANDBOX_WORKFLOW.md §2) --
       deterministic feature-hashing bag-of-words embeddings. No model, no
       download, CPU-only. Unlike a pure random hash it carries a real
       LEXICAL signal (cosine ≈ word overlap), so the FAISS plumbing runs
       for real AND "a .txt added then queried returns the right chunk"
       holds honestly in the sandbox. It is NOT semantic -- real bge-m3
       semantic ranking is deferred to Phase 8 (DEFERRED_VERIFICATION).

2. **The FAISS `Retriever`** -- runs FOR REAL in the sandbox (faiss-cpu +
   numpy are pip-installable and in requirements.txt). An
   `IndexIDMap2(IndexFlatIP)` over normalized vectors gives cosine
   similarity; it is persisted inside `store/` (`kb.faiss`) alongside a
   JSON metadata sidecar (`kb_meta.json`) recording, per chunk: doc id,
   source file, chunk text, media type, and timestamps. `add_chunks()`,
   `query()`, `remove_doc()`, and `clear()` keep index and sidecar in
   lock-step and write-through to disk on every mutation.

The store is fully ephemeral: `lifecycle.py` wipes it (and resets this
module's singleton via `reset()`) on server start and stop, so nothing in
the index survives a restart. Conversation text is never written here --
the only way into the index is an explicit `add_chunks()` call, driven by
`kb_service.py`'s file-upload route.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Protocol, Sequence, Tuple, Union

import faiss
import numpy as np

from backend import config

log = logging.getLogger("offline_ai.kb.retrieve")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class RetrieveError(RuntimeError):
    """Base class for everything raised by this module."""


class EmbeddingModelMissingError(RetrieveError, FileNotFoundError):
    """The real bge-m3 weights / sentence-transformers are absent. Never
    triggers a download (the production machine may be offline)."""


# ---------------------------------------------------------------------------
# Chunk value type
# ---------------------------------------------------------------------------


@dataclass
class Chunk:
    """One unit of indexable text plus the metadata that travels with it.

    `media_type` distinguishes a document chunk ("text") from an image
    caption / audio segment / video keyframe caption (Task 0.10 fills those
    in); `metadata` carries per-chunk extras (page number, timecode, ...).
    """

    text: str
    media_type: str = "text"
    metadata: dict = field(default_factory=dict)


# A caller may pass plain strings or full Chunk objects to add_chunks().
ChunkInput = Union[str, Chunk]


def _as_chunk(value: ChunkInput, default_media_type: str) -> Chunk:
    if isinstance(value, Chunk):
        return value
    return Chunk(text=str(value), media_type=default_media_type)


# ---------------------------------------------------------------------------
# Embedders
# ---------------------------------------------------------------------------


class Embedder(Protocol):
    """What the Retriever codes against. `embed()` returns an
    ``(n, dim)`` float32 array of L2-normalized row vectors, so an inner
    product against the FAISS `IndexFlatIP` is cosine similarity."""

    dim: int

    def embed(self, texts: Sequence[str]) -> "np.ndarray": ...


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _feature_hash(tokens: Iterable[str], dim: int) -> "np.ndarray":
    """Deterministic feature-hashing of string tokens into an L2-normalized
    float32 vector: each token adds a signed unit contribution in a hashed
    bucket (sha1 -> bucket + sign). Shared by the mock TEXT embedder (word
    tokens) and the mock SigLIP embedder (pixel-derived colour tokens), so a
    colour word in a query aligns with the same colour word derived from an
    image's actual pixels -- the property that lets a visual-description
    query find an image whose caption never mentions the colour, on CPU and
    with no weights (Task 0.13 sandbox tier; real SigLIP semantics = Phase 8).
    """
    size = int(dim)
    vec = np.zeros(size, dtype="float32")
    for token in tokens:
        digest = hashlib.sha1(token.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % size
        sign = 1.0 if digest[4] & 1 else -1.0
        vec[bucket] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec


class MockEmbedder:
    """Deterministic, CPU-only, download-free sandbox embedder.

    Feature-hashing bag-of-words: each lowercase word token is hashed to a
    bucket (with a sign hash) and accumulated, then the vector is L2-
    normalized. Cosine similarity between two texts therefore rises with
    their shared vocabulary -- meaningful enough that a lexically-matching
    query retrieves the right chunk, while needing no model weights. This
    is the `embeddings` behavior mock from dev_phases/01_SANDBOX_WORKFLOW.md
    §2; it is explicitly NOT semantic (that needs real bge-m3, Phase 8).
    """

    name = "mock-feature-hash"

    def __init__(self, dim: Optional[int] = None) -> None:
        self.dim = int(dim if dim is not None else config.KB_EMBEDDING_DIM)

    def _embed_one(self, text: str) -> "np.ndarray":
        return _feature_hash(_TOKEN_RE.findall(text.lower()), self.dim)

    def embed(self, texts: Sequence[str]) -> "np.ndarray":
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        return np.stack([self._embed_one(t) for t in texts])


class BGEM3Embedder:
    """REAL `BAAI/bge-m3` embeddings on CPU (sentence-transformers).

    Loaded lazily so importing this module never pulls in torch/
    sentence-transformers (absent in the sandbox). Files are never
    downloaded -- `HF_HUB_OFFLINE=1`/`TRANSFORMERS_OFFLINE=1` are set in
    config, and a missing model surfaces as `EmbeddingModelMissingError`
    pointing at scripts/download_all.py (Task 0.12).
    """

    name = "bge-m3"
    model_id = "BAAI/bge-m3"

    def __init__(self, dim: Optional[int] = None) -> None:
        self.dim = int(dim if dim is not None else config.KB_EMBEDDING_DIM)
        self._model = None
        self._lock = threading.Lock()

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover - real path (Phase 8)
                raise EmbeddingModelMissingError(
                    "sentence-transformers is not installed -- cannot load "
                    "bge-m3. Install requirements.txt (faiss-cpu, "
                    "sentence-transformers) on the target machine; run in "
                    "EXECUTION_MODE='mock' in the sandbox."
                ) from exc
            try:
                self._model = SentenceTransformer(self.model_id, device="cpu")
            except Exception as exc:  # pragma: no cover - real path (Phase 8)
                raise EmbeddingModelMissingError(
                    f"could not load '{self.model_id}' on CPU ({exc}). No "
                    f"download is attempted (this machine may be offline). "
                    f"Run scripts/download_all.py on the DEV machine (Task "
                    f"0.12) to populate the shared HF_HOME cache."
                ) from exc
            reported = int(self._model.get_sentence_embedding_dimension() or self.dim)
            if reported != self.dim:
                log.warning(
                    "bge-m3 reports dim %d but config.KB_EMBEDDING_DIM is %d "
                    "-- using the model's %d", reported, self.dim, reported,
                )
                self.dim = reported
            return self._model

    def embed(self, texts: Sequence[str]) -> "np.ndarray":  # pragma: no cover - Phase 8
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        model = self._ensure_model()
        vectors = model.encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype="float32")


def build_embedder() -> Embedder:
    """Construct the embedder for the current `embeddings` component mode.
    Real → bge-m3 (CPU); mock (sandbox default) → feature-hash."""
    if config.component_mode("embeddings") == "real":
        log.info("KB embeddings: REAL bge-m3 on CPU")
        return BGEM3Embedder()
    log.info("KB embeddings: MOCK feature-hash (dim=%d)", config.KB_EMBEDDING_DIM)
    return MockEmbedder()


# ---------------------------------------------------------------------------
# SigLIP-2 visual embedder (optional pack, Task 0.13 -- 01_PROJECT_DESIGN §8.3)
# ---------------------------------------------------------------------------
# A CLIP-style dual encoder: images and query text land in ONE shared space,
# so a text query can retrieve an image by how it LOOKS. Two implementations
# behind one interface (`embed_images` / `embed_texts`, both L2-normalized):
#   - `SiglipEmbedder` (real) -- google/siglip2-* via transformers on CPU;
#     NEVER downloaded here (offline); a missing model raises the clear
#     `SiglipWeightsMissingError` so the store degrades to a no-op.
#   - `MockSiglipEmbedder` (sandbox) -- a deterministic, CPU-only,
#     download-free stand-in that derives colour tokens from an image's ACTUAL
#     pixels (Pillow) and feature-hashes them into the SAME space as query
#     word tokens. Crude but honest: it genuinely matches images by dominant
#     colour, independent of any caption text, so the "found by look, not by
#     caption" behaviour is real in the sandbox. It is NOT the learned SigLIP
#     semantic space -- real visual-semantic quality is Phase 8
#     (DEFERRED_VERIFICATION).


class SiglipWeightsMissingError(RetrieveError, FileNotFoundError):
    """google/siglip2-* weights / transformers are absent. Never downloads."""


class VisualEmbedder(Protocol):
    """Dual image/text encoder into one shared, L2-normalized space."""

    dim: int

    def embed_images(self, images: Sequence[bytes]) -> "np.ndarray": ...

    def embed_texts(self, texts: Sequence[str]) -> "np.ndarray": ...


# A small named-colour palette (name -> RGB). The mock maps each pixel to the
# nearest entry, so an image's dominant colours become word tokens a query
# ("a red round shape") can match. Colour NAMES are the shared vocabulary.
_COLOR_PALETTE: Dict[str, Tuple[int, int, int]] = {
    "black": (0, 0, 0),
    "white": (255, 255, 255),
    "gray": (128, 128, 128),
    "red": (200, 30, 30),
    "orange": (230, 140, 30),
    "yellow": (235, 220, 50),
    "green": (40, 170, 70),
    "cyan": (40, 190, 190),
    "blue": (40, 70, 200),
    "purple": (120, 50, 170),
    "pink": (230, 120, 170),
    "brown": (120, 70, 40),
}


def _nearest_color_name(rgb: Tuple[int, int, int]) -> str:
    r, g, b = rgb
    best_name = "gray"
    best_dist = None
    for name, (pr, pg, pb) in _COLOR_PALETTE.items():
        dist = (r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best_name = name
    return best_name


class MockSiglipEmbedder:
    """Deterministic, CPU-only, download-free sandbox visual embedder.

    Images -> a bag of colour-name tokens weighted by pixel share (+ a coarse
    brightness token), derived from the REAL pixels via Pillow, then
    feature-hashed (`_feature_hash`) into the shared space. Text -> the same
    feature-hash over its word tokens. So "red" from a query and "red" mined
    from a red image collide in the same bucket. Meaningful for colour-based
    visual matching; explicitly NOT the learned SigLIP space (Phase 8)."""

    name = "mock-siglip-colorhash"

    def __init__(self, dim: Optional[int] = None) -> None:
        self.dim = int(dim if dim is not None else config.KB_SIGLIP_DIM)

    def _image_tokens(self, data: bytes) -> List[str]:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as img:
            small = img.convert("RGB").resize((24, 24))
        pixels = np.asarray(small, dtype="int32").reshape(-1, 3)
        counts: Dict[str, int] = {}
        for row in pixels:
            name = _nearest_color_name((int(row[0]), int(row[1]), int(row[2])))
            counts[name] = counts.get(name, 0) + 1
        n = max(1, pixels.shape[0])
        tokens: List[str] = []
        for name, count in counts.items():
            # Weight the token by area (a dominant colour dominates the vector),
            # but always emit any colour present so a small red shape still
            # registers against the white background.
            for _ in range(max(1, int(round((count / n) * 10)))):
                tokens.append(name)
        mean_lum = float(
            (0.299 * pixels[:, 0] + 0.587 * pixels[:, 1] + 0.114 * pixels[:, 2]).mean()
        )
        tokens.append("bright" if mean_lum >= 170 else "dark" if mean_lum < 85 else "mid")
        return tokens

    def embed_images(self, images: Sequence[bytes]) -> "np.ndarray":
        if not images:
            return np.zeros((0, self.dim), dtype="float32")
        return np.stack([_feature_hash(self._image_tokens(d), self.dim) for d in images])

    def embed_texts(self, texts: Sequence[str]) -> "np.ndarray":
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        return np.stack(
            [_feature_hash(_TOKEN_RE.findall(t.lower()), self.dim) for t in texts]
        )


def _feature_tensor(output):
    """The embedding tensor from `get_image_features` / `get_text_features`
    (KI-144): transformers 4.x returns the tensor itself, 5.x a
    `BaseModelOutputWithPooling` whose `pooler_output` is the same projected
    embedding (checked equal to the full forward's `image_embeds` /
    `text_embeds` on google/siglip2-base-patch16-224, transformers 5.27)."""
    if hasattr(output, "pooler_output") and not hasattr(output, "norm"):
        return output.pooler_output
    return output


class SiglipEmbedder:
    """REAL google/siglip2-* dual encoder on CPU (transformers). Loaded
    lazily and offline (`HF_HUB_OFFLINE=1`); a missing model surfaces as
    `SiglipWeightsMissingError` pointing at `scripts/download_all.py --packs`.
    Deferred to Phase 8 -- never exercised in the sandbox."""

    name = "siglip2"

    def __init__(self, dim: Optional[int] = None) -> None:
        self.model_id = config.KB_SIGLIP_MODEL
        self.device = config.KB_SIGLIP_DEVICE
        self.dim = int(dim if dim is not None else config.KB_SIGLIP_DIM)
        self._model = None
        self._processor = None
        self._lock = threading.Lock()

    def _ensure_model(self):  # pragma: no cover - real path (Phase 8)
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            try:
                import torch  # noqa: F401
                from transformers import AutoModel, AutoProcessor
            except ImportError as exc:
                raise SiglipWeightsMissingError(
                    "transformers/torch are not installed -- cannot load "
                    f"'{self.model_id}'. Install requirements + the visual "
                    "pack, or run in EXECUTION_MODE='mock' in the sandbox."
                ) from exc
            try:
                self._model = AutoModel.from_pretrained(self.model_id).to(self.device).eval()
                self._processor = AutoProcessor.from_pretrained(self.model_id)
            except Exception as exc:
                raise SiglipWeightsMissingError(
                    f"could not load '{self.model_id}' ({exc}). No download is "
                    f"attempted (this machine may be offline). Run "
                    f"scripts/download_all.py --packs on the DEV machine "
                    f"(Task 0.13) to populate the shared HF_HOME cache."
                ) from exc
            reported = int(getattr(self._model.config, "projection_dim", self.dim) or self.dim)
            self.dim = reported

    def embed_images(self, images: Sequence[bytes]) -> "np.ndarray":  # pragma: no cover - Phase 8
        self._ensure_model()  # first: converts a missing torch/transformers to
        import torch          # SiglipWeightsMissingError (caught by the store)
        from PIL import Image

        if not images:
            return np.zeros((0, self.dim), dtype="float32")
        pil = [Image.open(io.BytesIO(d)).convert("RGB") for d in images]
        inputs = self._processor(images=pil, return_tensors="pt").to(self.device)
        with torch.no_grad():
            feats = _feature_tensor(self._model.get_image_features(**inputs))
        feats = torch.nn.functional.normalize(feats, dim=-1)
        return feats.cpu().numpy().astype("float32")

    def embed_texts(self, texts: Sequence[str]) -> "np.ndarray":  # pragma: no cover - Phase 8
        self._ensure_model()  # first: converts a missing torch/transformers to
        import torch          # SiglipWeightsMissingError (caught by the store)

        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        inputs = self._processor(
            text=list(texts), padding="max_length", return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            feats = _feature_tensor(self._model.get_text_features(**inputs))
        feats = torch.nn.functional.normalize(feats, dim=-1)
        return feats.cpu().numpy().astype("float32")


def build_siglip_embedder() -> VisualEmbedder:
    """The SigLIP-2 embedder for the current `siglip` component mode. Real →
    google/siglip2 (may raise `SiglipWeightsMissingError`); mock → colour-hash.
    Callers building a store catch the error and degrade to a no-op."""
    if config.component_mode("siglip") == "real":
        log.info("KB SigLIP-2: REAL %s on %s", config.KB_SIGLIP_MODEL, config.KB_SIGLIP_DEVICE)
        return SiglipEmbedder()
    log.info("KB SigLIP-2: MOCK colour-hash (dim=%d)", config.KB_SIGLIP_DIM)
    return MockSiglipEmbedder()


# ---------------------------------------------------------------------------
# The FAISS-backed Retriever
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Retriever:
    """bge-m3 (or mock) embeddings + a persisted FAISS index + a JSON
    metadata sidecar. Thread-safe (single re-entrant lock); every mutation
    writes both the index and the sidecar through to disk atomically.

    `store_index_dir`, `embedder`, and the file paths are injectable so the
    pytest suite runs each test against an isolated temp store.
    """

    def __init__(
        self,
        *,
        index_dir: Optional[Path] = None,
        faiss_path: Optional[Path] = None,
        meta_path: Optional[Path] = None,
        embedder: Optional[Embedder] = None,
    ) -> None:
        self.index_dir = Path(index_dir) if index_dir is not None else config.KB_INDEX_DIR
        self.faiss_path = (
            Path(faiss_path) if faiss_path is not None
            else self.index_dir / config.KB_FAISS_PATH.name
        )
        self.meta_path = (
            Path(meta_path) if meta_path is not None
            else self.index_dir / config.KB_META_PATH.name
        )
        self.embedder = embedder if embedder is not None else build_embedder()
        self.dim = int(self.embedder.dim)
        self._lock = threading.RLock()
        self._index: "faiss.Index" = self._new_index()
        self._meta: Dict[int, dict] = {}   # faiss_id -> chunk record
        self._next_id: int = 0
        self._load_from_disk()

    # -- index construction / persistence ------------------------------------

    def _new_index(self) -> "faiss.Index":
        # IndexFlatIP + normalized vectors == exact cosine similarity;
        # wrapped in IndexIDMap2 so chunks carry stable integer ids we can
        # remove_ids() on delete without renumbering the survivors.
        return faiss.IndexIDMap2(faiss.IndexFlatIP(self.dim))

    def _load_from_disk(self) -> None:
        if not (self.faiss_path.is_file() and self.meta_path.is_file()):
            return
        try:
            sidecar = json.loads(self.meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            log.warning("KB metadata sidecar unreadable (%s) -- starting "
                        "empty", self.meta_path)
            return
        if int(sidecar.get("dim", -1)) != self.dim:
            log.warning(
                "KB index dim %s != current embedder dim %d -- starting empty "
                "(embedder changed between runs)",
                sidecar.get("dim"), self.dim,
            )
            return
        try:
            index = faiss.read_index(str(self.faiss_path))
        except Exception:  # pragma: no cover - corrupt-index guard
            log.warning("KB FAISS index unreadable (%s) -- starting empty",
                        self.faiss_path)
            return
        self._index = index
        self._meta = {int(rec["faiss_id"]): rec for rec in sidecar.get("chunks", [])}
        self._next_id = int(sidecar.get("next_id", 0))
        log.info("KB index loaded: %d chunk(s), next_id=%d",
                 self._index.ntotal, self._next_id)

    def _persist_locked(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        # FAISS index (atomic-ish: write to a temp sibling then replace).
        tmp_index = self.faiss_path.with_suffix(self.faiss_path.suffix + ".tmp")
        faiss.write_index(self._index, str(tmp_index))
        os.replace(tmp_index, self.faiss_path)
        sidecar = {
            "dim": self.dim,
            "embedder": getattr(self.embedder, "name", "unknown"),
            "next_id": self._next_id,
            "chunks": [self._meta[k] for k in sorted(self._meta)],
        }
        tmp_meta = self.meta_path.with_suffix(self.meta_path.suffix + ".tmp")
        tmp_meta.write_text(json.dumps(sidecar, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        os.replace(tmp_meta, self.meta_path)

    # -- mutations -----------------------------------------------------------

    def add_chunks(
        self,
        doc_id: str,
        chunks: Sequence[ChunkInput],
        *,
        source_file: Optional[str] = None,
        media_type: str = "text",
        added_at: Optional[str] = None,
    ) -> List[int]:
        """Embed and index `chunks` under `doc_id`.

        `chunks` may be plain strings or `Chunk` objects (the latter carry
        their own media_type + per-chunk metadata). `source_file` is the
        store-relative path of the original the chunks came from, recorded
        so `query()` hits point back at a servable file. Returns the list
        of assigned faiss ids (empty if there was nothing to add).
        """
        objs, vectors = self.embed_chunks(chunks, media_type=media_type)
        return self.add_embedded(
            doc_id, objs, vectors, source_file=source_file, added_at=added_at,
        )

    def embed_chunks(
        self, chunks: Sequence[ChunkInput], *, media_type: str = "text",
    ) -> Tuple[List[Chunk], Optional["np.ndarray"]]:
        """The slow half of `add_chunks`: normalize and embed, touching no
        index state (so a caller can embed without holding its own lock and
        then decide, under that lock, whether to `add_embedded`; KI-030)."""
        if not chunks:
            return [], None
        objs = [_as_chunk(c, media_type) for c in chunks]
        vectors = self.embedder.embed([c.text for c in objs])
        return objs, np.ascontiguousarray(vectors, dtype="float32")

    def add_embedded(
        self,
        doc_id: str,
        objs: Sequence[Chunk],
        vectors: Optional["np.ndarray"],
        *,
        source_file: Optional[str] = None,
        added_at: Optional[str] = None,
    ) -> List[int]:
        """The fast half of `add_chunks`: index chunks already embedded by
        `embed_chunks`. Returns the assigned faiss ids."""
        if not objs:
            log.info("add_chunks('%s'): no chunks to index", doc_id)
            return []
        stamped = added_at or _now_iso()
        with self._lock:
            ids = list(range(self._next_id, self._next_id + len(objs)))
            self._next_id += len(objs)
            self._index.add_with_ids(vectors, np.array(ids, dtype="int64"))
            for chunk_index, (faiss_id, chunk) in enumerate(zip(ids, objs)):
                self._meta[faiss_id] = {
                    "faiss_id": faiss_id,
                    "doc_id": doc_id,
                    "source_file": source_file,
                    "chunk_index": chunk_index,
                    "chunk_text": chunk.text,
                    "media_type": chunk.media_type,
                    "added_at": stamped,
                    "metadata": chunk.metadata,
                }
            self._persist_locked()
        log.info("add_chunks('%s'): indexed %d chunk(s) (ids %d..%d)",
                 doc_id, len(objs), ids[0], ids[-1])
        return ids

    def remove_doc(self, doc_id: str) -> int:
        """Drop every chunk belonging to `doc_id` from the index and the
        sidecar. Returns the number of chunks removed."""
        with self._lock:
            ids = [fid for fid, rec in self._meta.items() if rec["doc_id"] == doc_id]
            if not ids:
                return 0
            selector = faiss.IDSelectorBatch(np.array(ids, dtype="int64"))
            self._index.remove_ids(selector)
            for fid in ids:
                self._meta.pop(fid, None)
            self._persist_locked()
        log.info("remove_doc('%s'): removed %d chunk(s)", doc_id, len(ids))
        return len(ids)

    def clear(self) -> None:
        """Empty the index and sidecar entirely (the Clear Knowledge Base
        button). Leaves a valid, empty, persisted index behind."""
        with self._lock:
            self._index = self._new_index()
            self._meta.clear()
            self._next_id = 0
            self._persist_locked()
        log.info("KB index cleared")

    # -- queries -------------------------------------------------------------

    def query(self, text: str, k: Optional[int] = None) -> List[dict]:
        """Return the top-`k` chunks most similar to `text`, each as a dict
        with its cosine `score` plus source references (doc id, source
        file, chunk text, media type, timestamps). Empty index → []."""
        top_k = int(k if k is not None else config.KB_DEFAULT_QUERY_K)
        if top_k <= 0:
            return []
        with self._lock:
            total = self._index.ntotal
            if total == 0:
                return []
            vector = self.embedder.embed([text])
            vector = np.ascontiguousarray(vector, dtype="float32")
            scores, ids = self._index.search(vector, min(top_k, total))
            hits: List[dict] = []
            for score, faiss_id in zip(scores[0].tolist(), ids[0].tolist()):
                if faiss_id < 0:  # FAISS pads short result rows with -1
                    continue
                rec = self._meta.get(int(faiss_id))
                if rec is None:
                    continue
                hits.append({
                    "score": float(score),
                    "doc_id": rec["doc_id"],
                    "source_file": rec["source_file"],
                    "chunk_index": rec["chunk_index"],
                    "chunk_text": rec["chunk_text"],
                    "media_type": rec["media_type"],
                    "added_at": rec["added_at"],
                    "metadata": rec.get("metadata", {}),
                })
        return hits

    # -- introspection -------------------------------------------------------

    def doc_ids(self) -> List[str]:
        with self._lock:
            return sorted({rec["doc_id"] for rec in self._meta.values()})

    def chunk_count(self, doc_id: Optional[str] = None) -> int:
        with self._lock:
            if doc_id is None:
                return int(self._index.ntotal)
            return sum(1 for rec in self._meta.values() if rec["doc_id"] == doc_id)

    def stats(self) -> dict:
        with self._lock:
            return {
                "chunks": int(self._index.ntotal),
                "documents": len({rec["doc_id"] for rec in self._meta.values()}),
                "dim": self.dim,
                "embedder": getattr(self.embedder, "name", "unknown"),
            }


# ---------------------------------------------------------------------------
# VisualIndex -- the SECOND FAISS index (optional visual packs, Task 0.13)
# ---------------------------------------------------------------------------


class VisualIndex:
    """A FAISS index over PRECOMPUTED L2-normalized vectors + a JSON sidecar
    -- the storage shared by the SigLIP-2 image index and the ColQwen page
    index. `IndexIDMap2(IndexFlatIP)` gives cosine similarity; `dim` is fixed
    at construction (each pack has its OWN embedding space, hence its own
    file pair). Thread-safe, write-through on every mutation. Mirrors the
    `Retriever`'s persistence but takes vectors directly (the embedder lives
    in the owning store), so an image / page embedding is added as-is."""

    def __init__(
        self,
        *,
        dim: int,
        faiss_path: Path,
        meta_path: Path,
        name: str = "visual",
    ) -> None:
        self.dim = int(dim)
        self.faiss_path = Path(faiss_path)
        self.meta_path = Path(meta_path)
        self.name = name
        self._lock = threading.RLock()
        self._index = faiss.IndexIDMap2(faiss.IndexFlatIP(self.dim))
        self._meta: Dict[int, dict] = {}
        self._next_id = 0
        self._load_from_disk()

    @classmethod
    def open_if_present(
        cls, faiss_path: Path, meta_path: Path, *, name: str = "visual"
    ) -> "Optional[VisualIndex]":
        """Load an existing on-disk visual index using the DIM RECORDED IN ITS
        SIDECAR -- so delete/clear/count can operate without building the
        (possibly ~16GB) embedder. Returns None if no index is on disk."""
        faiss_path, meta_path = Path(faiss_path), Path(meta_path)
        if not (faiss_path.is_file() and meta_path.is_file()):
            return None
        try:
            dim = int(json.loads(meta_path.read_text(encoding="utf-8")).get("dim", 0))
        except (OSError, json.JSONDecodeError, ValueError):
            return None
        if dim <= 0:
            return None
        return cls(dim=dim, faiss_path=faiss_path, meta_path=meta_path, name=name)

    def _load_from_disk(self) -> None:
        if not (self.faiss_path.is_file() and self.meta_path.is_file()):
            return
        try:
            sidecar = json.loads(self.meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            log.warning("visual index '%s' sidecar unreadable -- starting empty",
                        self.name)
            return
        if int(sidecar.get("dim", -1)) != self.dim:
            log.warning("visual index '%s' dim %s != %d -- starting empty",
                        self.name, sidecar.get("dim"), self.dim)
            return
        try:
            self._index = faiss.read_index(str(self.faiss_path))
        except Exception:  # pragma: no cover - corrupt-index guard
            log.warning("visual index '%s' unreadable -- starting empty", self.name)
            return
        self._meta = {int(rec["faiss_id"]): rec for rec in sidecar.get("records", [])}
        self._next_id = int(sidecar.get("next_id", 0))
        log.info("visual index '%s' loaded: %d vector(s)", self.name, self._index.ntotal)

    def _persist_locked(self) -> None:
        self.faiss_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_index = self.faiss_path.with_suffix(self.faiss_path.suffix + ".tmp")
        faiss.write_index(self._index, str(tmp_index))
        os.replace(tmp_index, self.faiss_path)
        sidecar = {
            "dim": self.dim,
            "name": self.name,
            "next_id": self._next_id,
            "records": [self._meta[k] for k in sorted(self._meta)],
        }
        tmp_meta = self.meta_path.with_suffix(self.meta_path.suffix + ".tmp")
        tmp_meta.write_text(json.dumps(sidecar, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        os.replace(tmp_meta, self.meta_path)

    def add(self, vectors: "np.ndarray", records: Sequence[dict]) -> List[int]:
        """Add rows of `vectors` with their `records` (each a full hit dict
        minus the assigned id). Returns the assigned faiss ids."""
        vectors = np.ascontiguousarray(vectors, dtype="float32")
        if vectors.shape[0] == 0:
            return []
        with self._lock:
            ids = list(range(self._next_id, self._next_id + len(records)))
            self._next_id += len(records)
            self._index.add_with_ids(vectors, np.array(ids, dtype="int64"))
            for faiss_id, record in zip(ids, records):
                stored = dict(record)
                stored["faiss_id"] = faiss_id
                self._meta[faiss_id] = stored
            self._persist_locked()
        return ids

    def search(self, vector: "np.ndarray", k: int) -> List[dict]:
        """Top-`k` records for a single query `vector`, each a copy of the
        stored record with a cosine `score`. Empty index → []."""
        if k <= 0:
            return []
        vector = np.ascontiguousarray(vector, dtype="float32")
        with self._lock:
            total = self._index.ntotal
            if total == 0:
                return []
            scores, ids = self._index.search(vector, min(k, total))
            hits: List[dict] = []
            for score, faiss_id in zip(scores[0].tolist(), ids[0].tolist()):
                if faiss_id < 0:
                    continue
                rec = self._meta.get(int(faiss_id))
                if rec is None:
                    continue
                hit = {key: value for key, value in rec.items() if key != "faiss_id"}
                hit["score"] = float(score)
                hits.append(hit)
        return hits

    def remove_doc(self, doc_id: str) -> int:
        with self._lock:
            ids = [fid for fid, rec in self._meta.items() if rec.get("doc_id") == doc_id]
            if not ids:
                return 0
            self._index.remove_ids(faiss.IDSelectorBatch(np.array(ids, dtype="int64")))
            for fid in ids:
                self._meta.pop(fid, None)
            self._persist_locked()
        return len(ids)

    def clear(self) -> None:
        with self._lock:
            self._index = faiss.IndexIDMap2(faiss.IndexFlatIP(self.dim))
            self._meta.clear()
            self._next_id = 0
            self._persist_locked()

    def count(self, doc_id: Optional[str] = None) -> int:
        with self._lock:
            if doc_id is None:
                return int(self._index.ntotal)
            return sum(1 for rec in self._meta.values() if rec.get("doc_id") == doc_id)


# ---------------------------------------------------------------------------
# SiglipVisualStore -- the SigLIP-2 image index (optional pack, Task 0.13)
# ---------------------------------------------------------------------------


class SiglipVisualStore:
    """The SigLIP-2 visual pack: embeds images/keyframes into a second FAISS
    index at ingest, and answers a text query from that index at retrieval.

    **Degrades to a clean no-op** when the flag is OFF (default) OR the real
    weights are absent: `available` is False, `index_image`/`index_images`
    do nothing, and `query_text` returns []. The embedder and the index are
    both built lazily (only the first time an ENABLED store is actually used),
    so a disabled pack never touches disk or loads a model.
    """

    def __init__(
        self,
        *,
        index_dir: Optional[Path] = None,
        faiss_path: Optional[Path] = None,
        meta_path: Optional[Path] = None,
        embedder: Optional[VisualEmbedder] = None,
        enabled: Optional[bool] = None,
    ) -> None:
        # None -> follow config.KB_SIGLIP_ENABLED DYNAMICALLY (so an env/runtime
        # flip is seen without rebuilding the singleton); an explicit bool
        # overrides (tests inject an enabled store without touching config).
        self._enabled_override = enabled
        index_dir = Path(index_dir) if index_dir is not None else config.KB_INDEX_DIR
        self.faiss_path = (
            Path(faiss_path) if faiss_path is not None
            else index_dir / config.KB_SIGLIP_FAISS_PATH.name
        )
        self.meta_path = (
            Path(meta_path) if meta_path is not None
            else index_dir / config.KB_SIGLIP_META_PATH.name
        )
        self._embedder = embedder
        self._embedder_failed = False
        self._index: Optional[VisualIndex] = None
        self._lock = threading.RLock()

    @property
    def enabled_flag(self) -> bool:
        if self._enabled_override is not None:
            return self._enabled_override
        return config.KB_SIGLIP_ENABLED

    # -- lazy embedder / index (only built for an ENABLED, USED store) -------

    def _ensure_embedder(self) -> Optional[VisualEmbedder]:
        if self._embedder_failed:
            return None
        if self._embedder is not None:
            return self._embedder
        try:
            self._embedder = build_siglip_embedder()
        except SiglipWeightsMissingError as exc:
            log.warning("SigLIP-2 pack ON but weights unavailable (%s) -- visual "
                        "image search disabled (no-op)", exc)
            self._embedder_failed = True
            return None
        return self._embedder

    def _mark_failed(self, exc: Exception) -> None:
        """A real-mode embed failed (weights load lazily, so the failure can
        only surface at first use) -- disable the pack from here on (no-op)."""
        self._embedder_failed = True
        log.warning("SigLIP-2 weights unavailable at use (%s) -- visual image "
                    "search disabled (no-op)", exc)

    def _ensure_index(self) -> Optional[VisualIndex]:
        embedder = self._ensure_embedder()
        if embedder is None:
            return None
        if self._index is None:
            self._index = VisualIndex(
                dim=int(embedder.dim), faiss_path=self.faiss_path,
                meta_path=self.meta_path, name="siglip",
            )
        return self._index

    @property
    def available(self) -> bool:
        """True only when the pack is ENABLED and an embedder is usable."""
        return self.enabled_flag and self._ensure_embedder() is not None

    # -- ingest --------------------------------------------------------------

    def index_images(self, doc_id: str, items: Sequence[dict]) -> int:
        """Visually index a batch of images for `doc_id`. Each item is a dict
        with `image_bytes` + the hit fields to store (`source_file`,
        `media_type`, `chunk_text`, `chunk_index`, `metadata`). No-op unless
        available. Returns the number of images indexed."""
        if not self.available or not items:
            return 0
        with self._lock:
            index = self._ensure_index()
            if index is None:
                return 0
            embedder = self._ensure_embedder()
            try:
                vectors = embedder.embed_images([it["image_bytes"] for it in items])
            except SiglipWeightsMissingError as exc:
                self._mark_failed(exc)
                return 0
            stamped = _now_iso()
            records = []
            for item in items:
                meta = dict(item.get("metadata") or {})
                meta["retrieval_source"] = "siglip-visual"
                records.append({
                    "doc_id": doc_id,
                    "source_file": item.get("source_file"),
                    "chunk_index": int(item.get("chunk_index", 0)),
                    "chunk_text": item.get("chunk_text", ""),
                    "media_type": item.get("media_type", "image"),
                    "added_at": item.get("added_at") or stamped,
                    "metadata": meta,
                })
            index.add(vectors, records)
        log.info("SigLIP-2: visually indexed %d image(s) for doc %s", len(items), doc_id)
        return len(items)

    def index_image(self, doc_id: str, image_bytes: bytes, **fields) -> int:
        """Convenience single-image wrapper over `index_images`."""
        return self.index_images(doc_id, [{"image_bytes": image_bytes, **fields}])

    # -- query ---------------------------------------------------------------

    def query_text(self, text: str, k: Optional[int] = None) -> List[dict]:
        """Retrieve images/keyframes whose VISUAL embedding matches `text`
        (SigLIP text encoder -> image index). No-op ([]) unless available."""
        if not self.available:
            return []
        top_k = int(k if k is not None else config.KB_VISUAL_QUERY_K)
        with self._lock:
            index = self._ensure_index()
            if index is None or index.count() == 0:
                return []
            try:
                vector = self._ensure_embedder().embed_texts([text])
            except SiglipWeightsMissingError as exc:
                self._mark_failed(exc)
                return []
            hits = index.search(vector, top_k)
        for hit in hits:
            hit.setdefault("metadata", {})
            hit["metadata"]["visual_score"] = hit["score"]
            hit["metadata"]["retrieval_source"] = "siglip-visual"
        return hits

    # -- maintenance (loads the on-disk index WITHOUT the embedder) ----------

    def _index_for_maintenance(self) -> Optional[VisualIndex]:
        if self._index is None:
            self._index = VisualIndex.open_if_present(
                self.faiss_path, self.meta_path, name="siglip"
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
# Query blend -- fuse text + visual hits by rank (Reciprocal Rank Fusion)
# ---------------------------------------------------------------------------


def blend_hits(
    text_hits: Sequence[dict],
    visual_hit_lists: Sequence[Tuple[str, Sequence[dict]]],
    *,
    k: Optional[int] = None,
) -> List[dict]:
    """Fuse the bge-m3 text hits with the visual-pack hit lists into one
    ranked top-`k`, using Reciprocal Rank Fusion (scale-free -- text cosine
    and visual cosine live on different scales, so we fuse by RANK, not raw
    score). A hit at 0-based rank `r` in any list contributes
    ``1/(KB_BLEND_RRF_K + r + 1)``; contributions across lists add. The fused
    `score` replaces the per-list score (it orders hits; at most ~0.02 per
    channel, so never compare it to a cosine floor). `cosine` keeps the text
    channel's bge-m3 cosine -- the value relevance floors compare against --
    and is None when only a visual pack surfaced the hit (whose own channel
    score is in `metadata.visual_score`; KI-032). `metadata.retrieval_sources`
    records which channels surfaced the hit. Deduped by
    ``(doc_id, media_type, chunk_index)`` so a text chunk and a visual hit
    are distinct while the same item found in two channels merges.

    With `visual_hit_lists` empty this is a stable pass-through of
    `text_hits` (top-k, order preserved) -- so blending is a no-op when both
    packs are off."""
    top_k = int(k if k is not None else config.KB_DEFAULT_QUERY_K)
    if top_k <= 0:
        return []
    rrf_k = max(1, int(config.KB_BLEND_RRF_K))
    fused: Dict[tuple, dict] = {}
    order: List[tuple] = []

    def consume(hits: Sequence[dict], source: str) -> None:
        for rank, hit in enumerate(hits):
            key = (hit.get("doc_id"), hit.get("media_type"), hit.get("chunk_index"))
            entry = fused.get(key)
            if entry is None:
                copy = dict(hit)
                copy["metadata"] = dict(copy.get("metadata") or {})
                entry = {"hit": copy, "rrf": 0.0, "sources": []}
                fused[key] = entry
                order.append(key)
            entry["rrf"] += 1.0 / (rrf_k + rank + 1)
            if source == "text" and entry.get("cosine") is None:
                entry["cosine"] = float(hit.get("score", 0.0))
            if source not in entry["sources"]:
                entry["sources"].append(source)

    consume(text_hits, "text")
    for source, hits in visual_hit_lists:
        consume(hits, source)

    # Sort by fused score desc; ties keep first-seen order (text before visual).
    ranked = sorted(order, key=lambda key: fused[key]["rrf"], reverse=True)
    out: List[dict] = []
    for key in ranked[:top_k]:
        entry = fused[key]
        hit = entry["hit"]
        hit["score"] = round(entry["rrf"], 6)
        hit["cosine"] = entry.get("cosine")
        hit["metadata"]["retrieval_sources"] = entry["sources"]
        out.append(hit)
    return out


# ---------------------------------------------------------------------------
# Module-level singleton -- what kb_service.py talks to
# ---------------------------------------------------------------------------

_retriever: Optional[Retriever] = None
_retriever_guard = threading.Lock()


def get_retriever() -> Retriever:
    """The app-wide Retriever (created lazily against the default store).
    Rebuilt after a store wipe via `reset()`."""
    global _retriever
    with _retriever_guard:
        if _retriever is None:
            _retriever = Retriever()
        return _retriever


def reset() -> None:
    """Drop the cached Retriever so the next `get_retriever()` rebuilds it
    from the (freshly wiped) store on disk. Called by lifecycle.wipe_store()."""
    global _retriever
    with _retriever_guard:
        _retriever = None


# The SigLIP-2 visual store singleton (optional pack, Task 0.13). Built lazily
# against the default store; rebuilt after a store wipe via reset_siglip_store().
_siglip_store: Optional[SiglipVisualStore] = None
_siglip_guard = threading.Lock()


def get_siglip_store() -> SiglipVisualStore:
    """The app-wide SigLIP-2 visual store. Cheap to construct even when the
    pack is OFF (the embedder + index are built lazily only when used)."""
    global _siglip_store
    with _siglip_guard:
        if _siglip_store is None:
            _siglip_store = SiglipVisualStore()
        return _siglip_store


def reset_siglip_store() -> None:
    """Drop the cached SigLIP store so the next `get_siglip_store()` rebuilds
    it from the (freshly wiped) store on disk. Called by lifecycle.wipe_store()."""
    global _siglip_store
    with _siglip_guard:
        _siglip_store = None
