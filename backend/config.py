"""OFFLINE AI — central configuration.

Single source of truth for filesystem paths, the offline-runtime environment
switches, the sandbox execution-mode switches, and the "One Model & Format
Rule" model table. See `01_PROJECT_DESIGN.md` ("Project Folder Structure",
"The One Model & Format Rule") and `dev_phases/01_SANDBOX_WORKFLOW.md` (§2).

This module has ZERO third-party dependencies by design — it must import
cleanly (`python -c "import backend.config"`) before the virtual environment
or any package from requirements.txt exists, and every other backend module
imports it first.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Filesystem paths
# ---------------------------------------------------------------------------
# Every path the project needs, resolved once, relative to the repo root.
# Nothing here touches the filesystem (no mkdir, no existence checks) — the
# directories that are gitignored (env/, wheelhouse/, hf_home/, models_gguf/,
# engines/) are created by the packaging/download scripts (Task 0.12), not by
# importing this module.

BASE_DIR: Path = Path(__file__).resolve().parent.parent

# Top-level, mostly-gitignored runtime/packaging directories.
ENV_DIR: Path = BASE_DIR / "env"
WHEELHOUSE_DIR: Path = BASE_DIR / "wheelhouse"
HF_HOME_DIR: Path = BASE_DIR / "hf_home"
MODELS_GGUF_DIR: Path = BASE_DIR / "models_gguf"

# External engines (both gitignored — installed by the packaging pipeline).
ENGINES_DIR: Path = BASE_DIR / "engines"
COMFYUI_DIR: Path = ENGINES_DIR / "comfyui"
LLAMA_CPP_DIR: Path = ENGINES_DIR / "llama_cpp"
# Platform-aware binary name: the Windows release ships `llama-server.exe`;
# a Linux build (see docs/INSTALL_LINUX.md) produces a bare `llama-server`.
# OFFLINE_AI_LLAMA_SERVER_EXE points at a binary anywhere else on disk.
LLAMA_SERVER_EXE: Path = Path(
    os.environ.get(
        "OFFLINE_AI_LLAMA_SERVER_EXE",
        str(LLAMA_CPP_DIR / ("llama-server.exe" if os.name == "nt" else "llama-server")),
    )
)

# The VLM's two GGUF files (backbone + vision projector) live together in
# models_gguf/ per "The One Model & Format Rule".
VLM_BACKBONE_PATH: Path = MODELS_GGUF_DIR / "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"
VLM_MMPROJ_PATH: Path = MODELS_GGUF_DIR / "Qwen2.5-VL-7B-Instruct-mmproj-f16.gguf"

# The Wan2.2 diffusion GGUF lives where the recipes' UnetLoaderGGUF loads it from:
# ComfyUI's models/unet/, which `scripts/download_comfy_models.py --group video`
# fills. The staging sweep's and Video Studio's capability gates probe it here
# (KI-124: they probed models_gguf/wan2.2-ti2v-5b-gguf-q8/, which nothing fills,
# so both stayed "not installed" on a machine that had Wan).
WAN22_VIDEO_GGUF_DIR: Path = Path(
    os.environ.get(
        "OFFLINE_AI_WAN22_VIDEO_GGUF_DIR", str(COMFYUI_DIR / "ComfyUI" / "models" / "unet")
    )
)

# Application code.
BACKEND_DIR: Path = BASE_DIR / "backend"
PRODUCTS_DIR: Path = BACKEND_DIR / "products"
KNOWLEDGE_BASE_DIR: Path = BACKEND_DIR / "knowledge_base"

# The shared Knowledge Base store (Task 0.9). Everything under KB_STORE_DIR is
# runtime-only and wiped on every server start AND stop (lifecycle.py); the
# committed store/README.md is the only tracked content and is preserved by
# the wipe. Layout:
#   store/index/kb.faiss      FAISS index (bge-m3 embeddings; IndexIDMap2)
#   store/index/kb_meta.json  per-chunk metadata sidecar (doc id, source
#                             file, chunk text, media type, timestamps)
#   store/index/kb_docs.json  per-document manifest (original file registry)
#   store/originals/<doc_id>/<file>   the original uploaded files, served
#                             back strictly from inside store/ (file_server.py)
KB_STORE_DIR: Path = KNOWLEDGE_BASE_DIR / "store"
KB_INDEX_DIR: Path = KB_STORE_DIR / "index"
KB_ORIGINALS_DIR: Path = KB_STORE_DIR / "originals"
KB_FAISS_PATH: Path = KB_INDEX_DIR / "kb.faiss"
KB_META_PATH: Path = KB_INDEX_DIR / "kb_meta.json"
KB_DOCS_PATH: Path = KB_INDEX_DIR / "kb_docs.json"

# bge-m3 produces 1024-dim embeddings; the sandbox mock embedder matches this
# dimension so the FAISS index geometry is identical in mock and real mode
# (dev_phases/01_SANDBOX_WORKFLOW.md §2 — the FAISS plumbing runs for real).
KB_EMBEDDING_DIM: int = int(os.environ.get("OFFLINE_AI_KB_EMBEDDING_DIM", 1024))

# Default number of chunks a KB query returns when the caller doesn't say.
KB_DEFAULT_QUERY_K: int = int(os.environ.get("OFFLINE_AI_KB_DEFAULT_QUERY_K", 5))

# Plain-text chunker sizing (Task 0.9 ingests .txt only; Task 0.10 adds the
# rest behind the same pluggable interface). Character-based so it needs no
# tokenizer; ~800 chars ≈ a few hundred tokens, with a small overlap so a
# fact split across a chunk boundary is still retrievable.
KB_CHUNK_CHARS: int = int(os.environ.get("OFFLINE_AI_KB_CHUNK_CHARS", 800))
KB_CHUNK_OVERLAP_CHARS: int = int(
    os.environ.get("OFFLINE_AI_KB_CHUNK_OVERLAP_CHARS", 100)
)

# Task 0.10 document chunking is sized in *tokens* ("~500 tokens with
# overlap"), converted to a character budget via a rough chars-per-token
# factor so it needs no tokenizer dependency (same trick as the session
# token estimator). 500 tokens x ~4 chars ~= 2000 chars/chunk, with a ~64-
# token overlap so a fact spanning a chunk boundary stays retrievable.
KB_CHARS_PER_TOKEN: int = int(os.environ.get("OFFLINE_AI_KB_CHARS_PER_TOKEN", 4))
KB_CHUNK_TOKENS: int = int(os.environ.get("OFFLINE_AI_KB_CHUNK_TOKENS", 500))
KB_CHUNK_OVERLAP_TOKENS: int = int(
    os.environ.get("OFFLINE_AI_KB_CHUNK_OVERLAP_TOKENS", 64)
)


# ---------------------------------------------------------------------------
# 1b. Multi-modal Knowledge Base ingestion (Task 0.10)
# ---------------------------------------------------------------------------
# Consumed by `backend/knowledge_base/ingest.py` -- the caption-and-index
# pipeline (01_PROJECT_DESIGN.md §8.2): documents parsed+chunked, images
# VLM-captioned, videos keyframed+captioned and audio transcribed with
# faster-whisper, audio transcribed. Whisper and the VLM are driven through
# the Model Manager; every constant is env-overridable so Phase 8 tuning
# never edits code.

# The Model-Manager product id every KB ingest acquires models under. All
# ingestion shares one id so the VLM (captions) and whisper (transcripts)
# can co-reside for a video without the one-product-at-a-time rule unloading
# one to load the other (whisper is small -- ~2.5GB alongside the ~6GB VLM).
KB_INGEST_PRODUCT_ID: str = os.environ.get(
    "OFFLINE_AI_KB_INGEST_PRODUCT_ID", "knowledge_base"
)
# The MODEL_TABLE keys the ingest pipeline acquires (VLM for captioning,
# whisper for transcription).
KB_VLM_KEY: str = "vlm"
KB_STT_KEY: str = "stt"

# Background ingestion runs off the request thread in a small pool so
# `POST /api/kb/add` returns immediately and the frontend polls
# `GET /api/kb/status/{doc_id}` (Task 0.11). Conservative default -- KB
# ingestion is heavy (whisper/VLM) and the Model Manager serializes model
# access anyway.
KB_INGEST_MAX_WORKERS: int = int(
    os.environ.get("OFFLINE_AI_KB_INGEST_MAX_WORKERS", 2)
)

# Video keyframes: sample one frame every N seconds, capped at a maximum so
# a long clip can't explode into thousands of captions (and stays within
# the VLM memory guard's per-prompt image budget -- each frame is captioned
# on its own). Conservative for the 16GB card.
KB_VIDEO_KEYFRAME_INTERVAL_S: float = float(
    os.environ.get("OFFLINE_AI_KB_VIDEO_KEYFRAME_INTERVAL_S", 5.0)
)
KB_VIDEO_MAX_KEYFRAMES: int = int(
    os.environ.get("OFFLINE_AI_KB_VIDEO_MAX_KEYFRAMES", 12)
)

# The captioning prompt handed to the VLM for each image/keyframe, and the
# generation ceiling for a caption (captions feed the text index, so they
# want to be descriptive but bounded).
KB_CAPTION_PROMPT: str = os.environ.get(
    "OFFLINE_AI_KB_CAPTION_PROMPT",
    "Describe this image in detail for a search index. Mention the main "
    "subjects, notable objects, colours, text, and setting. Be concise and "
    "factual.",
)
KB_CAPTION_MAX_TOKENS: int = int(
    os.environ.get("OFFLINE_AI_KB_CAPTION_MAX_TOKENS", 256)
)

# faster-whisper (Systran/faster-whisper-large-v3, MODEL_TABLE key "stt").
# device="auto" lets faster-whisper pick CUDA when present and fall back to
# CPU. compute_type="default" lets it choose (float16 on GPU, int8 on CPU).
# Never downloaded at runtime -- loaded from the shared HF_HOME cache
# offline (scripts/download_all.py, Task 0.12).
KB_WHISPER_MODEL: str = os.environ.get("OFFLINE_AI_KB_WHISPER_MODEL", "large-v3")
KB_WHISPER_DEVICE: str = os.environ.get("OFFLINE_AI_KB_WHISPER_DEVICE", "auto")
KB_WHISPER_COMPUTE_TYPE: str = os.environ.get(
    "OFFLINE_AI_KB_WHISPER_COMPUTE_TYPE", "default"
)

# Mock transcriber (sandbox) segment length: it fabricates one deterministic
# timestamped segment per this many seconds of (probed or estimated)
# duration so the timecode plumbing runs for real without audio decoding.
KB_MOCK_SEGMENT_S: float = float(
    os.environ.get("OFFLINE_AI_KB_MOCK_SEGMENT_S", 4.0)
)
# Fallback duration (seconds) the mock transcriber / synthetic keyframer use
# when a media file's real duration cannot be probed in the sandbox.
KB_MOCK_MEDIA_DURATION_S: float = float(
    os.environ.get("OFFLINE_AI_KB_MOCK_MEDIA_DURATION_S", 12.0)
)

# Optional artificial per-stage pause the MOCK captioner/transcriber take so
# a sandbox ingest actually shows progress advancing through captioning/
# transcription (real captioning/transcription is naturally slow). 0 = no
# pause -- the pytest suite leaves it at 0 to keep runs instant; the Task
# 0.10 acceptance script sets it (via OFFLINE_AI_KB_MOCK_INGEST_STAGE_DELAY_S)
# for a visible demo. Ignored entirely in real mode (mirrors the VLM's
# MOCK_STREAM_TOKEN_DELAY_S). Read dynamically so a caller can override it.
KB_MOCK_INGEST_STAGE_DELAY_S: float = float(
    os.environ.get("OFFLINE_AI_KB_MOCK_INGEST_STAGE_DELAY_S", 0.0)
)

# ---------------------------------------------------------------------------
# 1c. Optional Knowledge Base visual packs (Task 0.13)
# ---------------------------------------------------------------------------
# `01_PROJECT_DESIGN.md` §8.3 "Using SigLIP-2 AND ColQwen2.5". Two OPTIONAL
# upgrades to the KB, BOTH default OFF -- the caption-and-index pipeline
# (VLM captions -> bge-m3 index) already does multi-modal RAG with no extra
# models, so the KB must work fully with these flags off or the weights
# absent (both degrade to a clean no-op):
#
#  * SigLIP-2 -- co-resident, always usable. Small (CPU or a sliver of VRAM),
#    so it runs ALONGSIDE the VLM. At ingest each image/keyframe is also
#    embedded VISUALLY into a SECOND FAISS index; at query time visual hits
#    are blended with the bge-m3 text hits, so images become findable by how
#    they LOOK, not only by their caption words.
#  * ColQwen2.5 -- an ingestion-time LOAD-SWAP. It is ~16GB and cannot sit in
#    VRAM next to the VLM, so a "visual PDF" ingest asks the Model Manager to
#    unload the VLM -> load ColQwen -> index each page as an image -> unload
#    ColQwen -> reload nothing (the VLM lazy-reloads on next use). Page hits
#    merge into KB queries. Captures charts/tables/layout that text parsing
#    loses.
#
# Turn either on with its OFFLINE_AI_* env var (or set the flag True on the
# production machine). Weights are fetched by `scripts/download_all.py
# --packs` (Task 0.13) into the shared HF_HOME cache; missing weights with
# the flag ON still degrade to a no-op (a logged warning, not a crash).


def _env_flag(name: str, default: bool = False) -> bool:
    """Parse an on/off env var. Accepts 1/true/yes/on (any case) as True."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


# The two master feature flags (both OFF by default).
KB_SIGLIP_ENABLED: bool = _env_flag("OFFLINE_AI_KB_SIGLIP_ENABLED", False)
KB_COLQWEN_ENABLED: bool = _env_flag("OFFLINE_AI_KB_COLQWEN_ENABLED", False)

# MODEL_TABLE keys for the two packs (see section 6).
KB_SIGLIP_KEY: str = "siglip"
KB_COLQWEN_KEY: str = "colqwen"

# --- SigLIP-2 (visual image/keyframe embeddings) ---------------------------
# A compact SigLIP-2 checkpoint; runs on CPU by default so it truly
# co-resides with the VLM. The real embedder reports its own projection dim;
# KB_SIGLIP_DIM only sizes the deterministic sandbox mock's FAISS geometry.
KB_SIGLIP_MODEL: str = os.environ.get(
    "OFFLINE_AI_KB_SIGLIP_MODEL", "google/siglip2-base-patch16-224"
)
KB_SIGLIP_DEVICE: str = os.environ.get("OFFLINE_AI_KB_SIGLIP_DEVICE", "cpu")
KB_SIGLIP_DIM: int = int(os.environ.get("OFFLINE_AI_KB_SIGLIP_DIM", 768))

# --- ColQwen2.5 (page-as-image visual-PDF indexing via a load-swap) --------
KB_COLQWEN_MODEL: str = os.environ.get(
    "OFFLINE_AI_KB_COLQWEN_MODEL", "vidore/colqwen2.5-v0.2"
)
KB_COLQWEN_DEVICE: str = os.environ.get("OFFLINE_AI_KB_COLQWEN_DEVICE", "auto")
# ColQwen is a ColBERT-style late-interaction model (many 128-d vectors per
# page). The sandbox mock indexes a single pooled 128-d vector per page so
# the FAISS plumbing runs for real; real multi-vector MaxSim is Phase 8.
KB_COLQWEN_DIM: int = int(os.environ.get("OFFLINE_AI_KB_COLQWEN_DIM", 128))
# The distinct Model-Manager product id the visual-PDF swap acquires ColQwen
# under. It MUST differ from KB_INGEST_PRODUCT_ID so acquiring ColQwen trips
# the one-product-at-a-time rule and unloads the VLM first (the swap the task
# asks us to prove). The VLM then lazy-reloads on next use.
KB_COLQWEN_PRODUCT_ID: str = os.environ.get(
    "OFFLINE_AI_KB_COLQWEN_PRODUCT_ID", "knowledge_base_visual_pdf"
)
# Cap pages indexed per PDF so a huge document can't explode the page index.
KB_COLQWEN_MAX_PAGES: int = int(os.environ.get("OFFLINE_AI_KB_COLQWEN_MAX_PAGES", 50))

# --- The two second FAISS indexes (live in the same store/index/ dir, so
# the lifecycle wipe clears them with everything else). ---------------------
KB_SIGLIP_FAISS_PATH: Path = KB_INDEX_DIR / "kb_siglip.faiss"
KB_SIGLIP_META_PATH: Path = KB_INDEX_DIR / "kb_siglip_meta.json"
KB_COLQWEN_FAISS_PATH: Path = KB_INDEX_DIR / "kb_colqwen.faiss"
KB_COLQWEN_META_PATH: Path = KB_INDEX_DIR / "kb_colqwen_meta.json"

# --- Query blend (Reciprocal Rank Fusion) ----------------------------------
# Text (bge-m3) and visual (SigLIP / ColQwen) scores live on different
# scales, so their hit lists are fused by RANK, not raw score. RRF: a hit at
# rank r contributes 1/(KB_BLEND_RRF_K + r) from each list it appears in.
# Scale-free and robust; KB_VISUAL_QUERY_K caps how many visual hits each
# pack contributes before fusion.
KB_VISUAL_QUERY_K: int = int(os.environ.get("OFFLINE_AI_KB_VISUAL_QUERY_K", 10))
KB_BLEND_RRF_K: int = int(os.environ.get("OFFLINE_AI_KB_BLEND_RRF_K", 60))


# Static frontend (no build step — served directly by FastAPI).
FRONTEND_DIR: Path = BASE_DIR / "frontend"
FRONTEND_PAGES_DIR: Path = FRONTEND_DIR / "pages"
FRONTEND_CSS_DIR: Path = FRONTEND_DIR / "css"
FRONTEND_JS_DIR: Path = FRONTEND_DIR / "js"

# Dev mode (`./start_offline_ai.sh --dev`): uvicorn restarts the backend when a
# file under backend/ changes, open pages reload themselves when the frontend
# changes or the backend restarts (CSS is swapped in place), and ComfyUI is
# kept running across those restarts (its VRAM is freed on each one; the next
# backend adopts the process through COMFY_PID_FILE). Off by default: a normal
# launch behaves exactly as before. See backend/dev_mode.py.
DEV_RELOAD: bool = _env_flag("OFFLINE_AI_DEV_RELOAD", False)
# How often an open page asks whether something changed (milliseconds).
DEV_RELOAD_POLL_MS: int = int(os.environ.get("OFFLINE_AI_DEV_RELOAD_POLL_MS", 1000))

# Packaging / verification scripts and generated docs.
SCRIPTS_DIR: Path = BASE_DIR / "scripts"
DOCS_DIR: Path = BASE_DIR / "docs"
DEV_PHASES_DIR: Path = BASE_DIR / "dev_phases"
DEFERRED_VERIFICATION_LEDGER: Path = DOCS_DIR / "DEFERRED_VERIFICATION.md"

# Design documents (repo root).
PROJECT_DESIGN_DOC: Path = BASE_DIR / "01_PROJECT_DESIGN.md"
DEVELOPMENT_PLAN_DOC: Path = BASE_DIR / "02_DEVELOPMENT_PLAN.md"

# Launcher.
START_SCRIPT: Path = BASE_DIR / "start_offline_ai.bat"


# ---------------------------------------------------------------------------
# 2. Offline runtime environment switches
# ---------------------------------------------------------------------------
# Rule #1 of the project: "Fully offline in production. No network access;
# everything installed without the internet; nothing 'phones home.'"
# These are the exact switches named in `01_PROJECT_DESIGN.md`
# ("How to Install and Run the Project on the Production Computer").
#
# NOTE for scripts/download_all.py (Task 0.12): that script runs on the
# *dev* machine and needs real internet access to fetch model weights. It
# must NOT import backend.config before it has finished downloading (or it
# should explicitly override HF_HUB_OFFLINE=0 first) — importing this module
# anywhere else in the app is exactly what should force offline mode.

def set_offline_env() -> None:
    """Force the offline switches into os.environ. Called at import time."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(HF_HOME_DIR)
    # Quiets a common HF/tokenizers fork warning; has no effect on offline-ness.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


# ---------------------------------------------------------------------------
# 3. Sandbox execution-mode switches
# ---------------------------------------------------------------------------
# `dev_phases/01_SANDBOX_WORKFLOW.md` §2. Global default plus per-component
# overrides. Every engine wrapper built in later tasks (vlm.py, comfy
# driver, whisper/tts/rvc/music/triposr loaders, the bge-m3 embedder) reads
# its own mode via `component_mode(name)` instead of touching these dicts
# directly, so callers never care whether a mode came from the override or
# the global default.
#
# EXECUTION_MODE can be overridden with the OFFLINE_AI_EXECUTION_MODE env
# var (e.g. set to "real" on the production machine in Phase 8) without
# editing code.

EXECUTION_MODE: str = os.environ.get("OFFLINE_AI_EXECUTION_MODE", "mock")

COMPONENT_MODE: dict[str, str] = {
    "vlm": "mock",
    "comfy": "mock",
    "whisper": "mock",
    "tts": "mock",
    "rvc": "mock",
    "music": "mock",
    "triposr": "mock",
    "embeddings": "mock",
    # Optional Knowledge-Base visual packs (Task 0.13, both feature-flagged
    # OFF by default -- see section 1c). SigLIP-2 gives images a visual
    # embedding; ColQwen2.5 indexes visually-dense PDF pages as images.
    "siglip": "mock",
    "colqwen": "mock",
    # Try-On mask/densepose prep (Task 2.6, backend/products/image_studio/
    # tryon_prep.py). The automatic clothing-region agnostic mask the CatVTON-Flux
    # workflow expects: the REAL path runs the SCHP human-parsing + DensePose
    # agnostic-mask recipe (tryon_mask.json) via the ComfyUI driver; the MOCK path
    # builds a deterministic geometric mask (pure Pillow) so the masking, the
    # manual-brush fallback, and the whole try-on flow run end to end in the
    # sandbox. Flipped to 'real' with the rest of the image stack in Phase 8.
    "tryon_mask": "mock",
    # Custom-Subject LoRA training (Task 2.7, backend/products/image_studio/
    # subject_train.py). The REAL path launches FluxGym's kohya sd-scripts
    # trainer (engines/fluxgym/) as a subprocess in its low-VRAM 16GB profile
    # against the fp8 base; the MOCK path launches scripts/mock_fluxgym.py --
    # a REAL subprocess that emits FluxGym/kohya-shaped log lines and writes a
    # valid (tiny) .safetensors -- so the orchestration, progress/loss parsing,
    # exclusive-GPU lock, and LoRA-store plumbing all run for real in the
    # sandbox (dev_phases/01_SANDBOX_WORKFLOW.md §5 "Training tasks").
    "fluxgym": "mock",
    # Virtual Staging structure extraction (Task 3.1, backend/products/
    # image_studio/virtual_staging/structure.py). The control maps that keep a
    # staged room's geometry locked: an MLSD/lineart map (walls/windows/door
    # frames, for MistoLine Flux) and a depth map (for ControlNet Union Pro 2.0
    # depth). The REAL path runs the controlnet_aux preprocessors (MLSD /
    # Depth-Anything-V2) through the ComfyUI driver (structure_lines.json /
    # structure_depth.json -- base-independent, no Flux checkpoint loaded); the
    # MOCK path produces genuinely-usable representative maps with pure Pillow
    # (edge-detected lines; a smooth luminance/gradient depth proxy) derived from
    # the actual photo, so the caching, the debug endpoint, and the UI structure
    # preview all run end to end in the sandbox. Flipped to 'real' with the rest
    # of the image stack in Phase 8 (docs/DEFERRED_VERIFICATION.md).
    "structure": "mock",
}

# The literal values above document every switchable component; the
# EFFECTIVE mode is resolved from the environment so flipping mock -> real
# never needs a code edit (and works the same on Windows and Linux):
#   OFFLINE_AI_EXECUTION_MODE=real            every component real
#   OFFLINE_AI_COMPONENT_MODES=vlm=real,...   per-component overrides,
#                                             applied on top of the default
# e.g. Text Hub + Knowledge Base only:
#   OFFLINE_AI_COMPONENT_MODES=vlm=real,embeddings=real,whisper=real
# A typo fails loudly at import instead of silently staying in mock mode.
_VALID_MODES = ("mock", "real")


def _resolve_component_modes() -> None:
    if EXECUTION_MODE not in _VALID_MODES:
        raise ValueError(
            f"OFFLINE_AI_EXECUTION_MODE={EXECUTION_MODE!r} -- must be one of "
            f"{_VALID_MODES}"
        )
    for name in COMPONENT_MODE:
        COMPONENT_MODE[name] = EXECUTION_MODE
    raw = os.environ.get("OFFLINE_AI_COMPONENT_MODES", "")
    for item in filter(None, (part.strip() for part in raw.split(","))):
        name, sep, mode = (s.strip() for s in item.partition("="))
        if not sep or mode not in _VALID_MODES or not name:
            raise ValueError(
                f"OFFLINE_AI_COMPONENT_MODES entry {item!r} -- expected "
                f"'<component>=mock|real' (components: {sorted(COMPONENT_MODE)})"
            )
        if name not in COMPONENT_MODE:
            raise ValueError(
                f"OFFLINE_AI_COMPONENT_MODES names unknown component {name!r} "
                f"(known: {sorted(COMPONENT_MODE)})"
            )
        COMPONENT_MODE[name] = mode


_resolve_component_modes()


def component_mode(name: str) -> str:
    """Resolve the effective mode ('mock' | 'real') for one engine component.

    Falls back to EXECUTION_MODE when `name` has no explicit override in
    COMPONENT_MODE (including names not present in the dict at all).
    """
    return COMPONENT_MODE.get(name, EXECUTION_MODE)


# ---------------------------------------------------------------------------
# 4. Lazy-load / idle-unload policy timeouts (Task 0.5)
# ---------------------------------------------------------------------------
# The precise timing rules from `01_PROJECT_DESIGN.md` "When models load and
# unload", consumed by `backend/idle_policy.py`:
#
# - chatbot-style features unload after ~10 minutes of no activity;
# - service-style features unload on leaving the product, or after a short
#   idle (~5 min) with no further submissions — NOT after every result
#   (services are iterative);
# - a background task sweeps for expired products every 30 seconds.
#
# Each constant can be overridden with an env var (same value, in seconds)
# so the idle windows can be shortened for manual verification — e.g.
# `OFFLINE_AI_SERVICE_IDLE_UNLOAD_S=20` to watch a service auto-unload in
# 20s instead of 5 minutes — without editing code.

CHATBOT_IDLE_UNLOAD_S: float = float(
    os.environ.get("OFFLINE_AI_CHATBOT_IDLE_UNLOAD_S", 10 * 60)
)
SERVICE_IDLE_UNLOAD_S: float = float(
    os.environ.get("OFFLINE_AI_SERVICE_IDLE_UNLOAD_S", 5 * 60)
)
IDLE_SWEEP_INTERVAL_S: float = float(
    os.environ.get("OFFLINE_AI_IDLE_SWEEP_INTERVAL_S", 30)
)


# ---------------------------------------------------------------------------
# 5. VLM serving (llama.cpp llama-server) + memory guard (Task 0.6)
# ---------------------------------------------------------------------------
# Consumed by `backend/vlm.py`. The VLM is served by an external
# llama.cpp `llama-server.exe` subprocess on localhost, speaking the
# OpenAI-compatible chat API. Every constant is env-overridable
# (`OFFLINE_AI_VLM_*`) so Phase 8 hardware tuning never edits code.
#
# Memory-guard defaults — conservative for the 16GB production card,
# sized so a *worst-case* multimodal prompt stays far below the budget
# (01_PROJECT_DESIGN.md "VLM memory guard"):
#
# - VLM_IMAGE_MAX_LONG_EDGE = 1024 px. Qwen2.5-VL uses dynamic
#   resolution: visual tokens ~= (w*h)/28^2, so a 1024x768 image costs
#   ~1000 visual tokens and a bounded slice of vision-encoder
#   activations; 1024 px is plenty for captioning/Q&A while capping the
#   per-image activation + KV spike.
# - VLM_MAX_IMAGES_PER_PROMPT = 4 user images -> ~4k visual tokens.
# - VLM_MAX_VIDEO_FRAMES = 8 extracted keyframes -> ~8k visual tokens
#   (a video prompt is frames-only, so the two caps never stack).
# - VLM_CTX_SIZE = 16384: the worst guarded prompt (~8k visual tokens)
#   plus system prompt, chat history/rolling summary, and the reply fit
#   with headroom. KV cache for Qwen2.5-VL-7B (28 layers, GQA 4 KV
#   heads, head dim 128, f16) is ~56KB/token -> ~0.9GB at 16k.
#
# Worst-case VRAM: ~4.7GB backbone Q4_K_M + ~1.35GB mmproj-f16 + ~0.9GB
# KV + vision activations ~= well under 10GB of the 16GB card — and the
# Model Manager guarantees nothing else is co-resident.

VLM_HOST: str = os.environ.get("OFFLINE_AI_VLM_HOST", "127.0.0.1")
VLM_PORT: int = int(os.environ.get("OFFLINE_AI_VLM_PORT", 8080))
VLM_BASE_URL: str = f"http://{VLM_HOST}:{VLM_PORT}"

# -c / --ctx-size and -ngl / --n-gpu-layers for llama-server (99 = all
# layers on the GPU; the 7B Q4_K_M backbone fits with room to spare).
VLM_CTX_SIZE: int = int(os.environ.get("OFFLINE_AI_VLM_CTX_SIZE", 16384))
VLM_GPU_LAYERS: int = int(os.environ.get("OFFLINE_AI_VLM_GPU_LAYERS", 99))

# First-load can take a while on a cheap card (two GGUFs off disk into
# VRAM); readiness is polled against llama-server's /health endpoint.
VLM_STARTUP_TIMEOUT_S: float = float(
    os.environ.get("OFFLINE_AI_VLM_STARTUP_TIMEOUT_S", 180)
)
# Per-request ceiling (multimodal prompts on a budget 16GB card generate
# slowly; streaming keeps the UI alive well before this trips).
VLM_REQUEST_TIMEOUT_S: float = float(
    os.environ.get("OFFLINE_AI_VLM_REQUEST_TIMEOUT_S", 300)
)

# The memory guard (rationale above).
VLM_MAX_IMAGES_PER_PROMPT: int = int(
    os.environ.get("OFFLINE_AI_VLM_MAX_IMAGES", 4)
)
VLM_MAX_VIDEO_FRAMES: int = int(
    os.environ.get("OFFLINE_AI_VLM_MAX_VIDEO_FRAMES", 8)
)
VLM_IMAGE_MAX_LONG_EDGE: int = int(
    os.environ.get("OFFLINE_AI_VLM_IMAGE_MAX_LONG_EDGE", 1024)
)

# llama-server's stdout/stderr land here (gitignored with engines/) so
# Phase 8 bring-up failures have a log to paste back.
LLAMA_SERVER_LOG: Path = LLAMA_CPP_DIR / "llama-server.log"

# Mock-mode streaming pace (Task 0.7). MockVLMClient.chat_stream() sleeps
# this long between tokens so the dev chat page shows a real "typing"
# effect in the sandbox (no GPU, no weights) AND a reply lasts long enough
# to demonstrate stop-on-client-disconnect. 0 = stream as fast as the
# event loop allows — the pytest suite passes token_delay_s=0 to keep
# runs instant. Overridable with OFFLINE_AI_MOCK_STREAM_DELAY_S; ignored
# entirely once component_mode('vlm') == 'real' (llama.cpp sets the pace).
MOCK_STREAM_TOKEN_DELAY_S: float = float(
    os.environ.get("OFFLINE_AI_MOCK_STREAM_DELAY_S", 0.02)
)


# ---------------------------------------------------------------------------
# 6. The One Model & Format Rule — MODEL_TABLE
# ---------------------------------------------------------------------------
# Transcribed from `01_PROJECT_DESIGN.md` → "The One Model & Format Rule".
# One entry per job/row in that table. `engine` names the COMPONENT_MODE key
# that governs how this job is served (several jobs share one engine, e.g.
# every Flux-based image job is served through "comfy").


@dataclass(frozen=True)
class ModelSpec:
    """One row of the One Model & Format Rule table."""

    key: str
    job: str
    model_id: str
    format: str
    engine: str
    vram_gb: float
    vram_note: str
    files: tuple[str, ...] = field(default_factory=tuple)
    optional: bool = False
    gated: bool = False


MODEL_TABLE: dict[str, ModelSpec] = {
    "vlm": ModelSpec(
        key="vlm",
        job=(
            "All text AND all image/video understanding (every chatbot "
            "persona, translation, writers, RAG answering, image/video "
            "captioning, document/image/video Q&A)"
        ),
        model_id="ggml-org/Qwen2.5-VL-7B-Instruct-GGUF",
        format="GGUF Q4_K_M + mmproj-f16 (two files)",
        engine="vlm",
        vram_gb=6.05,
        vram_note=(
            "~4.7GB backbone + ~1.35GB mmproj "
            "(more with images/video activations)"
        ),
        files=(
            "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
            "Qwen2.5-VL-7B-Instruct-mmproj-f16.gguf",
        ),
    ),
    "embeddings": ModelSpec(
        key="embeddings",
        job="RAG text retrieval (embeddings)",
        model_id="BAAI/bge-m3",
        format="as published (runs on CPU)",
        engine="embeddings",
        vram_gb=0.0,
        vram_note="~0 (CPU only)",
    ),
    # Optional Knowledge-Base visual packs (Task 0.13, §8.3). Both are
    # feature-flagged OFF by default (section 1c). SigLIP-2 co-resides with
    # the VLM (small); ColQwen2.5 is loaded ONLY via the ingestion-time
    # VLM-unload swap (it cannot co-reside). Neither is in any product's
    # baseline model set -- the KB works fully without them.
    "siglip": ModelSpec(
        key="siglip",
        job=(
            "Optional KB visual pack: SigLIP-2 visual embeddings for "
            "images/keyframes (co-resident with the VLM; ingest + retrieval)"
        ),
        model_id="google/siglip2-base-patch16-224",
        format="as published (CPU or a sliver of VRAM)",
        engine="siglip",
        vram_gb=0.5,
        vram_note="~0-0.5GB; co-resident with the VLM (CPU by default)",
        optional=True,
    ),
    "colqwen": ModelSpec(
        key="colqwen",
        job=(
            "Optional KB visual pack: ColQwen2.5 page-as-image visual-PDF "
            "indexing (loaded via a VLM-unload swap at ingestion only)"
        ),
        model_id="vidore/colqwen2.5-v0.2",
        format="as published (~16GB; cannot co-reside with the VLM)",
        engine="colqwen",
        vram_gb=16.0,
        vram_note="~16GB; VLM-unload load-swap at ingest, never co-resident",
        optional=True,
    ),
    "image_primary": ModelSpec(
        key="image_primary",
        job=(
            "Most image tasks (text-to-image, image-to-image, "
            "reference-guided, background fill, Storyforge illustration, "
            "custom-subject inference) + LoRA training"
        ),
        model_id="black-forest-labs/FLUX.1-dev",
        format="fp8 safetensors (~11GB) — primary base; T5 offloaded to system RAM",
        engine="comfy",
        vram_gb=14.5,
        vram_note="~13.5-15.5GB base-only; fits 16GB",
        files=("flux1-dev-fp8.safetensors",),
        gated=True,
    ),
    "image_control": ModelSpec(
        key="image_control",
        job=(
            "Control-heavy image tasks (Virtual Staging, sketch-to-image, "
            "style-via-ControlNet, multi-view, child-face blend)"
        ),
        model_id="city96/FLUX.1-dev-gguf",
        format="GGUF Q5_K_S (~8.3GB) — used only where fp8 + control models bust 16GB",
        engine="comfy",
        vram_gb=14.0,
        vram_note="~13-15GB with ControlNet+IP-Adapter",
        files=("flux1-dev-Q5_K_S.gguf",),
    ),
    "image_inpaint": ModelSpec(
        key="image_inpaint",
        job="Inpaint / outpaint / try-on / masked placement / background replacement",
        model_id="black-forest-labs/FLUX.1-Fill-dev",
        format="fp8 (or GGUF Q5_K_S for the stacked place-furniture case)",
        engine="comfy",
        vram_gb=11.0,
        vram_note="fits 16GB",
        files=("flux1-fill-dev-fp8.safetensors",),
        gated=True,
    ),
    # --- Base-independent Edit tools (Task 2.4) --------------------------------
    # `01_PROJECT_DESIGN.md` §4.2b "Base-independent (no Flux base loaded)":
    # upscale (Real-ESRGAN), face restore (GFPGAN), bg removal (BiRefNet). These
    # are SEPARATE, small MODEL_TABLE rows so the Model Manager accounts for their
    # footprints on their own -- acquiring `image_upscale` loads ~0.5GB, NOT the
    # ~11GB Flux base ("plain upscale never pulls 11GB of fp8 into VRAM"). They
    # are served through ComfyUI (engine="comfy") but their recipes load NO Flux
    # checkpoint (backend/products/image_studio/workflows/{removebg,upscale,
    # facerestore}.json), so the meter shows only the small tool while they run.
    "image_removebg": ModelSpec(
        key="image_removebg",
        job="Background removal (base-independent; no Flux base loaded)",
        model_id="ZhengPeng7/BiRefNet",
        format="as published (MIT); base-independent",
        engine="comfy",
        vram_gb=1.0,
        vram_note="~1GB; base-independent -- runs with NO Flux checkpoint loaded",
        files=("BiRefNet.safetensors",),
    ),
    "image_upscale": ModelSpec(
        key="image_upscale",
        job="Upscale 2x/4x (base-independent; no Flux base loaded)",
        model_id="xinntao/Real-ESRGAN",
        format="as published; base-independent",
        engine="comfy",
        vram_gb=0.5,
        vram_note="~0.3-0.5GB; base-independent -- runs with NO Flux checkpoint loaded",
        files=("RealESRGAN_x4plus.pth", "RealESRGAN_x2plus.pth"),
    ),
    "image_facerestore": ModelSpec(
        key="image_facerestore",
        job="Blemish / face restoration (base-independent; no Flux base loaded)",
        model_id="TencentARC/GFPGAN",
        format="as published; base-independent",
        engine="comfy",
        vram_gb=1.0,
        vram_note="~1GB; base-independent -- runs with NO Flux checkpoint loaded",
        files=("GFPGANv1.4.pth",),
    ),
    # Face swap (Task 2.9). `01_PROJECT_DESIGN.md` §4.2b "Base-independent (no
    # Flux base loaded): ... face swap ReActor (+ InsightFace)". ReActor's
    # `ReActorFaceSwap` node swaps a source face onto a target photo using the
    # InSwapper ONNX model + InsightFace detection/recognition (buffalo_l /
    # antelopev2), plus an OPTIONAL GFPGAN restore pass (the shared
    # GFPGANv1.4.pth from image_facerestore). Like the other base-independent
    # Edit tools it is its OWN small MODEL_TABLE row so acquiring it never pulls
    # the ~11GB Flux base into VRAM -- the Task-2.9 "Done when": "face swap runs
    # without the Flux base loaded". Appendix C: ReActor/InsightFace are
    # research/non-commercial -- fine for the personal use assumed here.
    "image_faceswap": ModelSpec(
        key="image_faceswap",
        job="Face swap (base-independent; no Flux base loaded)",
        model_id="Gourieff/ReActor (+ InsightFace)",
        format="as published (research/non-commercial); base-independent",
        engine="comfy",
        vram_gb=2.0,
        vram_note=(
            "~1.5-2GB (InSwapper ONNX + InsightFace detect/recog + optional "
            "GFPGAN); base-independent -- runs with NO Flux checkpoint loaded"
        ),
        files=("inswapper_128.onnx",),
    ),
    # Virtual Staging structure extraction (Task 3.1). The controlnet_aux
    # preprocessors that turn one room photo into the geometry-locking control
    # maps every staging op reuses: MLSD/lineart (straight architectural lines,
    # for MistoLine Flux) + Depth-Anything-V2 (depth, for ControlNet Union Pro
    # 2.0). Like the base-independent Edit tools this is its OWN small MODEL_TABLE
    # row so acquiring it NEVER pulls the ~8GB Flux Q5_K_S control base into VRAM
    # -- structure extraction runs before (and independently of) any staging
    # generation, so the meter shows only the small preprocessors. `files` is
    # empty: the controlnet_aux `AIO_Preprocessor` names its preprocessor by a
    # STRING widget (`M-LSDPreprocessor` / `DepthAnythingV2Preprocessor`) and loads
    # the underlying model itself, so there is no loader-widget filename for the
    # driver to validate against the manifest (the offline bundle still ships the
    # preprocessor weights -- see IMAGE_STUDIO_STRUCTURE_PREPROCESSOR_MODELS and
    # docs/DEFERRED_VERIFICATION.md).
    "image_structure": ModelSpec(
        key="image_structure",
        job=(
            "Virtual Staging structure extraction (controlnet_aux MLSD/lineart + "
            "Depth-Anything-V2 preprocessors; base-independent -- no Flux base loaded)"
        ),
        model_id="Fannovel16/comfyui_controlnet_aux (MLSD + Depth-Anything-V2)",
        format="as published; base-independent preprocessors",
        engine="comfy",
        vram_gb=1.5,
        vram_note=(
            "~1-1.5GB (MLSD + Depth-Anything-V2 preprocessors); base-independent "
            "-- runs with NO Flux checkpoint loaded"
        ),
    ),
    # Virtual Staging -- Place My Furniture (Task 3.3, the differentiator). The
    # design's ONE format-rule exception in the Fill family: masked placement of
    # a specific furniture piece stacks Fill inpaint + depth ControlNet +
    # IP-Adapter, which busts 16GB in fp8, so the Fill base drops to GGUF Q5_K_S
    # (§4.2b row "Place My Furniture (masked)", §4.3 "or GGUF Q5_K_S for the
    # stacked place-furniture case"). This is a SEPARATE base from image_control
    # (that is Flux.1-DEV Q5_K_S; this is Flux.1-FILL-dev Q5_K_S -- a different
    # file that takes the masked-latent + mask channels for inpainting) and from
    # image_inpaint (the fp8 Fill base). Like staging it runs the depth-ControlNet
    # placement pass and the IP-Adapter identity pass as SEQUENTIAL passes at
    # 1024px so the stacked ~13-15GB never co-resides; Q4_K_M is the OOM fallback
    # (a `unet_name` swap on the same recipe). The per-pass VRAM breakdown reuses
    # the shared IMAGE_STUDIO_CN_* control estimates (see §15h).
    "image_place": ModelSpec(
        key="image_place",
        job=(
            "Virtual Staging -- Place My Furniture (masked placement of a specific "
            "furniture image): Fill inpaint + depth ControlNet + IP-Adapter, sequential; "
            "also the Task-3.5 finishing-loop 'touch up' (a plain single-pass Fill "
            "inpaint, no ControlNet/IP-Adapter, staying in this control-heavy format)"
        ),
        model_id="YarvixPA/FLUX.1-Fill-dev-GGUF",
        format="GGUF Q5_K_S -- the stacked place-furniture case (fp8 Fill + control busts 16GB)",
        engine="comfy",
        vram_gb=13.5,
        vram_note="~13-15GB stacked (Fill + depth ControlNet + IP-Adapter); sequential passes; Q4_K_M fallback",
        gated=True,
        files=("flux1-fill-dev-Q5_K_S.gguf",),
    ),
    # Custom-Subject LoRA training (Task 2.7). NOT an inference model: this row
    # represents the FluxGym/kohya training subprocess, which loads the fp8
    # Flux base + text encoders itself and needs effectively the WHOLE 16GB
    # card (§4.2b "Custom Subject -- training"; risk row "Flux LoRA training
    # (GGUF can't train)"). The trainer acquires it EXCLUSIVELY
    # (ModelManager.acquire(..., exclusive=True)) so nothing else can load for
    # the hours a run takes; its in-process unloader (registered by
    # subject_train.py) cancels the training subprocess, which is what makes
    # Release VRAM a real abort switch during an overnight run.
    "lora_train": ModelSpec(
        key="lora_train",
        job=(
            "Custom Subject (person/object) LoRA training -- FluxGym/kohya "
            "flux_train_network.py on the fp8 base (exclusive: whole GPU)"
        ),
        model_id="cocktailpeanut/fluxgym",
        format="fp8 safetensors base (GGUF cannot train) + kohya sd-scripts",
        engine="fluxgym",
        vram_gb=15.5,
        vram_note=(
            "~15.5GB peak in the 16GB low-VRAM profile (adafactor + fp8_base "
            "+ gradient checkpointing); exclusive -- nothing may co-reside"
        ),
        gated=True,  # trains against the gated black-forest-labs/FLUX.1-dev fp8 file
    ),
    "tts": ModelSpec(
        key="tts",
        job="All speech: text-to-speech + voice cloning, all 7 languages",
        model_id="coqui/XTTS-v2",
        format="as published",
        engine="tts",
        vram_gb=5.0,
        vram_note="~4-6GB",
    ),
    "tts_emotional": ModelSpec(
        key="tts_emotional",
        job="Optional rich-emotional narration",
        model_id=(
            "bosonai/higgs-audio-v2-generation-3B-base + "
            "bosonai/higgs-audio-v2-tokenizer"
        ),
        format="as published",
        engine="tts",
        vram_gb=14.0,
        vram_note="heavy (optional pack); load one-at-a-time",
        optional=True,
    ),
    "stt": ModelSpec(
        key="stt",
        job="Transcription (speech-to-text; also used for video/audio RAG)",
        model_id="Systran/faster-whisper-large-v3",
        format="as published",
        engine="whisper",
        vram_gb=2.5,
        vram_note="~2-3GB",
    ),
    "voice_conversion": ModelSpec(
        key="voice_conversion",
        job="Voice / singing conversion",
        model_id="RVC-Project/Retrieval-based-Voice-Conversion-WebUI",
        format="as published",
        engine="rvc",
        vram_gb=4.0,
        vram_note="~4GB",
    ),
    # RVC *training* (Task 5.4 "train-a-voice") acquires this row EXCLUSIVELY
    # under its own product id -- same pattern as `lora_train` (FluxGym, Task
    # 2.7): acquiring it trips one-product-at-a-time (so any resident engine
    # unloads first) AND takes the exclusive GPU lock (nothing else may load
    # while a run is live). Training loads the pretrained base (f0G/f0D) +
    # HuBERT + RMVPE, so it sits a little above the ~4GB conversion-only
    # footprint; conversion itself stays ~4GB (the `voice_conversion` row).
    "voice_train": ModelSpec(
        key="voice_train",
        job="Voice / singing conversion -- train-a-voice (RVC training)",
        model_id="RVC-Project/Retrieval-based-Voice-Conversion-WebUI (training)",
        format="as published",
        engine="rvc",
        vram_gb=6.0,
        vram_note="~5-7GB during training (pretrained base + HuBERT + RMVPE); conversion is ~4GB",
    ),
    "music": ModelSpec(
        key="music",
        job="Music generation",
        model_id="ACE-Step/ACE-Step-v1-3.5B",
        format="as published",
        engine="music",
        vram_gb=3.5,
        vram_note="<4GB",
    ),
    "video": ModelSpec(
        key="video",
        job="Short video (Video Studio, Phase 7; the Virtual-Staging camera sweep, Task 3.4)",
        model_id="Wan-AI/Wan2.2-TI2V-5B",
        format="GGUF Q8",
        engine="comfy",
        vram_gb=13.0,
        vram_note="~12-14GB (cannot co-reside with the ~14GB Flux control base -- load-swap)",
        # The Wan2.2 TI2V-5B diffusion GGUF (Q8) the recipes' UnetLoaderGGUF loads.
        # Its umt5 text encoder + Wan VAE are auxiliary bundle files
        # (COMFY_AUX_MODEL_FILES). Blind-authored filename -- reconciled in Phase 7
        # (Video Studio) / Phase 8 (docs/DEFERRED_VERIFICATION.md). Task 3.4's
        # optional staging sweep is the FIRST consumer; Phase 7 builds the rest.
        files=("wan2.2-ti2v-5b-Q8_0.gguf",),
    ),
    # Video face swap (Task 7.2). `01_PROJECT_DESIGN.md` §6.2/§6.3 "video face
    # swap (ReActor)". The SAME ReActor + InsightFace stack the Image Studio face
    # swap (Task 2.9) uses -- InSwapper ONNX + retinaface detect/recog -- applied
    # per FRAME across a short clip, with an OPTIONAL GFPGAN restore pass per frame
    # (the shared GFPGANv1.4.pth). Its OWN small MODEL_TABLE row (like
    # image_faceswap) so acquiring it for Video Studio loads NEITHER the ~13GB Wan
    # base NOR the ~11GB Flux base -- the Task-7.2 "Done when": "runs without any
    # diffusion base loaded" (base-independent). InsightFace re-detects the face on
    # every frame, so the swap follows (tracks) the subject across the clip.
    "video_faceswap": ModelSpec(
        key="video_faceswap",
        job="Video face swap (per-frame ReActor; base-independent -- no Wan/Flux base loaded)",
        model_id="Gourieff/ReActor (+ InsightFace) + TencentARC/GFPGAN",
        format="as published (research/non-commercial); base-independent",
        engine="comfy",
        vram_gb=2.0,
        vram_note=(
            "~1.5-2GB (InSwapper ONNX + InsightFace detect/recog + optional GFPGAN "
            "restore); base-independent -- runs with NO Wan or Flux base loaded, "
            "one frame at a time"
        ),
        files=("inswapper_128.onnx",),
    ),
    "image_to_3d": ModelSpec(
        key="image_to_3d",
        job="Image -> 3D",
        model_id="stabilityai/TripoSR",
        format="as published",
        engine="triposr",
        vram_gb=6.0,
        vram_note="~6GB",
    ),
}


# ---------------------------------------------------------------------------
# 7. Ephemeral sessions + rolling summary (Task 0.8)
# ---------------------------------------------------------------------------
# Consumed by `backend/session.py`. Live chat/session state lives ONLY in
# memory (never on disk, never in logs); the one on-disk foothold is the
# per-session temp-uploads folder under SESSION_TMP_DIR, securely deleted
# on wipe (01_PROJECT_DESIGN.md Appendix A "Privacy & Ephemeral Sessions"
# and "Backend (in detail) -> Keeps everything ephemeral"). Every value is
# env-overridable so the rolling-summary trigger can be exercised without
# a long conversation and the temp root can be redirected in tests/CI.
#
# The rolling summary keeps context bounded: once a product's chat history
# crosses EITHER the turn threshold (SESSION_MAX_TURNS) or the estimated-
# token threshold (SESSION_MAX_TOKENS), the oldest turns are compressed
# into a summary string by the VLM (backend/vlm.py) while the most recent
# SESSION_KEEP_RECENT_TURNS stay verbatim -- all in memory.

# Per-session temp-upload root (gitignored). Files dropped into a chat land
# in SESSION_TMP_DIR/<product_id>/ and are securely deleted on wipe.
SESSION_TMP_DIR: Path = Path(
    os.environ.get("OFFLINE_AI_SESSION_TMP_DIR", str(BASE_DIR / "session_tmp"))
)

# Rolling-summary trigger: summarize when a chat history exceeds EITHER of
# these. Turns here are individual messages (user or assistant).
SESSION_MAX_TURNS: int = int(os.environ.get("OFFLINE_AI_SESSION_MAX_TURNS", 16))
SESSION_MAX_TOKENS: int = int(os.environ.get("OFFLINE_AI_SESSION_MAX_TOKENS", 3000))

# How many of the most recent turns stay verbatim after a summarization
# pass (must be < SESSION_MAX_TURNS so each pass makes progress; the store
# clamps it defensively).
SESSION_KEEP_RECENT_TURNS: int = int(
    os.environ.get("OFFLINE_AI_SESSION_KEEP_RECENT_TURNS", 6)
)

# Generation ceiling for the summary itself (keeps the rolling summary
# compact so it never grows without bound).
SESSION_SUMMARY_MAX_TOKENS: int = int(
    os.environ.get("OFFLINE_AI_SESSION_SUMMARY_MAX_TOKENS", 400)
)

# Rough chars-per-token used by the pure-Python token estimator that feeds
# the SESSION_MAX_TOKENS trigger (no tokenizer dependency; the estimate
# only needs to be monotonic, not exact).
SESSION_CHARS_PER_TOKEN: int = int(
    os.environ.get("OFFLINE_AI_SESSION_CHARS_PER_TOKEN", 4)
)


# ---------------------------------------------------------------------------
# 8. Text Hub — Knowledge Base grounding with automatic fallback (Task 1.3)
# ---------------------------------------------------------------------------
# `01_PROJECT_DESIGN.md` §3.2 "Knowledge-Base grounding with fallback" and
# §8.2 "Query". Consumed by `backend/products/text_hub/kb_client.py`, which
# grounds EVERY Text Hub query on the shared Knowledge Base: it retrieves the
# top hits, keeps those at/above a relevance threshold, and assembles a bounded
# context block (retrieved text chunks with their source names, plus the actual
# image/keyframe files via `resolve_media` attached to the VLM prompt) with
# source metadata for the UI's small "grounded on: X" chips. When the KB is
# empty, or nothing clears the threshold, it returns an EMPTY grounding and the
# caller answers model-only with zero user-visible difference. There is NO user
# toggle — grounding is always attempted; an empty KB is simply a no-op.

# How many hits to pull from the KB before threshold + budget filtering.
TEXT_HUB_KB_QUERY_K: int = int(os.environ.get("OFFLINE_AI_TEXT_HUB_KB_QUERY_K", 6))

# Relevance floor: a hit whose retrieval score is BELOW this is dropped, so a
# weak/incidental match never grounds an answer — and a KB holding only
# unrelated content falls back to model-only. Tuned against the sandbox mock
# embedder's cosine distribution (a genuine lexical/semantic match scores well
# above this; stopword-only overlap and true noise fall below). The REAL bge-m3
# score distribution differs, so the exact production cutoff is a Phase-8
# tuning row (docs/DEFERRED_VERIFICATION.md). Env-overridable — no code edit to
# retune.
TEXT_HUB_KB_MIN_SCORE: float = float(
    os.environ.get("OFFLINE_AI_TEXT_HUB_KB_MIN_SCORE", 0.30)
)

# Token budget for the assembled text context block. Bounds how much retrieved
# text is injected so the persona prompt, verbatim history, rolling summary,
# and the reply all still fit the VLM context window (VLM_CTX_SIZE). Converted
# to a character budget via KB_CHARS_PER_TOKEN (no tokenizer needed). This is
# the default the chat handler passes to `kb_client.ground(query, budget)`.
TEXT_HUB_KB_GROUNDING_BUDGET_TOKENS: int = int(
    os.environ.get("OFFLINE_AI_TEXT_HUB_KB_GROUNDING_BUDGET_TOKENS", 2000)
)

# Two stable literals used as the PROMPT WIRE CONVENTION between the grounded
# prompt `kb_client.py` assembles and the sandbox `vlm.MockVLMClient`: the mock
# recognizes a grounded prompt by KB_GROUNDING_PROMPT_MARKER and echoes the
# question that follows KB_GROUNDING_QUESTION_LABEL, so a grounded reply is
# visibly (and assertably) grounded in mock mode without the mock importing
# `kb_client` (which imports vlm -> a cycle). Kept here in the dependency-free
# config so both modules share ONE source of truth. The real VLM never parses
# these -- they are ordinary, readable prompt text it simply follows.
KB_GROUNDING_PROMPT_MARKER: str = "Knowledge Base context:"
KB_GROUNDING_QUESTION_LABEL: str = "Question:"

# Which Text Hub features may ground on the Knowledge Base (owner decision,
# 2026-12-08): ONLY the Chatbot and the Essay Writer, and only when the user
# switches the "Use Knowledge Base" toggle on (off by default). Translation and
# the Novel Writer never touch the KB. The toggle's default for a request that
# does not say (`use_kb` omitted) is this value.
TEXT_HUB_KB_DEFAULT_ON: bool = os.environ.get(
    "OFFLINE_AI_TEXT_HUB_KB_DEFAULT_ON", "0"
).strip().lower() in ("1", "true", "yes", "on")

# ---------------------------------------------------------------------------
# 8b. Text Hub — file attachments for the Chatbot and the Essay Writer
# ---------------------------------------------------------------------------
# The user can attach files straight into the Chatbot or the Essay Writer
# (`backend/products/text_hub/attachments.py`). Unlike the Knowledge Base these
# are SESSION-ONLY: parsed once on upload, held in the ephemeral SessionStore,
# and wiped on leaving Text Hub. Each feature (chat, essay) has its own list.
#
# Documents are parsed to text with the Knowledge Base's own parsers (PDF via
# pdfplumber/pypdf, DOCX via python-docx) or decoded as UTF-8 (plain-text
# formats). Images are kept as data URLs (Essay Writer only; the Chatbot's
# image drop already sends images with a single message).
TEXT_HUB_ATTACH_DOC_EXTENSIONS: tuple = (
    ".pdf", ".docx", ".txt", ".md", ".markdown", ".csv", ".tsv", ".json",
    ".html", ".htm", ".xml", ".rtf", ".log", ".srt", ".vtt", ".lrc",
)
TEXT_HUB_ATTACH_IMAGE_EXTENSIONS: tuple = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")
# Per-file upload cap (bytes), checked while reading so a huge file is refused
# without being held in memory whole.
TEXT_HUB_ATTACH_MAX_BYTES: int = int(
    os.environ.get("OFFLINE_AI_TEXT_HUB_ATTACH_MAX_BYTES", 25 * 1024 * 1024)
)
# How many files each feature may hold at once.
TEXT_HUB_ATTACH_MAX_FILES: int = int(os.environ.get("OFFLINE_AI_TEXT_HUB_ATTACH_MAX_FILES", 8))
# Extracted text kept per file (characters); longer text is truncated and the
# file is flagged `truncated` so the UI can say so.
TEXT_HUB_ATTACH_MAX_CHARS: int = int(
    os.environ.get("OFFLINE_AI_TEXT_HUB_ATTACH_MAX_CHARS", 400_000)
)
# Token budget for the attached-file excerpt added to ONE chat turn. When every
# attached document fits, all of it is sent; otherwise the passages that best
# match the message are picked (a lexical score, no model needed). Sits next to
# the KB's 2000-token budget inside VLM_CTX_SIZE (16384).
TEXT_HUB_ATTACH_CHAT_BUDGET_TOKENS: int = int(
    os.environ.get("OFFLINE_AI_TEXT_HUB_ATTACH_CHAT_BUDGET_TOKENS", 4000)
)
# The same budget for each Essay Writer call (the outline, then every section).
ESSAY_ATTACH_BUDGET_TOKENS: int = int(
    os.environ.get("OFFLINE_AI_ESSAY_ATTACH_BUDGET_TOKENS", 2000)
)
# The plain-text frame the attached-file excerpt sits in, ahead of the user's
# text. Kept here (dependency-free) so the sandbox mock VLM can recognise it
# without importing `attachments` -- the same arrangement as the KB markers in
# section 8. The real VLM simply reads it.
TEXT_HUB_ATTACH_BLOCK_HEADER: str = "Files the user attached to this conversation:"
TEXT_HUB_ATTACH_BLOCK_END: str = "(End of the attached files.)"
# Passage size the excerpt picker works in (characters, ~400 tokens).
TEXT_HUB_ATTACH_PASSAGE_CHARS: int = int(
    os.environ.get("OFFLINE_AI_TEXT_HUB_ATTACH_PASSAGE_CHARS", 1600)
)


# ---------------------------------------------------------------------------
# 10. Text Hub — Translation (Task 1.4)
# ---------------------------------------------------------------------------
# `01_PROJECT_DESIGN.md` §3.2 "Service-style" and §7.2 (the seven languages
# also used by Atelier's Language Teacher: English, Spanish, French, German,
# Russian, Chinese, Japanese). Consumed by
# `backend/products/text_hub/translate.py`: chunks long input at paragraph
# boundaries (so book-length text works), translates each chunk with the VLM
# (service policy: load on submit, unload on leaving the product / ~5-min
# idle — SERVICE_IDLE_UNLOAD_S above). Translation does NOT use the Knowledge
# Base (owner decision, 2026-12-08; it used to ground each chunk on a glossary).

# Chunk budget in TOKENS, converted to a character budget via
# KB_CHARS_PER_TOKEN (the same no-tokenizer trick used throughout). ~700
# tokens (~2800 chars) keeps each chunk + its system prompt + the reply
# comfortably inside VLM_CTX_SIZE even for
# languages that expand on translation (German, Russian), while a 5,000-word
# (~30,000 char) input still chunks into a manageable ~10-12 pieces.
TRANSLATE_CHUNK_MAX_TOKENS: int = int(
    os.environ.get("OFFLINE_AI_TRANSLATE_CHUNK_MAX_TOKENS", 700)
)

# The generation ceiling for one chunk's translation: scaled off the chunk's
# OWN estimated input tokens (translated text is roughly comparable in
# length, plus headroom for languages that expand on translation), then
# clamped to [MIN, MAX] so a tiny chunk still gets a reasonable ceiling and a
# large one never asks for an unbounded completion.
TRANSLATE_OUTPUT_TOKEN_MULTIPLIER: float = float(
    os.environ.get("OFFLINE_AI_TRANSLATE_OUTPUT_TOKEN_MULTIPLIER", 1.8)
)
TRANSLATE_MIN_OUTPUT_TOKENS: int = int(
    os.environ.get("OFFLINE_AI_TRANSLATE_MIN_OUTPUT_TOKENS", 256)
)
TRANSLATE_MAX_OUTPUT_TOKENS: int = int(
    os.environ.get("OFFLINE_AI_TRANSLATE_MAX_OUTPUT_TOKENS", 2048)
)


# ---------------------------------------------------------------------------
# 11. Text Hub — Essay Writer (Task 1.5)
# ---------------------------------------------------------------------------
# `01_PROJECT_DESIGN.md` §3.2 (service-style writers) and §3.3 ("Long-book
# method" — the essay is the short-form sibling: outline → sections →
# assembled essay). Consumed by `backend/products/text_hub/writers.py`: the
# VLM first drafts an outline (thesis + section plan) grounded on the shared
# Knowledge Base, then writes each section with the outline + previously
# written sections' summaries in context, and the pieces are assembled with a
# title and headings. It runs as an async job (backend/products/text_hub/
# jobs.py) whose per-section progress the frontend polls; the service-style
# model policy keeps the VLM resident for single-section revision and unloads
# on leaving the product / ~5-min idle (SERVICE_IDLE_UNLOAD_S above).

# Default / clamp for the requested essay length (words). The frontend's
# number field uses the same 200..10000 bounds; the default matches the
# task's "~1500-word essay" demonstration target.
ESSAY_DEFAULT_TARGET_WORDS: int = int(
    os.environ.get("OFFLINE_AI_ESSAY_DEFAULT_TARGET_WORDS", 1500)
)
ESSAY_MIN_TARGET_WORDS: int = int(
    os.environ.get("OFFLINE_AI_ESSAY_MIN_TARGET_WORDS", 200)
)
ESSAY_MAX_TARGET_WORDS: int = int(
    os.environ.get("OFFLINE_AI_ESSAY_MAX_TARGET_WORDS", 10000)
)

# Section-count planning: target_words / ESSAY_WORDS_PER_SECTION, clamped to
# [ESSAY_MIN_SECTIONS, ESSAY_MAX_SECTIONS] (an Introduction + body sections +
# a Conclusion). ~350 words/section → a 1500-word essay plans ~4-5 sections;
# the clamp keeps a 200-word essay from splitting into a single stub and a
# 10,000-word one from planning dozens of thin sections. When the VLM returns
# a parseable outline its own section list wins; these bounds drive the
# deterministic fallback outline (mock mode / unparseable reply).
ESSAY_WORDS_PER_SECTION: int = int(
    os.environ.get("OFFLINE_AI_ESSAY_WORDS_PER_SECTION", 350)
)
ESSAY_MIN_SECTIONS: int = int(os.environ.get("OFFLINE_AI_ESSAY_MIN_SECTIONS", 3))
ESSAY_MAX_SECTIONS: int = int(os.environ.get("OFFLINE_AI_ESSAY_MAX_SECTIONS", 9))

# The generation ceiling for ONE section: per-section word target × this
# words→tokens factor (English ≈ 1.3 tok/word; the headroom covers markup and
# languages that expand), clamped to [MIN, MAX] so a tiny section still gets a
# usable ceiling and a large one never asks for an unbounded completion.
ESSAY_SECTION_WORDS_TO_TOKENS: float = float(
    os.environ.get("OFFLINE_AI_ESSAY_SECTION_WORDS_TO_TOKENS", 1.7)
)
ESSAY_SECTION_MIN_OUTPUT_TOKENS: int = int(
    os.environ.get("OFFLINE_AI_ESSAY_SECTION_MIN_OUTPUT_TOKENS", 256)
)
ESSAY_SECTION_MAX_OUTPUT_TOKENS: int = int(
    os.environ.get("OFFLINE_AI_ESSAY_SECTION_MAX_OUTPUT_TOKENS", 1400)
)

# The generation ceiling for the outline drafting call (a compact JSON plan:
# title + thesis + section headings/foci — never the prose itself).
ESSAY_OUTLINE_MAX_TOKENS: int = int(
    os.environ.get("OFFLINE_AI_ESSAY_OUTLINE_MAX_TOKENS", 800)
)

# Each finished section is condensed to at most this many words and fed into
# the NEXT section's prompt as "what has been written so far", so later
# sections stay coherent with earlier ones without re-sending full prose (the
# rolling-summary idea from §3.3, applied per section). The condensation is a
# cheap deterministic extractive trim (no extra VLM round-trip); real
# summary-driven cross-section coherence QUALITY is a Phase-8 check.
ESSAY_SECTION_SUMMARY_WORDS: int = int(
    os.environ.get("OFFLINE_AI_ESSAY_SECTION_SUMMARY_WORDS", 45)
)

# KB grounding budget (tokens) for the outline call and for EACH section call
# (kb_client.ground()), used only when the user switches the Knowledge Base
# toggle on. Smaller than the chatbot's 2000: an essay section benefits from a
# paragraph or two of grounding context, added once per section.
ESSAY_KB_GROUNDING_BUDGET_TOKENS: int = int(
    os.environ.get("OFFLINE_AI_ESSAY_KB_GROUNDING_BUDGET_TOKENS", 800)
)

# A small per-section pause the async essay job takes in MOCK mode only, so a
# human running the demo (or the frontend poller) actually observes the
# "writing section N…" states advance one at a time instead of the whole
# essay completing between two polls. Real generation is naturally slow enough
# to make progress visible, so this is ignored when component_mode('vlm') is
# 'real'. Tests set it to 0 for instant runs.
ESSAY_MOCK_SECTION_DELAY_S: float = float(
    os.environ.get("OFFLINE_AI_ESSAY_MOCK_SECTION_DELAY_S", 0.0)
)


# ---------------------------------------------------------------------------
# 13. Text Hub — Novel Writer + long-book pipeline (Task 1.6)
# ---------------------------------------------------------------------------
# `01_PROJECT_DESIGN.md` §3.2 "Novel Writer" and §3.3 "Long-book method", plus
# the `02_DEVELOPMENT_PLAN.md` risk-register row "7B brain vs 14B text depth"
# (validate the 200–300pp pipeline on a short book first). Consumed by
# `backend/products/text_hub/longform.py`: a StoryBible (characters, settings,
# timeline, style rules, open plot threads) generated from the premise and
# UPDATED after every chapter; hierarchical generation premise → book outline →
# per-chapter outlines → scene beats → scene prose; rolling chapter summaries
# (chapter N sees summaries of 1..N-1 plus the full text of N-1's ending); and
# retrieval over the draft-so-far via a SESSION-LOCAL FAISS index (the KB
# embedding utilities, but a SEPARATE index — never the shared KB). It runs as a
# checkpointed async job (backend/products/text_hub/jobs.py) whose chapter/scene
# progress the frontend polls; the service-style model policy keeps the VLM
# resident and unloads on leaving the product / ~5-min idle (SERVICE_IDLE_
# UNLOAD_S above). Every constant is env-overridable so Phase-8 tuning never
# edits code.

# Chapter count: default matches the 5-chapter VALIDATION novella the task
# requires before trusting the long path; the max gives headroom for a
# 200–300 page book (~250pp × ~275 words/page ≈ 69k words ≈ 27–46 chapters at
# 1500–2500 words/chapter).
NOVEL_DEFAULT_CHAPTERS: int = int(os.environ.get("OFFLINE_AI_NOVEL_DEFAULT_CHAPTERS", 5))
NOVEL_MIN_CHAPTERS: int = int(os.environ.get("OFFLINE_AI_NOVEL_MIN_CHAPTERS", 1))
NOVEL_MAX_CHAPTERS: int = int(os.environ.get("OFFLINE_AI_NOVEL_MAX_CHAPTERS", 60))

# Words per chapter: default / clamp. The frontend number field uses the same
# bounds.
NOVEL_DEFAULT_WORDS_PER_CHAPTER: int = int(
    os.environ.get("OFFLINE_AI_NOVEL_DEFAULT_WORDS_PER_CHAPTER", 1500)
)
NOVEL_MIN_WORDS_PER_CHAPTER: int = int(
    os.environ.get("OFFLINE_AI_NOVEL_MIN_WORDS_PER_CHAPTER", 200)
)
NOVEL_MAX_WORDS_PER_CHAPTER: int = int(
    os.environ.get("OFFLINE_AI_NOVEL_MAX_WORDS_PER_CHAPTER", 6000)
)

# Scene planning: scenes/chapter = words_per_chapter / NOVEL_WORDS_PER_SCENE,
# clamped to [MIN, MAX] so a short chapter is not a single stub and a long one
# is not dozens of thin scenes. A parseable model chapter-outline uses its own
# scene count instead; these bounds drive the deterministic fallback.
NOVEL_WORDS_PER_SCENE: int = int(os.environ.get("OFFLINE_AI_NOVEL_WORDS_PER_SCENE", 700))
NOVEL_MIN_SCENES_PER_CHAPTER: int = int(
    os.environ.get("OFFLINE_AI_NOVEL_MIN_SCENES_PER_CHAPTER", 1)
)
NOVEL_MAX_SCENES_PER_CHAPTER: int = int(
    os.environ.get("OFFLINE_AI_NOVEL_MAX_SCENES_PER_CHAPTER", 6)
)

# The generation ceiling for ONE scene: per-scene word target × a words→tokens
# factor (headroom for markup + languages that expand), clamped to [MIN, MAX].
NOVEL_SCENE_WORDS_TO_TOKENS: float = float(
    os.environ.get("OFFLINE_AI_NOVEL_SCENE_WORDS_TO_TOKENS", 1.7)
)
NOVEL_SCENE_MIN_OUTPUT_TOKENS: int = int(
    os.environ.get("OFFLINE_AI_NOVEL_SCENE_MIN_OUTPUT_TOKENS", 256)
)
NOVEL_SCENE_MAX_OUTPUT_TOKENS: int = int(
    os.environ.get("OFFLINE_AI_NOVEL_SCENE_MAX_OUTPUT_TOKENS", 1600)
)

# Generation ceilings for the structural (JSON) calls: the book outline
# (title + per-chapter arcs), one chapter's scene outline, and the StoryBible
# (re)generation. These plan/track — never the prose itself.
NOVEL_OUTLINE_MAX_TOKENS: int = int(os.environ.get("OFFLINE_AI_NOVEL_OUTLINE_MAX_TOKENS", 1400))
NOVEL_CHAPTER_OUTLINE_MAX_TOKENS: int = int(
    os.environ.get("OFFLINE_AI_NOVEL_CHAPTER_OUTLINE_MAX_TOKENS", 1000)
)
NOVEL_BIBLE_MAX_TOKENS: int = int(os.environ.get("OFFLINE_AI_NOVEL_BIBLE_MAX_TOKENS", 1500))

# --- Context budgets (TOKENS) for the long-book blocks injected into EVERY
# scene-prose call, so the prompt never overflows VLM_CTX_SIZE. Each block is
# packed to at most its budget (converted to a char budget via
# KB_CHARS_PER_TOKEN); longform.py logs the estimated prompt+output tokens per
# call and refuses to exceed the window (the "no context overflows" guarantee).
NOVEL_BIBLE_BUDGET_TOKENS: int = int(os.environ.get("OFFLINE_AI_NOVEL_BIBLE_BUDGET_TOKENS", 1200))
NOVEL_SUMMARIES_BUDGET_TOKENS: int = int(
    os.environ.get("OFFLINE_AI_NOVEL_SUMMARIES_BUDGET_TOKENS", 1200)
)
NOVEL_PREV_TAIL_BUDGET_TOKENS: int = int(
    os.environ.get("OFFLINE_AI_NOVEL_PREV_TAIL_BUDGET_TOKENS", 600)
)
NOVEL_RETRIEVAL_BUDGET_TOKENS: int = int(
    os.environ.get("OFFLINE_AI_NOVEL_RETRIEVAL_BUDGET_TOKENS", 800)
)
# A safety margin subtracted from VLM_CTX_SIZE when checking a call fits —
# absorbs the char/token estimate's slack and the chat template's own tokens.
NOVEL_CTX_SAFETY_MARGIN_TOKENS: int = int(
    os.environ.get("OFFLINE_AI_NOVEL_CTX_SAFETY_MARGIN_TOKENS", 1024)
)

# How many earlier draft passages to retrieve per scene from the session-local
# draft index (continuity), and how much of the PREVIOUS chapter's ending is
# carried verbatim (§3.3: "full text of N-1's ending").
NOVEL_RETRIEVAL_K: int = int(os.environ.get("OFFLINE_AI_NOVEL_RETRIEVAL_K", 4))
NOVEL_PREV_TAIL_WORDS: int = int(os.environ.get("OFFLINE_AI_NOVEL_PREV_TAIL_WORDS", 220))

# Each finished chapter is condensed to at most this many words and kept in the
# rolling-summary list fed to later chapters. Deterministic structural trim (no
# extra VLM round-trip); real summary-driven long-range coherence QUALITY is a
# Phase-8 check.
NOVEL_CHAPTER_SUMMARY_WORDS: int = int(
    os.environ.get("OFFLINE_AI_NOVEL_CHAPTER_SUMMARY_WORDS", 90)
)

# A small per-scene pause the async novel job takes in MOCK mode only, so a
# human running the demo (or the frontend poller) actually observes the
# chapter/scene progress advance one step at a time. Ignored in real mode
# (generation is naturally slow). Tests set it to 0 for instant runs.
NOVEL_MOCK_STEP_DELAY_S: float = float(
    os.environ.get("OFFLINE_AI_NOVEL_MOCK_STEP_DELAY_S", 0.0)
)

# Sub-directory (under the session temp-uploads folder) that holds a novel
# job's SESSION-LOCAL draft FAISS index. It lives inside the session temp tree
# so the page-exit / session wipe securely deletes it with everything else —
# it is NEVER the shared Knowledge Base store.
NOVEL_DRAFT_INDEX_DIRNAME: str = os.environ.get(
    "OFFLINE_AI_NOVEL_DRAFT_INDEX_DIRNAME", "novel_draft"
)


# ---------------------------------------------------------------------------
# 14. Image / video engine — ComfyUI in API mode (Task 2.1)
# ---------------------------------------------------------------------------
# `01_PROJECT_DESIGN.md` "Backend → Image/video engine: ComfyUI in API mode"
# and §4.3. Consumed by `backend/comfy_driver.py` — the shared engine wrapper
# every Flux image job (Phase 2) and Wan2.2 video job (Phase 7) runs through.
# ComfyUI portable is started headless as a localhost subprocess, driven by
# saved API-format workflow JSON "recipes" over its HTTP + WebSocket API, and
# told to FREE GPU MEMORY between products (the Model Manager `comfyui`
# backend). Every value is env-overridable (`OFFLINE_AI_COMFY_*`) so Phase 8
# hardware tuning never edits code.
#
# Windows note (production): the portable ships an embedded interpreter at
# `engines/comfyui/python_embeded/python.exe` and the repo at
# `engines/comfyui/ComfyUI/main.py`. Paths are built with pathlib so the same
# code is OS-agnostic; the launch flags are authored blind from ComfyUI docs
# and reconciled in Phase 8 (`dev_phases/01_SANDBOX_WORKFLOW.md` §5).

COMFY_HOST: str = os.environ.get("OFFLINE_AI_COMFY_HOST", "127.0.0.1")
COMFY_PORT: int = int(os.environ.get("OFFLINE_AI_COMFY_PORT", 8188))
COMFY_BASE_URL: str = f"http://{COMFY_HOST}:{COMFY_PORT}"

# The portable's embedded interpreter and the ComfyUI entry point. On a Linux
# dev box the embedded interpreter may instead be `python` inside a venv; both
# are overridable so the same driver runs on either OS.
# Linux has no "portable" build: ComfyUI is a git checkout at
# engines/comfyui/ComfyUI with its own venv at engines/comfyui/venv
# (scripts/setup_comfyui_linux.sh, docs/INSTALL_LINUX.md).
COMFY_PYTHON_EXE: Path = Path(
    os.environ.get(
        "OFFLINE_AI_COMFY_PYTHON_EXE",
        str(
            COMFYUI_DIR / "python_embeded" / "python.exe" if os.name == "nt"
            else COMFYUI_DIR / "venv" / "bin" / "python"
        ),
    )
)
COMFY_MAIN_SCRIPT: Path = Path(
    os.environ.get("OFFLINE_AI_COMFY_MAIN_SCRIPT", str(COMFYUI_DIR / "ComfyUI" / "main.py"))
)

# ComfyUI's own input/output folders (under the ComfyUI repo dir). Uploaded
# input images land in COMFY_INPUT_DIR; SaveImage writes to COMFY_OUTPUT_DIR.
# The real driver fetches results over the /view HTTP API rather than reading
# these directly, so they are informational + used by the mock's file plumbing.
COMFY_INPUT_DIR: Path = Path(
    os.environ.get("OFFLINE_AI_COMFY_INPUT_DIR", str(COMFYUI_DIR / "ComfyUI" / "input"))
)
COMFY_OUTPUT_DIR: Path = Path(
    os.environ.get("OFFLINE_AI_COMFY_OUTPUT_DIR", str(COMFYUI_DIR / "ComfyUI" / "output"))
)
# Where ReActor's InSwapper ONNX + InsightFace models live (ComfyUI's
# models/insightface/). The real-mode capability probe for BOTH the Image Studio
# face swap and the Video Studio per-frame face swap (Task 7.2) checks the
# InSwapper file here -- base-independent, so it does NOT depend on any Flux/Wan
# base. Blind-authored path; reconciled in Phase 8.
COMFY_INSIGHTFACE_DIR: Path = Path(
    os.environ.get(
        "OFFLINE_AI_COMFY_INSIGHTFACE_DIR",
        str(COMFYUI_DIR / "ComfyUI" / "models" / "insightface"),
    )
)
# Where Real-ESRGAN's upscale model .pth files live (ComfyUI's models/
# upscale_models/). The real-mode capability probe for the Video Studio
# per-frame upscale (Task 7.3) checks a file here -- base-independent, same
# pattern as COMFY_INSIGHTFACE_DIR above. Shared with the Image Studio upscale
# (Task 2.4), which loads the same files by name via UpscaleModelLoader without
# a separate presence check of its own.
COMFY_UPSCALE_MODELS_DIR: Path = Path(
    os.environ.get(
        "OFFLINE_AI_COMFY_UPSCALE_MODELS_DIR",
        str(COMFYUI_DIR / "ComfyUI" / "models" / "upscale_models"),
    )
)

# First start loads the frontend + custom nodes off disk; readiness is polled
# against ComfyUI's /system_stats endpoint (200 == ready). Generous default
# for a cold portable on a budget machine.
COMFY_STARTUP_TIMEOUT_S: float = float(
    os.environ.get("OFFLINE_AI_COMFY_STARTUP_TIMEOUT_S", 180)
)
# Per-workflow execution ceiling (a full Flux sampling pass on a 16GB card is
# slow; progress events keep the UI alive well before this trips). The clock
# starts when the prompt is sent, so it includes loading the models. 1800 s
# (KI-103): at 600 s a cold 2048x2048 reference job (25 steps, 14.5 s/step on
# the 16 GB bring-up card) was cut off at step 21, and the UI allows up to
# 2048px and 60 steps (~870 s of sampling alone).
COMFY_EXECUTION_TIMEOUT_S: float = float(
    os.environ.get("OFFLINE_AI_COMFY_EXECUTION_TIMEOUT_S", 1800)
)
# Short ceiling for individual HTTP calls (/prompt, /view, /free, /upload).
COMFY_HTTP_TIMEOUT_S: float = float(
    os.environ.get("OFFLINE_AI_COMFY_HTTP_TIMEOUT_S", 60)
)

# ComfyUI stdout/stderr land here (gitignored with engines/) so a Phase 8
# bring-up failure has a log to paste back.
COMFY_LOG: Path = COMFYUI_DIR / "comfyui.log"
# Dev mode only (DEV_RELOAD): the spawned ComfyUI's pid + command line, so the
# next backend after a reload adopts the running process instead of a cold start.
COMFY_PID_FILE: Path = Path(
    os.environ.get("OFFLINE_AI_COMFY_PID_FILE", str(COMFYUI_DIR / "comfyui.pid"))
)

# Where the driver writes fetched result images by default (gitignored temp
# root, wiped with the session). A caller may override per run.
COMFY_RESULTS_DIR: Path = Path(
    os.environ.get("OFFLINE_AI_COMFY_RESULTS_DIR", str(SESSION_TMP_DIR / "comfy_results"))
)

# Launch flags for the headless portable. `--listen`/`--port` bind localhost;
# the rest DISABLE any update/network/telemetry behaviour so nothing "phones
# home" (Rule #1). Split into base flags (always applied) + a free-form extra
# list so Phase 8 can add/remove a flag via the env var without a code edit.
#   --listen 127.0.0.1 --port <port>   localhost only (never 0.0.0.0)
#   --disable-auto-launch              don't open a browser (FastAPI is the UI)
#   --dont-print-server                quieter server log
# ComfyUI-Manager's network features (update checks, node install) are turned
# off via its own config.ini `network_mode = offline` — see
# docs/COMFYUI_CUSTOM_NODES.md; there is no core CLI flag for it.
COMFY_DISABLE_AUTO_LAUNCH: bool = _env_flag("OFFLINE_AI_COMFY_DISABLE_AUTO_LAUNCH", True)
COMFY_EXTRA_ARGS: tuple[str, ...] = tuple(
    a for a in os.environ.get("OFFLINE_AI_COMFY_EXTRA_ARGS", "").split() if a
)

# --- The model-file manifest (sandbox workflow validation) -----------------
# `dev_phases/01_SANDBOX_WORKFLOW.md` §2: the ComfyUI mock "validates the
# workflow JSON ... referenced model filenames exist in the MODEL_TABLE
# manifest". MODEL_TABLE only names the Flux BASE files; a real recipe also
# references the shared T5/CLIP/VAE and the ControlNet/IP-Adapter/LoRA toolkit
# (Phase-2 download list, §4.3). This tuple is those AUXILIARY filenames the
# offline bundle ships, so the driver can resolve every loader node's filename
# against `known_model_files()` (= MODEL_TABLE files ∪ this tuple). Blind-
# authored from the design doc; the exact published filenames are reconciled
# in Phase 8. Env-overridable (space-separated) so a new toolkit file needs no
# code edit.
COMFY_AUX_MODEL_FILES: tuple[str, ...] = tuple(
    os.environ.get(
        "OFFLINE_AI_COMFY_AUX_MODEL_FILES",
        " ".join(
            (
                # T5 text encoder (GGUF, offloaded to RAM) + clip_l + VAE.
                "t5xxl_fp16.safetensors",
                "t5-v1_1-xxl-encoder-Q5_K_M.gguf",
                "clip_l.safetensors",
                "ae.safetensors",
                "flux1-dev-fp8.safetensors",
                # Flux.1-dev GGUF Q4_K_M -- the documented OOM fallback for the
                # control-heavy tasks (§4.3, "Q4_K_M ~6.9GB is the fallback if OOM
                # still occurs"). The primary control base flux1-dev-Q5_K_S.gguf
                # is already in MODEL_TABLE["image_control"]; the fallback swaps
                # ONLY the UnetLoaderGGUF `unet_name` to this lighter quant, so it
                # must be in the manifest too (sketch/style, Task 2.5). From
                # unsloth/FLUX.1-dev-GGUF: city96 publishes no Q4_K_M (KI-106).
                "flux1-dev-Q4_K_M.gguf",
                # FLUX.1-Fill-dev fp8 base -- inpaint/outpaint/background-replace
                # (Task 2.4) and try-on (Task 2.6).
                "flux1-fill-dev-fp8.safetensors",
                # FLUX.1-Fill-dev GGUF Q5_K_S + Q4_K_M fallback -- the stacked
                # Place-My-Furniture case (Task 3.3, §4.2b): Fill inpaint + depth
                # ControlNet + IP-Adapter busts 16GB in fp8, so the design's format
                # rule drops the Fill base to GGUF Q5_K_S (§4.3; the repo the design
                # named, QuantStack/FLUX.1-Fill-dev-GGUF, does not exist). The
                # Q4_K_M is the OOM fallback (a
                # `unet_name` swap on the same recipe, mirroring the dev-base
                # sketch/style/staging fallback). Q5_K_S from YarvixPA/FLUX.1-Fill-
                # dev-GGUF; it has no Q4_K_M, so that one comes from t8star/FLUX.1-
                # Fill-dev-GGUF-Aix, renamed (KI-106, scripts/download_comfy_models.py).
                "flux1-fill-dev-Q5_K_S.gguf",
                "flux1-fill-dev-Q4_K_M.gguf",
                # ControlNet toolkit (Union Pro 2.0 FP8 + MistoLine).
                "FLUX.1-dev-ControlNet-Union-Pro-2.0-fp8.safetensors",
                "mistoline_flux.dev_v1.safetensors",
                # IP-Adapter (XLabs v1, and v2 for IMAGE_STUDIO_GEN_IP_ADAPTER)
                # + its CLIP-vision.
                "flux-ip-adapter.safetensors",
                "flux-ip-adapter-v2.safetensors",
                "clip_vision_l.safetensors",
                # Try-on / inpaint LoRA + fill base.
                "catvton-flux-lora.safetensors",
                # Try-on automatic mask/densepose prep (Task 2.6, tryon_mask.json):
                # the CatVTON automasker's SCHP human-parsing + DensePose weights
                # that build the agnostic clothing mask. Small, base-independent,
                # never co-resident with the Fill base. Blind-authored filenames
                # (catvton-flux / original CatVTON) -- reconciled in Phase 8.
                "densepose_rcnn_R_50_FPN_s1x.pkl",
                "exp-schp-201908301523-atr.pth",
                # Base-independent edit tools (Task 2.4): Real-ESRGAN 4x AND 2x,
                # GFPGAN face restore, BiRefNet bg removal.
                "RealESRGAN_x4plus.pth",
                "RealESRGAN_x2plus.pth",
                "GFPGANv1.4.pth",
                "BiRefNet.safetensors",
                # Face / identity.
                "inswapper_128.onnx",
                "pulid_flux_v0.9.1.safetensors",
                # Storyforge Studio illustration STYLE LoRAs (Task 6.4, §7.2
                # item 6): realistic/photoreal, cinematic/film-look, Pixar/
                # Disney 3D, anime, vector. Shipped bundle files (sources in
                # STORYFORGE_STYLES' comment and docs/MODEL_SOURCES.md) applied
                # inside the illustrate recipes' LoraLoaderModelOnly nodes --
                # must be in the manifest so those loaders validate. Mirrors
                # STORYFORGE_STYLES[*].lora_file. The optional UPLOADED
                # character LoRA is runtime state, not a bundle file, so it is
                # passed per-call via run_workflow(extra_known_models=...).
                "flux_realism_lora.safetensors",
                "flux_cinematic_lora.safetensors",
                "flux_pixar_3d_lora.safetensors",
                "flux_anime_lora.safetensors",
                "flux_vector_lora.safetensors",
                # Wan2.2 TI2V-5B video toolkit (Video Studio Phase 7; the optional
                # Virtual-Staging camera sweep, Task 3.4): the umt5 text encoder
                # (GGUF, offloaded like Flux's T5) + the Wan VAE that the sweep
                # recipe pairs with the Wan diffusion GGUF (MODEL_TABLE["video"]).
                # Blind-authored filenames -- reconciled in Phase 7/8
                # (docs/DEFERRED_VERIFICATION.md). The Wan diffusion GGUF itself is
                # the MODEL_TABLE["video"] `files` entry, so it need not repeat here.
                "umt5-xxl-encoder-Q8_0.gguf",
                "wan2.2_vae.safetensors",
            )
        ),
    ).split()
)

# --- Mock (sandbox) behaviour ----------------------------------------------
# `MockComfyClient` simulates progress events and returns Pillow placeholder
# PNGs (labelled with the workflow name + injected params). These tune the
# sandbox simulation only; ignored entirely in real mode.
# Number of synthetic sampler steps the mock emits `progress` events for.
COMFY_MOCK_STEPS: int = int(os.environ.get("OFFLINE_AI_COMFY_MOCK_STEPS", 8))
# Default placeholder size when the workflow injects no width/height.
COMFY_MOCK_IMAGE_SIZE: int = int(os.environ.get("OFFLINE_AI_COMFY_MOCK_IMAGE_SIZE", 512))
# Optional per-step pause so a sandbox demo shows progress advancing (mirrors
# MOCK_STREAM_TOKEN_DELAY_S / KB_MOCK_INGEST_STAGE_DELAY_S). 0 = instant (the
# pytest suite leaves it at 0); the acceptance script may set it for a visible
# demo. Read dynamically by the mock so a caller can override at runtime.
COMFY_MOCK_STEP_DELAY_S: float = float(
    os.environ.get("OFFLINE_AI_COMFY_MOCK_STEP_DELAY_S", 0.0)
)
# Global "force every mock run to OOM" switch — a quick way to exercise the
# typed ComfyOutOfMemoryError + fallback path in a demo. Deterministic per-
# workflow forcing (for the fallback test) uses a sentinel node instead (see
# comfy_driver.MOCK_OOM_SENTINEL). Read dynamically.
COMFY_MOCK_FORCE_OOM: bool = _env_flag("OFFLINE_AI_COMFY_MOCK_FORCE_OOM", False)


# ---------------------------------------------------------------------------
# 15. Image Studio — mode switcher + shared request ceilings (Task 2.2)
# ---------------------------------------------------------------------------
# `01_PROJECT_DESIGN.md` §4.2 "Modes / Features" and §4.4 "UX / User
# Journey". Consumed by `backend/products/image_studio/service.py`: one
# endpoint per mode (Generate / Edit's sub-tools / control-heavy sketch+style /
# Try-On / Custom Subject train+infer / Face Swap + child-face) behind the
# frontend's mode switcher. Every mode is now a REAL ComfyUI-driven render
# (Tasks 2.3-2.9); this section holds the shared batch/image-count ceilings the
# endpoints validate against before any model loads (opening the page or
# switching modes still loads nothing — only Submit lazy-loads, the design's
# lazy-load rule). Per-mode tuning lives in sections 15b-15h.

# Batch / image-count ceilings the endpoints clamp/validate against
# (mirrors the VLM memory guard's VLM_MAX_IMAGES_PER_PROMPT pattern).
IMAGE_STUDIO_MAX_BATCH: int = int(os.environ.get("OFFLINE_AI_IMAGE_STUDIO_MAX_BATCH", 4))
IMAGE_STUDIO_MAX_IMAGES_PER_REQUEST: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_MAX_IMAGES_PER_REQUEST", 4)
)
# Custom Subject training image-count bounds. The design doc's real minimum
# is 10-30 (§4.2 "Custom Subject"); Task 2.7 enforces that for real. The floor
# is kept low (3) so the mock-mode demo/tests stay cheap while still exercising
# the "not enough images" validation path.
IMAGE_STUDIO_MIN_SUBJECT_IMAGES: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_MIN_SUBJECT_IMAGES", 3)
)
IMAGE_STUDIO_MAX_SUBJECT_IMAGES: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_MAX_SUBJECT_IMAGES", 30)
)

# ---------------------------------------------------------------------------
# 15b. Image Studio — Generate (Task 2.3: T2I / img2img / reference-guided)
# ---------------------------------------------------------------------------
# `01_PROJECT_DESIGN.md` §4.2 "Generate", §4.2b (Text-to-image / Image-to-image
# / Reference-guided gen rows) and §4.3's VRAM note. Consumed by
# `backend/products/image_studio/service.py`'s `generate` endpoint, which — for
# THIS mode only (Task 2.3) — replaces the Task-2.2 placeholder job with a real
# ComfyUI workflow submission through the Model Manager (service policy) and
# `backend/comfy_driver.py`.
#
# The "One Model & Format Rule" mapping: T2I, img2img, and reference-guided all
# run on the **fp8** base (`image_primary`); reference-guided at 1024px sits at
# the fp8 edge, so on a CUDA OOM the driver retries once with the **GGUF
# Q5_K_S** variant (`image_control`) of the same recipe and logs the downgrade
# (§4.3). The MODEL_TABLE keys the Model Manager loads:
IMAGE_STUDIO_GEN_PRIMARY_KEY: str = "image_primary"    # Flux.1-dev fp8 (~11GB)
IMAGE_STUDIO_GEN_FALLBACK_KEY: str = "image_control"   # Flux.1-dev GGUF Q5_K_S

# Sensible defaults per Flux.1-dev norms (guidance-distilled: cfg=1.0, low
# guidance, ~20-30 steps). Every value env-overridable for Phase-8 tuning.
IMAGE_STUDIO_GEN_DEFAULT_WIDTH: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_GEN_DEFAULT_WIDTH", 1024)
)
IMAGE_STUDIO_GEN_DEFAULT_HEIGHT: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_GEN_DEFAULT_HEIGHT", 1024)
)
IMAGE_STUDIO_GEN_DEFAULT_STEPS: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_GEN_DEFAULT_STEPS", 25)
)
IMAGE_STUDIO_GEN_DEFAULT_GUIDANCE: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_GEN_DEFAULT_GUIDANCE", 3.5)
)
# img2img denoise strength: how much the input image is re-imagined
# (0 = identity, 1 = ignore the input). 0.6 keeps structure while restyling.
IMAGE_STUDIO_GEN_DEFAULT_I2I_DENOISE: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_GEN_DEFAULT_I2I_DENOISE", 0.6)
)
# Reference-guided defaults: IP-Adapter content/style weight + ControlNet
# structure strength (the design doc's reference row: IP-Adapter + optional
# ControlNet Union Pro 2.0 in depth/canny/pose mode).
# IP weight tuned on real hardware for the XLabs v2 adapter (KI-089,
# 2026-12-09; 3 real photos x 1.0/0.85/0.7/0.55, same seed, a prompt that
# conflicts with each photo): every strength renders clean; at 0.85 and above
# the reference's scene overrides the prompt, at 0.55 the prompt leads with the
# reference's layout, and 0.7 blends the two. (v1 smeared at 0.7 and above and
# carried little at 0.65.) The UI has no strength control, so this is the
# strength users get. Read per request, so a runtime change applies next job.
IMAGE_STUDIO_GEN_DEFAULT_IP_WEIGHT: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_GEN_DEFAULT_IP_WEIGHT", 0.7)
)
# The XLabs IP-Adapter checkpoint the Generate reference recipes load (both
# variants; injected into the `Load IP-Adapter` node per request, so changing it
# at runtime takes effect on the next job). v2 = flux-ip-adapter-v2.safetensors
# (16 image tokens), the default since 2026-12-09: unlike v1 it carries the
# reference's actual scene and stays clean (KI-089). v1 =
# flux-ip-adapter.safetensors (4 tokens), the same nodes; Style and Storyforge
# use v2 too, Place and Staging still use v1. Must be in COMFY_AUX_MODEL_FILES.
IMAGE_STUDIO_GEN_IP_ADAPTER: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_GEN_IP_ADAPTER", "flux-ip-adapter-v2.safetensors"
)
IMAGE_STUDIO_GEN_DEFAULT_CONTROL_STRENGTH: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_GEN_DEFAULT_CONTROL_STRENGTH", 0.55)
)

# Resolution / step clamps. Max edge is 2048 (not 1024/1536) precisely so the
# OOM-fallback path can be forced by RAISING the resolution above the fp8 edge
# (the Task-2.3 "Done when": "force it by raising resolution").
IMAGE_STUDIO_GEN_MIN_EDGE: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_GEN_MIN_EDGE", 256)
)
IMAGE_STUDIO_GEN_MAX_EDGE: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_GEN_MAX_EDGE", 2048)
)
IMAGE_STUDIO_GEN_MIN_STEPS: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_GEN_MIN_STEPS", 1)
)
IMAGE_STUDIO_GEN_MAX_STEPS: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_GEN_MAX_STEPS", 60)
)
IMAGE_STUDIO_GEN_MAX_GUIDANCE: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_GEN_MAX_GUIDANCE", 20.0)
)

# Aspect-ratio presets the frontend offers (label -> WxH). Flux-friendly ~1MP
# resolutions on multiples of 16. The service accepts any WxH within the edge
# clamps; these are just the one-click UI choices.
IMAGE_STUDIO_GEN_ASPECT_PRESETS: tuple[tuple[str, int, int], ...] = (
    ("Square (1:1)", 1024, 1024),
    ("Portrait (2:3)", 832, 1216),
    ("Landscape (3:2)", 1216, 832),
    ("Wide (16:9)", 1344, 768),
    ("Tall (9:16)", 768, 1344),
)

# Reference-guided ControlNet modes -> (SetUnionControlNetType `type`,
# controlnet_aux `AIO_Preprocessor` preprocessor). "none" means IP-Adapter only
# (the service injects ControlNet strength 0 and skips the structure pass).
# Union `type` strings + preprocessor names checked against a real ComfyUI
# 0.47.0 /object_info (scripts/check_workflows.py, 2026-12-07): Union Pro 2.0's
# canny slot is the combined 'canny/lineart/anime_lineart/mlsd' type.
IMAGE_STUDIO_GEN_CONTROL_MODES: dict[str, tuple[str, str]] = {
    "depth": ("depth", "DepthAnythingV2Preprocessor"),
    "canny": ("canny/lineart/anime_lineart/mlsd", "CannyEdgePreprocessor"),
    "pose": ("openpose", "OpenposePreprocessor"),
}

# Sandbox-only: the resolution at/above which the MOCK ComfyUI forces a CUDA
# OOM on the fp8 primary so the documented fp8->Q5_K_S fallback is EXERCISED in
# the sandbox (real hardware OOMs on genuine VRAM pressure — this is the mock
# stand-in for "reference-guided at 1024px sits at the fp8 edge", forced by
# raising the resolution). Set to 0 to disable the forced-OOM behaviour.
# Ignored entirely once component_mode('comfy') == 'real'. Read dynamically.
IMAGE_STUDIO_GEN_FP8_OOM_EDGE_PX: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_GEN_FP8_OOM_EDGE_PX", 1536)
)


# ---------------------------------------------------------------------------
# 15c. Image Studio — Edit (Task 2.4: inpaint/outpaint, background, upscale,
#      face restore)
# ---------------------------------------------------------------------------
# `01_PROJECT_DESIGN.md` §4.2 "Edit", §4.2b (Inpaint/outpaint, Background
# replacement rows) and the "base-independent" list. Consumed by
# `backend/products/image_studio/service.py`'s Edit endpoints, which — for THIS
# mode (Task 2.4) — replace the Task-2.2 placeholder jobs with real ComfyUI
# workflow submissions through the Model Manager (service policy) and
# `backend/comfy_driver.py`.
#
# The "One Model & Format Rule" mapping (§4.2b), and the CRITICAL base-
# independence: inpaint/outpaint/background-replace run on the **FLUX.1-Fill-dev
# fp8** base (`image_inpaint`); upscale / face restore / background REMOVAL are
# **base-independent** (Real-ESRGAN / GFPGAN / BiRefNet) — their recipes load NO
# Flux checkpoint, and each is its own small MODEL_TABLE row, so acquiring one
# never pulls the ~11GB Fill/Flux base into VRAM ("plain upscale never pulls
# 11GB of fp8 into VRAM" — the Task-2.4 "Done when"). The keys the Model Manager
# acquires per sub-mode:
IMAGE_STUDIO_EDIT_INPAINT_KEY: str = "image_inpaint"        # FLUX.1-Fill-dev fp8
IMAGE_STUDIO_EDIT_REMOVEBG_KEY: str = "image_removebg"      # BiRefNet (base-independent)
IMAGE_STUDIO_EDIT_UPSCALE_KEY: str = "image_upscale"        # Real-ESRGAN (base-independent)
IMAGE_STUDIO_EDIT_FACERESTORE_KEY: str = "image_facerestore"  # GFPGAN (base-independent)

# Inpaint / outpaint sampler defaults. FLUX.1-Fill-dev is guidance-distilled
# like Flux.1-dev but the Fill task wants a HIGHER guidance (~30) than plain
# generation (~3.5) to respect the mask boundary; denoise is 1.0 (Fill fully
# regenerates the masked region). Every value env-overridable for Phase-8 tuning.
IMAGE_STUDIO_EDIT_INPAINT_STEPS: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_EDIT_INPAINT_STEPS", 25)
)
IMAGE_STUDIO_EDIT_INPAINT_GUIDANCE: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_EDIT_INPAINT_GUIDANCE", 30.0)
)
IMAGE_STUDIO_EDIT_INPAINT_DENOISE: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_EDIT_INPAINT_DENOISE", 1.0)
)

# Working resolution for the Fill-based sub-modes (inpaint/outpaint/replace): the
# input image (and, for inpaint, its painted mask) is resized to fit this max
# edge — rounded DOWN to a multiple of 16 (Flux latents are /16) — before Fill
# runs, so a huge upload can't bust VRAM. The output is that working resolution.
IMAGE_STUDIO_EDIT_FILL_MAX_EDGE: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_EDIT_FILL_MAX_EDGE", 1024)
)

# Outpaint padding: how far the canvas is extended, as a FRACTION of the
# relevant edge. A single direction pads that one side by this fraction; "all"
# pads every side by half of it (so the canvas grows symmetrically by the same
# total fraction). The service injects the resulting left/top/right/bottom pad
# pixels into the recipe's `ImagePadForOutpaint` node.
IMAGE_STUDIO_EDIT_OUTPAINT_FRACTION: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_EDIT_OUTPAINT_FRACTION", 0.4)
)
# Feathering (px) blended at the outpaint seam so the extension isn't a hard edge.
IMAGE_STUDIO_EDIT_OUTPAINT_FEATHER: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_EDIT_OUTPAINT_FEATHER", 24)
)

# Upscale factor -> Real-ESRGAN model file (2x uses the native x2 model, 4x the
# x4 model). The recipe's `UpscaleModelLoader` model_name is injected per factor,
# and a final `ImageScale` normalizes to exactly input*factor.
IMAGE_STUDIO_EDIT_UPSCALE_MODELS: dict[int, str] = {
    2: "RealESRGAN_x2plus.pth",
    4: "RealESRGAN_x4plus.pth",
}
# Cap the target long edge so a large input at 4x can't ask ComfyUI for an
# absurd canvas (e.g. a 4000px photo * 4 = 16000px). Above this the service
# still upscales but clamps the final resize target.
IMAGE_STUDIO_EDIT_UPSCALE_MAX_EDGE: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_EDIT_UPSCALE_MAX_EDGE", 4096)
)

# Face restore default strength (GFPGAN restore visibility, 0..1): how strongly
# the restored face is blended back over the original. The frontend slider sends
# this; the endpoint clamps to [0, 1] and injects it into the recipe.
IMAGE_STUDIO_EDIT_FACERESTORE_DEFAULT_STRENGTH: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_EDIT_FACERESTORE_DEFAULT_STRENGTH", 0.7)
)


# ---------------------------------------------------------------------------
# 15c-2. Image Studio — Enhance (owner request, 2026-12-08)
# ---------------------------------------------------------------------------
# One-click photo enhancer (`backend/products/image_studio/enhance.py`). The
# exposure/colour, denoise and sharpen steps run on the CPU (numpy, OpenCV,
# Pillow); the optional AI-detail pass reuses Generate's img2img recipe on the
# fp8 base, and face restore / upscale reuse the Edit recipes above unchanged.
IMAGE_STUDIO_ENHANCE_DEFAULT_SCALE: int = 2            # 1, 2 or 4 x the original
# Mean luminance the exposure step moves a too-dark or too-bright photo toward
# (the gamma it uses is clamped to 0.7..1.4, so the move is always partial).
IMAGE_STUDIO_ENHANCE_TARGET_LUMA: float = 0.46
# OpenCV fastNlMeansDenoisingColored filter strength per denoise level.
IMAGE_STUDIO_ENHANCE_DENOISE_H: dict[str, int] = {"light": 4, "strong": 8}
# Inputs above this long edge are shrunk before the CPU steps (non-local means
# is slow on very large photos); the upscale step restores the size.
IMAGE_STUDIO_ENHANCE_MAX_INPUT_EDGE: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_ENHANCE_MAX_INPUT_EDGE", 6000)
)
# AI detail: Flux.1-dev fp8 img2img at a LOW denoise, so it re-draws fine
# texture without changing what is in the photo. The slider is clamped to
# [MIN, MAX]; above ~0.45 faces and text start to change. It runs at the Edit
# working size (<= IMAGE_STUDIO_EDIT_FILL_MAX_EDGE) and the upscale step then
# brings the result up to the requested size.
IMAGE_STUDIO_ENHANCE_DETAIL_DEFAULT: float = 0.25
IMAGE_STUDIO_ENHANCE_DETAIL_MIN: float = 0.1
IMAGE_STUDIO_ENHANCE_DETAIL_MAX: float = 0.45
IMAGE_STUDIO_ENHANCE_DETAIL_STEPS: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_ENHANCE_DETAIL_STEPS", 20)
)
IMAGE_STUDIO_ENHANCE_DETAIL_GUIDANCE: float = 2.5
# Used when the user gives no description of the photo.
IMAGE_STUDIO_ENHANCE_DETAIL_PROMPT: str = (
    "a sharp, detailed, high-quality photograph with natural colours and "
    "clean, fine texture"
)


# ---------------------------------------------------------------------------
# 15d. Image Studio — control-heavy tasks on GGUF Q5_K_S (Task 2.5:
#      sketch-to-image + style transfer)
# ---------------------------------------------------------------------------
# `01_PROJECT_DESIGN.md` §4.2b rows "Sketch-to-image" and "Style transfer
# (ControlNet)", and "The One Model & Format Rule" VRAM math ("Why the split
# exists"). Consumed by `backend/products/image_studio/service.py`'s `sketch`
# and `style` endpoints. These are the first two tasks the format rule forces
# onto the **Flux.1-dev GGUF Q5_K_S** base (`image_control`) rather than fp8:
# base + a ControlNet (+ IP-Adapter) on fp8 busts 16GB, but on Q5_K_S it lands
# ~13-15GB and fits. This establishes the Q5_K_S + ControlNet(+IP-Adapter) stack
# and the **sequential-pass** pattern Phase 3 (Virtual Staging) depends on.
#
# The Model Manager key both endpoints acquire (the shared GGUF control base):
IMAGE_STUDIO_CONTROL_KEY: str = "image_control"  # Flux.1-dev GGUF Q5_K_S (~8.3GB)

# The two GGUF quantisations the recipes' `UnetLoaderGGUF` node loads. Q5_K_S is
# the primary; on a CUDA OOM the service retries the SAME recipe with the loader
# `unet_name` swapped to the lighter Q4_K_M (§4.3, "Q4_K_M ~6.9GB is the fallback
# if OOM still occurs") -- a filename injection, not a second recipe file (unlike
# Generate's fp8->Q5_K_S pair, which changes the loader NODE type).
IMAGE_STUDIO_CN_Q5KS_UNET: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_CN_Q5KS_UNET", "flux1-dev-Q5_K_S.gguf"
)
IMAGE_STUDIO_CN_Q4KM_UNET: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_CN_Q4KM_UNET", "flux1-dev-Q4_K_M.gguf"
)

# --- Peak-VRAM ESTIMATE model (the Task-2.5 "log peak VRAM per run; verify the
# design's ~13-15GB stacked prediction") -----------------------------------
# The Model Manager's coarse per-product estimate (MODEL_TABLE["image_control"]
# = 14.0GB) already asserts the resident base+tools sit <16GB. These finer
# component footprints let the service compute + log a PER-RUN / PER-PASS peak so
# the sequential-pass path is demonstrably lighter than the stacked one:
#   * stacked (one pass, ControlNet + IP-Adapter co-resident) = base + CN + IP
#     -> ~14.6GB: within the design's "~13-15GB for the stacked case", but near
#     the ceiling -- which is exactly why staging/style go sequential at 1024px.
#   * sequential peak = base + max(CN, IP) -> ~13.0GB: the ControlNet pass and
#     the IP-Adapter pass never co-reside, so peak stays comfortably <16GB.
#   * sketch (base + one ControlNet, no IP-Adapter) -> ~13.0GB.
#   * Q4_K_M fallback base + CN -> ~11.6GB (the deep OOM recovery).
# These are ESTIMATES for the sandbox meter + the verification log; the REAL peak
# is measured on the GPU in Phase 8 (docs/DEFERRED_VERIFICATION.md). All
# env-overridable so Phase 8 can reconcile against nvidia-smi without a code edit.
IMAGE_STUDIO_CN_Q5KS_BASE_VRAM_GB: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_CN_Q5KS_BASE_VRAM_GB", 10.5)
)
# The Q4_K_M base is the Q5_K_S figure minus 1.4GB: on the card Q4_K_M saves only
# ~1.4GB, not the 3.6GB that 10.5 vs 6.9 implied (BRINGUP_LOG 2026-12-10, DV-137),
# and the two GGUF files differ by 1.35GB. With 6.9GB (the Q4_K_M file size) the
# staging Q4_K_M passes measured 1-3GB above their estimates.
IMAGE_STUDIO_CN_Q4KM_BASE_VRAM_GB: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_CN_Q4KM_BASE_VRAM_GB", 9.1)
)
IMAGE_STUDIO_CN_CONTROLNET_VRAM_GB: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_CN_CONTROLNET_VRAM_GB", 2.5)
)
IMAGE_STUDIO_CN_IPADAPTER_VRAM_GB: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_CN_IPADAPTER_VRAM_GB", 1.6)
)
# The hard ceiling every control-heavy run must stay under (the project's 16GB
# rule); the service asserts its computed peak estimate is below this and logs it.
IMAGE_STUDIO_CN_VRAM_LIMIT_GB: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_CN_VRAM_LIMIT_GB", 16.0)
)

# --- Sketch-to-image (§4.2b "Sketch-to-image": Union Pro 2.0 OR MistoLine +
# MLSD/lineart prep) --------------------------------------------------------
# Two selectable line-control models. MistoLine is the lineart/straight-line
# (MLSD-equivalent) ControlNet the design leads with for ARCHITECTURE/interiors
# ("replaces SDXL's MLSD"), so it is the default for a room sketch; Union Pro 2.0
# is the general alternative. Each maps to its own recipe file (MistoLine is a
# dedicated ControlNet with no union-type node; Union needs SetUnionControlNetType).
# `union_type` is the value injected into Union's `Union Type` node (None for
# MistoLine). Type + preprocessor names verified against a real ComfyUI 0.47.0
# /object_info (scripts/check_workflows.py); M-LSD is spelled 'M-LSDPreprocessor'.
IMAGE_STUDIO_SKETCH_CONTROL: dict[str, dict] = {
    "mistoline": {"workflow": "sketch", "union_type": None,
                  "label": "MistoLine (architecture / rooms)"},
    "union": {"workflow": "sketch_union", "union_type": "canny/lineart/anime_lineart/mlsd",
              "label": "ControlNet Union Pro 2.0 (general)"},
}
IMAGE_STUDIO_SKETCH_DEFAULT_CONTROL: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_SKETCH_DEFAULT_CONTROL", "mistoline"
)
# controlnet_aux `AIO_Preprocessor` preprocessor that turns the user's rough
# sketch into a clean line map for the ControlNet. MLSD (straight architectural
# lines) is the default for a room sketch; lineart is general; scribble suits a
# very rough doodle. Blind-authored preprocessor names, reconciled in Phase 8.
IMAGE_STUDIO_SKETCH_PREPROCESSORS: dict[str, str] = {
    "mlsd": "M-LSDPreprocessor",
    "lineart": "LineArtPreprocessor",
    "scribble": "ScribblePreprocessor",
}
IMAGE_STUDIO_SKETCH_DEFAULT_PREPROCESSOR: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_SKETCH_DEFAULT_PREPROCESSOR", "mlsd"
)
# Sketch sampler defaults (Flux.1-dev norms; a sketch wants STRONG structure
# adherence, so control strength is high).
IMAGE_STUDIO_SKETCH_STEPS: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_SKETCH_STEPS", 28)
)
IMAGE_STUDIO_SKETCH_GUIDANCE: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_SKETCH_GUIDANCE", 3.5)
)
IMAGE_STUDIO_SKETCH_CONTROL_STRENGTH: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_SKETCH_CONTROL_STRENGTH", 0.85)
)
# MistoLine uses the strength above for the whole schedule. Union Pro 2.0 copies a
# line sketch too literally at that strength: on a real room sketch (2026-12-10)
# 0.85 to the end of sampling, and its model card's 0.7 to 80 %, both redrew the
# sketch's lines as thin wires on a blank wall instead of rendering a room; 0.5
# released at 60 % of the steps gave a real room in the sketch's perspective (the
# furniture outlines held loosely). Owner's decision 2026-12-10; KI-107. The
# service injects both into the Union recipe's `Apply ControlNet` per job.
IMAGE_STUDIO_SKETCH_UNION_STRENGTH: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_SKETCH_UNION_STRENGTH", 0.5)
)
IMAGE_STUDIO_SKETCH_UNION_END_PERCENT: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_SKETCH_UNION_END_PERCENT", 0.6)
)

# --- Style transfer via ControlNet (§4.2b "Style transfer (ControlNet)":
# Union ControlNet, soft-edge/depth from the content image + the style prompt;
# an optional style-reference image adds IP-Adapter in the SAME pass,
# style_stacked.json; until 2026-12-10 that ran as two sequential passes, KI-105) --
# The structure control extracted from the CONTENT image, as (Union `type`,
# `AIO_Preprocessor` preprocessor). Soft-edge preserves soft structure (best for
# a free restyle); depth preserves 3D layout. Union Pro 2.0 has no 'soft_edge'
# type: soft edges are its 'hed/pidi/scribble/ted' slot (verified, ComfyUI 0.47.0).
IMAGE_STUDIO_STYLE_STRUCTURE: dict[str, tuple[str, str]] = {
    "softedge": ("hed/pidi/scribble/ted", "HEDPreprocessor"),
    "depth": ("depth", "DepthAnythingV2Preprocessor"),
}
IMAGE_STUDIO_STYLE_DEFAULT_STRUCTURE: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_STYLE_DEFAULT_STRUCTURE", "softedge"
)
# Style sampler defaults. Structure strength is moderate (preserve the content's
# structure while allowing a real restyle); the IP-Adapter weight carries the
# style reference; the pass-2 img2img denoise is low enough to keep pass-1's
# structure but high enough to let the reference's style land.
IMAGE_STUDIO_STYLE_STEPS: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_STYLE_STEPS", 25)
)
IMAGE_STUDIO_STYLE_GUIDANCE: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_STYLE_GUIDANCE", 3.5)
)
IMAGE_STUDIO_STYLE_CONTROL_STRENGTH: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_STYLE_CONTROL_STRENGTH", 0.6)
)
IMAGE_STUDIO_STYLE_IP_WEIGHT: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_STYLE_IP_WEIGHT", 0.85)
)
# The XLabs IP-Adapter checkpoint the style-reference job (style_stacked.json)
# loads, injected into its `Load IP-Adapter` node per job (KI-089). v2 =
# flux-ip-adapter-v2.safetensors, the default since 2026-12-10: on the same photo,
# style reference and seed it gave cleaner output than v1 at every strength
# (1.0-0.55). v1 = flux-ip-adapter.safetensors (the same nodes). Must be in
# COMFY_AUX_MODEL_FILES.
IMAGE_STUDIO_STYLE_IP_ADAPTER: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_STYLE_IP_ADAPTER", "flux-ip-adapter-v2.safetensors"
)
# (IMAGE_STUDIO_STYLE_IP_DENOISE, the old second pass's img2img denoise, is gone:
# with the ControlNet and IP-Adapter in one pass from an empty latent there is no
# img2img step. Real runs 2026-12-10: the two-pass job showed the reference only
# when the denoise was high enough to lose the photo; one stacked pass holds the
# photo's structure and carries the reference's look, peak 13.8 GB. KI-105.)

# --- Resolution + the stacked-vs-sequential decision -----------------------
# Control tasks are heavier than plain generate, so the edge clamp caps lower
# (default working res 1024; the design's stability/VRAM math is stated at
# 1024px). Latents are /16, so the clamp is applied on multiples of 16 by the
# service.
IMAGE_STUDIO_CN_DEFAULT_EDGE: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_CN_DEFAULT_EDGE", 1024)
)
IMAGE_STUDIO_CN_MIN_EDGE: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_CN_MIN_EDGE", 512)
)
IMAGE_STUDIO_CN_MAX_EDGE: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_CN_MAX_EDGE", 1536)
)
# The resolution at/above which a ControlNet + IP-Adapter STACK is split into
# sequential passes (§4.3, "For 1024px staging stability, run ControlNet and
# IP-Adapter as sequential passes"); the staging notes below refer to it. Style
# transfer no longer uses it: since 2026-12-10 Style runs ControlNet + IP-Adapter
# as ONE pass at every size (measured 13.8 GB at 1024², KI-105).
IMAGE_STUDIO_CN_STACK_EDGE_PX: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_CN_STACK_EDGE_PX", 1024)
)
# Sandbox-only: the resolution at/above which the MOCK ComfyUI is forced to OOM
# on the Q5_K_S primary so the documented Q5_K_S->Q4_K_M fallback is EXERCISED in
# the sandbox (mirrors IMAGE_STUDIO_GEN_FP8_OOM_EDGE_PX for Generate). Real
# hardware OOMs on genuine VRAM pressure; this is the mock stand-in, forced by
# raising the resolution. 0 disables it. Ignored once component_mode('comfy') ==
# 'real'. Read dynamically.
IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX", 1536)
)


# ---------------------------------------------------------------------------
# 15e. Image Studio — Try-On (Task 2.6: CatVTON-Flux on FLUX.1-Fill-dev)
# ---------------------------------------------------------------------------
# `01_PROJECT_DESIGN.md` §4.2 "Try-On" and §4.2b row "Virtual try-on"
# (FLUX.1-Fill-dev fp8 + CatVTON-Flux LoRA + mask/densepose prep). Consumed by
# `backend/products/image_studio/service.py`'s `tryon` / `tryon/mask` endpoints
# and the mask/densepose prep helper `backend/products/image_studio/tryon_prep.py`.
#
# The risk-register note (`02_DEVELOPMENT_PLAN.md`) prefers **CatVTON-Flux over
# IDM-VTON on 16GB**: CatVTON adds only a small LoRA on the FLUX.1-Fill-dev base
# (full IDM-VTON weights need ~40GB), so try-on reuses the SAME `image_inpaint`
# base the Edit inpaint/outpaint modes load — the CatVTON LoRA attaches inside the
# workflow (a `LoraLoaderModelOnly` node), not as its own Model-Manager row. So
# the meter shows the ~11GB Fill base and nothing more; <16GB throughout.
IMAGE_STUDIO_TRYON_KEY: str = "image_inpaint"  # FLUX.1-Fill-dev fp8 (shared with Edit)
# The CatVTON-Flux LoRA file (in models/loras/, already in COMFY_AUX_MODEL_FILES)
# and how strongly it is applied. The recipe's `Apply CatVTON LoRA`
# (LoraLoaderModelOnly) node loads it onto the Fill base.
IMAGE_STUDIO_TRYON_LORA: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_TRYON_LORA", "catvton-flux-lora.safetensors"
)
IMAGE_STUDIO_TRYON_LORA_STRENGTH: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_TRYON_LORA_STRENGTH", 1.0)
)

# Try-On sampler defaults. Like the Edit inpaint modes this is FLUX.1-Fill-dev
# (guidance-distilled, cfg=1.0), so the Fill task wants a HIGH guidance to respect
# the garment mask boundary; denoise is 1.0 (Fill fully regenerates the masked
# clothing region conditioned on the garment). Env-overridable for Phase-8 tuning.
IMAGE_STUDIO_TRYON_STEPS: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_TRYON_STEPS", 30)
)
IMAGE_STUDIO_TRYON_GUIDANCE: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_TRYON_GUIDANCE", 30.0)
)
IMAGE_STUDIO_TRYON_DENOISE: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_TRYON_DENOISE", 1.0)
)
# A short caption steering the fill; CatVTON conditions mainly on the concatenated
# garment reference, so the prompt is minimal. The garment category is substituted
# into `{garment}` (see IMAGE_STUDIO_TRYON_CATEGORIES `prompt_noun`).
IMAGE_STUDIO_TRYON_PROMPT_TEMPLATE: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_TRYON_PROMPT_TEMPLATE",
    "a photo of a person wearing the {garment}, natural fit, photorealistic",
)

# Working resolution for the PERSON canvas the try-on runs at: the person image
# (and its agnostic mask) is resized to fit this max edge — floored to a multiple
# of 16 (Flux latents are /16). CatVTON concatenates the garment beside the person
# so the combined canvas is ~2x wide; this edge is kept conservative (768) so the
# doubled canvas's activations stay < 16GB on the Fill base. Output is cropped back
# to the person half at this resolution. (The REAL peak is a Phase-8 measurement.)
IMAGE_STUDIO_TRYON_MAX_EDGE: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_TRYON_MAX_EDGE", 768)
)

# Garment categories (`cloth_type` in CatVTON / the original SCHP+DensePose
# automasker). Each names which body region the agnostic mask covers, the SCHP
# human-parsing labels the real masker keeps, and — for the MOCK geometric masker
# — the vertical band of the person silhouette to white out, as (top, bottom)
# fractions of image height. `prompt_noun` fills IMAGE_STUDIO_TRYON_PROMPT_TEMPLATE.
#   * upper  — tops/shirts/jackets: shoulders → hips.
#   * lower  — trousers/skirts: hips → ankles.
#   * overall— dresses/full outfits: shoulders → knees.
# The real SCHP label sets + the DensePose body-part mask are reconciled in Phase 8
# (blind-authored per §5); the mock band fractions give a plausible, testable mask.
IMAGE_STUDIO_TRYON_CATEGORIES: dict[str, dict] = {
    "upper": {
        "prompt_noun": "upper-body garment",
        "cloth_type": "upper",
        "schp_labels": ("Upper-clothes", "Coat", "Dress"),
        "band": (0.18, 0.55),
    },
    "lower": {
        "prompt_noun": "lower-body garment",
        "cloth_type": "lower",
        "schp_labels": ("Pants", "Skirt", "Dress"),
        "band": (0.50, 0.92),
    },
    "overall": {
        "prompt_noun": "outfit",
        "cloth_type": "overall",
        "schp_labels": ("Upper-clothes", "Coat", "Dress", "Pants", "Skirt", "Jumpsuits"),
        "band": (0.18, 0.90),
    },
}
IMAGE_STUDIO_TRYON_DEFAULT_CATEGORY: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_TRYON_DEFAULT_CATEGORY", "upper"
)
# The mock geometric masker inscribes the clothing band as a rounded torso/limb
# region inset from the image edges by this fraction of the image width (so the
# mask reads as a body region, not a full-width rectangle). Real masking ignores
# this. Purely a sandbox-demo/test aesthetic + geometry knob.
IMAGE_STUDIO_TRYON_MASK_SIDE_INSET: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_TRYON_MASK_SIDE_INSET", 0.22)
)

# Clothes-designer flow (§4.2 "Try-On": "clothes designer + virtual try-on"): the
# "design a garment" sub-pane generates a garment image via the Generate **T2I**
# recipe (reusing POST /generate), then feeds it into try-on in one click. This
# suffix is appended to the user's garment prompt so the T2I output is a clean,
# isolated garment (best raw material for the concat reference). It documents the
# garment-isolating convention: the demo/test scripts read it here, and the static
# frontend (frontend/js/image_studio.js `wireTryOnDesigner`) hardcodes the SAME
# string (a no-build static site can't read Python config) -- keep the two in sync.
IMAGE_STUDIO_TRYON_GARMENT_PROMPT_SUFFIX: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_TRYON_GARMENT_PROMPT_SUFFIX",
    ", isolated on a plain white background, product photo, full garment visible, "
    "flat lay, studio lighting, no person",
)


# ---------------------------------------------------------------------------
# 15f. Image Studio — Custom Subject trainer (Task 2.7: FluxGym + VLM
#      captioning)
# ---------------------------------------------------------------------------
# `01_PROJECT_DESIGN.md` §4.2 "Custom Subject", §4.2b row "Custom Subject —
# training" (Flux.1-dev **fp8** REQUIRED — GGUF cannot train; FluxGym; VLM
# captioning), §4.4's Custom Subject journey, and `02_DEVELOPMENT_PLAN.md`
# research note "LoRA training" + risk row "Flux LoRA training (GGUF can't
# train)". Consumed by `backend/products/image_studio/caption.py` (VLM
# auto-captioning) and `subject_train.py` (FluxGym orchestration).
#
# The trainer is FluxGym (cocktailpeanut/fluxgym): a thin wrapper around
# kohya-ss/sd-scripts' `flux_train_network.py` with proven low-VRAM profiles
# (12/16/20GB). We do NOT drive its Gradio UI — `subject_train.py` generates
# the SAME training invocation FluxGym's UI would generate for the 16GB
# profile and launches it headless as a subprocess (docs/FLUXGYM_SETUP.md has
# the install + the exact command shape). Every value is env-overridable so
# Phase-8 hardware tuning never edits code.

# Where FluxGym is installed in the offline bundle (gitignored with engines/).
# Layout per docs/FLUXGYM_SETUP.md:
#   engines/fluxgym/            the fluxgym checkout (app.py, models/, outputs/)
#   engines/fluxgym/sd-scripts/ the pinned kohya sd-scripts checkout (sd3 branch)
#   engines/fluxgym/env/        its own venv (its torch/deps differ from ours)
FLUXGYM_DIR: Path = Path(os.environ.get("OFFLINE_AI_FLUXGYM_DIR", str(ENGINES_DIR / "fluxgym")))
FLUXGYM_SDSCRIPTS_DIR: Path = Path(
    os.environ.get("OFFLINE_AI_FLUXGYM_SDSCRIPTS_DIR", str(FLUXGYM_DIR / "sd-scripts"))
)
# FluxGym's own venv interpreter (NOT the app's env/ — kohya pins its own
# torch/transformers). The training command is `<this python> -m accelerate ...`.
FLUXGYM_PYTHON_EXE: Path = Path(
    os.environ.get(
        "OFFLINE_AI_FLUXGYM_PYTHON_EXE",
        str(FLUXGYM_DIR / "env" / ("Scripts" if os.name == "nt" else "bin")
            / ("python.exe" if os.name == "nt" else "python")),
    )
)

# The four model files kohya's flux_train_network.py needs. Defaults follow
# FluxGym's own models/ layout; docs/FLUXGYM_SETUP.md recommends pointing the
# unet at THE SAME fp8 file the ComfyUI bundle ships (copy or NTFS hardlink)
# so the ~11GB base isn't duplicated — these env vars are how, without a code
# edit. NOTE: training requires the fp8 SAFETENSORS base; the GGUF Q5_K_S
# inference file cannot train (the risk-register row this task exists for).
FLUXGYM_BASE_MODEL: Path = Path(
    os.environ.get(
        "OFFLINE_AI_FLUXGYM_BASE_MODEL",
        str(FLUXGYM_DIR / "models" / "unet" / "flux1-dev-fp8.safetensors"),
    )
)
FLUXGYM_CLIP_L: Path = Path(
    os.environ.get(
        "OFFLINE_AI_FLUXGYM_CLIP_L",
        str(FLUXGYM_DIR / "models" / "clip" / "clip_l.safetensors"),
    )
)
FLUXGYM_T5XXL: Path = Path(
    os.environ.get(
        "OFFLINE_AI_FLUXGYM_T5XXL",
        str(FLUXGYM_DIR / "models" / "clip" / "t5xxl_fp16.safetensors"),
    )
)
FLUXGYM_VAE: Path = Path(
    os.environ.get(
        "OFFLINE_AI_FLUXGYM_VAE",
        str(FLUXGYM_DIR / "models" / "vae" / "ae.safetensors"),
    )
)

# The sandbox mock trainer (component_mode("fluxgym") == "mock"): a REAL
# subprocess (scripts/mock_fluxgym.py, stdlib-only, launched with THIS
# interpreter) that prints FluxGym/kohya-shaped progress lines and writes a
# valid minimal .safetensors — so launch/parse/collect run the true code path.
FLUXGYM_MOCK_SCRIPT: Path = Path(
    os.environ.get("OFFLINE_AI_FLUXGYM_MOCK_SCRIPT", str(SCRIPTS_DIR / "mock_fluxgym.py"))
)
# Synthetic steps-per-epoch + per-step pause for the mock run. 0 delay keeps
# pytest instant; the demo raises it so the loss curve visibly advances.
FLUXGYM_MOCK_STEPS_PER_EPOCH: int = int(
    os.environ.get("OFFLINE_AI_FLUXGYM_MOCK_STEPS_PER_EPOCH", 6)
)
FLUXGYM_MOCK_STEP_DELAY_S: float = float(
    os.environ.get("OFFLINE_AI_FLUXGYM_MOCK_STEP_DELAY_S", 0.0)
)

# --- Model-Manager wiring ---------------------------------------------------
# Training acquires the `lora_train` MODEL_TABLE row EXCLUSIVELY under its own
# product id. The distinct id matters twice: (1) acquiring it trips the
# one-product-at-a-time rule, so whatever Image Studio had resident (e.g. the
# VLM from the captioning step) unloads BEFORE training starts; (2) it is
# deliberately NOT registered with the idle policy, so the ~5-min service
# sweep can never kill an overnight run — only completion, the Cancel button,
# or Release VRAM (whose unloader aborts the subprocess) end it.
IMAGE_STUDIO_TRAIN_KEY: str = "lora_train"
IMAGE_STUDIO_TRAIN_PRODUCT_ID: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_TRAIN_PRODUCT_ID", "image_studio_training"
)

# --- The shared LoRA store (§4.5: "loras/ — shared LoRA store") --------------
# Finished .safetensors land here with a JSON sidecar (trigger word, kind,
# preset). Task 2.8's Infer picker lists this store; the download endpoint
# serves strictly from inside it. Survives session wipes BY DESIGN (a trained
# LoRA is a durable artifact like a KB document, not a live input — the
# training photos themselves ARE wiped: the dataset dir is deleted after the
# run). For ComfyUI inference the store is REFERENCED, not duplicated: point
# an `extra_model_paths.yaml` loras entry at it (docs/FLUXGYM_SETUP.md).
IMAGE_STUDIO_LORAS_DIR: Path = Path(
    os.environ.get(
        "OFFLINE_AI_IMAGE_STUDIO_LORAS_DIR",
        str(PRODUCTS_DIR / "image_studio" / "loras"),
    )
)

# Per-run working folders (dataset + generated config + trainer log + raw
# outputs). Gitignored; OUTSIDE the session temp tree on purpose — a session
# wipe (leaving the page) must never delete the dataset out from under a
# running overnight job. The dataset (the user's photos) is deleted when the
# run reaches a terminal state; the config + log are kept for Phase-8
# debugging.
IMAGE_STUDIO_TRAIN_RUNS_DIR: Path = Path(
    os.environ.get(
        "OFFLINE_AI_IMAGE_STUDIO_TRAIN_RUNS_DIR", str(BASE_DIR / "training_runs")
    )
)

# --- Person vs Object presets (the documented choices) -----------------------
# Sized for the design's 10–30 training images at batch size 1 on the 16GB
# low-VRAM profile. total steps = images x num_repeats x epochs.
#
#  * person: network_dim (LoRA rank) 16 — facial identity needs more capacity
#    than FluxGym's dim-4 default (community consensus for Flux face LoRAs is
#    16–32; 16 keeps the file ~150MB and trains in one night); lr 8e-4 —
#    FluxGym's proven default for adafactor; 16 epochs x 10 repeats -> 1600
#    steps at 10 images / 4800 at 30 (~2–5h at the profile's ~2–4 s/it — the
#    "train overnight" sizing).
#  * object: network_dim 8 — products/props carry less fine detail, and the
#    smaller rank both halves the file and resists overfitting a small set;
#    12 epochs x 8 repeats -> 960–2880 steps (objects converge faster; more
#    risks "burning" the concept).
#
# resolution 512 is FluxGym's default TRAINING resolution: Flux LoRAs trained
# at 512 generalize to 1024 inference, and 512 roughly halves both VRAM and
# step time vs 1024 on a 16GB card. All env-overridable via the single JSON
# blob (Phase-8 tuning without a code edit).
IMAGE_STUDIO_TRAIN_PRESETS: dict[str, dict] = {
    "person": {
        "network_dim": 16,
        "learning_rate": "8e-4",
        "max_train_epochs": 16,
        "num_repeats": 10,
        "resolution": 512,
    },
    "object": {
        "network_dim": 8,
        "learning_rate": "8e-4",
        "max_train_epochs": 12,
        "num_repeats": 8,
        "resolution": 512,
    },
}
_presets_override = os.environ.get("OFFLINE_AI_IMAGE_STUDIO_TRAIN_PRESETS")
if _presets_override:
    import json as _json

    IMAGE_STUDIO_TRAIN_PRESETS.update(_json.loads(_presets_override))

# Deterministic training seed (FluxGym default) + how many epochs between
# checkpoint saves. 0 = save only the final epoch's LoRA (half-trained
# checkpoints just eat the small disk budget; Phase 8 can dial it up to
# compare epochs).
IMAGE_STUDIO_TRAIN_SEED: int = int(os.environ.get("OFFLINE_AI_IMAGE_STUDIO_TRAIN_SEED", 42))
IMAGE_STUDIO_TRAIN_SAVE_EVERY_N_EPOCHS: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_TRAIN_SAVE_EVERY_N_EPOCHS", 0)
)

# The pollable job's loss curve: every parsed `avr_loss` sample lands in
# `meta.loss_history` as [step, loss]. Past this cap the history is thinned
# (every 2nd point dropped) so a 5000-step overnight run can't grow the poll
# payload without bound while the curve keeps its shape.
IMAGE_STUDIO_TRAIN_LOSS_POINTS: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_TRAIN_LOSS_POINTS", 200)
)

# --- VLM auto-captioning (caption.py) ----------------------------------------
# FluxGym's UI captions with Florence-2; we use the design's single brain (the
# Qwen2.5-VL VLM, MODEL_TABLE "vlm") instead — one less model in the bundle,
# same job (§4.2b: "FluxGym; VLM captioning"). One image per prompt, the
# standard memory guard (downscale to VLM_IMAGE_MAX_LONG_EDGE, image cap)
# applied inside the client. Captions are one line, FluxGym-style: the unique
# trigger token FIRST, then the description (dataset keep_tokens=1 protects
# the trigger; shuffle stays off).
IMAGE_STUDIO_CAPTION_PROMPT_PERSON: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_CAPTION_PROMPT_PERSON",
    "Write one line describing this photo of a person for image-generation "
    "training: pose, expression, clothing, setting, lighting, framing. Do NOT "
    "state their identity or name. Plain descriptive words only, no lists, "
    "no quotes.",
)
IMAGE_STUDIO_CAPTION_PROMPT_OBJECT: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_CAPTION_PROMPT_OBJECT",
    "Write one line describing this photo of an object for image-generation "
    "training: what it is, materials, colours, angle, background, lighting. "
    "Plain descriptive words only, no lists, no quotes.",
)
IMAGE_STUDIO_CAPTION_MAX_TOKENS: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_CAPTION_MAX_TOKENS", 96)
)


# ---------------------------------------------------------------------------
# 15g. Image Studio — Custom Subject inference (Task 2.8: LoRA upload +
#      generate)
# ---------------------------------------------------------------------------
# `01_PROJECT_DESIGN.md` §4.2b row "Custom Subject — inference": Flux.1-dev
# **fp8** (the SAME base + key as Generate, `IMAGE_STUDIO_GEN_PRIMARY_KEY`) +
# a trained/uploaded `.safetensors` LoRA. This is deliberately a small delta
# on Task 2.3's Generate T2I plumbing (`backend/products/image_studio/
# subject_infer.py`): no separate Model-Manager row for the LoRA (like
# Try-On's CatVTON LoRA, it attaches inside the workflow via
# `LoraLoaderModelOnly`, so the meter shows only the ~11GB fp8 base) and no
# documented Q5_K_S OOM fallback (the design doc's row names none — a small
# LoRA rides comfortably inside the fp8 headroom Generate T2I already fits).
IMAGE_STUDIO_SUBJECT_INFER_DEFAULT_STRENGTH: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_SUBJECT_INFER_DEFAULT_STRENGTH", 0.8)
)
IMAGE_STUDIO_SUBJECT_INFER_MIN_STRENGTH: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_SUBJECT_INFER_MIN_STRENGTH", 0.0)
)
IMAGE_STUDIO_SUBJECT_INFER_MAX_STRENGTH: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_SUBJECT_INFER_MAX_STRENGTH", 1.5)
)

# The "upload an external LoRA" slot (§4.4: "or upload a LoRA and generate").
# It lands in the SAME shared store Task 2.7 writes to (`IMAGE_STUDIO_LORAS_DIR`)
# via `subject_infer.publish_uploaded_lora` -- immediately visible in the Infer
# picker, downloadable, and reusable, exactly like a trained LoRA (the
# dev-machine manual-import path documented in `docs/FLUXGYM_SETUP.md` §4, now
# also reachable from the UI). Flux LoRAs at the trainer's documented ranks
# (dim 16/8) run ~50-300MB; the cap is generous headroom above that, not a
# tight fit, so a legitimate LoRA is never rejected for size.
IMAGE_STUDIO_SUBJECT_INFER_MAX_UPLOAD_MB: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_SUBJECT_INFER_MAX_UPLOAD_MB", 512)
)


# ---------------------------------------------------------------------------
# 15h. Image Studio — Face swap (ReActor) + child-face novelty (PuLID-Flux)
#      (Task 2.9)
# ---------------------------------------------------------------------------
# `01_PROJECT_DESIGN.md` §4.2 "Face swap; child-face 'guess' (novelty)", §4.2b
# row "Child-face novelty (blend)", and Appendix C (ReActor/InsightFace are
# research/non-commercial -- fine for the personal use assumed here). Consumed by
# `backend/products/image_studio/service.py`'s `faceswap` / `childface` endpoints
# and the recipes `workflows/{faceswap,childface}.json`.
#
# Two distinct tasks share one pane (the frontend's Face Swap view with a
# swap/child-face sub-mode toggle):
#   * FACE SWAP -- ReActor's `ReActorFaceSwap` node swaps a source face onto a
#     target photo (InSwapper ONNX + InsightFace), with an OPTIONAL GFPGAN
#     restore pass. **Base-independent**: its own small `image_faceswap`
#     MODEL_TABLE row loads NO Flux checkpoint, so the meter never shows an 11GB
#     footprint -- the Task-2.9 "Done when": "face swap runs without the Flux
#     base loaded".
#   * CHILD-FACE NOVELTY -- PuLID-Flux (+ EVA-CLIP + InsightFace AntelopeV2) on
#     the Flux **GGUF Q5_K_S** control base (`image_control`, SHARED with
#     sketch/style, Task 2.5): two parent face embeddings are blended (two
#     chained `ApplyPulidFlux` passes) with an age/child-conditioned prompt. A
#     clearly-labelled NOVELTY -- "For fun -- not a prediction."

# --- Face swap (ReActor, base-independent) ---------------------------------
IMAGE_STUDIO_FACESWAP_KEY: str = "image_faceswap"  # ReActor + InsightFace (no Flux base)
# The InSwapper ONNX swap model (in models/insightface/, COMFY_AUX_MODEL_FILES)
# and ReActor's face detector. Blind-authored per §5 (reconciled in Phase 8).
IMAGE_STUDIO_FACESWAP_SWAP_MODEL: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_FACESWAP_SWAP_MODEL", "inswapper_128.onnx"
)
IMAGE_STUDIO_FACESWAP_FACE_DETECTION: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_FACESWAP_FACE_DETECTION", "retinaface_resnet50"
)
# The OPTIONAL GFPGAN restore pass (§4.2 "optional GFPGAN restore pass"): the
# SAME GFPGANv1.4.pth the base-independent Edit face-restore mode uses (Task
# 2.4), applied by a chained `ReActorRestoreFace` node. `restore` defaults ON
# (a swapped face usually benefits from a restore); when OFF the service injects
# visibility 0.0 so the node is inert (the graph is static -- truly pruning it
# is a Phase-8 optimisation, mirroring Generate's strength-0 ControlNet).
IMAGE_STUDIO_FACESWAP_RESTORE_MODEL: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_FACESWAP_RESTORE_MODEL", "GFPGANv1.4.pth"
)
IMAGE_STUDIO_FACESWAP_RESTORE_DEFAULT: bool = _env_flag(
    "OFFLINE_AI_IMAGE_STUDIO_FACESWAP_RESTORE_DEFAULT", True
)
IMAGE_STUDIO_FACESWAP_RESTORE_VISIBILITY: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_FACESWAP_RESTORE_VISIBILITY", 1.0)
)
IMAGE_STUDIO_FACESWAP_CODEFORMER_WEIGHT: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_FACESWAP_CODEFORMER_WEIGHT", 0.5)
)

# --- Child-face novelty (PuLID-Flux on Q5_K_S) -----------------------------
# The base is the SAME Flux GGUF Q5_K_S control base sketch/style use
# (`image_control`), so acquiring it swaps out any warm fp8/Fill base and the
# meter shows the Q5_K_S footprint; PuLID/EVA-CLIP/InsightFace attach inside the
# workflow (not their own Model-Manager row, like the CatVTON LoRA / IP-Adapter).
IMAGE_STUDIO_CHILDFACE_KEY: str = "image_control"  # Flux.1-dev GGUF Q5_K_S (shared with sketch/style)
# The PuLID-Flux identity model (in models/pulid/, COMFY_AUX_MODEL_FILES). EVA-CLIP
# and InsightFace AntelopeV2 load via their own PuLID loader nodes (a provider
# enum / hard-coded repo, NOT a filename widget), so only this file is validated
# against the manifest. Blind-authored per §5 (reconciled in Phase 8).
IMAGE_STUDIO_CHILDFACE_PULID_FILE: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_CHILDFACE_PULID_FILE", "pulid_flux_v0.9.1.safetensors"
)
IMAGE_STUDIO_CHILDFACE_STEPS: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_CHILDFACE_STEPS", 25)
)
IMAGE_STUDIO_CHILDFACE_GUIDANCE: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_CHILDFACE_GUIDANCE", 4.0)
)
# How strongly each parent's identity is applied (the blend). Two chained
# `ApplyPulidFlux` passes at ~equal weight blend the two faces roughly evenly;
# the pair is env-overridable so Phase 8 can tune the mix.
IMAGE_STUDIO_CHILDFACE_PULID_WEIGHT_A: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_CHILDFACE_PULID_WEIGHT_A", 0.9)
)
IMAGE_STUDIO_CHILDFACE_PULID_WEIGHT_B: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_CHILDFACE_PULID_WEIGHT_B", 0.9)
)
# Output canvas (square by default). Clamped by the shared CN edge clamps
# (IMAGE_STUDIO_CN_MIN_EDGE..MAX_EDGE, floored to /16) like the other Q5_K_S tasks.
IMAGE_STUDIO_CHILDFACE_DEFAULT_EDGE: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_CHILDFACE_DEFAULT_EDGE", 1024)
)
# The age slider bounds (a child, so 0-17; default 6). The frontend's
# `#childface-age` range mirrors these; the endpoint clamps into them.
IMAGE_STUDIO_CHILDFACE_MIN_AGE: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_CHILDFACE_MIN_AGE", 0)
)
IMAGE_STUDIO_CHILDFACE_MAX_AGE: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_CHILDFACE_MAX_AGE", 17)
)
IMAGE_STUDIO_CHILDFACE_DEFAULT_AGE: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_CHILDFACE_DEFAULT_AGE", 6)
)
# The age -> descriptive-noun bands the age-conditioned prompt uses. Each entry
# is (inclusive-max-age, noun); the first band whose max >= age wins. Age 0 gets
# a dedicated "newborn baby" phrase (a "0-year-old baby" reads oddly). Tunable as
# one JSON blob for Phase-8 prompt work.
IMAGE_STUDIO_CHILDFACE_AGE_BANDS: tuple[tuple[int, str], ...] = (
    (1, "baby"),
    (4, "toddler"),
    (9, "young child"),
    (12, "child"),
    (17, "teenager"),
)
IMAGE_STUDIO_CHILDFACE_NEWBORN_PHRASE: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_CHILDFACE_NEWBORN_PHRASE", "a newborn baby"
)
# The age/child-conditioned prompt. `{age_phrase}` is filled with e.g. "a
# 6-year-old young child" (or the newborn phrase at age 0). The child's face
# itself comes from the blended parent identities (PuLID), so the prompt only
# sets age, framing, and photographic quality.
IMAGE_STUDIO_CHILDFACE_PROMPT_TEMPLATE: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_CHILDFACE_PROMPT_TEMPLATE",
    "a photorealistic studio portrait photograph of {age_phrase}, front-facing, "
    "looking at the camera, natural skin, soft even lighting, plain neutral "
    "background, sharp focus, high detail",
)
IMAGE_STUDIO_CHILDFACE_NEGATIVE_PROMPT: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_CHILDFACE_NEGATIVE_PROMPT",
    "blurry, deformed, disfigured, extra faces, text, watermark, adult, elderly",
)
# The novelty disclaimer surfaced in the UI + carried in the job meta. Kept in
# config so the Python side and the static page cite the SAME words (§4.2:
# "label the UI clearly: 'For fun -- not a prediction.'").
IMAGE_STUDIO_CHILDFACE_DISCLAIMER: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_CHILDFACE_DISCLAIMER", "For fun -- not a prediction."
)
# Peak-VRAM ESTIMATE overhead the PuLID stack (PuLID-Flux + EVA-CLIP + InsightFace
# AntelopeV2) adds on top of the Q5_K_S base, for the per-run "<16GB" log line
# (mirrors the Task-2.5 IMAGE_STUDIO_CN_* estimates). The REAL peak is a Phase-8
# nvidia-smi measurement (docs/DEFERRED_VERIFICATION.md).
IMAGE_STUDIO_CHILDFACE_PULID_VRAM_GB: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_CHILDFACE_PULID_VRAM_GB", 3.0)
)


# ---------------------------------------------------------------------------
# 15i. Image Studio -> Virtual Staging -- structure extraction (Task 3.1)
# ---------------------------------------------------------------------------
# `01_PROJECT_DESIGN.md` §4.2 "Virtual Staging" and §4.3 ("MistoLine Flux for
# lineart/straight-line -- the MLSD-equivalent for architecture"), `02_DEVELOP
# MENT_PLAN.md` Phase 3. Consumed by `backend/products/image_studio/virtual_
# staging/structure.py` + `.../virtual_staging/service.py`.
#
# From one uploaded room photo, structure extraction produces the two control
# maps that keep a staged room's geometry LOCKED so furniture/style changes
# never warp the walls (geometry drift is Phase 3's risk #1):
#   1. an MLSD/lineart map -- straight architectural lines (walls, windows,
#      door frames) -- fed to **MistoLine Flux** (the MLSD-equivalent);
#   2. a **depth** map -- fed to **ControlNet Union Pro 2.0**'s depth mode.
# Both are cached per upload (structure.py) so every later staging op (furnish/
# restyle/exterior/place-furniture/multi-view, Tasks 3.2-3.4) reuses them
# without re-preprocessing.
#
# This is base-independent: the controlnet_aux preprocessors are small and load
# NO Flux checkpoint, so the Model-Manager key here is its own small row
# (image_structure), acquired the way the base-independent Edit tools are.
IMAGE_STUDIO_STRUCTURE_KEY: str = "image_structure"  # controlnet_aux preprocessors (no Flux base)

# The working resolution the photo is downscaled to BEFORE preprocessing
# (handle portrait/landscape + large photos): the LONG edge is capped here and
# the aspect ratio preserved, each edge floored to a multiple of 16 (the maps
# feed Flux latents downstream, which are /16). Default 1024 = the staging
# working resolution the design's stability/VRAM math is stated at (§4.3), and
# matches IMAGE_STUDIO_CN_DEFAULT_EDGE so a map lines up with the staging canvas.
# A small photo is NOT upscaled (min-edge floor only guards degenerate inputs).
IMAGE_STUDIO_STRUCTURE_WORKING_EDGE: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_STRUCTURE_WORKING_EDGE", 1024)
)
IMAGE_STUDIO_STRUCTURE_MIN_EDGE: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_STRUCTURE_MIN_EDGE", 16)
)

# The line-map preprocessors: a controlnet_aux `AIO_Preprocessor` `preprocessor`
# string. MLSD (straight architectural lines) is the default -- it is what the
# design leads with for architecture/interiors; lineart is the softer general
# alternative. Mirrors IMAGE_STUDIO_SKETCH_PREPROCESSORS (sketch-to-image, Task
# 2.5) so the same blind-authored names are reconciled ONCE in Phase 8 (§5).
IMAGE_STUDIO_STRUCTURE_LINE_PREPROCESSORS: dict[str, str] = {
    "mlsd": "M-LSDPreprocessor",
    "lineart": "LineArtPreprocessor",
}
IMAGE_STUDIO_STRUCTURE_DEFAULT_LINE: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_STRUCTURE_DEFAULT_LINE", "mlsd"
)
# The depth preprocessor (controlnet_aux `AIO_Preprocessor`). Depth-Anything-V2
# is the modern default; matches IMAGE_STUDIO_STYLE_STRUCTURE["depth"] (Task 2.5)
# so it, too, reconciles once. Depth has a single option (no user choice needed).
IMAGE_STUDIO_STRUCTURE_DEPTH_PREPROCESSOR: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_STRUCTURE_DEPTH_PREPROCESSOR", "DepthAnythingV2Preprocessor"
)

# The two preprocess-only recipes (LoadImage -> AIO_Preprocessor -> SaveImage;
# NO Flux base, NO sampler) the REAL path runs through the ComfyUI driver.
IMAGE_STUDIO_STRUCTURE_LINE_WORKFLOW: str = "structure_lines"
IMAGE_STUDIO_STRUCTURE_DEPTH_WORKFLOW: str = "structure_depth"

# The estimated peak VRAM while a structure map is extracted lives in ONE place
# -- the MODEL_TABLE["image_structure"] row's `vram_gb` (~1.5GB, base-independent:
# the small preprocessor only, NOT the ~8GB Flux base). That is what
# `model_manager.estimated_vram_gb()` reports to the meter + the job meta, so
# (like every other base-independent tool -- faceswap/removebg/upscale) it is the
# single source of truth; there is no separate knob that could silently diverge
# from it. Phase 8 reconciles the measured peak by editing that row.

# The controlnet_aux preprocessor weights the OFFLINE BUNDLE must ship for the
# REAL path (Phase 8). These are NOT loader-widget filenames -- the
# `AIO_Preprocessor` node names its preprocessor by string and loads the model
# itself into its own cache -- so they are NOT in COMFY_AUX_MODEL_FILES (the
# driver never validates a loader widget against them) and NOT in the
# image_structure MODEL_TABLE row's `files`. This tuple DOCUMENTS what to place
# in the controlnet_aux model cache; the exact filenames + cache path are a
# Phase-8 reconciliation item (docs/DEFERRED_VERIFICATION.md). Env-overridable.
IMAGE_STUDIO_STRUCTURE_PREPROCESSOR_MODELS: tuple[str, ...] = tuple(
    os.environ.get(
        "OFFLINE_AI_IMAGE_STUDIO_STRUCTURE_PREPROCESSOR_MODELS",
        " ".join(
            (
                "mlsd_large_512_fp32.pth",       # MLSD straight-line detector
                "depth_anything_v2_vitl.pth",    # Depth-Anything-V2 (large)
                "sk_model.pth",                  # lineart (detail) -- optional alt
                "sk_model2.pth",                 # lineart (coarse)  -- optional alt
            )
        ),
    ).split()
)

# --- Mock (sandbox) representative-map tuning ------------------------------
# The MOCK path (structure.py, component_mode('structure') == 'mock') produces
# genuinely-usable maps from the ACTUAL photo with pure Pillow -- NOT the generic
# labelled ComfyUI placeholder -- so the UI structure preview and the "inspect
# extraction quality" goal are demonstrable in the sandbox (the tryon_prep.py
# precedent: a real output, not a stub). Real MLSD/depth quality is deferred to
# Phase 8. These tune that mock only; ignored once the mode is 'real'.
#   * line map: edge-detect -> autocontrast -> threshold to crisp white lines on
#     black (the canny/MLSD-style convention). Higher threshold = sparser lines.
IMAGE_STUDIO_STRUCTURE_MOCK_LINE_THRESHOLD: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_STRUCTURE_MOCK_LINE_THRESHOLD", 40)
)
#   * depth map: a smooth grayscale proxy = heavily-blurred luminance blended
#     with a vertical near/far gradient (a heuristic, honestly a proxy -- real
#     monocular depth needs the model). Larger blur = smoother "depth".
IMAGE_STUDIO_STRUCTURE_MOCK_DEPTH_BLUR: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_STRUCTURE_MOCK_DEPTH_BLUR", 6.0)
)
# How strongly the vertical near/far gradient is blended into the mock depth
# proxy (0 = luminance only; 1 = gradient only). Interior rooms tend nearer at
# the bottom (floor) -- the gradient encodes that plausible prior.
IMAGE_STUDIO_STRUCTURE_MOCK_DEPTH_GRADIENT: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_STRUCTURE_MOCK_DEPTH_GRADIENT", 0.35)
)


# ---------------------------------------------------------------------------
# 15j. Image Studio -> Virtual Staging -- furnish / restyle / exterior (Task 3.2 ⭐)
# ---------------------------------------------------------------------------
# `01_PROJECT_DESIGN.md` §4.2 "Virtual Staging", §4.2b row "Virtual Staging"
# (Flux GGUF Q5_K_S + MistoLine lineart + Union depth + IP-Adapter, sequential),
# §4.3's VRAM note; `02_DEVELOPMENT_PLAN.md` Phase 3 (geometry drift is risk #1).
# Consumed by `backend/products/image_studio/virtual_staging/staging.py` +
# `.../virtual_staging/service.py` (the furnish/restyle/exterior endpoints).
#
# The #1-priority workflow's core generation step. Two recipes (per mode in
# IMAGE_STUDIO_STAGING_MODE_SAMPLER below):
#   * furnish + restyle -- FLUX.1 Fill re-draws a band over the floor of the
#     photo with the Union depth ControlNet (`fill_band.json`) on the Fill base
#     `image_place` (IMAGE_STUDIO_PLACE_*_UNET, Q4_K_M on OOM). KI-109.
#   * exterior -- MistoLine (lineart/MLSD, straight architectural lines) +
#     ControlNet Union Pro 2.0 (depth) conditioned on the Task-3.1 structure maps
#     on the shared Flux.1-dev **GGUF Q5_K_S** control base (`image_control`,
#     shared with sketch/style/child-face) with T5 offloaded to system RAM;
#     Q4_K_M on OOM.
# Before the render the VLM (`vlm`, swapped out before FLUX loads) names the
# photo's floor (furnish/restyle) and describes an optional style reference;
# both go into the prompt as text (describe.py). There is no IP-Adapter pass:
# KI-111.
IMAGE_STUDIO_STAGING_KEY: str = "image_control"  # Flux.1-dev GGUF Q5_K_S (shared)

# --- The two geometry-locking ControlNets (conditioned on the Task-3.1 maps) --
# The lineart CN keeps the hard architectural edges (walls/windows/door frames);
# the depth CN keeps the 3D plane layout. Both filenames are already in
# COMFY_AUX_MODEL_FILES (MistoLine + Union Pro 2.0). The Union type injected for
# the depth pass mirrors IMAGE_STUDIO_STYLE_STRUCTURE["depth"] (reconcile once).
IMAGE_STUDIO_STAGING_UNION_DEPTH_TYPE: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_STAGING_UNION_DEPTH_TYPE", "depth"
)
# How many ControlNets co-reside in the geometry pass (MistoLine + Union depth).
# Drives the per-pass VRAM estimate (base + N x ControlNet) -- the number that
# makes the SEQUENTIAL split necessary (base + 2 CN + IP-Adapter busts 16GB).
IMAGE_STUDIO_STAGING_CONTROLNET_COUNT: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_STAGING_CONTROLNET_COUNT", 2)
)

# --- Control-strength sliders (structure fidelity vs. creativity) -----------
# Two UI sliders, both in [0,1], with SAFE DEFAULTS BIASED TOWARD GEOMETRY
# FIDELITY (geometry drift is Phase 3's risk #1):
#   * structure_fidelity -> the ControlNet `strength` for BOTH CNs. It maps
#     linearly onto [MIN_CONTROL_STRENGTH, MAX_CONTROL_STRENGTH]; the floor is
#     deliberately HIGH (0.5) so even the most "creative" setting still locks
#     walls/windows/doors meaningfully -- the slider trades fidelity for
#     creativity, never abandons the structure.
#   * creativity -> how far the render may diverge from the source: for the
#     img2img modes (restyle/exterior) it is the sampler `denoise`; for furnish
#     (generated from the locked structure, empty latent) it loosens prompt
#     adherence (`guidance`) instead.
IMAGE_STUDIO_STAGING_MIN_CONTROL_STRENGTH: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_STAGING_MIN_CONTROL_STRENGTH", 0.5)
)
IMAGE_STUDIO_STAGING_MAX_CONTROL_STRENGTH: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_STAGING_MAX_CONTROL_STRENGTH", 1.0)
)
IMAGE_STUDIO_STAGING_DEFAULT_STRUCTURE_FIDELITY: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_STAGING_DEFAULT_STRUCTURE_FIDELITY", 0.85)
)
# The depth CN's strength is scaled relative to the lineart CN's: the lineart
# carries the hard edges (weighted full), depth is a softer 3D-plane assist.
IMAGE_STUDIO_STAGING_DEPTH_STRENGTH_FACTOR: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_STAGING_DEPTH_STRENGTH_FACTOR", 0.8)
)
IMAGE_STUDIO_STAGING_DEFAULT_CREATIVITY: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_STAGING_DEFAULT_CREATIVITY", 0.35)
)

# --- Per-mode recipe + sampler shape ---------------------------------------
# Two recipes (`"recipe"`; a mode without one is "control"):
#
# "fill_band" (furnish + restyle, since 2026-12-11, KI-109) -- FLUX.1 Fill
#   re-draws a BAND over the floor (from `band_top` x height to the bottom) of
#   the photo itself, with the Union depth ControlNet at `depth`
#   (workflows/fill_band.json: the Fill base `image_place`, guidance
#   IMAGE_STUDIO_PLACE_GUIDANCE, denoise 1.0). Everything above the band is the
#   photo (a VAE round trip, ~2.6/255). Real runs on 3 rooms x 2 seeds: furnish
#   from 45 % down at depth 0.75 put a full set of furniture in every room and
#   kept windows, doors and the ceiling; restyle from 40 % down at depth 0.5
#   re-drew the furniture in the new style on the old layout. The old
#   "control" recipe furnished from an empty latent and the depth map of an
#   EMPTY room held the floor empty (KI-109: no furniture), and its restyle
#   kept the old furniture. Slider mapping (not measured away from the
#   defaults): structure fidelity scales `depth` by control_strength(fidelity)
#   / control_strength(default); creativity moves the band top by `band_span`
#   per unit away from the default creativity (more creativity -> a taller
#   band), clamped to [band_top_min, band_top_max].
# "control" (exterior) -- the Flux.1-dev control base `image_control` with
#   MistoLine + Union depth. img2img at a conservative denoise band driven by
#   creativity (keep the house, dress its setting). The old furnish recipe
#   (`{"recipe": "control", "workflow": "furnish", "latent": "empty",
#   "denoise": 1.0, "guidance_min": 2.5, "guidance_max": 4.5}`) and restyle
#   recipe (`{"recipe": "control", "workflow": "restyle", "latent": "img2img",
#   "denoise_min": 0.6, "denoise_max": 0.9, "guidance": 3.5}`) stay reachable
#   through the env JSON blob below (it replaces a mode's whole entry).
IMAGE_STUDIO_STAGING_MODE_SAMPLER: dict[str, dict] = {
    "furnish": {
        "recipe": "fill_band", "workflow": "fill_band", "latent": "fill",
        "band_top": 0.45, "band_span": 0.2, "band_top_min": 0.25, "band_top_max": 0.6,
        "depth": 0.75,
    },
    "restyle": {
        "recipe": "fill_band", "workflow": "fill_band", "latent": "fill",
        "band_top": 0.40, "band_span": 0.2, "band_top_min": 0.25, "band_top_max": 0.6,
        "depth": 0.5,
    },
    "exterior": {
        "recipe": "control", "workflow": "exterior", "latent": "img2img",
        "denoise_min": 0.45, "denoise_max": 0.75, "guidance": 3.5,
    },
}
_staging_sampler_override = os.environ.get("OFFLINE_AI_IMAGE_STUDIO_STAGING_MODE_SAMPLER")
if _staging_sampler_override:
    import json as _json

    IMAGE_STUDIO_STAGING_MODE_SAMPLER.update(_json.loads(_staging_sampler_override))

# Sampler step count (Flux.1-dev norms; staging wants clean detail).
IMAGE_STUDIO_STAGING_STEPS: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_STAGING_STEPS", 28)
)

# --- Style presets: prompt fragment + OPTIONAL interior style LoRA ----------
# `01_PROJECT_DESIGN.md` §4.2b: presets "map to prompt fragments + optional
# interior style LoRAs from loras/". Each preset carries a `prompt` fragment
# (always applied) and an OPTIONAL `lora` filename in the shared LoRA store
# (`IMAGE_STUDIO_LORAS_DIR`, §4.5). The LoRA is resolved AT RUN TIME against the
# store and attached only if the file actually exists (staging.py); by default
# every preset ships with `lora=None` (prompt-only) because the interior LoRAs
# are optional Civitai downloads (Phase 8), NOT part of the offline bundle
# manifest -- so a missing LoRA is never an error, the preset simply runs
# prompt-only. Operators point a preset at a store LoRA via the env JSON blob
# below (no code edit). `lora_strength` applies when a LoRA IS attached.
IMAGE_STUDIO_STAGING_STYLE_PRESETS: dict[str, dict] = {
    "modern": {
        "label": "Modern",
        "prompt": "modern contemporary interior design, clean straight lines, "
                  "uncluttered, sleek furniture, matte finishes",
        "lora": None, "lora_strength": 0.8,
    },
    "scandinavian": {
        "label": "Scandinavian",
        "prompt": "Scandinavian interior design, light natural wood, white walls, "
                  "cozy minimal hygge styling, functional furniture",
        "lora": None, "lora_strength": 0.8,
    },
    "farmhouse": {
        "label": "Farmhouse",
        "prompt": "modern farmhouse interior design, rustic reclaimed wood, "
                  "shiplap accents, warm cozy country styling, wrought-iron details",
        "lora": None, "lora_strength": 0.8,
    },
    "luxury": {
        "label": "Luxury",
        "prompt": "luxury high-end interior design, elegant refined furnishings, "
                  "marble and brass accents, plush textures, statement lighting",
        "lora": None, "lora_strength": 0.8,
    },
    "minimalist": {
        "label": "Minimalist",
        "prompt": "minimalist interior design, spare and calm, a few carefully "
                  "chosen pieces, neutral tones, lots of negative space",
        "lora": None, "lora_strength": 0.8,
    },
    "industrial": {
        "label": "Industrial",
        "prompt": "industrial loft interior design, exposed brick and ductwork, "
                  "raw concrete, black metal, leather and aged wood",
        "lora": None, "lora_strength": 0.8,
    },
    "midcentury": {
        "label": "Mid-century modern",
        "prompt": "mid-century modern interior design, walnut wood, tapered legs, "
                  "warm retro palette, iconic 1960s furniture silhouettes",
        "lora": None, "lora_strength": 0.8,
    },
    "coastal": {
        "label": "Coastal",
        "prompt": "coastal interior design, breezy and light, white and soft blue, "
                  "natural linen and rattan, relaxed beach-house styling",
        "lora": None, "lora_strength": 0.8,
    },
    "bohemian": {
        "label": "Bohemian",
        "prompt": "bohemian interior design, layered textiles, rattan and macrame, "
                  "plants, warm eclectic patterns, relaxed collected styling",
        "lora": None, "lora_strength": 0.8,
    },
    "traditional": {
        "label": "Traditional",
        "prompt": "traditional interior design, classic tailored furniture, warm "
                  "wood tones, symmetrical arrangement, tasteful timeless decor",
        "lora": None, "lora_strength": 0.8,
    },
}
_staging_presets_override = os.environ.get("OFFLINE_AI_IMAGE_STUDIO_STAGING_STYLE_PRESETS")
if _staging_presets_override:
    import json as _json

    IMAGE_STUDIO_STAGING_STYLE_PRESETS.update(_json.loads(_staging_presets_override))
IMAGE_STUDIO_STAGING_DEFAULT_STYLE: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_STAGING_DEFAULT_STYLE", "modern"
)
# The applied LoRA strength is clamped into this range (a defensive bound on the
# per-preset `lora_strength` / any request override).
IMAGE_STUDIO_STAGING_MAX_LORA_STRENGTH: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_STAGING_MAX_LORA_STRENGTH", 1.5)
)

# --- Room types (the furnish/restyle subject) ------------------------------
# Each maps to a prompt fragment naming the room + its typical furniture, so the
# furnishing prompt is concrete. "auto" contributes nothing (let the model read
# the room from the structure). Env-overridable JSON blob.
IMAGE_STUDIO_STAGING_ROOM_TYPES: dict[str, dict] = {
    "living_room": {"label": "Living room",
                    "prompt": "a living room with a sofa, armchairs, a coffee "
                              "table, a rug, and soft lighting"},
    "bedroom": {"label": "Bedroom",
                "prompt": "a bedroom with a made bed, nightstands, a dresser, "
                          "and warm lighting"},
    "kitchen": {"label": "Kitchen",
                "prompt": "a kitchen with clean counters, tasteful accessories, "
                          "and bar stools"},
    "dining_room": {"label": "Dining room",
                    "prompt": "a dining room with a dining table, chairs, and a "
                              "centerpiece"},
    "bathroom": {"label": "Bathroom",
                 "prompt": "a bathroom with fresh towels, plants, and tidy "
                           "styled accessories"},
    "home_office": {"label": "Home office",
                    "prompt": "a home office with a desk, an ergonomic chair, "
                              "shelving, and task lighting"},
    "nursery": {"label": "Nursery / kids room",
                "prompt": "a nursery with a crib, soft rug, and gentle decor"},
    "auto": {"label": "Auto (read the room)", "prompt": ""},
}
_staging_rooms_override = os.environ.get("OFFLINE_AI_IMAGE_STUDIO_STAGING_ROOM_TYPES")
if _staging_rooms_override:
    import json as _json

    IMAGE_STUDIO_STAGING_ROOM_TYPES.update(_json.loads(_staging_rooms_override))
IMAGE_STUDIO_STAGING_DEFAULT_ROOM: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_STAGING_DEFAULT_ROOM", "living_room"
)

# --- Palettes (an optional colour steer) -----------------------------------
IMAGE_STUDIO_STAGING_PALETTES: dict[str, dict] = {
    "neutral": {"label": "Neutral", "prompt": "a warm neutral palette of beige, "
                                              "cream, taupe and soft grey"},
    "warm": {"label": "Warm", "prompt": "a warm palette of terracotta, ochre, "
                                        "and honey wood tones"},
    "cool": {"label": "Cool", "prompt": "a cool palette of soft blues, greys, "
                                        "and greens"},
    "monochrome": {"label": "Monochrome", "prompt": "a monochrome black, white "
                                                    "and grey palette"},
    "earthy": {"label": "Earthy", "prompt": "an earthy palette of olive, clay, "
                                            "and natural wood"},
    "pastel": {"label": "Pastel", "prompt": "a soft pastel palette of blush, "
                                            "sage, and pale blue"},
    "bold": {"label": "Bold", "prompt": "a bold palette with rich saturated "
                                        "accent colours"},
    "none": {"label": "No preference", "prompt": ""},
}
_staging_palettes_override = os.environ.get("OFFLINE_AI_IMAGE_STUDIO_STAGING_PALETTES")
if _staging_palettes_override:
    import json as _json

    IMAGE_STUDIO_STAGING_PALETTES.update(_json.loads(_staging_palettes_override))
IMAGE_STUDIO_STAGING_DEFAULT_PALETTE: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_STAGING_DEFAULT_PALETTE", "neutral"
)

# --- Exterior aspects (the exterior dressing toggles: lawn / facade / sky) ---
# `01_PROJECT_DESIGN.md` §4.2: exterior staging = "lawn, facade dressing, sky".
# Each is a prompt fragment the user can toggle; defaults to all three on.
IMAGE_STUDIO_STAGING_EXTERIOR_ASPECTS: dict[str, dict] = {
    "lawn": {"label": "Lush lawn & landscaping",
             "prompt": "a lush healthy green manicured lawn with tidy "
                       "landscaping and clean garden beds"},
    "facade": {"label": "Facade dressing",
               "prompt": "a clean well-maintained facade with fresh paint, tidy "
                         "trim and a clear driveway"},
    "sky": {"label": "Bright sky",
            "prompt": "a bright clear blue sky with soft natural daylight"},
}
IMAGE_STUDIO_STAGING_DEFAULT_EXTERIOR_ASPECTS: tuple[str, ...] = tuple(
    os.environ.get(
        "OFFLINE_AI_IMAGE_STUDIO_STAGING_DEFAULT_EXTERIOR_ASPECTS", "lawn facade sky"
    ).split()
)

# --- Prompt templates -------------------------------------------------------
# The furnishing/restyle/exterior prompt is assembled from the selections above
# via these templates. Placeholders are filled from the resolved fragments;
# empty fragments (e.g. room "auto", palette "none") are dropped cleanly.
# {floor} is the floor phrase (IMAGE_STUDIO_STAGING_FLOOR_PHRASE, from the VLM's
# description of the photo's floor; empty when there is none). When a style
# reference is given, {palette} carries the VLM's description of the reference
# instead of the palette preset (IMAGE_STUDIO_STAGING_REFERENCE_PHRASE).
IMAGE_STUDIO_STAGING_FURNISH_TEMPLATE: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_STAGING_FURNISH_TEMPLATE",
    "a photorealistic interior real-estate photograph of {room}, {style}, "
    "{palette}, {floor}, professionally staged with tasteful furniture and decor, "
    "realistic natural lighting, magazine-quality, sharp focus, high detail",
)
IMAGE_STUDIO_STAGING_RESTYLE_TEMPLATE: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_STAGING_RESTYLE_TEMPLATE",
    "a photorealistic interior real-estate photograph of {room} restyled in "
    "{style}, {palette}, keeping the existing room layout and furniture "
    "placement, {floor}, professionally staged, realistic natural lighting, "
    "magazine-quality, sharp focus",
)
IMAGE_STUDIO_STAGING_EXTERIOR_TEMPLATE: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_STAGING_EXTERIOR_TEMPLATE",
    "a photorealistic exterior real-estate photograph of a {style} home, "
    "{aspects}, {palette}, professionally presented with great curb appeal, "
    "realistic natural daylight, magazine-quality, sharp focus",
)
# The negative prompt guards Phase 3's risk #1 (geometry drift): it explicitly
# rejects warped architecture / extra openings so the ControlNet lock is
# reinforced by the conditioning, not just the control image.
IMAGE_STUDIO_STAGING_NEGATIVE_PROMPT: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_STAGING_NEGATIVE_PROMPT",
    "warped walls, distorted architecture, extra windows, extra doors, crooked "
    "lines, deformed furniture, clutter, blurry, low quality, watermark, text, "
    "people, cartoon, oversaturated",
)

# --- Working resolution -----------------------------------------------------
# Staging does NOT clamp the render to its own edge: it renders at the Task-3.1
# structure maps' working size (`IMAGE_STUDIO_STRUCTURE_WORKING_EDGE`, default
# 1024, floored to /16), so the staged output is pixel-aligned with the line map
# for the geometry-lock overlay check. 1024 is also `IMAGE_STUDIO_CN_STACK_EDGE_PX`,
# at/above which the ControlNet + IP-Adapter passes split -- so the default
# staging path IS sequential.

# --- What the VLM reads from the photos (describe.py, since 2026-12-11) -------
# Two short Qwen2.5-VL calls before FLUX loads (~30 s to start llama-server,
# ~4 s a call, 7.4 GB; the Model Manager swaps it out before the render):
#
# The FLOOR of the photo (furnish + restyle). Fill re-draws the whole band,
# floor included, and with no floor in the prompt it changed a polished
# concrete floor to hardwood on both seeds; a generic "keep the existing floor"
# did nothing, the specific "on the existing polished grey concrete floor" kept
# it on both (BRINGUP_LOG 2026-12-11, round 16). So the VLM names the floor and
# the phrase goes into {floor}. A reply that does not parse gives no phrase.
IMAGE_STUDIO_STAGING_FLOOR_MODES: tuple[str, ...] = tuple(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_STAGING_FLOOR_MODES", "furnish restyle").split()
)
IMAGE_STUDIO_STAGING_FLOOR_PROMPT: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_STAGING_FLOOR_PROMPT",
    "Look at the floor of this room. Reply with JSON only, no other text, in exactly "
    'this form: {"floor": "<the floor\'s finish, colour and material, two to five '
    'words, e.g. polished grey concrete, light oak boards, beige carpet>"}. '
    "Describe only the floor surface itself, not any rug or furniture on it.",
)
IMAGE_STUDIO_STAGING_FLOOR_PHRASE: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_STAGING_FLOOR_PHRASE", "on the existing {floor} floor"
)
# The STYLE REFERENCE (all modes). KI-111: the IP-Adapter pass never carried the
# reference's look (v1 or v2, any weight, stacked or sequential); a text caption
# of it did. The VLM answers JSON fields and the code builds the phrase, so no
# piece of furniture from the reference reaches the prompt (a free-text caption
# named the reference's sofa and Fill drew a sofa in a bedroom). The phrase
# replaces the palette fragment.
IMAGE_STUDIO_STAGING_REFERENCE_PROMPT: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_STAGING_REFERENCE_PROMPT",
    "Look at the interior design of this room. Reply with JSON only, no other text, "
    'in exactly this form: {"style": "<the design style or era, two to four words>", '
    '"colours": ["<four to six colour names>"], '
    '"materials": ["<three to five materials or finishes, e.g. velvet, brass, walnut, '
    'marble>"], "light": "<the mood of the light, two to four words>"}. '
    "Use adjectives and materials only: never name a piece of furniture, a fixture "
    "or a room.",
)
# The exterior variant (not yet run on a real exterior reference).
IMAGE_STUDIO_STAGING_REFERENCE_PROMPT_EXTERIOR: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_STAGING_REFERENCE_PROMPT_EXTERIOR",
    "Look at the exterior of this house and its garden. Reply with JSON only, no other "
    'text, in exactly this form: {"style": "<the architectural style, two to four '
    'words>", "colours": ["<four to six colour names>"], "materials": ["<three to five '
    'materials or finishes, e.g. white render, red brick, cedar cladding, slate>"], '
    '"light": "<the mood of the light, two to four words>"}. Use adjectives and '
    "materials only: never name a building, a plant or an object.",
)
IMAGE_STUDIO_STAGING_REFERENCE_PHRASE: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_STAGING_REFERENCE_PHRASE", "in the style of the reference: {fields}"
)
IMAGE_STUDIO_STAGING_DESCRIBE_MAX_TOKENS: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_STAGING_DESCRIBE_MAX_TOKENS", 160)
)
# 0 = greedy: the same photo always gets the same phrase. At 0.2 (the harness's)
# one empty room came back "light oak boards", then "light brown wooden planks".
IMAGE_STUDIO_STAGING_DESCRIBE_TEMPERATURE: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_STAGING_DESCRIBE_TEMPERATURE", 0.0)
)
# (IMAGE_STUDIO_STAGING_REF_WEIGHT / _REF_DENOISE, the IP-Adapter reference
# pass's settings, are gone with that pass: KI-111.)


# --- 15h. Virtual Staging -- Place My Furniture (Task 3.3, the differentiator) --
# `01_PROJECT_DESIGN.md` §4.2b row "Place My Furniture (masked)": FLUX.1-Fill-dev
# **GGUF Q5_K_S** + IP-Adapter + depth ControlNet + Fill inpaint -- the stacked
# case the format rule (§4.3 "base + stacked ControlNet/IP-Adapter -> GGUF
# Q5_K_S") exists for. The user brushes a placement MASK on the (staged or
# original) room image and uploads a specific furniture product image; the object
# is placed into the masked region realistically, keeping perspective/floor plane
# honest (depth ControlNet from the Task-3.1 cache) and carrying the object's
# identity (IP-Adapter conditioned on the background-removed furniture cutout).
#
# PASTE AND BLEND (since 2026-12-11, KI-113): the cutout itself is pasted into
# the mask (scaled to fit, standing on the mask's bottom edge), then ONE Fill +
# IP-Adapter pass (base + IP-Adapter) re-draws the masked region at a partial
# denoise, so the piece keeps its own shape and colours while its light and
# edges blend into the room. The old two passes (Fill + depth ControlNet from
# scratch, then Fill + IP-Adapter at 0.85) drew a generic dining chair: the
# first pass decided the object and the second did not replace it. The pass
# carries the Q5_K_S -> Q4_K_M OOM fallback (a `unet_name` swap). The result is
# composited back onto the original room through the mask (pure Pillow) so the
# rest of the image is UNTOUCHED outside the mask (the Task-3.3 "Done when").
IMAGE_STUDIO_PLACE_KEY: str = "image_place"  # FLUX.1-Fill-dev GGUF Q5_K_S (stacked)
# BiRefNet background removal of the furniture image (base-independent, shared
# with Edit's remove-background) -- so ONLY the object conditions the IP-Adapter.
IMAGE_STUDIO_PLACE_REMOVEBG_KEY: str = "image_removebg"

# The blend recipe (Fill + IP-Adapter). The old placement pass's
# place_furniture.json (Fill + depth ControlNet) is now staging's fill_band.json.
IMAGE_STUDIO_PLACE_IDENTITY_WORKFLOW: str = "place_furniture_ip"    # Fill + IP-Adapter
# The XLabs IP-Adapter the blend pass loads, injected into its `Load IP-Adapter`
# node per job. v2 at 1.0 is what the KI-113 confirmations ran (v1 at 0.9 looked
# about the same at denoise 0.65). Must be in COMFY_AUX_MODEL_FILES.
IMAGE_STUDIO_PLACE_IP_ADAPTER: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_PLACE_IP_ADAPTER", "flux-ip-adapter-v2.safetensors"
)
# The furniture-cutout recipe reused from Edit's remove-background (BiRefNet).
IMAGE_STUDIO_PLACE_CUTOUT_WORKFLOW: str = "removebg"

# The Fill GGUF quants (primary + OOM fallback). Distinct from the dev-base
# IMAGE_STUDIO_CN_* quants -- this is the FILL model (inpainting variant).
IMAGE_STUDIO_PLACE_Q5KS_UNET: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_PLACE_Q5KS_UNET", "flux1-fill-dev-Q5_K_S.gguf"
)
IMAGE_STUDIO_PLACE_Q4KM_UNET: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_PLACE_Q4KM_UNET", "flux1-fill-dev-Q4_K_M.gguf"
)

# --- Per-pass VRAM estimates (the finer counterpart to the MM `image_place`
# estimate; mirrors the staging estimates). The Fill GGUF base is a touch heavier
# than the dev GGUF base (it takes the masked-latent + mask channels), so it has
# its own base figure; the depth-ControlNet and IP-Adapter footprints reuse the
# shared IMAGE_STUDIO_CN_* control estimates. Real peak VRAM is a Phase-8
# measurement (docs/DEFERRED_VERIFICATION.md).
IMAGE_STUDIO_PLACE_Q5KS_BASE_VRAM_GB: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_PLACE_Q5KS_BASE_VRAM_GB", 11.0)
)
# Q5_K_S minus 1.4GB, as for the dev base (IMAGE_STUDIO_CN_Q4KM_BASE_VRAM_GB); the
# Fill GGUFs also differ by 1.35GB. With the old 7.4GB the Fill Q4_K_M passes
# measured ~0.8-1.0GB above their estimates (BRINGUP_LOG 2026-12-10, DV-145).
IMAGE_STUDIO_PLACE_Q4KM_BASE_VRAM_GB: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_PLACE_Q4KM_BASE_VRAM_GB", 9.6)
)

# Sampler step count (Fill inpainting norms).
IMAGE_STUDIO_PLACE_STEPS: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_PLACE_STEPS", 28)
)
# Flux guidance for the Fill passes (Fill-dev runs high guidance like inpaint).
IMAGE_STUDIO_PLACE_GUIDANCE: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_PLACE_GUIDANCE", 30.0)
)
# The blend pass's denoise: high enough to re-light the pasted piece and blend
# its edge into the room, low enough that it keeps its own shape and colours.
# KI-113 runs: 0.65 kept the piece on 2 rooms, 2 seeds and 2 pieces (contact
# shadows stay weak); 0.50 kept the cutout's soft blur; 0.80 reshaped it (a
# rounder back).
IMAGE_STUDIO_PLACE_IDENTITY_DENOISE: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_PLACE_IDENTITY_DENOISE", 0.65)
)
# IP-Adapter weight for the blend pass (v2 at 1.0 in the KI-113 runs).
IMAGE_STUDIO_PLACE_IP_WEIGHT: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_PLACE_IP_WEIGHT", 1.0)
)
# How the cutout is pasted before the blend: scaled to this fraction of the
# mask's bounding box at most (aspect kept), centred horizontally, and standing
# this fraction of the box height above its bottom edge; pixels with alpha at
# or below the threshold count as background when the cutout is cropped.
IMAGE_STUDIO_PLACE_PASTE_FILL: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_PLACE_PASTE_FILL", 0.94)
)
IMAGE_STUDIO_PLACE_PASTE_LIFT: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_PLACE_PASTE_LIFT", 0.02)
)
IMAGE_STUDIO_PLACE_PASTE_ALPHA_THRESHOLD: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_PLACE_PASTE_ALPHA_THRESHOLD", 16)
)
# --- The placement prompt: "a <object> <placement>, matching the room's lighting"
# The design doc's example prompt verbatim-close. `{object}` is the user's noun
# WITH its article (`place_furniture.with_article`: "a sofa", "an armchair" --
# KI-113: the template used to hard-code "a", giving "a armchair"); `{placement}`
# is the chosen placement phrase; the lighting/realism tail keeps the composite
# believable. An override that still writes "a {object}" gets the bare noun.
IMAGE_STUDIO_PLACE_PROMPT_TEMPLATE: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_PLACE_PROMPT_TEMPLATE",
    "{object} {placement}, matching the room's lighting and perspective, "
    "realistic contact shadows, photorealistic, seamlessly integrated into the room",
)
# The default object noun when the user leaves the object field blank.
IMAGE_STUDIO_PLACE_DEFAULT_OBJECT: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_PLACE_DEFAULT_OBJECT", "piece of furniture"
)
# Placement phrases (where the object sits) -- the {placement} fragment.
IMAGE_STUDIO_PLACE_PLACEMENTS: dict[str, dict] = {
    "floor_wall": {"label": "On the floor, against the wall",
                   "prompt": "standing on the floor against the wall"},
    "floor": {"label": "On the floor (freestanding)",
              "prompt": "standing on the floor"},
    "surface": {"label": "On a surface / table",
                "prompt": "placed on a surface"},
    "wall": {"label": "Mounted on the wall",
             "prompt": "mounted on the wall"},
    "rug": {"label": "On a rug / centred",
            "prompt": "resting on the floor, centred in the space"},
}
_place_placements_override = os.environ.get("OFFLINE_AI_IMAGE_STUDIO_PLACE_PLACEMENTS")
if _place_placements_override:
    import json as _json

    IMAGE_STUDIO_PLACE_PLACEMENTS.update(_json.loads(_place_placements_override))
IMAGE_STUDIO_PLACE_DEFAULT_PLACEMENT: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_PLACE_DEFAULT_PLACEMENT", "floor_wall"
)
# The negative prompt guards the placement realism risk: no floating/duplicated
# objects, no warped room (the depth ControlNet + composite reinforce this).
IMAGE_STUDIO_PLACE_NEGATIVE_PROMPT: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_PLACE_NEGATIVE_PROMPT",
    "floating object, duplicated furniture, extra objects, distorted perspective, "
    "wrong scale, warped walls, blurry, low quality, watermark, text, cut off",
)

# --- Mask handling ----------------------------------------------------------
# The composite feathers the mask edge slightly (a Gaussian blur radius in
# working-resolution px) so the placed object blends into the room; pixels
# beyond the feathered edge stay byte-identical to the original (the "untouched
# outside the mask" guarantee is asserted OUTSIDE this margin).
IMAGE_STUDIO_PLACE_MASK_FEATHER_PX: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_PLACE_MASK_FEATHER_PX", 6)
)
# A brushed mask must cover at least this fraction of the image to be a usable
# placement region (a stray dot is rejected with a clear 422).
IMAGE_STUDIO_PLACE_MIN_MASK_COVERAGE: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_PLACE_MIN_MASK_COVERAGE", 0.002)
)
# The mask's bounding-box aspect (width / height) folds a size-cue SHAPE hint
# into the prompt: >= WIDE -> "wide", <= TALL -> "tall" (else no hint). So the
# shape of the region the user brushes steers the object (a wide mask -> a wide
# object, a tall mask -> a tall one) -- part of the documented size cue.
IMAGE_STUDIO_PLACE_WIDE_ASPECT: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_PLACE_WIDE_ASPECT", 1.6)
)
IMAGE_STUDIO_PLACE_TALL_ASPECT: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_PLACE_TALL_ASPECT", 0.625)
)

# --- Furniture cutout (BiRefNet) mock tuning --------------------------------
# The furniture cutout is capped to this long edge before conditioning (the
# IP-Adapter's CLIP-vision resizes internally anyway) so a huge product photo
# doesn't blow up the mock keying loop.
IMAGE_STUDIO_PLACE_CUTOUT_MAX_EDGE: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_PLACE_CUTOUT_MAX_EDGE", 768)
)
# The mock cutout's background-keying threshold (sum of per-channel |pixel - bg|
# over 0..765): a pixel this far from the corner backdrop colour is kept as the
# object. Only tunes the SANDBOX Pillow proxy; real BiRefNet ignores it.
IMAGE_STUDIO_PLACE_CUTOUT_KEY_THRESHOLD: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_PLACE_CUTOUT_KEY_THRESHOLD", 48)
)


# ---------------------------------------------------------------------------
# 15k. Image Studio -> Virtual Staging -- Multi-view: angles + optional sweep (Task 3.4)
# ---------------------------------------------------------------------------
# `01_PROJECT_DESIGN.md` §4.2b row "Multi-view staging" (Flux.1-dev GGUF Q5_K_S +
# depth ControlNet, seed/style locked; Wan2.2 sweep) and §4.4's HONEST LIMIT
# ("no free-roam 3D walkthrough from one photo"); `02_DEVELOPMENT_PLAN.md` Phase 3
# risk "Single-photo 3D navigation -> multi-view = consistent stills + short clip;
# say so in UI". Consumed by `.../virtual_staging/multiview.py` + `.../service.py`.
#
# Two features, one honest promise -- consistent extra STILLS + a short CLIP, NOT
# a 3D walkthrough:
#   1. ANGLES -- from the staged still, generate N alternate viewpoints by warping
#      the room's depth map to simulate a MODEST camera shift (small translations/
#      rotations only -- the plausible range below), then re-rendering with the
#      SAME seed + style prompt + LoRAs + ControlNet stack LOCKED so the furnishing
#      stays consistent across angles (the risk-register mitigation). Runs on the
#      shared Flux.1-dev GGUF Q5_K_S control base (image_control) + Union depth
#      ControlNet (on the WARPED depth map), img2img from the staged still; Q4_K_M
#      on OOM -- exactly like Task-3.2 staging.
#   2. SWEEP -- optional: feed the staged still into Wan2.2 TI2V-5B (GGUF Q8) for a
#      short (~3-5s) gentle camera-sweep clip. Wan needs ~12-14GB and CANNOT
#      co-reside with the ~14GB Flux stack, so the Model Manager UNLOADS the Flux
#      control base first, loads Wan, and reloads the control base on return (an
#      explicit, logged load-swap -- the ColQwen-ingest precedent). Gated behind a
#      capability check so the button degrades gracefully until Phase 7 installs Wan.

# -- Angles ------------------------------------------------------------------
# The control base is SHARED with staging/sketch/style/child-face (Flux.1-dev
# GGUF Q5_K_S). Acquiring it for multi-view reuses the warm staging base with no
# reload (service policy) -- "refine again" and "generate angles" stay on one base.
IMAGE_STUDIO_MULTIVIEW_KEY: str = "image_control"  # Flux.1-dev GGUF Q5_K_S (shared)
# The depth-locked re-render recipe (blind-authored per §5; reconciled in Phase 8).
IMAGE_STUDIO_MULTIVIEW_WORKFLOW: str = "multiview"

# How many EXTRA angles the "generate angles" button produces by default (the
# Task-3.4 "Done when": "3 extra angles per room"), and the hard ceiling a request
# may ask for (each angle is a full re-render, so bound the batch).
IMAGE_STUDIO_MULTIVIEW_DEFAULT_ANGLES: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_MULTIVIEW_DEFAULT_ANGLES", 3)
)
IMAGE_STUDIO_MULTIVIEW_MAX_ANGLES: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_MULTIVIEW_MAX_ANGLES", 6)
)

# THE PLAUSIBLE VIEWPOINT RANGE (documented -- the honest limit made concrete).
# A single photo carries no true 3D, so ONLY a MODEST parallax is believable:
# beyond this the warp tears (disocclusion holes the re-render can't invent). The
# angle presets below stay within these bounds; a request can nudge within them.
#   * pan   -- horizontal camera shift as a fraction of image width (a small
#     left/right dolly). +/-0.08 = up to an ~8% shift.
#   * tilt  -- vertical shift as a fraction of image height (raise/lower the
#     camera a touch). +/-0.05.
#   * yaw   -- a small horizontal ROTATION, in degrees (turn the camera slightly).
#     +/-6 deg. Applied as a perspective (keystone) skew of the depth map.
#   * zoom  -- a gentle dolly in/out as a scale factor around 1.0. 0.06 = +/-6%.
IMAGE_STUDIO_MULTIVIEW_MAX_PAN: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_MULTIVIEW_MAX_PAN", 0.08)
)
IMAGE_STUDIO_MULTIVIEW_MAX_TILT: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_MULTIVIEW_MAX_TILT", 0.05)
)
IMAGE_STUDIO_MULTIVIEW_MAX_YAW_DEG: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_MULTIVIEW_MAX_YAW_DEG", 6.0)
)
IMAGE_STUDIO_MULTIVIEW_MAX_ZOOM: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_MULTIVIEW_MAX_ZOOM", 0.06)
)

# The named angle presets the "generate angles" button cycles through, in order
# (the default 3 = the first 3). Each is a MODEST camera move within the range
# above: (pan, tilt, yaw_deg, zoom) as fractions/degrees. A JSON blob so Phase-8
# tuning needs no code edit. Order matters -- the first N are used. step_in is
# third and step_back fourth since 2026-12-11: stepping back uncovers a strip
# on all four sides, and on both furnished test rooms the re-render drew crop
# ticks or a thin frame line ~20 px in from the edges there (KI-115);
# stepping closer uncovers nothing and came out clean.
IMAGE_STUDIO_MULTIVIEW_ANGLES: tuple[dict, ...] = (
    {"key": "pan_left",  "label": "Pan left",   "pan": -0.07, "tilt": 0.0,   "yaw": -4.0, "zoom": 0.0},
    {"key": "pan_right", "label": "Pan right",  "pan": 0.07,  "tilt": 0.0,   "yaw": 4.0,  "zoom": 0.0},
    {"key": "step_in",   "label": "Step closer", "pan": 0.0,  "tilt": 0.0,   "yaw": 0.0,  "zoom": 0.05},
    {"key": "step_back", "label": "Step back",  "pan": 0.0,   "tilt": 0.0,   "yaw": 0.0,  "zoom": -0.05},
    {"key": "high",      "label": "Raise view", "pan": 0.0,   "tilt": -0.04, "yaw": 0.0,  "zoom": 0.0},
    {"key": "low",       "label": "Lower view", "pan": 0.0,   "tilt": 0.04,  "yaw": 0.0,  "zoom": 0.0},
)
_multiview_angles_override = os.environ.get("OFFLINE_AI_IMAGE_STUDIO_MULTIVIEW_ANGLES")
if _multiview_angles_override:
    import json as _json

    IMAGE_STUDIO_MULTIVIEW_ANGLES = tuple(_json.loads(_multiview_angles_override))

# The re-render sampler shape. Each angle starts FROM the staged still WARPED to
# that viewpoint (KI-115: starting from the unwarped still kept every angle where
# it was), so the furnishing/palette/style are the SAME staged room seen from the
# moved camera. This is the light touch the part still in frame gets: the
# equivalent of an img2img at this denoise, applied per pixel through
# DifferentialDiffusion (`multiview.denoise_mask_value`); the edge the move
# uncovers is re-rendered fully. The SAME seed is locked across every angle so
# they read as one consistent room (Phase-3 risk mitigation).
IMAGE_STUDIO_MULTIVIEW_DENOISE: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_MULTIVIEW_DENOISE", 0.45)
)
# The Union depth ControlNet strength for the re-render (keep the warped
# geometry honest without over-constraining the furnishing carried from the still).
IMAGE_STUDIO_MULTIVIEW_DEPTH_STRENGTH: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_MULTIVIEW_DEPTH_STRENGTH", 0.6)
)
IMAGE_STUDIO_MULTIVIEW_GUIDANCE: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_MULTIVIEW_GUIDANCE", 3.5)
)
IMAGE_STUDIO_MULTIVIEW_STEPS: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_MULTIVIEW_STEPS", 26)
)
# The Union ControlNet type for the depth pass (mirrors staging's depth type).
IMAGE_STUDIO_MULTIVIEW_UNION_DEPTH_TYPE: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_MULTIVIEW_UNION_DEPTH_TYPE", "depth"
)
# The GGUF quants + OOM fallback are the SHARED control-base ones
# (IMAGE_STUDIO_CN_Q5KS_UNET / IMAGE_STUDIO_CN_Q4KM_UNET) -- multi-view runs on the
# same Flux.1-dev GGUF control base as staging, so it downgrades the same way.
# The re-render prompt keeps the staged look consistent; the per-angle move is
# carried entirely by the warped depth map, so the prompt names no viewpoint.
IMAGE_STUDIO_MULTIVIEW_PROMPT: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_MULTIVIEW_PROMPT",
    "the same photorealistic interior real-estate photograph, identical furniture, "
    "decor, palette and styling, consistent lighting, seen from a slightly "
    "different camera position, magazine-quality, sharp focus, high detail",
)
IMAGE_STUDIO_MULTIVIEW_NEGATIVE_PROMPT: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_MULTIVIEW_NEGATIVE_PROMPT",
    "different furniture, changed layout, new objects, inconsistent style, warped "
    "walls, distorted architecture, torn geometry, blurry, low quality, watermark, "
    "text, people, cartoon",
)

# --- The viewpoint warp (KI-115 option C, owner-approved 2026-12-10) ---------
# Each angle warps the WHOLE staged still and its depth map as a camera move:
# pan/tilt slide the frame, yaw turns the camera about its vertical axis (the
# keystone a real turn makes, from the horizontal field of view below), zoom
# scales about the centre (step back shows MORE of the room). The strip of the
# frame the move uncovers is filled by Telea inpainting in the still (it
# continues the local colours); in the depth map each edge's slope is carried on
# and eased off instead (a flat fill left a crease the depth ControlNet drew as a
# frame line). The denoise mask re-renders that strip -- grown and feathered by
# the pixel sizes below, given for a 1024 px long edge and scaled with the
# image -- at EDGE_DENOISE (img2img-equivalent; 1.0 = from pure noise). The MOCK
# path returns the warped, filled still: exactly the image the real path starts
# from, so the sandbox angles move the way the real ones do.
IMAGE_STUDIO_MULTIVIEW_HFOV_DEG: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_MULTIVIEW_HFOV_DEG", 75.0)
)
IMAGE_STUDIO_MULTIVIEW_FILL_RADIUS_PX: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_MULTIVIEW_FILL_RADIUS_PX", 6)
)
IMAGE_STUDIO_MULTIVIEW_EDGE_GROW_PX: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_MULTIVIEW_EDGE_GROW_PX", 32)
)
IMAGE_STUDIO_MULTIVIEW_EDGE_FEATHER_PX: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_MULTIVIEW_EDGE_FEATHER_PX", 24)
)
IMAGE_STUDIO_MULTIVIEW_EDGE_DENOISE: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_MULTIVIEW_EDGE_DENOISE", 1.0)
)

# -- Sweep (optional Wan2.2 camera-sweep clip) -------------------------------
# `01_PROJECT_DESIGN.md` §4.2b "Wan2.2 sweep"; §4.4 (short clip, not a walkthrough).
# The staged still -> a short gentle camera-sweep clip on Wan2.2 TI2V-5B (GGUF Q8).
IMAGE_STUDIO_SWEEP_KEY: str = "video"  # Wan2.2 TI2V-5B GGUF Q8 (MODEL_TABLE["video"])
IMAGE_STUDIO_SWEEP_WORKFLOW: str = "sweep"
# The base the sweep swaps BACK to on return (the staging control base), so a
# staging session stays warm for "refine again" after a sweep (design: "reload on
# return"). Set empty ("") to skip the reload and let the next staging op
# lazy-load instead (the ColQwen "reload nothing" variant).
IMAGE_STUDIO_SWEEP_RELOAD_KEY: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_SWEEP_RELOAD_KEY", "image_control"
)

# Capability gate. The button is offered ONLY when the sweep is available:
#   * mock mode  -> available (a representative clip renders in the sandbox so the
#     whole flow + the Flux<->Wan swap are demonstrable; real Wan is Phase 7).
#   * real mode  -> available ONLY if ENABLED and the Wan diffusion GGUF is present
#     under WAN22_VIDEO_GGUF_DIR (Phase 7 setup). Missing -> the button is cleanly
#     gated with an honest "lands with Phase 7" reason, the feature degrades
#     gracefully (the Task-3.4 "or the button is cleanly gated").
IMAGE_STUDIO_SWEEP_ENABLED: bool = _env_flag("OFFLINE_AI_IMAGE_STUDIO_SWEEP_ENABLED", True)
# The Wan diffusion GGUF filename the capability check probes for under
# WAN22_VIDEO_GGUF_DIR (real mode) -- matches MODEL_TABLE["video"].files[0].
IMAGE_STUDIO_SWEEP_WAN_UNET: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_SWEEP_WAN_UNET", "wan2.2-ti2v-5b-Q8_0.gguf"
)

# Clip shape (~3-5s gentle sweep). Wan2.2 TI2V-5B is a 24fps model; keep the
# staging sweep short + light so it stays within the ~12-14GB budget.
IMAGE_STUDIO_SWEEP_SECONDS: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_SWEEP_SECONDS", 4.0)
)
IMAGE_STUDIO_SWEEP_FPS: int = int(os.environ.get("OFFLINE_AI_IMAGE_STUDIO_SWEEP_FPS", 24))
# The working long-edge the sweep renders at (Wan TI2V-5B is happiest ~704px;
# lower than the 1024px staging edge to stay within the video VRAM budget).
IMAGE_STUDIO_SWEEP_EDGE: int = int(os.environ.get("OFFLINE_AI_IMAGE_STUDIO_SWEEP_EDGE", 704))
IMAGE_STUDIO_SWEEP_STEPS: int = int(os.environ.get("OFFLINE_AI_IMAGE_STUDIO_SWEEP_STEPS", 30))
# The camera-sweep prompt (a GENTLE move -- the honest short clip, not a fly-through).
IMAGE_STUDIO_SWEEP_PROMPT: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_SWEEP_PROMPT",
    "a slow gentle cinematic camera pan across the room, smooth steady motion, "
    "the furniture and decor holding still, realistic natural lighting, "
    "real-estate walkthrough b-roll",
)
IMAGE_STUDIO_SWEEP_NEGATIVE_PROMPT: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_SWEEP_NEGATIVE_PROMPT",
    "fast motion, shaky camera, warping furniture, morphing objects, flicker, "
    "distortion, blurry, low quality, watermark, text",
)
# The estimated peak VRAM while the sweep renders lives in ONE place -- the
# MODEL_TABLE["video"] row's `vram_gb` (~13GB) -- so the meter + job meta report
# the Model Manager's estimate (the Flux stack is unloaded first, so the two bases
# never stack). Phase 8 reconciles the measured peak by editing that row.

# --- Mock (sandbox) representative-clip tuning ------------------------------
# The MOCK sweep (component_mode('comfy') == 'mock') produces a genuinely-viewable
# short clip from the ACTUAL staged still with pure Pillow -- a gentle "Ken Burns"
# pan+zoom across the frames, written as an animated WebP (GIF fallback) -- NOT a
# labelled placeholder. So the whole sweep flow, the Flux<->Wan swap, and the UI
# clip player are demonstrable in the sandbox; real Wan2.2 render is Phase 7/8.
IMAGE_STUDIO_SWEEP_MOCK_FRAMES: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_SWEEP_MOCK_FRAMES", 16)
)
# The mock clip's long edge (kept small so the base64 data-URL stays light).
IMAGE_STUDIO_SWEEP_MOCK_EDGE: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_SWEEP_MOCK_EDGE", 384)
)
# How far the mock Ken-Burns move pans/zooms across the clip (fraction of the
# frame) -- a gentle sweep, matching the honest "not a fly-through" promise.
IMAGE_STUDIO_SWEEP_MOCK_PAN: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_SWEEP_MOCK_PAN", 0.12)
)

# The verbatim-close honest-limit notice the staging pane shows under the angles/
# sweep controls (§4.4 "no free-roam 3D walkthrough from one photo"; the risk row
# "say so in UI"). Surfaced to the frontend via /presets so the copy has ONE
# server-side source of truth.
IMAGE_STUDIO_MULTIVIEW_HONEST_LIMIT: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_MULTIVIEW_HONEST_LIMIT",
    "Multi-view gives you consistent stills and a short clip — not a 3D "
    "walkthrough. For a view you can drag around, build a 360° view in the "
    "Look-around tour below.",
)


# ---------------------------------------------------------------------------
# 15l. Image Studio -> Virtual Staging -- Refine + upscale finishing loop (Task 3.5)
# ---------------------------------------------------------------------------
# `01_PROJECT_DESIGN.md` §4.4's staging journey ("refine -> upscale -> export").
# The finishing tools scoped to a staged/placed result -- composed almost
# entirely from EXISTING pieces (dev_phases/PHASE_3_VIRTUAL_STAGING.md Task 3.5:
# "mostly composition of existing pieces -- keep it thin"):
#
#   * TOUCH UP -- the Task-2.4 mask-brush inpaint, reopened on the CURRENT
#     staged/placed result, but on the Fill **GGUF Q5_K_S** base (`image_place`
#     -- the SAME MODEL_TABLE row / weights file Place My Furniture already
#     loads) instead of Task 2.4's fp8 Fill base, so a touch-up stays in the
#     control-heavy format every other staging op uses (§4.3) and shares a warm
#     base with Place My Furniture (no reload if it's already resident). A
#     single PLAIN masked-inpaint pass -- no ControlNet / IP-Adapter stack --
#     with the SAME sampler shape (steps/guidance/denoise) as Task 2.4's
#     `IMAGE_STUDIO_EDIT_INPAINT_*` (see §15b), so only the base format changes.
#     Q5_K_S -> Q4_K_M is the OOM fallback, mirroring every other staging pass
#     (`staging.py` / `place_furniture.py`'s `_run_pass`); its GGUF quants reuse
#     Place My Furniture's `IMAGE_STUDIO_PLACE_Q5KS_UNET` /
#     `IMAGE_STUDIO_PLACE_Q4KM_UNET` + per-quant VRAM estimates verbatim (§15h)
#     -- no new quant filenames or estimates to maintain.
#   * UPSCALE -- Task 2.4's Real-ESRGAN 2x/4x recipe verbatim (`image_upscale`,
#     base-independent, §15b); `virtual_staging/service.py` composes
#     `image_studio.service._build_upscale_plan` directly, so the Model
#     Manager's pre-unload (`_acquire_edit_models`) drops any resident Flux
#     base FIRST -- upscale never needs it resident (the Task-3.5 "Flux
#     unloaded first" guarantee, verifiable on the meter). No new MODEL_TABLE
#     row, workflow file, or config here -- there is nothing to add.
#   * RESULTS CHAIN + UNDO -- every touch-up/upscale output becomes the staging
#     pane's new "current result", pushed onto a client-side undo stack
#     (frontend/js/image_studio.js). Session-held: plain in-memory pane state,
#     gone the moment the page is left/reloaded -- exactly the "wiped on exit"
#     lifecycle every other Image Studio result already has (§4.4), so there is
#     no backend state to add for it either.
IMAGE_STUDIO_TOUCHUP_KEY: str = "image_place"  # FLUX.1-Fill-dev GGUF Q5_K_S (shared w/ Place)
IMAGE_STUDIO_TOUCHUP_WORKFLOW: str = "touch_up"


# ---------------------------------------------------------------------------
# 15l-2. Image Studio -> Virtual Staging -- look-around tour (2026-12-08)
# ---------------------------------------------------------------------------
# A Street-View-style 360 view per room (`virtual_staging/lookaround.py`), from
# one photo or a phone panorama, linked into a tour by arrows in the browser.
# The unseen parts are painted by FLUX.1-Fill fp8 (`image_inpaint`, the Edit
# outpaint base, proven on real hardware at 1424x1024) on a 2:1 canvas, the
# left/right seam gets a second Fill pass, Real-ESRGAN brings the canvas up to
# the output width, and the real pixels are pasted back at full resolution.
IMAGE_STUDIO_LOOKAROUND_FILL_KEY: str = IMAGE_STUDIO_EDIT_INPAINT_KEY
IMAGE_STUDIO_LOOKAROUND_WORK_WIDTH: int = int(          # Fill canvas: 1536x768
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_LOOKAROUND_WORK_WIDTH", 1536)
)
IMAGE_STUDIO_LOOKAROUND_OUTPUT_WIDTH: int = int(        # final 360 image: 4096x2048
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_LOOKAROUND_OUTPUT_WIDTH", 4096)
)
IMAGE_STUDIO_LOOKAROUND_JPEG_QUALITY: int = 90
IMAGE_STUDIO_LOOKAROUND_MIN_EDGE: int = 256
# A photo's lens when neither the user nor the EXIF says (35 mm-equivalent;
# a phone's main camera is about 26 mm, horizontal FOV ~69 degrees for 4:3).
IMAGE_STUDIO_LOOKAROUND_DEFAULT_LENS_MM: float = 26.0
# Auto-detect: an aspect within this of 2.0 is a full 360 (2:1) image; at or
# above PANORAMA_MIN_ASPECT a phone panorama; anything else a normal photo.
IMAGE_STUDIO_LOOKAROUND_EQUIRECT_ASPECT_TOLERANCE: float = 0.03
IMAGE_STUDIO_LOOKAROUND_PANORAMA_MIN_ASPECT: float = 2.4
# Vertical field of view of a phone panorama (phone held upright), used to
# guess how far round a strip goes from its aspect ratio.
IMAGE_STUDIO_LOOKAROUND_PANO_VFOV_DEG: float = 65.0
# Skip the Fill pass when less than this fraction of the canvas is missing.
IMAGE_STUDIO_LOOKAROUND_MIN_UNKNOWN: float = 0.002
# Fill mask grows this fraction of the width into the known area (blending);
# the seam pass repaints a band this fraction of the width wide.
IMAGE_STUDIO_LOOKAROUND_MASK_GROW_FRACTION: float = 0.01
IMAGE_STUDIO_LOOKAROUND_SEAM_BAND_FRACTION: float = 0.08
# Paste-back of the real pixels: pulled in, then feathered, by these fractions.
IMAGE_STUDIO_LOOKAROUND_PASTE_SHRINK_FRACTION: float = 0.004
IMAGE_STUDIO_LOOKAROUND_PASTE_FEATHER_FRACTION: float = 0.004
IMAGE_STUDIO_LOOKAROUND_DEFAULT_PROMPT: str = "the inside of a home, photorealistic"
IMAGE_STUDIO_LOOKAROUND_PROMPT_SUFFIX: str = (
    "one continuous room seen all around, consistent walls, floor and ceiling, "
    "matching light and materials, photorealistic"
)
IMAGE_STUDIO_LOOKAROUND_MAX_ROOMS: int = 24   # per tour, in the page


# ---------------------------------------------------------------------------
# 15m. Image Studio -> Image-to-3D (TripoSR) -- single object photo -> mesh
#      + turntable (Task 4.1)
# ---------------------------------------------------------------------------
# `01_PROJECT_DESIGN.md` §4.2 "Image-to-3D (TripoSR) -- single image -> mesh +
# turntable (single objects)" + the risk row "TRELLIS needs >=24GB -- cut. Use
# TripoSR". Consumed by backend/products/image_studio/image_3d/{triposr.py,
# mesh_export.py,service.py}. The pipeline is: uploaded photo -> BiRefNet
# background removal (REUSING the Phase-2 `image_removebg` tool, §4.2b) ->
# TripoSR reconstruction (in-process, ~6GB, service policy -- NOTHING else may
# be resident) -> export a `.glb` mesh (+ an `.obj` alternative) -> a turntable
# PREVIEW rendered in the browser by a LOCALLY-BUNDLED three.js viewer (no CDN,
# works fully offline; see IMAGE_STUDIO_3D_THREEJS_* below and the
# DEFERRED_VERIFICATION.md rows for why the in-browser viewer is more robust on
# Windows than a headless server-side pyrender orbit render).
#
# TripoSR is served IN-PROCESS (MODEL_TABLE key `image_to_3d`, engine
# `triposr`): triposr.py registers the loader/unloader pair with the Model
# Manager (register_inprocess), so acquiring it loads the ~6GB model and the
# one-product-at-a-time rule guarantees nothing co-resides. Every constant is
# env-overridable so Phase-8 hardware tuning never edits code.

# The Model-Manager MODEL_TABLE keys the mode acquires: TripoSR itself, and the
# base-independent BiRefNet removal tool it reuses for the pre-pass (§4.2b
# "Base-independent (no Flux base loaded) ... bg removal BiRefNet"). Both are
# acquired under the SHARED `image_studio` product id (the mode lives in Image
# Studio), sequentially -- removal first (~1GB), then TripoSR (~6GB) with the
# removal tool UNLOADED -- so the meter shows ~6GB during reconstruction and
# nothing else is resident (the Task-4.1 "VRAM ~6GB during, baseline after").
IMAGE_STUDIO_3D_KEY: str = "image_to_3d"            # TripoSR (in-process, ~6GB)
IMAGE_STUDIO_3D_REMOVEBG_KEY: str = "image_removebg"  # BiRefNet (base-independent, ~1GB)

# The BiRefNet removal recipe reused from Phase 2 (Task 2.4, workflows/removebg.json).
IMAGE_STUDIO_3D_REMOVEBG_WORKFLOW: str = "removebg"

# Idle-policy feature name (service-style, like every other Image Studio mode):
# each reconstruct submit lazy-loads the mode's models and keeps TripoSR warm
# for iterative reconstructions until the user leaves Image Studio / the ~5-min
# idle window expires.
IMAGE_STUDIO_3D_FEATURE: str = "image_3d"

# The visible single-object limitation note (`01_PROJECT_DESIGN.md` §4.2: TripoSR
# is for "single objects"). Surfaced verbatim in the mode pane AND carried on the
# job meta so it is a single source of truth (the Task-4.1 "the single-object
# note is visible").
IMAGE_STUDIO_3D_SINGLE_OBJECT_NOTE: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_3D_SINGLE_OBJECT_NOTE",
    "Works best on single objects photographed head-on -- full scenes are out "
    "of scope.",
)

# Max upload size for the source photo (a single object photo; generous but
# bounded so a huge upload can't exhaust memory before reconstruction).
IMAGE_STUDIO_3D_MAX_UPLOAD_MB: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_3D_MAX_UPLOAD_MB", 32)
)

# --- Real TripoSR reconstruction knobs (blind-authored; Phase-8 reconciled) --
# The stabilityai/TripoSR model id + the two headline inference parameters:
# `foreground_ratio` (how much of the frame the object should fill after the
# BiRefNet cutout is re-centred -- TripoSR's own preprocessing arg) and
# `mc_resolution` (the marching-cubes grid resolution the implicit field is
# meshed at; higher = finer mesh + more time/VRAM). Defaults follow TripoSR's
# reference `run.py`. Real values are a Phase-8 measurement.
IMAGE_STUDIO_3D_MODEL_ID: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_3D_MODEL_ID", "stabilityai/TripoSR"
)
IMAGE_STUDIO_3D_FOREGROUND_RATIO: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_3D_FOREGROUND_RATIO", 0.85)
)
IMAGE_STUDIO_3D_MC_RESOLUTION: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_3D_MC_RESOLUTION", 256)
)
IMAGE_STUDIO_3D_MC_RESOLUTION_MIN: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_3D_MC_RESOLUTION_MIN", 64)
)
IMAGE_STUDIO_3D_MC_RESOLUTION_MAX: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_3D_MC_RESOLUTION_MAX", 320)
)
# TripoSR renders at 512px internally; the model runs on CUDA in production.
IMAGE_STUDIO_3D_RENDER_DEVICE: str = os.environ.get(
    "OFFLINE_AI_IMAGE_STUDIO_3D_RENDER_DEVICE", "cuda"
)
IMAGE_STUDIO_3D_CHUNK_SIZE: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_3D_CHUNK_SIZE", 8192)
)

# --- Mock (sandbox) reconstruction shape -----------------------------------
# The mock reconstructor (no torch, no weights) writes a VALID .glb + .obj
# representing a deterministic UV-sphere "blob" sized to the source photo's
# aspect ratio and vertex-coloured by sampling the cutout, so the WHOLE pipeline
# -- background removal -> reconstruction -> mesh export -> the three.js
# turntable viewer -> download -- runs end to end in the sandbox
# (dev_phases/01_SANDBOX_WORKFLOW.md §2: "valid output file of the right type +
# a sidecar recording the inputs received"). Mesh QUALITY is a Phase-8 ledger
# row; the plumbing is real.
IMAGE_STUDIO_3D_MOCK_SPHERE_RINGS: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_3D_MOCK_SPHERE_RINGS", 24)
)
IMAGE_STUDIO_3D_MOCK_SPHERE_SEGMENTS: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_3D_MOCK_SPHERE_SEGMENTS", 32)
)
# Optional artificial per-stage pause so a MOCK sandbox reconstruction visibly
# advances its progress bar (real TripoSR is naturally slow). 0 = no pause (the
# pytest default keeps runs instant); the demo script dials it up. Ignored in
# real mode. Read dynamically so a caller can override it.
IMAGE_STUDIO_3D_MOCK_STAGE_DELAY_S: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_3D_MOCK_STAGE_DELAY_S", 0.0)
)

# --- Turntable poster preview (pure-Python software render) ------------------
# A single lightweight ORTHOGRAPHIC still of the mesh, rendered server-side with
# numpy + Pillow (painter's algorithm, flat lambertian shading -- NO OpenGL, so
# it is robust on the Linux sandbox AND on Windows). It is NOT the interactive
# turntable (that is the client-side three.js viewer); it is the poster/thumbnail
# shown in the results grid and behind the <canvas> while three.js parses the
# GLB, and it gives the sandbox a visible artifact to assert on.
IMAGE_STUDIO_3D_PREVIEW_SIZE: int = int(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_3D_PREVIEW_SIZE", 512)
)
IMAGE_STUDIO_3D_PREVIEW_ELEV_DEG: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_3D_PREVIEW_ELEV_DEG", 20.0)
)
IMAGE_STUDIO_3D_PREVIEW_AZIM_DEG: float = float(
    os.environ.get("OFFLINE_AI_IMAGE_STUDIO_3D_PREVIEW_AZIM_DEG", 30.0)
)

# --- Locally-bundled three.js turntable viewer (the offline requirement) -----
# The interactive turntable renders in the browser's WebGL via three.js served
# from frontend/js/vendor/three/ (three.min.js + GLTFLoader.js + OrbitControls.js
# -- three.js r128 UMD globals, plain <script> tags, NO CDN, NO build step). This
# is the Task-4.1 "LOCALLY BUNDLED three.js file (no CDN -- this must work
# offline)"; the pinned revision is recorded so Phase 8 can confirm the bundle
# and the zero-network load. The GLB is handed to GLTFLoader.parse() from an
# in-memory ArrayBuffer (decoded from the job's base64 data URL), so loading the
# mesh makes ZERO network requests even for the asset itself.
IMAGE_STUDIO_3D_THREEJS_REVISION: str = "r128"
IMAGE_STUDIO_3D_THREEJS_BUNDLE_DIR: Path = FRONTEND_JS_DIR / "vendor" / "three"


# ---------------------------------------------------------------------------
# 16. Audio Studio -- tab shell (Task 5.1)
# ---------------------------------------------------------------------------
# `01_PROJECT_DESIGN.md` §5 "Audio Studio" (§5.2 Features, §5.3 Technical
# Stack, §5.4 UX): five tabs -- Text-to-Speech / Transcribe / Clone Voice /
# Convert Voice / Make Music -- opening with NO model loaded
# (backend/products/audio_studio/service.py). Every endpoint this task adds
# is a STUB, mirroring the Task 1.1 / 2.2 routing-shell precedent: it
# validates input and returns a short placeholder WAV (or, for Transcribe, a
# placeholder transcript; for Convert Voice training, a simulated
# epoch/loss progression) via a background job, with NO Model Manager
# involvement at all. Tasks 5.2-5.5 replace each stub's job runner with the
# real engine (XTTS-v2, faster-whisper, RVC, ACE-Step) without changing
# these request/response shapes. `tts`/`stt`/`voice_conversion`/`music` are
# already MODEL_TABLE keys (section 6); this task never acquires any of
# them, so the VRAM meter stays flat through every tab's submit.

AUDIO_STUDIO_PRODUCT_ID: str = "audio_studio"

# The 7 languages XTTS-v2 covers here (Task 5.2, §5.3 "all 7 languages") --
# code -> display label, in Text-to-Speech picker order.
AUDIO_STUDIO_LANGUAGES: dict = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "ru": "Russian",
    "zh": "Chinese",
    "ja": "Japanese",
}
AUDIO_STUDIO_DEFAULT_LANGUAGE: str = os.environ.get(
    "OFFLINE_AI_AUDIO_STUDIO_DEFAULT_LANGUAGE", "en"
)

# Text-to-Speech input ceiling. Long text is chunked at sentence boundaries by
# Task 5.2's real synthesize() -- this only bounds one request's payload.
AUDIO_STUDIO_TTS_MAX_CHARS: int = int(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_TTS_MAX_CHARS", 20000)
)

# Every uploaded/recorded clip (Clone Voice reference, Convert Voice source,
# Transcribe upload/recording, RVC training dataset file) is capped here --
# generous for a several-minute recording but bounded against a huge upload.
AUDIO_STUDIO_MAX_UPLOAD_MB: int = int(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_MAX_UPLOAD_MB", 64)
)

# Clone Voice: XTTS-v2 clones from a ~6s reference clip (§5.4). Real clips
# arrive compressed (webm/opus) so the Task-5.1 stub cannot probe their true
# duration to enforce a min/max range (`audio_io.probe_wav_duration_s` only
# reads WAV) -- this is the honest fallback duration when probing fails,
# shown to the user as a plain estimate, not a validated bound.
AUDIO_STUDIO_CLONE_RECOMMENDED_SECONDS: float = float(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_CLONE_RECOMMENDED_SECONDS", 6.0)
)
# Max saved (session-scoped, in-memory) cloned voices -- bounds an unbounded
# record-and-save loop; the library is wiped on leaving Audio Studio anyway.
AUDIO_STUDIO_MAX_SAVED_VOICES: int = int(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_MAX_SAVED_VOICES", 20)
)

# Convert Voice (Task 5.4): the pitch/transpose slider range (semitones, both
# Speech and Singing) and the default index rate (RVC's "how closely to
# follow the target voice index").
AUDIO_STUDIO_CONVERT_MIN_TRANSPOSE: int = int(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_CONVERT_MIN_TRANSPOSE", -12)
)
AUDIO_STUDIO_CONVERT_MAX_TRANSPOSE: int = int(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_CONVERT_MAX_TRANSPOSE", 12)
)
AUDIO_STUDIO_CONVERT_DEFAULT_INDEX_RATE: float = float(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_CONVERT_DEFAULT_INDEX_RATE", 0.75)
)

# Convert Voice -- train-a-voice (Task 5.4). Dataset upload bounds + the
# simulated epoch count for the Task-5.1 stub's progress (mirrors the
# deleted IMAGE_STUDIO_STUB_TRAIN_EPOCHS Custom-Subject once used at its own
# Task-2.2 stub stage).
AUDIO_STUDIO_TRAIN_MIN_FILES: int = int(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_TRAIN_MIN_FILES", 1)
)
AUDIO_STUDIO_TRAIN_MAX_FILES: int = int(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_TRAIN_MAX_FILES", 50)
)
AUDIO_STUDIO_STUB_TRAIN_EPOCHS: int = int(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_STUB_TRAIN_EPOCHS", 5)
)

# Make Music (Task 5.5): duration slider range/default (seconds) + lyrics cap.
AUDIO_STUDIO_MUSIC_MIN_DURATION_S: float = float(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_MUSIC_MIN_DURATION_S", 5.0)
)
AUDIO_STUDIO_MUSIC_MAX_DURATION_S: float = float(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_MUSIC_MAX_DURATION_S", 180.0)
)
AUDIO_STUDIO_MUSIC_DEFAULT_DURATION_S: float = float(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_MUSIC_DEFAULT_DURATION_S", 30.0)
)
AUDIO_STUDIO_MUSIC_MAX_LYRICS_CHARS: int = int(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_MUSIC_MAX_LYRICS_CHARS", 4000)
)

# --- Task-5.1 STUB placeholder audio ---------------------------------------
# `dev_phases/01_SANDBOX_WORKFLOW.md` §2's mock-behavior table ("XTTS/TTS:
# writes a valid short WAV (tone or silence)... RVC/ACE-Step: same pattern").
# `backend/products/audio_studio/audio_io.py`'s `write_tone_wav_bytes()` is
# the ONE placeholder-audio generator every Task-5.1 stub endpoint shares;
# Tasks 5.2-5.5 may keep calling it from their own engine module's
# `component_mode(...) == "mock"` branch, or grow their own.
AUDIO_STUDIO_MOCK_SAMPLE_RATE: int = int(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_MOCK_SAMPLE_RATE", 16000)
)
AUDIO_STUDIO_MOCK_TONE_HZ: float = float(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_MOCK_TONE_HZ", 440.0)
)
AUDIO_STUDIO_MOCK_MIN_DURATION_S: float = float(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_MOCK_MIN_DURATION_S", 0.5)
)
AUDIO_STUDIO_MOCK_MAX_DURATION_S: float = float(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_MOCK_MAX_DURATION_S", 12.0)
)
# The Text-to-Speech placeholder's duration scales with input text length (a
# rough speaking rate) so a longer script yields a longer (still short)
# placeholder clip, clamped to the min/max above.
AUDIO_STUDIO_MOCK_SECONDS_PER_CHAR: float = float(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_MOCK_SECONDS_PER_CHAR", 0.05)
)

# Simulated progress steps + per-step delay for every stub async job (mirrors
# the deleted IMAGE_STUDIO_STUB_STEPS/STEP_DELAY_S). 0 delay keeps pytest
# instant; the demo script dials it up for a visible progress bar.
AUDIO_STUDIO_STUB_STEPS: int = int(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_STUB_STEPS", 3)
)
AUDIO_STUDIO_STUB_STEP_DELAY_S: float = float(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_STUB_STEP_DELAY_S", 0.0)
)


# ---------------------------------------------------------------------------
# 16b. Audio Studio -- TTS + voice cloning (XTTS-v2, Task 5.2)
# ---------------------------------------------------------------------------
# `01_PROJECT_DESIGN.md` §5.3 "XTTS-v2 -- plain narration and voice cloning
# everywhere; all 7 languages" + Appendix C (XTTS-v2 non-commercial -- fine
# for the personal use assumed here). Consumed by
# `backend/products/audio_studio/tts.py` -- the single voice engine behind
# the Text->Speech and Clone Voice tabs and the internal `synthesize()` API
# Atelier (Phase 6) imports. XTTS is served IN-PROCESS through the Model
# Manager (MODEL_TABLE key `tts`, engine `tts`, ~4-6GB, service policy).
#
# Sandbox note (`dev_phases/01_SANDBOX_WORKFLOW.md` §2): the engine touchpoint
# is behind `component_mode("tts")`; the mock synthesizer writes a valid WAV
# tagged with the requested language/voice (+ a sidecar JSON), so the whole
# path -- chunking, per-chunk render, concatenation, the session voice
# library, the Model-Manager lazy-load + one-at-a-time engine swap -- runs
# end to end here. Real XTTS-v2 / Higgs weights + audio quality are Phase-8
# ledger rows (docs/DEFERRED_VERIFICATION.md).

# The two MODEL_TABLE keys this engine drives (section 6). XTTS is the
# always-available voice; Higgs is the optional heavier emotional-narration
# pack that loads one-at-a-time in XTTS's place.
AUDIO_STUDIO_TTS_KEY: str = "tts"
AUDIO_STUDIO_TTS_EMOTIONAL_KEY: str = "tts_emotional"

# Idle-policy feature name (service-style: models unload on leaving Audio
# Studio, or after the ~5-min service idle window -- Task 0.5).
AUDIO_STUDIO_TTS_FEATURE: str = "tts"

# The two engine selectors the request/`synthesize()` API accept. "xtts" is
# the default single voice engine; "higgs" is the optional pack.
AUDIO_STUDIO_TTS_ENGINE_XTTS: str = "xtts"
AUDIO_STUDIO_TTS_ENGINE_HIGGS: str = "higgs"

# XTTS output sample rate (24kHz as published). Used by the mock synthesizer
# and reported on the result; the real model reports its own rate at load.
AUDIO_STUDIO_TTS_SAMPLE_RATE: int = int(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_TTS_SAMPLE_RATE", 24000)
)

# Silence (seconds) inserted between concatenated sentence-chunks so a
# multi-page narration doesn't run its chunks together (Task 5.2 "chunk long
# text at sentence boundaries and concatenate so multi-page narration works").
AUDIO_STUDIO_TTS_CHUNK_GAP_S: float = float(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_TTS_CHUNK_GAP_S", 0.15)
)
# Max characters per synthesis chunk. Long text is split at sentence
# boundaries into chunks no larger than this; a single sentence longer than
# this is hard-wrapped at a word boundary. ~250 chars matches XTTS-v2's own
# comfortable per-call length for most languages (it warns/truncates well
# beyond that), so chunking here keeps each real XTTS call in its sweet spot.
AUDIO_STUDIO_TTS_CHUNK_MAX_CHARS: int = int(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_TTS_CHUNK_MAX_CHARS", 250)
)

# --- XTTS-v2 (the real path; loaded in Phase 8) ----------------------------
# The Coqui TTS model id. Loaded offline from the shared HF cache via the
# `TTS` package; never downloaded at runtime.
AUDIO_STUDIO_XTTS_MODEL_ID: str = os.environ.get(
    "OFFLINE_AI_AUDIO_STUDIO_XTTS_MODEL_ID",
    "tts_models/multilingual/multi-dataset/xtts_v2",
)
# device="auto" lets the real loader pick CUDA when present and fall back to
# CPU (XTTS runs on CPU, just slowly -- useful for a Phase-8 smoke test).
AUDIO_STUDIO_XTTS_DEVICE: str = os.environ.get(
    "OFFLINE_AI_AUDIO_STUDIO_XTTS_DEVICE", "auto"
)
# The built-in XTTS-v2 studio speaker the "Default narrator" voice maps to.
# XTTS-v2 ships a roster of built-in speakers; the exact name is confirmed
# against the real weights in Phase 8 (docs/DEFERRED_VERIFICATION.md) -- it is
# env-overridable so a mismatch is a config change, not a code edit.
AUDIO_STUDIO_XTTS_DEFAULT_SPEAKER: str = os.environ.get(
    "OFFLINE_AI_AUDIO_STUDIO_XTTS_DEFAULT_SPEAKER", "Claribel Dervla"
)

# --- Higgs Audio v2 (OPTIONAL rich-emotional narration pack) ----------------
# `01_PROJECT_DESIGN.md` §5.3 "Optional emotional pack: Higgs Audio v2
# (heavier; load-one-at-a-time)". OFF by default: turn on with the flag AND
# have the weights present (`higgs_available()` in tts.py checks both). It is
# ~14GB (MODEL_TABLE `tts_emotional`), so the Model Manager must swap XTTS out
# before loading it -- never co-resident.
AUDIO_STUDIO_HIGGS_ENABLED: bool = _env_flag(
    "OFFLINE_AI_AUDIO_STUDIO_HIGGS_ENABLED", False
)
AUDIO_STUDIO_HIGGS_MODEL_ID: str = os.environ.get(
    "OFFLINE_AI_AUDIO_STUDIO_HIGGS_MODEL_ID",
    "bosonai/higgs-audio-v2-generation-3B-base",
)
AUDIO_STUDIO_HIGGS_TOKENIZER_ID: str = os.environ.get(
    "OFFLINE_AI_AUDIO_STUDIO_HIGGS_TOKENIZER_ID",
    "bosonai/higgs-audio-v2-tokenizer",
)
AUDIO_STUDIO_HIGGS_DEVICE: str = os.environ.get(
    "OFFLINE_AI_AUDIO_STUDIO_HIGGS_DEVICE", "auto"
)
# Directory the real weights-present check probes (the shared HF cache by
# default). In the sandbox the mock Higgs engine is always "present" when the
# flag is on, so the load-swap is demonstrable without the ~14GB download.
AUDIO_STUDIO_HIGGS_WEIGHTS_DIR: Path = HF_HOME_DIR / "hub"

# Optional artificial per-chunk pause the MOCK synthesizer takes so a sandbox
# synthesis visibly advances its progress bar (real synthesis is naturally
# slow). 0 = no pause (the pytest default keeps runs instant); the demo dials
# it up. Ignored entirely in real mode. Read dynamically so a caller can
# override it (mirrors IMAGE_STUDIO_3D_MOCK_STAGE_DELAY_S / KB_MOCK_*).
AUDIO_STUDIO_TTS_MOCK_STAGE_DELAY_S: float = float(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_TTS_MOCK_STAGE_DELAY_S", 0.0)
)
# Caps a single MOCK synthesis chunk's placeholder-tone length so a long
# many-chunk narration stays a light in-memory clip in the sandbox (the mock
# proves concatenation LENGTH grows with chunk count; it needn't be minutes
# of tone). Ignored in real mode. Per-chunk mock duration scales with the
# chunk's character count (AUDIO_STUDIO_MOCK_SECONDS_PER_CHAR) then clamps to
# [AUDIO_STUDIO_MOCK_MIN_DURATION_S, this].
AUDIO_STUDIO_TTS_MOCK_MAX_CHUNK_S: float = float(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_TTS_MOCK_MAX_CHUNK_S", 2.0)
)

# --- Transcribe (Task 5.3): faster-whisper large-v3, reusing the Phase-0 KB
# whisper integration (`backend/knowledge_base/ingest.py`, Task 0.10) -- the
# SAME `stt` MODEL_TABLE key/model instance, not a second one. See
# `backend/products/audio_studio/stt.py`.

# Idle-policy feature name (service-style, mirrors AUDIO_STUDIO_TTS_FEATURE).
AUDIO_STUDIO_STT_FEATURE: str = "stt"


# ---------------------------------------------------------------------------
# 16d. Audio Studio -- Voice / singing conversion (RVC, Task 5.4)
# ---------------------------------------------------------------------------
# `01_PROJECT_DESIGN.md` §5.2/§5.3/§5.4 (RVC; "Speech / Singing toggle;
# use-pretrained or train-a-voice (downloadable voice model)") and
# `02_DEVELOPMENT_PLAN.md`'s risk row "singing pitch (RMVPE + tuned index)".
# Consumed by `backend/products/audio_studio/voice_convert.py` -- the RVC
# wrapper behind the Convert Voice tab: conversion (a source clip + a target
# voice model .pth+.index -> converted audio), the voice-model LIBRARY
# (bundled/pretrained + user-imported + trained), and train-a-voice (a
# long-running EXCLUSIVE-GPU job, same shape as the FluxGym trainer).
#
# How it is served (`01_PROJECT_DESIGN.md` "How models are served"): RVC is an
# ``inprocess`` engine. CONVERSION acquires the `voice_conversion` row (~4GB,
# service policy) through the Model Manager; TRAINING acquires the dedicated
# `voice_train` row EXCLUSIVELY under its own product id (nothing else loads
# while a run is live -- the FluxGym `lora_train` pattern).
#
# Sandbox note (`dev_phases/01_SANDBOX_WORKFLOW.md` §2/§5): the engine
# touchpoints are behind `component_mode("rvc")`. MOCK conversion writes a
# valid WAV whose pitch is keyed on the source clip + target model + the
# resolved pitch profile (+ a sidecar recording the inputs), so the whole
# path -- profile selection, model resolution, the Model-Manager lazy-load --
# runs end to end here; MOCK training launches `scripts/mock_rvc_train.py` (a
# REAL subprocess emitting RVC-shaped log lines + writing a valid minimal
# .pth + .index), so launch/parse/cancel/collect + the exclusive lock run for
# real. Real RVC (the `VC` inference class + the training pipeline) + audio
# quality are Phase-8 ledger rows (docs/DEFERRED_VERIFICATION.md).

AUDIO_STUDIO_CONVERT_PRODUCT_ID: str = AUDIO_STUDIO_PRODUCT_ID
# The MODEL_TABLE key conversion loads (section 6, ~4GB, engine "rvc").
AUDIO_STUDIO_CONVERT_KEY: str = "voice_conversion"
# Idle-policy feature name (service-style: unloads on leaving Audio Studio or
# after the ~5-min service idle window -- Task 0.5).
AUDIO_STUDIO_CONVERT_FEATURE: str = "voice_convert"

# The two conversion sub-modes the Speech/Singing toggle selects (§5.4).
AUDIO_STUDIO_CONVERT_MODE_SPEECH: str = "speech"
AUDIO_STUDIO_CONVERT_MODE_SINGING: str = "singing"

# --- The Speech/Singing pitch-extraction profiles ---------------------------
# The Speech/Singing toggle switches the whole PROFILE -- the pitch-extraction
# method (`f0_method`) plus the retrieval `index_rate` and the RVC quality
# knobs (`protect`, `filter_radius`, `rms_mix_rate`). Both ship with RMVPE
# (the InterSpeech-2023 pitch method RVC documents as the best-quality f0 for
# BOTH speech and singing -- accurate, fast, low-VRAM): SINGING *requires* it
# (the "singing pitch (RMVPE + tuned index)" risk row) and additionally uses a
# TUNED, higher index rate (0.75) so the converted voice tracks the target
# timbre closely through sustained/vibrato notes; SPEECH uses RMVPE with a
# lighter index rate (0.5) so consonants stay crisp. `f0_method` is a
# first-class per-profile field so a Phase-8 operator on weak hardware can drop
# SPEECH to a lighter method (e.g. "pm"/"harvest") via the env override without
# a code edit -- the toggle machinery genuinely switches the method, not only
# the index rate. The request's own transpose + index-rate sliders (below)
# override the profile defaults per call. Env-overridable as one JSON blob.
AUDIO_STUDIO_CONVERT_PROFILES: dict[str, dict] = {
    "speech": {
        "f0_method": "rmvpe",
        "index_rate": 0.5,
        "protect": 0.33,
        "filter_radius": 3,
        "rms_mix_rate": 0.25,
        "resample_sr": 0,
    },
    "singing": {
        "f0_method": "rmvpe",
        "index_rate": 0.75,   # tuned higher -- the risk register's "tuned index"
        "protect": 0.33,
        "filter_radius": 3,
        "rms_mix_rate": 0.25,
        "resample_sr": 0,
    },
}
_convert_profiles_override = os.environ.get("OFFLINE_AI_AUDIO_STUDIO_CONVERT_PROFILES")
if _convert_profiles_override:
    import json as _json

    AUDIO_STUDIO_CONVERT_PROFILES.update(_json.loads(_convert_profiles_override))

# The speaker id inside a single-speaker RVC model (RVC's `sid` -- 0 for the
# one-voice models this project trains/imports).
AUDIO_STUDIO_CONVERT_SPEAKER_ID: int = int(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_CONVERT_SPEAKER_ID", 0)
)

# --- The shared voice-model LIBRARY (§5.4 "voice-model library folder") ------
# Each voice model = a `.pth` (the RVC generator weights) + an OPTIONAL `.index`
# (the FAISS retrieval index) + a `.json` sidecar (label, mode, sample rate,
# source). Bundled/pretrained models ship here; trained runs publish here;
# users import here (browser upload OR the documented filesystem drop,
# docs/RVC_SETUP.md). Mirrors Image Studio's shared `loras/` store: survives
# session wipes BY DESIGN (a voice model is a durable downloadable artifact,
# like a KB document -- the training DATASET is what gets wiped). The download
# endpoints serve STRICTLY from inside this folder (validated stem, never a
# path).
AUDIO_STUDIO_VOICE_MODELS_DIR: Path = Path(
    os.environ.get(
        "OFFLINE_AI_AUDIO_STUDIO_VOICE_MODELS_DIR",
        str(PRODUCTS_DIR / "audio_studio" / "voice_models"),
    )
)
# Max size (MB) for an imported `.pth` / `.index` upload. A single-speaker RVC
# `.pth` is ~55MB; a `.index` can be larger on a big dataset -- generous but
# bounded. The primary import path for large models is the documented
# filesystem drop; the browser upload is the convenience path.
AUDIO_STUDIO_VOICE_MODEL_MAX_UPLOAD_MB: int = int(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_VOICE_MODEL_MAX_UPLOAD_MB", 200)
)

# --- Conversion mock knobs --------------------------------------------------
# The mock converter's output sample rate + how its (deterministic, keyed)
# placeholder tone's length relates to the source clip. Ignored in real mode.
AUDIO_STUDIO_CONVERT_MOCK_SAMPLE_RATE: int = int(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_CONVERT_MOCK_SAMPLE_RATE", 40000)
)
# RVC's model sample rates are 32k/40k/48k; 40k is the community default.
AUDIO_STUDIO_CONVERT_DEFAULT_SR: int = int(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_CONVERT_DEFAULT_SR", 40000)
)

# --- RVC install (the REAL path; loaded/run in Phase 8) ---------------------
# RVC is a REPO, not a pip package (`01_PROJECT_DESIGN.md` §5.4 / this task's
# prompt: "Document RVC's offline install ... it's a repo, not a pip package").
# docs/RVC_SETUP.md has the offline install; every path is env-overridable so
# Phase-8 bring-up never edits code. Layout mirrors FluxGym's:
#   engines/rvc/                 the RVC-Project checkout (infer-web.py, infer/, assets/)
#   engines/rvc/env/             its own venv (its torch/deps differ from ours)
#   engines/rvc/assets/hubert/hubert_base.pt
#   engines/rvc/assets/rmvpe/rmvpe.pt
#   engines/rvc/assets/pretrained_v2/{f0G40k.pth,f0D40k.pth}
AUDIO_STUDIO_RVC_DIR: Path = Path(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_RVC_DIR", str(ENGINES_DIR / "rvc"))
)
AUDIO_STUDIO_RVC_PYTHON_EXE: Path = Path(
    os.environ.get(
        "OFFLINE_AI_AUDIO_STUDIO_RVC_PYTHON_EXE",
        str(AUDIO_STUDIO_RVC_DIR / "env" / ("Scripts" if os.name == "nt" else "bin")
            / ("python.exe" if os.name == "nt" else "python")),
    )
)
# HuBERT content encoder + RMVPE pitch model -- needed by BOTH conversion and
# training (the two files every RVC install ships in assets/).
AUDIO_STUDIO_RVC_HUBERT_PATH: Path = Path(
    os.environ.get(
        "OFFLINE_AI_AUDIO_STUDIO_RVC_HUBERT_PATH",
        str(AUDIO_STUDIO_RVC_DIR / "assets" / "hubert" / "hubert_base.pt"),
    )
)
AUDIO_STUDIO_RVC_RMVPE_PATH: Path = Path(
    os.environ.get(
        "OFFLINE_AI_AUDIO_STUDIO_RVC_RMVPE_PATH",
        str(AUDIO_STUDIO_RVC_DIR / "assets" / "rmvpe" / "rmvpe.pt"),
    )
)
# The v2 pretrained base the trainer fine-tunes FROM (the f0 generator +
# discriminator at the model sample rate). Directory + the two filenames.
AUDIO_STUDIO_RVC_PRETRAINED_DIR: Path = Path(
    os.environ.get(
        "OFFLINE_AI_AUDIO_STUDIO_RVC_PRETRAINED_DIR",
        str(AUDIO_STUDIO_RVC_DIR / "assets" / "pretrained_v2"),
    )
)
# Sample rate tag for the pretrained base + trained model ("40k"/"48k"/"32k").
AUDIO_STUDIO_RVC_SAMPLE_RATE_TAG: str = os.environ.get(
    "OFFLINE_AI_AUDIO_STUDIO_RVC_SAMPLE_RATE_TAG", "40k"
)
AUDIO_STUDIO_RVC_VERSION: str = os.environ.get(
    "OFFLINE_AI_AUDIO_STUDIO_RVC_VERSION", "v2"
)
AUDIO_STUDIO_RVC_DEVICE: str = os.environ.get(
    "OFFLINE_AI_AUDIO_STUDIO_RVC_DEVICE", "cuda:0"
)
# Half precision on the GPU (RVC's `is_half` -- True on CUDA, False on CPU).
AUDIO_STUDIO_RVC_IS_HALF: bool = _env_flag("OFFLINE_AI_AUDIO_STUDIO_RVC_IS_HALF", True)

# --- train-a-voice: the exclusive-GPU training job (FluxGym pattern) ---------
# The dedicated MODEL_TABLE row + product id acquired EXCLUSIVELY for a run
# (mirrors IMAGE_STUDIO_TRAIN_*). The distinct id trips one-product-at-a-time
# (resident engines unload first) AND is deliberately NOT registered with the
# idle policy, so the ~5-min service sweep can never kill an overnight run --
# only completion, Cancel, or Release VRAM (whose unloader aborts the
# subprocess) ends it.
AUDIO_STUDIO_TRAIN_KEY: str = "voice_train"
AUDIO_STUDIO_TRAIN_PRODUCT_ID: str = os.environ.get(
    "OFFLINE_AI_AUDIO_STUDIO_TRAIN_PRODUCT_ID", "audio_studio_training"
)
# Per-run working folders (dataset + generated config + logs + raw outputs).
# Gitignored; OUTSIDE the session temp tree on purpose -- a session wipe
# (leaving the page) must never delete the dataset out from under a running
# job. Reuses the shared training_runs/ root the FluxGym trainer uses, under
# an `rvc/` subfolder so the two trainers never collide.
AUDIO_STUDIO_TRAIN_RUNS_DIR: Path = Path(
    os.environ.get(
        "OFFLINE_AI_AUDIO_STUDIO_TRAIN_RUNS_DIR",
        str(BASE_DIR / "training_runs" / "rvc"),
    )
)
# The training preset: RVC trains a good single voice on <=10 min of clean
# audio in ~20 epochs; batch size 8 fits the 16GB card. save_every_n_epochs
# 0 -> save only the final checkpoint (half-trained ckpts just eat disk).
# total_epochs is the "run a while / overnight-safe" sizing (RVC is far faster
# than Flux LoRA training, but still a long exclusive-GPU job). Env-overridable
# as one JSON blob for Phase-8 tuning without a code edit.
AUDIO_STUDIO_TRAIN_PRESET: dict = {
    "total_epochs": int(os.environ.get("OFFLINE_AI_AUDIO_STUDIO_TRAIN_EPOCHS", 20)),
    "batch_size": int(os.environ.get("OFFLINE_AI_AUDIO_STUDIO_TRAIN_BATCH_SIZE", 8)),
    "save_every_epoch": int(os.environ.get("OFFLINE_AI_AUDIO_STUDIO_TRAIN_SAVE_EVERY_EPOCH", 0)),
    "sample_rate": AUDIO_STUDIO_RVC_SAMPLE_RATE_TAG,
    "f0_method": "rmvpe",   # the accurate pitch method for feature extraction
    "version": AUDIO_STUDIO_RVC_VERSION,
}
_train_preset_override = os.environ.get("OFFLINE_AI_AUDIO_STUDIO_TRAIN_PRESET")
if _train_preset_override:
    import json as _json

    AUDIO_STUDIO_TRAIN_PRESET.update(_json.loads(_train_preset_override))

# The design's dataset guidance: "10+ min of clean audio" recommended. We do
# NOT reject a short dataset (a user experimenting with 2 min still gets a
# model) -- the UI shows the 10-min recommendation and the job meta reports the
# probed dataset minutes so an under-fed run is visible, not blocked. The
# min/max FILE bounds already live in AUDIO_STUDIO_TRAIN_MIN/MAX_FILES (§16).
AUDIO_STUDIO_TRAIN_RECOMMENDED_MINUTES: float = float(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_TRAIN_RECOMMENDED_MINUTES", 10.0)
)

# The sandbox mock trainer (component_mode("rvc") == "mock"): a REAL subprocess
# (scripts/mock_rvc_train.py, stdlib-only, launched with THIS interpreter) that
# prints RVC-shaped progress lines (preprocess -> feature/f0 -> per-epoch train
# -> index) and writes a valid minimal .pth + .index -- so launch/parse/cancel/
# collect run the true code path (dev_phases/01_SANDBOX_WORKFLOW.md §5).
AUDIO_STUDIO_RVC_MOCK_SCRIPT: Path = Path(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_RVC_MOCK_SCRIPT", str(SCRIPTS_DIR / "mock_rvc_train.py"))
)
# Synthetic steps-per-epoch + per-step pause for the mock run. 0 delay keeps
# pytest instant; the demo raises it so the loss curve visibly advances.
AUDIO_STUDIO_RVC_MOCK_STEPS_PER_EPOCH: int = int(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_RVC_MOCK_STEPS_PER_EPOCH", 4)
)
AUDIO_STUDIO_RVC_MOCK_STEP_DELAY_S: float = float(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_RVC_MOCK_STEP_DELAY_S", 0.0)
)
# The pollable job's loss curve cap (mirrors IMAGE_STUDIO_TRAIN_LOSS_POINTS):
# past this, the [step, loss] history is thinned so a long run's poll payload
# stays bounded while the curve keeps its shape.
AUDIO_STUDIO_TRAIN_LOSS_POINTS: int = int(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_TRAIN_LOSS_POINTS", 200)
)


# ---------------------------------------------------------------------------
# 16e. Audio Studio -- Make Music (ACE-Step, Task 5.5)
# ---------------------------------------------------------------------------
# `01_PROJECT_DESIGN.md` §5.3's music sentence: ACE-Step covers text->music,
# text+lyrics->sung vocals, +reference-voice (approximate), the "your singing
# + generated backing" flow (generate-instrumental-then-mix-your-vocal), plus
# lyrics tags, duration control, reference audio, and the iterative ops
# repaint / retake / edit / extend. Consumed by
# `backend/products/audio_studio/music.py` -- the ACE-Step wrapper behind the
# Make Music tab and the `music.generate()` internal API Atelier (Phase 6:
# Wedding custom songs, Dance Coach practice music) imports.
#
# How it is served (`01_PROJECT_DESIGN.md` "How models are served"): ACE-Step
# is an ``inprocess`` engine (MODEL_TABLE key `music`, engine `music`, <4GB,
# service policy) -- it loads directly in Python via the Model Manager, exactly
# like XTTS (`tts`) and RVC (`voice_conversion`); acquiring `music` loads it,
# one-product-at-a-time guarantees nothing else is resident while it composes,
# and Release VRAM / leaving Audio Studio unloads it.
#
# Sandbox note (`dev_phases/01_SANDBOX_WORKFLOW.md` §2/§5): the engine
# touchpoint is behind `component_mode("music")`. The MOCK generator writes a
# valid WAV whose pitch is keyed on the prompt/lyrics/seed/op (+ a sidecar
# recording the inputs); crucially it performs REAL audio manipulation for the
# iterative ops -- repaint splices a fresh tone into only the [start,end]
# range of the prior WAV, extend appends fresh audio -- so the whole path
# (generation, retake/repaint/extend, the vocal mix, the Model-Manager
# lazy-load) runs end to end here. The mix itself is REAL pure-stdlib DSP
# (`audio_io.mix_wav_over_bed`: decode, resample, loudness-normalize, duck,
# sum) that runs in the sandbox on WAV; only real ACE-Step weights + audio
# QUALITY and decoding a COMPRESSED (webm/opus) recorded vocal via ffmpeg are
# Phase-8 ledger rows (docs/DEFERRED_VERIFICATION.md DV-202...DV-208).

AUDIO_STUDIO_MUSIC_PRODUCT_ID: str = AUDIO_STUDIO_PRODUCT_ID
# The MODEL_TABLE key music generation loads (section 6, <4GB, engine "music").
AUDIO_STUDIO_MUSIC_KEY: str = "music"
# Idle-policy feature name (service-style: unloads on leaving Audio Studio or
# after the ~5-min service idle window -- Task 0.5).
AUDIO_STUDIO_MUSIC_FEATURE: str = "music"

# The iterative ACE-Step operations the tab exposes on a prior result
# (§5.3 "repaint, retake, edit, extend"). `edit` (re-word lyrics keeping the
# melody) is folded into `repaint` with new lyrics for the range, so the tab
# surfaces these three.
AUDIO_STUDIO_MUSIC_OP_GENERATE: str = "generate"
AUDIO_STUDIO_MUSIC_OP_RETAKE: str = "retake"
AUDIO_STUDIO_MUSIC_OP_REPAINT: str = "repaint"
AUDIO_STUDIO_MUSIC_OP_EXTEND: str = "extend"
AUDIO_STUDIO_MUSIC_OP_MIX: str = "mix"

# ACE-Step publishes 44.1kHz stereo; the real path reports the model's own
# rate after load. The MOCK writes a lighter mono clip so a long (up to
# AUDIO_STUDIO_MUSIC_MAX_DURATION_S) placeholder stays a manageable in-memory
# data URL in the sandbox -- only quality is deferred, not length.
AUDIO_STUDIO_MUSIC_SAMPLE_RATE: int = int(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_MUSIC_SAMPLE_RATE", 44100)
)
AUDIO_STUDIO_MUSIC_MOCK_SAMPLE_RATE: int = int(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_MUSIC_MOCK_SAMPLE_RATE", 22050)
)
# Optional artificial per-stage pause the MOCK generator takes so a sandbox
# generation visibly advances its progress bar (real generation is naturally
# slow). 0 = no pause (pytest default). Ignored in real mode.
AUDIO_STUDIO_MUSIC_MOCK_STAGE_DELAY_S: float = float(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_MUSIC_MOCK_STAGE_DELAY_S", 0.0)
)

# Extend adds this-many seconds by default; bounded so one extend can't blow
# past the duration ceiling. Repaint needs a non-empty [start,end) range.
AUDIO_STUDIO_MUSIC_DEFAULT_EXTEND_S: float = float(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_MUSIC_DEFAULT_EXTEND_S", 15.0)
)

# The lyrics structure tags the editor hints at + the tab's clickable chips
# (§5.3 "lyrics tags", Task 5.5 "structure tags like [verse]/[chorus]").
# ACE-Step reads these bracket tags to structure the sung vocals; they are
# hints, never a hard requirement, so free-form lyrics work too.
AUDIO_STUDIO_MUSIC_LYRIC_TAGS: tuple = (
    "[verse]",
    "[chorus]",
    "[bridge]",
    "[intro]",
    "[outro]",
    "[pre-chorus]",
    "[hook]",
    "[instrumental]",
)

# --- The vocal mix ("your singing + generated backing") ---------------------
# `01_PROJECT_DESIGN.md` §5.3: implemented as generate-instrumental-then-mix-
# your-vocal. `audio_io.mix_wav_over_bed` loudness-normalizes both stems to a
# common target, ducks the instrumental a touch so the vocal sits on top, and
# sums them at the user-chosen start offset. All pure-stdlib DSP (runs REAL in
# the sandbox on WAV). Env-overridable for Phase-8 taste.
# Target RMS loudness (dBFS) both stems are normalized toward before mixing.
AUDIO_STUDIO_MUSIC_MIX_TARGET_DBFS: float = float(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_MUSIC_MIX_TARGET_DBFS", -18.0)
)
# How far the instrumental is ducked (dB, negative) under the vocal so the
# voice stays intelligible on top of the backing.
AUDIO_STUDIO_MUSIC_MIX_BED_DUCK_DB: float = float(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_MUSIC_MIX_BED_DUCK_DB", -3.0)
)
# Default + max user vocal-gain trim (dB) and the max start offset (seconds)
# the mixer accepts (a generous bound against a silly request, not a musical
# limit).
AUDIO_STUDIO_MUSIC_MIX_DEFAULT_VOCAL_GAIN_DB: float = float(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_MUSIC_MIX_DEFAULT_VOCAL_GAIN_DB", 0.0)
)
AUDIO_STUDIO_MUSIC_MIX_MAX_VOCAL_GAIN_DB: float = float(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_MUSIC_MIX_MAX_VOCAL_GAIN_DB", 12.0)
)
AUDIO_STUDIO_MUSIC_MIX_MAX_OFFSET_S: float = float(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_MUSIC_MIX_MAX_OFFSET_S", 60.0)
)
# The normalizer never boosts a near-silent stem by more than this (dB) -- so
# a silent/quiet vocal doesn't get amplified into pure noise chasing the
# target loudness.
AUDIO_STUDIO_MUSIC_MIX_MAX_NORMALIZE_BOOST_DB: float = float(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_MUSIC_MIX_MAX_NORMALIZE_BOOST_DB", 20.0)
)

# --- ACE-Step (the REAL path; loaded/run in Phase 8) ------------------------
# ACE-Step is fetched offline into the shared HF cache (`ace-step/ACE-Step-1.5`
# + `ACE-Step/ACE-Step-v1-3.5B`, `scripts/download_all.py`) and driven by the
# `acestep` package's `ACEStepPipeline`. Every knob is env-overridable so
# Phase-8 bring-up never edits code. Blind-authored from the ACE-Step repo +
# reconciled against the pinned checkout in Phase 8 (DV-207).
AUDIO_STUDIO_ACE_CHECKPOINT_DIR: str = os.environ.get(
    "OFFLINE_AI_AUDIO_STUDIO_ACE_CHECKPOINT_DIR",
    str(HF_HOME_DIR / "hub"),
)
AUDIO_STUDIO_ACE_MODEL_ID: str = os.environ.get(
    "OFFLINE_AI_AUDIO_STUDIO_ACE_MODEL_ID", "ACE-Step/ACE-Step-v1-3.5B"
)
# "auto" lets the real loader pick CUDA when present (ACE-Step can CPU-offload
# for a slow Phase-8 smoke test). device_id is the CUDA ordinal.
AUDIO_STUDIO_ACE_DEVICE_ID: int = int(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_ACE_DEVICE_ID", 0)
)
AUDIO_STUDIO_ACE_DTYPE: str = os.environ.get(
    "OFFLINE_AI_AUDIO_STUDIO_ACE_DTYPE", "bfloat16"
)
# <4GB on the 16GB card is comfortable; these keep peak VRAM in budget and are
# the ACE-Step defaults for a good result. cpu_offload/torch_compile stay off
# by default (offload trades speed for VRAM; compile needs a warmup).
AUDIO_STUDIO_ACE_INFER_STEPS: int = int(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_ACE_INFER_STEPS", 60)
)
AUDIO_STUDIO_ACE_GUIDANCE_SCALE: float = float(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_ACE_GUIDANCE_SCALE", 15.0)
)
AUDIO_STUDIO_ACE_CPU_OFFLOAD: bool = _env_flag(
    "OFFLINE_AI_AUDIO_STUDIO_ACE_CPU_OFFLOAD", False
)
AUDIO_STUDIO_ACE_TORCH_COMPILE: bool = _env_flag(
    "OFFLINE_AI_AUDIO_STUDIO_ACE_TORCH_COMPILE", False
)
# Retake variance (0..1, how far a retake departs from the prior seed) and the
# reference-audio strength (0..1, how strongly a reference clip steers the
# audio2audio conditioning -- the "+reference voice (approximate)" path).
AUDIO_STUDIO_ACE_RETAKE_VARIANCE: float = float(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_ACE_RETAKE_VARIANCE", 0.5)
)
AUDIO_STUDIO_ACE_REF_AUDIO_STRENGTH: float = float(
    os.environ.get("OFFLINE_AI_AUDIO_STUDIO_ACE_REF_AUDIO_STRENGTH", 0.5)
)

# --- One engine at a time (Task 5.6) ----------------------------------------
# All five Audio Studio tabs share ONE product id (`AUDIO_STUDIO_PRODUCT_ID`),
# so the Model Manager's ordinary one-PRODUCT-at-a-time rule (which only fires
# on a *different* product_id) never sees a tab switch as a swap. Each engine's
# own `acquire*()` (tts.acquire_engine / stt.acquire / voice_convert.
# acquire_conversion / music.acquire) additionally checks this full set for a
# resident SIBLING key and unloads it first -- "load one at a time" (§5.3/
# §5.4/§5.5) across TTS<->STT<->RVC<->ACE-Step, not just within one engine's
# own family (XTTS<->Higgs). `voice_train` is excluded: it runs under its OWN
# product id (`AUDIO_STUDIO_TRAIN_PRODUCT_ID`) under the exclusive-GPU lock,
# a different mechanism entirely.
AUDIO_STUDIO_ENGINE_KEYS: tuple = (
    AUDIO_STUDIO_TTS_KEY,
    AUDIO_STUDIO_TTS_EMOTIONAL_KEY,
    KB_STT_KEY,
    AUDIO_STUDIO_CONVERT_KEY,
    AUDIO_STUDIO_MUSIC_KEY,
)


# ===========================================================================
# Atelier -> Language Teacher (Phase 6, Task 6.2)
# ===========================================================================
# `01_PROJECT_DESIGN.md` §7.2 item 1: self-authoring courses + multi-modal
# lessons for the 7 languages -- the VLM writes a course as strict JSON,
# lessons render with text + Flux flashcard images + XTTS audio, and speaking
# practice runs faster-whisper with WORD-level (approximate) feedback. Every
# heavy engine is one already in the master table (VLM / Flux / XTTS /
# whisper); Language Teacher only orchestrates them, loading ONE at a time.

# The dashboard-tile id is the umbrella "atelier"; each sub-module is its OWN
# product-scope (§7.1). This MUST equal
# `atelier.service.product_id_for("language_teacher")` == "atelier_" + module.
LANGUAGE_TEACHER_MODULE_ID: str = "language_teacher"
LANGUAGE_TEACHER_PRODUCT_ID: str = "atelier_language_teacher"

# The 7 languages the Language Teacher authors + speaks -- exactly XTTS-v2's
# coverage (§7.2 item 1: en/es/fr/de/ru/zh/ja), reusing the Audio Studio table
# so there is one source of truth for "which languages does the voice engine
# cover".
LANGUAGE_TEACHER_LANGUAGES: dict = dict(AUDIO_STUDIO_LANGUAGES)

# CEFR levels a course can target (A1 beginner -> C1 advanced). C2 is omitted:
# the design names "A1-C1".
LANGUAGE_TEACHER_LEVELS: tuple = ("A1", "A2", "B1", "B2", "C1")

# The four master-table engine keys Language Teacher drives, in load order
# across a lesson: the VLM authors (llama-server), Flux draws flashcards
# (ComfyUI), XTTS narrates + whisper scores speaking (both in-process). All
# four share this ONE product id, so -- exactly like Audio Studio's tabs --
# the Model Manager's ordinary one-PRODUCT-at-a-time rule never sees a
# within-Language-Teacher engine change as a swap; `lesson_render.acquire_engine`
# unloads a resident SIBLING from this set first so the four NEVER co-reside
# beyond the 16GB budget (§7.1 "never exceeds 16GB").
LANGUAGE_TEACHER_VLM_KEY: str = "vlm"
LANGUAGE_TEACHER_IMAGE_KEY: str = IMAGE_STUDIO_GEN_PRIMARY_KEY   # Flux.1-dev fp8
LANGUAGE_TEACHER_TTS_KEY: str = AUDIO_STUDIO_TTS_KEY            # XTTS-v2
LANGUAGE_TEACHER_STT_KEY: str = KB_STT_KEY                     # faster-whisper
LANGUAGE_TEACHER_ENGINE_KEYS: tuple = (
    LANGUAGE_TEACHER_VLM_KEY,
    LANGUAGE_TEACHER_IMAGE_KEY,
    LANGUAGE_TEACHER_TTS_KEY,
    LANGUAGE_TEACHER_STT_KEY,
)

# Course-authoring: how many times to re-prompt the VLM with the validation
# error when its JSON does not satisfy the schema (§7.2 "validate + auto-retry
# malformed generations"). Kept small -- a well-behaved model gets it right in
# 1-2 tries; a persistently broken model surfaces a clear error, not a hang.
LANGUAGE_TEACHER_AUTHOR_MAX_RETRIES: int = int(
    os.environ.get("OFFLINE_AI_LANGUAGE_TEACHER_AUTHOR_MAX_RETRIES", 2)
)
# Sanity ceilings the schema validator enforces so a runaway generation can't
# author a 10,000-item course the renderer then tries to draw flashcards for.
LANGUAGE_TEACHER_MAX_UNITS: int = 20
LANGUAGE_TEACHER_MAX_LESSONS_PER_UNIT: int = 20
LANGUAGE_TEACHER_MAX_ITEMS_PER_LESSON: int = 40
# Session-scoped course library cap (wiped on leaving the sub-module anyway);
# bounds an author-in-a-loop. Import counts against the same cap.
LANGUAGE_TEACHER_MAX_COURSES: int = int(
    os.environ.get("OFFLINE_AI_LANGUAGE_TEACHER_MAX_COURSES", 12)
)

# Flashcard image generation (the Flux T2I recipe, batch-queued). A flashcard
# is a small square illustration; 768px keeps a lesson's batch cheap and well
# under the fp8 budget (no Q5_K_S fallback needed at this size -- flashcards
# never hit the fp8 OOM edge Image Studio's 1024px reference mode does).
LANGUAGE_TEACHER_FLASHCARD_EDGE: int = int(
    os.environ.get("OFFLINE_AI_LANGUAGE_TEACHER_FLASHCARD_EDGE", 768)
)
LANGUAGE_TEACHER_FLASHCARD_STEPS: int = int(
    os.environ.get("OFFLINE_AI_LANGUAGE_TEACHER_FLASHCARD_STEPS", 20)
)
LANGUAGE_TEACHER_FLASHCARD_GUIDANCE: float = float(
    os.environ.get("OFFLINE_AI_LANGUAGE_TEACHER_FLASHCARD_GUIDANCE", 3.5)
)
# Appended to every vocab item's flashcard_prompt so the batch renders as a
# consistent set of clean, text-free educational cards (the VLM writes the
# subject; this fixes the look).
LANGUAGE_TEACHER_FLASHCARD_STYLE: str = os.environ.get(
    "OFFLINE_AI_LANGUAGE_TEACHER_FLASHCARD_STYLE",
    "flat vector illustration, simple, bold, centered subject, plain white "
    "background, educational flashcard, no text, no words, no letters",
)

# The verbatim honest-limit note the speaking-practice UI + API must show
# (§7.2 item 1 "Honest note: offline pronunciation scoring is approximate"; the
# Task-6.2 prompt pins the EXACT wording). Word-level, never phoneme-level.
LANGUAGE_TEACHER_PRONUNCIATION_NOTE: str = (
    "Offline pronunciation scoring is approximate — feedback is "
    "word-level, not phoneme-level."
)


# ===========================================================================
# Atelier sub-module -- Storyforge Studio (Task 6.4, PHASE_6_ATELIER.md)
# ===========================================================================
# `01_PROJECT_DESIGN.md` §7.2 item 6: cartoon / cinematic / childbook illustrated
# stories. VLM writes the story tuned to age/mood -> per-page Flux illustrations
# in a chosen STYLE with CONSISTENT recurring characters (the named risk) ->
# reportlab PDF book -> XTTS narration (Higgs optional). (The optional short
# Wan2.2 clip was removed on 2026-12-08.) Like every Atelier sub-module it is its
# OWN product-scope, loading only its own engines (VLM to author, Flux to
# illustrate, XTTS to narrate), ONE at a time, so it never exceeds the 16GB
# budget (§7.1).

# The dashboard-tile id is the umbrella "atelier"; Storyforge is its own scope.
# This MUST equal `atelier.service.product_id_for("storyforge_studio")`.
STORYFORGE_MODULE_ID: str = "storyforge_studio"
STORYFORGE_PRODUCT_ID: str = "atelier_storyforge_studio"

# The master-table engine keys Storyforge drives, in the order a book uses them:
# the VLM authors the story (llama-server), Flux illustrates the pages (ComfyUI,
# fp8 primary or -- when the IP-Adapter is stacked -- GGUF Q5_K_S), and XTTS
# narrates (Higgs optional). All share the ONE
# product id above so -- exactly like Language Teacher -- the Model
# Manager's one-PRODUCT rule never sees a within-Storyforge engine change as a
# swap; `illustrate.acquire_base` / `narrate` unload a resident SIBLING first so
# no two ever co-reside beyond budget.
STORYFORGE_VLM_KEY: str = "vlm"
STORYFORGE_IMAGE_PRIMARY_KEY: str = IMAGE_STUDIO_GEN_PRIMARY_KEY   # Flux.1-dev fp8 (~11GB)
STORYFORGE_IMAGE_CONTROL_KEY: str = IMAGE_STUDIO_GEN_FALLBACK_KEY  # Flux.1-dev GGUF Q5_K_S (~8.3GB)
STORYFORGE_TTS_KEY: str = AUDIO_STUDIO_TTS_KEY                     # XTTS-v2
STORYFORGE_TTS_EMOTIONAL_KEY: str = AUDIO_STUDIO_TTS_EMOTIONAL_KEY  # Higgs (optional pack)
# Every base/engine key Storyforge may hold resident (used by the within-product
# swap helper so a page's base change -- fp8 <-> Q5_K_S -- and a phase change --
# Flux -> XTTS -- never leave two engines co-resident).
STORYFORGE_ENGINE_KEYS: tuple = (
    STORYFORGE_VLM_KEY,
    STORYFORGE_IMAGE_PRIMARY_KEY,
    STORYFORGE_IMAGE_CONTROL_KEY,
    STORYFORGE_TTS_KEY,
    STORYFORGE_TTS_EMOTIONAL_KEY,
)

# Story authoring: how many times to re-prompt the VLM with the validation error
# when its story JSON does not satisfy the schema (§7.2 "validate + auto-retry").
STORYFORGE_AUTHOR_MAX_RETRIES: int = int(
    os.environ.get("OFFLINE_AI_STORYFORGE_AUTHOR_MAX_RETRIES", 2)
)

# The three book FORMATS (§7.2 item 6). The format tunes the STORY's voice +
# layout + a sensible default illustration style; the illustration STYLE LoRA is
# an independent axis (a childbook can be rendered Pixar-3D or anime), which is
# why the manual test renders "one recurring character in two styles".
STORYFORGE_FORMATS: dict = {
    "childbook": {
        "name": "Children's picture book",
        "description": "Gentle, simple prose for young readers; big illustration, short text per page.",
        "default_style": "pixar_3d",
        "sentences_per_page": 2,
    },
    "cartoon": {
        "name": "Cartoon",
        "description": "Playful, lively comic-style storytelling with bold, expressive scenes.",
        "default_style": "anime",
        "sentences_per_page": 3,
    },
    "cinematic": {
        "name": "Cinematic",
        "description": "Dramatic, richly-described scenes with a film-look; longer prose per page.",
        "default_style": "cinematic",
        "sentences_per_page": 4,
    },
}
STORYFORGE_DEFAULT_FORMAT: str = "childbook"

# The illustration STYLE LoRAs (§7.2 "Style LoRAs (Civitai): realistic/photoreal,
# cinematic/film-look, Pixar/Disney 3D, anime, vector"; §4.2b "character LoRA +
# style LoRAs"). Each is a Flux LoRA applied inside the workflow graph (a
# `LoraLoaderModelOnly` node, like the Custom-Subject LoRA, so it never adds a
# MODEL_TABLE row). `lora_file` is the shipped bundle filename the loader node
# references (added to COMFY_AUX_MODEL_FILES below); `prompt_suffix` fixes the
# LOOK the way PPT Maker's IMAGE_STYLE does; `strength` is the LoRA weight;
# `trigger` is the LoRA's trigger phrase, added to every page prompt.
# The files come from scripts/download_comfy_models.py --group styles (sources in
# docs/MODEL_SOURCES.md); trigger and strength follow each model card:
#   photoreal  XLabs-AI/flux-lora-collection realism  (no trigger)
#   cinematic  alvdansen/flux_film_foto               ("flmft photo style")
#   pixar_3d   prithivMLmods/Canopus-Pixar-3D-Flux-LoRA ("Pixar 3D")
#   anime      XLabs-AI/flux-lora-collection anime    (no trigger)
#   vector     Shakker-Labs/FLUX.1-dev-LoRA-Vector-Journey (its full trigger
#              sentence; card: scale 0.8-1.0)
# How each looks on real pages is still to be checked (docs/DEFERRED_VERIFICATION.md).
STORYFORGE_STYLES: dict = {
    "photoreal": {
        "name": "Realistic / Photoreal",
        "lora_file": "flux_realism_lora.safetensors",
        "strength": 0.9,
        "trigger": "",
        "prompt_suffix": (
            "realistic photorealistic illustration, natural lighting, detailed, "
            "lifelike, high dynamic range"
        ),
    },
    "cinematic": {
        "name": "Cinematic / Film look",
        "lora_file": "flux_cinematic_lora.safetensors",
        "strength": 0.9,
        "trigger": "flmft photo style",
        "prompt_suffix": (
            "cinematic film still, dramatic lighting, shallow depth of field, "
            "movie color grading, atmospheric"
        ),
    },
    "pixar_3d": {
        "name": "Pixar / Disney 3D",
        "lora_file": "flux_pixar_3d_lora.safetensors",
        "strength": 0.95,
        "trigger": "Pixar 3D",
        "prompt_suffix": (
            "Pixar Disney style 3D render, soft global illumination, expressive "
            "friendly character, rounded shapes, vibrant, wholesome"
        ),
    },
    "anime": {
        "name": "Anime",
        "lora_file": "flux_anime_lora.safetensors",
        "strength": 0.9,
        "trigger": "",
        "prompt_suffix": (
            "anime illustration, clean line art, cel shading, expressive eyes, "
            "vibrant colors, studio-quality"
        ),
    },
    "vector": {
        "name": "Vector",
        "lora_file": "flux_vector_lora.safetensors",
        "strength": 0.9,
        "trigger": "artistic style blends reality and illustration elements.",
        "prompt_suffix": (
            "flat vector illustration, bold clean shapes, minimal, solid colors, "
            "storybook vector art"
        ),
    },
}
STORYFORGE_DEFAULT_STYLE: str = "pixar_3d"

# A shared negative prompt so illustrations stay clean, text-free storybook art
# (the VLM writes the scene; this fixes what to avoid). Applied to every page.
STORYFORGE_NEGATIVE_PROMPT: str = os.environ.get(
    "OFFLINE_AI_STORYFORGE_NEGATIVE_PROMPT",
    "text, words, letters, caption, watermark, signature, speech bubble, "
    "multiple heads, extra limbs, deformed, low quality, blurry, cropped",
)

# The audience-age + mood the story is tuned to (§7.2 "audience age, mood").
STORYFORGE_MIN_AGE: int = int(os.environ.get("OFFLINE_AI_STORYFORGE_MIN_AGE", 2))
STORYFORGE_MAX_AGE: int = int(os.environ.get("OFFLINE_AI_STORYFORGE_MAX_AGE", 99))
STORYFORGE_DEFAULT_AGE: int = int(os.environ.get("OFFLINE_AI_STORYFORGE_DEFAULT_AGE", 6))
STORYFORGE_MOODS: tuple = (
    "cheerful",
    "adventurous",
    "cozy",
    "whimsical",
    "mysterious",
    "heartwarming",
    "exciting",
    "calming",
)
STORYFORGE_DEFAULT_MOOD: str = "cheerful"

# Page-count bounds. A book is a cover + a title page + N story pages; this is
# the STORY-page count (the manual test is an 8-page childbook).
STORYFORGE_MIN_PAGES: int = int(os.environ.get("OFFLINE_AI_STORYFORGE_MIN_PAGES", 3))
STORYFORGE_MAX_PAGES: int = int(os.environ.get("OFFLINE_AI_STORYFORGE_MAX_PAGES", 24))
STORYFORGE_DEFAULT_PAGES: int = int(os.environ.get("OFFLINE_AI_STORYFORGE_DEFAULT_PAGES", 8))
# Recurring-character bound (the consistency machinery re-describes each of these
# in every page prompt; a large cast dilutes both the prompt and consistency).
STORYFORGE_MAX_CHARACTERS: int = int(os.environ.get("OFFLINE_AI_STORYFORGE_MAX_CHARACTERS", 4))
# Session-scoped story library cap (wiped on leaving the sub-module anyway).
STORYFORGE_MAX_STORIES: int = int(os.environ.get("OFFLINE_AI_STORYFORGE_MAX_STORIES", 12))

# Illustration size + sampler (a storybook illustration is a large near-square;
# 1024x1024 is the fp8 edge -- §4.3 "Storyforge with a stacked IP-Adapter sits at
# the fp8 edge"). Kept at/below 1024 so the fp8 no-IP page fits comfortably and
# the IP-stacked page runs on Q5_K_S (the switch below).
STORYFORGE_IMAGE_WIDTH: int = int(os.environ.get("OFFLINE_AI_STORYFORGE_IMAGE_WIDTH", 1024))
STORYFORGE_IMAGE_HEIGHT: int = int(os.environ.get("OFFLINE_AI_STORYFORGE_IMAGE_HEIGHT", 1024))
STORYFORGE_IMAGE_STEPS: int = int(os.environ.get("OFFLINE_AI_STORYFORGE_IMAGE_STEPS", 25))
STORYFORGE_IMAGE_GUIDANCE: float = float(
    os.environ.get("OFFLINE_AI_STORYFORGE_IMAGE_GUIDANCE", 3.5)
)

# The consistency stack (§4.2b "character LoRA + style LoRAs" + IP-Adapter +
# fixed seed). Weights for the optional uploaded character LoRA and the
# IP-Adapter conditioned on the first accepted character image.
STORYFORGE_CHARACTER_LORA_STRENGTH: float = float(
    os.environ.get("OFFLINE_AI_STORYFORGE_CHARACTER_LORA_STRENGTH", 0.85)
)
STORYFORGE_IP_ADAPTER_WEIGHT: float = float(
    os.environ.get("OFFLINE_AI_STORYFORGE_IP_ADAPTER_WEIGHT", 0.75)
)
# The XLabs IP-Adapter checkpoint the character-locked pages load
# (illustrate_*ip_q5ks.json), injected into their `Load IP-Adapter` node per page
# (KI-089). v2 = flux-ip-adapter-v2.safetensors, the default since 2026-12-10: in
# a real pixar_3d sweep (1.0/0.85/0.75/0.6) it kept the character from page 1 and
# drew each page's own scene at every strength, while v1 pulled page 1's setting
# into every page until 0.6 and turned the scarf into a hood. On v2, 0.6-0.85
# looked almost the same; the 0.75 weight above is kept. v1 =
# flux-ip-adapter.safetensors (the same nodes). Must be in COMFY_AUX_MODEL_FILES.
STORYFORGE_IP_ADAPTER: str = os.environ.get(
    "OFFLINE_AI_STORYFORGE_IP_ADAPTER", "flux-ip-adapter-v2.safetensors"
)

# §4.2b: "Storyforge illustration | Flux.1-dev fp8 (-> Q5_K_S if IP-Adapter
# stacked)". This is a DETERMINISTIC base switch, not an OOM fallback: a page
# with NO IP-Adapter (the first character-bearing page, or a character-free page)
# renders on fp8 (`image_primary`); once the IP-Adapter is stacked to lock the
# character to the first accepted image, that page drops to GGUF Q5_K_S
# (`image_control`) -- fp8 + IP-Adapter busts 16GB, Q5_K_S + IP-Adapter fits
# (§4.3 "the VRAM math"). `illustrate.select_base()` logs the switch.
STORYFORGE_IP_STACK_DROPS_TO_Q5KS: bool = _env_flag(
    "OFFLINE_AI_STORYFORGE_IP_STACK_DROPS_TO_Q5KS", True
)

# Fixed seed per character-bearing "page family" (§7.2 "a FIXED seed per
# character-bearing page family"). All pages sharing the same set of recurring
# characters use ONE deterministic seed derived from the story id + that set, so
# composition stays consistent across pages. A per-page "regenerate" for a miss
# perturbs this base seed by a variation counter (see illustrate.py).
STORYFORGE_SEED_SALT: int = int(os.environ.get("OFFLINE_AI_STORYFORGE_SEED_SALT", 0))

# Uploaded character-LoRA cap (a trained Flux LoRA from the Phase-2 trainer,
# §4.2b "optional uploaded character LoRA (from the Phase-2 trainer)"). Reuses
# Image Studio's subject_infer publish/validate path (same shared store).
STORYFORGE_CHARACTER_LORA_MAX_UPLOAD_MB: int = int(
    os.environ.get("OFFLINE_AI_STORYFORGE_CHARACTER_LORA_MAX_UPLOAD_MB", 512)
)

# Narration (§7.2 "XTTS narration of the full book (or per page)"). The book is
# narrated in this language; XTTS covers all 7 (shared AUDIO_STUDIO_LANGUAGES).
STORYFORGE_NARRATION_LANGUAGES: dict = dict(AUDIO_STUDIO_LANGUAGES)
STORYFORGE_DEFAULT_NARRATION_LANGUAGE: str = AUDIO_STUDIO_DEFAULT_LANGUAGE
# Silence inserted between consecutive pages when the per-page clips are
# concatenated into the single full-book narration (a natural page-turn beat).
STORYFORGE_NARRATION_PAGE_GAP_S: float = float(
    os.environ.get("OFFLINE_AI_STORYFORGE_NARRATION_PAGE_GAP_S", 0.6)
)
# WAV is always produced (stdlib `wave`, no ffmpeg -- audio_io). MP3 is a
# best-effort convenience that needs ffmpeg+pydub; when absent the download is
# WAV-only with this honest note (the same ffmpeg touchpoint as the music mix,
# DV-208). Real MP3 encoding is a Phase-8 ledger row.
STORYFORGE_MP3_UNAVAILABLE_NOTE: str = (
    "MP3 export needs ffmpeg. It isn't available here, so the narration "
    "downloads as WAV only — a full-quality, universally-playable file."
)
STORYFORGE_HIGGS_NOTE: str = (
    "The optional Higgs Audio v2 pack is enabled — narration uses Higgs for a "
    "more expressive read. XTTS-v2 remains the default when the pack is off."
)


# ---------------------------------------------------------------------------
# 15n. Atelier -> Wedding (Task 6.5)
# ---------------------------------------------------------------------------
# `01_PROJECT_DESIGN.md` §7.2 item 2: the full-lifecycle wedding helper that
# **orchestrates existing engines (no new heavy models)**. Every heavy call goes
# through an ALREADY-BUILT product service / shared engine API -- the VLM
# (planning), the shared Flux T2I recipe (invitations), Image Studio's
# restore/retouch/background recipes (photo tools), ACE-Step `music.generate()`
# (songs) -- so Wedding adds NO new MODEL_TABLE row of its own. (The optional
# MuseTalk talking-photo "Keepsakes" tab was removed on 2026-12-08.)
WEDDING_MODULE_ID: str = "wedding"
WEDDING_PRODUCT_ID: str = "atelier_wedding"

# The master-table engine keys Wedding drives, across its four lifecycle tabs.
# All share the ONE product id above so -- exactly like the other Atelier
# sub-modules -- the Model Manager's one-PRODUCT rule never sees a within-Wedding
# engine change as a swap; every feature module unloads a resident SIBLING first
# (`_acquire` helpers) so no two ever co-reside beyond the 16GB budget (§7.1).
WEDDING_VLM_KEY: str = "vlm"                                  # planner (llama-server)
WEDDING_IMAGE_KEY: str = IMAGE_STUDIO_GEN_PRIMARY_KEY         # Flux.1-dev fp8 (invitations)
WEDDING_PHOTO_INPAINT_KEY: str = IMAGE_STUDIO_EDIT_INPAINT_KEY      # FLUX.1-Fill fp8 (retouch/bg-replace)
WEDDING_PHOTO_UPSCALE_KEY: str = IMAGE_STUDIO_EDIT_UPSCALE_KEY      # Real-ESRGAN (base-independent)
WEDDING_PHOTO_FACERESTORE_KEY: str = IMAGE_STUDIO_EDIT_FACERESTORE_KEY  # GFPGAN (base-independent)
WEDDING_PHOTO_REMOVEBG_KEY: str = IMAGE_STUDIO_EDIT_REMOVEBG_KEY    # BiRefNet (base-independent)
WEDDING_MUSIC_KEY: str = AUDIO_STUDIO_MUSIC_KEY              # ACE-Step (songs)
# Every base/engine key Wedding may hold resident -- used by the within-product
# swap helpers so a tab change (Planner VLM -> Invitations Flux -> Photos edit
# tool -> Music ACE-Step) never leaves two engines co-resident.
WEDDING_ENGINE_KEYS: tuple = (
    WEDDING_VLM_KEY,
    WEDDING_IMAGE_KEY,
    WEDDING_PHOTO_INPAINT_KEY,
    WEDDING_PHOTO_UPSCALE_KEY,
    WEDDING_PHOTO_FACERESTORE_KEY,
    WEDDING_PHOTO_REMOVEBG_KEY,
    WEDDING_MUSIC_KEY,
)

# ---- Planner (VLM chat + generated checklists/timelines/budget tables) -------
# The three plan kinds the VLM authors from `presets.py` templates (§7.2 item 2
# "generated checklists/timelines/budget tables"). Each is schema-validated with
# the same parse -> validate -> auto-retry loop PPT Maker / Storyforge use.
WEDDING_PLAN_KINDS: tuple = ("checklist", "timeline", "budget")
WEDDING_DEFAULT_PLAN_KIND: str = "checklist"
# How many times to re-prompt the VLM with the validation error when its plan
# JSON does not satisfy the schema.
WEDDING_PLAN_MAX_RETRIES: int = int(
    os.environ.get("OFFLINE_AI_WEDDING_PLAN_MAX_RETRIES", 2)
)
# Session-scoped plan library cap (wiped on leaving the sub-module anyway).
WEDDING_MAX_PLANS: int = int(os.environ.get("OFFLINE_AI_WEDDING_MAX_PLANS", 24))
# Guest-list CSV bound (§7.2 "guest-list CSV in/out").
WEDDING_MAX_GUESTS: int = int(os.environ.get("OFFLINE_AI_WEDDING_MAX_GUESTS", 1000))
# KB grounding of the planner chat + plan authoring (§7.2 "grounded on the KB so
# users can add vendor PDFs/quotes"). Reuses Text Hub's `kb_client.ground()`;
# Wedding keeps no index of its own.
WEDDING_KB_QUERY_K: int = int(os.environ.get("OFFLINE_AI_WEDDING_KB_QUERY_K", 6))
WEDDING_KB_MIN_SCORE: float = float(
    os.environ.get("OFFLINE_AI_WEDDING_KB_MIN_SCORE", 0.30)
)
WEDDING_KB_BUDGET_TOKENS: int = int(
    os.environ.get("OFFLINE_AI_WEDDING_KB_BUDGET_TOKENS", 1200)
)
# The planner chat's system persona (grounds the VLM in the wedding-helper role).
WEDDING_PLANNER_SYSTEM_PROMPT: str = os.environ.get(
    "OFFLINE_AI_WEDDING_PLANNER_SYSTEM_PROMPT",
    "You are a warm, practical wedding planner. You help the couple plan their "
    "day: checklists, timelines, budgets, vendors, and etiquette. Give concrete, "
    "actionable, region-neutral advice; when the couple has shared vendor quotes "
    "or documents, ground your answers on them.",
)

# ---- Invitations (Flux T2I + Pillow text overlay) ---------------------------
# A few preset styles (§7.2 item 2 "a few preset styles"). Each drives the SHARED
# Flux T2I recipe (`image_studio/workflows/generate_t2i.json`, reused like PPT
# Maker's slide images) to render a TEXT-FREE decorative background, over which
# `invitations.py` lays the couple's wording with Pillow + bundled fonts. The
# `overlay` palette is the text/panel colour the overlay uses on that background.
WEDDING_INVITE_STYLES: dict = {
    "classic": {
        "name": "Classic elegant",
        "prompt": (
            "an elegant classic wedding invitation background, cream and ivory "
            "paper, delicate gold filigree border, soft symmetrical floral "
            "flourishes in the corners, refined and timeless, lots of empty "
            "centre space, no text"
        ),
        "overlay": {"text": "#6b4f2a", "accent": "#b08d4c", "panel": "#fffdf7"},
    },
    "floral": {
        "name": "Botanical floral",
        "prompt": (
            "a romantic watercolour floral wedding invitation background, soft "
            "blush and sage greenery, loose peonies and eucalyptus around the "
            "edges, airy and light, generous empty centre, no text"
        ),
        "overlay": {"text": "#4a5d43", "accent": "#c98b93", "panel": "#fbf7f4"},
    },
    "modern": {
        "name": "Modern minimal",
        "prompt": (
            "a modern minimalist wedding invitation background, clean off-white "
            "paper, a single thin geometric arch line-frame, muted terracotta "
            "and charcoal accents, lots of negative space, no text"
        ),
        "overlay": {"text": "#2f2f33", "accent": "#c06a4d", "panel": "#f6f4f1"},
    },
    "rustic": {
        "name": "Rustic kraft",
        "prompt": (
            "a rustic wedding invitation background, warm kraft-paper texture, "
            "pressed wildflowers and simple greenery sprigs in the corners, "
            "hand-crafted and cosy, open centre area, no text"
        ),
        "overlay": {"text": "#5a4632", "accent": "#8a7a4f", "panel": "#f3ead9"},
    },
}
WEDDING_DEFAULT_INVITE_STYLE: str = "classic"
# Portrait invitation card (a 5x7-ish ratio). Well under the fp8 OOM edge, so no
# Q5_K_S fallback is needed (same reasoning as PPT Maker slide images).
WEDDING_INVITE_WIDTH: int = int(os.environ.get("OFFLINE_AI_WEDDING_INVITE_WIDTH", 768))
WEDDING_INVITE_HEIGHT: int = int(os.environ.get("OFFLINE_AI_WEDDING_INVITE_HEIGHT", 1024))
WEDDING_INVITE_STEPS: int = int(os.environ.get("OFFLINE_AI_WEDDING_INVITE_STEPS", 22))
WEDDING_INVITE_GUIDANCE: float = float(
    os.environ.get("OFFLINE_AI_WEDDING_INVITE_GUIDANCE", 3.5)
)
WEDDING_INVITE_NEGATIVE_PROMPT: str = os.environ.get(
    "OFFLINE_AI_WEDDING_INVITE_NEGATIVE_PROMPT",
    "text, words, letters, typography, caption, watermark, signature, low "
    "quality, blurry, cluttered centre",
)
# Session-scoped invitation library cap.
WEDDING_MAX_INVITES: int = int(os.environ.get("OFFLINE_AI_WEDDING_MAX_INVITES", 24))
# Bundled fonts (§7.2 "text overlay via Pillow (bundled fonts)"). The overlay
# tries these TTFs (shipped under wedding/fonts/ on the production machine), and
# falls back to Pillow's built-in default font when none is present -- so the
# overlay ALWAYS renders in the sandbox (real branded fonts are a Phase-8
# reconciliation item, DV-236). Filenames are blind-authored open-licence picks.
WEDDING_INVITE_TITLE_FONT: str = os.environ.get(
    "OFFLINE_AI_WEDDING_INVITE_TITLE_FONT", "GreatVibes-Regular.ttf"
)
WEDDING_INVITE_BODY_FONT: str = os.environ.get(
    "OFFLINE_AI_WEDDING_INVITE_BODY_FONT", "EBGaramond-Regular.ttf"
)

# ---- Photo tools (reuse Image Studio recipes with wedding presets) ----------
# §7.2 item 2 "Photo tools -- direct reuse of Image Studio's restore/retouch/
# background recipes, surfaced with wedding presets". Each preset points at an
# Image Studio recipe (the SAME workflow JSON + MODEL_TABLE key Image Studio's
# Edit mode uses) with wedding-friendly defaults -- NO new recipe, NO new loader.
# `recipe` selects the module's dispatch; `base_independent` drives the meter
# claim (restore/upscale/removebg load no Flux base).
WEDDING_PHOTO_PRESETS: dict = {
    "restore": {
        "name": "Restore an old photo",
        "description": "Repair and sharpen a faded or damaged wedding photo (GFPGAN face restore + upscale).",
        "recipe": "restore",
        "base_independent": True,
    },
    "retouch": {
        "name": "Retouch a portrait",
        "description": "Gentle blemish/skin retouch of a portrait (GFPGAN face restore).",
        "recipe": "facerestore",
        "base_independent": True,
    },
    "enhance": {
        "name": "Enhance & upscale",
        "description": "Upscale a photo to a larger, print-ready size (Real-ESRGAN 2x/4x).",
        "recipe": "upscale",
        "base_independent": True,
    },
    "removebg": {
        "name": "Cut out the couple",
        "description": "Remove the background to a transparent PNG (BiRefNet).",
        "recipe": "removebg",
        "base_independent": True,
    },
    "replacebg": {
        "name": "Replace the background",
        "description": "Swap the background for a new scene described in words (BiRefNet + FLUX.1-Fill).",
        "recipe": "replacebg",
        "base_independent": False,
    },
}
WEDDING_DEFAULT_PHOTO_PRESET: str = "restore"
# GFPGAN restore strength for the retouch/restore presets (0..1).
WEDDING_PHOTO_RESTORE_STRENGTH: float = float(
    os.environ.get("OFFLINE_AI_WEDDING_PHOTO_RESTORE_STRENGTH", 0.7)
)

# ---- Music (ACE-Step wedding-tuned presets) ---------------------------------
# §7.2 item 2 "Music -- ACE-Step 'first dance song' / background sets via
# `music.generate()` with wedding-tuned prompt presets". Each preset is a tuned
# prompt (+ default duration / instrumental flag) fed to the SHARED ACE-Step
# `music.generate()` API (Task 5.5) -- Wedding writes no music engine of its own.
WEDDING_MUSIC_PRESETS: dict = {
    "first_dance": {
        "name": "First-dance song",
        "prompt": (
            "a tender romantic first-dance wedding ballad, warm acoustic guitar "
            "and gentle piano, soft strings, heartfelt and intimate, slow tempo"
        ),
        "instrumental": True,
        "duration_s": 60.0,
    },
    "ceremony": {
        "name": "Ceremony processional",
        "prompt": (
            "an elegant wedding ceremony processional, graceful solo piano and "
            "warm strings, hopeful and dignified, gentle build, instrumental"
        ),
        "instrumental": True,
        "duration_s": 45.0,
    },
    "cocktail": {
        "name": "Cocktail-hour set",
        "prompt": (
            "a relaxed cocktail-hour background set for a wedding, light jazzy "
            "acoustic, brushed drums and upright bass, warm and easy, mellow groove"
        ),
        "instrumental": True,
        "duration_s": 60.0,
    },
    "party": {
        "name": "Reception party set",
        "prompt": (
            "an upbeat wedding reception dance set, feel-good pop groove, bright "
            "synths and a driving four-on-the-floor beat, celebratory and joyful"
        ),
        "instrumental": True,
        "duration_s": 60.0,
    },
}
WEDDING_DEFAULT_MUSIC_PRESET: str = "first_dance"
# The manual test is "one 60s song"; the bounds mirror Audio Studio's Make Music.
WEDDING_MUSIC_MIN_DURATION_S: float = AUDIO_STUDIO_MUSIC_MIN_DURATION_S
WEDDING_MUSIC_MAX_DURATION_S: float = AUDIO_STUDIO_MUSIC_MAX_DURATION_S
WEDDING_MUSIC_DEFAULT_DURATION_S: float = float(
    os.environ.get("OFFLINE_AI_WEDDING_MUSIC_DEFAULT_DURATION_S", 60.0)
)

# ---- Honest-limit / capability notes ----------------------------------------
WEDDING_PHOTO_NOTE: str = (
    "Wedding photo tools reuse Image Studio's restore/retouch/background engines "
    "-- the same models, surfaced with wedding-friendly presets."
)
WEDDING_MP3_UNAVAILABLE_NOTE: str = (
    "MP3 export needs ffmpeg. It isn't available here, so songs download as WAV "
    "only -- a full-quality, universally-playable file."
)


# ---------------------------------------------------------------------------
# 15n-2. Atelier -> Brand Designer (owner request, 2026-12-08)
# ---------------------------------------------------------------------------
# A logo and brand kit for a product. The VLM writes the concept (name ideas,
# taglines, a palette, a font pick, logo ideas); Flux fp8 draws TEXT-FREE logo
# marks (Flux cannot spell reliably), and Pillow sets the brand name in a real
# font and builds the kit (lockups, transparent mark, icon, palette, business
# card, brand sheet, optional product mockup, a zip). No new model: VLM + Flux,
# one at a time, under the sub-module's own product scope.
BRAND_MODULE_ID: str = "brand_designer"
BRAND_PRODUCT_ID: str = "atelier_brand_designer"
BRAND_VLM_KEY: str = "vlm"
BRAND_IMAGE_KEY: str = IMAGE_STUDIO_GEN_PRIMARY_KEY   # Flux.1-dev fp8
BRAND_ENGINE_KEYS: tuple = (BRAND_VLM_KEY, BRAND_IMAGE_KEY)

# Logo styles: the Flux prompt for each. `{letter}` is the brand's initial
# (monogram only; Flux draws a single letter far more reliably than a word).
BRAND_LOGO_STYLES: dict = {
    "symbol": {"name": "Abstract symbol",
               "prompt": "a minimal abstract symbol logo mark, simple geometric shapes"},
    "emblem": {"name": "Emblem / badge",
               "prompt": "a simple emblem logo mark inside a badge shape"},
    "mascot": {"name": "Mascot",
               "prompt": "a friendly mascot character logo, simple flat illustration, bold outlines"},
    "line": {"name": "Line art",
             "prompt": "a single continuous line-art logo mark, elegant thin strokes"},
    "monogram": {"name": "Monogram (one letter)",
                 "prompt": "a monogram logo mark built from the single capital letter {letter}"},
}
BRAND_DEFAULT_LOGO_STYLE: str = "symbol"
BRAND_MOODS: tuple = (
    "modern", "playful", "premium", "natural", "bold", "friendly", "calm",
    "technical", "handmade", "vintage",
)
# The mark is drawn on a light grey ground, not white (KI-102, the owner's choice
# 2026-12-10): on a plain white background some briefs come out soft, as if
# upscaled (a pastel "circular leaf loop" scored 8-13 px edges), and their pale
# fills melt into the white so the kit's cut-out turns blotchy (KI-097). The same
# brief and seed on light grey gave ~2.4 px edges and a clean cut-out. The kit
# keys out whatever plain colour the border has, so grey costs nothing there.
BRAND_LOGO_PROMPT_TEMPLATE: str = (
    "{style}, representing {subject}, {moods} feel, using {colours}, flat vector "
    "graphic, centered, solid flat light grey background, high contrast, clean edges, "
    "professional brand identity design{no_text}"
)
BRAND_LOGO_NO_TEXT: str = ", no text, no letters, no words"
BRAND_LOGO_NEGATIVE_PROMPT: str = (
    "text, words, letters, typography, watermark, signature, photo, photorealistic, "
    "3d render, busy background, mockup, shadow, gradient background"
)
BRAND_LOGO_SIZE: int = int(os.environ.get("OFFLINE_AI_BRAND_LOGO_SIZE", 1024))
BRAND_LOGO_STEPS: int = int(os.environ.get("OFFLINE_AI_BRAND_LOGO_STEPS", 24))
BRAND_LOGO_GUIDANCE: float = float(os.environ.get("OFFLINE_AI_BRAND_LOGO_GUIDANCE", 3.5))
BRAND_LOGO_MAX_CANDIDATES: int = 4   # the T2I recipe's batch cap
# The kit's cut-out trims to pixels at least this opaque (+ a small margin), so a
# faint gradient FLUX sometimes paints into a tinted background (up to ~20 levels
# at one edge, 2026-12-10) can't stretch the trim box to the whole frame and
# leave the mark tiny in the kit. The alpha itself is unchanged.
BRAND_MARK_TRIM_ALPHA: float = 0.25
BRAND_MARK_TRIM_MARGIN_PX: int = 2
BRAND_LOGO_DEFAULT_CANDIDATES: int = 4
BRAND_CONCEPT_MAX_RETRIES: int = int(os.environ.get("OFFLINE_AI_BRAND_CONCEPT_MAX_RETRIES", 2))
BRAND_PALETTE_ROLES: tuple = ("primary", "secondary", "accent", "dark", "light")

# Fonts for the wordmark and kit. Each id lists candidate files, searched in
# `brand_designer/fonts/` (drop your own .ttf/.otf there), then the system font
# folders (Windows, Linux, macOS). The first one found wins; with none found,
# Pillow's built-in font is used and the kit says so.
BRAND_FONTS: dict = {
    "clean_sans": {
        "name": "Clean sans",
        "title": ("Inter-Bold.ttf", "segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf",
                  "LiberationSans-Bold.ttf", "NimbusSans-Bold.otf", "Arial Bold.ttf"),
        "body": ("Inter-Regular.ttf", "segoeui.ttf", "arial.ttf", "DejaVuSans.ttf",
                 "LiberationSans-Regular.ttf", "NimbusSans-Regular.otf", "Arial.ttf"),
    },
    "classic_serif": {
        "name": "Classic serif",
        "title": ("PlayfairDisplay-Bold.ttf", "georgiab.ttf", "timesbd.ttf", "DejaVuSerif-Bold.ttf",
                  "LiberationSerif-Bold.ttf", "NimbusRoman-Bold.otf", "Georgia Bold.ttf"),
        "body": ("PlayfairDisplay-Regular.ttf", "georgia.ttf", "times.ttf", "DejaVuSerif.ttf",
                 "LiberationSerif-Regular.ttf", "NimbusRoman-Regular.otf", "Georgia.ttf"),
    },
    "geometric": {
        "name": "Geometric",
        "title": ("Montserrat-Bold.ttf", "GOTHICB.TTF", "URWGothic-Demi.otf", "Futura.ttc",
                  "DejaVuSans-Bold.ttf"),
        "body": ("Montserrat-Regular.ttf", "GOTHIC.TTF", "URWGothic-Book.otf", "Futura.ttc",
                 "DejaVuSans.ttf"),
    },
    "technical": {
        "name": "Technical mono",
        "title": ("JetBrainsMono-Bold.ttf", "consolab.ttf", "courbd.ttf", "DejaVuSansMono-Bold.ttf",
                  "NimbusMonoPS-Bold.otf", "Menlo.ttc"),
        "body": ("JetBrainsMono-Regular.ttf", "consola.ttf", "cour.ttf", "DejaVuSansMono.ttf",
                 "NimbusMonoPS-Regular.otf", "Menlo.ttc"),
    },
}
BRAND_DEFAULT_FONT: str = "clean_sans"
BRAND_HONEST_NOTE: str = (
    "Flux can't spell reliably, so the logo mark is drawn without text and your "
    "brand name is set in a real font. This app can't search trademarks offline: "
    "check that a mark isn't close to an existing one before using it commercially."
)


# ---------------------------------------------------------------------------
# 15n-3. Atelier -> Clothes Designer (owner request, 2026-12-08)
# ---------------------------------------------------------------------------
# Upload a full-body photo, choose options per garment piece (neckline,
# sleeve, ...), the app designs matching clothes, then tries them on the
# person. The VLM reads the photo and suggests options; Flux fp8 draws each
# garment on a plain background (Image Studio's garment convention); CatVTON
# on FLUX.1-Fill (Image Studio's try-on recipe) puts the pieces on one after
# another; Real-ESRGAN optionally doubles the result. One engine at a time.
CLOTHES_MODULE_ID: str = "clothes_designer"
CLOTHES_PRODUCT_ID: str = "atelier_clothes_designer"
CLOTHES_VLM_KEY: str = "vlm"
CLOTHES_DESIGN_KEY: str = IMAGE_STUDIO_GEN_PRIMARY_KEY       # Flux.1-dev fp8
CLOTHES_TRYON_KEY: str = IMAGE_STUDIO_TRYON_KEY              # FLUX.1-Fill fp8 + CatVTON
CLOTHES_OUTLINE_KEY: str = IMAGE_STUDIO_EDIT_REMOVEBG_KEY    # BiRefNet (body outline mask)
CLOTHES_UPSCALE_KEY: str = IMAGE_STUDIO_EDIT_UPSCALE_KEY     # Real-ESRGAN
CLOTHES_ENGINE_KEYS: tuple = (
    CLOTHES_VLM_KEY, CLOTHES_DESIGN_KEY, CLOTHES_TRYON_KEY, CLOTHES_OUTLINE_KEY,
    CLOTHES_UPSCALE_KEY,
)

_CLOTHES_NECKLINES = ("crew neck", "V-neck", "scoop neck", "boat neck", "square neck",
                      "collared", "mandarin collar", "turtleneck", "off-shoulder", "halter")
_CLOTHES_SLEEVES = ("sleeveless", "cap sleeves", "short sleeves", "elbow sleeves",
                    "three-quarter sleeves", "long sleeves", "puff sleeves", "bell sleeves")
_CLOTHES_FITS = ("fitted", "regular", "relaxed", "oversized")
_CLOTHES_FABRICS = ("cotton", "linen", "silk", "satin", "knit", "denim", "chiffon", "wool",
                    "leather", "jersey")
_CLOTHES_PATTERNS = ("solid", "stripes", "floral", "check", "polka dots", "geometric",
                     "abstract print")

# The pieces and their options. `category` is the try-on body region (Image
# Studio's IMAGE_STUDIO_TRYON_CATEGORIES); `order` is the try-on order (lower
# body first, outerwear last). Every piece also takes a free `colour` and
# `details`.
CLOTHES_PIECES: dict = {
    "top": {
        "name": "Top", "category": "upper", "order": 2,
        "options": {
            "type": ("t-shirt", "blouse", "shirt", "polo", "sweater", "hoodie", "tank top",
                     "camisole"),
            "neckline": _CLOTHES_NECKLINES,
            "sleeve": _CLOTHES_SLEEVES,
            "fit": _CLOTHES_FITS,
            "length": ("cropped", "waist length", "hip length", "tunic length"),
            "fabric": _CLOTHES_FABRICS,
            "pattern": _CLOTHES_PATTERNS,
        },
        "defaults": {"type": "blouse", "neckline": "V-neck", "sleeve": "long sleeves",
                     "fit": "regular", "length": "hip length", "fabric": "cotton",
                     "pattern": "solid"},
    },
    "bottom": {
        "name": "Bottom", "category": "lower", "order": 1,
        "options": {
            "type": ("trousers", "jeans", "skirt", "shorts", "culottes"),
            "rise": ("high-rise", "mid-rise", "low-rise"),
            "cut": ("straight", "slim", "skinny", "wide-leg", "flared", "tapered", "A-line",
                    "pencil", "pleated", "wrap"),
            "length": ("mini", "above the knee", "knee length", "midi", "ankle length",
                       "full length"),
            "fabric": _CLOTHES_FABRICS,
            "pattern": _CLOTHES_PATTERNS,
        },
        "defaults": {"type": "trousers", "rise": "high-rise", "cut": "straight",
                     "length": "full length", "fabric": "wool", "pattern": "solid"},
    },
    "dress": {
        "name": "Dress", "category": "overall", "order": 1,
        "options": {
            "neckline": _CLOTHES_NECKLINES,
            "sleeve": _CLOTHES_SLEEVES,
            "silhouette": ("A-line", "sheath", "fit-and-flare", "wrap", "shift", "slip",
                           "empire", "bodycon", "shirt dress"),
            "waist": ("natural waist", "empire waist", "drop waist", "belted"),
            "length": ("mini", "knee length", "midi", "maxi"),
            "fabric": _CLOTHES_FABRICS,
            "pattern": _CLOTHES_PATTERNS,
        },
        "defaults": {"neckline": "V-neck", "sleeve": "short sleeves", "silhouette": "A-line",
                     "waist": "natural waist", "length": "midi", "fabric": "chiffon",
                     "pattern": "solid"},
    },
    "outerwear": {
        "name": "Outerwear", "category": "upper", "order": 3,
        "options": {
            "type": ("blazer", "denim jacket", "leather jacket", "trench coat", "wool coat",
                     "cardigan", "bomber jacket"),
            "length": ("cropped", "hip length", "thigh length", "knee length"),
            "fit": _CLOTHES_FITS,
            "fabric": _CLOTHES_FABRICS,
            "pattern": _CLOTHES_PATTERNS,
        },
        "defaults": {"type": "blazer", "length": "hip length", "fit": "regular",
                     "fabric": "wool", "pattern": "solid"},
    },
}
CLOTHES_CUTS: tuple = ("women's", "men's", "unisex")
CLOTHES_OCCASIONS: tuple = ("everyday", "work", "evening", "wedding guest", "date night",
                            "travel", "sport")
CLOTHES_STYLES: tuple = ("classic", "minimal", "romantic", "streetwear", "boho", "preppy",
                         "edgy", "sporty")
CLOTHES_GARMENT_PROMPT_TEMPLATE: str = (
    "a {cut} {description}, {occasion} wear, {style} style{details}"
)
CLOTHES_GARMENT_NEGATIVE_PROMPT: str = (
    "person, model, mannequin, body, face, hands, text, logo, watermark, cluttered "
    "background, multiple garments"
)
CLOTHES_GARMENT_WIDTH: int = 768
CLOTHES_GARMENT_HEIGHT: int = 1024
CLOTHES_GARMENT_STEPS: int = int(os.environ.get("OFFLINE_AI_CLOTHES_GARMENT_STEPS", 24))
CLOTHES_GARMENT_GUIDANCE: float = float(os.environ.get("OFFLINE_AI_CLOTHES_GARMENT_GUIDANCE", 3.5))
CLOTHES_MAX_VARIANTS: int = 3
CLOTHES_DEFAULT_VARIANTS: int = 2
CLOTHES_ANALYSIS_MAX_RETRIES: int = int(os.environ.get("OFFLINE_AI_CLOTHES_ANALYSIS_MAX_RETRIES", 2))

# Try-on masks. "outline" (default): BiRefNet's person cut-out intersected with
# the piece's body band (fractions of the PERSON's height, top of head = 0),
# widened by `grow` x person height so a looser garment has room. Works today.
# "auto": Image Studio's clothing parser (tryon_prep), which needs the CatVTON
# mask pack (KI-049); if it fails, the outline mask is used instead.
CLOTHES_MASK_MODES: tuple = ("outline", "auto")
CLOTHES_DEFAULT_MASK_MODE: str = "outline"
CLOTHES_OUTLINE_BANDS: dict = {
    "upper": {"band": (0.15, 0.58), "grow": 0.03},
    "lower": {"band": (0.45, 1.00), "grow": 0.04},
    "overall": {"band": (0.15, 1.00), "grow": 0.06},
}
CLOTHES_UPSCALE_SCALE: int = 2
CLOTHES_HONEST_NOTE: str = (
    "Each piece is a separate try-on pass, so layers are approximate: outerwear is "
    "painted over the top, and hands or hair inside the garment area may be "
    "repainted. The photo is read only for styling (colours, proportions, the "
    "current outfit); nothing is judged."
)

# ---------------------------------------------------------------------------
# 17. Video Studio -- Wan2.2 TI2V-5B generation (T2V / I2V / V2V) (Task 7.1)
# ---------------------------------------------------------------------------
# `01_PROJECT_DESIGN.md` §6 (Video Studio -- "heaviest workload, most
# constrained on 16GB") + `02_DEVELOPMENT_PLAN.md` Phase 7. The core generation
# recipes on Wan2.2 TI2V-5B GGUF Q8 through the shared Phase-2 ComfyUI driver:
# text-to-video, image-to-video, and short video-to-video, with HARD caps on
# duration/resolution and honest expectation copy.
#
# The VRAM story (why this product runs ALONE): Wan2.2 TI2V-5B Q8 (~13GB, the
# MODEL_TABLE["video"] row) plus its umt5-xxl text encoder and Wan VAE do not
# leave room for anything else on a 16GB card, so Video Studio acquires the
# `video` model EXCLUSIVELY -- the Model Manager unloads EVERYTHING else first
# and refuses every other product's load while Wan is resident (§6.1, the
# "Wan runs alone" budget line in PHASE_7_VIDEO_STUDIO.md). The offload story
# lives in the recipes: the umt5 encoder is a GGUF loaded via CLIPLoaderGGUF and
# kept in system RAM (the same "T5 always offloaded" trick Flux uses), and the
# Wan VAE is small -- so only the ~13GB diffusion transformer sits in VRAM.
VIDEO_STUDIO_PRODUCT_ID: str = "video_studio"
# The MODEL_TABLE row Wan2.2 TI2V-5B is served under (shared with the Phase-3
# staging sweep + the Storyforge clip button -- all three animate through the
# SAME `video` row / weights file, one Wan at a time).
VIDEO_STUDIO_MODEL_KEY: str = "video"
VIDEO_STUDIO_ENABLED: bool = _env_flag("OFFLINE_AI_VIDEO_STUDIO_ENABLED", True)

# Wan acquires the GPU EXCLUSIVELY (Model Manager `acquire(..., exclusive=True)`):
# acquiring it unloads everything else first AND blocks any other product from
# loading until Video Studio releases (leaving the page / idle unload / Release
# VRAM). This is the one product where the exclusive lock is the whole point.
VIDEO_STUDIO_EXCLUSIVE: bool = _env_flag("OFFLINE_AI_VIDEO_STUDIO_EXCLUSIVE", True)

# The Wan diffusion GGUF filename the real-mode capability check probes for under
# WAN22_VIDEO_GGUF_DIR (shared with the staging sweep + Storyforge clip so all
# three gate on the same installed file). Matches MODEL_TABLE["video"].files[0].
VIDEO_STUDIO_WAN_UNET: str = os.environ.get(
    "OFFLINE_AI_VIDEO_STUDIO_WAN_UNET", "wan2.2-ti2v-5b-Q8_0.gguf"
)

# ---- HARD caps (the honest short-clip promise, enforced server-side) --------
# A render takes SEVERAL MINUTES on 16GB, so the caps are deliberately tight and
# clamped on every request -- a client cannot ask Wan for a long 1080p clip.
#   * duration -- ~5s max (the "short clips" line in §6). Default a touch under.
#   * resolution -- <=720p long edge is what Q8 sustains inside the 16GB budget
#     (Wan TI2V-5B is happiest ~704px; 720 is the hard ceiling). Both are
#     multiples of 16 (Wan's spatial requirement). The working edge is snapped
#     DOWN to a multiple of 16.
#   * frame rate -- 24fps (Wan2.2 TI2V-5B is a 24fps model).
VIDEO_STUDIO_MAX_SECONDS: float = float(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_MAX_SECONDS", 5.0)
)
VIDEO_STUDIO_DEFAULT_SECONDS: float = float(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_DEFAULT_SECONDS", 4.0)
)
VIDEO_STUDIO_FPS: int = int(os.environ.get("OFFLINE_AI_VIDEO_STUDIO_FPS", 24))
VIDEO_STUDIO_MAX_EDGE: int = int(os.environ.get("OFFLINE_AI_VIDEO_STUDIO_MAX_EDGE", 720))
VIDEO_STUDIO_DEFAULT_EDGE: int = int(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_DEFAULT_EDGE", 704)
)
VIDEO_STUDIO_MIN_EDGE: int = int(os.environ.get("OFFLINE_AI_VIDEO_STUDIO_MIN_EDGE", 256))

# The verbatim expectation line the UI shows in EVERY mode, under the caps
# (§6.4 "Expectations set up front: short, lower-resolution clips, several
# minutes to render on 16GB"). ONE server-side source of truth, surfaced via
# GET /api/video_studio/caps.
VIDEO_STUDIO_EXPECTATION: str = os.environ.get(
    "OFFLINE_AI_VIDEO_STUDIO_EXPECTATION",
    "Short, lower-resolution clips — a render takes several minutes on this "
    "hardware.",
)

# The base64 upload cap for a V2V input clip (keep V2V inputs short -- the whole
# product is about short clips, and a big upload would exhaust memory on decode).
VIDEO_STUDIO_MAX_UPLOAD_MB: int = int(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_MAX_UPLOAD_MB", 64)
)

# ---- Sampler shape (Wan2.2 TI2V-5B norms; blind-authored, reconciled Phase 8) ---
VIDEO_STUDIO_STEPS: int = int(os.environ.get("OFFLINE_AI_VIDEO_STUDIO_STEPS", 30))
# The hard ceiling on requested sampler steps (each step is slow on 16GB).
VIDEO_STUDIO_MAX_STEPS: int = int(os.environ.get("OFFLINE_AI_VIDEO_STUDIO_MAX_STEPS", 40))
VIDEO_STUDIO_CFG: float = float(os.environ.get("OFFLINE_AI_VIDEO_STUDIO_CFG", 5.0))
VIDEO_STUDIO_SAMPLER: str = os.environ.get("OFFLINE_AI_VIDEO_STUDIO_SAMPLER", "uni_pc")
VIDEO_STUDIO_SCHEDULER: str = os.environ.get("OFFLINE_AI_VIDEO_STUDIO_SCHEDULER", "simple")

# ---- V2V bounded denoise (restyle/nudge motion WITHOUT losing the input) -----
# Video-to-video runs a BOUNDED denoise so the input clip's motion + composition
# survive -- too high and Wan invents a new clip; too low and nothing changes.
VIDEO_STUDIO_V2V_DENOISE_DEFAULT: float = float(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_V2V_DENOISE_DEFAULT", 0.5)
)
VIDEO_STUDIO_V2V_DENOISE_MIN: float = float(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_V2V_DENOISE_MIN", 0.2)
)
VIDEO_STUDIO_V2V_DENOISE_MAX: float = float(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_V2V_DENOISE_MAX", 0.7)
)

# ---- Default prompts (per sub-mode) ----------------------------------------
VIDEO_STUDIO_T2V_PROMPT: str = os.environ.get(
    "OFFLINE_AI_VIDEO_STUDIO_T2V_PROMPT",
    "a short cinematic clip, smooth natural motion, realistic lighting, "
    "high detail",
)
VIDEO_STUDIO_I2V_PROMPT: str = os.environ.get(
    "OFFLINE_AI_VIDEO_STUDIO_I2V_PROMPT",
    "gently bring this image to life, subtle natural motion, the subject "
    "holding steady, smooth cinematic movement",
)
VIDEO_STUDIO_V2V_PROMPT: str = os.environ.get(
    "OFFLINE_AI_VIDEO_STUDIO_V2V_PROMPT",
    "restyle this clip while preserving its motion and composition, smooth "
    "consistent frames",
)
VIDEO_STUDIO_NEGATIVE_PROMPT: str = os.environ.get(
    "OFFLINE_AI_VIDEO_STUDIO_NEGATIVE_PROMPT",
    "fast motion, shaky camera, morphing, warping, flicker, distortion, "
    "blurry, low quality, watermark, text",
)

# sub_mode -> recipe basename (the API-format ComfyUI workflow JSON in
# backend/products/video_studio/workflows/). wan_i2v is also imported by the
# Phase-3 staging sweep + the Storyforge clip button (see workflows/README.md).
VIDEO_STUDIO_WORKFLOWS: dict = {
    "t2v": "wan_t2v",
    "i2v": "wan_i2v",
    "v2v": "wan_v2v",
}

# --- Mock (sandbox) representative-clip tuning ------------------------------
# The MOCK render (component_mode('comfy') == 'mock') produces a genuinely-
# viewable short clip with pure Pillow -- NOT a labelled placeholder -- so the
# whole flow (caps, exclusivity, the job/ETA pipeline, the clip player + mp4
# download) is demonstrable in the sandbox. Real Wan2.2 render is Phase 7/8:
#   * i2v -> a gentle "Ken Burns" pan/zoom of the ACTUAL uploaded image;
#   * t2v -> a moving prompt-derived gradient card (no input image to animate);
#   * v2v -> the uploaded clip's frames re-timed with a denoise-scaled restyle
#     tint (preserving motion), or a Ken-Burns of its first frame as a fallback.
# Written as an animated WebP (GIF fallback) so it plays inline everywhere.
VIDEO_STUDIO_MOCK_FRAMES: int = int(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_MOCK_FRAMES", 16)
)
VIDEO_STUDIO_MOCK_EDGE: int = int(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_MOCK_EDGE", 384)
)
VIDEO_STUDIO_MOCK_PAN: float = float(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_MOCK_PAN", 0.12)
)
# The mock render emits SYNTHETIC per-step progress events (so the step-progress
# + ETA pipeline is exercised for real in the sandbox). This delay per synthetic
# step lets the demo's progress bar + ETA visibly move; default 0.0 keeps the
# pytest suite fast.
VIDEO_STUDIO_MOCK_STEP_DELAY_S: float = float(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_MOCK_STEP_DELAY_S", 0.0)
)

# ---- Style transfer presets (Task 7.4: a thin layer over the V2V recipe) -----
# `01_PROJECT_DESIGN.md` §6.2 ("video style transfer"). Style mode is NOT a new
# pipeline -- it is the Task-7.1 Wan V2V recipe (`wan_v2v.json`) driven with a
# STYLE PROMPT FRAGMENT + a TUNED bounded denoise, so the input clip is restyled
# while its motion + composition survive. Each preset maps to:
#   * `prompt`     -- the positive style direction appended to the restyle intent.
#   * `negative`   -- extra negatives that push away from the wrong look (added to
#                     the base V2V negative).
#   * `denoise_lo`/`denoise_hi` -- the preset's TUNED denoise window (subtle ->
#                     strong). Both are clamped to the GLOBAL bounded V2V window
#                     [VIDEO_STUDIO_V2V_DENOISE_MIN, _MAX] so motion is ALWAYS
#                     preserved; a subtle look (film-look) uses a low window, a
#                     heavy transform (claymation/anime) a higher one.
# The strength slider is a normalized 0..1 value (subtle <-> strong) that
# interpolates within the chosen preset's window -- see `video_studio_style_denoise`.
# Insertion order is preserved (Python 3.7+ dict) so the picker lists them in a
# sensible order (subtle first). The looks themselves are DEFERRED quality checks
# (real Wan V2V restyle; docs/DEFERRED_VERIFICATION.md DV-270..).
VIDEO_STUDIO_STYLE_PRESETS: dict = {
    "cinematic": {
        "label": "Cinematic film-look",
        "description": "Teal-and-orange color grade, filmic contrast, subtle grain "
                       "— keeps the footage, shifts the mood.",
        "prompt": "cinematic film-look, professional color grading, teal and orange "
                  "palette, filmic contrast, soft cinematic lighting, subtle film grain, "
                  "anamorphic",
        "negative": "flat lighting, oversaturated, cartoon, illustration",
        "denoise_lo": 0.25,
        "denoise_hi": 0.45,
    },
    "watercolor": {
        "label": "Watercolor",
        "description": "Soft hand-painted watercolor washes with visible paper texture.",
        "prompt": "in the style of a soft watercolor painting, translucent washes of "
                  "color, wet-on-wet bleeding edges, visible paper texture, hand-painted",
        "negative": "photorealistic, 3d render, hard edges, sharp digital lines",
        "denoise_lo": 0.35,
        "denoise_hi": 0.60,
    },
    "oil_painting": {
        "label": "Oil painting",
        "description": "Thick impasto brushstrokes, rich painterly texture.",
        "prompt": "in the style of a classical oil painting, thick impasto brushstrokes, "
                  "rich painterly texture, canvas grain, dramatic chiaroscuro lighting",
        "negative": "photorealistic, flat colors, digital, smooth plastic",
        "denoise_lo": 0.35,
        "denoise_hi": 0.60,
    },
    "anime": {
        "label": "Anime",
        "description": "Hand-drawn cel-shaded anime — bold linework, flat vibrant color.",
        "prompt": "in the style of hand-drawn Japanese anime, cel shading, bold clean "
                  "linework, flat vibrant colors, expressive, 2d animation",
        "negative": "photorealistic, 3d render, realistic skin texture, live action",
        "denoise_lo": 0.40,
        "denoise_hi": 0.65,
    },
    "comic_ink": {
        "label": "Ink comic",
        "description": "Graphic-novel ink: heavy black lines, halftone shading.",
        "prompt": "in the style of an inked comic book, heavy black outlines, bold ink "
                  "linework, halftone dot shading, high-contrast graphic-novel look",
        "negative": "photorealistic, soft gradients, 3d render, blurry",
        "denoise_lo": 0.40,
        "denoise_hi": 0.65,
    },
    "vector": {
        "label": "Flat vector",
        "description": "Clean flat vector art — simple shapes, solid fills.",
        "prompt": "in the style of flat vector illustration, clean simple geometric "
                  "shapes, solid flat color fills, minimal shading, crisp edges",
        "negative": "photorealistic, film grain, painterly texture, noisy",
        "denoise_lo": 0.40,
        "denoise_hi": 0.65,
    },
    "pixar_3d": {
        "label": "3D animation",
        "description": "Glossy Pixar/Disney-style 3D render with soft studio light.",
        "prompt": "in the style of a Pixar Disney 3d animated movie, glossy stylized "
                  "3d render, soft studio lighting, subsurface scattering, expressive "
                  "characters, cinematic depth of field",
        "negative": "flat 2d, hand-drawn, photorealistic live action, harsh shadows",
        "denoise_lo": 0.45,
        "denoise_hi": 0.70,
    },
    "claymation": {
        "label": "Claymation",
        "description": "Stop-motion clay look — fingerprinted matte surfaces.",
        "prompt": "in the style of stop-motion claymation, handmade modelling clay "
                  "characters, matte fingerprinted clay surfaces, miniature set, "
                  "soft practical lighting",
        "negative": "photorealistic, smooth digital, glossy plastic, 2d flat",
        "denoise_lo": 0.45,
        "denoise_hi": 0.70,
    },
    "pixel_art": {
        "label": "Pixel art",
        "description": "Retro 16-bit pixel art with a limited palette.",
        "prompt": "in the style of retro 16-bit pixel art, blocky pixels, limited color "
                  "palette, dithering, crisp aliased edges, video-game sprite look",
        "negative": "photorealistic, smooth gradients, anti-aliased, high detail",
        "denoise_lo": 0.45,
        "denoise_hi": 0.70,
    },
    "noir": {
        "label": "Film noir (B&W)",
        "description": "High-contrast black-and-white with hard shadows.",
        "prompt": "in the style of a black and white film noir, high-contrast monochrome, "
                  "deep hard shadows, dramatic low-key lighting, moody, grainy 1940s film",
        "negative": "color, bright, flat lighting, cartoon, low contrast",
        "denoise_lo": 0.30,
        "denoise_hi": 0.55,
    },
}

# The default position of the subtle <-> strong strength slider (normalized 0..1);
# 0.5 lands in the middle of each preset's tuned denoise window.
VIDEO_STUDIO_STYLE_STRENGTH_DEFAULT: float = float(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_STYLE_STRENGTH_DEFAULT", 0.5)
)
# The default preset the Style pane selects on open.
VIDEO_STUDIO_STYLE_DEFAULT_PRESET: str = os.environ.get(
    "OFFLINE_AI_VIDEO_STUDIO_STYLE_DEFAULT_PRESET", "cinematic"
)
# The verbatim expectation line the Style pane shows (same honest short-clip
# promise as every Video Studio mode -- Style runs the SAME exclusive Wan base).
VIDEO_STUDIO_STYLE_EXPECTATION: str = os.environ.get(
    "OFFLINE_AI_VIDEO_STUDIO_STYLE_EXPECTATION", VIDEO_STUDIO_EXPECTATION,
)


def video_studio_working_edge(requested: Optional[int] = None) -> int:
    """Clamp a requested long-edge to the Video Studio hard caps and snap DOWN
    to a multiple of 16 (Wan's spatial requirement). None -> the default edge."""
    edge = VIDEO_STUDIO_DEFAULT_EDGE if requested is None else int(requested)
    edge = max(VIDEO_STUDIO_MIN_EDGE, min(VIDEO_STUDIO_MAX_EDGE, edge))
    return max(16, (edge // 16) * 16)


def video_studio_seconds(requested: Optional[float] = None) -> float:
    """Clamp a requested duration to (0, VIDEO_STUDIO_MAX_SECONDS]. None -> the
    default duration."""
    seconds = VIDEO_STUDIO_DEFAULT_SECONDS if requested is None else float(requested)
    if seconds <= 0:
        seconds = VIDEO_STUDIO_DEFAULT_SECONDS
    return min(VIDEO_STUDIO_MAX_SECONDS, seconds)


def video_studio_frame_count(seconds: float, fps: Optional[int] = None) -> int:
    """The Wan latent LENGTH for a clip of `seconds` at `fps`. Wan's temporal
    VAE wants length = 4n+1, so the raw frame count is snapped DOWN to the
    nearest valid length (>= 5). Duration is clamped to the cap first."""
    fps = VIDEO_STUDIO_FPS if fps is None else int(fps)
    raw = max(1, int(round(video_studio_seconds(seconds) * fps)))
    length = ((raw - 1) // 4) * 4 + 1
    return max(5, length)


def video_studio_default_seed() -> int:
    """A per-render default seed when the request omits one -- time-derived so
    repeated submits vary, mirroring the image-generate default-seed policy."""
    return int(time.time() * 1000) & 0x7FFFFFFF


def video_studio_v2v_denoise(requested: Optional[float] = None) -> float:
    """Clamp a V2V denoise strength to the bounded [min, max] window (so the
    input clip's motion + composition survive). None -> the default."""
    value = VIDEO_STUDIO_V2V_DENOISE_DEFAULT if requested is None else float(requested)
    return max(VIDEO_STUDIO_V2V_DENOISE_MIN, min(VIDEO_STUDIO_V2V_DENOISE_MAX, value))


def video_studio_est_peak_vram_gb() -> float:
    """The estimated peak VRAM while a Wan clip renders -- the MODEL_TABLE
    ['video'] row (~13GB). ONE source of truth for the meter + job meta; Phase 8
    reconciles the measured peak by editing that row (margin = 16 - this)."""
    spec = MODEL_TABLE.get(VIDEO_STUDIO_MODEL_KEY)
    return float(getattr(spec, "vram_gb", 13.0)) if spec else 13.0


# ---- Style transfer helpers (Task 7.4) -------------------------------------


def video_studio_style_preset(preset_id: Optional[str]) -> Optional[dict]:
    """The style preset dict for `preset_id`, or None if unknown (the service
    validates the id and 422s on an unknown preset)."""
    if not preset_id:
        return None
    return VIDEO_STUDIO_STYLE_PRESETS.get(preset_id)


def video_studio_style_strength(requested: Optional[float] = None) -> float:
    """Clamp a normalized subtle<->strong strength to [0, 1]. None -> the default
    slider position (`VIDEO_STUDIO_STYLE_STRENGTH_DEFAULT`)."""
    value = VIDEO_STUDIO_STYLE_STRENGTH_DEFAULT if requested is None else float(requested)
    if value != value:  # NaN guard
        value = VIDEO_STUDIO_STYLE_STRENGTH_DEFAULT
    return max(0.0, min(1.0, value))


def video_studio_style_denoise(
    preset_id: str, strength: Optional[float] = None
) -> float:
    """Map a normalized subtle<->strong `strength` (0..1) onto the preset's TUNED
    denoise window, itself clamped to the GLOBAL bounded V2V window so the input
    clip's motion + composition ALWAYS survive (Task 7.4: "restyle while
    preserving motion/content"). An unknown preset falls back to the global
    bounded window. `strength=0` -> the window's subtle end, `1` -> its strong
    end."""
    preset = VIDEO_STUDIO_STYLE_PRESETS.get(preset_id) or {}
    lo = video_studio_v2v_denoise(preset.get("denoise_lo", VIDEO_STUDIO_V2V_DENOISE_MIN))
    hi = video_studio_v2v_denoise(preset.get("denoise_hi", VIDEO_STUDIO_V2V_DENOISE_MAX))
    if hi < lo:
        lo, hi = hi, lo
    s = video_studio_style_strength(strength)
    return round(lo + (hi - lo) * s, 4)


def video_studio_style_presets_public() -> list:
    """The presets as an ordered list of UI-facing dicts (id + label +
    description + the tuned denoise window, clamped to the bounded V2V window so
    the pane can show the true subtle<->strong range). ONE server-side source of
    truth for the picker."""
    out = []
    for pid, preset in VIDEO_STUDIO_STYLE_PRESETS.items():
        lo = video_studio_v2v_denoise(preset.get("denoise_lo", VIDEO_STUDIO_V2V_DENOISE_MIN))
        hi = video_studio_v2v_denoise(preset.get("denoise_hi", VIDEO_STUDIO_V2V_DENOISE_MAX))
        if hi < lo:
            lo, hi = hi, lo
        out.append({
            "id": pid,
            "label": preset["label"],
            "description": preset.get("description", ""),
            "prompt": preset.get("prompt", ""),
            "denoise_lo": lo,
            "denoise_hi": hi,
        })
    return out


# ===========================================================================
# Video Studio -- Face Swap (Task 7.2: per-frame ReActor, base-independent)
# ===========================================================================
# `01_PROJECT_DESIGN.md` §6.2/§6.3 "video face swap (ReActor)". A source face
# image + a short target clip -> the source face swapped onto the subject on
# EVERY frame (InsightFace re-detects the face per frame, so the swap tracks the
# subject), with an OPTIONAL GFPGAN restore pass per frame, the original AUDIO
# track preserved, and per-frame progress. **Base-independent**: its own small
# `video_faceswap` MODEL_TABLE row loads NEITHER the Wan base NOR any Flux base
# (Task-7.2 "Done when": "runs without any diffusion base loaded"). Reuses the
# Phase-2 ReActor install (InSwapper ONNX + retinaface + the shared GFPGAN).

VIDEO_STUDIO_FACESWAP_KEY: str = "video_faceswap"  # ReActor + InsightFace (+ GFPGAN); no Wan/Flux base

# HARD caps (the honest short-clip promise, enforced server-side, mirroring the
# generation caps). Per-frame ReActor is slow, so even a short clip takes a few
# minutes -- the caps are tight and the expectation copy says so. A longer /
# higher-res upload is CAPPED not rejected: the clip is processed up to
# VIDEO_STUDIO_FACESWAP_MAX_SECONDS / _MAX_FRAMES (the remainder is dropped with
# an honest "only the first Ns were swapped" note on the result), and frames
# whose long edge exceeds the cap are downscaled (aspect preserved).
VIDEO_STUDIO_FACESWAP_MAX_SECONDS: float = float(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_FACESWAP_MAX_SECONDS", 6.0)
)
VIDEO_STUDIO_FACESWAP_MAX_EDGE: int = int(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_FACESWAP_MAX_EDGE", 1280)
)
# An absolute frame ceiling (belt-and-braces: MAX_SECONDS alone isn't enough if
# the source is 60fps). Per-frame swap time scales directly with this.
VIDEO_STUDIO_FACESWAP_MAX_FRAMES: int = int(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_FACESWAP_MAX_FRAMES", 180)
)
VIDEO_STUDIO_FACESWAP_MAX_UPLOAD_MB: int = int(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_FACESWAP_MAX_UPLOAD_MB", 128)
)
# The verbatim expectation line the Face Swap pane shows UP FRONT (the same
# honest-expectation pattern as generation). ONE server-side source of truth.
VIDEO_STUDIO_FACESWAP_EXPECTATION: str = os.environ.get(
    "OFFLINE_AI_VIDEO_STUDIO_FACESWAP_EXPECTATION",
    "Face swap runs on every frame — a short clip takes a few minutes, and the "
    "original audio is kept. Keep clips short.",
)

# The optional GFPGAN restore pass (run per frame) -- defaults ON (a swapped
# face usually benefits). Reuses the SAME GFPGANv1.4.pth + retinaface detector +
# InSwapper ONNX the Image Studio face swap uses (blind-authored per §6.3,
# reconciled on the real ComfyUI-ReActor build in Phase 8).
VIDEO_STUDIO_FACESWAP_RESTORE_DEFAULT: bool = _env_flag(
    "OFFLINE_AI_VIDEO_STUDIO_FACESWAP_RESTORE_DEFAULT", True
)
VIDEO_STUDIO_FACESWAP_SWAP_MODEL: str = os.environ.get(
    "OFFLINE_AI_VIDEO_STUDIO_FACESWAP_SWAP_MODEL", "inswapper_128.onnx"
)
VIDEO_STUDIO_FACESWAP_FACE_DETECTION: str = os.environ.get(
    "OFFLINE_AI_VIDEO_STUDIO_FACESWAP_FACE_DETECTION", "retinaface_resnet50"
)
VIDEO_STUDIO_FACESWAP_RESTORE_MODEL: str = os.environ.get(
    "OFFLINE_AI_VIDEO_STUDIO_FACESWAP_RESTORE_MODEL", "GFPGANv1.4.pth"
)
VIDEO_STUDIO_FACESWAP_RESTORE_VISIBILITY: float = float(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_FACESWAP_RESTORE_VISIBILITY", 1.0)
)
VIDEO_STUDIO_FACESWAP_CODEFORMER_WEIGHT: float = float(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_FACESWAP_CODEFORMER_WEIGHT", 0.5)
)

# --- Mock (sandbox) per-frame swap tuning ----------------------------------
# The MOCK swap (component_mode('comfy') == 'mock') produces a genuinely-viewable
# representative clip with pure Pillow -- NOT a labelled placeholder -- so the
# whole flow (caps, base-independence, per-frame job/ETA, audio-preservation
# plumbing, the clip player + download) is demonstrable in the sandbox. It
# composites a circular crop of the SOURCE face onto a CONSISTENT tracked region
# of every frame (so the swap "holds" across frames WITHOUT flicker -- the
# Task-7.2 headline), and, when restore is on, mildly sharpens the swapped region
# (a visible GFPGAN-restore analogue). Real per-frame ReActor is Phase 7/8.
VIDEO_STUDIO_FACESWAP_MOCK_EDGE: int = int(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_FACESWAP_MOCK_EDGE", 384)
)
# The swapped-face inset diameter as a fraction of the frame's short edge, and
# its centre as (x, y) fractions of the frame -- fixed across frames so the swap
# is temporally stable (no flicker).
VIDEO_STUDIO_FACESWAP_MOCK_FACE_FRAC: float = float(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_FACESWAP_MOCK_FACE_FRAC", 0.42)
)
VIDEO_STUDIO_FACESWAP_MOCK_FACE_CX: float = float(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_FACESWAP_MOCK_FACE_CX", 0.5)
)
VIDEO_STUDIO_FACESWAP_MOCK_FACE_CY: float = float(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_FACESWAP_MOCK_FACE_CY", 0.4)
)
# Per synthetic frame delay so the demo's per-frame progress bar + ETA visibly
# move; default 0.0 keeps the pytest suite fast.
VIDEO_STUDIO_FACESWAP_MOCK_STEP_DELAY_S: float = float(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_FACESWAP_MOCK_STEP_DELAY_S", 0.0)
)


def video_studio_faceswap_est_peak_vram_gb() -> float:
    """Estimated peak VRAM while a per-frame face swap runs -- the small
    `video_faceswap` row (~2GB). Base-independent: NO Wan/Flux base. ONE source
    of truth for the meter + job meta (Phase 8 reconciles the measured peak)."""
    spec = MODEL_TABLE.get(VIDEO_STUDIO_FACESWAP_KEY)
    return float(getattr(spec, "vram_gb", 2.0)) if spec else 2.0


def video_studio_faceswap_frame_cap(fps: float) -> int:
    """The max frames to process for a clip at `fps`: min(MAX_SECONDS*fps,
    MAX_FRAMES). Belt-and-braces so a high-fps source cannot blow past the time
    cap. Always >= 1."""
    by_seconds = int(round(VIDEO_STUDIO_FACESWAP_MAX_SECONDS * max(1.0, float(fps))))
    return max(1, min(VIDEO_STUDIO_FACESWAP_MAX_FRAMES, by_seconds))


def video_studio_faceswap_working_edge(edge: int) -> int:
    """Clamp a source long-edge to the face-swap resolution cap (a frame above it
    is downscaled, aspect preserved). No multiple-of-16 snap -- ReActor has no
    such spatial requirement (unlike Wan)."""
    return max(16, min(VIDEO_STUDIO_FACESWAP_MAX_EDGE, int(edge)))


# ===========================================================================
# Video Studio -- Upscale (Task 7.3: ffmpeg frame extraction + per-frame
# Real-ESRGAN 2x + ffmpeg reassembly, base-independent)
# ===========================================================================
# `01_PROJECT_DESIGN.md` §6.3 "Real-ESRGAN per-frame upscale". A short clip in
# -> ffmpeg extracts every frame -> each frame runs through the SAME Real-ESRGAN
# recipe Task 2.4 built for Image Studio (`image_studio/workflows/upscale.json`,
# the `image_upscale` MODEL_TABLE row) -- literally REUSED, not re-authored --
# -> ffmpeg reassembles the upscaled frames into an mp4 at the SOURCE fps with
# the ORIGINAL audio muxed back in. **Base-independent**: acquiring
# `image_upscale` for Video Studio loads NEITHER the Wan base NOR any Flux base
# (~0.3-0.5GB only) -- the Task-7.3 "Done when": "VRAM small (ESRGAN only)".
# Per-frame upscaling is SLOW (one ComfyUI submission per frame), so the caps
# are tight and the expectation copy says so up front.

VIDEO_STUDIO_UPSCALE_KEY: str = IMAGE_STUDIO_EDIT_UPSCALE_KEY  # reuse Task 2.4's Real-ESRGAN tool row verbatim

# Real-ESRGAN scale factor: the design doc's "2x" is the default; 4x is also
# offered (the same two models Image Studio's upscale already ships).
VIDEO_STUDIO_UPSCALE_SCALE_DEFAULT: int = int(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_UPSCALE_SCALE_DEFAULT", 2)
)

# HARD caps (the honest short-clip promise, enforced server-side, mirroring the
# face-swap caps). Per-frame Real-ESRGAN is slow -- one ComfyUI submission per
# frame -- so even a short clip takes real time, and the caps + expectation
# copy say so. A longer / higher-res upload is CAPPED not rejected: it is
# upscaled up to VIDEO_STUDIO_UPSCALE_MAX_SECONDS / _MAX_FRAMES (an honest
# "only the first Ns were upscaled" note), and a source above the resolution
# cap is downscaled first (aspect preserved) before the scale factor applies.
VIDEO_STUDIO_UPSCALE_MAX_SECONDS: float = float(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_UPSCALE_MAX_SECONDS", 4.0)
)
# The SOURCE long edge cap (before the scale factor is applied).
VIDEO_STUDIO_UPSCALE_MAX_EDGE: int = int(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_UPSCALE_MAX_EDGE", 960)
)
# An absolute frame ceiling (belt-and-braces: MAX_SECONDS alone isn't enough if
# the source is 60fps). Per-frame upscale time scales directly with this.
VIDEO_STUDIO_UPSCALE_MAX_FRAMES: int = int(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_UPSCALE_MAX_FRAMES", 96)
)
VIDEO_STUDIO_UPSCALE_MAX_UPLOAD_MB: int = int(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_UPSCALE_MAX_UPLOAD_MB", 96)
)
# Clamp the SCALED long edge so a big source at 4x can't ask ComfyUI for an
# absurd per-frame canvas (mirrors IMAGE_STUDIO_EDIT_UPSCALE_MAX_EDGE).
VIDEO_STUDIO_UPSCALE_MAX_OUTPUT_EDGE: int = int(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_UPSCALE_MAX_OUTPUT_EDGE", 2560)
)

# The verbatim expectation line the Upscale pane shows UP FRONT -- per-frame
# upscaling is slow, so say so (the Task-7.3 "say so in the UI"). ONE
# server-side source of truth.
VIDEO_STUDIO_UPSCALE_EXPECTATION: str = os.environ.get(
    "OFFLINE_AI_VIDEO_STUDIO_UPSCALE_EXPECTATION",
    "Per-frame upscaling is slow — every frame is processed one at a time, so "
    "even a short clip can take several minutes. Keep clips short.",
)

# Frames per progress/idle-touch chunk on the real ffmpeg-extract -> per-frame
# ComfyUI -> ffmpeg-reassemble path (Task-7.3 "batched"): the job phase text +
# the idle window are refreshed every this-many completed frames, and it is
# where a real build would parallelize/pipeline frame submissions in Phase 8.
VIDEO_STUDIO_UPSCALE_BATCH_SIZE: int = int(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_UPSCALE_BATCH_SIZE", 4)
)

# --- Mock (sandbox) per-frame upscale tuning --------------------------------
# The MOCK upscale (component_mode('comfy') == 'mock') produces a genuinely-
# viewable representative clip with pure Pillow -- NOT a labelled placeholder:
# every frame is REALLY resized to scale*(width, height) with LANCZOS, then
# mildly sharpened (an UnsharpMask visual stand-in for Real-ESRGAN's
# detail-recovery), so the before/after preview genuinely looks larger +
# crisper. Real per-frame Real-ESRGAN is Phase 7/8.
VIDEO_STUDIO_UPSCALE_MOCK_SHARPEN: bool = _env_flag(
    "OFFLINE_AI_VIDEO_STUDIO_UPSCALE_MOCK_SHARPEN", True
)
# Per synthetic frame delay so the demo's per-frame progress bar + ETA visibly
# move; default 0.0 keeps the pytest suite fast.
VIDEO_STUDIO_UPSCALE_MOCK_STEP_DELAY_S: float = float(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_UPSCALE_MOCK_STEP_DELAY_S", 0.0)
)

# --- The Upscale pane's "Enhance" option (owner request, 2026-12-08) ---------
# Before the per-frame Real-ESRGAN pass: Image Studio Enhance's CPU steps on
# every frame (`image_studio/enhance.py` enhance_frames). Exposure/colour is
# measured ONCE over this many evenly spaced frames and applied to all, so it
# cannot flicker; denoise uses OpenCV's multi-frame non-local means over a
# window of this many frames (odd; 1 = per frame only). Optional face restore
# runs Image Studio's GFPGAN recipe on each frame, with Real-ESRGAN (both
# small, loaded together, still no diffusion base).
VIDEO_STUDIO_ENHANCE_MEASURE_FRAMES: int = 12
VIDEO_STUDIO_ENHANCE_TEMPORAL_WINDOW: int = int(
    os.environ.get("OFFLINE_AI_VIDEO_STUDIO_ENHANCE_TEMPORAL_WINDOW", 3)
)
VIDEO_STUDIO_ENHANCE_FACERESTORE_KEY: str = IMAGE_STUDIO_EDIT_FACERESTORE_KEY


def video_studio_upscale_frame_cap(fps: float) -> int:
    """The max frames to process for a clip at `fps`: min(MAX_SECONDS*fps,
    MAX_FRAMES). Belt-and-braces so a high-fps source cannot blow past the time
    cap. Always >= 1."""
    by_seconds = int(round(VIDEO_STUDIO_UPSCALE_MAX_SECONDS * max(1.0, float(fps))))
    return max(1, min(VIDEO_STUDIO_UPSCALE_MAX_FRAMES, by_seconds))


def video_studio_upscale_working_edge(edge: int) -> int:
    """Clamp a source long-edge to the upscale SOURCE resolution cap (a frame
    above it is downscaled, aspect preserved, before the scale factor is
    applied). No multiple-of-16 snap -- Real-ESRGAN has no such requirement."""
    return max(16, min(VIDEO_STUDIO_UPSCALE_MAX_EDGE, int(edge)))


def video_studio_upscale_scale(requested: Optional[int] = None) -> int:
    """Clamp a requested scale factor to the supported Real-ESRGAN choices (the
    same 2x/4x models Image Studio's upscale offers). None or unsupported ->
    the default (2x, the design doc's headline scale)."""
    value = VIDEO_STUDIO_UPSCALE_SCALE_DEFAULT if requested is None else int(requested)
    return value if value in IMAGE_STUDIO_EDIT_UPSCALE_MODELS else VIDEO_STUDIO_UPSCALE_SCALE_DEFAULT


def video_studio_upscale_output_size(width: int, height: int, scale: int) -> tuple[int, int]:
    """The upscaled frame size: input*scale, clamped to MAX_OUTPUT_EDGE (aspect
    preserved) so a big source at a high scale factor can't ask for an absurd
    per-frame canvas."""
    target_w, target_h = max(1, int(width) * int(scale)), max(1, int(height) * int(scale))
    longest = max(target_w, target_h)
    if longest > VIDEO_STUDIO_UPSCALE_MAX_OUTPUT_EDGE:
        shrink = VIDEO_STUDIO_UPSCALE_MAX_OUTPUT_EDGE / longest
        target_w = max(1, int(target_w * shrink))
        target_h = max(1, int(target_h * shrink))
    return target_w, target_h


def video_studio_upscale_est_peak_vram_gb() -> float:
    """Estimated peak VRAM while a per-frame upscale runs -- the small, SHARED
    `image_upscale` row (~0.3-0.5GB). Base-independent: NO Wan/Flux base. ONE
    source of truth for the meter + job meta (Phase 8 reconciles the measured
    peak by editing that one MODEL_TABLE row)."""
    spec = MODEL_TABLE.get(VIDEO_STUDIO_UPSCALE_KEY)
    return float(getattr(spec, "vram_gb", 0.5)) if spec else 0.5


# ---------------------------------------------------------------------------
# Intentionally minimal: set the offline switches, then print the resolved
# paths so `python -c "import backend.config"` is a self-contained smoke
# test. No filesystem writes, no network calls, no other imports.

def _print_summary() -> None:
    print(f"[backend.config] EXECUTION_MODE = {EXECUTION_MODE}")
    print(f"[backend.config] COMPONENT_MODE = {COMPONENT_MODE}")
    print(f"[backend.config] BASE_DIR             = {BASE_DIR}")
    print(f"[backend.config] ENV_DIR              = {ENV_DIR}")
    print(f"[backend.config] WHEELHOUSE_DIR        = {WHEELHOUSE_DIR}")
    print(f"[backend.config] HF_HOME_DIR           = {HF_HOME_DIR}")
    print(f"[backend.config] MODELS_GGUF_DIR       = {MODELS_GGUF_DIR}")
    print(f"[backend.config] ENGINES_DIR           = {ENGINES_DIR}")
    print(f"[backend.config] COMFYUI_DIR           = {COMFYUI_DIR}")
    print(f"[backend.config] LLAMA_CPP_DIR         = {LLAMA_CPP_DIR}")
    print(f"[backend.config] LLAMA_SERVER_EXE      = {LLAMA_SERVER_EXE}")
    print(f"[backend.config] VLM_BACKBONE_PATH     = {VLM_BACKBONE_PATH}")
    print(f"[backend.config] VLM_MMPROJ_PATH       = {VLM_MMPROJ_PATH}")
    print(f"[backend.config] BACKEND_DIR           = {BACKEND_DIR}")
    print(f"[backend.config] PRODUCTS_DIR          = {PRODUCTS_DIR}")
    print(f"[backend.config] KNOWLEDGE_BASE_DIR    = {KNOWLEDGE_BASE_DIR}")
    print(f"[backend.config] KB_STORE_DIR          = {KB_STORE_DIR}")
    print(f"[backend.config] KB_INDEX_DIR          = {KB_INDEX_DIR}")
    print(f"[backend.config] KB_ORIGINALS_DIR      = {KB_ORIGINALS_DIR}")
    print(f"[backend.config] KB_EMBEDDING_DIM      = {KB_EMBEDDING_DIM} "
          f"(embeddings mode: {component_mode('embeddings')})")
    print(f"[backend.config] KB ingest             = ~{KB_CHUNK_TOKENS} tok/chunk "
          f"(overlap {KB_CHUNK_OVERLAP_TOKENS}), keyframe every "
          f"{KB_VIDEO_KEYFRAME_INTERVAL_S}s (max {KB_VIDEO_MAX_KEYFRAMES}), "
          f"whisper='{KB_WHISPER_MODEL}' (mode: {component_mode('whisper')})")
    print(f"[backend.config] KB visual packs       = SigLIP-2 "
          f"{'ON' if KB_SIGLIP_ENABLED else 'OFF'} (mode: {component_mode('siglip')}), "
          f"ColQwen2.5 {'ON' if KB_COLQWEN_ENABLED else 'OFF'} "
          f"(mode: {component_mode('colqwen')}) -- both default OFF")
    print(f"[backend.config] FRONTEND_DIR          = {FRONTEND_DIR}")
    print(f"[backend.config] SCRIPTS_DIR           = {SCRIPTS_DIR}")
    print(f"[backend.config] DOCS_DIR              = {DOCS_DIR}")
    print(f"[backend.config] DEFERRED_VERIFICATION = {DEFERRED_VERIFICATION_LEDGER}")
    print(f"[backend.config] CHATBOT_IDLE_UNLOAD_S = {CHATBOT_IDLE_UNLOAD_S}")
    print(f"[backend.config] SERVICE_IDLE_UNLOAD_S = {SERVICE_IDLE_UNLOAD_S}")
    print(f"[backend.config] IDLE_SWEEP_INTERVAL_S = {IDLE_SWEEP_INTERVAL_S}")
    print(f"[backend.config] VLM_BASE_URL          = {VLM_BASE_URL}")
    print(f"[backend.config] VLM_CTX_SIZE          = {VLM_CTX_SIZE}")
    print(f"[backend.config] VLM_GPU_LAYERS        = {VLM_GPU_LAYERS}")
    print(f"[backend.config] VLM memory guard      = max "
          f"{VLM_MAX_IMAGES_PER_PROMPT} images/prompt, max "
          f"{VLM_MAX_VIDEO_FRAMES} video frames, "
          f"{VLM_IMAGE_MAX_LONG_EDGE}px max long edge")
    print(f"[backend.config] SESSION_TMP_DIR       = {SESSION_TMP_DIR}")
    print(f"[backend.config] SESSION rolling summary= trigger at "
          f"{SESSION_MAX_TURNS} turns / {SESSION_MAX_TOKENS} est. tokens, "
          f"keep {SESSION_KEEP_RECENT_TURNS} recent verbatim, summary <= "
          f"{SESSION_SUMMARY_MAX_TOKENS} tokens")
    print(f"[backend.config] Text Hub KB grounding= top-{TEXT_HUB_KB_QUERY_K}, "
          f"relevance floor {TEXT_HUB_KB_MIN_SCORE}, context budget "
          f"{TEXT_HUB_KB_GROUNDING_BUDGET_TOKENS} tokens (Chatbot + Essay only, "
          f"toggle default {'on' if TEXT_HUB_KB_DEFAULT_ON else 'off'})")
    print(f"[backend.config] Text Hub attachments = {len(TEXT_HUB_ATTACH_DOC_EXTENSIONS)} doc "
          f"types, <= {TEXT_HUB_ATTACH_MAX_FILES} files x "
          f"{TEXT_HUB_ATTACH_MAX_BYTES // (1024 * 1024)} MB, excerpt budget chat/essay "
          f"{TEXT_HUB_ATTACH_CHAT_BUDGET_TOKENS}/{ESSAY_ATTACH_BUDGET_TOKENS} tok")
    print(f"[backend.config] Text Hub translate  = chunk <= "
          f"{TRANSLATE_CHUNK_MAX_TOKENS} tok, output {TRANSLATE_MIN_OUTPUT_TOKENS}-"
          f"{TRANSLATE_MAX_OUTPUT_TOKENS} tok (x{TRANSLATE_OUTPUT_TOKEN_MULTIPLIER}), "
          f"no KB grounding")
    print(f"[backend.config] Text Hub essay      = default {ESSAY_DEFAULT_TARGET_WORDS} "
          f"words ({ESSAY_MIN_TARGET_WORDS}-{ESSAY_MAX_TARGET_WORDS}), "
          f"~{ESSAY_WORDS_PER_SECTION} words/section "
          f"({ESSAY_MIN_SECTIONS}-{ESSAY_MAX_SECTIONS} sections), section output "
          f"{ESSAY_SECTION_MIN_OUTPUT_TOKENS}-{ESSAY_SECTION_MAX_OUTPUT_TOKENS} tok, "
          f"grounding budget {ESSAY_KB_GROUNDING_BUDGET_TOKENS} tokens")
    print(f"[backend.config] Text Hub novel      = default {NOVEL_DEFAULT_CHAPTERS} "
          f"chapters ({NOVEL_MIN_CHAPTERS}-{NOVEL_MAX_CHAPTERS}), "
          f"~{NOVEL_DEFAULT_WORDS_PER_CHAPTER} words/chapter "
          f"({NOVEL_MIN_WORDS_PER_CHAPTER}-{NOVEL_MAX_WORDS_PER_CHAPTER}), "
          f"~{NOVEL_WORDS_PER_SCENE} words/scene, scene output "
          f"{NOVEL_SCENE_MIN_OUTPUT_TOKENS}-{NOVEL_SCENE_MAX_OUTPUT_TOKENS} tok; "
          f"context budgets bible/summaries/tail/retrieval = "
          f"{NOVEL_BIBLE_BUDGET_TOKENS}/{NOVEL_SUMMARIES_BUDGET_TOKENS}/"
          f"{NOVEL_PREV_TAIL_BUDGET_TOKENS}/{NOVEL_RETRIEVAL_BUDGET_TOKENS} tok "
          f"(window {VLM_CTX_SIZE}, safety {NOVEL_CTX_SAFETY_MARGIN_TOKENS})")
    print(f"[backend.config] ComfyUI engine      = {COMFY_BASE_URL} "
          f"(mode: {component_mode('comfy')}), python='{COMFY_PYTHON_EXE.name}', "
          f"startup<= {COMFY_STARTUP_TIMEOUT_S:.0f}s, exec<= {COMFY_EXECUTION_TIMEOUT_S:.0f}s, "
          f"manifest {len(set(COMFY_AUX_MODEL_FILES))} aux file(s)")
    print(f"[backend.config] Image Studio limits = max batch {IMAGE_STUDIO_MAX_BATCH}, "
          f"max {IMAGE_STUDIO_MAX_IMAGES_PER_REQUEST} image(s)/request, subject training "
          f"{IMAGE_STUDIO_MIN_SUBJECT_IMAGES}-{IMAGE_STUDIO_MAX_SUBJECT_IMAGES} images")
    print(f"[backend.config] Image Studio edit   = inpaint/outpaint on "
          f"'{IMAGE_STUDIO_EDIT_INPAINT_KEY}' (FLUX.1-Fill fp8, guidance "
          f"{IMAGE_STUDIO_EDIT_INPAINT_GUIDANCE}, <= {IMAGE_STUDIO_EDIT_FILL_MAX_EDGE}px); "
          f"base-independent: upscale '{IMAGE_STUDIO_EDIT_UPSCALE_KEY}' 2x/4x, "
          f"restore '{IMAGE_STUDIO_EDIT_FACERESTORE_KEY}', removebg "
          f"'{IMAGE_STUDIO_EDIT_REMOVEBG_KEY}' (no Flux base loaded)")
    print(f"[backend.config] Image Studio enhance= CPU exposure/colour + denoise "
          f"{IMAGE_STUDIO_ENHANCE_DENOISE_H} + sharpen; optional AI detail on "
          f"'{IMAGE_STUDIO_GEN_PRIMARY_KEY}' (denoise {IMAGE_STUDIO_ENHANCE_DETAIL_MIN}-"
          f"{IMAGE_STUDIO_ENHANCE_DETAIL_MAX}), face restore, upscale 1x/2x/4x "
          f"(default {IMAGE_STUDIO_ENHANCE_DEFAULT_SCALE}x)")
    print(f"[backend.config] Image Studio control= sketch/style on "
          f"'{IMAGE_STUDIO_CONTROL_KEY}' (Flux GGUF Q5_K_S, Q4_K_M OOM fallback); "
          f"sketch control {list(IMAGE_STUDIO_SKETCH_CONTROL)} + preprocessors "
          f"{list(IMAGE_STUDIO_SKETCH_PREPROCESSORS)}; style structure "
          f"{list(IMAGE_STUDIO_STYLE_STRUCTURE)} + IP-Adapter in the same pass; VRAM est "
          f"ControlNet + IP-Adapter ~"
          f"{IMAGE_STUDIO_CN_Q5KS_BASE_VRAM_GB + IMAGE_STUDIO_CN_CONTROLNET_VRAM_GB + IMAGE_STUDIO_CN_IPADAPTER_VRAM_GB:.1f}GB, "
          f"ControlNet only ~"
          f"{IMAGE_STUDIO_CN_Q5KS_BASE_VRAM_GB + IMAGE_STUDIO_CN_CONTROLNET_VRAM_GB:.1f}GB "
          f"(< {IMAGE_STUDIO_CN_VRAM_LIMIT_GB:.0f}GB); Union sketch strength "
          f"{IMAGE_STUDIO_SKETCH_UNION_STRENGTH:g} to {IMAGE_STUDIO_SKETCH_UNION_END_PERCENT:.0%}")
    print(f"[backend.config] Image Studio trainer= FluxGym '{FLUXGYM_DIR.name}' "
          f"(mode: {component_mode('fluxgym')}), key '{IMAGE_STUDIO_TRAIN_KEY}' "
          f"(exclusive, product '{IMAGE_STUDIO_TRAIN_PRODUCT_ID}'); presets "
          f"{ {k: (v['network_dim'], v['learning_rate'], v['max_train_epochs'], v['num_repeats']) for k, v in IMAGE_STUDIO_TRAIN_PRESETS.items()} } "
          f"(dim, lr, epochs, repeats) @ res "
          f"{IMAGE_STUDIO_TRAIN_PRESETS['person']['resolution']}; loras store "
          f"= {IMAGE_STUDIO_LORAS_DIR}")
    print(f"[backend.config] Image Studio face  = swap on '{IMAGE_STUDIO_FACESWAP_KEY}' "
          f"(ReActor+InsightFace, base-independent, restore default "
          f"{'on' if IMAGE_STUDIO_FACESWAP_RESTORE_DEFAULT else 'off'}); child-face "
          f"novelty on '{IMAGE_STUDIO_CHILDFACE_KEY}' (Flux GGUF Q5_K_S + PuLID-Flux, "
          f"age {IMAGE_STUDIO_CHILDFACE_MIN_AGE}-{IMAGE_STUDIO_CHILDFACE_MAX_AGE}, "
          f"est peak ~{IMAGE_STUDIO_CN_Q5KS_BASE_VRAM_GB + IMAGE_STUDIO_CHILDFACE_PULID_VRAM_GB:.1f}GB "
          f"< {IMAGE_STUDIO_CN_VRAM_LIMIT_GB:.0f}GB) -- \"{IMAGE_STUDIO_CHILDFACE_DISCLAIMER}\"")
    print(f"[backend.config] Virtual Staging     = structure extraction on "
          f"'{IMAGE_STUDIO_STRUCTURE_KEY}' (mode: {component_mode('structure')}, "
          f"base-independent ~{MODEL_TABLE[IMAGE_STUDIO_STRUCTURE_KEY].vram_gb:.1f}GB); line "
          f"{list(IMAGE_STUDIO_STRUCTURE_LINE_PREPROCESSORS)} (default "
          f"'{IMAGE_STUDIO_STRUCTURE_DEFAULT_LINE}') + depth "
          f"'{IMAGE_STUDIO_STRUCTURE_DEPTH_PREPROCESSOR}', downscale long edge <= "
          f"{IMAGE_STUDIO_STRUCTURE_WORKING_EDGE}px, cached per upload")
    print(f"[backend.config] Staging generate    = furnish/restyle "
          f"{[IMAGE_STUDIO_STAGING_MODE_SAMPLER[m].get('recipe', 'control') for m in ('furnish', 'restyle')]}"
          f" on '{IMAGE_STUDIO_PLACE_KEY}' (Fill band + depth, est ~"
          f"{IMAGE_STUDIO_PLACE_Q5KS_BASE_VRAM_GB + IMAGE_STUDIO_CN_CONTROLNET_VRAM_GB:.1f}GB), exterior "
          f"'{IMAGE_STUDIO_STAGING_MODE_SAMPLER['exterior'].get('recipe', 'control')}' on "
          f"'{IMAGE_STUDIO_STAGING_KEY}' (MistoLine + Union depth, est ~"
          f"{IMAGE_STUDIO_CN_Q5KS_BASE_VRAM_GB + IMAGE_STUDIO_STAGING_CONTROLNET_COUNT * IMAGE_STUDIO_CN_CONTROLNET_VRAM_GB:.1f}GB); "
          f"VLM floor phrase for {list(IMAGE_STUDIO_STAGING_FLOOR_MODES)}, style reference as a VLM description")
    print(f"[backend.config] Place My Furniture  = '{IMAGE_STUDIO_PLACE_KEY}' "
          f"(FLUX.1-Fill-dev GGUF Q5_K_S, Q4_K_M fallback); cutout via "
          f"'{IMAGE_STUDIO_PLACE_REMOVEBG_KEY}' (BiRefNet), pasted then blended by ONE "
          f"Fill + IP-Adapter pass ({IMAGE_STUDIO_PLACE_IP_ADAPTER} at "
          f"{IMAGE_STUDIO_PLACE_IP_WEIGHT}, denoise {IMAGE_STUDIO_PLACE_IDENTITY_DENOISE}); est peak ~"
          f"{IMAGE_STUDIO_PLACE_Q5KS_BASE_VRAM_GB + IMAGE_STUDIO_CN_IPADAPTER_VRAM_GB:.1f}GB "
          f"(< {IMAGE_STUDIO_CN_VRAM_LIMIT_GB:.0f}GB)")
    print(f"[backend.config] Multi-view angles  = '{IMAGE_STUDIO_MULTIVIEW_KEY}' "
          f"(Flux GGUF Q5_K_S + depth ControlNet, seed/style/LoRA locked); "
          f"{IMAGE_STUDIO_MULTIVIEW_DEFAULT_ANGLES} extra angle(s) default "
          f"(max {IMAGE_STUDIO_MULTIVIEW_MAX_ANGLES}); plausible range pan+/-"
          f"{IMAGE_STUDIO_MULTIVIEW_MAX_PAN:.0%}, tilt+/-{IMAGE_STUDIO_MULTIVIEW_MAX_TILT:.0%}, "
          f"yaw+/-{IMAGE_STUDIO_MULTIVIEW_MAX_YAW_DEG:.0f}deg, zoom+/-{IMAGE_STUDIO_MULTIVIEW_MAX_ZOOM:.0%}")
    print(f"[backend.config] Multi-view sweep   = '{IMAGE_STUDIO_SWEEP_KEY}' "
          f"(Wan2.2 TI2V-5B GGUF Q8, ~{MODEL_TABLE['video'].vram_gb:.0f}GB); enabled="
          f"{IMAGE_STUDIO_SWEEP_ENABLED}, ~{IMAGE_STUDIO_SWEEP_SECONDS:.0f}s@"
          f"{IMAGE_STUDIO_SWEEP_FPS}fps; Flux<->Wan LOAD-SWAP (unload control base "
          f"-> Wan -> reload '{IMAGE_STUDIO_SWEEP_RELOAD_KEY or 'nothing'}'); "
          f"gated behind capability until Phase 7")
    print(f"[backend.config] Staging finishing  = touch-up on "
          f"'{IMAGE_STUDIO_TOUCHUP_KEY}' (FLUX.1-Fill-dev GGUF Q5_K_S, shared "
          f"with Place My Furniture, Q4_K_M fallback, no ControlNet/IP-Adapter); "
          f"upscale via Task 2.4's base-independent '{IMAGE_STUDIO_EDIT_UPSCALE_KEY}' "
          f"(Flux unloaded first); results chain + undo stack held client-side")
    print(f"[backend.config] Image-to-3D        = '{IMAGE_STUDIO_3D_KEY}' "
          f"(TripoSR in-process, ~{MODEL_TABLE['image_to_3d'].vram_gb:.0f}GB, service "
          f"policy) via BiRefNet removal ('{IMAGE_STUDIO_3D_REMOVEBG_KEY}') -> mesh "
          f".glb/.obj -> local three.js {IMAGE_STUDIO_3D_THREEJS_REVISION} turntable "
          f"(no CDN, offline)")
    print(f"[backend.config] Audio Studio shell  = 5 tabs (tts/transcribe/clone/"
          f"convert/music), languages={list(AUDIO_STUDIO_LANGUAGES)}, max upload "
          f"{AUDIO_STUDIO_MAX_UPLOAD_MB}MB, clone ~{AUDIO_STUDIO_CLONE_RECOMMENDED_SECONDS:.0f}s "
          f"recommended, music {AUDIO_STUDIO_MUSIC_MIN_DURATION_S:.0f}-"
          f"{AUDIO_STUDIO_MUSIC_MAX_DURATION_S:.0f}s")
    print(f"[backend.config] Audio Studio RVC    = convert (key '{AUDIO_STUDIO_CONVERT_KEY}', "
          f"~4GB) + train-a-voice (key '{AUDIO_STUDIO_TRAIN_KEY}', exclusive; mode: "
          f"{component_mode('rvc')}); Speech/Singing profiles "
          f"{ {m: p['f0_method'] + ' idx' + str(p['index_rate']) for m, p in AUDIO_STUDIO_CONVERT_PROFILES.items()} }; "
          f"voice-model library: {AUDIO_STUDIO_VOICE_MODELS_DIR}")
    print(f"[backend.config] Audio Studio music  = ACE-Step (key '{AUDIO_STUDIO_MUSIC_KEY}', <4GB, "
          f"mode: {component_mode('music')}); ops [generate/retake/repaint/extend] + vocal mix; "
          f"lyric tags {list(AUDIO_STUDIO_MUSIC_LYRIC_TAGS)}; mix target {AUDIO_STUDIO_MUSIC_MIX_TARGET_DBFS:.0f}dBFS, "
          f"bed duck {AUDIO_STUDIO_MUSIC_MIX_BED_DUCK_DB:.0f}dB")
    print(f"[backend.config] Atelier Language Teacher = product '{LANGUAGE_TEACHER_PRODUCT_ID}', "
          f"langs={list(LANGUAGE_TEACHER_LANGUAGES)}, levels={list(LANGUAGE_TEACHER_LEVELS)}; "
          f"engines (1 at a time) {list(LANGUAGE_TEACHER_ENGINE_KEYS)}; flashcards "
          f"{LANGUAGE_TEACHER_FLASHCARD_EDGE}px via Flux T2I; author retries "
          f"{LANGUAGE_TEACHER_AUTHOR_MAX_RETRIES}")
    print(f"[backend.config] Atelier Storyforge = product '{STORYFORGE_PRODUCT_ID}', "
          f"formats={list(STORYFORGE_FORMATS)}, styles={list(STORYFORGE_STYLES)}; "
          f"engines (1 at a time) {list(STORYFORGE_ENGINE_KEYS)}; pages "
          f"{STORYFORGE_MIN_PAGES}-{STORYFORGE_MAX_PAGES} (default "
          f"{STORYFORGE_DEFAULT_PAGES}, <= {STORYFORGE_MAX_CHARACTERS} recurring "
          f"characters); illustration {STORYFORGE_IMAGE_WIDTH}x{STORYFORGE_IMAGE_HEIGHT} "
          f"on fp8 '{STORYFORGE_IMAGE_PRIMARY_KEY}' -> Q5_K_S "
          f"'{STORYFORGE_IMAGE_CONTROL_KEY}' when IP-Adapter stacks "
          f"(={STORYFORGE_IP_STACK_DROPS_TO_Q5KS}); IP weight "
          f"{STORYFORGE_IP_ADAPTER_WEIGHT}, char-LoRA {STORYFORGE_CHARACTER_LORA_STRENGTH}; "
          f"narrate via XTTS (Higgs auto if enabled)")
    print(f"[backend.config] Atelier Wedding   = product '{WEDDING_PRODUCT_ID}', "
          f"orchestration-only (engines 1 at a time {list(WEDDING_ENGINE_KEYS)}); "
          f"plans {list(WEDDING_PLAN_KINDS)} (VLM, KB-grounded, retries "
          f"{WEDDING_PLAN_MAX_RETRIES}); invitations {list(WEDDING_INVITE_STYLES)} "
          f"{WEDDING_INVITE_WIDTH}x{WEDDING_INVITE_HEIGHT} via Flux T2I + Pillow "
          f"overlay; photo presets {list(WEDDING_PHOTO_PRESETS)} reuse Image Studio "
          f"recipes; music {list(WEDDING_MUSIC_PRESETS)} via ACE-Step "
          f"(default {WEDDING_MUSIC_DEFAULT_DURATION_S:.0f}s)")
    print(f"[backend.config] Atelier Brand     = product '{BRAND_PRODUCT_ID}', engines 1 at a "
          f"time {list(BRAND_ENGINE_KEYS)}; logo styles {list(BRAND_LOGO_STYLES)}, "
          f"<= {BRAND_LOGO_MAX_CANDIDATES} text-free marks at {BRAND_LOGO_SIZE}px via Flux T2I; "
          f"wordmark + kit via Pillow, fonts {list(BRAND_FONTS)}")
    print(f"[backend.config] Atelier Clothes   = product '{CLOTHES_PRODUCT_ID}', engines 1 at a "
          f"time {list(CLOTHES_ENGINE_KEYS)}; pieces {list(CLOTHES_PIECES)}; garments "
          f"{CLOTHES_GARMENT_WIDTH}x{CLOTHES_GARMENT_HEIGHT} via Flux T2I (<= "
          f"{CLOTHES_MAX_VARIANTS} variants); try-on via CatVTON, masks {list(CLOTHES_MASK_MODES)} "
          f"(default '{CLOTHES_DEFAULT_MASK_MODE}')")
    print(f"[backend.config] Video Studio       = product '{VIDEO_STUDIO_PRODUCT_ID}', "
          f"Wan2.2 TI2V-5B '{VIDEO_STUDIO_MODEL_KEY}' "
          f"(exclusive={VIDEO_STUDIO_EXCLUSIVE}, est peak "
          f"{video_studio_est_peak_vram_gb():.0f}GB); caps: <={VIDEO_STUDIO_MAX_SECONDS:.0f}s @ "
          f"{VIDEO_STUDIO_FPS}fps, long edge <={VIDEO_STUDIO_MAX_EDGE}px; "
          f"Wan recipes {list(VIDEO_STUDIO_WORKFLOWS)} (Style + the staging sweep)")
    print(f"[backend.config] Video face swap    = per-frame ReActor '{VIDEO_STUDIO_FACESWAP_KEY}' "
          f"(base-independent, est peak {video_studio_faceswap_est_peak_vram_gb():.0f}GB, "
          f"GFPGAN restore {'on' if VIDEO_STUDIO_FACESWAP_RESTORE_DEFAULT else 'off'}); "
          f"caps: <={VIDEO_STUDIO_FACESWAP_MAX_SECONDS:.0f}s / "
          f"<={VIDEO_STUDIO_FACESWAP_MAX_FRAMES} frames, long edge "
          f"<={VIDEO_STUDIO_FACESWAP_MAX_EDGE}px; audio preserved")
    print(f"[backend.config] MODEL_TABLE: {len(MODEL_TABLE)} job(s) registered "
          f"-> {', '.join(sorted(MODEL_TABLE))}")


set_offline_env()
_print_summary()
