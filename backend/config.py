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
LLAMA_SERVER_EXE: Path = LLAMA_CPP_DIR / "llama-server.exe"

# The VLM's two GGUF files (backbone + vision projector) live together in
# models_gguf/ per "The One Model & Format Rule".
VLM_BACKBONE_PATH: Path = MODELS_GGUF_DIR / "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"
VLM_MMPROJ_PATH: Path = MODELS_GGUF_DIR / "Qwen2.5-VL-7B-Instruct-mmproj-f16.gguf"

# Wan2.2 video GGUF also lives in the shared models_gguf/ cache (Phase 7).
WAN22_VIDEO_GGUF_DIR: Path = MODELS_GGUF_DIR / "wan2.2-ti2v-5b-gguf-q8"

# Application code.
BACKEND_DIR: Path = BASE_DIR / "backend"
PRODUCTS_DIR: Path = BACKEND_DIR / "products"
KNOWLEDGE_BASE_DIR: Path = BACKEND_DIR / "knowledge_base"
KB_STORE_DIR: Path = KNOWLEDGE_BASE_DIR / "store"

# Static frontend (no build step — served directly by FastAPI).
FRONTEND_DIR: Path = BASE_DIR / "frontend"
FRONTEND_PAGES_DIR: Path = FRONTEND_DIR / "pages"
FRONTEND_CSS_DIR: Path = FRONTEND_DIR / "css"
FRONTEND_JS_DIR: Path = FRONTEND_DIR / "js"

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
}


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
# 5. The One Model & Format Rule — MODEL_TABLE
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
        model_id="bartowski/Qwen2.5-VL-7B-Instruct-GGUF",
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
        job="Inpaint / outpaint / try-on / masked placement",
        model_id="black-forest-labs/FLUX.1-Fill-dev",
        format="fp8 (or GGUF Q5_K_S for the stacked place-furniture case)",
        engine="comfy",
        vram_gb=11.0,
        vram_note="fits 16GB",
        gated=True,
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
        job="Short video",
        model_id="Wan-AI/Wan2.2-TI2V-5B",
        format="GGUF Q8",
        engine="comfy",
        vram_gb=13.0,
        vram_note="~12-14GB",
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
    "dance_pose": ModelSpec(
        key="dance_pose",
        job="Dance pose feedback",
        model_id="google-ai-edge/mediapipe",
        format="as published",
        engine="inprocess",
        vram_gb=0.0,
        vram_note="~0 GPU (CPU)",
    ),
    "acting_emotion": ModelSpec(
        key="acting_emotion",
        job="Acting emotion feedback",
        model_id=(
            "Dpngtm/wav2vec2-emotion-recognition + "
            "mo-thecreator/vit-Facial-Expression-Recognition"
        ),
        format="as published",
        engine="inprocess",
        vram_gb=1.0,
        vram_note="small",
    ),
    "rppg": ModelSpec(
        key="rppg",
        job="Heart rate (rPPG)",
        model_id="ubicomplab/rPPG-Toolbox",
        format="as published (POS algorithm)",
        engine="inprocess",
        vram_gb=0.0,
        vram_note="~0 (CPU); wellness/novelty, not medical",
    ),
    "lip_sync": ModelSpec(
        key="lip_sync",
        job="Lip-sync",
        model_id="TMElyralab/MuseTalk",
        format="as published",
        engine="inprocess",
        vram_gb=7.0,
        vram_note="~6-8GB",
    ),
    "slides": ModelSpec(
        key="slides",
        job="Slides",
        model_id="python-pptx",
        format="n/a (uses the VLM; no extra model)",
        engine="vlm",
        vram_gb=0.0,
        vram_note="content authored by the VLM; python-pptx only renders the file",
    ),
}


# ---------------------------------------------------------------------------
# 6. Import-time side effects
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
    print(f"[backend.config] FRONTEND_DIR          = {FRONTEND_DIR}")
    print(f"[backend.config] SCRIPTS_DIR           = {SCRIPTS_DIR}")
    print(f"[backend.config] DOCS_DIR              = {DOCS_DIR}")
    print(f"[backend.config] DEFERRED_VERIFICATION = {DEFERRED_VERIFICATION_LEDGER}")
    print(f"[backend.config] CHATBOT_IDLE_UNLOAD_S = {CHATBOT_IDLE_UNLOAD_S}")
    print(f"[backend.config] SERVICE_IDLE_UNLOAD_S = {SERVICE_IDLE_UNLOAD_S}")
    print(f"[backend.config] IDLE_SWEEP_INTERVAL_S = {IDLE_SWEEP_INTERVAL_S}")
    print(f"[backend.config] MODEL_TABLE: {len(MODEL_TABLE)} job(s) registered "
          f"-> {', '.join(sorted(MODEL_TABLE))}")


set_offline_env()
_print_summary()
