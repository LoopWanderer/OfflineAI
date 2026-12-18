# OFFLINE AI

A single-user AI suite that runs **fully offline** on one PC with a 16 GB NVIDIA GPU. It covers
chat and documents, images, audio, video and a set of guided "Atelier" apps. Nothing leaves the
machine, and nothing is remembered across restarts, with one exception: the LoRAs you train or
upload (kept by design). The app also deletes its own files from ComfyUI's input/output folders.
A product's session files are wiped when you leave its page, and all of them when the server stops
(Ctrl+C) or next starts, which catches a crash or a killed process (KI-149, fixed 2026-12-15).

| Product | What it does | Main engines |
|---|---|---|
| Text Hub | chat (16 personas, attached files), essays, novels, translation, image questions | Qwen2.5-VL-7B on llama.cpp |
| Knowledge Base | upload documents, images, audio and video; Chatbot and Essay answers cite them when the "Use Knowledge Base" switch is on; emptied on every start and stop | bge-m3, FAISS, faster-whisper, Qwen2.5-VL captions |
| Image Studio | generate, edit, enhance, sketch-to-image, style transfer, try-on, Custom Subject (train a LoRA), face swap, Virtual Staging (with a 360° look-around tour) | FLUX.1-dev and FLUX.1-Fill on ComfyUI, FluxGym |
| Audio Studio | text-to-speech, transcription, voice cloning, music | XTTS-v2, faster-whisper, ACE-Step |
| Video Studio | face swap, upscale (with an optional enhance pass), six filter looks and an AI-redrawn Anime look | ReActor, Real-ESRGAN and FLUX on ComfyUI; OpenCV filters |
| Atelier | Language Teacher, Wedding, Brand Designer (logo + brand kit), Clothes Designer (design + try-on) | the engines above |

A FastAPI backend (`backend/`) serves a static web UI (`frontend/`) at `http://127.0.0.1:8000`.
A Model Manager loads one product's models at a time so the 16 GB VRAM budget holds.

## Status

Everything planned is built, and every engine but the optional packs has run for real on Linux with a 16 GB card (RTX 2000 Ada). Still to come:
the checks without a network (rest of Phase 8) and the final acceptance (Phase 9), which make release 1.0. The target is
Linux; a Windows version was planned and dropped on 2026-12-17. Known limits: novels repeat events, and language courses can contain wrong facts; both pages say so.

**For the current state and the next task, read [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md).**

## Quick start

On Linux ([`docs/INSTALL_LINUX.md`](docs/INSTALL_LINUX.md)):

```bash
uv venv -p 3.12 env && source env/bin/activate
uv pip install -r requirements.txt torch==2.15.0 huggingface_hub
./start_offline_ai.sh                      # everything mock; open http://127.0.0.1:8000
OFFLINE_AI_COMPONENT_MODES=vlm=real,embeddings=real,whisper=real ./start_offline_ai.sh   # real engines (all of them: docs/PROJECT_STATUS.md §5)
```

Tests: `CUDA_VISIBLE_DEVICES="" OFFLINE_AI_COMFY_PORT=18188 env/bin/python -m pytest -q` (install `pytest` into `env/`
first). About 3,800 tests in 8 to 15 minutes with the venv on a local disk; the last result is in
[`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) §5.

## Documentation map

| Read | For |
|---|---|
| [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) | the roadmap, where things stand, how to resume, next tasks |
| [`docs/BRINGUP_LOG.md`](docs/BRINGUP_LOG.md) | dated history of real-hardware work |
| [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md) | every known defect, with severity and status |
| [`docs/OWNER_DECISIONS.md`](docs/OWNER_DECISIONS.md) | what waits for the owner, the standing rules for the work, every decision so far |
| [`docs/DEFERRED_VERIFICATION.md`](docs/DEFERRED_VERIFICATION.md) | the checks that need real hardware, and which have passed |
| [`docs/INSTALL_LINUX.md`](docs/INSTALL_LINUX.md) | installing it |
| [`docs/MODEL_SOURCES.md`](docs/MODEL_SOURCES.md) | every model file: where it comes from, its size, its license |
| [`docs/COMFYUI_CUSTOM_NODES.md`](docs/COMFYUI_CUSTOM_NODES.md) | ComfyUI node packs and model folders |
| [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) | what goes wrong, and what to do |
| [`docs/LICENSES.md`](docs/LICENSES.md) | every part's licence; what to replace before any commercial use |
| [`docs/SIZE_REPORT.md`](docs/SIZE_REPORT.md) | what the install takes on disk, and what could go |
| [`scripts/export_product.py`](scripts/export_product.py) | hands over one product: `python scripts/export_product.py virtual_staging` writes a zip of its code and page with a `MANIFEST.md` of what it needs |
| [`01_PROJECT_DESIGN.md`](01_PROJECT_DESIGN.md), [`02_DEVELOPMENT_PLAN.md`](02_DEVELOPMENT_PLAN.md) | design and roadmap |
| [`dev_phases/`](dev_phases/) | the task-by-task build plan; Phase 8 is the hardware bring-up |
| [`docs/README.md`](docs/README.md) | index of everything in `docs/` |

## Repository layout

```
backend/            FastAPI app, Model Manager, engine drivers (vlm.py, comfy_driver.py), products/
frontend/           static HTML/JS UI (no CDN; works offline)
scripts/            install, download, smoke-test (test_*.py), demo and verify_phaseN scripts
tests/              pytest suite (runs in mock mode)
docs/               install guides, ledgers, status
dev_phases/         build plan per phase
engines/            llama.cpp + ComfyUI installs           (gitignored)
models_gguf/, hf_home/   model caches                      (gitignored)
```

## Licensing

FLUX.1-dev and everything derived from it use the **FLUX.1-dev
Non-Commercial license**. InSwapper is research-only. See [`docs/LICENSES.md`](docs/LICENSES.md) for every part, and
[`docs/MODEL_SOURCES.md`](docs/MODEL_SOURCES.md) for where each model comes from.

## Security

There is no login. The app binds to `127.0.0.1`. Use an SSH tunnel for remote access, and never
expose port 8000 publicly.
