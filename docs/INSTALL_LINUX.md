# Running OFFLINE AI on Linux

OFFLINE AI was designed for Windows (`docs/INSTALL_OFFLINE.md`), but the backend and frontend are
plain Python and HTML, so the suite also runs on Linux. This guide covers the Linux-specific parts.
The design rules don't change: 16 GB VRAM ceiling, one product at a time, nothing remembered
across restarts.

Tested on Ubuntu 20.04 (x86_64) with an NVIDIA RTX 2000 Ada 16 GB, driver 595 / CUDA 13.2 and
Python 3.12.

| Windows | Linux |
|---|---|
| `start_offline_ai.bat` | `./start_offline_ai.sh [--open]` |
| `scripts\install_offline.bat` | `scripts/install_offline.sh` |
| `scripts\build_wheelhouse.bat` | `scripts/build_wheelhouse.sh` |
| prebuilt `engines\llama_cpp\llama-server.exe` | `scripts/build_llama_cpp_linux.sh` → `engines/llama_cpp/llama-server` |
| `env\Scripts\python.exe` | `env/bin/python` |

## 1. Python environment (Stage 0: the whole UI in mock mode)

You need Python 3.11 or 3.12. If the distro ships an older Python (Ubuntu 20.04 has 3.8), let
[uv](https://docs.astral.sh/uv/) fetch one:

```bash
cd OfflineAI
pip install uv
uv venv -p 3.12 env
source env/bin/activate
uv pip install -r requirements.txt huggingface_hub
./start_offline_ai.sh            # then open http://127.0.0.1:8000
```

Every product opens and runs end to end with placeholder outputs. The resource meter shows real RAM
and real VRAM (via NVML).

For an offline machine, build the wheelhouse on a networked Linux machine with the same Python minor
version (`scripts/build_wheelhouse.sh`), copy it over, and run `scripts/install_offline.sh`.

## 2. Mock vs real engines

Every engine starts in **mock** mode. Switch with environment variables; no code edits are needed:

```bash
# everything real (only once every engine and model is installed)
OFFLINE_AI_EXECUTION_MODE=real ./start_offline_ai.sh

# just the engines that are installed, e.g. Text Hub + Knowledge Base
OFFLINE_AI_COMPONENT_MODES=vlm=real,embeddings=real,whisper=real ./start_offline_ai.sh
```

Component names are the keys of `COMPONENT_MODE` in `backend/config.py`. A typo stops the app at
startup instead of quietly staying in mock mode. These variables work the same way on Windows.

## 3. Stage 1: real Text Hub + Knowledge Base

### 3a. llama.cpp (the VLM server)

Upstream llama.cpp doesn't publish Linux CUDA binaries, so build `llama-server` from source:

```bash
# build tools + CUDA compiler/cuBLAS (Ubuntu; NVIDIA apt repo for your release)
sudo apt-get install build-essential git
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb && sudo apt-get update
sudo apt-get install cuda-nvcc-12-8 cuda-cudart-dev-12-8 libcublas-dev-12-8
pip install cmake                      # Ubuntu 20.04's cmake 3.16 is too old

CUDA_HOME=/usr/local/cuda-12.8 scripts/build_llama_cpp_linux.sh
```

This installs `engines/llama_cpp/llama-server`. Pin a release with
`scripts/build_llama_cpp_linux.sh b6000` (any tag). A binary somewhere else can be used via
`OFFLINE_AI_LLAMA_SERVER_EXE=/path/to/llama-server`.

The CUDA toolkit version only has to be supported by the installed driver, which is backward
compatible. The full toolkit isn't needed.

### 3b. Models (~10.6 GB, needs the network once)

```bash
python scripts/download_all.py --phase 1      # Qwen2.5-VL GGUF + mmproj, bge-m3, faster-whisper
python scripts/download_all.py --phase 1 --check-only
```

### 3c. Run

```bash
OFFLINE_AI_COMPONENT_MODES=vlm=real,embeddings=real,whisper=real ./start_offline_ai.sh
python scripts/verify_offline_install.py --require-models --phase 1
```

`start_offline_ai.sh` adds the CUDA libraries installed with the `nvidia-*-cu12` pip wheels to
`LD_LIBRARY_PATH`, which faster-whisper (CTranslate2) needs to find cuBLAS/cuDNN on Linux. If
transcription still fails with a CUDA error, run it on CPU with
`OFFLINE_AI_KB_WHISPER_DEVICE=cpu`.

### 3d. What was verified (RTX 2000 Ada 16 GB, 2026-12-07)

| Check | Result |
|---|---|
| Text Hub chat, real Qwen2.5-VL via `llama-server` (llama.cpp build 13063, CUDA 12.8) | streamed reply; ~31 s for the first message including model load; VRAM 7.45 GB |
| Image understanding (mmproj vision file) | shapes, colours and text in an uploaded image read correctly |
| Knowledge Base text ingest (real bge-m3, CPU) + grounded chat | answer drawn only from the uploaded document (relevance 0.77); first ingest ~4 min while bge-m3 loads from network storage |
| Knowledge Base audio ingest (real faster-whisper large-v3, GPU) | accurate timestamped transcript; ~3.8 GB VRAM |
| Ctrl+C / SIGTERM shutdown | `llama-server` stopped, VRAM back to baseline |

Bring-up fixes found while running for real: the VLM download repo is
`ggml-org/Qwen2.5-VL-7B-Instruct-GGUF` (the previous `bartowski/...` id doesn't exist), and PyAV is
held below 19 (`av<19` in `requirements.txt`) because PyAV 19 breaks faster-whisper 1.2.x's audio
decoding.

## 4. Later stages (Image / Audio / Video / Atelier)

The rest is the Phase 8 bring-up (`dev_phases/PHASE_8_HARDWARE_BRINGUP.md`). Linux notes:

- **ComfyUI**: there's no "portable" Linux build. Clone ComfyUI into `engines/comfyui`, create its
  venv, and point `OFFLINE_AI_COMFY_PYTHON_EXE` at that venv's `bin/python`. Custom nodes:
  `docs/COMFYUI_CUSTOM_NODES.md`.
- **FluxGym / RVC**: the trainer paths already resolve `env/bin/python` on Linux
  (`OFFLINE_AI_FLUXGYM_PYTHON_EXE`, `OFFLINE_AI_AUDIO_STUDIO_RVC_PYTHON_EXE`).
- **Subprocesses**: engines are started without a console window on Windows and as ordinary child
  processes on Linux. Stop the app with Ctrl+C so the shutdown path stops llama-server/ComfyUI and
  wipes the Knowledge Base.

## Security

The app has no login. Keep it bound to `127.0.0.1` (the default). To use it from another machine,
use an SSH tunnel (`ssh -L 8000:127.0.0.1:8000 host`). Don't bind `0.0.0.0` or put it behind a
public proxy such as a cloud provider's HTTP port forwarding.
