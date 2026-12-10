# Running OFFLINE AI on Linux

OFFLINE AI was designed for Windows (`docs/INSTALL_OFFLINE.md`), but the backend and frontend are
plain Python and HTML, so the suite also runs on Linux. This guide covers the Linux-specific parts.
The design rules don't change: 16 GB VRAM ceiling, one product at a time, nothing remembered
across restarts.

Tested on Ubuntu 20.04 (x86_64) with an NVIDIA RTX 2000 Ada 16 GB, driver 595 / CUDA 13.2 and
Python 3.12.

| Windows | Linux |
|---|---|
| `start_offline_ai.bat` | `./start_offline_ai.sh [--open] [--dev]` (`--dev` is Linux only, §6) |
| `scripts\install_offline.bat` | `scripts/install_offline.sh` |
| `scripts\build_wheelhouse.bat` | `scripts/build_wheelhouse.sh` |
| prebuilt `engines\llama_cpp\llama-server.exe` | `scripts/build_llama_cpp_linux.sh` → `engines/llama_cpp/llama-server` |
| `env\Scripts\python.exe` | `env/bin/python` |
| ComfyUI portable (`engines\comfyui\python_embeded`) | `scripts/setup_comfyui_linux.sh` → `engines/comfyui/ComfyUI` + `engines/comfyui/venv` |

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

**Short of disk on the project volume?** Put the path of a folder on another disk in
`model_store.local` at the repo root (one line; the file is gitignored), or export
`OFFLINE_AI_MODEL_STORE`. Both downloaders then write new model files there and leave a symlink at
the usual path, so nothing else changes (`scripts/model_store.py`). Files already in place stay put.
Leave it unset on the production PC and on machines with room. The RunPod bring-up machine uses it
because `/workspace` (128 GB) is nearly full: `/home/kasm-user/oa-models` on the container disk, which
a pod restart wipes. After a restart, re-run the download commands; they fetch only what is missing.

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

## 4. Stage 2: Image Studio (ComfyUI + FLUX)

### 4a. ComfyUI and custom nodes

There's no "portable" ComfyUI for Linux. The setup script clones ComfyUI, builds its own venv
and installs the ten custom-node packs the recipes need. It also applies the local fixes in
`scripts/patches/` (currently one, for the XLabs IP-Adapter pack, KI-088):

```bash
scripts/setup_comfyui_linux.sh          # needs git + python3.12 or uv; re-runnable
```

| Result | Path |
|---|---|
| ComfyUI checkout | `engines/comfyui/ComfyUI/` |
| ComfyUI's venv | `engines/comfyui/venv/` (the default `COMFY_PYTHON_EXE` on Linux) |
| Node packs | `engines/comfyui/ComfyUI/custom_nodes/` |

Options: `UPDATE=1` pulls existing clones, `COMFY_REF=<tag>` pins ComfyUI, and `NODES="..."`
installs only some packs. The packs and the commits tested are in `docs/COMFYUI_CUSTOM_NODES.md`.
The app starts ComfyUI itself; don't leave a manual ComfyUI running on port 8188.

### 4b. Models (~45 GB)

```bash
env/bin/python scripts/download_comfy_models.py --list          # what's needed, what's on disk
env/bin/python scripts/download_comfy_models.py --group core --group tools
env/bin/python scripts/download_comfy_models.py --group control --group reference --group faces
env/bin/python scripts/download_comfy_models.py --group fill --group preproc
```

`preproc` is the controlnet_aux preprocessor checkpoints (depth, HED, M-LSD, LineArt, OpenPose).
Without them every ControlNet recipe fails offline (KI-087). Also: `--group video` (Wan2.2),
`--group tryon` (CatVTON LoRA + the auto-mask's DensePose/SCHP files), `--group styles` (Storyforge
style LoRAs + the interior style LoRA).

The FLUX VAE (`ae.safetensors`, group `core`) and FLUX.1-Fill (group `fill`) come from gated
repos:

1. Sign in on huggingface.co.
2. Accept the license on the `black-forest-labs/FLUX.1-dev` and `black-forest-labs/FLUX.1-Fill-dev`
   pages, **and** on `boricuapab/flux1-fill-dev-fp8`. That third-party repo hosts the fp8 Fill file
   the downloader fetches, and it has its own gate.
3. Log in once on this machine with a read token. It is stored as `hf_home/token` (gitignored;
   `chmod 600` it).

```bash
HF_HOME=$PWD/hf_home env/bin/hf auth login
```

Every FLUX file is **non-commercial** (`docs/MODEL_SOURCES.md`).

### 4c. Run and test

```bash
# driver round-trip: start ComfyUI, run a trivial graph, stop it
OFFLINE_AI_COMPONENT_MODES=comfy=real OFFLINE_AI_COMFY_STARTUP_TIMEOUT_S=900 \
    env/bin/python scripts/test_comfy_driver.py

# the app with real Text Hub + Image Studio (structure = Virtual Staging's line/depth maps)
OFFLINE_AI_COMPONENT_MODES=vlm=real,embeddings=real,whisper=real,comfy=real,structure=real ./start_offline_ai.sh

# per-feature matrices (each starts ComfyUI itself)
OFFLINE_AI_COMPONENT_MODES=comfy=real env/bin/python scripts/test_edit.py upscale
OFFLINE_AI_COMPONENT_MODES=comfy=real env/bin/python scripts/test_generate.py t2i
OFFLINE_AI_COMPONENT_MODES=comfy=real,structure=real env/bin/python scripts/test_staging.py furnish --image ROOM
```

- **Virtual Staging needs `structure=real` too.** The structure maps are their own component and
  default to mock; with `comfy=real` alone staging, place and multiview render on real FLUX but are
  steered by mock maps (KI-108). `OFFLINE_AI_EXECUTION_MODE=real` flips both.

- **Cold start:** the first image job after the app starts waits for ComfyUI to boot. On slow
  disks that takes minutes, mostly importing torch, ReActor and PuLID (KI-086).
  `start_offline_ai.sh` allows 900 s; when running the scripts directly, set
  `OFFLINE_AI_COMFY_STARTUP_TIMEOUT_S` yourself.
- **Faster start on network storage** (e.g. RunPod `/workspace`): copy ComfyUI's venv to local
  disk once per boot, then point the app at it. This cut the start from 626 s to 97 s on the
  bring-up pod:

  ```bash
  scripts/localize_comfyui_venv.sh                 # ~15 min copy; default /tmp/oa-local/venv
  export OFFLINE_AI_COMFY_PYTHON_EXE=/tmp/oa-local/venv/bin/python
  ```
- **ComfyUI's log** is `engines/comfyui/comfyui.log`.
- **RAM:** FLUX keeps T5 in system RAM. On a machine with less than the design's 64 GB, watch RAM
  as well as VRAM.

Verified so far (2026-12-08, details in `docs/BRINGUP_LOG.md`): t2i, i2i, reference + depth,
inpaint, outpaint, replace background, remove background, upscale and face restore all render on
real FLUX. Real peak VRAM is 12–13 GB for plain jobs and up to 15.7 GB when IP-Adapter and ControlNet
stack on fp8. Peak RAM reached 19 GB.

## 5. Later stages (Audio / Video / Atelier)

The rest is the Phase 8 bring-up (`dev_phases/PHASE_8_HARDWARE_BRINGUP.md`). Linux notes:

- **FluxGym / RVC**: the trainer paths already resolve `env/bin/python` on Linux
  (`OFFLINE_AI_FLUXGYM_PYTHON_EXE`, `OFFLINE_AI_AUDIO_STUDIO_RVC_PYTHON_EXE`).
- **Subprocesses**: on Windows, engines start without a console window. On Linux they are ordinary
  child processes. Stop the app with Ctrl+C: the shutdown path then stops llama-server and ComfyUI
  and wipes the Knowledge Base.
- **Models** for every later stage (on the bring-up machine since 2026-12-09):

  ```bash
  env/bin/python scripts/download_all.py --phase 7 --dry-run   # plan + on-disk status
  env/bin/python scripts/download_all.py --phase 7             # FluxGym T5, TripoSR, XTTS-v2, RVC assets, ACE-Step
  env/bin/python scripts/download_all.py --phase 7 --packs     # + SigLIP-2, ColQwen2.5, Higgs Audio v2 (optional)
  ```

  The engines themselves (coqui-tts, RVC, ACE-Step, TripoSR, FluxGym, Higgs) are not installed yet;
  RVC's and FluxGym's checkouts go into folders that already hold their downloaded files
  (`docs/RVC_SETUP.md` §2.1, `docs/FLUXGYM_SETUP.md` §2.1).
- **Video Studio**: the Wan2.2 recipes need the VideoHelperSuite pack, which
  `setup_comfyui_linux.sh` already installs, plus the Wan models (`download_comfy_models.py --group video`).

## 6. Dev mode: edits show up in the running app

```bash
./start_offline_ai.sh --dev      # with the same OFFLINE_AI_* variables as a normal start
```

| You edit | What happens |
|---|---|
| a `.py` file under `backend/` (`config.py` included) | the backend restarts by itself; open pages reload once it answers |
| a page, script or image under `frontend/` | open pages reload within a second (no restart) |
| a stylesheet under `frontend/` | open pages swap it in place, keeping what is on screen |
| a workflow JSON | nothing to do: it is read again for every job |
| an `OFFLINE_AI_*` variable, ComfyUI's custom nodes or `extra_model_paths.yaml` | stop with Ctrl+C and start again |

- **ComfyUI stays running across restarts.** A cold start takes minutes, so on each restart the old
  backend has ComfyUI free its models and the new one adopts the process (`engines/comfyui/comfyui.pid`).
  It only adopts a process running exactly the command line it would start now, so a changed ComfyUI
  setting in `config.py` restarts ComfyUI. llama-server and any training run are stopped on each
  restart; models load again on next use.
- **Like any restart**, each one drops running jobs, chat sessions and the Knowledge Base (which is
  wiped by design).
- **Stop with Ctrl+C.** It reaches the whole process group, ComfyUI included. If the server is killed
  any other way, ComfyUI keeps running; the next `--dev` start adopts it.
- A restart takes ~13 s on the bring-up pod, ~10 s of it importing the app from `env/` on the network
  volume (KI-100). Frontend changes don't wait for that.
- With an editor that saves as you type (VS Code's auto save), each save restarts the backend.
  Saving by hand avoids restarts in the middle of an edit.
- Without `--dev` nothing changes: no file watching, no extra script in the pages, ComfyUI stopped on
  exit. `start_offline_ai.bat` has no `--dev`.

## Security

The app has no login. Keep it bound to `127.0.0.1` (the default). To use it from another machine,
use an SSH tunnel (`ssh -L 8000:127.0.0.1:8000 host`). Don't bind `0.0.0.0` or put it behind a
public proxy such as a cloud provider's HTTP port forwarding.
