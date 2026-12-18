# Installing and running OFFLINE AI (Linux)

This is the install guide: Linux is the target (the owner, 2026-12-17). OFFLINE AI was first designed for
Windows, so some older documents name `.bat` files, which are gone; the table in §0 says what replaces them.
The design rules don't change: 16 GB VRAM ceiling, one product at a time, nothing remembered
across restarts.

Tested on Ubuntu 20.04 (x86_64) with an NVIDIA RTX 2000 Ada 16 GB, driver 595 / CUDA 13.2 and
Python 3.12, on three machines: the RunPod pod (retired), machine 2 (gone) and machine 3, the
current one since 2026-12-15, both Kasm containers (`docs/PROJECT_STATUS.md` §4). Setting up another
machine: follow this guide top to bottom, after the checklist in `docs/PROJECT_STATUS.md` §4a.

## 0. Before you start

| Need | Why / how to check |
|---|---|
| NVIDIA driver that supports **CUDA 13.2** (595 series; machine 3 runs 595.112.13) | `nvidia-smi` must show `CUDA Version: 13.2` or higher. Both venvs get torch from PyPI, whose Linux build is CUDA 13.2 (`torch 2.15.0+cu132` on the bring-up machine). On an older driver, either upgrade it or install torch into each venv from the newest PyTorch index the driver supports (e.g. `uv pip install --python env/bin/python torch --index-url https://download.pytorch.org/whl/cu128`; the same for `engines/comfyui/venv/bin/python` with `torchvision`), then check `torch.cuda.is_available()`. |
| `git`, `curl`, `wget`, `ffmpeg`, `build-essential` | `sudo apt-get install git curl wget ffmpeg build-essential` (Ubuntu 24.04: also `python3.12-venv`, because `setup_comfyui_linux.sh` builds ComfyUI's venv with the system python3.12 when there is one; on 20.04/22.04 it uses uv's Python). ffmpeg and ffprobe must be on `PATH`: Video Studio's upscale and face swap extract and reassemble frames with them, MP3 export (music) and decoding a recorded vocal need them, and video frame reading falls back to them when OpenCV can't. |
| [uv](https://docs.astral.sh/uv/) | `curl -LsSf https://astral.sh/uv/install.sh \| sh`. It fetches Python 3.12 if the distro's is older (Ubuntu 20.04 has 3.8), and it works where `pip install` is blocked (Ubuntu 23.04+ marks the system Python "externally managed"). |
| ~145 GB free disk (~167 GB with the optional packs, which are not in 1.0) | models ~107 GB (100 GiB measured on machine 3 on 2026-12-17: ComfyUI `models/` 64, the preprocessor checkpoints 1.8, `hf_home/` 17, FluxGym's T5 9.1, `models_gguf/` 5.6), `env/` ~7 GB, ComfyUI's venv ~9 GB, FluxGym's venv ~8 GB, llama.cpp ~2 GB, plus the CUDA 12.8 packages of §3a (~2.4 GB). uv also keeps what it downloaded in `~/.cache/uv` (20 GB, not counted here); `uv cache clean` empties it, and the venvs keep working. Short of room on the project disk: `model_store.local` (§3b). |
| RAM | the design assumes 64 GB. The bring-up machine was capped at 29.5 GB and peaked at 19–21 GB on FLUX jobs. |
| A Hugging Face account that accepted the FLUX licences | §4b. Log in on the new machine before the first ComfyUI download. |

| In older documents (Windows) | Here |
|---|---|
| `start_offline_ai.bat` | `./start_offline_ai.sh [--open] [--dev]` (§6) |
| `scripts\install_offline.bat` | `scripts/install_offline.sh` |
| `scripts\build_wheelhouse.bat` | `scripts/build_wheelhouse.sh` |
| prebuilt `engines\llama_cpp\llama-server.exe` | `scripts/build_llama_cpp_linux.sh` → `engines/llama_cpp/llama-server` |
| `env\Scripts\python.exe` | `env/bin/python` |
| ComfyUI portable (`engines\comfyui\python_embeded`) | `scripts/setup_comfyui_linux.sh` → `engines/comfyui/ComfyUI` + `engines/comfyui/venv` |

## 1. Python environment (Stage 0: the whole UI in mock mode)

You need Python 3.11 or 3.12. uv (§0) fetches 3.12 if the distro ships an older one:

```bash
git clone https://github.com/LoopWanderer/OfflineAI && cd OfflineAI
uv venv -p 3.12 env
source env/bin/activate
uv pip install -r requirements.txt torch==2.15.0 huggingface_hub pytest   # pytest: only for the test suite
./start_offline_ai.sh            # then open http://127.0.0.1:8000
```

`torch==2.15.0` is the version everything was tested with. `requirements.txt` doesn't pin torch, so
without it you get the newest one (2.16.0 in December 2026, untested), and the torchvision of §5b no
longer fits.

Every product opens and runs end to end with placeholder outputs. The resource meter shows real RAM
and real VRAM (via NVML).

For an offline machine, build the wheelhouse on a networked Linux machine with the same Python minor
version (`PYTHON=python3.12 scripts/build_wheelhouse.sh`, with a Python that has pip), copy it over,
and run `scripts/install_offline.sh`. If pip then finds "no matching distribution", the wheelhouse was built
for another Python version. Also:

- Build one wheel by hand for Japanese speech (§5a): `unidic-lite` comes only as source, and the script
  doesn't fetch it. With a Python that has pip: `python -m pip wheel --no-deps unidic-lite==1.0.8 -w wheelhouse`.
- Copy `hf_home/`, `models_gguf/` and `engines/comfyui/ComfyUI/models/` as they are, links included
  (`rsync -a` or `tar`, not a copy that follows links: `hf_home/` would be twice as large). Delete
  `hf_home/token` and `hf_home/stored_tokens` from the copy: that machine needs no login.
- Not tried yet, because the owner's PC has a network (`OWNER_DECISIONS.md` CE).

## 2. Mock vs real engines

Every engine starts in **mock** mode. Switch with environment variables; no code edits are needed:

```bash
# everything real (only once every engine and model is installed)
OFFLINE_AI_EXECUTION_MODE=real OFFLINE_AI_COMPONENT_MODES=tryon_mask=mock ./start_offline_ai.sh   # tryon_mask can't run, KI-049

# just the engines that are installed, e.g. Text Hub + Knowledge Base
OFFLINE_AI_COMPONENT_MODES=vlm=real,embeddings=real,whisper=real ./start_offline_ai.sh
```

Component names are the keys of `COMPONENT_MODE` in `backend/config.py`. A typo stops the app at
startup instead of quietly staying in mock mode.

## 3. Stage 1: real Text Hub + Knowledge Base

### 3a. llama.cpp (the VLM server)

Upstream llama.cpp doesn't publish Linux CUDA binaries, so build `llama-server` from source:

```bash
# build tools + CUDA compiler/cuBLAS (Ubuntu; NVIDIA's apt repo for your release:
# ubuntu2004, ubuntu2204 or ubuntu2404)
sudo apt-get install build-essential git cmake
UBU=ubuntu$(. /etc/os-release; echo "${VERSION_ID//./}")
wget https://developer.download.nvidia.com/compute/cuda/repos/$UBU/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb && sudo apt-get update
sudo apt-get install cuda-nvcc-12-8 cuda-cudart-dev-12-8 libcublas-dev-12-8 cuda-nvml-dev-12-8
# (cuda-nvml-dev: ggml-cuda.cu includes nvml.h; without it the build stops at "nvml.h: No such file")
# Ubuntu 20.04 only: its cmake 3.16 is too old -> uv tool install cmake

# the commit verified on the bring-up machine (llama.cpp build 13063)
CUDA_HOME=/usr/local/cuda-12.8 scripts/build_llama_cpp_linux.sh 8387d233a5c1024f236c53ce6d9dea8087deb535
```

This installs `engines/llama_cpp/llama-server`. Without the argument it builds upstream master
(untested); any tag or commit works. A binary somewhere else can be used via
`OFFLINE_AI_LLAMA_SERVER_EXE=/path/to/llama-server`.

The CUDA toolkit version only has to be supported by the installed driver, which is backward
compatible. The full toolkit isn't needed.

### 3b. Models (~12 GB, needs the network once)

**Short of disk on the project volume?** Put the path of a folder on another disk in
`model_store.local` at the repo root (one line; the file is gitignored), or export
`OFFLINE_AI_MODEL_STORE`. Both downloaders then write new model files there and leave a symlink at
the usual path, so nothing else changes (`scripts/model_store.py`). Files already in place stay put.
Leave it unset on machines with room. The RunPod pod (retired) used one
because its `/workspace` was nearly full; machines 2 and 3 keep every model in place. The download commands
fetch only what is missing, so re-running them is safe.

```bash
python scripts/download_all.py --phase 1      # Qwen2.5-VL GGUF + mmproj, bge-m3, faster-whisper
python scripts/download_all.py --phase 1 --check-only
```

### 3c. Run

```bash
OFFLINE_AI_COMPONENT_MODES=vlm=real,embeddings=real,whisper=real ./start_offline_ai.sh
python scripts/verify_offline_install.py --require-models --phase 1
```

`start_offline_ai.sh` puts `engines/llama_cpp/lib/` (the CUDA 12 cuBLAS that
`build_llama_cpp_linux.sh` bundles) and the pip wheels' `nvidia/*/lib` folders on `LD_LIBRARY_PATH`.
faster-whisper's CTranslate2 4.9 loads `libcublas.so.12`, which only that bundle or the CUDA 12.8
toolkit of §3a provide (torch's wheels are CUDA 13). If transcription still fails with a CUDA error,
run it on CPU with `OFFLINE_AI_KB_WHISPER_DEVICE=cpu`.

### 3d. What was verified (RTX 2000 Ada 16 GB, 2026-12-07)

| Check | Result |
|---|---|
| Text Hub chat, real Qwen2.5-VL via `llama-server` (llama.cpp build 13063, CUDA 12.8) | streamed reply; ~31 s for the first message including model load; VRAM 7.45 GB |
| Image understanding (mmproj vision file) | shapes, colours and text in an uploaded image read correctly |
| Knowledge Base text ingest (real bge-m3, CPU) + grounded chat | answer drawn only from the uploaded document (relevance 0.77); first ingest ~4 min while bge-m3 loads from network storage |
| Knowledge Base audio ingest (real faster-whisper large-v3, GPU) | accurate timestamped transcript; ~3.8 GB VRAM |
| Ctrl+C shutdown | `llama-server` stopped, VRAM back to baseline (Ctrl+C signals the whole process group; since 2026-12-16 a SIGTERM to uvicorn alone stops it too, KI-101) |

Bring-up fixes found while running for real: the VLM download repo is
`ggml-org/Qwen2.5-VL-7B-Instruct-GGUF` (the previous `bartowski/...` id doesn't exist), and PyAV is
held below 19 (`av<19` in `requirements.txt`) because PyAV 19 breaks faster-whisper 1.2.x's audio
decoding.

## 4. Stage 2: Image Studio (ComfyUI + FLUX)

### 4a. ComfyUI and custom nodes

There's no "portable" ComfyUI for Linux. The setup script clones ComfyUI, builds its own venv
and installs the nine custom-node packs the recipes need, each **at the commit verified on the
bring-up machine** (ComfyUI 0.47.0; the list is in the script and in `docs/COMFYUI_CUSTOM_NODES.md`).
It also applies the local fixes in `scripts/patches/`: one to the XLabs IP-Adapter pack (KI-088) and,
since 2026-12-15, one to ComfyUI itself (`core/`, KI-159: a `/free` after an IP-Adapter job killed
ComfyUI's prompt worker). The PuLID-Flux pack and its patch were removed with the child face on
2026-12-12:

```bash
scripts/setup_comfyui_linux.sh          # needs git + python3.12 or uv; re-runnable
```

Run it before copying any model files into `engines/comfyui/ComfyUI/`: its `git clone` refuses a
folder that isn't empty.

| Result | Path |
|---|---|
| ComfyUI checkout | `engines/comfyui/ComfyUI/` |
| ComfyUI's venv | `engines/comfyui/venv/` (the default `COMFY_PYTHON_EXE` on Linux) |
| Node packs | `engines/comfyui/ComfyUI/custom_nodes/` |

**ReActor on the GPU (KI-153).** ReActor's onnxruntime-gpu needs CUDA 13's `libcurand.so.10`, which torch's
wheels don't bring, and it finds CUDA's libraries only on the loader path. The setup script installs the
curand wheel into ComfyUI's venv (`nvidia-curand==10.4.5.76`, verified 2026-12-15), and the app starts
ComfyUI with the venv's `site-packages/nvidia/*/lib` folders in front of `LD_LIBRARY_PATH` (its log says
"ComfyUI's loader path starts with its venv's CUDA libraries"). Without them onnxruntime falls back to the
CPU without a word: a 165-frame video face swap took 24.6 min instead of 111 s. On an existing install:

```bash
uv pip install --python engines/comfyui/venv/bin/python nvidia-curand==10.4.5.76
```

Options: `LATEST=1` takes upstream master instead of the tested commits (untested: the patch or
the recipes may break; add `UPDATE=1` to move existing clones), `COMFY_REF=<tag>` picks another
ComfyUI, and `NODES="..."` installs only some packs. The packs and the commits tested are in
`docs/COMFYUI_CUSTOM_NODES.md`.

The app starts ComfyUI itself on port 8188. If a ComfyUI already answers there (started by hand,
as the bring-up does for `--highvram` runs), the app uses that one, says so in its log, and leaves
it running when the app exits (KI-114).

To check every recipe against the installed nodes, start ComfyUI by hand the way the app does, run
the checker, then stop only that process. Download the models first (§4b): with an empty
`models/facerestore_models/`, ReActor fetches four restore models (1.36 GB) by itself as soon as its
nodes are listed or used, and the app needs only one of them (GFPGANv1.4, group `tools`). The
`ORT_DISABLE_TELEMETRY` line turns off usage reports; the app does the same when it starts ComfyUI
itself (KI-191):

```bash
R=$PWD; cd engines/comfyui/ComfyUI
CUDA_LIBS=$(ls -d "$R"/engines/comfyui/venv/lib/python3.12/site-packages/nvidia/*/lib | paste -sd:)  # KI-153
ORT_DISABLE_TELEMETRY=1 YOLO_OFFLINE=true NO_ALBUMENTATIONS_UPDATE=1 ALBUMENTATIONS_NO_TELEMETRY=1 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$R/hf_home LD_LIBRARY_PATH=$CUDA_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} \
  ../venv/bin/python -s main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch --dont-print-server \
  >> ../comfyui.log 2>&1 &
echo $! > ../comfyui.hand.pid; cd "$R"
until curl -sf http://127.0.0.1:8188/system_stats >/dev/null; do sleep 2; done   # ~10 s on a local disk
env/bin/python scripts/check_workflows.py -q   # 36 of the 37 recipes pass (below)
kill "$(cat engines/comfyui/comfyui.hand.pid)"
```

Only `tryon_mask.json` fails (its `CatVTONAutoMasker` node pack isn't installed, KI-049). That is
expected: KI-049 was closed as won't fix on 2026-12-15, and the Try-On page offers only the painted mask.
The count assumes every ComfyUI model group is on disk.

**The automatic try-on mask is not installed (KI-049, won't fix).** What was tried on machine 3
(2026-12-15), so nobody repeats it blind: `accelerate` and detectron2's eight dependencies (fvcore,
iopath, pycocotools, termcolor, tabulate, hydra-core, black, tensorboard) install cleanly into ComfyUI's
venv under its freeze, but detectron2 itself (built from source, CPU only) fails at once: torch 2.15
compiles extensions with `-std=c++20`, and gcc 9.4 (Ubuntu 20.04's) has no C++20 `<compare>`. It would
need gcc ≥ 10 (a system package) or an older torch for ComfyUI; the packages were removed again, so the
venv matches what `setup_comfyui_linux.sh` builds.

### 4b. Models (~71 GB)

Log in to Hugging Face first (below): `core` and `fill` include gated files.

```bash
env/bin/python scripts/download_comfy_models.py --list          # what's needed, what's on disk
env/bin/python scripts/download_comfy_models.py --group core --group tools        # 32.2 GB
env/bin/python scripts/download_comfy_models.py --group control --group reference --group faces  # 8.9 GB
env/bin/python scripts/download_comfy_models.py --group fill --group preproc      # 29.1 GB
env/bin/python scripts/download_comfy_models.py --group styles --group tryon      # 0.8 GB
env/bin/python scripts/download_comfy_models.py --check     # all 34 entries "OK", exit 0
```

`core` and `fill` each hold three FLUX bases: fp8, Q5_K_S and the Q4_K_M out-of-memory fallback
(KI-106). `reference` is the XLabs IP-Adapter v2 and its vision model. `preproc` is the
controlnet_aux preprocessor checkpoints (depth, HED, M-LSD, LineArt, OpenPose). Without them every
ControlNet recipe fails offline (KI-087). `faces` is the InSwapper model, InsightFace's buffalo_l
and ReActor's NSFW-check model: without that last one, offline, every face swap returns a black image
(KI-150). `tryon` is the CatVTON LoRA; `styles` is the interior style LoRA (Storyforge's five style LoRAs left with it on
2026-12-12), which lands in the app's LoRA store (`backend/products/image_studio/loras/`), where Virtual Staging's `_lora`
recipes and multi-view look for it.

The FLUX VAE (`ae.safetensors`, group `core`) and FLUX.1-Fill (group `fill`) come from gated
repos:

1. Sign in on huggingface.co.
2. Accept the license on the `black-forest-labs/FLUX.1-dev` and `black-forest-labs/FLUX.1-Fill-dev`
   pages, **and** on `boricuapab/flux1-fill-dev-fp8`. That third-party repo hosts the fp8 Fill file
   the downloader fetches, and it has its own gate.
3. Log in once on this machine with a read token. It is stored as `hf_home/token` (gitignored;
   `chmod 600` it). Delete it after the last download (§5).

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
OFFLINE_AI_COMPONENT_MODES=comfy=real,structure=real,vlm=real env/bin/python scripts/test_staging.py furnish --image ROOM
```

- **Virtual Staging needs `structure=real` too.** The structure maps are their own component and
  default to mock; with `comfy=real` alone staging, place and multiview render on real FLUX but are
  steered by mock maps (KI-108). `OFFLINE_AI_EXECUTION_MODE=real` flips both.

- **Cold start:** the first image job after the app starts waits for ComfyUI to boot. On slow
  disks that takes minutes, mostly importing torch and ReActor (KI-086).
  `start_offline_ai.sh` allows 900 s; when running the scripts directly, set
  `OFFLINE_AI_COMFY_STARTUP_TIMEOUT_S` yourself.
- **A load right after leaving a FLUX job waits for ComfyUI** (KI-157): ComfyUI frees the card only
  when the interrupted step ends, so a llama-server, whisper, XTTS or ACE-Step load waits until
  ComfyUI is idle and its VRAM has dropped, up to 30 s (`OFFLINE_AI_COMFY_FREE_WAIT_S`; `0` turns
  the wait off). The same wait applies after a finished job, while ComfyUI still holds FLUX (KI-178).
  The server log says how long it waited ("waited N s for ComfyUI to free the card").
- **A stuck ComfyUI is restarted** (KI-160): a prompt that waits in ComfyUI's queue with nothing
  running and no progress for 120 s (`OFFLINE_AI_COMFY_STALL_S`; `0` turns the check off) fails its
  job with "The image engine stopped responding. It has been restarted; please try again.", and the
  app restarts the ComfyUI it started (the log: "ComfyUI stalled: …", "restarting ComfyUI after a
  stalled prompt"). A ComfyUI you started yourself is left running: restart it by hand.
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

What has run for real so far, feature by feature, is in `docs/PROJECT_STATUS.md` §2–§3 (details in
`docs/BRINGUP_LOG.md`): Generate, Edit, sketch, style and Virtual Staging (furnish, restyle, exterior,
place, multi-view), each with its out-of-memory fallback. Real peak VRAM is 10–13 GB for most jobs and
up to 15.9 GB when ControlNets and the IP-Adapter stack on fp8. Peak RAM reached 19 GB (21 GB for a few
seconds during ComfyUI's `/free`).

## 5. Later stages (Audio / Video / Atelier)

The rest is the Phase 8 bring-up (`dev_phases/PHASE_8_HARDWARE_BRINGUP.md`). Linux notes:

- **FluxGym**: the trainer runs in FluxGym's own venv, `engines/fluxgym/env/bin/python` on Linux
  (`OFFLINE_AI_FLUXGYM_PYTHON_EXE`), not the app's `env/` (`docs/FLUXGYM_SETUP.md`).
- **Subprocesses**: on Windows, engines start without a console window. On Linux they are ordinary
  child processes. Stop the app with Ctrl+C: the signal reaches the whole process group. The shutdown
  path stops llama-server, then ComfyUI, and wipes the Knowledge Base; a SIGTERM to uvicorn alone does
  the same (KI-101, fixed 2026-12-16). After a crash, the next start stops the llama-server that was
  left running (KI-007).
- **Models** for every later stage (on machine 3 since 2026-12-15):

  ```bash
  env/bin/python scripts/download_all.py --phase 7 --dry-run   # plan + on-disk status
  env/bin/python scripts/download_all.py --phase 7             # FluxGym T5 + 2 tokenizers, XTTS-v2, ACE-Step, the invitations' CJK font
  env/bin/python scripts/download_all.py --phase 7 --packs     # + SigLIP-2, ColQwen2.5, Higgs Audio v2 (optional)
  ```

  The engines go in with the steps below (5a onwards); Higgs Audio v2 is not installed yet.
  FluxGym's checkout goes into a folder that already holds its downloaded files
  (`docs/FLUXGYM_SETUP.md` §2.1).
- **After the last download, delete the login** (`OWNER_DECISIONS.md` CS). Nothing in the app reads it, and a later
  download needs a new one:

  ```bash
  rm -f hf_home/token hf_home/stored_tokens
  ```

  Then revoke the token on huggingface.co (Settings → Access Tokens).
- **Video Studio**: Face Swap needs the VideoHelperSuite and ReActor packs, which
  `setup_comfyui_linux.sh` already installs; Style's filter looks need no model (OpenCV on the CPU;
  without ffmpeg the clip is an animated WebP, not an mp4), and its Anime look
  uses Image Studio's FLUX and ControlNet files and the chatbot's vision model. Wan2.2
  is no longer used or downloaded (2026-12-15); on a machine that has them, its three files
  (`unet/wan2.2-ti2v-5b-Q8_0.gguf`, `clip/umt5-xxl-encoder-Q8_0.gguf`, `vae/wan2.2_vae.safetensors`,
  12.9 GB, under `engines/comfyui/ComfyUI/models/`) can be deleted.

### 5a. Audio Studio: XTTS-v2 (`tts`)

Installed and checked on machine 3 (2026-12-15). Install into `env/` with the current packages as
constraints, so nothing already there can move:

```bash
export PATH=$HOME/.local/bin:$PATH
uv pip freeze --python env/bin/python > /tmp/env_pins.txt
uv pip install --python env/bin/python -c /tmp/env_pins.txt six==1.17.0 \
  "coqui-tts[codec,cuda] @ git+https://github.com/idiap/coqui-ai-TTS@7d547eed8580be4fbcd409b7f3082d1d44acbe64"
```

- Not the 0.28.0 release: with transformers ≥ 5.24 every synthesis fails with
  `'NoneType' object has no attribute 'get_seq_length'` (the KV cache now arrives as `cache`). The
  commit above is 0.28.0 plus that fix and a few English text-normalisation fixes, with the same
  dependencies. Use 0.29.0 or later from PyPI once it is out.
- `[codec,cuda]` adds torchaudio and torchcodec: with torch ≥ 2.9 coqui-tts refuses to load without
  them. torchcodec uses the system FFmpeg's shared libraries (FFmpeg 4.2 works).
- `six` is imported by coqui's text code but not declared.
- On machine 3 this added 51 packages (coqui-tts, coqui-tts-trainer, torchaudio 2.11.1, torchcodec
  1.0.0, six, librosa, numba, matplotlib, tensorboard …) and changed none.
- The licence (CPML, non-commercial) was accepted by the owner on 2026-12-15. The app sets
  `COQUI_TOS_AGREED=1` itself (`start_offline_ai.sh` and `backend/config.py`), so the first
  load never stops at coqui's licence prompt (KI-098).
- Weights: `scripts/download_all.py --phase 7` (tts-hub/XTTS-v2 into `hf_home/`).
- **Chinese speech** needs `pypinyin`, which comes with 5b. Without 5b, add `pypinyin==0.53.0` to the
  command above; until then the language list shows "Chinese (not installed)".

**Japanese speech** needs five more packages (KI-197; no other language needs them). Installed on
machine 3 on 2026-12-16: these five were added (252 MB on disk) and nothing else changed.

```bash
uv pip freeze --python env/bin/python > /tmp/env_pins.txt
uv pip install --python env/bin/python -c /tmp/env_pins.txt cutlet==0.5.2 fugashi==1.5.2 \
  jaconv==0.5.0 mojimoji==0.0.13 unidic-lite==1.0.8
```

- Licences: cutlet, jaconv and unidic-lite MIT; fugashi MIT and BSD-3-Clause; mojimoji Apache-2.0. The
  dictionary inside unidic-lite is UniDic 2.1.2 (© 2011-2017 The UniDic Consortium), free to use under
  the BSD licence, or the GPL or LGPL at your choice; its text is `LICENSE.unidic` in the package.
- Without them the app runs as before and shows "Japanese (not installed)" in the language list.

Run with `OFFLINE_AI_COMPONENT_MODES=...,tts=real`. On the RTX 2000 Ada: first load ~14 s, then about
4 s of speech per second (11.6 s of speech in ~3 s), peak 2.2 GB on the card.

### 5b. Audio Studio: ACE-Step (`music`)

Installed and checked on machine 3 (2026-12-15). ACE-Step's own requirements pin old versions
(transformers 4.50.0 and others) that would move `env/`'s packages, and the PyPI package `ace-step`
0.1.0 carries the same pins. So install what its pipeline imports under the constraints, then the
code itself from a pinned commit with `--no-deps`:

```bash
uv pip freeze --python env/bin/python > /tmp/env_pins.txt
uv pip install --python env/bin/python -c /tmp/env_pins.txt torchvision==0.29.2 diffusers==0.43.0 \
  loguru==0.7.3 py3langid==0.3.0 pypinyin==0.53.0 hangul-romanize==0.1.0 spacy==3.8.21
uv pip install --python env/bin/python --no-deps \
  "ace-step @ git+https://github.com/ace-step/ACE-Step@2571b814cadfee592e10db0daa14a629148981e9"
```

- This assumes 5a: librosa, soundfile, num2words and torchaudio come from there. Without 5a, add
  `librosa soundfile num2words torchaudio` to the first command.
- torchvision 0.29.2 is the build that matches torch 2.15.0.
- On machine 3 this added 26 packages and changed none. Japanese lyrics also need cutlet and
  fugashi, which come with Japanese speech in 5a (singing in Japanese hasn't been tried yet).
- Weights: `scripts/download_all.py --phase 7` (ACE-Step/ACE-Step-v1-3.5B into `hf_home/`); the
  pipeline finds them in the HF cache offline.

Run with `OFFLINE_AI_COMPONENT_MODES=...,music=real`. On the RTX 2000 Ada, a 30 s sung song took
26.5 s through the app, the load (~6 s) included; a 20 s instrumental took 18 s. ACE-Step holds
~8.1 GB on the card while loaded (bf16, no CPU offload), peak 8.34 GB (KI-165). Songs reach the app as
16-bit PCM WAV whatever torchaudio's backend writes (KI-053).

### 5c. FluxGym (`fluxgym`, Custom Subject training)

Installed on machine 3 (2026-12-15), in FluxGym's own venv `engines/fluxgym/env` (nothing goes into
`env/`). `engines/fluxgym/` already holds `models/clip/t5xxl_fp16.safetensors` from `download_all.py`,
so the checkout goes in place (`docs/FLUXGYM_SETUP.md` §2.1):

```bash
export PATH=$HOME/.local/bin:$PATH
cd engines/fluxgym
git init -q && git remote add origin https://github.com/cocktailpeanut/fluxgym
git fetch --depth 1 origin 0667073462fc226f2bf09c7d20b9eb99401de188 && git checkout FETCH_HEAD
mkdir sd-scripts && cd sd-scripts
git init -q && git remote add origin https://github.com/kohya-ss/sd-scripts
git fetch --depth 1 origin b8d1eb067eba32bb105984678b97f05b11452940 && git checkout FETCH_HEAD
uv venv --python 3.12 ../env
uv pip install --python ../env/bin/python -r requirements.txt     # sd-scripts' (its "-e ." needs this folder)
cd ..
uv pip install --python env/bin/python -r requirements.txt        # FluxGym's; replaces diffusers, transformers
uv pip install --python env/bin/python torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu124
uv pip check --python env/bin/python                               # "All installed packages are compatible"
mkdir -p models/unet models/vae                                    # ComfyUI's copies, linked, not copied
ln -s ../../../comfyui/ComfyUI/models/unet/flux1-dev-fp8.safetensors models/unet/
ln -s ../../../comfyui/ComfyUI/models/clip/clip_l.safetensors models/clip/
ln -s ../../../comfyui/ComfyUI/models/vae/ae.safetensors models/vae/
```

- torch 2.6.0 (cu124) is the build sd-scripts documents. FluxGym's README names the cu121 index,
  which stops at torch 2.5.1, while FluxGym's own requirements (bitsandbytes 0.51, open-clip-torch,
  optimum-quanto) need torch ≥ 2.6. The order matters: each step overrides the one before, as in
  FluxGym's README.
- The venv: Python 3.12 (FluxGym tests 3.10 and says 3.11/3.12 work), 186 packages, 8.3 GB.
- The app finds everything at its default paths (`config.FLUXGYM_*`); no environment variables needed.
- Smoke test (`docs/FLUXGYM_SETUP.md` §2.4): `env/bin/python -m accelerate.commands.launch --help`
  and, from `sd-scripts/`, `../env/bin/python flux_train_network.py --help`.

- The tokenizers: kohya loads the CLIP-L and T5 tokenizers by hub id from `hf_home/`;
  `scripts/download_all.py --phase 2` fetches them (~4 MB, KI-166).

Run with `OFFLINE_AI_COMPONENT_MODES=...,fluxgym=real` (Custom Subject → Train). On the RTX 2000 Ada: the
first step comes ~50 s after Train (latent and T5 caching), then ~5.1 s a step at 512 px; 13.9 GB on the
card while stepping, ~17 GB RAM. A 12-photo person LoRA at 4 epochs × 5 repeats (240 steps) took 21 min;
the full person preset (16 epochs × 10 repeats, 1,920 steps) would take about 2.7 h for 12 photos.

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
  exit.

## Security

The app has no login. Keep it bound to `127.0.0.1` (the default). To use it from another machine,
use an SSH tunnel (`ssh -L 8000:127.0.0.1:8000 host`). Don't bind `0.0.0.0` or put it behind a
public proxy such as a cloud provider's HTTP port forwarding.
