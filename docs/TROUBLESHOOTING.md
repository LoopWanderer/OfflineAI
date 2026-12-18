# Troubleshooting

This page lists the problems actually met while OFFLINE AI was built and set up on the bring-up machines, each with its fix.
Each row names its issue in `docs/KNOWN_ISSUES.md` (KI-nnn) or its section of `docs/INSTALL_LINUX.md`, where the full
story is. Most of them are fixed in the code; the rows say what you may still see and what to do.

If your problem isn't here, look at the logs (section 1), then search `docs/KNOWN_ISSUES.md` for the message you see.

---

## 1. Where to look first

| What | Where |
|---|---|
| The app's own log | the terminal where `./start_offline_ai.sh` runs. It says when each engine starts and stops, how long the app waited for the card, and every fallback to a smaller model |
| ComfyUI (pictures, Virtual Staging, face swap) | `engines/comfyui/comfyui.log` |
| llama-server (the chat and vision model) | `engines/llama_cpp/llama-server.log` |
| The graphics card | `nvidia-smi`: memory in use and the programs using it |
| Is the install complete? | `env/bin/python scripts/verify_offline_install.py --require-models` |

The two engine logs are never emptied: read them from the end (`tail -n 100 <log>`).

**Two ways of counting the card's memory.** `nvidia-smi` counts MiB. The documents divide MiB by 1,000 and call it GB, so
the 16 GB card holds 16.38 GB. The app's meter divides by 1,024 and shows the same card as 16.0 GB. The difference is about
2 % (KI-351).

**Stop the app with Ctrl+C** in its terminal. That stops ComfyUI and llama-server with it and frees the card. If the app
is killed any other way, an engine can stay running and hold memory (section 2).

---

## 2. The app won't start, or a product doesn't work for real

| What you see | Why | What to do |
|---|---|---|
| The app stops at once and names a component | a misspelt name in `OFFLINE_AI_COMPONENT_MODES` | use the names of `COMPONENT_MODE` in `backend/config.py` (INSTALL §2) |
| A product makes placeholder pictures, sounds or texts | its engine runs in mock mode, the default | start with `OFFLINE_AI_EXECUTION_MODE=real ./start_offline_ai.sh` (INSTALL §2) |
| Port 8000 is in use | another copy of the app is running | stop it; `ss -ltnp \| grep :8000` shows the program |
| The chat says port 8080 is taken | another program listens there; the app leaves it alone (KI-007) | stop that program |
| After a crash the card is still full | llama-server or ComfyUI kept running (KI-007, KI-114) | start the app again: it stops the llama-server it had started. A ComfyUI still on port 8188 is used as it is and left running when the app stops; stop it with `kill <pid>` (`nvidia-smi` shows the pid) |
| The first picture job waits several minutes | ComfyUI's cold start: it imports torch and its node packs (KI-086) | wait; `start_offline_ai.sh` allows 15 minutes. Scripts run on their own need `OFFLINE_AI_COMFY_STARTUP_TIMEOUT_S=900` |
| The language list shows "Japanese (not installed)" or "Chinese (not installed)" | five packages for Japanese, or `pypinyin` for Chinese, aren't in `env/` (KI-197) | install them as in INSTALL §5a |

---

## 3. The graphics card and its driver

| What you see | Why | What to do |
|---|---|---|
| `nvidia-smi` shows a CUDA version below 13.2, or `torch.cuda.is_available()` is `False` | the driver is older than the torch build in the venvs | install a 595-series driver, or install torch for an older CUDA into each venv (INSTALL §0) |
| Building llama.cpp stops at `nvml.h: No such file` | the CUDA NVML headers are missing | `sudo apt-get install cuda-nvml-dev-12-8` (INSTALL §3a) |
| CMake is too old (Ubuntu 20.04) | its cmake 3.16 can't build llama.cpp | `uv tool install cmake` (INSTALL §3a) |
| Transcription fails with a CUDA error about `libcublas.so.12` | faster-whisper needs CUDA 12's cuBLAS, which `start_offline_ai.sh` puts on the loader path | start the app with `start_offline_ai.sh`; or run transcription on the processor with `OFFLINE_AI_KB_WHISPER_DEVICE=cpu` (INSTALL §3c) |
| A video face swap takes many minutes (a 165-frame clip took 24.6 minutes instead of 111 seconds) | ReActor runs on the processor: `libcurand.so.10` is missing (KI-153) | `uv pip install --python engines/comfyui/venv/bin/python nvidia-curand==10.4.5.76` (INSTALL §4a) |
| The largest jobs run out of memory only on the owner's PC | the desktop runs on the same card and holds 0.3 to 1.5 GB of it (KI-401). The largest jobs need up to 15.94 GB (`docs/VRAM_MEASURED.md`) | log out of the desktop for long runs and work from a text console (Ctrl+Alt+F3); the acceptance run needs this too (`docs/ACCEPTANCE.md` §1) |

---

## 4. Out of memory on the card

The app handles most of these itself. What you see in its log, and when you need to act:

| What you see | What it means | What to do |
|---|---|---|
| `… Q5_K_S OOM (…) -- freeing ComfyUI VRAM and retrying on Q4_K_M` or `ComfyUI OOM on the primary workflow -- downgrading to the lighter …` in the log; Image Studio's progress line may say "Q5_K_S OOM — retrying on Q4_K_M…" | the FLUX model didn't fit, and the job runs again on the smaller Q4_K_M model (KI-106, KI-112) | nothing: the job finishes. If it happens often, something else holds part of the card: check `nvidia-smi` |
| `Warning: Ran out of memory when regular VAE decoding, retrying with tiled VAE decoding.` in ComfyUI's log | ComfyUI makes the picture in tiles instead | nothing |
| "Not enough GPU memory to finish this job, even on the smaller model. Close other programs that use the GPU and try again." | the smaller model didn't fit either (KI-110) | close what `nvidia-smi` lists besides the app, press Release VRAM, and try again |
| A chat or an Anime job fails right after a picture job because there is no room for the vision model | ComfyUI was still freeing the card. The app waits up to 30 s for it, and its log says "waited N s for ComfyUI to free the card" (KI-157, KI-178) | try again. If it happens often, give it longer: `OFFLINE_AI_COMFY_FREE_WAIT_S=60` |
| A picture with a reference image and depth or pose takes much longer than usual | the largest FLUX model with a ControlNet and the IP-Adapter is near the card's limit, so ComfyUI moves parts of it to RAM instead of failing (KI-045, open) | choose a smaller picture size |
| The acceptance report shows an "out of memory" warning on a step that passed, or fails a step for it | the suite reads every out-of-memory line a step added to the logs. When the step's own checks passed, ComfyUI or the app recovered, as in the first two rows of this table, and the line is a warning. When they failed, the line is part of that failure (KI-351, the owner's answers CN and CP) | a warning: the result is right, but the card was short of memory; look for other programs in `nvidia-smi`, or a desktop on the card (section 3). A failure: read the step's lines in the report, and its log |
| The PC slows down during picture jobs | FLUX keeps its text encoder (T5) in RAM; picture jobs used up to 21 GB of RAM on the bring-up machine | close other programs; the design assumes 64 GB of RAM (INSTALL §4c) |

---

## 5. The chat model (llama.cpp)

| What you see | Why | What to do |
|---|---|---|
| The chat or the picture reading breaks after llama.cpp was rebuilt | only one llama.cpp version was tested, commit `8387d233a5c1024f236c53ce6d9dea8087deb535` (build 13063). Without a commit, the build script takes upstream master, which wasn't tested | rebuild that commit: `CUDA_HOME=/usr/local/cuda-12.8 scripts/build_llama_cpp_linux.sh 8387d233a5c1024f236c53ce6d9dea8087deb535` (INSTALL §3a) |
| The first message takes about 30 seconds | the model loads onto the card (7.45 GB) | wait; the next messages are fast |
| "This message is too long for the model (…). Send a shorter one." | the message and the conversation so far don't fit in the model's context (KI-011) | send a shorter message, or start a new chat |
| The chat says the model isn't running | llama-server didn't start | read the end of `engines/llama_cpp/llama-server.log`. `cudaMalloc failed: out of memory` means the card was full (section 4). A missing model file: `env/bin/python scripts/download_all.py --phase 1 --check-only` |

---

## 6. ComfyUI and its node packs

| What you see | Why | What to do |
|---|---|---|
| `setup_comfyui_linux.sh` stops because `git clone` refuses a folder that isn't empty | model files were copied into `engines/comfyui/ComfyUI/` first | run the setup script first, then copy the models (INSTALL §4a) |
| Recipes fail after ComfyUI or a node pack was updated | the recipes were checked against the commits in `docs/COMFYUI_CUSTOM_NODES.md`, with two local patches applied (`scripts/patches/`: the XLabs IP-Adapter, KI-088; ComfyUI's `/free`, KI-159) | go back to the tested commits: run `scripts/setup_comfyui_linux.sh` without `LATEST=1`. Then check: 36 of 37 recipes pass `scripts/check_workflows.py` (INSTALL §4a) |
| `check_workflows.py` fails `tryon_mask.json` | its node pack isn't installed, by decision (KI-049, won't fix) | nothing: Try-On uses the painted mask |
| Without a network, a ControlNet job, a face restore or a face swap fails the first time, or a face swap gives a black picture | a node pack tries to download its models on first use (KI-087, KI-074, KI-150) | download them while there is a network: `env/bin/python scripts/download_comfy_models.py --check` must list every entry as OK (INSTALL §4b) |
| "The image engine stopped responding. It has been restarted; please try again." | ComfyUI's worker stopped; the app restarted ComfyUI (KI-160) | try again. A ComfyUI you started by hand isn't restarted for you: restart it yourself |
| ComfyUI stops running anything after a job with a reference image | the ComfyUI patch of KI-159 is missing, for instance after ComfyUI was replaced | run `scripts/setup_comfyui_linux.sh` again; it applies the patch |
| A ComfyUI started by hand is used by the app and still runs after the app stops | the app uses whatever answers on port 8188 and leaves it running (KI-114) | stop it yourself when done |

---

## 7. Downloads, gated models and the Hugging Face login

| What you see | Why | What to do |
|---|---|---|
| `Gated repo: accept the license on https://huggingface.co/… and log in: …` | the FLUX files come from repositories that require an accepted licence | with one Hugging Face account, accept the licence on `black-forest-labs/FLUX.1-dev`, `black-forest-labs/FLUX.1-Fill-dev` and `boricuapab/flux1-fill-dev-fp8`. Then log in with a read token: `HF_HOME=$PWD/hf_home env/bin/hf auth login`, and run the download again (INSTALL §4b) |
| A download stopped half way | the network dropped | run the same command again: only what is missing is fetched. `download_comfy_models.py --check` and `download_all.py --check-only` show what is on disk |
| A model counts as missing although it was downloaded | it is a link into a model store on another disk that isn't mounted (`model_store.local`) | mount that disk, or download again (INSTALL §3b) |
| The disk is full | the models take about 107 GB, and uv keeps a 20 GB download cache | `uv cache clean` frees the cache; or put new models on another disk with `model_store.local` (INSTALL §0, §3b) |
| Custom Subject training fails at once without a network, naming a tokenizer | the trainer loads two tokenizers from `hf_home/` (KI-166) | `env/bin/python scripts/download_all.py --phase 2` |
| Copying the install to another PC doubles the size of `hf_home/` | the copy followed the links | copy with `rsync -a` or `tar`, which keep links. Delete `hf_home/token` and `hf_home/stored_tokens` from the copy (INSTALL §1) |

---

## 8. Audio Studio

| What you see | Why | What to do |
|---|---|---|
| Every speech job fails with `'NoneType' object has no attribute 'get_seq_length'` | the coqui-tts 0.28.0 release doesn't work with the newer transformers in `env/` | install the commit given in INSTALL §5a, or 0.29.0 or later once it is out |
| A script that uses speech waits for an answer about a licence | coqui-tts asks to accept the Coqui Public Model License (KI-098) | the app and `start_offline_ai.sh` set `COQUI_TOS_AGREED=1`. A script run outside the app needs it in its environment |
| coqui-tts refuses to load and asks for torchaudio or torchcodec | it needs both with torch 2.9 or later | install with the `[codec,cuda]` extra (INSTALL §5a) |
| Installing ACE-Step changes packages in `env/` | its requirements pin old versions | install it as in INSTALL §5b: the other packages with the current ones as constraints, then ACE-Step with `--no-deps` |
| MP3 export or a recorded vocal fails | `ffmpeg` isn't on `PATH` | `sudo apt-get install ffmpeg` |
| Transcribing an audio file fails while decoding | PyAV 19 breaks faster-whisper | keep `av<19`, as `requirements.txt` says (INSTALL §3d) |

---

## 9. Video Studio and Custom Subject training

| What you see | Why | What to do |
|---|---|---|
| A Style clip comes out as an animated WebP instead of an MP4, or Face Swap and Upscale fail at once | `ffmpeg` and `ffprobe` aren't on `PATH` | `sudo apt-get install ffmpeg` |
| FluxGym's install ends with incompatible packages | its README names a torch index that stops at torch 2.5.1, and its requirements need 2.6 | install in the order of INSTALL §5c, with torch 2.6.0 for CUDA 12.4; `uv pip check` must say "All installed packages are compatible" |
| Training can't find its packages | the trainer runs in FluxGym's own venv, `engines/fluxgym/env`, not `env/` | install into `engines/fluxgym/env` (INSTALL §5) |

---

## 10. The acceptance suite and the tests

| What you see | Why | What to do |
|---|---|---|
| The acceptance run stops at A-01 | a network route is still there | unplug the cable and turn off Wi-Fi; for a rehearsal, `--allow-network` (`docs/ACCEPTANCE.md` §2) |
| The acceptance run stops at A-02 | the app is running, a port is in use, or more than 1 GB of the card is in use already | stop the app and whatever uses the card; for a desktop on the card, see section 3 or use `--idle-card-gb 2` for a rehearsal |
| The test suite's P0-13 fails | that test reads the real card, and another job was using it | run the tests again with the card idle |
| A verify or demo script fails while the app is running | they start their own engines, on the same ports and the same card | stop the app first (`docs/PROJECT_STATUS.md` §5) |
