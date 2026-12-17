# Offline Install — dev machine → encrypted bundle → production machine (Windows, dropped)

> **Not the guide to follow.** On 2026-12-17 the owner chose Linux as the target, and nothing will be tested on Windows. Install
> with [`INSTALL_LINUX.md`](INSTALL_LINUX.md); its §1 also says how to install without a network. This page was written for
> Windows and none of its Windows steps has ever been run. It and the `.bat` files are deleted once the eight fixes are merged
> (`OWNER_DECISIONS.md` CF). Its notes on languages (§1.2) and on reports to the makers (§3.6) also hold on Linux.

How to package **OFFLINE AI** on a networked dev machine and install it on a
production machine that **never touches the internet**. Windows-first (`.bat`
/ PowerShell), **no Docker, no Node.js/npm** — the frontend is static and the
VLM is served by `llama.cpp`.

> **Linux?** The same flow works with the `.sh` counterparts of every `.bat`
> script -- see `docs/INSTALL_LINUX.md`.

> Source of truth: `01_PROJECT_DESIGN.md` → "How to Install and Run the
> Project on the Production Computer", the "Master Download List", and
> Appendix B (code protection in transit). This document is the operational
> walkthrough of those sections plus the Task 0.12 scripts.

> **Sandbox status (read once).** These scripts and this guide were authored
> in Claude Code on web (Linux, no GPU) per `dev_phases/01_SANDBOX_WORKFLOW.md`
> §5: the download/packaging path is **dry-run-tested here** (`--dry-run`,
> `--check-only`, `verify_offline_install.py` core tier — all green in the
> sandbox), and the **real** Windows run (build the wheelhouse, download the
> weights, encrypt, install offline, boot with the cable out) happens in
> **Phase 8 — Hardware Bring-Up**. Every real-hardware step below has a row in
> `docs/DEFERRED_VERIFICATION.md` (DV-025 … DV-030).

---

## The principle — separate three things

| Thing | Built once on the dev machine | Copied to prod |
|---|---|---|
| **Python packages** | `wheelhouse\` (wheels/sdists via `pip download`) | installed offline with `--no-index` |
| **AI model weights** | one shared `hf_home\` cache + `models_gguf\`, plus ComfyUI's `engines\comfyui\ComfyUI\models\` (FLUX, ControlNets, IP-Adapter, tools) and FluxGym's `engines\fluxgym\models\` | copied as-is, never duplicated per product |
| **Code + static frontend** | this repo | copied directly |

Everything is assembled into **one encrypted 7-Zip archive** for transit, then
unpacked and installed on the offline machine.

---

## 0. Match the two machines (do this first)

The wheelhouse is **platform + Python-version + ABI specific**. Before you
build anything, decide the target and use the **same** on both machines:

- **OS/arch:** Windows 10/11 **64-bit** (production spec, `01_PROJECT_DESIGN.md`).
- **Python:** **3.11 or 3.12, 64-bit** — the *same minor version* on dev and
  prod. A 3.12 wheelhouse will not install into a 3.11 venv.
- **GPU/CUDA (Phase 2+):** the CUDA `torch` build in the wheelhouse must match
  the production driver. `torch` is already pulled in through
  `sentence-transformers` (bge-m3), so build the wheelhouse against the CUDA
  index rather than letting pip take PyPI's CPU-only Windows build.

---

## 1. Dev machine (HAS internet)

### 1.1 Install the toolchain

Download the official installers (Master Download List) and keep the `.exe`s —
they travel in the bundle so the offline machine can install them too:

- **NVIDIA GPU driver** (Game Ready or Studio `.exe`): https://www.nvidia.com/en-us/drivers/
- **Python 3.11/3.12 (Windows x64)**: https://www.python.org/downloads/windows/
- **7-Zip** (the encrypted transit archive): https://www.7-zip.org/download.html
- **llama.cpp release** (serves the VLM; GGUF + mmproj vision — build **≥ b5332**
  for Qwen2.5-VL/libmtmd): https://github.com/ggml-org/llama.cpp/releases. Take two archives of the
  same release: `llama-b<NNNN>-bin-win-cuda-12.4-x64.zip` (the program) and
  `cudart-llama-bin-win-cuda-12.4-x64.zip` (the CUDA DLLs it needs), and unpack both into
  `engines\llama_cpp\`
- **ComfyUI portable** (image/video engine; installed now, first used Phase 2):
  https://github.com/comfyanonymous/ComfyUI/releases (tested on Linux: ComfyUI 0.47.0)
- **ffmpeg** (a Windows build from https://ffmpeg.org/download.html): `ffmpeg.exe` and `ffprobe.exe`
  must be on `PATH`, on the production machine too. Video upscale and face swap, MP3 export and
  decoding a recorded vocal need them.
- **Git for Windows** (https://git-scm.com/download/win), on the dev machine only: it clones this repo
  and ComfyUI's node packs and applies the two patches.
- *(optional)* CUDA Toolkit (only to compile native extensions).

Unpack the engines into the repo so `backend/config.py` finds them:

```
engines\llama_cpp\llama-server.exe      (+ its DLLs)
engines\comfyui\                        (the portable tree)
```

ComfyUI also needs nine custom-node packs, two patches and the file `extra_model_paths.yaml`. Set them up
here, while there is a network: `docs/COMFYUI_CUSTOM_NODES.md`.

### 1.2 Build the wheelhouse

From the repo root, in `cmd.exe`:

```bat
scripts\build_wheelhouse.bat
```

It runs `py -m pip download -r requirements.txt -d wheelhouse` (after a
`pip/wheel` upgrade) and prints the file count. This way `torch` is PyPI's CPU build. That is
enough for the Text Hub and the Knowledge Base (bge-m3 runs on the CPU); XTTS-v2 and ACE-Step need the
CUDA build. To get it, run this instead of the script, with an empty `wheelhouse\` (pip would
prefer a newer CPU `torch` left there):

```bat
py -m pip download -r requirements.txt torch==2.15.0 -d wheelhouse --extra-index-url https://download.pytorch.org/whl/cu132
```

2.15.0 is the version tested on Linux; the driver must support CUDA 13.2. Don't use the `cu124` index
that the script's error text names: it stops at torch 2.6.0, so pip takes the CPU build again. Not tried on
Windows yet.

**Speech (XTTS-v2), music (ACE-Step) and LoRA training (FluxGym)** are not in `requirements.txt`, and
no one has installed them on Windows yet. The packages and versions that work on Linux are in
`docs/INSTALL_LINUX.md` §5a–5c (FluxGym also in `docs/FLUXGYM_SETUP.md` §2). For an offline machine
their wheels must be built here too. Until then, leave `tts`, `music` and `fluxgym` in mock mode.

**Japanese speech** (optional, with XTTS-v2; the five packages are listed in
`requirements.txt`): four of them have ready wheels for Windows with Python 3.12.
`unidic-lite` comes only as a source archive, which the offline machine can't
install, so build its wheel here (pure Python, no compiler needed):

```bat
py -m pip download --only-binary :all: cutlet==0.5.2 fugashi==1.5.2 jaconv==0.5.0 mojimoji==0.0.13 -d wheelhouse
py -m pip wheel --no-deps unidic-lite==1.0.8 -w wheelhouse
```

Then, on the production machine, after §3.3:

```bat
env\Scripts\python -m pip install --no-index --find-links=.\wheelhouse cutlet==0.5.2 fugashi==1.5.2 jaconv==0.5.0 mojimoji==0.0.13 unidic-lite==1.0.8
```

### 1.3 Download the model weights

The download scripts need one package: `py -m pip install huggingface_hub`.

```bat
REM preview first — no network, lists exactly what will be fetched:
python scripts\download_all.py --phase 1 --dry-run

REM then fetch for real into models_gguf\ and the shared hf_home\ cache:
python scripts\download_all.py --phase 1
```

Through **Phase 1** this fetches three models (Master Download List):

| Job | Repo | Lands in |
|---|---|---|
| VLM brain (all text + vision) | `ggml-org/Qwen2.5-VL-7B-Instruct-GGUF` — `…-Q4_K_M.gguf` **+** the `mmproj-f16` file | `models_gguf\` |
| RAG text embeddings (CPU) | `BAAI/bge-m3` | `hf_home\` |
| Transcription (STT) | `Systran/faster-whisper-large-v3` | `hf_home\` |

`--phase N` fetches the cumulative set through phase *N* (`--phase 7 --packs`
is everything this script fetches: FluxGym's T5 and two tokenizers, XTTS-v2, ACE-Step, the
font for Chinese, Japanese and Korean invitations (26 MB, into
`backend\products\atelier\wedding\fonts\`) and the optional packs). The FLUX image stack is **not** fetched here (its
`--phase 2` entries are placeholders the script skips): the ComfyUI model files,
including the gated FLUX.1-dev and FLUX.1-Fill-dev, come from
`python scripts\download_comfy_models.py` (`--list` to see every file and its
group, `--group core --group fill ...` to fetch, `--check` to verify).

**GATED repos (Phase 2+: `FLUX.1-dev`, `FLUX.1-Fill-dev`).** A one-time setup
is required before they can be fetched — the script prints these steps and
`--dry-run` shows which repos are gated:

1. Create a free account + a **read token**: https://huggingface.co/settings/tokens
2. Open each gated model page and click **"Agree and access repository"** to
   accept its license. Do the same on `boricuapab/flux1-fill-dev-fp8`: the fp8
   Fill file comes from there, and it has its own gate.
3. Log in once so the token is cached. The scripts look for it in the project's
   `hf_home\`, so from the repo root: `set HF_HOME=%CD%\hf_home`, then
   `hf auth login`. Or set `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN`.

Without **both** the accepted license and a valid token, a gated fetch fails
with 401/403. *(The three Phase-1 models above are **not** gated.)*

Verify what landed on disk any time:

```bat
python scripts\download_all.py --phase 1 --check-only
```

It lists each expected file, its size, and PASS/FAIL. (Expected sizes are
approximate; the real values are confirmed in Phase 8, DV-025.)

### 1.4 Assemble the bundle

Collect into one staging folder (exclude the dev venv — prod builds its own):

```
offline_ai\
├─ backend\  frontend\  scripts\  docs\  *.md  requirements.txt  start_offline_ai.bat
├─ wheelhouse\           (from 1.2)
├─ hf_home\              (from 1.3 — the shared model cache)
├─ models_gguf\          (from 1.3 — the VLM GGUFs)
├─ engines\              (from 1.1 — llama.cpp + ComfyUI portable)
└─ installers\           (from 1.1 — NVIDIA driver .exe, python-*.exe, 7-Zip, ffmpeg)
```

Do **not** include `env\` (rebuilt on prod), `session_tmp\`, `training_runs\`, ComfyUI's
`input\` and `output\` folders, or `backend\knowledge_base\store\*` (runtime-only; wiped on every
start/stop). Delete the Hugging Face login from the staged `hf_home\` (`token` and `stored_tokens`):
the offline machine needs no login, and the bundle shouldn't carry a credential.

### 1.5 Encrypt for transit (Appendix B)

Pack the whole staging folder into a single **7-Zip AES-256** archive with
**filename encryption on** (`-mhe=on`) so even the file list is hidden:

```bat
7z a -t7z -mhe=on -mx=5 -p offline_ai_bundle.7z offline_ai\
```

`-p` prompts for a password (or append it: `-pYOURPASSWORD`). **Send the
password by a separate channel** from the archive (Appendix B). Optionally
PyArmor-obfuscate the shipped Python at rest — note the honest limit: local
Python must be decryptable to run, so this defeats casual inspection only.

---

## 2. Transfer

Copy `offline_ai_bundle.7z` to the production machine (USB/courier). If a
courier carries the drive, the password travels **separately** (a call, a
different message) — never on the same medium as the archive.

---

## 3. Production machine (NO internet)

### 3.1 Install the driver and Python

From `installers\` (keep the machine offline for the whole procedure):

1. **NVIDIA driver** — run the Game Ready/Studio `.exe`, reboot. Confirm with
   `nvidia-smi` (shows the 16GB card).
2. **Python 3.11/3.12 x64** — run `python-*.exe`, **tick "Add python.exe to
   PATH"**, and match the minor version the wheelhouse was built with (§0).
   Confirm with `py --version`.
3. **7-Zip** — install it to unpack the archive.
4. **ffmpeg** — copy it over and add its `bin` folder to `PATH` (§1.1).

### 3.2 Decrypt and unpack

```bat
7z x offline_ai_bundle.7z
```

Enter the password (from the separate channel). You now have the `offline_ai\`
tree. Unpack **ComfyUI portable** into `engines\comfyui\` if you kept it
zipped, and copy in its `custom_nodes` / `models` (Phase 2+).

### 3.3 Install the Python environment — offline

From the repo root:

```bat
scripts\install_offline.bat
```

It creates `env\`, then runs
`pip install --no-index --find-links=.\wheelhouse -r requirements.txt`
(no network by design), sets the offline switches
(`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HOME`), and runs the
verifier `scripts\verify_offline_install.py`, which imports the whole app
graph (ending in `import backend.main`) and reports PASS/FAIL.

Verify the model weights are in place too:

```bat
python scripts\verify_offline_install.py --require-models --phase 1
```

If `pip install` fails with "no matching distribution", the wheelhouse was
built for a different Python minor version or architecture — rebuild it on a
matching dev machine (§0, §1.2).

### 3.4 Place the caches (if not already unpacked in-tree)

`hf_home\` and `models_gguf\` should already sit at the repo root from the
unpack. `start_offline_ai.bat` points `HF_HOME` at `.\hf_home` and the app
reads the GGUFs from `.\models_gguf` — no per-product copies.

### 3.5 Final smoke test — **network disconnected**

1. **Physically disconnect** the network (pull the cable / disable Wi-Fi).
2. Launch the app:
   ```bat
   start_offline_ai.bat
   ```
   It activates `env\`, sets the offline switches, starts `uvicorn` on
   `http://127.0.0.1:8000`, and opens the browser.
3. Confirm the **six-tile dashboard** renders and the **VRAM/RAM meters** are
   live (top bar).
4. Open a product, run one action, watch the VRAM meter rise then return to
   baseline after **Release VRAM** — proving the VLM lazy-loads via
   `llama.cpp` and unloads, all with no network. The launcher starts every
   engine in **mock** mode; for this step run `set OFFLINE_AI_EXECUTION_MODE=real`
   (or `set OFFLINE_AI_COMPONENT_MODES=vlm=real,embeddings=real,whisper=real`)
   in the same `cmd` window before `start_offline_ai.bat`. *(Full functional checklist:
   `docs/VERIFY_PHASE0.md`, Task 0.14.)*
   For pictures, also run `set OFFLINE_AI_COMFY_STARTUP_TIMEOUT_S=900` there: ComfyUI's first start can
   take minutes (KI-086), and the `.bat`, unlike the Linux script, keeps the default of 180 s.

If every step passes with the cable out, the offline install is complete.

### 3.6 What Windows itself may report

The app and its engines are told to report nothing (`config.NO_REPORTING_ENV`,
KI-191). One library can't be told on Windows: onnxruntime, used for face swaps
and speech recognition. Its Windows builds (checked: 1.32.0) open no connection
themselves. They hand usage events to Windows, and Windows may pass them on to
Microsoft with its own diagnostic data. Without a network nothing leaves. On a
machine that is sometimes online, turn it down: *Settings → Privacy & security →
Diagnostics & feedback → Send optional diagnostic data: Off* (Windows 10:
*Settings → Privacy → Diagnostics & feedback → Required diagnostic data*).

---

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `pip install` → "No matching distribution found" | Wheelhouse built for a different Python minor / OS / arch. Rebuild on a machine matching prod (§0). |
| The language list says "Japanese (not installed)" | The five packages for Japanese speech are missing. See §1.2. |
| Gated fetch → 401/403 (`GatedRepoError`) | License not accepted or not logged in. See §1.3 (accept on the page **and** `hf auth login`). |
| `download_all.py` → "none of the candidate filenames exist" | The published `mmproj` filename differs from the candidates. Check the model page and add the real name to the `repo_candidates` list (Phase 8, DV-026). |
| App tries to reach the network at runtime | An offline switch isn't set. `start_offline_ai.bat` and `install_offline.bat` both set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HOME` and the switches against usage reports (`ORT_DISABLE_TELEMETRY=1` and three more, KI-191); `backend/config.py` sets them at import too. On Windows see also §3.6. |
| VLM won't load / vision errors | `llama-server.exe` too old — use a llama.cpp build **≥ b5332** with Qwen2.5-VL/libmtmd support (DV-009). |
| Transcription fails with a CUDA or cuBLAS error | faster-whisper needs CUDA 12's cuBLAS DLL, which torch's CUDA 13 wheels don't bring. Run it on the CPU: `set OFFLINE_AI_KB_WHISPER_DEVICE=cpu` before `start_offline_ai.bat` (not tried on Windows yet). |
| "ComfyUI did not become ready within 180s" | ComfyUI's first start is slow: `set OFFLINE_AI_COMFY_STARTUP_TIMEOUT_S=900` (§3.5). |
| `env\` activation fails in `start_offline_ai.bat` | Run `scripts\install_offline.bat` first to create `env\` (DV-001). |

---

## Quick reference — the Task 0.12 pieces

| File | Machine | Does |
|---|---|---|
| `scripts\build_wheelhouse.bat` | dev (online) | `pip download -r requirements.txt -d wheelhouse` |
| `scripts\download_all.py` | dev (online) | fetch models → `models_gguf\` + `hf_home\` (`--phase N`, `--dry-run`, `--check-only`) |
| `scripts\install_offline.bat` | prod (offline) | venv + `pip install --no-index` + offline env + verify |
| `scripts\verify_offline_install.py` | prod (offline) | import/app-boot + model-file checks (called by `install_offline.bat`) |
| `start_offline_ai.bat` | prod (offline) | day-to-day launcher (Task 0.2) |
