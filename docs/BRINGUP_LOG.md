# Bring-Up Log

A dated record of what was done on real hardware, what broke, and how it was fixed. Newest stage
last. For where things stand now, read `docs/PROJECT_STATUS.md`. For open defects, read
`docs/KNOWN_ISSUES.md`.

Machine for every entry up to the "Second machine set up" entry (2026-12-11): RunPod container (Ubuntu 20.04, x86_64) with an NVIDIA RTX 2000 Ada
16 GB (70 W), driver 595 / CUDA 13.2. The container's RAM limit is **29.5 GB** (cgroup); `free`
shows the host's 251 GB, which the container can't use. `/workspace` is persistent network
storage (slow for many small files). Everything outside `/workspace` is wiped when the pod
restarts. The design target is Windows with 64 GB RAM, so RAM-heavy steps need watching here.
From that entry on, entries name their machine; the second one is described there.

---

## 2026-12-07 — Full code review (read-only)

Five area reviews (Text Hub + KB, Image/Comfy, Audio, Video, Atelier) plus a core review
(config, Model Manager, session, main, packaging). Key claims were re-checked against the code.
Every finding is in `docs/KNOWN_ISSUES.md`. One draft finding was retracted after checking: the
idle sweeper does **not** unload models under long jobs, because products refresh the idle clock
from their progress callbacks (`_touch_*_idle()`).

## 2026-12-07 — Stage 0: whole UI in mock mode on Linux

- System Python is 3.8, which can't import the app (`list[str]` annotations etc.). Created
  `env/` with a uv-managed Python 3.12: `uv venv -p 3.12 env`, then
  `uv pip install -r requirements.txt huggingface_hub`.
- Added the Linux launchers: `start_offline_ai.sh`, `scripts/install_offline.sh` and
  `scripts/build_wheelhouse.sh` (mirrors of the `.bat` files).
- Test suite: **1,686 passed, 6 failed**. All 6 failures are KI-020: ffprobe reports animated WebP
  as one frame. This is pre-existing and also fails in the sandbox.
- Tip: running pytest on `/workspace` is very slow (network FS). Copy the repo to local disk
  (`/tmp/...`) to run the suite.

## 2026-12-07 — Stage 1: real Text Hub + Knowledge Base

- **Fix KI-081:** `OFFLINE_AI_EXECUTION_MODE=real` was ignored because every `COMPONENT_MODE`
  was hardcoded to `"mock"`. `backend/config.py` `_resolve_component_modes()` now applies it and
  also accepts per-engine overrides: `OFFLINE_AI_COMPONENT_MODES=vlm=real,embeddings=real`.
  Typos raise at startup. Tests are in `tests/test_config.py`.
- **llama.cpp:** upstream has no Linux CUDA binaries, so `scripts/build_llama_cpp_linux.sh` builds
  from source. Two problems had to be solved first:
  - Ubuntu 20.04's cmake 3.16 is too old, so cmake came from pip.
  - nvcc wasn't installed. Added NVIDIA's ubuntu2004 apt repo (cuda-keyring) and installed
    `cuda-nvcc-12-8 cuda-cudart-dev-12-8 libcublas-dev-12-8`.

  The build is llama.cpp **build 13063**. The binary's name is now platform-aware
  (`llama-server` vs `llama-server.exe`, or set `OFFLINE_AI_LLAMA_SERVER_EXE`).
- **Pod-restart safety:** `/usr/local/cuda-12.8` lives on the wiped root disk. The build script
  now copies `libcudart`/`libcublas`/`libcublasLt` into `engines/llama_cpp/lib/`, and
  `start_offline_ai.sh` puts that folder on `LD_LIBRARY_PATH`.
- **Fix KI-082:** the VLM repo `bartowski/Qwen2.5-VL-7B-Instruct-GGUF` returned 401 because it
  doesn't exist. Switched to `ggml-org/Qwen2.5-VL-7B-Instruct-GGUF`. Its mmproj is published as
  `mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf` and saved locally as
  `Qwen2.5-VL-7B-Instruct-mmproj-f16.gguf`.
- **Fix KI-083:** PyAV 19 breaks faster-whisper 1.2.x (`metadata_errors` TypeError), so every
  transcription failed. Pinned `av<19`. PyAV 16, 17 and 18 were each tested and work.
- **Fix KI-084:** some download and verify tests assumed empty model caches. They now point the
  caches at a temp folder.
- **Results** (launched with `OFFLINE_AI_COMPONENT_MODES=vlm=real,embeddings=real,whisper=real ./start_offline_ai.sh`):

  | Check | Result |
  |---|---|
  | Text Hub chat (Qwen2.5-VL-7B Q4_K_M) | streamed; first message 31 s including model load; 7.45 GB VRAM |
  | Image question (mmproj vision) | shapes, colours and printed text read correctly |
  | KB text ingest (bge-m3 on CPU) + grounded answer | correct, answer from the document only, relevance 0.77; first ingest ~4 min (bge-m3 loading from network storage) |
  | KB audio ingest (faster-whisper large-v3, GPU) | accurate timestamped transcript; 3.8 GB VRAM |
  | Ctrl+C shutdown | llama-server stopped, VRAM back to 2 MiB |

- Committed and pushed as **`93b3e6e`** (branch `linux-support`, since merged into `main`; IDs are after the 2026-12-08 authorship rewrite).

## 2026-12-07 — Stage 2: Image Studio on real ComfyUI (in progress)

- **Config:** `COMFY_PYTHON_EXE` defaults to `engines/comfyui/venv/bin/python` on Linux.
  Windows keeps `python_embeded\python.exe`.
- **`scripts/setup_comfyui_linux.sh`** (new) does three things:
  - clones ComfyUI to `engines/comfyui/ComfyUI`;
  - creates its venv at `engines/comfyui/venv` (Python 3.12, torch **2.15.0+cu132**, ComfyUI
    **0.47.0**);
  - installs ten custom-node packs and creates the model folders.

  Every pack imports without errors. The real `/object_info` lists **1,606 node types**. The only
  node type a recipe needs that is missing is `CatVTONAutoMasker` (KI-049).
- **`scripts/download_comfy_models.py`** (new) maps every model filename the recipes use to its
  published source, folder and license (`docs/MODEL_SOURCES.md`). It has 15 entries; 13 are
  downloaded and size-checked. The ControlNet Union Pro 2.0 fp8 file was verified byte-exact
  against the published size.
- **Waiting on the user:** `vae/ae.safetensors` and `unet/flux1-fill-dev-fp8.safetensors` come from
  gated Black Forest Labs / derived repos. They need a Hugging Face login that has accepted the
  FLUX.1-dev and FLUX.1-Fill-dev licenses. Every Flux recipe needs `ae.safetensors`, so text-to-image
  can't run until it's downloaded.
- **Driver round-trip (real ComfyUI):** `OFFLINE_AI_COMPONENT_MODES=comfy=real python scripts/test_comfy_driver.py`
  passed:
  - the Model Manager started ComfyUI headless;
  - `trivial.json` ran with live WebSocket events (start → cached → executing → executed → done);
  - the result image was fetched (384×256);
  - `release_all()` + `shutdown()` stopped the process, and VRAM went back to baseline.

  This covers DV-071, DV-072 and DV-076 (nodes load offline, `HF_HUB_OFFLINE=1`).
- **Cold start is slow (KI-086).** The whole run took 10 m 46 s, almost all of it ComfyUI starting
  from the network volume. ReActor imports in 50–113 s, PuLID in 30–60 s. The config default
  startup timeout (180 s) is too short here, so `start_offline_ai.sh` now defaults
  `OFFLINE_AI_COMFY_STARTUP_TIMEOUT_S` to 900.
- ComfyUI detects 15,949 MB VRAM and 29,564 MB RAM (the cgroup limit). It pins about 13 GB of
  host RAM for async weight offload ("Enabled pinned memory 13179"), which counts against that
  limit.
- **Timing breakdown** of one driver round-trip:

  | Step | Time |
  |---|---|
  | ComfyUI start | 626 s |
  | Run `trivial.json` | 1.6 s |
  | `release_all()` | 79 s (lazy `import torch` in the app process for `empty_cache`, from network storage) |
  | Shutdown | 0.3 s |

  `import torch` alone takes 83 s from `/workspace`, even when warm. The network volume caches
  little.
- **Static recipe check against the real ComfyUI.** New `scripts/check_workflows.py` validates
  every recipe against the live `/object_info`: node types, required inputs, link types, and
  allowed values including model filenames. The first run passed 6 of 46 recipes. Fixed in the
  repo:
  - **KI-044**, IP-Adapter: 8 recipes rewired to XLabs `LoadFluxIPAdapter` → `ApplyFluxIPAdapter`
    (`ip_scale`), and 5 service call sites now inject `ip_scale`.
  - **KI-072**, BiRefNet: the inputs were renamed (`model`/`images`, plus the required `device`),
    and the model folder is `models/BiRefNet/`, which is case-sensitive on Linux.
  - **KI-073**, names: `M-LSDPreprocessor`, and Union types `canny/lineart/anime_lineart/mlsd` and
    `hed/pidi/scribble/ted`.
  - **KI-074**, ReActor's first-use downloads: the RetinaFace detector and InsightFace `buffalo_l`
    are now pre-fetched. `RealESRGAN_x2plus.pth` (2× upscale) is added from the official GitHub
    release. The downloader gained direct-URL and zip support.

  After the fixes, every remaining error is a missing model file except `CatVTONAutoMasker`
  (KI-049). The missing files are the gated `ae.safetensors` and Fill, Fill Q5_K_S, the Wan files,
  and the style/CatVTON LoRAs.
- **Code fixes committed and pushed as `9a756c1`.** Tests: 1,633 passed, plus 3 new checker
  tests. The two video test files, which hold the 6 known KI-020 failures, were deselected.
- **Base-independent Edit tools on real models.** All ran in one process after a single ComfyUI
  start (535 s cold). Synthetic 512×512 input:

  | Tool | Result | Time | Real VRAM (meter) | Resident |
  |---|---|---|---|---|
  | removebg (BiRefNet) | RGBA PNG, alpha 0–255 | 88 s (first load) | 1.40 GB | `image_removebg` only |
  | upscale 2× (Real-ESRGAN x2plus) | 1024×1024 | 3.3 s | ≤ 1.40 GB | `image_upscale` only |
  | upscale 4× (Real-ESRGAN x4plus) | 2048×2048 | 5.5 s | 0.62 GB | `image_upscale` only |
  | facerestore (GFPGAN 1.4 via ReActor) | 512×512 | 9.9 s | 0.78 GB | `image_facerestore` only |

  The Flux base never loaded, confirming the "a plain upscale never pulls the 11 GB base" rule. The
  run surfaced two issues:
  - ReActor downloaded `parsing_parsenet.pth` from GitHub on first use. It's now in the downloader
    (KI-074).
  - Every result also stays in `ComfyUI/output/`, which confirms KI-003.
- **Faster ComfyUI start (RunPod only).** Copying `engines/comfyui/venv` to local disk takes
  about 16 min once per pod start (tar pipe, 15 GB). After that, a cold `import torch` takes 14 s
  instead of 83 s. A full driver round-trip using the copy (`OFFLINE_AI_COMFY_PYTHON_EXE` set to
  the copy's python) took 97 s to start ComfyUI instead of 626 s, with ReActor importing in 8 s
  and PuLID in 3 s. New helper: `scripts/localize_comfyui_venv.sh`.
  `release_all()` still takes ~70 s the first time, because the app process imports torch from
  `/workspace/OfflineAI/env` for `torch.cuda.empty_cache()`.

## 2026-12-08 — repository moved

- `origin` is now `https://github.com/LoopWanderer/OfflineAI` (public). The old remote URL had a
  GitHub token embedded in it; the new URL has none. Push with a credential helper or `gh auth login`.
- Before the move, the full history was scanned for GitHub, Hugging Face, OpenAI and AWS token
  patterns and private keys: none found.

## 2026-12-08 — Stage 2: first real FLUX runs (Generate + Edit)

The owner logged in to Hugging Face (`hf_home/token`) and accepted the FLUX.1-dev, FLUX.1-Fill-dev
and `boricuapab/flux1-fill-dev-fp8` licenses. The last one is a third-party repo with its own gate;
the install guide now lists it. `ae.safetensors` and `flux1-fill-dev-fp8.safetensors` downloaded.

All runs: `OFFLINE_AI_COMPONENT_MODES=comfy=real`, ComfyUI's venv on local disk
(`/tmp/oa-local`, ~100 s start), input = the t2i fox render (1024²). VRAM is `nvidia-smi` sampled
every 3 s; RAM is the cgroup's `total_rss` (all processes).

| Run | Result | Real peak VRAM | Peak RAM |
|---|---|---|---|
| t2i, fp8 | ✅ photographic 1024² image. Job 257 s: 56 s sampling (25 steps × 2.4 s) + model load from `/workspace` + ~50 s first-step init | 12.1 GB | 5.9 GB |
| i2i, fp8, denoise 0.6 | ✅ composition kept, visible changes | 12.2 GB | ≤ 14.0 GB |
| reference (IP-Adapter + depth CN), 1024² | ❌ → ✅ after two fixes (below). Subject and pose carried over; washed-out, grainy look (KI-089) | 15.4 GB | 19.1 GB |
| reference + canny | ⚠️ test harness gave up at 600 s (KI-090); `pose` not run | — | — |
| oom-fallback (reference + depth, 1536²) | ✅ image, but fp8 did **not** OOM, so the Q5_K_S fallback never fired (KI-091) | 15.7 GB | 19.1 GB |
| inpaint, Fill fp8 | ✅ prompted balloon inside the mask, rest unchanged | ≤ 13.2 GB | ≤ 17.3 GB |
| outpaint right | ✅ 1024→1424 px, coherent; faint seam near the new edge | ≤ 13.2 GB | |
| replacebg (BiRefNet + Fill) | ✅ subject kept, sunset-beach background | ≤ 13.2 GB | |
| removebg / upscale 2×, 4× / facerestore | ✅ again, each with the Fill base unloaded first | ≤ 1 GB own model | |

The edit matrix (7 jobs, one ComfyUI start) took 901 s.

**Fixes found by running for real**
- **KI-087:** `comfyui_controlnet_aux` fetches its preprocessor checkpoints from Hugging Face on
  first use, and the app runs ComfyUI with `HF_HUB_OFFLINE=1`, so every ControlNet recipe failed.
  `download_comfy_models.py --group preproc` now pre-fetches the eight files into
  `custom_nodes/comfyui_controlnet_aux/ckpts/`.
- **KI-088:** x-flux-comfyui's IP-Adapter replaces FLUX's double blocks with a class that rejects the
  `attn_mask` argument ComfyUI 0.47 passes. Fixed with a small local patch
  (`scripts/patches/x-flux-comfyui-attn-mask.patch`) that `setup_comfyui_linux.sh` now applies to
  any pack with a matching patch file.

**Not yet run:** canny/pose reference, the forced Q5_K_S fallback, outpaint in other directions,
and everything after `replacebg` in the Task 8.3 order (`PROJECT_STATUS.md` §6).

## 2026-12-08 — Docs review against the code

A read-only check that the docs match the repo, the disk and git at `aa24fc9`.

- **Test suite:** 1,690 passed, 6 failed (all KI-020), in 48 min from a `/tmp` copy. That matches
  what the docs claim.
- **Models on disk:** all 27 entries of `download_comfy_models.py --list` are present and
  size-checked, including the gated `ae.safetensors` and Fill fp8.
- **Stale statuses fixed:** KI-044, KI-070 and DV-095 still said a weighted run "needs
  `ae.safetensors`"; KI-087/KI-088 now cite commit `aa24fc9`. In `PROJECT_STATUS.md`, the run
  command's label now matches the engines it switches on.
- **New KI-092:** `lip_sync`, `dance_pose`, `acting_ser` and `acting_fer` aren't keys of
  `COMPONENT_MODE`, so `OFFLINE_AI_COMPONENT_MODES` rejects them. Added to the engine table.
- `PROJECT_STATUS.md` now carries the ledger tally (17 pass / 6 partial / 252 pending of 275).
  `scripts/README.md` gained the Phase 8 bring-up scripts.

## 2026-12-08 — Eight known issues fixed (no GPU needed)

One commit per issue on `main`, each with a regression test that failed before the fix.

| KI | Commit | Fix |
|---|---|---|
| KI-092 | `b558e2a` | `lip_sync`, `dance_pose`, `acting_ser`, `acting_fer` added to `COMPONENT_MODE`, so `OFFLINE_AI_COMPONENT_MODES` can switch each on its own. |
| KI-060 | `7e84c02` | **Partly fixed.** Dance Coach's limb lag is converted with the resampled step instead of `1/fps`, so clips of equal duration at different fps are right. Clips of different durations are still wrong: both signals are resampled over normalized time. That needs an owner decision (see the KI-060 row). |
| KI-031 | `f96b6b1` | KB filenames: stem and extension sanitized separately (`отчёт.pdf` → `file.pdf`), so ingest finds an ingestor. |
| KI-020 | `80258f8` | Video upscale/face swap: GIF/WebP/APNG detected by magic bytes and probed with Pillow; the real upscale path also extracts their frames with Pillow. ffprobe 4.2 reads animated WebP (and APNG) as 1 frame, and ffmpeg can't decode animated WebP. New KI-093: the real face swap's `VHS_LoadVideo` rejects `.webp`/`.png`. |
| KI-080 | `d6eb359` | `pydub` and `soundfile` added to `requirements.txt` and installed in `env/`; every active line pinned `~=` to the `env/` version (`~=0.Y.Z` for 0.x packages). |
| KI-010 | `de1db6b` | Text Hub persona switch clears only the chat turns and rolling summary (`SessionStore.clear_chat()`); essay/novel jobs and their drafts survive. A `chat_epoch` guard discards a summary planned before the clear. |
| KI-030 | `a0e9c44` | KB: an ingest whose document was deleted or the KB cleared mid-ingest is discarded. The manifest check and the index insert are atomic under the KB lock (embedding stays outside it), and no folders are recreated. |
| KI-032 | `558ee2b` | KB grounding with a visual pack on: blended hits keep the bge-m3 `cosine` apart from the fused rank `score`, and the floor uses the cosine. Visual-pack hits pass only next to a cosine-passing hit from the same document. |

- **Test suite:** 1,729 passed, 0 failed, in 45 min from a `/tmp` copy at `558ee2b` (was 1,690
  passed, 6 failed). New warning: pydub imports the deprecated stdlib `audioop` (removed in
  Python 3.13; the app targets 3.11/3.12).
- **Installing into `env/`:** `python3 -m pip install --user uv` fails here: the system Python 3.8
  has no pip, and Debian disables `ensurepip`. What worked: a throwaway venv from the uv-managed
  Python 3.12 (`/workspace/.uv-python/cpython-3.12.16-linux-x86_64-gnu/bin/python3.12 -m venv
  <dir>`), `pip install uv` into it, then `<dir>/bin/uv pip install --python env/bin/python pydub
  soundfile` (pydub 0.25.1, soundfile 0.14.0). Recorded in `PROJECT_STATUS.md` §5.
- With pydub installed and ffmpeg on PATH, Storyforge's `mp3_available()` is now true on this
  machine, so narration also offers MP3 here.
- **Still open from this batch:** KI-060 (owner decision), KI-093 (real-only, needs a ComfyUI run),
  and the KI-032 follow-up (a visual-pack floor calibrated on the real models, so an image found
  only by look can ground a chat).

## 2026-12-08 — KI-060 finished: Dance Coach lag on a seconds grid

Owner decision: the limb lag is the absolute offset of the user's motion. Fixed in `8eb78c5`.

- **Before:** both end-effector signals were stretched to a common length before the
  cross-correlation, so when the clips differed in length a start offset read as a tempo change.
  Against a 4 s reference, a 0.5 s late start read 0.17 s for a 4.5 s attempt and 0.68 s for a 3 s
  one, and a dancer in time with a 3 s clip got a phantom 0.37 s lag (above the 0.12 s threshold
  for mentioning it in feedback).
- **Now:** each signal is resampled at its own fps onto one grid in seconds, measured from its
  clip's first frame (step: the finer clip's frame time). Each candidate lag compares only the
  stretch both clips cover. Clips of equal length and fps get exactly the same signals as before,
  so the demo's planted-lag results don't change.
- **Tests:** a new parametrized test in `tests/test_dance_coach.py` (5 cases, all fail on the old
  code). The Dance Coach, Atelier and Acting Coach test files pass; the full suite wasn't rerun.
- **New KI-094:** an attempt shorter than the reference that starts late still reads low (0.42 s
  for a 3 s attempt 0.5 s late, 0.75 s for 1.0 s late). Each lag's score is a plain sum over the
  overlap, which shrinks as the lag grows in that case. A per-overlap Pearson score was tried: it is
  exact on non-periodic motion, but on the repeating demo moves it picks a shift one period away
  (about ±1.2 s), even for good attempts. It needs a design choice, so it's recorded rather than
  fixed.

## 2026-12-08 — KI-094 fixed: Dance Coach lag scored by Pearson over the overlap

Owner decision: Pearson with a minimum overlap and a smallest-shift preference. Fixed in `2414d4a`.

- **Scoring:** each candidate lag is scored by the Pearson correlation over the stretch both clips
  cover, so a stretch that shrinks with the lag no longer drags the estimate toward zero. Against a
  4 s reference, a 3 s attempt 1.0 s late now reads 1.0 s (was 0.75 s), and a 2 s attempt 0.5 s
  late reads 0.5 s (was 0.33 s).
- **Minimum overlap** (`DANCE_LAG_MIN_OVERLAP`, 0.5 of the shorter clip): without it, short noisy
  clips picked an edge lag where two samples correlate perfectly (1.6 s clips, true 0.3 s, read
  -1.42 s). It only binds for clips under about 3 s, given the 1.5 s search window.
- **Smallest shift** (`DANCE_LAG_PEAK_MARGIN`, 0.05): of the correlation peaks within 0.05 of the
  best, the smallest shift wins. On the demo's repeating moves the copy one repeat away scores up to
  0.016 higher (legs) and 0.039 (torso), so 0.02 would have had little slack. With the margin at 0
  the demo tests flag phantom ±1.12 s lags.
- **Also fixed:** a bug in `8eb78c5`. A 3 s attempt of a move repeating every second, in time
  against a 4 s reference, read -1.0 s.
- **Checked offline:** 55 cases (smooth and repeating motion, different lengths and fps, early and
  late starts) at pose noise 0, 0.03 and 0.08: every lag within 0.05 s. The demo's flagged limbs are
  unchanged. Tests: 9 new cases in `tests/test_dance_coach.py`; the Dance Coach, Atelier and Acting
  Coach test files pass (89). The full suite wasn't rerun.

## 2026-12-08 — Scope update, part 1: features removed (branch `scope-update-2026-12`)

Owner decision: the project is a personal side project used only by the owner, and these features
are no longer wanted. No real-hardware work in this entry; everything was checked in mock mode.

- **Removed:** Image Studio's rPPG heart-rate mode; Video Studio's user-facing Generate mode
  (`POST /api/video_studio/generate` now 404s); Atelier's PPT Maker, Dance Coach and Acting Coach;
  Wedding's Keepsakes tab (XTTS + MuseTalk talking photo); Storyforge's short-clip output
  (`POST /video`).
- **Kept on purpose:** Video Studio's Wan render core (`service._run_generate_job`, `render.py`,
  `recipes.py`, `workflows/wan_*.json`). Style runs on it through the V2V recipe, and the staging
  sweep uses the I2V recipe. Tests that exercised Wan exclusivity, the ETA, caps and the download
  route through `/generate` now go through `/style`. The `ppt-*` CSS classes stay too: Wedding's
  forms use them.
- **Config:** `COMPONENT_MODE` lost `rppg`, `lip_sync`, `dance_pose`, `acting_ser`, `acting_fer`
  (so `OFFLINE_AI_COMPONENT_MODES=rppg=real` is now rejected as unknown). `MODEL_TABLE` lost
  `rppg`, `dance_pose`, `acting_emotion`, `lip_sync` and `slides` (23 rows remain).
- **Requirements:** dropped `python-pptx` (PPT Maker), `soundfile` (Acting Coach), `scipy` and
  `matplotlib` (rPPG). No remaining code imports them. They are still installed in `env/`, which is
  harmless.
- **Verify scripts renumbered:** `verify_phase4.py` 13 → 8 checks, `verify_phase6.py` 11 → 8 (the
  journey is now Language Teacher → Storyforge → Wedding; Release VRAM warms the GPU with a Wedding
  plan, whose VLM stays resident), `verify_phase7.py` 13 → 9 (Face Swap → Upscale → Style →
  exclusivity via Style → sweep). `docs/VERIFY_PHASE4/6/7.md` match.
- **Ledger and issues:** 26 ledger rows marked `➖ retired` (DV-171…175, 218…222, 232…234,
  239…248, 251, 252, 258); KI-060/061/062/063/066/094 retired, KI-092 noted.
- **Tests:** all three verify scripts pass in mock mode; the affected test files pass. Full-suite
  result: see §5 of `docs/PROJECT_STATUS.md`.

## 2026-12-08 — Scope update, part 2: Text Hub (KB switch, attached files, two personas)

Owner request. Mock mode only (no real-hardware work in this entry).

- **Full suite after part 1 (the removals):** 1,586 passed, 0 failed, in 11 min, on a copy of the
  venv on local disk (`/tmp/oa-env`).
- **Knowledge Base behind a switch.** The Chatbot and the Essay Writer ground on the KB only when the
  request's `use_kb` is on (the page's "Use Knowledge Base" checkbox, unchecked by default;
  `config.TEXT_HUB_KB_DEFAULT_ON`). Translation and the Novel Writer no longer call `kb_client` at
  all: translation's per-chunk glossary grounding and the novel's premise/scene grounding were
  removed, with `TRANSLATE_/NOVEL_KB_GROUNDING_BUDGET_TOKENS` and their responses' `sources`.
- **Attached files.** New `backend/products/text_hub/attachments.py` and
  `GET/POST/DELETE /api/text_hub/attachments/{chat|essay}[/{id}]`. Files are parsed once on upload
  (the KB's PDF/DOCX parsers, plain-text formats decoded), held in the session (wiped on leaving
  Text Hub), and excerpted into every chat turn (budget 4000 tokens) and every essay call (2000):
  whole when they fit, else the best-matching passages. The estimate counts each CJK character as a
  token, so a Chinese or Japanese file cannot overflow the 16k context. The mock VLM recognises the
  excerpt frame and tags its reply `[read the attached files]`; the chat sends an
  `{"attachments": [...]}` SSE event and the page shows a "read:" chip row.
- **Personas:** Artist and Musician (16 in all). The Musician gives song lyrics but must say its
  recall is unreliable and quote pasted/attached lyrics exactly; the page says the same.
- **Tests:** new `tests/test_text_hub_attachments.py` (31). Updated `test_personas`, `test_text_hub`,
  `test_kb_client` (the no-toggle UI test became a switch test), `test_translate`, `test_writers`,
  `test_longform`. `verify_phase1.py` 13/13 (P1-02 counts 16 personas; P1-08 now also checks that
  the switch off keeps the answer model-only). `demo_kb_grounding.py`, `demo_translate.py`,
  `demo_essay.py` updated and passing. `demo_text_hub.py` already failed before this work (KI-095).
- **Browser check:** headless Chrome over the DevTools protocol against a local server on
  `127.0.0.1`: 16 persona chips, both switches off, attach → chip → chat "read:" chip → remove, a bad
  file shows the 422 reason, an essay with an attached file shows "read: notes.txt"; no console
  errors.
- **Ledger:** DV-049 and DV-050 (translation glossary) retired; DV-051 keeps only its no-glossary
  half; DV-276…DV-278 added (real model reads attached files; Artist/Musician in character; lyric
  honesty).

## 2026-12-08 — Scope update, part 3: Image Studio Enhance

Owner request. Mock mode only.

- **New mode: Enhance** (`POST /api/image_studio/enhance`, the 10th Image Studio mode button). The
  chain: fix exposure and colour → denoise → sharpen (all CPU, `image_studio/enhance.py`), then the
  optional AI detail pass (Generate's `generate_i2i.json` on the fp8 base at denoise 0.1–0.45,
  ≤ 1024 px), optional face restore (Edit's GFPGAN recipe) and the upscale (Edit's Real-ESRGAN recipe)
  to 1×/2×/4× the original. Each model step loads alone through `_acquire_edit_models`; with the
  optional steps off at 1× nothing loads. Phone photos are turned upright from EXIF first; the final
  size is never smaller than the input (inputs above 6000 px are the exception).
- **Page:** a form (exposure/colour switch, noise reduction, size, sharpen, face restore, AI detail
  with strength and an optional description), a before/after slider, a line listing what was
  applied, and "Enhance again" on the result.
- **Settings:** `IMAGE_STUDIO_ENHANCE_*` in `backend/config.py` §15c-2, and a banner line.
- **Tests:** new `tests/test_image_enhance.py` (14: the CPU maths for real, option clamping, the size
  rules, EXIF, the CPU-only job, the default 2× job, the full chain loading one model at a time, bad
  requests, a readable failure, the page). `test_image_studio.py` lists the new mode.
- **Ledger:** DV-279 (Enhance on real engines). Tally refreshed in `PROJECT_STATUS.md` §2 (279 rows).
- **Full suite after part 2 (Text Hub):** 1,623 passed, 0 failed, in 11 min.

## 2026-12-08 — Scope update, part 4: Virtual Staging look-around tour

Owner request ("like Google Maps' Street View: 2D images the user feels as 3D"; the owner chose
"panorama or one photo" and "link rooms"). Mock mode only.

- **One 360 image per room:** `POST /api/image_studio/staging/lookaround` and
  `virtual_staging/lookaround.py`. A photo is projected at its lens (request, else EXIF, else 26 mm)
  and FLUX.1-Fill fp8 paints the rest on a 1536×768 canvas; a phone panorama is mapped as a
  cylinder (coverage given or guessed from the aspect) and Fill adds ceiling, floor and any missing
  angle; a 2:1 image is used as it is. A seam pass repaints where the ends meet. Optional staging
  (photo: before expanding; panorama: the whole 360 after). Real-ESRGAN to 4096×2048, then the real
  pixels are re-projected and pasted back. Each model loads alone.
- **Tour and viewer:** new `frontend/js/lookaround_viewer.js` (three.js r128 sphere, drag/zoom/keys,
  arrows, fade, flat fallback without WebGL). The tour editor under the staging pane: rooms, names,
  start room and direction, "Add arrow where I'm looking" (+ the way back), download a room's 360,
  **Export tour** as one offline HTML file (three.js and the viewer inlined). The multiview note
  now points to the tour.
- **Tests:** new `tests/test_lookaround.py` (17: kind detection, coverage guess, lens → FOV, EXIF,
  photo projection unmirrored and in front, panorama wrap, masks/roll/paste-back, plan validation,
  four job chains with the model order, bad requests, a readable failure, the page).
- **Browser checks:** headless Chrome over CDP with SwiftShader WebGL against a local server on
  `127.0.0.1`: two rooms built, arrows placed, drag, walking through an arrow, no console errors;
  an exported tour opened from `file://` made no network requests, showed the room menu, walked
  between rooms, and escaped a room named `Bed </script> room`. Two layout bugs found and fixed on
  the way (the viewer stretched by the grid row; the exported page's container collapsed).
- **Ledger:** DV-280 (one photo → 360 quality), DV-281 (phone panorama; staging a whole 360), DV-282
  (viewer and export on real devices). Tally 282 rows.
- **Full suite on this commit (9f47c60):** 1,654 passed, 0 failed, in 10 min.

## 2026-12-08 — Scope update, part 5: Video Upscale "Enhance too" option

Owner request ("add video enhance option for Video upscale"). Mock mode only.

- **Option:** `POST /api/video_studio/upscale` takes an optional `enhance` (`auto_fix`, `denoise`
  off/light/strong, `sharpen`, `face_restore`). The pane has an "Enhance too" checkbox that opens
  the settings. Before each frame is upscaled: one exposure/colour correction measured over up to 12
  sample frames and applied to all (no flicker), OpenCV multi-frame denoise (3-frame window,
  mirrored at the ends), sharpen, and optionally GFPGAN per frame (Image Studio's recipe; the key
  loads beside Real-ESRGAN, still no base model). Everything off = a plain upscale.
- **Shared code:** Image Studio's `enhance.py` gained `measure_fix` / `apply_fix` (its `auto_fix`
  now uses them) and `enhance_frames`.
- **Bug found and fixed (also in Image Studio's Enhance, commit 487d4cd):** the levels step
  collapsed a channel with a very narrow histogram toward black (a fixed 0.05 floor on the span),
  so a flat or foggy frame came out darker and greyer, with amplified noise specks. Found by
  driving the pane in headless Chrome with a solid-colour clip. The stretch now fades out for
  spans under 0.15. Regression test in `test_image_enhance.py`.
- **Tests:** `tests/test_video_upscale.py` §8 (12: one correction for the clip, why per-frame
  fixes would flicker, temporal denoise and its short-clip fallback, option clamping, an enhanced
  job's steps and brightness, no-enhance unchanged, GFPGAN beside Real-ESRGAN with no base, a bad
  denoise level, the reused recipe, the page). `verify_phase7.py` P7-03 now also runs an Enhance
  job: PASS 9/9.
- **Browser check:** headless Chrome against a local server on `127.0.0.1`: the checkbox opens the
  settings, the slider label updates, the job completes and the notes list the steps (face restore
  marked as skipped in the sandbox), no console errors.
- **Ledger:** DV-283 (real footage: flicker, denoise speed at 1280 px, GFPGAN per frame). Tally
  283 rows.
- **Full suite on 74deab6:** 1,666 passed, 1 failed: `test_verify_phase7.py::test_all_jobs_covered`
  looks for "one 2x upscale job completed" in the P7-03 report, which the new wording had dropped.
  Fixed in the next commit (the phrase is back, and the test now also checks the Enhance job);
  `test_verify_phase7.py` 9 passed.

## 2026-12-08 — Scope update, part 6: Atelier Brand Designer and Clothes Designer

Owner request ("add a logo/brand designer for products and clothes designer … upload the full body
shot and give options for each piece of clothes such as neck, sleeve … then try the new clothes on
the person"). Mock mode only. No new model: both reuse engines other products already load, one at
a time, each under its own product scope (`atelier_brand_designer`, `atelier_clothes_designer`).

- **Brand Designer** (`backend/products/atelier/brand_designer/`, `config.py` §15n-2): `POST /concept`
  (VLM: name ideas, taglines, a 5-colour palette with roles, a font pairing, a voice, logo ideas;
  schema-checked, retried) → `POST /logos` (Flux via the shared `generate_t2i.json`, 1–4 text-free
  marks in five styles; monogram asks for one letter) → `POST /kit` (Pillow, no model: transparent
  mark, horizontal/stacked lockups with the name in a real font, app icon, avatar, palette, business
  card, brand sheet, optional product mockup, `brand.json`, a zip). Fonts are looked up in
  `brand_designer/fonts/` then the system folders; none are committed (OFL names listed in its README).
- **Clothes Designer** (`backend/products/atelier/clothes_designer/`, `config.py` §15n-3):
  `POST /analyze` (VLM reads the photo for styling only; the prompt forbids comments on weight,
  looks, age, ethnicity or gender) → `POST /design` (per-piece options for top, bottom, dress and
  outerwear, plus cut/occasion/style; Flux draws 1–3 variants per piece) → `POST /tryon` (BiRefNet
  body outline once, then CatVTON on FLUX.1-Fill per piece in the order bottom/dress → top →
  outerwear, each output the next input, then Real-ESRGAN 2×). The outline mask is the default
  because Image Studio's automatic masker can't run on real hardware (KI-049); "auto" falls back to
  the outline with a note. Image Studio's try-on pass is now a public helper,
  `image_studio.service.run_tryon_pass`.
- **Shared:** `atelier/design_jobs.py` (the two designers' background jobs in the session store,
  data-URL decoding with a 30 MB cap, "one engine at a time" within a sub-module, colour names).
  `config.BRAND_MODULE_ID` / `CLOTHES_MODULE_ID` added. The picker lists five sub-modules.
- **Frontend:** two cards and views in `atelier.html`, `atelier_brand_designer.js`,
  `atelier_clothes_designer.js`. Found on the way: the `.hub-primary` button class, already used by the
  existing Atelier views (15 places in the page, 3 in the Language Teacher and Storyforge scripts),
  had no CSS, so those buttons rendered as plain browser buttons; it now has the same look as
  `.hub-submit`.
- **Tests:** new `tests/test_atelier_brand_designer.py` (30) and `tests/test_atelier_clothes_designer.py`
  (34); `test_atelier.py` expects the five ids. `verify_phase6.py` gained
  P6-09 (brand: concept → 4 marks with the VLM swapped for Flux → a 12-file kit with no model) and
  P6-10 (switch from Brand Designer, log-verified unload + wipe; analysis → top + bottom → try-on in
  order bottom, top with outline masks, engines removebg → inpaint → upscale; leaving wipes it). They
  run after P6-07 and before the P6-08 budget check: PASS 10/10, every scenario's peak 14.50 GB.
- **Browser check:** headless Chrome against a local server on `127.0.0.1`: brand flow concept → 4
  candidates → kit (11 files without a product photo, zip link), clothes flow photo → suggestions →
  apply → three pieces × 2 variants → try-on with 6 step images; no console errors before or after
  the `.hub-primary` fix.
- **Ledger:** DV-284…DV-286 (brand: real concepts, text-free Flux marks, the kit's fonts and print on
  Windows), DV-287…DV-289 (clothes: real photo analysis and its neutrality, garment designs that
  match the options, the real layered try-on with the outline mask). Tally 289 rows.
- **Full suite before the commit** (a fresh copy on local disk): 1,734 passed, 0 failed, in 12 min.
  Its one warning from the new code (Pillow's deprecated `getdata` in the mock stylist) was then
  replaced with a numpy mean; `test_atelier_clothes_designer.py` reran clean (34 passed).

## 2026-12-09 — Scope update merged into `main`

The owner asked to push, open a PR, merge it and remove the branch. `scope-update-2026-12` (7 commits,
`e367cec`…`69d65a6`, plus this docs commit) was pushed, opened as
<https://github.com/LoopWanderer/OfflineAI/pull/1>, merged with a merge commit (no squash, so each
step's commit stays) and the branch deleted on GitHub and locally. `main` had no commits of its own
since the branch started, so the merge had no conflicts. The full suite (1,734 passed) ran on the
same tree before the merge. No real-engine check was run; DV-276…DV-289 stay pending.

## 2026-12-09 — Real check of the merged code; CatVTON LoRA downloaded

The owner restarted the server on the merged `main` with
`OFFLINE_AI_COMPONENT_MODES=vlm=real,embeddings=real,whisper=real,comfy=real` (and the localized
ComfyUI venv). The API showed the new routes and none of the removed ones; the Atelier picker lists
five sub-modules.

- **CatVTON LoRA (KI-096):** `tryon.json` loads `catvton-flux-lora.safetensors`, but `models/loras/`
  was empty and no downloader fetched it, so every real try-on would have been refused. New
  `download_comfy_models.py` entry `catvton_lora` (group `tryon`): `xiaozaa/catvton-flux-lora-alpha`
  `pytorch_lora_weights.safetensors` (717 MB, CC BY-NC-SA 2.0, not gated), renamed. Checked: 684
  tensors, `transformer.` diffusers keys over 19 double and 38 single blocks, width 3072, rank 128;
  the running ComfyUI lists it under `LoraLoaderModelOnly`. No real try-on has been run yet.
- **Brand Designer on real engines** (through the app's API): concept on Qwen2.5-VL in 42 s (one
  brief, no retry, sensible output); 2 logo marks on FLUX fp8 in 406 s, of which ~290 s was
  ComfyUI's first start plus the fp8 load and ~105 s sampling (~4.4 s/step at 1024², batch 2); polled
  peak VRAM 15.79 GB; kit in 3.4 s with DejaVu fonts. Both marks are text-free. DV-284 and DV-285 are
  now partial.
- **Bug found (KI-097):** the kit's transparent cut-out of the mark eats pale fills inside the mark
  (it keys by colour across the whole image), so the dark lockup and app icon show the background
  through them. Not fixed yet.
- **Missing ComfyUI files downloaded** (same day, ~22 GB, all through new `download_comfy_models.py`
  entries): `fill_q5ks` (`flux1-fill-dev-Q5_K_S.gguf` from `YarvixPA/FLUX.1-Fill-dev-GGUF`; the repo
  first named in `config.MODEL_TABLE`, `QuantStack/FLUX.1-Fill-dev-GGUF`, does not exist and is
  corrected), the Wan2.2 TI2V-5B trio (`wan_ti2v_q8` renamed to the recipes' lowercase name,
  `umt5_q8`, `wan_vae`), and PuLID's two models for KI-071: `antelopev2` (the zip the PuLID README
  names; it has its own `antelopev2/` folder, so a new `unzip_root` option extracts it into
  `models/insightface/models/`) and `eva02_clip_l` (a new `hf_cache` option puts it in the HF cache
  that ComfyUI runs with offline; checked that `hf_hub_download` resolves it with
  `HF_HUB_OFFLINE=1`). `scripts/check_workflows.py` against the running ComfyUI: **39/45** recipes
  pass (was 32/45). Still failing: the four Storyforge illustration recipes (style LoRAs, none chosen
  yet), `multiview_lora.json` (`interior_style.safetensors`, none chosen) and `tryon_mask.json`
  (KI-049, node pack). None of the newly downloaded models has run a real job yet.

## 2026-12-09 — Every remaining model downloaded, to the container disk

The owner asked for all Stage 3–5 models, the five Storyforge style LoRAs, the interior style LoRA
and the CatVTON node pack with its human-parsing models. They also set a rule for this machine: the
`/workspace` network volume (128 GB) is at ~112 GB, so new models go to the container disk (100 GB,
~35 GB used), while every other machine keeps the current folder layout.

- **Model store** (`scripts/model_store.py`, new): with a store configured (`model_store.local` at
  the repo root, gitignored, or `OFFLINE_AI_MODEL_STORE`), both downloaders write a new file, or a
  whole HF cache repo folder, under the store at the same relative path, and put a symlink at the
  usual path. Downloads are staged on the store's disk too. Existing files stay where they are. Off
  by default. Here it is `/home/kasm-user/oa-models`. A pod restart wipes it; the dangling links read
  as missing and a re-run fetches them again (`PROJECT_STATUS.md` §5).
- **`download_all.py`** (KI-085 fixed): a new `repo_files` kind (exact files to exact paths) and
  `ignore_patterns`. New entries: `fluxgym_t5` (phase 2), `triposr` + `triposr_dino` (4), `xtts`,
  `rvc_assets`, `music` (5); the packs gained `colqwen_base`, `higgs`, `higgs_tokenizer`.
  `MAX_KNOWN_PHASE` is 7. Real runs now skip the two Flux scaffold entries, which would have pulled
  whole bf16 repos (~50 GB) on any `--phase ≥ 2` run.
- **`download_comfy_models.py`**: group `styles` (five Storyforge LoRAs into `models/loras/`, and
  `interior_style` into the app's LoRA store with a sidecar), and five `tryon` entries for CatVTON's
  DensePose (+2 configs) and SCHP ATR/LIP in the HF cache. Choices: XLabs realism and anime (comfy
  converted), alvdansen `flux_film_foto` (cinematic), Canopus Pixar 3D, Shakker-Labs Vector Journey,
  `SedatAl/Interior-Flux-Lora` (no license on its card). Triggers went into `config.STORYFORGE_STYLES`.
- **Downloaded:** all 22 entries (11 per downloader), 46.4 GB, in about 10 minutes. Every integrity check passes. Two repos
  had been renamed on the Hub (ACE-Step → `ACE-Music/…`, Higgs → `bosonai/higgs-tts-2-3b-base`); they
  were fetched under the ids the code uses, which the Hub redirects. XTTS-v2 comes from
  `tts-hub/XTTS-v2`, the repo coqui-tts 0.28 resolves `xtts_v2` to.
- **Offline check:** every new HF repo resolves with `HF_HUB_OFFLINE=1` through the symlinks
  (ACE-Step's four sub-folders, XTTS files, TripoSR, the DINO config, CatVTON's partial snapshot,
  Higgs, SigLIP, ColQwen + base). Found on the way: huggingface_hub 1.x refuses an offline
  `snapshot_download()` of a snapshot missing any file. Higgs had been fetched without its demo
  media, and its tokenizer loader uses `snapshot_download`, so both Higgs repos are now fetched whole.
- **CatVTON pack (KI-049):** the official `Zheng-Chong/CatVTON` GitHub repo is gone (404).
  `pzc163/Comfyui-CatVTON` (its modified official node) is cloned at `6ffd4a4` as
  `custom_nodes/Comfyui-CatVTON.disabled`. It is not enabled because SCHP's InPlaceABN JIT-compiles a
  CUDA extension on import, DensePose needs detectron2, and its nodes (`LoadAutoMasker` →
  `AutoMasker`, 768×1024 crop) don't match `tryon_mask.json`. KI-049 lists the steps.
- **Bug found (KI-099, fixed):** ComfyUI never saw the app's LoRA store. No `extra_model_paths.yaml`
  had been written, so every store LoRA (trained/uploaded subjects, staging style LoRAs) would have
  been refused. `setup_comfyui_linux.sh` writes it now, and it is written here. ComfyUI's own
  `folder_paths` lists all seven LoRAs with it, but the running ComfyUI needs a restart to read it.
  `subject_train.lora_path` / `list_loras` now accept symlinked LoRAs and skip dangling ones.
- **Found (KI-098, open):** coqui-tts asks on stdin to accept the CPML on every `xtts_v2` load unless
  told it was accepted; in the server that would fail the first real XTTS load.
- **`check_workflows.py`** against the running ComfyUI: **43/45** (was 39/45). The four Storyforge
  illustration recipes pass. Still failing: `multiview_lora.json` (until ComfyUI restarts) and
  `tryon_mask.json` (KI-049).
- **Tests:** full suite on `main` plus these changes: **1,752 passed, 0 failed** in 12 min (venv copy on
  local disk). New: `tests/test_model_store.py`, `tests/test_download_comfy_models.py`, and new cases in
  `test_download_all.py` / `test_subject_train.py`.
- No real job was run with any of the new models.
- **Follow-up, same day:** `download_all.py --check-only` and `--dry-run` still counted the two Flux
  scaffold entries and reported them MISSING, while a real run skips them, and so did
  `verify_offline_install.py --require-models` at phase ≥ 2. All integrity checks now go through
  `download_all.checked_models()` and list the placeholders as `[SKIP]`. With that, `download_all.py
  --phase 7 --packs --check-only` and `download_comfy_models.py --check` both pass (exit 0): nothing is
  left to download. New test `test_check_only_does_not_fail_on_scaffold_entries`; the affected test
  files pass (93).

## 2026-12-09 — Dev mode: edits show up in the running app

The owner asked for code and config edits to show up in the app as soon as they are made.
`./start_offline_ai.sh --dev` now does that; a normal start is unchanged.

- **Backend:** `--dev` sets `OFFLINE_AI_DEV_RELOAD=1` and runs uvicorn with `--reload --reload-dir
  backend` (only `*.py`, so the app's own writes under `backend/`, such as LoRA sidecars, never trigger a
  restart) and `--timeout-graceful-shutdown 5`. Checked first: inotify events do fire on the MooseFS
  mount for local writes, and workflow JSON is read per job, so it needs no restart.
- **Pages** (`backend/dev_mode.py`, `backend/dev_mode_client.js`): in dev mode the frontend is served
  by `DevStaticFiles`, which inlines a small poller into every HTML page and sends
  `Cache-Control: no-cache`. The poller reads `GET /api/dev/state` (boot id + fingerprints of the
  frontend files; kept out of the access log) every second: a new boot id or a changed HTML/JS file
  reloads the page, a CSS-only change swaps the stylesheets.
- **Engines across a restart:** before, a reload would have killed ComfyUI (a cold start takes minutes)
  and orphaned llama-server on port 8080. Now the dev-mode shutdown
  (`dev_mode.on_reload_shutdown`) cancels any training run and calls the new
  `ModelManager.release_engine_processes()`: ComfyUI frees its models but keeps running, llama-server
  stops. `ComfyUIManager` records the spawned process in `config.COMFY_PID_FILE`; the next worker
  adopts it only if that pid runs exactly the command line it would spawn now (psutil), and otherwise
  stops it and starts a fresh one. First version called `release_all()`; its CUDA cache clear imports
  torch, which from `env/` on the network volume made every reload wait ~27 s for the old worker to
  exit. Process exit frees the worker's own VRAM anyway, so the reload path no longer does that.
- **Checked live** (scratch copy on port 8010, mock engines, the network-volume venv): the old worker
  exits 0.3 s after a save and the new one answers at 13–15 s (importing the app from `env/` takes
  ~10 s here vs 3 s from a local copy, KI-100). In headless Chrome on Image Studio: a CSS edit was
  swapped in after 1.0 s without a reload, a JS edit reloaded the page after 0.5 s, a backend edit
  reloaded it after 13.4 s. ComfyUI adoption across two separate worker processes with a stand-in
  ComfyUI server: the second adopted the same pid without spawning, and stopping it removed the pid
  file. SIGINT to the process group (Ctrl+C) stopped everything. The owner's running app was not
  touched.
- **Found (KI-101, open):** a normal shutdown never stops llama-server, so stopping uvicorn by SIGTERM
  alone leaves it holding VRAM and port 8080.
- **Tests:** new `tests/test_dev_mode.py` (17) and two cases in `test_model_manager.py`. Full suite
  (local-disk copy): **1,772 passed, 0 failed** in 12 min.

## 2026-12-09 — Stage 2: the Generate checks finished (canny, pose, OOM fallback, IP strength)

The owner's app was stopped first (with their OK) so the smoke scripts had the GPU and port 8188 to
themselves. All runs: `OFFLINE_AI_COMPONENT_MODES=comfy=real`, ComfyUI's venv on local disk
(`/tmp/oa-local`), one process at a time, seed 20261209. VRAM is `nvidia-smi` memory.used sampled
every 2 s; RAM is the cgroup's `total_rss` (all processes). GB = MiB ÷ 1000, as in the 2026-12-08
table. Photos: three real Ubuntu wallpapers from `/usr/share/backgrounds` (a yellow shuffleboard
puck, a suspension bridge, a forest), plus a t2i render of a person for the pose check.

**Script changes (KI-090 fixed).** `scripts/test_generate.py` and `scripts/test_edit.py` take
`--timeout S` (default 1800 s). `test_generate.py` also gained `--seed`, `--size WxH`, `--prompt`,
`--image P [P ...]` (one run per photo), `--ip-weight W [W ...]` (one run per IP-Adapter strength,
back to back with the models kept loaded; the strength is set on
`config.IMAGE_STUDIO_GEN_DEFAULT_IP_WEIGHT` before each request, which the service reads per request),
`--out DIR` (save the results), `--verbose` (backend log lines with timestamps), a `reference-all`
plan, and a line saying whether the oom-fallback run's fallback fired. After the 2048² run (below),
`--timeout` in both scripts also raises the driver's 600 s per-prompt limit
(`config.COMFY_EXECUTION_TIMEOUT_S`) for the script's own run. New `tests/test_smoke_scripts.py`.

| Run | Result | Job time | Real peak VRAM | Peak RAM |
|---|---|---|---|---|
| t2i, man in a red t-shirt, "white photo studio" | ⚠️ right pose, but the whole frame is soft (FLUX.1-dev on a plain white background, KI-102) | 291 s (cold) | 12.13 GB | 13.8 GB |
| t2i, same prompt and seed in a city park | ✅ sharp; the pose input below | 316 s (cold) | 12.13 GB | 13.7 GB |
| reference + **canny**, bridge photo, IP 0.85 | ✅ follows the edges: planks, rails, posts, cables and vanishing point sit on the computed canny map. Sky/hillside grainy and washed out (KI-089) | 430 s (cold) | 15.45 GB | 10.5 GB |
| reference + **pose**, park photo, IP 0.85 | ✅ OpenPose finds the same skeleton in the result: 18/18 joints within 1–22 px, mean 10 px at 1024². Background smeared, red shirt turned yellow (KI-089) | 467 s (cold) | 15.77 GB | 10.4 GB |
| reference, IP strength sweep: 3 photos × 0.85 / 0.7 / 0.55 / 0.4, control none | see the KI-089 finding below | 381 s first, then 221–251 s each | 15.25 GB | 11.3 GB |
| reference, fine sweep: 3 photos × 0.65 / 0.6 | ✅ 0.65 clean on all three photos and still carries the forest's backlight and framing; at 0.6 the reference fades further. Compared side by side with the first sweep on one contact sheet (6 strengths × 3 photos; not kept in the repo) | 442 s first (fresh ComfyUI), then 81–86 s each | 15.25 GB | 12.0 GB |
| oom-fallback (reference + depth, 1536²) with `--highvram` | ✅ **fallback fired**: genuine `torch.OutOfMemoryError` in KSampler on fp8 → `generate_ref_q5ks.json`; `variant=fallback`, `base=Q5_K_S`. Image follows the depth structure, KI-089 grain | 918 s (fp8 load + OOM 328 s, Q5_K_S 539 s at 8.5 s/step) | fp8 15.74 GB at the OOM; Q5_K_S 15.93 GB | 9.8 GB |
| oom-fallback (reference + depth) at 2048², default flags | ⚠️ **no OOM**: dynamic VRAM staged fp8 (11,350 MB) and the ControlNet and sampled at 14.5 s/step. The driver's 600 s per-prompt limit cut the job off at step 21/25 (new KI-103), so there is no image | cut off 600 s after the prompt was sent | 14.70 GB | 17.4 GB |

Findings:

- **IP-Adapter strength (KI-089).** Same seed and prompt, control none, three photos × six strengths
  (0.85, 0.7, 0.65, 0.6, 0.55, 0.4). Every image was looked at, side by side. 0.85 smears and
  desaturates all three. 0.7 is clean on the bridge and the forest but still smears the puck photo.
  **0.65 is the highest strength that is clean on all three.** What it carries over is loose: the
  forest photo's backlight and a canopy framing the top of the frame; rounded pale objects in the
  foreground of the puck photo's result; for the bridge photo almost nothing (0.7 down to 0.4 look
  alike). At 0.6 and below the reference fades until the result is close to plain text-to-image.
  No strength brings back a specific object: the yellow puck never appears.
  With the owner's OK, `IMAGE_STUDIO_GEN_DEFAULT_IP_WEIGHT` is now **0.65** (was 0.85; regression
  test in `tests/test_image_studio.py`). `IMAGE_STUDIO_STYLE_IP_WEIGHT` (0.85),
  `IMAGE_STUDIO_PLACE_IP_WEIGHT` (0.9) and Storyforge's `illustrate_*ip_q5ks.json` (0.75) probably
  have the same problem; they are noted in KI-089 and not changed.
- **Why the IP-Adapter output degrades (KI-089), checked before blaming the strength:** the
  checkpoint is XLabs `flux-ip-adapter` **v1** (4 image tokens; projection 768 → 16384), and both its
  state dicts load strictly. `clip_vision_l.safetensors` is `openai/clip-vit-large-patch14`, as XLabs
  specifies; the vision tower and projection load with no missing keys, and the node uses x-flux's
  `FluxClipViT` path (no "old vit clip" fallback in any run). Its embeddings match a standard PIL
  preprocessing of the same photos (cosine 0.999). The patched double block and the IP term follow
  XLabs' reference implementation, and at ≤ 0.55 the same patched model renders clean images. So
  nothing in our install is broken: the v1 adapter itself is weak when sampled by ComfyUI's KSampler
  at cfg 1.0. The pack ships its own `XlabsSampler` with true CFG (`true_gs`,
  `timestep_to_start_cfg`), and XLabs published a v2 adapter (`XLabs-AI/flux-ip-adapter-v2`);
  neither is tried yet.
- **The fp8 → Q5_K_S fallback fired for real (DV-079).** Under ComfyUI 0.47's default *dynamic
  VRAM* (on by default on NVIDIA), weights that don't fit are streamed instead of raising an OOM:
  1536² peaked at 15.7 GB with no OOM on 2026-12-08, and today 2048² sampled at 14.5 s/step with a
  peak of only 14.70 GB, no OOM through 21 of 25 steps. So size alone does not provoke the
  fallback. `OFFLINE_AI_COMFY_EXTRA_ARGS=--highvram` turns dynamic VRAM off and makes ComfyUI load
  every model fully ("Set vram state to: HIGH_VRAM"). With it, the oom-fallback run
  (reference + depth, 1536², bridge photo) went:
  - fp8 FLUX (12,262 MB) and the depth ControlNet (2,042 MB) loaded fully; the VAE encode already
    needed ComfyUI's tiled retry.
  - 15:57:42.067: `torch.OutOfMemoryError` in KSampler ("Allocation on device 0 would exceed allowed
    memory"; cudaMallocAsync, no per-process cap set), real peak 15.74 GB. ComfyUI: "Got an OOM,
    unloading all loaded models."
  - The driver classified it as `ComfyOutOfMemoryError` and logged the downgrade to
    `generate_ref_q5ks.json`; the service unloaded the product (POST `/free` at .222) and acquired
    `image_control` before submitting the Q5_K_S workflow at .849.
  - **fp8 was freed before Q5_K_S loaded:** nvidia-smi 13,466 MiB at 15:57:43 → 154 MiB at
    15:57:45 → 2,298 MiB at 15:57:57 (Q5_K_S loading through `UnetLoaderGGUF`, T5 on the CPU).
  - Q5_K_S sampled at 8.5 s/step and peaked at 15.93 GB at the final VAE decode, where
    cudaMallocAsync "recovered from an allocation failure by trimming the pool".
  - Result: 1536², `meta.variant = "fallback"`, `meta.base = "Q5_K_S"`, `downgraded = True`; the
    image follows the depth structure (with the KI-089 grain, still at 0.85 then).
  `--highvram` is a test lever, not a recommended setting: in normal use the fallback is unlikely to
  fire at all (KI-091).
- **FLUX.1-dev blurs plain white backgrounds (new KI-102).** The first person render ("white photo
  studio") was soft all over. The pipeline was not at fault: same recipe, load path and code as the
  sharp 12-08 fox, and the same prompt and seed in a park came out sharp (Laplacian variance 427 vs
  1.8). The Brand Designer logos rendered on 2026-12-09 score 1.5–1.6 on the same measure, so plain
  white backgrounds in any FLUX product are affected.
- **Sweep timing.** In the first sweep every run after the first took 221–251 s: ~62 s of sampling,
  the rest re-staging the fp8 weights from `/workspace` for the newly patched model. In the fine
  sweep, which also changed the strength on every run, the later runs took 81–86 s each. Why the
  re-staging cost dropped was not investigated.
- **The driver's 600 s per-prompt limit is too short for the largest jobs (new KI-103).** The 2048²
  run was cut off at step 21/25 although the script waited up to 1800 s: the driver stops any single
  ComfyUI prompt 600 s after sending it, model load included. The UI accepts up to 2048² and 60
  steps (~870 s of sampling alone at 2048²), and the 1536² Q5_K_S retry above used 539 s of its 600.
  The default is left at 600 s (it applies to every ComfyUI product) and is the owner's call; the
  smoke scripts now raise it to their `--timeout`.
- **The owner's app was stopped** (SIGINT, with their OK) before the runs and has been left stopped;
  restart it with the usual command. The ComfyUIs started since then list the app's LoRA store
  (KI-099's stale ComfyUI is gone).
- **Tests:** new `tests/test_smoke_scripts.py` (25: the options, the sweep plan, the per-prompt limit,
  mock end-to-end runs of a strength sweep and of the OOM fallback) and one case in
  `test_image_studio.py` (the 0.65 default, read per request). Full suite (local-disk copy):
  **1,798 passed, 0 failed** in 12 min.

## 2026-12-09 — IP-Adapter v2 for Generate; ComfyUI per-prompt limit 1800 s

Two follow-ups to the Generate checks, at the owner's request. The owner's app stayed stopped; same
setup as the entry above (`comfy=real`, local-disk ComfyUI venv, seed 20261209, `nvidia-smi` and the
cgroup's `total_rss` sampled every 2 s, GB = MiB ÷ 1000).

**Per-prompt limit (KI-103 fixed).** `config.COMFY_EXECUTION_TIMEOUT_S` defaults to **1800 s** (was
600 s, which cut off the cold 2048² job above). It applies to every ComfyUI product, so a hung
prompt now takes up to 30 min to be reported. Regression test in `tests/test_comfy_driver.py`. The
2048² job was not re-run.

**IP-Adapter v2 (KI-089).** `XLabs-AI/flux-ip-adapter-v2` (`ip_adapter.safetensors`, 1.06 GB,
FLUX.1-dev non-commercial weights) is a drop-in: the same `LoadFluxIPAdapter` / `ApplyFluxIPAdapter`
nodes and CLIP-L vision model; its projection is 768 → 65536 (16 image tokens, v1 has 4), which our
x-flux pack already detects when loading. XLabs' example workflow uses strength 1.0. Downloaded to
the container-disk store with `download_comfy_models.py --only flux_ip_adapter_v2` (new manifest
entry, group `reference`). New `config.IMAGE_STUDIO_GEN_IP_ADAPTER` names the checkpoint the
Generate reference recipes load; the service injects it into the `Load IP-Adapter` node per request,
and `test_generate.py --ip-adapter FILE` sets it for a run.

| Run | Result | Job time | Real peak VRAM | Peak RAM |
|---|---|---|---|---|
| reference, **v2** sweep: the same 3 photos × 1.0 / 0.85 / 0.7 / 0.55, control none, the same prompt and seed as the v1 sweeps | ✅ clean at every strength; carries the reference's actual scene (below) | 377 s first (cold), then ~84 s each | 15.27 GB | 18.0 GB |
| reference + depth, **new defaults** (v2 at 0.7, no overrides), bridge photo | ✅ the header confirms `IP-Adapter=flux-ip-adapter-v2.safetensors`, strength 0.7. Clean, sharp, natural colour: a suspension bridge with cables, railings, conifers and a mountain on the photo's depth structure (railings and vanishing point in place); the deck became a railway track. The prompt ("the same subject on a beach") loses to the reference plus depth here. On 2026-12-08, v1 at 0.85 + depth was grainy and washed out | 421 s (cold) | 15.43 GB | 16.8 GB |

Findings, every image looked at, side by side with the v1 sweeps:

- **v2 carries what is in the reference; v1 did not.** The bridge photo gives a walkway with railings,
  the vanishing point and conifers (v1: a generic beach at every strength). The forest photo gives the
  backlit trees and the path. The puck photo gives a wooden table with pucks and bright windows (v1:
  grey smears at ≥ 0.7, boats at 0.65). Native-resolution crops show clean detail, no grain.
- **Strength on v2**, with the built-in prompt (a beach, which conflicts with all three photos): at
  1.0 and 0.85 the reference's scene overrides the prompt; at 0.7 the two blend on two photos (the
  bridge walkway leads to the sea, the puck table runs to a beach horizon) while the forest stays a
  forest; at 0.55 the prompt leads and keeps the reference's layout (a boardwalk under cliffs, a beach
  framed by trees, one round object in the foreground).
- **Still true on v2:** colour does not carry (the yellow puck comes out black), and objects come back
  as generic versions, not the exact one.
- **Decision (owner):** Generate's reference mode now uses **v2 at 0.7**
  (`IMAGE_STUDIO_GEN_IP_ADAPTER = flux-ip-adapter-v2.safetensors`, `IMAGE_STUDIO_GEN_DEFAULT_IP_WEIGHT
  = 0.7`; both recipes name v2). The UI has no strength control, so the default is what users get.
  Style, Place, Staging and Storyforge still load v1 at their old strengths (KI-089 open for them).
- **Cost:** VRAM the same as v1 (15.27 vs 15.25 GB), warm jobs ~84 s as in the v1 fine sweep, +1.06 GB
  on disk. Peak RAM 18.0 GB (v1 sweeps 11–12 GB), within the 29.5 GB cgroup; not investigated.
- **Tests:** the 1800 s default (`test_comfy_driver.py`), the adapter setting injected per request and
  both recipes naming v2 (`test_image_studio.py`), `--ip-adapter` (`test_smoke_scripts.py`). Full
  suite (local-disk copy): **1,802 passed, 0 failed** in 14 min.

## 2026-12-09/10 — IP-Adapter v2 for Style transfer and Storyforge

The same v1-vs-v2 comparison as Generate's (above), for the two other features that stack the XLabs
IP-Adapter on a reference image. Both now load **v2** (KI-089), with the owner's OK.

**Code.** New `config.IMAGE_STUDIO_STYLE_IP_ADAPTER` and `config.STORYFORGE_IP_ADAPTER` name the
checkpoint; the style pass (`style_cn_ip.json`) and Storyforge's character pages
(`illustrate_ip_q5ks.json`, `illustrate_char_ip_q5ks.json`) get it injected into their
`Load IP-Adapter` node per job / page, and the three recipes now name v2. `POST
/api/image_studio/style` takes an optional `seed` (both passes use it; meta echoes it).
`scripts/test_sketch_style.py` gained `--seed`, `--prompt`, `--ip-adapter`, `--ip-weight` (one job
per file × strength), `--out` and `--timeout` (default 1800 s, KI-090). New
`scripts/test_storyforge_ip.py` renders page 1 of a small one-character story and then the later
pages once per adapter × strength, through `illustrate.illustrate_story` as the Storyforge job runs it.

**Style transfer** (`test_sketch_style.py style-stacked`, 1024², depth structure, prompt "a painting",
seed 20261209; content: the Skykomish River bridge photo; style reference: an impasto night-village
painting rendered with Generate t2i for the test):

| Run | Result | Job time | Real peak VRAM | Peak RAM |
|---|---|---|---|---|
| v1 × 1.0 / 0.85 / 0.7 / 0.55, then v2 × the same, style denoise 0.65 (8 jobs) | ✅ every job ran two ComfyUI prompts with the free between them (DV-093). v1: a painted bridge at sunset with palms, muddled cloud textures, faint ghosts of the bridge cables at 0.55; v2: the same scene, clean and crisp. Strength barely changes either. Neither shows the reference's look (blue swirled impasto, stars) | ~13 min first (cold start), then 8.7 min each: pass 1 ~130 s, pass 2 ~380 s (KI-104) | 12.99 GB | 17.0 GB |
| v2 at 0.85, style denoise **0.8** | the reference comes in (stars in the sky, a starry blue river, a glowing sun) but the bridge becomes floating plank segments and the railings go | ~13 min (fresh process, cold) | 11.48 GB (both runs) | 15.6 GB |
| v2 at 0.85, style denoise **0.9** | the reference's swirled impasto night sky over a sea; the bridge is gone | ~13 min | | |

- **Why the reference doesn't carry (KI-105):** pass 2 is IP-Adapter img2img with no ControlNet, so
  the denoise is the only thing between "keep pass 1" and "repaint the reference". At 0.65 it keeps
  pass 1, whose look comes from the prompt; higher values lose the photo. Holding the structure in pass
  2 (the ControlNet there too) is the likely fix; not attempted. Denoise stays 0.65.
- **Decision (owner):** Style uses **v2 at 0.85** (`IMAGE_STUDIO_STYLE_IP_ADAPTER =
  flux-ip-adapter-v2.safetensors`; weight and denoise unchanged).
- **Speed (KI-104):** the free between the passes drops every model, so each pass 2 reloads the text
  encoders and the 8.9 GB Q5_K_S model from the network volume (~4 of the 8.7 min).

**Storyforge** (`test_storyforge_ip.py --style pixar_3d`, 1024²; Pip, a small red fox with a
white-tipped tail, amber eyes and a blue knitted scarf; page 1 waving in a meadow, page 2 reading a
picture book under an oak at night with a lantern, page 3 sailing a boat on a lake at sunrise; one
fixed per-character seed):

| Run | Result | Time | Real peak VRAM | Peak RAM |
|---|---|---|---|---|
| page 1 on fp8, no IP-Adapter | ✅ the fox as described, in a clear Pixar-3D look (the pixar_3d LoRA resolves, DV-228) | 5.0 min (cold start) | 12.35 GB | 11.4 GB |
| pages 2–3 × v1 / v2 × 1.0 / 0.85 / 0.75 / 0.6 on Q5_K_S + IP-Adapter (16 pages, one ComfyUI session) | ✅ the switch logs "IP-Adapter stacked -> dropping fp8 -> Q5_K_S", unloads fp8 and frees ComfyUI first (DV-226 pass); character results below | 439 s for the first (model switch), then 200–210 s per page | 10.42 GB | 8.0 GB |

- **v1** keeps the fox but pulls page 1's setting into both pages: at 1.0–0.75 they are a stone village
  with autumn leaves, the boat sits on cobblestones, and on page 2 the scarf becomes a hood or headband.
  Only at 0.6 does page 3 become a lake. Nothing smears (unlike v1 in Generate).
- **v2** keeps the fox (face, eyes, scarf, white-tipped tail) and draws each page's own scene at every
  strength: the oak at night with a lantern; a boat on a calm lake. 0.6–0.85 are almost identical
  (0.85 and 0.75 get the sunrise; 1.0 reads as daytime). On page 2 it reuses page 1's standing pose.
- **Neither** drew page 2's picture book: the prompt-following limit, not the adapter.
- **Decision (owner):** Storyforge uses **v2 at 0.75** (`STORYFORGE_IP_ADAPTER =
  flux-ip-adapter-v2.safetensors`; the 0.75 weight kept). DV-225 stays partial until an 8-page,
  VLM-authored book runs through the app in pixar_3d and anime.

**Ledger:** DV-093 partial (no stacked style recipe exists for the single-pass comparison), DV-095
(style recipes resolve and run), DV-225 partial, DV-226 pass, DV-228 partial (pixar_3d only).
**Tests:** the v2 defaults and per-job injection for Style and Storyforge (`test_image_studio.py`,
`test_storyforge_studio.py`), the `seed` field, both scripts' sweeps end to end in mock mode
(`test_smoke_scripts.py`). Full suite (local-disk copy): **1,810 passed, 0 failed** in 12 min.

## 2026-12-10 — Review of the Generate-checks work; KI-106 recorded

A read-only check of the three commits from 2026-12-09/10 (`6c45ac2`, `766e643`, `3a993eb`), then one
new issue recorded. No code changed.

- **Tests:** full suite at `3a993eb` from a local-disk copy: **1,810 passed, 0 failed** in 12 min, as
  that work reported.
- **Ledger:** a recount of `DEFERRED_VERIFICATION.md` matches the tally in `PROJECT_STATUS.md` §2 (22
  pass, 8 partial, 231 pending, 28 retired).
- **Model store:** `flux-ip-adapter-v2.safetensors` is a symlink into the container-disk store, and the
  §5 recovery command re-fetches it (`--group` and `--only` select the union).
- **Machine:** no ComfyUI, app or VRAM-holding process left running; the owner's app is stopped.
- **Found (KI-106, open):** the Q5_K_S → Q4_K_M out-of-memory fallback swaps to `flux1-dev-Q4_K_M.gguf`
  (sketch, style, child face, staging, multiview) or `flux1-fill-dev-Q4_K_M.gguf` (place furniture,
  staging touch-up). Neither is on disk or in any downloader, and neither source repo
  (`city96/FLUX.1-dev-gguf`, `YarvixPA/FLUX.1-Fill-dev-GGUF`) publishes a Q4_K_M; both have Q4_K_S.
  DV-094, DV-137, DV-145 and DV-151 are marked blocked on it. The fix needs the owner's OK (KI-106).

## 2026-12-10 — Stage 2: sketch and style checks, the Q4_K_M fallback, one-pass Style

Task 2.5's hardware checks (DV-090…DV-096), plus KI-106 (the missing Q4_K_M files), KI-105 (Style
barely showed its reference) and KI-102 (soft logo marks). Measured as before: `nvidia-smi` every
2 s for VRAM, the cgroup's `total_rss` for RAM, GB = MiB ÷ 1000; one smoke script at a time.

**Recipe check.** `scripts/check_workflows.py` against the running ComfyUI: **44/45**; only
`tryon_mask.json` fails (KI-049), and `multiview_lora` now passes (KI-099's store mapping).

**KI-106: the Q4_K_M fallback files.** With the owner's OK, Q4_K_M is kept and fetched from repos
that publish it: `unsloth/FLUX.1-dev-GGUF` (`flux1-dev-Q4_K_M.gguf`, 6.93 GB) and
`t8star/FLUX.1-Fill-dev-GGUF-Aix` (`ggml-model-Q4_K_M.gguf`, saved as `flux1-fill-dev-Q4_K_M.gguf`,
6.94 GB). Both are in `download_comfy_models.py` (`flux_q4km`, `fill_q4km`), downloaded to the
container-disk store (~2 min) and checked: sha256 recorded in `MODEL_SOURCES.md`; the GGUF headers
read as FLUX with 780 tensors at Q4_K_M, and the Fill file's input layer has Fill's 384 channels.
New tests check that every GGUF base a control job can load is in the manifest. The §5 restart
command fetches them. About 61 GB now lives on the container disk; ~10 GB of it is free.

**Sketch → Image** (`test_sketch_style.py`, 1024², a made rough room sketch: wobbly doubled pencil
lines for a window with curtains, a picture, a door, a sofa, a floor lamp, a plant, a coffee table on a
rug):

| Run | Result | Time | Real peak VRAM | Peak RAM |
|---|---|---|---|---|
| `sketch-mistoline` (M-LSD, "a warm, sunlit modern living room, photorealistic") | 🟡 follows the floor perspective, the floor/back-wall line and the sofa; a sepia illustration, not photoreal, with stippled edges; the upper back wall is off, the window became a glow, the lamp a fireplace, the coffee table dropped (rug kept). MistoLine loads through core `ControlNetLoader` (KI-070) | 438 s cold (333 s in ComfyUI, 4.0 s/step) | 11.80 GB (est 13.0) | 8.1 GB |
| `sketch-union` (lineart, "a bright modern kitchen, photorealistic") at 0.85 / end 1.0 | ❌ every pencil line redrawn as thin wires on grey; no kitchen | 423 s cold | 11.39 GB | 7.5 GB |
| Union at 0.7 / end 0.8 (the model card's canny figures) | ❌ still a line drawing, tinted walls | 318 s | 12.99 GB (both retries) | 13.7 GB |
| Union at **0.5 / end 0.6** | ✅ a photographic kitchen inside the room box and perspective; furniture outlines ignored | 118 s warm | | |
| Union at 0.5 / 0.6 through the app after the change (ComfyUI received 0.5 / 0.6) | ✅ the same: a coherent photographic modern kitchen in the sketch's room, an island where the sofa was | 422 s cold (320 s in ComfyUI) | 11.39 GB | 7.6 GB |

- **Decision (owner):** Union sketch jobs run at strength 0.5 and end_percent 0.6, injected per job
  (new `IMAGE_STUDIO_SKETCH_UNION_STRENGTH` / `_END_PERCENT`; `sketch_union.json`'s literals match).
  MistoLine keeps 0.85 / 1.0. Recorded as **KI-107** for a later sweep.

**Style, no reference** (`style-cn`, the Skykomish River bridge photo, soft-edge/HED, "an impressionist
oil painting, thick brush strokes", seed 20261209): ✅ the vanishing point, deck lines, railings and
cables hold; the mountain and trees dissolve into a painted sky. 344 s (288 s in ComfyUI, 4.15
s/step), **11.39 GB** VRAM, 8.3 GB RAM (DV-092).

**KI-105: Style with a reference.** Same photo, the impasto night reference, prompt "a painting",
depth, seed 20261209, v2 at 0.85. The old pass 2 (IP-Adapter img2img, no ControlNet) against a test
variant that keeps the depth ControlNet in pass 2, models kept loaded between passes:

| Pass-2 denoise | Old (2026-12-09) | ControlNet kept in pass 2 |
|---|---|---|
| 0.65 | no reference look | layout holds; reference barely visible |
| 0.8 | stars come in; the deck breaks into planks | layout holds; reference barely visible |
| 0.9 | the bridge is gone | layout holds; stars and blue come in; a fake signature in a corner |
| 1.0 | — | ✅ layout holds and the reference shows fully: navy starry sky, a glowing orb, a blue deck; clean at 1:1, smooth paint rather than impasto |

The kept-ControlNet variant took ~257 s warm (pass 1 122 s, pass 2 135 s) against ~8.7 min for the old
split, whose `/free` reloads every model (KI-104). Peaks: pass 1 11.42–11.49 GB, pass 2 12.32–13.82 GB
(estimate 14.6); RAM ≤ 13.8 GB during the jobs, and the end-of-run ComfyUI `/free` spiked RAM to 21.1
GB for ~10 s (it moves weights to CPU before dropping them).

- **Decision (owner):** one stacked pass. With a reference, Style now runs `style_stacked.json`: the
  ControlNet and the IP-Adapter together from an empty latent at denoise 1.0, which is the 1.0 column.
  `style_cn_ip.json` and `IMAGE_STUDIO_STYLE_IP_DENOISE` are removed; meta has `stacked` and
  `sequential_passes` is always false. KI-104 no longer applies to Style.
- **Confirmed through the app** (`style-stacked`, same inputs): one ComfyUI prompt, no `/free`, 446 s
  cold, **12.30 GB** VRAM, 13.1 GB RAM, and the image is pixel-identical to the approved 1.0 result
  (DV-093).

**DV-094: the Q5_K_S → Q4_K_M fallback on a real OOM** (MistoLine sketch at 1536², ComfyUI with
`--highvram`, which turns off dynamic VRAM):

| Extra VRAM held by a second process | Result | Real peak (whole card) | ComfyUI's share |
|---|---|---|---|
| none | Q5_K_S fits: loaded completely (8,027 MB + the 2,661 MB ControlNet), 7.9 s/step, 437 s | 15.89 GB | 15.89 GB |
| 1.0 GiB | Q5_K_S fits, same speed | 15.92 GB | ~14.8 GB |
| 2.5 GiB | Q5_K_S fits; the VAE decode ran short and ComfyUI retried it tiled on its own | 15.92 GB | ~13.3 GB |
| **3.5 GiB** | ✅ **KSampler OOM on Q5_K_S** after 262 s → the service logs "retrying on Q4_K_M (flux1-dev-Q4_K_M.gguf)", ComfyUI `/free` 42 ms later, the same recipe with `unet_name` swapped → Q4_K_M loads completely (6,647 MB), 7.56 s/step, done in 673 s total; meta `base=Q4_K_M`, `downgraded=true` | 15.92 GB | ~12.2 GB |

So `--highvram` alone doesn't force an OOM for a sketch at 1536²: most of the 15.9 GB is PyTorch's
cache, and the real working set is ~13.2 GB on Q5_K_S. RAM stayed at 5.9–6.5 GB. At 1536² MistoLine, on either quant, kept the sketch's
pencil lines as glowing outlines on brown; only one of the four (random seeds) also shaded the room
and furniture under them (DV-090).

**DV-096: switching products unloads the control base.** A MistoLine sketch (Q5_K_S, `image_control`),
then Atelier opened and Brand Designer drew 2 marks on fp8 (`image_primary`) without Image Studio's
page-leave wipe, then Release VRAM. The Model Manager logged "one-product-at-a-time:
'atelier_brand_designer' is switching in -- unloading 'image_studio' (image_control) first" and ComfyUI
`/free` 23 ms later. VRAM: 11.80 GB during the sketch (13.18 GB at its VAE decode) → **0.15 GB**
(ComfyUI's own context) within ~9 s of the switch → the fp8 load only after that (12.49 GB, 13.96 GB
peak) → 0.15 GB within 4 s of Release VRAM. The two bases never shared VRAM. RAM peaked at 18.3 GB
for a few seconds during the switch's `/free`, then 5.5 GB.

**KI-102: soft logo marks** (Brand Designer's real `/logos` API, fp8, 1024², 24 steps, symbol style;
sharpness as the equivalent edge width, step ÷ steepest slope: ~1–2 px is crisp):

| Brief, seed | Background wording | Edge width per mark | Kit cut-out (`/kit`, `logo_mark.png` on dark and light) |
|---|---|---|---|
| Sunleaf (a leaf and a sun; olive, gold, cream), 20261210 | today's "plain pure white" | 2.0 / 5.1 px | cream petal eaten on mark 1; mark 2 has a ring of tiny made-up lettering |
| same | white + "crisp sharp vector edges, 8k" | 2.1 / 3.2 px | cream petal eaten on mark 1 |
| same | "solid flat light grey" | 1.8 / 1.8 px | clean |
| same | "solid flat warm beige" | 1.6 / 2.1 px | the cream flame eaten on mark 2 |
| same | "solid flat dark navy" | 1.8 / 1.8 px | dark greens partly eaten; a drop shadow |
| Sunleaf, seed 7, 4 marks | white / grey | 1.8–2.6 / 1.8–2.0 px | white clean (one pale accent eaten); grey clean, but one mark's faint background gradient stretched the trim box to the whole frame |
| **the 12-09 brief** ("A circular leaf loop…", sage green, yellow, orange), seed 7 | white | **8.2 / 13.1 px** (pixel-identical to the 12-09 pair) | 95 % kept, mottled pale fills, a light halo |
| same | grey | **2.4 / 2.3 px**, crisp at 1:1 | 99–100 % kept, clean |

- The blur follows the brief: a pastel brief on white comes out soft; on light grey the same brief
  and seed are crisp. Sharpening afterwards is weaker: Real-ESRGAN ×2 through `/upscale` and back to
  1024 gave 4.1 / 5.7 px on the soft pair with no artefacts (~4 s per mark, 4.55 GB VRAM), an unsharp
  mask added halos, and flattening the colours added rings and merged fills. No anti-blur LoRA was tried.
- **Decision (owner):** marks are drawn on a "solid flat light grey background"
  (`BRAND_LOGO_PROMPT_TEMPLATE`), and the kit trims at alpha > 0.25 plus 2 px
  (`BRAND_MARK_TRIM_ALPHA`, `_MARGIN_PX`); with that, the stretched mark's cut-out went from 782 × 1104
  to 402 × 366 px and the other boxes moved by the margin only. KI-097 (pale fills) stays open.
- Timing for DV-285: 4 marks in 442 s from a cold start, 287 s warm; peak 14.98 GB VRAM (15.75 GB in
  the 2-mark runs); RAM up to 18.1 GB.

**Code** (with the owner's OK on each change): `style_stacked.json` replaces `style_cn_ip.json`;
`service._run_style_job` runs one pass (with or without the IP-Adapter); `IMAGE_STUDIO_STYLE_IP_DENOISE`
is gone. Union sketch strength and end_percent are injected per job. Brand Designer's prompt and kit
trim as above. `test_sketch_style.py`, `demo_sketch_style.py`, `verify_phase2.py`, the Image Studio
page text and both Image Studio READMEs follow the one-pass Style.

**Tests:** the one-pass style job and its recipe (only `style_stacked` runs; the stacked graph equals
`style_cn` plus the IP-Adapter, from an empty latent), the Q4_K_M fallback on the stacked pass, the
Union sketch settings, the manifest covering every GGUF base the control jobs load, the grey logo
prompt, and the kit trim against a faint background gradient and a soft edge (both new kit tests fail
on the old trim). Full suite from a local-disk copy: **1,817 passed, 0 failed**.

**Ledger:** DV-091, DV-092, DV-093 (re-run on the one-pass path), DV-094, DV-095 and DV-096 pass;
DV-090 partial (MistoLine renders read as illustrations; Union ignores the furniture, KI-107); DV-285
gains the timing for 4 marks and the background finding. DV-137, DV-145 and DV-151 are unblocked, not
run. Tally: 28 pass, 7 partial, 226 pending, 28 retired. **Known issues:** KI-070 resolved, KI-102
mitigated for Brand Designer, KI-104 fixed for Style, KI-105 fixed, KI-106 fixed, KI-107 new (Union
sketch), KI-097 eased.

**Machine afterwards:** no ComfyUI, app, VRAM hog or sampler left running; VRAM back to 2 MiB.

## 2026-12-10 — Stage 2: the staging OOM fallback for real (DV-137)

The first of the three Virtual Staging real-OOM checks (DV-137, then DV-145 place furniture and
DV-151 multiview). None of the staging features had run on real ComfyUI before. Measured as before:
`nvidia-smi` every 2 s for VRAM, the cgroup's `total_rss` for RAM, GB = MiB ÷ 1000, one job at a
time, a fixed seed (20261210), ComfyUI started by the app with `OFFLINE_AI_COMFY_EXTRA_ARGS=--highvram`
(dynamic VRAM off, so an OOM is a real `torch.OutOfMemoryError`).

**New smoke script: `scripts/test_staging.py`.** The staging demos are mock-only, so this drives the
real endpoints (`/staging/furnish`, `/restyle`, `/exterior`, `/place_furniture`, `/multiview`, then
`GET /api/image_studio/job/{id}`) through `TestClient(backend.main.app)`, one job per command. It
takes `--timeout` (also raises `config.COMFY_EXECUTION_TIMEOUT_S` for the run), `--seed`, `--size`
(the structure working edge), `--out`, and `--expect-q4km`, which fails unless `meta.base == "Q4_K_M"`
and every `meta.passes` entry is on Q4_K_M. For place it counts the pixels outside the brushed mask
that changed (must be 0). It stubs the pynvml VRAM read so a block held by a second process doesn't
make the app refuse the job.

**Recipe check.** `check_workflows.py` against the live ComfyUI: **44/45**, only `tryon_mask.json`
(KI-049).

**Inputs** (no real room or furniture photos on the pod, so made with the app's real fp8 Generate,
seed 20261210; 120–290 s each, peak 13.42 GB): an empty living room, 1024×768 (a window on the
left, a panelled door on the right, a light oak floor, a sun streak on the back wall); a mustard
velvet armchair on white, 1024²; an art-deco style reference (emerald walls, a blush-pink curved
sofa, brass, a marble table), 1024×768.

**KI-108: the structure maps were mock.** `OFFLINE_AI_COMPONENT_MODES=comfy=real` doesn't flip the
`structure` component (it defaults to mock), so runs A–C rendered on real FLUX steered by mock maps (a
Pillow edge proxy and a blurred greyscale "depth"). The fallback evidence doesn't depend on the maps;
the quality notes do, so runs D and E use `comfy=real,structure=real`. Real extraction at 1024×768:
~15 s, M-LSD 2.5 s + Depth-Anything-V2 11 s in ComfyUI, **2.29 GB** peak. The maps are clean: the
room box, window and door panels and the sun-streak edges; a proper room-box depth.

| Run | Hold (with its CUDA context) | Result | Time | Real peak VRAM | Peak RAM |
|---|---|---|---|---|---|
| A: furnish + reference (mock maps) | none | ✅ Q5_K_S both passes. Pass 1: Union 2,042 MB + MistoLine 2,661 MB + Q5_K_S 8,027 MB all loaded completely, 3.8 s/step, 326 s; `/free`; pass 2 reloads CLIP (3,717 MB) and Q5_K_S + IP-Adapter (8,940 MB), 390 s | 767 s cold | pass 1 **14.52 GB** (flat 14.46–14.49 while sampling), pass 2 **12.76 GB** | 8.7 GB |
| B: same | 3.0 GiB (3,168 MiB) | ❌ as expected for too big a hold: Q5_K_S OOM at step 0 after 212 s (12.32 GiB allocated) → the fallback fired (`/free` 49 ms later) → the Q4_K_M retry OOMed at step 0 too (12.03 GiB allocated, 90 MiB requested) → job `error`, no third try (KI-110: the error is ComfyUI's raw torch text) | 502 s | 15.93 GB card; ComfyUI could reach ~12.8 GB | 6.1 GB |
| **C: same** | **2.0 GiB (2,134 MiB)** | ✅ **DV-137 passes**, below | 856 s | 15.89 GB card; ComfyUI ~13.0 GB pass 1, ~11.65 GB pass 2 | 9.5 GB |
| D: furnish + reference, **real maps** | none | ✅ Q5_K_S both passes; pass 1 296 s, pass 2 402 s | 765 s cold | structure 2.29 GB, pass 1 **14.52 GB**, pass 2 **11.23 GB** | 9.7 GB |
| E: **restyle** + reference, real maps | none | ✅ Q5_K_S both passes; pass 1 (img2img, denoise 0.70) 301 s, `/free` (VRAM 14.52 → 0.16 GB within 2 s), pass 2 384 s (8,940 MB reloaded) | 818 s cold | structure 2.09 GB, pass 1 **14.52 GB**, pass 2 **10.11 GB** | 9.4 GB |

**DV-137, run C.** The geometry pass loaded Q5_K_S and both ControlNets completely, then ran out of
memory at the first KSampler step (`Allocation on device 0 would exceed allowed memory`: 13.21 GiB
allocated, 54 MiB requested, device limit 15.58 GiB) after 215 s. The service logged

    staging staging_furnish: Q5_K_S OOM (Allocation on device 0 would exceed allowed memory. (out of memory) ...)
      -- freeing ComfyUI VRAM and retrying on Q4_K_M (flux1-dev-Q4_K_M.gguf)

called ComfyUI `/free` 35 ms later and resubmitted the recipe with only `unet_name` swapped. ComfyUI
re-encoded the prompt (the `/free` drops its cache), loaded Q4_K_M (6,647 MB) and both ControlNets
completely, and sampled at 3.2 s/step (253 s). `/free` between the passes; pass 2 (`staging_ref`)
loaded Q4_K_M with the IP-Adapter (7,559 MB) straight away, with **no Q5_K_S attempt** in either log,
and finished in 324 s. Three ComfyUI prompts in all. The job completed in 856 s with
`meta.base == "Q4_K_M"`, `downgraded == true`, both passes on Q4_K_M and the phase "Staged — furnish
(Q4_K_M fallback) · sequential ControlNet+IP-Adapter"; `test_staging.py --expect-q4km` printed
`Q4_K_M FALLBACK OK`. The Q4_K_M image differs from run A's Q5_K_S one by a mean 4.4/255 (the same
picture).

How the hold was sized: run A's sampling plateau (14.46–14.49 GB, flat, so the working set rather
than cache) put Q5_K_S at ~14.5 GB and Q4_K_M ~1.4 GB lower; 3.0 GiB left ComfyUI ~12.8 GB, too little
for either; 2.0 GiB left ~13.8 GB, between the two. For the sketch at 1536² it was 3.5 GiB (DV-094).

**Estimates against measured** (all with `--highvram`, which keeps models resident; with the default
dynamic VRAM the card figures would likely be lower):

| Pass | Estimate (`IMAGE_STUDIO_CN_*`) | Measured |
|---|---|---|
| Geometry, Q5_K_S + MistoLine + Union | 15.5 GB | 14.52 GB (runs A and D) |
| Reference pass, Q5_K_S + IP-Adapter | 12.1 GB | 11.23–12.76 GB |
| Geometry, Q4_K_M | 11.9 GB | ~13.0 GB (ComfyUI's share) |
| Reference pass, Q4_K_M | 8.5 GB | ~11.65 GB (ComfyUI's share) |

The Q5_K_S estimates bracket the measurements, but the Q4_K_M ones are 1–3 GB low: Q4_K_M saves only
~1.4 GB on the card, not the 3.6 GB the two base figures (10.5 vs 6.9 GB) imply. Not changed; the
estimates are defaults (owner's call). They only matter for the Model Manager's meter and pre-check.

**What the renders look like** (DV-133/134 stay pending; one photo, one seed):

- **Geometry holds (DV-133).** Overlaying run D's real line map on its result: the walls, the window
  frame and sill, the door frame and panels, the light switch and the skirting sit on the M-LSD lines.
  The sun-streak lines left no artefact.
- **Furnish doesn't furnish (KI-109).** The prompt asks for "a sofa, armchairs, a coffee table, a rug",
  but the geometry pass redrew the empty room (beige walls, dark wood, dim light) and pass 2 only
  changed the floor to parquet and added a ceiling downlight. None of the reference's emerald, pink or
  brass came through (v1 at 0.7, denoise 0.55; KI-089). With the mock maps (A, C) the room also stayed
  empty, apart from a floor lamp and a sconce.
- **Restyle doesn't restyle (KI-109).** On the same empty room, pass 1 returned the photo almost
  unchanged (mean difference 9.8/255: white walls, oak floor, the sun streak), and pass 2 changed the
  floor to two-tone planks and added a downlight, a floor vent and a curtain rod (13.6/255 from the
  photo). An empty room is a poor restyle input; a furnished one is still needed.
- **The style reference doesn't show (KI-111)** in either mode: the same cause as KI-105 for Style
  (pass 2 is img2img at 0.55 without the ControlNets, v1 adapter at 0.7).

**Ledger.** DV-137 pass. DV-136 pass (run E, by its own procedure: `/restyle` with a reference; 14.52 → 0.16 → 10.11 GB). DV-135 partial: `furnish.json`, `restyle.json` and
`staging_ref.json` ran on the real ComfyUI with MistoLine (core `ControlNetLoader`), Union
`SetUnionControlNetType type="depth"` and the XLabs `ApplyFluxIPAdapter` (`flux-ip-adapter.safetensors`
+ `clip_vision_l.safetensors`), no unknown-node error and no download attempt in the ComfyUI log
(`HF_HUB_OFFLINE=1`); `exterior.json` and the `_lora` variants only passed `check_workflows.py`, and the
network was not physically out. DV-138 (refine again) not covered: every run was its own session.
DV-133/134 pending with the notes above. Tally: 30 pass, 8 partial, 223 pending, 28 retired.

**Known issues:** KI-108 new (fixed for bring-up: the §5 command adds `structure=real`, the script
warns), KI-109 new (furnish adds no furniture), KI-110 new (raw OOM text), KI-111 new (the staging reference barely shows), KI-104 measured for staging
(pass 2 spends ~5 of its ~6.7 min reloading).

**Tests:** `test_smoke_scripts.py` covers `test_staging.py`: the parser, the mask box, the fallback and
outside-mask checks, the structure-mode warning, and furnish (forced mock OOM at 1536, both passes on
Q4_K_M, the service's retry log line), place (0 pixels changed outside the mask) and multiview (three
angle files) end to end in mock mode. Full suite from a local-disk copy: **1,830 passed, 0 failed** (15 min with
the local venv copy; run with `OFFLINE_AI_COMFY_PORT=18188` and `CUDA_VISIBLE_DEVICES=` so it couldn't reach the
ComfyUI a real job was using).

DV-145 (place furniture) and DV-151 (multiview) follow in the next entries.

## 2026-12-10 — Stage 2: the place-furniture OOM fallback for real (DV-145)

The second staging real-OOM check. Same setup as DV-137: `scripts/test_staging.py place` through the
real `POST /api/image_studio/staging/place_furniture`, `OFFLINE_AI_COMPONENT_MODES=comfy=real,structure=real`,
ComfyUI with `--highvram`, seed 20261210, the made empty room (1024×768) with the made mustard armchair
photo, object "armchair", placement "on the floor, against the wall", the script's default box mask
(x 0.30–0.62, y 0.55–0.95 of the photo: 328 × 308 px, 12.8 % of the room).

| Run | Hold (with its CUDA context) | Result | Time | Real peak VRAM | Peak RAM |
|---|---|---|---|---|---|
| A | none | ✅ Q5_K_S both passes. BiRefNet cutout 11.5 s; placement pass Fill Q5_K_S 8,031 MB + Union 2,042 MB loaded completely, 3.5 s/step, 287 s; `/free` (VRAM → 0.16 GB within 2 s); identity pass reloads everything (Fill + IP-Adapter 8,943 MB), 395 s, ~97 s of it sampling (KI-104) | 774 s cold | cutout 2.38 GB; placement **11.20 GB** while sampling, **12.35 GB** in the VAE decode; identity **10.27 GB** | 11.4 GB |
| B | 5.5 GiB (5,718 MiB) | ❌ not an OOM to the service. At step 0 the Union ControlNet VAE-encodes its hint: that ran out of memory, ComfyUI partly unloaded the Fill model (8,031 → 1,849 MB on the GPU) and retried the encode tiled, and the retry failed with `RuntimeError: Input type (CUDABFloat16Type) and weight type (CPUBFloat16Type) should be the same`. The driver doesn't classify that as an OOM, so no fallback; the job failed (**KI-112**) | 261 s | 15.86 GB card | 7.6 GB |
| **C** | **5.0 GiB (5,206 MiB)** | ✅ **DV-145 passes**, below | 749 s | 15.93 GB card; ComfyUI ~10.7 GB placement, ~10.0 GB identity | 10.4 GB |

**DV-145, run C.** At step 0 the hint's regular VAE encode ran out of memory again, but ComfyUI's tiled
retry worked this time; the Fill model reloaded completely and the FLUX forward pass ran out of memory
(`torch.OutOfMemoryError`: 10.12 GiB allocated, 108 MiB requested) after 176 s. The service logged

    place furniture place_furniture_placement: Q5_K_S OOM (Allocation on device 0 would exceed allowed memory. (out of memory) ...)
      -- freeing ComfyUI VRAM and retrying on Q4_K_M (flux1-fill-dev-Q4_K_M.gguf)

called `/free` 33 ms later and resubmitted with only `unet_name` swapped. Fill Q4_K_M (6,749 MB) and
Union loaded completely; ComfyUI shuffled partial unloads around the hint encode and the decode without
an error; 3.05 s/step, 188 s. `/free` between the passes; the identity pass loaded Q4_K_M straight away
(7,661 MB with the IP-Adapter; the log has one `Q5_K_S OOM` line in all) and took 290 s. The job
completed with `meta.base == "Q4_K_M"`, `downgraded == true`, both passes on Q4_K_M and the phase
"Furniture placed — armchair (Q4_K_M fallback)"; `--expect-q4km` printed `Q4_K_M FALLBACK OK` and the
outside-mask check **0 of 685,736 pixels changed**. The Q4_K_M image matches run A's Q5_K_S one (2.9/255
inside the mask).

How the hold was sized: run A's placement sampled flat at 11.20 GB; Q4_K_M is ~1.4 GB lighter, ~9.8 GB.
The DV-137 runs put ComfyUI's room at roughly 16.38 GB minus the hold minus ~0.2 GB, so 5.5 GiB left
~10.45 GB (between the two) and 5.0 GiB ~10.96 GB (just under Q5_K_S). 5.5 GiB tripped KI-112 first;
5.0 GiB produced the clean OOM in sampling.

**Estimates against measured** (`--highvram`):

| Pass | Estimate | Measured |
|---|---|---|
| Placement, Fill Q5_K_S + Union depth | 13.5 GB | 12.35 GB (11.20 while sampling) |
| Identity, Fill Q5_K_S + IP-Adapter | 12.6 GB | 10.27 GB |
| Placement, Fill Q4_K_M | 9.9 GB | ~10.7 GB (ComfyUI's share) |
| Identity, Fill Q4_K_M | 9.0 GB | ~10.0 GB (ComfyUI's share) |

**What the renders look like** (DV-141/142/146/147 stay pending; one piece, one room, one seed):

- **The placed piece isn't the uploaded one (KI-113).** Pass 1 drew a slim light-wood dining chair
  against the wall; pass 2 (IP-Adapter v1 at 0.9, denoise 0.85) darkened it to walnut and lightened the
  seat. No mustard, no upholstery, no armchair shape, and it fills only about a third of the mask. The
  prompt also reads "a armchair" (the template's article).
- **Perspective and shadows are right (DV-142).** The chair stands on the floor plane in perspective,
  with a contact shadow and a shadow on the wall that match the window light.
- **The room is untouched outside the mask**, and the box edge is faint: 3.4/255 on average along the
  inside of the edge, 1.1 % of edge pixels above 8/255. Fill regenerates the whole box, so the floor
  planks inside it are redrawn.
- **The BiRefNet cutout is clean (DV-146):** a crisp matte with no white halo, the floor shadow removed.

**Ledger.** DV-145 pass; DV-143 pass (run A, by its procedure: 12.35 → 0.16 → 10.27 GB); DV-144 pass
(`place_furniture.json`, `place_furniture_ip.json` and `removebg.json` on real ComfyUI with both Fill
quants, no unknown node and no download attempt; the network was not physically out). DV-141, DV-142,
DV-146 and DV-147 pending with the notes above. Tally: 33 pass, 8 partial, 220 pending, 28 retired.
**Known issues:** KI-112 new (an OOM ComfyUI swallows comes back as a device-mismatch error, so the
fallback can't see it), KI-113 new (the placed piece isn't the uploaded one), KI-104 measured for place.
No code changed for this check, so the suite was not re-run (1,830 at `fcc1f9f`).

## 2026-12-10 — Stage 2: the multi-view OOM fallback for real (DV-151)

The third staging real-OOM check. `scripts/test_staging.py multiview` through the real
`POST /api/image_studio/staging/multiview`, same setup (`comfy=real,structure=real`, `--highvram`, seed
20261210, style modern, 3 angles: pan_left, pan_right, step_back). The input is the room staged first
with nothing held: DV-137 run D's real furnish result.

| Run | Hold (with its CUDA context) | Result | Time | Real peak VRAM | Peak RAM |
|---|---|---|---|---|---|
| A | none | ✅ Q5_K_S. Structure of the staged still; angle 1 loads Q5_K_S 8,027 MB + Union 2,042 MB completely, 26 img2img steps at 3.5 s, 283 s; angles 2 and 3 have **no load lines** in `comfyui.log` and take 94 s each | 547 s cold | structure 2.09 GB; each angle **11.16 GB** while sampling, **12.31–12.35 GB** in the decode | 7.3 GB |
| **B** | **5.0 GiB (5,206 MiB)** | ✅ **DV-151 passes**, below | 651 s | 15.89 GB card; ComfyUI ~9.6 / 10.7 / 9.7 GB per angle | 8.5 GB |
| C: 1 angle with `--lora interior_style.safetensors` | none | ✅ `multiview_lora.json`: `LoraLoaderModelOnly` applied the LoRA's 912 FLUX keys and skipped its 216 CLIP keys ("lora key not loaded: lora_te1_...", expected for a model-only loader); at denoise 0.45 the angle changed by only 0.4/255 | 384 s cold | 11.96 GB | 7.7 GB |

The hold came straight from DV-145: angle 1 samples at 11.16 GB, as the placement pass did (11.20 GB).

**DV-151, run B.** Angle 1 loaded Q5_K_S and Union completely. At step 0 ComfyUI's VAE encode of the
ControlNet hint ran out of memory and its tiled retry worked (the KI-112 path, this time without the
error); then the FLUX forward pass ran out of memory (`torch.OutOfMemoryError`: 10.10 GiB allocated, 108
MiB requested) after 193 s. The service logged

    multiview multiview_angle_00: Q5_K_S OOM (Allocation on device 0 would exceed allowed memory. (out of memory) ...)
      -- freeing ComfyUI VRAM and retrying on Q4_K_M (flux1-dev-Q4_K_M.gguf)

called `/free` 33 ms later and resubmitted; Q4_K_M (6,647 MB) loaded and angle 1 finished in 219 s.
Angles 2 and 3 went **straight to Q4_K_M**: no GGUF read and no Q5_K_S attempt (one `Q5_K_S OOM` line in
the whole log), 82 s each. Under the hold ComfyUI moved the resident Q4_K_M weights between GPU and CPU
around each VAE encode and decode ("Unloaded partially" / "loaded completely"), without an error; with
nothing held (run A) it didn't. The job completed with `meta.base == "Q4_K_M"`, `downgraded == true`, all
three passes on Q4_K_M and the phase "3 consistent angle(s) — same room, seed locked (Q4_K_M fallback)";
`--expect-q4km` printed `Q4_K_M FALLBACK OK`. The Q4_K_M angles match run A's Q5_K_S ones (0.8/255:
img2img at denoise 0.45 keeps most of the still).

**What the angles look like** (DV-148/149 stay pending): each reads as the same room (window, panelled
door, switch, downlight, parquet, the beige walls and dim light all kept), with a soft light spot added on
the back wall. *Corrected on review, the same day:* this paragraph first said each angle showed the room
"from a modestly shifted viewpoint". It doesn't: every angle lines up with the staged still at a (0, 0)
shift, so the camera never moves (**KI-115**; see the review entry below). The staged room has no
furniture (KI-109), so furniture consistency can't be judged yet, and the beyond-range sweep (DV-149)
wasn't run.

**Ledger.** DV-151 pass. DV-150 pass (run A: the base loaded once for three angles, 12.31–12.35 GB per
angle against the 13.0 GB estimate). DV-152 pass (`multiview.json` on both quants and `multiview_lora.json`, no unknown node, no download attempt; the network was not physically out). DV-148 and DV-149 pending with the notes above.
Tally: 36 pass, 8 partial, 217 pending, 28 retired. **Known issues:** KI-112 now notes that the multi-view and staging recipes share the
hint-encode path. No code changed for this check, so the suite was not re-run (1,830 at `fcc1f9f`).

**All three checks, summed up.** The Q5_K_S → Q4_K_M fallback works on a real CUDA OOM in all three
Virtual Staging features. Each frees ComfyUI's VRAM, retries the same recipe with only `unet_name`
swapped, and keeps every later pass or angle of the job on Q4_K_M. The hold that forced it: 2.0 GiB for
staging (furnish with a reference), 5.0 GiB for place and multi-view, at 1024×768. What needs the
owner next is quality, not memory: KI-109 (furnish and restyle barely change the room), KI-111 (the
staging reference barely shows), KI-113 (the placed piece isn't the uploaded one), KI-112 (an OOM that
ComfyUI swallows can bypass the fallback), KI-110 (raw OOM text), and the Q4_K_M VRAM estimates
(DV-137).

**Machine afterwards:** the VRAM-holding process, the `nvidia-smi` sampler, ComfyUI and the app all stopped;
ports 8000 and 8188 free; VRAM back to 2 MiB. Session peaks: 15.93 GB VRAM (on the card, with a hold),
18.3 GB RAM (making the inputs with fp8 Generate; the staging jobs stayed at or under 11.4 GB, and the ~21 GB
spike during ComfyUI's `/free` didn't show at 2 s sampling).

## 2026-12-10 — Stage 2: the exterior and LoRA staging recipes for real (DV-135)

DV-135 was partial: `exterior.json` and the three `_lora` recipes had passed `check_workflows.py` but never
run. Same setup as DV-137/145/151: `scripts/test_staging.py` through the real endpoints,
`OFFLINE_AI_COMPONENT_MODES=comfy=real,structure=real`, ComfyUI 0.47 started by hand from the `/tmp/oa-local`
venv with `--highvram` (so the peaks compare with the earlier staging runs), nothing held, seed 20261210,
1024 working edge, `--timeout 2400`, `HF_HUB_OFFLINE=1`. `check_workflows.py`: 44/45, all 15 staging recipes ok
(the one failure is `tryon_mask.json`, KI-049). The LoRA is the only one in the store,
`interior_style.safetensors` (SedatAl/Interior-Flux-Lora), passed with `--lora` at the default strength 0.8.
For an exterior photo I made `house_exterior.png` with the app's real fp8 Generate (1024×768: a two-storey
house with a patchy brown lawn, peeling paint and a flat grey sky; 264 s, 13.71 GB, 5.9 GB RAM).

| Run | Recipe (nodes submitted) | Result | Time | Real peak VRAM | Peak RAM |
|---|---|---|---|---|---|
| A: exterior, house photo | `exterior.json` (19) | ✅ Q5_K_S; Q5_K_S 8,027 + Union 2,042 + MistoLine 2,661 MB loaded completely, 28 steps at 3.72 s, 319 s in ComfyUI | 338 s | 14.49 GB (structure 1.81 GB) | 8.9 GB |
| B: A with the LoRA | `exterior_lora.json` (20) | ✅ the LoRA applied (only its 216 CLIP keys skipped), 5.03 s/step, 355 s in ComfyUI | 371 s | 14.81 GB | 9.2 GB |
| C: furnish with the LoRA, empty room, no reference | `furnish_lora.json` (18) | ✅ the same, 352 s in ComfyUI | 368 s | 14.81 GB | 9.0 GB |
| D: restyle with the LoRA, empty room, no reference | `restyle_lora.json` (20) | ✅ the same, 354 s in ComfyUI | 371 s | 15.04 GB | 9.0 GB |

**DV-135 passes.** The extra node in each `_lora` recipe is `LoraLoaderModelOnly`; ComfyUI found the file
through its extra `loras` search path (the shared store) and logged `lora key not loaded` only for the
LoRA's 216 `lora_te1_*` keys, which a model-only loader skips by design. No unknown-node or unknown-widget
error, no download attempt and no traceback in `comfyui.log`. The network was not physically out: this pod
refuses `unshare -n` (`Operation not permitted`), so as for DV-152 the offline proof is `HF_HUB_OFFLINE=1`
and the log. No recipe or config string needed reconciling.

**What the images look like.**
- Exterior (DV-140 stays pending): the house is locked; overlaying the M-LSD lines, the roofline, chimney,
  windows, shutters, door and garage sit on them (noted on DV-133). The peeling paint is cleaned off the
  facade, but the lawn stays brown (mean colour (191, 141, 82) → (191, 145, 81), now with a rippled texture),
  the sky stays grey and the front shrub turns into a brown lump: the prompt's "lush green lawn" and "bright
  clear blue sky" barely act at denoise 0.555 with both ControlNets at full strength. KI-109 now covers
  exterior too.
- The LoRA (DV-139 stays pending): it loads and applies but barely shows. Against the same job without it
  (seed 20261210), exterior moved by 1.2/255, furnish by 6.9/255 (against DV-137 run D's pass 1: a shade
  darker, still no furniture) and restyle by 1.0/255 (against the restyle run's pass 1). An interior LoRA on
  an exterior was only a plumbing check. The service doesn't add the LoRA's trigger word (`interior`); the
  interior templates contain it anyway.
- The LoRA costs time and a little VRAM: sampling ran at 5.03 s/step against 3.72 (+35%), the whole prompt
  ~11% longer, and the peak rose by 0.3–0.5 GB.

**Found: KI-114.** In every smoke run today the app's driver started a second ComfyUI at its first model
load (`starting ComfyUI` in the app log) because ComfyUI had been started outside the app: the driver only
tracks a process it spawned or adopted. The copy loaded the node packs, opened a CUDA context (~0.1 GB, so
the structure-step peaks are slightly high) and exited with "Port 8188 is already in use"; the jobs ran on the
existing ComfyUI. Not fixed (owner's call); it doesn't happen when the app starts ComfyUI itself.

**Ledger.** DV-135 pass. DV-139 and DV-140 pending with the notes above; DV-133 gets the exterior overlay.
Tally: 37 pass, 7 partial, 217 pending, 28 retired. No code changed, so the suite was not re-run (1,830 at
`fcc1f9f`).

**Machine afterwards:** ComfyUI and the sampler stopped, no app process, ports 8000 and 8188 free, VRAM back
to 2 MiB. Peaks for this check: 15.04 GB VRAM (run D), 9.2 GB RAM (run B).

## 2026-12-10 — KI-114 fixed: the driver uses a ComfyUI it didn't start

**The bug.** `ComfyUIManager.is_running()` only knew the process the driver had spawned (or, in dev mode,
adopted from its pid file), and `start()` never asked the port first. So when ComfyUI had been started
outside the app, as in every bring-up run, the first ComfyUI load of each app process started a second
copy. That copy loaded every node pack, opened a CUDA context (~0.1 GB) and exited with "Port 8188 is already
in use", while the driver's readiness check was answered by the running ComfyUI and the job ran there.

**The fix** (`backend/comfy_driver.py`):
- `start()`, after dev-mode adoption and before spawning, asks `/system_stats` with the same health check the
  readiness wait uses. If a ComfyUI answers, the manager uses it as an *outside* ComfyUI and logs a warning
  ("ComfyUI already answers on ... but this app did not start it -- using it as is ...").
- The manager never stops or kills an outside ComfyUI: `stop()` logs "leaving the ComfyUI on ... running"
  and forgets it, and `kill()` only forgets it.
- `is_running()` re-checks that an outside ComfyUI still answers. If it is gone, the next `load()` starts
  the app's own.
- `comfy_driver.shutdown()` no longer logs "stopping the ComfyUI process" before `stop()`, which now says
  what it actually does.

One behaviour to know: a ComfyUI left over from an app run that crashed is now used and left running when
the app exits. Before the fix the app didn't stop it either; it only tracked its own doomed copy.

**Tests.** Four new tests: `test_start_uses_a_comfyui_that_already_answers_instead_of_spawning`,
`test_stop_kill_and_shutdown_leave_an_outside_comfyui_running` and
`test_outside_comfyui_gone_then_load_starts_our_own` in `tests/test_comfy_driver.py`, and
`test_adoption_wins_over_using_the_comfyui_as_an_outside_one` in `tests/test_dev_mode.py`. The fake health
check in both files' `make_manager` helpers used to answer `True` before anything was spawned, which now
means "an outside ComfyUI is there"; it now answers only while the manager's own process runs. Three of the
new tests fail on the old driver (the fourth reads the new `_outside` flag). Full suite from a local-disk copy (`/tmp/oa`, venv `/tmp/oa-env`, ComfyUI port 18188, GPU hidden): **1,834 passed**, 0 failed, in 13 min.

**Checked on the pod** (`scripts/test_edit.py removebg` on the house photo through the real endpoints,
`comfy=real`):

| Run | Setup | Result | Time | Peak VRAM | Peak RAM |
|---|---|---|---|---|---|
| A | ComfyUI started by hand | ✅ the warning above, no `starting ComfyUI`, no port error in `comfyui.log`; the job ran on the hand-started ComfyUI, which still answered after the app exited | 80 s | 1.09 GB | 6.8 GB |
| B | nothing on port 8188 | ✅ the app started its own ComfyUI (one startup in `comfyui.log`, no warning), ran the job and stopped ComfyUI on exit; port 8188 free afterwards | 137 s | 1.00 GB | 5.3 GB |

Both runs cut the house out identically (0.0/255 apart; BiRefNet also cut out the two front shrubs). A
direct check against the hand-started ComfyUI with INFO logging showed `load()` twice (the warning, then
"already running ... reuses it") and `shutdown()` logging "leaving the ComfyUI on http://127.0.0.1:8188
running: this app did not start it", after which ComfyUI still answered.

**Machine afterwards:** no ComfyUI, app or sampler running, ports 8000 and 8188 free, VRAM 2 MiB.

## 2026-12-10 — Review of the staging checks; KI-115: the multi-view angles don't move

A separate session checked the five commits from DV-137 to the KI-114 fix (`fcc1f9f`…`eccf9ff`) against the
raw evidence: each run's app output, `engines/comfyui/comfyui.log`, the `nvidia-smi` samples and the images.

- **The three fallbacks hold up.** In each forced run, ComfyUI's log has one Q5_K_S UNet load, one OOM, and
  after that only Q4_K_M: staging run C, 3 prompts, 1 Q5_K_S and 2 Q4_K_M loads; place run C, 6 prompts
  (lines, depth, cutout, then the three FLUX prompts), 1 Fill Q5_K_S and 2 Fill Q4_K_M loads; multi-view run
  B, 6 prompts, 1 Q5_K_S and 1 Q4_K_M load, kept resident for angles 2 and 3. The hold was in place from
  before each job started to its end (2,144 MiB for staging, 5,216 MiB for place and multi-view, including
  the hold's CUDA context).
- **The images match their descriptions** (furnish leaves the room empty, KI-109; place draws a slim
  wooden chair, KI-113; Q4_K_M and Q5_K_S near-identical), apart from multi-view, below. The mock-map
  staging runs (A, C) also turned the doorway into a shelf niche and laid a patterned rug over the floor.
- **The ledger tally recounts** to 37 pass, 7 partial, 217 pending, 28 retired (289 rows).
- **The KI-114 fix reads correctly.** `is_running()` now makes a 2 s HTTP check while an outside ComfyUI is
  in use, but it is called only on load, start, shutdown and the dev-mode release.
- **Suite** from a local-disk copy: **1,834 passed**, 0 failed (12 min 40 s). No secrets, `hf_home/` or
  `model_store.local` in the commits.

**KI-115 (new, high): the multi-view angles don't move.** The DV-151 entry said each angle showed the room
"from a modestly shifted viewpoint". Measured, it doesn't. In both 3-angle runs (A on Q5_K_S, B on Q4_K_M) and
the 1-angle LoRA run, every angle lines up with the staged still at a (0, 0) shift: phase correlation on the
edge maps, which finds a test 40 px shift exactly. Each angle is about 5/255 from the still on average, and
the window, door and switch sit on the same pixels. The cause is in `_real_render_angle`: only the depth map
is warped, and the img2img starts from the unwarped still at denoise 0.45, which holds the composition. The
mock path warps the still itself, which is why the suite and `multiview_demo.py` never showed it.

DV-151 and DV-150 still pass: they test memory, not the camera move. DV-148 and DV-149 stay pending, with
their notes corrected; DV-149 is blocked on KI-115. The fix is the owner's call (options in KI-115).

**Docs corrected:** this log's DV-151 entry, DV-148, DV-149 and `PROJECT_STATUS.md`. No code changed, so the
suite count stays 1,834.

## 2026-12-10 — KI-112 and KI-110 fixed; the Q4_K_M VRAM estimates raised

The owner chose these the same day, after a review of the options for each staging issue. That review also
settled which fixes to try for KI-109, KI-111, KI-113 and KI-115; a separate session is working on those
(`PROJECT_STATUS.md` §6). This entry covers code and tests only: that session had ComfyUI and the GPU, so
nothing here ran on the card. The work was done in a separate git worktree
(`/home/kasm-user/wt/OfflineAI-oom`, branch `oom-fallback-fixes`) so the two sessions' edits couldn't mix.

**KI-112: an OOM that ComfyUI swallowed now reaches the fallback.** In DV-145 run B, ComfyUI's own VAE encode
of the Union hint ran out of memory and its tiled retry ran with the VAE weights still on the CPU. The job
failed with `RuntimeError: Input type (CUDABFloat16Type) and weight type (CPUBFloat16Type) should be the
same`, which the driver didn't count as an OOM. `comfy_driver._classify_execution_error` now counts that
message (a CUDA input meeting CPU weights, in the current and the older torch wording) as a
`ComfyOutOfMemoryError`, with a note naming KI-112 in its text. So the service frees VRAM and retries on
Q4_K_M, as for any other OOM. The match is narrow: the reverse direction (CPU input, CUDA weights) and
GPU-only mismatches stay plain errors, and a false match costs one pointless retry that fails with the same
text. The other option, patching ComfyUI so its tiled retry moves the VAE back to the GPU, was not taken: it
would be one more patch to carry across ComfyUI upgrades.

**KI-110: a plain message when Q4_K_M runs out too.** The staging, place-furniture, multi-view and touch-up
jobs now end with "Not enough GPU memory to finish this job, even on the smaller model. Close other programs
that use the GPU and try again." instead of torch's multi-line text (`OOM_AFTER_FALLBACK_MESSAGE` in
`virtual_staging/service.py`). Every Flux pass in those four jobs runs the Q5_K_S → Q4_K_M fallback, so an
OOM that reaches the service has already been retried on Q4_K_M (or was running on it). The log keeps
ComfyUI's full text, and other errors keep their own. Touch-up wasn't named in the KI-110 row, but it has the
same fallback, so it gets the same message.

**The Q4_K_M VRAM estimates.** `IMAGE_STUDIO_CN_Q4KM_BASE_VRAM_GB` 6.9 → 9.1 GB and
`IMAGE_STUDIO_PLACE_Q4KM_BASE_VRAM_GB` 7.4 → 9.6 GB: each is now its Q5_K_S figure minus 1.4 GB. The old
figures implied a 3.6 GB saving where the card shows ~1.4 GB (the GGUF files differ by 1.35 GB). They feed
only the VRAM meter, the jobs' `est_*` meta and the Model Manager's pre-check. Against what was measured
(all with `--highvram`; the Q4_K_M runs had a second process holding VRAM, so the figures are ComfyUI's share):

| Pass | Old estimate | New estimate | Measured |
|---|---|---|---|
| Staging geometry, Q4_K_M | 11.9 GB | 14.1 GB | ~13.0 GB (DV-137) |
| Staging reference, Q4_K_M | 8.5 GB | 10.7 GB | ~11.65 GB (DV-137) |
| Placement, Fill Q4_K_M | 9.9 GB | 12.1 GB | ~10.7 GB (DV-145) |
| Identity, Fill Q4_K_M | 9.0 GB | 11.2 GB | ~10.0 GB (DV-145) |
| Multi-view angle, Q4_K_M | 9.4 GB | 11.6 GB | ~9.6–10.7 GB (DV-151) |
| Sketch at 1536², Q4_K_M | 9.4 GB | 11.6 GB | ~12.2 GB (DV-094) |

Most are now a little high, like the Q5_K_S estimates; the staging reference pass and the 1536² sketch stay
~0.6–1 GB low, as their Q5_K_S counterparts can be. Touch-up's Q4_K_M estimate is the Fill base alone, 9.6 GB.

**Tests.** In `tests/test_comfy_driver.py`: `test_classify_execution_error_counts_the_ki112_device_mismatch_as_oom`
(the DV-145 run B text, verbatim) and `test_classify_execution_error_keeps_other_device_mismatches_generic`. A
new `tests/test_virtual_staging_oom.py` (six tests): staging, place, multi-view and touch-up each run out on
Q5_K_S, then on Q4_K_M, and end with the plain message (and the log keeps the torch text); a failure that
isn't an OOM keeps ComfyUI's text; and the DV-145 run B payload on the placement pass now retries on Fill
Q4_K_M and completes with both passes on it. The new staging tests have their own file so they can't collide
with the staging session's changes to `test_virtual_staging.py`. Full suite from the worktree on the container disk (the app's venv, `OFFLINE_AI_COMFY_PORT=18188` so no test
could reach the staging session's ComfyUI on 8188): **1,841 passed, 1 failed** of 1,842, in 44 min. The
failure was `test_full_verify_all_checks_pass_in_mock_mode`, at P0-13 ("Release VRAM returns the meter to
baseline"): it reads the real card through NVML, and the staging session's job moved the card from 11.81 to
12.34 GB during the check. Re-run alone (with `CUDA_VISIBLE_DEVICES=` too, which NVML ignores) it passed. It
touches nothing changed here; run it while the GPU is idle.

**Still to do on the card**, once the GPU is free: DV-145 run B again (`--highvram`, 5.5 GiB held), to see
the KI-112 case retry on Fill Q4_K_M; and a double OOM (DV-137 run B's 3.0 GiB hold), to see the KI-110
message in the UI.

## 2026-12-11 — The staging quality fixes: KI-109 (furnish, restyle), KI-111, KI-113, KI-115

The owner's brief: fix §6 item 1's staging quality issues in order (KI-115, KI-109, KI-111, KI-113), then
re-run multi-view on a furnished room. Every change was compared side by side with the 2026-12-10 result
and shown to the owner before a default changed. Each fix was confirmed on at least two more rooms and a
second seed, and every output image was looked at. Out of scope: KI-110, KI-112, try-on and everything after
it in §6.

**Where the bring-up material is:** `/workspace/bringup_inputs/staging/` (not in the repo):
- `inputs/`: the made test photos (three empty rooms, two furnished rooms, two houses), the armchair and
  sofa photos and the art-deco reference;
- `tools/`: the experiment harness (`ki109*.py`, `ki111.py`, `ki113.py`, `ki115.py`, `mvwarp.py`,
  `measure.py`, `overlay.py`), the one-job-at-a-time queues `queue_r4.sh`…`queue_r17.sh`, `run.sh` (time
  window + peaks), `sampler.sh` (`nvidia-smi` and the cgroup's `total_rss` every 2 s), `comfy_start.sh`,
  `dropcache.py`, `sheet.py`;
- `exp/NOTES.md`: every round's findings (rounds 4–17);
- `exp/DECISION_*.png`: the comparison sheets the owner chose from;
- `exp/ki109/`, `exp/ki111/`, `exp/ki113/`, `exp/ki115/`: the harness and app outputs;
- `exp/app17/`: the final confirmation through the app, with a sheet per job;
- `exp/runs/*.window`, `*.out`: each job's window, peaks and app output.

**Method.** As on 2026-12-10: ComfyUI 0.47 started by hand with `--highvram` so the peaks compare, one job
at a time, `nvidia-smi` every 2 s for VRAM (the whole card), the cgroup's `total_rss` for RAM, 1024×768
photos at the 1024 working edge. The harness drove ComfyUI directly for the sweeps. The confirmations went
through the app: `scripts/test_staging.py` with `OFFLINE_AI_COMPONENT_MODES=comfy=real,structure=real,vlm=real`,
`--timeout 3600`.

**What the sweeps showed (rounds 4–16).**
- **KI-109, furnish and restyle.** Ending the ControlNets early (`end_percent` 0.4–0.6) or dropping depth
  did not furnish the empty room. FLUX.1-Fill inpainting a band over the floor did. Without depth the
  wall-floor line moved; depth 0.75 inside Fill held it. Fill repainted the dining room's polished concrete
  as wood on both seeds. A generic "keep the floor" phrase didn't help; naming the actual floor ("on the
  existing polished grey concrete floor") did.
- **KI-109, exterior.** Per-pixel denoise (Differential Diffusion) and a lower guidance worked on one house
  and seed but not on all four combinations: one went illustrative, one lost its front path. The owner kept
  the exterior recipe.
- **KI-111.** The IP-Adapter never carried the reference's look: v1 or v2, any weight, stacked or
  sequential, with or without Fill. A written description of the reference in the palette's place did.
  The VLM's JSON-fields reply carries style, colours and materials without naming furniture or walls.
- **KI-113.** Pasting the cutout into the mask, then one Fill + IP-Adapter pass, kept the piece. Of v2 at
  1.0 with denoise 0.50, 0.65 and 0.80: 0.80 reshaped it and 0.50 kept the paste's flat light; v1 at 0.9
  looked about the same as v2.
- **KI-115.** Option C was approved by the owner on 2026-12-10: each angle is re-rendered from the warped
  full frame, and the uncovered strip is filled, then re-drawn at denoise 1.0 through Differential
  Diffusion. A flat-filled depth strip made FLUX draw a frame line, so the depth strip now continues the
  map's slope and eases off. step_back still drew a frame on two rooms, so with the owner's OK the default
  angles became pan left, pan right and step closer.

**The six changes (owner's OK: "go ahead with all six").**
1. **Furnish** = `fill_band.json` (the old placement graph, renamed): Fill Q5_K_S inpaints from 45 % of the
   height down, with Union depth 0.75, guidance 30, 28 steps, one pass, est 13.5 GB.
2. **The VLM names the floor** (Qwen2.5-VL, new `describe.py`). "on the existing <floor> floor" goes into
   the furnish and restyle prompts. A bad reply gives no phrase and a warning; the descriptions are cached
   per image, so refine-again doesn't reload the VLM.
3. **Place** = paste the cutout into the mask (94 % of its box, aspect kept, standing on its bottom edge),
   then ONE `place_furniture_ip.json` pass: IP-Adapter v2 at 1.0, denoise 0.65, est 12.6 GB.
4. **Restyle** = the same recipe from 40 % down at depth 0.5.
5. **A style reference** is described by the VLM as JSON fields, which replace the palette in the prompt.
   `staging_ref.json` is removed.
6. **Multi-view** default angles: pan left, pan right, step closer (step back moved to 4th).

Also:
- `fill_band_lora.json` for the style LoRA.
- The sliders on the new recipe: fidelity scales the depth strength, creativity moves the band's top.
  Only the defaults are measured.
- The UI shows the floor that was read and "in the style of the reference".
- `test_staging.py` prints the descriptions and the prompt.
- `verify_phase3.py` P3-05/06/08/09 were rewritten for the new recipes.
- The mock multi-view path runs the same warp as the real one.

During the confirmation run, after job 2, two small changes. The describe call is now greedy (temperature
0, was 0.2): the same empty room had come back "light oak boards", then "light brown wooden planks". A
trailing plural is made singular, so the phrase reads "light oak board floor". Jobs 3–14 ran with both.

**The confirmation through the app (round 17, `exp/app17/`, seed 20261210 unless named):**

| Job | Time (job) | Peak VRAM | Peak RAM | Seen |
|---|--:|--:|--:|---|
| furnish empty living room | 352 s | 11.20 GB | 8.7 GB | sofa + chaise, rug, lamp, plant; oak kept; lines kept |
| furnish empty living room, s4242 | 350 s | 11.23 GB | 8.8 GB | lounge chairs, sofa, TV wall; floor browner than the photo's oak |
| furnish empty bedroom | 370 s | 11.16 GB | 8.6 GB | bed, nightstands, lamps; grey carpet kept |
| furnish empty bedroom, s4242 | 366 s | 11.29 GB | 8.6 GB | bed, dresser; the headboard stands in front of the closet |
| furnish empty dining room | 357 s | 11.20 GB | 8.8 GB | table + 8 chairs; **concrete kept** |
| furnish empty dining room, s4242 | 355 s | 11.23 GB | 8.8 GB | concrete kept; chairs malformed |
| restyle furnished living room | 341 s | 11.20 GB | 8.6 GB | rug and coffee table swapped; sofa keeps its shape (16.7/255) |
| restyle furnished bedroom | 362 s | 11.23 GB | 8.9 GB | bedding and nightstands re-drawn (9.1/255) |
| furnish + art-deco reference | 361 s | 11.23 GB | 8.8 GB | pink sofa, marble + brass table, green velvet chair |
| place armchair, living room | 422 s | 10.17 GB | 11.0 GB | the mustard armchair; 0 px changed outside the mask |
| place sofa, living room | 418 s | 10.20 GB | 11.2 GB | the teal two-seater; 0 px outside |
| place armchair, bedroom | 435 s | 10.88 GB | 11.0 GB | the mustard armchair; 0 px outside |
| furnish + interior LoRA 0.8 | 392 s | 11.52 GB | 8.8 GB | another arrangement, no LoRA look; 47 % slower sampling |
| multi-view, 3 angles, on the first furnish | 499 s | 11.26 GB | 8.9 GB | pan ±146 px, step closer 1.051×, same furniture |

Times are from a cold start: every job's script calls `release_all` first, so ComfyUI reloads the text
encoders and the GGUF from `/workspace` (a place job: 391 s in ComfyUI, 92 s of it sampling). The VLM
started in ~33 s and answered in ~1.9 s (4.7 s for floor + reference), and it stopped before FLUX loaded.
The three placements are pixel-identical to the harness runs the owner approved. The line-map overlays put
walls, windows, doors, closet, arch and mouldings on the photo's lines; top-60 % recall is within 0.01–0.08
of each photo's own.

**Residuals, recorded in the rows:**
- per seed: the bedroom's headboard in front of the closet, malformed dining chairs;
- restyle swaps only what is low in the frame;
- a reference's wall colour doesn't carry (the band never repaints the walls);
- placed pieces' details drift (rolled arms come out squared, walnut legs black) and their contact shadows
  are faint;
- the pans invent a doorway or a sconce in the uncovered strip;
- the LoRA shows no style of its own.

**Known issues:**
- KI-109 fixed for furnish and restyle; exterior open.
- KI-111, KI-113 and KI-115 fixed.
- KI-089 noted: Place on v2, staging has no adapter.
- KI-104 noted: no sequential passes left in staging or Place.
- KI-044 noted: `staging_ref.json` removed.
- KI-116 (ComfyUI's RAM-pressure cache) left open by the owner.

**Ledger:**
- pass: DV-148, DV-149, DV-164;
- partial: DV-133, DV-134, DV-139, DV-141, DV-142, DV-161;
- notes added: DV-136, DV-137, DV-140, DV-143, DV-146, DV-147, DV-150, DV-152;
- `VERIFY_PHASE3.md` §4, §5 and §12 rewritten for the one-pass recipes, with the real peaks.

Tally: 40 pass, 13 partial, 208 pending, 28 retired (289 rows).

**Suite** from a local-disk copy (`CUDA_VISIBLE_DEVICES=""`, `OFFLINE_AI_COMFY_PORT=18188`): **1,858
passed**, 0 failed. `verify_phase3.py` in mock mode: PASS (17 passed, 1 skipped), peak 15.50 GB (exterior).

**At the end:** this session's ComfyUI (started by hand) and the sampler were stopped. The card was at 2 MiB,
ports 8000, 8188 and 8080 were free, and no llama-server was running.

## 2026-12-11 — KI-112 and KI-110 seen on the card; the `fill_band` fallback forced (DV-137, DV-145)

The two on-card re-checks left open by the 2026-12-10 code fixes, run once the staging session had
freed the GPU. Same method as DV-137 and DV-145: ComfyUI 0.47 started by hand with `--highvram` (so an
OOM is a real `torch.OutOfMemoryError`), a second process holding VRAM (`torch.empty` on cuda), one job at
a time, `nvidia-smi` every 2 s for VRAM, the cgroup's `total_rss` for RAM, GB = MiB ÷ 1000.
`scripts/test_staging.py furnish` through the real `POST /api/image_studio/staging/furnish` with
`OFFLINE_AI_COMPONENT_MODES=comfy=real,structure=real,vlm=real`, `--timeout 3600`, the made empty living
room (1024×768), style modern, room living room, seed 20261210. Outputs, logs and the comparison sheet are in
`/workspace/bringup_inputs/staging/exp/oom_recheck/` (not in the repo).

Place no longer runs the Union-hint pass that hit KI-112 (it is paste + one Fill/IP-Adapter blend since
2026-12-11). That graph lives on as `fill_band.json`, which furnish and restyle use: Fill Q5_K_S + Union
depth at 1024×768. So the KI-112 case was re-run as a furnish with the hold from DV-145 run B.

| Run | Hold (with its CUDA context) | Result | Time (job) | Real peak VRAM | Peak RAM |
|---|---|---|---|---|---|
| A: furnish | 5.5 GiB (5,718 MiB) | ✅ **KI-112's error, now caught**: Q5_K_S failed with the device mismatch, the service freed VRAM and retried on Fill Q4_K_M, which completed | 492 s | 15.86 GB card; Q4_K_M sampled at 15.45 GB card, ~9.73 GB of it ComfyUI's | 7.7 GB |
| B: furnish | 7.0 GiB (7,254 MiB) | ✅ **KI-110's message**: Q5_K_S and then Q4_K_M ran out of memory loading the Fill model; the job ended with the plain message | 439 s | 15.93 GB card | 8.8 GB |

**Run A (KI-112).** Structure maps 17 s (M-LSD 3.4 s, depth 13.9 s); the VLM started in 34 s with the hold in
place, read the floor as "light oak board" in 2.0 s and stopped before FLUX loaded. The band pass loaded Union
depth (2,042 MB) and Fill Q5_K_S (8,031 MB) completely. At step 0 the Union hint's VAE encode needed room:
ComfyUI partly unloaded the Fill model (8,031 → 4,847 → 1,849 MB), logged "Ran out of memory when regular VAE
encoding, retrying with tiled VAE encoding", and the tiled retry failed with `RuntimeError: Input type
(CUDABFloat16Type) and weight type (CPUBFloat16Type) should be the same`, exactly as in DV-145 run B (200 s in
ComfyUI). This time the driver logged it as a `ComfyOutOfMemoryError` with the KI-112 note, and the service
logged

    staging staging_furnish: Q5_K_S OOM (Input type (CUDABFloat16Type) and weight type (CPUBFloat16Type) should be the same
    ) -- freeing ComfyUI VRAM and retrying on Q4_K_M (flux1-fill-dev-Q4_K_M.gguf)

called `/free` 24 ms later and resubmitted with only the Fill loader's `unet_name` swapped. Fill Q4_K_M
(6,749 MB) and Union loaded completely. At the hint encode ComfyUI again unloaded part of both
(the Fill model to 3,175 MB) and reloaded them, this time without an error. It sampled 28 steps at
3.0 s/step, partly unloaded again for the VAE decode (torch's allocator logged "recovered from an
allocation failure by trimming the pool"), and finished in 232 s. The job completed with `meta.base == "Q4_K_M"`,
`downgraded == true`, the one `fill_band` pass on Q4_K_M (est 12.1 GB) and the phase "Staged — furnish
(Q4_K_M fallback)"; `--expect-q4km` printed `Q4_K_M FALLBACK OK`. Against the staging session's Q5_K_S
furnish with nothing held (same room and seed; its floor phrase said "boards", from before the describe
call went greedy, so the prompts differ by one word): 3.1/255 mean, 0.1/255 above the band, 5.6/255 in it.
The same sofa and chaise, rug, lamp, tall plant and radiator on the kept oak floor; small differences only (a
plant on the window sill, the chaise on legs).

**Run B (KI-110).** The hold, 7.0 GiB, was sized from run A: Q4_K_M sampled at ~9.73 GB and a 7.25 GB hold
leaves ComfyUI about 9.0 GB. The VLM (~7.4 GB) still fitted. Union loaded, then loading Fill Q5_K_S ran out
of memory (`torch.OutOfMemoryError`: 8.30 GiB allocated, 4.5 MiB requested, device limit 15.58 GiB) after
209 s; the service logged the `Q5_K_S OOM ... retrying on Q4_K_M` line, called `/free` 29 ms later, and
the Q4_K_M retry ran out of memory at the same point (8.31 GiB allocated) after 174 s. No third try. The job
ended `status=error` after 439 s with the error **"Not enough GPU memory to finish this job, even on the
smaller model. Close other programs that use the GPU and try again."** and the phase "Failed". The log kept
ComfyUI's full torch text (`staging furnish job ... failed: ComfyUI node 'KSampler' (id 3) failed:
torch.OutOfMemoryError: ...`). The staging pane copies `job.error` as is into its error line
(`showJobError("staging", message)` in `frontend/js/image_studio.js`), so that sentence is what the user
sees; no browser was opened.

**What this settles:**
- **KI-112**: verified on the card. The swallowed OOM now reaches the fallback, and on the same graph and
  hold that failed in DV-145 run B the job finished on Q4_K_M.
- **KI-110**: verified on the card. A double OOM ends with the plain message.
- **DV-137**: the furnish fallback on the Fill base (`fill_band`), with only the Fill loader swapped, has now
  been forced on the card; before this it was tested in the suite only.

The Fill Q4_K_M estimate for this pass (12.1 GB) is ~2.4 GB above what ComfyUI used while sampling (~9.73 GB)
and ~2.0 GB above its peak (~10.1 GB: 15.83 GB on the card minus the hold), so it errs high, like the
Q5_K_S estimate (13.5 GB against 11.2 GB measured).

No code changed; the suite was not re-run (docs only).

**At the end:** this session's ComfyUI (started by hand), the hold and the sampler were stopped. The card
was at 2 MiB, ports 8000, 8188 and 8080 were free, and no llama-server was running.

## 2026-12-11 — Docs checked for the move to a second Ubuntu GPU machine; ComfyUI pinned

The owner is continuing the real-hardware bring-up on another Ubuntu GPU machine. Every doc was checked
against the code and the pod's install, so that the new machine can be set up from the repo alone.
No job ran on the GPU. The only live check: ComfyUI started by hand (local venv copy, answered in ~45 s)
for `scripts/check_workflows.py`, which gave **44/45** against 1,606 node types with the recipes as of
2026-12-11 (`fill_band*.json` in, `staging_ref.json` out). Only `tryon_mask.json` fails (KI-049), as
before; ComfyUI was then stopped (card 2 MiB, ports 8000, 8188 and 8080 free).

**Already current:** `BRINGUP_LOG.md`, `KNOWN_ISSUES.md` and the ledger rows (every 2026-12-11 result is
in them), `MODEL_SOURCES.md`, and the downloaders: `core`, `fill` and `reference` include the Q4_K_M
fallbacks and the v2 IP-Adapter. No pod-only path is hard-coded in `backend/`, `scripts/` or `tests/`
(only `localize_comfyui_venv.sh`'s default `/tmp/oa-local`, which is meant for the pod). `main` matched
`origin/main`.

**Stale or missing, now fixed:**
- **`setup_comfyui_linux.sh` installed upstream master** of ComfyUI and every pack, so "run it to
  reproduce" (`COMFYUI_CUSTOM_NODES.md`) wasn't true: a new machine would get untested code, and the
  KI-088 patch might not apply. It now checks out the commits verified here (ComfyUI 0.47.0 `237920d`
  and the ten packs, full hashes in the script). `LATEST=1` takes upstream master instead. The clone
  helper now moves a clone by fetch + detached checkout, which also works from a pinned (detached) clone
  where `git pull` would fail. A clone already at its pin is left alone, patch included. Tested on scratch
  clones (fresh + pin, re-run with the patch applied, `UPDATE=1` to master, back to the pin); the pod's
  own ComfyUI wasn't touched. GitHub serves a full commit hash to a shallow fetch, and the x-flux patch
  applies at the pinned commit.
- **`INSTALL_LINUX.md`:**
  - New §0, what a new machine needs: a driver for CUDA 13.2 (both venvs get PyPI's torch 2.15.0+cu132,
    and on an older driver it installs fine but can't use the GPU), ffmpeg/ffprobe on `PATH` (never
    listed before), uv from its installer (`pip install uv` is blocked on Ubuntu 23.04+), ~180 GB free
    disk (the models take 139 GiB on the pod), RAM, and the HF login.
  - `pytest` added to the `env/` install, since nothing installed it.
  - The CUDA apt repo now follows the Ubuntu release, and llama.cpp is pinned to the tested commit
    `8387d233a` (build 13063).
  - Stage 2 models: "~45 GB" → ~73 GB (~89 GB with video, try-on and styles), with sizes per group.
  - "Don't leave a manual ComfyUI running" replaced by the KI-114 behaviour.
  - The 2026-12-08 "verified so far" replaced by a pointer to `PROJECT_STATUS.md`.
- **`PROJECT_STATUS.md`:**
  - New §4a, the move checklist: clone, don't copy the venvs or `model_store.local`; install; check; copy
    `/workspace/bringup_inputs/staging/inputs`, `tools`, `make_inputs.py` and `exp/NOTES.md` (not in the
    repo); record the machine; which pod advice doesn't apply.
  - The ledger tally was still the 2026-12-10 one (37/7/217/28). It is now 40 pass, 13 partial, 208
    pending, 28 retired; phase 3 12/6/19/0.
  - The test command made machine-neutral, and the last run updated to 1,858 (it said 1,734/1,729).
  - The pod-only notes and the OOM holds are labelled as such.
- **`README.md`:** the test count updated (1,729 → 1,858) and the Image Studio status widened.
- **`KNOWN_ISSUES.md`:** KI-112's status now starts "fixed (…; verified on the card 2026-12-11)".

**For the new machine:** the pod's peaks, timings and OOM holds belong to its RTX 2000 Ada 16 GB and its
29.5 GB RAM cap. Re-measure on the new hardware before comparing, and add the machine to
`PROJECT_STATUS.md` §4 and to this log on the first session.

No test reads the edited files; the suite was not re-run (docs and a shell script only).

## 2026-12-11 — Second machine set up from the repo (Steps 0–2); staging reproduces the pod's result

**Machine (call it "machine 2" in ledger notes):** a Kasm desktop container, Ubuntu 20.04.5 (x86_64),
NVIDIA **RTX 2000 Ada 16 GB** (70 W), driver 595.112.07 / CUDA 13.2, 48 cores, system Python 3.8.10. The
container's RAM limit is **31.0 GB (28.9 GiB)** by cgroup v1 (`memory.limit_in_bytes`); `free` shows the
host's 251 GB. The repo lives on the container's own **local overlay disk** (251 GB, 137 GB free after
Stage 2), not network storage, so the pod-only advice (`localize_comfyui_venv.sh`,
`OFFLINE_AI_COMFY_PYTHON_EXE`, `model_store.local`, copying the tree to `/tmp` for the tests) is not used
here. Whether this disk survives the Kasm session being torn down is not known yet: treat it like the pod's
container disk until proven otherwise. Same GPU model, driver and OS as the pod, so its numbers compare
directly with the pod's, apart from RAM (31.0 vs 29.5 GB) and disk speed.

**Install, by `PROJECT_STATUS.md` §4a and `INSTALL_LINUX.md` §0–§4, from a fresh clone:**
- apt `build-essential git curl ffmpeg`; uv 0.13.14 from its installer; `env/` on uv's Python 3.12.16 with
  `requirements.txt` + `huggingface_hub` + `pytest`. The whole UI then ran in mock mode.
- llama.cpp at `8387d233a` (build 13063) with CUDA 12.8 from NVIDIA's `ubuntu2004` repo and cmake 4.5.1
  (`uv tool install cmake`), `CUDA_ARCHITECTURES=89`. **The first build failed:** `ggml-cuda.cu:100: fatal
  error: nvml.h: No such file or directory`. `nvml.h` comes in `cuda-nvml-dev-12-8`, which the §3a apt line
  didn't list (the pod must have had it from an earlier install). Added to `INSTALL_LINUX.md` §3a; with it
  the build passed. The build's "UI: download dist.tar.gz.sha256 ... failed" line is harmless: it embeds
  the UI assets from the source instead.
- `download_all.py --phase 1`: all four files pass the integrity check (10.6 GB).
- `setup_comfyui_linux.sh` at the pinned commits (ComfyUI 0.47.0 + the ten packs; the x-flux patch applied),
  then `download_comfy_models.py` groups `core tools control reference faces fill preproc styles tryon` plus
  `--only flux_ip_adapter_v2 flux_q4km fill_q4km`: every file OK (`engines/comfyui` 79 GB). The `video`
  group (12.9 GB, Stage 4) followed after the checks below: `wan2.2-ti2v-5b-Q8_0.gguf` 5.40 GB,
  `umt5-xxl-encoder-Q8_0.gguf` 6.04 GB, `wan2.2_vae.safetensors` 1.41 GB, all OK (124 GB of the disk then free).

**Checks:**

| Check | Result |
|---|---|
| `verify_offline_install.py --require-models --phase 1` | PASS |
| `test_comfy_driver.py` | OK; the whole run, ComfyUI's cold start included, took **35 s** (pod: ~10 min from `/workspace`, ~97 s from a local venv copy) |
| `check_workflows.py` (ComfyUI started by hand, up in 11 s) | **40/45** against 1,606 node types: `tryon_mask.json` (KI-049, as on the pod) and the four recipes that need the Wan files not yet downloaded (`wan_i2v`, `wan_t2v`, `wan_v2v`, the staging `sweep.json`). After `--group video` was fetched, re-run (ComfyUI up in 13 s): **44/45**, only `tryon_mask.json` fails, as on the pod |
| `test_generate.py t2i` (1024², random seed, fp8) | a correct photo-real render in **179 s** job time (cold model load included); peak VRAM **11.94 GB** by `nvidia-smi` sampled every 2 s (the Model Manager's estimate 14.5 GB); cgroup `total_rss` peak 15.6 GB |
| `test_staging.py furnish` on the transfer bundle's `empty_room.png`, `--style modern --room living_room --seed 20261210`, comfy + structure + VLM real, the app starting ComfyUI itself with default flags | complete in **230 s** wall (pod r17: 352 s); `fill_band` on Q5_K_S, no fallback; VLM floor "light oak board" in 1.65 s, llama-server ready in ~5 s (pod ~33 s); peak VRAM **10.90 GB** (pod 11.20 GB, there with `--highvram`); cgroup `total_rss` peak 6.6 GB (pod 8.7 GB). **The picture matches the pod's** `exp/app17/sheet_furnish_room_s20261210.png` "APP r17" panel: mean absolute difference **0.5/255** against that panel (the furnished result differs from the empty source by 25.3/255), i.e. the same sofa + chaise, radiator, side table, lamp, dried-grass vase, rug and light oak floor. Output in the transfer bundle's `exp/newmachine/furnish_room_s20261210/` (outside the repo) |

After each check the card was back to 2 MiB and ports 8000, 8188 and 8080 were free.

The transfer bundle (`staging_inputs_2026-12-11.tar.gz`, 45 MB) is unpacked at
`~/bringup_inputs/staging` on this machine; its scripts still name the pod's paths (`README_TRANSFER.md`).
No ledger row changes: these checks repeat rows the pod already passed.

**Test suite** (in place, not from a copy: `CUDA_VISIBLE_DEVICES="" OFFLINE_AI_COMFY_PORT=18188 env/bin/python
-m pytest -q`, GPU idle): first run **1 failed, 1,857 passed** in 7 min 36 s. The failure was
`test_download_all.py::test_check_only_reports_failure_in_sandbox`, which checked the repo's real model
folders and expected them empty; here the Phase 1 models are downloaded, so the check passed and the test
failed. A leftover of KI-084, which the 2026-12-07 fix missed; the pod never hit it because it ran the suite
from a `/tmp` copy without the model folders. Recorded as **KI-117** and fixed: the test now points
`--models-dir` / `--hf-home` at empty `tmp_path` folders (its file passes 42/42 both with and without the
models). Re-run: **1,858 passed, 0 failed** in 7 min 30 s, on a local disk (the pod: 12–45 min).

## 2026-12-11 — Machine 2: the Stage 2 smoke scripts made ready (KI-090)

Before the remaining Stage 2 checks (PROJECT_STATUS §6 item 1: try-on, Custom Subject, face swap and child
face, the staging leftovers, Storyforge), the scripts they run were read against the endpoints. Four gaps:

- `test_tryon.py` and `test_subject_infer.py` waited a fixed 900 s per job (KI-090). Both now take
  `--timeout S` (default 1800 s), which also raises the driver's per-prompt limit, as `test_generate.py` does.
- `test_tryon.py` saved nothing, and `--person` / `--garment` replaced **both** people and garments, so a real
  2 × 2 matrix couldn't run. It now takes `--person2`, `--garment2`, `--garment2-category`, painted masks per
  person and category (`--masks DIR`; the automatic mask still waits on KI-049, and with `tryon_mask` mock
  "auto" is the geometric placeholder), `--design-prompt` / `--design-category`, `--seed` and `--out`. The
  try-on and child-face APIs have no seed field (`service._edit_seed()` is random), so `--seed` pins it in the
  script's own process; the app is unchanged.
- `test_subject_infer.py`'s `upload` sent a 74-byte stand-in, not a real LoRA. It now takes `--upload-file`
  with `--trigger`, `--prompt`, `--seed`, `--strengths`, `--out`, `--verbose`, and two new cases: `switch`
  (VLM captioning, then a render: DV-116) and `release` (a render, then Release VRAM: DV-073). Cases named
  together share one process and the loaded base. The upload slot caps a file at 512 MB
  (`IMAGE_STUDIO_SUBJECT_INFER_MAX_UPLOAD_MB`), so the 612 MB pixar_3d and vector Storyforge LoRAs can't be
  uploaded; the cinematic (344 MB) and anime (44 MB) ones can. The store turns `_` into `-` in the id.
- `demo_faceswap_childface.py` works in mock mode only (drawn portraits, 120 s waits, a mock OOM step). New
  `scripts/test_faceswap.py` is its real-mode twin: `swap`, `swap-norestore`, `after-generate` (DV-118),
  `childface --ages ...`, with `--seed`, `--timeout`, `--expect-q4km`, `--out`.

Ten regression tests in `tests/test_smoke_scripts.py` (the 1800 s default and the per-prompt limit for all
three, the seed pin being undone, painted masks per person and category, a real-file upload feeding the
strength sweep, the caption-then-render switch, the face-swap matrix, `--expect-q4km`). The affected files
pass: `test_smoke_scripts.py`, `test_subject_infer.py`, `test_image_studio.py`, 241 passed. No GPU job ran.

The machine-2 harness (copies of the transfer bundle's `sampler.sh`, `run.sh`, `peak.py`, `comfy_start.sh`,
`hog.py` + `hold.sh` and `dropcache.py` with this machine's paths; the originals untouched) and the input
maker for these checks are in `~/bringup_inputs/stage2/` (not in the repo).

## 2026-12-11 — Machine 2: try-on, Edit on a real photo, Custom Subject, a node error, face swap and child face (KI-118…KI-123)

All on machine 2 (RTX 2000 Ada 16 GB, local disk), through the smoke scripts with `comfy=real`, against a
ComfyUI started by hand with the app's flags and offline environment. One job at a time; peaks are from
`nvidia-smi` every 2 s and the cgroup's `total_rss`. Every person in these pictures was made with the app's
own FLUX Generate (the inputs and the harness are in `~/bringup_inputs/stage2/`, not in the repo).

**Try-on (DV-097…102), `test_tryon.py`, seed 20261210, painted masks (`--masks`).** Two made people
(768×1024) × two made garments (a navy/white striped long-sleeve top, rust-orange trousers), then the
designer case. Each case runs from a clean baseline (the script leaves the product between cases), so each
reloads the Fill base and the text encoders: 202–216 s a case, of which sampling is ~60 s (30 steps at
2.0–2.1 s).
- Tops on both people (p1g1, p2g1): the stripes come through, face, trousers, shoes and background kept.
  The tops come out short-sleeved or sleeveless because the painted torso masks leave the forearms out (and
  p2g1's mask takes in the sweatshirt's sleeves, so the arms come out bare). Plausible.
- Trousers on the man (p2g2): rust-orange trousers in place of the khakis, a slightly slimmer cut. Plausible.
- Trousers on the woman (p1g2): first came back as blue jeans, slimmer and cuffed, on seed 20261210 and
  on 4242. The painted mask was narrower at the hips and left the jeans' edges in view, and the model
  continued them. With a mask over the whole width of the jeans, hands included (same seed, 12.3 GB), the
  rust-orange trousers transfer cleanly. KI-122, closed: the mask, not the model.
- Designer (DV-102): "a forest-green quilted bomber jacket" generated on fp8 (198 s, 12.2 GB on the card),
  then `image_primary` (14.5 GB on the meter) unloaded before `image_inpaint` (11.0 GB) loaded; never both.
  Worn on the man: the quilting, zip, ribbed collar and hem come through; short sleeves (mask), and the
  model invented tattoos on the bare forearms inside the mask. The generated garment itself is soft-focus.
- Outside the mask the result matches the person photo to within the VAE round trip: mean 1.8–2.3/255,
  0.8–1.3 % of pixels over 8/255, ≤ 0.07 % over 24/255. Not pixel-identical: the result isn't pasted back
  onto the photo (Place My Furniture's is).
- Peaks: 12.3–14.1 GB VRAM per case (meter 11.0 GB, only `image_inpaint`), RAM 15.8–17.1 GB.
- `tryon.json` ran with no node error (`ImageConcanate`, the `SolidMask`/`MaskComposite`/`ImageCrop` chain,
  `LoraLoaderModelOnly` with `catvton-flux-lora.safetensors`, `InpaintModelConditioning`). The automatic
  mask (DV-098, `tryon_mask.json`) still waits on KI-049.

**Edit on a real photo (DV-082…089), `test_edit.py all --image <a made café portrait>`.** Every recipe ran
on the real ComfyUI with no node error (DV-088): inpaint 188 s, outpaint 206 s, replace-background 162 s
(each cold-loads the Fill base), remove-background 3.9 s, upscale 2.4 s (2×) and 9.8 s (4×), face restore
2.2 s. Peak 13.0 GB; each base-independent tool ran with only its own model resident.
- Remove-background (DV-084): a clean matte on a real photo — fine hair strands kept, no halo, the cup and
  saucer kept with the subject; alpha 0–255.
- Outpaint right (1024→1424): the window and the street continue, no visible seam.
- Upscale 2×: sharper than bicubic (eyelashes), slightly painterly.
- Face restore at 0.7 on a clean FLUX face changes little (mean 0.43/255, all inside the face box).
  On a deliberately blurred and noisy copy of a made portrait it does its job: at 0.3 a slight
  sharpening, at 1.0 a sharp face and hairline (the hand and sweater stay blurred), partly invented: close to
  the original, but the eyes and smile are not quite hers. 9 s a run, peak 0.4 GB.
- Inpaint and replace-background **follow the photo more than a short prompt**. The script's built-in
  ellipse lands on the face here; Fill redrew the face (with glasses) rather than "a colourful hot air
  balloon". Replace-background with "a sunlit beach at golden hour" drew another café interior. The prompt
  does reach the sampler (ComfyUI's history: `CLIPTextEncode` → `FluxGuidance` 30 →
  `InpaintModelConditioning` → `KSampler`), so the wiring is right. On the pod (2026-12-08) both worked on
  made images with little context. Follow-ups
  (`test_edit.py` gained `--prompt`, `--mask` and `--seed`): with a painted mask over the cup and "a tall
  glass of fresh orange juice", inpaint drew exactly that, in the hand, with the café light on it (163 s;
  outside the mask mean 2.25/255, 0.02 % of pixels over 24/255). Replace-background with the short beach
  prompt on a second seed drew a café again; with a full sentence that also describes the person ("…a woman
  with long red hair sitting on a sunlit beach at golden hour, the sea behind her") it drew a sunset sea on
  one side and kept the café window on the other. The table edge, the window ledge and the indoor light
  left around the subject pull Fill back indoors (KI-121, the owner's call). Peaks 13.2–14.0 GB.

**Custom Subject inference (DV-111…116, DV-073), `test_subject_infer.py`.** No subject LoRA has been
trained yet, so (the owner's choice) Storyforge's style LoRAs stand in for one: the cinematic LoRA (344 MB,
trigger "flmft photo style") and the anime LoRA (45 MB) went in through the upload slot (DV-115; stored as
`cinematic-storyforge-sty` and `anime-storyforge-style-l`, the id slugged from the label), plus the
store's `interior_style`. All resolve from the app's store through `extra_model_paths.yaml` (DV-114).
Same prompt and seed with and without each LoRA:
- The cinematic LoRA visibly steers the render (a lit bridge in place of a neon street, cooler, flatter,
  film-like grading), and the strength slider tracks: 0.2 is almost the plain render, 0.8 takes the LoRA's
  composition and grading, 1.4 is darker and more graded still (DV-112).
- The anime LoRA with a plain prompt leaves a photoreal fox: it needs its style words, which Storyforge adds.
  `interior_style` changes the room but has no style of its own (as DV-139 found for staging).
- Plain fp8 1024² peaked at 14.66 GB cold, the LoRA renders at 12.55–14.31 GB, only `image_primary` loaded;
  warm renders 69 s, cold 179–186 s (DV-113). An unknown LoRA id gets a clean 404.
- Release (DV-073): a LoRA render, then `POST /api/vram/release`: `release_all` → ComfyUI `/free`, and the card
  fell from 11.9 GB to 0.38 GB within 2 s; ComfyUI still answered afterwards.
- Captioning with the real VLM: three made photos captioned in 13 s with the trigger word first, sensible
  captions. Then an Infer render with the cinematic LoRA (DV-116): the log shows the VLM unloaded
  and `llama-server` stopped before `image_primary` loads; the card went from 7.4 GB to 0.15 GB, then the
  fp8 base (12.3 GB peak, 195 s cold). A woman in a red raincoat on a wet street at night, with the LoRA's
  lit bridge.
DV-111 stays partial: a trained subject's likeness is still owed.

**A node error (DV-074).** An 8×8 `EmptyImage` into core `ImageBlur` with `blur_radius` 31 passes
validation and fails in torch at run time. The driver raised `ComfyExecutionError` in 0.4 s with
`node_id` 2, `node_type` ImageBlur, `exception_type` RuntimeError, ComfyUI's message ("Padding size should
be less than the corresponding input dimension…") and an 8-line traceback.

**Face swap (DV-117…119), `test_faceswap.py`, made faces.** First a Generate T2I (fp8, 165 s), then the swap:
the log shows `image_primary` unloaded and ComfyUI `/free` before `image_faceswap` loads; on the card
12.4 GB → 0.37 GB before the swap, which peaked at 0.7–1.3 GB (DV-118). The swapped face takes the source's
shape (narrower jaw, her eye shape, light freckles), keeps the target's hair, smile, pose and lighting, skin
tone matched, no seam; only the face box changed (0.9 % of pixels over 24/255). Restore on (27 s): sharp.
Restore off (8 s): visibly softer (the 128 px swapper) — the toggle has a real effect (DV-119).

**Child face: KI-118 and KI-119.** The first child-face run (age 2) failed in `KSampler`:
`forward_orig() got an unexpected keyword argument 'timestep_zero_index'`. ComfyUI-PuLID-Flux (`a80912f`)
replaces FLUX's `forward_orig` with its own copy, which predates the arguments ComfyUI 0.47 passes
(`timestep_zero_index`, `transformer_options`, `attn_mask`) — the same kind of break as KI-088 in x-flux.
Every child face fails this way. The same run showed a second problem: PuLID's face helper (the pip
`facexlib`, not ReActor's copy) downloaded `detection_Resnet50_Final.pth`, `parsing_parsenet.pth` and
`parsing_bisenet.pth` from GitHub into its own package folder in the venv. The HF offline flags don't cover
GitHub, so offline the child face would fail there. EVA02-CLIP and AntelopeV2 loaded from disk (KI-071's
part held).
Fixed by `scripts/patches/ComfyUI-PuLID-Flux-comfy047.patch` (applied by `setup_comfyui_linux.sh`; by hand
on Windows): `forward_orig` takes the new arguments and refuses a `timestep_zero_index` or an attention mask
(FLUX.1-dev text-to-image sets neither) rather than dropping them, and the face helper reads facexlib's
models from `models/facedetection/`, where ReActor's identical copies already are (same SHA-256). The one
new file, `parsing_bisenet.pth`, has a downloader entry (`bisenet`).
After restarting ComfyUI with the patch, the child face ran at ages 2, 8 and 15 (seed 20261210) with no
error: 272 s for the first (cold), then 170 s each; peak 10.8 GB on the card (the app estimates 13.5),
RAM 9.7 GB, only `image_control` loaded (DV-122). ComfyUI's log for the run has no download line. The child
reads as a blend of both made parents: a skin tone between theirs, dark wavy hair between his curls and her
waves, his brown eyes, her face shape (DV-120). **The age barely steers** (DV-121, KI-123): age 2 came out
about 10–12 years old, and 8 and 15 came out as almost the same young teenager. Two PuLID passes at 0.9
hold the adults' faces over the age words. A measurement-only sheet (both weights at 0.6 and at 0.4 through
the environment, ages 2 and 8, same seed; 158–244 s each, peak 12.2 GB): lower weights give a rounder,
slightly younger face (about 8–10), but at every weight ages 2 and 8 are the same child. No default changed;
the next thing to try is a later PuLID `start_at` (owner's call).
New tests: `tests/test_comfy_patches.py` (every patch names a pack setup installs; the PuLID patch names
every keyword the installed ComfyUI passes; the installed packs carry their patches) and a downloader test
for the three facexlib files. The three copies facexlib put in the venv are left there, unused.

**A test wrote into the app's LoRA store.** `tests/test_storyforge_studio.py`'s character-LoRA upload test
didn't redirect the store, so each suite run left a 74-byte "Hero" LoRA in
`backend/products/image_studio/loras/` (`hero`, `hero-ff0f9c` here, from the two suite runs this morning),
listed in the app's LoRA pickers. The `sf_env` fixture now points `IMAGE_STUDIO_LORAS_DIR` at `tmp_path`, and
a new test checks the upload lands there and the app's store is unchanged.

The full suite on machine 2, run with nothing on the GPU (`CUDA_VISIBLE_DEVICES=""`, ComfyUI port 18188):
**1,886 passed** in 7.5 min, with the fixes above and those in the next entry (KI-040, KI-124).

## 2026-12-11 — Machine 2: the staging leftovers (presets, refine, finishing, exteriors, placements); KI-124, KI-125

Same method as the entry above: machine 2, `scripts/test_staging.py` with comfy, structure and the VLM real,
against the ComfyUI started by hand (default flags), one job at a time, seed 20261210, 1024×768. The photos
are the transfer bundle's made rooms and houses; the bookcase is a made product photo
(`~/bringup_inputs/stage2/`, not in the repo).

**Ten presets and refine-again (DV-134, DV-138, DV-133).** One process: furnish the empty living room in
modern, then nine refines with the same seed (`--refine 9 --refine-same-seed --refine-styles ...`).
- The furnish took 242 s cold (structure maps 6 s, the VLM up in 4 s and its floor description in 1.7 s,
  then one Fill band pass of 229 s), peak
  11.2 GB, RAM 9.7 GB. Same picture as this machine's earlier reproduction of the pod's.
- Each refine logs `staging structure: CACHE HIT`, the floor description from its cache (0.0 s), and
  `'image_place' already loaded ... skipping`: the app keeps everything. **ComfyUI doesn't**: at each new
  prompt `nvidia-smi` falls from 11.2 GB to 0.38 GB, and ComfyUI's log shows the text encoders' loader run
  again ("clip missing: ['text_projection.weight']") and the Fill UNet (8.0 GB) loaded again. The cgroup
  then stood at 30.3 of 31.0 GB, 18.5 GB of it active file cache, so ComfyUI's RAM-pressure cache dropped
  its cached models before each prompt: KI-116, as on the pod. Each refine took 202–220 s, of which sampling
  was 98 s (28 steps at 3.5 s/it); the rest is the reload and the T5 encode on the CPU (each preset is a new
  prompt, so it has to re-encode anyway). The Custom Subject runs earlier the same day, with only the fp8
  base read, kept their cache: four renders of one prompt at 68 s each.
- Every result is a coherent furnished room on the photo's floor; window, door, walls and ceiling line stay
  put. Inside the band, every result turns the photo's white sill into a dark wood ledge, and most add a
  radiator under the window that the photo doesn't have.
- Five of the nine other presets read as their style: industrial (a brick wall, a stove, a metal table),
  mid-century (walnut, tapered legs), coastal (a rattan chair, a pale-grey sofa), bohemian (plants, rattan,
  a pouf), minimalist (sparse). Scandinavian, farmhouse, luxury and traditional come out as the modern room
  with small touches and the same beige sofa. Each prompt has its style words, and also the default palette
  ("a warm neutral palette of beige, cream, taupe and soft grey").

**Touch-up, upscale (DV-155…158).** Chained on the modern result (`--then touchup upscale sweep`):
- Touch-up (Fill Q5_K_S, `touch_up.json`, the default box over the sofa's middle, "a large leafy potted
  plant"): 195 s, peak 9.2 GB (estimate 11.0), no node error (DV-156). The box is repainted without a seam
  (outside it 2.1/255 mean, 0.007 % of pixels over 24/255), but as sofa: Fill followed the sofa around the
  box, not the prompt. The same box, prompt and seed through Edit's fp8 inpaint (`touchup-fp8`, 168 s, peak
  12.2 GB) gives the same: a seamless sofa, no plant; fp8 and Q5_K_S are alike. With the box moved to open floor
  beside the radiator (same prompt and seed), both drew a convincing plant in a white pot, lit and in
  perspective like the room, no seam, and nearly the same picture (outside the box 2.06 and 2.05/255; Q5_K_S
  194 s and 10.4 GB, fp8 167 s and 13.8 GB). Staying on Q5_K_S costs no visible quality (DV-155).
- Upscale from the warm Fill base (DV-158): `image_place` unloaded and ComfyUI `/free` before
  `image_upscale` loaded; on the card 8.1 → 0.16 → 0.80 → 0.16 GB. 10 s for 2× (2048×1536); edges crisper
  than bicubic, fabric texture smoothed.
- The sweep was refused, HTTP 409 "Wan2.2 TI2V-5B isn't installed yet": **KI-124**. The gate looked for the
  Wan UNet in `models_gguf/wan2.2-ti2v-5b-gguf-q8/`, which nothing fills; `download_comfy_models.py --group
  video` puts it in ComfyUI's `models/unet/`, where the recipes load it. Video Studio's gate had the same
  path. Fixed: `config.WAN22_VIDEO_GGUF_DIR` is ComfyUI's `models/unet/`, with a test that ties both gates
  to the downloader's entry.
- The sweep then ran (DV-153): ComfyUI `/free` before `video` loaded, 11.1 → 0.16 GB on the card 7 s after
  the free, Wan from +38 s, back to 0.2 GB at the end; the meter never held both bases. On return the app
  reloads `image_control`, not the `image_place` the furnish used (**KI-127**, owner's call). The mp4 was
  collected under "gifs" (KI-040, fixed the same day). But the clip was an unrelated room with a woman
  walking through it, at 1408×1056, in 24 min 40 s (43.6 s/it), peak 15.9 GB: **KI-126**. `sweep.json`
  (and Video Studio's `wan_i2v.json`) used Wan 2.1's `WanImageToVideo`, which hands the start image to the
  5B model as conditioning it can't read and sizes the latent for an 8× VAE. Fixed: node 22 is
  `Wan22ImageToVideoLatent`, which encodes the image into the first latent frame. Re-run from a new furnish
  (same seed): a 704×528 clip, 93 frames at 24 fps, in 291 s (30 steps at 7.06 s/it), peak 14.38 GB, RAM
  21.1 GB. It is the staged room: a slow push-in drifting right, window, door, sofa and plant steady, no
  flicker (frame to frame ≤ 3.5/255); a magazine appears on the rug near the end (DV-154).

**Exteriors (DV-140, KI-109's open part).** Two made houses with brown winter lawns and a grey sky: the
run-down two-storey with lawn only (farmhouse) and with facade + sky (modern); a brick bungalow with all
three aspects (coastal) and lawn + sky (traditional). `exterior.json` (MistoLine + Union depth at
0.93/0.74, denoise 0.56), 234–235 s each, 14.5 GB, RAM 18.5–24.3 GB.
- The houses stay put: walls, roofline, chimneys, windows, doors and garage on the photo's lines.
- **Curb appeal fails.** The lawns stay brown (house 1, with a rippled texture) or break up into yellow-green
  clumps with grey gaps (house 2); the skies stay grey (slightly darker); house 1's facade is cleaned even
  when only the lawn is toggled, and its front shrub turns into a brown lump.
- The prompts barely reach the picture: the two jobs on each house differ by 1.4–1.5/255, against ~15/255
  between either and the photo. As on the pod, where no denoise or strength worked.

**Placements (DV-141, DV-146, DV-147).** Through `POST /api/image_studio/staging/place_furniture`, 315–324 s
each, 10.1–12.1 GB, RAM 16.7–24.8 GB; 0 pixels changed outside the mask in all six.
- A third piece, a made walnut bookcase photo: BiRefNet's cutout is clean (the wall and its shadow removed,
  the back panel and the shelf contents kept). In the empty living room (default box) it reads as that
  bookcase, but its shelf contents are redrawn as stacks of papers and it turns to face the camera; in the
  bedroom it comes out light pine and flat, with no shadow.
- Mask size: the armchair in a large box (26.6 % of the room) is a big, clear mustard wingback, floating a
  little with no shadow. In a small box (3.4 %, 144 × 185 px) the pasted cutout was clean, and the blend
  (Fill + IP-Adapter v2, denoise 0.65) turned it into a legless yellow shell floating above the floor:
  **KI-125**. As a measurement only (no default changed), the same job with
  `OFFLINE_AI_IMAGE_STUDIO_PLACE_IDENTITY_DENOISE` set: at 0.45 it is a mustard armchair on four wooden legs,
  standing on the floor in the room's light, its arms slightly redrawn; at 0.30 it stays closest to the
  cutout but looks pasted on, with soft edges. The side-by-side sheet is
  `~/bringup_inputs/stage2/sheets/KI-125_place_small_denoise.png`; the denoise is the owner's call.
- Mask shape: the cutout keeps its own aspect (scaled to fit 94 % of the box, since KI-113), so a tall box
  (aspect 0.34) gives a door-high bookcase and a wide one (2.66) a small one, not a wider one. The tall one
  floats slightly in front of the door and is softer than the room; the wide one came out nearly black.

RAM between jobs: ComfyUI 6.5 GB resident, the cgroup 8.5 GB RSS; the peaks above are model loads.

## 2026-12-11 — Machine 2: Storyforge's other four styles and an 8-page book through the app; KI-128

Machine 2, the ComfyUI started by hand (default flags), one job at a time.

**The four other style LoRAs (DV-228), `test_storyforge_ip.py --style <s>`.** Pip the fox (red, white-tipped
tail, amber eyes, a blue knitted scarf) on three pages: page 1 on fp8 becomes the reference, pages 2–3 (an
oak at night with a lantern; a boat at sunrise) stack the IP-Adapter v2 at the default 0.75 on Q5_K_S. Each
style's `Load Style LoRA` found its file; no missing-file error, no download.
- **cinematic** (`flmft photo style`): film photographs, shallow depth of field, warm grading. The same
  fox on every page. Page 2 came out at dusk with no lantern.
- **anime**: clean line art and cel shading; the same fox, both scenes as asked (the lantern, the sunrise);
  page 2's scarf is teal and smaller.
- **vector**: flat shapes and solid colours, storybook vector art; the same fox (the eyes are dots), both
  scenes as asked.
- **photoreal** (the XLabs realism LoRA at 0.9, no trigger): the fox is consistent, but every page is a
  glossy 3D-CGI cartoon, close to pixar_3d, not a photo; cinematic is the photographic one.
  **KI-129**, owner's call. Measured with no default changed, page 1 on the same seed: "photorealistic photo"
  in place of "photorealistic illustration" changes nothing; "a wildlife photograph, shot on a DSLR, ...
  detailed fur" gives real fur and depth of field but keeps the big cartoon eyes. Sheet:
  `~/bringup_inputs/stage2/sheets/KI-129_storyforge_photoreal_suffix.png`.
- Each run: page 1 on fp8 150–183 s (56 s sampling at 2.3 s/it), peak 12.3–12.9 GB; IP pages 297–349 s
  (4.1 s/it for photoreal and anime, 5.3–5.4 s/it for cinematic and vector), peak 10.1–11.3 GB; RAM up to
  22.0 GB. The text encoders load again for each page (KI-116).

**An 8-page book through the app (DV-223, DV-225, DV-226), `test_storyforge_book.py --pages 8 --styles
pixar_3d anime` with comfy and the VLM real.**
- The story (DV-223): llama-server up in 5 s, an 8-page story in 15 s, valid on the first attempt:
  "Fox's Ocean Adventure" (wakes at sunrise, follows a smell through the forest, reaches the beach, watches
  fish, walks home at sunset with a shell), short sentences for a six-year-old. One character, with a purely
  visual canonical description (a small fox, fluffy brown-and-white coat, a brown scarf, a tiny red collar),
  pasted verbatim into every page's prompt. The VLM peaked at 7.4 GB and was stopped before fp8 loaded.
- The pages (DV-225): in each style the fox is clearly the same on all 8 pages. pixar_3d keeps the face,
  amber eyes, white chest, tail and the brown scarf with its red charm; anime keeps the orange coat, white
  chest and tail tip and the same scarf and charm. Every page draws its scene. The fish on page 6 float in
  the air in both styles, the pixar fox wears a sweater on page 7 only, page 8 shows no shell, and the anime
  face varies a little.
- The switch (DV-226): page 1 on fp8, then "IP-Adapter stacked -> dropping fp8 -> Q5_K_S" and 7 pages on
  Q5_K_S in each style, the bases never together, no OOM. Peaks 12.3–12.4 GB on the fp8 pages, 11.8–11.9 GB
  on the IP pages; RAM 22.4 GB. pixar_3d took 44 min, anime 23 min: see KI-128.

**KI-128.** The idle sweeper unloaded Storyforge's models five minutes into a page, while ComfyUI was still
rendering it ("idle sweep: 'atelier_storyforge_studio' expired -- models unloaded", seven times in the pixar_3d
book). The idle window counts from the last touch, and nothing marked a job as running. ComfyUI acts on the
`/free` after the prompt, so the page finished, but the Model Manager showed nothing resident during the
render (another product could have loaded on top), and the next page loaded the text encoders and the 8.9 GB
UNet again: 303–349 s a page, against 155–158 s for the anime pages, which ran under five minutes each, so
each page's progress touch kept the window open. The same holds for any job longer than the window: the
camera sweep, two-pass staging, Text Hub's essays and novels, LoRA and voice training. Fixed: the idle
policy has a `busy(product_id)` hold, which every product's `run_in_thread` takes around its worker. The
sweeper skips a held product, and the window restarts when the last job ends. Leaving the product and
Release VRAM still unload at once. 12 new tests in `tests/test_idle_policy.py`.

## 2026-12-11 — Machine 2: KI-116 measured, structure maps, Release VRAM and the session wipe, forced OOMs

Machine 2, one job at a time, `test_staging.py` and small harness scripts (in `~/bringup_inputs/stage2/tools/`,
not in the repo) with comfy, structure and the VLM real.

**KI-116, measurement only.** A furnish (modern, seed 20261210) and two refines with the same prompt (seeds
+1 and +2) in one process, first on ComfyUI's default cache, then on a ComfyUI restarted with
`--cache-classic`. Both: furnish 234–262 s, then 101 s per refine (sampling 98 s), no text-encoder or UNet
reload, peak 11.2 GB. A 5-second log of the cgroup showed a working set (usage minus inactive file cache,
which is what ComfyUI counts as used) of 12–19 GB. In the ten-preset run earlier the cgroup stood at 30.3 GB
with 18.5 GB of active file cache, and every refine reloaded the encoders and the Fill UNet (202–220 s).
So the reloads come with the page cache of model files read more than once, as the pod's row says; with
no pressure the two caches behave the same. The pressured case wasn't repeated on `--cache-classic`. No
default changed.

**Structure maps (DV-129…DV-132).** Every staging job today extracted real maps; on top of those, a small
harness POSTed three made photos (the empty living room, a furnished bedroom, a house) to
`/api/image_studio/staging/structure` with `line_preprocessor=lineart`, then each one again.
- M-LSD (the default) draws straight architectural lines only: ceiling line, corners, window and sill,
  door and panels, skirting, the house's roofline and openings. It also draws the edges of the sunlight
  patch on the wall. Lineart keeps every edge and adds texture (floorboards, bedspread, siding,
  branches). Depth-Anything-V2 reads correctly on all three (near bright, far dark, flat floor and walls).
- Only `image_structure` loaded (no Flux base), 5.3–8.0 s a photo. A 0.2 s `nvidia-smi` trace peaked at
  2.29 GB, as on the pod; the 2 s sampler had missed that peak in the earlier runs. The repeat POST came back
  `from_cache=True` in 0.1 s. No unknown node, no download attempt; ComfyUI runs with `HF_HUB_OFFLINE=1`, but the
  network cable wasn't pulled (DV-131 stays partial).

**Release VRAM and the session wipe (DV-163, DV-160).** A harness furnished the empty room (Fill Q5_K_S,
10.3 GB on the card), then called `POST /api/vram/release` and read `nvidia-smi` every 0.5 s: the card held
10.1 GB for 6.5 s and was at 0.16 GB from +7.6 s (ComfyUI frees at its next idle check), with the Model Manager
empty. A second furnish in the same session gave the identical picture (0.0/255). Then `POST /api/session/wipe`
for Image Studio: the temp folder (21 files) is gone, the job poll and the structure line map return 404,
and the card was at 0.16 GB 6.6 s later.

**Geometry overlay (DV-165).** The empty room's M-LSD line map, overlaid in red on the modern furnish and the
industrial refine: ceiling line, corners, window, door and panels, switch and skirting sit on the edges, no
drift, inside the Fill band as well as above it. Sheet: `~/bringup_inputs/stage2/sheets/DV-165_lineart_overlay.png`.

**Forced OOMs (DV-075, DV-145, DV-157).** ComfyUI restarted with `--highvram` (dynamic VRAM off, so a real OOM
can happen; KI-091), the card's 16,380 MiB, holds from `hold.sh` sized from a run with nothing held.
- Generate (DV-075): `test_generate.py oom-fallback --control depth`, reference + depth at 1536², a made room
  photo. fp8 (12,262 MB) and the ControlNet (2,042 MB) loaded in full and the KSampler ran out of memory at
  15.74 GB with nothing held; the driver raised `ComfyOutOfMemoryError` and `run_workflow_with_fallback`
  switched to `generate_ref_q5ks.json`, which finished (8.5 s/it, 315 s): `base=Q5_K_S`, `downgraded=True`.
- Place's one-pass blend (DV-145, the first forced OOM on it since KI-113): with nothing held Fill Q5_K_S +
  IP-Adapter v2 (8,943 MB) sampled at ~10.1 GB; with 6.4 GiB held (6,640 MiB on the card) it ran out of
  memory, the service freed ComfyUI and retried on Fill Q4_K_M (7,661 MB, 2.9 s/it): `base=Q4_K_M`,
  `downgraded=True`, 0 of 685,736 pixels changed outside the mask, the same armchair (1.6/255 inside the
  mask), 510 s.
- Touch-up (DV-157): 9.2 GB with nothing held (Fill Q5_K_S 8,031 MB, 174 s); with 7.5 GiB held (7,766 MiB)
  "staging touch-up: Q5_K_S OOM ... retrying on Q4_K_M", Q4_K_M (6,749 MB, 2.8 s/it) finished in 295 s with
  the same plant (3.4/255 inside the box).
ComfyUI was restarted on its default flags afterwards, then stopped with the sampler; the card was back at
2 MiB.

The full suite after these runs, with the KI-126 and KI-128 fixes (`f6cf7a7`, `c228394`) and nothing on the
GPU (`CUDA_VISIBLE_DEVICES=""`, ComfyUI port 18188): **1,900 passed** in 7.6 min.

## 2026-12-12 — Machine 2: child face and Convert Voice (RVC) removed (owner's request)

The owner asked for two features to go: Image Studio's child face (the PuLID-Flux "guess" of two parents'
child) and Audio Studio's Convert Voice tab (RVC speech and singing conversion, and train-a-voice). Code
only; nothing ran on the GPU.

**Removed.** Child face: the endpoint, `childface.json`, its settings, the PuLID entries in
`COMFY_AUX_MODEL_FILES`, the downloader entries (`pulid_flux`, `antelopev2`, `eva02_clip_l`, `bisenet`), the
PuLID-Flux pack in `setup_comfyui_linux.sh` (9 packs now) and its patch. Face swap stays;
`demo_faceswap_childface.py` is now `demo_faceswap.py`, and `test_faceswap.py` keeps the swap cases only.
Convert Voice: the tab, `voice_convert.py`, the `rvc` component, the `voice_conversion` and `voice_train`
`MODEL_TABLE` rows (21 now), the `rvc_assets` download, `docs/RVC_SETUP.md`, the RVC demo, mock trainer and
tests. Audio Studio has four tabs; its engine swap chain is XTTS → whisper → ACE-Step.

**Left on disk, pending the owner's OK** (nothing reads them; `PROJECT_STATUS.md` §6 item 4): the installed
PuLID-Flux pack in `custom_nodes/` (ComfyUI still loads it at start), the PuLID, AntelopeV2, BiSeNet and
EVA-CLIP model files (about 2.4 GB), and two mock files a verify run left in `audio_studio/voice_models/`.
No RVC assets were on this machine.

**Checks** (mock engines). `verify_phase2.py`: PASS (20/20 checks passed). `verify_phase5.py`: PASS (13 passed,
0 failed / 13 checks). Both pages load in headless Chrome with no script errors. `scripts/demo_audio_studio.py` was already failing at HEAD (`c43e916`); updated with this change (it
now expects `['music']` resident), it passes.

**Docs.** Ledger: DV-120…DV-122 (child face) and DV-194…DV-201 (Convert Voice) retired; the Phase 2 and 5 rows
renumbered to the new check ids. Tally 71 pass, 19 partial, 160 pending, 39 retired (289 rows). Known issues
retired: KI-050…KI-052 (RVC), KI-071, KI-118 and KI-123 (child face); KI-119 too, except facexlib's venv
copies (`OWNER_DECISIONS.md` item 9). `OWNER_DECISIONS.md` item 2 (KI-123's sheet) is dropped.

The full suite: **1,847 passed, 0 failed** in 7.5 min, run in place with nothing on the GPU (1,900 before; the
removed features' tests went with them).

## 2026-12-12 — Machine 2: the owner's items without the GPU (KI-127, KI-121's hint, KI-130…KI-133, doc fixes)

The owner said to start `OWNER_DECISIONS.md` and listed the order: the work without the GPU first, then the
deletions, then the sheets. Code and tests only in this entry; nothing ran on the GPU.

**KI-127, item 6: the camera sweep reloads the base it found.** `_swap_back_from_sweep` now reloads the Flux
base(s) Image Studio had loaded when the sweep started (`model_swap.before`, with the new `before_product`),
never Wan and never a base-independent tool (BiRefNet, Real-ESRGAN, GFPGAN, the structure maps), and nothing
when no base was loaded or another product held the card. `OFFLINE_AI_IMAGE_STUDIO_SWEEP_RELOAD_KEY` is unset
by default; set, it still names a fixed key, and `""` reloads nothing. Five new tests in
`tests/test_virtual_staging.py` (furnish → `image_place`, exterior → `image_control`, nothing loaded → nothing,
a tool or another product's base → nothing, the override), and one old test now loads a base first;
`verify_phase3.py` P3-11 expects the multi-view's base (`image_control`). `test_virtual_staging.py` 149 passed,
`test_verify_phase3.py` and `test_config.py` 32 passed.

**KI-121, item 5's first half: a hint in the Edit pane.** Under the inpaint/outpaint prompt: paint over the whole
object, and describe the result in a full sentence ("a tall glass of fresh orange juice on the wooden table").
Under the new-background prompt, shown when "Replace the background" is ticked: describe the whole new scene,
including the person ("a woman in a grey coat standing on a sunlit beach at golden hour"); a few words alone
can bring the old background back. Its placeholder no longer suggests a short prompt ("a sunlit studio
backdrop"). Both hints are linked to their fields with `aria-describedby`. Seen in headless Chrome (mock app):
both show in the right place. New test `test_edit_pane_hints_for_inpaint_and_replace_background`;
`test_image_studio.py` 151 passed. Pictures are unchanged; the softer subject mask is the sheet in Part 3.

**KI-130 (new, high, privacy): leaving the Atelier page wiped nothing.** `atelier.html` gave `wipeOnExit` the
open card's `data-module` ("wedding"), but the backend keeps each sub-module's session under `atelier_<module>`,
so the beacon wiped a session that doesn't exist and the idle policy matched no product. Confirmed in the code
(`product_id_for`, the `*_PRODUCT_ID` settings) and by a test: a wipe with "wedding" leaves the turns, one with
"atelier_wedding" drops them. Fixed: `atelier.js` exposes `atelierActiveProductId()` and the page passes it.
New test `test_page_leave_wipes_the_open_modules_session_id` (fails on the old page); `test_session.py`'s wiring
check updated; `test_atelier.py` and `test_session.py` 63 passed. In headless Chrome, opening Wedding and firing
`pagehide` sends `{"product_id": "atelier_wedding"}`. Switching between modules was never affected
(`/api/atelier/switch` maps the ids itself).

**KI-131 (new): Storyforge's regenerate redrew the same picture.** The button sends a random `variation`, which
`POST /illustrate` stored in the job params, but `_run_illustrate_job` didn't pass it and `illustrate_story`
had no such parameter, so `build_page_plan` always used the page's fixed family seed. `illustrate_story` now
takes `variation` and passes it down; the job passes `req.variation`. New test
`test_regenerate_variation_reaches_the_seed` (fails before the fix); `test_storyforge_studio.py` 48 passed.

**KI-132 (new): "Export this course" did nothing.** The button in an open Language Teacher course
(`#lt-course-export`) had no handler; only the course list's per-row Export was wired. `init()` now wires it to
the same `exportCourse(id)` (`GET /course/{id}/export`, a data-URL download), with errors on the lesson's error
line. New test `test_open_course_export_button_is_wired_to_the_export_endpoint`; `test_language_teacher.py` 36
passed. In headless Chrome (mock app, browser cache off): author a Spanish A1 course, open it, press the button →
one `GET .../course/<id>/export` and the download `Spanish_A1__Food.oaicourse.json`.

**KI-133 (new): the exclusive-lock 503 always blamed training.** Two products take the exclusive lock: LoRA
training and Video Studio's Wan (`VIDEO_STUDIO_EXCLUSIVE`, on by default), but the refusal always read
"training in progress ... until training finishes or is cancelled". It now names the holder from its resident
models: LoRA training, a Wan video job ("until Video Studio releases it (leave Video Studio, or press Release
VRAM)"), or the loaded keys. New test `test_exclusive_refusal_names_what_holds_the_lock`, and Video Studio's 503
test now checks the Wan wording (both fail before the fix); `test_model_manager.py`, `test_video_studio.py` and
`test_image_studio.py` 199 passed (Image Studio's training test still finds "training in progress").

**Doc fixes.** `PROJECT_STATUS.md` §6 item 2 listed KI-040 as open; it was fixed on 2026-12-11 (its row says so),
so the item now says that. `VERIFY_PHASE5.md`'s note on the swap fix said "§11 below is the log excerpt"; the
excerpt is in §8 (§11 is the session wipe, and P5-12's row rightly points there). `verify_phase5.py` cited
DV-221 for the VRAM meter dipping between engine swaps and "DV-180..DV-221" as the Phase 5 rows; DV-221 is a
Phase 6 row (PPT Maker's VLM→Flux hand-off, retired), DV-210 is P5-09's own row ("only the REAL nvidia-smi
numbers during each transition remain"), and Phase 5's rows end at DV-210 (DV-211 starts Phase 6). Both now say
DV-210, and so does `tests/test_verify_phase5.py`'s docstring, which also still named RVC.

**The full suite after these steps:** 1,857 passed, 1 failed in 7.6 min (run in place, nothing on the GPU). The
failure came from the KI-127 change: `verify_phase7.py` P7-06 swept with nothing loaded, so the sweep now
reloaded nothing and the run's peak fell from 14.00 GB (the old fixed `image_control` reload) to 13.00 GB (Wan),
against `test_verify_phase7.py`'s 14.00 GB. P7-06 now starts from the base a multi-view leaves (`image_control`),
as a real sweep follows a staged room, so it still covers the reload on return and its worst case;
`VERIFY_PHASE7.md`'s peak table says so. `test_verify_phase7.py`: 9 passed.

## 2026-12-12 — Machine 2: unused files deleted (item 9 and the child-face leftovers)

With the owner's OK: `OWNER_DECISIONS.md` item 9 and the files the child-face and Convert Voice removal left
(`PROJECT_STATUS.md` §6 item 4). About 2.6 GB freed.

**Checked first.** Nothing reads them. `git grep` over the repo finds the names only in docs and in tests that
check they are gone; no recipe under `backend/**/workflows/` names PuLID, AntelopeV2, BiSeNet or EVA-CLIP; and in
the other installed packs ReActor's face helper uses its own `r_facelib` with ParseNet (not BiSeNet),
IPAdapter_plus only offers AntelopeV2 in an InsightFace loader no recipe uses, and MultiGPU's PuLID wrappers
register only when a PuLID pack is present. `cmp`: facexlib's three venv copies are byte-identical to
`models/facedetection/`. ComfyUI wasn't running (ports 8000, 8188 and 8080 free, the card at 2 MiB).

**Deleted.**
- Item 9: `backend/products/image_studio/loras/hero.json`, `hero.safetensors`, `hero-ff0f9c.json`,
  `hero-ff0f9c.safetensors`; facexlib's `detection_Resnet50_Final.pth`, `parsing_parsenet.pth` and
  `parsing_bisenet.pth` in the ComfyUI venv (248 MB; the folder's README stays).
- `custom_nodes/ComfyUI-PuLID-Flux/` (5 MB); `models/pulid/pulid_flux_v0.9.1.safetensors` (1.1 GB, and the
  emptied `models/pulid/`); `models/insightface/models/antelopev2/` (408 MB); `models/facedetection/parsing_bisenet.pth`
  (51 MB); the two mock files in `backend/products/audio_studio/voice_models/`.
- EVA-CLIP: `hf_home/hub/models--QuanSun--EVA-CLIP/` held only links. Its 817 MB file is in the cache's shared
  store, `hf_home/hub/blobs/47/47bbcc…`, whose `.refs` names only EVA-CLIP and to which no other link points. That
  file, its `.lock` and `.refs`, the emptied `blobs/47/` and `.locks/models--QuanSun--EVA-CLIP/` went with the
  folder; deleting the folder alone would have left the 817 MB behind. Nothing else in `hf_home/` was touched:
  the token, bge-m3, faster-whisper and CatVTON are there, and no link in `hf_home/` is broken.

**After.** The LoRA list (`GET /api/image_studio/subject/loras`) shows anime, cinematic and interior_style only.
ComfyUI, started offline with the harness (`comfy_start.sh`): nine packs import with no failure and no
traceback, MultiGPU lists `PuLID_ComfyUI` as not found, and `check_workflows.py` passes 43/44 against 1,602 node
types (only `tryon_mask.json`, KI-049; 1,606 with PuLID-Flux). One face swap with restore on (`test_faceswap.py
swap`, `face_a.png` onto `swap_target.png`, seed 20261210): 27 s, peak 0.52 GB VRAM and 5.7 GB RAM, the source's
face on the café portrait. One Edit face restore (`test_edit.py facerestore` on `swap_target_degraded.png`):
1.6 s in ComfyUI, peak 0.36 GB and 5.8 GB, the blurred face rebuilt. ComfyUI's log from this start has no
download line and no URL, and facexlib's `weights/` is still empty.

**KI-127 on the card** (item 6's optional check, with the same ComfyUI): `test_staging.py furnish` on the empty
living room (modern, seed 20261210, comfy, structure and the VLM real) then `--then sweep`. The furnish took
242 s and left `image_place`; the sweep took 292 s and recorded `model_swap` = `{before: [image_place],
before_product: image_studio, unloaded_flux: [image_place], loaded_for_sweep: video, sweep_vram_gb: 13.0,
reloaded_on_return: image_place}`; the log says "reloaded the Flux base 'image_place' on return". Peak 14.75 GB
VRAM and 17.9 GB RAM over both jobs. The staged room and the clip's last frame (a gentle push-in) look right.

## 2026-12-12 — Machine 2: the owner's comparison sheets (`OWNER_DECISIONS.md` items 1, 4, 3, 5 and 7)

Measurement only: no default, recipe or strength changed. The owner asked for all the sheets first, to choose
together. One GPU job at a time on the ComfyUI started for Part 2 (`comfy_start.sh`, offline), with
`OFFLINE_AI_COMPONENT_MODES=comfy=real,structure=real,vlm=real`, the sampler every 2 s, and the card's processes
logged before each job (only that ComfyUI). The harness and the sheet specs are outside the repo, in
`~/bringup_inputs/stage2/tools/` and `sheets/specs/`. The sheets are in `~/bringup_inputs/stage2/sheets/`.
Afterwards ComfyUI and the sampler were stopped: the card at 2 MiB, ports 8000, 8188 and 8080 free.

**Item 1, KI-125 (`KI-125_place_threshold.png`).** Place My Furniture, the mustard armchair in the empty living
room, seed 20261210, Q5_K_S. New jobs (`test_staging.py place --mask-box`, the denoise through
`OFFLINE_AI_IMAGE_STUDIO_PLACE_IDENTITY_DENOISE`): a 6.4 % box (206 × 247 px) and a 9.2 % box (268 × 270 px) at
0.65 and 0.45, and the default 12.8 % box (328 × 308 px) at 0.45; 327–343 s each, peak 10.25–10.32 GB VRAM and
14.9–18.4 GB RAM. The 3.4 % box at both settings and the 12.8 % box at 0.65 are the 2026-12-11 jobs (the same
room). At 3.4 % the blend at 0.65 draws a legless yellow shell, and 0.45 a whole chair. At 6.4 % and 9.2 % both
keep a whole chair; 0.45 stays closer to the upload (rounded arms, brown wooden legs), while 0.65 squares the
arms and blackens the legs. At 12.8 % 0.45 leaves the chair soft and blurred: the upload itself is soft, and at
that size 0.45 doesn't redraw enough to sharpen it. 0.65 is sharp there. So 0.65 fails somewhere between 3.4 %
and 6.4 %, and 0.45 fails between 9.2 % and 12.8 %. The proposed threshold is 0.45 below 10 % of the picture.

**Item 4, DV-134 (`DV-134_palette_none.png`, `DV-134_strong_words.png`).** The empty living room, seed 20261210,
`furnish --style scandinavian --palette none --refine 3 --refine-same-seed --refine-styles farmhouse luxury
traditional`: 732 s for the four, peak 12.59 GB VRAM and 15.5 GB RAM. Beside the neutral runs behind
`DV-134_presets.png`, "No preference" changes accessories only. The same tan sofa and layout come back in all
four. Traditional moves most (an orange tufted sofa, a wooden console), farmhouse gains a fur chair and a wicker
pouf, and scandinavian and luxury are almost unchanged. All four are still weak, so step 2 ran: the same job with
stronger preset words. They name furniture, rugs and lamps, since Fill redraws from 45 % of the height down.
The words went in through the app's `OFFLINE_AI_IMAGE_STUDIO_STAGING_STYLE_PRESETS` override in that process
(the words are on the sheet; 730 s, 12.59 GB, 17.1 GB). Each now reads as its style:
- scandinavian: a grey wool sofa, a spindle chair with a sheepskin, a round white table;
- farmhouse: a white slipcovered sofa, a reclaimed-wood table, seagrass baskets;
- luxury: an emerald velvet sofa, a tufted mustard chair, a marble table on brass legs;
- traditional: a red Chesterfield, chintz wingbacks, a Persian rug, brass lamps, mahogany side tables.

One defect: farmhouse's "black wrought-iron floor lamp" came out as a twisted black metal sculpture. In
scandinavian and luxury the sofa sits at the frame's right edge (the seed's layout; nothing melted or doubled).

**Item 3, KI-129 (`KI-129_photoreal_film.png`).** `sf_photoreal_film.py` adds a style in its own process:
`flux_cinematic_lora.safetensors` at 0.9, trigger "flmft photo style", suffix "a candid natural-light photograph,
shot on a full-frame camera with a 50mm lens, true-to-life colours, realistic textures and proportions, sharp
focus, shallow depth of field". It draws the story of `test_storyforge_ip.py` (family seed 2198198045, as in the
2026-12-11 photoreal and cinematic runs): page 1 on fp8, pages 2–3 on Q5_K_S with the IP-Adapter on page 1. The
three pages took 800 s, peak 12.55 GB VRAM and 21.9 GB RAM. Pip is a real-looking fox on all three pages, close to
cinematic with brighter, more natural light, and the same fox and scarf throughout. But the story's lighting is
lost. Page 2 ("at night, lantern light") is dusk with no lantern and the book on the ground, and page 3 ("at
sunrise") is plain daylight. Cinematic also drops the lantern but keeps an evening mood. Today's photoreal keeps
the lantern and the sunrise, as a cartoon. "Natural-light" in the wording may be what flattens the light.

**Item 5, KI-121's second half (`KI-121_replacebg_mask.png`).** `replacebg_mask_variants.py` runs Edit's
replace-background through the app on `swap_target.png`. A copy of `replacebg.json` puts KJNodes'
`GrowMaskWithBlur` between "Background Region" (42) and the Fill conditioning (30). Variants: no grow (today),
grow 16 / feather 8, 32 / 16 and 64 / 32 px at the 1024 px working size. Each ran with the short and the full
prompt of `queue_edit2.sh`, on seeds 20261210 and 4242. The 16 jobs took 1,471 s, peak 15.83 GB VRAM and
15.7 GB RAM.
- Today's mask reproduces KI-121: a café for the short prompt, and half a sea with the café window for the full.
- With the full prompt, every grown mask gives a real beach on both seeds.
- With the short prompt, seed 20261210 gives a sunset sea from 16 px (cleanest at 32 and 64). Seed 4242 keeps
  café shelves on the left at every setting, with the sea on the right.
- Face, sweater and cup are kept throughout. At 32–64 px the hair's outline is redrawn a little softer.

The peak is higher than the 13.2 GB of 2026-12-11's single cold jobs. Today's mask reached 15.46 GB in this run
too, so the grow node doesn't cause it. Each prompt change made a slow job (~110 s, against ~50 s for its second
seed): ComfyUI re-encodes the prompt with Fill still resident between back-to-back jobs. Nothing ran out of
memory.

**Item 7, KI-109's exterior (`KI-109_exterior_bands.png`).** `exterior_bands.py` switches exterior in its own
process to a copy of `fill_band.json` (Fill Q5_K_S, Union depth 0.75). Its mask has two hard bands: sky 0–14 %,
above house 1's chimney top (15.6 %), and lawn 65–100 %, from the houses' base line. The test ran on
`house_exterior.png` and `house_exterior2.png` with `--aspects lawn sky` and the default style, beside today's
`exterior.json`, on seeds 20261210 and 4242. Today's recipe took 235–264 s (peak 14.64–14.74 GB VRAM), the bands
231–251 s (11.34–11.38 GB), with 16.1–21.7 GB RAM.
- Today's recipe: the lawn stays brown, and on house 2 (seed 20261210) breaks into yellow clumps. The sky
  stays grey. The trees are redrawn darker and house 1's damaged siding is cleaned.
- The bands keep the house exactly (2.7/255 mean difference between the bands: the VAE round trip). They redraw
  the lawn smooth and even, but still brown, and the sky still grey. The sky band can't turn blue while the grey
  sky down to the roofline stays unmasked: Fill matches it.
- On seed 4242 the lawn band also drew grass over house 2's front path and over house 1's pavement and road.

The bands cross the bare trees at the top corners, but the branches carry on across the edge with no visible
seam (the depth map holds them). No roof is cut. The palette check ran four more jobs, with `--palette none`
(no "beige, cream, taupe" in the prompt) on both recipes, both houses and seed 20261210 (243–255 s each, the same
peaks). The lawns stay brown, so the palette is not the cause: Fill follows the winter scene around the band, as
in KI-121. No segmentation model was downloaded. An exact mask wouldn't change the lawn, which the band already
covers whole.

## 2026-12-12 — Machine 2: the owner's picks built (items 1, 4, 5 and 7) and item 3's second sheet

The owner chose: "Go with your picks on all five; hide lawn and sky." Built with tests; each pick that changes a
picture was confirmed through the app with the new defaults (no env override, no harness patch). The run used the
same harness as the sheets: ComfyUI started offline, one GPU job at a time, the sampler every 2 s. Afterwards
ComfyUI and the sampler were stopped, the card at 2 MiB.

**Item 1, KI-125 (fixed).** `config.IMAGE_STUDIO_PLACE_SMALL_BOX_COVERAGE` (0.10) and
`IMAGE_STUDIO_PLACE_SMALL_BOX_DENOISE` (0.45), both with env overrides, next to `IMAGE_STUDIO_PLACE_IDENTITY_DENOISE`
(0.65). `place_furniture.blend_denoise_for` picks the denoise from the aligned mask's coverage when the worker
re-plans. Tests: either side of 10 %, the config overrides, and a small mask through the app. Confirmed:
`test_staging.py place` in the 3.4 % box (`--mask-box 0.40,0.68,0.54,0.92`, seed 20261210) recorded
`blend_denoise` 0.45 and drew the whole armchair on its legs, the same picture as the 0.45 run of 2026-12-11
(0.00/255). 329 s, peak 10.10 GB VRAM, 11.5 GB RAM.

**Item 4, DV-134.** `IMAGE_STUDIO_STAGING_DEFAULT_PALETTE` is now `none` ("No preference"), and scandinavian,
farmhouse, luxury and traditional carry the sheet's stronger words. Farmhouse leaves out "a black wrought-iron
floor lamp", which drew a twisted sculpture. A style reference still lands where the palette words were (in the
empty `{palette}` slot). Tests pin the words, the default palette, the prompt and the reference slot. Confirmed:
a farmhouse furnish with the defaults (empty living room, seed 20261210) has no palette words in its prompt and
draws the white slipcovered sofa, the reclaimed-wood table on an iron frame and the baskets, with no lamp
sculpture. 235 s, peak 11.14 GB, 16.0 GB.

**Item 5, KI-121 (fixed).** `replacebg.json` gains KJNodes' `GrowMaskWithBlur` ("Soften Background Mask") between
"Background Region" and the Fill conditioning: 32 px of grow in towards the person and a feather of 16
(`IMAGE_STUDIO_EDIT_REPLACEBG_MASK_GROW_PX` / `_FEATHER_PX`, injected by Edit and by Wedding's replace-background,
which runs the same recipe). Tests: the recipe's wiring, the injection, the config override and Wedding's params.
`check_workflows.py` passes 43/44 against the live ComfyUI (1,602 node types; only `tryon_mask.json`, KI-049).
Confirmed: `test_edit.py replacebg` on `swap_target.png`, seed 20261210, with the short and the full prompt.
ComfyUI's history shows the node at 32 / 16 feeding the Fill mask, and both results are the sheet's 32/16 cells
exactly (0.00/255): a sunset sea, and a beach. 198 s and 192 s, peak 13.03 GB (single jobs, as before), 15.2 GB
RAM.

**Item 7, KI-109's exterior.** `exterior.json` is kept. `IMAGE_STUDIO_STAGING_HIDDEN_EXTERIOR_ASPECTS` (default
"lawn sky"; "" offers them again) drops lawn and sky from the presets endpoint and from the default. The pane
offers "Facade dressing" only, ticked. A request that names lawn or sky is still accepted (the smoke scripts,
P3-07). Tests: the hidden list, the default, an explicit request, un-hiding, and the presets endpoint. Checked in
headless Chrome on a mock-mode app (port 18000): the Exterior pane shows the one facade checkbox, and the palette
reads "No preference". No segmentation model was downloaded.

**Item 3, KI-129: a second sheet before building (`KI-129_photoreal_film2.png`).** The pick was the film LoRA,
after one run without "natural-light" in the wording, which might have been what turned the story's night and
sunrise into daylight. The same three pages with the suffix "a candid photograph, shot on a full-frame camera with
a 50mm lens, ..." (788 s, peak 12.29 GB, 17.3 GB) come out nearly identical to the first wording. Page 2 is still
dusk without the lantern, and page 3 daylight. Cinematic, the same LoRA, also drops the lantern. Not built: the
trade-off goes back to the owner.

On the way: the CDP helper in the session scratchpad stopped only Chrome's wrapper script, which left ten headless
Chrome processes from today's UI checks running. They were all this session's (fresh temporary profiles, port 9333);
all ten were stopped and their profiles removed, and the helper now stops Chrome's whole process group.

**The full suite after these changes:** 1,865 passed, 0 failed in 7 min 37 s (run in place, nothing on the GPU;
8 new tests: 3 for KI-125, 1 for DV-134, 1 for KI-109's hidden choices, 3 for KI-121).

## 2026-12-12 — Storyforge Studio removed (owner decision)

The owner asked for Atelier's Storyforge Studio (a VLM-written story, per-page FLUX illustrations with a
recurring character, a reportlab PDF book and XTTS narration) to go. Code only; nothing ran on the GPU.

**Removed.** `backend/products/atelier/storyforge_studio/` (service, story, illustrate, narrate, layout, jobs,
its four `illustrate*.json` recipes and README), `frontend/js/atelier_storyforge_studio.js`, the Atelier card,
view and CSS, every `STORYFORGE_*` setting, the five style LoRAs (`flux_realism`, `flux_cinematic`,
`flux_pixar_3d`, `flux_anime`, `flux_vector`) from `COMFY_AUX_MODEL_FILES` and from `download_comfy_models.py`,
`demo_storyforge_studio.py`, the smoke scripts `test_storyforge_book.py` and `test_storyforge_ip.py`, and
`tests/test_storyforge_studio.py`. Atelier has four sub-modules: Language Teacher, Wedding, Brand Designer and
Clothes Designer. `OWNER_DECISIONS.md` item 3 (KI-129, the film LoRA for photoreal) is dropped, so the owner's
last yes or no on it is moot.

**Stays.** LoRA training and the LoRA upload in Image Studio; the XLabs v2 IP-Adapter, which Generate and Style
load; the interior style LoRA (Virtual Staging); `reportlab`, which no app code imports now but the Text Hub
attachment and Knowledge Base tests use to build sample PDFs; `pydub` (the music mix).

**Phase 6 verify.** P6-04 (Storyforge) is retired and the ids are not renumbered: Phase 6's ids were already out
of run order and the log cites them. P6-05 now switches Language Teacher → Wedding and checks Language Teacher's
wipe. `verify_phase6.py`: PHASE 6 OFFLINE VERIFY: PASS (9 passed, 0 failed / 9 checks), peak 14.50 GB / 16 GB
(mock engines), checks in run order P6-01, 02, 03, 05, 06, 07, 09, 10, 08. `VERIFY_PHASE6.md` matches; its §4 is
a stub.

**Checks** (mock engines). `scripts/demo_atelier.py` was already failing at HEAD (`0f6b35e`, AssertionError: it
expected three modules, from before Brand Designer and Clothes Designer were added on 2026-12-08; confirmed in a
worktree); it now expects the four modules, switches to Brand Designer instead of Storyforge, and passes (rc 0).
`test_atelier.py`, `test_idle_policy.py` and `test_download_comfy_models.py`: 63 passed, including the new
`test_storyforge_studio_was_removed` and `test_the_storyforge_style_loras_are_no_longer_downloaded`.
Headless Chrome on the app in mock mode (port 18000): the Atelier page shows the four cards, the console has no
script error, and the page asks for none of Storyforge's routes or its script.

**Docs.** Ledger: DV-223…DV-231 retired (DV-232, the short clip, was retired on 2026-12-08); DV-249 and DV-250
note the removed step. Tally 68 pass, 18 partial, 155 pending, 48 retired (289 rows). Known issues retired:
KI-065, KI-120, KI-129 and KI-131; KI-064 stays open for Wedding's invitations only.

**Left on disk, pending the owner's OK** (nothing in the app's code reads them; `PROJECT_STATUS.md` §6 item 5):
the five style LoRAs in `engines/comfyui/ComfyUI/models/loras/` (`flux_pixar_3d_lora.safetensors` 613 MB,
`flux_vector_lora` 613 MB, `flux_cinematic_lora` 344 MB, `flux_anime_lora` 45 MB, `flux_realism_lora` 22 MB;
1.6 GB), and two copies in Image Studio's LoRA store, `backend/products/image_studio/loras/`
(`cinematic-storyforge-sty.safetensors` 344 MB and `anime-storyforge-style-l.safetensors` 45 MB, each with its
`.json`; gitignored). Those two were uploaded for the DV-111 Custom Subject check and still show in Image Studio's
LoRA list. Outside the repo, the KI-129 sheets in `~/bringup_inputs/stage2/sheets/` and
`~/bringup_inputs/stage2/tools/sf_photoreal_*.py` are harmless.

**The full suite after these changes:** 1,811 passed, 0 failed in 7 min 12 s, run in place with nothing on the
GPU (1,865 before; Storyforge's own tests went with it). A first run had 1 failure,
`test_verify_phase0.py::test_main_returns_zero_when_it_boots_its_own_server`, while a mock app on port 18000 and
headless Chrome ran beside it for the page check; the file passed 8/8 alone, and the full rerun above was clean.

## 2026-12-12 — Machine 2: the Storyforge leftovers deleted

With the owner's OK: the files the Storyforge Studio removal left (`PROJECT_STATUS.md` §6 item 5). About 2.0 GB
freed (124 GB → 126 GB available).

**Checked first.** Nothing reads them: `git grep` finds the names only in docs and in the two tests that check they
left the manifest. All nine were plain files (no links into a model store). ComfyUI wasn't running (ports 8000,
8188 and 8080 free).

**Deleted.**
- The five style LoRAs in `engines/comfyui/ComfyUI/models/loras/`: `flux_pixar_3d_lora.safetensors` (613 MB),
  `flux_vector_lora` (613 MB), `flux_cinematic_lora` (344 MB), `flux_anime_lora` (45 MB) and `flux_realism_lora`
  (22 MB). `catvton-flux-lora.safetensors` stays.
- The two copies uploaded to Image Studio's LoRA store for the DV-111 check,
  `backend/products/image_studio/loras/cinematic-storyforge-sty.safetensors` (344 MB) and
  `anime-storyforge-style-l.safetensors` (45 MB), with their `.json` sidecars. `interior_style` stays.

**After.** `download_comfy_models.py --check --group styles` lists only `interior_style` (OK, 0.08 GB), and Image
Studio's LoRA list (`subject_train.list_loras()`) returns only `interior_style`. DV-111's row notes that its next
run needs a subject LoRA from Task 2.7 or another upload. Outside the repo, the KI-129 sheets and
`~/bringup_inputs/stage2/tools/sf_photoreal_*.py` stay; they're harmless.

## 2026-12-12 — Docs audit against the code (machine 2, mock mode)

Every doc read against the code it describes. Six area reviews (Text Hub + KB, Image Studio, Virtual Staging,
Audio + Video, Atelier, platform and install), with each claim re-checked in the code before a doc was changed.
No code changed.

**Checked.**
- The full suite: 1,811 passed, 0 failed in 7 min 15 s (run in place, `CUDA_VISIBLE_DEVICES=""`).
- The ledger tally in `PROJECT_STATUS.md` §2 holds: 289 rows, 68 pass, 18 partial, 155 pending, 48 retired, the
  same per phase.
- The counts the docs quote: 16 personas + general, 40 ComfyUI recipes, `MODEL_TABLE` 21 rows, 12 `COMPONENT_MODE`
  keys, verify checks per phase 14/13/20/18/8/13/9/9.
- All 35 demo scripts in mock mode: 31 pass. `demo_text_hub.py` fails as before (KI-095); `demo_wedding.py`,
  `demo_image_studio.py` and `demo_packaging.py` are stale (KI-138).
- Logging under the launcher: with uvicorn's own logging config an `offline_ai.*` INFO line is dropped (KI-136).

**Fixed in the docs** (where they had drifted from the code):
- `01_PROJECT_DESIGN.md`: which products use the KB (Chatbot and Essay behind the switch, the Wedding planner; not
  Translation, Novel or Language Teacher), the exceptions to "nothing kept" (the LoRA store; ComfyUI's
  input/output folders, KI-003), Image Studio's ten modes and recipes, the one-pass staging and Place recipes,
  the AB-723 export (scoped out), the per-product endpoint prefixes, and the source trees.
- The product READMEs: Text Hub (persona switch, attachments, test count), KB (users, store layout, file types),
  Virtual Staging and its workflows (resident base per mode, Place's 0.45 for small boxes, multi-view, sweep,
  touch-up, hidden exterior choices), Audio Studio (Convert Voice gone; voice export/import; `/tts_engines`),
  Video Studio and its workflows (the sweep's own recipe, the Style pane's controls), Atelier and its four
  modules.
- `VERIFY_PHASE0…7.md`: real mode by environment variable only (editing `COMPONENT_MODE` has no effect), P2-13 and
  P2-15's wording, Phase 3's ControlNets and Fill fallback, Phase 6's citations and LT → Wedding unload, and a
  KI-136 note in each §0.
- `dev_phases/PHASE_4…7`: scope notes for what was removed or changed.
- `INSTALL_OFFLINE.md`, `INSTALL_LINUX.md`, `FLUXGYM_SETUP.md`: the environment variables, Ctrl+C (KI-101),
  FluxGym's venv, the smoke test's real mode.
- `COMFYUI_CUSTOM_NODES.md`: IPAdapter_plus installed but unused since KI-044; the Windows clone list matches the
  nine packs `setup_comfyui_linux.sh` installs (no MistoControlNet, KI-070); models from
  `download_comfy_models.py`.
- `MODEL_SOURCES.md`: IP-Adapter v2 for Generate, Style and Place (v1 unused by default); the Fill Q5_K_S users;
  two table rows that sat outside the table.
- `scripts/README.md`, `02_DEVELOPMENT_PLAN.md`, `DEFERRED_VERIFICATION.md` (DV-040, DV-069, DV-249 annotated),
  `PROJECT_STATUS.md`.

**New rows in `KNOWN_ISSUES.md`:** KI-134 (the look-around's first step acquires `image_control` and skips the
VLM phrases), KI-135 (Wedding Music leaves the VLM beside ACE-Step), KI-136 (no logging setup), KI-137 (the
staging description cache survives the wipe), KI-138 (three stale demos), KI-139 (the vocal-start slider passes
the server's 60 s cap), KI-140 ("3.00" angles), KI-141 (Language Teacher import errors read "Unprocessable
Entity"), KI-142 (KB ingestion never registers with the idle policy, so its models never idle-unload). None is
high; all open.

**Left as they are** (noted, not changed): stale comments in the code, and three user-visible strings: Image
Studio's Edit intro ("…once Task 2.4 lands") and two dashboard tile texts in `backend/main.py` (Text Hub "all
grounded in the shared Knowledge Base"; the KB tile's "every text task"). They need a code change and a test run.
(Fixed later the same day: "Machine 2: the doc audit's quick fixes".)

## 2026-12-12 — Image-to-3D removed (machine 2, mock mode)

At the owner's request: Image Studio's Image-to-3D mode (TripoSR: one object photo → a `.glb`/`.obj` mesh and a
three.js turntable) is removed. It never ran on real hardware; its weights were downloaded only on the RunPod
machine, so machine 2 has nothing to delete.

**Gone.**
- Backend: `backend/products/image_studio/image_3d/` (`triposr.py`, `mesh_export.py`, `service.py`, README) and
  its router in `main.py`; every `IMAGE_STUDIO_3D_*` setting; the `image_to_3d` `MODEL_TABLE` row (20 rows now);
  the `triposr` engine switch (`COMPONENT_MODE` has 11 keys).
- Frontend: the mode button and pane, `wireImage3d` and the reconstruct call in `image_studio.js`, the turntable
  CSS, `image3d_viewer.js`, and the two three.js addons only it used (`GLTFLoader.js`, `OrbitControls.js`).
  `three.min.js` stays: the look-around tour's viewer and its exported tours use it.
- Downloads: TripoSR and its DINO config left `download_all.py`; Phase 4 now adds no models.
- Scripts and tests: `demo_image_3d.py`, `verify_phase4.py`, `tests/test_image_3d.py`,
  `tests/test_verify_phase4.py`; the commented TripoSR block in `requirements.txt`.

With rPPG already gone (2026-12-08), Phase 4 has no features left: `VERIFY_PHASE4.md` is now a short retired
note, and `verify_phase5.py` and the docs say Phase 5 follows Phase 3. Ledger rows DV-166…DV-170 and
DV-176…DV-178 are retired (now 147 pending, 56 retired). No KI row was Image-to-3D's own.

**Checked.** New test `test_image_to_3d_was_removed` (`tests/test_image_studio.py`): no endpoint (404), no mode
button, pane or viewer, no `image_3d` package, settings, model row or engine switch, and `three.min.js` still served
while the two addons are gone. `test_download_all.py` checks TripoSR left the manifest and Phase 4 adds nothing.
The page in headless Chrome against a mock server: nine mode buttons, the staging presets load, `THREE` and the
look-around viewer are present, switching modes works, no JavaScript errors. `demo_model_manager.py` (its
same-product example now adds `image_upscale`) passes. **The full suite:** 1,782 passed, 0 failed in 6 min 44 s, run in place with nothing on the GPU (1,811 before;
Image-to-3D's own tests and Phase 4's verify test went with it).

## 2026-12-12 — Machine 2: the doc audit's quick fixes (mock mode)

The small issues the doc audit found, fixed in code with a regression test each. Mock mode, no GPU.

- **KI-136** (no logging setup): `backend/main.py` now gives the `offline_ai` logger a console handler at INFO
  when the app is imported, unless the root logger already has one (a script's `basicConfig`, pytest). Checked
  with uvicorn itself on a spare port: the startup KB wipe, the idle sweeper, a model load, a session wipe and
  the unload now print with a time stamp beside uvicorn's own lines. The `VERIFY_PHASE*.md` §0 notes drop the
  workaround.
- **KI-134** (the look-around's stage step): step 1 now builds its prompt the way the staging endpoints do (the
  VLM names the floor, cached per photo; the code is shared, `_describe_for_staging()`) and acquires the mode's
  own base, so furnish and restyle record the Fill base `image_place`, not `image_control`. The look-around tests
  had pinned the old order; they now expect structure → VLM → `image_place` → Fill → Fill → Real-ESRGAN. On the
  card: DV-290 (new).
- **KI-135** (Wedding Music beside the VLM): the music job now unloads any other resident Wedding engine before
  ACE-Step loads, as the planner, invitation and photo tools already do for theirs. On the card: DV-291 (new).
- **KI-137** (the description cache survived the wipe): `session.py` gains wipe hooks (`add_wipe_hook`), called
  after each per-product wipe with its id and after `wipe_all()` with None; a failing hook is logged and the wipe
  goes on. Virtual Staging registers one that clears its cache of VLM descriptions on an Image Studio or full
  wipe.
- **KI-139, KI-140, KI-141** (UI polish): the "Vocal start" slider stops at the server's mix cap, which
  `GET /music/tags` now sends (`mix_max_offset_s`); `setSlider` writes whole-number sliders as integers, so the
  extra angles read "3", not "3.00"; Language Teacher shows the import's errors ("invalid course: level: must be
  one of …") instead of "Unprocessable Entity". Checked in headless Chrome (`--disable-gpu`) against a mock
  server on a spare port, with the mix cap set to 45 s: the slider's max read 45, the angles "3" (the old script:
  "3.00"), fidelity still "0.85", the import error as above, and no console errors on the Audio Studio, Image
  Studio and Atelier pages.
- **KI-142** (KB ingestion never idle-unloaded): `run_ingest` registers the service feature `kb_ingest`, touches
  it and holds the policy's `busy()` for each document. Leaving the KB page with nothing processing unloads at
  once. *Chosen by session 1, for the owner to review:* leaving while a document still processes keeps the
  models until it ends (then the 5-minute window), through a new `IdlePolicy.register_background` that only the
  KB uses, because ingestion goes on after the page closes and unloading the VLM there would fail the document.
  On the card: DV-292 (new).
- **KI-143 and KI-144** (new, found after the download below): with the optional packs on disk, two visual-pack
  tests that assumed no packs failed. One of them had loaded the real SigLIP-2 and showed a real bug: with
  transformers 5.27, `get_image_features` / `get_text_features` return an output object, not a tensor, so the
  embedder crashed at the first image (KI-144, high: the SigLIP pack could never embed anything). Fixed by taking
  `pooler_output` (equal to the full forward's embeddings on the real model), with a test for both transformers
  APIs; on the CPU with the real weights (the pack's device, GPU hidden), three colour images index and "a red
  ellipse" / "a blue ellipse" rank their colour first. The two tests no longer read the machine's cache (KI-143).
- **KI-138 and KI-095** (stale demos): `demo_wedding.py` drops the Keepsakes and checks that only ACE-Step is
  loaded after the song (the KI-135 fix); `demo_image_studio.py` captions the photos (`/subject/caption`) before
  it trains, and its step 9 now leaves the product and checks the meter is back to zero (Try-On, Custom Subject
  and Face Swap load models now, so the old "nothing loaded" check failed once the caption step passed);
  `demo_packaging.py` runs its integrity check against an empty temp folder; `demo_text_hub.py` no longer
  submits translate, novel and essay (each loads the VLM; their own demos cover them). All 34 demos pass in mock
  mode, one after another. `tests/test_demo_scripts.py` runs the four fixed ones in their own processes.
- **The three strings the audit left:** Image Studio's Edit intro no longer says "once Task 2.4 lands"; the Text
  Hub tile says the Chatbot and Essay Writer can ground on the KB when it is switched on (Translation, Novel and
  the personas don't use it); the KB tile names who uses it (those two and the Wedding planner), not "every text
  task". Tests pin the new texts.
- **KI-145** (new, low, open): in that demo run, `demo_kb_frontend.py`'s shutdown wipe logged an ERROR with a
  traceback when `store/index` vanished under it, in the same second the last document finished indexing. The
  demo passed. Probably the ingest's temp-file-then-rename save racing the wipe.

### The phase 7 and pack downloads (owner-approved)

`env/bin/python scripts/download_all.py --phase 7 --packs`, after a `--dry-run` (about 47.7 GB counting the files
already on disk, about 38 GB new). It took 53 s (20:04–20:05 UTC) and exited 0. The integrity check passed for
all 13 entries; the two FLUX placeholders are skipped as always (`download_comfy_models.py --check` covers them).
New on disk: FluxGym's T5-XXL fp16 (9.2 GB, `engines/fluxgym/models/clip`), XTTS-v2 (1.8 GB), ACE-Step 3.5B
(7.8 GB), SigLIP-2 (1.5 GB), the ColQwen2.5 adapter (245 MB) and its base (7.0 GB), Higgs Audio v2 (11 GB) and its
tokenizer (769 MB): about 39 GB. Free disk went from 126 GB to 87 GB. All of it is gitignored; nothing was
installed (session 2 does the installs). `--check-only` again afterwards: 13 PASS, exit 0.


## 2026-12-12 — Machine 2: the core fixes (Part B, mock mode)

The high-severity core issues, in the owner's order, each with regression tests. Mock mode, no GPU. Where a fix
had a real design choice, the owner's answers (relayed by the peer session) decided it; the smaller choices are
marked *chosen by session 1, for the owner to review*.

- **KI-003** (ComfyUI kept every upload and result): the owner's rule was to delete only the app's own files. Each
  upload is now stored in ComfyUI's `input/` as `offline_ai_in_<hash><ext>` and held while a run uses it; the run
  deletes its uploads and its results (with the `.png` and `-audio.mp4` VHS writes beside a clip) from `input/` and
  `output/` as soon as it has the results, failed runs included. The app also sweeps files named `offline_ai_*` on
  start, on stop and on every session wipe (deferred while a run is in flight), overwriting them before the unlink;
  nothing else in those folders is touched. Every bundled recipe already names its output `offline_ai_*`; a test now
  checks all 40. *Chosen by session 1, for the owner to review:* the content-hash names (the same photo keeps its
  name, so ComfyUI's cache still hits on a re-run), the deferred sweep, and the overwrite before delete. On the card:
  DV-293 (new). **For the owner:** the first real-mode start on machine 2 will delete the app's files already in
  `engines/comfyui/ComfyUI/` (8 in `input/`, 295 in `output/`, 218 MB of earlier results). Copy any you want to keep
  first. The 44 older uploads with plain names (`tryon_person.png`, `edit_input_3.png`, …) stay: the app can't tell
  them from your own files; delete them by hand if you like.
- **KI-002** (a wipe left running jobs going): the owner's rule was to cancel any running job of the product at once, free
  the GPU and discard what it produced. New `backend/job_context.py`: each product's job runner opens a ticket per job; a
  wipe (and Atelier's module switch, before its unload) cancels the product's tickets. A cancelled job stops at its next
  checkpoint: any session-store write, any Model Manager load, every ComfyUI step or wait. In real mode the driver also
  takes the prompt off ComfyUI's queue, or interrupts it when it is the one running. Whatever the job wrote into the
  product's temp folder is deleted when it ends, unless the user has already come back. *Chosen by session 1, for the
  owner to review:* LoRA training is not cancelled by a wipe (it is built to run on overnight); the VLM keeps its
  10-minute linger after a wipe. Limit: the engines that run inside the app (ACE-Step, XTTS-v2, Higgs Audio,
  faster-whisper) and a llama-server request finish their current call first, so the GPU stays busy until then.
  On the card: DV-294 (new).
- **KI-001** (no lease: any request could unload a running job's models): the owner's rule was to refuse such a request
  at once, with a busy message naming what runs, no queueing, the running job untouched. The Model Manager now leases each
  running job's models (through the KI-002 tickets): what its request loaded just before it started, plus what it loads
  itself. A product switch, a mode's engine swap, an idle unload and Video Studio's clear-the-GPU call raise
  `ModelBusyError` instead of unloading a leased model; the page shows the existing 503 with "busy: wait for the Audio
  Studio music job to finish (…)".
  So a face swap started during a Generate, or Transcribe during Make Music, now waits for the user to retry
  instead of breaking the running job (`test_faceswap_runs_with_the_flux_base_unloaded` now lets its Generate
  finish first). *Chosen by session 1, for the owner to review:* Release VRAM still frees everything;
  a Knowledge Base photo, video or audio file holds its model while it processes, so a chat waits for it (a text file
  holds nothing); the wording of the job labels. On the card: DV-295 (new).
- **KI-041** (two ComfyUI runs at once shared one WebSocket clientId, and ComfyUI keeps one socket per id, so one
  run heard nothing and timed out): each run now opens its socket under a new clientId and submits its prompt with
  it. A test with a fake ComfyUI that routes as the real one does fails on the old code and passes now. On the card:
  DV-296 (new).
- **KI-042** (Cancel stopped only `accelerate launch`, not the trainer it starts; trainers outlived the app; photos
  could stay in `training_runs/`): the trainer now runs in a process group of its own and Cancel, Release VRAM and app
  stop end the whole group (Windows: `taskkill /T /F`). App stop waits for the run to delete its photos; app start
  deletes any a crash left (none on machine 2); the photos are overwritten before the delete. *Chosen by session 1,
  for the owner to review:* a dev-mode reload stops a training too. Limit: if the app is killed outright, the trainer
  runs on to its end. On the card: DV-297 (new).
- **KI-011** (a chat reply that failed just stopped, and the failed message stayed in the history so every later one
  failed too): every failure now reaches the bubble, with a plain message for a context overflow ("This message is
  too long for the model … Send a shorter one."), and Text Hub, the Wedding planner and the dev chat drop the
  unanswered message, so the next one works. **Left open for the owner:** the message size cap. It needs a new
  default (the longest message allowed), and the rule is not to set defaults; until then llama-server's context
  check is the cap. On the card: DV-298 (new).

At the end of Part B the full suite passes on machine 2 (1,851 passed, 0 failed, 7 min 5 s, run in place) and all
34 demo scripts pass in mock mode, run one after another. Each fix's new tests fail on the code before it. One older
test changed with KI-001: `test_faceswap_runs_with_the_flux_base_unloaded` started a face swap while its Generate
was still running, which is now refused (the Generate's model is leased); it now lets the Generate finish first.

## 2026-12-13 — Machine 2: docs checked against the code before the move to machine 3

The owner is moving the real-hardware work to a third Ubuntu GPU machine and asked that every doc match the code, so
that anyone can start or resume a task from the docs alone. No GPU job ran, except one ComfyUI started by hand for
`check_workflows.py`. Card idle (2 MiB) and ports 8000, 8188 and 8080 free before and after.

**Checked against the code** (with five review passes: product docs, platform docs, install and model docs, the KI
register, the ledger):

- Full suite at `64d9d20`, before any change: 1,851 passed in 7 min 8 s.
- Ledger re-tallied: 298 rows, 68 pass, 18 partial, 156 pending, 56 retired; by phase exactly as in
  `PROJECT_STATUS.md` §2. No duplicates or gaps.
- Counts: 11 `COMPONENT_MODE` keys, 20 `MODEL_TABLE` rows, 40 recipes, 34 demo scripts, 16 personas plus General;
  verify checks per phase 14 / 13 / 20 / 18 / 13 / 9 / 9 (P0–P3, P5–P7); Image Studio 9 modes, Audio Studio 4 tabs,
  Video Studio 3 modes, Text Hub 4 views, Atelier 4 modules.
- `check_workflows.py -q` against a ComfyUI started by hand: **39/40 against 1,602 node types**; only `tryon_mask.json`
  fails (`CatVTONAutoMasker`, KI-049). The nine packs import cleanly; no download line. ComfyUI stopped by its PID.
- Engine checkouts all at the pins in `setup_comfyui_linux.sh` (ComfyUI `237920d` 0.47.0, GGUF `6ea2651`, MultiGPU
  `37a73fe`, KJNodes `a0fc6e4`, controlnet_aux `c2655d2`, BiRefNet_ll `5443a2a`, VHS `775ae69`, x-flux `0032855` with
  the KI-088 patch, IPAdapter_plus `a0f451a`, ReActor `a321171`); llama.cpp `8387d233a` (build 13063). Left as they
  are: pinned, tested and patched.
- `download_comfy_models.py --check`: 43/43 OK (after KI-150 below); `download_all.py --phase 7 --packs --check-only`:
  13 PASS, 2 SKIP (the FLUX placeholders).
- Disk: models 133 GiB (ComfyUI `models/` 78, `hf_home/` 38, FluxGym's T5 9.2, `models_gguf/` 5.7, preprocessor
  checkpoints 1.8); `env/` 6.2, ComfyUI's venv 8.8, llama.cpp 2.1; `~/bringup_inputs/` 446 MB; 87 GB free.
- Git: `main` in sync with `origin/main`; no other branch, stash or open PR in this repo or the owner's two other
  GitHub repos.

**Docs corrected** where they had drifted: the product READMEs (Image Studio and its LoRA store, workflows and Virtual
Staging, including a Task 3.5 section; Audio Studio; Video Studio and its workflows; Text Hub; Atelier; the Knowledge
Base) now describe the 2026-12-12 behaviour (KI-001 busy refusals, KI-002 cancels, KI-003 file deletion, KI-011
chat errors); the verify checklists (P0, P1, P2, P3, P5, P6, P7); the design doc (lazy loading, Release VRAM, the
privacy rules with KI-149's caveat, the endpoints, the folder tree, the download list, the install steps); the
development plan and the phase plans 0, 1, 2, 3, 6, 7, 8 and 9 (dated notes where the build differs); the sandbox
workflow; `INSTALL_LINUX.md` (a hand-start command for ComfyUI, the CUDA 12 cuBLAS that faster-whisper needs,
Ubuntu 24.04's `python3.12-venv`, sizes measured on machine 2, the setup-before-copy order), `INSTALL_OFFLINE.md`
(no HF token in the bundle), `MODEL_SOURCES.md`, `COMFYUI_CUSTOM_NODES.md`, `FLUXGYM_SETUP.md`, `scripts/README.md`,
the KI register (stale statuses: KI-023 fixed by KI-003, KI-043 partly, KI-089, KI-092, KI-104, KI-119 and others).
`PROJECT_STATUS.md` is rewritten around the move: a short "Last updated", machine 3 in §4, a new §4a checklist
(machine 2 → machine 3: survey, install, download or copy the models with `rsync -a`, the bring-up inputs, the
checks with machine 2's expected results), a new ordered §6, the history moved to §6b. `OWNER_DECISIONS.md` has an
"Open for the owner" section. Stale code comments fixed where they misled (the AB-723 export that is out of scope,
ACE-Step's repo, the launcher's CUDA-library note, the verifier's `.bat` hint on Linux).

**Fixed** (each with a test that fails on the old code):

- **KI-146** (low): `demo_image_studio.py` wrote a mock "Marco" LoRA into the real LoRA store and a run folder into
  `training_runs/` on every manual run. It now points both at a temp folder, like the other two demos that train.
  Machine 2's three placeholder LoRAs and run folders were left for the owner (`OWNER_DECISIONS.md` item C),
  and deleted later the same day with their OK (below).
- **KI-147** (low): a staging launch whose first load (the VLM) was refused as busy queued the job anyway; it now
  answers the 503 at once.
- **KI-150** (high, real-only): ReActor's NSFW-check model was in no downloader; offline, every face swap would
  return a black image. Three `faces` entries added to `download_comfy_models.py` (43 entries).

**Recorded, open:** KI-148 (medium: the `verify_phase*.py` scripts can't pass in real mode as written) and **KI-149**
(high, privacy: `session_tmp/` isn't wiped on server start or stop). Both are next in `PROJECT_STATUS.md` §6 item 3.

**Noted, not changed** (stale comments and strings that mislead only a reader of the code; fix them when the file is
next touched): "until Phase 7 installs Wan" (`config.py`, `multiview.py`, `virtual_staging/service.py`); the "STUB"
notes in `image_studio.html`, `image_studio.js`, `text_hub.html` and `main.py`; "five active modes"
(`image_studio/service.py`); "SIX sub-module" (`session_wipe.js`); Dance Coach and PPT Maker mentions (`config.py`,
`invitations.py`); "no toggle" for the KB (`config.py`, `kb_client.py`); retired DV rows cited by `verify_phase5.py`
(DV-196) and `verify_phase6.py`, and P0-14's "§14" (should be §11) in `verify_phase0.py`; `test_staging.py`'s
docstring, `place_furniture_demo.py`'s "no reloads", `lookaround_viewer.js`'s "pinch", the staging copy naming
MistoLine in `image_studio.html`, `release_vram.js`'s "stub route"; `demo_music.py` naming an undefined
`OFFLINE_AI_AUDIO_STUDIO_VOICE_MODELS_DIR`; `dev_mode.py` logging as `backend.dev_mode`, outside KI-136's handler;
`config.py` calling the ComfyUI folders "informational"; an unused `WEDDING_MAX_INVITES`; `.gitignore`'s
`scratch_rppg/`.

At the end: the full suite passes (1,857 passed, 0 failed, 7 min 5 s) and `demo_image_studio.py` passes with the real LoRA store
unchanged.

**Later the same day: the mock LoRAs deleted** (the owner's OK, `OWNER_DECISIONS.md` item C). Each was checked
first (`trainer_mode: mock`, `job_id` matching its run folder), then deleted by exact path:
`backend/products/image_studio/loras/marco-{77e97a,8c1cc4,515a44}.{safetensors,json}` and
`training_runs/img-{77e97a2b5fc3,8c1cc4964ed6,515a442bf9e2}/` (16 KB each: `dataset.toml`, `train_command.txt`,
`train.log`, an empty `outputs/`). The LoRA store holds only `interior_style` again and `training_runs/` is empty.
Both folders are gitignored, so nothing in git changed but these docs.

## 2026-12-15 — Machine 3 set up (PROJECT_STATUS §4a); the bring-up inputs made again

**The machine.** A Kasm container like machine 2: NVIDIA RTX 2000 Ada Generation 16 GB (16,380 MiB), driver
595.112.13 / CUDA 13.2, Ubuntu 20.04, RAM capped at 31.0 GB by the cgroup (v1; `free` shows 251 GB), a 219 GB
local overlay disk with the repo at `~/Documents/OfflineAI`. Same card, same RAM cap and nearly the same driver as
machine 2 and the pod, so peaks and OOM holds compare directly (§4a step 7).

**Install** (`INSTALL_LINUX.md` §0–§5, done by the owner earlier the same day): `env/` on Python 3.12.16,
llama.cpp at `8387d233a` against `/usr/local/cuda-12.8`, ComfyUI 0.47.0 (`237920d`) with torch 2.15.0+cu132 and
the nine packs from `setup_comfyui_linux.sh`, the Hugging Face login (`hf_home/token`, mode 600).

**Models, all downloaded (none copied):** `download_all.py --phase 1`, every ComfyUI group (`video` included) and,
this session with the owner's OK, `download_all.py --phase 7 --packs` (XTTS-v2, ACE-Step, Higgs Audio v2 and its
tokenizer, SigLIP-2, ColQwen2.5 and its base, FluxGym's T5-XXL). Checks: `download_comfy_models.py --check` all 43
OK (exit 0); `download_all.py --phase 7 --packs --check-only` 13 PASS, 2 SKIP (the FLUX placeholders). On disk:
ComfyUI models 79 GB, `hf_home/` 38 GB, `engines/fluxgym/models/` 9.2 GB, `models_gguf/` 5.7 GB; 57 GB of the
disk free afterwards. No `model_store.local`. The LoRA store holds `interior_style` only.

**The bring-up inputs are lost.** Machine 2 was destroyed before `~/bringup_inputs/` (446 MB: the staging photos,
the people, garments and painted masks, both harnesses, `exp/` and the owner's sheets) was copied off, so §4a
step 4 could not be done, and the prompts behind those photos were never recorded. In their place, two scripts are
now in the repo (`scripts/README.md`):

- `scripts/bringup/measure.sh <label> <command...>`: one job's wall time, the card's peak VRAM (`nvidia-smi` every
  2 s, GB = MiB ÷ 1000 as in every entry here) and the cgroup's peak `total_rss`; refuses to start unless the
  card is idle and ports 8000, 8188 and 8080 are free; output in `~/bringup_inputs/runs/`.
- `scripts/bringup/make_inputs.sh`: the staging set made again with the app's FLUX Generate, seed 20261210, prompts
  in the script so the set can be made again anywhere: `empty_room`, `empty_bedroom`, `empty_kitchen_diner`,
  `furnished_living`, `furnished_bedroom`, `house_front`, `house_bungalow` (1024×768), `armchair`, `sofa`
  (1024×1024) and `artdeco_reference` (1024×768), into `~/bringup_inputs/staging/inputs/` (outside the repo). Every
  picture was looked at. The first `empty_kitchen_diner` had a table and bar stools (FLUX draws what "no table or
  chairs" names); its prompt now describes only the bare floor and the kitchen wall, and the remake is empty.
  Each took 162–185 s cold, peak 12.0–13.7 GB, RAM 15.2–15.6 GB.

Still to make: the try-on and face-swap set (made people, garments, painted masks), when §6 next needs it.
**Comparisons with earlier results are by numbers only from now on:** the new photos are not the old ones.

**Checks (§4a step 5):**

| Check | Result |
|---|---|
| `verify_offline_install.py --require-models --phase 1` | VERIFY: PASS |
| Test suite (`CUDA_VISIBLE_DEVICES="" OFFLINE_AI_COMFY_PORT=18188`, GPU idle) | **1,857 passed**, 0 failed, 5 min 33 s (machine 2: 7 min 5 s) |
| `check_workflows.py -q`, ComfyUI started by hand (up in 10 s) | **39/40 against 1,602 node types**, only `tryon_mask.json` (KI-049); the nine packs imported with no failure |
| `test_comfy_driver.py` | OK in 11 s (machine 2: 35 s), peak 0.10 GB |
| `test_generate.py t2i` (1024², random seed, fp8) | a correct photo (a fox in snow) in 182 s; peak VRAM **14.44 GB** (machine 2: 11.94 GB, same card), RAM 15.6 GB. The 1024×768 input renders peaked at 12.0–13.7 GB; the 14.44 GB is a short peak the 2 s sampling caught here and missed on machine 2, still under the 16 GB ceiling. Watch it on the next fp8 checks |
| `test_staging.py furnish` on the new `empty_room.png`, `--style modern --room living_room --seed 20261210`, comfy + structure + VLM real | complete in **211 s** wall (machine 2: 230 s); `fill_band` on Q5_K_S, no fallback; VLM floor "light oak board" in 1.57 s; peak VRAM **11.13 GB** (machine 2: 10.90 GB); RAM 8.9 GB (machine 2: 6.6 GB). Walls, window and radiator kept; two armchairs, a sofa, an ottoman, a coffee table with a vase and a rug added. Mean difference from the empty source 22.2/255 (machine 2's on the old photo: 25.3). Looked at: the floor's board seams turned into a plain cork-like texture inside the band, and the armchairs are a little shapeless. Not a regression check (a new photo), so no ledger row changes. Output in `~/bringup_inputs/staging/exp/machine3_furnish_room_s20261210/`. This is machine 3's reference result |

After each GPU check the card was back to 2 MiB and ports 8000, 8188 and 8080 were free.

**Docs fix:** `INSTALL_LINUX.md` §4a's command for starting ComfyUI by hand wrote its pid file one folder above the
repo (`cd … && python … &` sends the `cd` to the background with Python, so the `echo $! > ../comfyui.hand.pid` ran
from the repo root), and its `kill` line then found no file. The command now runs in three plain lines and waits
for ComfyUI to answer.

## 2026-12-15 — Machine 3: the 2026-12-12 fixes on the card (DV-290…DV-298); KI-151…KI-158

`PROJECT_STATUS.md` §6 item 2. The app ran as in §5 (`vlm`, `embeddings`, `whisper`, `comfy`, `structure` real; DV-292
with only the first three), driven through its HTTP API on `127.0.0.1:8000` by a small Python client (no browser on
machine 3): leaving a page is the page's own `POST /api/session/wipe {product_id}`, switching an Atelier card is
`POST /api/atelier/switch`, "two tabs" are two requests from two threads. One app run per check, each started on an idle
card (2 MiB) with ports 8000, 8188 and 8080 free and stopped with Ctrl+C to its process group (as a terminal does; each
stop took 1.0–2.8 s and left no process, 2 MiB on the card). A monitor logged, to the millisecond, `nvidia-smi` and the
cgroup's `total_rss` every second, `/api/models/status`, every new line of the server log and of ComfyUI's
(`engines/comfyui/comfyui.log`), and every file added to or removed from ComfyUI's `input/` and `output/` (every 0.2 s).
`measure.sh` wasn't used: it refuses to start while the app holds port 8000; peaks below come from the monitor's
samples (GB = MiB ÷ 1000). The harness is in `~/bringup_inputs/dv_checks/tools/`, the runs in `~/bringup_inputs/dv_checks/`
(outside the repo). Every output picture and clip was looked at (clips through frames pulled with `ffmpeg`).

**Inputs.** The staging photos from `make_inputs.sh`; the face-swap source face, synthetic, made with the app's FLUX
Generate (`make_inputs.sh faceswap_source`: a front-facing head-and-shoulders portrait of a grey-bearded man, seed
20261210, 184 s, 12.22 GB; prompt in the script; into `~/bringup_inputs/people/`); the video targets from
`scripts/bringup/fetch_video_inputs.sh` (now in the repo): two CC BY-SA 4.0 Wikimedia Commons clips, real footage
with the owner's OK of 2026-12-15 (`OWNER_DECISIONS.md` "How to work"), cut to the app's limits, credits in
`~/bringup_inputs/video/CREDITS.txt`. A 2 s cut (`faceswap_2s.mp4`, 60 frames) was added for a swap that has to run to
its end.

**Not run:** ACE-Step, XTTS and FluxGym aren't installed, so DV-294 case (3) and DV-295 cases (1) and (4) (Make Music)
were skipped, and DV-291 (Wedding Music) and DV-297 (the trainer) stay pending. The second clip's harder cut
(`wp25_mireia/faceswap_cuts_5s5.mp4`: cuts and frames with no face) wasn't needed by any row and wasn't run (~20 min
on the CPU, KI-153).

| Row | Result | Evidence |
|---|---|---|
| DV-293 (KI-003) | 🐧 pass, after KI-152 and KI-155 | Start, stop and leaving Image Studio swept only the app's `offline_ai_*` files once KI-152 was fixed; during a Generate i2i, an Edit upscale, a 165-frame face swap and a 93-frame video upscale each upload was in `input/` under its `offline_ai_in_<hash>` name and gone with the results when the job ended (the face swap's clip and frame stayed: KI-155, fixed, verified in DV-295); stop in 1.4 s, 2 MiB; peaks 12.09 GB (Generate), 1.88 GB (swap) |
| DV-294 (KI-002) | 🐧 partial | (1) Generate left at step 4: interrupted 1.5 s later, 11.9 → 0.24 GB in 1.1 s; (2) face swap left at 75 s: interrupted in 0.5 s, uploads deleted (run twice); (4) Novel: the VLM unloaded at once, llama-server stopped in 0.4 s (KI-156 logged it as a failure: fixed); (5) logo → Wedding: ComfyUI stopped 5.4 s later, the plan 6 s on loaded and stayed; sent at once it hit a CUDA OOM (KI-157, open). Case (3) Make Music not run (no ACE-Step) |
| DV-295 (KI-001) | 🐧 partial | (2) a Generate during a 60-frame face swap: 503 in 0.10 s with "busy: wait for the Video Studio faceswap job…"; the swap finished clean, then the Generate ran (12.45 GB). (3) a chat during a KB caption: refused with "busy: wait for the Knowledge Base's processing…", then answered. Cases (1) and (4) need Make Music: not run |
| DV-296 (KI-041) | 🐧 pass | Two Generates 0.5 s apart from two threads: each progress moved only during its own prompt, both finished (2 min 16 s, 3 min 52 s); ComfyUI's `/history` shows two client ids; peak 14.43 GB |
| DV-298 (KI-011) | 🐧 pass | 100,000 characters to Text Hub's chat and the Wedding planner: "This message is too long for the model (it needs about 19809 tokens …; the model holds 16384). Send a shorter one.", no traceback; the next "What is 2+2?" answered each time; 7.20 GB |
| DV-290 (KI-134) | 🐧 pass | Structure maps → VLM floor phrase ("on the existing light oak board floor", 1.5 s) → llama-server stopped → `image_place`; the meter showed `image_place` for the whole staging step, never `image_control`; 4096×2048 view, floor colour kept; staging 11.17 GB, tour peak 14.83 GB, RAM 18.5 GB |
| DV-292 (KI-142) | 🐧 pass | With the page open, the VLM and whisper unloaded 311 s after a 3.8 s video finished (llama-server stopped, 10.4 GB → 104 MiB); leaving mid-document logged "background work still running", the document completed and the unload came 314 s later; peaks 10.54 / 10.46 GB |

**Found and fixed** (each with a regression test that fails on the old code):

- **KI-152** (low): an `offline_ai_*` symlink in ComfyUI's folders cost its target. `_app_file()` resolved the whole
  path, so the sweep followed the link and overwrote and deleted the file it pointed at. On the first start a test link
  to `input/example.png` made the sweep report "removed 3" for two app files, and ComfyUI's own `example.png` went
  (restored with `git checkout` in ComfyUI's checkout). Now only the folder part is resolved and a link is never the
  app's file; at the next start and stop the link and `example.png` both stayed.
- **KI-155** (medium, privacy): a face swap that keeps the audio left its swapped clip (`…00001.mp4`) and first frame
  (`.png`) in ComfyUI's `output/` until the next sweep: VHS reports only the `-audio.mp4` it muxes, and the cleanup
  matched siblings by that name. Now `-audio` is stripped first; DV-295's swap on the fixed code left nothing.
- **KI-156** (low): leaving Text Hub mid-Novel logged the cancelled job as "failed" with a traceback (the leave stops
  llama-server under the running request). A failure after the wipe now logs and reads as the cancel; the Essay job had
  the same shape and got the same fix.

**Found, recorded, left open:**

- **KI-157** (medium, the owner's choice): right after a leave or an Atelier switch mid-ComfyUI-job, the Model Manager
  shows the card free while ComfyUI still holds the base until the interrupted step ends (ComfyUI applies `/free`
  after the prompt). A Wedding plan sent 0.03 s after leaving Brand Designer's 4-logo job failed: llama-server ran out
  of memory (`cudaMalloc failed` for 4,168 MiB, 13.4 GB still held); the card freed 6 s after the switch. The fix (the
  next load outside ComfyUI waits for ComfyUI to be idle and its VRAM to drop) needs a new time limit, so it waits.
- **KI-153** (medium): ReActor runs on the CPU. `onnxruntime-gpu` 1.32 in ComfyUI's venv can't load its CUDA provider
  (`libcurand.so.10` missing; cuBLAS/cudart 13 are in the venv but off the loader path). A 165-frame swap at 640×368
  took 24.6 min (16 min of it finding the face in each frame, ~5.8 s a frame; the swap ~2.7 s a frame) at ≤ 1.9 GB.
  Fixing it needs a package (the owner's OK).
- **KI-154** (low): a video face swap's progress bar fills five times (one ComfyUI progress bar per pass: a 1 s one,
  the NSFW check, the face analysis, the swap, the restore) and its ETA counts from the first pass: 6,067 s shown with
  ~7 min to go.
- **KI-151** (low, the owner's find): the test suite works in the repo's real `session_tmp/` (no `conftest.py` sets
  the folder); a run left `session_tmp/comfy_mock_input/` and `comfy_mock_output/` there again today. The suite was
  run only with the app stopped.
- **KI-158** (low): two tests race their own mock job (they assert the submit reply says `pending` or `running`,
  and a fast mock can already be `complete`); the TTS one failed once in today's first full run.

Also seen: stopping the app with Video Studio open left `session_tmp/video_studio/` (225 MB: the source face, the
target clip and both results) on disk, KI-149 as recorded; it was deleted by hand. The video upscale's clip has 94
frames for 93 in (3.917 s for 3.875 s). ReActor reloads its NSFW classifier once per frame (KI-150's model), ~0.27 s a
frame.

**Tests:** 1,861 passed, 0 failed (5 min 26 s, the app stopped, `CUDA_VISIBLE_DEVICES=""`); the run before it had
one failure, `test_tts_round_trips_to_a_decodable_wav` (`assert 'complete' in ('pending', 'running')`: KI-158), whose file
then passed five times in a row. The KI-152/KI-155 tests (`tests/test_comfy_driver.py`) and the KI-156 tests
(`tests/test_longform.py`) fail on the old code.

## 2026-12-15 — The owner's answers recorded; B6, B8, G and I built (branch `owner-decisions-2026-12-15`, mock mode)

`OWNER_DECISIONS.md` "Open for the owner" and its new "The owner's answers (2026-12-15)"; `PROJECT_STATUS.md` §6
item 6. The work was done in a git worktree (`~/Documents/OfflineAI-decisions`, branch `owner-decisions-2026-12-15`
from `origin/main` at `d37d70c`), because another session was fixing KI-149, KI-147 and KI-148 in the main checkout
on `main` at the same time and used the GPU. Mock mode only: no GPU, no app, no ComfyUI or llama-server, nothing
installed. The tests ran with the main checkout's Python from the worktree's root (`CUDA_VISIBLE_DEVICES=""
OFFLINE_AI_COMFY_PORT=18188`), so they used the worktree's own code and its own `session_tmp/`. The branch is pushed,
not merged: it touches `backend/main.py` (one import, a response model and the new `GET /api/jobs/running` route),
which that session also changes.

**Recorded:**

- **A (KI-011):** no extra chat-size cap; llama-server's 16,384-token context check stays the limit. KI-011 fixed;
  DV-298's note updated.
- **B:** B1–B5, B7, B9 and B10 kept as built ("kept, owner 2026-12-15" in KI-003, KI-002, KI-001, KI-042 and KI-142).
- **E, H and KI-049 option (c):** approved, pending install (the installs session builds them; XTTS-v2's CPML
  accepted, KI-098).

**Built:**

- **B8 (KI-001):** a busy refusal (503) names the job in plain words, e.g. "Busy: the Video Studio face swap is still
  running. Try again when it finishes."; the internal detail (ticket, model keys, lease holders) goes to the log
  only. New `backend/job_names.py` gives every job label a plain name (39 modes); a whole-GPU refusal names the
  Custom Subject training, Video Studio's video model or "another part of the app", and says what to do.
- **B6 (KI-001):** Release VRAM stays the panic button, but while any job runs the page first asks "A job is running.
  Stop it and free the GPU?" (the new `GET /api/jobs/running`); Cancel does nothing, OK frees as before, and with no
  job running there is no question. If the check itself fails the page frees without asking. The page's real
  `api.js` and `release_vram.js` were run in headless Chrome (`--headless=new`, `fetch` and `confirm` stubbed, no
  app): no job, no question, freed; a job and Cancel, the exact question, nothing freed; a job and OK, freed; the
  check failing, freed without asking; the button enabled again each time. Card check: DV-295 case (4).
- **G (KI-157):** before a load outside ComfyUI (llama-server, the in-app engines) the Model Manager waits until
  ComfyUI is idle and its VRAM has dropped, up to `COMFY_FREE_WAIT_S` = 30 s (`OFFLINE_AI_COMFY_FREE_WAIT_S`; 0
  turns it off), then goes ahead whatever happened, and logs the wait. It waits only when its `/free` went out while
  ComfyUI had a prompt running or queued (ComfyUI applies `/free` after that prompt); no wait in mock mode or with
  ComfyUI not started. On the way: llama-server's early-exit error quoted the whole log file, earlier runs
  included; it now quotes only this start's lines (in KI-157's row). Card check: DV-299.
- **I (KI-154):** a video face swap shows one named bar per pass ("Loading frames", "Checking frames", "Analysing
  faces", "Swapping faces", "Restoring faces", e.g. "Analysing faces 40/165"), the ETA restarting with each pass on
  that pass's own speed and the elapsed time counting from the start. Each pass is named from the node that sends
  it, by its type in `reactor_video_faceswap.json`, not from the order of the events. The mock now sends the
  recipe's passes. Card check: DV-300.

No new KI IDs were used (KI-159 went to the bug-fix session on `main`, so the next free is KI-160); the new ledger
rows are DV-299 and DV-300.

**Tests:** 1,896: 1,895 pass and 1 is skipped; 35 new: `tests/test_job_names.py` (11),
`test_release_vram_confirm.py` (5), `test_comfy_free_wait.py` (9), `test_faceswap_passes.py` (7), one in
`test_model_leases.py` and two in `test_vlm.py`. The skip is `test_comfy_patches.py`'s x-flux-comfyui check (the
worktree has no `engines/`), as in this worktree's first run on `origin/main` (1,860 passed, 1 skipped, 8 min 13 s).
The first full run (13 min 2 s) had one failure, `test_training_holds_the_exclusive_gpu_lock_against_other_products`,
which still looked for the old "training in progress" (fixed in the B8 follow-up commit). The second (8 min 21 s):
1,894 passed, 1 skipped, and P0-13 (`test_full_verify_all_checks_pass_in_mock_mode`) failed: it reads the real card
through NVML, and the bug-fix session's GPU use moved the card from 0.57 to 1.42 GB during the check, as on
2026-12-10. Its file then passed alone (8 passed). It touches nothing changed here.

The branch was merged into `main` after the KI-149/KI-148 session's push (`e232e46`); see the next entry and its
merge commit.

## 2026-12-15 — Machine 3: KI-149 fixed; the verify scripts run on the card (KI-148); KI-159…KI-163

`PROJECT_STATUS.md` §6 item 3: three recorded bugs, highest severity first. Every card run started on an idle card
(2 MiB) with ports 8000, 8188 and 8080 free, one at a time, with `OFFLINE_AI_COMPONENT_MODES=comfy=real,structure=real,vlm=real`
and the environment `start_offline_ai.sh` gives the app (offline switches, `HF_HOME`, the NVIDIA libraries), measured
with `scripts/bringup/measure.sh` (GB = MiB ÷ 1000). Outputs are in `~/bringup_inputs/verify/phase{2,3,7}/` and the run
logs in `~/bringup_inputs/runs/verify_phase*_real.*` (outside the repo). Every picture was looked at, and every clip
through frames pulled with `ffmpeg`.

**KI-149 (high, privacy): fixed.** The lifespan now wipes the whole session store at start and at stop
(`session.wipe_on_app_start_or_stop()`; details and tests in the KI row). On the card: an Image Studio upscale with its
page left open, then Ctrl+C: `session_tmp/` gone, "app stop wipe -- 1 session(s) dropped, 2 file(s) … securely
deleted" (15 s, 1.06 GB, 3.1 GB RAM). After a `kill -9` the two files stayed, and the next start deleted them (1 s).
The `kill -9` left the app's ComfyUI running on 8188 (196 MiB, KI-007), stopped by hand. The stop wipe was seen again
when the hung Phase 2 run below was stopped with Ctrl+C: it cancelled the queued job, then ComfyUI stopped.

**KI-147 (low): already fixed.** It was fixed on 2026-12-13 (commit `2cba823`, the doc check before the move); the
status line still listed it. Its test (`tests/test_virtual_staging.py`) fails on the code before that commit and passes
now. Nothing more was needed.

**KI-148 (medium): fixed.** The five per-phase scripts share `scripts/verify_common.py`: `--timeout S` (each job's
limit; in real mode the default is 1800 s, and ComfyUI's own limit is raised to match) and `--out DIR` (every picture
and clip a job returns, numbered by check). In real mode, "nothing loaded" means the meter within 1 GB of the run's
starting reading, after a 30 s settle (`IDLE_SLACK_GB`: the meter read 0.42 GB on the idle card and 0.59–0.84 GB with
ComfyUI kept warm after `/free`). Each script takes real inputs (`--face-source`, `--face-target`, `--room`,
`--exterior`, `--reference`, `--furniture`, `--speech-clip`, `--clip`, `--sweep-image`); a check that can only work
with a mock lever says so and points to the smoke script that does it for real (P3-08). Tests:
`tests/test_verify_real_mode.py` (19; the 13 that run the scripts fail on the old ones). Mock runs after the change:
Phase 2 20/20, Phase 3 17 + 1 SKIP, Phase 5 13/13, Phase 6 9/9, Phase 7 9/9. Phases 5 and 6 stay in mock mode: their
engines (ACE-Step, XTTS-v2) aren't installed.

| Run | Result | Wall | Peak VRAM | Peak RAM |
|---|---|---|---|---|
| `verify_phase2.py`, first run | hung at P2-06 (KI-159), stopped with Ctrl+C | 1,880 s | 15.34 GB | 22.8 GB |
| `verify_phase2.py`, ComfyUI patched | **PASS 20/20** | 1,974 s | 15.17 GB | 22.1 GB |
| `verify_phase3.py` | **PASS 16, SKIP 2** (P3-08 mock lever, P3-15 out of scope) | 2,060 s | 14.53 GB | 22.2 GB |
| `verify_phase7.py` | **PASS 9/9** | 1,659 s | 14.54 GB | 19.4 GB |

*Phase 2* (`--face-source`/`--face-target`: the synthetic faces from `make_inputs.sh`; P2-16 the store LoRA
`interior_style`; the other inputs are the script's drawn stand-ins, flat colours, so those pictures show wiring, not
quality). Text-to-image (the fox), sketch, style (the blue style over the sketch's layout), the face swap (21 s on the
CPU, KI-153), the LoRA's living room, P2-17's lighthouse and P2-18's room are right. Image-to-image, reference,
inpaint, outpaint, background removal (fully transparent, as for a flat image), replace, upscale (the 256 px red
square), face restore (unchanged, no face) and try-on (the flat green garment wasn't carried; the real photos worked in
DV-097…DV-102) all match their stand-ins. DV-124: 🐧 partial.

*Phase 3* (`make_inputs.sh`'s staging photos): structure maps right, the cache's second read identical (md5); furnish
right ("on the existing light oak board floor", 1.6 s); restyle with the art-deco reference (read as "art deco,
emerald, gold, white and black, velvet, marble, brass, walnut…", 4.1 s) carried only its accents; exterior kept the
house; multiview three consistent angles; the sweep 93 frames at 704×528, steady; touch-up removed the odd piece;
upscale 8 s; the geometry overlay lines up (now saved with `--out` too). Place My Furniture came out wrong (KI-161).
DV-159: 🐧 partial.

*Phase 7* (`--clip`: `faceswap_2s.mp4`, the 2 s cut of the CC BY-SA interview clip, 640×368, 60 frames;
`--face-source` the synthetic face; `--sweep-image` the empty room). P7-02's swap is right (60 frames with the audio,
8 min 42 s on the CPU), and so is P7-08's swap (4 min 1 s); the upscale is 1280×736, sharper with Enhance, the face
kept (61 frames for 60: the off-by-one seen before, 94 for 93); the five Style jobs came out 704×704 (KI-162, fixed
after the run; on the fixed code the cinematic Style rendered the same clip at 704×400, the source's framing kept, the
speaker's features drifting a little; 127 s, 14.95 GB, above Style's 13.00 GB estimate); the sweep is the right room
until a person walks in (KI-163). DV-274 and DV-275: 🐧 partial.

**Found and fixed** (each with a regression test that fails on the old code):

- **KI-159** (high): the first real Phase 2 run hung at P2-06. After P2-05 (Generate with a reference: the XLabs
  IP-Adapter), the session wipe's `/free` killed ComfyUI's prompt worker (`AttributeError: 'DoubleStreamBlockProcessor'
  object has no attribute 'ip_adapters'` in `unload_all_models()`); its HTTP server stayed up, so the inpaint sat in
  the queue at 0 %. The owner's status-review session reported it at 21 minutes; the run was stopped with Ctrl+C (the
  stop wipe cancelled the job, ComfyUI stopped, 2 MiB). ComfyUI 0.47's dynamic-VRAM patcher puts the object patches back
  before restoring the weight backups; a local patch reverses the order, as its base class does, and
  `setup_comfyui_linux.sh` now applies `scripts/patches/core/ComfyUI-*.patch` to ComfyUI itself. On the patched card
  ComfyUI survived `/free` after P2-05 (154 MiB, the next prompt ran) and after P2-13 (style), and Phase 3 ran on past
  P3-09's IP-Adapter pass.
  The hung run's logs and pictures are kept as `~/bringup_inputs/runs/verify_phase2_real_hung_ki159.*`.
- **KI-162** (medium): a real Style job on an mp4 came out square, stretched. `render` read the clip's size with
  Pillow, which can't open mp4; it now asks ffprobe. The fixed code rendered the clip at 704×400 on the card.

**Found, recorded, left open:**

- **KI-160** (medium, the owner's choice, `OWNER_DECISIONS.md` J): the driver can't tell a dead ComfyUI worker from a
  slow job, so each job waits the full 1800 s. A fix needs a new time limit.
- **KI-161** (low): P3-09's fixed mask box sat on a chair the restyle had added; the sofa landed in it but reads as a
  low bench seen from behind, with the chair showing through. Changing how a placement treats what is under the mask
  would be the owner's call.
- **KI-163** (low, the owner's choice, `OWNER_DECISIONS.md` K): the empty room's sweep had a passer-by walk in during
  its last second. The negative prompt names no people; a prompt change waits for a sheet.

Also seen: the watercolor Style jobs (4 steps, denoise 0.475) changed the speaker's face and skin tone in three of four
runs (P7-05 twice, P7-07); P7-08's and the cinematic P7-04 (30 steps, denoise 0.35) kept him. Style's strength and presets
are Stage 4 work for the owner; nothing was changed. The release checks (P2-18, P3-16, P7-07) compared with the
run's starting reading, as meant, but printed another one as the baseline (P7-07 printed 8.65 GB, read while the
sweep's models were still on the card); they now print the reading they compare with.

**Tests:** 1,891 passed, 0 failed (7 min 48 s, the app stopped, `CUDA_VISIBLE_DEVICES=""`). The new tests: four in
`tests/test_main.py` (KI-149), 19 in `tests/test_verify_real_mode.py` (KI-148), five in `tests/test_comfy_patches.py`
(KI-159) and two in `tests/test_video_studio.py` (KI-162); each fix's tests fail on the old code, as its KI row says.
The suite left no `session_tmp/` behind (KI-151).

## 2026-12-15 — Machine 3: the approved installs (H, E); FluxGym trains a person LoRA; the leftover rows; KI-164…KI-169

The installs the owner approved on 2026-12-15 (`OWNER_DECISIONS.md` E and H; KI-049 option (c) waits, below), each
checked on machine 3's card, then the ledger rows they unblocked. Every card run started on an idle card (2 MiB) with
ports 8000, 8188 and 8080 free, one at a time, measured with `scripts/bringup/measure.sh` (GB = MiB ÷ 1000), driven
through the HTTP API (and, for B6's dialog, the page itself in headless Chrome). Before each install the target's
`uv pip freeze` was saved (`~/bringup_inputs/freeze/`) and used as constraints; afterwards no existing pin had moved
in `env/` or in ComfyUI's venv. Pictures of people are synthetic (the app's own FLUX Generate), voices are the app's
own TTS output, and both stay in `~/bringup_inputs/`, outside the repo. Every picture was looked at; every audio file
was listened to through Whisper and its levels.

**H (KI-153): ReActor on the GPU.** CUDA 13's curand wheel (`nvidia-curand==10.4.5.76`) in ComfyUI's venv, and the
driver puts the venv's `nvidia/*/lib` folders in front of ComfyUI's `LD_LIBRARY_PATH` (`setup_comfyui_linux.sh`
installs the wheel when ReActor is installed; `INSTALL_LINUX.md` §4a). The 165-frame swap: 111 s on the GPU, 24.6 min
on the CPU before; peak 3.85 GB. Found on the way: KI-164 (with face restore off, ReActor still ran GFPGAN on every
frame; fixed, 103 s → 64 s). DV-300 (KI-154's named bars) pass. Commit `951c282`.

**E: XTTS-v2 (KI-098).** coqui-tts with its `codec` and `cuda` extras into `env/` (51 packages added, none changed;
`six` added by hand, an undeclared import). The 0.28.0 release fails with `env/`'s transformers (≥ 5.24 passes the KV
cache as `cache`), so it comes from idiap's commit `7d547ee` (0.28.0 plus that fix, the same dependencies). The CPML is
accepted without a prompt: `COQUI_TOS_AGREED=1` in `config.set_offline_env` and both start scripts. On the card
(`xtts_tts_clone`, 34 s, 2.20 GB, 6.3 GB RAM): first load ~14 s, 11.6 s of speech in ~3 s; a ~6 s clone of the app's
own default voice (pitch 99 Hz against the reference's 101 Hz and the default's 135 Hz); Whisper read the default
voice, the clone and a French line back word for word. `INSTALL_LINUX.md` §5a. Suite 1,936. Commit `8c10996`.

**E: ACE-Step.** `ace-step` from `2571b81` with `--no-deps` (its own pins would move transformers back to 4.50), plus
only what its pipeline imports: torchvision 0.29.2, diffusers 0.43.0, loguru, py3langid, pypinyin, hangul-romanize,
spacy (26 packages added, none changed). KI-053 fixed (a float WAV vocal now goes through the ffmpeg decoder; every
song is made 16-bit PCM). On the card (`acestep_song_30s`, 37 s, 8.34 GB, 4.8 GB RAM): a 30 s song with verse and
chorus in 26.5 s, 48 kHz 16-bit stereo, Whisper reads the lyrics back in order; a 20 s instrumental with no voice; the
XTTS narration as a float32 WAV mixed over the song in 1.9 s. Release VRAM (`audio_release_reload`, 68 s, 8.34 GB):
XTTS unloads in 0.6 s and reloads in 9.6 s, ACE-Step in 0.9 s and 12.6 s. ACE-Step holds ~8.1 GB, not its 3.5 GB
estimate, and a 60 s song peaks at 10.36 GB for a second at its decode: KI-165, recorded for the owner (item L).
`INSTALL_LINUX.md` §5b. Suite 1,936. Commit `f659613`.

**E: FluxGym.** FluxGym `0667073` and sd-scripts `b8d1eb0` in `engines/fluxgym/`, in their own venv
(`engines/fluxgym/env`, Python 3.12, 186 packages, `uv pip check` clean, 8.3 GB). torch 2.6.0 cu124, as sd-scripts'
README says, not FluxGym's cu121: that index stops at torch 2.5.1, too old for the bitsandbytes 0.51, open-clip-torch
and optimum-quanto FluxGym pins. The fp8 base, CLIP-L and the VAE are symlinks to ComfyUI's copies; T5-XXL fp16 was
already downloaded. `INSTALL_LINUX.md` §5c; `FLUXGYM_SETUP.md` updated to match.

- *The photos* (`people_subject_set`, 750 s, 15.94 GB, 12.3 GB RAM): 12 FLUX Generate scenes of a man (three prompts ×
  four, seeds 20261210, 4242, 20261211, 768×1024), then the app's face swap with one FLUX-made face, so all twelve show
  the same synthetic person. Sheets in `~/bringup_inputs/dv_checks/sheets/`.
- *The first run* failed a minute in: kohya loads the CLIP-L and T5 tokenizers by their hub names from the HF cache,
  and nothing had fetched them (KI-166, high, fixed: `download_all.py --phase 2` fetches both, 4.4 MB; test).
- *The training* (`fluxgym_person_train`, 1,629 s, 13.97 GB, 16.8 GB RAM): captions in 26 s (each starts with the
  trigger, the VLM alone at 7.27 GB), 4 epochs × 5 repeats = 240 steps at 512 px, first step 52 s after the request,
  5.14 s a step, 21 min, final loss 0.312. During it a chat and a Generate got the plain 503 ("Busy: the Custom
  Subject training is using the whole GPU. …"); leaving the page kept the run going and the status re-attached. The
  epoch counter lagged (kohya's `epoch N/M` sat in the pipe's buffer: KI-167, medium, fixed with
  `PYTHONUNBUFFERED=1` and a line-buffered `train.log`; on the card, an 8-step, 2-epoch run showed epoch 2 from step
  4). With the LoRA (`grey-2dfd1a`, 159 MB) Generate draws the subject; the same seed without it draws a young
  dark-haired man.
- *Stopping it* (`dv297_trainer_stops`, 296 s, 13.94 GB): Cancel, Release VRAM and app stop each stopped
  `accelerate launch` and the trainer within 1.5 s; card at 146 MiB (2 MiB after the app stop); the run folder kept
  only its config, command, log and outputs. A LoRA dropped into the store by hand listed, downloaded and rendered
  pixel-identical.
- Rows: DV-104…DV-108, DV-110, DV-111 and DV-297 pass; DV-103 (installed with the network on, not from a
  wheelhouse) and DV-109 (a LoRA trained in FluxGym's own UI elsewhere not tried) partial.

**The leftover rows** (`dv_leftovers`, 807 s, peak 15.53 GB, 16.1 GB RAM; `dv_leftovers_recheck`, 80 s, 10.36 GB):

- DV-291 (Wedding Music) pass: "swapping engine -- unloading ['vlm'] before loading 'music'", llama-server stopped
  in the same second, the card at 0.42 GB when ACE-Step started; the 30 s song in 16.4 s, peak 8.35 GB.
- DV-294 case (3) and DV-295 cases (1) and (4) pass; both rows now pass on Linux. A Transcribe during a song: the plain
  503 at once, the song undisturbed, the Transcribe fine afterwards. Release VRAM during a song: the page asks "A job
  is running. Stop it and free the GPU?"; Cancel changes nothing; OK unloads in 0.6 s, and the song, whose render
  can't be stopped mid-call, finishes 22 s later.
- Two bugs found there, both fixed and checked on the card by running the cases again:
  **KI-168** (medium): an in-process engine unloaded under a running job kept its memory in torch's cache after the
  job ended, so the card stayed at 8.3 GB with nothing loaded; now the job's end clears it (130 MiB at once).
  **KI-169** (low): leaving Audio Studio mid-song logged the cancelled job as a failure with a traceback (the render
  wrote into the deleted session folder); now "cancelled" at INFO, as KI-156 did for Text Hub.
- DV-299 (G, KI-157) pass: Brand Designer's logos, switch to Wedding at step 3, a plan at once: "waited 5.7 s for
  ComfyUI to free the card before loading 'vlm'", then the plan answered and the VLM kept; no out-of-memory.

**KI-049, option (c): not installed; a question for the owner.** Reading `pzc163/Comfyui-CatVTON` at `6ffd4a4`
first showed it imports `accelerate` at module level, and detectron2 needs fvcore, iopath, pycocotools, termcolor,
tabulate, hydra-core, black and tensorboard, none of them in ComfyUI's venv. The approval said to stop and ask before
installing anything else, so nothing was cloned or built (`OWNER_DECISIONS.md` "KI-049: what option (c) needs",
which also covers Windows: detectron2 has no official Windows support, so that path needs trying there first).

Also fixed on the way, outside the repo: the bring-up page driver (`~/bringup_inputs/dv_checks/tools/cdp.py`) left
headless Chrome running after the first run (the `google-chrome` wrapper exits and leaves the browser); it now stops
the whole process group. Nothing of the app, ComfyUI, llama-server,
FluxGym or Chrome was left running; the card is at 2 MiB.

**Tests:** 1,941 passed, 0 failed (5 min 33 s, the app stopped, `CUDA_VISIBLE_DEVICES=""`). The new tests since
1,936: one each in `tests/test_download_all.py` (KI-166), `tests/test_subject_train.py` (KI-167) and
`tests/test_model_leases.py` (KI-168), and two in `tests/test_audio_studio.py` (KI-169); each fails on the old code.

## 2026-12-15 — Machine 3: the owner's answers J, K, L; KI-049 option (c) tried and closed; KI-160 fixed, KI-163 partly, KI-170 recorded

The owner's answers to J, K and L, and their OK for KI-049 option (c)'s extra packages (`OWNER_DECISIONS.md`
"The owner's answers"). Every card run started on an idle card (2 MiB) with ports 8000, 8188 and 8080 free, one at a
time, measured with `scripts/bringup/measure.sh`. Every frame sheet was looked at.

**KI-049 option (c): tried, closed as won't fix.** With the owner's OK, `accelerate` and detectron2's eight packages
(fvcore, iopath, pycocotools, termcolor, tabulate, hydra-core, black, tensorboard) went into ComfyUI's venv only,
pinned, with the venv's freeze as constraints: 19 packages with their own dependencies, no existing version moved
(`~/bringup_inputs/freeze/comfyui_venv_before_ki049_2026-12-15.txt`, `…_after_ki049_deps_…`). detectron2 (main at
`120de07`, from source, a CPU build) then failed in 8 s: torch 2.15 builds extensions with `-std=c++20`, which
Ubuntu 20.04's gcc 9.4 doesn't accept, and a `-std=c++2a` test failed on the missing `<compare>` header. A newer
compiler was outside the approval, so the owner's fallback applied: the Try-On page no longer offers the Automatic
mask or its preview (the painted mask as before), KI-049 closed as won't fix, DV-098 retired, DV-101 pass for
`tryon.json`. The 19 packages were removed; the venv's freeze is again identical to the one before. The DensePose and
SCHP files (`--group tryon`) are unused now; deleting them is the owner's call. Windows looks no better: detectron2
has no official Windows support. Commit `a093b9f`.

**L (KI-165): the audio estimates.** `music` 8.5 GB (CPU offload off) and `tts` 2.5 GB, from the measurements, with
the docstrings, DV-205's note and the tests that asserted the old numbers. `verify_phase5.py` checked the peaks
against the old 4 GB music budget, which the new estimate can't meet; its budget is now the 16 GB card (P5-13).
Commit `90a56de`.

**J (KI-160): a stuck ComfyUI.** `COMFY_STALL_S` = 120 s (`OFFLINE_AI_COMFY_STALL_S`, 0 = off): while the driver
waits on a prompt it reads `/queue` every 5 s; a prompt still waiting with nothing running and no progress for 120 s
fails its job with "The image engine stopped responding. It has been restarted; please try again.", the prompt is
taken off the queue, and the app restarts the ComfyUI it started (an outside one is left running and the message
says to restart it). A prompt behind a running one, or a running prompt with no events (a model loading), never
counts; there is no retry. Nine tests against the mock and a fake clock. On the card (`ki160_stall`, 281 s, peak
12.18 GB, 7.8 GB RAM): a throwaway node in `custom_nodes/` blocked ComfyUI's prompt worker; `/queue` showed the
prompt waiting with nothing running; at 120 s the log read "ComfyUI stalled: …", ComfyUI was restarted (ready in
8 s) and the job failed with the plain message 137 s after the request, with one `/prompt` only. The next Generate
ran on the fresh ComfyUI in 136 s with a correct picture. The throwaway node was deleted. DV-301 pass. Commit
`1e99dba`.

**K (KI-163): people in the empty room's sweep.** Six sweeps of `make_inputs.sh`'s `empty_room.png` through the
app's own `multiview.run_sweep` (`ki163_sweep_sheet`, 1,455 s, 236–266 s a sweep, peak 14.43 GB, 11.9 GB RAM), on
seeds 0, 20261210 and 4242, each without and with "people, person, human figure, walking" appended to
`IMAGE_STUDIO_SWEEP_NEGATIVE_PROMPT`. Seed 0 is the recipe's own, so P7-06's: its clip came out again frame for frame.
The contact sheet (six frames a clip, and the last second at 5-frame steps) is in `~/bringup_inputs/ki163/`.
- Without the words someone walked in on every seed: the red jacket again (seed 0), a man in a dark suit crossing
  (20261210), a figure on a stepladder trolley in mid-room (4242).
- With them, seeds 0 and 4242 stayed empty. On seed 20261210 a woman in a teal jacket stood at the left edge from
  0.75 s to the end.
- The room in the three "with" sweeps is unharmed: window, radiator, floor and sunlight as without.
- The camera moves no less. Tracking the room's corners frame to frame (RANSAC, so people count as outliers), the
  centre shifts 0.3–9.5 px and the zoom stays within 1 % on seeds 0 and 20261210, with or without the words. Seed
  4242 with them drifts 37 px; its last frames show the new floor coming in along the bottom edge. So the empty
  room's sweep is close to a still picture whatever the negative prompt. The furnished room's sweep (P3-11) is a
  clear push-in: its coffee table ends ~1.4× wider. Recorded as KI-170.

By the owner's rule (adopt unless it harms the room or the move) the words are now the default, with a regression
test (`test_the_sweep_negative_prompt_keeps_people_out`, which fails on the old default). KI-163 is partly fixed and
DV-302 partial: one sweep in three can still show a person. That remainder and KI-170 go to the owner as item M
(`OWNER_DECISIONS.md`), since each would be another change to the sweep's positive prompt.

Nothing of the app, ComfyUI, llama-server or FluxGym was left running; the card is at 2 MiB.

**Tests:** 1,952 passed, 0 failed (5 min 44 s, the app stopped, `CUDA_VISIBLE_DEVICES=""`). The new tests since 1,941: one in `tests/test_config.py` (KI-165), nine in `tests/test_comfy_driver.py` (KI-160) and one in `tests/test_virtual_staging.py` (KI-163); KI-049's two Try-On page tests in `tests/test_image_studio.py` were rewritten for the page without the Automatic mask. Each new or rewritten test fails on the old code.

## 2026-12-15 — Machine 3: Wan2.2 out of the app (the owner's answers M and N)

The owner's decisions M ("I don't want to use generative AI model for walk-through video") and N (Style: classic
filters, plus a time-boxed test of FLUX keyframes for the looks a filter can't make). Nothing was installed. Every card
run started on an idle card (2 MiB), one at a time. Every output was looked at through frames pulled from it.

**A (M): the staging camera sweep is a pan-and-zoom clip.** `virtual_staging/panzoom.py`, one renderer in mock and real
mode: every frame is a crop of the staged photo, moved and scaled with float affine warps, eased, never past the
photo's edge. "Push in" (1.00 → 1.12), "Pan left to right", "Pan right to left" (at 1.08); 5 s at 30 fps, long edge up
to 1920 px. Through the page on a staged room, an upscaled one, a furnished one and `empty_room.png`: 1.7–8.8 s a clip,
the card at 10,302 MiB throughout with FLUX still loaded. Clips in `~/bringup_inputs/panzoom/`. DV-303. Commit `6c50f0b`.

**B (N): Style is six filter looks.** `video_studio/filters.py`, numpy and OpenCV on the CPU: cinematic film-look,
watercolor, oil painting (a Kuwahara filter), ink comic, flat vector and cartoon. The palette comes from sample frames,
the paper, canvas and grain are the same on every frame, and still areas are averaged over time, so nothing shimmers.
Pixel art and film noir went with the old engine, as did its duration, resolution, seed and extra-prompt controls.

| Look | 2 s, 640×368 | 6 s, 1280×720 |
|---|--:|--:|
| Cinematic film-look | 2.3 s | 21 s |
| Watercolor | 4.4 s | not timed |
| Oil painting | 7.8 s | 117 s |
| Ink comic | 5.0 s | not timed |
| Flat vector | 7.9 s | 115 s |
| Cartoon | 6.4 s | 77 s |

The card didn't move (7,202 MiB, another model loaded); RAM peaked at 2.9–3.7 GB. Clips in
`~/bringup_inputs/style_filters/`. DV-304. Found on the way and fixed: KI-171 (an upright phone clip came out squashed
in Face Swap and Upscale) and KI-172 (unreadable look cards). Commit `4e388f1`.

**C (N): FLUX keyframes for Claymation, 3D animation and Anime.** A few frames redrawn by FLUX img2img with the
ControlNet, the frames between carried by DIS optical flow. Holding the look from keyframe to keyframe was the hard
part. On the 2 s interview clip, Anime ("flicker" = mean change per frame where the source holds still, in grey
levels; the source's own is 0.15):

| Way | Flicker | Time | What it looked like |
|---|--:|--:|---|
| One keyframe at a time, same seed | 1.71 | 361 s | a different person at each keyframe |
| … with the first keyframe as IP-Adapter reference | 1.71 | 307 s | the palette held, the person didn't |
| … each started from the one before, warped | 1.20 | 231 s | mostly one person, but a halo behind him and faults piling up |
| **Four keyframes in one picture** | **0.92** | **135 s** | one person |

The last one was built. Two more things it needed: the local vision model's description of each scene (without it 3D
turned the speaker, who has dark brown skin, into a pale bald man), and lining the two neighbouring keyframes up with
each other before blending (without it, double faces halfway between them). The final settings on the owner's three clips:

| Look | Interview 2 s | Interview 5.5 s | Clip with cuts, 5.5 s | Verdict |
|---|---|---|---|---|
| Anime | 258 s, 1.1 | 511 s, 1.0 | 519 s, 2.1 | kept |
| 3D animation | 259 s, 2.0 | 583 s, 2.4 | 473 s, 4.1 | dropped |
| Claymation | 221 s, 2.7 | 470 s, 3.3 | 576 s, 6.0 | dropped |

(Anime through the app, the other two through the test script; the clip with cuts' own flicker is 0.57.)
- *Anime* reads as anime on the interview, the room and the movement are kept, no ghosting. Small things change: the
  beard's shape, faint lettering on the plain wall. On the clip with cuts it doesn't read as anime: the close-up is a
  soft illustration and the embroidery looks like a photo. The stronger settings tried on the close-up (denoise 0.88
  and 0.94, before the KI-173 fix) drew it as anime but darkened the skin and broke up at the edges.
- *3D animation* looks like 3D, but the crowd changes partway through the 2 s clip, and in the 5.5 s one it invents
  cupboards whose edges bend and break as the man passes. On the clip with cuts the embroidery becomes a doll's face.
- *Claymation* never looks like clay: a photo of another man, his face doubling between keyframes.

Checking the slider's strong end through the page showed KI-173: FLUX gave the speaker light skin, whatever the prompt
said. Fixed before the look went in: each keyframe gets its own frame's broad colours back. At full strength both
people now keep their skin colour. Through the app the card peaked at 12.7–12.9 GB in most runs and for a moment at
14.4 and 15.4 GB in two; RAM at up to 18.8 GB. ComfyUI sometimes loads FLUX again between pictures (KI-116), which is why
times vary. The sheet, the nine clips and the full-strength ones are in
`~/bringup_inputs/style_flux_test/`. DV-305. Commit `578d91d`.

**D: Wan out of the code.** `sweep.json`, `wan_t2v.json`, `wan_i2v.json`, `wan_v2v.json`, `recipes.py`, `render.py`'s
Wan paths, `MODEL_TABLE["video"]`, the sweep and Wan settings, the Flux↔Wan swap, Wan's downloads and their tests. The
exclusive GPU lock stays for LoRA training. KI-124, KI-126, KI-127, KI-162, KI-163 and KI-170 retired, with twelve
ledger rows. Wan's three files are still on disk, 12.85 GB; deleting them is the owner's decision. Commit `cb0c76f`.

**The verify scripts, real mode** (`comfy=real,structure=real,vlm=real`):

| Script | Result | Time | Peak VRAM (card) | Peak RAM |
|---|---|--:|--:|--:|
| `verify_phase7.py`, first run | FAIL 8 of 10 (P7-07, P7-08: KI-174) | 700 s | 13.94 GB | — |
| `verify_phase7.py`, after the fix | **PASS 10 of 10** | 573 s | 12.99 GB | 17.0 GB |
| `verify_phase3.py` | **PASS 16, SKIP 2** (P3-08 mock lever, P3-15 out of scope) | 1,807 s | 14.50 GB | 20.4 GB |

Every picture and clip was looked at (`~/bringup_inputs/verify/phase7_no_wan/`, `…/phase3_no_wan/`). P3-11's three
pan-and-zoom clips left the card at 10.48 GB; P7-10's Anime clip took 258 s.

**Three bugs in how the card is freed**, found by the runs above and by stopping jobs midway:
- KI-174, from the first Phase 7 run: after a face swap ReActor kept 2 GB that ComfyUI's `/free` doesn't reach.
  2,374 MiB after Release VRAM before, 428 MiB after. Commit `2f164be`.
- KI-176, from stopping an Anime job mid-drawing: leaving the page left 10,268 MiB on the card for over two minutes, and
  the next job failed. ComfyUI's worker reads the `/free` flag, collects garbage, then sleeps; a flag set in between is
  missed. Sent right at the end of a prompt, a plain `/free` was lost 2 times in 16; through the driver, which now queues
  a tiny prompt after it, 0 in 16. Commit `5ee3a44`.
- KI-175, from the same test: after Release VRAM the job went on and loaded FLUX again. Now it stops. Commit `48a1223`.

With all three fixed, stopping at 11.2 GB: leaving the page 2.5 s to an idle card, Release VRAM 6.5 s; after a face swap
0.7 s. The two verify scripts ran before the KI-175 and KI-176 fixes. Whether Release VRAM should stop every job, not
only a training and Anime, is the owner's question O.

**Tests:** 2,035 passed, 0 failed (6 min 52 s, the app stopped, `CUDA_VISIBLE_DEVICES=""`). The new tests cover the pan-and-zoom clip, the
filter looks, the Anime path and KI-171…KI-176; Wan's tests went with it.

Nothing of the app, ComfyUI or llama-server was left running; the card is at 2 MiB.

## 2026-12-16 — Style's second round; Release VRAM stops every job

After seeing Style's clips the owner asked for one more round on Anime and on Flat vector, each to be dropped if it
didn't come right, and answered question O: Release VRAM stops every running job. Machine 3, through the night of
2026-12-15 to 16. Nothing installed.

**Anime (kept).** Two faults: lettering that faded in on the bare wall, and the speaker's skin getting lighter. FLUX
starts each picture from two tiles of the one before, so a faint mark grew from picture to picture. `keep_colours` now
allows no drawn line stronger than the detail the frame itself has there (KI-177), and gives back the footage's
lightness as well as its colour (KI-173).

| Clip | Time | Peak VRAM | Flicker (before → after; source) | Skin lightness, 0–100 (source) |
|---|--:|--:|---|---|
| Interview 5.5 s | 525 s | 14.40 GB | 0.96 → 0.75 | 43–44 (44–46) |
| Interview 2 s | 448 s | 12.67 GB | 1.09 → 0.90 | 44–44.8 (45.5) |
| With cuts 5.5 s | 593 s | — | 2.09 → 1.55 (0.56) | as in the footage |

No writing on the wall in any frame looked at. The last two times are too long: my tests and a disk copy ran beside
them (258 s and 519 s the day before). What stays: the shirt gains a collar, the beard and hairline drift, the close-up
is a soft illustration and not really anime, and some dark stitches get thin bright rims. Clips in
`~/bringup_inputs/style_flux_test_2/`.

**Flat vector (kept).** The first round gave each area one hue and drew eyes, brows and mouth on top, which brought the
face back but painted lit skin as dark as its shade (KI-179). The second splits a palette colour that stands for a wide
range of lightness into tones. Skin lightness, footage → drawn:

| Person | Forehead | Cheek | Other cheek | Jaw | Neck |
|---|---|---|---|---|---|
| Woman (clip with cuts) | 69 → 68 | 66 → 67 | 59 → 56 | 54 → 56 | 45 → 45 |
| Speaker (interview) | 50 → 46 | 55 → 55 | 54 → 51 | — | 44 → 37 |

Through the page: 13.5 s for 2 s, 56.9 s for 5.5 s with cuts, 136.8 s for 6 s at 1280×720; the VRAM stayed at 2 MiB, RAM
reached 4.4 GB. Flicker in still areas 0.112 (footage 0.072) and 0.398 (0.378). A softly lit wall still shows contour
lines and the white shirt pale patches, with every palette setting tried. Clips:
`~/bringup_inputs/style_filters/round2_*` and `round3_*`.

**KI-178, found on the way:** an Anime job started right after another failed with a 503, because ComfyUI still held
FLUX. With the fix the log shows "waited 7.5 s for ComfyUI to free the card before loading 'vlm' (its VRAM 8.32 -> 0.00
GB)" and the second clip ran.

**O: Release VRAM stops every running job.** The button cancels every open job (`job_context.cancel_all`), then frees
the card. Stopped for real, with `comfy`, `structure`, `vlm` and `fluxgym` real; the first two with the real button:

| Job | When | Card before | Card after | Next job |
|---|---|--:|---|---|
| Style, Anime | keyframes 6 of 7 | 11,198 MiB | 668 MiB in 5.7 s | a staging furnish, 193 s |
| Multi-view | second angle | 11,136 MiB | 444 MiB in 5.8 s | Multi-view again, 3 angles, 341 s |
| Text Hub novel | chapter 1 of 3 | 7,210 MiB | 4 MiB in 2.1 s | an essay, 15 s |
| Knowledge Base, five pictures | two in work, three queued | 7,252 MiB | 4 MiB in 1.0 s | one picture, 7 s |
| LoRA training | just before its first step | 1,168 MiB | 4 MiB in 1.1 s; trainer gone, its photos deleted | — |
| Song, 60 s (`music` real) | 4 s in | 6,934 MiB | 130 MiB, but only after 25 s | a song, 26 s |

Every job says "Stopped: Release VRAM freed the GPU.", and nothing loaded a model again in the 25–60 s watched. The song
is the one that keeps the card for a while: its job stops at once, but ACE-Step renders in one call that can't be broken
off, so up to 10.4 GB stay until that call ends.

The server log showed one gap, closed before the push: a request loads its model before its job exists, so a press in
between would have let the job start. It is refused now.

**The verify scripts again, real mode** (`comfy=real,structure=real,vlm=real`), with all of the above in:

| Script | Result | Time | Peak VRAM (card) | Peak RAM |
|---|---|--:|--:|--:|
| `verify_phase7.py` | **PASS 10 of 10** | 558 s | 11.51 GB | 15.3 GB |
| `verify_phase3.py` | **PASS 16, SKIP 2** (P3-08 mock lever, P3-15 out of scope) | 1,687 s | 14.52 GB | 16.9 GB |

Every picture and clip was looked at (`~/bringup_inputs/verify/phase7_o/`, `…/phase3_o/`).

**My own slips:** a batch of tests run in this folder emptied `session_tmp/` under a running Anime job, which failed and
was run again; tests now run in a copy while the app is up. The first copy took the models along (31 GB) and was deleted
at once; nothing else was touched.

**Wan's three model files** (12.85 GB): nothing in the app, its scripts, its recipes or ComfyUI's node packs names them,
so they were deleted with the owner's OK after the runs above (`OWNER_DECISIONS.md` N). 48 GB of the disk are free now,
36 GB before.

**Tests:** 2,052 passed, 0 skipped, 0 failed (6 min 35 s, the app stopped, `CUDA_VISIBLE_DEVICES=""`).

Nothing of the app, ComfyUI or llama-server was left running; the card is at 2 MiB.

## 2026-12-16 — Machine 3: the pending hardware checks, group 1 (basics, Phase 0)

The owner asked for every pending row that this machine can run, in seven groups. Group 1 ran on commit `e8b83d6`. A
bug-fix session works in its own worktree meanwhile, so this run records bugs and leaves the app's code alone.

**Result: 19 rows: 14 pass, 4 partial, 1 failed.**

| Job | Time | Peak VRAM (card) | Peak RAM |
|---|--:|--:|--:|
| `verify_phase0.py`, real mode, **PASS 14/14** | 105 s | 12.05 GB | 9.6 GB |
| The page checks in headless Chrome (`g1_browser.py`) | 295 s | 12.02 GB | 6.1 GB |
| Switch, idle window and leaving, with two real pictures (`g1_products.py`) | 440 s | 13.26 GB | 16.5 GB |
| `test_vlm.py` | 6 s | 7.25 GB | 2.9 GB |
| Four pictures in one prompt | 37 s | 7.29 GB | 4.2 GB |
| `test_kb_ingest.py` | 28 s | 10.74 GB | 7.0 GB |

- **`verify_phase0.py` now takes `--video` and `--audio`.** Its stand-ins (an mp4 header with no frames, a tone) can't
  pass a real decoder. In real mode it also waits longer, wants "Paris" in the answer, and gives its server the CUDA
  libraries that `start_offline_ai.sh` adds. Mock mode is unchanged (14/14).
- **DV-016 failed, KI-182 (high).** When a chat gets long, its summary keeps the assistant's advice and drops what the
  user said; the next answer is then wrong with no doubt shown. It happens with the default settings.
- **KI-183 (medium):** faster-whisper puts invented sentences into transcripts, also from silence. Two of its options
  stop what was seen here.
- **KI-181 (low):** the dashboard's tile names are black on dark. **KI-184 (low):** the VRAM meter reads 0.42 GB high.
- **Network:** connected, as this container can't cut its own. `netwatch.py` listed sockets about 7 times a second. In
  `verify_phase0.py` (105 s) it covered the app and its engines: no connection outside 127.0.0.1. A connection shorter
  than that could be missed, so the cable-out half of DV-036 stays open.
  *Corrected the same day:* in the page runs it followed the app and Chrome but **not** ComfyUI and llama-server, which
  the app starts later. Those runs say nothing about the engines, and ComfyUI very likely did connect out (KI-191).

**Inputs** (outside the repo, `~/bringup_inputs/audio/`, with `CREDITS.txt`): seven LibriVox recordings, one per
language, all public domain, 12 MB; a 60 s clip made from the staging photos and the English reading. The new tools are in
`~/bringup_inputs/dv_checks/tools/`: `cdp2.py` (typing, clicks, file pickers and screenshots in headless Chrome),
`netwatch.py`, `dvset.py` (sets ledger rows and prints the tally).

## 2026-12-16 — Machine 3: 30 open issues fixed beside the hardware checks (mock mode, branch `bug-fixes-2026-12-16`)

The owner's list: two test issues, nine medium ones, eighteen low ones and the exported tour's notice. The work ran in its
own git worktree, in mock mode and without the card, while the card-check session used this folder. Every row was checked
against the current code first. Every fix has tests that fail on the old code. The details are in each row of
`KNOWN_ISSUES.md`.

**Result: 29 of the 30 rows are done, KI-067 partly.** Nine of them also need a look on the card: DV-306 to DV-313.

| Group | Issues | What changed |
|---|---|---|
| Tests | KI-151, KI-158 | the suite works in its own temporary folders; the two racing tests run in both orders |
| Stopping the app | KI-034, KI-145, KI-101, KI-007, KI-035, KI-036 | the stop cancels and waits for running documents, then wipes, then stops llama-server; the next start stops a llama-server this app left behind after a crash, never another program's |
| Uploads | KI-033, KI-048 | a limit of 4 GB a file in the Knowledge Base; files go to disk in pieces |
| Other web pages | KI-004 | their requests are refused (`backend/origin_guard.py`) |
| Long texts | KI-012, KI-013, KI-017 | a long novel keeps every chapter, the synopsis and the open threads in its prompts; translation keeps numbers and line breaks whole |
| Essays and chat | KI-014, KI-015, KI-016 | one essay or novel at a time; a reply stays in its own chat; a failed revision leaves the essay as it was |
| Video and ComfyUI | KI-043, KI-093, KI-021, KI-022, KI-006 | a timeout stops its prompt; animated WebP and APNG can be face-swapped; exact frame rates, even sizes, time limits for ffmpeg |
| Pictures | KI-097, KI-005, KI-046, KI-047 | the logo cut-out removes only background that reaches the border; WebP and sideways photos are converted for the vision model; any trigger word can be trained |
| Audio, Wedding, Language Teacher | KI-054, KI-055, KI-064, KI-067 | a recording thrown away stays away; two voices cloned at once are both kept; long invitation wording fits the card; Chinese is compared by sound |
| The look-around tour | `OWNER_DECISIONS.md` | an exported tour says that AI invented what the photos didn't show |

**New limits:** 4 GB for a Knowledge Base upload (`OFFLINE_AI_KB_MAX_UPLOAD_MB`); 15 minutes for one ffmpeg step over a clip
and 60 s for one frame (`OFFLINE_AI_FFMPEG_TIMEOUT_S`, `OFFLINE_AI_FFMPEG_FRAME_TIMEOUT_S`); when the app stops, 10 s for
running jobs and 10 s for llama-server (fixed in the code).
The app answers only to localhost, to plain IP addresses and to names listed in `OFFLINE_AI_ALLOWED_HOSTS`.

**Found on the way, recorded and not fixed:** KI-200 (a long novel's chapter plan probably never fits its reply), KI-201
(Style's ffmpeg has no time limit), KI-202 (an unused setting), KI-203 (accented letters and
other scripts print as boxes on an invitation).

**For the owner** (`OWNER_DECISIONS.md`): P (Cancel buttons), Q (a Japanese reading dictionary), R (fonts for invitations).

**Browser tests:** `tests/conftest.py` has a fixture, `in_browser`, that runs a page's JavaScript in headless Chrome, with no
window, no card and no network. It is skipped where Chrome isn't installed. It starts Chrome itself, not this desktop's
`google-chrome` script, which edits the user's own Chrome profile at each start (the first runs here still used that script).

**Not covered:** `scripts/verify_phase*.py` and the demo scripts still use the folders of the checkout they run in, so don't
run them beside a running app.

**Tests:** 2,244 passed, 4 skipped (the worktree has no `engines/`), 0 failed, in 7 min 20 s with `CUDA_VISIBLE_DEVICES=""`.

## 2026-12-16 — Machine 3: the pending hardware checks, group 2 (Text Hub)

Group 2 ran on commit `d4bf2d0`, on the real page in headless Chrome, except `verify_phase1.py`, which runs in-process.

**Result: 30 rows: 16 pass, 11 partial, 3 failed.**

| Job | Time | Peak VRAM (card) | Peak RAM |
|---|--:|--:|--:|
| `verify_phase1.py`, real mode, **PASS 13/13** (see below) | 405 s | 7.22 GB | 5.4 GB |
| Personas, chat memory, pictures, Knowledge Base, attachments (`g2_chat.py`) | 745 s | 7.4 GB; 13.70 GB while FLUX made one test picture | 12.7 GB |
| Translations, essays (`g2_long.py`) | 1,508 s | 7.31 GB | 7.0 GB |
| Follow-ups and two five-chapter novellas (`g2_last.py`) | 903 s | 7.31 GB | 11.4 GB |

- **What works:** all sixteen personas, pictures in the chat, answers from attached files (also long ones, in English and
  Chinese), answers from the Knowledge Base, essays, the idle unload, Release VRAM, downloads and progress bars.
- **Translation, KI-185 (high).** Spanish, French and Chinese read well; German and Russian are understandable with
  mistakes. Japanese can come back in Chinese, in English, or stuck in a loop, and nothing notices.
- **Novels, KI-187 (high) and KI-186 (medium).** Names hold over five chapters. The story doesn't: paragraphs return word
  for word, facts are forgotten, neither mystery is solved, and one book ends in mid-sentence. **DV-064 is a no-go for
  200 to 300 page books as it is.** The app's own consistency check says "ok" because it checks the plan, not the text.
- **Speed (DV-066):** 20.8 and 20.9 s per call, so the 20 s guess was right: about 39 minutes for 200 pages and 58 for 300.
  The table in the Text Hub README and the default in `longform.py` wait until the bug-fix session is done.
- **The Knowledge Base floor, KI-188 (medium), owner question S.** At 0.30 unrelated documents are attached and shown as
  sources; 0.45 was right ten times out of ten in one test run. The default is unchanged.
- **Chat memory:** KI-182 again in the page's own chat (DV-041).
- **Low:** KI-189 (chapter titles missing from the file), KI-190 (no progress bar for a long translation).
- **`verify_phase1.py`:** reading its output showed half of two translations still in English, which P1-05 had passed. In
  real mode it now fails on that, so a new run should give 12/13 until KI-185 is fixed. It also frees the card at the end,
  because the app's shutdown left llama-server running (KI-101, fixed by the bug-fix session since).
- **Network:** connected. `verify_phase1.py`, which the watcher covered in full: no connection outside 127.0.0.1.
  *Corrected the same day:* in the three page runs it missed ComfyUI and llama-server (see group 1's note and KI-191).

**Inputs** (outside the repo, `~/bringup_inputs/dv_checks/text_inputs/`): made-up documents, and chapters of Alice's
Adventures in Wonderland (public domain). The texts to read are in `run_g2_long/texts/` and `run_g2_last/texts/`. New tools:
`loops.py` and `repeats.py` (repetition in a text), `novel_retrieval.py` (which earlier passages a novel's scenes find).

Nothing of the app, ComfyUI or llama-server was left running; the card is at 2 MiB.

## 2026-12-16 — Machine 3: the pending hardware checks, group 3 (Video Studio)

Group 3 ran on commit `42f13a7`, on the real page in headless Chrome; the last Enhance comparison went through the HTTP API.

**Result: 12 rows: 11 pass, 1 partial, 0 failed.** New issues: KI-191 and KI-192 (high), KI-193 (medium), KI-194 (low).

| Job | Time | Peak VRAM (card) | Peak RAM |
|---|--:|--:|--:|
| Four test people with FLUX, the first face swap (`g3_video.py`) | 1,231 s | 14.37 GB (FLUX) | 13.8 GB |
| The other swap, four upscales and Enhance runs (`g3_video.py`, second part) | 1,729 s | 7.62 GB (the chat model at the start) | 10.6 GB |
| Enhance on a clip with realistic grain, four ways (`g3_enh.py`) | 441 s | 1.00 GB | 6.7 GB |

| One job | Frames | Time | Its own peak |
|---|--:|--:|--:|
| Face swap, 960×544 | 96 | 72 s | 4.07 GB |
| Face swap, 640×640 | 36 | 39 s | 3.56 GB |
| Upscale 2x, 540×960 | 90 | 136 s (1.5 s a frame) | 1.26 GB |
| Upscale 4x, 540×960 | 90 | 538 s (6.0 s a frame) | 4.88 GB |
| Enhance Light or Strong, then 2x | 90 | 227 s, 234 s | 1.26 GB |
| Enhance with Restore faces, then 2x | 96 | 367 s | 1.45 GB |

- **The app contacts Microsoft, KI-191 (high, privacy).** onnxruntime, which ComfyUI loads at every start, sends usage
  reports. Found because the network watcher was extended to follow ComfyUI. No picture or text was seen in the one report
  that could be read. One environment variable stops it: with `ORT_DISABLE_TELEMETRY=1` set from outside, the two later runs
  had no connection outside 127.0.0.1, ComfyUI and llama-server included. The app itself doesn't set it yet.
- **Face swap works well:** the face holds on every frame, follows her across the picture and through four poses, and the
  sound stays. **A clip without a sound track fails, KI-192 (high).**
- **Upscale works well:** every frame in its place, sound in sync, the model loaded once per clip. At 4x the result stops at
  2560 px and the page doesn't say so (KI-194). Both tools use more memory than the 2 GB and 0.5 GB expected, which is harmless.
- **Enhance:** the noise steps work at a phone's grain. **The colour step changes colours that were right, KI-193 (medium):**
  white walls turn blue, skin dark red. It is on by default, also for photos.
- **Groups 1 and 2 corrected:** their network notes said too much (see the corrections there).

**Inputs** (outside the repo, `~/bringup_inputs/dv_checks/video_inputs/`): clips of a woman made with the app's own FLUX; a
Commons recording of hands embroidering, shrunk, and two dim, noisy versions of it. No real person's face was swapped. To watch:
`run_g3_video/results/swap_walk_clip0.mp4`, and in `run_g3_video2/results/` `swap_poses_clip0.mp4`, `up2x_clip1.mp4` and
`enh_face_clip1.mp4` (beside `enh_face_clip0.mp4`, the original). New tools: `g3_measure.py` (frame order, flicker, sound sync),
`enh_probe.py` (the noise step alone), `netfast.py` (a faster network watcher).

Nothing of the app, ComfyUI or llama-server was left running; the card is at 2 MiB.

## 2026-12-16 — Machine 3: the pending hardware checks, group 4 (Audio Studio)

Group 4 ran on commit `8965374`, partly on the real page in headless Chrome, partly through the HTTP API.

**Result: 17 rows: 12 pass, 5 partial, 0 failed.** New issues: KI-195, KI-196 and KI-197 (high), KI-198 (medium). KI-183's fix
was measured too (DV-315, partial): it works, with a side effect.

| Job | Time | Peak VRAM (card) | Peak RAM |
|---|--:|--:|--:|
| Seven languages, a clone, a long narration | 177 s | 3.79 GB | 23.2 GB |
| Recording, uploads and 10 minutes of transcription on the page | 218 s | 3.79 GB | **30.3 GB, the app was killed** |
| The rest of the page: recorder, engine chain, mix | 119 s | 9.28 GB | 18.9 GB |
| Songs, repaint, extend, a reference | 92 s | 10.39 GB | 10.5 GB |
| A chain: song, extend, repaint, extend | 50 s | 9.60 GB | 7.7 GB |
| 75 short sentences, read back | 151 s | 3.74 GB | 10.5 GB |
| Transcription settings compared, 8 clips, 6 ways | 513 s | 5.07 GB | 5.3 GB |
| `verify_phase5.py`, real mode | 143 s | 8.36 GB | 14.1 GB |

- **The app runs out of RAM, KI-195 (high).** Each change between speech and transcription leaves 2 to 3.5 GB behind; after
  about nine the system killed the app. One call after each unload stops it (measured).
- **Retake always fails, KI-196 (high).** Repaint and Extend work, also on each other's results.
- **Chinese and Japanese can't be spoken, KI-197 (high).** Chinese needs one line, Japanese a package (question T). The
  other five languages, cloning and a 4-minute narration work.
- **Speech sometimes ends in invented words, KI-198 (medium),** mostly German and Russian, worst in very short sentences.
- **Transcription is accurate** (3 % word errors over 10 minutes, all 7 languages recognised) and no longer invents text. But
  since KI-183's fix longer recordings come without punctuation and capitals, in subtitles of up to 20 s.
- **One engine at a time works,** and Release VRAM, leaving and five idle minutes all empty the card.
- **`verify_phase5.py`** passes 12 of 13 (Chinese and Japanese). Three of its checks only worked in mock mode and are fixed.
- **Network:** no outbound connection in any run, with `ORT_DISABLE_TELEMETRY=1` set from outside (KI-191 was not fixed yet).

**Inputs** (outside the repo, `~/bringup_inputs/audio/`, sources in its `CREDITS`): LibriVox readings (public domain) in seven
languages. Only a synthetic voice was cloned. Sound was judged by Whisper, levels, pitch and comparison, not by ear. To listen
to, in `~/bringup_inputs/dv_checks/run_g4_audio/`: `results/{long_narration,clone_es,tts_de,song,repaint,extend,ch_extend2,ref_song,mix_webm}.wav`,
`tail/{fr_0_0,de_0_2}.wav` (invented words) and `results/rt_retake_var05.wav` (Retake as it would sound once fixed). New tools: `g4_audio.py`,
`g4_tail.py`, `g4_retake.py`, `g4_last.py`, `ram_swaps.py`, `whisper_style.py`, `music_compare.py`.

Nothing of the app, ComfyUI or llama-server was left running; the card is at 2 MiB.

## 2026-12-16 — Machine 3: what the hardware checks found, fixed in mock mode (branch `bug-fixes-2026-12-16`, part 2)

The second half of the bug-fix work above: the issues that groups 1 to 3 of the hardware checks found, and the owner's
answers P, R, S and Z1. Same worktree, same rules: mock mode, no card, and tests that fail on the old code. The details are
in each row of `KNOWN_ISSUES.md`.

**Result: KI-181 to KI-194 fixed (KI-183 partly, see below), and KI-200, KI-203 and KI-204.** What needs a look on the card: DV-314 to DV-328.

| Where | Issues | What changed |
|---|---|---|
| Chat | KI-182 | the summary of a long chat keeps the user's own words, up to 600 tokens |
| Novels | KI-200, KI-186, KI-187, KI-189 | the plan is asked for in parts of 12 chapters; after each chapter the model notes what was written, and the next chapters, the end and the final check go by those notes; text that repeats itself is written again; a text that ran out of room gets its ending; no chapter title with the number twice |
| Essays | KI-186, KI-187 | the same checks; only the last section sums up |
| Translation | KI-185, KI-190 | each part is checked for its language, gaps and loops; names stay the same; long texts show their progress |
| Knowledge Base | KI-183, KI-204, KI-188 | no invented sentences over music or silence; a video without sound can be added; a document is used from a score of 0.45, in chat, essays and the wedding planner |
| Privacy | KI-191 | the reports of onnxruntime, ultralytics and albumentations are switched off at every start and in both installs |
| Video | KI-192, KI-194 | a clip without sound can be face-swapped; an upscale shows its real size, and its sound is as long as the picture |
| Photos and clips | KI-193 | "Fix exposure and colour" leaves right colours and bright rooms alone |
| Invitations | KI-203 | Great Vibes and EB Garamond are in the repo (1.1 MB); Noto Serif CJK (26 MB) comes with `scripts/download_all.py --phase 6 --only invitation_fonts` |
| Every page | KI-181, KI-184, answer P | tiles readable in the dark theme; the meter agrees with `nvidia-smi`; every job has a Cancel button that stops that job alone |

**Costs more time:** a novel now takes four calls to the model per chapter instead of three, so 200 pages are estimated at
about 51 minutes instead of 39, plus whatever is written again (DV-321 measures it).

**onnxruntime on Windows:** its Windows builds don't know the switch. They hand their events to Windows, whose own setting
for diagnostic data decides what is sent (`INSTALL_OFFLINE.md` §3.6; read from the files of 1.32.0, DV-324).

**Still open:** the rest of KI-067 (answer Q: no Japanese reading dictionary for now); the rest of KI-183 (group 4 measured its
fix: nothing is invented any more, but longer recordings lose their punctuation and capitals); KI-201 (Style's ffmpeg has no
time limit) and KI-202 (an unused setting). KI-195 to KI-198 came after this work and aren't in it.

**Tests:** 2,485 passed, 4 skipped (the worktree has no `engines/`), 0 failed, in 9 min 1 s with `CUDA_VISIBLE_DEVICES=""`.

## 2026-12-16 — Machine 3: what group 4 found, fixed in mock mode (branch `bug-fixes-2026-12-16`, part 3)

Speech, transcription and music, the same way as part 2: no card, and tests that fail on the old code.

**Result: KI-195, KI-196, KI-197 and KI-201 fixed, KI-183 built to the end, KI-198 partly.** What needs a look on the card:
DV-329 and DV-360 to DV-363.

| Where | Issue | What changed |
|---|---|---|
| RAM | KI-195 | after each unload the app hands the freed memory back to the system (Linux with glibc only) |
| Make Music | KI-196 | Retake works, also after Repaint and Extend; a reference clip is cut or repeated to the length asked for |
| Speech | KI-197 | Chinese and Japanese; where the packages for Japanese are missing, the page says so |
| Speech | KI-198 | a sentence that comes out far too long is spoken again, up to twice |
| Transcription | KI-183 | an example of good punctuation before every 30 seconds; no subtitle over 7 seconds |
| Style, pan-and-zoom | KI-201 | an ffmpeg that hangs is stopped after 60 seconds on one frame, or at once by Cancel |

**Installed, with the owner's yes (question T):** cutlet 0.5.2, fugashi 1.5.2, jaconv 0.5.0, mojimoji 0.0.13 and unidic-lite
1.0.8 in `env/`, 252 MB. Nothing else changed there. On Windows unidic-lite needs its wheel built first (`INSTALL_OFFLINE.md` §1.2).

**Checked against group 4's recordings, without the card:** the length limit of KI-198 catches 6 of the 11 clips with invented
words and none of the 64 good ones. The other 5 are Russian, with one word too many: still open. KI-183's two new settings
haven't met the real model yet; each can be switched off (DV-363 compares them).

**New and open:** KI-205 (Repaint and Extend differ each time, even with the same seed; low).

**Tests:** 2,554 passed, 4 skipped (the worktree has no `engines/`), 0 failed, in 15 min 0 s with `CUDA_VISIBLE_DEVICES=""`.

## 2026-12-16 — Machine 3: the pending hardware checks, group 5 (Atelier)

Group 5 ran on commit `492091d`, mostly through the HTTP API; the photo analysis's "Apply" and speaking practice ran on the
real page in headless Chrome.

**Result: 16 rows: 8 pass, 6 partial, 2 failed.** New issues: KI-199 and KI-220 (high), KI-221, KI-222, KI-223 and KI-225
(medium), KI-224 (low); question U. KI-200 to KI-219 belong to the bug-fix session.

| Job | Time | Peak VRAM (card) | Peak RAM |
|---|--:|--:|--:|
| Five test people with FLUX, one cut to a half-body photo | 824 s | 13.74 GB | 17.9 GB |
| Language Teacher: nine courses, seven lessons, speaking | 2,650 s | 13.68 GB | **28.9 GB** |
| Wedding: four invitations, five photo tools, four plans | 852 s | 14.91 GB | 16.9 GB |
| Brand Designer: six concepts, 16 marks, four kits | 1,243 s | **15.94 GB** | 16.0 GB |
| Clothes Designer: six analyses, five pieces, four try-ons | 1,937 s | 15.88 GB | 15.4 GB |
| Speaking practice on the page | 47 s | 3.47 GB | 5.1 GB |
| Brand concepts, 18 more | 256 s | 7.21 GB | 3.4 GB |
| `verify_phase6.py`, real mode, twice | 1,208 and 1,155 s | 15.94 GB | 20.3 GB |

- **Half of the flashcards show the wrong thing, KI-199 (high).** The picture descriptions are written in the language being
  taught, and FLUX only understands English well.
- **Courses have language faults, KI-220 (high).** The English course assumes a Russian reader, the others explain themselves
  in the language being learned, and some exercises have two right answers.
- **The photo analysis comments on people's bodies, KI-222,** in four of six answers. It must not; the row fails for it.
- **Nearly one brand concept in four fails, KI-221:** 6 of 26. The concepts that arrive are usable.
- **Many pictures drawn on white are soft, KI-223,** flashcards and garments alike. Light grey fixed it for the logo marks;
  question U asks whether to use it here too.
- **Speaking practice has no Record button until "Check pronunciation" is clicked, KI-225.** The scoring itself is right.
- **What works:** invitations, all five photo tools, plans with a vendor's real prices, logo marks without lettering, brand
  kits, and the try-on in layers: the face and the background stay and the clothes follow the body. Smaller flaws there:
  shoes and a watch change, long hair is cut at the collar, and a small face gets uneven eyes from the upscale.
- **One engine at a time works** in all four modules, and every module stays under 16 GB; Brand Designer comes
  within 0.06 GB of it.
- **`verify_phase6.py`** passes 8 of 9 in each of two runs, each check at least once. P6-10 first failed because the script tried
  clothes on a blank picture; it now takes `--person-photo`. In the second run P6-09 failed on KI-221, which is a fault of
  the app, so a green run depends on luck until that is fixed.
- **Network:** no outbound connection in any run, ComfyUI and llama-server included. The runs set
  `ORT_DISABLE_TELEMETRY=1` from outside as well as in the app (KI-191), so DV-323 still has to check the app's own switch.

**Inputs** (outside the repo): five people made with the app's own FLUX; a made-up vendor quote; clips spoken by the app.
Sound was judged by Whisper, not by ear. To look at, in `~/bringup_inputs/dv_checks/run_g5_atelier/`: `cards_1.png`,
`cards_2.png`, `invitations.png`, `photos.png`, `marks.png`, `kits.png`, `garments.png`, `tryon_0.png`, `tryon_1.png`,
`tryon_2.png`. New tools: `g5_atelier.py`, `g5_speak.py`, `g5_concepts.py`, `edge_width.py`, `tryon_measure.py`.

Nothing of the app, ComfyUI or llama-server was left running; the card is at 2 MiB.

## 2026-12-16 — Machine 3: what group 5 found, fixed in mock mode (branch `atelier-fixes-2026-12-16`)

The seven issues of group 5 (Atelier), beside the hardware checks, in a worktree without the card and without real engines.
Each fault was first reproduced from the saved results of `run_g5_atelier/`; shortened copies of the real answers are now test
data (`tests/data/atelier_real_answers.json`). Owner's answers: U = light grey, and V = every course explains itself in English
(the English course in simple English).

| Issue | What changed |
|---|---|
| KI-199, flashcards | the picture descriptions are asked for in English and checked; a wrong one is replaced by a description made from the English translation, greetings by a scene with people; imported courses too |
| KI-220, courses | a prompt for each language; the app checks which language each field is in and asks again for what is wrong; the model solves its own exercises, and those without one clear answer are dropped or replaced; at least two units |
| KI-221, brand ideas | a concept without a logo prompt gets one from its description instead of failing; a second attempt sees its own reply |
| KI-222, photo analysis | remarks about the body are taken out; three plain questions, asked on their own, decide whether the photo shows the whole person |
| KI-223, soft pictures | flashcards and garments on light grey, "the unworn garment alone" |
| KI-225, Record button | there when a lesson opens; the microphone opens only on Record and closes on every way out |
| KI-224, voice fails | the lesson and its cards stay, the page says that the sound is missing, and only the sound is tried again |

**Found on the way and fixed:** KI-206 (cards of one lesson appeared in another that was opened meanwhile).

**What remains:** wrong facts in a course aren't noticed (KI-220). Courses made before this keep their old texts; only their
picture descriptions are put right. Whether questions can tell a half-body photo is open until DV-367.

**Time, estimated from 44 tokens a second, not measured:** solving the exercises adds 3 to 5 s to a course, a missing unit 11
to 20 s, each correction 35 to 55 s (two at most). A course took 13 to 29 s before. The photo analysis takes about 2 s more.

**Waiting for the card:** DV-364 to DV-370.

**Tests:** 2,696 passed, 4 skipped (the worktree has no `engines/`), 0 failed, in 13 min 4 s with `CUDA_VISIBLE_DEVICES=""`. Every fix
has a test that fails on the old code. The lesson page was also worked through in a real browser against the app in mock mode,
with the browser's own test microphone: a lesson opened, recorded, prepared, left in three ways.

## 2026-12-16 — Machine 3: the pending hardware checks, group 6 (Image Studio leftovers)

Group 6 ran on commit `6621435`: the modes one by one through the HTTP API, each from an empty card; the hand checklist, the
tour viewer and the painted masks on the real page in headless Chrome, with real mouse strokes.

**Result: 7 rows: 2 pass, 5 partial.** New issues: KI-226, KI-227, KI-229, KI-230 and KI-232 (medium), KI-228 and KI-231 (low).

| Job | Time | Peak VRAM (card) | Peak RAM |
|---|--:|--:|--:|
| All fourteen modes, each from an empty card, and five Enhance runs | 2,879 s | **15.81 GB** | 22.8 GB |
| The hand checklist on the page, in three runs | 385, 1,543 and 282 s | 14.65 GB | 20.4 GB |
| Look-around tours: two rooms, four panoramas, the viewer, the export | 2,072 s | 14.83 GB | **23.0 GB** |
| The trained subject at strength 0, 0.4 and 1 | 283 s | 13.77 GB | 17.5 GB |
| ComfyUI with `--highvram`, to force the smaller FLUX | 202 s | 14.42 GB | 4.6 GB |

- **What works well:** text to image, reference with and without depth, inpaint (only the painted part changes), outpaint,
  background removal, upscale, face restore, face swap, style, and the try-on with a painted mask: the sweater sits right, and
  the face, hands and jeans stay. Opening the page loads nothing.
- **One set of models at a time:** a small tool right after FLUX drops the card from 11.9 GB to 0.4 GB before it loads its own,
  for all four tools. Going to Text Hub does the same before the chat model starts; its answer is there after 8 s.
- **Image to image stretches the photo, KI-226.** The size in the form is a square, and the photo is squeezed into it.
- **Enhance smooths good photos too much, KI-227.** It suits dim, noisy and old pictures. AI detail changes an old face from
  about 0.45 on; 0.25 keeps the person.
- **The look-around tour is good where the photo is, weak where it isn't, KI-229:** a doorway or stripe behind the viewer,
  twisted or black parts straight up and down. The viewer itself is fine: 60 frames a second without a graphics card, and an
  export of 6 MB that opens without a network.
- **"Stage it: Furnish" on a 360 can't be used, KI-230.** Staging a photo first and making the tour from it works (218 s).
- **A replaced background is dull and smeared, KI-232,** with fuzzy edges around the person, although the cut-out alone is clean.
- **A second photo is ignored without a message, KI-231,** in every field that holds one photo.
- **The forced switch to the smaller FLUX** didn't happen at 1024²: the normal one still fits with `--highvram`. The switch
  itself was seen on the card on 2026-12-08, with a reference and depth at 1536².
- **KI-045:** reference with depth at 1024² runs at 2.7 s a step against 2.3 s for plain text to image, with no switch to the
  smaller FLUX. Nothing slow was seen; group 7 looks at it once more.
- **Network:** no outbound connection in any run. The runs set `ORT_DISABLE_TELEMETRY=1` from outside (KI-191; DV-323 still
  has to check the app's own switch).

**Inputs** (outside the repo): the staging photos, people and garments made with the app's own FLUX, drawn panoramas of 180°
and 360°, and an old-looking portrait made from a FLUX picture. To look at, in `~/bringup_inputs/dv_checks/`:
`run_g6_modes/{sheet_1,sheet_2,sheet_3,sheet_4,sheet_enh1,sheet_enh2,crop_good}.png`, `run_g6_tour/sheet_*.png`,
`run_g6_page/sheet_c.png`, `run_g6_page3/sheet.png`. New tools: `g6_modes.py`, `g6_page.py`, `g6_page2.py`, `g6_page3.py`,
`g6_tour.py`, `tour_sheet.py`, `g6_fallback.py`.

Nothing of the app, ComfyUI or llama-server was left running; the card is at 2 MiB.

## 2026-12-16 — Machine 3: what group 6 found, fixed in mock mode (branch `image-fixes-2026-12-16`)

The seven issues of group 6 (Image Studio), beside the hardware checks, in a worktree without the card and without real engines.
What runs on the CPU was tried on group 6's saved pictures. The owner's go-ahead for all seven, with the
recommendations, came through the project-status session.

| Issue | What changed |
|---|---|
| KI-226, image to image | starts with "Same as your photo"; another size crops the photo, nothing is squeezed, in both recipes |
| KI-227, Enhance | measures the noise first: without noise the noise step is left out, and a sharp picture is sharpened less; dim, noisy and old pictures come out bit for bit as before; Video Studio's Enhance had the same fault and follows the same rule |
| KI-229, look-around tour | a panorama that goes all the way round is recognised and gets no seam pass; otherwise a wider band that fades out, at strength 0.7; the view stops at 60° up and down, also in an exported tour |
| KI-230, staging a panorama | the choice goes away for a panorama, the page says what to do instead, and the server refuses it |
| KI-232, replaced background | the clean cut-out goes back over the new scene, in Wedding too |
| KI-228, progress bar | counts only the steps that draw, "Preparing…" before them; one bar for several angles and for Wedding's "restore" |
| KI-231, second photo | takes the place of the first in every field for one photo |

**Found on the way.** Fixed: KI-207, a phone photo taken upright came out squeezed into a lying one, in six places (the test
photos on the card were all PNG files). Open: KI-208, Try-On squeezes the garment's picture.

**The doorway behind the viewer (KI-229) was two faults.** The drawn 360 was read as 350° from its shape, the AI painted the
missing 10°, and the seam pass painted over the join as well. Its two ends differ by 1 of 255 levels on average, and by
11 with 20° cut off. The app now looks at the ends of a strip of 330° or more. The ends alone don't tell: with 45° or 60° cut off they
differ by only 7. All measured on this one panorama.

**What was looked into and not changed:**
- The greyer invented walls: on the bedroom the colour falls from 21 at the photo's edge to 16 beside it and 10 further out. The
  text the AI gets for those walls names no colour. DV-373 tries a description that does.
- The dull new scene: the same recipe with the same settings gave crisp, colourful scenes for Wedding's couple and for a photo
  without a person. So it comes with the one photo that was tested, a man in flat light on plain grey. DV-374 looks for the cause.
- At 60° and the normal zoom, the middle of the twisted part still shows at the edge of the view; at 52° it wouldn't.

**Waiting for the card:** DV-371 to DV-375.

**Tests:** 2,751 pass, 4 skipped, 9 min 41 s (2,696 before). Every fix has a test that fails on the old code. One of them, for
the page, failed now and then under load because it waited a fixed time; the page tests now wait for the picture and the request
themselves. The changed forms were also worked through in a real browser against the app in mock mode.

## 2026-12-16 — Machine 3: Try-On keeps the garment's shape (KI-208), phone photos in Atelier (KI-209; branch `tryon-garment-2026-12-16`)

The owner's answer to question Y: yes, fix it, with white around the garment. It came through the project-status session. In
mock mode, in a worktree, beside the hardware checks.

**KI-208.** The recipe resizes the garment's picture to the person's size, whatever its shape. Group 6's square sweater went in a
third narrower than it is. Now the app puts the garment in the middle of a white picture of that size first, in its own shape, as
the makers of the try-on model do. The recipe itself, the person, the mask and the crop are unchanged. It holds for Image
Studio's Try-On and for the Clothes Designer, which use the same recipe.
- A picture within 3 % of the person's shape goes in untouched. The person's own size is rounded down to a multiple of 16, so
  without that margin a garment photo of the very same shape would get a thin white strip.
- See-through parts of a PNG become white; before, the colour stored under them showed, often black.

**KI-209, found on the way and fixed.** A phone photo taken upright went into the Clothes Designer's try-on lying on its side, and
so did the Brand Designer's product photo. KI-207 had fixed this in Image Studio and Wedding only.

**Why group 6's first try-on kept the T-shirt.** `run_g6_modes/results/12_tryon_0.png` shows the old white shirt. That was its
mask, which began at the chin and ended halfway down the shirt, not the recipe; the run with a fitting mask shows the sweater.
DV-376 uses the fitting one.

**Waiting for the card:** DV-376. The Clothes Designer's garments are on light grey (U), so beside a person of another shape than
3:4 there is an edge between grey and white. Whether that shows in a result is for the sheet, and then for the owner.

**Tests:** 2,767 pass, 4 skipped, 9 min 28 s (2,751 before). Of the 16 new tests, 14 fail on the old code. The other
two check what must stay the same: a garment of the right shape, and an upload that needs no turn.

## 2026-12-16 — Machine 3: the pending hardware checks, group 7 (the fixes of the same day)

Group 7 ran on commit `30fe0cc` (the app's code is that of `220f662`): the checks the bug-fix session added, DV-306 to DV-329
and DV-360 to DV-363, and KI-180 and KI-045.

**Result: 27 rows run: 18 pass, 8 partial, 1 failed (DV-309).** DV-324 needs Windows. Eighteen older rows are updated too:
DV-016, DV-047, DV-056, DV-066, DV-181 and DV-206 now pass; DV-060 and DV-064 (books of 200 pages) still don't. New issues:
KI-233 and KI-239 (high), KI-234, KI-236 to KI-238 and KI-241 (medium), KI-235, KI-240 and KI-242 (low). One question: AA.

| Job | Time | Peak VRAM (card) | Peak RAM |
|---|--:|--:|--:|
| Stopping, ports, the meter (DV-306, 307, 312, 317) | 1,620 s | 10.94 GB | 8.2 GB |
| Ten rounds of speech, transcription and songs (DV-329) | 260 s | 8.71 GB | 8.8 GB |
| Speech in seven languages, lessons, cloned voice (DV-360) | 943 s | **13.37 GB** | 10.7 GB |
| Songs: retake, extend, reference clip (DV-361) | 146 s | 9.64 GB | 8.2 GB |
| Invented last words: 105 clips, with and without extra takes (DV-362) | 284, 285 s | 3.71 GB | 8.3 GB |
| Transcription: ten minutes in four settings, 36 short pieces (DV-363) | 343, 655 s | 3.83 GB | 4.8 GB |
| Nothing sent out: ten minutes with every engine (DV-323) | 634 s | **14.44 GB** | **16.4 GB** |
| Two long chats (DV-314) | 167 s | 7.22 GB | |
| Plans for 30 and 60 chapters, a book of 30, a short one (DV-316) | 973 s | 7.31 GB | 13.1 GB |
| Translations (DV-320) | 1,298 s | 7.31 GB | 11.8 GB |
| The two novellas and the essay (DV-321, DV-322) | 692 s | 7.22 GB | 8.0 GB |
| A book of 25 chapters (DV-310) | 737 s | 7.30 GB | 10.7 GB |
| `verify_phase5.py` in real mode: 13 of 13 | 150 s | 8.45 GB | 8.8 GB |
| Cancel: pictures, text, song, two videos (DV-318) | 257, 120, 55, 15 s | 13.45 GB | 16.4 GB |
| Cancel a LoRA training, then start it again (DV-318) | 220, 273 s | 13.94 GB | **17.1 GB** |
| A picture that meets its time limit (DV-307) | 343 s | 13.61 GB | 15.8 GB |
| Ctrl+C while a video is indexed (DV-312) | 171 s | 10.85 GB | 5.5 GB |
| Four invitations with accents, Cyrillic, Chinese, Japanese (DV-319) | 587 s | 13.86 GB | 16.6 GB |
| Wedding planner with offers in the Knowledge Base (DV-328) | 63 s | 7.21 GB | 3.8 GB |
| Five face swaps, four upscales, three enhanced clips (DV-308, 311, 325, 326) | 2,633 s | 5.04 GB | 9.0 GB |
| Silence, quiet speech, music under speech, a silent video (DV-315) | 64 s | 10.34 GB | 7.1 GB |
| `verify_phase1.py` in real mode: 13 of 13 | 449 s | 7.22 GB | 5.8 GB |

- **What is fixed for real:** RAM no longer grows from job to job; Retake works; Chinese and Japanese speak; the chat knows
  what the user said twenty messages ago; nothing is sent to Microsoft, Google or PyPI; a llama-server left over from a crash
  is stopped at the next start, and one that belongs to somebody else is left alone; the memory meter agrees with `nvidia-smi`;
  WebP, TIFF and photos lying on their side are read.
- **The brand kit's cut-out got worse, KI-233:** solid pale fills, as wanted, but torn edges on 15 of 16 real marks.
- **Knowledge Base limit 0.45:** right for German, Japanese and Chinese too. Clear questions score 0.465 and more (one of ten
  less), unrelated ones at most 0.436.
- **Translations are complete now,** in the right language and with a progress bar. Japanese is clumsy. The note above a German
  text can be wrong, KI-238.
- **Novels don't repeat themselves any more, but the story goes round in circles, KI-239:** still no go for 200 pages. The plan
  of a long book puts the whole story into its first part, KI-237.
- **Transcription:** punctuation is back (18.6 marks in 100 words, 0.3 before) and subtitles are short. Pieces of the example
  sentence can slip in, and Chinese gets worse, KI-236, question AA.
- **Speech:** invented last words are rare now; Russian still has one in 6 of 15 sentences, and none when the sentence goes to
  the model without its full stop (KI-198). Japanese dates and prices in digits are gibberish, KI-234.
- **Cancel works everywhere:** pictures, a face swap, a novel, a training run and indexing stop within a few seconds and can be
  started again. A song can't be broken off, and the page says so.
- **Video:** clips without sound, an animated WebP and uneven frame times swap; 29.97 fps stays 29.97; the sound is as long as
  the picture; an upscale names its real size. "Fix exposure and colour" keeps a grey wall grey and makes a dim clip's cloth
  white. An animated PNG named .png is refused, KI-242.
- **Smaller:** a wish about length is ignored when an essay section is revised, KI-240; a wedding budget adds up prices per guest
  as if they were totals, KI-241; stopping after a long audio session can take minutes on a busy disk, KI-235.
- **Time per call of the novel writer:** 12.3 and 11.3 s now that it makes more and shorter calls (20.8 s before), so about 31
  minutes for 200 pages and 45 for 300. The README's table has both.
- **KI-180, looked at on saved pictures:** the line across the wall is in all furnished pictures of the living room, about 5
  grey levels darker than the photo's own course, and Restyle has it too. In one picture the trees outside the window begin
  exactly at it. Lifting the new part to the photo's brightness along the edge removes the step; a thin light line stayed in
  the quick version tried (`~/bringup_inputs/staging/ki180_{bands,try}.png`). Nothing changed in the code.
- **KI-045:** not seen. Reference with depth at 1024² runs at 2.7 s a step on the normal model, against 2.3 s for plain text to
  image, with no switch to the smaller one (measured in group 6). It would need a larger picture or a batch to show.
- **Network:** no outbound connection in any run. In DV-323 the app's own switches were the only protection; the other runs set
  `ORT_DISABLE_TELEMETRY=1` from outside.

`verify_phase1.py` (P1-07) changed: with the real model an openly unsolved plot question is reported as a note, not as a failure;
the structure of the book is still checked. Test clips, pictures and texts are in `~/bringup_inputs/dv_checks/run_g7_*`.

Nothing of the app, ComfyUI or llama-server was left running; the card is at 2 MiB.

## 2026-12-16 — Machine 3: what group 7 found, fixed in mock mode (branch `group7-fixes-2026-12-16`)

The owner's yes to eleven fixes, with the project-status session's recommendations, came through that session. In mock mode, in a
worktree, beside the hardware checks. The two high ones first.

**KI-233, the logo's torn edges.** The cut-out runs on the CPU, so this could be tried on group 5's sixteen real marks, before and
after. KI-097's fix made everything opaque that isn't connected background, and the last crumbs of a soft edge with it.
- Now an edge pixel is worked out: how much of it is mark, and which colour the mark has behind it. So a soft edge stays soft on
  any ground, without the background's grey in it.
- Pale areas are part of the mark from 0.05 % of the picture on. Smaller loose ones go.
- The light rim around strong shapes isn't the mark's: the image model draws it. It goes when it is at most 9 px wide, lies beside
  a strong shape and has no pale fill on its other side.
- A shadow under a mark stays a see-through shadow. KI-097's fix had made hard grey patches of them.
- **Loose light pieces on a dark ground,** counted by a program: 15 of 16 marks before, 2 of 16 now (pieces of 1, 2 and 16 pixels).
  The code before KI-097 has 10 of 16 by this count; the 2 of 16 in DV-309 were counted by eye.
- Background inside a ring or a loop stays, as decided. The mark of thin loops keeps its pale patches.
- 0.7 s for a mark of 1024 px, 7.4 s for one of 4096 px (before: 4.9 s).

**KI-239 and KI-237, the novel that goes in circles and the plan that is over by chapter 10.** One change for both, in
`longform.py`: the whole book is planned before its first scene is written.
- **The story first** (one more call): what is really behind the plot, the answer to each question, the acts and the ending. A
  planned answer that says nothing ("a great secret") is asked for once more. A thread with three questions becomes three.
- **The chapter plan:** each part of 12 chapters gets its own act and the line "comes only after these chapters".
- **The scene plan** is new: all scenes of the book, 12 a call, each with one event and one thing that changes. The plan per
  chapter just before writing it is gone, except for chapters the scene plan leaves out.
- **Plans that tell something twice** are found by their words (four shared words and 60 % of the shorter one, or the same title)
  and asked for once more. Tried on group 7's saved plans: it finds the doubles of the 25-chapter plan and gives a few false alarms
  in the 30-chapter one, which only cost a call.
- **Each scene** is told where things are now, what has already happened for good, what the next scene tells, and, in the last
  tenth of the book, how it ends.
- **An answer counts only with its sentence.** The code looks for the sentence in the chapter. One short call then sees only that
  passage, has to find the question answered and to quote the sentence again. Tried without the model on the three saved books:
  the place where the bell book answers its question is found; whether the second look refuses the two wrong ones is for the card.
- **A stopped book keeps its plan.** A new page test showed an older fault: the page hid a stopped book behind the message right
  after showing it. Fixed.
- **Calls:** a book of five chapters about as many as before (20 and one for each checked answer; it was 22), one of 60 chapters
  198 instead of 246. At the measured 12 s a call that is no longer wait; the quick calls are the ones that went, so the time for
  a book stays about the same.

**KI-210, new:** Chinese words in the English glacier book. Such a scene is written once more.

**After the review of these three** (the project-status session read them and ran them again):
- The parts of a book are even now. 25 chapters were planned as 12, 12 and 1, so the last act had one chapter; now 8, 9 and 8.
- The premise tells the language of the book, not the scene itself. A scene that goes over to Chinese and stays there used to pass.

**KI-236, the example sentence in transcriptions** (question AA, answered (a)). Chinese gets no example any more. For the other
six, an ending made of the example's words is checked by reading that last part once more without it; only what isn't heard
again goes. On 334 saved parts of group 7 only the two invented Japanese endings are suspected. The Spanish one ("¿Llovía?") is
found too, when it is the example's whole last sentence. **Not cured:** 4 of 36 pieces lose their last 3 to 14 seconds. Reading the rest again without the
example would bring back the invented endings it prevents, so this part stays open in the row.

**KI-234, Japanese numbers.** They become words before XTTS sees them: dates, times, prices, counters, decimals, ranges, telephone
numbers. The voice model's own text step (cutlet, on the CPU) could be asked how it reads each spelling, so irregular readings
such as 一日 or 三本 go in as kana.

**KI-198, Russian sentence ends.** No final full stop for XTTS, as measured in group 7 (0 of 15 with an invented word, against 6
of 15). The pause after a sentence stays the same.

**KI-241, the wedding budget.** The model gives price, unit and quantity; the code multiplies (`wedding/budget.py`). The number of
guests and tables stands behind the offers, with "choose, don't copy the list". The code then compares plan and offers, and asks
once about a price "per guest" that is counted once, two kinds of one thing, or every menu for every guest. Tried on DV-328's two
saved plans: four lines and the two bouquets are asked about in each. The page shows "58 × 40 guests =" beside the amount.
Seen on the way: the totals always have a dollar sign (KI-211, question BA).

**KI-238, good German called French.** Seven German words added. A part counts as wrong from a tenth of its text in another
language on. Repeated on the saved text: no false French, and the two English verses (5 % of their part) don't count.

**KI-240, the length of a revised section.** A second cause turned up: every revision also asked for "about 350 words". Now a wish
about length becomes a number of words; a result that is far off is asked for once more.
The first version of the finder took sentences such as "Add that the city cut its emissions by half" for a wish; the project-status
session found that in its review. Now the instruction is taken apart into clauses, and one counts only when all of it is a wish
about the section. 100 sentences that are none and 91 that are one stand in the test.

**KI-242, animated PNG.** The app looks into the file. Still PNGs are refused with the reason. The three pickers offer them.

**KI-235, leaving after a long audio session.** All files are overwritten first, then sixteen at a time wait for the disk and are
deleted. 150 files of 0.4 MB here: 1.0 s one by one, 0.4 s so. One flush of the whole disk (`syncfs`) was as fast, but it would
also wait for what other programs are writing, and the slow case was a busy disk.

**More model calls:** one for a budget that has to be asked about, one for a revision that misses its length, one short reading for
a suspected ending. Translations need fewer.

**Waiting for the card:** DV-377 to DV-384, with the inputs of group 7.

**Tests:** 3,140 passed, 4 skipped, 0 failed (14 min 42 s, beside the hardware checks).

## 2026-12-16 — Machine 3: the pending hardware checks, group 8 (the fixes of Atelier and Image Studio)

Group 8 ran on commit `f0e3bba` (the app's code is that of `e791021`): DV-364 to DV-376, the checks of what groups 5 and 6 had
found.

**Result: 13 rows run: 4 pass, 9 partial, none failed.** Thirteen older rows are updated too: DV-213 (failed before), DV-279,
DV-288, DV-308 and DV-326 now pass. New issues: KI-243 (high), KI-245, KI-246 and KI-248 (medium), KI-244, KI-247 and KI-249
(low). One new question, AB; W and X can be answered now.

| Job | Time | Peak VRAM (card) | Peak RAM |
|---|--:|--:|--:|
| 18 courses, the first lesson of seven; what was left of it (DV-364, 365) | 2,856, 1,184 s | 13.53 GB | 18.9 GB |
| Eleven old flashcards drawn again with the same seeds (DV-368) | 779 s | 13.22 GB | 19.4 GB |
| Six briefs three times; six concepts with their marks; 20 more (DV-366) | 161, 1,183, 394 s | **15.94 GB** | 18.1 GB |
| 30 photo analyses, 14 garments, three try-ons (DV-367, 368) | 2,138 s | 15.91 GB | 21.0 GB |
| Speaking practice; the microphone when leaving (DV-369) | 48, 56 s | 3.35 GB | 7.1 GB |
| A lesson without a voice, with it, cancelled (DV-370) | 261, 490, 285 s | 13.53 GB | 18.5 GB |
| `verify_phase6.py` in real mode: 9 of 9, then 8 of 9 | 1,468, 1,329 s | **15.94 GB** | 16.2 GB |
| The same picture asked for twice (KI-243) | 167 s | 11.88 GB | 16.5 GB |
| Image to image and five phone photos, through the API (DV-371) | 1,459 s | 14.43 GB | 8.8 GB |
| Enhance: five photos; a face swap and two clips (DV-372, 308) | 318, 394 s | 12.28 GB | 8.1 GB |
| Try-ons with a measured print; what makes them fail (DV-376) | 634, 1,034 s | 13.42 GB | 18.3 GB |
| Replaced backgrounds; the same without the noise mask (DV-374) | 720, 919 s | 15.55 GB | 17.9 GB |
| Every progress bar on the page (DV-375), phone photos in Atelier | 2,700 s | 15.76 GB | **21.2 GB** |
| Eleven look-around rooms in four settings, the page, the export (DV-373) | 2,951 s | 14.83 GB | 17.3 GB |

- **The same picture twice in a row fails, KI-243 (high):** Upscale, Remove background, Face restore and Generate with a fixed
  seed work once and then end with an internal error after 0.3 s, until another picture job has run in between. ComfyUI answers
  from its memory with the name of a file the app has already deleted. It also takes the pictures out of a lesson in which two
  words have the same description, and is the reason why `verify_phase6.py` failed in one of two runs.
- **Flashcards show their word now,** 26 of 26, and nearly all are sharp. Garments too, without people in them.
- **Courses explain themselves in English,** but they aren't good enough to learn from: wrong facts, thin lessons, 85 % of the
  exercises with one right answer. The English part always takes a second attempt, and sometimes never comes, KI-246.
- **Brand concepts and photo analyses fail less,** 4 of 44 and 2 of 30. What is left are small slips of form, like "#333" for a
  colour, and the retry sends the same text again, letter for letter, KI-245.
- **The stylist says nothing about bodies any more,** and every cut photo gets its warning.
- **Photos keep their shape and stay upright:** image to image, inpaint, upscale, the replaced background, Wedding, the Clothes
  Designer and the brand kit, all seen with phone photos.
- **Enhance leaves a good photo alone,** and a dim one comes out bit for bit as before.
- **Try-On keeps a garment's shape:** a round print is 0.93 and 0.94 times as wide as high (0.80 and 0.62 before). But without a
  description of the garment the model often draws a white T-shirt instead: 4 of 12 tries were right, KI-248. The light grey
  background isn't the cause.
- **A replaced background leaves the person exactly as in the photo.** Beside them a strip of the AI's own version can show, and
  the scenes are pale. Both come from two settings, the noise mask and the soft edge; without the mask and with a soft
  edge of 8 px the scene is crisp and the second outline is gone, on all five photos. Nothing changed, question AB.
- **The look-around tour** has no stripe behind the viewer any more, in none of five rooms, and strength 0.7 joins best. Naming
  the walls' colours in the description cures most of the grey (question X). At 60° up and down the tip of the twisted middle
  still shows, at 52° it doesn't (question W).
- **Bars only go forward now,** except once in Virtual Staging, KI-247.
- **Smaller:** a full course library is noticed only after the writing, KI-244; a cancelled lesson says "failed", KI-249.
- **Network:** no outbound connection in any run (`ORT_DISABLE_TELEMETRY=1` set from outside).

`verify_phase1.py` (P1-07): a book that repeats itself counts as a failure again, now that KI-187 is fixed; only an openly
unsolved plot question stays a note. The change hasn't run on the card yet; DV-378 will. Pictures, courses and raw answers are in
`~/bringup_inputs/dv_checks/run_g8_*` and `run_g9_*`.

Nothing of the app, ComfyUI or llama-server was left running; the card is at 2 MiB.

## 2026-12-16 — Machine 3: what group 8 found, fixed in mock mode (branch `group8-fixes-2026-12-16`)

The owner's yes to seven fixes and the answers AB, W, X and BA came through the project-status session. In mock mode, in a
worktree, beside the hardware checks of group 9. The high one first.

**KI-243, the same picture twice in a row.** ComfyUI answers an identical request from its memory and names the first run's file,
which the app has deleted. Each run now writes under a file name of its own, so the saving step always runs again and what comes
before it stays in the memory. The mock now remembers its last request too; without the fix six of the new tests fail.

**KI-248, Try-On puts on the garment that is meant.**
- The text for the model always says what the garment is: the user's own words for one designed there, the new field "Describe the
  garment" for an uploaded one. Left empty, the photo reader writes it before the try-on model loads.
- Trousers in the Clothes Designer: with the masks laid over group 5's three people, the waistband of the old jeans (41 to 45 % of
  the height) stayed in view above a mask that began at 45 %. It begins at 38 % now. Not tried on the card yet.

**KI-245, small slips in the model's answer.** One reader for concepts, photo analyses, wedding plans and courses: a missing comma
or bracket is mended, `{...}` counts as empty, "#333" is a colour, and the last attempt starts afresh. Tried on the 97 saved
answers of group 8: all 22 broken ones can be read, the other 75 read as before.

**KI-246, the course is written once.** What is wrong or missing is asked for field by field afterwards, and the headings and the
description last, in one short request. Group 8's log also showed why a unit was often missing in the end: the model sent the
first one along, emptied, and the whole answer was thrown away. Only the emptied one goes now.

**KI-244:** a full library is noticed before the writing, for courses and for wedding plans.
**KI-249:** Cancel says "Stopped: you cancelled it." and keeps what is finished; the next try makes only what is missing.
**KI-247:** reading the room is the first tenth of Virtual Staging's bar, and the drawing goes on from there.
**KI-220** stays open; the course page now always says that AI wrote the course and that its facts should be checked.

**The owner's answers.**
- **AB:** the replaced background has no noise mask and a soft edge of 8 px, in Image Studio and Wedding. DV-390 compares 8 with 4 px.
- **W:** the tour's view stops at 52° up and down, in an exported tour too.
- **X:** the photo reader names the colours of walls, floor and ceiling for the invented parts. A description the user typed comes
  first, and then the photo isn't read. The first version of the question had example colours in it; the review pointed out that
  this model copies examples, so they are gone, and two answers for one surface count as unsure. Three older questions have
  examples too, and one word of them was copied (KI-212, low, not changed).
- **BA:** price and number in the wedding budget are fields; the app works out the estimate, and one typed by hand stays. No
  currency sign (KI-211).

**Not solved:** whether a course can be learned from (KI-220). Whether the other changes hold with the real models is DV-385 to
DV-392.

**Tests:** 3,297 passed, 4 skipped, 1 failed (9 min 31 s, beside the hardware checks). The one is P0-13
(`test_full_verify_all_checks_pass_in_mock_mode`), as on 2026-12-10 and 2026-12-15: it reads the real card's memory, which the
hardware checks were using. With the card hidden from it its file passes, three times out of three (8 passed).

## 2026-12-17 — Machine 3: the pending hardware checks, group 9 (the fixes of what group 7 found)

Group 9 ran on commit `44ed643` (the app's code is that of `d5cebb8`), before the fixes for group 8 were pulled: DV-377 to
DV-384. It began on 2026-12-16 at 22:26 and ended after midnight.

**Result: 3 rows pass, 5 partly, none failed.** Ten older rows are updated too; DV-309 (failed before) is partial now, DV-060 and
DV-064 still fail. New issues: KI-250 (high), KI-251 and KI-253 (medium), KI-252 (low). KI-237, KI-239 and KI-241 are only partly fixed
and stay open. No new question for the owner.

| Job | Time | Peak VRAM (card) | Peak RAM |
|---|--:|--:|--:|
| Two novellas of five chapters, twice (DV-378) | 731, 701 s | 7.31 GB | 9.0 GB |
| A book of 25 chapters, twice (DV-378) | 857, 871 s | 7.31 GB | 10.8 GB |
| Plans for 30 and 60 chapters, stopped after a few (DV-378) | 691 s | 7.30 GB | 6.8 GB |
| The notes on ten chapters read four times each | 418 s | 7.21 GB | 6.8 GB |
| An essay and ten revisions (DV-383) | 261 s | 7.21 GB | 3.6 GB |
| Alice, chapters 3 to 8, into German (DV-382) | 576 s | 7.30 GB | 7.1 GB |
| 43 clips of speech, two recordings on the page (DV-380, DV-379) | 530 s | 3.76 GB | 12.0 GB |
| Transcription: ten minutes, seven whole files, 36 pieces (DV-379) | 583 s | 4.47 GB | 4.9 GB |
| Ten wedding budgets (DV-381) | 192 s | 7.21 GB | 4.2 GB |
| Twelve logo marks and six kits (DV-377) | 909 s | **15.94 GB** | **14.3 GB** |
| Animated and still PNGs in the three video tabs (DV-384) | 116 s | 3.43 GB | 5.4 GB |
| 310 clips of speech in one session, then away; the same again with a busy disk (DV-384) | 637 s | 2.28 GB | 9.8 GB |
| `verify_phase1.py` in real mode | 463 s | 7.22 GB | 6.1 GB |

- **Novels still go round in circles (KI-239), and now we know one reason, KI-250 (high).** The app writes notes on every
  finished chapter: who is where, what has happened for good. For 29 of 70 chapters it couldn't read the model's answer, so
  the next chapters don't know. Nearly always it is the same slip, a list written as `["Ella": "in the hut"]`, and the example in
  the app's own request invites it. Six books read in full: the mayor is won over four times, a curse stopped three times, a
  treasure found five times. Better than before: nothing is repeated word for word, and four of five books end as planned.
- **The plan for 60 chapters got worse (KI-237):** 20 titles come twice, and chapters 49 to 60 tell 38 to 48 again. It takes
  7.8 minutes instead of 72 seconds. Still no go for a book of 200 to 300 pages.
- **One scene of an English book is in Spanish (KI-251):** the app asked for it again because of six Chinese characters, and
  took the second try because it had none.
- **Wishes about the length of an essay's section are kept,** eight of eight.
- **A good German translation is left alone now:** no part was translated again, no wrong warning.
- **Japanese dates, prices and times are spoken right,** and the invented word after Russian sentences is gone.
- **The example sentence no longer ends up in a transcription.** But a sentence that somebody really says, and that is like the
  example, is thrown away (KI-252, rare). Four of 36 short pieces still lose their last 3 to 14 seconds, as expected.
- **Wedding budgets multiply now:** dinner for 40 guests is 2,320 euros in all six plans. They don't choose well yet: two bouquets
  in half of the plans, and more menus than guests (KI-241).
- **Flat logo marks are cut out cleanly.** A mark with a glow or a soft shadow isn't: a frayed light disc stays on dark (KI-253).
- **An animated PNG goes through the file picker** of all three video tabs, and a still one is refused with a clear sentence.
- **Leaving after a long audio session is quick now:** 620 temporary files were overwritten and deleted in 1.1 s, and in 1.2 s while a
  file of 4.7 GB was being copied (before: up to 4 min 32 s).
- **`verify_phase1.py` passes 12 of 13.** P1-07 fails for the reason in KI-250: the notes on chapter 1 of its two-chapter novel couldn't be
  read, so the main question of the story counts as open. Nothing is repeated any more (KI-187). A first run, with the script's
  own idle time of 3 s instead of the 30 s its header asks for on a real card, failed 8 of 13 because the model was unloaded in
  the middle of answers; that was a mistake in how I started it.
- **Network:** no outbound connection in any run (`ORT_DISABLE_TELEMETRY=1` set from outside).

Texts, sounds and pictures are in `~/bringup_inputs/dv_checks/run_g10_*`.

## 2026-12-17 — Machine 3: what group 9 found, fixed in mock mode (branch `group9-fixes-2026-12-17`)

The owner's yes to five fixes came through the project-status session: KI-250 to KI-253 and KI-212. In mock mode, in a worktree,
beside the hardware checks of group 10. The high one first. KI-237, KI-239, KI-240 and KI-241, which group 9 found only partly
fixed, are not part of this round.

**KI-250, the notes on a novel's chapter can be read.** The request asks for "who is where" as an object now, so its own example no
longer invites the slip. If it comes all the same, `["Ella": "in the hut"]` is read as what it means, for these notes only; the
four other places that share the reader are unchanged. A second try is told what was wrong with the first.

**KI-251, a book stays in its language.**
- Each scene's language is compared with the book's. One in another language is written again, with the language named in the
  request, and a second try in the wrong language is never kept over a better first one. Then there is a third.
- Why "文明" came three times: a Chinese word that had slipped into the text so far counted as wanted from then on. Only what the
  user typed counts now.
- The plan is looked at too. Lines with Chinese in them are written again in one call, and what is left is cut out.
- Tried on the six saved books: of 106 pieces exactly the Spanish scene is found.

**KI-253, logo marks without glow or shadow.** The request asks for solid shapes without glow, shadow or a gradient background, and a
glow or a shadow is taken out of the idea: "a small glowing lamp, a soft shadow on the ground" becomes "a small lamp". Of 127 real
ideas one is changed. Rays and beams stay: the first version took them out too, which the owner hadn't asked for (found in the
review), and a lighthouse was only a tower then. This model takes no negative prompt, and naming a thing can also draw it, so DV-396 tries the sentence without those words too.
The cut-out is the same as before: a soft edge worked out from the distance to the background, or a light tile behind such a
mark, is written down in KI-253 and not built.

**KI-252, a sentence like the example stays when it was said.** That stretch of the recording is read once more without the
example before the sentence is dropped. Invented endings (KI-236) still go.

**KI-212, the Virtual Staging questions have no examples.** Floor, style reference and exterior reference are asked for by the kind of
words only. Their old answers were good, so DV-397 compares old and new on the same pictures.

**Not solved:** whether the changes hold with the real models; that is DV-393 to DV-397. Whether a novel still goes round in circles once
its notes can be read (KI-239) is worth reading for in DV-393. No new question for the owner.

**Tests:** 3,406 passed, 4 skipped, 1 failed (11 min 43 s, beside the hardware checks). The one is P0-13
(`test_full_verify_all_checks_pass_in_mock_mode`), as before: it reads the real card's memory, which the hardware checks were
using. With the card hidden from it its file passes.

## 2026-12-17 — Machine 3: the draft note for novels, menus and double offers in a budget (branch `group9b-fixes-2026-12-17`)

The owner's yes to both came through the project-status session (`OWNER_DECISIONS.md` BB and BC). In mock mode, in a worktree, beside
the hardware checks of group 10.

**The Novel page says that a book is a draft (KI-237, KI-239),** beside the form and above the finished or stopped book. The downloaded
file stays as it is. More work on the repeats waits for DV-393.

**The wedding budget (KI-241), when a plan is made and never afterwards:**
- **As many menus as guests.** The special menus are taken off the main one: 31 + 6 + 3 for 40 guests, where group 9 had 49 menus. The
  line says "40 guests, less 6 (Vegetarian menu) and 3 (Children under ten)", and the sentence follows what is typed. A vegetarian
  menu for all 40 that the couple's notes don't mention stays in the table with 0.
- **What isn't clear isn't guessed.** More special menus than guests, two main menus, a dinner sold in courses or at one price for
  everybody, no number of guests, no line that looks like the main menu: the numbers stay, and the line says what to check. The
  review found that "Dinner incl. drinks" wasn't taken for a menu and the special ones came on top without a word. Both are fixed.
- **Double offers are marked,** such as both bridal bouquets. "Keep only this one" leaves the other out of the total, "Count it too"
  takes it back. No number is changed by it.
- Tried on the ten saved budgets of group 9: the four with special menus and the four with two bouquets come out as asked, the other
  plans are unchanged. Line names in seven languages are in the tests.

**Seen on the way, not changed:** waiters counted with one hour, while the note on the same line says four (KI-213, low).

**Not solved:** what the real model calls its lines is different each time; that is DV-398.

**Tests:** 3,495 passed, 4 skipped (14 min 9 s, beside the hardware checks).

## 2026-12-17 — Machine 3: the pending hardware checks, group 10 (the fixes of what group 8 found)

Group 10 ran on commit `2bd4bdd` (the app's code is that of `e815869`), before the fixes for group 9 were pulled: DV-385 to
DV-392.

**Result: 5 pass (DV-385, DV-387, DV-388, DV-390, DV-391), 3 partial (DV-386, DV-389, DV-392), none failed.** Ten older rows are
updated too: DV-366, DV-367, DV-370, DV-374, DV-375 and DV-376 pass now; DV-211, DV-289, DV-365 and DV-373 stay partial. New
issues: KI-254 and KI-258 (medium), KI-255, KI-256 and KI-257 (low). KI-229 stays partly open. No new question for the owner.

| Job | Time | Peak VRAM (card) | Peak RAM |
|---|--:|--:|--:|
| The same picture jobs three times over, a lesson with two equal pictures (DV-385) | 417 s | 13.45 GB | **18.6 GB** |
| 22 try-ons of tops with and without words (DV-386) | 2,118 s | 13.79 GB | **18.6 GB** |
| 16 try-ons of trousers, two looks (DV-387) | 3,728 s | 14.05 GB | 14.8 GB |
| 20 brand concepts, 30 photo analyses, plans, courses (DV-388) | 475 s | 7.37 GB | 6.7 GB |
| 18 courses (DV-389) | 800 s | 7.21 GB | 5.0 GB |
| Replaced backgrounds, 8 pictures at 8 px and 8 at 4 px (DV-390) | 558, 560 s | **15.55 GB** | 14.3 GB |
| Virtual Staging's bars, the page's backgrounds (DV-391, DV-390) | 1,652 s | 14.82 GB | 17.8 GB |
| Look-around tours of seven rooms (DV-392) | 2,400 s | 14.82 GB | 13.2 GB |
| A staged look-around tour (DV-391) | 494 s | 14.83 GB | 17.6 GB |
| Six courses with the raw corrections kept | 253 s | 7.21 GB | 3.9 GB |
| A lesson cancelled twice, then finished (DV-391) | 497 s | 13.18 GB | 12.7 GB |
| `verify_phase6.py`, twice | 1,460, 1,478 s | **15.95 GB** | **19.5 GB** |

- **The same picture can be asked for again** (KI-243, the high one): it comes back in about a second, the same pixel for pixel.
- **A garment is put on now.** Tops come out right with the user's words or with the app's own, and the trousers in 12 of 12 tries.
  Beside the trousers the shoes change too, which the page doesn't say (KI-257).
- **No slip in the model's answers ended a job** in 20 brand concepts and 30 photo analyses.
- **Courses come at the first attempt, but they aren't better:** the same 85 % of the exercises have one right answer, and the same kind
  of wrong facts. One course of 27 failed altogether because the model left lessons empty (KI-254), and a third of the requests
  for corrections put nothing right (KI-255).
- **Replaced backgrounds are crisp,** with no second outline. A soft edge of 4 px is no better than the 8 px, so 8 stays.
- **Progress bars only go forward,** and a cancelled lesson keeps what is finished.
- **The look-around tour names a room's colours right,** in all seven rooms, but a word or two from the user still gives a warmer
  wall. The invented half behind the viewer stays the weak part (KI-229).
- **Two of the three extra angles of a furnished room have a dark strip** at the side the move uncovers (KI-258).
- **`verify_phase6.py` passes 9 of 9, twice.** In group 8 the lesson (P6-03) failed in one of two runs.
- **Network:** no outbound connection in any run (`ORT_DISABLE_TELEMETRY=1` set from outside).

Pictures and texts are in `~/bringup_inputs/dv_checks/run_g11_*`.

## 2026-12-17 — Machine 3: the fixes of what group 10 found, long coats, hours in a budget (branch `bugfix-g11`)

KI-254 to KI-258, KI-213 and the new KI-214, approved by the owner through the project-status session (`OWNER_DECISIONS.md` BD to BF).
In mock mode, in a worktree, beside the hardware checks of group 11. The card checks are DV-399 to DV-405.

- **Extra angles (KI-258).** FLUX Fill paints the still wider once, on the sides the angles uncover, and every angle is cut from that
  picture. If it fails, the angles are made as before and the page says so. One environment variable switches it off, to compare.
- **Courses (KI-254, KI-255).** Empty lessons are dropped and the good ones kept. Numbered answers to a correction are read by their
  numbers, and the app's own question is never taken for an answer.
- **Try-On (KI-256).** Another garment picture clears the words of the one before. The question to the photo reader no longer offers
  "stripes, pattern or print".
- **Trousers (KI-257).** The area ends where the shoes begin. The hems of the three people end at about 92, 96.5 and 94 % of their
  height, so the app looks for the hem in the photo.
- **Long coats (KI-214).** The area follows "thigh length" and "knee length" and covers the gap between the legs.
- **Hours in a budget (KI-213).** A line says so when its note names other hours than its sum. Notes in seven languages are in the tests.

**Seen on the way, not changed:** dresses redraw the shoes too (KI-257), and "tunic length" tops end at the hips (KI-214).

**Not solved:** whether the pictures are right. The areas were laid over the real photos, but no model has run.

**Tests:** 3,633 passed, 4 skipped (9 min 38 s, beside the hardware checks): 3,630 in one run with the card hidden from the tests, and three
that check the card's library, which can't pass that way, in a second run without it.

## 2026-12-17 — Machine 3: the pending hardware checks, group 11 (the fixes of what group 9 found, and the wedding budget's menus)

Group 11 ran on commit `acf276b` (the app's code is that of `40a20c8`), before the fixes for group 10 were pulled: DV-393 to
DV-398.

**Result: 2 pass (DV-393, DV-395), 4 partial (DV-394, DV-396, DV-397, DV-398), none failed.** Nine older rows are updated
too, none of them changes its status: DV-060 and DV-064 still fail, DV-309, DV-310, DV-363, DV-377 to DV-379 and DV-381 stay partial.
New issues: KI-260 and KI-261 (medium, budgets with a German price list), KI-259 and KI-262 (low). KI-237, KI-239, KI-241 and KI-253
stay partly open. No new question for the owner.

| Job | Time | Peak VRAM (card) | Peak RAM |
|---|--:|--:|--:|
| The notes on 70 saved chapters read again, ten of them four times (DV-393) | 261, 354 s | 7.30 GB | 8.8 GB |
| Two novellas of five chapters (DV-393) | 706 s | 7.31 GB | 9.2 GB |
| A book of 25 chapters (DV-393) | 770 s | 7.31 GB | **12.0 GB** |
| `verify_phase1.py`, 13 of 13 | 491 s | 7.31 GB | 7.5 GB |
| A German and a Spanish book, then both again with and without the language named (DV-394) | 477, 783 s | 7.30 GB | 9.3 GB |
| Six clips, the Transcribe tab, all recordings of DV-379 (DV-395) | 24, 37, 586 s | 4.50 GB | 6.2 GB |
| 12 logo marks and six kits (DV-396) | 886 s | **15.94 GB** | **17.3 GB** |
| 12 more lamp marks, 8 of the other brands, 12 ideas with light (DV-396) | 320 to 907 s a part | **15.94 GB** | 17.0 GB |
| Virtual Staging's three questions, old and new, 54 answers (DV-397) | 77 s | 7.27 GB | 6.1 GB |
| A kitchen furnished and a bedroom restyled, new and old questions (DV-397) | 444, 442 s | 12.44 GB | 12.9 GB |
| 22 wedding budgets, and the page (DV-398) | 359, 101, 97 s | 7.21 GB | 5.0 GB |

- **The app can read its notes on every chapter of a novel now** (KI-250, the high one): none of 105 chapters is without, before it was four
  in ten. The stories still turn in circles, so that wasn't the main cause. In the book of 25 chapters the plan itself has five
  chapters twice (KI-237). Still no go for books of 200 to 300 pages.
- **Books stay in their language,** and no Chinese is left. German and Spanish scenes are drafted in English first and written again,
  because the plan says in English what happens in them (KI-259).
- **A spoken sentence that sounds like the example sentence stays in the transcription** (KI-252), and nothing is invented instead.
- **Logo marks with a glow are better, not solved:** half of the lamp marks are clean. The shorter wording is no better. With
  the first seed it had looked so, the second one evened it out. Beams, rays and flames as the subject work in 11 of 12. The
  next step is a light tile behind such a mark (KI-253).
- **Virtual Staging no longer copies the examples of its questions.** The floor is as right as before; the style of the reference is
  named wrongly the first time after the model has loaded. The pictures are equally good.
- **A budget counts as many menus as guests** in most plans, and the choice between two bouquets works on the page, also after
  saving, export and import. With a German price list it can go wrong: lines named after the caterer (KI-260), and flowers for
  five tables counted 40 times (KI-261).
- **Network:** no outbound connection in any run (`ORT_DISABLE_TELEMETRY=1` set from outside).

Pictures and texts are in `~/bringup_inputs/dv_checks/run_g12_*`.

## 2026-12-17 — Machine 3: the fixes of what group 11 found (branch `bugfix-g12`)

KI-259, KI-260, KI-261, the light tile of KI-253 and a last try at KI-237, approved by the owner through the project-status session
(`OWNER_DECISIONS.md` BG to BJ). In mock mode, in a worktree, beside the hardware checks of group 12. The card checks are DV-406 to DV-410,
about an hour together.

- **Budget lines say what they are (KI-260).** A line with the caterer's name gets the offer's name for its price, or what its note says.
  Replayed on all 44 saved plans, only the ones with the fault change.
- **One piece for each table (KI-261).** Ten of the 44 saved plans had 40 table arrangements for 40 guests and have five now. The line says
  so, and the number can be changed.
- **Novels in other languages (KI-259).** The language is named from the first request on, and the headings are in it. The requests for
  English books are the same to the letter.
- **Logos with a glow (KI-253).** On dark colours such a mark stands on a light tile, a piece of its own drawing. Counted on all 88 saved
  marks: 12 frayed by eye, 12 with a tile, none missed and none too many. The kits of the 76 others are the same byte for byte.
- **Doubled chapters (KI-237).** The check did find the doubles; asking for the whole part again didn't cure them. Each one is now planned
  anew by itself. `scripts/plan_novels.py` counts them before and after without writing a book.

**Seen on the way, not changed:** on a dark product photo the brand name can't be read (KI-215); a page test can fail when the
machine is busy (KI-216).

**Not solved:** whether the model finds something new for a doubled chapter. That is the last try; see DV-410.

**Tests:** 3,827 passed, 4 skipped, 1 failed (14 min 46 s): a page test whose browser gave its answer too early beside the hardware checks, KI-216; alone it passes 5 of 5, and so does its file.
After that run, from the review: "per person" before a price in a price list is no name (KI-260). The 428 wedding tests pass, and the 48
saved plans come out as before; the full suite wasn't run again.

## 2026-12-17 — Machine 3: the pending hardware checks, group 12 (the fixes of what group 10 found, long coats, hours in a budget, and the glassy chairs)

Group 12 ran on commit `5d17076` (the app's code is that of `9eaec7a`), before the fixes for group 11 were pulled: DV-399 to DV-405,
and a test of KI-262 added through the project-status session.

**Result: 6 pass, 1 partial, none failed.** Eleven older rows are updated too, none of them changes its status: DV-133, DV-149, DV-211, DV-289, DV-365,
DV-386, DV-387, DV-389, DV-391, DV-397 and DV-398. New issues: KI-263, KI-264 and KI-265 (low) and KI-266 (medium);
KI-262 goes from low to medium. One new question for the owner: AC.

| Job | Time | Peak VRAM (card) | Peak RAM |
|---|--:|--:|--:|
| Ten courses (DV-400, DV-401) | 443 s | 7.30 GB | 4.3 GB |
| The garment reader, 12 answers (DV-402) | 23 s | 7.28 GB | 3.9 GB |
| 16 wedding budgets and the page (DV-405, DV-398 again) | 323 s | 7.21 GB | 5.0 GB |
| Eight more budgets, the marked line on the page (DV-405) | 147, 34 s | 7.21 GB | 4.1 GB |
| Extra angles, the new way: five sets of three, one of six, one on the page (DV-399) | 5,023 s | 12.51 GB | **18.0 GB** |
| Extra angles, the old way: five sets of three (DV-399) | 1,857 s | 12.45 GB | **18.0 GB** |
| Eight try-ons from the picture alone, two on the page (DV-402) | 1,419 s | 13.81 GB | 8.1 GB |
| 12 trousers and two looks (DV-403) | 2,707 s | 14.20 GB | 10.5 GB |
| Three designs, 17 coats and blazers (DV-404) | 3,251 s | 14.11 GB | 9.6 GB |
| A look of three pieces on the page (DV-404) | 696 s | 14.04 GB | 9.7 GB |
| `verify_phase6.py`, 9 of 9 | 1,354 s | **15.93 GB** | 17.1 GB |
| 14 furnished rooms, bright and dark, "Structure fidelity" at 0 in three (KI-262) | 2,180 s | 13.76 GB | 17.9 GB |
| Five more with it at 0 | 697 s | 12.35 GB | 17.5 GB |

- **A course no longer fails because of empty lessons** (KI-254): ten of ten are written, and three of them had such lessons in an answer.
  Corrections are read by their numbers, and no question of the app's own ends up in a course (KI-255).
- **The extra angles of a room have no strip any more** (KI-258), but for one picture in 12: a photo with a dark door frame at its edge gets
  a second one on the other side. **The better edges cost time:**

  | A set of three angles | before | now |
  |---|--:|--:|
  | Painting the still wider | – | 98 s |
  | Drawing the three angles | 263 to 265 s | 262 to 265 s |
  | Loading models | 99 to 116 s (11 s when still loaded) | 182 to 436 s |
  | Altogether | 385 to 396 s (281 s) | 556 to 816 s |

  In two of seven sets the model for the angles was put out and loaded again for each picture (KI-263).
- **Trousers leave the shoes alone** (KI-257): 14 of 14. Wide-leg ones come out a little short, above the ankle in four of six.
- **A long coat is a long coat** (KI-214): 11 of 12 end where they should. In the one look on the page it ends a hand above the knee.
- **The try-on's words belong to the garment** (KI-256): no pattern where there is none, stripes and zigzag in 6 of 6 pictures.
- **Hours in a budget** (KI-213): 18 new lines paid by the hour all fit their notes, so none is marked. A made-up line is marked on the page;
  with the right hours the total goes from 3,131 to 3,539 and the sentence is gone, also after saving. Three of eight budgets forget the waiters (KI-265).
- **Furniture one can look through** (KI-262) comes back: in 4 of 12 rooms with the default settings, in dark photos as in bright ones, depending on
  the seed. With the slider "Structure fidelity" at 0 the same photos and seeds give solid furniture in 8 of 8. The likely cause is the depth map of
  the empty room, which works against new furniture. Whether the default goes down is for the owner to say (AC), because of the next point.
- **The room itself isn't always kept** (KI-266): in the living room the floor line at the back wall moves up by 2 to 85 of 768 pixels,
  depending on the seed, and the radiator is gone in two of nine pictures. A lower slider makes the line a little worse. Kitchen and dining room hold.
- **Network:** no outbound connection in any run (`ORT_DISABLE_TELEMETRY=1` set from outside).

Pictures and texts are in `~/bringup_inputs/dv_checks/run_g13_*`.

## 2026-12-17 — Machine 3: the pending hardware checks, group 13 (the fixes of what group 11 found, and the last try at doubled chapters)

Group 13 ran on commit `6e3e360` (the app's code is that of `2a86ebf`): DV-406 to DV-410. It is the last group planned so far.

**Result: 3 pass, 2 partial, none failed.** Four older rows are updated too, none of them changes its status: DV-378, DV-394, DV-396 and
DV-398. New issues: KI-267 and KI-268 (medium), KI-269 (low). One new question for the owner: AD.

| Job | Time | Peak VRAM (card) | Peak RAM |
|---|--:|--:|--:|
| 13 wedding budgets (DV-406, DV-407) | 342 s | 7.21 GB | 7.4 GB |
| The budget on the page | 36 s | – | 2.8 GB |
| A German and a Spanish book (DV-408) | 422 s | 7.31 GB | 6.4 GB |
| A German book on the page (DV-408) | 197 s | 7.22 GB | 4.9 GB |
| Six plans of 25 chapters (DV-410) | 668 s | 7.31 GB | 6.2 GB |
| 12 logo marks with their kits, one on the page (DV-409) | 973 s | **15.93 GB** | 9.5 GB |
| One plan of 60 chapters (DV-410) | 334 s | 7.22 GB | 6.4 GB |

- **Budget lines say what they are** (KI-260), **and table flowers are counted per table** (KI-261): all menus together fit the guests in
  12 of 12 plans, and ten of ten have five pieces for 40 guests. New: one plan counts the bridal bouquet once per guest, 3,200 (KI-267).
- **German and Spanish books are written in their language from the first draft on** (KI-259): none of eight scenes starts in English, before
  9 of 13. The headings are "Kapitel 1" and "Capítulo 1", in the downloads too. The German itself is still bumpy.
- **A logo with a glow stands on a light tile on dark colours** (KI-253), with no mistake in 12 marks. On light colours the glow is still a grey,
  frayed disc, in the app icon too.
- **Planning doubled chapters anew** (KI-237), the last try:

  | Plans | doubled before | after | time |
  |---|--:|--:|--:|
  | Six of 25 chapters, by the app's count | 17 | 5 | 0 to 23 s each |
  | The same, with the real titles (KI-268) | 23 | 11 | |
  | One of 60 chapters | 43 | 40 | 98 s |

  It halves the repeats in a book of 25 chapters and does nothing for one of 60. Whether it stays is for the owner to say (AD).
- **One step failed because of my own script, not the app:** the page part of the budgets looked for the number in the wrong row. It was run again with
  an imported plan.
- **Network:** no outbound connection in any run (`ORT_DISABLE_TELEMETRY=1` set from outside).

Pictures and texts are in `~/bringup_inputs/dv_checks/run_g14_*`.

## 2026-12-17 — The target is Linux, not Windows; all documents checked

- **The owner's decision:** the target machine is Linux, and there will be no hardware tests on Windows. A pass on Linux is final. Of the
  23 rows that had never run, DV-001 and DV-324 exist only on Windows and are retired; DV-005, DV-027 to DV-030, DV-236 and DV-286 were rewritten
  for Linux. New questions for the owner: which Linux machine is the final one (CE), and whether the `.bat` files and the Windows guide are
  deleted (CF).
- **Machine 3 is a container on a rented machine** (RunPod): its network can't be cut from inside (`unshare` is not permitted), so the checks
  "without a network" need another machine, or are done there by watching the connections.
- **All documents were compared with the code and the results:** the status page was shortened and got the whole roadmap, the owner's open
  questions come first in `OWNER_DECISIONS.md`, and the design, the plan, the install guides, the checklists and the module READMEs were corrected.
  Found on the way and given to the bug-fix session: with every engine real, a try-on without a painted mask fails (`tryon_mask`, KI-049); the
  Language Teacher's page marks an answer that ends in "。" as wrong; the Clothes Designer still offers the dropped mask.
- **Answered the same day** (`OWNER_DECISIONS.md` CA to CF): the final machine is the owner's own Ubuntu PC; the optional packs are not in 1.0; novels
  that repeat and wrong facts in courses are accepted as known limits; no encrypted bundle; the Windows files are deleted once the eight fixes are
  merged. Nine ledger rows are no condition for 1.0 any more; 12 have never run. Commits use GitHub's no-reply address from now on.

## 2026-12-17 — Machine 3: the fixes of what groups 12 and 13 found, and what the check of the documents found (branch `bugfix-g15`)

The owner's yes to eight fixes came through the project-status session (`OWNER_DECISIONS.md` BK to BN, AC part (a), AD). In mock mode, in a
worktree, beside the slider test on the card. The card checks are DV-411 to DV-415.

- **Extra angles** (KI-263): the wider picture stays for the next set of the same still, seed and sides. ComfyUI puts the model out in some sets
  because of its own cache when the RAM is short (KI-116), not because of the card's memory. Read from ComfyUI's log and code, not measured: DV-411.
- **Clothes Designer** (KI-257, KI-214): a dress up to "midi" ends where the shoes begin, and a tunic reaches the thigh. Laid over five people:
  20 of 110 areas change, the ones meant; the others are the same byte for byte.
- **Brand kit** (KI-253, KI-215): the tile is in every file but the transparent ones, and the name on a product photo is light where dark letters
  can't be read. Made for all 100 saved marks with two palettes and three photos: 14 have the tile. The other 86 are the same byte for byte,
  but for the name on a dark photo.
- **Furnish** (KI-262): a sentence at "Structure fidelity". The default stays.
- **Budgets** (KI-265, KI-267), replayed on the 70 saved real budgets of groups 10 to 14: one line changes (40 bridal bouquets are one,
  3,358 instead of 6,478), and 13 budgets now say what they leave out; 39 name only other choices, 18 say nothing.
- **Novels** (KI-237, KI-268): planning doubled chapters anew stays for books of up to 30 chapters and leaves the last one alone. A title ends at
  its colon when a whole sentence follows. On the saved plans the app now counts what was counted by hand: 23 doubled before, 11 after.
- **KI-241 is closed:** DV-406 found the menus right in 12 of 12 plans.
- **Small things found while the documents were checked:** a Chinese or Japanese full stop made an answer wrong (KI-218), a try-on without a painted
  mask failed in full real mode (KI-217), the Clothes Designer offered a mask that can't run, the upscaler's memory was given as 0.5 GB (measured
  1.3 and 4.9 GB, DV-267), three texts on the pages described an older way of working, and about 20 comments were out of date.
- **New:** a budget can't get a new line on the page (KI-219, the owner's question BO).

**Tests:** 4,006 passed, 4 skipped, none failed (`28a0356` with these documents, the card hidden, beside the slider test). A run before it
found 11 failures of my own making: `verify_phase2.py` and `verify_phase3.py` took more than 3 GB as a FLUX model loaded by mistake, and the
upscaler now counts with its measured 4.9. The limit is 6 GB; the smallest FLUX model counts as 11.

## 2026-12-17 — The Windows files are gone (the owner's answer CF)

Deleted: `start_offline_ai.bat`, `scripts/install_offline.bat`, `scripts/build_wheelhouse.bat` and `docs/INSTALL_OFFLINE.md`. None of them was ever run
on Windows; git has them up to `8f2b4c7`. Every script, comment, test and guide that pointed to them now names the Linux one. Older entries of this log
and the Phase 0 plan stay as they were written. From the guide, `INSTALL_LINUX.md` §1 took over what a machine without a network needs (the wheel for
`unidic-lite`, links copied as links, no Hugging Face login in the copy), and `FLUXGYM_SETUP.md` §2 says why its install has three steps. No behaviour of
the app changed; its Windows branches in the Python code stay. The two tests that read the `.bat` files read only the `.sh` files now.

## 2026-12-17 — Machine 3: "Structure fidelity" at values in between (the owner's question AC, DV-420)

Ran on commit `5778d57`, before the eight fixes were pulled. 58 furnished rooms in three runs, all with the app in real mode.

| Job | Time | Peak VRAM (card) | Peak RAM |
|---|--:|--:|--:|
| Three rooms, three seeds, the slider at 0, 0.3, 0.6 and 0.85 (36 pictures) | 4,219 s | 12.57 GB | 18.6 GB |
| Two more seeds at 0.85 and 0.6, and three pictures at 0.6 (15) | 2,151 s | 12.51 GB | 18.0 GB |
| The difficult photos of group 12 at lower values (7) | 949 s | 12.38 GB | 15.8 GB |

The same 15 rooms (three photos, five seeds) at both values:

| | 0.85 (the default) | 0.6 |
|---|--:|--:|
| Furniture clearly broken: see-through, tangled, a side missing | 4 | 1 |
| Small faults: uneven legs, a wobbly table frame | 2 | 6 |
| Floor line of the living room (567 px is right) | 547, 530, 482, 498, 530 | 547, 524, 482, 498, 523 |
| Radiator in view, of five | 1 | 1 |

- **The first 36 pictures looked clearer than it is:** at 0.6 none of nine was broken. With two more seeds and the difficult photos of group 12, one of
  15 is, and two of the three difficult ones. So 0.6 is better, not safe.
- **0.3 and 0** hide or lose the radiator in every living room and move the floor line further. As advice for one picture, moving the
  slider down is right.
- **Where the number has to change:** the strength is scaled to the slider's default, so a lower default alone changes nothing. `depth` of "furnish" in
  `IMAGE_STUDIO_STAGING_MODE_SAMPLER` is the place (0.75 today; 0.65 is what 0.6 gives). Nothing is changed; the owner decides (AC).
- **New: KI-270.** In 26 of 26 pictures of the kitchen its lower units are different from the photo: worktop, tap, fronts, once a new row of
  units. The area from 45 % down is painted from nothing, the depth map keeps only shapes, and the prompt asks for "clean counters".
- 15 pictures of group 12 were drawn again and came out identical, so pictures from different runs can be compared.
- **Network:** no outbound connection in the three runs (`ORT_DISABLE_TELEMETRY=1` set from outside).

Pictures and sheets are in `~/bringup_inputs/dv_checks/run_g15_slider*`.

## 2026-12-17 — Machine 3: the checks of the eight fixes, part 1: budgets, chapter plans, brand kits (DV-413 to DV-415)

Ran on commit `ec032f4`, which has the eight fixes of `8f2b4c7`.

| Job | Time | Peak VRAM (card) | Peak RAM |
|---|--:|--:|--:|
| 17 wedding budgets, and one of them on the page | 400 s | 7.30 GB | 5.2 GB |
| Six plans of 25 chapters | 589 s | 7.22 GB | 5.9 GB |
| One plan of 40 chapters | 140 s | 7.30 GB | 3.5 GB |
| Eight logo marks with a kit each, two kits with a product photo on the page | 790 s | 15.94 GB | 17.0 GB |

- **Budgets (DV-414): pass.** Six of 17 leave something out, and the sentence above the table names all of it, with the offer's own
  price. No wrong entry. The bridal bouquet counted once per guest came up again in one German plan and is counted once. Renaming a
  line, saving and changing the number do on the page what they should.
- **Chapter plans (DV-415): partly.** No title holds a sentence, the last chapter stays as it was in all seven plans, and the plan of 40
  gets no second look. Of the doubled chapters the app counts 20 before and 6 after; read by hand it is about 22 and 14. The chapters
  planned anew find much the same thing each time (in one plan a hidden note in the key, three times), and the app compares words, not
  events.
- **Brand kit (DV-413): pass.** One of eight marks has a glow. On its tile it is clean in every file, on light and on dark. The name on
  the product photo is light on the dark mug and dark on the light one.
- **New, both low:** a budget line can carry another thing's price, and without a number of guests the app plans for 100 (KI-271); a
  pale mark gets a white square on the business card only (KI-272).
- **Network:** no outbound connection in the four runs (`ORT_DISABLE_TELEMETRY=1` set from outside).

Files: `~/bringup_inputs/dv_checks/run_g16_budget`, `run_g16_novels`, `run_g16_novels40`, `run_g16_kits`.

## 2026-12-17 — Machine 3: the checks of the eight fixes, part 2, and the last four checks that this machine can do (DV-411, DV-412, DV-005, DV-027, DV-236, DV-286)

Ran on commit `ec032f4` (the code of the eight fixes).

| Job | Time | Peak VRAM (card) | Peak RAM |
|---|--:|--:|--:|
| Three sets of extra angles, default cache | 1,629 s | 12.38 GB | 16.0 GB |
| The same with `--cache-ram 1` | 1,418 s | 12.38 GB | 17.7 GB |
| 19 try-ons of dresses and tunics | 3,109 s | 14.15 GB | 18.1 GB |
| One look on the page | 416 s | 12.32 GB | 12.9 GB |
| A stuck llama-server, six invitations, 15 brand kits and one on the page | 792 s | 13.76 GB | 11.5 GB |
| Eight brand kits with added fonts | 32 s | – | 2.9 GB |

**Extra angles (DV-411): pass.**

| Set | Default | `--cache-ram 1` | What was loaded |
|---|--:|--:|---|
| First, seed 20261216 | 618 s | 570 s | FLUX Fill and the model for the angles |
| The same again | 280 s | 279 s | nothing |
| Seed 4242 | 717 s | 556 s | default: the model for the angles three times; `--cache-ram 1`: once |

Why a model is loaded again is clear now. ComfyUI drops its cache below 10 % of the container's limit, 3.1 GB. Between two angles 3.3 to
3.4 GB were free in the sets that kept the model, 2.4 and 3.0 GB in the one that lost it. Most of the memory in use is the file cache of
models just read (18 to 19 GB); the programs need 8 to 9 GB. In the run with `--cache-ram 1` there was never less than 6.9 GB free between
the angles, so that run fits the explanation but doesn't prove it. All pictures are the same, pixel by pixel, in both runs.

**Dresses and tunics (DV-412): pass.** The person's own shoes in 9 of 9 with a mini or midi dress, no strip of the old trousers, the tunic at
the thigh in 5 of 6. Boots lose their shafts. "Mini" and "maxi" come out much like "midi" (KI-275).

**The last four:** a llama-server that doesn't react is killed after 10 s and the card is free (DV-005). Two gated files are refused clearly
within a second without a login, and came with the login on 2026-12-15 (DV-027; the login wasn't used for this). The invitations are right
in Latin, accented, Russian, Chinese and Japanese letters (DV-236). The brand kit finds and uses all four font pairings, but the business
card's file has no print size (DV-286, partial, KI-273).

- **New, all low:** KI-273 the card's print size, KI-274 two traps with fonts, KI-275 the lengths of dresses.
- The first try of the look on the page stopped with an error in the check's own script (an element that the page doesn't have); corrected
  and run again.
- For DV-286 eight font files (SIL Open Font License, from Google Fonts) were put into `brand_designer/fonts/` for one run and taken out
  again. They are kept in `~/bringup_inputs/fonts/`.
- **Network:** no outbound connection in any run (`ORT_DISABLE_TELEMETRY=1` set from outside).

With this every check that machine 3 allows has run. Eight rows are pending: five need a computer without a network, one the owner's PC, two a
microphone or other browsers. Files: `~/bringup_inputs/dv_checks/run_g16_angles`, `run_g16_dresses`, `run_g16_look`, `run_g16_last`.

## 2026-12-17 — Machine 3 cleaned up (the owner's list)

After the checks of the eight fixes, 49.8 GB freed; 87 GB of 219 are free now. Nothing else was touched.

| Deleted | Size |
|---|---|
| The optional packs: Higgs Audio v2 (two repos), ColQwen2.5 (two), SigLIP-2 (CA) | 21.7 GB |
| uv's download cache, `~/.cache/uv` | 20.7 GB |
| Leftovers in `/tmp`: pytest, the demo and verify scripts, browser profiles; the scratch folders of eight closed sessions | about 3.4 GB |
| Three face-repair models that ReActor had fetched by itself (GFPGANv1.3, CodeFormer, GPEN-BFR-512) | 1.0 GB |
| The first XLabs IP-Adapter (KI-089) | 1.0 GB |
| The try-on mask's DensePose and SCHP files (KI-049) | 0.8 GB |
| A VS Code installer in `~/Downloads` | 0.3 GB |
| 38 run folders in `~/bringup_inputs/dv_checks/` that no document names, and the logs and `samples.csv` of the runs before `run_g15` | 0.2 GB |
| The test LoRA `grey-2dfd1a` | 0.2 GB |

Kept on purpose: `GFPGANv1.4.pth` (with an empty folder ReActor fetches all four again), the test inputs, every result a document names, `run_g9_api`,
`run_xtts` and the clips in `run_g7_video/made` (tools read them), and the logs in `training_runs/` (324 KB).

**Two things to know for next time.** The files of a Hugging Face model are links into `hf_home/hub/blobs/`: deleting only its `models--…` folder frees
nothing, `hf cache rm model/<id>` (with `HF_HOME=$PWD/hf_home`, and `--dry-run` first) takes both. And the two unused model sets had to leave
`download_comfy_models.py` first, or its `--check` would call them missing; it lists 34 files now instead of 40.

**Checked afterwards:** `download_comfy_models.py --check` and `download_all.py --phase 7 --check-only` pass, no link in `hf_home/` is broken, all three venvs
import torch, 36 of 37 recipes pass in a fresh ComfyUI (as before, KI-049), a face was repaired and a picture with a reference made on the card
(218 s), and ReActor fetched nothing again.

**Tests:** 4,004 passed, 4 skipped, none failed in 11 minutes, the card hidden (4,006 before: two cases read the deleted `.bat` files).

## 2026-12-18 — The owner's answers AC, BO, CG to CJ; three scratch folders deleted; the test inputs packed

The owner followed every recommendation (`OWNER_DECISIONS.md`, "Decided on 2026-12-18"). The bug-fix session builds AC (Furnish `depth`
0.65), BO (a button "Add a line" for budgets), CG (a "Keep this" brush for Furnish, KI-270) and CH (KI-271 to KI-275); the hardware
session writes `docs/VRAM_MEASURED.md` until the fixes are on `main`, then checks them on the card.

**Deleted (CI):** the scratch folders of the three closed sessions, `/tmp/claude-1000/s/738155795421` (674 MB), `040065832786` (174 MB)
and `187188148981` (184 MB). No process had a file open in them.

**Packed (CJ):** `~/bringup_inputs` (1.8 GB, 5,551 files) as one uncompressed tar, `~/Desktop/Downloads/bringup_inputs_2026-12-18.tar`
(1,913,835,520 bytes; SHA-256 `658b6e03524a49ad13e025fa9950862662c4f3213f218c1ed1e3eb4b1caa51f5`, also in the `.sha256` file beside it), for the
owner to download through the browser desktop: machine 3 has no SSH server. The pictures are already compressed, so gzip would gain little.
On the PC: `sha256sum -c bringup_inputs_2026-12-18.tar.sha256`, then `tar -xf bringup_inputs_2026-12-18.tar -C ~`. After the next card
checks a second tar holds only the files that are newer.

## 2026-12-18 — Machine 3: the owner's answers of 2026-12-18, part 1 (branch `bugfix-dec18`)

The owner's yes (`OWNER_DECISIONS.md`, "Decided on 2026-12-18") came through the coordinator. In mock mode, in a worktree. Part 2, the
"Keep this" brush (CG, KI-270), follows on the same branch.

- **Furnish** (AC, KI-262): `depth` 0.65 instead of 0.75, Furnish only. The slider still starts at 0.85; Restyle (0.5) and Exterior are
  unchanged. At the slider's ends the strength is now 0.35 to 0.70. Card check DV-430.
- **Budgets:** "Add a line" puts an empty line at the end of the table, counted at once; saved, it joins the last section, an empty one
  isn't saved, and one with a number but no name asks for a name (BO, KI-219). Without a number of guests every line counted per guest or
  per table asks for the number, and a line whose price the offers give for another thing than its name or note says asks about the
  price (KI-271 parts 1 and 3). Replayed on the 17 budgets of DV-414: the German "Flowers" at the bouquet's 80 with the note
  "Tischgesteck" asks; in the budget without guests the vegetarian menu and the table pieces ask (the dinner asked before); nothing else.
  Misspelt names (part 2) stay. Card check DV-432.
- **Brand kit:** a tile only where it shows the mark at least 1.5 times as clearly as the background (KI-272; the pale mark of DV-413 is
  at 1.75 on cream and 2.01 on white, so no tile now). The card's PNG says 300 dpi, and a tagline under 6 pt on it gets a note (KI-273;
  with the built-in font from about 40 letters, 2.9 pt at 80). Google's Inter files (`Inter_18pt-Bold.ttf` …) are found, and the fonts
  README says that fonts are read at start (KI-274). Card check DV-431.
- **Clothes Designer:** at the try-on, when a dress is designed, one sentence says that its length is approximate (KI-275, still open).

**Tests:** the ten affected files, 1,174 passed (the card hidden). The full suite runs after part 2.

## 2026-12-18 — Machine 3: the owner's answers of 2026-12-18, part 2: "Keep this" (branch `bugfix-dec18`)

Part 1 went to `main` after the coordinator's review (`6ff63a4`, with four changes from the review: the fallback for a fill mode without
its own `depth` stays 0.75, the rows name 0.65, DV-431 looks at every kit file, KI-271 says that lines in pieces per guest aren't asked
about). Part 2 in mock mode, in the same worktree.

- **"Keep this"** (CG, KI-270): a green brush on the Furnish page (the shared `mask_brush.js`, which now takes a colour), under one sentence:
  fitted kitchen units, radiators and everything else in the lower part of the picture are painted anew unless brushed. What is brushed
  goes with the request as `keep` and is taken out of the band in `staging.write_band_mask`, so it stays the photo. Refused with a 422: a
  brush over 98 % of the band or more (nothing left to furnish), and a brush on Restyle or Exterior. The job's meta says how much of the
  band is kept. Without a brush nothing changes. `scripts/test_staging.py furnish` takes `--keep MASK` or `--keep-box L,T,R,B`.
  Card check DV-433: the test kitchen with a box over its lower units (`0,0.45,0.29,0.88`), three seeds, with and without.

**Tests:** 4,030 passed, 4 skipped, none failed (the full suite on `70019bd`, the card hidden, 11 min 20 s). 26 more than on 2026-12-17:
the new tests of both parts.

## 2026-12-18 — Machine 3: the card checks of part 1 (DV-430 to DV-432); `docs/VRAM_MEASURED.md` begun

Ran on commit `6ff63a4`, with the app in real mode (`vlm`, `embeddings`, `whisper`, `comfy`, `structure`), one app per tool.

| Job | Time | Peak VRAM (card) | Peak RAM |
|---|--:|--:|--:|
| 12 Furnish pictures at the default and one restyle (DV-430) | 1,849 s | 12.45 GB | 17.0 GB |
| Six kits, the long tagline on the page (DV-431) | 47 s | – | 2.2 GB |
| Six budgets and the page (DV-432) | 179 s | 7.21 GB | 6.1 GB |

- **DV-430 passes: Furnish at `depth` 0.65.** Every job's meta says 0.65 (the restyle keeps 0.50). Each picture is within 1.0/255 of
  DV-420's at slider 0.6, same room and seed, so the new default is what DV-420 recommended: 1 of 12 clearly broken (the sunlit sofa of
  the bright living room, as before at 0.6), small faults in three. The living room's floor line, read on a pixel ruler, is at 548, 526
  and 483 px against 547, 530 and 482 at the old default. The restyle is the same picture as group 11's.
- **DV-431 passes, but for the printer.** The business card is 300 dpi, 3.5 × 2 inches. An 80-letter tagline gets the note that it is
  2.9 pt high, a short one none. The pale mark stands on the cream card without a tile; the navy marks keep their tile on the dark logo.
  ImageMagick isn't on machine 3, so the PNG's `pHYs` chunk was read with Python.
- **DV-432 partly.** The page is right (the sentences, a number typed in, "Add a line" in the total at once and kept after saving), and so
  are the plans with 40 guests. But without guests the table pieces came back with the unit piece in two of three plans (×100 "Assuming
  100 tables", ×10) and asked nothing: KI-271's gap for lines in pieces hits them too (KI-271 updated). The price sentence never came up.
- **`docs/VRAM_MEASURED.md` begun** (Task 8.4), paused for these checks. `g17_jobs.py` measures, one job at a time from an empty card,
  every job that has no number of its own; 14 of about 30 are done (the nine staging jobs, the caption, chat, a question about a picture,
  a translation, an essay). Found on the way: the meter's estimate is more than 1 GB below the card for inpaint, outpaint, try-on, replace
  background, remove background and Enhance with AI detail (13.8–14.5 GB against 11.0–12.0; 12.9 against 4.9), and for the look-around
  tour (14.83 against 4.9). To be recorded with the page.

New tools in `~/bringup_inputs/dv_checks/tools/`: `g17_jobs.py`, `g18_furnish.py`, `g18_kits.py`, `g18_budget.py`, `g18_chain.sh`,
`g18_sheet.py`, `ruler_sheet.py`, `kit_sheet.py`, `floor_line.py` (tried and not used: furniture edges outweigh the skirting). Results in
`run_g17_vram`, `run_g18_furnish`, `run_g18_kits`, `run_g18_budget`.

## 2026-12-18 — Machine 3: budget lines in pieces ask about the guests too (KI-271, after DV-432; branch `bugfix-ki271-pieces`)

DV-432 found that without a number of guests the model wrote the table pieces as 100 or 10 "pieces" (the florist's "28 euros each"),
and such lines asked nothing. The coordinator passed on the follow-up (the owner's answer CH). In mock mode, in a worktree.

- Without a number of guests, every line with no other question asks when it is counted per guest or per table (as before) or is more
  than one in any other unit, but for people paid by the hour and a price for the whole. The page's sentence for these names neither
  guests nor tables, since they may be two photographers: "Nobody said how many guests come, and this number may depend on it. Please
  check it." Replayed on DV-432's three plans (`run_g18_budget/results/noguests_*.json`): the table pieces at 100 and 10 now ask; the
  bouquets (1), the arch and the waiters don't. A quantity written as text ("100") isn't asked about. Card check DV-434 (~5 min).

**Tests:** 4,031 passed, 4 skipped, none failed (the full suite on `354ec73`, the same code as `acece3e` before the rebase onto the
card results, the card hidden, 11 min 29 s).

## 2026-12-18 — Machine 3: the card checks of part 2 and the follow-up (DV-433, DV-434)

DV-433 ran on `68d5ddf` through `scripts/test_staging.py` (one process and ComfyUI per picture) and on the page; DV-434 on `c934c84`.

| Job | Time | Peak VRAM (card) | Peak RAM |
|---|--:|--:|--:|
| Seven Furnish pictures: the kitchen with and without "Keep this", three seeds; the radiator (DV-433) | 179–195 s each | 12.35 GB | 9.4 GB |
| "Keep this" brushed by hand on the page, then Restyle (DV-433) | 223 s | 11.13 GB | 9.4 GB |
| Three budgets without guests and the page (DV-434) | 100 s | 7.21 GB | 3.5 GB |

- **DV-433 passes.** In the brushed box the picture is the photo, 0.9 to 1.7/255 from it, where without the brush it is 20 to 41 away
  and the units, worktop and tap are new each time. Outside the box a full set of furniture and no line along its edge; the radiator
  stays. The kitchen box keeps 23 % of the band (its own size; the row guessed a third). Brushed by hand on the page (28 % kept) the result
  is the same, and Restyle's request has no `keep`. One broken piece in seed 20261210 (a glass table top on one post, KI-262's kind).
  The first page run went wrong in the tool (it took the furnish request for Restyle's and cancelled it); `run_g19_page_try1` keeps it.
- **DV-434 passes.** Without guests the table pieces ask in pieces (× 100) as per table; single things and the waiters don't; typing a
  number removes the sentence. A table piece the model counted once (× 1 in pieces, "for each table") doesn't ask, being one piece.

New tools in `~/bringup_inputs/dv_checks/tools/`: `g19_chain.sh`, `g19_sheet.py`, `g19_page.py`, `g20_budget.py`, `g20_chain.sh`. Results in
`run_g19_keep` (sheet), `run_g19_page`, `run_g20_budget`.

## 2026-12-18 — The coordinator's look at the card results of the owner's answers; KI-400; questions CK to CM

All four answers of the morning are on `main` and passed on the card (DV-430, DV-431, DV-433, DV-434; DV-432 partly, mended by
DV-434). The coordinator looked at the sheets (`run_g18_furnish/sheet_rooms.png`, `run_g18_kits/sheet.png`, `run_g19_keep/sheet.png`):
they show what the rows say. On the kit sheet, the row with the 80-letter tagline has a small name in the horizontal logos. Measured in mock
mode: `logo_horizontal.png` is 3,050 × 360 px with that tagline and 1,528 × 360 with "Coffee for early birds", since `lockup_horizontal`
gives its text no width limit. Recorded as **KI-400** (low) and put to the owner as question CK, with CL (the next work for the bug-fix
session) and CM (how long machine 3 stays).

## 2026-12-18 — Machine 3: `docs/VRAM_MEASURED.md` written (the rest of Task 8.4); KI-350

`g17_jobs.py` measured the jobs that had no number of their own, one at a time from an empty card (Release VRAM, wait under
0.9 GB, one job; the card every 0.2 s), on `3305ec5`. The staging, picture and text jobs ran in the morning (`run_g17_vram`,
stopped for the card checks), the rest now:

| Run | Jobs | Time | Peak VRAM (card) | Peak RAM |
|---|---|--:|--:|--:|
| `run_g17_vram2` | a novel, audio (4), video (2), Atelier (10) | 1,444 s | 15.94 GB | 20.7 GB |
| `run_g17_vram3` | the Knowledge Base with a text PDF, the Brand Designer's concept | 36 s | 7.21 GB | 4.1 GB |
| `run_g17_vram4` | the Knowledge Base with a picture | 27 s | 7.26 GB | 4.9 GB |

- **Every job fits.** The highest job is 15.94 GB (the four logos, and a Clothes Designer design), the highest RAM 20.7 GB (the
  Clothes Designer's try-on). A text document goes into the Knowledge Base without the card (9 s); a picture takes the chat
  model (7.26 GB). Every picture, sound and text was looked at: nothing broken (`run_g17_vram/sheet.png`,
  `run_g17_vram2/sheet.png`).
- **KI-350 (low): the model estimates are off.** In 27 of the page's 61 jobs the card goes more than 1 GB above the Model
  Manager's estimate: the chat model 7.2–7.8 GB against 6.05, the Fill model up to 14.83 against 11.0, Remove background 4.09
  against 1.0, among others. Nothing decides on these numbers (the bar reads the card, and models unload by product), so
  they only show in Atelier's "Loaded models" line, the log and the meta.
- Two first tries failed in the tool, not the app: the Knowledge Base refuses `.md` (415), and "warm" is no Brand Designer
  mood (422). `g17_jobs.py` now sends a PDF (`KB_DOC` picks another file) and the moods "modern" and "handmade".
- The page brings the numbers together: §2 every job (from `run_g6_modes`, `run_g9_enhance`, the `g17` runs and earlier
  entries, each named), §3 the forced fallbacks, §4 loading and switching, §5 the estimates, §6 how to measure again on the
  owner's PC.

## 2026-12-18 — The second archive of the test inputs (CJ)

After the memory report (`c3a7952`), every file in `~/bringup_inputs` that is newer than the first archive went into
`~/Desktop/Downloads/bringup_inputs_2026-12-18_part2.tar`: 408 files, 100,505,600 bytes (SHA-256
`1a4fb529a84875c98ed559cccc506469624df1fa3bf05db80e43d8d8fe992af0`, also in the `.sha256` beside it). Mostly the runs of today:
`run_g18_kits` (76), `run_g19_keep` (57), `run_g17_vram2` (57), `run_g17_vram` (37), `run_g18_furnish` (25), `run_g18_budget` (21), the
tools (20). On the PC unpack the first archive, then this one over it: `tar -xf bringup_inputs_2026-12-18_part2.tar -C ~`. A file deleted
on machine 3 since the first archive stays in the copy. A last part follows the acceptance suite's run on the card (CM).
The coordinator also checked KI-350's claim that no decision reads the model estimates: in the code they appear only in log lines,
the status line and a job's meta (`model_manager.py` `_status_locked`, the `est peak VRAM` log lines of sketch and Place furniture).

## 2026-12-18 — Machine 3: a long tagline on two lines in the horizontal logos (KI-400; branch `bugfix-ki400-tagline`)

The owner's answer CK, passed on by the coordinator. In mock mode, in a worktree.

- `lockup_horizontal` gives `text_block` a width at which the tagline wraps: three times the logo's height (`LOCKUP_TAGLINE_WRAP`,
  1,080 px), or the name's width if that is more. A wider tagline goes on two lines at its own size, split where the longer line is
  shortest; the name keeps its size. Three times the height was chosen so a tagline wraps only once it is clearly wider than a short
  name: with the built-in fonts from about 35 letters (30 in the monospace one), which leaves "Coffee for early birds" and most
  taglines on one line. With the 80-letter tagline `logo_horizontal.png` is 1,777 × 360 px instead of 3,002, `_light`/`_dark`
  2,415 × 998 instead of 4,082 × 1,440. The files of a short tagline, and the business card with any tagline, are the same byte for
  byte as before (all 22 files of both kits compared).
- The brand sheet's line under the name, set at 40 px without a width limit, was cut off at the sheet's edge from about 70 letters
  (the sheet is 1,600 px wide). It goes on two lines too; one long word is set smaller instead.
- Card check DV-435 (~10 min): one kit with the long tagline and one with a short one, looked at.

**Tests:** 4,033 passed, 4 skipped, 1 failed (the full suite on `0c3b1b1`, the same code as `b86d357` after the rebase onto main, the card hidden, 11 min 32 s). The
failure was P0-13 in `test_verify_phase0.py`, which reads the real card: another job held 7.09 GB at that moment. Run again with the
card idle, `test_verify_phase0.py` passed 8 of 8. The brand designer's and the other kit tests: 244 passed.

## 2026-12-18 — The coordinator's state, for a restart

Main at `356ad8e`. Done today: the owner's answers AC to CM, built, reviewed and checked on the card (DV-430 to DV-434); the memory report
(`c3a7952`); two archives of `~/bringup_inputs` in `~/Desktop/Downloads/`. DV-435 (the two-line tagline on the card) passed at `58ca34b`.
Under way: the acceptance suite (9.1, bug-fix session, plan and conditions in `PROJECT_STATUS.md` §6 item 3). Waiting for the coordinator:
the review of the acceptance suite's branch, then sending its card run (DV row from the bug-fix session) to the hardware session, then the
last archive (`find ~/bringup_inputs -type f -newer ~/Desktop/Downloads/bringup_inputs_2026-12-18_part2.tar`). Not yet offered to the
owner for deletion: the bug-fix session's scratch files (`/tmp/claude-1000/s/740299525464/scratchpad/`, 656 KB: helper scripts, sheets,
suite logs) and the coordinator's own review clone (`/tmp/claude-1000/s/544810214372/scratchpad/`, 93 MB). The coordinator's review clone
is rebuilt for each review with `git clone ~/Documents/OfflineAI` and `git checkout <branch>`.

## 2026-12-18 — Machine 3: long taglines on two lines on the card (DV-435, KI-400)

Run on `e87ee22` (the fix is `b86d357`) through the HTTP API, then the Brand Kit page; no card, 40 s, 2.3 GB of RAM.

- **DV-435 passes.** With DV-431's 80-letter tagline the horizontal logos have it on two lines of about equal length, each line
  as high as the short tagline (62 px), the name as large (176 px); `logo_horizontal.png` is 1,782 × 360 px (was 3,123), `_light`
  and `_dark` 2,422 × 1,000 (were 4,247 × 1,484). The text now fills the 360 px logo from row 3 to row 348, so a name with accented
  capitals was tried too ("Ébène Ålund"): it fits, nothing in row 0. The brand sheet's line under the name is on two lines inside
  the sheet; the navy mark's dark logo keeps its tile. The short tagline's kit and the long one's business card are DV-431's byte
  for byte.
- The stacked logo, not part of the fix, keeps the long tagline on one line, shrunk to the logo's width, as in DV-431.

New tools: `g21_kits.py`, `g21_accent.py`. Results in `run_g21_kits` (sheets `sheet_logos.png`, `sheet_brand.png`) and `run_g21_accent`.

## 2026-12-18 — Machine 3: the acceptance suite (Task 9.1; branch `bugfix-acceptance`)

The owner's answer CL, passed on by the coordinator with three conditions: the run never touches the owner's data, the
offline check has a rehearsal mode for machine 3, and nothing in it goes online. In mock mode, in a worktree.

- `scripts/acceptance.py` runs, one step at a time:
  - A-01 offline: reads the routing table, so nothing is contacted; `--allow-network` makes a route a SKIP;
  - A-02 nothing else on the card or the ports; the run stops there if something is;
  - **a tour of the six products in one real server.** Each page opens without loading a model and does one task.
    Afterwards only its own models are loaded, and leaving it wipes its session files and unloads it. Then Release VRAM,
    and a restart that must remove a Knowledge Base document and the session files (the coordinator first thought the
    Knowledge Base should survive a restart; the design says it is wiped on start and stop, and P0-14 checks that);
  - `verify_phase0` to `7`, each in its own process, every check line into the report;
  - the owner's LoRA store unchanged, the run's own files deleted from ComfyUI's input and output, and the card read
    every second, never at 16 GB or more.
- Every process gets its own Knowledge Base store, session folder (with the picture results), training-runs folder and
  temp folder under `acceptance_runs/<date_time>/data/`, and its own LoRA store in mock mode. Real ComfyUI reads only the
  real LoRA store, so there the run only reads it.
- The report, `acceptance_runs/<date_time>/acceptance_report.md`, has each step's time and peak, every check, and the
  detail of failures. It shows no home folder, since it may be committed at sign-off. Beside it: the scripts' whole
  output, and their saved texts and pictures (`outputs/`).
- `docs/ACCEPTANCE.md`: how to run it and read it, which data it keeps apart, the input files
  (`scripts/acceptance_inputs.example.json`), and the checklist by hand, product by product, about 3 h 50 min.
- **In mock mode the whole run passes in about a minute:** A-01 SKIP (machine 3 has a network), A-02 PASS, T-01 to T-09
  PASS, P0 14/14, P1 13/13, P2 20/20, P3 17 + 1 skipped, P5 13/13, P6 9/9, P7 10/10, E-01 PASS. The first mock run failed
  E-01 because it watched the run's own LoRA store, where phase 2 puts its test LoRA. It now watches the owner's.
- Card run: DV-436 (~2 h 15 min, nothing else on the card).

**Tests:** 4,058 passed, 4 skipped, none failed (the full suite on `4971325`, the same code as `95bc4b9` after the rebase onto main, the card hidden, 11 min 26 s); 24 of them are new
in `tests/test_acceptance.py`, including a mock run of the tour and phase 0.

## 2026-12-18 — The coordinator's review of the acceptance suite; KI-401; the coordinator's state

The coordinator read all of `scripts/acceptance.py` (`1c29375`). In a clone: the 24 tests pass; a rehearsal in mock mode
(`--allow-network --only tour,0`) passes T-01 to T-09 and P0 (14 of 14) in about 20 s; the strict mode refuses at A-01 on machine 3, as
it should; wrong `--only` and `--inputs` give clear errors; the report shows no home folder. Every `OFFLINE_AI_*_DIR` the suite sets is
read by `config.py`, and `verify_phase2.py` never writes the LoRA store, so the owner's store is only read. One gap for the final machine,
not for machine 3: **KI-401**, the suite assumes that nothing else uses the card, and a desktop on the same card would stop it at A-02.

State: main at `1c29375` plus this entry. Under way: DV-436, the suite's real run on machine 3's card (hardware session, about 2 h 15 min).
Next for the bug-fix session, after its restart: KI-401, then `TROUBLESHOOTING.md` and `LICENSES.md`. After DV-436 the coordinator makes the
last archive of `~/bringup_inputs` (files newer than `~/Desktop/Downloads/bringup_inputs_2026-12-18_part2.tar`). Not yet approved for
deletion: `/tmp/claude-1000/s/740299525464/scratchpad/` (the bug-fix session's helpers, logs and mock acceptance runs, 8.9 MB) and
`/tmp/claude-1000/s/544810214372/scratchpad/` (the coordinator's review clone and mock runs, about 100 MB).

## 2026-12-18 — Machine 3: the acceptance suite on the card (DV-436); KI-351

Run on `a86c696`: `OFFLINE_AI_EXECUTION_MODE=real env/bin/python scripts/acceptance.py --allow-network --inputs <copy>`, the
inputs file pointing at the files of the group runs (the synthetic faces, the staging photos, the openly licensed interview clip
as the face swap's target), under `scripts/bringup/measure.sh` and the network watcher. Nothing else on the card or the ports.

| Run | Result | Wall | Peak VRAM | Peak RAM |
|---|---|---|---|---|
| `scripts/acceptance.py`, real | **PASS**, A-01 SKIP | 6,215 s | 15.93 GB (15,933 MiB, read every second by the suite) | 21.0 GB |

- **DV-436 passes.** A-01 SKIP ("network present"), A-02 PASS. T-01 to T-09 PASS: each task 1 to 108 s, afterwards only its own
  model resident, Release VRAM leaves 0.41 GiB, the restart removes the document and both session files. The verify scripts as
  in their last real runs: P0 14 of 14 (89 s), P1 13 of 13 (460 s), P2 20 of 20 (1,705 s), P3 16 and 2 SKIP (P3-08, P3-15;
  1,854 s), P5 13 of 13 (157 s), P6 9 of 9 (1,216 s), P7 10 of 10 (589 s). E-01 PASS (the 3 LoRAs). E-02 PASS with nothing to
  delete: the app removes its own files, and ComfyUI's input and output folders hold only their two placeholders. E-03 PASS.
- In all 1 h 44 min, not 2 h 15 min: `docs/ACCEPTANCE.md` §3 now has this run's times. No outbound connection from any of the 413
  processes watched. No warning or error in the logs but KI-198's retry (an XTTS sentence too long, made again).
- The 56 pictures and clips in `outputs/` looked at: right, and the same as the 2026-12-15 runs. Phase 2's flat stand-ins as then
  (the cut-out fully transparent, the 256 px red square, face restore unchanged, try-on not carrying the flat garment); the fox,
  the sketch's and the LoRA's rooms, the lighthouse and the synthetic face swap right. Phase 3: structure maps (the cached ones
  byte for byte), furnish, restyle, the exterior, the yellow armchair placed and kept in all three angles, the touch-up, the
  2× upscale, the overlay, three pan-and-zoom clips. Phase 7: the swapped face held through the clip, the upscale at 1,280 × 736,
  six distinct looks; the anime redraw changes the face a little from keyframe to keyframe, as on 2026-12-15.
- **KI-351** (new, low): the suite and the app's meter count GiB, and each 16 GB check fails only above 16.0 GiB, which is more
  than the card holds (16,380 MiB), so E-03 and the seven scripts' budget checks can't fail on a 16 GB card; the report's "15.56 GB"
  is 15.93 GB in this log's units. To be fixed with KI-401's change to E-03, after a choice of line.

New tool: `g22_sheet.py` (contact sheets, three frames from each clip). Results in `run_g22_accept` (`sheet_phase2.png`,
`sheet_phase3.png`, `sheet_video_a.png`, `sheet_video_b.png`, `sheet_anime_compare.png`); the report and logs in
`acceptance_runs/2026-12-18_032307/` on machine 3 (not committed).

### 2026-12-18 — The coordinator: DV-436 looked at, the last archive

- **DV-436 (the acceptance suite on machine 3's card), pushed in f81b1e6:** the coordinator read the DV-436 row and KI-351, looked at two
  of the four sheets in `~/bringup_inputs/dv_checks/run_g22_accept/` (phase 3's rooms and the videos: right, as on 2026-12-15) and
  checked KI-351's claim: `nvidia-smi` gives the card 16,380 MiB, `scripts/acceptance.py` divides MiB by 1,024 and `backend/resource_monitor.py`
  bytes by 1024³, against `VRAM_BUDGET_GB = 16.0`, so the 16 GB checks can't fail on this card. The counts match the ledgers:
  393 rows (226 pass, 77 partly, 2 failed, 8 pending, 9 not in 1.0, 71 retired); 27 open issues (2 high, 7 medium, 18 low).
  No personal data in the push.
- **The last archive:** `~/Desktop/Downloads/bringup_inputs_2026-12-18_part3.tar`, 47,257,600 bytes, 168 files: the 99 files of
  `~/bringup_inputs` newer than part 2 (`find -newer`, `tar -T`) and the 69 files of `acceptance_runs/2026-12-18_032307/` (the
  report, the logs, `outputs/`; not in git). SHA-256 `346bfeb695967ad62a76acbc74067d5b7451afe15aa8106f0fd194a143d547b6`, in the
  `.sha256` beside it. Unpack after parts 1 and 2; move `acceptance_runs/` into the repository folder.
- **Next:** the bug-fix session, after its restart: KI-401 and KI-351 together (the suite's card checks), then `docs/TROUBLESHOOTING.md`
  and `docs/LICENSES.md` (CL). Machine 3 stays until the owner has the three parts (CM).

## 2026-12-18 — Machine 3: the acceptance suite's memory step (KI-351, KI-401; branch `bugfix-acceptance-memory`)

The owner's answer CN, passed on by the coordinator with KI-401. In mock mode, in a worktree.

- **An out-of-memory error fails the step it happens in.** Each step reads only what it added to its own log (the tour
  server's, the verify script's, phase 0's own server's) and to ComfyUI's and llama-server's logs, and looks for what CUDA,
  PyTorch, ComfyUI and llama.cpp print (`out of memory`, `OutOfMemoryError`, `CUBLAS_STATUS_ALLOC_FAILED`, `Got an OOM`).
  Phase 3's forced fallback writes two such lines in mock mode, marked SIMULATED; those don't count. llama-server's log on
  machine 3 holds three real ones from the bring-up (`cudaMalloc failed: out of memory`), which the pattern finds. DV-436's
  run added none, and ComfyUI's log has none at all.
- **The card is counted as the documents count it**, MiB ÷ 1,000, and the report says so under its table. E-03 is now "No
  job ran out of the card's memory": it names the steps that ran out, and gives the highest reading and its step, the run's
  own share above the level at the start (KI-401), and what was left of the card's total. Within 250 MiB of the total it
  warns, without failing; the verdict line names the warning. On DV-436's numbers: 15.93 GB in P6, 447 MiB left, no warning.
- **KI-401:** `--idle-card-gb` sets A-02's limit, and `docs/ACCEPTANCE.md` §1 says to log out of the desktop and run from a
  text console.
- The seven verify scripts' "within the 16GB budget" checks stay as they are: what can fail in them is the estimates, which
  is still right; their meter part can't fail on a card, and E-03 now judges the card (KI-351 has the reasons).
- Tests: 8 new in `tests/test_acceptance.py` (32 there); the full suite 4,066 passed, 4 skipped, none failed (11 min 25 s).
  The whole acceptance suite in mock mode passes, E-03 a SKIP. DV-437 for the card: `--only tour,6`, about 25 minutes.

## 2026-12-18 — Machine 3: `docs/TROUBLESHOOTING.md` and `docs/LICENSES.md` (part of Task 9.3; branch `bugfix-handover-docs`)

The owner's answer CL, passed on by the coordinator. Documents only; no code changed.

- **`docs/TROUBLESHOOTING.md`:** the problems met while the app was built and set up, each with what you see, why, and
  what to do. Sources are `docs/KNOWN_ISSUES.md` and `docs/INSTALL_LINUX.md`. Sections: where to look first (the logs,
  `nvidia-smi`, the two ways of counting the card's memory); starting; the card and its driver; out of memory (each
  fallback the app takes by itself, and when to act); the chat model and llama.cpp's tested commit; ComfyUI and its node
  packs; downloads and the gated FLUX repositories; Audio Studio; Video Studio and training; the acceptance suite and the
  tests. The app's messages are quoted from the code.
- **`docs/LICENSES.md`:** built from the licence recorded for each entry of the two download scripts, the licence files of
  the engines and node packs installed on machine 3, and the package information of the three Python environments.
  - **Non-commercial or restricted** (section 1): the FLUX.1-dev family with its ControlNets and IP-Adapter, the CatVTON
    LoRA, the interior style LoRA, InSwapper and buffalo_l, CodeFormer's face parser, Depth-Anything-V2-Large, the
    OpenPose weights and XTTS-v2. Each row says which features use the part, and what commercial use would need.
  - **Conditions on passing them on** (section 2): ComfyUI and five node packs under the GPL. ultralytics (which ReActor
    loads) and albumentationsx under the AGPL. coqui-tts under the MPL; LGPL and NVIDIA licences in the venvs.
  - Also: the permissive models, the fonts, and the Virtual Staging disclosure note of Appendix C.
  - Found on the way: the repository has no licence file, so others may read the code but not reuse it. That is the
    owner's choice; nothing changed.
- `README.md`, `docs/README.md`, `PROJECT_STATUS.md` (Task 9.3 and §6), `dev_phases/PHASE_9_FINAL_ACCEPTANCE.md` and
  CL in `OWNER_DECISIONS.md` point to the two documents. Still to do in 9.3: `scripts/export_product.py` and the check
  of the product READMEs against the code.
- The full test suite: 4,066 passed, 4 skipped, none failed.

## 2026-12-18 — Machine 3: the acceptance suite's memory step on the card (DV-437, KI-351, KI-401)

Run on `7d379db`: `OFFLINE_AI_EXECUTION_MODE=real env/bin/python scripts/acceptance.py --allow-network --only tour,6`, with
DV-436's `--inputs` file so that P6-03's speaking practice runs as then, under `measure.sh` and the network watcher.

| Run | Result | Wall | Peak VRAM | Peak RAM |
|---|---|---|---|---|
| `scripts/acceptance.py --only tour,6`, real | **PASS**, no warning, A-01 SKIP | 1,677 s | 15.93 GB | 13.4 GB |

- **DV-437 passes.** The Card line reads "16,380 MiB (16.38 GB)", A-02 "the limit is 1.00 GB", the table has its unit line
  (MiB ÷ 1,000). T-01 to T-09 and P6 (9 of 9) pass as in DV-436, the peaks now DV-436's × 1.024 (P6 15.93 GB), but T-03's
  picture at 12.74 GB, not 11.94 (FLUX's dynamic VRAM takes what is free). E-03, "No job ran out of the card's memory": no
  out-of-memory error in the steps' or the engines' logs, the highest reading 15,929 MiB in P6, the run's own share the same,
  451 MiB left, so no warning (it comes within 250 MiB). The logs have no out-of-memory line (only the config's words "Q4_K_M OOM
  fallback") and DV-436's two harmless warnings. P6 took 1,483 s (DV-436: 1,216 s; earlier runs 1,329 to 1,468 s).

Results in `run_g23_tour`; the report in `acceptance_runs/2026-12-18_062356/` on machine 3 (not committed).

### 2026-12-18 — The coordinator: two reviews, DV-437 looked at, a fourth archive part

- **Reviewed and pushed:** `bugfix-acceptance-memory` (KI-351 and KI-401 as the owner chose in CN; 57a9e62, 7d379db) after a
  rebase onto CO, and `bugfix-handover-docs` (`docs/TROUBLESHOOTING.md`, `docs/LICENSES.md`; 81dafdd, 366c60f) as written. Checked:
  the out-of-memory pattern on odd lines (ComfyUI's tiled-VAE retry matches, so do the app's caught Q5_K_S → Q4_K_M fallbacks:
  put to the owner as CP), ComfyUI's whole log on machine 3 (no out-of-memory line), the licence rows against both downloaders,
  and the quoted messages, commands and sizes of TROUBLESHOOTING.md against the code and `INSTALL_LINUX.md`.
- **DV-437 (2423cb5):** the row and the counts read; 394 rows (227 pass, 77 partly, 2 failed, 8 pending, 9 not in 1.0, 71 retired),
  25 open issues. No personal data in the push.
- **A fourth archive part,** so that DV-437's run isn't lost with machine 3: `~/Desktop/Downloads/bringup_inputs_2026-12-18_part4.tar`,
  112,640 bytes, 9 files (the 6 of `~/bringup_inputs` newer than part 3, and `acceptance_runs/2026-12-18_062356/`). SHA-256
  `484d8ae0d22315fb3ae18c55da7417ef3d4542fd4ed0392a3f52e921ca78f694`, in the `.sha256` beside it.
- **Open with the owner:** CP (a recovered out-of-memory: fail or warn), CQ (a licence file for the repository), CR (the bug-fix
  session's next work: the rest of 9.3, then the size audit 9.2, then the 77 partly passed rows).

## 2026-12-18 — Machine 3: a recovered out-of-memory is a warning (the owner's answer CP; branch `bugfix-oom-warning`)

The owner's answer CP, passed on by the coordinator. In mock mode, in a worktree; no card run needed, as the logic is the
same in both modes.

- `scripts/acceptance.py` (`note_oom`): an out-of-memory line in a step whose own checks passed is now a **warning**:
  ComfyUI or the app recovered (ComfyUI's tiled VAE retry, the app's Q4_K_M fallback), so the result is right but the
  card was short of memory. The lines stay in the report under the step, the verdict line names the step, the console
  prints the warning, and the exit code stays 0. It stays a **failure** when the step's checks failed or the step
  crashed.
- E-03 names both kinds: "out of memory in …, which failed" (E-03 fails) and "out of memory in …, whose checks passed"
  (a warning).
- `docs/ACCEPTANCE.md` (E-03's row) and `docs/TROUBLESHOOTING.md` (section 4, the acceptance suite's row) say the same.
- Tests: `tests/test_acceptance.py`, 34 (2 new, 3 changed). A verify script whose checks passed with ComfyUI's tiled VAE
  line in its log passes with a warning; one whose check failed with an out-of-memory line fails. A tour step that
  recovered warns, and one that crashed fails. E-03 with one of each fails and warns, and the report of a recovered step
  shows "PASS (warning)" and its lines.
- The full test suite: 4,068 passed, 4 skipped, none failed.

## 2026-12-18 — Task 9.3: `scripts/export_product.py` and the product READMEs checked against the code (the owner's answer CR; branch `bugfix-export-product`)

No card needed: the export reads the repository and writes one zip.

- **`scripts/export_product.py <product>`** (`--list` names the 11: the six products, Virtual Staging, and the
  Atelier's four modules) writes `exports/<product>_<date>_<commit>.zip` (gitignored; `--out DIR` elsewhere). It is
  a plain zip, not encrypted (CC). It holds the product's committed folder and its page with the page's own scripts,
  at their paths in the repository, plus `MANIFEST.md` and `manifest.json`. A mode or module comes with the page it is
  part of, so Virtual Staging brings Image Studio's page whole. The manifest is made from the code, not written by
  hand. It lists:
  - every file with its size and SHA-256;
  - the API routes the app serves from the product's modules, read from `backend.main.app`. A router included in
    another one keeps its own object in FastAPI 0.165, so the prefixes are added up along the way; that is how the
    Knowledge Base's `/api/kb/add` and `/api/kb/file/...` get their prefix;
  - the shared backend modules it imports and the shell files its page loads, both from the same commit;
  - the `MODEL_TABLE` keys its code names, with VRAM and licences from the two downloaders, and whether a key is an
    optional pack. A model of two repositories (Higgs Audio's model and tokenizer) is matched repository by
    repository;
  - the ComfyUI files its recipes and settings name. A controlnet_aux preprocessor counts as its checkpoints, so
    Depth-Anything-V2's CC-BY-NC-4.0 shows;
  - the node packs, from `docs/COMFYUI_CUSTOM_NODES.md`;
  - the engines, with their sections in `INSTALL_LINUX.md`;
  - everything non-commercial or restricted;
  - the other products whose recipes it runs through shared modules. Virtual Staging, Video Studio and Clothes
    Designer run Image Studio's.

  A page script that isn't committed stops the export (exit 2). All 11 exported: 11 to 68 files each (40 to 784 KB),
  with no caches.
- **The READMEs**, 18 of them under `backend/products/` and `backend/knowledge_base/`, were checked by a script
  against the code. Every `/api/` path they name is served, and every route of a product is named in its README.
  Every recipe a workflows README names exists, and every recipe is named; the missing ones it names were removed
  on purpose and say so. The `config` names, `OFFLINE_AI_*` variables and file names they cite exist. The numbers
  next to a setting's name match its value. The issues they cite as still happening are open. One gap: nine READMEs
  didn't name the `MODEL_TABLE` keys their code loads (Text Hub, Image Studio, Virtual Staging, the Atelier and its
  four modules, the Knowledge Base), so each now has a short "Models" section. Audio and Video Studio already named
  theirs.
- `01_PROJECT_DESIGN.md` "Project Folder Structure" names the command for handing over a product, and its tree
  lists `acceptance.py`, `export_product.py` and the Phase 9 documents written so far.
- Tests: `tests/test_export_product.py`, 19 new. They check:
  - every product's files are committed, and every script a product page loads is in an export;
  - every engine is described;
  - Virtual Staging's zip holds exactly its committed files under one folder, with checksums that match;
  - its manifest gives its routes, shared modules, models, preprocessor checkpoints, node packs and licences, and
    names Image Studio for the recipes it shares;
  - a product without recipes has no ComfyUI section;
  - licence names merge, and two-repository models get their licence;
  - `--list`, an unknown product, a file not committed and an `--out` folder that can't be written behave as
    described (exit 0 or 2);
  - an export changes nothing in the repository;
  - every product README names every model key its code loads, and every `/api/` path a README names is served.
- The full test suite: 4,086 passed, 4 skipped, none failed (11 min 28 s). After the review, an `--out` folder that
  can't be written exits 2 with a message, not a traceback (1 test; the file's 19 pass).

## 2026-12-18 — Task 9.2: the size audit, a report only (the owner's answer CR; branch `bugfix-size-audit`)

Machine 3's install (`~/Documents/OfflineAI`, its checkout at `5688052`) was measured by the new `scripts/size_audit.py`, which
reads sizes and deletes nothing. The coordinator's rule replaces the task's "apply the safe prunes": whatever goes,
the owner picks it from `docs/SIZE_REPORT.md` §4, and DV-438 checks the app afterwards.

- **The script.** It walks the install and counts each file once. A cache blob counts under the model whose snapshot
  links to it, and a link that leaves the install counts where it stands. It ties each model file to its downloader
  entry and to its `MODEL_TABLE` job:
  - the job comes from the table's files; failing that, from the Flux base of the recipes that load the file; and
    failing that, from the downloader's group;
  - it notes what names each file: `MODEL_TABLE`, a recipe, the code, a preprocessor named in the settings, or the
    node pack that loads it by its own folder.

  It flags model files no downloader lists, the same weights twice (size, first and last MiB), cache blobs no model
  uses, a second format in a snapshot, libraries several Pythons share, folders only a build uses, test folders,
  runtime data, logs, home-folder caches, and the login (named, never opened). It ends with what could go, with sizes.
  About 15 s on machine 3.
- **Results** (GB = 10⁹ bytes):
  - the install is 132.4 GB;
  - the lean core is 65.5 GB against the 40–55 GB target, so it misses by 10.5 GB;
  - the full suite is 154.0 GB, with the optional packs' 21.6 GB estimated, against the 150–200 GB target, so it is
    met.

  The 147 GiB in the old 9.2 row is not what is on disk now: 132.4 GB is 123.3 GiB.
- **Found.**
  - No model file is there twice, and none is missing from the downloaders. So KI-049's CatVTON masker models and
    Wan2.2's files are not on disk.
  - Every ComfyUI file is named by something.
  - bge-m3's ONNX copy, 2.27 GB, is never loaded (KI-300, new, low). The downloader fetches it on every install.
  - The three Pythons hold the same libraries: one copy each would save 7.72 GB. NVIDIA's CUDA libraries, numpy,
    scipy and OpenCV are in all three; torch and triton are in the app's and ComfyUI's, which are both torch 2.15.0
    for CUDA 13.2.
  - Only the build script uses `engines/llama_cpp/src` (1.11 GB).
  - All three torch builds are CUDA builds.
  - There is no pip cache inside the install. The test folders come to 0.18 GB.
- **For the owner** (`SIZE_REPORT.md` §4):
  - A: hard-link the shared libraries, 7.72 GB;
  - B: the two Q4_K_M fallbacks, 13.87 GB;
  - C: the ONNX copy, 2.27 GB;
  - D: llama.cpp's source, 1.11 GB;
  - E: the Hugging Face login;
  - F: the test folders;
  - G: the runs and logs.

  A, C and D bring the lean core to 56.9 GB, and B as well to 50.0 GB. Nothing was deleted.
- New: DV-438 (pending; after the owner's pick, the audit again and the acceptance suite on the card).
- Tests: `tests/test_size_audit.py`, 13 new. They run on a made-up install with sparse files and check:
  - each file is counted once, and blobs count under their model;
  - a downloader's file gets its job;
  - each kind of flag is found: orphans, copies, the ONNX copy, a loose blob, shared libraries, test folders, a
    build-only folder, runtime data, and the login (unreadable in the test, so it can't have been opened);
  - the candidates come largest first;
  - the report names no absolute path;
  - nothing in the install changes;
  - every real downloader entry gets a job and is named by something;
  - the lean core and the full suite follow their definitions;
  - the command's exit codes.
- The full test suite: 4,100 passed, 4 skipped, none failed (11 min 16 s).

### 2026-12-18 — The coordinator's state, for a restart (after CS to CV)

- **Main:** 0b27154 or later. Open owner question: F only. Tally: 395 rows (227 pass, 77 partly, 2 failed, 9 pending, 9 not in 1.0,
  71 retired); 26 open issues.
- **The bug-fix session**, in this order, each step reviewed by the coordinator before its push: the steps of the 13 card rows of CV
  written into their DV rows; then the 28 rows settled on paper and the 17 of CU marked accepted; KI-300 (no ONNX download); the
  INSTALL line on deleting the login; DV-438 rewritten (PROJECT_STATUS §6 item 3).
- **The hardware session:** idle, to be restarted by the owner; then the 13 card rows once their steps are on main (about 5 h).
- **Machine 3:** its Hugging Face login deleted (CT; the owner revokes the token). Archive parts 1 to 4 in `~/Desktop/Downloads/`;
  after the 13 card rows, a fifth part of what is new in `~/bringup_inputs` and `acceptance_runs/` (`find -newer` the part 4 tar).
  Machine 3 goes when the card rows are done and every part is on the owner's PC.
- **Scratch folders** (not in the repository): the bug-fix session's `/tmp/claude-1000/s/740299525464/scratchpad` and the coordinator's
  `/tmp/claude-1000/s/544810214372/scratchpad` (a review clone). Offer them to the owner for deletion, with sizes, when the work is done.

## 2026-12-18 — Task 8.5: the steps of the 12 card rows written into their rows (the owner's answers CV, CW; branch `bugfix-card-steps`)

- **What:** each of DV-002, 085, 090, 116, 133, 134, 139, 141, 147, 214, 362 and 420 has a "What is left" paragraph at the
  end of its How to run cell and a "For what is left" one at the end of its Expected cell.
  - These give the command, the inputs on machine 3 (`~/bringup_inputs/`), what to look at, and the minutes, about 5 h in
    all.
  - The old text stays as it was.
- **Changed since the plan:**
  - DV-432 left the batch: KI-271's rest is accepted (CW).
  - DV-002, 085 and 420 stay in it as short confirmations. Their fixes were seen once on the card (DV-317, KI-121 on
    machine 2, DV-430 and DV-433).
- **Inputs that are not on machine 3:** the café portrait of DV-085 stayed on machine 2. Its step asks for a portrait
  with a room behind the person.
- Documents only; no code changed.

## 2026-12-18 — Task 8.5: 28 partly passed rows settled on paper, 18 accepted as known limits (the owner's answers CU, CW; branch `bugfix-partly-paper`)

- **What:** the 77 partly passed rows were read in full and sorted by what was left. The 12 that need a card got their
  steps the same day (CV). The 18 that need the owner's PC and DV-138 (F) stay as they are. The rest:
  - **28 settled without a new run**, because what was left is covered by a later check that passes, or by an owner's
    answer: DV-022, 041, 044, 057, 061, 063, 103, 140, 161, 211, 284, 287, 305, 309, 310, 316, 321, 365, 377, 378,
    381, 386, 389, 394, 396, 398, 410 and 415.
    - 14 are covered by a fix seen on the card: DV-314, 315, 327 and 328, 383's length part, 388, 402, 404, 406 and
      407, 408, 409 and 413; DV-161 by the touch-up and upscale peaks (DV-157, DV-158).
    - DV-103 is covered by CE (the PC installs with a network, as for DV-028 and DV-029), and DV-140 by item 7 (the
      lawn and sky choices are hidden).
    - 13 pass "with a known limit". Their remainder is KI-239 or KI-220 (CB), KI-237 (AD), the soft close-up face in
      Anime (N), or KI-271's rest (CW: DV-398, the 100 tables).
    - DV-378 and DV-415 leave KI-210 partly fixed and open (low).
  - **17 accepted by CU**, no condition for the sign-off. Each status names what it accepts: model slips, picture
    flaws, KI-229, KI-236, KI-263 or KI-269. DV-109 passes on its drop-in test.
  - **DV-432 accepted by CW**: KI-271's rest, with no code change. KI-271's status names CW.
- **The format:** each status begins with the check or the answer that covers it, and keeps the old note after
  "Before:".
- **Counts:** 273 pass, 30 of them with a known limit the owner accepted, and 31 partly pass (were 227 and 77). The rest is unchanged: 395 rows, 2 failed, 9 pending,
  9 not in 1.0, 71 retired.
  - `PROJECT_STATUS.md` §2: the counts per phase, the tally line and the 8.5 row. The "Later scope" row now shows
    DV-438 as pending, which the size audit's documents had left out.
  - `PROJECT_STATUS.md` §6, `PHASE_8_HARDWARE_BRINGUP.md`, and CU and CW in `OWNER_DECISIONS.md` (done) are updated
    to match.
- Documents only; no code changed.

## 2026-12-18 — KI-300: bge-m3's ONNX copy is no longer downloaded, and the login is deleted after the downloads (the owner's answer CS; branch `bugfix-ki300`)

- **The fix:** `scripts/download_all.py` gives the `embeddings` entry `ignore_patterns=("onnx/*",)`. A new install leaves
  out the 2.27 GB the Knowledge Base never loads. The PyTorch weights and the tokenizer still come: the app loads them
  with sentence-transformers on the CPU (`retrieve.py`).
  - Phase 1's models come to about 12 GB instead of 14 (`INSTALL_LINUX.md` §3b), and bge-m3 to 2.3 GB
    (`MODEL_SOURCES.md`).
  - Machine 3 keeps its copy until it goes.
- **The login (CS, line E):** `INSTALL_LINUX.md` §5 now says to delete `hf_home/token` and `hf_home/stored_tokens`
  after the last download, then revoke the token on huggingface.co. §4b points there. On machine 3 the coordinator
  deleted both (CT).
- **`SIZE_REPORT.md` §4** names what the owner chose. The lean core stays at about 63 GB, accepted.
- **DV-438, rewritten:** on the owner's PC after the install, the audit finds no ONNX copy and no login, and
  `--check-only` reports nothing missing. There's no acceptance run for it, since nothing the app loads was removed.
- **Tests:** `tests/test_download_all.py`, 2 new.
  - The pattern reaches `snapshot_download` and leaves the weights and tokenizer in (it fails without the fix).
  - No ignore pattern in the manifest drops a file that `--check-only` looks for.
- **Open issues:** 25 (2 high, 7 medium, 16 low).
- The full test suite: 4,102 passed, 4 skipped, none failed (11 min 52 s).

## 2026-12-18 — Machine 3: the owner's 12 card rows (CV), batch 1: the meter, the English lesson, a slow voice (DV-002, DV-214, DV-362); KI-352

Run on `08aa76f`, one app session in real mode (`g24_a.py`, then `g4_tail.py` on German), 622 s, 12.65 GB, 19.0 GB of RAM, no
outbound connection.

- **DV-002 passes.** After KI-184's fix the meter reads what `nvidia-smi` reads: idle 0.000 against 0.002 GiB, the chat model
  loaded 7.030 against 7.033 GiB, after Release VRAM 0.000 against 0.004 GiB (five readings each; it was 0.42 above).
- **DV-214 passes.** The English course "At the Market: Shopping Basics": its first lesson's 3 flashcards are right and its 6
  clips are English, each read back word for word by the app's transcriber.
- **DV-362 partly.** A slow voice passes: the synthetic reference slowed to 0.7 and cloned speaks ten sentences at 2.4 words/s
  (the default voice 3.0), no extra take, each read back right. German doesn't: 2 of 15 clips have words nobody wrote, one
  "Guten Morgen." after three takes all too long, one sentence with "E-Sonne" at the end, too short to be taken again: **KI-352**.

New tool: `g24_a.py`, `g24_chain.sh`. Results in `run_g24_audio` (`sheet.png` of the flashcards, `tail_de/`).

## 2026-12-18 — KI-352: German speech without its final full stop, and more takes when every take is far too long (the owner's answer CX; branch `bugfix-ki352`)

- **The evidence:** four German runs on the card (`run_g4_audio/tail`, `run_g7_audio/tail0` and `tail2`,
  `run_g24_audio/tail_de`, 60 clips).
  - All 10 clips with words nobody wrote ended in a full stop. "Wo ist der Bahnhof?" had none.
  - "Guten Morgen." is the worst: without extra takes it went wrong in 5 of 6 clips. In DV-362 (server log of
    `run_g24_audio`) 6 of its 8 takes were 2.6 to 7.6 s for about 1.2 s, and all three takes of one clip were.
  - The "E-Sonne" clip was one word straight after the sentence, too short for the length check. That is the Russian
    pattern KI-198 cured by leaving the full stop off (6 of 15 → 0 of 15).
- **The fix** (`backend/products/audio_studio/tts.py`):
  - `_without_full_stop` leaves a German sentence's final full stop off, as for Russian. Not after a digit: "am 3."
    stays an ordinal.
  - When every take of a German sentence is three or more times too long (`_FAR_TOO_LONG`), it gets two more
    (`_MORE_TAKES`), at most five in all.
  - Such takes are never learned as a slow voice. In DV-362, 5.8 and 5.8 s in two clips: a third like them would have
    set the default German voice's pace to about 5 and switched the retakes off for the rest of the session.
  - Russian and the other languages are unchanged, and `AUDIO_STUDIO_XTTS_EXTRA_TAKES` = 0 still means one take.
- **Tests:** `tests/test_speech.py`, 4 new.
  - The full stop goes in German only, not after a digit or for "?", "!" or "…".
  - Two more takes when every take is far too long, and no more than two.
  - None when one take is only a little too long, none in French, none when switched off.
  - No slow voice learned from far-too-long takes.
  - Three of them fail without the fix. `test_only_the_bad_sentence_is_spoken_again` now expects German without
    full stops.
- **New:** DV-439, pending: `g4_tail.py` on German on machine 3, about 10 minutes.
- **Counts:** KI-352 is fixed in mock mode, so open issues are 25 (2 high, 7 medium, 16 low); 396 rows, 10 pending.
- The full test suite: 4,106 passed, 4 skipped, none failed (14 min 10 s).

## 2026-12-18 — Machine 3: the owner's 12 card rows (CV), batch 2: Image Studio (DV-085, DV-090, DV-116)

Run on `08aa76f`: six `test_edit.py replacebg` jobs, the sketch sweep in one process (`g25_sketch.py`), then the switches on the
page in one app session (`g25_page.py`).

| Run | Result | Wall | Peak VRAM | Peak RAM |
|---|---|---|---|---|
| replace background, 2 prompts × 3 seeds (DV-085) | all six right | 160–176 s each | 13.0–14.7 GB | 19.1 GB |
| the sketch sweep, 17 jobs (DV-090) | no Union value for the sofa sketch (CY: a known limit) | 2,433 s | 13.70 GB | 15.4 GB |
| Infer, Inpaint, Infer, Sketch, Infer on the page (DV-116) | every switch clean | 941 s | 14.44 GB | 16.8 GB |

- **DV-085 passes.** The café portrait stayed on machine 2, so a FLUX-made one with a room behind the person
  (`run_g5_atelier/people/half_0.png`). With a full sentence the background is seaside on all three seeds (a sandy beach, rocks and
  sea, a tree on a shore), though none in golden light; the short prompt keeps the room's window frames on two seeds (KI-121, as
  the pane's hint says). The person is unchanged in all six.
- **DV-090 passes with a known limit (KI-107, accepted by the owner's answer CY).** `test_sketch_style.py` pins the seed and prompt of its style cases only,
  so the sweep ran through `g25_sketch.py`. On the sofa sketch no Union strength from 0.55 to 0.65 keeps the sofa and the lamp as
  furniture (they vanish, or come back as wire outlines at 0.65); on a bedroom sketch 0.55 keeps the bed, nightstands and lamps.
  MistoLine asked for a photograph is photographic on both, the thin floor lamp lost. Union stays at 0.5 / 0.6.
- **DV-116 passes.** At each of the four switches the old base is unloaded and ComfyUI freed before the new one loads; the card
  falls to 0.15–0.42 GB in between; every picture is right.

New tools: `g25_sketch.py`, `g25_page.py`, `make_sketch2.py`, `g25_chain.sh`. Results in `run_g25_replacebg`, `run_g25_sketch`,
`run_g25_switch` (a `sheet.png` in each).

## 2026-12-18 — Machine 3: the owner's 12 card rows (CV), batch 3: Virtual Staging (DV-133, DV-134, DV-139, DV-141, DV-147, DV-420); KI-353, KI-354

Run on `5d4963d`: one `test_staging.py` process and ComfyUI per job, `comfy=real,structure=real,vlm=real` (`g26_chain.sh`), then
two measurements with no default changed (`g26b_chain.sh`, `g26c_chain.sh`). Seed 20261210 unless said.

| Run | Result | Wall | Peak VRAM | Peak RAM |
|---|---|---|---|---|
| a second style (scandinavian) in three rooms, two exteriors (DV-133) | the photo's geometry in all five | 214–227 s each | 11.10–14.56 GB | 7.8–13.5 GB |
| restyle across the ten presets, one session (DV-134) | the room kept; six presets barely change the look (KI-353) | 1,623 s | 11.77 GB | 12.2 GB |
| furnish with the store LoRA at 0.5 / 0.8 / 1.0, and without (DV-139) | it applies and grows, with no look of its own | 214–268 s each | 11.13–11.49 GB | 7.1–9.6 GB |
| a walnut bookcase made by FLUX (DV-141) | a bookcase with books | 173 s | 12.13 GB | 15.8 GB |
| three pieces × two rooms, default box (DV-141) | the armchair kept; the sofa and the bookcase lost in the blend (KI-354) | 270–282 s each | 10.07–11.25 GB | 8.4 GB |
| four boxes (DV-147) | the small armchair whole; the tall bookcase on the floor; the wide one loses its books | 264–273 s each | 10.07–11.06 GB | 8.4 GB |
| the five lost placements at 0.45; the tall box at 12.8 % | each the uploaded piece | 255–281 s each | 10.07–11.25 GB | 8.1–8.5 GB |
| furnish with "Keep this", three photos × three seeds (DV-420) | the kept parts the photo's; the floor line the photo's | 213–229 s each | 11.13–12.38 GB | 7.8–9.6 GB |

- **DV-133 passes.** With each photo's line map over its result, walls, windows, the radiator, the kitchen's units and the
  houses' walls, doors, roofline and chimney sit on the photo's lines. Inside the band the bedroom gains a radiator and the kitchen
  a second tap. The living room's floor line is at about 537 px (DV-430: 548, 526 and 483).
- **DV-134 partly passes (KI-353).** Restyle keeps the room in all ten. The four presets with the stronger words read as their
  style as clearly as in Furnish. Modern and minimalist give almost the same picture (4.9/255 apart): a beige rolled-arm sofa that
  reads as neither. Industrial, mid-century and bohemian each show one sign of their style; coastal a little more. The six name a
  look, not pieces: the four's cause before 2026-12-12.
- **DV-139 passes: this LoRA has no style to give.** Named on the preset, `interior_style` moves the picture 2.6, 3.3 and
  4.0/255 at 0.5, 0.8 and 1.0: the same room each time. It costs 19–25 % more time. The store has no other interior LoRA.
- **DV-141 partly passes (KI-354).** `place_furniture_demo.py` is a mock-mode demo (drawn furniture, 20 s waits), so the matrix
  ran through `test_staging.py place` with real photos. The armchair is itself in both rooms. The sofa and the bookcase are pasted
  cleanly, and the blend at 0.65 redraws them as a backless box, a flat mat and a hollow frame. Each fills only a third of the
  squarish default box (4–5 % of the picture), but the 10 % rule (KI-125) reads the box. With that threshold at 20 % all five
  lost placements blend at 0.45 and are the uploaded piece, the bedroom's bookcase walnut with its books, but they look more
  pasted on (no contact shadow, the sofa's legs gone). A bookcase that fills a tall box of 12.8 % keeps its shape at 0.65.
- **DV-147 passes.** The small-box armchair (0.45) is whole on four legs, the large one about three times its size. The tall-box
  bookcase stands on the floor. The wide-box one is walnut, not black, but loses its books at 0.65 (KI-354).
- **DV-420 passes.** The "Keep this" boxes are the photo inside (0.9–2.1/255): the kitchen's units and the radiator stay.
  With the radiator's corner kept, the living room's floor line is at the photo's 565–567 px with all three seeds; DV-430 found
  548, 526 and 483 without the brush (KI-266 stays open for Furnish without it). One of nine pictures has a clearly broken piece
  (the kitchen, 20261210: a pedestal table tangled with a stool), the rate DV-430 accepted.
- `floor_line.py` is thrown by furniture on its column: it reads 631 px on DV-430's 4242 picture, which the ruler reads 526.
  This batch's floor lines are read by eye on DV-430's ruler (`ruler_sheet.py`).
- 0 pixels changed outside the mask in all 16 placements.

New tools: `g26_chain.sh`, `g26b_chain.sh`, `g26c_chain.sh`, `g26_overlay.py`. Results in `run_g26_staging` (`sheet_133_rooms.png`,
`sheet_133_ext.png`, `sheet_134_restyle.png`, `sheet_139_lora.png`, `sheet_141_*.png`, `sheet_147_boxes.png`,
`sheet_420_keep.png`, `ruler_420_living.png`).

## 2026-12-18 — Machine 3: DV-439, German speech after the fix of KI-352 (the owner's answer CX)

Run on `2e709a2`, the app restarted from the new code (`g27_chain.sh`, then `g27b_chain.sh` for two more rounds in a second app
session). German's five sentences three times a round, through Text to Speech, read back by Transcribe.

| Run | Result | Wall | Peak VRAM | Peak RAM |
|---|---|---|---|---|
| one round, 15 clips (the row's command) | all 15 read back as written | 54 s | 3.68 GB | 6.7 GB |
| two more rounds, 30 clips | 29 as written, 1 with words nobody wrote | 98 s | 3.68 GB | 7.5 GB |

- **DV-439 partly passes; KI-352 is open again.** The full stop is gone: the log counts "Guten Morgen" as 12 characters. Every
  clip ends with its pause: medians 0.56, 0.57 and 0.58 s against 0.57 s before. Words nobody wrote in 1 of 45 clips, against
  10 of 60 before the fix. That clip: "Guten Morgen, Tänan, Tse." Its three takes were 5.5, 5.4 and 2.9 s for about 1.2 s.
  The third is too long (over 1.5×) but under the 3× that gives two more takes, so it was kept. The two more takes were never
  given.
- The first round alone, the row's 15 clips, had none: hence the two more rounds (0 of 15 by chance was about 6 % likely at
  the rate before).
- 0 outbound connections in either run.

New tools: `g27_chain.sh`, `g27b_chain.sh`, `pause.py`, `wave_sheet.py`. Results in `run_g27_german` (`sheet.png`: the 45 clips'
waveforms and what was heard, the wrong one in red) and `run_g27_german_b`.

## 2026-12-18 — Machine 3 goes away: the last archive part, and where everything stands

The owner ends machine 3 (rented by the hour) after its last card rows; the three questions they raised (CZ, EA, EB)
were asked but not answered before it went, so their fixes and card checks move to the owner's PC.

- **Code:** everything is committed and on GitHub. `main` is the only branch; every bug-fix branch is merged; the
  main folder had no changes and no stash; no other clone or worktree held work.
- **Archive part 5:** `~/Desktop/Downloads/bringup_inputs_2026-12-18_part5.tar`, 218,296,320 bytes, 801 files, SHA-256
  `7730e4312ccced5af0c4ddb60995f5bfeda272522aa3d718e9f5827a94ee67f2` (in its `.sha256`). It holds the 762 files of
  `~/bringup_inputs` newer than part 4 (the card rows of CV and DV-439: `run_g24_audio` to `run_g27_german_b`) and
  `training_runs/` (39 small files of the LoRA trainings: `dataset.toml`, `train_command.txt`, `train.log`), which no
  part had. No new acceptance run since part 4. A scan of the new text files found no token, password or e-mail address.
  All five parts were checked against their `.sha256` files at 13:30. To restore: unpack the five in order into `~`,
  then move `acceptance_runs/` and `training_runs/` into the repository folder (`PROJECT_STATUS.md` §6, 2).
- **Not saved, on purpose:** the models (`engines/` 95 GB, `hf_home/` 17 GB, `models_gguf/` 5.7 GB) and `env/` (7 GB);
  `scripts/download_all.py` and the install guide make them again, with the CJK font and the `interior_style` LoRA.
- **The ledgers at this point:** 396 DV rows: 282 pass (31 with a known limit the owner accepted), 23 partly, 2 failed
  (accepted), 9 pending, 9 not in 1.0, 71 retired. 28 open issues (2 high, 9 medium, 17 low).
- **Next:** the owner answers CZ, EA and EB (`OWNER_DECISIONS.md`, "Open now"); the install on the owner's PC (§4a),
  where the card checks of those answers, DV-438 and the rows of `PROJECT_STATUS.md` §6, 3–4 run.
