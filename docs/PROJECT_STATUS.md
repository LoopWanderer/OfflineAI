# Project Status — read this first

**Last updated:** 2026-12-12 (machine 2, code only, no GPU: the small fixes KI-134…KI-144, KI-138 and KI-095; the phase 7 and pack models downloaded and checked, §6 item 3; then the core fixes in mock mode: KI-003, KI-002, KI-001, KI-041 and KI-042 fixed, KI-011 partly fixed (the message size cap needs a new default, so it waits for the owner), each to be checked on the card (DV-293…DV-298), §6 item 2; the test suite passes (1,851) and all 34 demo scripts pass in mock mode, `BRINGUP_LOG.md` 2026-12-12 "Machine 2: the core fixes"; before that, at the owner's request, Image Studio's Image-to-3D (TripoSR) is removed, so Phase 4 has no features left, §6; before that, a doc audit against the code, `BRINGUP_LOG.md` 2026-12-12 "Docs audit": the product READMEs, the verify checklists, the design doc, the install guides and the model and node-pack pages corrected where they had drifted; the test suite passes (1,811), the ledger tally below holds, 4 of the 35 demo scripts fail (stale demos, KI-095 and KI-138); new rows KI-134…KI-142, none high, among them KI-136: the app configures no logging, so the launcher shows none of the INFO lines the manual checklists read; before that, with the owner's OK, the Storyforge leftovers are deleted: the five style LoRAs and the two copies in Image Studio's LoRA store, about 2.0 GB, §6 item 5; before that, at the owner's request, Atelier's Storyforge Studio is removed, so KI-129's photoreal choice is moot, §6; before that, the owner's picks built and confirmed on machine 2: Place blends a mask under 10 % of the picture at 0.45 (KI-125 fixed); the staging palette defaults to "No preference" and four presets name their furniture (DV-134); replace-background grows and feathers its mask (KI-121 fixed); the lawn and sky choices are hidden (KI-109); Storyforge's film LoRA for photoreal waits for the owner's OK after a second sheet (KI-129), §6 item 1; before that, the comparison sheets for `OWNER_DECISIONS.md` items 1, 3, 4, 5 and 7; before that, the owner said to start `OWNER_DECISIONS.md`: KI-127 fixed, the camera sweep reloads the base loaded before it; the Edit pane's KI-121 hint, §6 item 1; KI-130 fixed: leaving Atelier wiped nothing; KI-131: Storyforge's regenerate redrew the same picture; KI-132: Language Teacher's "Export this course" did nothing; KI-133: the exclusive-lock 503 blamed training while Wan held the card; doc fixes; the unused child-face files, the Hero stubs and facexlib's venv copies deleted (item 9, §6 item 4); before that, at the owner's request, Image Studio's child face and Audio Studio's Convert Voice (RVC) are removed, §6; before that, 2026-12-11: the owner approved every recommendation on the open calls; the work is recorded, not started, in `OWNER_DECISIONS.md`, §6 item 1; before that, machine 2 finishes the Stage 2 checks, `BRINGUP_LOG.md` 2026-12-11 "Machine 2: ...": try-on, Edit on a real photo, Custom Subject, face swap and child face, the staging leftovers (presets, refine, exteriors, placements, touch-up, upscale, the camera sweep, the structure maps, Release VRAM and the session wipe, forced OOMs on Place's blend, touch-up and Generate), Storyforge in all five styles and an 8-page book through the app. Fixed on the way: KI-118 and KI-119 (PuLID-Flux on ComfyUI 0.47, facexlib offline), KI-120 (a test wrote into the LoRA store), KI-040 (video outputs), KI-124 and KI-126 (the Wan gates and the Wan 2.2 latent node) and KI-128 (the idle sweeper unloaded running jobs). Open for the owner then: KI-121, KI-123, KI-125, KI-127, KI-129, KI-109's exterior part, the weak presets (DV-134) and KI-116; before that, machine 2 resumes the Stage 2 checks: `test_tryon.py` and `test_subject_infer.py` take `--timeout`, `--seed` and `--out` (KI-090 fixed for them), and a real-mode `test_faceswap.py` is added; before that, the second machine set up from the repo, §4: same RTX 2000 Ada 16 GB, local disk; Text Hub engines, ComfyUI, every Stage 2 model and the Wan video models installed; checks pass (44/45 recipes), and a staging furnish with the bundle's photo and seed 20261210 reproduces the pod's picture (0.5/255); the test suite passes there (1,858) after KI-117, a test that read the real model folders, was fixed; `INSTALL_LINUX.md` §3a now also installs `cuda-nvml-dev-12-8`, which the llama.cpp build needs; before that, the docs checked before the bring-up moves to a second Ubuntu GPU machine:
§4a is the move checklist; `scripts/setup_comfyui_linux.sh` now pins ComfyUI and every pack to the tested
commits; `INSTALL_LINUX.md` §0 lists what a new machine needs (a driver for CUDA 13.2, ffmpeg, uv, ~180 GB);
the ledger tally and test counts brought up to date; before that, KI-112 and KI-110 seen on the card: with 5.5 GiB held, a furnish hit KI-112's
device-mismatch error, which now counts as an OOM, and finished on the Fill Q4_K_M fallback; with 7.0 GiB held both
models ran out and the job ended with the plain message. This also forced the new `fill_band` recipe's fallback
(DV-137); before that, the staging quality fixes, chosen by the owner after side-by-side comparisons
and confirmed through the app on three rooms and two seeds: furnish and restyle Fill-inpaint a band over the
floor, with the VLM naming the floor so it is kept (KI-109; exterior still open); the VLM describes a style
reference for the prompt (KI-111); Place pastes the uploaded piece and blends it in (KI-113); the multi-view
angles now move (KI-115); before that, KI-112 and KI-110 fixed and the Q4_K_M VRAM estimates raised to what
the card measured, with the owner's OK; the owner also chose the fixes to try for KI-109, KI-111, KI-113 and
KI-115 (§6); before that, a review of the staging checks found that the multi-view angles don't move on
real hardware: each is the staged still re-rendered from the same viewpoint, KI-115; before that, KI-114 fixed:
the driver now uses a ComfyUI that already answers on the port, instead of
starting a second copy that dies on the port clash, and leaves it running at shutdown; before that, DV-135 finished: exterior
and the three `_lora` staging recipes ran for real, the LoRA applies but barely shows and exterior doesn't green the lawn
(KI-109); before that, Virtual Staging's first real runs: the Q5_K_S → Q4_K_M fallback on a real OOM in a
two-pass staging job (DV-137), in Place My Furniture (DV-145) and in a 3-angle multi-view (DV-151), the VRAM of
each (DV-136, DV-143, DV-150),
with `scripts/test_staging.py`; an OOM ComfyUI swallows can slip past the fallback (KI-112), and the placed piece
isn't the uploaded one (KI-113); staging needs
`structure=real` (KI-108), and furnish/restyle barely follow the prompt or the reference (KI-109, KI-111); before
that, the Stage 2 sketch and style checks, DV-090…DV-096: the Q4_K_M fallback
files downloaded and the fallback forced for real (KI-106), Style now one stacked ControlNet +
IP-Adapter pass (KI-105), Union sketch at 0.5 / 0.6 (KI-107), Brand Designer marks on light grey
(KI-102); before that, the review of the Generate-checks work, which found KI-106; before that, Style transfer and Storyforge switched to the XLabs v2 IP-Adapter; before that, Generate's reference mode switched to v2 at 0.7;
ComfyUI's per-prompt limit raised to 1800 s; before that, the rest of the Stage 2 Generate checks) · **Branch:** `main` (the Linux bring-up work, plus the owner's scope update,
§6a, merged from `scope-update-2026-12` on 2026-12-09 via PR #1; that branch is deleted) ·
**Repo:** <https://github.com/LoopWanderer/OfflineAI> (**public**: never commit tokens; `hf_home/`,
where the Hugging Face login token lives, is gitignored)

This page says where the project stands and how to pick up any task. It links to the detailed
docs rather than repeating them. Keep it current: whenever you finish or start a piece of work,
update the tables below and add a dated entry to `docs/BRINGUP_LOG.md`.

## 1. What OFFLINE AI is (one paragraph)

A single-user, fully offline AI suite for one PC with a 16 GB NVIDIA GPU. A FastAPI backend
(`backend/`) serves a static web UI (`frontend/`) on `127.0.0.1:8000`. There are six products:
Text Hub, Image Studio (with a Virtual Staging mode), Audio Studio, Video Studio
(face swap, upscale, style), Atelier (Language Teacher, Wedding, Brand Designer, Clothes
Designer), and the shared
Knowledge Base. It is the owner's personal side project, used only by them. They run on local
engines:

- **llama.cpp** serves Qwen2.5-VL-7B (chat and vision);
- **ComfyUI** runs FLUX.1-dev and the Wan2.2 video workflows;
- **faster-whisper**, **bge-m3**, XTTS, ACE-Step and others run in-process or as
  subprocesses.

The **Model Manager** keeps only one product's models in VRAM at a time. Sessions are ephemeral:
nothing is remembered across restarts. The full design is in `01_PROJECT_DESIGN.md` and the plan
in `02_DEVELOPMENT_PLAN.md`.

## 2. Phase status

| Phase | Scope | Status |
|---|---|---|
| 0–7 | Foundation, Text Hub, Image Studio, Virtual Staging, Audio, Atelier, Video (Phase 4's two modes were removed) | **Built in mock mode** (sandbox, no GPU). Every feature runs end to end with placeholder engines; 1,782 pytest tests. Several built features were removed on 2026-12-08 (§6a), and four more on 2026-12-12 (§6). |
| 8 | Hardware bring-up (`dev_phases/PHASE_8_HARDWARE_BRINGUP.md`) | **In progress**, on Linux (see §4). Windows bring-up not started. |
| 9 | Final acceptance | Not started. |

Phase 8 is being done in **stages**, cheapest first, so each stage proves one engine family on
real hardware:

| Stage | What | Status |
|---|---|---|
| 0 | Whole UI in mock mode on Linux | ✅ done (2026-12-07) |
| 1 | Text Hub + Knowledge Base real (llama.cpp VLM, bge-m3, faster-whisper) | ✅ done, commit `93b3e6e` |
| 2 | Image Studio on real ComfyUI + FLUX | 🟡 in progress. **Real on FLUX** (2026-12-08/09): t2i, i2i, reference + depth / canny / pose ControlNet, the fp8 → Q5_K_S OOM fallback (forced with `--highvram`), inpaint, outpaint, replace background, plus remove background / upscale / face restore. Sketch and style (2026-12-10, DV-090…DV-096): MistoLine and Union sketch (Union now at 0.5 / 0.6, KI-107; MistoLine renders still read as illustrations, DV-090 partial), style without a reference, Style with a reference as **one stacked ControlNet + IP-Adapter pass** (KI-105; 12.3–13.8 GB), the Q5_K_S → Q4_K_M fallback on a real OOM (KI-106's files downloaded), and the switch to another product unloading the control base. Generate's reference mode uses the XLabs v2 IP-Adapter at 0.7, Style transfer v2 at 0.85 (KI-089). **Virtual Staging** (2026-12-10, DV-135…DV-137): real structure maps (M-LSD + Depth-Anything-V2, 2.1–2.3 GB), furnish and restyle with a reference as two sequential passes (14.52 GB, then 10.1–12.8 GB), and the Q5_K_S → Q4_K_M fallback on a real OOM with pass 2 staying on Q4_K_M. **Place My Furniture** (DV-143…DV-145): Fill + depth then Fill + IP-Adapter (12.35 then 10.27 GB), the same fallback on the Fill models, 0 pixels changed outside the mask, but the placed piece isn't the uploaded one (KI-113), and a swallowed OOM could bypass the fallback (KI-112, fixed since and verified on the card on 2026-12-11). **Multi-view** (DV-150…DV-152): the base loaded once for three angles (12.31–12.35 GB each), the same fallback with angles 2–3 straight on Q4_K_M, and the room LoRA applied; but the angles didn't move (KI-115). Exterior and the `_lora` recipes ran too (DV-135 pass, 14.5–15.0 GB). **Staging quality fixed on 2026-12-11** (owner's choices, `BRINGUP_LOG.md`): furnish and restyle Fill-inpaint a band over the floor with Union depth and the VLM's floor description, one pass, 11.2–11.5 GB (KI-109; exterior's lawn and sky still barely change, open, and their choices are hidden since 2026-12-12); a style reference is described by the VLM, its colours and materials now show (KI-111); Place pastes the cutout and blends it with one Fill + IP-Adapter v2 pass, the uploaded piece every time, 10.2–10.9 GB (KI-113); multi-view re-renders each angle from the warped still and the angles move ±146 px / step closer 1.05×, the same furniture in each, 11.3 GB (KI-115). A style LoRA changes the layout but shows no style of its own (DV-139). Peak VRAM 12–15.9 GB, peak RAM 19 GB (21 GB for a few seconds during ComfyUI's `/free`). Place now loads IP-Adapter v2 at 1.0 and staging no adapter (KI-089). The driver's per-prompt limit is now 1800 s (KI-103). **Machine 2** (2026-12-11): try-on with painted masks (12.3–14.1 GB; the automatic mask still waits on KI-049), Custom Subject with style LoRAs standing in for a subject (DV-111 partial), face swap (0.7–1.3 GB) and child face (10.8 GB, after the PuLID patch, KI-118; the age barely steers, KI-123; child face was removed on 2026-12-12), the ten staging presets (five read as their style, DV-134; on 2026-12-12 the palette default became "No preference" and the four weak presets name their furniture, and all ten furnish in their style), touch-up, upscale and the camera sweep (Wan2.2 TI2V-5B, 14.4 GB, a 704×528 push-in, after KI-124/KI-126), exteriors (curb appeal still fails, KI-109), a third furniture piece and mask sizes (a small box breaks the blend at denoise 0.65, KI-125, fixed 2026-12-12: 0.45 below 10 % of the picture), forced Q4_K_M fallbacks on Place's one-pass blend and touch-up, the structure maps with lineart, Release VRAM and the session wipe. The owner's calls on Stage 2 are all made and built (`OWNER_DECISIONS.md`; item 8 waits for Windows). Open: the cable-out rows, the automatic try-on mask (KI-049), real FluxGym training (Custom Subject has only run with ready-made LoRAs, DV-111 partial), exterior curb appeal (KI-109; its choices are hidden) and the look-around tour on the card (§6) |
| 3 | Audio Studio (XTTS, ACE-Step) | not started; all models downloaded (on RunPod 2026-12-09; on machine 2 2026-12-12), engines not installed |
| 4 | Video Studio (Wan2.2 TI2V-5B) | not started; models downloaded (2026-12-09). The staging camera sweep runs Wan2.2 TI2V-5B for real on machine 2 (2026-12-11, after KI-124 and KI-126; Video Studio's `wan_i2v.json` got the same node fix) |
| 5 | Atelier, remaining engines | not started; models downloaded (2026-12-09: TripoSR (unused since Image-to-3D's removal, 2026-12-12), FluxGym T5, Storyforge style LoRAs (deleted 2026-12-12 with Storyforge), optional packs). Early run: Storyforge illustrations in pixar_3d on FLUX (2026-12-09, page 1 on fp8 then IP-Adapter pages on Q5_K_S, peak 12.35 GB; DV-226 pass, DV-225/DV-228 partial), now with the v2 IP-Adapter at 0.75 (KI-089). On machine 2 (2026-12-11): the other four styles render with their LoRAs (photoreal looks like 3D CGI, not a photo: KI-129), and a VLM-written 8-page book through the app keeps the character the same on every page in pixar_3d and anime (DV-223, DV-225 pass). Storyforge Studio was removed on 2026-12-12 at the owner's request (DV-223…DV-231 retired; KI-129 moot) |

**Hardware-check ledger** (`docs/DEFERRED_VERIFICATION.md`, tallied 2026-12-12, after the doc audit's
quick fixes): 298 rows, of which 68 pass on Linux, 18 partly pass, 156 are pending and 56 are retired (their features were removed or
changed, §6a and §6). By phase (pass / partial / pending / retired):
0 → 8/0/31/0 · 1 → 0/0/29/2 · 2 → 35/6/14/3 · 3 → 25/10/2/0 · 4 → 0/0/0/13 · 5 → 0/0/24/8 ·
6 → 0/0/13/27 · 7 → 0/0/22/3 · scope update (DV-276…DV-289) → 0/2/12/0 · fixes needing the card (DV-290…) → 0/0/9/0. The 🐧 rows up to 2026-12-11's machine move ran
on the RunPod machine; later ones say "machine 2" (§4). No row has been run on Windows yet, so every live row still
owes its Windows (✅) pass.

## 3. Engine (component) status

Switch engines with `OFFLINE_AI_COMPONENT_MODES=name=real,...` or set everything at once with
`OFFLINE_AI_EXECUTION_MODE=real` (`docs/INSTALL_LINUX.md` §2). Names are the keys of
`COMPONENT_MODE` in `backend/config.py`.

| Component | Engine | Real on Linux? | Evidence |
|---|---|---|---|
| `vlm` | llama.cpp `llama-server` + Qwen2.5-VL-7B Q4_K_M + mmproj | ✅ verified | chat, vision, KB grounding (`BRINGUP_LOG.md` Stage 1) |
| `embeddings` | bge-m3 (CPU) | ✅ verified | KB ingest + retrieval |
| `whisper` | faster-whisper large-v3 (GPU) | ✅ verified | KB audio ingest |
| `comfy` | ComfyUI 0.47.0 + 9 node packs (x-flux patched, KI-088) | 🟡 Generate (t2i/i2i/reference + depth/canny/pose, and the fp8 → Q5_K_S OOM fallback), Edit (inpaint/outpaint/replacebg/removebg/upscale/facerestore), sketch (MistoLine, Union) and style (with and without a reference, the Q5_K_S → Q4_K_M OOM fallback) verified for real; Virtual Staging furnish and restyle with a reference, including the Q4_K_M fallback in a two-pass job (2026-12-10, DV-137), Place My Furniture with the BiRefNet cutout and the Fill Q4_K_M fallback (DV-143…DV-145), and multi-view with the Q4_K_M fallback and a room LoRA (DV-150…DV-152); every staging recipe, exterior and the `_lora` ones included, has run (DV-135). On machine 2 (2026-12-11): try-on (painted masks), face swap, child face (PuLID-Flux patched for 0.47, KI-118; removed 2026-12-12), Custom Subject with an uploaded LoRA, touch-up, upscale, the camera sweep on Wan2.2 TI2V-5B (KI-124, KI-126) and Storyforge in all five styles (removed 2026-12-12); forced Q4_K_M fallbacks on Place's one-pass blend and touch-up, and Generate's fp8 → Q5_K_S again | `scripts/test_generate.py`, `test_edit.py`, `test_sketch_style.py`, `check_workflows.py`; results in `BRINGUP_LOG.md` |
| `tryon_mask` | ComfyUI recipe `tryon_mask.json` | ❌ the CatVTON node pack and its DensePose/SCHP models are downloaded (2026-12-09), but the pack is parked as `Comfyui-CatVTON.disabled`: it needs detectron2, a patch, and a rebuilt recipe (KI-049) | — |
| `structure` | ComfyUI controlnet_aux preprocessors | ✅ the staging structure job ran for real (2026-12-10): M-LSD + Depth-Anything-V2 at 1024×768 in ~15 s, 2.29 GB peak, clean maps; on machine 2 (2026-12-11) also lineart, 5–8 s a photo, 2.29 GB (DV-129…DV-132). Defaults to mock even with `comfy=real`: add `structure=real` (KI-108) | `scripts/test_staging.py`, `BRINGUP_LOG.md` |
| `fluxgym` | FluxGym LoRA trainer | engine not installed; its T5-XXL fp16 is downloaded (on RunPod 2026-12-09; on machine 2 2026-12-12) | `docs/FLUXGYM_SETUP.md` |
| `tts`, `music` | XTTS-v2 (+ optional Higgs Audio v2), ACE-Step | engines not installed; all weights downloaded (on RunPod 2026-12-09; on machine 2 2026-12-12). XTTS will ask to accept its licence on first load (KI-098) | — |
| `siglip`, `colqwen` | optional KB visual packs (feature-flagged off) | not installed; weights downloaded (on RunPod 2026-12-09; on machine 2 2026-12-12), ColQwen with its base | — |

Video Studio (Wan2.2) has no component of its own: it runs through `comfy`.

## 4. The bring-up machines

| Machine | GPU / driver | RAM limit | Disk | Status |
|---|---|---|---|---|
| **RunPod pod** (below) | RTX 2000 Ada 16 GB, 595 / CUDA 13.2 | 29.5 GB (cgroup) | 128 GB network volume `/workspace` (slow) + container disk (wiped on restart) | every Linux result up to 2026-12-11; no longer used |
| **Machine 2** (Kasm container, `BRINGUP_LOG.md` 2026-12-11 "Second machine set up") | RTX 2000 Ada 16 GB, 595.112.07 / CUDA 13.2 | 31.0 GB / 28.9 GiB (cgroup v1) | 251 GB local overlay disk, repo at `~/Documents/OfflineAI`; persistence across Kasm sessions not yet known | **current.** Stages 0–2 installed, plus the `video` group (Wan2.2, Stage 4's models; the engine is ComfyUI, so nothing else to install); install check, driver, 44/45 recipes (only `tryon_mask.json`, KI-049), t2i and a staging furnish pass; the furnish matches the pod's (0.5/255). Test suite 1,858 passed in 7.5 min, run in place (after the KI-117 test fix). Then the rest of Stage 2 (2026-12-11, `BRINGUP_LOG.md`), with a harness copy in `~/bringup_inputs/stage2/` |

Machine 2 has the same card, driver and OS as the pod, so peaks and OOM holds compare directly. Its
disk is local: skip the pod-only advice (§4a step 6). The transfer bundle is unpacked at
`~/bringup_inputs/staging` there (its scripts still name the pod's paths).

The pod, for the record: RunPod container: Ubuntu 20.04, RTX 2000 Ada 16 GB, driver 595 / CUDA 13.2. Things that will
surprise you:

- **RAM is capped at 29.5 GB** by the container cgroup, even though `free` shows 251 GB. The design
  assumes 64 GB, so watch RAM on Flux and video jobs. T5 is offloaded to system RAM.
- **`/workspace` is persistent network storage and slow for small files.** Running tests there is
  slow, and a cold ComfyUI start takes several minutes (KI-086). Everything outside `/workspace`
  (apt packages, `/usr/local/cuda-12.8`, `/tmp`) is **wiped on pod restart**. Everything the app
  needs lives under `/workspace/OfflineAI`.
- **System Python is 3.8.** `env/` (app) and `engines/comfyui/venv/` (ComfyUI) use a uv-managed
  Python 3.12 in `/workspace/.uv-python`.
- **Never expose port 8000.** There is no login. Use an SSH tunnel, not the RunPod HTTP proxy.
- **New model downloads go to the container disk, not `/workspace`** (the owner's rule, 2026-12-09:
  the 128 GB network volume is at ~112 GB). `model_store.local` (gitignored, this machine only) names
  `/home/kasm-user/oa-models`; both downloaders write there and put a symlink at the usual path
  (`scripts/model_store.py`). Other machines keep everything in place. The container disk is wiped
  on pod restart, so the links then dangle and the files must be downloaded again (§5). About 61 GB
  lives there now (2026-12-10, after the Q4_K_M fallbacks); ~10 GB of the 100 GB container disk is free.

Where things are on disk (all gitignored):

| Path | What |
|---|---|
| `env/` | app venv (Python 3.12) |
| `engines/llama_cpp/llama-server`, `engines/llama_cpp/lib/` | llama.cpp build 13063 + bundled CUDA runtime |
| `engines/comfyui/ComfyUI/`, `engines/comfyui/venv/` | ComfyUI checkout + its venv (torch 2.15.0+cu132) |
| `engines/comfyui/ComfyUI/models/` | ComfyUI model files (`scripts/download_comfy_models.py --list`) |
| `models_gguf/` | Qwen2.5-VL GGUF + mmproj |
| `hf_home/` | Hugging Face cache (bge-m3, faster-whisper); HF login token goes here. The repos added 2026-12-09 (XTTS, ACE-Step, TripoSR (unused since 2026-12-12), Higgs, SigLIP, ColQwen, CatVTON) are symlinks into the model store |
| `/home/kasm-user/oa-models/` | the model store on the container disk (**wiped on pod restart**): same relative paths as the repo |

## 4a. Moving to another machine

GitHub holds all the code and docs; `main` is the working branch. Everything else is per machine
and is rebuilt, not copied.

1. **Clone** the repo. Don't copy `env/`, `engines/` or `model_store.local` from the pod: the venvs
   point at the pod's own Python (`/workspace/.uv-python`), and `model_store.local` names a folder
   that only the pod has. Write a new `model_store.local` only if the new machine's project disk is
   short of room (`INSTALL_LINUX.md` §3b).
2. **Install** with `docs/INSTALL_LINUX.md` §0–§5, in order:
   - prerequisites: a driver for CUDA 13.2, ffmpeg, uv, ~180 GB free;
   - `env/` (with `pytest`);
   - llama.cpp at the tested commit;
   - `scripts/setup_comfyui_linux.sh`, which installs the tested ComfyUI and pack commits by default;
   - the Hugging Face login (`hf_home/` is gitignored, so log in again; the account's licence
     acceptances carry over);
   - the downloads: `download_all.py --phase 1`, the ComfyUI groups, `download_all.py --phase 7 --packs`.

   To skip ~150 GB of downloads, the model files can be copied from the pod instead. Use `rsync -L`:
   on the pod most of them are symlinks into `/home/kasm-user/oa-models`. Then check them with
   `download_comfy_models.py --check` and `download_all.py --phase 7 --packs --check-only` (without
   `--phase` it checks only the Phase 1 set).
3. **Check** the install, in this order:
   - `scripts/verify_offline_install.py --require-models --phase 1`;
   - the test suite (§5; expect 1,851 passed);
   - `scripts/check_workflows.py` against a running ComfyUI (expect 39/40 against 1,602 node types now that
     Storyforge's four recipes are gone; 43/44 on machine 2 earlier on 2026-12-12, after child face went: only
     `tryon_mask.json` fails, KI-049);
   - `test_comfy_driver.py`, then one `test_generate.py t2i`.
4. **Bring-up inputs.** The staging test photos and harness are in `/workspace/bringup_inputs/staging/`
   on the pod, not in the repo (944 MB, mostly outputs). Copy at least these, so the next checks reuse
   the same photos and seeds (20261210) and can be compared across machines:
   - `inputs/` (11 MB): three empty rooms, two furnished rooms, two houses, the armchair, the sofa
     and the art-deco reference;
   - `tools/`, `make_inputs.py` and `exp/NOTES.md`.
5. **Record the machine** in a dated `BRINGUP_LOG.md` entry and in §4: GPU and VRAM, driver / CUDA,
   RAM (and any cgroup cap), Ubuntu release, disk. The pod's peaks, timings and OOM holds (§6) were
   measured on that card and RAM limit. On different hardware, re-measure before comparing. If the
   card has more than 16 GB, compare every peak against the design's 16 GB ceiling: the card no longer
   enforces it. Name the machine in each new ledger note.
6. **Pod-only advice** that doesn't apply elsewhere:
   - the container-disk model store and re-downloading after a restart;
   - `localize_comfyui_venv.sh` and `OFFLINE_AI_COMFY_PYTHON_EXE` (only for slow network storage);
   - copying the tree to `/tmp` before running the tests;
   - the `/workspace/.uv-python` route for installing into `env/`.

## 5. How to resume

**Run the app** (Text Hub, Knowledge Base and Image Studio engines real, the rest mock):

```bash
cd OfflineAI          # /workspace/OfflineAI on the pod
OFFLINE_AI_COMPONENT_MODES=vlm=real,embeddings=real,whisper=real,comfy=real,structure=real ./start_offline_ai.sh
# then from your PC: ssh -L 8000:127.0.0.1:8000 <machine>   and open http://127.0.0.1:8000
```

**While changing code or config**, add `--dev` to that command: saving a `.py` file under `backend/`
(`config.py` included) restarts the backend by itself (~13 s here, KI-100), and open pages reload
when the frontend changes or the backend restarts (CSS is swapped in place). ComfyUI keeps running
across those restarts. Stop with Ctrl+C. Details and limits: `docs/INSTALL_LINUX.md` §6.

**After a pod restart (RunPod only):** the app itself needs nothing reinstalled (only rebuilding llama.cpp needs
the CUDA toolkit again, `docs/INSTALL_LINUX.md` §3a). The models in the container-disk store
(everything downloaded on or after 2026-12-09) are gone, though; their symlinks read as missing.
Fetch them again (~61 GB, about 12 minutes here; the v2 IP-Adapter Generate now uses and the two
Q4_K_M out-of-memory fallbacks, KI-106, are among them):

```bash
env/bin/python scripts/download_comfy_models.py --group styles --group tryon \
  --only flux_ip_adapter_v2 --only flux_q4km --only fill_q4km
env/bin/python scripts/download_all.py --phase 7 --packs
```

For fast ComfyUI starts on the pod's network storage, run
`scripts/localize_comfyui_venv.sh` once (~15 min), then
`export OFFLINE_AI_COMFY_PYTHON_EXE=/tmp/oa-local/venv/bin/python` before starting the app. Without
it, every ComfyUI start takes ~10 min there. On a local disk, skip this.

**Adding a package to `env/`:** `env/` has no pip; use uv:
`uv pip install --python env/bin/python <package>`. On the pod, uv isn't on `PATH`, and the system
Python 3.8 has no pip (Debian disables `ensurepip`, so `python3 -m pip install --user uv` fails). Get
`uv` there from a throwaway venv built on the uv-managed Python, then install with it:

```bash
/workspace/.uv-python/cpython-3.12.16-linux-x86_64-gnu/bin/python3.12 -m venv /tmp/uvtool
/tmp/uvtool/bin/pip install uv
/tmp/uvtool/bin/uv pip install --python env/bin/python <package>
```

**Run the tests.** On a machine with a local disk, from the repo root (`pytest` must be in `env/`,
`INSTALL_LINUX.md` §1):

```bash
env/bin/python -m pytest -q
```

The suite runs in mock mode, but the resource meter reads the real card through NVML, and P0-13 once
failed while another job held the GPU (`KNOWN_ISSUES.md` header). Run it with the GPU idle. The last
runs set `CUDA_VISIBLE_DEVICES=""` and `OFFLINE_AI_COMFY_PORT=18188`, so that no test saw the card
or a ComfyUI already answering on 8188.
On the pod, copy the tree to local disk first; on `/workspace` the suite is very slow:

```bash
mkdir -p /tmp/oa && cd /workspace/OfflineAI && \
  tar cf - --exclude=./env --exclude=./engines --exclude=./models_gguf --exclude=./hf_home \
           --exclude=./session_tmp --exclude=./.git . | tar xf - -C /tmp/oa
cd /tmp/oa && /workspace/OfflineAI/env/bin/python -m pytest -q
```

Expected: everything passes (`pytest-timeout` is not installed: don't pass `--timeout`). Last run:
**1,851 passed, 0 failed** on `main` (2026-12-12, on machine 2, run in place, after the core fixes KI-003, KI-002, KI-001, KI-041, KI-042 and KI-011, 7 min 5 s; 1,782 after the Image-to-3D removal, 6 min 44 s; 1,811 after the Storyforge Studio removal, 7 min 12 s, and again in the doc audit the same day, 7 min 15 s; 1,865 in 7 min 37 s with the owner's picks built; 1,857 after the KI-127 and KI-130…KI-133 fixes the same day, 1,847 after the child-face and Convert Voice removal; 1,900 on 2026-12-11 after the KI-128 fix `c228394`). On the pod it takes 12 min with a copy of the venv on
local disk and up to ~45 min with the venv on `/workspace` (give it at least an hour of timeout).
Per-commit results are in `BRINGUP_LOG.md`; the running count is in the `KNOWN_ISSUES.md` header.

**Bring-up scripts** (Linux):

| Script | What |
|---|---|
| `scripts/build_llama_cpp_linux.sh` | build `llama-server` with CUDA |
| `scripts/download_all.py --phase 1` | VLM, bge-m3 and whisper models |
| `scripts/setup_comfyui_linux.sh` | ComfyUI + venv + the 9 node packs, at the tested commits (`LATEST=1` for upstream) |
| `scripts/download_comfy_models.py --list` | every ComfyUI model file: status, and download by `--group` / `--only` |
| `scripts/check_workflows.py` | validate all recipes against the running ComfyUI (no execution) |
| `scripts/localize_comfyui_venv.sh` | copy ComfyUI's venv to local disk for fast starts |
| `scripts/patches/` | local fixes for upstream node packs, applied by `setup_comfyui_linux.sh` |
| `scripts/test_comfy_driver.py`, `test_generate.py`, `test_edit.py`, `test_tryon.py`, `test_subject_infer.py`, `test_faceswap.py`, ... | per-feature smoke matrices (set `OFFLINE_AI_COMPONENT_MODES=comfy=real`; options in `scripts/README.md`) |
| `scripts/test_staging.py` | Virtual Staging (furnish / restyle / exterior / place / multiview) through the real endpoints; needs `OFFLINE_AI_COMPONENT_MODES=comfy=real,structure=real,vlm=real` (KI-108; the VLM for furnish/restyle); `--expect-q4km` asserts the OOM fallback |

## 6a. Done: the owner's scope update (merged into `main`, PR #1)

The owner asked for these changes on 2026-12-08. The work was committed on `scope-update-2026-12` in
logical steps, each commit carrying its docs, and merged into `main` on 2026-12-09
(<https://github.com/LoopWanderer/OfflineAI/pull/1>, a merge commit, so each step's commit is kept).

**Removed** (done, commit "remove features dropped from scope"):

- Image Studio: rPPG heart rate. Video Studio: the Generate mode (text/image/video-to-video; the Wan
  render core stays because Style runs on it, and the staging sweep uses its I2V recipe).
- Atelier: PPT Maker, Dance Coach, Acting Coach; Wedding's Keepsakes tab (MuseTalk talking photo);
  Storyforge's short-clip output.
- With them: their tests, demos, verify checks (Phase 4 now 8 checks, Phase 6 8, Phase 7 9), the
  `COMPONENT_MODE` keys `rppg`/`lip_sync`/`dance_pose`/`acting_ser`/`acting_fer`, five `MODEL_TABLE`
  rows (23 left then; 20 since the 2026-12-12 removals), and the requirements `python-pptx`, `soundfile`, `scipy`, `matplotlib`. Their
  ledger rows are marked `➖ retired`, their KI rows `retired`.

**To add** (not started unless ticked):

- [x] Text Hub: Chatbot and Essay Writer ground on the Knowledge Base only when a toggle is on
  (default off); Translation and Novel Writer never use it. Upload files straight into Chatbot and
  Essay Writer (session-only). New Artist and Musician personas (art and music teachers; can give
  lyrics of existing songs, with an honest note that a 7B model's recall of lyrics is unreliable,
  so pasting or uploading the lyrics is the reliable way). Done in mock mode (commit "Text Hub: KB
  switch, attached files, Artist and Musician"); details in `backend/products/text_hub/README.md`,
  real-model checks DV-276..DV-278.
- [x] Image Studio: an Enhance mode (one-click exposure/colour fix, denoise, sharpen, upscale,
  optional face restore, optional Flux "AI detail" pass). Done in mock mode (commit "Image Studio:
  Enhance mode"); the CPU steps run for real, the model steps reuse the Generate/Edit recipes.
  Details in `backend/products/image_studio/README.md`, real-engine check DV-279.
- [x] Virtual Staging: a Street-View-style 360° look-around of the staged house: from a phone
  panorama or one normal photo (the AI fills the unseen walls), rooms linked by arrows into a tour.
  Done in mock mode (commit "Virtual Staging: look-around tour"); the tour can be exported as one
  offline HTML file. Details in `backend/products/image_studio/virtual_staging/README.md`, real
  checks DV-280…DV-282.
- [x] Video Studio: an "Enhance too" option on Upscale (one exposure/colour correction for the whole
  clip so it cannot flicker, denoise that uses neighbouring frames, sharpen; optional GFPGAN face
  restore per frame). Done in mock mode (commit "Video Studio: Enhance option on Upscale"); the CPU
  steps run for real, face restore reuses Image Studio's GFPGAN recipe. Details in
  `backend/products/video_studio/README.md`, real check DV-283.
- [x] Atelier: Brand Designer (logo and brand kit for a product) and Clothes Designer (upload a
  full-body photo, choose options per garment piece such as neckline and sleeve, the app designs
  matching clothes, then a virtual try-on onto the uploaded person). Done in mock mode (commit
  "Atelier: Brand Designer and Clothes Designer"); no new model. Brand Designer: VLM concept →
  text-free Flux logo marks → a Pillow brand kit with the name set in a real font. Clothes Designer:
  optional VLM read of the photo → Flux designs each piece → layered try-on (BiRefNet outline mask,
  because the automatic masker is KI-049, then CatVTON on FLUX.1-Fill per piece, Real-ESRGAN 2×).
  Phase 6 verify then had 10 checks (P6-09, P6-10); 9 since P6-04 left with Storyforge Studio (2026-12-12). Details in the two sub-module READMEs under
  `backend/products/atelier/`, real checks DV-284…DV-289.

All five items are done in mock mode and merged into `main`. Their real-engine checks
(DV-276…DV-289) are still pending, like the rest of the ledger.

## 6. Next tasks, in order

Done on 2026-12-09: the Generate checks (canny, pose, the forced fp8 → Q5_K_S fallback, the
IP-Adapter strength, then the switch to XLabs' v2 adapter at 0.7; `BRINGUP_LOG.md`), and ComfyUI's
per-prompt limit raised from 600 s to 1800 s (KI-103, fixed). Then the same v1-vs-v2 comparison for
Style transfer and Storyforge (2026-12-09/10): both now load v2, Style at 0.85 and Storyforge at 0.75
(KI-089), and the Style sequential path and the Storyforge fp8 → Q5_K_S switch were measured
(DV-093, DV-226).

Done on 2026-12-10 (`BRINGUP_LOG.md`): the sketch and style checks (DV-090…DV-096; 44/45 recipes
pass `check_workflows.py`, only `tryon_mask.json` fails, KI-049). The Q4_K_M fallback files are
downloaded from `unsloth` and `t8star` (KI-106) and the fallback ran on a real OOM (DV-094). With
the owner's OK: Style with a reference runs one stacked ControlNet + IP-Adapter pass (KI-105; KI-104
no longer applies to Style), Union sketch runs at 0.5 / 0.6 (KI-107), and Brand Designer draws its
marks on light grey with a tighter kit trim (KI-102). MistoLine loads through core ComfyUI (KI-070).
Follow-ups in `KNOWN_ISSUES.md`: KI-089 (Place and Staging still load v1 at 0.9: try v2 when those
features get their real runs), KI-107 (a Union strength sweep; MistoLine renders still read as
illustrations, DV-090), KI-097 (pale fills in the logo cut-out: the flood-fill fix), KI-104 (Staging
and Place still reload every model between passes) and KI-091 (the fallback rarely fires in normal
use).

Done later on 2026-12-10 (`BRINGUP_LOG.md`): Virtual Staging's first real runs, through a new smoke
script, `scripts/test_staging.py`. DV-137 passes (a real Q5_K_S OOM in the furnish geometry pass, retried
and finished on Q4_K_M, pass 2 straight on Q4_K_M), DV-136 passes (the two sequential passes measured
14.52 GB, then 10.1–12.8 GB), DV-135 is partial. Found: the structure maps stay mock under `comfy=real`
(KI-108; the run command now adds `structure=real`), furnish adds no furniture and restyle barely changes
the room at the default fidelity (KI-109), the staging reference doesn't show (KI-111), and a double OOM
ends with ComfyUI's raw torch text (KI-110). Then Place My Furniture: DV-145 passes (a real OOM in the
Fill Q5_K_S placement pass, both passes then on Fill Q4_K_M, 0 pixels changed outside the mask), DV-143
and DV-144 pass; but the placed piece is a generic chair, not the uploaded armchair (KI-113), and with a
larger hold an OOM inside ComfyUI's own VAE-encode retry came back as a device-mismatch error the
fallback doesn't catch (KI-112). Then multi-view: DV-151 passes (a real OOM in angle 1 on Q5_K_S, retried
and finished on Q4_K_M, angles 2 and 3 straight on Q4_K_M), DV-150 passes (the base loaded once, 12.31–12.35
GB per angle) and DV-152 passes (the room LoRA applied). But the angles don't move: each is the staged still
re-rendered from the same viewpoint (KI-115, found on review the same day), and the staged room has no furniture to
compare (KI-109). All three fallback checks are done.
Then DV-135 was finished: `exterior.json` and the `_lora` recipes for furnish, restyle and exterior each ran
once (338–371 s, 14.49–15.04 GB, no unknown node, no download attempt). Exterior keeps the house on its
lines and cleans the facade, but the lawn stays brown and the sky grey (KI-109, DV-140); the interior LoRA
applies but moves the result by only 1–7/255 and slows sampling by 35% (DV-139). Found KI-114: with
ComfyUI started by hand, the driver started a second copy at its first load, which exited on the port clash.
Fixed the same day: the driver now asks the port first and uses a ComfyUI that answers, leaving it running
when the app exits (checked on the pod both ways with a real `removebg` job).
Pass 2 of a staging job spends ~5 of its ~6.7 min reloading models (KI-104).

Decided later on 2026-12-10, with the owner: the fixes to try for the staging quality issues, each to be
compared side by side with the 2026-12-10 result and shown to the owner before a default changes.
KI-115: start the multi-view re-render from the warped still (the warp leaves no empty edges; each angle
is a 1.15–1.45× crop, a reframing rather than parallax; real depth reprojection plus Fill stays in reserve).
(What was done on 2026-12-11 differs in places: see the next paragraph.)
KI-109: end the ControlNets early (`end_percent` ~0.4–0.6, made injectable as for KI-107) and drop the
depth map for furnish, chosen by a sweep; furnishing by Fill-inpainting the floor only if no setting works.
KI-111: one stacked ControlNet + IP-Adapter pass on the v2 adapter, measured on the card (Q4_K_M if it
doesn't fit), after KI-109. KI-113: paste the cutout into the mask and blend it with the Fill pass, v2 as an
extra pull. Also done the same day, in code only (`BRINGUP_LOG.md`): KI-112 (the device-mismatch error
now counts as an OOM, so the fallback runs; verified on the card on 2026-12-11, below),
KI-110 (a plain message when Q4_K_M runs out too) and the Q4_K_M estimates (base = Q5_K_S − 1.4 GB:
9.1 GB, Fill 9.6 GB).

Done on 2026-12-11 (`BRINGUP_LOG.md`; the bring-up material, harness and notes are in
`/workspace/bringup_inputs/staging/`): the staging quality fixes, each compared side by side and shown to the
owner before any default changed. Sweeps showed that ending the ControlNets early or dropping depth doesn't
furnish an empty room, so the owner chose six changes. (1) Furnish Fill-inpaints a band from 45 % of the
height down at depth 0.75. (2) The VLM names the floor and the prompt says to keep it (without it the dining
room's concrete became wood). (3) Place pastes the cutout and blends it with one Fill + IP-Adapter v2 pass
at 1.0, denoise 0.65. (4) Restyle Fill-inpaints from 40 % down at depth 0.5. (5) A VLM description of the
style reference replaces the IP-Adapter pass. (6) Multi-view uses option C (each angle from the warped full
frame, the uncovered strip re-drawn) with the default angles pan left, pan right and step closer. Exterior
is unchanged: no setting worked on two houses × two seeds, so KI-109 stays open for it. Confirmed through
the app (`test_staging.py` with comfy, structure and VLM real): furnish on three empty rooms × two seeds,
restyle on two furnished rooms, a style reference, three placements, the LoRA furnish and a 3-angle
multi-view. Peaks 10.2–11.5 GB VRAM, 8.6–11.2 GB RAM. KI-111, KI-113 and KI-115 are fixed, KI-109 is fixed
for furnish and restyle. DV-148, DV-149 and DV-164 pass; DV-133, DV-134, DV-139, DV-141, DV-142 and DV-161
are partial. Residuals, per seed: a bed in front of the closet, malformed dining chairs; a restyle that
swaps only the low part of the frame; placed pieces whose details drift and whose shadows are faint; pans
that invent a doorway or a sconce in the new strip. KI-116 (ComfyUI's RAM-pressure cache re-encoding the
prompt) is still open.

Then, also on 2026-12-11 (`BRINGUP_LOG.md`): the two on-card re-checks of the 2026-12-10 code fixes. KI-112: a furnish
(`fill_band.json`, the old placement graph, so the DV-145 run B setup: `--highvram`, 5.5 GiB held) hit the same
device-mismatch error on Q5_K_S. The driver now counted it as an OOM, the service freed VRAM and retried on Fill
Q4_K_M, and the job completed in 492 s (ComfyUI ~9.73 GB while sampling). That also forced the `fill_band`
fallback for DV-137. KI-110: with 7.0 GiB held, Q5_K_S and then Q4_K_M ran out of memory, and the job's error was
"Not enough GPU memory to finish this job, even on the smaller model. ...", with torch's text in the log only.

Done on 2026-12-11 on machine 2 (`BRINGUP_LOG.md`, four entries "Machine 2: ..."; harness and inputs in
`~/bringup_inputs/stage2/`, made people only): the rest of the Task 8.3 list. Try-on with painted masks
(DV-097, DV-099…DV-102; a narrow mask leaves the old trousers' edges and the model continues them, KI-122
closed), Edit on a real photo (DV-082…DV-089; Fill follows the photo over a short prompt, KI-121), Custom Subject
with Storyforge's style LoRAs standing in for a subject (DV-112…DV-116; DV-111 partial), face swap
(DV-117…DV-119) and child face after the PuLID patch (KI-118, KI-119; DV-120, DV-121 partial: the age barely
steers, KI-123). Staging: the ten presets and refine-again (DV-134 partial: five read as their style; DV-138
partial: ComfyUI reloads under RAM pressure, KI-116 measured), exteriors (DV-140 partial: curb appeal fails),
placements (DV-141, DV-146, DV-147; a small box breaks the blend, KI-125), touch-up, upscale and the camera
sweep (DV-153…DV-158, after KI-124 and KI-126; KI-127 on the reload key), structure maps (DV-129…DV-132),
Release VRAM and the session wipe (DV-160, DV-163), the overlay check (DV-165), and forced Q4_K_M fallbacks on
Place's one-pass blend and touch-up (DV-145, DV-157) plus Generate's fp8 → Q5_K_S (DV-075). Storyforge: the other
four styles (DV-228 partial: photoreal looks like CGI, KI-129) and a VLM-written 8-page book through the app in
pixar_3d and anime (DV-223, DV-225, DV-226). Fixed: KI-118, KI-119, KI-120, KI-040, KI-124, KI-126, KI-128 (the
idle sweeper unloaded the models of any job longer than five minutes).

Done on 2026-12-12 (`BRINGUP_LOG.md`), at the owner's request: Image Studio's child face (PuLID-Flux) and Audio
Studio's Convert Voice (RVC conversion and train-a-voice) are removed, with their recipe, settings, downloads,
node pack, tests and demos (`demo_faceswap_childface.py` is now `demo_faceswap.py`). Phase 2 verify now has 20
checks and Phase 5 13; Audio Studio has four tabs. Ledger rows DV-120…DV-122 and DV-194…DV-201 are retired, and
KI-050…KI-052, KI-071, KI-118 and KI-123; `OWNER_DECISIONS.md` item 2 is dropped.

Then on 2026-12-12 (`BRINGUP_LOG.md` "Machine 2: the owner's items without the GPU"), the owner said to start
`OWNER_DECISIONS.md`. Done, code and tests only: item 6, KI-127 (the camera sweep reloads the Flux base that was
loaded before it, or nothing); item 5's first half, KI-121's hint in the Edit pane. Fixed: KI-130 (a privacy gap: leaving the Atelier page
wiped no session, because the page sent the card's id, not `atelier_<module>`), KI-131 (Storyforge's
regenerate never reached the seed), KI-132 (Language Teacher's "Export this course" had no handler), KI-133 (the exclusive-lock 503 said
"training in progress" while a Wan video job held the lock).
Doc fixes: §6 item 2 no longer lists KI-040 as open, `VERIFY_PHASE5.md` points at §8 for the swap log, and
`verify_phase5.py` cites DV-210 (not Phase 6's DV-221).
Then Part 2 (`BRINGUP_LOG.md` "Machine 2: unused files deleted"): item 9 and §6 item 4's files deleted, about 2.6 GB;
ComfyUI starts cleanly with nine packs (43/44 recipes against 1,602 node types); a face swap and an Edit face
restore ran with no download line.
Then Part 3 (`BRINGUP_LOG.md` "Machine 2: the owner's comparison sheets"): the sheets for items 1, 4 (two sheets),
3, 5 and 7, one GPU job at a time, no default changed. KI-125: 0.65 breaks the chair between 3.4 % and 6.4 % of the
picture and 0.45 blurs it at 12.8 %, so 0.45 below 10 % is proposed. DV-134: palette "No preference" alone leaves
the four presets weak; stronger preset words make each read as its style. KI-129: the film LoRA gives a real-looking
fox but daylight where the story asks for night or sunrise. KI-121: growing the background mask 16–64 px gives a
real beach for the full prompt. KI-109's exterior: Fill bands keep the house but leave the lawn brown and the sky
grey, as today's recipe does, with or without the palette words; no segmentation model downloaded.
Then the owner chose (`BRINGUP_LOG.md` "the owner's picks built"): "Go with your picks on all five; hide lawn and
sky." Built with tests and confirmed through the app: Place blends a mask under 10 % of the picture at 0.45 (KI-125
fixed); the staging palette defaults to "No preference" and scandinavian, farmhouse, luxury and traditional name
their furniture (DV-134); replace-background grows the background mask 32 px and feathers it 16 (KI-121 fixed, Edit
and Wedding); `exterior.json` is kept and the lawn and sky choices are hidden (KI-109). Storyforge's photoreal waits:
the film LoRA without "natural-light" in its wording still turns the story's night and sunrise into daylight
(`KI-129_photoreal_film2.png`), so the owner confirms before it is built.

Then on 2026-12-12 (`BRINGUP_LOG.md` "Storyforge Studio removed"), at the owner's request: Atelier's Storyforge
Studio is removed, with its backend module and four recipes, page view, settings, the five style LoRAs in the
downloader and the model list, its smoke scripts (`test_storyforge_ip.py`, `test_storyforge_book.py`), demo and
tests. Atelier has four sub-modules. Phase 6 verify has 9 checks: P6-04 is retired and the other ids keep their
meaning. Ledger rows DV-223…DV-231 are retired, and KI-065, KI-120, KI-129 and KI-131; `OWNER_DECISIONS.md` item 3
is dropped, so the owner's film-LoRA question is moot. `demo_atelier.py`, already failing, passes again.

Then on 2026-12-12 (`BRINGUP_LOG.md` "Image-to-3D removed"), at the owner's request: Image Studio's Image-to-3D
(TripoSR) is removed, with its `image_3d/` module and endpoint, its mode button and pane, the three.js turntable
viewer and the two addons only it used (`GLTFLoader.js`, `OrbitControls.js`; the look-around tour keeps
`three.min.js`), its settings, the `image_to_3d` model row (20 rows now) and the `triposr` engine switch (11 now),
the two TripoSR downloads, `demo_image_3d.py`, and its tests. Image Studio has nine modes. With rPPG already gone,
Phase 4 has no features left: `verify_phase4.py` and its test are deleted and `VERIFY_PHASE4.md` is a short
retired note. Ledger rows DV-166…DV-170 and DV-176…DV-178 are retired; no KI row was Image-to-3D's own. TripoSR's
weights were never downloaded on machine 2, so there is nothing to delete here.

1. **The owner's decisions: work through `docs/OWNER_DECISIONS.md`.** On 2026-12-11 the owner approved every
   recommendation on the open calls, and on 2026-12-12 said to start; its status column says where each item
   is. The file has each item's context, the approved
   option, its gate (build it, or a sheet for the owner first) and the steps, plus the owner's standing rules.
   Done: KI-127 (the sweep reloads the base it unloaded), the Edit pane's hint (KI-121), and deleting
   the two "Hero" stub LoRAs and facexlib's unused weight copies (item 9). Sheets built on 2026-12-12 for
   the owner's choices (in `~/bringup_inputs/stage2/sheets/` on machine 2), and the picks built the same day:
   KI-125 (0.45 below 10 %), DV-134 (palette "No preference" and stronger preset words), KI-121 (grow 32 / feather
   16) and KI-109's exterior (recipe kept, lawn and sky hidden). Item 3 (KI-129) is dropped: Storyforge Studio
   was removed on 2026-12-12. Still to run: DV-134's restyle across the presets. KI-116 keeps ComfyUI's default
   cache and waits for the Windows machine.
   - Still pending in Stages 2–3 and needing more than a run: the automatic try-on mask (DV-098: the parked
     CatVTON pack needs detectron2 and a rebuilt recipe, KI-049, owner's OK first), FluxGym training
     (DV-103…DV-110, engine not installed), and the cable-out rows (DV-124, DV-125, DV-127, DV-159, DV-162, and
     DV-131's other half). Two need only a short run or the notes: DV-128 (Generate, then a Text Hub chat,
     watching the swap) and DV-126 (the Phase 2 VRAM table, from the peaks measured so far).
   - Scripts: `scripts/test_sketch_style.py`, `test_tryon.py`, `test_subject_infer.py`,
     `test_faceswap.py` (the real-mode twin of `demo_faceswap.py`, added 2026-12-11).
     (`test_storyforge_ip.py` left with Storyforge Studio on 2026-12-12.) Every smoke script now takes `--timeout` (KI-090 fixed for
     `test_tryon.py` and `test_subject_infer.py` on 2026-12-11), plus `--seed` and `--out`
     (`scripts/README.md`).
   - Run `env/bin/python scripts/check_workflows.py` against a live ComfyUI first: every remaining
     error should be a missing model file.
   - Record peak VRAM and RAM for each, and flip each ledger row (see §7).
2. Work through the high-severity real-only issues in `docs/KNOWN_ISSUES.md` as they come up.
   KI-040 (video outputs) was fixed on 2026-12-11; KI-003 (ComfyUI's input/output folders), KI-002 (a wipe
   cancels the product's running jobs), KI-001 (a running job's models are leased), KI-041 (each ComfyUI run
   has its own WebSocket clientId) and KI-042 (Cancel, Release VRAM and app stop end the whole LoRA trainer) on
   2026-12-12 in mock mode, to be checked on the card (DV-293…DV-297). KI-011 (chat failures) is partly fixed: every
   failure now reaches the chat bubble and the failed message leaves the history (DV-298); the message size cap
   needs a new default, so it waits for the owner.
3. Stages 3–5 (audio, video, the rest): every model is downloaded. That was true on RunPod from 2026-12-09;
   on machine 2 the phase 7 and pack models (FluxGym's T5-XXL, XTTS-v2, ACE-Step, Higgs Audio v2 and its
   tokenizer, SigLIP-2, ColQwen2.5 with its base; ~39 GB) came down on 2026-12-12 and pass the integrity
   check (`BRINGUP_LOG.md` 2026-12-12 "The phase 7 and pack downloads"). Install each
   engine (coqui-tts, ACE-Step, FluxGym), flip it to real, run its smoke
   script. Before the first real XTTS load the owner must accept the CPML (KI-098). FluxGym
   checks out into a folder that already holds its files.
   Video face swap: animated WebP/APNG inputs can't reach ComfyUI's `VHS_LoadVideo` yet (KI-093).
4. Done on 2026-12-12, with the owner's OK: the unused files the child-face and Convert Voice removal left on
   machine 2 are deleted (the PuLID-Flux node pack; `pulid_flux_v0.9.1.safetensors`, AntelopeV2, BiSeNet and
   EVA-CLIP with its cache file; the two mock voice files), with `OWNER_DECISIONS.md` item 9 (the Hero stub
   LoRAs, facexlib's venv copies). About 2.6 GB. ComfyUI starts cleanly without the pack; a face swap and an Edit
   face restore ran with no download line (`BRINGUP_LOG.md` 2026-12-12 "Machine 2: unused files deleted").
5. Done on 2026-12-12, with the owner's OK: the unused files the Storyforge Studio removal left on machine 2 are
   deleted: the five style LoRAs in `engines/comfyui/ComfyUI/models/loras/` (`flux_pixar_3d`, `flux_vector`,
   `flux_cinematic`, `flux_anime`, `flux_realism`; 1.6 GB) and the two copies in Image Studio's LoRA store
   (`cinematic-storyforge-sty`, `anime-storyforge-style-l`, with their `.json`; 0.39 GB). About 2.0 GB. The
   downloader's `--check --group styles` lists only `interior_style` (OK), and Image Studio's LoRA list now holds
   only `interior_style` (`BRINGUP_LOG.md` 2026-12-12 "Machine 2: the Storyforge leftovers deleted"). DV-111's next
   run needs a subject LoRA (Task 2.7) or another upload. Outside the repo, the KI-129 sheets in
   `~/bringup_inputs/stage2/sheets/` and `~/bringup_inputs/stage2/tools/sf_photoreal_*.py` stay; they're harmless.
6. From the 2026-12-12 doc audit (`BRINGUP_LOG.md` 2026-12-12 "Docs audit"). KI-136 is fixed (2026-12-12,
   `BRINGUP_LOG.md` "Machine 2: the doc audit's quick fixes"): the launcher's console now shows the app's INFO
   lines, which the manual checklists read. Then the small ones: KI-134 (the look-around
   tour's first step loads the wrong base), KI-135 (Wedding Music leaves the VLM loaded beside ACE-Step), KI-137
   (the staging description cache survives the session wipe), KI-139…KI-141 (UI polish), KI-142 (the KB's ingest models never idle-unload) and KI-138 (three stale
   demo scripts) are fixed too, with KI-095 (the Text Hub shell demo): all 34 demos pass in mock mode. None was high. The look-around tour (DV-280, DV-281) hasn't run on the card yet.

**Practical notes for the next run** (measured on the pod; on another machine, re-measure, §4a step 5):
on the pod, start each session with `scripts/localize_comfyui_venv.sh`
(after a pod restart) and `export OFFLINE_AI_COMFY_PYTHON_EXE=/tmp/oa-local/venv/bin/python`. The
first job on each new model combination still loads it from `/workspace` (~4 min for fp8 FLUX).
Only one ComfyUI can run at a time (port 8188), so run the smoke scripts one after another.
`test_generate.py` and `test_edit.py` take `--timeout S` (default 1800 s); `test_generate.py` also
takes `--seed`, `--size`, `--image P [P ...]`, `--ip-weight W [W ...]` (a strength sweep with the
models kept loaded), `--out DIR` and `--verbose` (see `scripts/README.md`). To force a genuine CUDA
OOM, start ComfyUI with `OFFLINE_AI_COMFY_EXTRA_ARGS=--highvram`: with the default flags ComfyUI
0.47's dynamic VRAM streams weights instead of running out of memory. For the Q5_K_S jobs that is not
enough on its own (a sketch at 1536² needs only ~13.2 GB): also hold VRAM in a second process
(`torch.empty` on cuda, e.g. 3.5 GiB for that sketch) so that Q5_K_S no longer fits but Q4_K_M, 1.35
GB lighter, does (DV-094). For a staging furnish with a reference at 1024×768 the hold was **2.0 GiB**;
3.0 GiB made the Q4_K_M retry run out of memory too (DV-137). For a placement at 1024×768 it was **5.0 GiB**;
5.5 GiB hit KI-112 instead of a clean OOM (DV-145); with KI-112 fixed, the same 5.5 GiB on a `fill_band` furnish
falls back and finishes on Q4_K_M, and 7.0 GiB sinks both models (KI-110's message; 2026-12-11). For a 3-angle multi-view at 1024×768, also **5.0 GiB**
(DV-151). These holds fit the pod's 16 GB card; on any other card, size them from a run with nothing held: the
flat part of the sampling peak is the working set. Run `scripts/test_staging.py` with
`OFFLINE_AI_COMPONENT_MODES=comfy=real,structure=real,vlm=real` (KI-108; furnish and restyle call the VLM
first, ~35 s to start it, ~2 s a reply). With ComfyUI started by hand, the app uses it
(the log says "ComfyUI already answers on ... but this app did not start it") and leaves it running when the
app exits, so stop it yourself afterwards (KI-114, fixed 2026-12-10).

## 7. Where everything is documented

| Doc | Use it for |
|---|---|
| `README.md` (repo root) | entry point and quick start |
| `docs/PROJECT_STATUS.md` | this page: current state and next steps |
| `docs/BRINGUP_LOG.md` | dated history of real-hardware work, findings and fixes |
| `docs/KNOWN_ISSUES.md` | every known defect (KI-xxx), with severity and status |
| `docs/OWNER_DECISIONS.md` | the owner's approved decisions still to build, with their gates and steps |
| `docs/DEFERRED_VERIFICATION.md` | the ledger of checks that need real hardware (DV-xxx); 🐧 marks Linux passes |
| `docs/INSTALL_LINUX.md` | Linux setup, stage by stage (a new machine: §0 first, and §4a of this page) |
| `docs/INSTALL_OFFLINE.md` | the Windows offline-bundle install (the design's target) |
| `docs/MODEL_SOURCES.md` | every model file: source repo, folder, size, license |
| `docs/COMFYUI_CUSTOM_NODES.md` | ComfyUI node packs and model layout |
| `docs/VERIFY_PHASE0..7.md` | per-phase acceptance checklists |
| `dev_phases/` | the task-by-task build plan, one file per phase |
| `01_PROJECT_DESIGN.md`, `02_DEVELOPMENT_PLAN.md` | design and roadmap |

## 8. Licensing reminder

FLUX.1-dev and everything built on it (fp8/GGUF conversions, Fill, the ControlNets, the
IP-Adapter) is under the **FLUX.1-dev Non-Commercial license**. InSwapper/`buffalo_l` are research-only;
Depth-Anything-V2-Large, the OpenPose weights, `parsing_parsenet.pth` and the CatVTON-Flux LoRA are non-commercial too,
and so are XTTS-v2 (CPML) and CatVTON's DensePose/SCHP files (Storyforge's style LoRAs left with it on
2026-12-12); the interior style LoRA states no license at all. Fine for a personal install; not for a commercial
product. Details: `docs/MODEL_SOURCES.md`.
