# ComfyUI — custom nodes & install-into-portable (offline bundle)

The module reference for `backend/comfy_driver.py` (Task 2.1). It lists the
**custom nodes** every Phase-2/3/6/7 image & video recipe needs and how to
install them (and their models) into the **portable ComfyUI** so the whole
thing runs **fully offline** on the production machine — no `git clone`, no
`pip install` over the internet, nothing that "phones home".

> **Why this is authored blind.** Per `dev_phases/01_SANDBOX_WORKFLOW.md` §5,
> the sandbox has no GPU and no ComfyUI, so the exact node repos, folder
> layout, and model filenames below are transcribed from the design doc
> (`01_PROJECT_DESIGN.md` "Master Download List" + §4.3) and each project's
> README, and are **reconciled on real hardware in Phase 8**
> (`dev_phases/PHASE_8_HARDWARE_BRINGUP.md`). Treat filenames as the expected
> values to confirm, not gospel.

## Reconciled on real hardware (Linux, 2026-12-07)

The blind-authored list below has now been installed and loaded for real on Linux:
ComfyUI **0.47.0** (commit `237920d`), torch 2.15.0+cu132, Python 3.12. Run
`scripts/setup_comfyui_linux.sh` to reproduce it: it checks out ComfyUI and every pack at the commits
below (full hashes in the script; `LATEST=1` takes upstream master instead, untested). torch comes from
PyPI at install time, so a later install may get a newer torch than the one tested. All ten packs import with no errors, and the real
`/object_info` lists 1,606 node types. Every node type the recipes use exists **except
`CatVTONAutoMasker`** (KI-049).

| Pack (folder under `custom_nodes/`) | Repo | Commit tested | Node types the recipes use |
|---|---|---|---|
| `ComfyUI-GGUF` | city96/ComfyUI-GGUF | `6ea2651` | `UnetLoaderGGUF`, `CLIPLoaderGGUF` |
| `ComfyUI-MultiGPU` | pollockjj/ComfyUI-MultiGPU | `37a73fe` | `DualCLIPLoaderGGUFMultiGPU` (T5 on `cpu` = system RAM) |
| `ComfyUI-KJNodes` | kijai/ComfyUI-KJNodes | `a0fc6e4` | `ImageConcanate` (**not in the original list**) |
| `comfyui_controlnet_aux` | Fannovel16/comfyui_controlnet_aux | `c2655d2` | `AIO_Preprocessor` |
| `ComfyUI_BiRefNet_ll` | lldacing/ComfyUI_BiRefNet_ll | `5443a2a` | `LoadRembgByBiRefNetModel`, `RembgByBiRefNet` |
| `ComfyUI-VideoHelperSuite` | Kosinkadink/ComfyUI-VideoHelperSuite | `775ae69` | `VHS_LoadVideo`, `VHS_VideoCombine` (**not in the original list**) |
| `x-flux-comfyui` | XLabs-AI/x-flux-comfyui | `0032855` | `ApplyFluxIPAdapter` (+ `LoadFluxIPAdapter`, see KI-044) |
| `ComfyUI_IPAdapter_plus` | cubiq/ComfyUI_IPAdapter_plus | `a0f451a` | `IPAdapterModelLoader`: the recipes mix this with XLabs' apply node, which can't work (KI-044) |
| `ComfyUI-ReActor` | Gourieff/ComfyUI-ReActor | `a321171` | `ReActorFaceSwap`, `ReActorRestoreFace` |
| `ComfyUI-PuLID-Flux` | balazik/ComfyUI-PuLID-Flux | `a80912f` | `PulidFluxModelLoader`, `PulidFluxInsightFaceLoader`, `PulidFluxEvaClipLoader`, `ApplyPulidFlux` (EVA-CLIP and AntelopeV2 pre-fetched by `download_comfy_models.py --only eva02_clip_l --only antelopev2`, KI-071; patched, KI-118 and KI-119: facexlib reads `models/facedetection/`, so `--only retinaface_r50 --only parsenet --only bisenet` too) |

Differences from the blind list below:

- **Not installed, and not needed:** `MistoControlNet-Flux-dev`. The recipes load MistoLine with core
  `ControlNetLoader`, which supports it natively (`comfy/controlnet.py` detects MistoLine Flux and
  builds `ControlNetFlux(mistoline=True)`); verified on the first real sketch run, 2026-12-10 (KI-070).
  Row 4 and its `git clone` line below are the original blind list; skip them.
- **Added:** `ComfyUI-KJNodes` and `ComfyUI-VideoHelperSuite`. The recipes use their nodes, but the
  original list didn't name them.
- **Downloaded but disabled (2026-12-09):** `Comfyui-CatVTON.disabled`, from
  `pzc163/Comfyui-CatVTON` at `6ffd4a4`, for the automatic try-on mask (KI-049). It is the modified
  official CatVTON node; the official `Zheng-Chong/CatVTON` GitHub repo now returns 404. ComfyUI skips
  folders ending in `.disabled`. Clone it with
  `git clone https://github.com/pzc163/Comfyui-CatVTON custom_nodes/Comfyui-CatVTON.disabled && git -C custom_nodes/Comfyui-CatVTON.disabled checkout 6ffd4a4`.
  Do **not** `pip install -r` its requirements: they pull `xformers` (which replaces torch) and build
  detectron2 v0.6 from git. Its nodes are `LoadCatVTONPipeline`, `LoadAutoMasker`, `CatVTON` and
  `AutoMasker`, not the recipe's `CatVTONAutoMasker`. Its masker models are downloaded
  (`download_comfy_models.py --group tryon`). What enabling it takes is in KI-049: detectron2 +
  DensePose, a patch for SCHP's import-time CUDA build, and a rebuilt `tryon_mask.json`.
- **App LoRA store (KI-099):** `ComfyUI/extra_model_paths.yaml` maps
  `backend/products/image_studio/loras/` as an extra `loras` folder, so the LoRAs the app keeps there
  (trained or uploaded subjects, `interior_style.safetensors`) resolve by filename.
  `setup_comfyui_linux.sh` writes it; on Windows create the same file (its path is relative to
  `ComfyUI/`, so it works on both):

  ```yaml
  offline_ai:
    loras: ../../../backend/products/image_studio/loras
  ```
- **Patched:** two packs need a local patch to run on ComfyUI 0.47. `setup_comfyui_linux.sh` applies
  both. On Windows, apply each by hand from its pack's folder:
  - `x-flux-comfyui`: `scripts/patches/x-flux-comfyui-attn-mask.patch` (KI-088):
    `git apply ..\..\..\..\..\scripts\patches\x-flux-comfyui-attn-mask.patch`.
  - `ComfyUI-PuLID-Flux`: `scripts/patches/ComfyUI-PuLID-Flux-comfy047.patch` (KI-118, KI-119): its
    copy of FLUX's `forward_orig` takes the arguments ComfyUI 0.47 passes, and its face helper reads
    facexlib's detector and parsers from `models/facedetection/` instead of downloading them:
    `git apply ..\..\..\..\..\scripts\patches\ComfyUI-PuLID-Flux-comfy047.patch`.
- **Preprocessor checkpoints:** `comfyui_controlnet_aux` would download its models on first use,
  which fails offline. `download_comfy_models.py --group preproc` puts them in the pack's `ckpts/`
  folder (KI-087).
- **Model folders:** the XLabs IP-Adapter loads from `models/xlabs/ipadapters/`, not
  `models/ipadapter/`. The T5 encoder used is `t5-v1_1-xxl-encoder-Q5_K_M.gguf` in `models/clip/`.
  Every filename, source and folder is now in `scripts/download_comfy_models.py` and
  `docs/MODEL_SOURCES.md`.
- **Linux layout:** no `python_embeded`. ComfyUI is at `engines/comfyui/ComfyUI/` and its venv at
  `engines/comfyui/venv/`, which `config.COMFY_PYTHON_EXE` uses by default on Linux. There's no
  ComfyUI-Manager to switch to offline mode, because it isn't installed.
- **Recipe check:** `scripts/check_workflows.py` validates every recipe against the live
  `/object_info`: node types, required inputs, link types, and allowed values including model
  filenames. It led to the fixes for KI-044 (IP-Adapter), KI-072 (BiRefNet inputs and folder),
  KI-073 (preprocessor and Union type names) and KI-074 (ReActor's first-use downloads). Run it
  after any recipe edit or node-pack update.
- **Cold start:** with these packs, a cold start takes minutes on slow disks (KI-086). Give it
  `OFFLINE_AI_COMFY_STARTUP_TIMEOUT_S=900`; `start_offline_ai.sh` sets this by default.

## Portable layout

The Windows portable unpacks to `engines/comfyui/` (gitignored). The driver
expects:

```
engines/comfyui/
├─ python_embeded/
│  └─ python.exe            # config.COMFY_PYTHON_EXE (the embedded interpreter)
├─ ComfyUI/
│  ├─ main.py               # config.COMFY_MAIN_SCRIPT (the server entry point)
│  ├─ custom_nodes/         # the custom nodes below go here, one folder each
│  ├─ models/               # checkpoints/unet/vae/clip/controlnet/loras/…
│  ├─ input/                # config.COMFY_INPUT_DIR  (uploaded input images)
│  └─ output/               # config.COMFY_OUTPUT_DIR (SaveImage results)
└─ comfyui.log             # config.COMFY_LOG (the driver tees stdout/stderr here)
```

The driver launches it headless (see `ComfyUIManager.build_command`):

```
python_embeded\python.exe -s ComfyUI\main.py \
    --listen 127.0.0.1 --port 8188 \
    --disable-auto-launch --dont-print-server --windows-standalone-build
```

`--listen 127.0.0.1` binds localhost only (never `0.0.0.0`);
`--disable-auto-launch` stops it opening a browser (FastAPI is the only UI).
Extra flags go in `OFFLINE_AI_COMFY_EXTRA_ARGS` (no code edit).

### Turn OFF all network / update behaviour (offline hard requirement)

- **ComfyUI-Manager** (bundled with the portable) is the main phone-home
  surface. Set it to offline: create/edit
  `ComfyUI/user/default/ComfyUI-Manager/config.ini` with

  ```ini
  [default]
  network_mode = offline
  security_level = normal
  ```

  (or set *Manager → network mode → offline* once in the UI on the dev box,
  then copy the config over). Offline mode stops update checks and the
  "install missing nodes" fetch.
- The process also inherits `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`
  (set by `backend/config.set_offline_env()`), so any node that would pull a
  Hugging Face model at runtime fails fast instead of downloading.
- Do **not** pass `--fast` node auto-install flags. Never run
  `ComfyUI-Manager`'s "update all".

## The required custom nodes

Install each into `ComfyUI/custom_nodes/<folder>/`. On the **dev machine
(online)** clone the repo and let the portable install its Python deps into
`python_embeded`; then copy the whole `custom_nodes/` tree (and the models)
to the production machine. Pin a known-good commit on the dev box so the
offline copy is reproducible.

| # | Node (repo) | Folder | Purpose in this project |
|---|-------------|--------|-------------------------|
| 1 | **ComfyUI-GGUF** — `city96/ComfyUI-GGUF` | `ComfyUI-GGUF` | Load Flux **GGUF Q5_K_S** (`UnetLoaderGGUF`) + GGUF T5 (`DualCLIPLoaderGGUF`) for the control-heavy tasks (§4.2b). |
| 1b | **MultiGPU / DisTorch offload** — `pollockjj/ComfyUI-MultiGPU` (a.k.a. the GGUF DisTorch/MultiGPU nodes) | `ComfyUI-MultiGPU` | **Offload the T5 text encoder to system RAM** so the 16GB card holds the Flux base + control models (§4.3 "T5 always offloaded to system RAM"). Provides the `*DistorchMultiGPU` / device-override loader variants. |
| 2 | **controlnet_aux** — `Fannovel16/comfyui_controlnet_aux` | `comfyui_controlnet_aux` | Preprocessors (MLSD / lineart / depth / canny / pose) that feed the ControlNet — sketch-to-image, style transfer, Virtual Staging. |
| 3 | **x-flux-comfyui** — `XLabs-AI/x-flux-comfyui` | `x-flux-comfyui` | Flux **IP-Adapter** (reference / style carry) + XLabs samplers — reference-guided generation, staging. |
| 4 | **MistoControlNet-Flux-dev** — `TheMistoAI/MistoControlNet-Flux-dev` (MistoLine Flux nodes) | `MistoControlNet-Flux-dev` | Lineart / straight-line (MLSD-equivalent) ControlNet for **architecture** — sketch-to-image and Virtual Staging structure. |
| 5 | **ReActor** — `Gourieff/ComfyUI-ReActor` (+ the `Gourieff/ReActor` core, needs InsightFace) | `ComfyUI-ReActor` | **Face swap** (base-independent — no Flux checkpoint loaded); also provides the **`ReActorRestoreFace`** node used for GFPGAN **face restore** (Edit, Task 2.4). |
| 6 | **PuLID-Flux** — `balazik/ComfyUI-PuLID-Flux` (+ EVA-CLIP + InsightFace **AntelopeV2**) | `ComfyUI-PuLID-Flux` | Identity / **child-face "guess" novelty** blend on Flux GGUF Q5_K_S. |
| 7 | **BiRefNet** — `lldacing/ComfyUI_BiRefNet_ll` (or `1038lab/ComfyUI-BiRefNet`) | `ComfyUI_BiRefNet_ll` | **Background removal** (base-independent — no Flux checkpoint). Provides `LoadRembgByBiRefNetModel` + `RembgByBiRefNet` → transparent PNG; Edit removebg / replacebg (Task 2.4). |

> **Base-independent Edit tools (Task 2.4).** **Upscale** uses ComfyUI's **core**
> `UpscaleModelLoader` + `ImageUpscaleWithModel` nodes (no custom node — just the
> Real-ESRGAN `.pth` in `models/upscale_models/`). **Face restore** reuses
> ReActor's `ReActorRestoreFace` (#5) with the GFPGAN model. **Background removal**
> needs the BiRefNet custom node (#7). None of these load a Flux checkpoint —
> their recipes reference only their own small tool file, so a plain upscale /
> restore / remove-bg never pulls the ~11GB base into VRAM (§4.2b).

### Install-into-portable steps (per node)

On the **dev machine (online)**, from `engines/comfyui/`:

```bat
cd ComfyUI\custom_nodes
git clone https://github.com/city96/ComfyUI-GGUF
git clone https://github.com/pollockjj/ComfyUI-MultiGPU
git clone https://github.com/Fannovel16/comfyui_controlnet_aux
git clone https://github.com/XLabs-AI/x-flux-comfyui
git clone https://github.com/TheMistoAI/MistoControlNet-Flux-dev
git clone https://github.com/Gourieff/ComfyUI-ReActor
git clone https://github.com/balazik/ComfyUI-PuLID-Flux
git clone https://github.com/lldacing/ComfyUI_BiRefNet_ll

REM install each node's Python deps INTO the embedded interpreter
cd ..\..
for %%N in (comfyui_controlnet_aux ComfyUI-ReActor ComfyUI-PuLID-Flux ComfyUI-GGUF ComfyUI_BiRefNet_ll) do (
  if exist ComfyUI\custom_nodes\%%N\requirements.txt (
    python_embeded\python.exe -s -m pip install -r ComfyUI\custom_nodes\%%N\requirements.txt
  )
)
```

`ReActor` and `PuLID-Flux` need **InsightFace**; install the matching
`insightface` wheel into `python_embeded` and drop the **AntelopeV2** model
into `ComfyUI/models/insightface/models/antelopev2/` (`download_comfy_models.py --only antelopev2`).
PuLID's EVA02-CLIP-L-336 is read from the Hugging Face cache (`HF_HOME`, which ComfyUI runs with
offline), so `--only eva02_clip_l` downloads it into `hf_home/` rather than `models/`. ReActor's swap model
(`inswapper_128.onnx`) goes in `ComfyUI/models/insightface/`.

### Transfer to the offline production machine

`custom_nodes/` is self-contained once its deps are installed into
`python_embeded`, so the **whole `engines/comfyui/` folder copies verbatim**
to the offline box (part of the `docs/INSTALL_OFFLINE.md` transfer). Verify
with the network cable **out**:

```bat
engines\comfyui\python_embeded\python.exe -s engines\comfyui\ComfyUI\main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch
```

then `curl http://127.0.0.1:8188/system_stats` (200 = ready) and confirm the
custom nodes loaded with **no download attempts** in `comfyui.log`. This is
recorded as a Phase-8 deferred-verification row.

## Where the models live (recipe filenames → folders)

The recipe loader nodes reference these filenames; the driver validates them
against `config.COMFY_AUX_MODEL_FILES` (see `backend/comfy_driver.py
known_model_files()`), and they are fetched by `scripts/download_all.py` on
the dev machine:

| File (expected name — confirm in Phase 8) | ComfyUI folder |
|--------------------------------------------|----------------|
| `flux1-dev-fp8.safetensors` | `models/unet/` (or `checkpoints/`) |
| `flux1-dev-Q5_K_S.gguf` | `models/unet/` |
| `t5xxl_fp16.safetensors` / `t5-v1_1-xxl-encoder-Q5_K_M.gguf` | `models/clip/` (or `text_encoders/`) — offloaded to RAM |
| `clip_l.safetensors` | `models/clip/` |
| `ae.safetensors` (Flux VAE) | `models/vae/` |
| `FLUX.1-dev-ControlNet-Union-Pro-2.0-fp8.safetensors` | `models/controlnet/` |
| `mistoline_flux.dev_v1.safetensors` | `models/controlnet/` |
| `flux-ip-adapter.safetensors` (+ `clip_vision_l.safetensors`) | `models/xlabs/ipadapters/` (XLabs loader; verified), `models/clip_vision/` |
| `flux-ip-adapter-v2.safetensors` (XLabs v2; the same loader reads its 16 image tokens; Generate, Style and Storyforge use it) | `models/xlabs/ipadapters/` (`download_comfy_models.py --only flux_ip_adapter_v2`) |
| `catvton-flux-lora.safetensors` | `models/loras/` (`download_comfy_models.py --only catvton_lora`, from `xiaozaa/catvton-flux-lora-alpha`, renamed) |
| `flux_realism_lora`, `flux_cinematic_lora`, `flux_pixar_3d_lora`, `flux_anime_lora`, `flux_vector_lora` (`.safetensors`, Storyforge styles) | `models/loras/` (`download_comfy_models.py --group styles`; sources in `docs/MODEL_SOURCES.md`) |
| `interior_style.safetensors` | the app's LoRA store `backend/products/image_studio/loras/` (`--only interior_style`), read through `extra_model_paths.yaml` |
| CatVTON masker: `DensePose/model_final_162be9.pkl` (+ 2 yaml), `SCHP/exp-schp-*-{atr,lip}.pth` | the HF cache, `hf_home/hub/models--zhengchong--CatVTON/` (`--group tryon`) |
| `RealESRGAN_x4plus.pth`, `GFPGANv1.4.pth`, `BiRefNet.safetensors` | `models/upscale_models/`, `models/facerestore_models/`, `models/BiRefNet/` (capital; case matters on Linux) |
| `inswapper_128.onnx`, `pulid_flux_v0.9.1.safetensors` | `models/insightface/`, `models/pulid/` |

If a published filename differs from the expected name above, rename the file
to match (or add the real name to `OFFLINE_AI_COMFY_AUX_MODEL_FILES`) and
re-run — the blind-authored names are the Phase-8 reconciliation list.
