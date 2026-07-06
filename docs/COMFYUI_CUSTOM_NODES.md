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
into `ComfyUI/models/insightface/models/antelopev2/`. ReActor's swap model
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
| `flux-ip-adapter.safetensors` (+ `clip_vision_l.safetensors`) | `models/ipadapter/`, `models/clip_vision/` |
| `catvton-flux-lora.safetensors` | `models/loras/` |
| `RealESRGAN_x4plus.pth`, `GFPGANv1.4.pth`, `BiRefNet.safetensors` | `models/upscale_models/`, `models/facerestore_models/`, `models/birefnet/` |
| `inswapper_128.onnx`, `pulid_flux_v0.9.1.safetensors` | `models/insightface/`, `models/pulid/` |

If a published filename differs from the expected name above, rename the file
to match (or add the real name to `OFFLINE_AI_COMFY_AUX_MODEL_FILES`) and
re-run — the blind-authored names are the Phase-8 reconciliation list.
