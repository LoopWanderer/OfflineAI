# Image Studio

All image work: generate, edit, try-on, the Custom Subject trainer, face
swap and Enhance -- plus Virtual Staging and Image-to-3D as modes. (The rPPG
heart-rate mode was removed on 2026-12-08; Enhance was added the same day.)

- **Design spec:** `01_PROJECT_DESIGN.md §4`
- **Built in:** `dev_phases/PHASE_2_IMAGE_STUDIO_CORE.md`

## Status

"Real" means the endpoint drives the real engine path (it still runs on mocks in
mock mode). What has been proven on real hardware is in `docs/PROJECT_STATUS.md`.

| Mode | Endpoint | Status |
|------|----------|--------|
| **Generate** (T2I / img2img / reference-guided) | `POST /api/image_studio/generate` | **Real** (Task 2.3) |
| **Edit** (inpaint/outpaint, bg, upscale, face restore) | `inpaint` / `removebg` / `upscale` / `facerestore` | **Real** (Task 2.4) |
| **Sketch → Image** | `POST /api/image_studio/sketch` | **Real** (Task 2.5) |
| **Style Transfer** | `POST /api/image_studio/style` | **Real** (Task 2.5) |
| **Try-On** (CatVTON-Flux) | `tryon` / `tryon/mask` | **Real** (Task 2.6) |
| **Custom Subject — train** (FluxGym + VLM captioning) | `subject/caption` / `subject/train` (+ `train/status`, `train/cancel`, `loras`, `lora/{id}/download`) | **Real** (Task 2.7) |
| Custom Subject — infer | `subject/infer` | **Real** (Task 2.8) |
| Face Swap / child-face | `faceswap` / `childface` | **Real** (Task 2.9) |
| Virtual Staging | `staging/...` (see `virtual_staging/README.md`) | **Real** (Phase 3) |
| Image-to-3D | `image_3d/reconstruct` (see `image_3d/README.md`) | **Real** (Phase 4) |
| **Enhance** (exposure/colour, denoise, sharpen, upscale; optional face restore and AI detail) | `POST /api/image_studio/enhance` | **Real** (2026-12-08; CPU steps run for real, model steps are mock-verified only) |

Every mode submits a background job the frontend polls at the shared
`GET /api/image_studio/job/{id}`; results are base64 `data:` URLs embedded in
the job (no on-disk footprint), wiped on leaving the product.

## Enhance (2026-12-08)

One-click photo enhancer, added at the owner's request. `enhance.py` holds the
CPU steps; `service.py` (`POST /enhance`, `_run_enhance_job`) runs the chain:

1. **Fix exposure and colour** (CPU): per-channel levels between the 0.5th and
   99.5th percentiles (blended 70/30 with the original), grey-world white
   balance at half strength (gains limited to 0.8–1.25), a gamma toward a mean
   luminance of 0.46 (limited to 0.7–1.4), a gentle S-curve and +6% saturation.
   Each part is limited, so a good photo barely changes.
2. **Denoise** (CPU): OpenCV `fastNlMeansDenoisingColored`, light or strong.
3. **Sharpen** (CPU): an unsharp mask, 0–1.
4. **AI detail** (optional): `generate_i2i.json` on the fp8 base
   (`image_primary`, ~11 GB) at a low denoise (0.1–0.45, default 0.25), at the
   Edit working size (≤ 1024 px). Above about 0.35 it can change faces and text.
5. **Face restore** (optional): Edit's `facerestore.json` (GFPGAN).
6. **Upscale**: Edit's `upscale.json` (Real-ESRGAN 2x or 4x model, whichever
   reaches the target) to 1x/2x/4x the **original** size, capped at 4096 px on
   the long edge but never smaller than the input. A small step down after the
   model steps is a local Lanczos resize.

Each model step makes exactly its own key resident (`_acquire_edit_models`), so
the Flux base and the small tools never stack. With AI detail and face restore
off and scale 1 the job is CPU-only and loads nothing. Phone photos are turned
upright from their EXIF orientation first. Inputs above 6000 px are shrunk
before the CPU steps. The model steps drop transparency (ComfyUI works in RGB).
Settings: `config.IMAGE_STUDIO_ENHANCE_*`. Real-hardware checks: DV-279.

## Generate (Task 2.3)

The Flux Generate mode runs on the **fp8** base (`image_primary`) through the
Model Manager (service policy) and the ComfyUI driver (`backend/comfy_driver.py`):

- **text-to-image** — `generate_t2i.json`
- **image-to-image** — `generate_i2i.json` (LoadImage → resize → VAEEncode, with
  a `denoise` strength)
- **reference-guided** — `generate_ref.json` (IP-Adapter with CLIP-vision for
  content/style carry + optional ControlNet Union Pro 2.0 in depth/canny/pose
  mode with the matching `controlnet_aux` preprocessor)

**fp8 → Q5_K_S OOM fallback (§4.3).** Reference-guided at 1024px sits at the fp8
edge; on a CUDA OOM the driver retries once with the **GGUF Q5_K_S**
(`image_control`) variant (`generate_*_q5ks.json`) of the same recipe and logs
the downgrade. The Model Manager is swapped fp8 → Q5_K_S (the OOM'd fp8 is freed
first) so peak VRAM never stacks the two bases. See `workflows/README.md` for
the recipe/injection details and `scripts/test_generate.py` for the per-sub-mode
manual test matrix (run on the GPU machine, Phase 8).

The recipes, T5→RAM offload node, and every model filename are **blind-authored**
from the design doc and `docs/COMFYUI_CUSTOM_NODES.md`, and reconciled on real
hardware in Phase 8 (`dev_phases/01_SANDBOX_WORKFLOW.md` §5;
`docs/DEFERRED_VERIFICATION.md` rows DV-077…).

## Control-heavy: sketch-to-image + style transfer (Task 2.5)

The two tasks the **One Model & Format Rule** (§4.2b) forces onto the Flux GGUF
**Q5_K_S** control base (`image_control`) rather than fp8 — fp8 + a ControlNet
busts 16GB, but Q5_K_S + ControlNet (+ IP-Adapter) ≈13–15GB fits (§4.3).

- **Sketch → Image** (`POST /sketch`) — a rough sketch → a coherent render.
  `sketch.json` (**MistoLine**, the architecture/rooms default) or
  `sketch_union.json` (**Union Pro 2.0**, general) + a `controlnet_aux`
  preprocessor (`mlsd` for straight architectural lines, `lineart`, or
  `scribble`). Single ControlNet pass; peak ≈ base + one ControlNet (~13GB).
- **Style Transfer** (`POST /style`) — restyle while preserving structure.
  `style_cn.json` = Union ControlNet (soft-edge/depth from the **content** image)
  + a style prompt. An **optional** style-reference image adds the XLabs
  IP-Adapter v2 **in the same pass** (`style_stacked.json`: the same ControlNet
  graph, the sampler's model routed through `ApplyFluxIPAdapter`, sampling from
  an empty latent at denoise 1.0). Peak ≈ base + ControlNet + IP-Adapter
  (~14.6GB estimated; 13.8GB measured at 1024², 2026-12-10). Until 2026-12-10
  this ran as sequential passes (ControlNet pass → `/free` → an IP-Adapter
  img2img pass without the ControlNet); that second pass could not show the
  reference without losing the photo's layout (KI-105) and reloaded every model
  (KI-104), and the stack turned out to fit.
  Union sketch jobs run at strength 0.5 / end 0.6 (KI-107): at MistoLine's
  0.85 / 1.0 the Union ControlNet redraws the sketch's lines as wires.

**Q5_K_S → Q4_K_M OOM fallback (§4.3).** On a CUDA OOM the SAME recipe is retried
with the `UnetLoaderGGUF` `unet_name` swapped Q5_K_S → **Q4_K_M** (~6.9GB) — a
param injection, not a second recipe file (`service._q4km_variant`); ComfyUI's
VRAM is freed before the retry. In the sandbox the OOM is forced by raising the resolution
past `config.IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX`.

See `workflows/README.md` for the recipe/injection tables and
`scripts/test_sketch_style.py` for the per-case manual test matrix (mock-runnable
here, real on the GPU box). Recipes/node names are **blind-authored** and
reconciled in Phase 8 (`docs/DEFERRED_VERIFICATION.md` rows DV-090…DV-096).

## Try-On (Task 2.6)

Virtual try-on (§4.2b) on the **FLUX.1-Fill-dev fp8** base (`image_inpaint`,
**shared with Edit**) + the **CatVTON-Flux LoRA**. The risk register prefers
CatVTON over IDM-VTON on 16GB — a small LoRA on a base already in the bundle vs
~40GB of full IDM-VTON weights — so the meter shows only the ~11GB Fill base.

- **`POST /tryon`** — person + garment (uploaded or designed) + `category`
  (upper/lower/overall) + optional `mask` (the painted manual fallback). CatVTON
  is an inpainting try-on: it regenerates the person's clothing region
  conditioned on the garment concatenated beside them (`tryon.json`), then crops
  back to the person.
- **`POST /tryon/mask`** — auto-detect the clothing region and return the agnostic
  mask so the UI can preview it ("automatic first"). Loads **no Fill base**.

**Mask/densepose prep** (`tryon_prep.build_agnostic_mask`) is one contract with
two implementations (`config.component_mode("tryon_mask")`): **real** runs the
SCHP+DensePose `tryon_mask.json` recipe via the driver; **mock** builds a
deterministic geometric clothing mask (pure Pillow) so the whole flow runs in the
sandbox. The **manual fallback** reuses the Task 2.4 mask-brush canvas. The
**clothes-designer** flow generates a garment via the Generate **T2I** recipe
(`POST /generate`) and feeds it into the garment slot in one click (a frontend
orchestration, no new recipe).

See `workflows/README.md` for the recipe/injection tables and
`scripts/test_tryon.py` for the **2 people × 2 garments** manual test matrix
(mock-runnable here, real on the GPU box); `python scripts/demo_tryon.py` narrates
the flow. Recipes/node names (`ImageConcanate`, `CatVTONAutoMasker`, …) are
**blind-authored** and reconciled in Phase 8 (`docs/DEFERRED_VERIFICATION.md` rows
DV-097…DV-102).

## Custom Subject trainer (Task 2.7)

The Person/Object LoRA trainer (§4.2, §4.2b "Custom Subject — training": the
**fp8** base is REQUIRED — GGUF cannot train). The §4.4 journey is enforced by
the endpoint shapes:

1. **`POST /subject/caption`** — the VLM (the design's one brain; FluxGym
   itself would use Florence-2) auto-captions each uploaded image
   (memory-guarded: one image per prompt, downscaled), minting a unique
   **trigger token** (`caption.make_trigger_token`) and prefixing it to every
   one-line caption. Loads the VLM through the Model Manager (service policy).
2. **Review is mandatory** — the UI shows an editable caption table;
   `POST /subject/train` 422s unless the captions pair 1:1 with the images and
   every caption still contains the trigger token.
3. **`POST /subject/train`** — `subject_train.py` builds the kohya dataset
   (images + edited captions + `dataset.toml`, `keep_tokens=1`, shuffle off),
   acquires MODEL_TABLE's `lora_train` row **exclusively**
   (`ModelManager.acquire(..., exclusive=True)` under
   `image_studio_training`) so NOTHING else can load for the hours a run
   takes (other products get a readable 503), and launches the
   FluxGym/kohya `flux_train_network.py` invocation headless in the **16GB
   profile** (adafactor + `--fp8_base` + gradient checkpointing; presets:
   person dim 16 / object dim 8, lr 8e-4, 16/12 epochs — rationale in
   `config.py` §15f). kohya stdout is parsed into the pollable job (epoch/
   step/loss + a bounded loss-curve history).
4. **On completion** the `.safetensors` moves into the shared **`loras/`
   store** with a JSON sidecar (trigger word, kind, preset, final loss) —
   `GET /subject/loras` lists it, `GET /subject/lora/{id}/download` serves it.

Long-run behaviour: the run + its job live in a **wipe-surviving registry**
(leaving the page never kills an overnight run; the pane re-attaches via
`GET /subject/train/status`); training is NOT idle-policy-governed — only
completion, **`POST /subject/train/cancel`**, or **Release VRAM** (the row's
registered unloader kills the subprocess) end it. The run's dataset (the
user's photos) is deleted at terminal state; `training_runs/<job-id>/` keeps
`dataset.toml` + `train_command.txt` + `train.log` for Phase-8 debugging.

The sandbox seam is `config.component_mode("fluxgym")`: **mock** launches
`scripts/mock_fluxgym.py` — a real subprocess emitting kohya-shaped log lines
and writing a valid minimal `.safetensors` — so orchestration/parsing/lock/
store all run for real here; **real** (Phase 8) launches the actual FluxGym
venv per `docs/FLUXGYM_SETUP.md` (which also documents the offline install
and the dev-machine train-and-import alternate path). `python
scripts/demo_subject_train.py` narrates the whole flow; ledger rows
DV-103…DV-110.
