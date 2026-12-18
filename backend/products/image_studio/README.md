# Image Studio

All image work: generate, edit, sketch, style transfer, try-on, the Custom
Subject trainer, face swap and Enhance -- plus Virtual Staging as a mode. (The
rPPG heart-rate mode was removed on 2026-12-08; Enhance was added the same day.
The child-face novelty and Image-to-3D (TripoSR) were removed on 2026-12-12.)

- **Design spec:** `01_PROJECT_DESIGN.md §4`
- **Built in:** `dev_phases/PHASE_2_IMAGE_STUDIO_CORE.md`

## Models (`config.MODEL_TABLE`)

The code loads `image_control` (FLUX.1-dev GGUF with ControlNets), `image_facerestore` (GFPGAN), `image_faceswap` (ReActor with InsightFace), `image_inpaint` (FLUX.1-Fill-dev), `image_primary` (FLUX.1-dev), `image_removebg` (BiRefNet), `image_upscale` (Real-ESRGAN), `lora_train` (FluxGym) and `vlm` (Qwen2.5-VL-7B). Virtual Staging adds `image_place` and `image_structure` (`virtual_staging/README.md`). `python scripts/export_product.py image_studio` lists them with their VRAM, files and licences.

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
| Custom Subject — infer | `subject/infer` (+ `subject/lora/upload`, a ready-made LoRA, answered directly) | **Real** (Task 2.8) |
| Face Swap | `faceswap` | **Real** (Task 2.9) |
| Virtual Staging | `staging/...` (see `virtual_staging/README.md`) | **Real** (Phase 3) |
| **Enhance** (exposure/colour, denoise, sharpen, upscale; optional face restore and AI detail) | `POST /api/image_studio/enhance` | **Real** (2026-12-08; seen on the card 2026-12-16, DV-279) |

| File | What it does |
|------|--------------|
| `service.py` | the routes and the job behind each mode; which models a mode loads (`_acquire_edit_models`) |
| `jobs.py` | the background job the page polls |
| `enhance.py` | Enhance's CPU steps (also used by Video Studio's Upscale) |
| `tryon_prep.py` | Try-On: the clothing mask, the garment's picture at the person's size, the text |
| `garment_words.py` | Try-On: what the garment looks like, in words (KI-248) |
| `caption.py` | Custom Subject: the captions and the trigger word |
| `subject_train.py` | Custom Subject: the dataset, the FluxGym run, the LoRA store |
| `subject_infer.py` | Custom Subject: picture from a prompt with a LoRA; checks an uploaded LoRA |
| `virtual_staging/` | Virtual Staging (its own README) |
| `workflows/`, `loras/` | the ComfyUI recipes; the LoRA store (a README in each) |

Limits (`IMAGE_STUDIO_*` in `backend/config.py`): Generate makes pictures of 256 to 2048 px a side
in 1 to 60 steps, at most 4 at a time, from at most 4 uploaded ones; Sketch and Style work at 512
to 1536 px.

Every mode except `tryon/mask` and `subject/lora/upload` (answered directly)
submits a background job the frontend polls at the shared
`GET /api/image_studio/job/{id}`; results are base64 `data:` URLs in the job.
Inputs and results are also kept in the session temp folder
(`session_tmp/image_studio/`), and the app's copies in ComfyUI's `input/` and
`output/` (named `offline_ai_*`) are deleted after each run (KI-003). Leaving the
product wipes them and cancels any running job (KI-002), LoRA training excepted.

**While a job runs (2026-12-12, KI-001).** Its models are leased: a submit that
would unload them is refused at once with HTTP 503 "Busy: the Image Studio
upscale is still running. Try again when it finishes." (each job's plain name is
in `backend/job_names.py`; nothing is queued); starting a LoRA training
then gets 409. Enhance loads its models inside the job, and Virtual Staging all
but its first one (a busy first load, the VLM included, is the 503 since
2026-12-13, KI-147), so there the same conflict can fail the job with that message
instead. A second job
on the models already loaded is accepted. Release VRAM stops every running job and frees everything (it asks first while a job runs);
the Cancel button beside the progress bar stops that job alone.

## Enhance (2026-12-08)

One-click photo enhancer, added at the owner's request. `enhance.py` holds the
CPU steps; `service.py` (`POST /enhance`, `_run_enhance_job`) runs the chain:

1. **Fix exposure and colour** (CPU): one levels stretch for all three channels,
   between the 0.5th and 99.5th percentiles (blended 70/30 with the original; less
   for a picture that would get too bright, none for a nearly flat one), a white
   balance measured on the nearly grey parts only, at half strength (gains limited
   to 0.8–1.25), a gamma (limited to 0.7–1.2) that lifts a mean brightness below
   0.46 and darkens only one above 0.8, a gentle S-curve and +6% saturation. Each
   part is limited, so a good photo barely changes (KI-193).
2. **Denoise** (CPU): OpenCV `fastNlMeansDenoisingColored`, light or strong. "Light"
   is left out when the picture has hardly any noise (`enhance.noise_level`), because it
   would only take fine texture (KI-227).
3. **Sharpen** (CPU): an unsharp mask, 0–1; on a clean picture weaker the sharper it is
   already (`enhance.edge_sharpness`).
4. **AI detail** (optional): `generate_i2i.json` on the fp8 base
   (`image_primary`, ~11 GB) at a low denoise (0.1–0.45, default 0.25), at the
   Edit working size (≤ 1024 px). Above about 0.35 it can change faces and text.
5. **Face restore** (optional): Edit's `facerestore.json` (GFPGAN).
6. **Upscale**: Edit's `upscale.json` (Real-ESRGAN 2x or 4x model, whichever
   reaches the target) to 1x/2x/4x the **original** size, capped at 4096 px on
   the long edge but never smaller than the input (inputs above 6000 px are shrunk
   to 6000 px first and come back at that size). A small step down after the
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
  a `denoise` strength). Without `width` and `height` the result has the photo's own
  shape, at most a megapixel; another size crops the photo (KI-226)
- **reference-guided** — `generate_ref.json` (IP-Adapter with CLIP-vision for
  content/style carry + optional ControlNet Union Pro 2.0 in depth/canny/pose
  mode with the matching `controlnet_aux` preprocessor)

**fp8 → Q5_K_S OOM fallback (§4.3).** Every Generate sub-mode (reference-guided at
1024 px sits closest to the fp8 edge) retries once on a CUDA OOM with the **GGUF Q5_K_S**
(`image_control`) variant (`generate_*_q5ks.json`) of the same recipe and logs
the downgrade. The Model Manager is swapped fp8 → Q5_K_S (the OOM'd fp8 is freed
first) so peak VRAM never stacks the two bases. See `workflows/README.md` for
the recipe/injection details and `scripts/test_generate.py` for the per-sub-mode
manual test matrix (run on the GPU machine).

The recipes, T5→RAM offload node, and every model filename were authored blind in
the sandbox, then checked against a real ComfyUI 0.47.0 (`scripts/check_workflows.py`)
and run on the card in Phase 8, 2026-12-08…11 (`docs/PROJECT_STATUS.md` §2;
`docs/DEFERRED_VERIFICATION.md` rows DV-077…).

## Edit (Task 2.4)

| Endpoint | What it does | Models |
|----------|--------------|--------|
| `POST /inpaint` | repaints the brushed part (a mask is required, else 422); with `outpaint: true` extends the picture by 40 % to one side, or 20 % to each | FLUX.1-Fill fp8 (`image_inpaint`) |
| `POST /removebg` | cuts the subject out; with `replace: true` and a prompt draws a new background behind it | BiRefNet; with `replace` also FLUX.1-Fill |
| `POST /upscale` | 2x or 4x, at most 4096 px on the long edge | Real-ESRGAN |
| `POST /facerestore` | repairs faces, `strength` 0–1 (default 0.7) | GFPGAN |

The FLUX.1-Fill modes work at 1024 px on the long edge, and the result has that size. For a
replaced background the cut-out goes back over the new picture, so the subject stays the photo's
own (KI-232); the edge between them is soft over 8 px (`IMAGE_STUDIO_EDIT_REPLACEBG_MASK_*`).
The three small tools load no Flux base.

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
here, real on the GPU box). Recipes/node names were authored blind, then run on
the card on 2026-12-10 (`docs/DEFERRED_VERIFICATION.md` rows DV-090…DV-096).

## Try-On (Task 2.6)

Virtual try-on (§4.2b) on the **FLUX.1-Fill-dev fp8** base (`image_inpaint`,
**shared with Edit**) + the **CatVTON-Flux LoRA**. The risk register prefers
CatVTON over IDM-VTON on 16GB — a small LoRA on a base already in the bundle vs
~40GB of full IDM-VTON weights — so the meter shows only the ~11GB Fill base.

- **`POST /tryon`** — person + garment (uploaded or designed) + `category`
  (upper/lower/overall) + optional `mask` (the painted manual fallback). CatVTON
  is an inpainting try-on: it regenerates the person's clothing region
  conditioned on the garment concatenated beside them (`tryon.json`), then crops
  back to the person. The garment keeps its shape, with white around it
  (`tryon_prep.fit_garment`). The person is worked on at 768 px at most.
  The text always says what the garment looks like, because its picture alone is often
  not enough (KI-248): the user's own words (`description`), else what the VLM reads from the
  garment's picture before the Fill base loads (`garment_words.py`, kept for the session),
  else the category's general words. Words the VLM copied from the app's own question are
  taken out (KI-256).
- **`POST /tryon/mask`** — auto-detect the clothing region and return the agnostic
  mask. Loads **no Fill base**. The page doesn't use it: no installed node pack provides
  the automatic mask (KI-049, won't fix, 2026-12-15), so **the page asks the user to paint
  the mask**. `POST /tryon` without a `mask` still tries the automatic one, which works in
  mock mode only.

**Mask/densepose prep** (`tryon_prep.build_agnostic_mask`) is one contract with
two implementations (`config.component_mode("tryon_mask")`): **real** runs the
SCHP+DensePose `tryon_mask.json` recipe via the driver; **mock** builds a
deterministic geometric clothing mask (pure Pillow) so the whole flow runs in the
sandbox. The painted mask comes from the Task 2.4 mask-brush canvas. The
**clothes-designer** flow generates a garment via the Generate **T2I** recipe
(`POST /generate`) and feeds it into the garment slot in one click (a frontend
orchestration, no new recipe).

See `workflows/README.md` for the recipe/injection tables and
`scripts/test_tryon.py` for the **2 people × 2 garments** manual test matrix
(mock-runnable here, real on the GPU box); `python scripts/demo_tryon.py` narrates
the flow. Recipes/node names were authored blind; `tryon.json` (painted masks) has
run on the card (2026-12-11; `docs/DEFERRED_VERIFICATION.md` rows DV-097…DV-102),
while `tryon_mask.json` never has (KI-049).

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
   step/loss + a bounded loss-curve history). A second run, or a start while
   another Image Studio job is running (KI-001), is refused with 409; a missing
   FluxGym install with 503 naming the missing files.
4. **On completion** the `.safetensors` moves into the shared **`loras/`
   store** with a JSON sidecar (trigger word, kind, preset, final loss) —
   `GET /subject/loras` lists it, `GET /subject/lora/{id}/download` serves it.

Long-run behaviour: the run + its job live in a **wipe-surviving registry**
(leaving the page never kills an overnight run; the pane re-attaches via
`GET /subject/train/status`); training is NOT idle-policy-governed — only
completion or failure, **`POST /subject/train/cancel`**, **Release VRAM** (the
row's registered unloader), or stopping the app end it; each stops the trainer's
whole process group (KI-042, 2026-12-12; Windows: `taskkill /T /F`). The run's
dataset (the user's photos) is overwritten and deleted when the run ends, and at
the next app start if the app died first; `training_runs/<job-id>/` keeps
`dataset.toml`, `train_command.txt`, `train.log` and `outputs/` for debugging.

The sandbox seam is `config.component_mode("fluxgym")`: **mock** launches
`scripts/mock_fluxgym.py` — a real subprocess emitting kohya-shaped log lines
and writing a valid minimal `.safetensors` — so orchestration/parsing/lock/
store all run for real here; **real** launches the actual FluxGym
venv per `docs/FLUXGYM_SETUP.md` (which also documents the offline install
and the dev-machine train-and-import alternate path). `python
scripts/demo_subject_train.py` narrates the whole flow. Real training works on
Linux since 2026-12-15 (DV-103…DV-110; peak 14 GB); installing FluxGym without a
network hasn't been tried (DV-103).

Between 3 and 30 photos are accepted; 10 or more are better.

## Custom Subject: pictures with a LoRA (Task 2.8)

`POST /subject/infer` draws a picture on Generate's fp8 base (`image_primary`), with a LoRA from
the store when one is picked (`subject_infer.json`, strength 0–1.5, default 0.8), or without
(`generate_t2i.json`). `POST /subject/lora/upload` adds a ready-made `.safetensors` of up to
512 MB to the store after a look at its header. See `loras/README.md`.

## Face Swap (Task 2.9)

`POST /faceswap` puts the face of `source_image` onto `target_image` with ReActor
(`faceswap.json`, about 2 GB, no Flux base), then GFPGAN over the face unless `restore` is false.
