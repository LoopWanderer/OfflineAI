# Image Studio — ComfyUI workflow recipes

This folder holds the **API-format ComfyUI workflow JSON "recipes"** the
`backend/comfy_driver.py` engine wrapper runs (Task 2.1). Each mode's endpoint
(Generate / Edit / Try-On / … — Tasks 2.3+) loads a recipe here, injects
per-request parameters, and submits it. Phases 3, 6 and 7 reuse the same
driver; they only add more recipes.

## What "API format" means

Export a workflow from ComfyUI with **Save (API Format)** (enable *Settings →
Enable Dev mode Options* first). That produces a flat JSON object mapping
**node id → node**:

```json
{
  "6": {
    "class_type": "CLIPTextEncode",
    "inputs": { "text": "a photo of ...", "clip": ["11", 0] },
    "_meta": { "title": "Positive Prompt" }
  }
}
```

The driver **rejects** the UI-graph "Save" format (the one with `"nodes"` and
`"links"` arrays) — it points you back to *Save (API Format)*.

## Parameter injection (address nodes by id or title)

The driver injects request values by **node id** or by **`_meta.title`**
(`comfy_driver.inject_params`). Give the nodes you want to drive stable,
descriptive titles in ComfyUI, then address them from Python. All of these are
equivalent ways to set a field:

```python
from backend import comfy_driver

# canonical list form
comfy_driver.run_workflow("…/generate_t2i.json", [
    {"title": "Positive Prompt", "inputs": {"text": prompt}},
    {"id": "3", "inputs": {"seed": seed, "denoise": 0.6}},
])

# dict sugar — {selector: {field: value}}
comfy_driver.run_workflow("…/generate_t2i.json", {
    "title:Positive Prompt": {"text": prompt},
    "3": {"seed": seed},
})
```

Selectors: a raw id (`"3"` / `"#3"`), `"title:<title>"`, `"class:<class_type>"`,
or a bare string tried as id-then-title. Injecting into a node/field that does
not exist raises a readable `ComfyWorkflowError` listing the available
ids/titles/inputs — so a typo fails fast instead of silently doing nothing.

Input **images** are uploaded first (`comfy_driver.upload_image` → ComfyUI
`/upload/image`) and the returned name injected into a LoadImage node; the
`input_images={selector: local_path}` argument to `run_workflow` does both in
one step.

## Model files must be in the offline-bundle manifest

Loader nodes (`UNETLoader`, `CheckpointLoaderSimple`, `VAELoader`,
`DualCLIPLoader`, `ControlNetLoader`, `LoraLoader`, …) reference model
**filenames**. The driver validates every referenced filename against the
offline bundle manifest (`MODEL_TABLE` base files ∪ `config.COMFY_AUX_MODEL_FILES`).
In the sandbox (mock mode) an unknown filename is a hard error; add the file to
`config.COMFY_AUX_MODEL_FILES` when a new recipe needs a new toolkit model, and
ship it in the bundle (`scripts/download_all.py`). The custom nodes those
recipes need (ComfyUI-GGUF, controlnet_aux, x-flux-comfyui, MistoControlNet,
ReActor, PuLID-Flux) are documented in
[`docs/COMFYUI_CUSTOM_NODES.md`](../../../../docs/COMFYUI_CUSTOM_NODES.md).

## `trivial.json`

`trivial.json` is the Task-2.1 driver smoke-test recipe: `EmptyImage` →
`SaveImage`. It uses **no model weights**, so it round-trips on any ComfyUI
(and in mock mode) — `scripts/test_comfy_driver.py` runs it to prove submit →
progress events → fetch-image end to end.

Injectable nodes in `trivial.json`:

| Node | Title | Injectable inputs |
|------|-------|-------------------|
| `1` | `Canvas` | `width`, `height`, `batch_size`, `color` |
| `2` | `Save` | `filename_prefix` |

## Generate recipes (Task 2.3)

The Flux **Generate** mode (`backend/products/image_studio/service.py`
`generate`). All three run on the **fp8** base (`image_primary`) with the shared
T5 (GGUF, offloaded to system RAM via the ComfyUI-MultiGPU
`DualCLIPLoaderGGUFMultiGPU` `device=cpu` loader) + `clip_l` + the Flux VAE
(`ae.safetensors`). Sampler defaults follow Flux.1-dev norms: `cfg=1.0`,
`sampler_name=euler`, `scheduler=simple`, guidance 3.5, ~25 steps.

| Recipe | Sub-mode | Adds |
|--------|----------|------|
| `generate_t2i.json` | text-to-image | — (EmptySD3LatentImage → KSampler) |
| `generate_i2i.json` | image-to-image | `LoadImage` → `ImageScale` → `VAEEncode`; `denoise` strength |
| `generate_ref.json` | reference-guided | IP-Adapter (CLIP-vision) + **optional** ControlNet Union Pro 2.0 (depth/canny/pose) with the matching `AIO_Preprocessor` |

### The fp8 → Q5_K_S OOM fallback (§4.3)

Reference-guided at 1024px sits at the fp8 edge. Each fp8 recipe has a **GGUF
Q5_K_S** sibling — `generate_t2i_q5ks.json`, `generate_i2i_q5ks.json`,
`generate_ref_q5ks.json` — that differs **only** in the diffusion-loader node
(`UNETLoader` `flux1-dev-fp8.safetensors` → `UnetLoaderGGUF`
`flux1-dev-Q5_K_S.gguf`, plus that node's own title and the `SaveImage`
`filename_prefix` — none of which is an injection target). Every
**injection-target `_meta.title`** is byte-identical across the pair, so ONE
param set injects into both. `tests/test_image_studio.py` asserts this
pair-equivalence so the two variants can't silently drift. On a `ComfyOutOfMemoryError` the service's
`comfy_driver.run_workflow_with_fallback(primary_fp8, fallback_q5ks, …)` retries
once on the Q5_K_S variant and logs the downgrade (the Model Manager is swapped
`image_primary` → `image_control`, freeing the fp8 first, so peak VRAM never
stacks the two bases). In the sandbox the fallback is forced by **raising the
resolution** to/above `config.IMAGE_STUDIO_GEN_FP8_OOM_EDGE_PX` (default 1536),
which appends an OOM sentinel node to the fp8 primary so the mock raises the
typed exception.

### Injectable nodes (titles — stable across the fp8 / Q5_K_S pair)

| Title | Node type | Injectable inputs | Used by |
|-------|-----------|-------------------|---------|
| `Positive Prompt` | `CLIPTextEncode` | `text` | all |
| `Flux Guidance` | `FluxGuidance` | `guidance` | all |
| `Empty Latent` | `EmptySD3LatentImage` | `width`, `height`, `batch_size` | t2i, reference |
| `Resize Input` | `ImageScale` | `width`, `height` | i2i |
| `Sampler` | `KSampler` | `seed`, `steps`, `denoise` | all |
| `Input Image` | `LoadImage` | `image` (uploaded) | i2i |
| `Reference Image` | `LoadImage` | `image` (uploaded) | reference |
| `Control Image` | `LoadImage` | `image` (uploaded) | reference |
| `Load IP-Adapter` | `LoadFluxIPAdapter` | `ipadatper` (sic; `config.IMAGE_STUDIO_GEN_IP_ADAPTER`) | reference |
| `IP-Adapter Apply` | `ApplyFluxIPAdapter` | `ip_scale` | reference |
| `Union Type` | `SetUnionControlNetType` | `type` (depth/canny/openpose) | reference |
| `Structure Preprocessor` | `AIO_Preprocessor` | `preprocessor` | reference |
| `Apply ControlNet` | `ControlNetApplyAdvanced` | `strength` (0 = ControlNet off) | reference |
| `Save` | `SaveImage` | `filename_prefix` | all |

Input **images** are addressed via `run_workflow(input_images={selector: path})`:
i2i injects into `Input Image`; reference injects the IP-Adapter source into
`Reference Image` and the structure source into `Control Image` (the first
uploaded image, or the second if two are supplied). When `control="none"` the
service injects ControlNet `strength=0` so the structure pass is inert — but
because the graph is static, the ControlNet Union model + the preprocessor node
still **load and run** on real hardware, just with nulled influence. Skipping
that VRAM/compute for the IP-Adapter-only case (a separate ControlNet-free
reference recipe, or runtime node-pruning) is a **Phase-8 optimisation**, not
wired here — the sandbox validates the single-recipe path.

> **Blind-authored, reconciled in Phase 8** (`dev_phases/01_SANDBOX_WORKFLOW.md`
> §5). The XLabs IP-Adapter apply node (`ApplyFluxIPAdapter`), the ControlNet
> Union `type` node, the `controlnet_aux` preprocessor names, and the
> MultiGPU/DisTorch T5-offload loader are the expected values to confirm on real
> hardware — see `docs/DEFERRED_VERIFICATION.md` (DV-077…) and
> `docs/COMFYUI_CUSTOM_NODES.md`. The sandbox validates that every referenced
> model **filename** is in the offline-bundle manifest and that every injection
> target resolves; node *behaviour* is Phase-8 work.

## Edit recipes (Task 2.4)

The **Edit** mode (`backend/products/image_studio/service.py` `inpaint` /
`removebg` / `upscale` / `facerestore` endpoints). The design's **One Model &
Format Rule** (§4.2b) splits these into two groups:

| Recipe | Sub-mode | Base | Model keys acquired |
|--------|----------|------|---------------------|
| `inpaint.json` | inpaint (painted mask) | FLUX.1-Fill-dev **fp8** | `image_inpaint` |
| `outpaint.json` | outpaint (canvas padding) | FLUX.1-Fill-dev **fp8** | `image_inpaint` |
| `replacebg.json` | background replacement | BiRefNet → FLUX.1-Fill **fp8** | `image_removebg` + `image_inpaint` |
| `removebg.json` | background removal | **base-independent** (BiRefNet) | `image_removebg` |
| `upscale.json` | 2×/4× upscale | **base-independent** (Real-ESRGAN) | `image_upscale` |
| `facerestore.json` | face/blemish restore | **base-independent** (GFPGAN) | `image_facerestore` |

**The critical rule** (`01_PROJECT_DESIGN.md` §4.2b "Base-independent"): the
`removebg` / `upscale` / `facerestore` recipes load **NO Flux checkpoint** — they
reference only their small tool file (`BiRefNet.safetensors` /
`RealESRGAN_x{2,4}plus.pth` / `GFPGANv1.4.pth`), and each is its own small
`MODEL_TABLE` row, so acquiring one never pulls the ~11GB base into VRAM. The
service's `_acquire_edit_models` makes **exactly** the sub-mode's keys resident
(unloading a heavier base left over from Generate or another Edit sub-mode
first), so the VRAM meter shows only the active tool. `tests/test_image_studio.py`
asserts `removebg`/`upscale`/`facerestore` reference no `flux1-*` file and that
each runs with the Flux/Fill base unloaded.

### FLUX.1-Fill-dev inpaint / outpaint

Both use the Fill base (`flux1-fill-dev-fp8.safetensors`) + the shared
RAM-offloaded T5 + `clip_l` + VAE, and the core **`InpaintModelConditioning`**
node (positive/negative/vae/pixels/mask → conditioning + a masked latent).
Fill wants a higher guidance (~30) than plain generation. **Inpaint** consumes
the frontend brush canvas's **painted mask** (`Mask Image` LoadImage →
`ImageToMask`; white = the region to regenerate) — the endpoint **requires** it,
so inpaint respects the brushed region precisely. **Outpaint** has no painted
mask: `ImagePadForOutpaint` extends the canvas in the chosen direction and emits
both the padded image and the fill mask; the service injects the per-side pad
pixels and the padded output size.

Injectable nodes:

| Title | Node type | Injectable inputs | Recipe(s) |
|-------|-----------|-------------------|-----------|
| `Positive Prompt` | `CLIPTextEncode` | `text` | inpaint, outpaint, replacebg |
| `Flux Guidance` | `FluxGuidance` | `guidance` | inpaint, outpaint, replacebg |
| `Sampler` | `KSampler` | `seed`, `steps`, `denoise` | inpaint, outpaint, replacebg |
| `Resize Input` | `ImageScale` | `width`, `height` (working res) | inpaint, outpaint, replacebg |
| `Resize Mask` | `ImageScale` | `width`, `height` | inpaint |
| `Pad For Outpaint` | `ImagePadForOutpaint` | `left`, `top`, `right`, `bottom`, `feathering` | outpaint |
| `Resize Result` | `ImageScale` | `width`, `height` (padded canvas) | outpaint |
| `Input Image` | `LoadImage` | `image` (uploaded) | all |
| `Mask Image` | `LoadImage` | `image` (uploaded mask) | inpaint |

### Base-independent tools

- **`removebg.json`** — `LoadRembgByBiRefNetModel` + `RembgByBiRefNet` → an
  RGBA (transparent-background) image. No Flux.
- **`replacebg.json`** — the removal pass, then `InvertMask` (the background
  region) → `InpaintModelConditioning` → FLUX.1-Fill regenerates ONLY the
  background from the prompt, preserving the subject. Loads BiRefNet + Fill.
- **`upscale.json`** — `UpscaleModelLoader` (`Load Upscaler`, `model_name`
  injected: `RealESRGAN_x2plus.pth` for 2×, `RealESRGAN_x4plus.pth` for 4×) →
  `ImageUpscaleWithModel` → `ImageScale` (`Resize To Target`, `width`/`height` =
  input×scale). No Flux.
- **`facerestore.json`** — `ReActorRestoreFace` (`Restore Face (GFPGAN)`,
  `model="GFPGANv1.4.pth"`, `visibility` = the strength control injected). No Flux.

> **Blind-authored, reconciled in Phase 8** (§5). The BiRefNet loader/apply
> classes (`LoadRembgByBiRefNetModel`/`RembgByBiRefNet`), the ReActor
> `ReActorRestoreFace` face-restore node + its `facedetection`/`visibility`
> widgets, the `InpaintModelConditioning`/`ImagePadForOutpaint` core-node
> behaviour, and the model filenames (`flux1-fill-dev-fp8.safetensors`,
> `RealESRGAN_x{2,4}plus.pth`, `GFPGANv1.4.pth`, `BiRefNet.safetensors`) are the
> expected values to confirm on real hardware — see `docs/DEFERRED_VERIFICATION.md`
> (DV-082…DV-089) and `docs/COMFYUI_CUSTOM_NODES.md`.

## Control-heavy recipes (Task 2.5): sketch-to-image + style transfer

The two Phase-2 tasks the **One Model & Format Rule** (`01_PROJECT_DESIGN.md`
§4.2b) forces onto the **Flux.1-dev GGUF Q5_K_S** base (`image_control`) rather
than fp8 (`backend/products/image_studio/service.py` `sketch` / `style`
endpoints). The reason (§4.3 "Why the split exists"): fp8 + a ControlNet
≈16–18GB **busts** 16GB, but **Q5_K_S + ControlNet (+ IP-Adapter) ≈13–15GB
fits**. All four recipes load the Flux GGUF via `UnetLoaderGGUF` + the shared T5
(GGUF, offloaded to RAM via `DualCLIPLoaderGGUFMultiGPU` `device=cpu`) + `clip_l`
+ the Flux VAE — the same loader block as `generate_ref_q5ks.json`.

| Recipe | Task | Base | Adds |
|--------|------|------|------|
| `sketch.json` | sketch-to-image (default) | Q5_K_S | **MistoLine** ControlNet (`mistoline_flux.dev_v1.safetensors`) + an `AIO_Preprocessor` line map. No union-type node (MistoLine is a dedicated lineart CN). |
| `sketch_union.json` | sketch-to-image (alt) | Q5_K_S | **Union Pro 2.0** ControlNet + `SetUnionControlNetType` + `AIO_Preprocessor`. |
| `style_cn.json` | style transfer — no reference | Q5_K_S | Union ControlNet (soft-edge/depth from the **content** image) + the style prompt, from an empty latent. |
| `style_stacked.json` | style transfer — with a reference | Q5_K_S | `style_cn.json` **plus** the **IP-Adapter** (`flux-ip-adapter-v2.safetensors` since 2026-12-10, `config.IMAGE_STUDIO_STYLE_IP_ADAPTER` injected into `Load IP-Adapter` per job; + CLIP-vision) in the same graph: the sampler's model goes through `IP-Adapter Apply`, from an empty latent at denoise 1.0. Replaced `style_cn_ip.json` (2026-12-10, KI-105). |

### Sketch-to-image (single ControlNet pass)

A `controlnet_aux` preprocessor (`M-LSDPreprocessor` for straight architectural
lines — the default for a room sketch — or `LineArtPreprocessor` / `Scribble`)
cleans the user's sketch into a line map; MistoLine (architecture; "replaces
SDXL's MLSD") or Union Pro 2.0 conditions Flux on it. Generated from an empty
latent guided by the lines + prompt (ControlNet-only, no IP-Adapter). Peak VRAM
≈ base + one ControlNet.

### Style transfer: one stacked pass (KI-105, 2026-12-10)

Style transfer preserves the **content** image's structure (Union ControlNet in
soft-edge/depth mode) while the style prompt sets the look. An **optional** style
reference image adds IP-Adapter, and `_run_style_job` in `service.py` then runs
`style_stacked.json`: the ControlNet and the IP-Adapter together in **one pass**,
from an empty latent at denoise 1.0. The ControlNet holds the layout; the
IP-Adapter carries the reference's colours and brushwork. Peak VRAM = base +
ControlNet + IP-Adapter ≈14.6GB estimated, **13.8GB measured** at 1024² on the
RTX 2000 Ada (2026-12-10). `job.meta` carries `stacked`, `est_peak_vram_gb`,
`base` and `downgraded`; `sequential_passes` is always false now.

The design (§4.3) split the two into sequential passes (ControlNet pass →
`/free` → an IP-Adapter img2img pass with no ControlNet) so they would never
co-reside. On hardware that second pass could not show the reference without
losing the photo: at denoise 0.65–0.8 the reference barely showed, and at 0.9
the layout broke (KI-105). The split also reloaded every model after the
`/free` (KI-104). Holding the ControlNet through the IP-Adapter showed the
reference fully at denoise 1.0 with the layout intact, and it fits.

### The Q5_K_S → Q4_K_M OOM fallback (§4.3)

Unlike Generate's fp8→Q5_K_S fallback (which swaps the loader **node type**, so
it needs a second recipe file), the control fallback swaps only the
`UnetLoaderGGUF` **`unet_name`** widget `flux1-dev-Q5_K_S.gguf` →
`flux1-dev-Q4_K_M.gguf` (~6.9GB) — a param injection on the SAME recipe
(`service._q4km_variant`). On a `ComfyOutOfMemoryError` the service frees
ComfyUI's VRAM and retries the pass once on Q4_K_M. The Q4_K_M files
(`flux1-dev-Q4_K_M.gguf`, `flux1-fill-dev-Q4_K_M.gguf`) are in
`scripts/download_comfy_models.py` since 2026-12-10 (KI-106). In the
sandbox the OOM is forced by **raising the resolution** to/above
`config.IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX` (default 1536), which appends an OOM
sentinel to the Q5_K_S primary so the mock raises the typed exception.

### Injectable nodes (titles)

| Title | Node type | Injectable inputs | Recipe(s) |
|-------|-----------|-------------------|-----------|
| `Load Diffusion Model` | `UnetLoaderGGUF` | `unet_name` (Q5_K_S ↔ Q4_K_M fallback) | all four |
| `Positive Prompt` | `CLIPTextEncode` | `text` (sketch prompt / style prompt) | all four |
| `Flux Guidance` | `FluxGuidance` | `guidance` | all four |
| `Sampler` | `KSampler` | `seed`, `steps`, `denoise` | all four |
| `Empty Latent` | `EmptySD3LatentImage` | `width`, `height`, `batch_size` | all four |
| `Line Preprocessor` | `AIO_Preprocessor` | `preprocessor` (MLSD/lineart/scribble) | sketch, sketch_union |
| `Structure Preprocessor` | `AIO_Preprocessor` | `preprocessor` (HED/depth) | style_cn, style_stacked |
| `Union Type` | `SetUnionControlNetType` | `type` | sketch_union, style_cn, style_stacked |
| `Apply ControlNet` | `ControlNetApplyAdvanced` | `strength`, `end_percent` (sketch: MistoLine 0.85 / 1.0, Union 0.5 / 0.6, KI-107) | all four |
| `Load IP-Adapter` | `LoadFluxIPAdapter` | `ipadatper` (sic) | style_stacked |
| `IP-Adapter Apply` | `ApplyFluxIPAdapter` | `ip_scale` | style_stacked |
| `Save` | `SaveImage` | `filename_prefix` | all four |

Input **images** via `run_workflow(input_images={selector: path})`: the sketch →
`Sketch Image`; the style content → `Content Image`; the style reference →
`Style Reference`.

> **Checked against a real ComfyUI 0.47.0 on 2026-12-07** (`scripts/check_workflows.py`):
> the node, input and type names below now match the installed packs. The IP-Adapter graphs
> load with XLabs `LoadFluxIPAdapter` → `ApplyFluxIPAdapter` (`ip_scale`); see KI-044, KI-073
> and KI-070 in `docs/KNOWN_ISSUES.md`. Originally blind-authored (§5). The MistoLine apply graph
> (dedicated `ControlNetLoader` + core `ControlNetApplyAdvanced`), the
> `AIO_Preprocessor` preprocessor names (`M-LSDPreprocessor` / `LineArtPreprocessor`
> / `ScribblePreprocessor` / `HEDPreprocessor` / `DepthAnythingV2Preprocessor`),
> the `SetUnionControlNetType` `type` strings (`canny/lineart/anime_lineart/mlsd` for the sketch
> line group, `hed/pidi/scribble/ted` / `depth` for style), the XLabs `ApplyFluxIPAdapter`
> node, and the filenames (`flux1-dev-Q5_K_S.gguf`, `flux1-dev-Q4_K_M.gguf`,
> `mistoline_flux.dev_v1.safetensors`,
> `FLUX.1-dev-ControlNet-Union-Pro-2.0-fp8.safetensors`,
> `flux-ip-adapter-v2.safetensors`, `clip_vision_l.safetensors`) are the expected
> values to confirm on real hardware — see `docs/DEFERRED_VERIFICATION.md`
> (DV-090…DV-096) and `docs/COMFYUI_CUSTOM_NODES.md`.

## Try-On recipes (Task 2.6): CatVTON-Flux on FLUX.1-Fill-dev

Virtual try-on (`01_PROJECT_DESIGN.md` §4.2 "Try-On", §4.2b "Virtual try-on":
FLUX.1-Fill-dev fp8 + the **CatVTON-Flux LoRA** + mask/densepose prep). The
risk-register note prefers **CatVTON over IDM-VTON on 16GB**: CatVTON is a small
LoRA on the FLUX.1-Fill-dev base (`image_inpaint`, **shared with Edit**) — full
IDM-VTON weights need ~40GB — so the meter shows only the ~11GB Fill base. Driven
by `service.py`'s `tryon` / `tryon/mask` endpoints + the mask/densepose prep
helper `tryon_prep.py`.

| Recipe | Task | Base | Adds |
|--------|------|------|------|
| `tryon.json` | virtual try-on | FLUX.1-Fill-dev **fp8** (`image_inpaint`) | **CatVTON-Flux LoRA** (`LoraLoaderModelOnly`), garment concatenated beside the person, masked Fill inpaint of the clothing region, crop back to the person |
| `tryon_mask.json` | automatic agnostic mask | **base-independent** (SCHP + DensePose) | the CatVTON automasker (`CatVTONAutoMasker`) → agnostic clothing mask by `cloth_type`; loads **no Flux base** |

### How CatVTON-Flux try-on works (`tryon.json`)

CatVTON is an **inpainting** try-on: it regenerates the person's clothing region
conditioned on the garment. The garment is **concatenated beside the person**
(`ImageConcanate`, direction `right`) so the model can copy its texture; the
agnostic mask (person's clothes) sits on the **left half** of a double-wide
zero-mask canvas (`SolidMask` at 2× the working width + `MaskComposite` at x=0),
so the garment half is never repainted. `InpaintModelConditioning` (the FLUX.1-Fill
conditioning) + `KSampler` on the CatVTON-LoRA'd model regenerate the masked
region; the result is cropped back to the **person half** (`ImageCrop`). The
CatVTON LoRA attaches with `LoraLoaderModelOnly` (`catvton-flux-lora.safetensors`)
— it is **not** a separate Model-Manager row, so acquiring `image_inpaint` is the
only load (< 16GB throughout). Working resolution is kept conservative
(`IMAGE_STUDIO_TRYON_MAX_EDGE`, 768) because the concat doubles the canvas width.

### The agnostic mask: automatic first, manual fallback (`tryon_mask.json`)

The clothing region to repaint is built the way the CatVTON automasker does it —
**SCHP human-parsing + DensePose**, parameterised by garment `cloth_type`
(`upper` / `lower` / `overall`). `tryon_prep.build_agnostic_mask` is the contract
with two implementations (`config.component_mode("tryon_mask")`):

- **real** → runs `tryon_mask.json` (`CatVTONAutoMasker`) via the driver; loads
  only the small SCHP/DensePose weights, never the Fill base;
- **mock** → a deterministic **geometric** clothing mask (pure Pillow) over the
  category's body band, so the whole flow (auto-mask preview, manual fallback,
  Fill inpaint) runs end to end in the sandbox and is assertable in tests.

The **manual fallback** reuses the Task 2.4 mask-brush canvas: a painted mask,
passed as `mask`, is used directly instead of auto-detecting.

### Injectable nodes (titles)

| Title | Node type | Injectable inputs | Recipe |
|-------|-----------|-------------------|--------|
| `Load Fill Model (fp8)` | `UNETLoader` | `unet_name`, `weight_dtype` | tryon |
| `Apply CatVTON LoRA` | `LoraLoaderModelOnly` | `lora_name`, `strength_model` | tryon |
| `Positive Prompt` | `CLIPTextEncode` | `text` (garment caption) | tryon |
| `Flux Guidance` | `FluxGuidance` | `guidance` | tryon |
| `Sampler` | `KSampler` | `seed`, `steps`, `denoise` | tryon |
| `Resize Person` / `Resize Garment` / `Resize Mask` | `ImageScale` | `width`, `height` (working res) | tryon |
| `Combined Zero Mask` | `SolidMask` | `width` (= 2× working), `height` | tryon |
| `Crop Person` | `ImageCrop` | `width`, `height` | tryon |
| `Cloth Type` | `CatVTONAutoMasker` | `cloth_type` | tryon_mask |
| `Save` | `SaveImage` | `filename_prefix` | both |

Input **images** via `run_workflow(input_images={selector: path})`: the person →
`Person Image`; the garment → `Garment Image`; the agnostic mask (auto or manual)
→ `Mask Image` (tryon); the person → `Person Image` (tryon_mask).

The **clothes-designer** flow (§4.2) needs no recipe of its own: it generates a
garment via the Generate **T2I** recipe (`generate_t2i.json`, `POST /generate`
with a garment-isolating prompt suffix) and feeds the result into the garment
slot in one click — a frontend orchestration reusing the proven Generate plumbing.

> **Blind-authored, reconciled in Phase 8** (§5). The image-concat node
> (`ImageConcanate`, KJNodes) and the mask-composite chain (`SolidMask` /
> `MaskComposite` / `ImageCrop`, core), and especially the CatVTON automasker node
> (`CatVTONAutoMasker` + its `cloth_type` widget and the SCHP/DensePose model
> filenames `exp-schp-201908301523-atr.pth`, `densepose_rcnn_R_50_FPN_s1x.pkl`)
> are the expected values to confirm against the installed CatVTON-Flux nodes —
> see `docs/DEFERRED_VERIFICATION.md` (DV-097…) and `docs/COMFYUI_CUSTOM_NODES.md`.
> The exact CatVTON-Flux ComfyUI graph may fold the concat/crop/mask into a
> dedicated node pair; reconcile `tryon.json` against it in Phase 8.

## Custom Subject inference (Task 2.8)

The **Custom Subject → infer** half (`backend/products/image_studio/service.py`
`subject_infer_endpoint`; the LoRA resolution/upload/plan logic lives in the
sibling module `backend/products/image_studio/subject_infer.py`, not here).
`01_PROJECT_DESIGN.md` §4.2b row "Custom Subject — inference": the SAME
Flux.1-dev **fp8** base Generate uses (`image_primary`), plus a trained
(Task 2.7) or uploaded `.safetensors` LoRA. Deliberately a small delta on
Task 2.3's Generate T2I recipe — no separate Model-Manager row for the LoRA
(it attaches inside the graph, exactly like Try-On's CatVTON LoRA above) and
no documented Q5_K_S OOM fallback (the design doc's row names none — a small
LoRA rides comfortably inside the headroom Generate T2I already fits).

| Recipe | When | Adds |
|--------|------|------|
| `generate_t2i.json` | no LoRA picked (`lora_id` omitted/blank) | — the EXACT SAME recipe Task 2.3's t2i sub-mode runs |
| `subject_infer.json` | a LoRA picked (store or uploaded) | `LoraLoaderModelOnly` (`Load Subject LoRA`) spliced between the fp8 loader and the sampler |

### Where the LoRA filename comes from

Unlike every other loader in this folder, the LoRA's filename is **not** a
fixed offline-bundle file — it's user/runtime state: a Task-2.7 trained LoRA
or a Task-2.8 uploaded one, both living in the shared store
(`backend/products/image_studio/loras/`; `docs/FLUXGYM_SETUP.md` §5's
`extra_model_paths.yaml` mapping is what lets real ComfyUI resolve
`<lora-id>.safetensors` from it). `subject_infer.resolve_lora()` verifies the
file actually exists in the store before the workflow is ever built, then the
service passes `extra_known_models=[lora.filename]` to
`comfy_driver.run_workflow` — a small generic hook
(`known_model_files(extra=...)` / `validate_workflow(...,
extra_known_models=...)`) that lets one call's dynamic filename pass
mock-mode strict validation without weakening it for every other (genuinely
fixed) loader in the same recipe. Future dynamic-LoRA recipes (e.g.
Storyforge's character/style LoRAs, §4.2b) reuse the same hook.

### Injectable nodes (titles — identical to Generate T2I, plus one)

| Title | Node type | Injectable inputs | Present in |
|-------|-----------|-------------------|------------|
| `Positive Prompt` | `CLIPTextEncode` | `text` | both |
| `Flux Guidance` | `FluxGuidance` | `guidance` | both |
| `Empty Latent` | `EmptySD3LatentImage` | `width`, `height`, `batch_size` | both |
| `Sampler` | `KSampler` | `seed`, `steps`, `denoise` | both |
| `Load Subject LoRA` | `LoraLoaderModelOnly` | `lora_name`, `strength_model` | `subject_infer.json` only |
| `Save` | `SaveImage` | `filename_prefix` | both |

No input images — Custom-Subject inference is pure text-to-image (with or
without the LoRA), so there is nothing to upload into the recipe itself.

### The upload slot (§4.4 "...or upload a LoRA and generate")

`POST /api/image_studio/subject/lora/upload` (multipart,
`subject_infer.publish_uploaded_lora`) validates an externally supplied
`.safetensors` — a **real, engine-independent structural check** (the
safetensors header parses and names at least one real tensor; no GPU or
model weights needed to verify this) plus a size cap — and writes it into the
SAME shared store Task 2.7's trainer publishes to, with a sidecar in the same
shape. It immediately lists in `GET /subject/loras`, downloads, and selects
in the Infer picker exactly like a trained LoRA; the dev-machine manual-import
path (`docs/FLUXGYM_SETUP.md` §4) is now also reachable from the UI.

> **Blind-authored, reconciled in Phase 8** (§5). `LoraLoaderModelOnly` is a
> **core** ComfyUI node (no new custom node — already used by Try-On's
> CatVTON LoRA above), so this recipe needs no new install step. What's
> unverified until real hardware: the trigger token actually steering the
> fp8 base toward the trained subject, and the strength slider's perceptual
> effect on a real render — see `docs/DEFERRED_VERIFICATION.md`
> (DV-111…DV-116).

## Face swap + child-face novelty (Task 2.9)

Face swap and the child-face "guess" novelty (`01_PROJECT_DESIGN.md` §4.2
"Face swap; child-face 'guess' (novelty)", §4.2b row "Child-face novelty
(blend)", Appendix C — ReActor/InsightFace are research/non-commercial, fine
for personal use). Driven by `service.py`'s `faceswap` / `childface`
endpoints; the custom nodes (ReActor, PuLID-Flux) are documented in
[`docs/COMFYUI_CUSTOM_NODES.md`](../../../../docs/COMFYUI_CUSTOM_NODES.md) rows
5–6.

| Recipe | Task | Base | Adds |
|--------|------|------|------|
| `faceswap.json` | face swap | **base-independent** (ReActor + InsightFace) | `ReActorFaceSwap` (InSwapper ONNX) swaps the source face onto the target photo, then an optional `ReActorRestoreFace` (GFPGAN) pass. Loads **no Flux base**. |
| `childface.json` | child-face novelty (blend) | Flux.1-dev **GGUF Q5_K_S** (`image_control`) | PuLID-Flux (+ EVA-CLIP + InsightFace AntelopeV2): two chained `ApplyPulidFlux` passes blend the two parents' identities, with an age/child-conditioned prompt. |

### Face swap (base-independent — no Flux base)

`faceswap.json` is the second base-independent face tool (after Task 2.4's
GFPGAN `facerestore.json`): it references only ReActor's InSwapper
(`inswapper_128.onnx`) and the shared GFPGAN (`GFPGANv1.4.pth`), **never a Flux
checkpoint**, and is its own small `image_faceswap` `MODEL_TABLE` row. So the
service's `_acquire_edit_models` makes exactly that key resident (unloading any
warm Flux/Fill base first) and the meter shows no 11GB footprint — the Task-2.9
"Done when": *face swap runs without the Flux base loaded*.
`tests/test_image_studio.py` asserts `faceswap.json` references no `flux1-*`
file and that a swap after a Generate leaves only `image_faceswap` resident.

The **optional GFPGAN restore pass** (§4.2 "optional GFPGAN restore pass") is a
chained `ReActorRestoreFace` node. The `ReActorFaceSwap` node's own
`face_restore_model` stays `"none"` so the restore is an explicit, injectable
second node; `restore=false` nulls it with `visibility=0.0` (the node stays in
the static graph, inert — truly pruning it is a Phase-8 optimisation, mirroring
Generate's strength-0 ControlNet).

### Child-face novelty (Q5_K_S + PuLID-Flux — a NOVELTY)

`childface.json` runs on the **same Q5_K_S control base** sketch/style use
(`image_control`) via `UnetLoaderGGUF` + the RAM-offloaded T5
(`DualCLIPLoaderGGUFMultiGPU` `device=cpu`) + `clip_l` + the Flux VAE. The two
parents' identities are blended by **two chained `ApplyPulidFlux` passes** (each
injects one parent's face embedding at the configured `weight`); the
age-conditioned prompt sets how old the guessed child looks (the face itself
comes from PuLID). PuLID-Flux / EVA-CLIP / InsightFace attach **inside** the
workflow (not their own Model-Manager row, like the CatVTON LoRA / IP-Adapter),
so acquiring `image_control` is the only load. It inherits the control tasks'
**Q5_K_S → Q4_K_M OOM fallback** (§4.3) — child-face reuses `_run_control_workflow`.

The result is clearly a **novelty, not a prediction**: the job meta carries
`novelty: true` + the `"For fun — not a prediction."` disclaimer, and the pane
shows the same words.

### Injectable nodes (titles)

| Title | Node type | Injectable inputs | Recipe |
|-------|-----------|-------------------|--------|
| `Restore Face (GFPGAN)` | `ReActorRestoreFace` | `visibility` (0 = restore off), `codeformer_weight` | faceswap |
| `Load Diffusion Model` | `UnetLoaderGGUF` | `unet_name` (Q5_K_S ↔ Q4_K_M fallback) | childface |
| `Positive Prompt` / `Negative Prompt` | `CLIPTextEncode` | `text` (age-conditioned / negatives) | childface |
| `Flux Guidance` | `FluxGuidance` | `guidance` | childface |
| `Empty Latent` | `EmptySD3LatentImage` | `width`, `height`, `batch_size` | childface |
| `Apply PuLID Parent A` / `Apply PuLID Parent B` | `ApplyPulidFlux` | `weight` (blend ratio) | childface |
| `Sampler` | `KSampler` | `seed`, `steps`, `denoise` | childface |
| `Save` | `SaveImage` | `filename_prefix` | both |

Input **images** via `run_workflow(input_images={selector: path})`: the swap's
source face → `Source Face` and target → `Target Image` (faceswap); each
parent → `Parent A` / `Parent B` (childface).

> **Blind-authored, reconciled in Phase 8** (§5). The ReActor `ReActorFaceSwap`
> node + its `swap_model`/`facedetection`/`face_restore_model` widgets, the
> PuLID-Flux node set (`PulidFluxModelLoader` `pulid_file`,
> `PulidFluxEvaClipLoader`, `PulidFluxInsightFaceLoader` `provider`,
> `ApplyPulidFlux` `weight`/`start_at`/`end_at`), and the filenames
> (`inswapper_128.onnx`, `pulid_flux_v0.9.1.safetensors`, `GFPGANv1.4.pth`,
> `flux1-dev-Q5_K_S.gguf`) are the expected values to confirm on real hardware,
> along with the InsightFace AntelopeV2 pack + EVA-CLIP the PuLID loaders pull
> from their own model dirs — see `docs/DEFERRED_VERIFICATION.md` (DV-117…DV-123)
> and `docs/COMFYUI_CUSTOM_NODES.md`. Swap/blend *quality* on real frontal
> photos is Phase-8 work.
