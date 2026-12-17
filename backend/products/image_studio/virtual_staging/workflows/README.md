# Virtual Staging — ComfyUI workflow recipes

API-format ComfyUI workflow JSON "recipes" the shared `backend/comfy_driver.py`
engine wrapper runs for the **Virtual Staging** mode (Phase 3). Same format,
injection, and validation rules as `backend/products/image_studio/workflows/`
(see that folder's README for the API-format primer) — this folder holds only
the staging-specific recipes.

## Task 3.1 — structure extraction (the geometry-lock control maps)

From one uploaded room photo, `virtual_staging/structure.py` produces the two
control maps that keep a staged room's geometry locked (`01_PROJECT_DESIGN.md`
§4.2/§4.3). These are **preprocess-only** graphs — LoadImage → a `controlnet_aux`
`AIO_Preprocessor` → SaveImage — with **no Flux base and no sampler**, so
extracting structure loads only the small preprocessor model (base-independent;
the Model-Manager key is `image_structure`, never the ~8GB Flux control base).

| Recipe | Preprocessor (`AIO_Preprocessor`) | Feeds (Task 3.2+) |
|---|---|---|
| `structure_lines.json` | `M-LSDPreprocessor` (default) / `LineArtPreprocessor` | **MistoLine Flux** — straight architectural lines (walls, windows, door frames) |
| `structure_depth.json` | `DepthAnythingV2Preprocessor` | **ControlNet Union Pro 2.0** depth mode |

### Injection points (addressed by `_meta.title`)

Both recipes expose the same three titled nodes; `structure.py` injects into them:

| Title | Node | What the service injects |
|---|---|---|
| `Room Photo` | `LoadImage` | the uploaded (downscaled) photo, via `run_workflow(input_images=…)` |
| `Preprocessor` | `AIO_Preprocessor` | `preprocessor` (the controlnet_aux name) + `resolution` (working long edge) |
| `Save` | `SaveImage` | — (its output is the map) |

The line preprocessor is selectable (`config.IMAGE_STUDIO_STRUCTURE_LINE_PREPROCESSORS`,
default MLSD); depth has a single option. The service downscales the photo to
`config.IMAGE_STUDIO_STRUCTURE_WORKING_EDGE` **before** upload, so `resolution`
just matches the already-fitted long edge.

## Sandbox status (dev_phases/01_SANDBOX_WORKFLOW.md §1, §5)

These recipes are **blind-authored** from the ComfyUI / `comfyui_controlnet_aux`
docs and are **never executed in the sandbox** — `component_mode("structure") ==
"mock"` builds representative maps with Pillow instead (`structure.py`), and the
pytest suite only asserts that each recipe **parses, validates, and injects**
(`tests/test_virtual_staging.py`). They run for real for the first time in
**Phase 8 — Hardware Bring-Up**.

### Phase-8 reconciliation checklist (see `docs/DEFERRED_VERIFICATION.md`)

- Confirm the node class name `AIO_Preprocessor` and the preprocessor **strings**
  (`M-LSDPreprocessor`, `LineArtPreprocessor`, `DepthAnythingV2Preprocessor`)
  against the installed `comfyui_controlnet_aux` build; rename here + in
  `config.IMAGE_STUDIO_STRUCTURE_*` if they differ (these names are shared with
  the Task-2.5 sketch/style recipes, so reconcile once).
- Ensure the preprocessor weights
  (`config.IMAGE_STUDIO_STRUCTURE_PREPROCESSOR_MODELS`: `mlsd_large_512_fp32.pth`,
  `depth_anything_v2_vitl.pth`, …) are present in the controlnet_aux model cache
  offline — the `AIO_Preprocessor` node loads them **by string, not by a loader
  widget**, so they are intentionally **not** in `config.COMFY_AUX_MODEL_FILES`
  and the driver does not validate them (there is no loader node to validate).
- Verify the line map is clean straight lines on typical interiors and the depth
  map is plausible (near/far), then eyeball an overlay on a staged output
  (Task 3.2's geometry-fidelity check).

## Task 3.2 — furnish / restyle / exterior staging (the core generation)

The product's #1-priority workflow's core step (`01_PROJECT_DESIGN.md` §4.2b row
"Virtual Staging"; §4.3's VRAM note). Driven by `virtual_staging/staging.py`
(orchestration + the Q4_K_M fallback) behind the `virtual_staging/service.py`
`furnish` / `restyle` / `exterior` endpoints. Each mode names its recipe in
`config.IMAGE_STUDIO_STAGING_MODE_SAMPLER` (`"recipe"`); one pass per job.

**fill_band (furnish + restyle, since 2026-12-11, KI-109).** FLUX.1 **Fill**
re-draws a band over the floor of the photo itself — the mask is white from
`band_top` × height to the bottom (furnish 0.45, restyle 0.40), hard-edged,
written by `staging.write_band_mask` at the working size — with the **Union
depth** ControlNet on the room's depth map (furnish 0.75, restyle 0.5). Above the
band the output is the photo (a VAE round trip, ~2.6/255). Runs on the Fill base
(`image_place`, `Load Fill Model`), guidance `IMAGE_STUDIO_PLACE_GUIDANCE` (30),
denoise 1.0, no composite. The prompt carries the VLM's floor phrase ("on the
existing polished grey concrete floor") and, with a style reference, the VLM's
description of it in the palette's place (`describe.py`; KI-111) — there is no
IP-Adapter pass.

**control (exterior).** **MistoLine** (lineart, `Line Map`) chained into
**ControlNet Union Pro 2.0** in **depth** mode (`Depth Map`), img2img from the
photo on the Flux.1-dev GGUF control base (`image_control`, `Load Diffusion
Model`). The old empty-latent furnish and img2img restyle recipes (`furnish.json`,
`restyle.json` and their `_lora` variants) stay reachable through
`OFFLINE_AI_IMAGE_STUDIO_STAGING_MODE_SAMPLER` but are no longer the defaults:
from an empty room's depth map they furnished nothing, and restyle kept the old
furniture (KI-109).

| Recipe | Mode (default) | Latent | Adds |
|--------|------|--------|------|
| `fill_band.json` | furnish, restyle | Fill inpaint of the band (`InpaintModelConditioning`, `noise_mask`) on the `Room Image` | Union depth on the `Depth Map`; Fill Q5_K_S base. Was `place_furniture.json` (the same graph) until 2026-12-11 |
| `fill_band_lora.json` | + interior style LoRA | — | `fill_band.json` + a `Style LoRA` `LoraLoaderModelOnly` between `Load Fill Model` and the sampler |
| `exterior.json` | exterior | img2img (`Room Image` → `VAEEncode`) | MistoLine + Union depth, lawn/facade/sky prompt |
| `furnish.json` / `restyle.json` | (old recipes, by config only) | empty / img2img | MistoLine + Union depth |
| `{furnish,restyle,exterior}_lora.json` | + interior style LoRA | — | adds a `Style LoRA` `LoraLoaderModelOnly` (the subject_infer.json precedent — a placeholder filename that fails strict validation unless a real store LoRA is injected + passed via `extra_known_models`) |

`staging_ref.json` (the IP-Adapter reference pass 2) was removed on 2026-12-11:
on the card it never carried the reference's look (v1 or v2, any weight,
stacked or sequential; KI-111).

### The Q4_K_M OOM fallback (§4.3)

Every recipe carries the **Q5_K_S → Q4_K_M** OOM fallback, a `unet_name` swap on
the same recipe (`staging._q4km_variant`): on `Load Fill Model`
(`flux1-fill-dev-Q4_K_M.gguf`) for fill_band, on `Load Diffusion Model`
(`flux1-dev-Q4_K_M.gguf`) for control. In the sandbox the OOM is forced by
raising the resolution to/above `config.IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX`.
Estimates: fill_band = Fill base + 1 ControlNet ≈ 13.5 GB, control = dev base + 2
ControlNets ≈ 15.5 GB.

### Control-strength sliders → injected params

- fill_band (only the defaults are measured on the card): **structure_fidelity**
  scales `Apply Union Depth` `strength` around the mode's default
  (`depth × control_strength(fidelity) / control_strength(default)`);
  **creativity** moves the band's top by `band_span` (0.2) per unit away from the
  default creativity (more creativity → a taller band), clamped to [0.25, 0.6].
- control: **structure_fidelity** → `Apply MistoLine` / `Apply Union Depth`
  `strength` (a **high** floor; the depth CN is scaled by a factor of the
  lineart's); **creativity** → the `Sampler` `denoise`.

### Injectable nodes (titles)

| Title | Node type | Injectable inputs | Recipe(s) |
|-------|-----------|-------------------|-----------|
| `Load Fill Model` | `UnetLoaderGGUF` | `unet_name` (Q5_K_S ↔ Q4_K_M fallback) | fill_band |
| `Load Diffusion Model` | `UnetLoaderGGUF` | `unet_name` (Q5_K_S ↔ Q4_K_M fallback) | furnish/restyle/exterior |
| `Positive Prompt` / `Negative Prompt` | `CLIPTextEncode` | `text` | all |
| `Flux Guidance` | `FluxGuidance` | `guidance` | all |
| `Apply MistoLine` | `ControlNetApplyAdvanced` | `strength` | furnish/restyle/exterior |
| `Union Type` | `SetUnionControlNetType` | `type` (`depth`) | all |
| `Apply Union Depth` | `ControlNetApplyAdvanced` | `strength` | all |
| `Empty Latent` | `EmptySD3LatentImage` | `width`, `height`, `batch_size` | furnish |
| `Resize Input` | `ImageScale` | `width`, `height` | fill_band/restyle/exterior |
| `Resize Mask` | `ImageScale` | `width`, `height` | fill_band |
| `Style LoRA` | `LoraLoaderModelOnly` | `lora_name`, `strength_model` | `*_lora.json` |
| `Sampler` | `KSampler` | `seed`, `steps`, `denoise` | all |
| `Save` | `SaveImage` | `filename_prefix` | all |

Input **images** via `run_workflow(input_images={selector: path})`: fill_band —
the working-size photo → `Room Image`, the band mask → `Mask Image`, the depth
map → `Depth Map`; control — the structure maps → `Line Map` / `Depth Map`, and
the photo → `Room Image` (restyle/exterior).

> All of these nodes and files have run on the real ComfyUI 0.47 (DV-135,
> DV-144, BRINGUP_LOG 2026-12-10/11). Render quality and measured peak VRAM are
> in `docs/DEFERRED_VERIFICATION.md` (DV-133…).

## Task 3.3 — Place My Furniture (masked placement of a specific piece)

The differentiator (`01_PROJECT_DESIGN.md` §4.2b row "Place My Furniture
(masked)"). The user brushes a placement mask and uploads a specific furniture
image; `virtual_staging/place_furniture.py` puts THE piece into the masked region.

**Paste and blend (since 2026-12-11, KI-113).** The furniture's BiRefNet cutout
is pasted into the mask (`place_furniture.paste_cutout`: cropped to its opaque
pixels, scaled to 94 % of the mask's box at most with its aspect kept, centred,
standing 2 % of the box height above its bottom edge), then ONE pass of
`place_furniture_ip.json` re-draws the masked region at denoise 0.65 (0.45 when
the mask covers under 10 % of the picture, KI-125, `place_furniture.blend_denoise_for`)
with the
XLabs IP-Adapter **v2** (`IMAGE_STUDIO_PLACE_IP_ADAPTER`, injected into `Load
IP-Adapter`) at 1.0 on the cutout: the piece keeps its shape and colours, its
light and edges blend in. Peak est = Fill base + IP-Adapter ≈ 12.6 GB. The old
two passes (`place_furniture.json` Fill + depth ControlNet from scratch, then
this recipe at 0.85) drew a generic dining chair whatever was uploaded; that
graph is now staging's `fill_band.json`.

| Recipe | Pass | Base | Adds | Peak est |
|--------|------|------|------|----------|
| `place_furniture_ip.json` | the blend | `flux1-fill-dev-Q5_K_S.gguf` (`UnetLoaderGGUF`) | **IP-Adapter** (`ApplyFluxIPAdapter` on the `Furniture Cutout`) + Fill inpaint of the mask on the pasted `Base Image` | base + IP-Adapter |

The pass carries the **Q5_K_S → Q4_K_M** OOM fallback (`unet_name` swap on the
`Load Fill Model` node, `place_furniture._q4km_variant`).

The **furniture background removal** reuses the base-independent
`../../workflows/removebg.json` (BiRefNet) — it runs BEFORE the Fill base loads
(the service acquires `image_removebg`, then swaps to `image_place`), so only the
object is pasted. The final render is composited back onto the original room
**through the mask in Python** (`place_furniture.composite_over_original`, pure
Pillow), so the rest of the image is **untouched outside the mask** — the
Task-3.3 "Done when", enforced in code rather than trusted to the model.

### Injectable nodes (titles)

| Title | Node type | Injectable inputs | Recipe(s) |
|-------|-----------|-------------------|-----------|
| `Load Fill Model` | `UnetLoaderGGUF` | `unet_name` (Q5_K_S ↔ Q4_K_M fallback) | place_furniture_ip |
| `Load IP-Adapter` | `LoadFluxIPAdapter` | `ipadatper` (sic; `IMAGE_STUDIO_PLACE_IP_ADAPTER`, v2) | place_furniture_ip |
| `Positive Prompt` / `Negative Prompt` | `CLIPTextEncode` | `text` | place_furniture_ip |
| `Flux Guidance` | `FluxGuidance` | `guidance` | place_furniture_ip |
| `IP-Adapter Apply` | `ApplyFluxIPAdapter` | `ip_scale` (1.0) | place_furniture_ip |
| `Resize Input` / `Resize Mask` | `ImageScale` | `width`, `height` (working size) | place_furniture_ip |
| `Sampler` | `KSampler` | `seed`, `steps`, `denoise` (0.65; 0.45 below 10 % coverage) | place_furniture_ip |
| `Save` | `SaveImage` | `filename_prefix` | place_furniture_ip |

Input **images** via `run_workflow(input_images=…)`: the room with the cutout
pasted → `Base Image`, the mask → `Mask Image`, the cutout → `Furniture Cutout`.
`ImageToMask` (red channel) → `InpaintModelConditioning` so only the brushed
region regenerates.

> The Fill-GGUF loader (`flux1-fill-dev-Q5_K_S.gguf` from
> `YarvixPA/FLUX.1-Fill-dev-GGUF`, `flux1-fill-dev-Q4_K_M.gguf` from
> `t8star/FLUX.1-Fill-dev-GGUF-Aix`), `InpaintModelConditioning` + `noise_mask`
> and the XLabs IP-Adapter have run on the real ComfyUI 0.47 (DV-144). Render
> quality is DV-141/DV-142; peak VRAM DV-143.

## Task 3.4–3.5 — multi-view and touch-up (summary)

| Recipe | Base | What it does |
|---|---|---|
| `multiview.json` / `multiview_lora.json` | Flux.1-dev GGUF Q5_K_S (`image_control`; Q4_K_M on OOM) | One angle: inputs `Staged Image` (the warped still), `Depth Map` (the warped depth) and `Denoise Mask`; DifferentialDiffusion re-renders the picture lightly, and a strip the move uncovers fully (none is left when the still was painted wider first), sampler denoise 1.0, Union depth only (no MistoLine). The `_lora` variant adds a `Style LoRA` node (`LoraLoaderModelOnly`, `interior_style.safetensors`); the plain one has no LoRA node. |
| `touch_up.json` | FLUX.1-Fill GGUF Q5_K_S (`image_place`; Q4_K_M on OOM) | A plain masked inpaint on the current result with Edit's settings: 25 steps, guidance 30, denoise 1.0, long edge ≤ 1024. The extra angles use it too (KI-258): where they look past the photo, it paints the still wider once, up to 160 px a side at a 1024 px long edge, and all of them are cut from that picture (`multiview.py`, `widen_still`). |

The injectable titles of each are in the recipe JSON (`_meta.title`) and the code
that fills them: `multiview.py` (`_render_params` / `_real_render_angle`) and
`finishing.py` (`run_touch_up`).

The pan-and-zoom clip has no recipe: `panzoom.py` makes it on the CPU. It replaced the
Wan2.2 camera sweep (`sweep.json`) on 2026-12-15.
