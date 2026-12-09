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
"Virtual Staging": Flux GGUF Q5_K_S + MistoLine lineart + Union depth + IP-Adapter,
**sequential**; §4.3's VRAM note). Every mode locks geometry with the SAME control
stack conditioned on the Task-3.1 maps — **MistoLine** (lineart, `Line Map`) chained
into **ControlNet Union Pro 2.0** in **depth** mode (`Depth Map`) — so walls,
windows and doors don't drift (geometry drift is Phase 3's risk #1). All load the
Flux GGUF via `UnetLoaderGGUF` + the RAM-offloaded T5 (`DualCLIPLoaderGGUFMultiGPU`
`device=cpu`) + `clip_l` + the Flux VAE. Driven by `virtual_staging/staging.py`
(orchestration + the Q4_K_M fallback) behind the `virtual_staging/service.py`
`furnish` / `restyle` / `exterior` endpoints.

| Recipe | Mode | Latent | Adds |
|--------|------|--------|------|
| `furnish.json` | empty room → furnished | empty (`EmptySD3LatentImage`, denoise 1.0) | MistoLine + Union depth, generated from the locked structure |
| `restyle.json` | furnished → style swap | img2img (`Room Image` → `VAEEncode`) | same stack, higher denoise keeps the layout |
| `exterior.json` | exterior dressing | img2img | same stack, lawn/facade/sky prompt |
| `{furnish,restyle,exterior}_lora.json` | + interior style LoRA | — | adds a `Style LoRA` `LoraLoaderModelOnly` (the subject_infer.json precedent — a placeholder filename that fails strict validation unless a real store LoRA is injected + passed via `extra_known_models`) |
| `staging_ref.json` | IP-Adapter reference pass 2 | img2img (`Base Image` = pass-1 output) | **IP-Adapter** restyle toward a `Reference Image`, **no ControlNet** |

### The sequential-pass pattern + the Q4_K_M OOM fallback (§4.3)

The stacked MistoLine + Union depth + IP-Adapter would bust 16GB, so at 1024px
`staging.run_staging` runs them as **sequential passes**: pass 1 is the geometry
ControlNet render (base + both ControlNets ≈15.5GB); if a reference image is
supplied, ComfyUI's VRAM is **freed** and pass 2 (`staging_ref.json`) img2img-
restyles pass 1's output via IP-Adapter with **no ControlNet loaded** (base +
IP-Adapter ≈12.1GB). Peak = base + **max**(2×ControlNet, IP-Adapter) ≈15.5GB
instead of the stacked ≈17.1GB. Both passes carry the **Q5_K_S → Q4_K_M** OOM
fallback (a `unet_name` swap on the same recipe, `staging._q4km_variant`); once
pass 1 downgrades, pass 2 stays on Q4_K_M. In the sandbox the OOM is forced by
raising the resolution to/above `config.IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX`.

### Control-strength sliders → injected params (safe defaults biased to fidelity)

- **structure_fidelity** → `Apply MistoLine` / `Apply Union Depth` `strength`
  (mapped onto `[MIN, MAX]` with a **high** floor, so even the most creative
  setting keeps geometry locked). The depth CN is scaled by a factor of the lineart's.
- **creativity** → the `Sampler` `denoise` (restyle/exterior) or `Flux Guidance`
  `guidance` (furnish, generated from the locked structure).

### Injectable nodes (titles)

| Title | Node type | Injectable inputs | Recipe(s) |
|-------|-----------|-------------------|-----------|
| `Load Diffusion Model` | `UnetLoaderGGUF` | `unet_name` (Q5_K_S ↔ Q4_K_M fallback) | all |
| `Positive Prompt` / `Negative Prompt` | `CLIPTextEncode` | `text` | all |
| `Flux Guidance` | `FluxGuidance` | `guidance` | all |
| `Apply MistoLine` | `ControlNetApplyAdvanced` | `strength` | furnish/restyle/exterior |
| `Union Type` | `SetUnionControlNetType` | `type` (`depth`) | furnish/restyle/exterior |
| `Apply Union Depth` | `ControlNetApplyAdvanced` | `strength` | furnish/restyle/exterior |
| `Empty Latent` | `EmptySD3LatentImage` | `width`, `height`, `batch_size` | furnish |
| `Resize Input` | `ImageScale` | `width`, `height` | restyle/exterior/staging_ref |
| `Style LoRA` | `LoraLoaderModelOnly` | `lora_name`, `strength_model` | `*_lora.json` |
| `IP-Adapter Apply` | `ApplyFluxIPAdapter` | `ip_scale` | staging_ref |
| `Sampler` | `KSampler` | `seed`, `steps`, `denoise` | all |
| `Save` | `SaveImage` | `filename_prefix` | all |

Input **images** via `run_workflow(input_images={selector: path})`: the structure
maps → `Line Map` / `Depth Map` (all mode recipes); the source photo → `Room Image`
(restyle/exterior); pass-1's output → `Base Image` and the style reference →
`Reference Image` (staging_ref).

> **Blind-authored, reconciled in Phase 8** (§5). The MistoLine apply graph
> (dedicated `ControlNetLoader` + core `ControlNetApplyAdvanced`), the Union
> `SetUnionControlNetType` `type` string (`depth`), the XLabs `ApplyFluxIPAdapter`
> node, the `LoraLoaderModelOnly` LoRA splice, and the filenames
> (`flux1-dev-Q5_K_S.gguf`, `flux1-dev-Q4_K_M.gguf`, `mistoline_flux.dev_v1.safetensors`,
> `FLUX.1-dev-ControlNet-Union-Pro-2.0-fp8.safetensors`, `flux-ip-adapter.safetensors`,
> `clip_vision_l.safetensors`) are the expected values to confirm on real hardware
> — see `docs/DEFERRED_VERIFICATION.md` (DV-133…) and `docs/COMFYUI_CUSTOM_NODES.md`.
> Render *quality*, the geometry-lock overlay check, and measured peak VRAM are
> Phase-8 work.

## Task 3.3 — Place My Furniture (masked placement of a specific piece)

The differentiator (`01_PROJECT_DESIGN.md` §4.2b row "Place My Furniture (masked)":
FLUX.1-Fill-dev **GGUF Q5_K_S** + IP-Adapter + depth ControlNet + Fill inpaint —
**the stacked case the format rule exists for**). The user brushes a placement
mask and uploads a specific furniture image; `virtual_staging/place_furniture.py`
places the piece into the masked region. Because the full stack (Fill base + depth
ControlNet + IP-Adapter ≈ the design's ~13–15GB) busts stability at 1024px
co-resident, it is split into **two sequential passes** (mirrors staging) — a
different split than Task 3.2's (depth CN in pass 1, IP-Adapter in pass 2):

| Recipe | Pass | Base | Adds | Peak est |
|--------|------|------|------|----------|
| `place_furniture.json` | 1 — placement | `flux1-fill-dev-Q5_K_S.gguf` (`UnetLoaderGGUF`) | **depth ControlNet** (Union Pro 2.0, `Depth Map` from the Task-3.1 cache) + **Fill inpaint** (`InpaintModelConditioning`, `noise_mask`) | base + 1 CN |
| `place_furniture_ip.json` | 2 — identity | same Fill Q5_K_S | **IP-Adapter** (`ApplyFluxIPAdapter` on the `Furniture Cutout`) + Fill inpaint of the SAME mask, img2img-seeded from pass-1's `Base Image` | base + IP-Adapter |

Pass 1 places the object with honest perspective/floor (depth ControlNet), driven
by the prompt "a `<object>` standing on the floor against the wall, matching the
room's lighting". ComfyUI's VRAM is then **freed** (the depth CN unloads) and pass
2 re-inpaints the mask conditioned on the **background-removed furniture cutout**
via IP-Adapter, so the placed piece is recognisably THE uploaded item while the
pass-1 placement carries. The stacked base + depth CN + IP-Adapter never
co-resides. Both passes carry the **Q5_K_S → Q4_K_M** OOM fallback (`unet_name`
swap on the `Load Fill Model` node, `place_furniture._q4km_variant`); once pass 1
downgrades, pass 2 stays on Q4_K_M.

The **furniture background removal** reuses the base-independent
`../../workflows/removebg.json` (BiRefNet) — it runs BEFORE the Fill base loads
(the service acquires `image_removebg`, then swaps to `image_place`), so only the
object conditions the IP-Adapter. The final render is composited back onto the
original room **through the mask in Python** (`place_furniture.composite_over_original`,
pure Pillow), so the rest of the image is **untouched outside the mask** — the
Task-3.3 "Done when", enforced in code rather than trusted to the model.

### Injectable nodes (titles)

| Title | Node type | Injectable inputs | Recipe(s) |
|-------|-----------|-------------------|-----------|
| `Load Fill Model` | `UnetLoaderGGUF` | `unet_name` (Q5_K_S ↔ Q4_K_M fallback) | both |
| `Positive Prompt` / `Negative Prompt` | `CLIPTextEncode` | `text` | both |
| `Flux Guidance` | `FluxGuidance` | `guidance` | both |
| `Union Type` | `SetUnionControlNetType` | `type` (`depth`) | place_furniture |
| `Apply Union Depth` | `ControlNetApplyAdvanced` | `strength` | place_furniture |
| `IP-Adapter Apply` | `ApplyFluxIPAdapter` | `ip_scale` | place_furniture_ip |
| `Resize Input` / `Resize Mask` | `ImageScale` | `width`, `height` (working size) | both |
| `Sampler` | `KSampler` | `seed`, `steps`, `denoise` (placement 1.0 / identity ~0.85) | both |
| `Save` | `SaveImage` | `filename_prefix` | both |

Input **images** via `run_workflow(input_images=…)`: the room photo → `Room Image`
+ the mask → `Mask Image` + the depth map → `Depth Map` (place_furniture); pass-1's
output → `Base Image` + the mask → `Mask Image` + the cutout → `Furniture Cutout`
(place_furniture_ip). Both `ImageToMask` (red channel) → `InpaintModelConditioning`
so only the brushed region regenerates.

> **Blind-authored, reconciled in Phase 8** (§5). The Fill-GGUF loader
> (`UnetLoaderGGUF` on `flux1-fill-dev-Q5_K_S.gguf` / `flux1-fill-dev-Q4_K_M.gguf`,
> repo `YarvixPA/FLUX.1-Fill-dev-GGUF`; the first-named QuantStack repo does not exist), the core `InpaintModelConditioning`
> +`noise_mask` inpaint graph, the Union depth `SetUnionControlNetType`, and the
> XLabs `ApplyFluxIPAdapter` conditioned on a BiRefNet cutout are the expected
> values to confirm on real hardware — see `docs/DEFERRED_VERIFICATION.md`
> (DV-141…). The identity-pass denoise (does the IP-Adapter transfer the piece's
> appearance while pass-1's placement carries?) is a named Phase-8 tuning knob.
> Render *quality* (recognisably THE piece, plausible shadowing) + measured peak
> VRAM are Phase-8 work.
