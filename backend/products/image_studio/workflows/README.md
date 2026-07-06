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
| `IP-Adapter Apply` | `ApplyFluxIPAdapter` | `weight` | reference |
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
