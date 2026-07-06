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
progress events → fetch-image end to end. The real Flux recipes
(`generate_t2i.json`, `inpaint.json`, …) arrive in Tasks 2.3+.

Injectable nodes in `trivial.json`:

| Node | Title | Injectable inputs |
|------|-------|-------------------|
| `1` | `Canvas` | `width`, `height`, `batch_size`, `color` |
| `2` | `Save` | `filename_prefix` |
