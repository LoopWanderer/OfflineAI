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
| `structure_lines.json` | `MLSDPreprocessor` (default) / `LineArtPreprocessor` | **MistoLine Flux** — straight architectural lines (walls, windows, door frames) |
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
  (`MLSDPreprocessor`, `LineArtPreprocessor`, `DepthAnythingV2Preprocessor`)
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
