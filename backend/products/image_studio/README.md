# Image Studio

All image work: generate, edit, try-on, the Custom Subject trainer, and face
swap -- plus Virtual Staging, Image-to-3D, and rPPG as modes.

- **Design spec:** `01_PROJECT_DESIGN.md §4`
- **Built in:** `dev_phases/PHASE_2_IMAGE_STUDIO_CORE.md`

## Status

| Mode | Endpoint | Status |
|------|----------|--------|
| **Generate** (T2I / img2img / reference-guided) | `POST /api/image_studio/generate` | **Real** (Task 2.3) |
| Edit (inpaint/outpaint, bg, upscale, face restore) | `inpaint` / `removebg` / `upscale` / `facerestore` | Stub (Task 2.4) |
| Try-On | `tryon` | Stub (Task 2.6) |
| Custom Subject (train / infer) | `subject/train` / `subject/infer` | Stub (Tasks 2.7/2.8) |
| Face Swap / child-face | `faceswap` / `childface` | Stub (Task 2.9) |
| Virtual Staging / Image-to-3D / rPPG | — | Phases 3-4 |

Every mode submits a background job the frontend polls at the shared
`GET /api/image_studio/job/{id}`; results are base64 `data:` URLs embedded in
the job (no on-disk footprint), wiped on leaving the product.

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
