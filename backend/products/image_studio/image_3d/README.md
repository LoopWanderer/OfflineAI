# Image-to-3D (TripoSR)

Single photo of a **single object** &rarr; a 3D **mesh** (`.glb` + `.obj`) with
an interactive **turntable** preview, via TripoSR
(`01_PROJECT_DESIGN.md` §4.2; built in `dev_phases/PHASE_4_IMAGE3D_RPPG.md`
Task 4.1). TRELLIS was cut (needs &ge;24GB) in favour of TripoSR (~6GB).

## Pipeline

```
object photo
  -> BiRefNet background removal   (reuse the Phase-2 `image_removebg` tool, ~1GB)
  -> TripoSR reconstruction        (in-process, ~6GB, service policy: nothing else resident)
  -> export mesh                   (.glb primary + .obj alternative)
  -> turntable preview             (interactive three.js viewer, LOCALLY BUNDLED, offline)
```

Async job with progress, sharing Image Studio's session + the shared
`GET /api/image_studio/job/{id}` poll. The mesh + a still poster are carried on
the job as base64 `data:` URLs (no on-disk footprint; wiped on leaving Image
Studio), and the three.js viewer loads the GLB from an in-memory ArrayBuffer, so
displaying a model makes **zero network requests**.

## Files

| File | Role |
|------|------|
| `triposr.py` | the reconstruction ENGINE: mock/real split behind `component_mode("triposr")`, the Model-Manager in-process loader/unloader (key `image_to_3d`), and the frozen `reconstruct()` contract. |
| `mesh_export.py` | pure-Python (numpy + Pillow) `.glb` (binary glTF 2.0) + `.obj` writers, a GLB parser for tests, and a software poster render (no OpenGL). |
| `service.py` | the FastAPI sub-router: `POST /api/image_studio/image_3d/reconstruct`. |

Frontend: the `Image-to-3D` pane in `frontend/pages/image_studio.html`
(`wireImage3d` in `frontend/js/image_studio.js`), the turntable in
`frontend/js/image3d_viewer.js`, and the bundled three.js in
`frontend/js/vendor/three/` (see that folder's README).

## Turntable: why the in-browser three.js viewer (not a server-side render)

The task lets us choose between a headless server-side orbit render (e.g.
pyrender) and an interactive three.js viewer, *"whichever is more robust on
Windows."* We chose the **three.js viewer**: a headless GL renderer needs an
offscreen OpenGL context (OSMesa/EGL) that is fragile-to-absent on Windows and
would burn server GPU/CPU per turntable, whereas the browser viewer needs **no
server GPU, no extra Python deps, no ffmpeg**, is identical across OSes, is
genuinely interactive (auto-rotate + orbit/zoom), and works fully **offline**
from the bundled file. See `docs/DEFERRED_VERIFICATION.md` (Task 4.1 rows).

## Sandbox vs. real (`dev_phases/01_SANDBOX_WORKFLOW.md`)

`MockTripoSR` (sandbox default) builds a VALID coloured mesh (a UV-sphere blob
sized to the photo's aspect, vertex-coloured from the cutout) and exports real
`.glb`/`.obj` + a poster, so the whole pipeline runs end to end with no torch or
weights. `RealTripoSR` (blind-authored, executed in Phase 8) runs
`stabilityai/TripoSR` on CUDA and exports via `trimesh`. Mesh QUALITY, real VRAM,
and the offline browser render are `docs/DEFERRED_VERIFICATION.md` rows.
