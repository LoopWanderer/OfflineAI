# Virtual Staging

Furnish/restyle/exterior staging, Place My Furniture (masked placement), and multi-view -- the #1 priority workflow.

- **Design spec:** `01_PROJECT_DESIGN.md §4.2` / §4.3
- **Built in:** `dev_phases/PHASE_3_VIRTUAL_STAGING.md`

## Status

| Task | Piece | State |
|---|---|---|
| 3.1 ⭐ | `structure.py` + `service.py` (structure endpoint + debug map endpoint) + `workflows/structure_{lines,depth}.json` | **done** |
| 3.2–3.6 | furnish/restyle/exterior, Place My Furniture, multi-view, refine/upscale, AB-723 disclosure export | to do |

### Task 3.1 — structure extraction

`structure.py` turns one uploaded room photo into the two control maps that keep
a staged room's geometry locked, so later staging ops restyle the contents
without warping the walls:

- an **MLSD/lineart map** (straight architectural lines — walls, windows, door
  frames) → **MistoLine Flux** (the MLSD-equivalent for architecture);
- a **depth map** → **ControlNet Union Pro 2.0** depth mode.

Both are extracted with the `controlnet_aux` preprocessors (real via the ComfyUI
driver / mock via representative Pillow maps — `config.component_mode("structure")`),
**downscaled to the working resolution** first (portrait/landscape/large photos),
and **cached per upload** in the ephemeral session so every subsequent staging op
reuses them without re-preprocessing. Base-independent: it loads only the small
`image_structure` preprocessor set, never the ~8GB Flux base.

- **Endpoints** (`service.py`, mounted under `/api/image_studio/staging`):
  - `POST /structure` — extract (or cache-reuse) the maps; returns the shared
    image-job shape (poll `GET /api/image_studio/job/{id}`). A cache hit returns
    an already-complete job with no model load and no preprocessing.
  - `GET /structure/{upload_key}/map/{which}` — debug: the `source`/`line`/`depth`
    map as a raw PNG, so extraction quality is inspectable.
- **UI:** Image Studio → Virtual Staging → upload a room photo → *Extract
  structure* → a collapsible **Structure preview** shows the line + depth maps.
- **Manual test:** `python scripts/staging_structure_demo.py` (3 sample rooms).
- **Deferred to Phase 8** (`docs/DEFERRED_VERIFICATION.md` DV-129…DV-132): real
  MLSD/depth quality, the controlnet_aux node/preprocessor-name reconciliation,
  offline preprocessor weights, and the base-independent VRAM measurement.
