# Virtual Staging

Furnish/restyle/exterior staging, Place My Furniture (masked placement), and multi-view -- the #1 priority workflow.

- **Design spec:** `01_PROJECT_DESIGN.md §4.2` / §4.3
- **Built in:** `dev_phases/PHASE_3_VIRTUAL_STAGING.md`

## Status

| Task | Piece | State |
|---|---|---|
| 3.1 ⭐ | `structure.py` + `service.py` (structure endpoint + debug map endpoint) + `workflows/structure_{lines,depth}.json` | **done** |
| 3.2 ⭐ | `staging.py` + `service.py` (furnish/restyle/exterior + presets endpoints) + `workflows/{furnish,restyle,exterior}[.json / _lora.json]` + `workflows/staging_ref.json` | **done** |
| 3.3–3.6 | Place My Furniture, multi-view, refine/upscale, AB-723 disclosure export | to do |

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

### Task 3.2 ⭐ — furnish / restyle / exterior staging

`staging.py` is the core generation: it turns the Task-3.1 structure maps into a
staged room while keeping the geometry LOCKED. Every mode conditions Flux
(**GGUF Q5_K_S**, T5 in RAM) on the SAME control stack — **MistoLine** (lineart)
chained into **ControlNet Union Pro 2.0** (depth) — so walls, windows and doors
don't drift (Phase 3's risk #1):

- **furnish** — an empty room + its maps → a furnished, styled room (from the
  locked structure, empty latent);
- **restyle** — a furnished room → a style swap that keeps the layout (img2img,
  higher denoise);
- **exterior** — an exterior photo → lawn / facade / sky dressing (img2img).

A **style preset** (modern / scandinavian / farmhouse / luxury / minimalist / …)
adds a prompt fragment + an **optional interior style LoRA** from the shared
`loras/` store (attached only if present — Civitai downloads are Phase-8); a room
type + palette complete the prompt. **Control-strength sliders** (structure
fidelity vs. creativity) map onto the ControlNet strength + the sampler
denoise/guidance, with safe defaults **biased toward geometry fidelity**.

At 1024px the ControlNet pass and any **IP-Adapter reference pass** run as
**SEQUENTIAL passes** (§4.3) — the stacked MistoLine + Union + IP-Adapter busts
16GB, but base + max(2 CNs, IP-Adapter) ≈15.5GB fits; ComfyUI's VRAM is freed
between passes. Both carry the **Q5_K_S → Q4_K_M OOM fallback**.

- **Endpoints** (`service.py`, under `/api/image_studio/staging`):
  - `POST /{furnish|restyle|exterior}` — a pollable staging job (reuses the
    Task-3.1 structure cache; the control base stays resident so **refine again**
    re-runs with no reload).
  - `GET /presets` — the style / room / palette / exterior-aspect pickers + the
    control-strength defaults.
- **UI:** Image Studio → Virtual Staging → mode tabs + style/room/palette +
  fidelity/creativity sliders + optional reference → **Stage room** → a
  **before/after slider** + **Refine again**; **Preview structure maps** shows the
  Task-3.1 maps.
- **Manual test:** `python scripts/staging_demo.py` (the 6-photo matrix: 2 empty ×
  2 styles → furnish, 2 furnished × 2 → restyle, 2 exteriors × 2 → exterior; plus
  a sequential 2-pass run, refine-again cache reuse, and the Q4_K_M fallback).
- **Deferred to Phase 8** (`docs/DEFERRED_VERIFICATION.md` DV-133…DV-140): the
  geometry-lock overlay check (the #1 quality bar), furniture coherence + style
  fidelity, the blind-authored recipe-node reconciliation, the measured
  sequential-pass peak VRAM (<16GB at 1024px), the real OOM fallback, refine
  without reloads, real interior-LoRA steering, and exterior realism.
