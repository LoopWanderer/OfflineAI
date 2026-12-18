# Virtual Staging

Furnish/restyle/exterior staging, Place My Furniture (masked placement), and multi-view -- the #1 priority workflow.

- **Design spec:** `01_PROJECT_DESIGN.md §4.2` / §4.3
- **Built in:** `dev_phases/PHASE_3_VIRTUAL_STAGING.md`

## Models (`config.MODEL_TABLE`)

The code loads `image_control` (FLUX.1-dev GGUF with ControlNets), `image_inpaint` (FLUX.1-Fill-dev), `image_place` (FLUX.1-Fill-dev GGUF with the IP-Adapter), `image_removebg` (BiRefNet), `image_structure` (controlnet_aux line and depth maps), `image_upscale` (Real-ESRGAN) and `vlm` (Qwen2.5-VL-7B). `python scripts/export_product.py virtual_staging` lists them with their VRAM, files and licences.

## Files

| File | What it does |
|------|--------------|
| `service.py` | the routes, and which model each step loads |
| `structure.py` | the line and depth maps of a photo, cached per upload |
| `staging.py` | furnish, restyle, exterior |
| `describe.py` | what the VLM reads from a photo (the floor, a style reference), and the cache of its answers |
| `place_furniture.py` | Place My Furniture: cut out, paste, blend |
| `multiview.py` | extra angles |
| `panzoom.py` | the pan-and-zoom clip |
| `finishing.py` | touch-up |
| `lookaround.py` | the look-around tour's 360° picture: projection, masks, seam |
| `room_colours.py` | the colours of the walls, floor and ceiling, for the parts of the tour that AI invents |
| `workflows/` | the ComfyUI recipes (its own README) |

A job's bar never goes back (KI-247): its first tenth is reading the room (for extra angles the
first quarter is painting the still wider), the rest is the drawing.

## Status

| Task | Piece | State |
|---|---|---|
| 3.1 ⭐ | `structure.py` + `service.py` (structure endpoint + debug map endpoint) + `workflows/structure_{lines,depth}.json` | **done** |
| 3.2 ⭐ | `staging.py` + `describe.py` + `service.py` (furnish/restyle/exterior + presets endpoints) + `workflows/fill_band{,_lora}.json` (furnish/restyle) + `workflows/exterior{,_lora}.json` | **done** |
| 3.3 ⭐ | `place_furniture.py` + `service.py` (place_furniture endpoint) + `workflows/place_furniture_ip.json` | **done** |
| 3.4 | `multiview.py` + `panzoom.py` + `service.py` (multiview + sweep endpoints) + `workflows/multiview{,_lora}.json` | **done** |
| 3.5 | `finishing.py` + `service.py` (`touch_up` + `upscale` endpoints) + `workflows/touch_up.json` — touch-up (a masked Fill pass on the current result) and Real-ESRGAN 2×/4× upscale | **done** |
| 3.6 | AB-723 disclosure export | **scoped out by the owner** (not built; `docs/VERIFY_PHASE3.md` §9, P3-15 SKIP) |
| 2026-12-08 | `lookaround.py` + `service.py` (`lookaround` endpoint) + `frontend/js/lookaround_viewer.js` — the look-around tour | **done (mock-verified)** |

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
- **UI:** Image Studio → Virtual Staging → upload a room photo → **Preview
  structure maps** → a collapsible **Structure preview** shows the line + depth
  maps (a staging job doesn't fill the preview).
- **Manual test:** `python scripts/staging_structure_demo.py` (3 sample rooms).
- **Real checks** (`docs/DEFERRED_VERIFICATION.md` DV-129…DV-132): the maps, the node
  names and the VRAM are fine on Linux (2026-12-11); running with the network cable out
  is still owed (DV-131).

### Task 3.2 ⭐ — furnish / restyle / exterior staging

`staging.py` is the core generation: it turns a room photo plus its Task-3.1
structure maps into a staged room while keeping the geometry LOCKED. One pass per
job, a recipe per mode (`config.IMAGE_STUDIO_STAGING_MODE_SAMPLER`):

- **furnish** — an empty room → a furnished, styled room. FLUX.1 **Fill**
  (GGUF Q5_K_S) re-draws a band over the floor — from 45 % of the height down —
  with the **Union depth** ControlNet on the room's depth map (0.65). The walls,
  windows and ceiling above the band stay the photo's own, and so does what the
  user brushes with **"Keep this"** on the page (fitted units, a radiator): the
  request's `keep` mask is taken out of the band (`write_band_mask`, KI-270);
- **restyle** — a furnished room → a style swap that keeps the room: the same
  Fill recipe from 40 % down at depth 0.5, so the old furniture is replaced;
- **exterior** — an exterior photo → facade dressing: img2img on the
  Flux.1-dev control base with **MistoLine** (lineart) chained into **Union**
  (depth). The lawn and sky choices are hidden from the picker since 2026-12-12
  (they barely changed the picture, KI-109): `GET /presets` leaves them out, the
  API still accepts them, and
  `OFFLINE_AI_IMAGE_STUDIO_STAGING_HIDDEN_EXTERIOR_ASPECTS=""` shows them again.

Before furnish/restyle, the VLM (Qwen2.5-VL, `describe.py`) names the floor —
"polished grey concrete" — and the prompt says to keep it ("on the existing …
floor"), so a concrete floor is not turned into wood. With a **style reference**
the VLM also describes the reference's style, colours and materials, and that
description replaces the palette in the prompt (there is no IP-Adapter pass: on
the card it never carried the reference's look — KI-111). The questions give no
examples, since the model copies them into its answer (KI-212). The descriptions are
cached by image, so **refine again** does not reload the VLM. The cache goes with
the Image Studio session: leaving Image Studio drops it (KI-137).

A **style preset** (modern / scandinavian / farmhouse / luxury / minimalist / …)
adds a prompt fragment + an **optional interior style LoRA** from the shared
`loras/` store (attached only if present); a room type + palette complete the
prompt. **Control-strength sliders**: for fill_band, structure fidelity scales
the depth strength and creativity moves the top of the band (more creativity → a
taller band); for exterior they map to the ControlNet strength and the denoise.
Only the defaults are measured on the card. Defaults: style Modern, room Living
room, palette **No preference** (since 2026-12-12, DV-134; the scandinavian,
farmhouse, luxury and traditional presets name their furniture), structure
fidelity 0.85, creativity 0.35. Every recipe carries the **Q5_K_S →
Q4_K_M OOM fallback**. Peak estimates: furnish/restyle 13.5 GB, exterior 15.5 GB.

- **Endpoints** (`service.py`, under `/api/image_studio/staging`):
  - `POST /{furnish|restyle|exterior}` — a pollable staging job (reuses the
    Task-3.1 structure cache; the mode's base stays resident — the Fill Q5_K_S
    base, `image_place`, for furnish/restyle, the Flux.1-dev Q5_K_S control base,
    `image_control`, for exterior — so **refine again** re-runs with no reload).
  - `GET /presets` — the style / room / palette / exterior-aspect pickers + the
    control-strength defaults.
- **UI:** Image Studio → Virtual Staging → mode tabs + style/room/palette +
  fidelity/creativity sliders + optional reference → **Stage room** → a
  **before/after slider** + **Refine again**; **Preview structure maps** shows the
  Task-3.1 maps.
- **Manual test:** `python scripts/staging_demo.py` (the 6-photo matrix: 2 empty ×
  2 styles → furnish, 2 furnished × 2 → restyle, 2 exteriors × 2 → exterior; plus
  a run with a style reference, refine-again cache reuse, and the Q4_K_M
  fallback). One real job: `scripts/test_staging.py` (see its docstring).
- **Real checks** (`docs/DEFERRED_VERIFICATION.md` DV-133…DV-140, on Linux): the nodes,
  the VRAM and the OOM fallback passed (DV-135…137). In part: the geometry holds above
  the band, but with some seeds the line between wall and floor moves (DV-133, KI-266);
  styles (DV-134); a refine loads the models again, 202–220 s (DV-138, KI-116); the
  interior LoRA shows no style of its own (DV-139); exterior changes the facade only
  (DV-140, KI-109).

### Task 3.3 ⭐ — Place My Furniture (masked placement)

`place_furniture.py` is the differentiator: brush a mask on the (staged or
original) room image, upload a **specific furniture piece**, and put THAT piece
into the masked region realistically (`01_PROJECT_DESIGN.md` §4.2b row "Place My
Furniture (masked)"; a named Phase-3 risk, "furniture placement realism").

1. **Cutout** — the furniture image is background-removed to an RGBA cutout
   (**BiRefNet**, base-independent `image_removebg`, shared with Edit). Real via
   `removebg.json` / mock a representative corner-keyed Pillow cutout
   (`config.component_mode("comfy")`).
2. **Paste** — the cutout is pasted into the mask (`paste_cutout`): cropped to
   its opaque pixels, scaled to fit 94 % of the mask's box with its aspect kept,
   centred, standing just above the box's bottom edge. The **size of the brushed
   mask is the size cue**; a strongly portrait/landscape mask also folds a
   "tall"/"wide" hint into the prompt.
3. **Blend** — ONE pass of `place_furniture_ip.json`: FLUX.1-Fill (GGUF Q5_K_S)
   re-draws the mask at denoise 0.65 (0.45 when the brushed mask covers under
   10 % of the picture, so a small piece keeps its shape: KI-125,
   `IMAGE_STUDIO_PLACE_SMALL_BOX_COVERAGE` / `_SMALL_BOX_DENOISE`) with the
   XLabs IP-Adapter v2 at 1.0 on the
   cutout, so the piece keeps its shape and colours while its light and edges
   blend into the room. Peak est ≈ 12.6 GB. Carries the **Q5_K_S → Q4_K_M OOM
   fallback**. (Until 2026-12-11 this was two passes — a Fill + depth placement
   from scratch, then this recipe at 0.85 — which drew a generic chair: KI-113.)
4. **Untouched outside the mask** — the render is composited back onto the original
   room **through the mask in Python** (pure Pillow, feather clipped inside the
   brush), so every pixel the user didn't brush is byte-identical to the
   working-size copy of the original (EXIF-rotated, long edge ≤ 1024 px).

- **Endpoint** (`service.py`, under `/api/image_studio/staging`):
  - `POST /place_furniture` — a pollable job (room + mask + furniture → placement).
    Reuses the Task-3.1 structure cache. Each run loads BiRefNet for the cutout
    first and then the Fill base again, so **regenerate placement** / **adjust
    mask** pay the Fill load each time.
  - `GET /presets` now also returns the `placements` picker + `default_object`.
- **UI:** Image Studio → Virtual Staging → **Place furniture** tab → brush the
  mask on the room photo (reuses the Task-2.4 mask-brush canvas) + upload the
  furniture + name it + pick where it sits → **Place furniture** → the before/after
  slider + **Regenerate placement**.
- **Manual test:** `python scripts/place_furniture_demo.py` (the 3-furniture × 2-room
  matrix; proves the paste + blend pass, cache reuse, the untouched-outside-mask
  composite byte-for-byte, and the Q4_K_M fallback).
- **Real checks** (`docs/DEFERRED_VERIFICATION.md` DV-141…DV-147, on Linux): the VRAM,
  the nodes, the OOM fallback and the cutout passed (DV-143…146). In part: the piece is
  recognisable but small details drift (DV-141), its shadows are faint (DV-142), and its
  size follows the mask while its proportions stay its own (DV-147).

### Task 3.4 — Multi-view angles and the pan-and-zoom clip

`multiview.py` and `panzoom.py` add two features under one **honest promise** —
consistent extra **stills** + a short **clip**, *not* a 3D walkthrough
(`01_PROJECT_DESIGN.md` §4.2b row "Multi-view staging", §4.4 "no free-roam 3D
walkthrough from one photo"; the risk row "say so in UI"):

1. **Angles.** From the staged result, generate N alternate viewpoints (1–6,
   default 3: pan left, pan right, step closer; also step back, raise view,
   lower view) for a **modest** camera shift (the plausible range is
   `pan ±8% · tilt ±5% · yaw ±6° · zoom ±6%`, clamped in code). Where the chosen
   angles look past the photo, FLUX.1-Fill first paints the staged still **wider**, once,
   on those sides (`widen_still`, the touch-up recipe on `image_place`; KI-258), and the depth
   map is read from the wider picture. The **still and its depth map are then warped
   together** for each angle (KI-115) and re-rendered lightly (about denoise 0.45), through
   Union depth only, with the **SAME seed, style prompt and LoRA LOCKED** so the furnishing
   stays consistent across angles. "Step closer" alone needs no widening. If the widening
   fails, the page says so and the strip an angle uncovers is filled (OpenCV Telea) and
   re-rendered fully by a DifferentialDiffusion mask, as before;
   `OFFLINE_AI_IMAGE_STUDIO_MULTIVIEW_WIDEN=0` does the same on purpose. Three angles take 9 to
   14 minutes with the widening, about 6.5 without (measured 2026-12-17, DV-399, KI-263).
   The wider still is kept for the session: the next angles of the same still and seed that
   need the same sides start from it, and Fill isn't loaded (`multiview.wide_key`). The
   angles run on the shared Flux.1-dev **GGUF Q5_K_S** control base (`image_control`); Q4_K_M on OOM (once one angle falls back, the rest stay on
   Q4_K_M). Renders run one after another on the resident base (no reload). Real via
   `multiview{,_lora}.json` / mock a **representative warp of the actual staged
   still** (same room, modest shift — `config.component_mode("comfy")`).
2. **Pan-and-zoom clip.** A crop of the staged photo moves across it in code
   (`panzoom.py`): **Push in** (the default, 1.00 → 1.12), **Pan left to right** or
   **Pan right to left** (at 1.08), eased, sub-pixel, never past the photo's edge. 5 s at
   30 fps, the photo's own size up to 1920 px, an H.264 mp4 (an animated WebP without
   ffmpeg, and the job says so). It runs on the CPU, the same in mock and real mode: no
   model, no ComfyUI, no VRAM, and the Flux models staging has loaded stay loaded. It
   replaced the Wan2.2 camera sweep on 2026-12-15 (the owner's decision M): every frame
   is the photo, nothing is invented. Config: `IMAGE_STUDIO_PANZOOM_*`.

- **Endpoints** (`service.py`, under `/api/image_studio/staging`):
  - `POST /multiview` — a pollable job: staged still → N angle stills. Fill, the depth
    preprocessor and the control base load one after the other; with the wider still of an
    earlier set only the last of them; without the widening the
    depth map comes from the Task-3.1 structure cache. The control base stays resident.
  - `POST /sweep` — `{image, preset}` → a pollable job that makes the pan-and-zoom
    clip (the route kept its old name).
  - `GET /presets` now also returns `multiview` (angle presets, count defaults, the
    documented `plausible_range`, the clip's camera moves, and the **verbatim-close
    honest-limit notice** — one server-side source of truth).
- **UI:** under the staged before/after — a **Multi-view** panel with the honest-
  limit notice, an **extra-angles** slider + **Generate angles** (→ an angles
  strip of consistent viewpoints) and a **Pan-and-zoom clip** button with its three
  camera moves (→ a clip player and a download).
- **Manual test:** `python scripts/multiview_demo.py` (mock mode: 2 staged rooms →
  3 angles each + a clip per camera move).
- **Real checks** (`docs/DEFERRED_VERIFICATION.md`, all on Linux): DV-148…DV-152 (the same
  room in each angle, how far a view can move, the VRAM, the Q4_K_M fallback, the nodes),
  DV-399 (with the widening: one side view in 12 still shows a strip, before all of them),
  DV-303 (the clip).

### Task 3.5 — touch-up, upscale and undo

- **Touch-up** (`POST /staging/touch_up`, `finishing.py`, `workflows/touch_up.json`):
  a plain FLUX.1-Fill GGUF Q5_K_S inpaint (`image_place`, shared with Place) on the
  current result, inside a painted mask (a mask is required, else 422), with an
  optional prompt: 25 steps, guidance 30, denoise 1.0 (Edit's inpaint settings),
  long edge ≤ 1024, the Q4_K_M fallback on an OOM, no ControlNet or IP-Adapter.
- **Upscale** (`POST /staging/upscale`): Real-ESRGAN 2× or 4× (`image_upscale`,
  base-independent); the Flux base is unloaded first.
- **Undo:** a client-side stack of the finishing chain (nothing kept on the server).
- **Manual test:** `python scripts/finishing_demo.py`. Real checks: DV-155…DV-158.

### Look-around tour (2026-12-08)

The owner asked for a Street-View-style look-around of the staged house: 2D
images that feel 3D. Like Street View, each room is one **360° image**
(equirectangular, 2:1) shown on the inside of a sphere; arrows jump between
rooms. It is not free-roam 3D: you turn and zoom where you stand, and the
arrows move you to the next spot.

**Building a room's 360** — `POST /api/image_studio/staging/lookaround` (a job
on the shared poll). The source is either:

- **one photo** (staged or not). It is projected onto the 360 canvas using its
  lens (35 mm-equivalent: from the request, else the EXIF, else 26 mm, a
  phone's main camera). FLUX.1-Fill paints everything the camera did not see.
  **Those walls are invented**: they follow the style, not the real room.
- **a phone panorama** — a cylindrical strip. How far it goes round is given or
  guessed from its shape (an upright phone sees ~65° vertically); a guess of
  330° or more whose two ends show the same spot counts as all the way round
  (KI-229). Fill adds the ceiling, the floor and any missing angle. A 2:1 image
  (a 360 camera) is used as it is. A panorama can't be staged (KI-230): the page
  takes "Stage it" away, and the server answers 422 with the same sentence.

The steps, each model loaded alone (`_acquire_edit_models`):

1. *(photo + "Stage it")* stage the photo with the furnish/restyle recipe,
   as a Furnish or Restyle job does: the VLM names the floor (cached per
   photo), then the mode's own base renders it (the Fill base, `image_place`;
   KI-134);
2. project onto a 1536×768 canvas (CPU, `lookaround.py`);
3. **Fill** (FLUX.1-Fill fp8, `image_inpaint`, the Edit inpaint recipe) paints
   the unknown area; the mask reaches 1% of the width into the known area so
   it blends. Before it, the VLM names the colours of the walls, the floor and the
   ceiling in the photo for the text (`room_colours.py`, cached per photo): without
   them the invented walls come out greyer (KI-229, the owner's answer X). Left out
   when the user described the room; what the VLM isn't sure about is left out too,
   and if it fails the tour goes on without;
4. **seam pass**: the canvas is turned 180° and Fill goes over a band where the
   two ends meet, so the view wraps without a line. The band fades out on both
   sides, and a strength below 1 keeps part of what is there
   (`IMAGE_STUDIO_LOOKAROUND_SEAM_*`; first guesses, DV-373). Left out for a
   panorama that goes all the way round: its ends are real and meet (KI-229);
5. **Real-ESRGAN** up to 4096×2048;
6. **paste back**: the real (or staged) photo is re-projected at 4096×2048 and
   blended in with a soft edge, so the part that was photographed stays sharp.

Painted results are composited back through their mask, so unpainted pixels
skip the VAE round trip. With a 2:1 360 image, nothing is
painted and no model loads unless it needs enlarging.

**The tour** lives in the page (`image_studio.js`, `wireTour`): rooms with
names, a start room, and per room a start direction and arrows (`{to, yaw,
pitch}`, yaw 0 = the photo's centre, positive = right). "Add arrow where I'm
looking" puts an arrow to the chosen room in the current direction, and
optionally one back, placed behind you on arrival. **Export tour** writes one
offline HTML file with three.js (r128, MIT) and `lookaround_viewer.js` inlined,
so the tour opens on any device with no server. Nothing is kept on the server:
leaving Image Studio wipes the jobs (and cancels a build still running, KI-002),
so export the tour to keep it. A tour holds at most 24 rooms; "Download this 360°
image" saves `<name>_360.jpg`, and "Use the current staged result" builds a room
from the staging pane's last result. A room build that would unload the models a
staging job is using (or the reverse) is refused with a 503 "Busy: the Virtual
Staging furnish is still running. Try again when it finishes." (KI-001). On a structure-cache miss, step 1 loads
the structure preprocessors (`image_structure`) before the VLM.

**Viewer** (`frontend/js/lookaround_viewer.js`): drag to look, scroll or `+`/`-` to
zoom (30–100°), arrow keys, pitch limited to ±52° (KI-229; in an exported tour too), a fade between rooms (no touch
pinch handler). Without
WebGL it shows the flat 360 image with buttons for the arrows.

**Limits:** the invented walls, ceiling and floor are guesses; straight up and
straight down (the poles of the 360 image) look twisted, because Fill does not
know about the 360 projection. The view stops at ±52°, where the twisted middle stays
out of sight at the normal zoom; zoomed far out, it can still come into view. Settings:
`config.IMAGE_STUDIO_LOOKAROUND_*` (§15l-2). Real-hardware checks: DV-280…DV-282.

