# Video Studio (Phase 7)

Video **Face Swap**, **Upscale** and **Style** on short clips, through the shared
Phase-2 ComfyUI driver. **Face Swap** (Task 7.2) and **Upscale** (Task 7.3) are
base-independent and run with **no** diffusion base loaded. **Style** (Task 7.4) is a
thin **preset layer over the Wan2.2 TI2V-5B GGUF Q8 V2V recipe** — the heaviest,
most VRAM-constrained engine, so it runs **alone** on the 16GB card.

The user-facing **Generate** mode (text/image/video-to-video, `POST /generate`) was
removed on 2026-12-08 (owner decision). Its Wan render core (below) stays, because
Style runs on it. Virtual Staging's camera sweep runs the same Wan2.2 TI2V-5B model
through its own recipe (`image_studio/virtual_staging/workflows/sweep.json`), not
this product's `wan_i2v.json`.

Reference: `01_PROJECT_DESIGN.md` §6, `dev_phases/PHASE_7_VIDEO_STUDIO.md`.

## Task 7.1 — the Wan render core

```
service.py    FastAPI router + the pollable render job (exclusive Wan acquire)
jobs.py       VideoJob — step progress + a self-correcting ETA
render.py     the engine touchpoint: real Wan recipe vs a Pillow mock clip
recipes.py    the recipes + param builders (Style uses wan_v2v)
workflows/    wan_{t2v,i2v,v2v}.json (+ README: node choices + 16GB offload)
```

### Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| `GET`  | `/api/video_studio/caps` | hard caps + the honest expectation copy + capability |
| `GET`  | `/api/video_studio/capability` | is the Wan engine offered? (button gate) |
| `GET`  | `/api/video_studio/job/{id}` | poll a Wan job's step progress + ETA + the clip |
| `GET`  | `/api/video_studio/result/{id}/{name}` | download the clip (mp4 / animated webp) |

### What the core provides

1. **GGUF-Q8 recipes** — `workflows/wan_{t2v,i2v,v2v}.json`, driven via
   `recipes.py`. Style uses `wan_v2v`. `wan_i2v` (the canonical Wan
   image-to-video) and `wan_t2v` have no caller since Generate was removed; the
   staging sweep carries its own `sweep.json` and could import `wan_i2v` later. Node choices + the encoder/VAE offload
   strategy: `workflows/README.md`.
2. **Hard caps from config** — max duration (~5s), max long edge (≤720p), fps (24),
   clamped on **every** request (`config.video_studio_*` helpers); the UI shows the
   caps + the line *"Short, lower-resolution clips — a render takes several minutes
   on this hardware."*
3. **A long pollable job with step progress + ETA** — `jobs.VideoJob` run in a
   worker thread; Wan registers with the Model Manager as **EXCLUSIVE**: acquiring
   it unloads **everything else first** and blocks any other product from loading
   while it is resident (`acquire(..., exclusive=True)`). Since KI-001 (2026-12-12)
   that unload is `release_all(unless_busy=True)`: if another job is still using
   the GPU, the accepted Style job fails with "Busy: … is still running. Try
   again when it finishes." instead of breaking it.
4. **A result player + mp4 download** — the clip is embedded as a data-URL for the
   inline `<video>`/`<img>` player and written to the session temp dir for the
   guarded download route. ComfyUI's copies (the app's `offline_ai_*` upload, the
   result clip, and the first-frame PNG / `-audio` file VHS writes beside it) are
   deleted after each run (KI-003), so the clip lives only in the session temp dir.

**Leaving Video Studio** (2026-12-12, KI-002) cancels its running jobs: a queued
ComfyUI prompt is taken off the queue, a running one is interrupted, and the job
ends `cancelled`; nothing it produced is kept (real check: DV-294).

### VRAM budget

Wan2.2 TI2V-5B Q8 ≈ **13GB** (the `MODEL_TABLE["video"]` row) — the est peak the
meter + job meta report. The umt5-xxl encoder is a GGUF kept in **system RAM** and
the Wan VAE is small, so only the diffusion transformer sits in VRAM. Margin under
16GB ≈ **3GB** (recorded per job in `meta.vram_margin_gb`). Phase 8 reconciles the
measured peak by editing that one row (DV-253…DV-257 in
`docs/DEFERRED_VERIFICATION.md`).

### Sandbox behaviour (`01_SANDBOX_WORKFLOW.md`)

Everything but the Wan render runs **for real** here: the Model Manager +
exclusivity, the caps clamping, the job/ETA pipeline, the clip player + download,
the recipe validation. `render.py`'s mock produces a genuinely-viewable clip with
pure Pillow (v2v = the uploaded clip's own frames restyled, motion preserved) so
the flow is demonstrable without a GPU.

## Task 7.2 — video face swap (per-frame ReActor, base-independent)

```
faceswap.py   FastAPI router + the pollable per-frame swap job (base-independent acquire)
              + the engine touchpoint: real ReActor recipe vs a Pillow per-frame mock
              + ffprobe/Pillow clip probing + the ffmpeg audio-remux guard
workflows/    reactor_video_faceswap.json (VHS_LoadVideo → batched ReActorFaceSwap
              → optional ReActorRestoreFace → VHS_VideoCombine; see workflows/README.md)
```

### Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| `GET`  | `/api/video_studio/faceswap/caps` | hard caps + the honest expectation copy + capability |
| `GET`  | `/api/video_studio/faceswap/capability` | is face swap offered? (button gate) |
| `POST` | `/api/video_studio/faceswap` | source face + target clip → a pollable job |
| `GET`  | `/api/video_studio/faceswap/job/{id}` | poll **per-frame** progress + ETA + the clip |
| `GET`  | `/api/video_studio/faceswap/result/{id}/{name}` | download the swapped clip (mp4 / animated webp) |

### What Task 7.2 asks for

1. **Per-frame swap + reassembly, audio preserved** — the ReActor video path
   (`reactor_video_faceswap.json`): `VHS_LoadVideo` → batched `ReActorFaceSwap`
   (every frame) → optional `ReActorRestoreFace` → `VHS_VideoCombine`, which muxes
   the **source clip's audio** back in. Frame→mp4 + audio remux via ffmpeg is the
   fallback if a build emits frames.
2. **Face tracking** — InsightFace (retinaface) re-detects the face on every frame,
   so the swap follows the subject across the clip.
3. **Optional GFPGAN restore pass per frame** — the chained `ReActorRestoreFace`
   node (default on; `restore=false` nulls it with visibility 0.0).
4. **Base-independent — no Wan/Flux loaded** — acquiring the small `video_faceswap`
   tool (~2GB) **unloads everything else first** (incl. any warm Wan base), so no
   diffusion base is resident (the Task-7.2 "Done when") — unless a job is still
   using those models: then the request is refused with a 503 "Busy: the Video
   Studio restyle is still running. Try again when it finishes." (KI-001); Release VRAM still frees everything (it asks first while a job runs). The reverse also holds: a
   later Wan render frees the warm face-swap tool first, so Wan still runs alone.
5. **Hard caps from config + honest expectation copy** — input length (seconds /
   frame count) + resolution capped server-side; a longer/higher-res upload is
   processed up to the cap with an honest *"only the first N frames were swapped"*
   note, and frames above the long-edge cap are downscaled.
6. **A pollable job with PER-FRAME progress + ETA** — reuses `jobs.VideoJob`
   (frames map onto the step-progress + ETA pipeline). The recipe makes several
   passes over the frames, and the page shows one named bar per pass ("Analysing
   faces 40/165", "Swapping faces 40/165", "Restoring faces 40/165"), its ETA
   restarting with each (KI-154). Each pass is named from the node that sends it
   (`faceswap.FACESWAP_PASSES`, by node type in `reactor_video_faceswap.json`).

### VRAM budget

`video_faceswap` ≈ **2GB** (InSwapper ONNX + InsightFace + optional GFPGAN) — the
`MODEL_TABLE["video_faceswap"]` row. **No Wan or Flux base**, so the est peak is
~2GB and the margin under 16GB ≈ 14GB (`meta.vram_margin_gb`). This is the whole
point of "base-independent".

### Sandbox behaviour (`01_SANDBOX_WORKFLOW.md`)

Everything but the ReActor swap + real audio remux runs **for real** here: the
base-independent Model-Manager acquire (no Wan/Flux resident), the caps clamping,
the per-frame job/ETA pipeline, the clip player + download, the recipe validation,
the ffmpeg-absent audio-remux guard. `faceswap.py`'s mock composites a circular
crop of the source face onto a **consistent tracked region of every frame** — so
the swap holds across frames **without flicker** — optionally sharpening the swapped
region when restore is on. The sandbox animation carries no audio; the flags say so
honestly and record that the real path preserves the source track.
`scripts/demo_video_faceswap.py` runs the whole flow, proving base-independence
(a warm Flux/exclusive-Wan base is freed) and restore on/off.

Deferred to Phase 8 (real GPU / ReActor weights): DV-259…263 in
`docs/DEFERRED_VERIFICATION.md` — real per-frame swap quality (holds without
flicker), face tracking across the clip, audio preserved in the real mux,
base-independence in real VRAM/logs, and the blind-authored ReActor/VHS node names.

## Task 7.3 — video upscale (per-frame Real-ESRGAN, base-independent)

```
upscale.py    FastAPI router + the pollable per-frame upscale job (base-independent acquire)
              + the engine touchpoint: real ffmpeg-extract/per-frame-ESRGAN/ffmpeg-
              reassemble vs a Pillow per-frame resize+sharpen mock
              + ffprobe/Pillow clip probing
render.py     + extract_frames() / mux_audio() -- the ffmpeg helpers this task adds,
              alongside the assemble_frames_to_mp4() Task 7.1 already built
```

No workflow file of its own: `upscale.py` points straight at
`image_studio/workflows/upscale.json` — **Task 2.4's Real-ESRGAN recipe, reused
verbatim** — and submits it once per extracted frame (see
`workflows/README.md`'s "upscale" section).

### Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| `GET`  | `/api/video_studio/upscale/caps` | hard caps + the honest expectation copy + capability |
| `GET`  | `/api/video_studio/upscale/capability` | is upscale offered? (button gate) |
| `POST` | `/api/video_studio/upscale` | clip → a pollable per-frame job |
| `GET`  | `/api/video_studio/upscale/job/{id}` | poll **per-frame** progress + ETA + the before/after clips |
| `GET`  | `/api/video_studio/upscale/result/{id}/{name}` | download a clip (original or upscaled; mp4 / animated webp) |

### What Task 7.3 asks for

1. **ffmpeg frame extraction → Real-ESRGAN 2x per frame (batched) → ffmpeg
   reassembly with audio muxed back** — `render.extract_frames()` pulls every
   frame to disk (downscaled on extraction if the source exceeds the
   resolution cap); each frame runs through Task 2.4's `upscale.json` recipe via
   the shared ComfyUI driver, in `VIDEO_STUDIO_UPSCALE_BATCH_SIZE`-frame chunks;
   `render.assemble_frames_to_mp4()` muxes the result at the source fps, and
   `render.mux_audio()` remuxes the original audio track if the source had one.
2. **A pollable job with frame-count progress** — reuses `jobs.VideoJob`, exactly
   like Task 7.2's face swap.
3. **A duration cap from config** — `VIDEO_STUDIO_UPSCALE_MAX_SECONDS` /
   `_MAX_FRAMES` clamp the input server-side; the expectation copy says
   per-frame upscaling is slow.
4. **VRAM small (ESRGAN only)** — **base-independent**: acquires the SAME
   `image_upscale` MODEL_TABLE row Task 2.4 already registered (~0.5GB), so it
   loads **neither** the Wan base **nor** any Flux base; acquiring it unloads
   Video Studio's own warm siblings (incl. any exclusive Wan) first — unless a
   job is still using them: then a 503 "Busy: … is still running. Try again when
   it finishes." (KI-001).
5. **Side-by-side before/after preview** — the job completes with **two**
   clips (`clips[0]` = the original upload, `clips[1]` = the upscaled result),
   both downloadable; the pane (`vs-upscale-panel` / `video_upscale.js`) renders
   them in two columns.

### VRAM budget

`image_upscale` ≈ **0.5GB** (Real-ESRGAN) — the **same** `MODEL_TABLE["image_upscale"]`
row Image Studio's Edit "Upscale" (Task 2.4) already registered. **No Wan or Flux
base**, so the est peak is ~0.5GB and the margin under 16GB ≈ 15.5GB
(`meta.vram_margin_gb`).

### Sandbox behaviour (`01_SANDBOX_WORKFLOW.md`)

Everything but the per-frame Real-ESRGAN pass + real ffmpeg extraction/mux runs
**for real** here: the base-independent Model-Manager acquire (no Wan/Flux
resident, shared with Image Studio's own upscale acquire), the caps clamping,
the per-frame job/ETA pipeline, the before/after clip pair + download, the
ffmpeg-absent extract/mux guards. `upscale.py`'s mock does a **real** Pillow
LANCZOS resize + UnsharpMask on every frame — not a labelled placeholder — so
the before/after preview is honest evidence: the "after" clip's decoded pixel
size is `scale`× the "before" clip's (for sources within the 960 px input cap; the
output edge is clamped to 2560 px). `scripts/demo_video_upscale.py`
runs the whole flow at 2x and 4x, proving base-independence (a warm
Flux/exclusive-Wan base is freed) and the before/after pairing.

Deferred to Phase 8 (real GPU / Real-ESRGAN weights / ffmpeg): DV-264…269 in
`docs/DEFERRED_VERIFICATION.md` — real per-frame upscale quality, the real
ffmpeg extract→upscale→reassemble round trip, audio preserved in the real mux,
base-independence in real VRAM/logs, per-frame submission throughput/caching on
the real ComfyUI build, and the blind-authored per-frame recipe submission.

### Enhance option (added 2026-12-08)

The Upscale pane has an **"Enhance too"** checkbox. When ticked, every frame is
cleaned up before it is upscaled (`UpscaleRequest.enhance`, an
`EnhanceSettings`):

| Setting | Default | What it does |
|---|---|---|
| `auto_fix` | on | Exposure, white balance and contrast. **One** correction is measured over up to `VIDEO_STUDIO_ENHANCE_MEASURE_FRAMES` (12) sample frames and applied to every frame, so the brightness and colour cannot flicker. A flat or foggy frame is left mostly alone. |
| `denoise` | `light` | `off` / `light` / `strong`. OpenCV's multi-frame non-local means: each frame is cleaned using its neighbours (`VIDEO_STUDIO_ENHANCE_TEMPORAL_WINDOW` = 3, mirrored at the clip's ends), so the noise does not crawl. Clips shorter than the window fall back to per-frame denoise. |
| `sharpen` | 0.3 | Unsharp mask, 0–1. |
| `face_restore` | off | GFPGAN on every frame (Image Studio's `facerestore.json`, key `image_facerestore`, loaded beside Real-ESRGAN; still no Wan or Flux base). Can flicker on small or turning faces. |
| `face_strength` | 0.7 | GFPGAN blend strength, 0–1, used only with `face_restore` (`IMAGE_STUDIO_EDIT_FACERESTORE_DEFAULT_STRENGTH`). API only: the pane has no control for it. |

The CPU steps are Image Studio's Enhance code (`image_studio/enhance.py`:
`measure_fix`, `apply_fix`, `enhance_frames`). With every setting off the
request is treated as a plain upscale. The job meta records `enhance` (the
settings), `enhance_applied` (the steps in order, shown under the result) and
`enhance_stats` (the measured correction).

In the sandbox the CPU steps run for real on the mock path; the face restore is
listed as "skipped in the sandbox preview". Tests: `tests/test_video_upscale.py`,
the section headed "The 'Enhance' option". Real-footage check: DV-283.

## Task 7.4 — style transfer (preset restyle over V2V)

```
service.py    + StyleRequest, style_caps(), the preset composers, and
              POST /style — a THIN layer over Task 7.1's V2V render path (no new
              module, no new engine touchpoint)
config.py     VIDEO_STUDIO_STYLE_PRESETS + the strength→bounded-denoise helpers
```

No workflow file of its own and **no new model**: Style drives `wan_v2v.json`
(Task 7.1) with a preset's prompt fragment + a tuned bounded denoise, and renders
through the SAME exclusive-Wan render path (`_run_generate_job`, the core's job
runner, named for the removed Generate mode) — so it
inherits every guarantee (caps, exclusivity, the job/ETA pipeline, the player +
download) rather than re-implementing them.

### Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| `GET`  | `/api/video_studio/style/presets` | the style presets + caps + capability |
| `GET`  | `/api/video_studio/style/caps` | alias of `/style/presets` |
| `POST` | `/api/video_studio/style` | clip + preset + strength → a pollable job |
| `GET`  | `/api/video_studio/job/{id}` | poll step progress + ETA + the clip (the Wan core's poll) |
| `GET`  | `/api/video_studio/result/{id}/{name}` | download the restyled clip (**shared**) |

### What Task 7.4 asks for

1. **Style presets → prompt fragments + tuned denoise** — `VIDEO_STUDIO_STYLE_PRESETS`
   (config): 10 presets covering the design-doc / task looks (cinematic film-look,
   watercolor, oil painting, anime, ink comic, flat vector, 3D animation, claymation,
   pixel art, film-noir). Each maps to a positive `prompt` fragment, an extra
   `negative` fragment, and a **tuned `denoise_lo`/`denoise_hi` window**.
2. **A strength slider (subtle ↔ strong)** — a normalized 0..1 value that
   interpolates within the preset's window via `config.video_studio_style_denoise`.
   Every window is clamped to the **global bounded V2V window (0.2–0.7)**, so the
   input clip's motion + composition **always** survive — subtle looks (film-look)
   sit low, heavy transforms (claymation/pixar/pixel) sit higher, but none escapes
   the motion-preserving band.
3. **The same caps + expectation copy** — Style uses the Wan core's `caps()`
   (≤5s, ≤720p, 24fps) and the honest *"short clips, several minutes to render"*
   line; the pane shows them up front.
4. **Pane** — `#vs-style-panel` / `video_style.js`: clip upload, a preset picker
   (cards), the strength slider (which reflects the real mapped denoise), an
   optional extra-detail box, duration (1–5 s, default 4), resolution (512–720,
   default 704) and seed controls, the result player + download. `steps` and
   `negative_prompt` are API only.

### Preset denoise windows (blind-authored; Phase-8-tunable)

| Preset | `denoise_lo`–`denoise_hi` | note |
|--------|---------------------------|------|
| `cinematic` | 0.25–0.45 | subtle grade — keeps most of the footage |
| `noir` | 0.30–0.55 | monochrome regrade |
| `watercolor` / `oil_painting` | 0.35–0.60 | painterly, moderate |
| `anime` / `comic_ink` / `vector` | 0.40–0.65 | flatter 2D restyle |
| `pixar_3d` / `claymation` / `pixel_art` | 0.45–0.70 | heavier transform |

The looks themselves are blind guesses (§5 of the sandbox workflow): the real
sweet spots are reconciled on the GPU in Phase 8 (DV-270…273) by editing these
`config.py` numbers.

### Fallback variant (documented, NOT built — Phase-8 decision)

The task requires evaluating **one** fallback before anything heavier, *without*
new model downloads. If a heavy-transform preset (anime/claymation) can't reach a
convincing look while STILL preserving motion at ≤0.7 denoise, the chosen fallback
is **keyframe-restyle-with-Flux + V2V interpolation**:

- restyle a handful of **keyframes** with Image Studio's existing Flux style-transfer
  (Task 2.5 ControlNet/IP-Adapter, **already in the bundle**), then
- **propagate/interpolate** across the clip with Wan V2V (bounded denoise, the
  keyframes as anchors).

This reuses **only already-bundled models** (Flux GGUF + Wan) — **no new download**.
It is deliberately **not built now**: the primary V2V-preset path is the whole
point of "thin layer," and building the two-engine fallback is heavier work gated
on real-hardware evidence (DV-272). If Phase 8 shows the primary look is good
enough at preservable denoise, the fallback is never needed.

### VRAM budget

The Wan core's footprint: the `video` pack (~**13GB**), acquired **EXCLUSIVELY**
(everything else unloads first, other products blocked while resident). Margin under
16GB ≈ **3GB** (`meta.vram_margin_gb`). Style adds nothing to the footprint.

### Sandbox behaviour (`01_SANDBOX_WORKFLOW.md`)

Everything but the Wan render runs **for real** here: the preset→bounded-denoise
mapping, the composed prompt, the caps clamping, the exclusive-Wan acquire, the
job/ETA pipeline, the clip player + download (the **shared** `/job` + `/result`
routes). The render itself is Task 7.1's V2V mock — the input clip's own frames
re-timed with a denoise-scaled restyle tint — so **motion is preserved** and the
whole flow is demonstrable without a GPU. `scripts/demo_video_style.py` runs the
Task-7.4 manual test (one clip × two presets at contrasting strengths) with
peak-VRAM logging and the exclusivity proof.

Deferred to Phase 8 (real GPU / Wan weights): DV-270…273 in
`docs/DEFERRED_VERIFICATION.md` — two presets restyle with recognizable
content/motion, the strength slider modulates at bounded denoise, the per-preset
windows produce their intended looks (re-tune / apply the Flux-keyframe fallback if
not), and Style adds no new model download.
