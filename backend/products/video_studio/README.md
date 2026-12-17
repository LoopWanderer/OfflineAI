# Video Studio (Phase 7)

Video **Face Swap**, **Upscale** and **Style** on short clips. **Face Swap** (Task 7.2)
and **Upscale** (Task 7.3) run small per-frame models through the shared ComfyUI driver.
**Style** (Task 7.4) is six image filters on the CPU (no model, no GPU), and one look, Anime,
that FLUX redraws.

Wan2.2 is gone. The **Generate** mode (text/image/video-to-video) was removed on
2026-12-08, and Style and Virtual Staging's camera clip stopped using Wan on 2026-12-15
(the owner's decisions M and N). So nothing here holds the whole GPU any more: every
tool can sit beside the others' models, within the Model Manager's one-product rule.

Reference: `01_PROJECT_DESIGN.md` §6, `dev_phases/PHASE_7_VIDEO_STUDIO.md`.

```
jobs.py       VideoJob: step progress, named passes, a self-correcting ETA; the job's thread
render.py     the shared ffmpeg helpers: extract frames, build the mp4, put the audio back
faceswap.py   Face Swap          upscale.py   Upscale (+ Enhance)
service.py    Style's routes     filters.py   Style's six filter looks
redraw.py     Style's Anime: FLUX keyframes carried over the clip with optical flow
backend/clip_io.py   clips in and out of plain frames with ffmpeg; probes a clip; looks inside a PNG
workflows/    reactor_video_faceswap.json, flux_keyframe.json (+ README)
```

### What every tool shares

- **A pollable job.** The request returns a job id; the page polls for a named bar and an
  ETA, and shows the finished clip with a download button.
- **Caps from config**, checked on the server. A longer clip is cut and the page says so.

  | Tool | Length | Long edge | Upload |
  |---|---|---|---|
  | Face Swap | 6 s, 180 frames | 1280 px | 128 MB |
  | Upscale | 4 s, 96 frames | 960 px in, 2560 px out | 96 MB |
  | Style | 6 s, 180 frames | 1280 px | 64 MB |

- **An animated GIF, WebP or PNG is a clip too**, in every tool (KI-242).
- **The clip stays in the session.** The result lives in the session's temp folder; the
  copies ComfyUI wrote are deleted after each run (KI-003).
- **Leaving Video Studio** (KI-002) cancels its running jobs: a queued ComfyUI prompt
  comes off the queue, a running one is interrupted, a Style job stops at the next frame.
  The Cancel button beside the bar stops that job alone.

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
| `POST` | `/api/video_studio/faceswap` | source face + target clip (a video, or an animated GIF, WebP or PNG; `clip_io.is_animated_png` looks inside, KI-242) → a pollable job |
| `GET`  | `/api/video_studio/faceswap/job/{id}` | poll **per-frame** progress + ETA + the clip |
| `GET`  | `/api/video_studio/faceswap/result/{id}/{name}` | download the swapped clip (mp4 / animated webp) |

### What Task 7.2 asks for

1. **Per-frame swap + reassembly, audio preserved** — the ReActor video path
   (`reactor_video_faceswap.json`): `VHS_LoadVideo` → batched `ReActorFaceSwap`
   (every frame) → optional `ReActorRestoreFace` → `VHS_VideoCombine`, which muxes
   the **source clip's audio** back in. A clip without sound gets the recipe without
   that audio input, which would stop the job (KI-192). Frame→mp4 + audio remux via ffmpeg is the
   fallback if a build emits frames.
2. **Face tracking** — InsightFace (retinaface) re-detects the face on every frame,
   so the swap follows the subject across the clip.
3. **Optional GFPGAN restore pass per frame** — the chained `ReActorRestoreFace`
   node (default on; `restore=false` leaves the node out of the graph,
   `faceswap_recipe`, KI-164).
4. **Base-independent — no Flux loaded** — acquiring the small `video_faceswap`
   tool (~2GB) **unloads everything else first**, so no diffusion base is resident
   (the Task-7.2 "Done when") — unless a job is still using those models: then the
   request is refused with a 503 "Busy: the Video Studio upscale is still running.
   Try again when it finishes." (KI-001); Release VRAM stops every
   running job and frees everything (it asks first while a job runs).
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
`MODEL_TABLE["video_faceswap"]` row. **No Flux base**, so the est peak is
~2GB and the margin under 16GB ≈ 14GB (`meta.vram_margin_gb`). This is the whole
point of "base-independent".

### Sandbox behaviour (`01_SANDBOX_WORKFLOW.md`)

Everything but the ReActor swap + real audio remux runs **for real** here: the
base-independent Model-Manager acquire (no Flux resident), the caps clamping,
the per-frame job/ETA pipeline, the clip player + download, the recipe validation,
the ffmpeg-absent audio-remux guard. `faceswap.py`'s mock composites a circular
crop of the source face onto a **consistent tracked region of every frame** — so
the swap holds across frames **without flicker** — optionally sharpening the swapped
region when restore is on. The sandbox animation carries no audio; the flags say so
honestly and record that the real path preserves the source track.
`scripts/demo_video_faceswap.py` runs the whole flow, proving base-independence
(a warm Flux base is freed) and restore on/off.

Real checks: DV-259…263 in `docs/DEFERRED_VERIFICATION.md` (swap quality, face
tracking, audio, no Flux base loaded, the node names), all passed on Linux on
2026-12-16: a 4 s clip of 960×544 takes 72 s.

## Task 7.3 — video upscale (per-frame Real-ESRGAN, base-independent)

```
upscale.py    FastAPI router + the pollable per-frame upscale job (base-independent acquire)
              + the engine touchpoint: real ffmpeg-extract/per-frame-ESRGAN/ffmpeg-
              reassemble vs a Pillow per-frame resize+sharpen mock
              + ffprobe/Pillow clip probing
render.py     + extract_frames() / mux_audio() -- the ffmpeg helpers this task adds,
              alongside assemble_frames_to_mp4()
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
   loads **no** Flux base; acquiring it unloads Video Studio's own warm
   siblings first — unless a job is still using them: then a 503 "Busy: … is still running. Try again when
   it finishes." (KI-001).
5. **Side-by-side before/after preview** — the job completes with **two**
   clips (`clips[0]` = the original upload, `clips[1]` = the upscaled result),
   both downloadable; the pane (`vs-upscale-panel` / `video_upscale.js`) renders
   them in two columns.

### VRAM budget

`image_upscale` ≈ **0.5GB** (Real-ESRGAN) — the **same** `MODEL_TABLE["image_upscale"]`
row Image Studio's Edit "Upscale" (Task 2.4) already registered. **No Flux
base**, so the est peak is ~0.5GB and the margin under 16GB ≈ 15.5GB
(`meta.vram_margin_gb`). Measured on the card: 1.3 GB at 2x and 4.9 GB at 4x (DV-267).

### Sandbox behaviour (`01_SANDBOX_WORKFLOW.md`)

Everything but the per-frame Real-ESRGAN pass + real ffmpeg extraction/mux runs
**for real** here: the base-independent Model-Manager acquire (no Flux
resident, shared with Image Studio's own upscale acquire), the caps clamping,
the per-frame job/ETA pipeline, the before/after clip pair + download, the
ffmpeg-absent extract/mux guards. `upscale.py`'s mock does a **real** Pillow
LANCZOS resize + UnsharpMask on every frame — not a labelled placeholder — so
the before/after preview is honest evidence: the "after" clip's decoded pixel
size is `scale`× the "before" clip's (for sources within the 960 px input cap; the
output edge is clamped to 2560 px). `scripts/demo_video_upscale.py`
runs the whole flow at 2x and 4x, proving base-independence (a warm
Flux base is freed) and the before/after pairing.

Real checks: DV-264…269 in `docs/DEFERRED_VERIFICATION.md` (quality, every frame in
its place, audio, no Flux base loaded, the model loaded once for all frames), all passed
on Linux on 2026-12-16: 1.5 s a frame at 2x and 6 s at 4x. With `face_restore` the model is loaded
again for every frame, because GFPGAN runs in between. When a cap changed the size, the
job and the page name the real size, not just "4x" (KI-194).

### Enhance option (added 2026-12-08)

The Upscale pane has an **"Enhance too"** checkbox. When ticked, every frame is
cleaned up before it is upscaled (`UpscaleRequest.enhance`, an
`EnhanceSettings`):

| Setting | Default | What it does |
|---|---|---|
| `auto_fix` | on | Exposure, white balance and contrast. **One** correction is measured over up to `VIDEO_STUDIO_ENHANCE_MEASURE_FRAMES` (12) sample frames and applied to every frame, so the brightness and colour cannot flicker. A flat or foggy frame is left mostly alone. |
| `denoise` | `light` | `off` / `light` / `strong`. OpenCV's multi-frame non-local means: each frame is cleaned using its neighbours (`VIDEO_STUDIO_ENHANCE_TEMPORAL_WINDOW` = 3, mirrored at the clip's ends), so the noise does not crawl. Clips shorter than the window fall back to per-frame denoise. |
| `sharpen` | 0.3 | Unsharp mask, 0–1. |
| `face_restore` | off | GFPGAN on every frame (Image Studio's `facerestore.json`, key `image_facerestore`, loaded beside Real-ESRGAN; still no Flux base). Can flicker on small or turning faces. |
| `face_strength` | 0.7 | GFPGAN blend strength, 0–1, used only with `face_restore` (`IMAGE_STUDIO_EDIT_FACERESTORE_DEFAULT_STRENGTH`). API only: the pane has no control for it. |

The CPU steps are Image Studio's Enhance code (`image_studio/enhance.py`:
`measure_fix`, `apply_fix`, `enhance_frames`). With every setting off the
request is treated as a plain upscale. The job meta records `enhance` (the
settings), `enhance_applied` (the steps in order, shown under the result) and
`enhance_stats` (the measured correction). Light noise reduction is left out for a
clip with hardly any noise (`VIDEO_STUDIO_ENHANCE_NOISE_MIN`, decided once for the
whole clip), and a sharp clip is sharpened less (KI-227).

In the sandbox the CPU steps run for real on the mock path; the face restore is
listed as "skipped in the sandbox preview". Tests: `tests/test_video_upscale.py`,
the section headed "The 'Enhance' option". Real-footage check: DV-283.

## Task 7.4 — Style: six looks made with image filters, and Anime

The owner's decision N (2026-12-15). For the six filter looks every frame goes through a chain of classic image
filters (`filters.py`, numpy + OpenCV), the same in mock and real mode. Nothing is
invented, no model loads, and the Model Manager is never asked, so whatever is on the
GPU stays there.

| Look | What it does |
|---|---|
| `cinematic` | Teal shadows and warm light, a filmic contrast curve, fine grain. Optional letterbox bars. |
| `watercolor` | Soft washes that darken at their edges, on a paper texture. |
| `oil_painting` | A Kuwahara filter: a broad brush, and a finer one where there is detail (faces), on canvas. |
| `comic_ink` | Ink outlines over a few flat tones. |
| `vector` | Simple shapes in a small fixed palette, skin as a lit tone and a shade; eyes, brows and lettering drawn on top. |
| `cartoon` | Bold outlines, smooth skin, colour in flat bands. |

**Strength** runs from subtle (0) to strong (1) for every look.

**No shimmer.** The palette is chosen once, from sample frames across the clip; the paper,
canvas and grain are the same picture on every frame; and where the footage barely changes
the result is averaged over time. A cut resets the averaging. The textures stay fixed to
the screen, so they do not follow a moving camera.

### Anime: redrawn by AI

A filter can't change shapes, so it can't make anime. `redraw.py` does it with Image
Studio's FLUX base (`image_control`, about 14 GB) in three steps:

1. **Keyframes.** Each scene's first and last frame and one every 10 frames. A cut (a jump
   in the colour histogram) starts a new scene.
2. **FLUX redraws them** (`workflows/flux_keyframe.json`), held to the frames' outlines by the
   Union ControlNet. Four frames share one 2x2 picture, so they come out as the same person in
   the same room; later pictures of a scene keep two finished tiles. The local vision model
   (Qwen2.5-VL) first describes each scene, skin colour included, for the prompt. Each keyframe
   then gets the colours of its frame back, and no drawn line may be stronger than the detail
   the frame has there, so a bare wall stays bare (`keep_colours`, KI-173, KI-177).
3. **Optical flow carries the look** to the frames between: both neighbouring keyframes are
   warped onto the frame, checked forward and backward, lined up with each other and blended by
   distance in time. No model runs here.

It is a GPU job, so it needs `comfy` and `vlm` real (or both mock), leases its models through
the Model Manager, and falls back to the smaller FLUX file when memory runs out. The page labels
it "Redrawn by AI: faces and details may change". **Strength** sets how much FLUX redraws. The
keyframes are drawn 640 px long, so a bigger clip comes back softer than it was. A clip that
would need more than 20 pictures (one that flashes all the time) is refused with that reason.

Measured on machine 3: a 2 s clip takes 4 to 6 minutes and a 5.5 s one about 8.5 (640×368 and 540×960), with the card at 12.7–12.9 GB in most runs, 15.4 GB at most, and up to 18.8 GB of RAM.

What to expect: it reads as anime on people seen from the waist up; a close-up face comes out as
a soft illustration. Small things change: the hairline drifts over a few seconds, lettering turns
into squiggles, a shirt can gain a collar, a beard changes shape, and the mouth only roughly
follows the speech.

Claymation and 3D animation were tried the same way and dropped (`OWNER_DECISIONS.md` N).

### Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| `GET`  | `/api/video_studio/style/presets` | the looks, the caps and the page's copy |
| `GET`  | `/api/video_studio/style/caps` | alias of `/style/presets` |
| `POST` | `/api/video_studio/style` | `{clip, preset, strength, letterbox}` → a pollable job |
| `GET`  | `/api/video_studio/job/{id}` | poll the named bars, the ETA and the clip |
| `GET`  | `/api/video_studio/result/{id}/{name}` | download the clip |

### Limits and time

A clip keeps its size, frame rate and audio, up to 6 s, 180 frames and 1280 px
(`VIDEO_STUDIO_STYLE_MAX_*`, the face swap's caps). The filter looks, measured on machine 3: a 2 s 640×368
clip takes 2–8 s (flat vector about 14 s); 6 s at 1280×720 takes 20 s (cinematic) to 2 min or
a little more (oil painting, flat vector), with up to 4.4 GB of RAM. Without ffmpeg the result is an animated WebP with
no sound, and the job says so.

Tests: `tests/test_style_filters.py` (the filter looks), `tests/test_video_redraw.py` (Anime),
`tests/test_video_style.py` (the job and the page). Demo: `scripts/demo_video_style.py --clip CLIP`.
Real checks: DV-304 (filters) and DV-305 (Anime).
