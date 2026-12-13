# Video Studio — Wan2.2 TI2V-5B workflow recipes (Task 7.1)

Three API-format ComfyUI workflow JSONs drive the Video Studio generation core.
They are **blind-authored** from the ComfyUI-GGUF / native-Wan / VideoHelperSuite
node documentation (`dev_phases/01_SANDBOX_WORKFLOW.md` §5) and reconciled on the
real ComfyUI build in Phase 8 (`docs/DEFERRED_VERIFICATION.md`, DV-251…). In the
sandbox the mock ComfyUI driver **validates** them (parse, injection targets
resolve, every model file is in the offline-bundle manifest) so the plumbing is
proven without a GPU.

| Recipe | Mode | Input | Latent source |
|--------|------|-------|---------------|
| `wan_t2v.json` | Text → Video | prompt only | `EmptyHunyuanLatentVideo` |
| `wan_i2v.json` | Image → Video | image + prompt | `Wan22ImageToVideoLatent` (start_image) |
| `wan_v2v.json` | Video → Video | short clip + prompt | `VAEEncode` of the input frames (bounded denoise) |

## Why these nodes (the 16GB offload strategy)

Wan2.2 TI2V-5B Q8 is ~13GB on its own — the whole point of Video Studio running
**exclusively** (the Model Manager unloads everything else first). The recipes
keep only the diffusion transformer in VRAM; the encoder and VAE are offloaded /
tiny, exactly the trick the Flux recipes use for T5:

- **`UnetLoaderGGUF` — `wan2.2-ti2v-5b-Q8_0.gguf`** (ComfyUI-GGUF). The Q8 GGUF
  diffusion transformer, the only large thing resident in VRAM. Q8 is the
  sustained-quality quant that still fits the 16GB budget; a lighter quant is the
  Phase-8 OOM fallback if the measured peak is tight.
- **`CLIPLoaderGGUF` — `umt5-xxl-encoder-Q8_0.gguf`, `type: "wan"`** (ComfyUI-GGUF).
  Wan's umt5-xxl text encoder as a **GGUF**, which the GGUF loader keeps in
  **system RAM** (the "T5 always offloaded to system RAM" pattern from
  `01_PROJECT_DESIGN.md` §4.3). It is encoded once per prompt, off the VRAM
  budget. On real hardware a `CLIPLoaderGGUFMultiGPU` device override is the
  explicit-offload variant if needed (Phase-8 tuning) — the driver already knows
  those loader classes.
- **`VAELoader` — `wan2.2_vae.safetensors`**. The Wan video VAE (high temporal +
  spatial compression), small in VRAM; it decodes the latent frame stack to
  pixels at the end.
- **`KSampler`** — `uni_pc` / `simple`, cfg 5.0, 30 steps (Wan2.2 TI2V-5B norms).
  `denoise = 1.0` for T2V/I2V (a fresh clip); **bounded `denoise`** for V2V
  (default 0.5, clamped to 0.2–0.7) so the input clip's motion + composition
  survive the restyle.
- **`Wan22ImageToVideoLatent`** (native) — I2V for TI2V-5B: encodes the resized
  `start_image` with the Wan 2.2 VAE into the first frame of the video latent (48
  channels, 16× spatial) and masks it from the noise; the sampler takes the text
  encoders' positive/negative directly. Not Wan 2.1's `WanImageToVideo`: the 5B
  model has no input for its image conditioning and its latent is sized for an
  8× VAE, so the clip ignored the image (KI-126; the staging `sweep.json` the same).
- **`EmptyHunyuanLatentVideo`** — T2V: the empty video latent (width, height,
  length, batch) ComfyUI uses for both Hunyuan and Wan text-to-video. **Phase-8
  reconciliation:** if the installed build names Wan's empty-video-latent node
  differently, only this node id + `recipes.t2v_params`' `title:Empty Wan Latent
  Video` selector change.
- **`VHS_LoadVideo` + `VAEEncode`** (VideoHelperSuite) — V2V: load the input clip
  as a frame batch, resize, and VAE-encode to the latent the sampler denoises.
  **Phase-8 reconciliation:** the exact V2V latent-encode node for Wan's temporal
  VAE + the input-clip upload path are the two items most likely to need real-build
  tweaks.
- **`VHS_VideoCombine`** (VideoHelperSuite) — muxes the decoded frames into an
  **mp4** (`video/h264-mp4`) at the source fps. If a build instead emits frames,
  `render.assemble_frames_to_mp4()` muxes them with ffmpeg (the task's "assemble
  frames via ffmpeg if the workflow emits frames").

## Shared node titles (why the recipes are importable)

All three recipes name their nodes with the **same `_meta.title`s** so a caller
injects by a stable `title:` selector (never a brittle node id):

```
Positive Prompt · Negative Prompt · Resize Input · Sampler · Video Combine
Source Image (i2v) · Wan Image To Video (i2v)
Empty Wan Latent Video (t2v)
Load Input Video (v2v) · Encode Input Frames (v2v)
```

`wan_i2v.json` is the **canonical Wan image-to-video** recipe. The Phase-3 staging
sweep (`image_studio/virtual_staging/multiview.py`) is Wan image-to-video too, but it
runs its own recipe, `image_studio/virtual_staging/workflows/sweep.json`
(`config.IMAGE_STUDIO_SWEEP_WORKFLOW`). It could import this one via
`backend.products.video_studio.recipes` (`WAN_I2V_WORKFLOW` + `i2v_params`), which
shares the titles above, but doesn't today.

Since the user-facing Generate mode and the Storyforge clip button were removed
(2026-12-08), only `wan_v2v.json` has a caller (Style). `wan_i2v.json` and
`wan_t2v.json` are kept so the recipe set stays complete.

## Injection points (via `recipes.py`)

`recipes.{t2v,i2v,v2v}_params(...)` build the `params` dict `comfy_driver.run_
workflow` accepts, addressing:

- `title:Positive Prompt` / `title:Negative Prompt` → `text`
- `title:Resize Input` → `width`, `height`; `title:Wan Image To Video` /
  `title:Empty Wan Latent Video` → `width`, `height`, `length`
- `title:Sampler` → `seed`, `steps`, `cfg`, `sampler_name`, `scheduler`, `denoise`
- `title:Video Combine` → `frame_rate`
- i2v uploads the still into `title:Source Image` via `run_workflow(input_images=…)`
- v2v uploads the clip into `title:Load Input Video`'s `video` widget and sets its
  `force_rate` / `frame_load_cap` (the clip's fps and frame cap)
- every recipe's `filename_prefix` starts `offline_ai_` (`offline_ai_video_*`), so
  the app can delete its own outputs from ComfyUI after each run (KI-003)

`length` is the Wan latent frame count — snapped to `4n+1` by
`config.video_studio_frame_count()` (Wan's temporal-VAE requirement); width/height
are snapped to multiples of 16 and clamped to the ≤720p cap.

---

# Video Studio — face swap recipe (Task 7.2)

`reactor_video_faceswap.json` is the **per-frame ReActor** video face-swap recipe
(`01_PROJECT_DESIGN.md` §6.2/§6.3 "video face swap (ReActor)"). A source face + a
short target clip → the face swapped onto the subject on **every frame**, with the
**original audio preserved**. It is driven by `backend/products/video_studio/
faceswap.py`, not `recipes.py`, and — unlike the Wan recipes — is **base-independent**:
its only model files are the InSwapper ONNX + GFPGAN (the Phase-2 ReActor stack),
so **no Wan or Flux base loads**.

| Node (title) | class_type | Role |
|--------------|-----------|------|
| `Source Face` | `LoadImage` | the face to swap FROM (uploaded via `run_workflow(input_images=…)`) |
| `Load Target Video` | `VHS_LoadVideo` | the short target clip → an IMAGE **frame batch** + the source **audio** (output index 2); `frame_load_cap` caps the length, `custom_width/height` downscale to the resolution cap |
| `Face Swap` | `ReActorFaceSwap` | swaps the source face onto the **whole frame batch** — InSwapper ONNX + InsightFace (retinaface) re-detect the face on every frame, so the swap **tracks** the subject |
| `Restore Face (GFPGAN)` | `ReActorRestoreFace` | the OPTIONAL per-frame GFPGAN restore pass (`GFPGANv1.4.pth`); `visibility=0.0` nulls it when restore is off |
| `Video Combine` | `VHS_VideoCombine` | muxes the swapped frames back into an **mp4** at the source fps **with the `Load Target Video` audio input wired in** — that is what preserves the original audio track |

## Face tracking, temporal consistency, audio

- **Face tracking** is InsightFace's per-frame detection: ReActor runs the swap on
  each frame independently, re-locating the face, so it follows the subject across
  the clip. No separate tracker node is needed.
- **No flicker** comes from a fixed swap identity (one source embedding) applied
  uniformly frame-to-frame; the recipe adds no per-frame randomness. Real temporal
  smoothness is a Phase-8 quality check (`DV-259`).
- **Audio** rides through `VHS_LoadVideo` output 2 → `VHS_VideoCombine`'s `audio`
  input. If a build's `VHS_VideoCombine` emits frames instead of an mp4,
  `render.assemble_frames_to_mp4()` reassembles them and `faceswap.mux_audio()`
  remuxes the original audio with ffmpeg.

## Injection points (via `faceswap.py`)

- `title:Load Target Video` → `video` (uploaded name), `frame_load_cap`,
  `custom_width`, `custom_height`, `force_rate`, `select_every_nth`
- `title:Face Swap` → `enabled`, `swap_model`, `facedetection`
- `title:Restore Face (GFPGAN)` → `visibility`, `model`, `codeformer_weight`,
  `facedetection`
- `title:Video Combine` → `frame_rate`
- the source face uploads into `title:Source Face` via `run_workflow(input_images=…)`

**Phase-8 reconciliation** (`docs/DEFERRED_VERIFICATION.md`, `DV-259…DV-263`): the
exact ReActor/VHS class + widget names, batched per-frame swap behaviour, the
`VHS_LoadVideo` audio output index, and the audio-preserving mux are the items most
likely to need real-build tweaks. Blind-authored here from the ComfyUI-ReActor +
VideoHelperSuite docs; validated (parse + injection + manifest) by the mock driver.

---

# Video Studio — upscale (Task 7.3): Task 2.4's recipe, reused verbatim

Unlike the recipes above, per-frame upscale has **no workflow file of its own**
here. `01_PROJECT_DESIGN.md` §6.3 ("Real-ESRGAN per-frame upscale") is served by
`backend/products/video_studio/upscale.py`, which points `UPSCALE_WORKFLOW`
straight at `backend/products/image_studio/workflows/upscale.json` — Task 2.4's
`LoadImage` → `UpscaleModelLoader` → `ImageUpscaleWithModel` → `ImageScale` →
`SaveImage` graph — and submits it **once per extracted frame** (see that
workflow dir's README for the node-by-node breakdown). This is the literal
"reuse the Phase-2 integration" the task asks for, not a re-authored copy.

The pipeline around that per-frame call is ffmpeg, not ComfyUI:

1. `render.extract_frames()` pulls every frame of the input clip to disk with
   ffmpeg (downscaled on extraction if the source exceeds
   `VIDEO_STUDIO_UPSCALE_MAX_EDGE` — cheaper to run through Real-ESRGAN
   afterward), capped at `VIDEO_STUDIO_UPSCALE_MAX_FRAMES`.
2. Each frame runs through the shared `upscale.json` recipe via
   `comfy_driver.run_workflow`, injecting `title:Load Upscaler` (the 2x/4x
   model file) and `title:Resize To Target` (the final per-frame size), in
   `VIDEO_STUDIO_UPSCALE_BATCH_SIZE`-frame chunks for progress/idle-touch
   cadence.
3. `render.assemble_frames_to_mp4()` muxes the upscaled frames into an mp4 at
   the source fps.
4. `render.mux_audio()` remuxes the ORIGINAL audio track back in if the source
   clip had one.

**Base-independent**: `image_upscale` is the SAME MODEL_TABLE row Image Studio's
Edit "Upscale" endpoint already registered — acquiring it for Video Studio loads
NEITHER the Wan base NOR any Flux base, and unloads Video Studio's own warm
siblings (incl. any exclusive Wan) first, exactly like the face-swap tool above.

**Phase-8 reconciliation** (`docs/DEFERRED_VERIFICATION.md`, `DV-264…`): the
per-frame submission cadence (whether a real ComfyUI build keeps
`UpscaleModelLoader` warm across sequential submissions of the same model file,
or whether an explicit batch-loader node is worth adding), the exact ffmpeg
scale-filter interaction with odd source dimensions, and real audio-mux timing
are the items most likely to need real-build tweaks.
