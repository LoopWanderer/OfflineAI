# Video Studio workflow recipes

Two recipes live here: the video face swap and Style's Anime keyframes. Upscale reuses Image
Studio's `upscale.json`, and Style's filter looks have no recipe. The Wan2.2 recipes
(`wan_t2v`, `wan_i2v`, `wan_v2v`) were removed with Wan on 2026-12-15.

Every recipe's `filename_prefix` starts `offline_ai_`, so the app can delete its own
outputs from ComfyUI after each run (KI-003).

---

# Video Studio — face swap recipe (Task 7.2)

`reactor_video_faceswap.json` is the **per-frame ReActor** video face-swap recipe
(`01_PROJECT_DESIGN.md` §6.2/§6.3 "video face swap (ReActor)"). A source face + a
short target clip → the face swapped onto the subject on **every frame**, with the
**original audio preserved**. It is driven by `backend/products/video_studio/
faceswap.py` and is **base-independent**: its only model files are the InSwapper ONNX + GFPGAN (the Phase-2 ReActor stack),
so **no Flux base loads**.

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

# Video Studio — Style's Anime keyframes (`flux_keyframe.json`)

Image Studio's `style_cn.json` (FLUX.1-dev Q5_K_S + ControlNet Union Pro 2.0, HED soft edges,
img2img) with three nodes more, so part of the picture can be kept. `redraw.py` submits it once
per 2x2 picture of four keyframes.

| Node (title) | Role |
|--------------|------|
| `Source Frames` | the four frames from the clip; the ControlNet's outlines come from here |
| `Start Picture` | where the redraw starts: the same four frames, or finished tiles where one is kept |
| `Redraw Mask` → `Keep Finished Tiles` | white = redraw, black = keep |
| `Positive Prompt` | the look's prompt and the vision model's description of the scene |
| `Sampler` | fixed seed, 12 steps; the strength slider sets `denoise` |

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
no Flux base, and unloads Video Studio's own warm siblings first, exactly like the face-swap tool above.

**Phase-8 reconciliation** (`docs/DEFERRED_VERIFICATION.md`, `DV-264…`): the
per-frame submission cadence (whether a real ComfyUI build keeps
`UpscaleModelLoader` warm across sequential submissions of the same model file,
or whether an explicit batch-loader node is worth adding), the exact ffmpeg
scale-filter interaction with odd source dimensions, and real audio-mux timing
are the items most likely to need real-build tweaks.
