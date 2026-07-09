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
| `wan_i2v.json` | Image → Video | image + prompt | `WanImageToVideo` (start_image) |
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
- **`WanImageToVideo`** (native) — I2V: takes the resized `start_image` +
  positive/negative + VAE and produces the conditioned video latent (its three
  outputs feed the sampler's model/positive/negative/latent).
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
sweep (`image_studio/virtual_staging/multiview.py`) and the Phase-6 Storyforge
clip button (`atelier/storyforge_studio/video.py`) are both Wan image-to-video and
can import it via `backend.products.video_studio.recipes` (`WAN_I2V_WORKFLOW` +
`i2v_params`) instead of carrying their own copy — they share the titles above.
(Those modules keep their own thin wrappers today; the recipe + its injection
points now have a single home here.)

## Injection points (via `recipes.py`)

`recipes.{t2v,i2v,v2v}_params(...)` build the `params` dict `comfy_driver.run_
workflow` accepts, addressing:

- `title:Positive Prompt` / `title:Negative Prompt` → `text`
- `title:Resize Input` / `title:Wan Image To Video` / `title:Empty Wan Latent
  Video` → `width`, `height`, `length`
- `title:Sampler` → `seed`, `steps`, `cfg`, `sampler_name`, `scheduler`, `denoise`
- `title:Video Combine` → `frame_rate`
- i2v uploads the still into `title:Source Image` via `run_workflow(input_images=…)`
- v2v uploads the clip into `title:Load Input Video`'s `video` widget

`length` is the Wan latent frame count — snapped to `4n+1` by
`config.video_studio_frame_count()` (Wan's temporal-VAE requirement); width/height
are snapped to multiples of 16 and clamped to the ≤720p cap.
