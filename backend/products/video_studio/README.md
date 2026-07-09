# Video Studio (Phase 7)

Short text-, image-, and video-to-video on **Wan2.2 TI2V-5B GGUF Q8** through the
shared Phase-2 ComfyUI driver — the heaviest, most VRAM-constrained product, so it
runs **alone** on the 16GB card. Face Swap / Upscale / Style land in Tasks 7.2–7.4.

Reference: `01_PROJECT_DESIGN.md` §6, `dev_phases/PHASE_7_VIDEO_STUDIO.md`.

## Task 7.1 — generation (T2V / I2V / V2V)

```
service.py    FastAPI router + the pollable render job (exclusive Wan acquire)
jobs.py       VideoJob — step progress + a self-correcting ETA
render.py     the engine touchpoint: real Wan recipe vs a Pillow mock clip
recipes.py    the three recipes + param builders, importable by the sweep/Storyforge
workflows/    wan_{t2v,i2v,v2v}.json (+ README: node choices + 16GB offload)
```

### Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| `GET`  | `/api/video_studio/caps` | hard caps + the honest expectation copy + capability |
| `GET`  | `/api/video_studio/capability` | is generation offered? (button gate) |
| `POST` | `/api/video_studio/generate` | prompt / image / clip → a pollable job |
| `GET`  | `/api/video_studio/job/{id}` | poll step progress + ETA + the clip |
| `GET`  | `/api/video_studio/result/{id}/{name}` | download the clip (mp4 / animated webp) |

### The four things Task 7.1 asks for

1. **Three GGUF-Q8 recipes** — `workflows/wan_{t2v,i2v,v2v}.json`, driven via
   `recipes.py`. `wan_i2v` is the canonical Wan image-to-video, importable by the
   Phase-3 staging sweep + the Storyforge clip button. Node choices + the encoder/
   VAE offload strategy: `workflows/README.md`.
2. **Hard caps from config** — max duration (~5s), max long edge (≤720p), fps (24),
   clamped on **every** request (`config.video_studio_*` helpers); the UI shows the
   caps + the line *"Short, lower-resolution clips — a render takes several minutes
   on this hardware."*
3. **A long pollable job with step progress + ETA** — `jobs.VideoJob` run in a
   worker thread; Wan registers with the Model Manager as **EXCLUSIVE**: acquiring
   it unloads **everything else first** and blocks any other product from loading
   while it is resident (`acquire(..., exclusive=True)`).
4. **A result player + mp4 download** — the clip is embedded as a data-URL for the
   inline `<video>`/`<img>` player and written to the session temp dir for the
   guarded download route.

### VRAM budget

Wan2.2 TI2V-5B Q8 ≈ **13GB** (the `MODEL_TABLE["video"]` row) — the est peak the
meter + job meta report. The umt5-xxl encoder is a GGUF kept in **system RAM** and
the Wan VAE is small, so only the diffusion transformer sits in VRAM. Margin under
16GB ≈ **3GB** (recorded per job in `meta.vram_margin_gb`). Phase 8 reconciles the
measured peak by editing that one row; the real numbers are DV-251…258.

### Sandbox behaviour (`01_SANDBOX_WORKFLOW.md`)

Everything but the Wan render runs **for real** here: the Model Manager +
exclusivity, the caps clamping, the job/ETA pipeline, the clip player + download,
the recipe validation. `render.py`'s mock produces a genuinely-viewable clip with
pure Pillow (i2v = Ken-Burns of the actual image; t2v = a moving prompt-derived
card; v2v = the uploaded clip's own frames restyled, motion preserved) so the whole
flow is demonstrable without a GPU. `scripts/demo_video_studio.py` renders one clip
per sub-mode at the capped settings with peak-VRAM logging.

Deferred to Phase 8 (real GPU / Wan weights): DV-251…258 in
`docs/DEFERRED_VERIFICATION.md` — real T2V/I2V/V2V clip quality, peak-VRAM ≤16GB
per mode with the margin recorded, exclusivity verified in real logs, the
blind-authored Wan node names, and the ffmpeg frame→mp4 assembly.
