"""Video Studio -- face swap, upscale (with enhancement), and style on short clips (Phase 7).

  faceswap.py  per-frame ReActor swap over a short clip, an optional GFPGAN
               restore pass, the original audio kept (Task 7.2)
  upscale.py   per-frame Real-ESRGAN upscale, an optional enhance pass (Task 7.3)
  service.py   Style: six looks made with image filters, on the CPU (no model)
  filters.py   the looks themselves
  jobs.py      the VideoJob (named passes, progress, ETA) every mode uses
  render.py    frames <-> clips with ffmpeg, for face swap and upscale
  workflows/   the ComfyUI recipes of face swap and upscale

Neither face swap nor upscale loads a diffusion base. Style ran on Wan2.2 until
2026-12-15, when the owner chose filters instead (OWNER_DECISIONS.md, item N).

See `01_PROJECT_DESIGN.md` §6 and `dev_phases/PHASE_7_VIDEO_STUDIO.md`.
"""
