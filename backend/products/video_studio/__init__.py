"""Video Studio -- face swap, upscale (with enhancement), and style on short clips (Phase 7).

Task 7.1 built the Wan2.2 TI2V-5B render core. Its user-facing Generate mode
(T2V / I2V / V2V) was removed on 2026-12-08 (owner decision); the render core
stays because Style (below) runs on it:

  service.py   the FastAPI router + the pollable render job (exclusive Wan)
  jobs.py      the VideoJob (step progress + ETA), shared by every Video Studio job
  render.py    the engine touchpoint: real Wan recipe vs Pillow mock clip
  recipes.py   the workflow recipes, importable by the staging sweep (the
               canonical Wan image-to-video)
  workflows/   wan_{t2v,i2v,v2v}.json (+ README documenting the node choices)

Task 7.2 adds video face swap (base-independent -- no Wan/Flux base loaded):

  faceswap.py  per-frame ReActor swap over a short clip with face tracking, an
               optional GFPGAN restore pass, and the original audio preserved;
               a pollable job with PER-FRAME progress (reuses jobs.VideoJob)
  workflows/   reactor_video_faceswap.json (VHS_LoadVideo -> batched
               ReActorFaceSwap -> optional ReActorRestoreFace -> VHS_VideoCombine)

See `01_PROJECT_DESIGN.md` §6 and `dev_phases/PHASE_7_VIDEO_STUDIO.md`.
"""
