"""Video Studio -- short text/image/video-to-video on Wan2.2 TI2V-5B (Phase 7).

Task 7.1 builds the generation core (T2V / I2V / V2V) here:

  service.py   the FastAPI router + the pollable render job (exclusive Wan)
  jobs.py      the VideoJob (step progress + ETA), shared by every Video Studio job
  render.py    the engine touchpoint: real Wan recipe vs Pillow mock clip
  recipes.py   the three workflow recipes, importable by the staging sweep +
               the Storyforge clip button (the canonical Wan image-to-video)
  workflows/   wan_{t2v,i2v,v2v}.json (+ README documenting the node choices)

Task 7.2 adds video face swap (base-independent -- no Wan/Flux base loaded):

  faceswap.py  per-frame ReActor swap over a short clip with face tracking, an
               optional GFPGAN restore pass, and the original audio preserved;
               a pollable job with PER-FRAME progress (reuses jobs.VideoJob)
  workflows/   reactor_video_faceswap.json (VHS_LoadVideo -> batched
               ReActorFaceSwap -> optional ReActorRestoreFace -> VHS_VideoCombine)

See `01_PROJECT_DESIGN.md` §6 and `dev_phases/PHASE_7_VIDEO_STUDIO.md`.
"""
