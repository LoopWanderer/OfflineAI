"""Video Studio -- short text/image/video-to-video on Wan2.2 TI2V-5B (Phase 7).

Task 7.1 builds the generation core (T2V / I2V / V2V) here:

  service.py   the FastAPI router + the pollable render job (exclusive Wan)
  jobs.py      the VideoJob (step progress + ETA)
  render.py    the engine touchpoint: real Wan recipe vs Pillow mock clip
  recipes.py   the three workflow recipes, importable by the staging sweep +
               the Storyforge clip button (the canonical Wan image-to-video)
  workflows/   wan_{t2v,i2v,v2v}.json (+ README documenting the node choices)

See `01_PROJECT_DESIGN.md` §6 and `dev_phases/PHASE_7_VIDEO_STUDIO.md`.
"""
