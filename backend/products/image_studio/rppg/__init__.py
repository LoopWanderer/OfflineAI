"""rppg -- heart-rate estimation from a short face clip (Task 4.2).

`01_PROJECT_DESIGN.md` §4.2 "rPPG (rPPG-Toolbox, POS) -- estimate heart rate from
a short face clip; wellness/novelty, not medical". Two modules:

  * `roi.py`      -- decode the clip + trace the forehead/cheek ROI per frame
                     (MediaPipe FaceMesh in real mode; a geometric box in mock),
                     producing an RGB signal + motion/lighting quality metrics.
  * `estimate.py` -- the POS algorithm (faithful vendored rPPG-Toolbox), CPU-only,
                     producing BPM + the filtered pulse waveform, GATED by
                     signal-quality checks so a bad clip yields an honest
                     "unreliable" result instead of a bogus number, plus a
                     matplotlib waveform PNG.

`service.py` is the thin HTTP layer, mounted under /api/image_studio/rppg/*.
Everything here is CPU-only -- zero VRAM.
"""
