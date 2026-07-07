# rPPG — heart rate from a short face clip

Estimate a heart rate from a 20–30s face clip (wellness/novelty, **NOT
medical**). Built in Task 4.2 (`dev_phases/PHASE_4_IMAGE3D_RPPG.md`); design
spec `01_PROJECT_DESIGN.md §4.2`.

## Pipeline

```
clip (webcam-recorded via getUserMedia/MediaRecorder, or a file upload)
  -> roi.py       decode frames (opencv) + trace the forehead/cheek ROI
                  mean-RGB signal + per-frame motion/lighting/coverage metrics
  -> estimate.py  POS (Wang et al. 2017, faithful rPPG-Toolbox port) + detrend
                  + bandpass -> BPM + spectral SNR, GATED by signal-quality
                  checks -> a matplotlib waveform PNG
  -> service.py   POST /api/image_studio/rppg/estimate -> a shared image job
```

## Files

- **`roi.py`** — `FaceROIExtractor` ABC + `MockFaceROI` (geometric box,
  sandbox default) / `RealFaceROI` (MediaPipe FaceMesh, Phase 8). The **only**
  mocked touchpoint. Registers a Model-Manager loader/unloader pair (`rppg`,
  **0GB — CPU only**).
- **`estimate.py`** — the POS algorithm, detrend/bandpass (scipy with numpy
  fallbacks), BPM + SNR, the signal-quality gate (returns an honest
  "unreliable — retry with steady lighting and stillness" result instead of a
  bogus number), and the matplotlib waveform PNG. Pure signal processing —
  runs **for real** in the sandbox.
- **`service.py`** — the HTTP router; decode/persist the clip, lazy-load the
  extractor (0GB), run the estimate on a background job, carry the BPM +
  waveform + the two mandatory notices on the job.

## Notes

- **Zero VRAM.** rPPG is CPU-only; acquiring `rppg` never moves the meter.
- **Sandbox tier** (`dev_phases/01_SANDBOX_WORKFLOW.md`): everything runs in
  mock mode — only MediaPipe landmark precision + real webcam capture in a
  browser are deferred (`docs/DEFERRED_VERIFICATION.md`, DV-171+).
- **Config:** all thresholds/notices live in `backend/config.py` §15h
  (`RPPG_*`, env-overridable).
- **Demo:** `python scripts/demo_rppg.py`. **Tests:** `tests/test_rppg.py`.
