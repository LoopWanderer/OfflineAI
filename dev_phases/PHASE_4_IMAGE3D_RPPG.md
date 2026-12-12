# Phase 4 — Image Studio → Image-to-3D + rPPG modes

> **Scope note (2026-12-12):** both modes were removed after they were built (owner decisions): the rPPG heart-rate mode (Task 4.2) on 2026-12-08, and Image-to-3D (Task 4.1) on 2026-12-12 with its `image_3d/` module, the TripoSR downloads, the three.js turntable viewer and its two addons (the look-around tour keeps `three.min.js`). Phase 4 has no features left: `scripts/verify_phase4.py` and its test are gone, and `docs/VERIFY_PHASE4.md` is a short retired note. The tasks below are kept as the record of what was built.

> Two small additions to Image Studio: single-image → 3D mesh + turntable (TripoSR), and heart-rate estimation from a short face clip (rPPG-Toolbox POS on CPU + MediaPipe ROI) — framed strictly as wellness/novelty, not medical.
>
> Reference: `01_PROJECT_DESIGN.md` §4.2 (Image-to-3D, rPPG) and §4.5; `02_DEVELOPMENT_PLAN.md` "Phase 4" + risk rows (TRELLIS cut → TripoSR; rPPG sensitivity/bias → say so in UI).

> **⚠️ Claude Code on web / sandbox development.** Phases 0–7 are built entirely in Claude Code on web — **no GPU, no model weights, no runnable engines** until the end of the project. Apply `01_SANDBOX_WORKFLOW.md` to every task below: paste its Prompt Addendum with each prompt, build against the mock engine layer, satisfy the sandbox-tier "Done when" items, and move every GPU/model-dependent check into `docs/DEFERRED_VERIFICATION.md`. Where a prompt says "run on the GPU machine and paste the output," read it as: *write the script now, defer the run to Phase 8 (hardware bring-up).* The per-phase offline-verification task still writes its script/checklist — execution happens in Phase 8.

**Objective:** both modes live in the Image Studio mode switcher and work offline. This is a light phase — a good breather after Phase 3.

**Prerequisites:** Phase 2 (Image Studio shell + Model Manager patterns). Downloads: `stabilityai/TripoSR` (~6GB), rPPG-Toolbox, MediaPipe.

**VRAM budget:** ~0–6GB (TripoSR ~6GB; rPPG is CPU).

---

## Task 4.1 — Image-to-3D (TripoSR)
> **Removed 2026-12-12 (owner decision):** the Image-to-3D mode, its `image_3d/` module, the TripoSR downloads and the turntable viewer. The task below is kept as history.

**What:** `image_3d/triposr.py` — single object photo → mesh (glb/obj download) + a rendered turntable preview; in-process load/unload via the Model Manager; single-object limitation stated in the UI.
**Files:** `backend/products/image_studio/image_3d/triposr.py`, mode pane.
**Model · Effort:** Claude Opus 4.8 · `high`
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §4.2 "Image-to-3D (TripoSR) — single image → mesh + turntable (single objects)" and the risk row "TRELLIS needs ≥24GB — cut. Use TripoSR". Implement `backend/products/image_studio/image_3d/triposr.py`: (1) load TripoSR as an in-process model registered with the Model Manager (service policy; ~6GB — nothing else may be resident); (2) pipeline: uploaded photo → background removal (reuse BiRefNet from Phase 2) → TripoSR reconstruction → export mesh as `.glb` (and `.obj` alternative); (3) render a turntable preview — either a short mp4/webm orbit render (offline renderer, e.g. pyrender headless) or an interactive three.js viewer using a LOCALLY BUNDLED three.js file (no CDN — this must work offline); pick whichever is more robust on Windows and justify the choice; (4) the mode pane: upload, generate, turntable preview, mesh download, and a visible note: "Works best on single objects photographed head-on — full scenes are out of scope." Async job with progress. Manual test with 3 object photos.
**Done when:** an object photo yields a downloadable mesh and a viewable turntable offline; VRAM ~6GB during, baseline after; the single-object note is visible.

## Task 4.2 — rPPG heart-rate mode
> **Removed 2026-12-08 (owner decision):** the rPPG mode, its `rppg/` module and its downloads. The task below is kept as history.

**What:** `rppg/` — record or upload a short face clip → MediaPipe face ROI → POS algorithm (rPPG-Toolbox, CPU) → estimated BPM + pulse waveform plot, with the "wellness/novelty, not medical" framing and the lighting/motion/skin-tone caveats in the UI.
**Files:** `backend/products/image_studio/rppg/{roi.py, estimate.py}`, mode pane.
**Model · Effort:** Claude Opus 4.8 · `high`
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §4.2 "rPPG" and the risk row "rPPG accuracy — light/motion-sensitive; not medical; wellness/novelty only; say so". Implement the rPPG mode: (1) `roi.py` — MediaPipe face detection/landmarks selecting the forehead/cheek ROI per frame from a 20–30s clip (webcam capture in the browser via getUserMedia recorded client-side and uploaded, plus a plain file-upload path); (2) `estimate.py` — the POS method (rPPG-Toolbox implementation or a faithful vendored version) on the ROI signal, CPU-only, producing BPM plus the filtered pulse waveform; include basic signal-quality checks (motion/lighting) that yield an "unreliable — retry with steady lighting and stillness" result instead of a bogus number; (3) the pane: capture/upload, progress, BPM display + waveform plot (render server-side with matplotlib to PNG — keep the frontend dependency-free), and the mandatory notices: "Wellness/novelty feature — NOT a medical device" and the sensitivity note (lighting, motion, and known accuracy variation across skin tones). No GPU load — verify the VRAM meter stays flat. Manual test with one good clip and one deliberately bad (moving) clip.
**Done when:** a steady clip yields a plausible BPM + waveform; the bad clip triggers the unreliable-result path; both notices visible; zero VRAM use.

## Task 4.3 — Phase 4 offline verification
> **Retired 2026-12-12:** with both modes removed, `scripts/verify_phase4.py` and `tests/test_verify_phase4.py` were deleted. The task below is kept as history.

**What:** short phase-closing checklist.
**Model · Effort:** Claude Sonnet 5 · `low`
**Prompt:**
> Per `02_DEVELOPMENT_PLAN.md` "Phase 4 → Offline verify", write `docs/VERIFY_PHASE4.md` (+ extend `scripts/verify_phase4.py`): network disconnected — Image-to-3D produces mesh + turntable; rPPG produces BPM on the good clip and the unreliable path on the bad clip; disclaimers present; TripoSR unloads on exit; Release VRAM → baseline; three.js (if used) loads from the local bundle with zero network requests.
**Done when:** all green offline.

---

## Phase exit criteria
- Tasks 4.1–4.3 done; verification green; tagged `phase-4-complete`.
