# Dance Coach

The objective-mirror feedback loop: **pick/record a reference → record an attempt
→ MediaPipe pose → DTW comparison → match score + per-limb feedback + skeleton
overlay.** Plus VLM text instruction and ACE-Step practice music.

- **Design spec:** `01_PROJECT_DESIGN.md §7.2` item 3
- **Built in:** `dev_phases/PHASE_6_ATELIER.md` Task 6.6
- **Honest framing** (the risk row "Dance/acting expert critique — not achievable;
  objective mirror + score only; say so"): *"An objective practice mirror — it
  measures match to the reference, it does not judge artistry."* (`config.DANCE_HONEST_NOTE`)

## Modules

| File | What it does |
|---|---|
| `pose.py` | MediaPipe pose landmarks per frame → a normalized **13-joint** skeleton (torso-relative scale + translation removed, so body size and framing don't matter). Behind a `PoseEstimator` interface: `RealMediaPipePose` (BlazePose 33→13, Phase 8) and `MockPose` (recovers the skeleton from the synthetic clips' coloured markers — real pixel reading). CPU only (~0 GPU). |
| `compare.py` | Banded **DTW** alignment of the two pose sequences, an overall **match score (0–100)**, and a **per-limb breakdown** (arms/legs/torso: aligned position delta + cross-correlation timing lag) rendered as plain guidance ("Left arm lags ~0.3s …"), plus the **overlay** (user skeleton vs reference skeleton re-seated on the user's body, as an animated clip). Pure numpy/Pillow — runs for real in the sandbox. |
| `reference_gen.py` | Reference sources: an **uploaded dance video (primary)** via `build_reference`, plus **OPTIONAL MimicMotion** generation of a reference clip from a pose sequence (capability-gated: mock renders a representative marker clip, real needs the pack). Also the parametric **simple-movement library** + the marker-clip synthesizer that makes the whole loop demoable in the sandbox with no camera/MediaPipe. |
| `jobs.py` | Background-job plumbing (reference / score / music / mimicmotion), mirroring the other Atelier sub-modules. |
| `service.py` | The `/api/atelier/dance_coach/*` router: config, reference (upload/demo/mimicmotion), attempt scoring, practice music, and the SSE instruction chat. |

## Sandbox note (`dev_phases/01_SANDBOX_WORKFLOW.md`)

MediaPipe cannot find a skeleton on a synthetic clip, so the sandbox mock recovers
the skeleton from the demo/reference clips' coloured joint markers (the same "the
mock reads real pixels" stance as the rPPG ROI). The **normalization, DTW, scoring,
per-limb feedback, and overlay all run FOR REAL** — only per-frame landmark
DETECTION on a genuine human video is deferred to Phase 8. Reference-clip
generation via MimicMotion and practice-music/instruction quality are likewise
capability-gated / ledgered.

- **Manual demo:** `python scripts/demo_dance_coach.py` — builds a demo reference,
  scores a good and a deliberately-off attempt (the good clip scores ~90, the off
  clip ~38, and the per-limb feedback names the planted limb), saves the overlays,
  and exercises the practice beat + instruction chat.
- **Tests:** `tests/test_dance_coach.py`.
- **Deferred (hardware):** `docs/DEFERRED_VERIFICATION.md` DV-239 … DV-243.
