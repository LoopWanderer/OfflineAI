# Acting Coach

A VLM scene partner plus an objective delivery-feedback loop.

- **Design spec:** `01_PROJECT_DESIGN.md §7.2.4`
- **Built in:** `dev_phases/PHASE_6_ATELIER.md` Task 6.7

Acting Coach pairs a **scene partner** (the VLM authors/voices the other
characters' cue lines) with a per-line **delivery-feedback** loop of small,
in-process classifiers. Honest framing (the risk row): *objective signals, not a
judgment of "good acting."*

## Flow (module view)

1. **Script setup** — paste a `CHARACTER: line` script, or have the VLM generate
   a scene from a premise. Pick your character; assign a voice per other
   character from the session voice library.
2. **Scene run-through** — each **cue** line (the other characters) is voiced via
   `tts.synthesize()` (XTTS); each **user** line is recorded, transcribed by
   faster-whisper, and fuzzy-matched to the expected line to advance the script
   (paraphrase tolerated).
3. **Per-line feedback** — for each recorded line: speech-emotion
   (`Dpngtm/wav2vec2-emotion-recognition`), facial-expression
   (`mo-thecreator/vit-Facial-Expression-Recognition`, when the camera is
   enabled), and pacing (words/min + pauses from whisper timestamps), each
   compared to the *intended delivery* you selected, reported as objective
   signals with the honest note.

## Modules

- `scene_partner.py` — script schema + parse (pasted) + VLM authoring
  (mock/real, with schema-retry) + the paraphrase-tolerant fuzzy-match advance.
- `delivery_feedback.py` — the two small classifiers (mock/real behind
  `component_mode`, one shared Model-Manager row `acting_emotion`), the pacing
  metrics, and the objective-signals report.
- `service.py` — the API router under `/api/atelier/acting_coach/...`.
- `jobs.py` — the background-job wrapper (generate / cue / say).

## Engines (one at a time, under the `atelier_acting_coach` product-scope)

`vlm` (scene authoring) · `tts` (voiced cues) · `stt` (transcribe + pacing) ·
`acting_emotion` (SER + FER classifiers, ~1GB). Every submit swaps engines
through the Model Manager so only one is resident at a time.

## Sandbox / Phase 8

Runs end to end in `EXECUTION_MODE="mock"`: the mock VLM writes a coherent scene,
the mock XTTS/whisper produce valid audio/segments, and the mock SER/FER return
deterministic placeholder signals so the whole detect → compare-to-intent →
report pipeline is observable. Because mock whisper cannot hear, the demo/UI
supplies a "what you said" transcript so the fuzzy-match advance is observable.
Real wav2vec2/ViT accuracy, real faster-whisper transcription, and VRAM are
deferred to Phase 8 — see `docs/DEFERRED_VERIFICATION.md` (DV-244..DV-248).

Try it: `python scripts/demo_acting_coach.py`.
