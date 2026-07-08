# Audio Studio

TTS + voice cloning, transcription, voice/singing conversion, and music generation.

- **Design spec:** `01_PROJECT_DESIGN.md §5`
- **Built in:** `dev_phases/PHASE_5_AUDIO_STUDIO.md`

## Status

**Tasks 5.1-5.5 are built -- all five tabs are LIVE.** `service.py` is an
`APIRouter` (mounted in `backend/main.py`) behind
`frontend/pages/audio_studio.html` (+ `frontend/js/audio_studio.js` and the
shared `frontend/js/recorder.js` microphone component). Every tab drives a real
engine (mock backend in the sandbox, real in Phase 8) through the Model
Manager:

| Route | Tab | Real logic lands in |
|---|---|---|
| `GET  /api/audio_studio/voices` | Text->Speech, Clone Voice | pure data (builtin + session-saved cloned voices) |
| `POST /api/audio_studio/clone` | Clone Voice | **Task 5.2 LIVE** (real XTTS-v2 cloning + disk export/import) |
| `DELETE /api/audio_studio/voices/{id}` | Clone Voice | -- |
| `POST /api/audio_studio/tts` | Text->Speech | **Task 5.2 LIVE** (XTTS-v2, all 7 languages -- `tts.py`) |
| `POST /api/audio_studio/transcribe` | Transcribe | **Task 5.3 LIVE** (faster-whisper large-v3, reusing the Phase-0 KB loader -- `stt.py`) |
| `GET  /api/audio_studio/voice_models` | Convert Voice | **Task 5.4 LIVE** (RVC voice-model library scan -- `voice_convert.py`) |
| `POST /api/audio_studio/voice_models/import` | Convert Voice | **Task 5.4 LIVE** (import a `.pth` + optional `.index`) |
| `GET  /api/audio_studio/voice_model/{id}/download` | Convert Voice | **Task 5.4 LIVE** (the `.pth`; `/index/download` for the index) |
| `POST /api/audio_studio/convert` | Convert Voice | **Task 5.4 LIVE** (RVC speech/singing conversion, Speech/Singing toggle) |
| `POST /api/audio_studio/convert/train` | Convert Voice | **Task 5.4 LIVE** (RVC train-a-voice, exclusive-GPU job) |
| `GET  /api/audio_studio/convert/train/status` | Convert Voice | **Task 5.4 LIVE** (re-attach to a long-running run) |
| `POST /api/audio_studio/convert/train/cancel` | Convert Voice | **Task 5.4 LIVE** (abort the run) |
| `GET  /api/audio_studio/music/tags` | Make Music | **Task 5.5 LIVE** (lyrics structure-tag hints) |
| `POST /api/audio_studio/music` | Make Music | **Task 5.5 LIVE** (ACE-Step text->music / +lyrics / +reference -- `music.py`) |
| `POST /api/audio_studio/music/retake` | Make Music | **Task 5.5 LIVE** (a fresh seed) |
| `POST /api/audio_studio/music/repaint` | Make Music | **Task 5.5 LIVE** (regenerate a time range) |
| `POST /api/audio_studio/music/extend` | Make Music | **Task 5.5 LIVE** (append more music) |
| `POST /api/audio_studio/music/mix` | Make Music | **Task 5.5 LIVE** (your vocal over a generated backing) |
| `GET  /api/audio_studio/job/{id}` | every tab | shared async-job poll (falls back to the training registry) |

`voice_convert.py` (Task 5.4) wraps the RVC project offline: (1) CONVERSION
-- a source clip + a target voice model (`.pth`+`.index`) -> converted audio,
with the Speech/Singing toggle switching the pitch-extraction profile (RMVPE
for both; singing uses a tuned higher index rate -- the risk row "singing
pitch (RMVPE + tuned index)"), served in-process via the Model Manager
(`voice_conversion`, ~4GB, service policy); (2) the shared voice-model LIBRARY
(`voice_models/`, bundled + imported + trained, survives session wipes); (3)
train-a-voice -- a long-running EXCLUSIVE-GPU job (the FluxGym trainer pattern:
the `voice_train` row acquired exclusively, RVC's preprocess->extract->train
pipeline run as subprocess step(s) whose stdout streams epoch/loss into the
job, producing a downloadable `.pth`+`.index`). Behind `component_mode("rvc")`:
mock conversion writes a keyed placeholder WAV, mock training launches
`scripts/mock_rvc_train.py` (a real subprocess); real RVC + audio quality are
Phase-8 ledger rows (`docs/DEFERRED_VERIFICATION.md` DV-194…DV-201). Offline
install: `docs/RVC_SETUP.md`.

`tts.py` (Task 5.2) is the single voice engine: `synthesize(text, lang,
voice) -> Path` is the clean internal API Atelier imports in Phase 6.
`stt.py` (Task 5.3) reuses the whisper integration Task 0.10 built for the
Knowledge Base (`backend/knowledge_base/ingest.py`) -- the SAME `stt`
MODEL_TABLE key, transcriber singleton, and Model-Manager registration, not
a duplicate: it only adds Audio-Studio-facing acquisition (its own product
id + idle-unload feature), a language hint alongside auto-detection, and
`.srt`/`.txt` export. `transcribe(path, language=...) -> TranscriptResult`
is its own clean internal API Atelier imports in Phase 6 (Language Teacher's
speaking practice, Acting Coach's scene-line advancement + pacing).
Transcribe accepts an audio (mp3/wav/m4a) OR video (its audio track --
faster-whisper decodes any container directly, no separate extraction step)
upload, or a mic recording.

`music.py` (Task 5.5) wraps ACE-Step offline: (1) generation -- text->music,
text+lyrics->sung vocals (structure tags like `[verse]`/`[chorus]` shape the
singing), with an optional reference clip whose style is approximated -- served
in-process via the Model Manager (`music`, <4GB, service policy); (2) the
iterative ops on a prior result -- retake (a fresh seed), repaint (regenerate
only a `[start,end)` range -- also ACE-Step's edit when the range gets new
lyrics), extend (append more music) -- chained off a session-scoped result
registry; (3) the "your own singing + generated backing" MIX -- generate an
instrumental, then loudness-normalize + sum the user's vocal over it at a
chosen offset (`audio_io.mix_wav_over_bed`, real pure-stdlib DSP: decode,
resample, normalize, duck, mix). Behind `component_mode("music")`: the mock
writes a keyed placeholder WAV and does REAL byte-level splicing for
repaint/extend (so the ops are observable in the sandbox); real ACE-Step +
audio quality (and decoding a compressed recorded vocal via ffmpeg) are Phase-8
ledger rows (`docs/DEFERRED_VERIFICATION.md` DV-202…DV-208). `music.generate(
prompt, lyrics=..., duration=..., ...) -> MusicResult` is the clean internal API
Atelier imports in Phase 6 (Wedding custom songs, Dance Coach practice music).

The reusable microphone recorder (`frontend/js/recorder.js`,
`OfflineAI.createAudioRecorder(...)`) wires the Transcribe, Clone Voice,
Convert Voice, and Make Music (the vocal mixer) tabs' "Record" option
(getUserMedia -> MediaRecorder -> a staged webm clip, played back and handed to
the tab's own submit as a base64 `data:audio/webm` URL -- the same in-memory,
no-upload-endpoint convention every other Audio Studio clip travels through);
each tab also offers a plain file-upload alternative. It is built to be reused
again by Atelier (Phase 6, `dev_phases/PHASE_6_ATELIER.md`).

All five tabs are built. **Task 5.6 (the phase-closing offline verification)
is also done:** `docs/VERIFY_PHASE5.md` + `scripts/verify_phase5.py` drive
all 7 TTS languages, Clone Voice from a ~6s reference, Transcribe with
timestamps + srt, Speech AND Singing conversion, all three Make Music flows,
idle unload, Release VRAM, and the session wipe, and additionally fixed a
real cross-engine gap: every tab shares one product id, so before this task
only the XTTS<->Higgs pair swapped correctly on a tab switch (Transcribe
after Text->Speech left both `tts` and `stt` resident at once). Each
engine's `acquire*()` now checks `config.AUDIO_STUDIO_ENGINE_KEYS` (the full
set: `tts`/`tts_emotional`/`stt`/`voice_conversion`/`music`) for a resident
sibling and unloads it first -- XTTS->whisper->RVC->ACE-Step now swap
one-at-a-time, verified from the Model Manager's own log lines (see
`docs/VERIFY_PHASE5.md` §8's committed excerpt; the design gap was tracked
as `docs/DEFERRED_VERIFICATION.md` DV-192, closed by DV-210).
