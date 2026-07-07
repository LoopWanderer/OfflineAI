# Audio Studio

TTS + voice cloning, transcription, voice/singing conversion, and music generation.

- **Design spec:** `01_PROJECT_DESIGN.md §5`
- **Built in:** `dev_phases/PHASE_5_AUDIO_STUDIO.md`

## Status

**Task 5.1 (page + tab shell) is built.** `service.py` is an `APIRouter`
(mounted in `backend/main.py`) with one STUB endpoint per tab on
`frontend/pages/audio_studio.html` (+ `frontend/js/audio_studio.js` and the
shared `frontend/js/recorder.js` microphone component):

| Route | Tab | Real logic lands in |
|---|---|---|
| `GET  /api/audio_studio/voices` | Text→Speech, Clone Voice | pure data (builtin + session-saved cloned voices) |
| `POST /api/audio_studio/clone` | Clone Voice | Task 5.2 (real XTTS-v2 cloning + disk export/import) |
| `DELETE /api/audio_studio/voices/{id}` | Clone Voice | -- |
| `POST /api/audio_studio/tts` | Text→Speech | Task 5.2 (XTTS-v2, all 7 languages) |
| `POST /api/audio_studio/transcribe` | Transcribe | Task 5.3 (faster-whisper large-v3, reusing the Phase-0 KB loader) |
| `GET  /api/audio_studio/voice_models` | Convert Voice | pure data (RVC voice-model picker) |
| `POST /api/audio_studio/convert` | Convert Voice | Task 5.4 (RVC speech/singing conversion) |
| `POST /api/audio_studio/convert/train` | Convert Voice | Task 5.4 (RVC train-a-voice) |
| `POST /api/audio_studio/music` | Make Music | Task 5.5 (ACE-Step) |
| `GET  /api/audio_studio/job/{id}` | every tab | shared async-job poll |

Every stub validates its input and starts a small background job (
`jobs.py`'s `AudioJob`) that renders a short placeholder WAV (via
`audio_io.write_tone_wav_bytes` -- a valid sine tone, stdlib `wave` only, no
numpy/ffmpeg), a placeholder transcript (Transcribe), or a simulated
epoch/loss training run (Convert Voice's train sub-pane) -- **no Model
Manager involvement**, so opening the page and even submitting every tab's
form loads no models (the lazy-load rule in `01_PROJECT_DESIGN.md` "When
models load and unload"). The request/response shapes already match what
each later task's prompt specifies, so the frontend built against them
today does not need to change shape later, only substance.

The reusable microphone recorder (`frontend/js/recorder.js`,
`OfflineAI.createAudioRecorder(...)`) wires the Transcribe, Clone Voice, and
Convert Voice tabs' "Record" option (getUserMedia → MediaRecorder → a
staged webm clip, played back and handed to the tab's own submit as a
base64 `data:audio/webm` URL -- the same in-memory, no-upload-endpoint
convention every other Audio Studio clip travels through); each tab also
offers a plain file-upload alternative. It is built to be reused again by
Atelier (Phase 6, `dev_phases/PHASE_6_ATELIER.md`).

Not yet built: `tts.py`, `stt.py`, `voice_convert.py`, `music.py` (Tasks
5.2-5.5).
