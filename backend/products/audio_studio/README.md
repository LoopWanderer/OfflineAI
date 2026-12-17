# Audio Studio

TTS + voice cloning, transcription, and music generation. (Voice/singing
conversion, the Convert Voice tab, was removed on 2026-12-12 at the owner's
request.)

- **Design spec:** `01_PROJECT_DESIGN.md §5`
- **Built in:** `dev_phases/PHASE_5_AUDIO_STUDIO.md`

## Status

**Tasks 5.1-5.3 and 5.5 are built -- all four tabs are LIVE** (Task 5.4, Convert Voice, was removed on 2026-12-12). `service.py` is an
`APIRouter` (mounted in `backend/main.py`) behind
`frontend/pages/audio_studio.html` (+ `frontend/js/audio_studio.js` and the
shared `frontend/js/recorder.js` microphone component). Every tab drives a real
engine (mock backend in the sandbox, real on the GPU machine) through the Model
Manager:

| Route | Tab | Real logic lands in |
|---|---|---|
| `GET  /api/audio_studio/voices` | Text->Speech, Clone Voice | pure data (builtin + session-saved cloned voices) |
| `POST /api/audio_studio/clone` | Clone Voice | **Task 5.2 LIVE** (saves a reference clip as a named session voice, synchronously, with no model load; XTTS-v2 conditions on it at `/tts` time; at most 20 voices) |
| `POST /api/audio_studio/voices/{id}/export` | Clone Voice | download the voice as a `.oaivoice.json` bundle (the reference clip inside) |
| `POST /api/audio_studio/voices/import` | Clone Voice | restore an exported bundle into this session |
| `GET  /api/audio_studio/tts_engines` | Text->Speech | the engines offered: XTTS-v2, plus Higgs Audio v2 when `OFFLINE_AI_AUDIO_STUDIO_HIGGS_ENABLED` is on and its weights are present (the Engine picker shows only with two or more) |
| `DELETE /api/audio_studio/voices/{id}` | Clone Voice | -- |
| `POST /api/audio_studio/tts` | Text->Speech | **Task 5.2 LIVE** (XTTS-v2, all 7 languages -- `tts.py`) |
| `POST /api/audio_studio/transcribe` | Transcribe | **Task 5.3 LIVE** (faster-whisper large-v3, reusing the Phase-0 KB loader -- `stt.py`) |
| `GET  /api/audio_studio/music/tags` | Make Music | **Task 5.5 LIVE** (lyrics structure-tag hints, and `mix_max_offset_s`: the vocal mix's latest start, where the "Vocal start" slider stops, KI-139) |
| `POST /api/audio_studio/music` | Make Music | **Task 5.5 LIVE** (ACE-Step text->music / +lyrics / +reference -- `music.py`) |
| `POST /api/audio_studio/music/retake` | Make Music | **Task 5.5 LIVE** (the same song, varied by a second seed) |
| `POST /api/audio_studio/music/repaint` | Make Music | **Task 5.5 LIVE** (regenerate a time range) |
| `POST /api/audio_studio/music/extend` | Make Music | **Task 5.5 LIVE** (append more music) |
| `POST /api/audio_studio/music/mix` | Make Music | **Task 5.5 LIVE** (your vocal over a generated backing) |
| `GET  /api/audio_studio/job/{id}` | Text->Speech, Transcribe, Make Music | shared async-job poll (Clone Voice is synchronous) |

Files: `service.py` (the routes), `tts.py`, `numbers_ja.py`, `stt.py` and `music.py` (below),
`audio_io.py` (sound as `data:` URLs, reading and writing WAV, the vocal mix) and `jobs.py` (the
background job the page polls).

Limits (`AUDIO_STUDIO_*` in `backend/config.py`): 20,000 characters for one speech (read in parts of
at most 250), 64 MB for an uploaded file, songs of 5 to 180 seconds (30 unless told otherwise),
4,000 characters of lyrics, and a vocal that starts at most 60 seconds into the song.

`tts.py` (Task 5.2) is the single voice engine: `synthesize(text, lang,
voice) -> Path` is the clean internal API Atelier imports in Phase 6. A sentence
that comes out far too long for its text is spoken again, up to twice (KI-198).
Japanese needs five extra packages (`docs/INSTALL_LINUX.md` §5a); without them the
page marks it as not installed.
`stt.py` (Task 5.3) reuses the whisper integration Task 0.10 built for the
Knowledge Base (`backend/knowledge_base/ingest.py`) -- the SAME `stt`
MODEL_TABLE key, transcriber singleton, and Model-Manager registration, not
a duplicate: it only adds Audio-Studio-facing acquisition (its own product
id + idle-unload feature), a language hint alongside auto-detection, and
`.srt`/`.txt` export. `transcribe(path, language=...) -> TranscriptResult`
is its own clean internal API Atelier imports in Phase 6 (Language Teacher's
speaking practice; Acting Coach, its other caller, was removed on 2026-12-08).
Four settings decide what a transcript looks like (`KB_WHISPER_*` in
`backend/config.py`, KI-183): skip silence, don't carry text over, show the model
a well-punctuated sentence every 30 seconds, and no subtitle over 7 seconds. Whisper sometimes
writes a piece of that sentence down as if it had been said; it is taken out (KI-236, KI-252).
Transcribe accepts an audio (mp3/wav/m4a) OR video (its audio track --
faster-whisper decodes any container directly, no separate extraction step)
upload, or a mic recording.

`music.py` (Task 5.5) wraps ACE-Step offline: (1) generation -- text->music,
text+lyrics->sung vocals (structure tags like `[verse]`/`[chorus]` shape the
singing), with an optional reference clip whose style is approximated (cut or
repeated to the song's length first, because ACE-Step takes the length from the
clip) -- served
in-process via the Model Manager (`music`, ~8.5GB, service policy); (2) the
iterative ops on a prior result -- retake (the song's first seed with a second
one mixed in; an extended song is composed anew at its full length, and a song
made with a reference clip is retaken without it), repaint (regenerate
only a `[start,end)` range -- also ACE-Step's edit when the range gets new
lyrics), extend (append more music) -- chained off a session-scoped result
registry (repaint and extend come out differently each time, even with the same
seed: KI-205, open); (3) the "your own singing + generated backing" MIX -- generate an
instrumental, then loudness-normalize + sum the user's vocal over it at a
chosen offset (`audio_io.mix_wav_over_bed`, real pure-stdlib DSP: decode,
resample, normalize, duck, mix). Behind `component_mode("music")`: the mock
writes a keyed placeholder WAV and does REAL byte-level splicing for
repaint/extend (so the ops are observable in the sandbox); real ACE-Step +
audio quality (and decoding a compressed recorded vocal via ffmpeg) are in
`docs/DEFERRED_VERIFICATION.md` (DV-202…DV-208), passed on Linux by 2026-12-16
(the reference clip's length since KI-196, DV-361). `music.generate(
prompt, lyrics=..., duration=..., ...) -> MusicResult` is the clean internal API
Atelier imports in Phase 6 (Wedding custom songs; Dance Coach, its other caller,
was removed on 2026-12-08).

The reusable microphone recorder (`frontend/js/recorder.js`,
`OfflineAI.createAudioRecorder(...)`) wires the Transcribe, Clone Voice,
and Make Music (the vocal mixer) tabs' "Record" option
(getUserMedia -> MediaRecorder -> a staged webm clip, played back and handed to
the tab's own submit as a base64 `data:audio/webm` URL -- the same in-memory,
no-upload-endpoint convention every other Audio Studio clip travels through);
each tab also offers a plain file-upload alternative. It is built to be reused
again by Atelier (Phase 6, `dev_phases/PHASE_6_ATELIER.md`).

**What XTTS gets to read** (`tts.for_xtts`, `numbers_ja.py`): its own text step writes numbers
out as words, but not in Japanese, so dates, times, prices and other numbers become Japanese
words first (KI-234). A Russian sentence goes without its final full stop, after which it often
said a word nobody wrote (KI-198). The text on the page stays as it was typed.

All four tabs are built. **Task 5.6 (the phase-closing offline verification)
is also done:** `docs/VERIFY_PHASE5.md` + `scripts/verify_phase5.py` drive
all 7 TTS languages, Clone Voice from a ~6s reference, Transcribe with
timestamps + srt, all three Make Music flows,
idle unload, Release VRAM, and the session wipe, and additionally fixed a
real cross-engine gap: every tab shares one product id, so before this task
only the XTTS<->Higgs pair swapped correctly on a tab switch (Transcribe
after Text->Speech left both `tts` and `stt` resident at once). Each
engine's `acquire*()` now checks `config.AUDIO_STUDIO_ENGINE_KEYS` (the full
set: `tts`/`tts_emotional`/`stt`/`music`) for a resident
sibling and unloads it first -- XTTS->whisper->ACE-Step now swap
one-at-a-time, verified from the Model Manager's own log lines (see
`docs/VERIFY_PHASE5.md` §8's committed excerpt; the design gap was tracked
as `docs/DEFERRED_VERIFICATION.md` DV-192, closed by DV-210).

**While a job runs (2026-12-12, KI-001 and KI-002).** A running job's engine
is leased: while another tab's job is still running, a submit that needs a
different engine is refused with a 503 "Busy: the Audio Studio music
generation is still running. Try again when it finishes." instead of
unloading it; wait, then submit again
(real check: DV-295). Release VRAM stops every running job and frees everything (it asks first while a job runs); the Cancel button beside a progress bar stops that job alone. Leaving Audio
Studio cancels its running jobs: each ends `cancelled` and nothing it
produced is kept, but an engine that runs inside the app (XTTS-v2, Higgs,
faster-whisper, ACE-Step) finishes the call it is in first, so a song render
keeps the GPU busy until then (real check: DV-294).
