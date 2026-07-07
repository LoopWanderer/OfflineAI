"""service.py -- Audio Studio API router (Task 5.1 tab shell).

`01_PROJECT_DESIGN.md` §5.2 "Features" and §5.4 "UX / User Journey": Audio
Studio opens on five tabs -- Text->Speech / Transcribe / Clone Voice /
Convert Voice / Make Music -- with no model loaded; **submitting a tab's
form** is what lazy-loads models. This module is the router behind those
five tabs, mounted in `backend/main.py`.

Every endpoint below is a **stub**, mirroring the Task 1.1 Text Hub / Task
2.2 Image Studio routing-shell precedent: it validates input and starts a
small background job that simulates progress and renders a placeholder WAV
(via `audio_io.write_tone_wav_bytes` -- a valid short sine tone, no
engine), a placeholder transcript (Transcribe), or a simulated epoch/loss
progression (Convert Voice training) -- with **no Model Manager
involvement**. Tasks 5.2-5.5 swap each stub's job *runner* for the real
engine (XTTS-v2, faster-whisper, RVC, ACE-Step) through the Model Manager's
service policy, keeping this same request/response shape and the shared
`GET /api/audio_studio/job/{id}` poll -- later phases only add the real
model-loading call inside each `_run_*_job`.

Endpoint -> future task map (so each later task's diff here stays small):

    GET    /api/audio_studio/voices             pure data (builtin + session-saved cloned)
    POST   /api/audio_studio/clone               Task 5.2 (XTTS-v2 cloning -- save a reference)
    DELETE /api/audio_studio/voices/{id}          remove a saved voice from the session library
    POST   /api/audio_studio/tts                  Task 5.2 (XTTS-v2, all 7 languages)
    POST   /api/audio_studio/transcribe            Task 5.3 (faster-whisper large-v3)
    GET    /api/audio_studio/voice_models         pure data (RVC voice-model picker)
    POST   /api/audio_studio/convert               Task 5.4 (RVC speech/singing conversion)
    POST   /api/audio_studio/convert/train        Task 5.4 (RVC train-a-voice)
    POST   /api/audio_studio/music                 Task 5.5 (ACE-Step)
    GET    /api/audio_studio/job/{id}             shared poll surface for all of the above

Every clip -- uploaded, recorded, or produced -- travels as a base64
`data:audio/...` URL embedded directly in the request/response JSON (see
`audio_io.py`), the same "no on-disk footprint, no separate upload/
file-serving route" convention `backend/vlm.py` established for images.
The session-scoped voice library and every job live in the ephemeral
`SessionStore` (`backend/session.py`) and are dropped the moment the user
leaves Audio Studio (`POST /api/session/wipe`), per
`01_PROJECT_DESIGN.md` §5.4 "Wiped on exit".
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend import config, session
from backend.products.audio_studio import audio_io, jobs

log = logging.getLogger("offline_ai.audio_studio")

router = APIRouter(prefix="/api/audio_studio", tags=["audio_studio"])

PRODUCT_ID = config.AUDIO_STUDIO_PRODUCT_ID

# Session-results key the (session-scoped, in-memory) saved-voice library is
# stored under -- a plain list of VoiceInfo-shaped dicts, wiped with the rest
# of the product's session on page exit (mirrors every other product's
# `_job_key` convention for its own session-results namespace).
_VOICES_RESULT_KEY = "audio_studio_voices"

# The Convert Voice picker's voice-model library. Task 5.4 populates this
# with bundled/pretrained + user-imported `.pth`+index models; the Task-5.1
# stub starts empty (mirrors Image Studio's `subject/loras`, empty until its
# own trainer task lands) -- the frontend shows an empty-state hint instead
# of a broken picker.
_VOICE_MODELS: List[Dict[str, str]] = []


def _job_key(job_id: str) -> str:
    """Session-results key one Audio Studio job is stored under -- wiped
    with the rest of the product's session on page exit (mirrors Image
    Studio's / Text Hub's own `_job_key`)."""
    return f"audio_studio_job:{job_id}"


# ===========================================================================
# Shared helpers: audio decoding, upload-size guard, simulated progress
# ===========================================================================


def _decode_audio(data_url: str, *, field: str = "audio") -> tuple[bytes, str]:
    """Decode a base64 `data:audio/...` URL, raising a clean 422 for a
    malformed URL -- the same contract `audio_io` defines, so a broken
    recording/upload never reaches a background job."""
    try:
        return audio_io.data_url_to_audio_bytes(data_url)
    except audio_io.AudioDataError as exc:
        raise HTTPException(status_code=422, detail=f"{field}: {exc}") from exc


def _check_upload_size(data: bytes, *, field: str = "audio") -> None:
    max_bytes = config.AUDIO_STUDIO_MAX_UPLOAD_MB * 1024 * 1024
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=422,
            detail=(
                f"{field}: {len(data)} bytes exceeds the "
                f"{config.AUDIO_STUDIO_MAX_UPLOAD_MB}MB upload limit"
            ),
        )


def _decode_and_check(data_url: str, *, field: str = "audio") -> tuple[bytes, str]:
    data, mime = _decode_audio(data_url, field=field)
    if not data:
        raise HTTPException(status_code=422, detail=f"{field}: empty recording/upload")
    _check_upload_size(data, field=field)
    return data, mime


def _simulate_progress(job: jobs.AudioJob, *, label: str = "Working") -> None:
    """A few progress steps (mirrors Image Studio's stub render-job pacing)
    before the placeholder result is produced."""
    steps = max(1, config.AUDIO_STUDIO_STUB_STEPS)
    delay = config.AUDIO_STUDIO_STUB_STEP_DELAY_S
    job.mark_running(phase=f"{label}…")
    for i in range(1, steps + 1):
        if delay:
            time.sleep(delay)
        job.update(progress=i / steps, phase=f"{label}… step {i}/{steps}")


def _start_job(mode: str, meta: Dict[str, Any], *, runner) -> jobs.AudioJob:
    """Create a job, stash it in the ephemeral session (wiped on product
    exit), and run `runner(job)` in a background thread. Any exception the
    runner lets escape fails the job instead of crashing the request (the
    request already returned by the time the worker runs)."""
    job = jobs.new_job(mode, product_id=PRODUCT_ID, meta=meta)
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)

    def worker() -> None:
        try:
            runner(job)
        except Exception as exc:  # noqa: BLE001 -- a stub failure must not crash the thread
            log.exception("audio_studio job %s (%s) failed", job.id, job.mode)
            if not job.is_terminal:
                job.fail(str(exc))

    jobs.run_in_thread(job, worker)
    log.info("audio_studio: started '%s' job %s", mode, job.id)
    return job


def _mock_wav_result(filename: str, duration_s: float, *, freq_hz: Optional[float] = None) -> jobs.AudioResult:
    wav = audio_io.write_tone_wav_bytes(
        duration_s,
        freq_hz=freq_hz if freq_hz is not None else config.AUDIO_STUDIO_MOCK_TONE_HZ,
        sample_rate=config.AUDIO_STUDIO_MOCK_SAMPLE_RATE,
    )
    return jobs.AudioResult(
        filename=filename,
        mime="audio/wav",
        data_url=audio_io.audio_bytes_to_data_url(wav, "audio/wav"),
        duration_s=duration_s,
    )


# ===========================================================================
# Wire shapes (shared response) + the job poll
# ===========================================================================


class AudioResultOut(BaseModel):
    filename: str
    mime: str
    data_url: str
    duration_s: float


class TranscriptSegmentOut(BaseModel):
    index: int
    start: float
    end: float
    text: str


class TranscriptOut(BaseModel):
    text: str
    language: str
    segments: List[TranscriptSegmentOut]
    srt: str
    txt: str


class JobResponse(BaseModel):
    id: str
    product_id: str
    mode: str
    status: str
    progress: float
    phase: str
    audio: Optional[AudioResultOut] = None
    transcript: Optional[TranscriptOut] = None
    error: str
    meta: Dict[str, Any]


def _to_response(job: jobs.AudioJob) -> JobResponse:
    return JobResponse(**job.to_public())


@router.get("/job/{job_id}", response_model=JobResponse)
def get_job(job_id: str) -> JobResponse:
    """Poll one job's live progress + result -- shared by every tab's
    frontend pane. 404s once the session is wiped (page exit); jobs never
    survive a restart either (in-memory only)."""
    job = session.get_store().get_result(PRODUCT_ID, _job_key(job_id))
    if not isinstance(job, jobs.AudioJob):
        raise HTTPException(
            status_code=404,
            detail=f"unknown or expired audio job '{job_id}' (jobs are wiped "
            f"on leaving Audio Studio)",
        )
    return _to_response(job)


# ===========================================================================
# Voices -- the session-scoped library Clone Voice writes and Text->Speech's
# speaker picker (+ Convert Voice, later) reads (Task 5.2 wires real XTTS-v2
# cloning; this stub validates + stores the raw reference clip so the
# plumbing -- save, list, play back, delete -- is provable today).
# ===========================================================================


class VoiceInfo(BaseModel):
    id: str
    name: str
    kind: Literal["builtin", "cloned"]
    duration_s: Optional[float] = None
    # Only set for cloned voices -- lets the results pane play back the
    # exact reference clip the user recorded/uploaded.
    preview_data_url: Optional[str] = None


class VoiceListResponse(BaseModel):
    voices: List[VoiceInfo]


class CloneRequest(BaseModel):
    name: str
    audio: str  # base64 data:audio/... URL, ~6s recommended


class StatusResponse(BaseModel):
    status: str


def _builtin_voices() -> List[VoiceInfo]:
    """The always-available speaker(s) Text->Speech can use before any
    voice is cloned. Task 5.2 replaces this with XTTS-v2's real built-in
    speaker roster; the stub ships exactly one so the picker is never
    empty."""
    return [VoiceInfo(id="default", name="Default narrator", kind="builtin")]


def _get_saved_voices(store: session.SessionStore) -> List[dict]:
    return list(store.get_result(PRODUCT_ID, _VOICES_RESULT_KEY, []))


def _set_saved_voices(store: session.SessionStore, voices: List[dict]) -> None:
    store.record_result(PRODUCT_ID, _VOICES_RESULT_KEY, voices)


@router.get("/voices", response_model=VoiceListResponse)
def list_voices() -> VoiceListResponse:
    """Builtin voice(s) + this session's saved cloned voices. Pure data --
    loads no model (the lazy-load rule)."""
    store = session.get_store()
    return VoiceListResponse(voices=_builtin_voices() + [VoiceInfo(**v) for v in _get_saved_voices(store)])


@router.post("/clone", response_model=VoiceInfo)
def clone_voice(payload: CloneRequest) -> VoiceInfo:
    """Save a ~6s reference clip (recorded or uploaded) into the session's
    voice library under `name`. Synchronous (not a job) -- it is a save
    action, not a generation. Task 5.2 wires the real XTTS-v2 clone path
    (and the "export/import to disk" flow) behind this same shape."""
    name = payload.name.strip()
    if not name:
        raise HTTPException(status_code=422, detail="name must not be empty")
    data, mime = _decode_and_check(payload.audio)

    store = session.get_store()
    voices = _get_saved_voices(store)
    if len(voices) >= config.AUDIO_STUDIO_MAX_SAVED_VOICES:
        raise HTTPException(
            status_code=422,
            detail=(
                f"at most {config.AUDIO_STUDIO_MAX_SAVED_VOICES} saved voices per "
                f"session -- delete one first"
            ),
        )
    duration = audio_io.probe_wav_duration_s(data) or config.AUDIO_STUDIO_CLONE_RECOMMENDED_SECONDS
    voice = VoiceInfo(
        id=f"voice-{uuid.uuid4().hex[:10]}",
        name=name,
        kind="cloned",
        duration_s=round(duration, 2),
        preview_data_url=audio_io.audio_bytes_to_data_url(data, mime),
    )
    voices.append(voice.model_dump())
    _set_saved_voices(store, voices)
    log.info("audio_studio: cloned voice '%s' saved (%s, ~%.1fs)", name, voice.id, duration)
    return voice


@router.delete("/voices/{voice_id}", response_model=StatusResponse)
def delete_voice(voice_id: str) -> StatusResponse:
    store = session.get_store()
    voices = _get_saved_voices(store)
    remaining = [v for v in voices if v["id"] != voice_id]
    if len(remaining) == len(voices):
        raise HTTPException(status_code=404, detail=f"unknown voice '{voice_id}'")
    _set_saved_voices(store, remaining)
    log.info("audio_studio: deleted saved voice '%s'", voice_id)
    return StatusResponse(status="ok")


# ===========================================================================
# Text -> Speech (Task 5.2 wires the real XTTS-v2 synthesize())
# ===========================================================================


class TTSRequest(BaseModel):
    """`01_PROJECT_DESIGN.md` §5.4: "Models load on submit."
    `speaker` is a voice id from `GET /voices` (a builtin id OR a
    previously-cloned voice's id); omitted/blank means "default"."""

    text: str
    language: str = config.AUDIO_STUDIO_DEFAULT_LANGUAGE
    speaker: Optional[str] = None


def _mock_tts_duration(text: str) -> float:
    seconds = len(text) * config.AUDIO_STUDIO_MOCK_SECONDS_PER_CHAR
    return max(
        config.AUDIO_STUDIO_MOCK_MIN_DURATION_S,
        min(config.AUDIO_STUDIO_MOCK_MAX_DURATION_S, seconds),
    )


def _run_tts_job(job: jobs.AudioJob, *, text: str, language: str) -> None:
    _simulate_progress(job, label="Synthesizing speech")
    duration = _mock_tts_duration(text)
    result = _mock_wav_result(f"tts_{job.id}.wav", duration)
    job.complete(audio=result, phase=f"Done — {duration:.1f}s ({language})")


@router.post("/tts", response_model=JobResponse)
def tts(payload: TTSRequest) -> JobResponse:
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="text must not be empty")
    if len(text) > config.AUDIO_STUDIO_TTS_MAX_CHARS:
        raise HTTPException(
            status_code=422,
            detail=f"text exceeds the {config.AUDIO_STUDIO_TTS_MAX_CHARS}-character limit",
        )
    if payload.language not in config.AUDIO_STUDIO_LANGUAGES:
        raise HTTPException(
            status_code=422,
            detail=(
                f"unknown language '{payload.language}' -- must be one of "
                f"{sorted(config.AUDIO_STUDIO_LANGUAGES)}"
            ),
        )
    speaker = (payload.speaker or "default").strip() or "default"
    job = _start_job(
        "tts",
        {"language": payload.language, "speaker": speaker, "chars": len(text)},
        runner=lambda j: _run_tts_job(j, text=text, language=payload.language),
    )
    return _to_response(job)


# ===========================================================================
# Transcribe (Task 5.3 wires the real faster-whisper large-v3 path, reusing
# the Phase-0 Knowledge-Base whisper loader/registration -- not duplicated
# here)
# ===========================================================================


class TranscribeRequest(BaseModel):
    audio: str
    language_hint: Optional[str] = None


def _srt_timestamp(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    hours, rem_ms = divmod(total_ms, 3_600_000)
    minutes, rem_ms = divmod(rem_ms, 60_000)
    secs, ms = divmod(rem_ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _segments_to_srt(segments: List[jobs.TranscriptSegment]) -> str:
    lines: List[str] = []
    for segment in segments:
        lines.append(str(segment.index + 1))
        lines.append(f"{_srt_timestamp(segment.start)} --> {_srt_timestamp(segment.end)}")
        lines.append(segment.text)
        lines.append("")
    return "\n".join(lines)


def _mock_transcript(*, language_hint: Optional[str], clip_duration_s: float) -> jobs.TranscriptResult:
    language = language_hint or "en"
    end = max(config.AUDIO_STUDIO_MOCK_MIN_DURATION_S, clip_duration_s)
    text = (
        "[stub transcript -- Task 5.3 wires real faster-whisper large-v3 "
        "transcription with timestamps]"
    )
    segments = [jobs.TranscriptSegment(index=0, start=0.0, end=end, text=text)]
    return jobs.TranscriptResult(
        text=text, language=language, segments=segments,
        srt=_segments_to_srt(segments), txt=text,
    )


def _run_transcribe_job(job: jobs.AudioJob, *, language_hint: Optional[str], clip_duration_s: float) -> None:
    _simulate_progress(job, label="Transcribing")
    transcript = _mock_transcript(language_hint=language_hint, clip_duration_s=clip_duration_s)
    job.complete(transcript=transcript, phase="Done — 1 segment (stub)")


@router.post("/transcribe", response_model=JobResponse)
def transcribe(payload: TranscribeRequest) -> JobResponse:
    data, _mime = _decode_and_check(payload.audio)
    duration = audio_io.probe_wav_duration_s(data)
    job = _start_job(
        "transcribe",
        {"language_hint": payload.language_hint},
        runner=lambda j: _run_transcribe_job(
            j, language_hint=payload.language_hint, clip_duration_s=duration
        ),
    )
    return _to_response(job)


# ===========================================================================
# Convert Voice -- conversion (Task 5.4 wires RVC) + train-a-voice (Task 5.4)
# ===========================================================================


class VoiceModelInfo(BaseModel):
    id: str
    label: str


class VoiceModelListResponse(BaseModel):
    voice_models: List[VoiceModelInfo]


@router.get("/voice_models", response_model=VoiceModelListResponse)
def list_voice_models() -> VoiceModelListResponse:
    """The shared RVC voice-model library for the Convert Voice picker --
    pure data (loads no model). Task 5.4 populates this store; nothing has
    been trained/imported yet in this stub, so it starts empty."""
    return VoiceModelListResponse(voice_models=[VoiceModelInfo(**m) for m in _VOICE_MODELS])


class ConvertRequest(BaseModel):
    """`01_PROJECT_DESIGN.md` §5.4 "Speech / Singing toggle". `voice_model_id`
    is a `GET /voice_models` id (unvalidated here -- any pretrained/imported
    model works once Task 5.4 populates the store)."""

    mode: Literal["speech", "singing"] = "speech"
    audio: str
    voice_model_id: Optional[str] = None
    transpose: int = 0
    index_rate: float = config.AUDIO_STUDIO_CONVERT_DEFAULT_INDEX_RATE


def _run_convert_job(job: jobs.AudioJob, *, mode: str, clip_duration_s: float) -> None:
    _simulate_progress(job, label="Converting voice")
    duration = clip_duration_s if clip_duration_s > 0 else config.AUDIO_STUDIO_MOCK_MIN_DURATION_S * 3
    duration = max(config.AUDIO_STUDIO_MOCK_MIN_DURATION_S, min(config.AUDIO_STUDIO_MOCK_MAX_DURATION_S, duration))
    # A distinct tone for singing vs. speech so the two mock outputs are at
    # least audibly different (the real RVC pitch-extraction path differs
    # sharply between the two -- RMVPE for singing vs. a speech f0 method).
    freq = config.AUDIO_STUDIO_MOCK_TONE_HZ * (1.5 if mode == "singing" else 1.0)
    result = _mock_wav_result(f"convert_{job.id}.wav", duration, freq_hz=freq)
    job.complete(audio=result, phase=f"Done — {mode} conversion")


@router.post("/convert", response_model=JobResponse)
def convert(payload: ConvertRequest) -> JobResponse:
    data, _mime = _decode_and_check(payload.audio)
    duration = audio_io.probe_wav_duration_s(data)
    transpose = max(
        config.AUDIO_STUDIO_CONVERT_MIN_TRANSPOSE,
        min(config.AUDIO_STUDIO_CONVERT_MAX_TRANSPOSE, payload.transpose),
    )
    index_rate = max(0.0, min(1.0, payload.index_rate))
    job = _start_job(
        "convert",
        {
            "sub_mode": payload.mode,
            "voice_model_id": payload.voice_model_id,
            "transpose": transpose,
            "index_rate": index_rate,
        },
        runner=lambda j: _run_convert_job(j, mode=payload.mode, clip_duration_s=duration),
    )
    return _to_response(job)


class ConvertTrainRequest(BaseModel):
    name: str
    dataset: List[str] = Field(default_factory=list)  # base64 data:audio/... URLs


def _run_convert_train_job(job: jobs.AudioJob, *, epochs: int) -> None:
    """Simulate RVC training progress (epoch/loss lines) -- no audio, no
    real training subprocess until Task 5.4 (mirrors Custom-Subject's
    FluxGym-training stub, `01_SANDBOX_WORKFLOW.md` §5 "Training tasks")."""
    job.mark_running(phase="Preparing dataset…")
    epochs = max(1, epochs)
    loss = 0.6
    for epoch in range(1, epochs + 1):
        if config.AUDIO_STUDIO_STUB_STEP_DELAY_S:
            time.sleep(config.AUDIO_STUDIO_STUB_STEP_DELAY_S)
        loss = round(max(0.02, loss - 0.6 / epochs), 3)
        job.meta["epoch"] = epoch
        job.meta["loss"] = loss
        job.update(progress=epoch / epochs, phase=f"Training epoch {epoch}/{epochs} — loss {loss}")
    job.complete(
        phase=(
            f"Training complete — final loss {loss} (a downloadable "
            f".pth + index lands in Task 5.4)"
        )
    )


@router.post("/convert/train", response_model=JobResponse)
def convert_train(payload: ConvertTrainRequest) -> JobResponse:
    name = payload.name.strip()
    if not name:
        raise HTTPException(status_code=422, detail="name must not be empty")
    files = list(payload.dataset or [])
    if len(files) < config.AUDIO_STUDIO_TRAIN_MIN_FILES:
        raise HTTPException(
            status_code=422,
            detail=(
                f"at least {config.AUDIO_STUDIO_TRAIN_MIN_FILES} training file(s) "
                f"required, got {len(files)}"
            ),
        )
    if len(files) > config.AUDIO_STUDIO_TRAIN_MAX_FILES:
        raise HTTPException(
            status_code=422,
            detail=(
                f"at most {config.AUDIO_STUDIO_TRAIN_MAX_FILES} training file(s) "
                f"allowed, got {len(files)}"
            ),
        )
    for i, url in enumerate(files):
        _decode_and_check(url, field=f"dataset[{i}]")

    job = _start_job(
        "convert_train",
        {"name": name, "file_count": len(files)},
        runner=lambda j: _run_convert_train_job(j, epochs=config.AUDIO_STUDIO_STUB_TRAIN_EPOCHS),
    )
    return _to_response(job)


# ===========================================================================
# Make Music (Task 5.5 wires ACE-Step)
# ===========================================================================


class MusicRequest(BaseModel):
    """`01_PROJECT_DESIGN.md` §5.3's music sentence: text->music (`prompt`
    only) or text+lyrics->sung (`lyrics` set, with structure tags like
    [verse]/[chorus] -- Task 5.5). `duration` is in seconds."""

    prompt: str
    lyrics: Optional[str] = None
    duration: float = config.AUDIO_STUDIO_MUSIC_DEFAULT_DURATION_S
    seed: Optional[int] = None


def _run_music_job(job: jobs.AudioJob, *, duration: float, has_lyrics: bool) -> None:
    _simulate_progress(job, label="Composing")
    result = _mock_wav_result(f"music_{job.id}.wav", duration)
    kind = "sung" if has_lyrics else "instrumental"
    job.complete(audio=result, phase=f"Done — {duration:.0f}s {kind} track")


@router.post("/music", response_model=JobResponse)
def music(payload: MusicRequest) -> JobResponse:
    prompt = payload.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=422, detail="prompt must not be empty")
    lyrics = (payload.lyrics or "").strip()
    if len(lyrics) > config.AUDIO_STUDIO_MUSIC_MAX_LYRICS_CHARS:
        raise HTTPException(
            status_code=422,
            detail=f"lyrics exceed the {config.AUDIO_STUDIO_MUSIC_MAX_LYRICS_CHARS}-character limit",
        )
    duration = max(
        config.AUDIO_STUDIO_MUSIC_MIN_DURATION_S,
        min(config.AUDIO_STUDIO_MUSIC_MAX_DURATION_S, payload.duration),
    )
    job = _start_job(
        "music",
        {"prompt": prompt, "has_lyrics": bool(lyrics), "duration": duration, "seed": payload.seed},
        runner=lambda j: _run_music_job(j, duration=duration, has_lyrics=bool(lyrics)),
    )
    return _to_response(job)
