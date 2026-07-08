"""service.py -- Audio Studio API router (Task 5.1 tab shell).

`01_PROJECT_DESIGN.md` §5.2 "Features" and §5.4 "UX / User Journey": Audio
Studio opens on five tabs -- Text->Speech / Transcribe / Clone Voice /
Convert Voice / Make Music -- with no model loaded; **submitting a tab's
form** is what lazy-loads models. This module is the router behind those
five tabs, mounted in `backend/main.py`.

All five tabs are LIVE (Tasks 5.2-5.5): each drives a real engine -- XTTS-v2
(`tts.py`), faster-whisper (`stt.py`), RVC (`voice_convert.py`), ACE-Step
(`music.py`) -- through the Model Manager's service policy (mock in the
sandbox, real in Phase 8), all sharing this same request/response shape and the
`GET /api/audio_studio/job/{id}` poll. (Clone Voice is a pure save action that
loads nothing.)

Endpoint -> task map:

    GET    /api/audio_studio/voices               pure data (builtin + session-saved cloned)
    POST   /api/audio_studio/clone                 Task 5.2 (save a reference clip for cloning)
    DELETE /api/audio_studio/voices/{id}            remove a saved voice from the session library
    POST   /api/audio_studio/voices/{id}/export    Task 5.2 (save voice to disk -- .oaivoice.json)
    POST   /api/audio_studio/voices/import         Task 5.2 (re-import a saved voice file)
    GET    /api/audio_studio/tts_engines           pure data (XTTS + optional Higgs picker)
    POST   /api/audio_studio/tts                    Task 5.2 LIVE (XTTS-v2, all 7 languages, cloning)
    POST   /api/audio_studio/transcribe            Task 5.3 (faster-whisper large-v3)
    GET    /api/audio_studio/voice_models         Task 5.4 LIVE (RVC voice-model library scan)
    POST   /api/audio_studio/voice_models/import   Task 5.4 LIVE (import a .pth + optional .index)
    GET    /api/audio_studio/voice_model/{id}/download        Task 5.4 (the trained/imported .pth)
    GET    /api/audio_studio/voice_model/{id}/index/download  Task 5.4 (the .index if present)
    POST   /api/audio_studio/convert               Task 5.4 LIVE (RVC speech/singing conversion)
    POST   /api/audio_studio/convert/train        Task 5.4 LIVE (RVC train-a-voice, exclusive GPU)
    GET    /api/audio_studio/convert/train/status  Task 5.4 (re-attach to a long-running run)
    POST   /api/audio_studio/convert/train/cancel  Task 5.4 (abort the run)
    GET    /api/audio_studio/music/tags            Task 5.5 LIVE (lyrics structure-tag hints)
    POST   /api/audio_studio/music                 Task 5.5 LIVE (ACE-Step: text->music / +lyrics / +reference)
    POST   /api/audio_studio/music/retake          Task 5.5 LIVE (a fresh seed)
    POST   /api/audio_studio/music/repaint         Task 5.5 LIVE (regenerate a time range)
    POST   /api/audio_studio/music/extend          Task 5.5 LIVE (append more music)
    POST   /api/audio_studio/music/mix             Task 5.5 LIVE (your vocal over a generated backing)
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

import base64
import json
import logging
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple
from urllib.parse import unquote

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend import config, idle_policy, model_manager, session
from backend.products.audio_studio import audio_io, jobs
from backend.products.audio_studio import music as music_engine
from backend.products.audio_studio import stt as stt_engine
from backend.products.audio_studio import tts as tts_engine
from backend.products.audio_studio import voice_convert as vc_engine

log = logging.getLogger("offline_ai.audio_studio")

router = APIRouter(prefix="/api/audio_studio", tags=["audio_studio"])

PRODUCT_ID = config.AUDIO_STUDIO_PRODUCT_ID

# Session-results key the (session-scoped, in-memory) saved-voice library is
# stored under -- a plain list of VoiceInfo-shaped dicts, wiped with the rest
# of the product's session on page exit (mirrors every other product's
# `_job_key` convention for its own session-results namespace).
_VOICES_RESULT_KEY = "audio_studio_voices"

def _job_key(job_id: str) -> str:
    """Session-results key one Audio Studio job is stored under -- wiped
    with the rest of the product's session on page exit (mirrors Image
    Studio's / Text Hub's own `_job_key`)."""
    return f"audio_studio_job:{job_id}"


# ===========================================================================
# Shared helpers: audio decoding, upload-size guard, simulated progress
# ===========================================================================


def _decode_audio(
    data_url: str, *, field: str = "audio", allow_video: bool = False
) -> tuple[bytes, str]:
    """Decode a base64 `data:audio/...` URL, raising a clean 422 for a
    malformed URL -- the same contract `audio_io` defines, so a broken
    recording/upload never reaches a background job. `allow_video=True`
    (Transcribe only, Task 5.3) also accepts `data:video/...` -- its audio
    track is transcribed directly, no separate extraction step needed."""
    try:
        if allow_video:
            return audio_io.data_url_to_media_bytes(data_url)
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


def _decode_and_check(
    data_url: str, *, field: str = "audio", allow_video: bool = False
) -> tuple[bytes, str]:
    data, mime = _decode_audio(data_url, field=field, allow_video=allow_video)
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
    survive a restart either (in-memory only). Exception: voice-TRAINING jobs
    (Task 5.4) also live in `voice_convert`'s registry, so a long-running run
    stays pollable after a wipe dropped it from the session (the run itself is
    never killed by leaving the page)."""
    job = session.get_store().get_result(PRODUCT_ID, _job_key(job_id))
    if not isinstance(job, jobs.AudioJob):
        job = vc_engine.get_training_job(job_id)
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


def _store_cloned_voice(
    store: session.SessionStore, name: str, data: bytes, mime: str
) -> VoiceInfo:
    """Build + persist one cloned voice in the session library (the reference
    clip is stored verbatim as a data URL; XTTS-v2 computes its speaker latents
    from that clip at synthesis time -- so cloning is a lightweight save, no
    model load). Shared by `/clone` (record/upload) and `/voices/import`
    (re-uploading an exported voice file)."""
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


@router.post("/clone", response_model=VoiceInfo)
def clone_voice(payload: CloneRequest) -> VoiceInfo:
    """Save a ~6s reference clip (recorded or uploaded) into the session's
    voice library under `name`, ready for XTTS-v2 zero-shot cloning on any
    Text->Speech call. Synchronous (not a job) and loads NO model -- it is a
    save action; the clone is realized at synthesis time when XTTS derives its
    speaker latents from this clip (so the VRAM meter stays flat here)."""
    name = payload.name.strip()
    if not name:
        raise HTTPException(status_code=422, detail="name must not be empty")
    data, mime = _decode_and_check(payload.audio)
    return _store_cloned_voice(session.get_store(), name, data, mime)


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


# --- "Save voice to disk" export / import ----------------------------------
# The session voice library is wiped on exit (Task 5.2 requirement 3), so a
# cloned voice would be lost on restart. Export bundles a voice into a small
# self-contained `.oaivoice.json` file (name + the reference clip inline) the
# user downloads and keeps; re-uploading it via import re-creates the voice in
# a later session -- "reused across restarts by re-uploading". No on-disk
# server footprint: the bundle travels as a data URL like everything else.

_VOICE_BUNDLE_MAGIC = "offline_ai_voice"


class VoiceExportResponse(BaseModel):
    filename: str
    mime: str
    data_url: str  # the .oaivoice.json bundle as a base64 data: URL to download


class VoiceImportRequest(BaseModel):
    # The exported bundle -- accepted either as a `data:` URL (what the file
    # dropzone produces via FileReader) or as raw JSON text.
    bundle: str


@router.post("/voices/{voice_id}/export", response_model=VoiceExportResponse)
def export_voice(voice_id: str) -> VoiceExportResponse:
    """Export one saved cloned voice as a downloadable `.oaivoice.json` bundle
    (its name + reference clip), so it survives a restart via re-import."""
    store = session.get_store()
    for voice in _get_saved_voices(store):
        if voice["id"] == voice_id and voice.get("kind") == "cloned":
            bundle = {
                _VOICE_BUNDLE_MAGIC: 1,
                "name": voice["name"],
                "engine": "xtts-v2",
                "duration_s": voice.get("duration_s"),
                "reference": voice.get("preview_data_url"),
            }
            raw = json.dumps(bundle).encode("utf-8")
            data_url = "data:application/json;base64," + base64.b64encode(raw).decode("ascii")
            safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", voice["name"]).strip("_") or "voice"
            log.info("audio_studio: exported voice '%s' (%s)", voice["name"], voice_id)
            return VoiceExportResponse(
                filename=f"{safe}.oaivoice.json", mime="application/json", data_url=data_url
            )
    raise HTTPException(status_code=404, detail=f"unknown cloned voice '{voice_id}'")


def _decode_bundle_text(bundle: str) -> str:
    """Return the JSON text of an uploaded bundle, whether it arrived as a
    `data:` URL (base64 or percent-encoded) or as raw JSON."""
    raw = (bundle or "").strip()
    if not raw.startswith("data:"):
        return raw
    try:
        header, payload = raw.split(",", 1)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="malformed voice bundle data URL") from exc
    try:
        if ";base64" in header:
            return base64.b64decode(payload).decode("utf-8")
        return unquote(payload)
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=422, detail=f"unreadable voice bundle: {exc}") from exc


@router.post("/voices/import", response_model=VoiceInfo)
def import_voice(payload: VoiceImportRequest) -> VoiceInfo:
    """Re-create a cloned voice from a previously exported `.oaivoice.json`
    bundle -- the "reused across restarts by re-uploading" path."""
    try:
        bundle = json.loads(_decode_bundle_text(payload.bundle))
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail=f"voice bundle is not valid JSON: {exc}") from exc
    if not isinstance(bundle, dict) or _VOICE_BUNDLE_MAGIC not in bundle:
        raise HTTPException(
            status_code=422,
            detail="not an OFFLINE AI voice bundle (missing marker) -- upload a "
            "file exported from Clone Voice",
        )
    name = str(bundle.get("name") or "Imported voice").strip() or "Imported voice"
    reference = bundle.get("reference")
    if not reference:
        raise HTTPException(status_code=422, detail="voice bundle has no reference clip")
    data, mime = _decode_and_check(reference, field="reference")
    voice = _store_cloned_voice(session.get_store(), name, data, mime)
    log.info("audio_studio: imported voice '%s' (%s)", name, voice.id)
    return voice


# ===========================================================================
# Text -> Speech (Task 5.2 wires the real XTTS-v2 synthesize())
# ===========================================================================


class TTSRequest(BaseModel):
    """`01_PROJECT_DESIGN.md` §5.4: "Models load on submit."
    `speaker` is a voice id from `GET /voices` (a builtin id OR a
    previously-cloned voice's id); omitted/blank means "default".
    `engine` picks the voice engine -- "xtts" (default) or the optional
    "higgs" pack (rejected with a 422 unless enabled + present)."""

    text: str
    language: str = config.AUDIO_STUDIO_DEFAULT_LANGUAGE
    speaker: Optional[str] = None
    engine: str = config.AUDIO_STUDIO_TTS_ENGINE_XTTS


class TTSEngineInfo(BaseModel):
    id: str
    label: str
    available: bool
    default: bool


class TTSEnginesResponse(BaseModel):
    engines: List[TTSEngineInfo]


@router.get("/tts_engines", response_model=TTSEnginesResponse)
def list_tts_engines() -> TTSEnginesResponse:
    """The Text->Speech engine picker's options. XTTS-v2 is always available;
    Higgs Audio v2 is available only when its flag is on AND weights are
    present (`tts.higgs_available()`). Pure data -- loads no model."""
    return TTSEnginesResponse(
        engines=[
            TTSEngineInfo(
                id=config.AUDIO_STUDIO_TTS_ENGINE_XTTS,
                label="XTTS-v2",
                available=True,
                default=True,
            ),
            TTSEngineInfo(
                id=config.AUDIO_STUDIO_TTS_ENGINE_HIGGS,
                label="Higgs Audio v2 (emotional)",
                available=tts_engine.higgs_available(),
                default=False,
            ),
        ]
    )


def _touch_tts_idle() -> None:
    """Re-touch the TTS service idle window so a long multi-chunk narration
    can't have the ~5-min service window expire mid-job (mirrors image_3d)."""
    idle_policy.get_policy().touch(PRODUCT_ID, feature=config.AUDIO_STUDIO_TTS_FEATURE)


def _tts_results_dir(job_id: str) -> Path:
    """Per-job output dir under the session temp folder (wiped on product exit)."""
    directory = session.get_store().temp_dir(PRODUCT_ID) / "tts" / job_id
    directory.mkdir(parents=True, exist_ok=True)
    return directory


# mime -> file extension, shared by every place Audio Studio writes a
# decoded clip to disk under a real-looking name: TTS's cloned-voice
# reference clip below, and Transcribe's uploaded file (Task 5.3, which also
# adds video containers -- its audio track is transcribed directly).
_MEDIA_EXT_BY_MIME = {
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/webm": ".webm",
    "audio/ogg": ".ogg",
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/flac": ".flac",
    "video/mp4": ".mp4",
    "video/webm": ".webm",
    "video/quicktime": ".mov",
    "video/x-matroska": ".mkv",
    "video/x-msvideo": ".avi",
}


def _media_ext(mime: str) -> str:
    base = (mime or "").split(";", 1)[0].strip().lower()
    return _MEDIA_EXT_BY_MIME.get(base, ".bin")


def _resolve_speaker(
    store: session.SessionStore, speaker_id: str, out_dir: Path
) -> Tuple[Optional[Path], Optional[str], str, bool]:
    """Map a `GET /voices` speaker id to `(speaker_wav, builtin_speaker, label,
    cloned)` for `tts.render`. A saved cloned-voice id -> its stored reference
    clip written into `out_dir` (real XTTS clones from it); "default"/unknown
    -> the built-in narrator."""
    sid = (speaker_id or "default").strip() or "default"
    if sid != "default":
        for voice in _get_saved_voices(store):
            if voice["id"] == sid and voice.get("kind") == "cloned":
                ref_url = voice.get("preview_data_url")
                if not ref_url:
                    break
                data, mime = audio_io.data_url_to_audio_bytes(ref_url)
                ref_path = out_dir / f"reference{_media_ext(mime)}"
                ref_path.write_bytes(data)
                return ref_path, None, voice.get("name", sid), True
    # "default" or an unknown/stale id -> the built-in narrator.
    return None, None, "default", False


def _run_tts_job(
    job: jobs.AudioJob, *, text: str, language: str, engine: str, speaker_id: str
) -> None:
    """Background worker: resolve the speaker, run XTTS/Higgs through the
    engine (which chunks at sentence boundaries and concatenates), and carry
    the resulting WAV on the job. The engine model was already acquired in the
    request handler (service policy), so this only renders."""
    manager = model_manager.get_manager()
    out_dir = _tts_results_dir(job.id)
    job.mark_running(phase=f"Synthesizing speech ({language})…")
    store = session.get_store()
    speaker_wav, builtin_speaker, label, cloned = _resolve_speaker(store, speaker_id, out_dir)

    def on_progress(fraction: float, phase: str) -> None:
        job.update(progress=max(0.0, min(1.0, fraction)), phase=phase)
        _touch_tts_idle()

    try:
        result = tts_engine.render(
            engine,
            text,
            language,
            speaker_wav=speaker_wav,
            builtin_speaker=builtin_speaker,
            out_path=out_dir / "speech.wav",
            on_progress=on_progress,
            speaker_label=label,
            cloned=cloned,
        )
    except tts_engine.TTSError as exc:
        log.warning("audio_studio tts job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    wav_bytes = result.wav_path.read_bytes()
    audio = jobs.AudioResult(
        filename=f"tts_{job.id}.wav",
        mime="audio/wav",
        data_url=audio_io.audio_bytes_to_data_url(wav_bytes, "audio/wav"),
        duration_s=result.duration_s,
    )
    job.update_meta(
        engine=result.engine,
        backend=result.backend,
        cloned=result.cloned,
        speaker_label=result.speaker_label,
        n_chunks=result.n_chunks,
        sample_rate=result.sample_rate,
        est_vram_gb=manager.estimated_vram_gb(),
        loaded_models=list(manager.status()["loaded_models"]),
    )
    voice_note = f"cloned '{result.speaker_label}'" if result.cloned else "default voice"
    job.complete(
        audio=audio,
        phase=(
            f"Done — {result.duration_s:.1f}s, {result.n_chunks} chunk(s) "
            f"({language}, {result.engine}, {voice_note})"
        ),
    )
    log.info(
        "audio_studio tts job %s: complete (%s/%s, %s, %d chunk(s), %.2fs, est VRAM %.2fGB)",
        job.id, result.engine, result.backend, language, result.n_chunks,
        result.duration_s, manager.estimated_vram_gb(),
    )


@router.post("/tts", response_model=JobResponse)
def tts(payload: TTSRequest) -> JobResponse:
    """Text->Speech via XTTS-v2 (or the optional Higgs pack), all 7 languages,
    with a built-in or cloned voice. Loads the engine on submit (service
    policy; the Model Manager swaps any other TTS engine out first so the two
    never co-reside), then renders in a background job -- long text is chunked
    at sentence boundaries and concatenated inside the engine."""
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
    engine = (payload.engine or config.AUDIO_STUDIO_TTS_ENGINE_XTTS).strip().lower()
    if engine not in (
        config.AUDIO_STUDIO_TTS_ENGINE_XTTS,
        config.AUDIO_STUDIO_TTS_ENGINE_HIGGS,
    ):
        raise HTTPException(
            status_code=422,
            detail=(
                f"unknown engine '{engine}' -- must be "
                f"'{config.AUDIO_STUDIO_TTS_ENGINE_XTTS}' or "
                f"'{config.AUDIO_STUDIO_TTS_ENGINE_HIGGS}'"
            ),
        )
    speaker = (payload.speaker or "default").strip() or "default"

    # Service policy (mirrors image_3d): register the feature, touch the idle
    # window, and lazy-load the engine through the Model Manager BEFORE the
    # background job -- so a Higgs-unavailable request 422s and a real load
    # failure 503s here, before the job starts. The engine swap (XTTS<->Higgs,
    # never co-resident) happens inside acquire_engine.
    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, config.AUDIO_STUDIO_TTS_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=config.AUDIO_STUDIO_TTS_FEATURE)
    manager = model_manager.get_manager()
    try:
        tts_engine.acquire_engine(manager, engine, PRODUCT_ID)
    except tts_engine.HiggsUnavailableError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except tts_engine.TTSError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    job = _start_job(
        "tts",
        {"language": payload.language, "speaker": speaker, "engine": engine, "chars": len(text)},
        runner=lambda j: _run_tts_job(
            j, text=text, language=payload.language, engine=engine, speaker_id=speaker
        ),
    )
    return _to_response(job)


# ===========================================================================
# Transcribe (Task 5.3: real faster-whisper large-v3, reusing the Phase-0
# Knowledge-Base whisper loader/registration -- backend/products/audio_studio/
# stt.py owns the engine + the SRT/TXT export; this only wires the tab's job
# and wire shapes, mirroring Text->Speech's tts.py split).
# ===========================================================================


class TranscribeRequest(BaseModel):
    """`audio` is a base64 `data:audio/...` OR `data:video/...` URL (a video
    upload's audio track is transcribed directly -- §5.2 "video -- extract
    audio track") or a mic recording. `language_hint` is one of
    `config.AUDIO_STUDIO_LANGUAGES` (the same set Text->Speech's picker
    shows); omitted/blank auto-detects."""

    audio: str
    language_hint: Optional[str] = None


def _touch_stt_idle() -> None:
    """Re-touch the STT service idle window so a long transcription can't
    have the ~5-min service window expire mid-job (mirrors `_touch_tts_idle`)."""
    idle_policy.get_policy().touch(PRODUCT_ID, feature=config.AUDIO_STUDIO_STT_FEATURE)


def _stt_upload_path(job_id: str, mime: str) -> Path:
    """Per-job upload path under the session temp folder (wiped on product
    exit) -- whisper (mock or real) reads from a real file path, exactly
    like the Knowledge Base's own ingestors."""
    directory = session.get_store().temp_dir(PRODUCT_ID) / "stt" / job_id
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"upload{_media_ext(mime)}"


def _run_transcribe_job(
    job: jobs.AudioJob, *, data: bytes, mime: str, language_hint: Optional[str]
) -> None:
    """Background worker: write the decoded upload to a real file (whisper --
    mock or real -- reads from a path), transcribe via `stt.render` (the
    engine was already acquired in the request handler), and carry the
    resulting transcript + export strings on the job."""
    job.mark_running(phase="Loading whisper…")
    upload_path = _stt_upload_path(job.id, mime)
    upload_path.write_bytes(data)

    def on_progress(fraction: float, phase: str) -> None:
        job.update(progress=max(0.0, min(1.0, fraction)), phase=phase)
        _touch_stt_idle()

    try:
        result = stt_engine.render(upload_path, language=language_hint, on_progress=on_progress)
    except stt_engine.STTError as exc:
        log.warning("audio_studio stt job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    segments = [
        jobs.TranscriptSegment(index=s.index, start=s.start, end=s.end, text=s.text)
        for s in result.segments
    ]
    transcript = jobs.TranscriptResult(
        text=result.text, language=result.language, segments=segments,
        srt=result.srt, txt=result.txt,
    )
    manager = model_manager.get_manager()
    job.update_meta(
        language=result.language,
        language_probability=round(result.language_probability, 4),
        backend=result.backend,
        model=result.model,
        duration_s=round(result.duration_s, 2),
        n_segments=len(segments),
        est_vram_gb=manager.estimated_vram_gb(),
        loaded_models=list(manager.status()["loaded_models"]),
    )
    job.complete(
        transcript=transcript,
        phase=f"Done — {len(segments)} segment(s) ({result.language}, {result.backend})",
    )
    log.info(
        "audio_studio stt job %s: complete (%s/%s, %s, %d segment(s), %.2fs, est VRAM %.2fGB)",
        job.id, result.backend, result.model, result.language, len(segments),
        result.duration_s, manager.estimated_vram_gb(),
    )


@router.post("/transcribe", response_model=JobResponse)
def transcribe(payload: TranscribeRequest) -> JobResponse:
    """Transcribe an audio or video upload / mic recording via faster-whisper
    large-v3, reusing the Phase-0 Knowledge-Base whisper integration (same
    model instance, same Model-Manager registration). Loads the engine on
    submit (service policy) before the background job starts, so a real load
    failure 503s here instead of inside the job."""
    data, mime = _decode_and_check(payload.audio, allow_video=True)
    language_hint = (payload.language_hint or "").strip().lower() or None
    if language_hint is not None and language_hint not in config.AUDIO_STUDIO_LANGUAGES:
        raise HTTPException(
            status_code=422,
            detail=(
                f"unknown language hint '{language_hint}' -- must be one of "
                f"{sorted(config.AUDIO_STUDIO_LANGUAGES)}, or omitted to auto-detect"
            ),
        )

    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, config.AUDIO_STUDIO_STT_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=config.AUDIO_STUDIO_STT_FEATURE)
    manager = model_manager.get_manager()
    try:
        stt_engine.acquire(manager, PRODUCT_ID)
    except stt_engine.STTError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    job = _start_job(
        "transcribe",
        {"language_hint": language_hint},
        runner=lambda j: _run_transcribe_job(j, data=data, mime=mime, language_hint=language_hint),
    )
    return _to_response(job)


# ===========================================================================
# Convert Voice -- conversion + train-a-voice (Task 5.4: REAL RVC via
# backend/products/audio_studio/voice_convert.py -- the Speech/Singing toggle,
# the shared voice-model library, and the exclusive-GPU training job).
# ===========================================================================


class VoiceModelInfo(BaseModel):
    """One entry in the shared voice-model library (bundled/pretrained,
    imported, or this trainer's output). `download_url` is present for every
    listed model; `index_download_url` only when a retrieval `.index` exists."""

    id: str
    label: str
    mode: Optional[str] = None
    source: Optional[str] = None
    sample_rate: Optional[str] = None
    has_index: bool = False
    size_bytes: Optional[int] = None
    download_url: str
    index_download_url: Optional[str] = None


class VoiceModelListResponse(BaseModel):
    voice_models: List[VoiceModelInfo]


def _voice_model_info(entry: Dict[str, Any]) -> VoiceModelInfo:
    model_id = entry["id"]
    return VoiceModelInfo(
        id=model_id,
        label=entry.get("label") or model_id,
        mode=entry.get("mode"),
        source=entry.get("source"),
        sample_rate=entry.get("sample_rate"),
        has_index=bool(entry.get("has_index")),
        size_bytes=entry.get("size_bytes"),
        download_url=f"/api/audio_studio/voice_model/{model_id}/download",
        index_download_url=(
            f"/api/audio_studio/voice_model/{model_id}/index/download"
            if entry.get("has_index") else None
        ),
    )


@router.get("/voice_models", response_model=VoiceModelListResponse)
def list_voice_models() -> VoiceModelListResponse:
    """The shared RVC voice-model library for the Convert Voice picker
    (`voice_convert.list_voice_models`) -- bundled/pretrained models,
    user-imported ones, and trained ones, newest first. Pure data -- loads no
    model. Starts empty (mirrors Image Studio's `loras/`): the frontend shows
    an empty-state hint until a voice is imported or trained."""
    return VoiceModelListResponse(
        voice_models=[_voice_model_info(m) for m in vc_engine.list_voice_models()]
    )


# --- Voice-model import (the "user-imported models" half of the library) ----
# Mirrors Audio Studio's "everything travels as an inline data URL" convention
# (no separate upload/file-serving route): the `.pth` (+ optional `.index`)
# arrive as base64 `data:` URLs in the JSON body. The primary path for LARGE
# pretrained models is the documented filesystem drop (docs/RVC_SETUP.md); this
# is the browser convenience path, capped at
# AUDIO_STUDIO_VOICE_MODEL_MAX_UPLOAD_MB.


class VoiceModelImportRequest(BaseModel):
    name: str
    pth: str                       # base64 data: URL of the .pth (any mime)
    index: Optional[str] = None    # optional base64 data: URL of the .index
    mode: Optional[Literal["speech", "singing"]] = None


def _decode_any_data_url(url: str, *, field: str) -> bytes:
    """Decode a base64 `data:<anything>;base64,...` URL to raw bytes (the
    voice-model files are application/octet-stream, not audio, so `audio_io`'s
    audio-only codec doesn't apply). A malformed URL is a clean 422."""
    raw = (url or "").strip()
    if not raw.startswith("data:") or ";base64," not in raw:
        raise HTTPException(
            status_code=422,
            detail=f"{field}: expected a base64 'data:...;base64,...' URL",
        )
    try:
        return base64.b64decode(raw.split(";base64,", 1)[1])
    except (ValueError, IndexError) as exc:
        raise HTTPException(status_code=422, detail=f"{field}: invalid base64 ({exc})") from exc


@router.post("/voice_models/import", response_model=VoiceModelInfo)
def import_voice_model(payload: VoiceModelImportRequest) -> VoiceModelInfo:
    """Import an external RVC voice model (`.pth` + optional `.index`) into the
    shared library -- validated (a torch-`.pth` header sniff + a size cap) and
    published exactly like a trained one: immediately visible in
    `GET /voice_models`, the Convert picker, and the download endpoints.
    Synchronous -- a validated file write, no Model Manager touchpoint, no
    job."""
    name = payload.name.strip()
    if not name:
        raise HTTPException(status_code=422, detail="name must not be empty")
    pth_bytes = _decode_any_data_url(payload.pth, field="pth")
    index_bytes = _decode_any_data_url(payload.index, field="index") if payload.index else None
    try:
        entry = vc_engine.publish_uploaded_voice_model(
            pth_bytes,
            name=name,
            index_bytes=index_bytes,
            mode=payload.mode,
            max_bytes=config.AUDIO_STUDIO_VOICE_MODEL_MAX_UPLOAD_MB * 1024 * 1024,
        )
    except vc_engine.VoiceModelTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except vc_engine.InvalidVoiceModelFileError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _voice_model_info(entry)


@router.get("/voice_model/{model_id}/download")
def download_voice_model(model_id: str) -> FileResponse:
    """Download a stored voice model's `.pth` (the §5.4 "downloadable voice
    model"). Served STRICTLY from inside the shared library -- the id is a
    plain validated stem, never a path."""
    try:
        path = vc_engine.voice_model_path(model_id)
    except vc_engine.UnknownVoiceModelError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(path, media_type="application/octet-stream", filename=path.name)


@router.get("/voice_model/{model_id}/index/download")
def download_voice_model_index(model_id: str) -> FileResponse:
    """Download a stored voice model's FAISS `.index` (present for trained
    models and imports that shipped one). 404 when the model has no index."""
    path = vc_engine.voice_model_index_path(model_id)
    if path is None:
        raise HTTPException(
            status_code=404,
            detail=f"voice model '{model_id}' has no retrieval index",
        )
    return FileResponse(path, media_type="application/octet-stream", filename=path.name)


# --- Conversion (the Speech/Singing toggle, REAL RVC) -----------------------


class ConvertRequest(BaseModel):
    """`01_PROJECT_DESIGN.md` §5.4 "Speech / Singing toggle". `voice_model_id`
    is a `GET /voice_models` id (the target voice); omitted/blank uses the
    newest model in the library. `mode` selects the pitch-extraction profile
    (RMVPE for both; singing uses a tuned higher index rate). `transpose`
    (semitones) and `index_rate` override the profile defaults per call."""

    mode: Literal["speech", "singing"] = "speech"
    audio: str
    voice_model_id: Optional[str] = None
    transpose: int = 0
    index_rate: Optional[float] = None


def _touch_convert_idle() -> None:
    """Re-touch the Convert service idle window so a long conversion can't have
    the ~5-min service window expire mid-job (mirrors `_touch_tts_idle`)."""
    idle_policy.get_policy().touch(PRODUCT_ID, feature=config.AUDIO_STUDIO_CONVERT_FEATURE)


def _convert_results_dir(job_id: str) -> Path:
    """Per-job source+output dir under the session temp folder (wiped on
    product exit) -- RVC (mock or real) reads/writes real file paths."""
    directory = session.get_store().temp_dir(PRODUCT_ID) / "convert" / job_id
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _run_convert_job(
    job: jobs.AudioJob, *, data: bytes, mime: str, mode: str, model_id: str,
    transpose: int, index_rate: Optional[float],
) -> None:
    """Background worker: write the decoded source clip to a real file, run RVC
    conversion (the engine was already acquired in the request handler), and
    carry the resulting WAV on the job."""
    out_dir = _convert_results_dir(job.id)
    source_path = out_dir / f"source{_media_ext(mime)}"
    source_path.write_bytes(data)
    job.mark_running(phase=f"Converting voice ({mode})…")

    def on_progress(fraction: float, phase: str) -> None:
        job.update(progress=max(0.0, min(1.0, fraction)), phase=phase)
        _touch_convert_idle()

    try:
        result = vc_engine.convert(
            source_path,
            mode=mode,
            model_id=model_id,
            transpose=transpose,
            index_rate=index_rate,
            out_path=out_dir / "converted.wav",
            on_progress=on_progress,
        )
    except vc_engine.VoiceConvertError as exc:
        log.warning("audio_studio convert job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    wav_bytes = result.wav_path.read_bytes()
    audio = jobs.AudioResult(
        filename=f"convert_{job.id}.wav",
        mime="audio/wav",
        data_url=audio_io.audio_bytes_to_data_url(wav_bytes, "audio/wav"),
        duration_s=result.duration_s,
    )
    manager = model_manager.get_manager()
    job.update_meta(
        sub_mode=result.profile.mode,
        backend=result.backend,
        voice_model_id=result.voice_model_id,
        voice_model_label=result.voice_model_label,
        has_index=result.has_index,
        f0_method=result.profile.f0_method,
        transpose=result.profile.transpose,
        index_rate=result.profile.index_rate,
        sample_rate=result.sample_rate,
        est_vram_gb=manager.estimated_vram_gb(),
        loaded_models=list(manager.status()["loaded_models"]),
    )
    job.complete(
        audio=audio,
        phase=(
            f"Done — {result.profile.mode} conversion to '{result.voice_model_label}' "
            f"({result.profile.f0_method}, index {result.profile.index_rate:.2f}, "
            f"transpose {result.profile.transpose:+d})"
        ),
    )
    log.info(
        "audio_studio convert job %s: complete (%s, model=%s, mode=%s, %.2fs, est VRAM %.2fGB)",
        job.id, result.backend, result.voice_model_id, result.profile.mode,
        result.duration_s, manager.estimated_vram_gb(),
    )


@router.post("/convert", response_model=JobResponse)
def convert(payload: ConvertRequest) -> JobResponse:
    """Convert a recording/upload to a target voice via RVC. The Speech/Singing
    toggle switches the pitch-extraction profile (RMVPE for both; singing uses a
    tuned higher index rate -- the risk register). Loads the RVC engine on
    submit (service policy, ~4GB) BEFORE the background job, so a
    no-voice-model 422 or a real load failure 503s here, not inside the job."""
    data, mime = _decode_and_check(payload.audio)
    # Resolve the target voice model up front -- an empty library / unknown id
    # fails cleanly here, before any model loads.
    try:
        model_id = vc_engine.resolve_voice_model(payload.voice_model_id)
    except vc_engine.NoVoiceModelError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except vc_engine.UnknownVoiceModelError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    transpose = max(
        config.AUDIO_STUDIO_CONVERT_MIN_TRANSPOSE,
        min(config.AUDIO_STUDIO_CONVERT_MAX_TRANSPOSE, payload.transpose),
    )
    index_rate = None if payload.index_rate is None else max(0.0, min(1.0, payload.index_rate))

    # Service policy (mirrors Text->Speech): register the feature, touch the
    # idle window, and lazy-load the RVC engine through the Model Manager before
    # the job. Blocked by an in-progress EXCLUSIVE training run -> readable 503.
    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, config.AUDIO_STUDIO_CONVERT_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=config.AUDIO_STUDIO_CONVERT_FEATURE)
    manager = model_manager.get_manager()
    try:
        vc_engine.acquire_conversion(manager, PRODUCT_ID)
    except model_manager.ExclusiveGpuLockError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except vc_engine.VoiceConvertError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    job = _start_job(
        "convert",
        {"sub_mode": payload.mode, "voice_model_id": model_id, "transpose": transpose},
        runner=lambda j: _run_convert_job(
            j, data=data, mime=mime, mode=payload.mode, model_id=model_id,
            transpose=transpose, index_rate=index_rate,
        ),
    )
    return _to_response(job)


# --- train-a-voice (the exclusive-GPU RVC training job, FluxGym pattern) -----


class ConvertTrainRequest(BaseModel):
    """`01_PROJECT_DESIGN.md` §5.4 "train-a-voice (downloadable voice model)".
    `dataset` is 10+ min of clean audio (recommended) as base64 `data:audio/...`
    URLs; `mode` records the voice's intended use (speech/singing) on the
    produced model."""

    name: str
    dataset: List[str] = Field(default_factory=list)
    mode: Literal["speech", "singing"] = "speech"


@router.post("/convert/train", response_model=JobResponse)
def convert_train(payload: ConvertTrainRequest) -> JobResponse:
    """Start the RVC train-a-voice run -- a LONG-RUNNING EXCLUSIVE-GPU job (the
    FluxGym trainer pattern, `01_SANDBOX_WORKFLOW.md` §5): acquires the
    `voice_train` row EXCLUSIVELY (nothing else can load until it ends), runs
    RVC's preprocess -> extract -> train -> index pipeline as subprocess step(s)
    whose stdout streams epoch/loss into the pollable job, and publishes a
    downloadable `.pth` + `.index` to the library. Leaving the page does NOT
    stop it (the run lives in `voice_convert`'s registry)."""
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
    clips: List[Tuple[bytes, str]] = []
    for i, url in enumerate(files):
        data, mime = _decode_and_check(url, field=f"dataset[{i}]")
        clips.append((data, mime))

    job = jobs.new_job("convert_train", product_id=PRODUCT_ID, meta={"name": name, "loss_history": []})
    # One run at a time -- create_run is the atomic check (409 on a second).
    try:
        run = vc_engine.create_run(job, name=name, mode=payload.mode, clips=clips)
    except vc_engine.TrainingBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    # The exclusive-GPU acquisition (§5.4: train-a-voice needs the whole card).
    # One-product-at-a-time unloads whatever was resident FIRST; then the lock
    # refuses every other product. A preflight failure (RVC missing in real
    # mode) surfaces as a clean 503 before the job starts.
    manager = model_manager.get_manager()
    vc_engine.register_train_with_manager(manager)
    try:
        manager.acquire(
            config.AUDIO_STUDIO_TRAIN_PRODUCT_ID,
            [config.AUDIO_STUDIO_TRAIN_KEY],
            exclusive=True,
        )
    except model_manager.ExclusiveGpuLockError as exc:
        job.cancel()
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except vc_engine.TrainingError as exc:
        job.cancel()
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    job.mark_running(phase="GPU reserved — preparing the training run…")
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)
    jobs.run_in_thread(job, lambda: vc_engine.run_training(run))
    log.info(
        "audio_studio: started 'convert_train' job %s ('%s', %d clip(s), mode=%s, "
        "exclusive lock held by '%s')",
        job.id, name, len(clips), payload.mode, config.AUDIO_STUDIO_TRAIN_PRODUCT_ID,
    )
    return _to_response(job)


class ConvertTrainStatusResponse(BaseModel):
    """`GET /convert/train/status`: whether a run is live, plus the active or
    most recent run's job -- lets a reopened page re-attach to a long-running
    run after the session wipe dropped it from the normal poll store."""

    active: bool
    job: Optional[JobResponse] = None


@router.get("/convert/train/status", response_model=ConvertTrainStatusResponse)
def convert_train_status() -> ConvertTrainStatusResponse:
    run = vc_engine.current_run()
    if run is None:
        return ConvertTrainStatusResponse(active=False, job=None)
    return ConvertTrainStatusResponse(active=not run.job.is_terminal, job=_to_response(run.job))


class ConvertTrainCancelRequest(BaseModel):
    job_id: Optional[str] = None  # default: the active run


@router.post("/convert/train/cancel", response_model=ConvertTrainStatusResponse)
def convert_train_cancel(payload: ConvertTrainCancelRequest) -> ConvertTrainStatusResponse:
    """Abort the running voice-training job (terminates the trainer subprocess
    and releases the exclusive GPU lock). 404 when nothing is running."""
    if not vc_engine.cancel_training(payload.job_id, reason="cancel endpoint"):
        raise HTTPException(status_code=404, detail="no voice-training run is in progress")
    run = vc_engine.current_run()
    return ConvertTrainStatusResponse(
        active=run is not None and not run.job.is_terminal,
        job=_to_response(run.job) if run else None,
    )


# ===========================================================================
# Make Music (Task 5.5 wires real ACE-Step: text->music, text+lyrics->sung,
# +reference-voice approximate, the "your singing + generated backing" vocal
# mix, and the iterative ops retake / repaint / extend). backend/products/
# audio_studio/music.py owns the engine + the mix DSP; this wires the tab's
# jobs, the session-scoped result registry the iterative ops chain off, and
# the wire shapes -- mirroring Text->Speech's tts.py split and Convert Voice's.
# ===========================================================================


class MusicRequest(BaseModel):
    """`01_PROJECT_DESIGN.md` §5.3's music sentence: text->music (`prompt`
    only), text+lyrics->sung (`lyrics` set, with structure tags like
    [verse]/[chorus]), an optional `reference_audio` (a base64 `data:audio/...`
    URL whose style/voice ACE-Step approximates), `instrumental` to force
    backing-only (also the mix's bed), a `duration` in seconds, and an optional
    `seed` (a random one is assigned + returned when omitted so a later Retake
    genuinely differs)."""

    prompt: str
    lyrics: Optional[str] = None
    duration: float = config.AUDIO_STUDIO_MUSIC_DEFAULT_DURATION_S
    seed: Optional[int] = None
    instrumental: bool = False
    reference_audio: Optional[str] = None


class MusicRetakeRequest(BaseModel):
    """Retake a prior result with a fresh seed (ACE-Step's retake) -- same
    prompt/lyrics/duration, different take. `result_id` is a prior job's id."""

    result_id: str
    seed: Optional[int] = None


class MusicRepaintRequest(BaseModel):
    """Regenerate ONLY the `[start_s, end_s)` range of a prior result
    (ACE-Step's repaint; its edit when `prompt`/`lyrics` change the section),
    keeping the rest. Optional `prompt`/`lyrics` re-word just this pass."""

    result_id: str
    start_s: float
    end_s: float
    seed: Optional[int] = None
    prompt: Optional[str] = None
    lyrics: Optional[str] = None


class MusicExtendRequest(BaseModel):
    """Append more music to a prior result (ACE-Step's extend). `extend_s`
    defaults to the configured amount."""

    result_id: str
    extend_s: float = config.AUDIO_STUDIO_MUSIC_DEFAULT_EXTEND_S
    seed: Optional[int] = None


class MusicMixRequest(BaseModel):
    """The "your own singing + generated backing" flow (§5.3). Provide EITHER a
    `result_id` (mix your vocal over that existing track's audio -- no model
    load, pure DSP) OR a `prompt` (generate a fresh instrumental, then mix).
    `vocal` is a base64 `data:audio/...` URL (a WAV mixes in-sandbox; a
    compressed recording needs ffmpeg -- Phase 8). `offset_s` is where the
    vocal starts over the backing; `vocal_gain_db` trims its level."""

    vocal: str
    result_id: Optional[str] = None
    prompt: Optional[str] = None
    duration: float = config.AUDIO_STUDIO_MUSIC_DEFAULT_DURATION_S
    seed: Optional[int] = None
    offset_s: float = 0.0
    vocal_gain_db: float = config.AUDIO_STUDIO_MUSIC_MIX_DEFAULT_VOCAL_GAIN_DB


class MusicTagsResponse(BaseModel):
    tags: List[str]
    note: str


def _music_result_key(result_id: str) -> str:
    """Session-results key one produced music track is registered under -- the
    iterative ops (retake/repaint/extend) + the mix's 'use current track' bed
    look the prior result up here; wiped with the product's session on page
    exit (so iterative history is ephemeral, like every Audio Studio result)."""
    return f"audio_studio_music_result:{result_id}"


def _music_results_dir(job_id: str) -> Path:
    """Per-job output dir under the session temp folder (wiped on product
    exit) -- ACE-Step (mock or real) + the mix write real WAV files here."""
    directory = session.get_store().temp_dir(PRODUCT_ID) / "music" / job_id
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _touch_music_idle() -> None:
    """Re-touch the Make Music service idle window so a long generation can't
    have the ~5-min service window expire mid-job (mirrors `_touch_tts_idle`)."""
    idle_policy.get_policy().touch(PRODUCT_ID, feature=config.AUDIO_STUDIO_MUSIC_FEATURE)


def _acquire_music_engine() -> model_manager.ModelManager:
    """Service policy (mirrors Text->Speech / Convert Voice): register the
    feature, touch the idle window, and lazy-load ACE-Step through the Model
    Manager BEFORE the background job -- so a real load failure 503s here and
    an in-progress EXCLUSIVE training run 503s here, before the job starts."""
    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, config.AUDIO_STUDIO_MUSIC_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=config.AUDIO_STUDIO_MUSIC_FEATURE)
    manager = model_manager.get_manager()
    try:
        music_engine.acquire(manager, PRODUCT_ID)
    except model_manager.ExclusiveGpuLockError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except music_engine.MusicError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return manager


def _load_music_record(result_id: str) -> Dict[str, Any]:
    """Fetch a prior result's registry record (the iterative ops' source),
    404ing cleanly if it is unknown/expired (the session was wiped)."""
    record = session.get_store().get_result(PRODUCT_ID, _music_result_key(result_id))
    if not isinstance(record, dict):
        raise HTTPException(
            status_code=404,
            detail=(
                f"unknown or expired music result '{result_id}' -- results are "
                f"wiped on leaving Audio Studio; generate a track first"
            ),
        )
    return record


def _store_music_record(job_id: str, result: "music_engine.MusicResult", *, gen_wav_path: Path) -> None:
    """Register a produced track so the iterative ops + mix can find its audio
    and generation spec. `gen_wav_path` is the CLEAN generated audio a later
    repaint/extend reads as its source (for a mix that is the instrumental
    bed, so an op on a mix operates on the backing, not the vocal-laden mix)."""
    session.get_store().record_result(
        PRODUCT_ID,
        _music_result_key(job_id),
        {
            "id": job_id,
            "wav_path": str(result.wav_path),
            "gen_wav_path": str(gen_wav_path),
            "prompt": result.prompt,
            "lyrics": result.lyrics,
            "duration_s": result.duration_s,
            "seed": result.seed,
            "instrumental": result.instrumental,
            "has_lyrics": result.has_lyrics,
            "sample_rate": result.sample_rate,
        },
    )


def _music_audio_result(result: "music_engine.MusicResult", job_id: str) -> jobs.AudioResult:
    wav_bytes = result.wav_path.read_bytes()
    return jobs.AudioResult(
        filename=f"music_{job_id}.wav",
        mime="audio/wav",
        data_url=audio_io.audio_bytes_to_data_url(wav_bytes, "audio/wav"),
        duration_s=result.duration_s,
    )


def _finish_music_job(job: jobs.AudioJob, result: "music_engine.MusicResult", *, gen_wav_path: Path) -> None:
    """Shared completion for every ACE-Step op: register the result, attach the
    audio + meta, and set the done phase (carrying 'instrumental'/'sung' so the
    UI and tests can read the kind)."""
    _store_music_record(job.id, result, gen_wav_path=gen_wav_path)
    manager = model_manager.get_manager()
    kind = "sung" if result.has_lyrics else "instrumental"
    job.update_meta(
        result_id=job.id,
        op=result.op,
        backend=result.backend,
        seed=result.seed,
        has_lyrics=result.has_lyrics,
        instrumental=result.instrumental,
        structure_tags=result.structure_tags,
        reference=result.reference,
        sample_rate=result.sample_rate,
        duration_s=result.duration_s,
        est_vram_gb=manager.estimated_vram_gb(),
        loaded_models=list(manager.status()["loaded_models"]),
    )
    job.complete(
        audio=_music_audio_result(result, job.id),
        phase=f"Done — {result.duration_s:.0f}s {kind} track ({result.op})",
    )
    log.info(
        "audio_studio music job %s: complete (%s/%s, %s, %.2fs, est VRAM %.2fGB)",
        job.id, result.op, result.backend, kind, result.duration_s,
        manager.estimated_vram_gb(),
    )


def _run_music_job(
    job: jobs.AudioJob,
    *,
    request: "music_engine.MusicRequest",
    reference: Optional[Tuple[bytes, str]] = None,
) -> None:
    """Background worker for every ACE-Step op (generate/retake/repaint/
    extend). The engine was acquired in the request handler (service policy),
    so this writes the optional reference clip, renders, and finishes."""
    out_dir = _music_results_dir(job.id)
    job.mark_running(phase="Composing music…")
    if reference is not None:
        rdata, rmime = reference
        ref_path = out_dir / f"reference{_media_ext(rmime)}"
        ref_path.write_bytes(rdata)
        request.reference_audio_path = ref_path

    def on_progress(fraction: float, phase: str) -> None:
        job.update(progress=max(0.0, min(1.0, fraction)), phase=phase)
        _touch_music_idle()

    try:
        result = music_engine.render(request, out_path=out_dir / "track.wav", on_progress=on_progress)
    except music_engine.MusicError as exc:
        log.warning("audio_studio music job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return
    _finish_music_job(job, result, gen_wav_path=result.wav_path)


def _validate_lyrics(lyrics: str) -> None:
    if len(lyrics) > config.AUDIO_STUDIO_MUSIC_MAX_LYRICS_CHARS:
        raise HTTPException(
            status_code=422,
            detail=f"lyrics exceed the {config.AUDIO_STUDIO_MUSIC_MAX_LYRICS_CHARS}-character limit",
        )


@router.get("/music/tags", response_model=MusicTagsResponse)
def music_tags() -> MusicTagsResponse:
    """The lyrics structure tags the editor hints at (§5.3 "lyrics tags") --
    the tab renders these as clickable chips that insert the tag."""
    return MusicTagsResponse(
        tags=list(config.AUDIO_STUDIO_MUSIC_LYRIC_TAGS),
        note="Add these tags in the lyrics to shape the song's sections (optional).",
    )


@router.post("/music", response_model=JobResponse)
def music(payload: MusicRequest) -> JobResponse:
    """Generate music via ACE-Step: text->music, or text+lyrics->sung vocals
    (structure tags shape the singing), with an optional reference clip whose
    style is approximated. Loads ACE-Step on submit (service policy, <4GB)
    BEFORE the background job, then renders."""
    prompt = payload.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=422, detail="prompt must not be empty")
    lyrics = (payload.lyrics or "").strip()
    _validate_lyrics(lyrics)
    duration = music_engine.clamp_duration(payload.duration)
    seed = music_engine.resolve_seed(payload.seed)
    reference: Optional[Tuple[bytes, str]] = None
    if payload.reference_audio:
        reference = _decode_and_check(payload.reference_audio, field="reference_audio")

    _acquire_music_engine()
    request = music_engine.MusicRequest(
        op=music_engine.OP_GENERATE,
        prompt=prompt,
        lyrics=lyrics,
        duration_s=duration,
        seed=seed,
        instrumental=bool(payload.instrumental),
    )
    job = _start_job(
        "music",
        {
            "op": "generate",
            "prompt": prompt,
            "has_lyrics": bool(lyrics) and not payload.instrumental,
            "instrumental": bool(payload.instrumental),
            "duration": duration,
            "seed": seed,
        },
        runner=lambda j: _run_music_job(j, request=request, reference=reference),
    )
    return _to_response(job)


@router.post("/music/retake", response_model=JobResponse)
def music_retake(payload: MusicRetakeRequest) -> JobResponse:
    """Retake a prior result with a fresh seed (same prompt/lyrics/duration)."""
    record = _load_music_record(payload.result_id)
    seed = music_engine.resolve_seed(payload.seed)
    _acquire_music_engine()
    request = music_engine.MusicRequest(
        op=music_engine.OP_RETAKE,
        prompt=record["prompt"],
        lyrics=record["lyrics"],
        duration_s=music_engine.clamp_duration(record["duration_s"]),
        seed=seed,
        instrumental=bool(record["instrumental"]),
        src_wav_path=Path(record["gen_wav_path"]),
        src_duration_s=record["duration_s"],
    )
    job = _start_job(
        "music",
        {"op": "retake", "source_id": payload.result_id, "seed": seed},
        runner=lambda j: _run_music_job(j, request=request),
    )
    return _to_response(job)


@router.post("/music/repaint", response_model=JobResponse)
def music_repaint(payload: MusicRepaintRequest) -> JobResponse:
    """Regenerate just the `[start_s, end_s)` range of a prior result, keeping
    the rest. Optional prompt/lyrics re-word only this section (ACE-Step edit)."""
    record = _load_music_record(payload.result_id)
    src_duration = float(record["duration_s"])
    start = max(0.0, min(src_duration, float(payload.start_s)))
    end = max(0.0, min(src_duration, float(payload.end_s)))
    if end <= start:
        raise HTTPException(
            status_code=422,
            detail=(
                f"repaint range must be a non-empty span inside the track "
                f"(0–{src_duration:.1f}s); got start={start:.1f}s, end={end:.1f}s"
            ),
        )
    new_lyrics = record["lyrics"] if payload.lyrics is None else payload.lyrics.strip()
    _validate_lyrics(new_lyrics or "")
    seed = music_engine.resolve_seed(payload.seed)
    _acquire_music_engine()
    request = music_engine.MusicRequest(
        op=music_engine.OP_REPAINT,
        prompt=(payload.prompt.strip() if payload.prompt else record["prompt"]),
        lyrics=new_lyrics,
        duration_s=music_engine.clamp_duration(src_duration),
        seed=seed,
        instrumental=bool(record["instrumental"]),
        src_wav_path=Path(record["gen_wav_path"]),
        src_duration_s=src_duration,
        repaint_start_s=start,
        repaint_end_s=end,
    )
    job = _start_job(
        "music",
        {"op": "repaint", "source_id": payload.result_id, "start_s": start, "end_s": end, "seed": seed},
        runner=lambda j: _run_music_job(j, request=request),
    )
    return _to_response(job)


@router.post("/music/extend", response_model=JobResponse)
def music_extend(payload: MusicExtendRequest) -> JobResponse:
    """Append more music to a prior result (ACE-Step extend)."""
    record = _load_music_record(payload.result_id)
    src_duration = float(record["duration_s"])
    extend_s = max(
        config.AUDIO_STUDIO_MUSIC_MIN_DURATION_S,
        min(config.AUDIO_STUDIO_MUSIC_MAX_DURATION_S, float(payload.extend_s)),
    )
    seed = music_engine.resolve_seed(payload.seed)
    _acquire_music_engine()
    request = music_engine.MusicRequest(
        op=music_engine.OP_EXTEND,
        prompt=record["prompt"],
        lyrics=record["lyrics"],
        duration_s=music_engine.clamp_duration(src_duration),
        seed=seed,
        instrumental=bool(record["instrumental"]),
        src_wav_path=Path(record["gen_wav_path"]),
        src_duration_s=src_duration,
        extend_s=extend_s,
    )
    job = _start_job(
        "music",
        {"op": "extend", "source_id": payload.result_id, "extend_s": extend_s, "seed": seed},
        runner=lambda j: _run_music_job(j, request=request),
    )
    return _to_response(job)


def _run_music_mix_job(
    job: jobs.AudioJob,
    *,
    vocal: Tuple[bytes, str],
    bed_record: Optional[Dict[str, Any]],
    gen_request: Optional["music_engine.MusicRequest"],
    offset_s: float,
    vocal_gain_db: float,
) -> None:
    """Background worker for the vocal mix. Either mixes over an existing
    result's audio (`bed_record`, pure DSP) or generates a fresh instrumental
    (`gen_request`, engine already acquired) first, then mixes the vocal over
    it via `music.mix`."""
    out_dir = _music_results_dir(job.id)
    job.mark_running(phase="Preparing the mix…")

    def on_progress(fraction: float, phase: str) -> None:
        job.update(progress=max(0.0, min(1.0, fraction)), phase=phase)
        _touch_music_idle()

    if gen_request is not None:
        try:
            instrumental = music_engine.render(
                gen_request,
                out_path=out_dir / "instrumental.wav",
                on_progress=lambda f, p: on_progress(0.5 * f, p),
            )
        except music_engine.MusicError as exc:
            log.warning("audio_studio music mix job %s (gen) failed: %s", job.id, exc)
            job.fail(str(exc))
            return
        bed_bytes = instrumental.wav_path.read_bytes()
        bed_source = "generated"
        gen_wav_path = instrumental.wav_path
        gen_meta = {
            "prompt": instrumental.prompt,
            "lyrics": "",
            "duration_s": instrumental.duration_s,
            "seed": instrumental.seed,
            "sample_rate": instrumental.sample_rate,
        }
    else:
        bed_bytes = Path(bed_record["wav_path"]).read_bytes()
        bed_source = "existing"
        gen_wav_path = Path(bed_record["gen_wav_path"])
        gen_meta = {
            "prompt": bed_record["prompt"],
            "lyrics": bed_record["lyrics"],
            "duration_s": bed_record["duration_s"],
            "seed": bed_record["seed"],
            "sample_rate": bed_record["sample_rate"],
        }

    vdata, vmime = vocal
    try:
        mix_result = music_engine.mix(
            bed_bytes,
            vdata,
            vmime,
            out_path=out_dir / "mix.wav",
            offset_s=offset_s,
            vocal_gain_db=vocal_gain_db,
            bed_source=bed_source,
            on_progress=lambda f, p: on_progress(0.5 + 0.5 * f, p),
        )
    except music_engine.MusicVocalDecodeError as exc:
        log.warning("audio_studio music mix job %s (mix) failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    # Register the mix so the iterative ops can still operate (on the backing).
    session.get_store().record_result(
        PRODUCT_ID,
        _music_result_key(job.id),
        {
            "id": job.id,
            "wav_path": str(mix_result.wav_path),
            "gen_wav_path": str(gen_wav_path),
            "prompt": gen_meta["prompt"],
            "lyrics": "",
            "duration_s": mix_result.duration_s,
            "seed": gen_meta["seed"],
            "instrumental": True,
            "has_lyrics": False,
            "sample_rate": mix_result.sample_rate,
        },
    )
    manager = model_manager.get_manager()
    job.update_meta(
        result_id=job.id,
        op="mix",
        bed_source=bed_source,
        offset_s=mix_result.offset_s,
        vocal_gain_db=mix_result.vocal_gain_db,
        duration_s=mix_result.duration_s,
        sample_rate=mix_result.sample_rate,
        est_vram_gb=manager.estimated_vram_gb(),
        loaded_models=list(manager.status()["loaded_models"]),
    )
    job.complete(
        audio=_music_audio_result_from_mix(mix_result, job.id),
        phase=(
            f"Done — mixed your vocal over the {bed_source} backing "
            f"({mix_result.duration_s:.0f}s, vocal at +{mix_result.offset_s:.1f}s)"
        ),
    )
    log.info(
        "audio_studio music mix job %s: complete (bed=%s, %.2fs, est VRAM %.2fGB)",
        job.id, bed_source, mix_result.duration_s, manager.estimated_vram_gb(),
    )


def _music_audio_result_from_mix(mix_result: "music_engine.MixResult", job_id: str) -> jobs.AudioResult:
    wav_bytes = mix_result.wav_path.read_bytes()
    return jobs.AudioResult(
        filename=f"music_mix_{job_id}.wav",
        mime="audio/wav",
        data_url=audio_io.audio_bytes_to_data_url(wav_bytes, "audio/wav"),
        duration_s=mix_result.duration_s,
    )


@router.post("/music/mix", response_model=JobResponse)
def music_mix(payload: MusicMixRequest) -> JobResponse:
    """Mix a recorded/uploaded vocal over a backing track -- "your own singing
    + generated backing" (§5.3). Either over an EXISTING result (`result_id`,
    pure DSP, no model load) or a FRESH instrumental generated from `prompt`
    (loads ACE-Step). The vocal is loudness-matched and summed at `offset_s`."""
    vocal = _decode_and_check(payload.vocal, field="vocal")
    offset_s = max(0.0, min(config.AUDIO_STUDIO_MUSIC_MIX_MAX_OFFSET_S, payload.offset_s))
    vocal_gain_db = max(
        -config.AUDIO_STUDIO_MUSIC_MIX_MAX_VOCAL_GAIN_DB,
        min(config.AUDIO_STUDIO_MUSIC_MIX_MAX_VOCAL_GAIN_DB, payload.vocal_gain_db),
    )

    bed_record: Optional[Dict[str, Any]] = None
    gen_request: Optional[music_engine.MusicRequest] = None
    meta: Dict[str, Any] = {"op": "mix", "offset_s": offset_s}

    if payload.result_id:
        # Mix over an existing track -- pure DSP, loads NO model.
        bed_record = _load_music_record(payload.result_id)
        meta.update(bed_source="existing", source_id=payload.result_id)
    else:
        # Generate a fresh instrumental from the prompt, then mix -- loads ACE-Step.
        prompt = (payload.prompt or "").strip()
        if not prompt:
            raise HTTPException(
                status_code=422,
                detail="provide a `result_id` to mix over an existing track, or a `prompt` to generate a backing",
            )
        duration = music_engine.clamp_duration(payload.duration)
        seed = music_engine.resolve_seed(payload.seed)
        _acquire_music_engine()
        gen_request = music_engine.MusicRequest(
            op=music_engine.OP_GENERATE,
            prompt=prompt,
            lyrics="",
            duration_s=duration,
            seed=seed,
            instrumental=True,
        )
        meta.update(bed_source="generated", prompt=prompt, duration=duration, seed=seed)

    job = _start_job(
        "music_mix",
        meta,
        runner=lambda j: _run_music_mix_job(
            j, vocal=vocal, bed_record=bed_record, gen_request=gen_request,
            offset_s=offset_s, vocal_gain_db=vocal_gain_db,
        ),
    )
    return _to_response(job)
