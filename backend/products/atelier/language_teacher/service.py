"""service.py -- Language Teacher API router (Task 6.2).

`01_PROJECT_DESIGN.md` §7.2 item 1 + `dev_phases/PHASE_6_ATELIER.md` Task 6.2.
Mounted under `/api/atelier/language_teacher/...` by
`backend/products/atelier/__init__.py`, alongside the picker shell (Task 6.1).
Every model-heavy call runs through the Model Manager under Language Teacher's
OWN product-scope (`config.LANGUAGE_TEACHER_PRODUCT_ID`), one engine at a time
(`lesson_render.acquire_engine`).

Endpoints:

    GET    /config                         languages, levels, honest note (form data)
    GET    /courses                        session course list (summaries)
    POST   /author                         VLM authors a course -> job id (poll)
    GET    /course/{id}                     the full authored/imported course
    DELETE /course/{id}                     drop a course from the session
    GET    /course/{id}/export             download the course as JSON
    POST   /import                          import a course JSON (validated) -> summary
    POST   /lesson_media                    batch flashcards (Flux) -> release -> narrate (XTTS) -> job id
    POST   /speaking                        transcribe (whisper, language-pinned) + word-level feedback
    GET    /job/{id}                        shared poll for author + lesson_media jobs

All courses + jobs live in the ephemeral `SessionStore` under the Language
Teacher product-scope and are wiped on leaving the sub-module (the picker's
switch hook, Task 6.1). Everything a lesson produces travels as an in-memory
base64 `data:` URL -- no separate media-serving route.
"""

from __future__ import annotations

import asyncio
import base64
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend import config, idle_policy, model_manager, session
from backend.products.atelier.language_teacher import course_author as ca
from backend.products.atelier.language_teacher import jobs
from backend.products.atelier.language_teacher import lesson_render, speaking
from backend.products.audio_studio import audio_io
from backend.products.audio_studio import stt as stt_engine

log = logging.getLogger("offline_ai.atelier.language_teacher")

router = APIRouter(prefix="/api/atelier/language_teacher", tags=["atelier_language_teacher"])

PRODUCT_ID = config.LANGUAGE_TEACHER_PRODUCT_ID
FEATURE = "language_teacher"

# Session-results namespace keys (all wiped on leaving the sub-module).
_COURSES_KEY = "language_teacher_courses"  # {course_id: course dict}, insertion-ordered


def _job_key(job_id: str) -> str:
    return f"language_teacher_job:{job_id}"


def _media_cache_key(course_id: str, unit_index: int, lesson_index: int) -> str:
    return f"language_teacher_media:{course_id}:{unit_index}:{lesson_index}"


# ---------------------------------------------------------------------------
# Course store (session-scoped, in-memory)
# ---------------------------------------------------------------------------


def _courses(store: session.SessionStore) -> Dict[str, Any]:
    existing = store.get_result(PRODUCT_ID, _COURSES_KEY)
    if not isinstance(existing, dict):
        existing = {}
        store.record_result(PRODUCT_ID, _COURSES_KEY, existing)
    return existing


def _need_room(store: session.SessionStore) -> None:
    """Refuse another course when the library is full. Asked before the writing starts too:
    a course takes the model up to a minute and a half and was lost afterwards (KI-244)."""
    if len(_courses(store)) >= config.LANGUAGE_TEACHER_MAX_COURSES:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Your course library is full ({config.LANGUAGE_TEACHER_MAX_COURSES} courses). "
                "Delete a course you no longer need, then try again."
            ),
        )


def _store_course(store: session.SessionStore, course: Dict[str, Any]) -> None:
    if course["id"] not in _courses(store):
        _need_room(store)
    _courses(store)[course["id"]] = course


def _get_course_or_404(store: session.SessionStore, course_id: str) -> Dict[str, Any]:
    course = _courses(store).get(course_id)
    if not isinstance(course, dict):
        raise HTTPException(
            status_code=404,
            detail=f"unknown course '{course_id}' (courses are wiped on leaving Language Teacher)",
        )
    return course


# ---------------------------------------------------------------------------
# Idle policy + result dirs
# ---------------------------------------------------------------------------


def _touch_idle() -> None:
    idle_policy.get_policy().touch(PRODUCT_ID, feature=FEATURE)


def _register_idle() -> None:
    idle_policy.get_policy().register_feature(PRODUCT_ID, FEATURE, idle_policy.STYLE_SERVICE)
    _touch_idle()


def _results_dir(sub: str) -> Path:
    directory = session.get_store().temp_dir(PRODUCT_ID) / sub
    directory.mkdir(parents=True, exist_ok=True)
    return directory


# ---------------------------------------------------------------------------
# Job plumbing
# ---------------------------------------------------------------------------


def _start_job(kind: str, meta: Dict[str, Any], worker) -> jobs.LTJob:
    job = jobs.new_job(kind, meta=meta)
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)
    jobs.run_in_thread(job, lambda: worker(job))
    return job


class JobResponse(BaseModel):
    id: str
    kind: str
    status: str
    progress: float
    phase: str
    result: Optional[Dict[str, Any]] = None
    error: str
    meta: Dict[str, Any]


def _to_response(job: jobs.LTJob) -> JobResponse:
    return JobResponse(**job.to_public())


@router.get("/job/{job_id}", response_model=JobResponse)
def get_job(job_id: str) -> JobResponse:
    job = session.get_store().get_result(PRODUCT_ID, _job_key(job_id))
    if not isinstance(job, jobs.LTJob):
        raise HTTPException(
            status_code=404,
            detail=f"unknown or expired job '{job_id}' (jobs are wiped on leaving Language Teacher)",
        )
    return _to_response(job)


# ---------------------------------------------------------------------------
# GET /config -- pure data for the form
# ---------------------------------------------------------------------------


@router.get("/config")
def get_config() -> Dict[str, Any]:
    return {
        "languages": [
            {"code": code, "name": name}
            for code, name in config.LANGUAGE_TEACHER_LANGUAGES.items()
        ],
        "levels": list(config.LANGUAGE_TEACHER_LEVELS),
        "pronunciation_note": config.LANGUAGE_TEACHER_PRONUNCIATION_NOTE,
    }


# ---------------------------------------------------------------------------
# GET /courses  +  GET/DELETE /course/{id}  +  export/import
# ---------------------------------------------------------------------------


@router.get("/courses")
def list_courses() -> Dict[str, Any]:
    courses = _courses(session.get_store())
    return {"courses": [ca.course_summary(c) for c in courses.values()]}


@router.get("/course/{course_id}")
def get_course(course_id: str) -> Dict[str, Any]:
    return _get_course_or_404(session.get_store(), course_id)


@router.delete("/course/{course_id}")
def delete_course(course_id: str) -> Dict[str, Any]:
    courses = _courses(session.get_store())
    if course_id not in courses:
        raise HTTPException(status_code=404, detail=f"unknown course '{course_id}'")
    courses.pop(course_id, None)
    return {"status": "ok", "deleted": course_id}


@router.get("/course/{course_id}/export")
def export_course(course_id: str) -> Dict[str, Any]:
    course = _get_course_or_404(session.get_store(), course_id)
    text = ca.course_to_json(course)
    data_url = "data:application/json;base64," + base64.b64encode(
        text.encode("utf-8")
    ).decode("ascii")
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in (course.get("title") or "course"))[:48]
    return {"filename": f"{safe or 'course'}.oaicourse.json", "data_url": data_url}


class ImportRequest(BaseModel):
    course: Dict[str, Any]


@router.post("/import")
def import_course(payload: ImportRequest) -> Dict[str, Any]:
    _register_idle()
    try:
        course = ca.course_from_json(ca.course_to_json(payload.course))
    except ca.CourseValidationError as exc:
        raise HTTPException(status_code=422, detail={"message": "invalid course", "errors": exc.errors}) from exc
    except ca.CourseAuthoringError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _store_course(session.get_store(), course)
    log.info("language_teacher: imported course '%s' (%s)", course["id"], course.get("title"))
    return {"status": "ok", "summary": ca.course_summary(course)}


# ---------------------------------------------------------------------------
# POST /author -- the VLM authors a course (background job)
# ---------------------------------------------------------------------------


class AuthorRequest(BaseModel):
    language: str
    level: str
    focus: str


def _run_author_job(job: jobs.LTJob, spec: ca.CourseSpec) -> None:
    manager = model_manager.get_manager()
    job.mark_running(phase=f"Authoring {spec.language_name} {spec.level} course…")
    # Lazy-load the VLM on submit (real mode needs it; the mock author ignores
    # it but the acquire demonstrates the lazy-load + product scope).
    lesson_render.acquire_engine(config.LANGUAGE_TEACHER_VLM_KEY, manager=manager)
    _touch_idle()
    author = ca.get_author()
    try:
        course = asyncio.run(author.author(spec, on_phase=lambda phase: job.update(phase=phase)))
    except ca.CourseAuthoringError as exc:
        log.warning("language_teacher author job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return
    try:
        _store_course(session.get_store(), course)
    except HTTPException as exc:
        job.fail(str(exc.detail))
        return
    job.update_meta(
        backend=author.backend,
        est_vram_gb=manager.estimated_vram_gb(),
        loaded_models=list(manager.status()["loaded_models"]),
    )
    job.complete(
        {"course": course, "summary": ca.course_summary(course)},
        phase=f"Authored “{course.get('title')}”",
    )
    log.info(
        "language_teacher author job %s: complete (%s, course '%s', est VRAM %.2fGB)",
        job.id, author.backend, course["id"], manager.estimated_vram_gb(),
    )


@router.post("/author", response_model=JobResponse)
def author(payload: AuthorRequest) -> JobResponse:
    try:
        spec = ca.CourseSpec(
            language=payload.language, level=payload.level, focus=payload.focus
        ).normalized()
    except ca.CourseAuthoringError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _need_room(session.get_store())
    _register_idle()
    job = _start_job(
        "author",
        {"language": spec.language, "level": spec.level, "focus": spec.focus},
        lambda j: _run_author_job(j, spec),
    )
    return _to_response(job)


# ---------------------------------------------------------------------------
# POST /lesson_media -- batch flashcards (Flux) -> release -> narrate (XTTS)
# ---------------------------------------------------------------------------


class LessonMediaRequest(BaseModel):
    course_id: str
    unit_index: int = 0
    lesson_index: int = 0
    force: bool = False  # re-render even if cached


def _run_lesson_media_job(
    job: jobs.LTJob, course: Dict[str, Any], unit_index: int, lesson_index: int, cache_key: str,
    have: Optional[Dict[str, Any]] = None, redo: bool = False,
) -> None:
    manager = model_manager.get_manager()
    job.mark_running(phase="Preparing lesson media…")

    def on_progress(fraction: float, phase: str) -> None:
        job.update(progress=fraction, phase=phase)
        _touch_idle()

    def keep(media: Dict[str, Any]) -> None:
        if job.keep(media):
            session.get_store().record_result(PRODUCT_ID, cache_key, media)

    try:
        media = lesson_render.render_lesson_media(
            course,
            unit_index,
            lesson_index,
            save_dir=_results_dir(f"media/{job.id}"),
            manager=manager,
            on_progress=on_progress,
            have=have,
            redo=redo,
            keep=keep,
        )
    except lesson_render.LessonRenderError as exc:
        log.warning("language_teacher lesson_media job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return
    # Cache in the session so re-opening the lesson does not re-run the engines.
    session.get_store().record_result(PRODUCT_ID, cache_key, media)
    job.update_meta(
        flashcards=len(media["flashcards"]),
        audio=len(media["audio"]),
        est_vram_gb=manager.estimated_vram_gb(),
    )
    job.complete(
        media,
        phase=f"Ready — {len(media['flashcards'])} flashcard(s), {len(media['audio'])} clip(s)",
    )
    log.info(
        "language_teacher lesson_media job %s: complete (%d card(s), %d clip(s), est VRAM %.2fGB)",
        job.id, len(media["flashcards"]), len(media["audio"]), manager.estimated_vram_gb(),
    )


@router.post("/lesson_media", response_model=JobResponse)
def lesson_media(payload: LessonMediaRequest) -> JobResponse:
    store = session.get_store()
    course = _get_course_or_404(store, payload.course_id)
    # Validate the lesson exists before starting a job.
    try:
        lesson_render.get_lesson(course, payload.unit_index, payload.lesson_index)
    except lesson_render.LessonRenderError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    _register_idle()

    cache_key = _media_cache_key(payload.course_id, payload.unit_index, payload.lesson_index)
    cached = store.get_result(PRODUCT_ID, cache_key)
    cached = cached if isinstance(cached, dict) else None
    if cached and not (payload.force or cached.get("sound_missing") or cached.get("unfinished")):
        # Serve the cached media as an already-complete job (no engines run).
        job = jobs.new_job("lesson_media", meta={"cached": True})
        job.complete(
            cached,
            phase=f"Ready (cached) — {len(cached.get('flashcards', []))} flashcard(s), "
            f"{len(cached.get('audio', []))} clip(s)",
        )
        store.record_result(PRODUCT_ID, _job_key(job.id), job)
        return _to_response(job)

    job = _start_job(
        "lesson_media",
        {"course_id": payload.course_id, "unit_index": payload.unit_index, "lesson_index": payload.lesson_index},
        # Only what is missing is made (the sound, KI-224; the rest after a cancel, KI-249).
        lambda j: _run_lesson_media_job(
            j, course, payload.unit_index, payload.lesson_index, cache_key, have=cached,
            redo=payload.force),
    )
    return _to_response(job)


# ---------------------------------------------------------------------------
# POST /speaking -- transcribe (whisper, language-pinned) + word-level feedback
# ---------------------------------------------------------------------------


NO_SPEECH = (
    "No speech was heard in your recording. Play it back to check the microphone, "
    "then record yourself again."
)


class SpeakingRequest(BaseModel):
    target: str
    language: str
    audio: Optional[str] = None  # base64 data URL of the recording
    course_id: Optional[str] = None
    # Sandbox demo aid ONLY (honored when component_mode('whisper')=='mock'):
    # lets the mock demo show a sensible good/off match, since the mock whisper
    # cannot really hear. Ignored in real mode (real whisper transcribes).
    mock_spoken_text: Optional[str] = None


class SpeakingResponse(BaseModel):
    target: str
    transcript: str
    language: str
    words: List[Dict[str, Any]]
    score: float
    matched: int
    total: int
    note: str
    backend: str


@router.post("/speaking", response_model=SpeakingResponse)
def speaking_check(payload: SpeakingRequest) -> SpeakingResponse:
    language = (payload.language or "").strip().lower()
    if language not in config.LANGUAGE_TEACHER_LANGUAGES:
        raise HTTPException(
            status_code=422,
            detail=f"unsupported language '{payload.language}' -- must be one of "
            f"{sorted(config.LANGUAGE_TEACHER_LANGUAGES)}",
        )
    if not (payload.target or "").strip():
        raise HTTPException(status_code=422, detail="target sentence must not be empty")

    is_mock = config.component_mode("whisper") == "mock"
    _register_idle()

    # Determine the transcript.
    if is_mock and payload.mock_spoken_text is not None:
        transcript = payload.mock_spoken_text
        backend = "mock"
        log.info("language_teacher speaking: using mock_spoken_text override (mock mode demo aid)")
    else:
        if not payload.audio:
            raise HTTPException(status_code=422, detail="audio recording is required")
        try:
            data, mime = audio_io.data_url_to_media_bytes(payload.audio)
        except audio_io.AudioDataError as exc:
            raise HTTPException(status_code=422, detail=f"audio: {exc}") from exc
        max_bytes = config.AUDIO_STUDIO_MAX_UPLOAD_MB * 1024 * 1024
        if len(data) > max_bytes:
            raise HTTPException(status_code=422, detail="recording is too large")
        ext = "wav" if "wav" in mime else ("webm" if "webm" in mime else "bin")
        clip_path = session.get_store().save_upload(PRODUCT_ID, f"speaking.{ext}", data)
        # Acquire whisper through the Language-Teacher swap so any leftover
        # VLM/Flux under this product-scope is unloaded FIRST (one engine at a
        # time); then transcribe against the already-acquired model.
        try:
            lesson_render.acquire_engine(config.LANGUAGE_TEACHER_STT_KEY)
            result = stt_engine.render(clip_path, language=language)
        except (stt_engine.STTError, lesson_render.LessonRenderError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        transcript = result.text
        backend = result.backend
        if not transcript:
            # KI-183: silence gives no text now. Say so, instead of marking every word wrong.
            _touch_idle()
            raise HTTPException(status_code=422, detail=NO_SPEECH)

    feedback = speaking.evaluate(payload.target, transcript, language, backend=backend)
    _touch_idle()
    log.info(
        "language_teacher speaking: %s -- %d/%d words (%.0f%%, backend=%s)",
        language, feedback.matched, feedback.total, feedback.score, backend,
    )
    return SpeakingResponse(**feedback.to_public())
