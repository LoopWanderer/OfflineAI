"""service.py -- Storyforge Studio API router (Task 6.4).

`01_PROJECT_DESIGN.md` §7.2 item 6 + `dev_phases/PHASE_6_ATELIER.md` Task 6.4.
Mounted under `/api/atelier/storyforge_studio/...` by
`backend/products/atelier/__init__.py`, alongside the picker shell (Task 6.1),
the Language Teacher (6.2), and PPT Maker (6.3). Every model-heavy call runs
through the Model Manager under Storyforge's OWN product-scope
(`config.STORYFORGE_PRODUCT_ID`), ONE engine at a time (the VLM to author, Flux
fp8/Q5_K_S to illustrate, XTTS/Higgs to narrate, Wan2.2 to animate).

The module-view flow (§7.2 "story form -> page-by-page review (text edit + image
regenerate) -> export PDF + narration"):

    GET    /config                     styles, formats, moods, bounds, narration
                                       languages, Higgs/MP3/video capability
    GET    /stories                    session story list (summaries)
    POST   /story                      VLM authors a story -> job (poll)
    GET    /story/{id}                 the full story + cached illustrations + narration
    PUT    /story/{id}                 persist the user's EDITED story (validated, prompts recomposed)
    DELETE /story/{id}                 drop a story from the session
    GET    /story/{id}/export          download the story as JSON
    POST   /import                     import a story JSON (validated) -> summary
    GET    /character_loras            list uploaded/trained character LoRAs (picker)
    POST   /character_lora             upload a character LoRA (.safetensors)
    POST   /illustrate                 per-page Flux batch / single-page regenerate -> job
    POST   /story/{id}/reference       accept a page's image as the character reference
    POST   /narrate                    XTTS narration (full book + per page) -> job
    POST   /pdf                        reportlab picture-book PDF -> download -> job
    POST   /video                      optional Wan2.2 clip from a chosen page -> job (gated)
    GET    /job/{id}                   shared poll for every job kind

All stories + jobs + illustrations + narration live in the ephemeral
`SessionStore` under the Storyforge product-scope and are wiped on leaving the
sub-module (the picker's switch hook, Task 6.1). Every download travels as an
in-memory base64 `data:` URL -- no separate file-serving route to
path-traversal-guard.
"""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from backend import config, idle_policy, model_manager, session, vlm
from backend.products.atelier.storyforge_studio import (
    illustrate as il,
    jobs,
    layout as lo,
    narrate as nr,
    story as st,
    video as vid,
)

log = logging.getLogger("offline_ai.atelier.storyforge")

router = APIRouter(prefix="/api/atelier/storyforge_studio", tags=["atelier_storyforge"])

PRODUCT_ID = config.STORYFORGE_PRODUCT_ID
FEATURE = "storyforge_studio"

PDF_MIME = "application/pdf"
WAV_MIME = "audio/wav"
MP3_MIME = "audio/mpeg"

# Session-results namespace keys (all wiped on leaving the sub-module).
_STORIES_KEY = "storyforge_stories"  # {story_id: story dict}, insertion-ordered


def _job_key(job_id: str) -> str:
    return f"storyforge_job:{job_id}"


def _images_key(story_id: str) -> str:
    return f"storyforge_images:{story_id}"


def _reference_key(story_id: str) -> str:
    return f"storyforge_reference:{story_id}"


def _narration_key(story_id: str) -> str:
    return f"storyforge_narration:{story_id}"


# ---------------------------------------------------------------------------
# Story store (session-scoped, in-memory)
# ---------------------------------------------------------------------------


def _stories(store: session.SessionStore) -> Dict[str, Any]:
    existing = store.get_result(PRODUCT_ID, _STORIES_KEY)
    if not isinstance(existing, dict):
        existing = {}
        store.record_result(PRODUCT_ID, _STORIES_KEY, existing)
    return existing


def _store_story(store: session.SessionStore, story: Dict[str, Any]) -> None:
    stories = _stories(store)
    if story["id"] not in stories and len(stories) >= config.STORYFORGE_MAX_STORIES:
        raise HTTPException(
            status_code=422,
            detail=(
                f"story library is full ({config.STORYFORGE_MAX_STORIES} stories) -- "
                f"delete one before authoring/importing another"
            ),
        )
    stories[story["id"]] = story


def _get_story_or_404(store: session.SessionStore, story_id: str) -> Dict[str, Any]:
    story = _stories(store).get(story_id)
    if not isinstance(story, dict):
        raise HTTPException(
            status_code=404,
            detail=f"unknown story '{story_id}' (stories are wiped on leaving Storyforge)",
        )
    return story


# ---------------------------------------------------------------------------
# Cached illustrations + reference image (server-side, keep the local path)
# ---------------------------------------------------------------------------


def _cached_images(store: session.SessionStore, story_id: str) -> Dict[int, Dict[str, Any]]:
    existing = store.get_result(PRODUCT_ID, _images_key(story_id))
    if not isinstance(existing, dict):
        existing = {}
        store.record_result(PRODUCT_ID, _images_key(story_id), existing)
    return existing


def _public_images(store: session.SessionStore, story_id: str) -> List[Dict[str, Any]]:
    """Cached illustrations for the UI (private `_image_path` stripped),
    page-order."""
    cached = _cached_images(store, story_id)
    return [il.strip_private(cached[i]) for i in sorted(cached)]


def _set_reference(store: session.SessionStore, story_id: str, page_index: int, path: str) -> None:
    store.record_result(
        PRODUCT_ID, _reference_key(story_id), {"page_index": page_index, "path": path}
    )


def _reference_path(store: session.SessionStore, story_id: str) -> Optional[Path]:
    ref = store.get_result(PRODUCT_ID, _reference_key(story_id))
    if isinstance(ref, dict) and ref.get("path") and Path(ref["path"]).is_file():
        return Path(ref["path"])
    return None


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


def _start_job(kind: str, meta: Dict[str, Any], worker) -> jobs.StoryforgeJob:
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


def _to_response(job: jobs.StoryforgeJob) -> JobResponse:
    return JobResponse(**job.to_public())


@router.get("/job/{job_id}", response_model=JobResponse)
def get_job(job_id: str) -> JobResponse:
    job = session.get_store().get_result(PRODUCT_ID, _job_key(job_id))
    if not isinstance(job, jobs.StoryforgeJob):
        raise HTTPException(
            status_code=404,
            detail=f"unknown or expired job '{job_id}' (jobs are wiped on leaving Storyforge)",
        )
    return _to_response(job)


# ---------------------------------------------------------------------------
# GET /config -- pure data for the form
# ---------------------------------------------------------------------------


@router.get("/config")
def get_config() -> Dict[str, Any]:
    # Import lazily so a bare config read never pulls TTS.
    from backend.products.audio_studio import tts as tts_engine

    higgs_on = tts_engine.higgs_available()
    return {
        "formats": [
            {"id": fid, "name": f["name"], "description": f["description"]}
            for fid, f in config.STORYFORGE_FORMATS.items()
        ],
        "default_format": config.STORYFORGE_DEFAULT_FORMAT,
        "styles": il.list_styles(),
        "default_style": config.STORYFORGE_DEFAULT_STYLE,
        "moods": list(config.STORYFORGE_MOODS),
        "default_mood": config.STORYFORGE_DEFAULT_MOOD,
        "min_age": config.STORYFORGE_MIN_AGE,
        "max_age": config.STORYFORGE_MAX_AGE,
        "default_age": config.STORYFORGE_DEFAULT_AGE,
        "min_pages": config.STORYFORGE_MIN_PAGES,
        "max_pages": config.STORYFORGE_MAX_PAGES,
        "default_pages": config.STORYFORGE_DEFAULT_PAGES,
        "max_characters": config.STORYFORGE_MAX_CHARACTERS,
        "narration_languages": [
            {"code": code, "name": name}
            for code, name in config.STORYFORGE_NARRATION_LANGUAGES.items()
        ],
        "default_narration_language": config.STORYFORGE_DEFAULT_NARRATION_LANGUAGE,
        "higgs_enabled": higgs_on,
        "higgs_note": config.STORYFORGE_HIGGS_NOTE if higgs_on else "",
        "mp3_available": nr.mp3_available(),
        "mp3_unavailable_note": "" if nr.mp3_available() else config.STORYFORGE_MP3_UNAVAILABLE_NOTE,
        "video": vid.video_capability(),
    }


# ---------------------------------------------------------------------------
# GET /stories  +  GET/PUT/DELETE /story/{id}  +  export/import
# ---------------------------------------------------------------------------


@router.get("/stories")
def list_stories() -> Dict[str, Any]:
    stories = _stories(session.get_store())
    return {"stories": [st.story_summary(s) for s in stories.values()]}


@router.get("/story/{story_id}")
def get_story(story_id: str) -> Dict[str, Any]:
    store = session.get_store()
    story = _get_story_or_404(store, story_id)
    ref = store.get_result(PRODUCT_ID, _reference_key(story_id))
    narration = store.get_result(PRODUCT_ID, _narration_key(story_id))
    return {
        "story": story,
        "summary": st.story_summary(story),
        "images": _public_images(store, story_id),
        "reference": ref if isinstance(ref, dict) else None,
        "narration": narration if isinstance(narration, dict) else None,
    }


class UpdateStoryRequest(BaseModel):
    story: Dict[str, Any]


@router.put("/story/{story_id}")
def update_story(story_id: str, payload: UpdateStoryRequest) -> Dict[str, Any]:
    """Persist the user's EDITED story before illustrating/exporting (§7.2
    "page-by-page review (text edit ...)"). Re-validates and RECOMPOSES every
    page's illustration prompt so the verbatim-canonical-block invariant holds
    after edits; keeps the same id so cached images/jobs stay addressable, and
    drops cached images for pages that no longer exist."""
    store = session.get_store()
    _get_story_or_404(store, story_id)  # 404 if unknown
    _register_idle()
    edited = dict(payload.story)
    edited["id"] = story_id
    errors = st.validate_story(edited)
    if errors:
        raise HTTPException(
            status_code=422, detail={"message": "invalid story", "errors": errors}
        )
    story = st.normalize_story(edited)
    story["id"] = story_id
    _stories(store)[story_id] = story
    # Prune cached images whose page index no longer exists.
    valid_indices = {int(p.get("index", -1)) for p in story.get("pages", [])}
    cached = _cached_images(store, story_id)
    for idx in [i for i in cached if i not in valid_indices]:
        cached.pop(idx, None)
    log.info("storyforge: updated story '%s' (%d pages)", story_id, len(story.get("pages", [])))
    return {"status": "ok", "story": story, "summary": st.story_summary(story)}


@router.delete("/story/{story_id}")
def delete_story(story_id: str) -> Dict[str, Any]:
    store = session.get_store()
    stories = _stories(store)
    if story_id not in stories:
        raise HTTPException(status_code=404, detail=f"unknown story '{story_id}'")
    stories.pop(story_id, None)
    store.record_result(PRODUCT_ID, _images_key(story_id), None)
    store.record_result(PRODUCT_ID, _reference_key(story_id), None)
    store.record_result(PRODUCT_ID, _narration_key(story_id), None)
    return {"status": "ok", "deleted": story_id}


@router.get("/story/{story_id}/export")
def export_story(story_id: str) -> Dict[str, Any]:
    story = _get_story_or_404(session.get_store(), story_id)
    text = st.story_to_json(story)
    data_url = "data:application/json;base64," + base64.b64encode(
        text.encode("utf-8")
    ).decode("ascii")
    safe = _safe_filename(story.get("title") or "story")
    return {"filename": f"{safe or 'story'}.oaistory.json", "data_url": data_url}


class ImportRequest(BaseModel):
    story: Dict[str, Any]


@router.post("/import")
def import_story(payload: ImportRequest) -> Dict[str, Any]:
    _register_idle()
    try:
        story = st.story_from_json(st.story_to_json(payload.story))
    except st.StoryValidationError as exc:
        raise HTTPException(
            status_code=422, detail={"message": "invalid story", "errors": exc.errors}
        ) from exc
    except st.StoryError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _store_story(session.get_store(), story)
    log.info("storyforge: imported story '%s' (%s)", story["id"], story.get("title"))
    return {"status": "ok", "summary": st.story_summary(story)}


# ---------------------------------------------------------------------------
# POST /story -- the VLM authors a story (background job)
# ---------------------------------------------------------------------------


class StoryRequest(BaseModel):
    premise: str
    audience_age: int = config.STORYFORGE_DEFAULT_AGE
    mood: str = config.STORYFORGE_DEFAULT_MOOD
    page_count: int = config.STORYFORGE_DEFAULT_PAGES
    format: str = config.STORYFORGE_DEFAULT_FORMAT


def _run_author_job(job: jobs.StoryforgeJob, spec: st.StorySpec) -> None:
    manager = model_manager.get_manager()
    job.mark_running(phase=f"Writing the story: {spec.premise[:48]}…")
    # Lazy-load the VLM on submit (real mode needs it; the mock author ignores
    # it but the acquire demonstrates the lazy-load + product scope).
    il.acquire_base(config.STORYFORGE_VLM_KEY, manager=manager)
    _touch_idle()
    author = st.get_author()
    try:
        import asyncio

        story = asyncio.run(author.author(spec))
    except st.StoryError as exc:
        log.warning("storyforge author job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return
    try:
        _store_story(session.get_store(), story)
    except HTTPException as exc:
        job.fail(str(exc.detail))
        return
    job.update_meta(
        backend=author.backend,
        est_vram_gb=manager.estimated_vram_gb(),
        loaded_models=list(manager.status()["loaded_models"]),
    )
    job.complete(
        {"story": story, "summary": st.story_summary(story)},
        phase=f"Wrote “{story.get('title')}” ({len(story.get('pages', []))} pages)",
    )
    log.info(
        "storyforge author job %s: complete (%s, story '%s', est VRAM %.2fGB)",
        job.id, author.backend, story["id"], manager.estimated_vram_gb(),
    )


@router.post("/story", response_model=JobResponse)
def author_story(payload: StoryRequest) -> JobResponse:
    try:
        spec = st.StorySpec(
            premise=payload.premise,
            audience_age=payload.audience_age,
            mood=payload.mood,
            page_count=payload.page_count,
            format=payload.format,
        ).normalized()
    except st.StoryError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _register_idle()
    job = _start_job(
        "author",
        {"premise": spec.premise, "pages": spec.page_count, "format": spec.format},
        lambda j: _run_author_job(j, spec),
    )
    return _to_response(job)


# ---------------------------------------------------------------------------
# Character LoRA -- list + upload (reuses Image Studio's shared store)
# ---------------------------------------------------------------------------


@router.get("/character_loras")
def list_character_loras() -> Dict[str, Any]:
    from backend.products.image_studio import subject_train

    return {"loras": subject_train.list_loras()}


@router.post("/character_lora")
async def upload_character_lora(
    file: UploadFile = File(...),
    label: str = Form(""),
    trigger_word: str = Form(""),
) -> Dict[str, Any]:
    """Upload a character LoRA `.safetensors` (from the Phase-2 trainer, §4.2b
    "optional uploaded character LoRA") into the shared store -- validated (a
    real safetensors header sniff + a size cap) and published exactly like a
    trained LoRA, so it appears in `GET /character_loras` and the illustrate
    picker. Synchronous -- a validated file write, no Model Manager touchpoint."""
    from backend.products.image_studio import subject_infer

    _register_idle()
    data = await file.read()
    try:
        entry = subject_infer.publish_uploaded_lora(
            data,
            filename=file.filename or "character.safetensors",
            max_bytes=config.STORYFORGE_CHARACTER_LORA_MAX_UPLOAD_MB * 1024 * 1024,
            label=label.strip() or None,
            trigger_word=trigger_word.strip() or None,
            kind="storyforge_character",
        )
    except subject_infer.LoraTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except subject_infer.InvalidLoraFileError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    log.info("storyforge: uploaded character LoRA '%s' published", entry["id"])
    return {"status": "ok", "lora": entry}


# ---------------------------------------------------------------------------
# POST /illustrate -- per-page Flux batch / single-page regenerate
# ---------------------------------------------------------------------------


class IllustrateRequest(BaseModel):
    story_id: str
    style: Optional[str] = None
    character_lora_id: Optional[str] = None
    page_indices: Optional[List[int]] = None  # None == every page (a full batch)
    variation: int = 0  # >0 == a per-page regenerate for a miss (perturbs the seed)


def _run_illustrate_job(
    job: jobs.StoryforgeJob, story: Dict[str, Any], req: IllustrateRequest
) -> None:
    manager = model_manager.get_manager()
    job.mark_running(phase="Preparing illustrations…")
    store = session.get_store()

    def on_progress(fraction: float, phase: str) -> None:
        job.update(progress=fraction, phase=phase)
        _touch_idle()

    # A full re-illustration (page_indices is None -- e.g. rendering the book in
    # a DIFFERENT style) RESETS the reference so the batch re-establishes its own
    # from its first character page (page 1 on fp8), keeping each style render
    # internally consistent rather than locking to the previous style's look. A
    # targeted regenerate (page_indices set) keeps the accepted reference so the
    # redrawn page stays consistent with the rest of the book.
    if req.page_indices is None:
        store.record_result(PRODUCT_ID, _reference_key(story["id"]), None)
    # A single-page regenerate uses whatever reference has been accepted so it
    # keeps the IP-Adapter consistency; a full batch auto-captures its own.
    reference = _reference_path(store, story["id"])
    try:
        results = il.illustrate_story(
            story,
            style_id=req.style,
            character_lora_id=req.character_lora_id,
            reference_image_path=reference,
            save_dir=_results_dir(f"images/{story['id']}"),
            manager=manager,
            on_progress=on_progress,
            only_indices=req.page_indices,
        )
    except il.IllustrateError as exc:
        log.warning("storyforge illustrate job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return
    except Exception as exc:  # noqa: BLE001 -- unknown-LoRA etc. surface as a failed job
        log.warning("storyforge illustrate job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    # Merge into the story's cached image set (a per-page regenerate replaces
    # just its own entry) so a later render/PDF picks up every illustration.
    cached = _cached_images(store, story["id"])
    for r in results:
        cached[int(r["page_index"])] = r

    # Auto-set the reference from the first character-bearing page if none was
    # accepted yet, so subsequent single-page regenerations stack the IP-Adapter.
    if reference is None:
        for r in results:
            if r.get("_image_path") and r.get("base") == "fp8" and not r.get("ip_adapter"):
                _set_reference(store, story["id"], int(r["page_index"]), r["_image_path"])
                break

    public = [il.strip_private(r) for r in results]
    switched = sum(1 for r in results if r.get("base") == "q5ks")
    job.update_meta(
        pages=len(results),
        q5ks_pages=switched,
        fp8_pages=len(results) - switched,
        est_vram_gb=manager.estimated_vram_gb(),
    )
    job.complete(
        {
            "images": public,
            "all_images": _public_images(store, story["id"]),
            "reference": store.get_result(PRODUCT_ID, _reference_key(story["id"])),
        },
        phase=(
            f"Illustrated {len(results)} page(s) — {switched} via the "
            f"fp8→Q5_K_S IP-Adapter switch"
        ),
    )
    log.info(
        "storyforge illustrate job %s: complete (%d page(s), %d on Q5_K_S via the "
        "IP-Adapter switch, est VRAM %.2fGB)",
        job.id, len(results), switched, manager.estimated_vram_gb(),
    )


@router.post("/illustrate", response_model=JobResponse)
def illustrate(payload: IllustrateRequest) -> JobResponse:
    store = session.get_store()
    story = _get_story_or_404(store, payload.story_id)
    try:
        il.resolve_style(payload.style)  # 422 early on a bad style id
    except il.UnknownStyleError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _register_idle()
    job = _start_job(
        "illustrate",
        {
            "story_id": payload.story_id,
            "style": payload.style or config.STORYFORGE_DEFAULT_STYLE,
            "page_indices": payload.page_indices,
            "variation": payload.variation,
        },
        lambda j: _run_illustrate_job(j, story, payload),
    )
    return _to_response(job)


# ---------------------------------------------------------------------------
# POST /story/{id}/reference -- accept a page's image as the character reference
# ---------------------------------------------------------------------------


class ReferenceRequest(BaseModel):
    page_index: int


@router.post("/story/{story_id}/reference")
def accept_reference(story_id: str, payload: ReferenceRequest) -> Dict[str, Any]:
    """Accept a generated page's image as the "first accepted character image"
    (§7.2): every subsequent character-bearing page then stacks the IP-Adapter on
    it (and drops to Q5_K_S). Idempotent -- re-accepting a different page just
    moves the reference."""
    store = session.get_store()
    _get_story_or_404(store, story_id)
    cached = _cached_images(store, story_id)
    entry = cached.get(int(payload.page_index))
    if not isinstance(entry, dict) or not entry.get("_image_path"):
        raise HTTPException(
            status_code=404,
            detail=f"page {payload.page_index} has no illustration to accept yet",
        )
    if not Path(entry["_image_path"]).is_file():
        raise HTTPException(
            status_code=409,
            detail="that illustration is no longer available (re-illustrate the page)",
        )
    _set_reference(store, story_id, int(payload.page_index), entry["_image_path"])
    log.info("storyforge: accepted page %d as the character reference for '%s'",
             payload.page_index, story_id)
    return {
        "status": "ok",
        "reference": store.get_result(PRODUCT_ID, _reference_key(story_id)),
    }


# ---------------------------------------------------------------------------
# POST /narrate -- XTTS narration (full book + per page)
# ---------------------------------------------------------------------------


class NarrateRequest(BaseModel):
    story_id: str
    language: str = config.STORYFORGE_DEFAULT_NARRATION_LANGUAGE
    voice: Optional[str] = None  # a built-in id or a path to a reference clip
    page_indices: Optional[List[int]] = None


def _run_narrate_job(job: jobs.StoryforgeJob, story: Dict[str, Any], req: NarrateRequest) -> None:
    manager = model_manager.get_manager()
    job.mark_running(phase="Narrating the book…")
    store = session.get_store()

    def on_progress(fraction: float, phase: str) -> None:
        job.update(progress=fraction, phase=phase)
        _touch_idle()

    try:
        result = nr.narrate_book(
            story,
            req.language,
            save_dir=_results_dir(f"narration/{story['id']}"),
            voice=req.voice,
            only_indices=req.page_indices,
            manager=manager,
            on_progress=on_progress,
        )
    except nr.NarrateError as exc:
        log.warning("storyforge narrate job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    book_mp3 = nr.wav_to_mp3(result.book_wav_bytes)
    payload_result: Dict[str, Any] = {
        "engine": result.engine,
        "backend": result.backend,
        "language": result.language,
        "higgs_used": result.higgs_used,
        "book": {
            "duration_s": round(result.book_duration_s, 2),
            "wav": _audio_payload(result.book_wav_bytes, "book.wav", WAV_MIME),
            "mp3": _audio_payload(book_mp3, "book.mp3", MP3_MIME) if book_mp3 else None,
        },
        "pages": [
            {
                "page_index": p.page_index,
                "duration_s": round(p.duration_s, 2),
                "wav": _audio_payload(p.wav_bytes, f"page_{p.page_index + 1}.wav", WAV_MIME),
            }
            for p in result.pages
        ],
        "mp3_available": nr.mp3_available(),
        "mp3_note": "" if nr.mp3_available() else config.STORYFORGE_MP3_UNAVAILABLE_NOTE,
    }
    # Persist a light copy (without the heavy per-page data URLs) so re-opening
    # the story shows the narration was done + the book download.
    store.record_result(
        PRODUCT_ID, _narration_key(story["id"]),
        {"engine": result.engine, "language": result.language,
         "higgs_used": result.higgs_used, "book_duration_s": round(result.book_duration_s, 2)},
    )
    job.update_meta(
        engine=result.engine, backend=result.backend, higgs_used=result.higgs_used,
        pages=len(result.pages), est_vram_gb=manager.estimated_vram_gb(),
    )
    job.complete(
        payload_result,
        phase=f"Narrated {len(result.pages)} page(s) via {result.engine.upper()}"
        + (" + MP3" if book_mp3 else ""),
    )
    log.info(
        "storyforge narrate job %s: complete (%s/%s, %d page(s), est VRAM %.2fGB)",
        job.id, result.engine, result.backend, len(result.pages),
        manager.estimated_vram_gb(),
    )


@router.post("/narrate", response_model=JobResponse)
def narrate(payload: NarrateRequest) -> JobResponse:
    store = session.get_store()
    story = _get_story_or_404(store, payload.story_id)
    if payload.language not in config.STORYFORGE_NARRATION_LANGUAGES:
        raise HTTPException(
            status_code=422,
            detail=f"unsupported narration language '{payload.language}'",
        )
    _register_idle()
    job = _start_job(
        "narrate",
        {"story_id": payload.story_id, "language": payload.language},
        lambda j: _run_narrate_job(j, story, payload),
    )
    return _to_response(job)


# ---------------------------------------------------------------------------
# POST /pdf -- reportlab picture-book PDF
# ---------------------------------------------------------------------------


class PdfRequest(BaseModel):
    story_id: str


def _run_pdf_job(job: jobs.StoryforgeJob, story: Dict[str, Any]) -> None:
    job.mark_running(phase="Laying out the picture book…")
    store = session.get_store()

    # Gather cached page images into {index: png_bytes}; missing pages get a
    # soft placeholder in the layout, so the book exports at any point.
    cached = _cached_images(store, story["id"])
    page_images: Dict[int, bytes] = {}
    for idx, entry in cached.items():
        try:
            raw, _ = vlm.data_url_to_image_bytes(entry["data_url"])
            page_images[int(idx)] = raw
        except Exception:  # noqa: BLE001 -- a bad cached image just gets a placeholder
            log.warning("storyforge pdf: skipping unreadable cached image for page %s", idx)

    out_dir = _results_dir(f"pdf/{job.id}")
    safe = _safe_filename(story.get("title") or "story")
    try:
        pdf_path = lo.build_book_pdf(
            story, page_images, out_path=out_dir / f"{safe}.pdf"
        )
    except lo.LayoutError as exc:
        log.warning("storyforge pdf job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    result = {
        "pdf": _download_payload(pdf_path, f"{safe}.pdf", PDF_MIME),
        "page_count": len(story.get("pages", [])),
        "illustrated_pages": len(page_images),
    }
    job.update_meta(
        pdf_bytes=pdf_path.stat().st_size,
        illustrated_pages=len(page_images),
        page_count=len(story.get("pages", [])),
    )
    job.complete(
        result,
        phase=f"Picture book ready — {len(page_images)}/{result['page_count']} pages illustrated",
    )
    log.info(
        "storyforge pdf job %s: complete (%d/%d pages illustrated, %d bytes)",
        job.id, len(page_images), result["page_count"], pdf_path.stat().st_size,
    )


@router.post("/pdf", response_model=JobResponse)
def pdf(payload: PdfRequest) -> JobResponse:
    store = session.get_store()
    story = _get_story_or_404(store, payload.story_id)
    _register_idle()
    job = _start_job(
        "pdf", {"story_id": payload.story_id}, lambda j: _run_pdf_job(j, story)
    )
    return _to_response(job)


# ---------------------------------------------------------------------------
# POST /video -- the OPTIONAL short Wan2.2 clip (capability-gated)
# ---------------------------------------------------------------------------


class VideoRequest(BaseModel):
    story_id: str
    page_index: int


def _run_video_job(job: jobs.StoryforgeJob, story: Dict[str, Any], image_path: Path) -> None:
    manager = model_manager.get_manager()
    job.mark_running(phase="Preparing the animated clip…")

    def on_progress(event) -> None:  # comfy_driver.ProgressEvent
        if getattr(event, "max", 0):
            job.update(progress=event.value / event.max, phase="Animating…")
        _touch_idle()

    # Flux <-> Wan load-swap: unload whatever Storyforge had resident, load Wan.
    vid.acquire_wan(manager=manager)
    _touch_idle()
    try:
        clip = vid.run_clip(
            image_path=image_path,
            save_dir=_results_dir(f"video/{job.id}"),
            on_progress=on_progress,
            on_phase=lambda p: job.update(phase=p),
        )
    except vid.VideoUnavailableError as exc:
        job.fail(str(exc))
        return
    except vid.VideoError as exc:
        log.warning("storyforge video job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    data_url = _bytes_data_url(clip.clip.data, clip.mime)
    ext = Path(clip.clip.filename).suffix or ".webp"
    job.update_meta(
        mode=clip.mode, mime=clip.mime, frames=clip.frames,
        est_peak_vram_gb=clip.est_peak_vram_gb,
    )
    job.complete(
        {
            "clip": {
                "filename": clip.clip.filename,
                "mime": clip.mime,
                "data_url": data_url,
                "seconds": clip.seconds,
                "fps": clip.fps,
            },
            "download": {"filename": f"storyforge_clip{ext}", "data_url": data_url,
                         "bytes": len(clip.clip.data)},
        },
        phase=f"Clip ready — ~{clip.seconds:.0f}s ({clip.mode})",
    )
    log.info("storyforge video job %s: complete (%s, %s)", job.id, clip.mode, clip.mime)


@router.post("/video", response_model=JobResponse)
def video(payload: VideoRequest) -> JobResponse:
    store = session.get_store()
    story = _get_story_or_404(store, payload.story_id)
    cap = vid.video_capability()
    if not cap.get("available"):
        raise HTTPException(status_code=409, detail=str(cap.get("reason")))
    entry = _cached_images(store, story["id"]).get(int(payload.page_index))
    if not isinstance(entry, dict) or not entry.get("_image_path"):
        raise HTTPException(
            status_code=404,
            detail=f"page {payload.page_index} has no illustration to animate yet",
        )
    image_path = Path(entry["_image_path"])
    if not image_path.is_file():
        raise HTTPException(
            status_code=409,
            detail="that illustration is no longer available (re-illustrate the page)",
        )
    _register_idle()
    job = _start_job(
        "video",
        {"story_id": payload.story_id, "page_index": payload.page_index},
        lambda j: _run_video_job(j, story, image_path),
    )
    return _to_response(job)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _safe_filename(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in (name or "story"))[:48]


def _bytes_data_url(data: bytes, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


def _download_payload(path: Path, filename: str, mime: str) -> Dict[str, Any]:
    data = Path(path).read_bytes()
    return {"filename": filename, "data_url": _bytes_data_url(data, mime), "bytes": len(data)}


def _audio_payload(data: Optional[bytes], filename: str, mime: str) -> Optional[Dict[str, Any]]:
    if not data:
        return None
    return {"filename": filename, "data_url": _bytes_data_url(data, mime), "bytes": len(data)}
