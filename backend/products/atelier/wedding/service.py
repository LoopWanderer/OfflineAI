"""service.py -- Wedding API router (Task 6.5).

`01_PROJECT_DESIGN.md` §7.2 item 2 + `dev_phases/PHASE_6_ATELIER.md` Task 6.5.
Mounted under `/api/atelier/wedding/...` by
`backend/products/atelier/__init__.py`, alongside the picker shell (Task 6.1) and
the other Atelier sub-modules. Wedding is thin ORCHESTRATION: every model-heavy
call runs through an ALREADY-BUILT product service / shared engine API, under
Wedding's OWN product-scope (`config.WEDDING_PRODUCT_ID`), one engine at a time.

The module-view flow is four lifecycle tabs (Plan / Invite / Photos / Music).
The fifth, Keepsakes (an XTTS + MuseTalk talking photo), was removed on
2026-12-08 (owner decision):

    GET    /config                 catalogs + capability + honest notes (form data)
    GET    /job/{id}               shared poll for every background job

    -- Plan --
    GET    /plans                  session plan list (summaries)
    POST   /plan                   VLM authors a checklist/timeline/budget -> job
    GET/PUT/DELETE /plan/{id}      read / persist-edit / drop a plan
    GET    /plan/{id}/export       download a plan as JSON
    POST   /plan/import            import a plan JSON
    POST   /chat                   planner chat (SSE, KB-grounded)
    GET    /guests                 the session guest list + headcount
    PUT    /guests                 replace the guest list (edited rows)
    POST   /guests/import          import a guest-list CSV
    GET    /guests/export          download the guest list as CSV

    -- Invite --
    POST   /invitation             Flux background + Pillow overlay -> job

    -- Photos --
    POST   /photo                  a reused Image Studio recipe -> job

    -- Music --
    POST   /music                  ACE-Step song from a preset/prompt -> job

All plans / guests / jobs live in the ephemeral `SessionStore` under the Wedding
product-scope and are wiped on leaving the sub-module (the picker's switch hook,
Task 6.1). Every download travels as an in-memory base64 `data:` URL -- no
separate file-serving route to path-traversal-guard.
"""

from __future__ import annotations

import asyncio
import base64
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from backend import config, idle_policy, model_manager, session, vlm
from backend.products.atelier.wedding import invitations as inv
from backend.products.atelier.wedding import jobs
from backend.products.atelier.wedding import photo_tools, planner
from backend.products.atelier.wedding import presets as pr
from backend.products.audio_studio import music as music_engine

log = logging.getLogger("offline_ai.atelier.wedding")

router = APIRouter(prefix="/api/atelier/wedding", tags=["atelier_wedding"])

PRODUCT_ID = config.WEDDING_PRODUCT_ID
FEATURE = "wedding"

WAV_MIME = "audio/wav"
PNG_MIME = "image/png"

_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",  # disable proxy buffering so tokens flush live
}

# Session-results namespace keys (all wiped on leaving the sub-module).
_PLANS_KEY = "wedding_plans"    # {plan_id: plan dict}, insertion-ordered
_GUESTS_KEY = "wedding_guests"  # [guest dict]


def _job_key(job_id: str) -> str:
    return f"wedding_job:{job_id}"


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


def _start_job(kind: str, meta: Dict[str, Any], worker) -> jobs.WeddingJob:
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


def _to_response(job: jobs.WeddingJob) -> JobResponse:
    return JobResponse(**job.to_public())


@router.get("/job/{job_id}", response_model=JobResponse)
def get_job(job_id: str) -> JobResponse:
    job = session.get_store().get_result(PRODUCT_ID, _job_key(job_id))
    if not isinstance(job, jobs.WeddingJob):
        raise HTTPException(
            status_code=404,
            detail=f"unknown or expired job '{job_id}' (jobs are wiped on leaving Wedding)",
        )
    return _to_response(job)


def _download_payload(data: bytes, filename: str, mime: str) -> Dict[str, Any]:
    data_url = f"data:{mime};base64," + base64.b64encode(data).decode("ascii")
    return {"filename": filename, "data_url": data_url, "bytes": len(data)}


def _safe_filename(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in (name or "wedding"))[:48]


# ===========================================================================
# GET /config -- pure data for the tabs
# ===========================================================================


@router.get("/config")
def get_config() -> Dict[str, Any]:
    return {
        "plan_kinds": pr.plan_kinds(),
        "default_plan_kind": config.WEDDING_DEFAULT_PLAN_KIND,
        "guest_columns": list(pr.GUEST_COLUMNS),
        "invite_styles": pr.invite_styles(),
        "default_invite_style": config.WEDDING_DEFAULT_INVITE_STYLE,
        "invite_size": {"width": config.WEDDING_INVITE_WIDTH, "height": config.WEDDING_INVITE_HEIGHT},
        "photo_presets": pr.photo_presets(),
        "default_photo_preset": config.WEDDING_DEFAULT_PHOTO_PRESET,
        "music_presets": pr.music_presets(),
        "default_music_preset": config.WEDDING_DEFAULT_MUSIC_PRESET,
        "music_bounds": {
            "min_s": config.WEDDING_MUSIC_MIN_DURATION_S,
            "max_s": config.WEDDING_MUSIC_MAX_DURATION_S,
            "default_s": config.WEDDING_MUSIC_DEFAULT_DURATION_S,
        },
        "photo_note": config.WEDDING_PHOTO_NOTE,
        "mp3_note": config.WEDDING_MP3_UNAVAILABLE_NOTE,
    }


# ===========================================================================
# Plan store (session-scoped, in-memory)
# ===========================================================================


def _plans(store: session.SessionStore) -> Dict[str, Any]:
    existing = store.get_result(PRODUCT_ID, _PLANS_KEY)
    if not isinstance(existing, dict):
        existing = {}
        store.record_result(PRODUCT_ID, _PLANS_KEY, existing)
    return existing


def _need_room(store: session.SessionStore) -> None:
    """Refuse another plan when the library is full. Asked before the writing starts too,
    so that no plan is written and then lost (KI-244)."""
    if len(_plans(store)) >= config.WEDDING_MAX_PLANS:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Your plan library is full ({config.WEDDING_MAX_PLANS} plans). "
                "Delete a plan you no longer need, then try again."
            ),
        )


def _store_plan(store: session.SessionStore, plan: Dict[str, Any]) -> None:
    if plan["id"] not in _plans(store):
        _need_room(store)
    _plans(store)[plan["id"]] = plan


def _get_plan_or_404(store: session.SessionStore, plan_id: str) -> Dict[str, Any]:
    plan = _plans(store).get(plan_id)
    if not isinstance(plan, dict):
        raise HTTPException(
            status_code=404,
            detail=f"unknown plan '{plan_id}' (plans are wiped on leaving Wedding)",
        )
    return plan


@router.get("/plans")
def list_plans() -> Dict[str, Any]:
    plans = _plans(session.get_store())
    return {"plans": [pr.plan_summary(p) for p in plans.values()]}


@router.get("/plan/{plan_id}")
def get_plan(plan_id: str) -> Dict[str, Any]:
    return _get_plan_or_404(session.get_store(), plan_id)


class UpdatePlanRequest(BaseModel):
    plan: Dict[str, Any]


@router.put("/plan/{plan_id}")
def update_plan(plan_id: str, payload: UpdatePlanRequest) -> Dict[str, Any]:
    """Persist the couple's EDITED plan (e.g. ticking checklist items, adjusting a
    budget). Re-validates; keeps the same id so it stays addressable."""
    store = session.get_store()
    _get_plan_or_404(store, plan_id)
    _register_idle()
    edited = dict(payload.plan)
    edited["id"] = plan_id
    errors = pr.validate_plan(edited)
    if errors:
        raise HTTPException(status_code=422, detail={"message": "invalid plan", "errors": errors})
    plan = pr.normalize_plan(edited)
    plan["id"] = plan_id
    _plans(store)[plan_id] = plan
    log.info("wedding: updated plan '%s' (%s)", plan_id, plan.get("kind"))
    return {"status": "ok", "plan": plan, "summary": pr.plan_summary(plan)}


@router.delete("/plan/{plan_id}")
def delete_plan(plan_id: str) -> Dict[str, Any]:
    plans = _plans(session.get_store())
    if plan_id not in plans:
        raise HTTPException(status_code=404, detail=f"unknown plan '{plan_id}'")
    plans.pop(plan_id, None)
    return {"status": "ok", "deleted": plan_id}


@router.get("/plan/{plan_id}/export")
def export_plan(plan_id: str) -> Dict[str, Any]:
    plan = _get_plan_or_404(session.get_store(), plan_id)
    text = pr.plan_to_json(plan)
    data_url = "data:application/json;base64," + base64.b64encode(text.encode("utf-8")).decode("ascii")
    safe = _safe_filename(plan.get("title") or "plan")
    return {"filename": f"{safe or 'plan'}.oaiwedding.json", "data_url": data_url}


class ImportPlanRequest(BaseModel):
    plan: Dict[str, Any]


@router.post("/plan/import")
def import_plan(payload: ImportPlanRequest) -> Dict[str, Any]:
    _register_idle()
    try:
        plan = pr.plan_from_json(pr.plan_to_json(payload.plan))
    except pr.PlanValidationError as exc:
        raise HTTPException(status_code=422, detail={"message": "invalid plan", "errors": exc.errors}) from exc
    except pr.PresetError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _store_plan(session.get_store(), plan)
    log.info("wedding: imported plan '%s' (%s)", plan["id"], plan.get("kind"))
    return {"status": "ok", "summary": pr.plan_summary(plan)}


# ===========================================================================
# POST /plan -- the VLM authors a plan (KB-grounded, background job)
# ===========================================================================


class PlanRequest(BaseModel):
    kind: str = config.WEDDING_DEFAULT_PLAN_KIND
    couple: str = ""
    date: str = ""
    guest_count: Optional[int] = None
    notes: str = ""


def _run_plan_job(job: jobs.WeddingJob, spec: pr.PlanSpec) -> None:
    manager = model_manager.get_manager()
    job.mark_running(phase=f"Grounding & authoring the {spec.kind}…")
    try:
        grounding_context, sources = planner.ground_query(spec.grounding_query())
    except Exception:  # noqa: BLE001 -- grounding must never break authoring
        log.exception("wedding: KB grounding failed -- authoring from the brief alone")
        grounding_context, sources = "", []
    # Lazy-load the VLM on submit (swapping out any sibling). The mock author
    # ignores it, but the acquire demonstrates the lazy-load + product scope.
    planner.acquire_vlm(manager=manager)
    _touch_idle()
    job.update(phase=f"Authoring the {spec.kind}…")
    author = planner.get_author()
    try:
        plan = asyncio.run(author.author(spec, grounding_context=grounding_context))
    except planner.PlannerError as exc:
        log.warning("wedding plan job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return
    try:
        _store_plan(session.get_store(), plan)
    except HTTPException as exc:
        job.fail(str(exc.detail))
        return
    job.update_meta(
        backend=author.backend, grounded=bool(grounding_context), sources=sources,
        est_vram_gb=manager.estimated_vram_gb(),
        loaded_models=list(manager.status()["loaded_models"]),
    )
    job.complete(
        {"plan": plan, "summary": pr.plan_summary(plan), "sources": sources},
        phase=f"Authored the {spec.kind}",
    )
    log.info(
        "wedding plan job %s: complete (%s, plan '%s', grounded=%s, est VRAM %.2fGB)",
        job.id, author.backend, plan["id"], bool(grounding_context), manager.estimated_vram_gb(),
    )


@router.post("/plan", response_model=JobResponse)
def author_plan(payload: PlanRequest) -> JobResponse:
    try:
        spec = pr.PlanSpec(
            kind=payload.kind, couple=payload.couple, date=payload.date,
            guest_count=payload.guest_count, notes=payload.notes,
        ).normalized()
    except pr.PresetError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _need_room(session.get_store())
    _register_idle()
    job = _start_job(
        "plan",
        {"kind": spec.kind, "couple": spec.couple},
        lambda j: _run_plan_job(j, spec),
    )
    return _to_response(job)


# ===========================================================================
# POST /chat -- planner chat (SSE, KB-grounded)
# ===========================================================================


class ChatRequest(BaseModel):
    message: str


@router.post("/chat")
async def planner_chat(payload: ChatRequest, request: Request) -> StreamingResponse:
    """Stream a wedding-planner reply token by token (SSE), grounded on the shared
    KB so vendor PDFs/quotes the couple added inform the answer. Keeps a rolling
    chat history in the ephemeral session (wiped on leaving Wedding)."""
    user_message = (payload.message or "").strip()
    if not user_message:
        raise HTTPException(status_code=422, detail="message must not be empty")

    store = session.get_store()
    _register_idle()

    # Record the user turn, then assemble the persona system prompt + history.
    user_turn = store.add_turn(PRODUCT_ID, "user", user_message)
    messages = store.build_chat_messages(PRODUCT_ID, system=config.WEDDING_PLANNER_SYSTEM_PROMPT)

    # KB grounding with automatic fallback (reuses Text Hub's kb_client, off the
    # event loop). An empty/irrelevant KB leaves the prompt unchanged.
    from backend.products.text_hub import kb_client

    grounding = await asyncio.to_thread(
        kb_client.ground, user_message, config.WEDDING_KB_BUDGET_TOKENS,
        k=config.WEDDING_KB_QUERY_K, min_score=config.WEDDING_KB_MIN_SCORE, max_images=0,
    )
    messages = grounding.apply_to_messages(messages)
    prelude = [{"sources": grounding.source_payload}] if grounding.grounded else None
    if grounding.grounded:
        log.info("wedding chat: grounded on %s", ", ".join(grounding.source_names()))

    # Lazy-load the VLM (swapping out any Wedding sibling) off the event loop.
    manager = model_manager.get_manager()
    try:
        await asyncio.to_thread(planner.acquire_vlm, manager=manager)
    except Exception as exc:
        store.drop_turn(PRODUCT_ID, user_turn)  # KI-011: it got no reply
        if isinstance(exc, vlm.VLMError):
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        raise

    async def record_reply(reply: str) -> None:
        # KI-015: not into a session that started after a wipe.
        if store.add_reply(PRODUCT_ID, user_turn, reply) is not None:
            await session.maybe_roll_summary(PRODUCT_ID)

    async def forget_message(_error: str) -> None:
        store.drop_turn(PRODUCT_ID, user_turn)  # KI-011: the reply failed

    stream = vlm.sse_token_stream(
        vlm.get_client(), messages,
        is_disconnected=request.is_disconnected,
        on_complete=record_reply, prelude=prelude, label=PRODUCT_ID,
        on_error=forget_message,
    )
    return StreamingResponse(stream, media_type="text/event-stream", headers=_SSE_HEADERS)


# ===========================================================================
# Guest list (CSV in/out)
# ===========================================================================


def _guests(store: session.SessionStore) -> List[Dict[str, Any]]:
    existing = store.get_result(PRODUCT_ID, _GUESTS_KEY)
    return existing if isinstance(existing, list) else []


def _guest_payload(guests: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {"guests": guests, "stats": pr.guest_list_stats(guests)}


@router.get("/guests")
def get_guests() -> Dict[str, Any]:
    return _guest_payload(_guests(session.get_store()))


class GuestsRequest(BaseModel):
    guests: List[Dict[str, Any]]


@router.put("/guests")
def put_guests(payload: GuestsRequest) -> Dict[str, Any]:
    """Replace the guest list with edited rows. Normalizes each row (via a CSV
    round-trip so party_size/rsvp are coerced) and caps the count."""
    _register_idle()
    if len(payload.guests) > config.WEDDING_MAX_GUESTS:
        raise HTTPException(
            status_code=422,
            detail=f"the guest list is too large (> {config.WEDDING_MAX_GUESTS} rows)",
        )
    # Round-trip through the CSV serializer/parser so the stored rows are
    # canonical (same normalization the import path applies).
    guests = pr.guests_from_csv(pr.guests_to_csv(payload.guests))
    session.get_store().record_result(PRODUCT_ID, _GUESTS_KEY, guests)
    log.info("wedding: guest list set to %d row(s)", len(guests))
    return _guest_payload(guests)


class GuestImportRequest(BaseModel):
    csv: str


@router.post("/guests/import")
def import_guests(payload: GuestImportRequest) -> Dict[str, Any]:
    _register_idle()
    try:
        guests = pr.guests_from_csv(payload.csv)
    except pr.GuestListError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    session.get_store().record_result(PRODUCT_ID, _GUESTS_KEY, guests)
    log.info("wedding: imported %d guest(s) from CSV", len(guests))
    return _guest_payload(guests)


@router.get("/guests/export")
def export_guests() -> Dict[str, Any]:
    guests = _guests(session.get_store())
    text = pr.guests_to_csv(guests)
    data_url = "data:text/csv;base64," + base64.b64encode(text.encode("utf-8")).decode("ascii")
    return {"filename": "wedding_guest_list.csv", "data_url": data_url, "rows": len(guests)}


# ===========================================================================
# POST /invitation -- Flux background + Pillow overlay (background job)
# ===========================================================================


class InvitationRequest(BaseModel):
    couple_names: str
    style: Optional[str] = None
    date: str = ""
    time: str = ""
    venue: str = ""
    headline: str = "Together with their families"
    message: str = "request the pleasure of your company"
    rsvp: str = ""


def _run_invitation_job(job: jobs.WeddingJob, fields: inv.InvitationFields, style_id: Optional[str]) -> None:
    manager = model_manager.get_manager()
    job.mark_running(phase="Designing the invitation…")

    def on_progress(fraction: float, phase: str) -> None:
        job.update(progress=fraction, phase=phase)
        _touch_idle()

    try:
        result = inv.render_invitation(
            fields, style_id=style_id, save_dir=_results_dir(f"invitation/{job.id}"),
            manager=manager, on_progress=on_progress,
        )
    except inv.InvitationError as exc:
        log.warning("wedding invitation job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return
    safe = _safe_filename(fields.couple_names or "invitation")
    job.update_meta(style=result.style_id, est_vram_gb=manager.estimated_vram_gb())
    job.complete(
        {
            "invitation": _download_payload(result.png_bytes, f"{safe}_invitation.png", PNG_MIME),
            "style": result.style_id,
            "style_name": result.meta.get("style_name"),
            "width": result.width, "height": result.height,
        },
        phase=f"Invitation ready ({result.meta.get('style_name')})",
    )
    log.info("wedding invitation job %s: complete (style=%s)", job.id, result.style_id)


@router.post("/invitation", response_model=JobResponse)
def make_invitation(payload: InvitationRequest) -> JobResponse:
    try:
        fields = inv.InvitationFields(
            couple_names=payload.couple_names, date=payload.date, time=payload.time,
            venue=payload.venue, headline=payload.headline, message=payload.message,
            rsvp=payload.rsvp,
        ).normalized()
        style = inv.resolve_style(payload.style)
        inv.lay_out_wording(fields, config.WEDDING_INVITE_WIDTH, config.WEDDING_INVITE_HEIGHT)  # fits?
    except inv.InvitationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _register_idle()
    job = _start_job(
        "invitation",
        {"style": style["id"], "couple_names": fields.couple_names},
        lambda j: _run_invitation_job(j, fields, style["id"]),
    )
    return _to_response(job)


# ===========================================================================
# POST /photo -- a reused Image Studio recipe (background job)
# ===========================================================================


class PhotoRequest(BaseModel):
    preset: str = config.WEDDING_DEFAULT_PHOTO_PRESET
    image: str  # base64 data URL
    prompt: str = ""   # required for replacebg (the new background description)
    scale: int = 2     # for enhance (2 or 4)


def _run_photo_job(job: jobs.WeddingJob, req: PhotoRequest) -> None:
    manager = model_manager.get_manager()
    job.mark_running(phase="Preparing the photo…")

    def on_progress(fraction: float, phase: str) -> None:
        job.update(progress=fraction, phase=phase)
        _touch_idle()

    try:
        result = photo_tools.run_photo_tool(
            req.preset, req.image, save_dir=_results_dir(f"photo/{job.id}"),
            prompt=req.prompt, scale=req.scale, manager=manager, on_progress=on_progress,
        )
    except photo_tools.PhotoToolError as exc:
        log.warning("wedding photo job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return
    ext = "png" if result.mime == "image/png" else result.mime.split("/")[-1]
    job.update_meta(
        preset=result.preset_id, passes=result.passes,
        base_independent=result.base_independent, est_vram_gb=manager.estimated_vram_gb(),
    )
    job.complete(
        {
            "photo": _download_payload(result.image.data, f"wedding_{result.preset_id}.{ext}", result.mime),
            "preset": result.preset_id,
            "preset_name": result.meta.get("preset_name"),
            "passes": result.passes,
            "base_independent": result.base_independent,
        },
        phase=f"Photo ready ({result.meta.get('preset_name')})",
    )
    log.info("wedding photo job %s: complete (%s, passes=%s)", job.id, result.preset_id, result.passes)


@router.post("/photo", response_model=JobResponse)
def edit_photo(payload: PhotoRequest) -> JobResponse:
    try:
        preset = photo_tools.resolve_preset(payload.preset)
    except photo_tools.UnknownPresetError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not (payload.image or "").strip():
        raise HTTPException(status_code=422, detail="an image is required")
    if preset["recipe"] == "replacebg" and not (payload.prompt or "").strip():
        raise HTTPException(
            status_code=422, detail="a description of the new background is required for 'replacebg'"
        )
    _register_idle()
    job = _start_job(
        "photo", {"preset": preset["id"]}, lambda j: _run_photo_job(j, payload)
    )
    return _to_response(job)


# ===========================================================================
# POST /music -- an ACE-Step song from a wedding-tuned preset (background job)
# ===========================================================================


class MusicRequest(BaseModel):
    preset: str = config.WEDDING_DEFAULT_MUSIC_PRESET
    prompt: str = ""            # overrides/augments the preset prompt if given
    duration_s: Optional[float] = None
    instrumental: Optional[bool] = None
    seed: Optional[int] = None


def _resolve_music(req: MusicRequest) -> Dict[str, Any]:
    presets = config.WEDDING_MUSIC_PRESETS
    preset = presets.get((req.preset or "").strip() or config.WEDDING_DEFAULT_MUSIC_PRESET)
    if preset is None:
        raise HTTPException(
            status_code=422,
            detail=f"unknown music preset '{req.preset}' -- must be one of {list(presets)}",
        )
    prompt = (req.prompt or "").strip() or preset["prompt"]
    if req.prompt.strip() and preset["prompt"] not in prompt:
        # Blend the couple's extra words with the preset's tuned prompt.
        prompt = f"{preset['prompt']}, {req.prompt.strip()}"
    duration = req.duration_s if req.duration_s is not None else preset["duration_s"]
    duration = max(config.WEDDING_MUSIC_MIN_DURATION_S,
                   min(config.WEDDING_MUSIC_MAX_DURATION_S, float(duration)))
    instrumental = preset["instrumental"] if req.instrumental is None else bool(req.instrumental)
    return {"preset_id": req.preset, "preset_name": preset["name"], "prompt": prompt,
            "duration_s": duration, "instrumental": instrumental}


def _swap_to_music(manager: model_manager.ModelManager) -> None:
    """Unload whatever other Wedding engine is resident (the planner's VLM,
    the invitation's Flux base, a photo tool) before ACE-Step loads (KI-135).
    `music.acquire` swaps out only Audio Studio's own engines, so without this
    the VLM stayed resident beside ACE-Step, against Wedding's one engine at a
    time (§7.1) -- the same swap `planner.acquire_vlm` and the invitation and
    photo tools do for their engines."""
    status = manager.status()
    others = set(status["loaded_models"]) - {config.WEDDING_MUSIC_KEY}
    if status["active_product"] == PRODUCT_ID and others:
        log.info(
            "Wedding: swapping engine -- unloading %s before loading '%s' "
            "(one engine at a time, §7.1)",
            sorted(others), config.WEDDING_MUSIC_KEY,
        )
        manager.unload_product(PRODUCT_ID)


def _run_music_job(job: jobs.WeddingJob, spec: Dict[str, Any], seed: Optional[int]) -> None:
    manager = model_manager.get_manager()
    job.mark_running(phase=f"Composing the {spec['preset_name']}…")
    _swap_to_music(manager)

    def on_progress(fraction: float, phase: str) -> None:
        job.update(progress=fraction, phase=phase)
        _touch_idle()

    out_path = _results_dir(f"music/{job.id}") / "wedding_song.wav"
    try:
        result = music_engine.generate(
            spec["prompt"], duration=spec["duration_s"], seed=seed,
            instrumental=spec["instrumental"], out_path=out_path,
            product_id=PRODUCT_ID, on_progress=on_progress, manager=manager,
        )
    except music_engine.MusicError as exc:
        log.warning("wedding music job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return
    wav_bytes = Path(result.wav_path).read_bytes()
    safe = _safe_filename(spec["preset_name"] or "wedding_song")
    job.update_meta(
        preset=spec["preset_id"], backend=result.backend, seed=result.seed,
        duration_s=round(result.duration_s, 2), est_vram_gb=manager.estimated_vram_gb(),
    )
    job.complete(
        {
            "song": _download_payload(wav_bytes, f"{safe}.wav", WAV_MIME),
            "preset": spec["preset_id"], "preset_name": spec["preset_name"],
            "duration_s": round(result.duration_s, 2), "seed": result.seed,
            "backend": result.backend, "mp3_note": config.WEDDING_MP3_UNAVAILABLE_NOTE,
        },
        phase=f"Song ready — {spec['preset_name']} (~{result.duration_s:.0f}s)",
    )
    log.info(
        "wedding music job %s: complete (%s, %.1fs, backend=%s, est VRAM %.2fGB)",
        job.id, spec["preset_id"], result.duration_s, result.backend, manager.estimated_vram_gb(),
    )


@router.post("/music", response_model=JobResponse)
def make_music(payload: MusicRequest) -> JobResponse:
    spec = _resolve_music(payload)
    _register_idle()
    job = _start_job(
        "music",
        {"preset": spec["preset_id"], "duration_s": spec["duration_s"]},
        lambda j: _run_music_job(j, spec, payload.seed),
    )
    return _to_response(job)
