"""service.py -- PPT Maker API router (Task 6.3).

`01_PROJECT_DESIGN.md` §7.2 item 5 + `dev_phases/PHASE_6_ATELIER.md` Task 6.3.
Mounted under `/api/atelier/ppt_maker/...` by
`backend/products/atelier/__init__.py`, alongside the picker shell (Task 6.1)
and the Language Teacher (Task 6.2). Every model-heavy call runs through the
Model Manager under PPT Maker's OWN product-scope
(`config.PPT_MAKER_PRODUCT_ID`), one engine at a time
(`slide_images.acquire_engine`).

The module-view flow (§7.2 "form -> editable outline -> render -> download"):

    GET    /config              tones, themes, slide bounds, PDF availability (form data)
    GET    /decks               session deck list (summaries)
    POST   /outline             VLM authors an outline (KB-grounded) -> job id (poll)
    GET    /deck/{id}            the full authored/edited deck
    PUT    /deck/{id}            persist the user's EDITED outline (validated)
    DELETE /deck/{id}            drop a deck from the session
    GET    /deck/{id}/export     download the outline as JSON
    POST   /import              import an outline JSON (validated) -> summary
    POST   /images              batch Flux slide images -> release -> job id (toggle)
    POST   /render              python-pptx (+ optional PDF) -> download data URLs -> job id
    GET    /job/{id}            shared poll for outline + images + render jobs

All decks + jobs + images live in the ephemeral `SessionStore` under the PPT
Maker product-scope and are wiped on leaving the sub-module (the picker's switch
hook, Task 6.1). Every download travels as an in-memory base64 `data:` URL -- no
separate file-serving route to path-traversal-guard.
"""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend import config, idle_policy, model_manager, session
from backend.products.atelier.ppt_maker import jobs
from backend.products.atelier.ppt_maker import outline as ol
from backend.products.atelier.ppt_maker import render_pptx, slide_images

log = logging.getLogger("offline_ai.atelier.ppt_maker")

router = APIRouter(prefix="/api/atelier/ppt_maker", tags=["atelier_ppt_maker"])

PRODUCT_ID = config.PPT_MAKER_PRODUCT_ID
FEATURE = "ppt_maker"

PPTX_MIME = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
PDF_MIME = "application/pdf"

# Session-results namespace keys (all wiped on leaving the sub-module).
_DECKS_KEY = "ppt_maker_decks"  # {deck_id: deck dict}, insertion-ordered


def _job_key(job_id: str) -> str:
    return f"ppt_maker_job:{job_id}"


def _images_key(deck_id: str) -> str:
    return f"ppt_maker_images:{deck_id}"


# ---------------------------------------------------------------------------
# Deck store (session-scoped, in-memory)
# ---------------------------------------------------------------------------


def _decks(store: session.SessionStore) -> Dict[str, Any]:
    existing = store.get_result(PRODUCT_ID, _DECKS_KEY)
    if not isinstance(existing, dict):
        existing = {}
        store.record_result(PRODUCT_ID, _DECKS_KEY, existing)
    return existing


def _store_deck(store: session.SessionStore, deck: Dict[str, Any]) -> None:
    decks = _decks(store)
    if deck["id"] not in decks and len(decks) >= config.PPT_MAKER_MAX_DECKS:
        raise HTTPException(
            status_code=422,
            detail=(
                f"deck library is full ({config.PPT_MAKER_MAX_DECKS} decks) -- "
                f"delete one before authoring/importing another"
            ),
        )
    decks[deck["id"]] = deck


def _get_deck_or_404(store: session.SessionStore, deck_id: str) -> Dict[str, Any]:
    deck = _decks(store).get(deck_id)
    if not isinstance(deck, dict):
        raise HTTPException(
            status_code=404,
            detail=f"unknown deck '{deck_id}' (decks are wiped on leaving PPT Maker)",
        )
    return deck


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


def _start_job(kind: str, meta: Dict[str, Any], worker) -> jobs.PPTJob:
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


def _to_response(job: jobs.PPTJob) -> JobResponse:
    return JobResponse(**job.to_public())


@router.get("/job/{job_id}", response_model=JobResponse)
def get_job(job_id: str) -> JobResponse:
    job = session.get_store().get_result(PRODUCT_ID, _job_key(job_id))
    if not isinstance(job, jobs.PPTJob):
        raise HTTPException(
            status_code=404,
            detail=f"unknown or expired job '{job_id}' (jobs are wiped on leaving PPT Maker)",
        )
    return _to_response(job)


# ---------------------------------------------------------------------------
# GET /config -- pure data for the form
# ---------------------------------------------------------------------------


@router.get("/config")
def get_config() -> Dict[str, Any]:
    return {
        "tones": list(config.PPT_MAKER_TONES),
        "default_tone": config.PPT_MAKER_DEFAULT_TONE,
        "themes": [
            {
                "id": tid,
                "name": t["name"],
                "description": t["description"],
                "accent_color": t["accent_color"],
                "background": t["background"],
            }
            for tid, t in config.PPT_MAKER_THEMES.items()
        ],
        "default_theme": config.PPT_MAKER_DEFAULT_THEME,
        "min_slides": config.PPT_MAKER_MIN_SLIDES,
        "max_slides": config.PPT_MAKER_MAX_SLIDES,
        "default_slides": config.PPT_MAKER_DEFAULT_SLIDES,
        "max_bullets": config.PPT_MAKER_MAX_BULLETS,
        "pdf_available": render_pptx.pdf_export_available(),
        "pdf_unavailable_note": config.PPT_MAKER_PDF_UNAVAILABLE_NOTE,
    }


# ---------------------------------------------------------------------------
# GET /decks  +  GET/PUT/DELETE /deck/{id}  +  export/import
# ---------------------------------------------------------------------------


@router.get("/decks")
def list_decks() -> Dict[str, Any]:
    decks = _decks(session.get_store())
    return {"decks": [ol.deck_summary(d) for d in decks.values()]}


@router.get("/deck/{deck_id}")
def get_deck(deck_id: str) -> Dict[str, Any]:
    return _get_deck_or_404(session.get_store(), deck_id)


class UpdateDeckRequest(BaseModel):
    deck: Dict[str, Any]


@router.put("/deck/{deck_id}")
def update_deck(deck_id: str, payload: UpdateDeckRequest) -> Dict[str, Any]:
    """Persist the user's EDITED outline before rendering (§7.2 "show the outline
    for user edit before rendering"). Re-validates; keeps the same id so cached
    images/jobs stay addressable, and drops any stale slide images since edits
    may have changed which slides carry an image-prompt."""
    store = session.get_store()
    _get_deck_or_404(store, deck_id)  # 404 if unknown
    _register_idle()
    edited = dict(payload.deck)
    edited["id"] = deck_id
    errors = ol.validate_deck(edited)
    if errors:
        raise HTTPException(
            status_code=422, detail={"message": "invalid deck", "errors": errors}
        )
    deck = ol.normalize_deck(edited)
    deck["id"] = deck_id
    _decks(store)[deck_id] = deck
    store.record_result(PRODUCT_ID, _images_key(deck_id), None)  # invalidate images
    log.info("ppt_maker: updated deck '%s' (%d slides)", deck_id, len(deck.get("slides", [])))
    return {"status": "ok", "deck": deck, "summary": ol.deck_summary(deck)}


@router.delete("/deck/{deck_id}")
def delete_deck(deck_id: str) -> Dict[str, Any]:
    decks = _decks(session.get_store())
    if deck_id not in decks:
        raise HTTPException(status_code=404, detail=f"unknown deck '{deck_id}'")
    decks.pop(deck_id, None)
    return {"status": "ok", "deleted": deck_id}


@router.get("/deck/{deck_id}/export")
def export_deck(deck_id: str) -> Dict[str, Any]:
    deck = _get_deck_or_404(session.get_store(), deck_id)
    text = ol.deck_to_json(deck)
    data_url = "data:application/json;base64," + base64.b64encode(
        text.encode("utf-8")
    ).decode("ascii")
    safe = _safe_filename(deck.get("title") or "deck")
    return {"filename": f"{safe or 'deck'}.oaideck.json", "data_url": data_url}


class ImportRequest(BaseModel):
    deck: Dict[str, Any]


@router.post("/import")
def import_deck(payload: ImportRequest) -> Dict[str, Any]:
    _register_idle()
    try:
        deck = ol.deck_from_json(ol.deck_to_json(payload.deck))
    except ol.DeckValidationError as exc:
        raise HTTPException(
            status_code=422, detail={"message": "invalid deck", "errors": exc.errors}
        ) from exc
    except ol.OutlineError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _store_deck(session.get_store(), deck)
    log.info("ppt_maker: imported deck '%s' (%s)", deck["id"], deck.get("title"))
    return {"status": "ok", "summary": ol.deck_summary(deck)}


# ---------------------------------------------------------------------------
# POST /outline -- the VLM authors an outline (KB-grounded, background job)
# ---------------------------------------------------------------------------


class OutlineRequest(BaseModel):
    topic: str
    audience: str = "a general audience"
    slide_count: int = config.PPT_MAKER_DEFAULT_SLIDES
    tone: str = config.PPT_MAKER_DEFAULT_TONE
    source_notes: str = ""


def _run_outline_job(job: jobs.PPTJob, spec: ol.DeckSpec) -> None:
    manager = model_manager.get_manager()
    job.mark_running(phase=f"Grounding & authoring outline: {spec.topic}…")
    # Ground the source notes on the shared KB (a no-op when the KB is empty).
    try:
        grounding_context, sources = ol.ground_source_notes(spec)
    except Exception:  # noqa: BLE001 -- grounding must never break authoring
        log.exception("ppt_maker: KB grounding failed -- authoring from topic alone")
        grounding_context, sources = "", []
    # Lazy-load the VLM on submit (real mode needs it; the mock author ignores
    # it but the acquire demonstrates the lazy-load + product scope).
    slide_images.acquire_engine(config.PPT_MAKER_VLM_KEY, manager=manager)
    _touch_idle()
    job.update(phase=f"Authoring {spec.slide_count}-slide outline…")
    author = ol.get_author()
    try:
        import asyncio

        deck = asyncio.run(author.author(spec, grounding_context=grounding_context))
    except ol.OutlineError as exc:
        log.warning("ppt_maker outline job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return
    try:
        _store_deck(session.get_store(), deck)
    except HTTPException as exc:
        job.fail(str(exc.detail))
        return
    job.update_meta(
        backend=author.backend,
        grounded=bool(grounding_context),
        sources=sources,
        est_vram_gb=manager.estimated_vram_gb(),
        loaded_models=list(manager.status()["loaded_models"]),
    )
    job.complete(
        {"deck": deck, "summary": ol.deck_summary(deck), "sources": sources},
        phase=f"Outlined “{deck.get('title')}” ({len(deck.get('slides', []))} slides)",
    )
    log.info(
        "ppt_maker outline job %s: complete (%s, deck '%s', grounded=%s, est VRAM %.2fGB)",
        job.id, author.backend, deck["id"], bool(grounding_context), manager.estimated_vram_gb(),
    )


@router.post("/outline", response_model=JobResponse)
def outline(payload: OutlineRequest) -> JobResponse:
    try:
        spec = ol.DeckSpec(
            topic=payload.topic,
            audience=payload.audience,
            slide_count=payload.slide_count,
            tone=payload.tone,
            source_notes=payload.source_notes,
        ).normalized()
    except ol.OutlineError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _register_idle()
    job = _start_job(
        "outline",
        {"topic": spec.topic, "slide_count": spec.slide_count, "tone": spec.tone},
        lambda j: _run_outline_job(j, spec),
    )
    return _to_response(job)


# ---------------------------------------------------------------------------
# POST /images -- batch Flux slide images (toggle) -> release
# ---------------------------------------------------------------------------


class ImagesRequest(BaseModel):
    deck_id: str
    slide_indices: Optional[List[int]] = None  # None == every image-prompt slide
    force: bool = False  # re-render even if cached


def _run_images_job(
    job: jobs.PPTJob, deck: Dict[str, Any], only_indices: Optional[List[int]]
) -> None:
    manager = model_manager.get_manager()
    job.mark_running(phase="Preparing slide images…")

    def on_progress(fraction: float, phase: str) -> None:
        job.update(progress=fraction, phase=phase)
        _touch_idle()

    try:
        images = slide_images.render_slide_images(
            deck,
            save_dir=_results_dir(f"images/{job.id}"),
            manager=manager,
            on_progress=on_progress,
            only_indices=only_indices,
        )
    except slide_images.SlideImageError as exc:
        log.warning("ppt_maker images job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    # Merge into the deck's cached image set (a per-slide regenerate replaces
    # just its own entry) so a later render picks up every generated image.
    store = session.get_store()
    cache_key = _images_key(deck["id"])
    cached = store.get_result(PRODUCT_ID, cache_key)
    by_index: Dict[int, Dict[str, Any]] = {}
    if isinstance(cached, list):
        by_index = {img["slide_index"]: img for img in cached}
    for img in images:
        by_index[img["slide_index"]] = img
    merged = [by_index[i] for i in sorted(by_index)]
    store.record_result(PRODUCT_ID, cache_key, merged)

    job.update_meta(images=len(images), total_cached=len(merged),
                    est_vram_gb=manager.estimated_vram_gb())
    job.complete(
        {"images": merged, "generated": len(images)},
        phase=f"Ready — {len(images)} image(s) generated, {len(merged)} total",
    )
    log.info(
        "ppt_maker images job %s: complete (%d generated, %d cached, est VRAM %.2fGB)",
        job.id, len(images), len(merged), manager.estimated_vram_gb(),
    )


@router.post("/images", response_model=JobResponse)
def images(payload: ImagesRequest) -> JobResponse:
    store = session.get_store()
    deck = _get_deck_or_404(store, payload.deck_id)
    slots = ol.image_prompt_slides(deck)
    if not slots:
        raise HTTPException(
            status_code=422,
            detail="this deck has no slides with an image-prompt to generate",
        )
    _register_idle()

    # Serve fully-cached results without running Flux, unless force / a targeted
    # regenerate was asked for.
    if not payload.force and payload.slide_indices is None:
        cached = store.get_result(PRODUCT_ID, _images_key(payload.deck_id))
        if isinstance(cached, list) and len(cached) == len(slots):
            job = jobs.new_job("images", meta={"cached": True})
            job.complete(
                {"images": cached, "generated": 0},
                phase=f"Ready (cached) — {len(cached)} image(s)",
            )
            store.record_result(PRODUCT_ID, _job_key(job.id), job)
            return _to_response(job)

    job = _start_job(
        "images",
        {"deck_id": payload.deck_id, "slide_indices": payload.slide_indices},
        lambda j: _run_images_job(j, deck, payload.slide_indices),
    )
    return _to_response(job)


# ---------------------------------------------------------------------------
# POST /render -- python-pptx (+ optional PDF) -> download data URLs
# ---------------------------------------------------------------------------


class RenderRequest(BaseModel):
    deck_id: str
    theme: Optional[str] = None
    include_images: bool = True
    include_pdf: bool = False


def _run_render_job(job: jobs.PPTJob, deck: Dict[str, Any], req: RenderRequest) -> None:
    job.mark_running(phase="Rendering .pptx…")
    store = session.get_store()

    # Gather cached slide images (if any + requested) into {index: png_bytes}.
    images: Dict[int, bytes] = {}
    if req.include_images:
        cached = store.get_result(PRODUCT_ID, _images_key(deck["id"]))
        if isinstance(cached, list):
            from backend import vlm  # shared image data-URL helper

            for img in cached:
                try:
                    raw, _ = vlm.data_url_to_image_bytes(img["data_url"])
                    images[int(img["slide_index"])] = raw
                except Exception:  # noqa: BLE001 -- a bad cached image just gets skipped
                    log.warning("ppt_maker: skipping unreadable cached image for slide %s",
                                img.get("slide_index"))

    out_dir = _results_dir(f"render/{job.id}")
    safe = _safe_filename(deck.get("title") or "deck")
    try:
        pptx_path = render_pptx.render_deck(
            deck, out_path=out_dir / f"{safe}.pptx", theme=req.theme, images=images
        )
    except render_pptx.RenderError as exc:
        log.warning("ppt_maker render job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    result: Dict[str, Any] = {
        "pptx": _download_payload(pptx_path, f"{safe}.pptx", PPTX_MIME),
        "pdf": None,
        "pdf_note": "",
        "theme": render_pptx.resolve_theme(req.theme or deck.get("theme"))["id"],
        "image_count": len(images),
    }

    if req.include_pdf:
        job.update(phase="Exporting PDF via LibreOffice…")
        try:
            pdf_path = render_pptx.export_pdf(pptx_path, out_dir=out_dir)
            result["pdf"] = _download_payload(pdf_path, f"{safe}.pdf", PDF_MIME)
        except render_pptx.PdfExportUnavailableError as exc:
            # No LibreOffice on PATH -> documented pptx-only fallback (§7.2).
            result["pdf_note"] = str(exc)
            log.info("ppt_maker render job %s: PDF unavailable -- pptx-only (%s)", job.id, exc)
        except render_pptx.RenderError as exc:
            # LibreOffice present but the conversion failed -> pptx-only, honest note.
            result["pdf_note"] = (
                f"{config.PPT_MAKER_PDF_UNAVAILABLE_NOTE} (conversion error: {exc})"
            )
            log.warning("ppt_maker render job %s: PDF conversion failed -- pptx-only (%s)", job.id, exc)

    job.update_meta(
        pptx_bytes=pptx_path.stat().st_size,
        pdf=bool(result["pdf"]),
        theme=result["theme"],
        images=len(images),
    )
    job.complete(
        result,
        phase="Deck ready — download .pptx"
        + (" / .pdf" if result["pdf"] else ""),
    )
    log.info(
        "ppt_maker render job %s: complete (theme=%s, %d image(s), pdf=%s)",
        job.id, result["theme"], len(images), bool(result["pdf"]),
    )


@router.post("/render", response_model=JobResponse)
def render(payload: RenderRequest) -> JobResponse:
    store = session.get_store()
    deck = _get_deck_or_404(store, payload.deck_id)
    _register_idle()
    job = _start_job(
        "render",
        {"deck_id": payload.deck_id, "theme": payload.theme, "include_pdf": payload.include_pdf},
        lambda j: _run_render_job(j, deck, payload),
    )
    return _to_response(job)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _safe_filename(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in (name or "deck"))[:48]


def _download_payload(path: Path, filename: str, mime: str) -> Dict[str, Any]:
    data = Path(path).read_bytes()
    data_url = f"data:{mime};base64," + base64.b64encode(data).decode("ascii")
    return {"filename": filename, "data_url": data_url, "bytes": len(data)}
