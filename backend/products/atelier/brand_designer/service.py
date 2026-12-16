"""service.py -- Brand Designer API router (owner request, 2026-12-08).

Mounted under `/api/atelier/brand_designer/...` by
`backend/products/atelier/__init__.py`. Three steps, each usable on its own:

    GET  /config       logo styles, moods, fonts (and which files were found),
                       palette roles, limits, the honest note
    POST /concept      the VLM writes a brand concept from the brief -> job
    POST /logos        Flux draws 1-4 text-free logo marks -> job
    POST /kit          Pillow builds the brand kit from the chosen mark (CPU,
                       answered directly)
    GET  /job/{id}     poll a concept/logo job

Models load only on submit, one at a time under the sub-module's own product
scope (`config.BRAND_PRODUCT_ID`): the VLM for /concept, Flux fp8 for /logos.
Jobs live in the ephemeral session and are wiped on leaving the sub-module.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend import comfy_driver, config, idle_policy, model_manager, session, vlm
from backend.products.atelier import design_jobs
from backend.products.atelier.brand_designer import concept, fonts, kit, logos

log = logging.getLogger("offline_ai.atelier.brand_designer")

router = APIRouter(prefix="/api/atelier/brand_designer", tags=["atelier_brand_designer"])

PRODUCT_ID = config.BRAND_PRODUCT_ID
FEATURE = "brand_designer"
JOB_PREFIX = "brand"


def _job_key(job_id: str) -> str:
    return f"brand_job:{job_id}"


def _touch() -> None:
    idle_policy.get_policy().touch(PRODUCT_ID, feature=FEATURE)


def _register_idle() -> None:
    idle_policy.get_policy().register_feature(PRODUCT_ID, FEATURE, idle_policy.STYLE_SERVICE)
    _touch()


def _results_dir(sub: str) -> Path:
    directory = session.get_store().temp_dir(PRODUCT_ID) / sub
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _start_job(kind: str, meta: Dict[str, Any], worker) -> design_jobs.DesignJob:
    job = design_jobs.new_job(JOB_PREFIX, kind, meta=meta)
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)
    design_jobs.run_in_thread(job, lambda: worker(job), product_id=PRODUCT_ID)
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


def _to_response(job: design_jobs.DesignJob) -> JobResponse:
    return JobResponse(**job.to_public())


@router.get("/job/{job_id}", response_model=JobResponse)
def get_job(job_id: str) -> JobResponse:
    job = session.get_store().get_result(PRODUCT_ID, _job_key(job_id))
    if not isinstance(job, design_jobs.DesignJob):
        raise HTTPException(
            status_code=404,
            detail=f"unknown or expired job '{job_id}' (jobs are wiped on leaving Brand Designer)",
        )
    return _to_response(job)


# ===========================================================================
# GET /config
# ===========================================================================


@router.get("/config")
def get_config() -> Dict[str, Any]:
    return {
        "logo_styles": [{"id": k, "name": v["name"]} for k, v in config.BRAND_LOGO_STYLES.items()],
        "default_logo_style": config.BRAND_DEFAULT_LOGO_STYLE,
        "moods": list(config.BRAND_MOODS),
        "fonts": fonts.catalog(),
        "default_font": config.BRAND_DEFAULT_FONT,
        "palette_roles": list(config.BRAND_PALETTE_ROLES),
        "placements": list(kit.PLACEMENTS),
        "max_candidates": config.BRAND_LOGO_MAX_CANDIDATES,
        "default_candidates": config.BRAND_LOGO_DEFAULT_CANDIDATES,
        "logo_size": config.BRAND_LOGO_SIZE,
        "note": config.BRAND_HONEST_NOTE,
    }


# ===========================================================================
# POST /concept -- the VLM writes the brand concept
# ===========================================================================


class ConceptRequest(BaseModel):
    product: str
    name: str = ""
    audience: str = ""
    moods: List[str] = Field(default_factory=list)
    colours: str = ""
    style: str = config.BRAND_DEFAULT_LOGO_STYLE
    tagline: str = ""


def _run_concept_job(job: design_jobs.DesignJob, brief: concept.BrandBrief) -> None:
    manager = model_manager.get_manager()
    job.mark_running(phase="Loading the language model…")
    try:
        concept.acquire_vlm(manager)
    except (vlm.VLMError, comfy_driver.ComfyError) as exc:
        job.fail(f"could not load the language model: {exc}")
        return
    _touch()
    job.update(progress=0.3, phase="Writing the brand concept…")
    author = concept.get_author()
    try:
        result = asyncio.run(author.author(brief))
    except (concept.ConceptError, vlm.VLMError) as exc:
        log.warning("brand concept job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return
    job.update_meta(backend=author.backend, loaded_models=list(manager.status()["loaded_models"]),
                    est_vram_gb=manager.estimated_vram_gb())
    job.complete({"concept": result}, phase=f"Concept ready for {result['name']}")
    log.info("brand concept job %s: complete (%s, name=%r)", job.id, author.backend, result["name"])


@router.post("/concept", response_model=JobResponse)
def make_concept(payload: ConceptRequest) -> JobResponse:
    try:
        brief = concept.BrandBrief(
            product=payload.product, name=payload.name, audience=payload.audience,
            moods=payload.moods, colours=payload.colours, style=payload.style, tagline=payload.tagline,
        ).normalized()
    except concept.BrandError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _register_idle()
    job = _start_job("concept", {"style": brief.style, "name": brief.name},
                     lambda j: _run_concept_job(j, brief))
    return _to_response(job)


# ===========================================================================
# POST /logos -- Flux draws text-free marks
# ===========================================================================


class LogosRequest(BaseModel):
    idea: str
    name: str = ""
    style: str = config.BRAND_DEFAULT_LOGO_STYLE
    moods: List[str] = Field(default_factory=list)
    palette: List[str] = Field(default_factory=list)  # hex codes, the mark's colours first
    count: Optional[int] = None
    seed: Optional[int] = None


def _run_logos_job(job: design_jobs.DesignJob, prompt: str, count: int, seed: int) -> None:
    manager = model_manager.get_manager()
    job.mark_running(phase="Loading Flux…")
    try:
        logos.acquire_flux(manager)
    except comfy_driver.ComfyError as exc:
        job.fail(f"could not load Flux: {exc}")
        return

    def on_progress(event: comfy_driver.ProgressEvent) -> None:
        if event.type == "progress" and event.max and event.main:
            job.update(progress=0.1 + 0.85 * event.value / event.max,
                       phase=f"Drawing {count} logo mark(s)… step {event.value}/{event.max}")
        _touch()

    job.update(progress=0.1, phase=f"Drawing {count} logo mark(s)…")
    try:
        images = logos.render_logos(prompt, count=count, seed=seed,
                                    save_dir=_results_dir(f"logos/{job.id}"), on_progress=on_progress)
    except comfy_driver.ComfyError as exc:
        log.warning("brand logos job %s failed: %s", job.id, exc)
        job.fail(f"logo generation failed: {exc}")
        return
    candidates = [
        design_jobs.download(data, f"logo_candidate_{i + 1}.png", "image/png") for i, data in enumerate(images)
    ]
    job.update_meta(loaded_models=list(manager.status()["loaded_models"]),
                    est_vram_gb=manager.estimated_vram_gb())
    job.complete({"candidates": candidates, "prompt": prompt, "seed": seed},
                 phase=f"{len(candidates)} logo mark(s) ready")
    log.info("brand logos job %s: %d candidate(s), seed %d", job.id, len(candidates), seed)


@router.post("/logos", response_model=JobResponse)
def make_logos(payload: LogosRequest) -> JobResponse:
    for i, hex_value in enumerate(payload.palette):
        if not concept._HEX.match((hex_value or "").strip()):
            raise HTTPException(status_code=422, detail=f"palette colour {i + 1} is not a hex code like #1F6F5C")
    moods = [m for m in (x.strip().lower() for x in payload.moods) if m in config.BRAND_MOODS]
    try:
        prompt = logos.build_logo_prompt(payload.idea, style=payload.style, moods=moods,
                                         palette=payload.palette, name=payload.name)
    except concept.BrandError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    count = logos.clamp_count(payload.count)
    seed = int(payload.seed) if payload.seed is not None else logos.new_seed()
    _register_idle()
    job = _start_job("logos", {"style": payload.style, "count": count, "seed": seed, "prompt": prompt},
                     lambda j: _run_logos_job(j, prompt, count, seed))
    return _to_response(job)


# ===========================================================================
# POST /kit -- the brand kit (Pillow, no model)
# ===========================================================================


class PaletteColour(BaseModel):
    hex: str
    name: str = ""
    role: str = ""


class KitRequest(BaseModel):
    logo: str  # data URL: a chosen candidate or the owner's own mark
    name: str
    tagline: str = ""
    palette: List[PaletteColour]
    font: str = config.BRAND_DEFAULT_FONT
    voice: str = ""
    style: str = ""
    product_photo: Optional[str] = None
    placement: str = "center"
    logo_scale: float = 0.3


@router.post("/kit")
def make_kit(payload: KitRequest) -> Dict[str, Any]:
    try:
        logo_bytes, _ = design_jobs.decode_image(payload.logo, field="logo")
        photo_bytes = None
        if payload.product_photo and payload.product_photo.strip():
            photo_bytes, _ = design_jobs.decode_image(payload.product_photo, field="product_photo")
        spec = kit.KitSpec(
            name=payload.name, tagline=payload.tagline,
            palette=[c.model_dump() for c in payload.palette], font=payload.font, voice=payload.voice,
            style=payload.style, placement=payload.placement, logo_scale=payload.logo_scale,
        )
        result = kit.build_kit(logo_bytes, spec, photo_bytes)
    except (design_jobs.ImageInputError, concept.BrandError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _register_idle()
    log.info("brand kit: %d file(s) for %r (fonts %s)", len(result.files), payload.name, result.fonts_used)
    return {
        "files": [
            dict(design_jobs.download(f.data, f.name, f.mime), label=f.label) for f in result.files
        ],
        "zip": design_jobs.download(result.zip_bytes, result.zip_name, "application/zip"),
        "fonts_used": result.fonts_used,
        "notes": result.notes,
    }
