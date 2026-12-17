"""service.py -- Clothes Designer API router (owner request, 2026-12-08).

Mounted under `/api/atelier/clothes_designer/...` by
`backend/products/atelier/__init__.py`. The flow is three steps:

    GET  /config      pieces, options per piece, cuts/occasions/styles,
                      mask modes, limits, the honest note
    POST /analyze     the VLM reads the full-body photo -> suggestions (job)
    POST /design      Flux draws each chosen piece on a plain background,
                      1-3 variants per piece (job)
    POST /tryon       the chosen garments go onto the person, one CatVTON
                      pass per piece, optional 2x upscale (job)
    GET  /job/{id}    poll any of them

Models load on submit, one at a time under the sub-module's product scope
(`config.CLOTHES_PRODUCT_ID`). Photos, designs and jobs are session-only and
wiped on leaving the sub-module.
"""

from __future__ import annotations

import asyncio
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend import comfy_driver, config, idle_policy, model_manager, session, vlm
from backend.products.atelier import design_jobs
from backend.products.atelier.clothes_designer import catalog, stylist, tryon

log = logging.getLogger("offline_ai.atelier.clothes_designer")

router = APIRouter(prefix="/api/atelier/clothes_designer", tags=["atelier_clothes_designer"])

PRODUCT_ID = config.CLOTHES_PRODUCT_ID
FEATURE = "clothes_designer"
JOB_PREFIX = "clothes"
T2I_WORKFLOW = tryon.IMAGE_WORKFLOWS / "generate_t2i.json"


def _job_key(job_id: str) -> str:
    return f"clothes_job:{job_id}"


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
            detail=f"unknown or expired job '{job_id}' (jobs are wiped on leaving Clothes Designer)",
        )
    return _to_response(job)


@router.get("/config")
def get_config() -> Dict[str, Any]:
    payload = catalog.catalog_payload()
    payload.update({
        "mask_modes": list(config.CLOTHES_MASK_MODES),
        "default_mask_mode": config.CLOTHES_DEFAULT_MASK_MODE,
        "max_variants": config.CLOTHES_MAX_VARIANTS,
        "default_variants": config.CLOTHES_DEFAULT_VARIANTS,
        "garment_size": {"width": config.CLOTHES_GARMENT_WIDTH, "height": config.CLOTHES_GARMENT_HEIGHT},
        "upscale_scale": config.CLOTHES_UPSCALE_SCALE,
        "note": config.CLOTHES_HONEST_NOTE,
    })
    return payload


# ===========================================================================
# POST /analyze -- the VLM reads the photo
# ===========================================================================


class AnalyzeRequest(BaseModel):
    photo: str


def _run_analyze_job(job: design_jobs.DesignJob, photo: str) -> None:
    manager = model_manager.get_manager()
    job.mark_running(phase="Loading the vision model…")
    try:
        stylist.acquire_vlm(manager)
    except (vlm.VLMError, comfy_driver.ComfyError) as exc:
        job.fail(f"could not load the vision model: {exc}")
        return
    _touch()
    job.update(progress=0.3, phase="Reading the photo…")
    author = stylist.get_stylist()
    try:
        analysis = asyncio.run(author.analyze(photo))
    except (stylist.StylistError, vlm.VLMError) as exc:
        log.warning("clothes analyze job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return
    job.update_meta(backend=author.backend, loaded_models=list(manager.status()["loaded_models"]))
    job.complete({"analysis": analysis}, phase="Suggestions ready")


@router.post("/analyze", response_model=JobResponse)
def analyze(payload: AnalyzeRequest) -> JobResponse:
    try:
        design_jobs.decode_image(payload.photo, field="photo")
    except design_jobs.ImageInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _register_idle()
    job = _start_job("analyze", {}, lambda j: _run_analyze_job(j, payload.photo))
    return _to_response(job)


# ===========================================================================
# POST /design -- Flux draws each piece
# ===========================================================================


class PieceIn(BaseModel):
    piece: str
    options: Dict[str, str] = Field(default_factory=dict)
    colour: str = ""
    details: str = ""


class DesignRequest(BaseModel):
    pieces: List[PieceIn]
    cut: str = "unisex"
    occasion: str = "everyday"
    style: str = "classic"
    variants: Optional[int] = None
    seed: Optional[int] = None


def _design_params(prompt: str, *, seed: int, count: int) -> Dict[str, dict]:
    return {
        "title:Positive Prompt": {"text": prompt},
        "title:Negative Prompt": {"text": config.CLOTHES_GARMENT_NEGATIVE_PROMPT},
        "title:Flux Guidance": {"guidance": float(config.CLOTHES_GARMENT_GUIDANCE)},
        "title:Sampler": {"seed": int(seed), "steps": int(config.CLOTHES_GARMENT_STEPS), "denoise": 1.0},
        "title:Empty Latent": {"width": config.CLOTHES_GARMENT_WIDTH,
                               "height": config.CLOTHES_GARMENT_HEIGHT, "batch_size": int(count)},
    }


def _run_design_job(job: design_jobs.DesignJob, outfit: catalog.OutfitSpec, variants: int, seed: int) -> None:
    manager = model_manager.get_manager()
    job.mark_running(phase="Loading Flux…")
    try:
        design_jobs.acquire_only(manager, PRODUCT_ID, [config.CLOTHES_DESIGN_KEY], config.CLOTHES_ENGINE_KEYS)
    except comfy_driver.ComfyError as exc:
        job.fail(f"could not load Flux: {exc}")
        return
    pieces_out = []
    total = len(outfit.pieces)
    for i, piece in enumerate(outfit.pieces):
        job.update(progress=0.05 + 0.9 * i / total, phase=f"Designing the {piece.name.lower()} ({i + 1}/{total})…")
        _touch()
        prompt = catalog.garment_prompt(piece, outfit)
        try:
            images = comfy_driver.run_workflow(
                T2I_WORKFLOW, _design_params(prompt, seed=seed + i, count=variants),
                save_dir=_results_dir(f"design/{job.id}/{piece.piece}"), workflow_name="clothes_design",
            )
        except comfy_driver.ComfyError as exc:
            log.warning("clothes design job %s failed on %s: %s", job.id, piece.piece, exc)
            job.fail(f"designing the {piece.name.lower()} failed: {exc}")
            return
        if not images:
            job.fail(f"designing the {piece.name.lower()} returned no image")
            return
        pieces_out.append({
            "piece": piece.piece, "name": piece.name, "category": piece.category,
            "description": catalog.describe(piece), "prompt": prompt, "options": piece.options,
            "colour": piece.colour, "details": piece.details,
            "variants": [design_jobs.download(img.data, f"{piece.piece}_{n + 1}.png", "image/png")
                         for n, img in enumerate(images[:variants])],
        })
    job.update_meta(loaded_models=list(manager.status()["loaded_models"]),
                    est_vram_gb=manager.estimated_vram_gb())
    job.complete({"pieces": pieces_out, "seed": seed, "cut": outfit.cut, "occasion": outfit.occasion,
                  "style": outfit.style},
                 phase=f"Designed {total} piece(s)")


@router.post("/design", response_model=JobResponse)
def design(payload: DesignRequest) -> JobResponse:
    try:
        outfit = catalog.OutfitSpec(
            pieces=[catalog.PieceSpec(piece=p.piece, options=p.options, colour=p.colour, details=p.details)
                    for p in payload.pieces],
            cut=payload.cut, occasion=payload.occasion, style=payload.style,
        ).normalized()
    except catalog.ClothesError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    variants = config.CLOTHES_DEFAULT_VARIANTS if payload.variants is None else \
        max(1, min(config.CLOTHES_MAX_VARIANTS, int(payload.variants)))
    seed = int(payload.seed) if payload.seed is not None else random.randint(0, 2**31 - 1)
    _register_idle()
    job = _start_job("design", {"pieces": [p.piece for p in outfit.pieces], "variants": variants, "seed": seed},
                     lambda j: _run_design_job(j, outfit, variants, seed))
    return _to_response(job)


# ===========================================================================
# POST /tryon -- the garments go onto the person
# ===========================================================================


class GarmentIn(BaseModel):
    piece: str
    image: str
    description: str = ""
    length: str = ""  # the design's length; a long coat gets a longer area (KI-214)


class TryOnRequest(BaseModel):
    photo: str
    garments: List[GarmentIn]
    mask_mode: str = config.CLOTHES_DEFAULT_MASK_MODE
    upscale: bool = True


def _run_tryon_job(job: design_jobs.DesignJob, person: bytes, garments: List[tryon.Garment],
                   mask_mode: str, upscale: bool) -> None:
    manager = model_manager.get_manager()
    job.mark_running(phase="Preparing the try-on…")

    def on_phase(fraction: float, phase: str) -> None:
        job.update(progress=fraction, phase=phase)
        _touch()

    try:
        result = tryon.run_chain(person, garments, mask_mode=mask_mode, upscale=upscale,
                                 save_dir=_results_dir(f"tryon/{job.id}"), on_phase=on_phase, manager=manager)
    except (tryon.TryOnError, comfy_driver.ComfyError) as exc:
        log.warning("clothes try-on job %s failed: %s", job.id, exc)
        job.fail(f"the try-on failed: {exc}")
        return
    job.update_meta(model_order=result.model_order, loaded_models=list(manager.status()["loaded_models"]),
                    mask_sources={s.piece: s.mask_source for s in result.steps},
                    render_mode=config.component_mode("comfy"))
    job.complete({
        "image": design_jobs.download(result.final_png, "try_on.png", "image/png"),
        "width": result.width, "height": result.height,
        "steps": [
            {"piece": s.piece, "category": s.category, "mask_source": s.mask_source,
             "mask": design_jobs.download(s.mask_png, f"mask_{s.piece}.png", "image/png"),
             "image": design_jobs.download(s.image_png, f"after_{s.piece}.png", "image/png")}
            for s in result.steps
        ],
        "notes": result.notes,
    }, phase=f"Tried on {len(result.steps)} piece(s)")


@router.post("/tryon", response_model=JobResponse)
def try_on(payload: TryOnRequest) -> JobResponse:
    mask_mode = (payload.mask_mode or "").strip() or config.CLOTHES_DEFAULT_MASK_MODE
    if mask_mode not in config.CLOTHES_MASK_MODES:
        raise HTTPException(status_code=422, detail=f"mask_mode must be one of {list(config.CLOTHES_MASK_MODES)}")
    if not payload.garments or len(payload.garments) > len(config.CLOTHES_PIECES):
        raise HTTPException(status_code=422, detail="choose 1 to 4 garments to try on")
    pieces = [g.piece.strip().lower() for g in payload.garments]
    unknown = [p for p in pieces if p not in config.CLOTHES_PIECES]
    if unknown:
        raise HTTPException(status_code=422, detail=f"unknown piece(s) {unknown}")
    if len(set(pieces)) != len(pieces):
        raise HTTPException(status_code=422, detail="each piece can be tried on only once")
    if "dress" in pieces and ({"top", "bottom"} & set(pieces)):
        raise HTTPException(status_code=422, detail="a dress replaces the top and bottom -- not both")
    try:
        lengths = [catalog.clean_length(piece, g.length) for piece, g in zip(pieces, payload.garments)]
    except catalog.ClothesError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    try:
        person, _ = design_jobs.decode_image(payload.photo, field="photo")
        garments = [
            tryon.Garment(piece=piece, image=design_jobs.decode_image(g.image, field=f"{piece} garment")[0],
                          description=g.description, length=length)
            for piece, g, length in zip(pieces, payload.garments, lengths)
        ]
    except design_jobs.ImageInputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _register_idle()
    job = _start_job("tryon", {"pieces": catalog.tryon_order(pieces), "mask_mode": mask_mode,
                               "upscale": bool(payload.upscale)},
                     lambda j: _run_tryon_job(j, person, garments, mask_mode, bool(payload.upscale)))
    return _to_response(job)
