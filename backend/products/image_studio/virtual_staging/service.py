"""service.py -- Virtual Staging API router (Phase 3, the #1-priority workflow).

`01_PROJECT_DESIGN.md` §4.2 "Virtual Staging" + §4.4's staging journey (upload a
room photo -> structure extracted -> furnish/restyle/exterior / Place My
Furniture / multi-view -> refine -> upscale -> export with the AB-723 disclosure
+ retained original). Mounted in `backend/main.py` under the staging prefix.

Task 3.1 (this file) wires the FIRST step -- **structure extraction**:

    POST /api/image_studio/staging/structure              [REAL contract, mock-runnable]
        one room photo -> the line + depth control maps that lock geometry,
        cached per upload so every later staging op reuses them. Returns the
        shared image-job shape; a CACHE HIT returns an already-complete job
        WITHOUT loading any model or re-preprocessing (the "second op skips
        preprocessing" guarantee).
    GET  /api/image_studio/staging/structure/{key}/map/{which}   [debug]
        the extracted maps as raw PNGs (which in source|line|depth) so
        extraction quality is inspectable in a browser tab / the manual test.

Later 3.x tasks add the furnish/restyle/exterior, place-furniture, multi-view,
refine/upscale, and disclosure-export endpoints alongside these.

The heavy lifting lives in `structure.py` (the mock/real preprocessing contract
+ the per-upload cache); this module is the thin HTTP layer: decode the upload,
lazy-load EXACTLY the small base-independent preprocessor set (`image_structure`
-- never the Flux base) through the Model Manager on a cache MISS, run the
extraction in the shared pollable image-job, and serve the maps. It reuses Image
Studio's job shape + the shared `GET /api/image_studio/job/{id}` poll (jobs are
stored in the SAME `image_studio` session, so a page-exit wipe drops them too --
`01_PROJECT_DESIGN.md` §4.4 "Live inputs/outputs are wiped on exit").

Sandbox note (`dev_phases/01_SANDBOX_WORKFLOW.md`): every line here is real
Python and runs in the sandbox; the only model touchpoint is `structure.py`'s
preprocessing contract, which is mock-backed. Peak VRAM is logged as an estimate
(base-independent preprocessors only); the real figure is a Phase-8 measurement.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend import comfy_driver, config, idle_policy, model_manager, session, vlm
from backend.products.image_studio import jobs
from backend.products.image_studio.service import (
    PRODUCT_ID,
    JobResponse,
    _acquire_edit_models,
    _apply_comfy_progress,
    _comfy_image_to_result,
    _decode_uploaded_image,
    _job_key,
    _to_response,
)
from backend.products.image_studio.virtual_staging import place_furniture, staging, structure

log = logging.getLogger("offline_ai.image_studio.virtual_staging")

router = APIRouter(prefix="/api/image_studio/staging", tags=["image_studio", "virtual_staging"])

# Idle-policy feature name for structure extraction. Service-style like the
# base-independent Edit tools: each extraction lazy-loads EXACTLY the small
# `image_structure` preprocessor set (controlnet_aux MLSD/lineart + Depth-
# Anything-V2, NO Flux base) and keeps it warm for the staging session until the
# user leaves Image Studio / the ~5-min idle window expires. Structure extraction
# is the ENTRY point of the staging flow, so it must be able to lazy-load its own
# models (there is no prior job to have started the engine).
STAGING_STRUCTURE_FEATURE = "staging_structure"

# The mode label the shared job carries (its `mode` field).
STRUCTURE_MODE = "staging_structure"


def _touch_staging_idle() -> None:
    """Re-touch the staging service idle window so a slow real preprocess can't
    have the ~5-min window expire mid-extraction (mirrors `_touch_edit_idle`)."""
    idle_policy.get_policy().touch(PRODUCT_ID, feature=STAGING_STRUCTURE_FEATURE)


# ===========================================================================
# Result shaping -- the two maps as the shared image-job's images
# ===========================================================================

# index -> (filename, which) so the frontend can label the two maps and the
# order is stable (0 = line, 1 = depth).
_MAP_RESULTS = ((0, "structure_line.png", "line"), (1, "structure_depth.png", "depth"))


def _maps_to_results(maps: structure.StructureMaps) -> List[jobs.ImageResult]:
    """Embed the line + depth maps as in-memory base64 `data:` URLs (the same
    no-on-disk-footprint contract every Image Studio result carries), ordered
    line-then-depth so the UI preview lays them out predictably."""
    results: List[jobs.ImageResult] = []
    for index, filename, which in _MAP_RESULTS:
        data = maps.map_path(which).read_bytes()
        results.append(
            jobs.ImageResult(
                index=index,
                filename=filename,
                mime="image/png",
                data_url=vlm.image_bytes_to_data_url(data, "image/png"),
            )
        )
    return results


def _structure_meta(maps: structure.StructureMaps, *, est_vram_gb: float) -> Dict[str, Any]:
    """The job meta the frontend reads: the structure summary + the per-op VRAM
    estimate + the debug-endpoint key. `structure` mirrors `StructureMaps.to_public`
    so the preview can show orientation / working size / which preprocessors ran /
    whether the maps were reused from cache."""
    return {
        "sub_mode": STRUCTURE_MODE,
        "structure": maps.to_public(),
        "upload_key": maps.upload_key,
        "from_cache": maps.from_cache,
        "base_independent": True,
        "model_keys": [config.IMAGE_STUDIO_STRUCTURE_KEY],
        "est_vram_gb": est_vram_gb,
        "est_peak_vram_gb": est_vram_gb,
    }


# ===========================================================================
# POST /structure -- extract (or cache-reuse) the line + depth control maps
# ===========================================================================


class StructureRequest(BaseModel):
    """`01_PROJECT_DESIGN.md` §4.2/§4.3. `image` is the room photo (base64 data
    URL). `line_preprocessor` picks the architectural-line extractor: `mlsd`
    (straight lines -- walls/windows/door frames, the default) or `lineart`
    (softer, general). `force` re-extracts even on a cache hit (a "re-extract"
    button); normally the cache is reused so a second staging op on the same
    photo skips preprocessing entirely."""

    image: str
    line_preprocessor: Literal["mlsd", "lineart"] = config.IMAGE_STUDIO_STRUCTURE_DEFAULT_LINE
    force: bool = False


def _run_structure_job(
    job: jobs.ImageJob, image_bytes: bytes, *, line_preprocessor: str, force: bool
) -> None:
    """Background worker: extract the line + depth maps (real preprocessors or the
    mock), then complete the job with the two maps + the structure meta. Logs the
    per-op VRAM estimate (base-independent -- the Flux base is NOT loaded) for the
    Task-3.1 evidence."""
    manager = model_manager.get_manager()
    est = manager.estimated_vram_gb()
    log.info(
        "staging structure job %s: base-independent preprocessors (%s), est VRAM "
        "%.2fGB (< %.0fGB, Flux base NOT loaded)",
        job.id, config.IMAGE_STUDIO_STRUCTURE_KEY, est, config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB,
    )

    def on_progress(stage: str, fraction: float) -> None:
        job.update(progress=fraction, phase=stage)
        _touch_staging_idle()

    try:
        maps = structure.extract_structure(
            image_bytes,
            line_preprocessor=line_preprocessor,
            on_progress=on_progress,
            force=force,
        )
    except structure.StructureError as exc:
        log.warning("staging structure job %s: bad request: %s", job.id, exc)
        job.fail(str(exc))
        return
    except comfy_driver.ComfyError as exc:
        log.warning("staging structure job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    results = _maps_to_results(maps)
    job.update_meta(**_structure_meta(maps, est_vram_gb=est))
    tag = " (reused cache)" if maps.from_cache else ""
    job.complete(results, phase=f"Structure ready — line + depth{tag}")
    log.info(
        "staging structure job %s: %d map(s), upload=%s, from_cache=%s, est VRAM %.2fGB",
        job.id, len(results), maps.upload_key, maps.from_cache, est,
    )


@router.post("/structure", response_model=JobResponse)
def extract_structure_endpoint(payload: StructureRequest) -> JobResponse:
    """Extract the line + depth control maps for one room photo (Task 3.1).

    On a **cache HIT** (the same photo already extracted this session, same
    settings) and `force=false`, returns an already-complete job WITHOUT loading
    any model or re-preprocessing -- the log line + the `from_cache` meta are the
    "second op skips preprocessing" evidence. On a **miss**, lazy-loads EXACTLY
    the small base-independent preprocessor set (`image_structure` -- never the
    ~8GB Flux base) through the Model Manager (a load failure surfaces as a 503
    before the job starts), then runs extraction in the shared pollable job."""
    data, _mime, _size = _decode_uploaded_image(payload.image, field="image")
    try:
        line_key = structure.resolve_line_preprocessor(payload.line_preprocessor)
    except structure.StructureError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    store = session.get_store()

    # -- fast path: a cache hit skips BOTH the model load and the worker --------
    if not payload.force:
        cached = structure.peek_cache(data, line_preprocessor=line_key)
        if cached is not None:
            try:
                results = _maps_to_results(cached)  # reads the cached PNGs off disk
            except OSError as exc:
                # A concurrent page-exit wipe deleted the maps between peek_cache's
                # files_exist() check and this read. Don't 500 -- fall through to the
                # miss path, which re-extracts (the wiped session is gone, so the
                # cache is cold again). Read-in-the-worker on the miss path can't hit
                # this because run_in_thread turns any failure into job.fail().
                log.info("staging structure: cached maps for %s vanished mid-read "
                         "(%s) -- re-extracting", cached.upload_key, exc)
            else:
                job = jobs.new_job(STRUCTURE_MODE, product_id=PRODUCT_ID,
                                   meta=_structure_meta(cached, est_vram_gb=0.0))
                job.complete(results, phase="Reusing cached structure — no preprocessing")
                store.record_result(PRODUCT_ID, _job_key(job.id), job)
                log.info(
                    "staging structure: CACHE HIT for upload %s -- returning maps "
                    "WITHOUT loading models or preprocessing (job %s)",
                    cached.upload_key, job.id,
                )
                return _to_response(job)

    # -- miss: lazy-load the base-independent preprocessors, then run the job ---
    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, STAGING_STRUCTURE_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=STAGING_STRUCTURE_FEATURE)
    manager = model_manager.get_manager()
    try:
        # Make EXACTLY the base-independent `image_structure` preprocessors
        # resident, unloading any warm heavier base (a Flux base from Generate/
        # Edit/a staging generation) first -- the shared "no Flux base loaded"
        # acquire the rest of Image Studio's base-independent tools use.
        _acquire_edit_models(manager, [config.IMAGE_STUDIO_STRUCTURE_KEY])
    except comfy_driver.ComfyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    job = jobs.new_job(STRUCTURE_MODE, product_id=PRODUCT_ID, meta={
        "sub_mode": STRUCTURE_MODE, "line_preprocessor": line_key,
        "base_independent": True, "model_keys": [config.IMAGE_STUDIO_STRUCTURE_KEY],
    })
    job.mark_running(phase="Loading preprocessors (no Flux base)…")
    store.record_result(PRODUCT_ID, _job_key(job.id), job)
    jobs.run_in_thread(
        job, lambda: _run_structure_job(job, data, line_preprocessor=line_key, force=payload.force)
    )
    log.info("staging structure: started extraction job %s (line=%s, base-independent)",
             job.id, line_key)
    return _to_response(job)


# ===========================================================================
# GET /structure/{key}/map/{which} -- the debug image endpoint
# ===========================================================================


@router.get("/structure/{upload_key}/map/{which}")
def structure_map(upload_key: str, which: str) -> FileResponse:
    """Return one extracted map as a raw PNG so extraction quality is inspectable
    (open it in a browser tab, or the manual test saves it). `which` is
    `source` | `line` | `depth`; `upload_key` is the content-hash id from the
    extraction's meta. 404 once the session (and its maps) are wiped."""
    if which not in structure.MAP_KINDS:
        raise HTTPException(
            status_code=422,
            detail=f"unknown map '{which}'; expected one of {list(structure.MAP_KINDS)}",
        )
    maps = structure.get_cached(upload_key)
    if maps is None:
        raise HTTPException(
            status_code=404,
            detail=f"no cached structure maps for upload '{upload_key}' (extract "
            f"first, or the session was wiped on leaving Image Studio)",
        )
    path = maps.map_path(which)
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"map '{which}' is no longer on disk")
    return FileResponse(
        path, media_type="image/png", filename=f"structure_{which}_{upload_key}.png"
    )


# ===========================================================================
# Furnish / Restyle / Exterior staging (Task 3.2 ⭐) -- the core generation
# ===========================================================================
# `01_PROJECT_DESIGN.md` §4.2b row "Virtual Staging" (Flux GGUF Q5_K_S +
# MistoLine lineart + Union depth + IP-Adapter, sequential), §4.3's VRAM note.
# The three pollable staging endpoints share one worker: ensure the Task-3.1
# structure maps (reuse the per-upload cache, or extract on a miss), swap the
# Model Manager to the Q5_K_S control base (`image_control`), and run the
# geometry ControlNet pass (+ optional IP-Adapter reference pass) SEQUENTIALLY
# via `staging.run_staging` (the heavy lifting + the Q4_K_M OOM fallback live
# there). The base stays RESIDENT between submissions (service policy), so
# "refine again" re-runs with NO reload and the cached maps skip re-preprocessing.
#
#   POST /api/image_studio/staging/furnish     empty room  -> furnished + styled
#   POST /api/image_studio/staging/restyle     furnished   -> style swap, layout kept
#   POST /api/image_studio/staging/exterior    exterior    -> lawn/facade/sky dressing
#   GET  /api/image_studio/staging/presets     the style/room/palette/aspect pickers

# Idle-policy feature name for staging GENERATION. Service-style like sketch/
# style/child-face: each submit lazy-loads the Q5_K_S control base
# (`image_control`, SHARED) and keeps it warm for iterative "refine again" until
# the user leaves Image Studio / the ~5-min idle window expires. Distinct from
# STAGING_STRUCTURE_FEATURE (the base-independent preprocessors) even though both
# live under the staging pane -- they load different models.
STAGING_GEN_FEATURE = "staging_generate"


def _touch_staging_gen_idle() -> None:
    """Re-touch the staging-generation idle window so a slow sequential render (or
    the Q4_K_M fallback) can't have the ~5-min window expire mid-job."""
    idle_policy.get_policy().touch(PRODUCT_ID, feature=STAGING_GEN_FEATURE)


def _staging_results_dir(job_id: str) -> Path:
    """Per-job output dir under the session temp folder (wiped on product exit)."""
    directory = session.get_store().temp_dir(PRODUCT_ID) / "staging_results" / job_id
    directory.mkdir(parents=True, exist_ok=True)
    return directory


class StagingRequest(BaseModel):
    """A furnish/restyle/exterior request (`01_PROJECT_DESIGN.md` §4.2b). `image`
    is the room/exterior photo (base64 data URL). `style` / `room` / `palette`
    pick the prompt fragments (+ optional interior style LoRA); `exterior_aspects`
    toggles the lawn/facade/sky dressing (exterior only). The control-strength
    sliders `structure_fidelity` (default high -- geometry lock) and `creativity`
    trade geometry fidelity for restyle freedom. `reference` (optional) is a style
    reference image fed through IP-Adapter as a SEQUENTIAL pass 2. `line_preprocessor`
    picks the structure-map line detector (reused from the Task-3.1 cache)."""

    image: str
    style: Optional[str] = None
    room: Optional[str] = None
    palette: Optional[str] = None
    exterior_aspects: Optional[List[str]] = None
    structure_fidelity: Optional[float] = None
    creativity: Optional[float] = None
    seed: Optional[int] = None
    reference: Optional[str] = None
    lora: Optional[str] = None
    line_preprocessor: Literal["mlsd", "lineart"] = config.IMAGE_STUDIO_STRUCTURE_DEFAULT_LINE


def _run_staging_job(
    job: jobs.ImageJob,
    *,
    mode: str,
    options: staging.StagingOptions,
    image_bytes: bytes,
    reference_bytes: Optional[bytes],
    line_preprocessor: str,
) -> None:
    """Background worker: ensure the structure maps (reuse cache / extract), swap
    to the Q5_K_S control base, and run the sequential staging passes. Peak VRAM
    (estimate) is logged for the Task-3.2 "<16GB / sequential-pass" evidence."""
    manager = model_manager.get_manager()
    store = session.get_store()

    def on_struct_progress(stage: str, fraction: float) -> None:
        # Structure extraction is the first slice of the job's progress bar.
        job.update(progress=min(0.1, 0.1 * fraction), phase=stage)
        _touch_staging_gen_idle()

    def on_progress(event: comfy_driver.ProgressEvent) -> None:
        _apply_comfy_progress(job, event)
        _touch_staging_gen_idle()

    def on_phase(text: str) -> None:
        job.update(phase=text)
        _touch_staging_gen_idle()

    # -- 1. ensure the geometry-locking structure maps (Task 3.1 cache reuse) ---
    try:
        maps = structure.extract_structure(
            image_bytes, line_preprocessor=line_preprocessor, store=store,
            on_progress=on_struct_progress,
        )
    except structure.StructureError as exc:
        log.warning("staging %s job %s: bad photo: %s", mode, job.id, exc)
        job.fail(str(exc))
        return
    except comfy_driver.ComfyError as exc:
        log.warning("staging %s job %s: structure extraction failed: %s", mode, job.id, exc)
        job.fail(str(exc))
        return

    # Swap the Model Manager to EXACTLY the Q5_K_S control base -- on a cache miss
    # this unloads the small `image_structure` preprocessors the extract just used;
    # on a hit `image_control` was already made resident by the endpoint (no-op).
    try:
        _acquire_edit_models(manager, [config.IMAGE_STUDIO_STAGING_KEY])
    except comfy_driver.ComfyError as exc:
        log.warning("staging %s job %s: control base load failed: %s", mode, job.id, exc)
        job.fail(str(exc))
        return

    # -- 2. persist the optional IP-Adapter reference image ---------------------
    reference_path = None
    if reference_bytes is not None:
        reference_path = store.save_upload(PRODUCT_ID, "staging_reference.png", reference_bytes)

    est = manager.estimated_vram_gb()
    job.update_meta(
        staging=options.to_public(), structure=maps.to_public(),
        est_vram_gb=est, est_peak_vram_gb=staging.geometry_pass_vram_gb("Q5_K_S"),
        est_stacked_vram_gb=staging.stacked_vram_gb("Q5_K_S"),
    )
    on_phase("Staging (MistoLine + Union depth)…")

    # -- 3. run the sequential staging passes (the Q4_K_M fallback lives here) ---
    try:
        result = staging.run_staging(
            options=options, maps=maps, save_dir=_staging_results_dir(job.id),
            reference_path=reference_path, on_progress=on_progress, on_phase=on_phase,
        )
    except comfy_driver.ComfyError as exc:
        log.warning("staging %s job %s failed: %s", mode, job.id, exc)
        job.fail(str(exc))
        return

    results = [_comfy_image_to_result(img, i) for i, img in enumerate(result.images)]
    job.update_meta(
        base=result.base_used, sequential_passes=result.sequential_passes,
        passes=result.passes, est_peak_vram_gb=result.est_peak_vram_gb,
        est_stacked_vram_gb=result.est_stacked_vram_gb,
        freed_between_passes=result.freed_between_passes,
        downgraded=(result.base_used == "Q4_K_M"),
        est_vram_gb=manager.estimated_vram_gb(),
        from_cache=maps.from_cache,
    )
    tag = " (Q4_K_M fallback)" if result.base_used == "Q4_K_M" else ""
    passes = " · sequential ControlNet+IP-Adapter" if result.sequential_passes else ""
    job.complete(results, phase=f"Staged — {mode}{tag}{passes}")
    log.info(
        "staging %s job %s: %d image(s) via %s, est peak VRAM %.2fGB (< %.0fGB), "
        "%d pass(es), maps from_cache=%s",
        mode, job.id, len(results), result.base_used, result.est_peak_vram_gb,
        config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB, len(result.passes), maps.from_cache,
    )


def _launch_staging(mode: str, payload: StagingRequest) -> JobResponse:
    """Validate the request, decide the FIRST model to make resident (the base-
    independent preprocessors on a structure-cache miss, else the control base --
    503 on a load failure before the job starts), then start the pollable job.
    Shared by the furnish/restyle/exterior endpoints (mode from the path)."""
    data, _mime, _size = _decode_uploaded_image(payload.image, field="image")

    reference_bytes: Optional[bytes] = None
    if payload.reference and payload.reference.strip():
        reference_bytes, _rmime, _rsize = _decode_uploaded_image(
            payload.reference, field="reference"
        )

    # Validate the selections up front (a bad style/room/palette/aspect -> 422,
    # not a silent job failure). `plan` also resolves the optional style LoRA.
    try:
        line_key = structure.resolve_line_preprocessor(payload.line_preprocessor)
        options = staging.plan(
            mode=mode, style=payload.style, room=payload.room, palette=payload.palette,
            exterior_aspects=payload.exterior_aspects,
            structure_fidelity=payload.structure_fidelity, creativity=payload.creativity,
            seed=payload.seed, has_reference=reference_bytes is not None, lora_filename=payload.lora,
        )
    except (structure.StructureError, staging.StagingError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # First-load decision: reuse the Task-3.1 cache if it already holds this
    # photo's maps (-> load the control base straight away), else load the small
    # base-independent preprocessors first (the worker extracts, then swaps to the
    # control base). Either way exactly ONE set is resident at a time (< 16GB).
    cached = structure.peek_cache(data, line_preprocessor=line_key)
    first_key = (
        config.IMAGE_STUDIO_STAGING_KEY if cached is not None
        else config.IMAGE_STUDIO_STRUCTURE_KEY
    )
    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, STAGING_GEN_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=STAGING_GEN_FEATURE)
    manager = model_manager.get_manager()
    try:
        _acquire_edit_models(manager, [first_key])
    except comfy_driver.ComfyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    job = jobs.new_job(f"staging_{mode}", product_id=PRODUCT_ID, meta={
        "sub_mode": mode, "staging": options.to_public(), "base": "Q5_K_S",
        "model_keys": [config.IMAGE_STUDIO_STAGING_KEY], "from_cache": cached is not None,
    })
    job.mark_running(phase="Loading Flux (GGUF Q5_K_S)…" if cached is not None
                     else "Preparing structure…")
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)
    jobs.run_in_thread(job, lambda: _run_staging_job(
        job, mode=mode, options=options, image_bytes=data,
        reference_bytes=reference_bytes, line_preprocessor=line_key,
    ))
    log.info("staging: started '%s' job %s (structure %s, reference=%s)",
             mode, job.id, "cached" if cached is not None else "extract",
             reference_bytes is not None)
    return _to_response(job)


@router.post("/furnish", response_model=JobResponse)
def furnish(payload: StagingRequest) -> JobResponse:
    """Furnish an EMPTY room (Task 3.2). The room's Task-3.1 structure maps lock
    geometry (MistoLine lineart + Union depth) while Flux Q5_K_S generates a
    furnished, styled room from the furnishing prompt (room type + style preset +
    palette). Q4_K_M on OOM; the control base stays resident for 'refine again'."""
    return _launch_staging("furnish", payload)


@router.post("/restyle", response_model=JobResponse)
def restyle(payload: StagingRequest) -> JobResponse:
    """Restyle a FURNISHED room (Task 3.2): the SAME control stack at a higher
    denoise img2img swaps the style while ControlNet + the img2img base keep the
    existing layout. Q4_K_M on OOM."""
    return _launch_staging("restyle", payload)


@router.post("/exterior", response_model=JobResponse)
def exterior(payload: StagingRequest) -> JobResponse:
    """Stage a home's EXTERIOR (Task 3.2): the same geometry lock, dressing the
    lawn / facade / sky (the exterior aspect toggles) while keeping the house's
    structure. Q4_K_M on OOM."""
    return _launch_staging("exterior", payload)


@router.get("/presets")
def staging_presets() -> Dict[str, Any]:
    """The staging pickers the UI renders: style presets (+ whether each has an
    interior LoRA available), room types, palettes, exterior aspects, and the
    control-strength defaults (biased toward geometry fidelity)."""
    return {
        "styles": staging.style_presets(),
        "default_style": config.IMAGE_STUDIO_STAGING_DEFAULT_STYLE,
        "rooms": staging.room_types(),
        "default_room": config.IMAGE_STUDIO_STAGING_DEFAULT_ROOM,
        "palettes": staging.palettes(),
        "default_palette": config.IMAGE_STUDIO_STAGING_DEFAULT_PALETTE,
        "exterior_aspects": staging.exterior_aspects(),
        "default_exterior_aspects": list(config.IMAGE_STUDIO_STAGING_DEFAULT_EXTERIOR_ASPECTS),
        # Place My Furniture (Task 3.3): the placement pickers + defaults.
        "placements": place_furniture.placements(),
        "default_placement": config.IMAGE_STUDIO_PLACE_DEFAULT_PLACEMENT,
        "default_object": config.IMAGE_STUDIO_PLACE_DEFAULT_OBJECT,
        "defaults": {
            "structure_fidelity": config.IMAGE_STUDIO_STAGING_DEFAULT_STRUCTURE_FIDELITY,
            "creativity": config.IMAGE_STUDIO_STAGING_DEFAULT_CREATIVITY,
        },
    }


# ===========================================================================
# Place My Furniture (Task 3.3 ⭐) -- masked placement of a specific piece
# ===========================================================================
# `01_PROJECT_DESIGN.md` §4.2b row "Place My Furniture (masked)": FLUX.1-Fill-dev
# **GGUF Q5_K_S** + IP-Adapter + depth ControlNet + Fill inpaint -- the stacked
# case the format rule exists for. The user brushes a placement mask on the
# (staged or original) room image and uploads a specific furniture product image;
# the piece is composited into the masked region realistically. The heavy lifting
# lives in `place_furniture.py` (the cutout contract, the sequential passes, the
# mask composite); this is the thin HTTP layer:
#
#   1. reuse the Task-3.1 structure maps (depth keeps perspective honest) -- the
#      per-upload cache, extracted on a miss (base-independent preprocessors);
#   2. background-remove the furniture image (BiRefNet, base-independent
#      `image_removebg`) so ONLY the object conditions the IP-Adapter;
#   3. swap to the Fill Q5_K_S control base (`image_place`) and run the placement
#      (depth ControlNet) + identity (IP-Adapter) passes SEQUENTIALLY, Q4_K_M on
#      OOM, then composite back onto the original through the mask.
#
#   POST /api/image_studio/staging/place_furniture   room + mask + furniture -> a JOB
#
# The base stays RESIDENT between submissions (service policy), so "regenerate
# placement" / "adjust mask" re-run with NO reload and the cached maps skip
# re-preprocessing.

# Idle-policy feature name for Place My Furniture. Service-style; distinct from
# the structure preprocessors and the staging control base (it loads the Fill
# control base + the cutout tool, different models).
STAGING_PLACE_FEATURE = "staging_place_furniture"


def _touch_staging_place_idle() -> None:
    """Re-touch the place-furniture idle window so a slow sequential render (or
    the Q4_K_M fallback / the cutout) can't have the ~5-min window expire mid-job."""
    idle_policy.get_policy().touch(PRODUCT_ID, feature=STAGING_PLACE_FEATURE)


def _place_results_dir(job_id: str) -> Path:
    """Per-job output dir under the session temp folder (wiped on product exit)."""
    directory = session.get_store().temp_dir(PRODUCT_ID) / "place_furniture" / job_id
    directory.mkdir(parents=True, exist_ok=True)
    return directory


class PlaceFurnitureRequest(BaseModel):
    """A Place-My-Furniture request (`01_PROJECT_DESIGN.md` §4.2b). `image` is the
    staged or original room photo, `mask` the brushed placement region (white =
    where the piece goes), `furniture` the specific product image (base64 data
    URLs). `object` names the piece for the prompt (e.g. "sofa"); `placement`
    picks where it sits (on the floor / against the wall / ...). The mask SIZE is
    the size cue -- a bigger brushed region places a bigger object. `line_preprocessor`
    aligns the reused Task-3.1 structure cache (the depth map). `seed` (optional)
    fixes the render; omit for a fresh variation on "regenerate placement"."""

    image: str
    mask: str
    furniture: str
    object: Optional[str] = None
    placement: Optional[str] = None
    seed: Optional[int] = None
    line_preprocessor: Literal["mlsd", "lineart"] = config.IMAGE_STUDIO_STRUCTURE_DEFAULT_LINE


def _run_place_furniture_job(
    job: jobs.ImageJob,
    *,
    options: place_furniture.PlaceOptions,
    image_bytes: bytes,
    mask_bytes: bytes,
    furniture_bytes: bytes,
    line_preprocessor: str,
) -> None:
    """Background worker: ensure the structure maps (depth), background-remove the
    furniture (BiRefNet), swap to the Fill Q5_K_S control base, run the sequential
    placement + identity passes, and composite back onto the original through the
    mask. Peak VRAM (estimate) is logged for the Task-3.3 "<16GB / sequential"
    evidence."""
    manager = model_manager.get_manager()
    store = session.get_store()
    save_dir = _place_results_dir(job.id)

    def on_struct_progress(stage: str, fraction: float) -> None:
        job.update(progress=min(0.08, 0.08 * fraction), phase=stage)
        _touch_staging_place_idle()

    def on_progress(event: comfy_driver.ProgressEvent) -> None:
        _apply_comfy_progress(job, event)
        _touch_staging_place_idle()

    def on_phase(text: str) -> None:
        job.update(phase=text)
        _touch_staging_place_idle()

    # -- 1. ensure the geometry-locking structure maps (depth; Task 3.1 cache) --
    try:
        maps = structure.extract_structure(
            image_bytes, line_preprocessor=line_preprocessor, store=store,
            on_progress=on_struct_progress,
        )
    except structure.StructureError as exc:
        log.warning("place furniture job %s: bad room photo: %s", job.id, exc)
        job.fail(str(exc))
        return
    except comfy_driver.ComfyError as exc:
        log.warning("place furniture job %s: structure extraction failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    working = (maps.working_width, maps.working_height)

    # -- 2. align the brushed mask to the working size + its size-cue stats ------
    try:
        mask_stats = place_furniture.prepare_mask(
            mask_bytes, working=working, out_path=save_dir / "place_mask.png"
        )
    except place_furniture.PlaceFurnitureError as exc:
        log.warning("place furniture job %s: bad mask: %s", job.id, exc)
        job.fail(str(exc))
        return
    # Fold the size-cue shape (tall/wide) into the prompt now that we know the
    # working-size mask aspect (the endpoint planned without it).
    options = place_furniture.plan(
        object_label=options.object_label, placement=options.placement,
        mask_stats=mask_stats, seed=options.seed,
    )
    mask_path = save_dir / "place_mask.png"

    # -- 3. background-remove the furniture (BiRefNet, base-independent) ----------
    on_phase("Removing the furniture background (BiRefNet)…")
    try:
        _acquire_edit_models(manager, [config.IMAGE_STUDIO_PLACE_REMOVEBG_KEY])
    except comfy_driver.ComfyError as exc:
        log.warning("place furniture job %s: BiRefNet load failed: %s", job.id, exc)
        job.fail(str(exc))
        return
    furniture_path = store.save_upload(PRODUCT_ID, "place_furniture_src.png", furniture_bytes)
    try:
        cutout_path = place_furniture.cutout_furniture(
            furniture_path, out_dir=save_dir, on_progress=on_progress
        )
    except comfy_driver.ComfyError as exc:
        log.warning("place furniture job %s: cutout failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    # -- 4. swap to the Fill Q5_K_S control base + run the sequential passes ------
    try:
        _acquire_edit_models(manager, [config.IMAGE_STUDIO_PLACE_KEY])
    except comfy_driver.ComfyError as exc:
        log.warning("place furniture job %s: Fill base load failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    est = manager.estimated_vram_gb()
    job.update_meta(
        place=options.to_public(), mask=mask_stats.to_public(),
        structure=maps.to_public(), est_vram_gb=est,
        est_peak_vram_gb=place_furniture.placement_pass_vram_gb("Q5_K_S"),
        est_stacked_vram_gb=place_furniture.stacked_vram_gb("Q5_K_S"),
    )
    on_phase("Placing (Fill Q5_K_S + depth ControlNet)…")

    try:
        result = place_furniture.run_place_furniture(
            options=options, maps=maps, mask_path=mask_path, mask_stats=mask_stats,
            cutout_path=cutout_path, save_dir=save_dir,
            on_progress=on_progress, on_phase=on_phase,
        )
    except comfy_driver.ComfyError as exc:
        log.warning("place furniture job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    results = [_comfy_image_to_result(img, i) for i, img in enumerate(result.images)]
    job.update_meta(
        base=result.base_used, passes=result.passes,
        est_peak_vram_gb=result.est_peak_vram_gb,
        est_stacked_vram_gb=result.est_stacked_vram_gb,
        freed_between_passes=result.freed_between_passes,
        sequential_passes=len(result.passes) > 1,
        composited=result.composited,
        downgraded=(result.base_used == "Q4_K_M"),
        est_vram_gb=manager.estimated_vram_gb(),
        from_cache=maps.from_cache,
    )
    tag = " (Q4_K_M fallback)" if result.base_used == "Q4_K_M" else ""
    job.complete(results, phase=f"Furniture placed — {options.object_label}{tag}")
    log.info(
        "place furniture job %s: placed %r via %s, est peak VRAM %.2fGB (< %.0fGB), "
        "%d pass(es), composited=%s, maps from_cache=%s",
        job.id, options.object_label, result.base_used, result.est_peak_vram_gb,
        config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB, len(result.passes), result.composited,
        maps.from_cache,
    )


@router.post("/place_furniture", response_model=JobResponse)
def place_furniture_endpoint(payload: PlaceFurnitureRequest) -> JobResponse:
    """Place a SPECIFIC furniture image into a brushed mask on the room photo
    (Task 3.3). Validates the room/mask/furniture uploads + the placement/object
    (422 before any model loads), decides the FIRST model to make resident (the
    base-independent preprocessors on a structure-cache miss, else BiRefNet for
    the cutout), then starts the pollable job. The mask SIZE is the size cue."""
    data, _mime, _size = _decode_uploaded_image(payload.image, field="image")
    mask_data, _mmime, _msize = _decode_uploaded_image(payload.mask, field="mask")
    furniture_data, _fmime, _fsize = _decode_uploaded_image(payload.furniture, field="furniture")

    # Validate the selections + the mask up front (a bad placement/object or an
    # empty/tiny mask -> 422, not a silent job failure).
    try:
        line_key = structure.resolve_line_preprocessor(payload.line_preprocessor)
        place_furniture.validate_mask(mask_data)
        # plan without mask_stats here (the working-size aspect is only known once
        # structure runs); the worker re-plans with the size-cue shape folded in.
        options = place_furniture.plan(
            object_label=payload.object, placement=payload.placement, seed=payload.seed,
        )
    except (structure.StructureError, place_furniture.PlaceFurnitureError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # First-load decision: reuse the Task-3.1 cache if it already holds this
    # photo's maps (-> load BiRefNet for the cutout straight away), else load the
    # small base-independent preprocessors first (the worker extracts, then swaps).
    cached = structure.peek_cache(data, line_preprocessor=line_key)
    first_key = (
        config.IMAGE_STUDIO_PLACE_REMOVEBG_KEY if cached is not None
        else config.IMAGE_STUDIO_STRUCTURE_KEY
    )
    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, STAGING_PLACE_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=STAGING_PLACE_FEATURE)
    manager = model_manager.get_manager()
    try:
        _acquire_edit_models(manager, [first_key])
    except comfy_driver.ComfyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    job = jobs.new_job("staging_place_furniture", product_id=PRODUCT_ID, meta={
        "sub_mode": "place_furniture", "place": options.to_public(),
        "base": "Q5_K_S", "model_keys": [config.IMAGE_STUDIO_PLACE_KEY],
        "from_cache": cached is not None,
    })
    job.mark_running(phase="Removing the furniture background…" if cached is not None
                     else "Preparing structure…")
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)
    jobs.run_in_thread(job, lambda: _run_place_furniture_job(
        job, options=options, image_bytes=data, mask_bytes=mask_data,
        furniture_bytes=furniture_data, line_preprocessor=line_key,
    ))
    log.info("place furniture: started job %s (structure %s, object=%r)",
             job.id, "cached" if cached is not None else "extract", options.object_label)
    return _to_response(job)
