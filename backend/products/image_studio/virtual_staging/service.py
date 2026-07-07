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
from typing import Any, Dict, List, Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend import comfy_driver, config, idle_policy, model_manager, session, vlm
from backend.products.image_studio import jobs
from backend.products.image_studio.service import (
    PRODUCT_ID,
    JobResponse,
    _acquire_edit_models,
    _decode_uploaded_image,
    _job_key,
    _to_response,
)
from backend.products.image_studio.virtual_staging import structure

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
