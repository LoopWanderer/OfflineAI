"""service.py -- Virtual Staging API router (Phase 3, the #1-priority workflow).

`01_PROJECT_DESIGN.md` §4.2 "Virtual Staging" + §4.4's staging journey (upload a
room photo -> structure extracted -> furnish/restyle/exterior / Place My
Furniture / multi-view -> refine -> upscale; the AB-723 disclosure export, Task
3.6, is out of scope by the owner's decision). Mounted in `backend/main.py` under
the staging prefix.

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
and touch-up/upscale endpoints alongside these (no disclosure export: Task 3.6
is out of scope). On 2026-12-08
the look-around tour added `POST /lookaround` (one room's 360 view; see the
last section of this file and `lookaround.py`).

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

import io
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend import comfy_driver, config, idle_policy, model_manager, session, vlm
from PIL import Image, ImageFilter

from backend.products.image_studio import enhance, jobs
from backend.products.image_studio.service import (
    PRODUCT_ID,
    JobResponse,
    _acquire_edit_models,
    _apply_comfy_progress,
    _build_upscale_plan,
    _comfy_image_to_result,
    _decode_uploaded_image,
    _edit_workflow_path,
    _job_key,
    _persist_edit_input,
    _run_edit_workflow,
    _to_response,
)
from backend.products.image_studio.virtual_staging import (
    describe,
    finishing,
    lookaround,
    multiview,
    place_furniture,
    staging,
    structure,
)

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


# KI-110: what the user reads when a staging, place-furniture, multi-view or
# touch-up job runs out of GPU memory even on the lighter Q4_K_M model. Every Flux
# pass in those four jobs already runs the Q5_K_S -> Q4_K_M fallback, so an OOM
# that escapes one of them has been retried on (or was already on) the smaller model.
# The full torch text still goes to the log.
OOM_AFTER_FALLBACK_MESSAGE = (
    "Not enough GPU memory to finish this job, even on the smaller model. "
    "Close other programs that use the GPU and try again."
)


def _fallback_job_error(exc: comfy_driver.ComfyError) -> str:
    """The job error for a ComfyUI failure in a job that has the Q4_K_M fallback:
    the plain message for an out-of-memory error (KI-110), else ComfyUI's text."""
    if isinstance(exc, comfy_driver.ComfyOutOfMemoryError):
        return OOM_AFTER_FALLBACK_MESSAGE
    return str(exc)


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
# `01_PROJECT_DESIGN.md` §4.2b row "Virtual Staging", §4.3's VRAM note. The
# three pollable staging endpoints share one worker: ensure the Task-3.1
# structure maps (reuse the per-upload cache, or extract on a miss), let the VLM
# name the photo's floor and describe an optional style reference (`describe.py`;
# the VLM is resident only for that), swap the Model Manager to the mode's base
# (the Fill base `image_place` for furnish/restyle, the control base
# `image_control` for exterior), and run ONE pass via `staging.run_staging` (the
# heavy lifting + the Q4_K_M OOM fallback live there). The base stays RESIDENT
# between submissions (service policy), so a re-roll runs with NO reload when
# nothing new has to be read, and the cached maps skip re-preprocessing.
#
#   POST /api/image_studio/staging/furnish     empty room  -> furnished + styled
#   POST /api/image_studio/staging/restyle     furnished   -> style swap, layout kept
#   POST /api/image_studio/staging/exterior    exterior    -> lawn/facade/sky dressing
#   GET  /api/image_studio/staging/presets     the style/room/palette/aspect pickers

# Idle-policy feature name for staging GENERATION. Service-style like sketch/
# style: each submit lazy-loads the mode's Q5_K_S base and keeps it
# warm for iterative "refine again" until
# the user leaves Image Studio / the ~5-min idle window expires. Distinct from
# STAGING_STRUCTURE_FEATURE (the base-independent preprocessors) even though both
# live under the staging pane -- they load different models.
STAGING_GEN_FEATURE = "staging_generate"


def _on_session_wipe(product_id: Optional[str]) -> None:
    """KI-137: the VLM's descriptions of the user's photos (`describe.py`'s
    per-process cache) go with the Image Studio session, like everything else
    the session held. None = a wipe of every product."""
    if product_id is None or product_id == PRODUCT_ID:
        dropped = describe.clear_cache()
        if dropped:
            log.info("staging describe: %d cached description(s) dropped with the session", dropped)


session.add_wipe_hook("image_studio.staging_describe", _on_session_wipe)


def _touch_staging_gen_idle() -> None:
    """Re-touch the staging-generation idle window so a slow render (or the
    Q4_K_M fallback) can't have the ~5-min window expire mid-job."""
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
    reference image: the VLM describes its look and the description takes the
    palette's place in the prompt (KI-111). `line_preprocessor` picks the
    structure-map line detector (reused from the Task-3.1 cache)."""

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


def _describe_for_staging(
    job: jobs.ImageJob,
    manager: model_manager.ModelManager,
    options: staging.StagingOptions,
    maps: structure.StructureMaps,
    *,
    reference_path: Optional[Path] = None,
    reference_bytes: Optional[bytes] = None,
    on_phase: Callable[[str], None],
) -> Tuple[staging.StagingOptions, bool]:
    """Fold the VLM's floor phrase (furnish/restyle, KI-109) and the style
    reference's description (KI-111) into `options`, making the VLM resident
    only when the per-process cache can't answer. A VLM failure is not fatal:
    the render goes ahead on the presets alone. Shared by the staging
    endpoints and the look-around tour's stage step (KI-134). Returns the
    options and whether the VLM was loaded."""
    mode = options.mode
    if not describe.wants_vlm(mode, has_reference=reference_path is not None):
        return options, False
    loaded = False
    try:
        source_bytes = maps.source_path.read_bytes()
        if describe.needs_vlm(mode, image=source_bytes if describe.wants_floor(mode) else None,
                              reference=reference_bytes):
            on_phase("Reading the room (VLM)…")
            _acquire_edit_models(manager, [config.KB_VLM_KEY])
            loaded = True
        said = describe.describe(mode, image_path=maps.source_path,
                                 reference_path=reference_path)
    except Exception as exc:  # noqa: BLE001 -- the render goes ahead on the presets alone
        log.warning("staging %s job %s: the VLM step failed (%s) -- rendering without "
                    "the floor / reference phrases", mode, job.id, exc)
        said = describe.Descriptions(warnings=[f"VLM step failed: {exc}"])
    job.update_meta(describe=said.to_public())
    return (staging.with_descriptions(options, floor=said.floor_phrase,
                                      reference=said.reference_phrase), loaded)


def _run_staging_job(
    job: jobs.ImageJob,
    *,
    mode: str,
    options: staging.StagingOptions,
    image_bytes: bytes,
    reference_bytes: Optional[bytes],
    line_preprocessor: str,
) -> None:
    """Background worker: ensure the structure maps (reuse cache / extract), ask
    the VLM for the floor / the reference's look (describe.py; the VLM is made
    resident only for that), swap to the mode's base (the Fill base for
    fill_band, the control base for control) and run the one staging pass."""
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

    # -- 2. the VLM's floor / reference phrases (KI-109 floor, KI-111 reference) --
    reference_path = None
    if reference_bytes is not None:
        reference_path = store.save_upload(PRODUCT_ID, "staging_reference.png", reference_bytes)
    options, _vlm_loaded = _describe_for_staging(
        job, manager, options, maps, reference_path=reference_path,
        reference_bytes=reference_bytes, on_phase=on_phase,
    )

    # Swap the Model Manager to EXACTLY the mode's base -- this unloads the VLM or
    # the small `image_structure` preprocessors used above; when neither ran,
    # the endpoint already made the base resident (no-op).
    base_key = staging.mode_model_key(mode)
    try:
        _acquire_edit_models(manager, [base_key])
    except comfy_driver.ComfyError as exc:
        log.warning("staging %s job %s: base load failed: %s", mode, job.id, exc)
        job.fail(str(exc))
        return

    est = manager.estimated_vram_gb()
    est_pass = staging.pass_vram_gb(mode, "Q5_K_S")
    job.update_meta(
        staging=options.to_public(), structure=maps.to_public(),
        est_vram_gb=est, est_peak_vram_gb=est_pass, est_stacked_vram_gb=est_pass,
    )

    # -- 3. run the staging pass (the Q4_K_M fallback lives here) ----------------
    try:
        result = staging.run_staging(
            options=options, maps=maps, save_dir=_staging_results_dir(job.id),
            on_progress=on_progress, on_phase=on_phase,
        )
    except comfy_driver.ComfyError as exc:
        log.warning("staging %s job %s failed: %s", mode, job.id, exc)
        job.fail(_fallback_job_error(exc))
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
    job.complete(results, phase=f"Staged — {mode}{tag}")
    log.info(
        "staging %s job %s: %d image(s) via %s, est peak VRAM %.2fGB (< %.0fGB), "
        "%d pass(es), maps from_cache=%s",
        mode, job.id, len(results), result.base_used, result.est_peak_vram_gb,
        config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB, len(result.passes), maps.from_cache,
    )


def _launch_staging(mode: str, payload: StagingRequest) -> JobResponse:
    """Validate the request, decide the FIRST model to make resident (the base-
    independent preprocessors on a structure-cache miss, else the VLM when it has
    something to read that is not cached, else the mode's base -- 503 on a load
    failure before the job starts), then start the pollable job. Shared by the
    furnish/restyle/exterior endpoints (mode from the path)."""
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

    # First-load decision: on a Task-3.1 cache miss load the small base-
    # independent preprocessors first (the worker extracts, then moves on); on a
    # hit, the VLM if it has to read the photo's floor or the reference and the
    # answer is not cached, else the mode's base straight away. Either way
    # exactly ONE set is resident at a time (< 16GB).
    cached = structure.peek_cache(data, line_preprocessor=line_key)
    base_key = staging.mode_model_key(mode)
    if cached is None:
        first_key = config.IMAGE_STUDIO_STRUCTURE_KEY
    elif describe.needs_vlm(
        mode,
        image=cached.source_path.read_bytes() if describe.wants_floor(mode) else None,
        reference=reference_bytes,
    ):
        first_key = config.KB_VLM_KEY
    else:
        first_key = base_key
    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, STAGING_GEN_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=STAGING_GEN_FEATURE)
    manager = model_manager.get_manager()
    try:
        _acquire_edit_models(manager, [first_key])
    except comfy_driver.ComfyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except model_manager.ExclusiveGpuLockError:
        # A running job holds the models, or Wan / training holds the card: refuse
        # now with backend/main.py's readable 503 instead of queueing a job that
        # would fail on its next load (KI-147).
        raise
    except Exception as exc:  # noqa: BLE001 -- a VLM that won't start is not fatal
        if first_key != config.KB_VLM_KEY:
            raise
        log.warning("staging %s: the VLM did not load (%s) -- the job tries again and "
                    "renders without the floor / reference phrases if it still fails",
                    mode, exc)

    job = jobs.new_job(f"staging_{mode}", product_id=PRODUCT_ID, meta={
        "sub_mode": mode, "staging": options.to_public(), "base": "Q5_K_S",
        "model_keys": [base_key], "from_cache": cached is not None,
    })
    job.mark_running(phase={config.IMAGE_STUDIO_STRUCTURE_KEY: "Preparing structure…",
                            config.KB_VLM_KEY: "Reading the room (VLM)…"}.get(
                                first_key, "Loading Flux (GGUF Q5_K_S)…"))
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
    """Furnish an EMPTY room (Task 3.2): FLUX.1 Fill re-draws a band over the
    floor of the photo with the Union depth ControlNet on the room's depth map,
    from the furnishing prompt (room type + style preset + palette + the VLM's
    floor phrase). Q4_K_M on OOM; the Fill base stays resident for a re-roll."""
    return _launch_staging("furnish", payload)


@router.post("/restyle", response_model=JobResponse)
def restyle(payload: StagingRequest) -> JobResponse:
    """Restyle a FURNISHED room (Task 3.2): Fill re-draws the furniture band
    (a taller one than furnish, at a lower depth strength) in the new style
    while the depth ControlNet keeps the layout. Q4_K_M on OOM."""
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
        "default_exterior_aspects": staging.default_exterior_aspects(),
        # Place My Furniture (Task 3.3): the placement pickers + defaults.
        "placements": place_furniture.placements(),
        "default_placement": config.IMAGE_STUDIO_PLACE_DEFAULT_PLACEMENT,
        "default_object": config.IMAGE_STUDIO_PLACE_DEFAULT_OBJECT,
        "defaults": {
            "structure_fidelity": config.IMAGE_STUDIO_STAGING_DEFAULT_STRUCTURE_FIDELITY,
            "creativity": config.IMAGE_STUDIO_STAGING_DEFAULT_CREATIVITY,
        },
        # Multi-view (Task 3.4): the angle presets + count defaults, the DOCUMENTED
        # plausible viewpoint range, the sweep capability (so the button gates
        # gracefully), and the verbatim-close HONEST-LIMIT notice (§4.4). One
        # server-side source of truth for the copy the pane shows.
        "multiview": {
            "angles": multiview.angle_presets(),
            "default_angles": config.IMAGE_STUDIO_MULTIVIEW_DEFAULT_ANGLES,
            "max_angles": config.IMAGE_STUDIO_MULTIVIEW_MAX_ANGLES,
            "plausible_range": multiview.plausible_range(),
            "honest_limit": config.IMAGE_STUDIO_MULTIVIEW_HONEST_LIMIT,
            "sweep": multiview.sweep_capability(),
        },
    }


# ===========================================================================
# Place My Furniture (Task 3.3 ⭐) -- masked placement of a specific piece
# ===========================================================================
# `01_PROJECT_DESIGN.md` §4.2b row "Place My Furniture (masked)": FLUX.1-Fill-dev
# **GGUF Q5_K_S** + IP-Adapter + Fill inpaint. The user brushes a placement mask
# on the (staged or original) room image and uploads a specific furniture product
# image; the piece is put into the masked region. The heavy lifting lives in
# `place_furniture.py` (the cutout contract, the paste, the blend pass, the mask
# composite); this is the thin HTTP layer:
#
#   1. reuse the Task-3.1 structure maps (the working-size photo) -- the
#      per-upload cache, extracted on a miss (base-independent preprocessors);
#   2. background-remove the furniture image (BiRefNet, base-independent
#      `image_removebg`) so ONLY the object is pasted;
#   3. swap to the Fill Q5_K_S base (`image_place`), paste the cutout into the
#      mask and blend it with ONE Fill + IP-Adapter pass (KI-113), Q4_K_M on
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
    """Re-touch the place-furniture idle window so a slow render (or the Q4_K_M
    fallback / the cutout) can't have the ~5-min window expire mid-job."""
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
    """Background worker: ensure the structure maps (the working size), background-
    remove the furniture (BiRefNet), swap to the Fill Q5_K_S base, paste the cutout
    into the mask and blend it with one Fill + IP-Adapter pass, and composite back
    onto the original through the mask. Peak VRAM (estimate) is logged."""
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

    # -- 1. ensure the structure maps (the working-size photo; Task 3.1 cache) --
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

    # -- 4. swap to the Fill Q5_K_S base + paste and blend ------------------------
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
        est_peak_vram_gb=place_furniture.blend_pass_vram_gb("Q5_K_S"),
        est_stacked_vram_gb=place_furniture.blend_pass_vram_gb("Q5_K_S"),
    )
    on_phase("Placing (paste + Fill Q5_K_S blend)…")

    try:
        result = place_furniture.run_place_furniture(
            options=options, maps=maps, mask_path=mask_path, mask_stats=mask_stats,
            cutout_path=cutout_path, save_dir=save_dir,
            on_progress=on_progress, on_phase=on_phase,
        )
    except comfy_driver.ComfyError as exc:
        log.warning("place furniture job %s failed: %s", job.id, exc)
        job.fail(_fallback_job_error(exc))
        return

    results = [_comfy_image_to_result(img, i) for i, img in enumerate(result.images)]
    job.update_meta(
        base=result.base_used, passes=result.passes,
        est_peak_vram_gb=result.est_peak_vram_gb,
        # One pass: nothing stacked or split (fields kept for the UI / scripts).
        est_stacked_vram_gb=result.est_peak_vram_gb,
        freed_between_passes=False,
        sequential_passes=False,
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


# ===========================================================================
# Multi-view: consistent angles (Task 3.4) -- depth-locked re-renders
# ===========================================================================
# `01_PROJECT_DESIGN.md` §4.2b row "Multi-view staging" (Flux GGUF Q5_K_S + depth
# ControlNet, seed/style locked) + §4.4's HONEST LIMIT. From the staged result,
# generate N alternate viewpoints by warping the room's depth map to a MODEST
# camera shift and re-rendering with the SAME seed/style/LoRAs/ControlNet LOCKED,
# so the furnishing stays consistent across angles. The heavy lifting lives in
# `multiview.py` (the angle plan + range clamp, the depth warp, the seed/style
# lock, the per-angle Q4_K_M fallback, the representative mock); this is the thin
# HTTP layer:
#
#   1. ensure the STAGED still's structure maps (depth) -- the per-upload cache,
#      extracted on a miss (base-independent preprocessors);
#   2. swap to the shared Flux Q5_K_S control base (`image_control`) -- reuses the
#      warm staging base with NO reload (service policy);
#   3. run the N depth-locked re-renders via `multiview.run_multiview`.
#
#   POST /api/image_studio/staging/multiview   staged still -> N angle stills (a JOB)

# Idle-policy feature name for multi-view. Service-style; the control base it
# loads is SHARED with staging, so a staging session's warm base is reused.
STAGING_MULTIVIEW_FEATURE = "staging_multiview"


def _touch_staging_multiview_idle() -> None:
    """Re-touch the multi-view idle window so a slow multi-angle render (or the
    Q4_K_M fallback) can't have the ~5-min window expire mid-job."""
    idle_policy.get_policy().touch(PRODUCT_ID, feature=STAGING_MULTIVIEW_FEATURE)


def _multiview_results_dir(job_id: str) -> Path:
    """Per-job output dir under the session temp folder (wiped on product exit)."""
    directory = session.get_store().temp_dir(PRODUCT_ID) / "multiview" / job_id
    directory.mkdir(parents=True, exist_ok=True)
    return directory


class MultiviewRequest(BaseModel):
    """A multi-view request (`01_PROJECT_DESIGN.md` §4.2b). `image` is the STAGED
    still (base64 data URL) to generate alternate angles of. `angles` is the
    number of extra viewpoints (default 3, capped). `style` / `room` / `palette` /
    `lora` / `seed` are the staging selections that produced the still (from the
    staging job's meta), so the re-render LOCKS the same look + seed across every
    angle; omit `seed` for a fresh (still batch-locked) seed. `line_preprocessor`
    aligns the reused Task-3.1 structure cache (the depth map)."""

    image: str
    angles: Optional[int] = None
    style: Optional[str] = None
    room: Optional[str] = None
    palette: Optional[str] = None
    lora: Optional[str] = None
    seed: Optional[int] = None
    line_preprocessor: Literal["mlsd", "lineart"] = config.IMAGE_STUDIO_STRUCTURE_DEFAULT_LINE


def _run_multiview_job(
    job: jobs.ImageJob,
    *,
    options: multiview.MultiviewOptions,
    image_bytes: bytes,
    line_preprocessor: str,
) -> None:
    """Background worker: ensure the staged still's structure maps (depth), swap
    to the Q5_K_S control base, and run the N depth-locked re-renders with the
    seed/style/LoRA/ControlNet LOCKED. Peak VRAM (estimate) is logged for the
    Task-3.4 "<16GB" evidence."""
    manager = model_manager.get_manager()
    store = session.get_store()
    save_dir = _multiview_results_dir(job.id)

    def on_struct_progress(stage: str, fraction: float) -> None:
        job.update(progress=min(0.08, 0.08 * fraction), phase=stage)
        _touch_staging_multiview_idle()

    def on_progress(event: comfy_driver.ProgressEvent) -> None:
        _apply_comfy_progress(job, event)
        _touch_staging_multiview_idle()

    def on_phase(text: str) -> None:
        job.update(phase=text)
        _touch_staging_multiview_idle()

    # -- 1. ensure the staged still's structure maps (depth; Task-3.1 cache) -----
    try:
        maps = structure.extract_structure(
            image_bytes, line_preprocessor=line_preprocessor, store=store,
            on_progress=on_struct_progress,
        )
    except structure.StructureError as exc:
        log.warning("multiview job %s: bad staged still: %s", job.id, exc)
        job.fail(str(exc))
        return
    except comfy_driver.ComfyError as exc:
        log.warning("multiview job %s: structure extraction failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    # -- 2. swap to the shared Q5_K_S control base (reuses the warm staging base) -
    try:
        _acquire_edit_models(manager, [config.IMAGE_STUDIO_MULTIVIEW_KEY])
    except comfy_driver.ComfyError as exc:
        log.warning("multiview job %s: control base load failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    est = manager.estimated_vram_gb()
    job.update_meta(
        multiview=options.to_public(), structure=maps.to_public(),
        plausible_range=multiview.plausible_range(),
        honest_limit=config.IMAGE_STUDIO_MULTIVIEW_HONEST_LIMIT,
        est_vram_gb=est, est_peak_vram_gb=multiview.angle_pass_vram_gb("Q5_K_S"),
    )
    on_phase("Generating consistent angles (depth-locked re-render)…")

    # -- 3. run the depth-locked re-renders (the Q4_K_M fallback lives in run_) ---
    try:
        result = multiview.run_multiview(
            options=options, maps=maps, save_dir=save_dir,
            on_progress=on_progress, on_phase=on_phase,
        )
    except comfy_driver.ComfyError as exc:
        log.warning("multiview job %s failed: %s", job.id, exc)
        job.fail(_fallback_job_error(exc))
        return

    results = [_comfy_image_to_result(img, i) for i, img in enumerate(result.images)]
    job.update_meta(
        base=result.base_used, passes=result.passes,
        angles=[a.to_public() for a in result.angles],
        est_peak_vram_gb=result.est_peak_vram_gb,
        downgraded=(result.base_used == "Q4_K_M"),
        seed=result.options.seed, seed_locked=True,
        est_vram_gb=manager.estimated_vram_gb(), from_cache=maps.from_cache,
    )
    tag = " (Q4_K_M fallback)" if result.base_used == "Q4_K_M" else ""
    job.complete(
        results,
        phase=f"{len(results)} consistent angle(s) — same room, seed locked{tag}",
    )
    log.info(
        "multiview job %s: %d angle(s) via %s, est peak VRAM %.2fGB (< %.0fGB), "
        "seed %d locked, maps from_cache=%s",
        job.id, len(results), result.base_used, result.est_peak_vram_gb,
        config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB, result.options.seed, maps.from_cache,
    )


@router.post("/multiview", response_model=JobResponse)
def multiview_endpoint(payload: MultiviewRequest) -> JobResponse:
    """Generate consistent extra angles of a staged room (Task 3.4). Validates the
    staged still + the (optional) locked staging selections (422 before any model
    loads), decides the FIRST model to make resident (the base-independent
    preprocessors on a structure-cache miss, else the control base), then starts
    the pollable job. The SAME seed / style / LoRAs / ControlNet are locked across
    every angle so they read as one staged room -- NOT a 3D walkthrough."""
    data, _mime, _size = _decode_uploaded_image(payload.image, field="image")

    try:
        line_key = structure.resolve_line_preprocessor(payload.line_preprocessor)
        options = multiview.plan(
            style=payload.style, room=payload.room, palette=payload.palette,
            lora_filename=payload.lora, angle_count=payload.angles, seed=payload.seed,
        )
    except (structure.StructureError, multiview.MultiviewError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # First-load decision (mirrors staging): reuse the Task-3.1 cache if it already
    # holds this staged still's maps (-> load the control base straight away), else
    # load the small base-independent preprocessors first (the worker extracts,
    # then swaps to the control base). Exactly ONE set is resident at a time.
    cached = structure.peek_cache(data, line_preprocessor=line_key)
    first_key = (
        config.IMAGE_STUDIO_MULTIVIEW_KEY if cached is not None
        else config.IMAGE_STUDIO_STRUCTURE_KEY
    )
    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, STAGING_MULTIVIEW_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=STAGING_MULTIVIEW_FEATURE)
    manager = model_manager.get_manager()
    try:
        _acquire_edit_models(manager, [first_key])
    except comfy_driver.ComfyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    job = jobs.new_job("staging_multiview", product_id=PRODUCT_ID, meta={
        "sub_mode": "multiview", "multiview": options.to_public(), "base": "Q5_K_S",
        "model_keys": [config.IMAGE_STUDIO_MULTIVIEW_KEY],
        "honest_limit": config.IMAGE_STUDIO_MULTIVIEW_HONEST_LIMIT,
        "from_cache": cached is not None,
    })
    job.mark_running(phase="Loading Flux (GGUF Q5_K_S)…" if cached is not None
                     else "Preparing structure…")
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)
    jobs.run_in_thread(job, lambda: _run_multiview_job(
        job, options=options, image_bytes=data, line_preprocessor=line_key,
    ))
    log.info("multiview: started job %s (%d angle(s), structure %s, seed=%d)",
             job.id, options.angle_count, "cached" if cached is not None else "extract",
             options.seed)
    return _to_response(job)


# ===========================================================================
# Multi-view: the optional Wan2.2 camera sweep (Task 3.4) -- the Flux<->Wan swap
# ===========================================================================
# `01_PROJECT_DESIGN.md` §4.2b "Wan2.2 sweep"; §4.4 (short clip, not a walkthrough).
# The staged still -> a short gentle camera-sweep clip on Wan2.2 TI2V-5B (GGUF Q8).
# Wan needs ~12-14GB and CANNOT co-reside with the ~14GB Flux stack, so the Model
# Manager UNLOADS the Flux control base FIRST, loads Wan, renders, and reloads the
# control base ON RETURN -- an explicit, LOGGED load-swap (the ColQwen-ingest
# precedent). Gated behind a capability check so the button degrades gracefully
# until Phase 7 installs Wan.
#
#   POST /api/image_studio/staging/sweep             staged still -> a clip (a JOB)
#   GET  /api/image_studio/staging/sweep/capability  is the sweep offered? (button gate)

STAGING_SWEEP_FEATURE = "staging_sweep"


def _touch_staging_sweep_idle() -> None:
    """Re-touch the sweep idle window so a slow Wan render can't have the ~5-min
    window expire mid-job."""
    idle_policy.get_policy().touch(PRODUCT_ID, feature=STAGING_SWEEP_FEATURE)


def _sweep_results_dir(job_id: str) -> Path:
    directory = session.get_store().temp_dir(PRODUCT_ID) / "sweep" / job_id
    directory.mkdir(parents=True, exist_ok=True)
    return directory


class SweepRequest(BaseModel):
    """A camera-sweep request (`01_PROJECT_DESIGN.md` §4.2b). `image` is the STAGED
    still (base64 data URL) to animate into a short gentle camera-sweep clip. No
    other inputs -- the sweep is a Wan image-to-video of the staged room."""

    image: str


def _sweep_clip_result(clip: comfy_driver.ComfyImage, mime: str) -> jobs.ImageResult:
    """Embed the sweep clip as an in-memory base64 `data:` URL, PRESERVING its
    video/animation mime (`_comfy_image_to_result` would force image/png). Real
    Wan produces `video/mp4`; the sandbox mock an animated `image/webp` -- the
    frontend renders a `<video>` or `<img>` by this mime."""
    return jobs.ImageResult(
        index=0, filename=clip.filename, mime=mime,
        data_url=vlm.image_bytes_to_data_url(clip.data, mime),
    )


def _sweep_reload_keys(swap: Dict[str, Any]) -> List[str]:
    """What the sweep reloads on return (KI-127). An explicit
    `OFFLINE_AI_IMAGE_STUDIO_SWEEP_RELOAD_KEY` wins ("" reloads nothing).
    Otherwise: the Flux base(s) Image Studio had loaded when the sweep started
    (`swap["before"]`, recorded only when Image Studio was the active product),
    never Wan and never a base-independent tool; none -> nothing."""
    override = config.IMAGE_STUDIO_SWEEP_RELOAD_KEY
    if override is not None:
        return [override] if override else []
    if swap.get("before_product") != PRODUCT_ID:
        return []
    return [k for k in swap.get("before", [])
            if k in config.IMAGE_STUDIO_SWEEP_FLUX_BASE_KEYS]


def _swap_back_from_sweep(manager: model_manager.ModelManager, swap: Dict[str, Any]) -> None:
    """RELOAD ON RETURN: unload Wan and reload the Flux base that was loaded
    before the sweep, so the staging session stays warm for the next step
    (design: "reload on return"; KI-127: `image_place` after a furnish,
    `image_control` after an exterior). Best-effort -- a reload hiccup must never
    crash the worker or mask the sweep's own outcome (mirrors the free_memory
    best-effort pattern). Records what happened on `swap` for the job meta (the
    swap-ordering evidence): `reloaded_on_return` is the reloaded key, or None."""
    reload_keys = _sweep_reload_keys(swap)
    try:
        if reload_keys:
            _acquire_edit_models(manager, reload_keys)  # unloads Wan, loads the base
            swap["reloaded_on_return"] = (
                reload_keys[0] if len(reload_keys) == 1 else list(reload_keys))
            log.info("staging sweep: Wan unloaded -- reloaded the Flux base "
                     "'%s' on return", ", ".join(reload_keys))
        else:
            manager.unload_product(PRODUCT_ID)  # unload Wan; next staging op lazy-loads
            swap["reloaded_on_return"] = None
            log.info("staging sweep: Wan unloaded -- no Flux base to reload; the "
                     "next staging op loads its own")
    except Exception as exc:  # noqa: BLE001 -- best-effort; never crash the worker on reload
        swap["reload_error"] = str(exc)
        log.warning("staging sweep: reload-on-return failed (%s) -- Release VRAM / the "
                    "next staging op will recover", exc)


def _run_sweep_job(job: jobs.ImageJob, *, image_bytes: bytes) -> None:
    """Background worker: the explicit, logged Flux<->Wan LOAD-SWAP + the sweep.

    Ordering (proven in the server log by the Model Manager + recorded on the job
    meta's `model_swap`): unload the Flux stack FIRST -> load Wan (~12-14GB) ->
    render the clip -> reload the base found before ON RETURN. Wan is swapped back in a
    `finally` so a mid-sweep failure never leaves ~13GB resident. The two bases
    never co-reside (that would bust 16GB)."""
    manager = model_manager.get_manager()
    store = session.get_store()
    save_dir = _sweep_results_dir(job.id)

    def on_progress(event: comfy_driver.ProgressEvent) -> None:
        _apply_comfy_progress(job, event)
        _touch_staging_sweep_idle()

    def on_phase(text: str) -> None:
        job.update(phase=text)
        _touch_staging_sweep_idle()

    # Capability guard (belt-and-suspenders; the endpoint already gated a 409).
    cap = multiview.sweep_capability()
    if not cap.get("available"):
        job.fail(str(cap.get("reason", "The camera sweep is unavailable.")))
        return

    still_path = store.save_upload(PRODUCT_ID, "sweep_staged.png", image_bytes)

    # -- the explicit Flux<->Wan LOAD-SWAP: unload the Flux stack FIRST ----------
    pre_status = manager.status()
    pre = pre_status["loaded_models"]
    swap: Dict[str, Any] = {
        "before": list(pre),
        "before_product": pre_status["active_product"],
        "unloaded_flux": [k for k in pre if k != config.IMAGE_STUDIO_SWEEP_KEY],
        "loaded_for_sweep": config.IMAGE_STUDIO_SWEEP_KEY,
    }
    on_phase("Unloading the Flux stack, loading Wan2.2 TI2V-5B (~12–14GB)…")
    try:
        # _acquire_edit_models unloads the currently-resident DIFFERENT set (the
        # Flux control base) BEFORE loading Wan -- so the two never co-reside. The
        # Model Manager logs the unload-then-load ordering.
        _acquire_edit_models(manager, [config.IMAGE_STUDIO_SWEEP_KEY])
    except comfy_driver.ComfyError as exc:
        log.warning("staging sweep job %s: Wan base load failed: %s", job.id, exc)
        job.fail(str(exc))
        _swap_back_from_sweep(manager, swap)  # nothing loaded, but restore the base
        job.update_meta(model_swap=swap)
        return

    est = manager.estimated_vram_gb()
    # Record the resident-VRAM estimate WITH Wan loaded (and Flux unloaded) -- this
    # is the no-co-residence evidence: it is Wan's footprint ALONE (~13GB), never
    # Flux (~14GB) + Wan (~13GB) = ~27GB, proving the Flux stack was unloaded FIRST.
    swap["sweep_vram_gb"] = est
    job.update_meta(
        model_swap=swap, est_vram_gb=est, est_peak_vram_gb=multiview.sweep_vram_gb(),
        base="Wan2.2-TI2V-5B", honest_limit=config.IMAGE_STUDIO_MULTIVIEW_HONEST_LIMIT,
    )
    log.info("staging sweep job %s: Flux stack unloaded, Wan resident -- est VRAM "
             "%.2fGB (< %.0fGB; Flux+Wan never co-resident)", job.id, est,
             config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB)

    result = None
    try:
        result = multiview.run_sweep(
            staged_still_path=still_path, save_dir=save_dir,
            on_progress=on_progress, on_phase=on_phase,
        )
    except multiview.SweepUnavailableError as exc:
        job.fail(str(exc))
    except (multiview.MultiviewError, comfy_driver.ComfyError) as exc:
        log.warning("staging sweep job %s failed: %s", job.id, exc)
        job.fail(str(exc))
    finally:
        # RELOAD ON RETURN -- always (even on failure), so the ~13GB Wan is freed.
        _swap_back_from_sweep(manager, swap)

    job.update_meta(model_swap=swap, est_vram_gb=manager.estimated_vram_gb())
    if result is None:
        return  # the job already failed above

    clip_result = _sweep_clip_result(result.clip, result.mime)
    job.update_meta(
        sweep={"seconds": result.seconds, "fps": result.fps, "frames": result.frames,
               "mode": result.mode, "mime": result.mime},
        est_peak_vram_gb=result.est_peak_vram_gb,
    )
    job.complete([clip_result], phase="Camera sweep ready — a short clip, not a walkthrough")
    log.info(
        "staging sweep job %s: %s clip (%s), swap %s -> reloaded '%s', est peak VRAM "
        "%.2fGB (< %.0fGB)",
        job.id, result.mode, result.mime, swap.get("unloaded_flux"),
        swap.get("reloaded_on_return"), result.est_peak_vram_gb,
        config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB,
    )


@router.get("/sweep/capability")
def sweep_capability_endpoint() -> Dict[str, Any]:
    """Is the camera-sweep button offered, and why (Task 3.4)? The frontend gates
    the button on `available` so the feature degrades gracefully until Phase 7
    installs Wan2.2 (the "or the button is cleanly gated")."""
    return multiview.sweep_capability()


@router.post("/sweep", response_model=JobResponse)
def sweep_endpoint(payload: SweepRequest) -> JobResponse:
    """Render a short gentle camera-sweep clip from a staged still (Task 3.4).

    Gated by the capability check (409 if Wan2.2 is unavailable -- the button is
    cleanly gated client-side too). Starts a pollable job that performs the
    explicit Flux<->Wan load-swap (unload the Flux stack first, load Wan, render,
    reload the control base on return). The honest limit stands: a short clip, NOT
    a 3D walkthrough."""
    data, _mime, _size = _decode_uploaded_image(payload.image, field="image")

    cap = multiview.sweep_capability()
    if not cap.get("available"):
        # 409 Conflict: the request is well-formed but the feature isn't available
        # in this environment yet (Wan not installed / disabled) -- a clean gate,
        # not a 500. The frontend hides the button, but a direct call still gates.
        raise HTTPException(status_code=409, detail=str(cap.get("reason",
                            "The camera sweep is unavailable in this environment.")))

    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, STAGING_SWEEP_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=STAGING_SWEEP_FEATURE)

    job = jobs.new_job("staging_sweep", product_id=PRODUCT_ID, meta={
        "sub_mode": "sweep", "model_keys": [config.IMAGE_STUDIO_SWEEP_KEY],
        "base": "Wan2.2-TI2V-5B", "capability": cap,
        "honest_limit": config.IMAGE_STUDIO_MULTIVIEW_HONEST_LIMIT,
    })
    job.mark_running(phase="Preparing the Flux↔Wan swap…")
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)
    jobs.run_in_thread(job, lambda: _run_sweep_job(job, image_bytes=data))
    log.info("staging sweep: started job %s (mode=%s)", job.id, cap.get("mode"))
    return _to_response(job)


# ===========================================================================
# Refine + upscale finishing loop (Task 3.5) -- touch-up + upscale on the
# CURRENT staged/placed result
# ===========================================================================
# `01_PROJECT_DESIGN.md` §4.4's staging journey ("refine -> upscale -> export").
# The finishing tools scoped to whatever the pane currently shows as the staged
# result -- composed almost entirely from EXISTING pieces (Task 3.5: "mostly
# composition of existing pieces -- keep it thin"):
#
#   POST /api/image_studio/staging/touch_up   mask-brush inpaint (Fill Q5_K_S)
#   POST /api/image_studio/staging/upscale    Real-ESRGAN 2x/4x (base-independent)
#
# Touch-up reopens the Task-2.4 mask-brush inpaint, but on the Fill GGUF Q5_K_S
# base (`finishing.py`, `config.IMAGE_STUDIO_TOUCHUP_KEY` -- the SAME MODEL_TABLE
# row Place My Furniture loads) so it stays in the control-heavy format every
# other staging op uses. Upscale is Task 2.4's Real-ESRGAN recipe composed
# VERBATIM via `image_studio.service._build_upscale_plan` -- the Model Manager's
# pre-unload (`_acquire_edit_models`) drops any resident Flux base FIRST, so
# upscale runs with NO Flux base loaded (verifiable on the meter). Both endpoints
# return the shared pollable image job; the frontend chains every output as the
# pane's new "current result" with a client-side undo stack (session-held,
# wiped on leaving the page -- there is no server-side "current result" state).

# Idle-policy feature names (service-style, like every other staging feature):
# distinct from STAGING_PLACE_FEATURE / EDIT_FEATURE even though touch-up SHARES
# the `image_place` model key with Place My Furniture and upscale shares the
# `image_upscale` recipe with Edit -- each pane/capability gets its own feature
# name for clarity (the idle timer itself only tracks per-style activity, so this
# is a naming convenience, not a functional split).
STAGING_TOUCHUP_FEATURE = "staging_touch_up"
STAGING_UPSCALE_FEATURE = "staging_upscale"


def _touch_staging_touchup_idle() -> None:
    """Re-touch the touch-up idle window so a slow Fill render (or the Q4_K_M
    fallback) can't have the ~5-min window expire mid-job."""
    idle_policy.get_policy().touch(PRODUCT_ID, feature=STAGING_TOUCHUP_FEATURE)


def _touch_staging_upscale_idle() -> None:
    """Re-touch the upscale idle window (mirrors `_touch_staging_touchup_idle`)."""
    idle_policy.get_policy().touch(PRODUCT_ID, feature=STAGING_UPSCALE_FEATURE)


def _finishing_results_dir(job_id: str) -> Path:
    """Per-job output dir under the session temp folder (wiped on product exit)."""
    directory = session.get_store().temp_dir(PRODUCT_ID) / "finishing" / job_id
    directory.mkdir(parents=True, exist_ok=True)
    return directory


# ---------------------------------------------------------------------------
# Touch up -- the Task-2.4 mask-brush inpaint, on the Fill GGUF Q5_K_S base
# ---------------------------------------------------------------------------


class TouchUpRequest(BaseModel):
    """A staging "Touch up" request (Task 3.5). `image` is the CURRENT staged/
    placed result to fix; `mask` is the brushed region to regenerate (white =
    repaint) -- mirrors Task 2.4's `InpaintRequest` exactly: `Optional` so a
    missing OR empty mask both hit the same clear 422 below (paint precisely,
    or nothing happens), rather than an omitted field surfacing a generic
    Pydantic "field required" error instead. `prompt` guides what the region
    becomes (may be empty for a context-aware fill, same as Task 2.4)."""

    image: str
    mask: Optional[str] = None
    prompt: str = ""


def _run_touch_up_job(
    job: jobs.ImageJob, *, image_path: Path, mask_path: Path, prompt: str, size: Tuple[int, int],
) -> None:
    """Background worker: run the single-pass Fill Q5_K_S touch-up inpaint (the
    Q5_K_S -> Q4_K_M OOM fallback lives in `finishing.run_touch_up`). Peak VRAM
    (estimate) is logged for the Task-3.5 evidence."""
    manager = model_manager.get_manager()
    job.update_meta(est_vram_gb=manager.estimated_vram_gb())

    def on_progress(event: comfy_driver.ProgressEvent) -> None:
        _apply_comfy_progress(job, event)
        _touch_staging_touchup_idle()

    try:
        result = finishing.run_touch_up(
            image_path=image_path, mask_path=mask_path, prompt=prompt, size=size,
            save_dir=_finishing_results_dir(job.id), on_progress=on_progress,
        )
    except comfy_driver.ComfyError as exc:
        log.warning("staging touch-up job %s failed: %s", job.id, exc)
        job.fail(_fallback_job_error(exc))
        return

    results = [_comfy_image_to_result(img, i) for i, img in enumerate(result.images)]
    working_w, working_h = result.working_size
    job.update_meta(
        base=result.base_used, downgraded=(result.base_used == "Q4_K_M"),
        est_peak_vram_gb=result.est_peak_vram_gb, est_vram_gb=manager.estimated_vram_gb(),
        working_width=working_w, working_height=working_h,
    )
    tag = " (Q4_K_M fallback)" if result.base_used == "Q4_K_M" else ""
    job.complete(results, phase=f"Touch-up applied — Fill {result.base_used}{tag}")
    log.info(
        "staging touch-up job %s: done via %s, est peak VRAM %.2fGB (< %.0fGB)",
        job.id, result.base_used, result.est_peak_vram_gb, config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB,
    )


@router.post("/touch_up", response_model=JobResponse)
def touch_up(payload: TouchUpRequest) -> JobResponse:
    """The staging pane's "Touch up" action (Task 3.5): the Task-2.4
    mask-brush inpaint reopened on the current staged/placed result, staying
    in the control-heavy Fill GGUF Q5_K_S format
    (`config.IMAGE_STUDIO_TOUCHUP_KEY` -- SHARED with Place My Furniture, so no
    reload if it's already resident). Requires a painted mask (422 otherwise,
    the same contract as Task 2.4's inpaint). The output becomes the pane's new
    "current result" (the frontend chains it with an undo stack)."""
    # Unlike Task 2.4's inpaint (whose outpaint branch legitimately skips the
    # mask), touch-up always requires one -- check the cheap string first so a
    # request that's guaranteed to 422 doesn't pay for a full image decode.
    if not payload.mask or not payload.mask.strip():
        raise HTTPException(
            status_code=422,
            detail="a painted mask is required for touch-up (paint the region to "
            "fix on the current result, then try again)",
        )
    data, mime, size = _decode_uploaded_image(payload.image)
    mask_data, mask_mime, _mask_size = _decode_uploaded_image(payload.mask, field="mask")

    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, STAGING_TOUCHUP_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=STAGING_TOUCHUP_FEATURE)
    manager = model_manager.get_manager()
    try:
        _acquire_edit_models(manager, [config.IMAGE_STUDIO_TOUCHUP_KEY])
    except comfy_driver.ComfyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    image_path = _persist_edit_input(data, mime, "staging_touchup_input")
    mask_path = _persist_edit_input(mask_data, mask_mime, "staging_touchup_mask")

    job = jobs.new_job("staging_touch_up", product_id=PRODUCT_ID, meta={
        "sub_mode": "touch_up", "prompt": payload.prompt.strip() or None,
        "base": "Q5_K_S", "model_keys": [config.IMAGE_STUDIO_TOUCHUP_KEY],
    })
    job.mark_running(phase="Loading Fill (GGUF Q5_K_S)…")
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)
    jobs.run_in_thread(job, lambda: _run_touch_up_job(
        job, image_path=image_path, mask_path=mask_path, prompt=payload.prompt.strip(), size=size,
    ))
    log.info("staging touch-up: started job %s", job.id)
    return _to_response(job)


# ---------------------------------------------------------------------------
# Upscale -- Task 2.4's Real-ESRGAN 2x/4x recipe, composed verbatim
# ---------------------------------------------------------------------------


class StagingUpscaleRequest(BaseModel):
    """A staging "Upscale" request (Task 3.5). `image` is the CURRENT staged/
    placed/touched-up result to upscale."""

    image: str
    scale: Literal[2, 4] = 2


@router.post("/upscale", response_model=JobResponse)
def staging_upscale(payload: StagingUpscaleRequest) -> JobResponse:
    """Upscale the current staged/placed/touched-up result 2x/4x (Task 3.5) via
    Task 2.4's base-independent Real-ESRGAN recipe -- composed verbatim: the
    SAME plan builder (`_build_upscale_plan`) AND the SAME job runner
    (`_run_edit_workflow`, parameterized with this pane's own idle-touch
    callback / results dir / phase string instead of Edit's). Loads ONLY the
    small `image_upscale` tool: `_acquire_edit_models`'s pre-unload drops any
    resident Flux base FIRST (staging's control base, Place's Fill base, or
    touch-up's Fill base) -- upscale runs with NO Flux base resident,
    verifiable on the meter (the Task-3.5 "Flux unloaded first" guarantee)."""
    data, mime, size = _decode_uploaded_image(payload.image)
    input_path = _persist_edit_input(data, mime, "staging_upscale_input")
    plan = _build_upscale_plan(input_path, int(payload.scale), size)

    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, STAGING_UPSCALE_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=STAGING_UPSCALE_FEATURE)
    manager = model_manager.get_manager()
    try:
        _acquire_edit_models(manager, plan.model_keys)
    except comfy_driver.ComfyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    job = jobs.new_job("staging_upscale", product_id=PRODUCT_ID, meta={
        "sub_mode": "upscale", "scale": int(payload.scale), "base": plan.base_label,
        "base_independent": plan.base_independent, "model_keys": list(plan.model_keys),
    })
    job.mark_running(phase="Loading Real-ESRGAN…")
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)
    jobs.run_in_thread(job, lambda: _run_edit_workflow(
        job, plan, on_idle_touch=_touch_staging_upscale_idle,
        results_dir=_finishing_results_dir(job.id),
        complete_phase=f"Upscaled {payload.scale}× — Flux base not loaded",
        log_prefix="staging",
    ))
    log.info("staging upscale: started job %s (%sx, base_independent=%s)",
             job.id, payload.scale, plan.base_independent)
    return _to_response(job)


# ===========================================================================
# Look-around tour (2026-12-08) -- a Street-View-style 360 view per room
# ===========================================================================
# One job builds one room's 360 (equirectangular) image from a photo or a phone
# panorama (`lookaround.py` holds the projection maths). The steps, each model
# loaded alone through `_acquire_edit_models`:
#
#   [photo + stage]   stage the photo first (the Phase-3 staging pipeline);
#   project           place the photo / strip on the 2:1 canvas (CPU);
#   fill              FLUX.1-Fill fp8 paints what the camera did not see;
#   seam              turn the canvas round 180 degrees and repaint the band
#                     where the two ends meet, so the view wraps cleanly;
#   [panorama + stage] stage the whole 360 canvas;
#   upscale           Real-ESRGAN to the output width;
#   paste back        the real pixels, re-projected at full size (CPU).
#
# The page keeps the tour (rooms + arrows) in memory and can export it as one
# offline HTML file; the server keeps nothing beyond the job, wiped on exit.

STAGING_LOOKAROUND_FEATURE = "staging_lookaround"


def _touch_lookaround_idle() -> None:
    idle_policy.get_policy().touch(PRODUCT_ID, feature=STAGING_LOOKAROUND_FEATURE)


def _image_bytes(image: Image.Image, fmt: str = "PNG", **save: Any) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, **save)
    return buffer.getvalue()


class LookAroundRequest(BaseModel):
    """One room of a look-around tour. `kind` auto-detects a phone panorama or
    a 2:1 360 image from the aspect ratio. `lens_mm` (35 mm-equivalent) sets a
    photo's field of view; omitted, it comes from the EXIF or defaults to a
    phone's main camera. `coverage` is how many degrees a panorama goes round
    (guessed from its shape when omitted). `stage` runs the staging pipeline
    (furnish an empty room / restyle a furnished one) with `style`/`room`/
    `palette`; `from_staged` says the image is already a staged result, so the
    invented walls should match that style. `description` overrides the prompt
    for the invented parts."""

    image: str
    kind: Literal["auto", "photo", "panorama"] = "auto"
    lens_mm: Optional[float] = None
    coverage: Optional[float] = None
    stage: Literal["none", "furnish", "restyle"] = "none"
    style: Optional[str] = None
    room: Optional[str] = None
    palette: Optional[str] = None
    description: str = ""
    from_staged: bool = False
    seed: Optional[int] = None
    line_preprocessor: Literal["mlsd", "lineart"] = config.IMAGE_STUDIO_STRUCTURE_DEFAULT_LINE


def _band_progress(job: jobs.ImageJob, label: str, band: Tuple[float, float]):
    low, high = band

    def on_progress(event: comfy_driver.ProgressEvent) -> None:
        if event.type == "progress" and event.max:
            job.update(progress=low + (high - low) * event.value / event.max,
                       phase=f"{label}… step {event.value}/{event.max}")
        _touch_lookaround_idle()

    return on_progress


def _lookaround_fill(
    job: jobs.ImageJob, canvas: Image.Image, mask: Image.Image, plan: lookaround.LookAroundPlan,
    *, label: str, band: Tuple[float, float], used: List[str],
) -> Image.Image:
    """One FLUX.1-Fill pass over `mask` (white = paint), composited back
    through the (softened) mask so the rest of the canvas skips the VAE round
    trip unchanged."""
    store = session.get_store()
    width, height = canvas.size
    job.update(progress=band[0], phase=f"Loading FLUX.1-Fill for {label.lower()}…")
    _acquire_edit_models(model_manager.get_manager(), [config.IMAGE_STUDIO_LOOKAROUND_FILL_KEY])
    used.append(config.IMAGE_STUDIO_LOOKAROUND_FILL_KEY)
    canvas_path = store.save_upload(PRODUCT_ID, "lookaround_canvas.png", _image_bytes(canvas))
    mask_path = store.save_upload(PRODUCT_ID, "lookaround_mask.png", _image_bytes(mask))
    images = comfy_driver.run_workflow(
        _edit_workflow_path("inpaint"),
        {
            "title:Positive Prompt": {"text": plan.prompt},
            "title:Flux Guidance": {"guidance": config.IMAGE_STUDIO_EDIT_INPAINT_GUIDANCE},
            "title:Sampler": {"seed": plan.seed, "steps": config.IMAGE_STUDIO_EDIT_INPAINT_STEPS,
                              "denoise": 1.0},
            "title:Resize Input": {"width": width, "height": height},
            "title:Resize Mask": {"width": width, "height": height},
        },
        input_images={"title:Input Image": canvas_path, "title:Mask Image": mask_path},
        on_progress=_band_progress(job, label, band),
        save_dir=_staging_results_dir(job.id),
        workflow_name="lookaround_fill",
    )
    if not images:
        raise comfy_driver.ComfyError(f"{label} produced no image")
    with Image.open(io.BytesIO(images[0].data)) as opened:
        painted = opened.convert("RGB").resize(canvas.size, Image.LANCZOS)
    soft = mask.filter(ImageFilter.GaussianBlur(2))
    return Image.composite(painted, canvas.convert("RGB"), soft)


def _lookaround_stage(
    job: jobs.ImageJob, image: Image.Image, options: staging.StagingOptions, line_key: str,
    *, band: Tuple[float, float], used: List[str],
) -> Image.Image:
    """Run the Phase-3 staging pipeline on `image` (a photo, or the whole 360
    canvas) and return the staged render."""
    manager = model_manager.get_manager()
    store = session.get_store()
    data = _image_bytes(image)
    job.update(progress=band[0], phase="Staging: reading the room's structure…")
    if structure.peek_cache(data, line_preprocessor=line_key) is None:
        _acquire_edit_models(manager, [config.IMAGE_STUDIO_STRUCTURE_KEY])
        used.append(config.IMAGE_STUDIO_STRUCTURE_KEY)
    maps = structure.extract_structure(data, line_preprocessor=line_key, store=store)
    # KI-134: the same prompt and base as the staging endpoints -- the VLM's
    # floor phrase first, then the mode's own base (Fill for furnish/restyle).
    options, vlm_loaded = _describe_for_staging(
        job, manager, options, maps,
        on_phase=lambda text: job.update(phase=f"Staging: {text[:1].lower()}{text[1:]}"),
    )
    if vlm_loaded:
        used.append(config.KB_VLM_KEY)
    base_key = staging.mode_model_key(options.mode)
    _acquire_edit_models(manager, [base_key])
    used.append(base_key)
    result = staging.run_staging(
        options=options, maps=maps, save_dir=_staging_results_dir(job.id),
        on_progress=_band_progress(job, "Staging", band),
        on_phase=lambda text: job.update(phase=text),
    )
    if not result.images:
        raise comfy_driver.ComfyError("staging produced no image")
    with Image.open(io.BytesIO(result.images[0].data)) as opened:
        return opened.convert("RGB")


def _lookaround_upscale(
    job: jobs.ImageJob, canvas: Image.Image, target: Tuple[int, int],
    *, band: Tuple[float, float], used: List[str],
) -> Image.Image:
    factor = enhance.esrgan_factor(canvas.size, target)
    if factor:
        job.update(progress=band[0], phase="Loading Real-ESRGAN…")
        _acquire_edit_models(model_manager.get_manager(), [config.IMAGE_STUDIO_EDIT_UPSCALE_KEY])
        used.append(config.IMAGE_STUDIO_EDIT_UPSCALE_KEY)
        path = session.get_store().save_upload(PRODUCT_ID, "lookaround_upscale.png", _image_bytes(canvas))
        images = comfy_driver.run_workflow(
            _edit_workflow_path("upscale"),
            {
                "title:Load Upscaler": {"model_name": config.IMAGE_STUDIO_EDIT_UPSCALE_MODELS[factor]},
                "title:Resize To Target": {"width": target[0], "height": target[1]},
            },
            input_images={"title:Input Image": path},
            on_progress=_band_progress(job, "Upscaling", band),
            save_dir=_staging_results_dir(job.id),
            workflow_name="lookaround_upscale",
        )
        if not images:
            raise comfy_driver.ComfyError("upscale produced no image")
        with Image.open(io.BytesIO(images[0].data)) as opened:
            canvas = opened.convert("RGB")
    if canvas.size != target:
        canvas = canvas.resize(target, Image.LANCZOS)
    return canvas


def _run_lookaround_job(
    job: jobs.ImageJob, *, source: Image.Image, plan: lookaround.LookAroundPlan,
    options: Optional[staging.StagingOptions], line_key: str,
) -> None:
    used: List[str] = []
    stage_photo = plan.stage != "none" and plan.kind == "photo"
    stage_canvas = plan.stage != "none" and plan.kind != "photo"
    # Progress bands, in the order the steps run.
    names = [n for n, on in (("stage_photo", stage_photo), ("fill", plan.kind != "equirect"),
                             ("seam", plan.needs_seam_pass), ("stage_canvas", stage_canvas),
                             ("upscale", True)) if on]
    edges = [0.05 + 0.9 * i / len(names) for i in range(len(names) + 1)]
    band = dict(zip(names, zip(edges, edges[1:])))
    missing = 0.0
    try:
        real = source
        if stage_photo:
            real = _lookaround_stage(job, source, options, line_key, band=band["stage_photo"], used=used)
        job.update(phase="Placing the photo on the 360° canvas…")
        if plan.kind == "equirect" and not stage_canvas:
            # Already a full 360 and nothing to paint: keep every pixel and go
            # straight to the output size.
            canvas, known = real.convert("RGB"), None
        else:
            canvas, known = lookaround.project(real, plan.kind, plan.work_size,
                                               fov=plan.fov, coverage=plan.coverage)
            missing = lookaround.unknown_fraction(known)
        if missing > config.IMAGE_STUDIO_LOOKAROUND_MIN_UNKNOWN:
            canvas = _lookaround_fill(job, canvas, lookaround.fill_mask(known), plan,
                                      label="Painting the unseen walls", band=band["fill"], used=used)
        if plan.needs_seam_pass:
            rolled = _lookaround_fill(job, lookaround.roll_half(canvas),
                                      lookaround.seam_mask(plan.work_size), plan,
                                      label="Joining the seam", band=band["seam"], used=used)
            canvas = lookaround.roll_half(rolled)
        if stage_canvas:
            canvas = _lookaround_stage(job, canvas, options, line_key, band=band["stage_canvas"], used=used)
        canvas = _lookaround_upscale(job, canvas, plan.output_size, band=band["upscale"], used=used)
        pasted = plan.kind != "equirect" and not stage_canvas
        if pasted:
            job.update(progress=0.97, phase="Putting the real pixels back…")
            full, full_known = lookaround.project(real, plan.kind, plan.output_size,
                                                  fov=plan.fov, coverage=plan.coverage)
            canvas = lookaround.paste_back(canvas, full, full_known)
    except (comfy_driver.ComfyError, structure.StructureError, staging.StagingError,
            lookaround.LookAroundError) as exc:
        log.warning("look-around job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    data = _image_bytes(canvas, "JPEG", quality=config.IMAGE_STUDIO_LOOKAROUND_JPEG_QUALITY)
    result = jobs.ImageResult(
        index=0, filename=f"room_360_{job.id}.jpg", mime="image/jpeg",
        data_url=vlm.image_bytes_to_data_url(data, "image/jpeg"),
    )
    job.update_meta(
        invented_fraction=round(missing, 3), models_used=used, seam_pass=plan.needs_seam_pass,
        pasted_back=pasted, output_size=list(canvas.size),
        est_vram_gb=model_manager.get_manager().estimated_vram_gb(),
    )
    job.complete([result], phase=f"Done — 360° view {canvas.width}×{canvas.height}")
    log.info("look-around job %s: %s, %.0f%% invented, models %s", job.id, plan.kind,
             100 * missing, used or "none")


@router.post("/lookaround", response_model=JobResponse)
def lookaround_room(payload: LookAroundRequest) -> JobResponse:
    """Build one room's 360 view for the look-around tour (see the section
    comment above). Returns the shared image-job shape; the result is a 2:1
    equirectangular JPEG the page's viewer wraps onto a sphere."""
    data, _mime, _size = _decode_uploaded_image(payload.image)
    with Image.open(io.BytesIO(data)) as opened:
        exif_lens = lookaround.exif_lens_mm(opened)
    source = enhance.load_upright(io.BytesIO(data)).convert("RGB")

    options: Optional[staging.StagingOptions] = None
    try:
        line_key = structure.resolve_line_preprocessor(payload.line_preprocessor)
        if payload.stage != "none" or payload.from_staged:
            options = staging.plan(
                mode=payload.stage if payload.stage != "none" else "restyle",
                style=payload.style, room=payload.room, palette=payload.palette, seed=payload.seed,
            )
        plan = lookaround.build_plan(
            size=source.size, kind=payload.kind, lens_mm=payload.lens_mm, exif_lens=exif_lens,
            coverage=payload.coverage, stage=payload.stage, description=payload.description,
            staged_prompt=options.prompt if options else None, seed=payload.seed,
        )
    except (lookaround.LookAroundError, staging.StagingError, structure.StructureError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, STAGING_LOOKAROUND_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=STAGING_LOOKAROUND_FEATURE)
    meta: Dict[str, Any] = {"sub_mode": "lookaround", "input_size": list(source.size)}
    meta.update(plan.to_meta())
    job = jobs.new_job("staging_lookaround", product_id=PRODUCT_ID, meta=meta)
    job.mark_running(phase="Preparing the 360° canvas…")
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)
    jobs.run_in_thread(job, lambda: _run_lookaround_job(
        job, source=source, plan=plan, options=options, line_key=line_key,
    ))
    log.info("staging look-around: started job %s (%s, stage=%s)", job.id, plan.kind, plan.stage)
    return _to_response(job)
