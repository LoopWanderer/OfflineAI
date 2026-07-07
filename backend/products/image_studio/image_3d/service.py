"""service.py -- Image-to-3D API router (Task 4.1, TripoSR).

`01_PROJECT_DESIGN.md` §4.2 "Image-to-3D (TripoSR) -- single image -> mesh +
turntable (single objects)" + §4.4 ("upload one image -> get mesh+turntable").
Mounted in `backend/main.py` under the image_3d prefix; a sibling of the Virtual
Staging sub-router (both live inside Image Studio and share its session + the
shared `GET /api/image_studio/job/{id}` poll).

The one endpoint:

    POST /api/image_studio/image_3d/reconstruct   -> a shared image JOB
        a single object photo -> (BiRefNet background removal, REUSING the
        Phase-2 `image_removebg` tool) -> TripoSR reconstruction (in-process,
        ~6GB, service policy) -> a `.glb` mesh (+ `.obj`) + a still poster, all
        carried on the job so the frontend renders the three.js turntable and
        offers the mesh downloads.

This module is the thin HTTP + orchestration layer; the engine touchpoint lives
in `triposr.py` (mock/real) and the mesh serialization + poster render in
`mesh_export.py` (pure Python). It reuses Image Studio's job shape, session,
`_acquire_edit_models` (so exactly the right models are resident at each stage --
~1GB BiRefNet during removal, ~6GB TripoSR during reconstruction, nothing else),
`_decode_uploaded_image`, and the ComfyUI removebg recipe verbatim.

The mesh + preview are embedded as base64 `data:` URLs directly on the job (the
same no-on-disk-footprint, wiped-on-exit contract every Image Studio result
carries, `01_PROJECT_DESIGN.md` §4.4) -- so there is no file-serving route to
path-traversal-guard, and the three.js viewer loads the GLB from an in-memory
ArrayBuffer (zero network requests, the offline turntable requirement).

Sandbox note (`dev_phases/01_SANDBOX_WORKFLOW.md`): every line here runs for real
in mock mode -- the removal recipe is validated + mock-executed by the ComfyUI
driver, and `triposr.MockTripoSR` builds a real `.glb`/`.obj`. Peak VRAM is the
Model-Manager estimate (~6GB TripoSR); the real figure + mesh quality are Phase-8
ledger rows.
"""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend import comfy_driver, config, idle_policy, model_manager, session, vlm
from backend.products.image_studio import jobs
from backend.products.image_studio.service import (
    PRODUCT_ID,
    WORKFLOWS_DIR,
    JobResponse,
    _acquire_edit_models,
    _decode_uploaded_image,
    _job_key,
    _persist_edit_input,
    _to_response,
)
from backend.products.image_studio.image_3d import triposr

log = logging.getLogger("offline_ai.image_studio.image_3d")

router = APIRouter(prefix="/api/image_studio/image_3d", tags=["image_studio", "image_3d"])

# The mode label the shared job carries (its `mode` field).
MODE = "image_3d"

# Progress budget: background removal owns [0.05, 0.25]; reconstruction owns
# [0.30, 1.0]. Coarse phases -- the point is a live, honest progress bar, not a
# per-node trace.
_REMOVE_LO, _REMOVE_HI = 0.05, 0.25
_RECON_LO, _RECON_HI = 0.30, 1.0

_GLB_MIME = "model/gltf-binary"
_OBJ_MIME = "text/plain; charset=utf-8"


# ---------------------------------------------------------------------------
# Wire shapes
# ---------------------------------------------------------------------------


class ReconstructRequest(BaseModel):
    """One reconstruction submission. `image` is the object photo as a base64
    `data:` URL. `remove_background` (default True) runs the BiRefNet pre-pass
    (`01_PROJECT_DESIGN.md` §4.2b) -- turn it off when the upload is already a
    clean cutout. `foreground_ratio`/`mc_resolution` are TripoSR's two headline
    knobs (clamped server-side)."""

    image: str
    remove_background: bool = True
    foreground_ratio: Optional[float] = None
    mc_resolution: Optional[int] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _touch_idle() -> None:
    """Re-touch the Image-to-3D service idle window so a slow reconstruction
    can't have the ~5-min window expire mid-job (mirrors the other modes)."""
    idle_policy.get_policy().touch(PRODUCT_ID, feature=config.IMAGE_STUDIO_3D_FEATURE)


def _results_dir(job_id: str) -> Path:
    """Per-job output dir under the session temp folder (wiped on product exit)."""
    directory = session.get_store().temp_dir(PRODUCT_ID) / "results" / job_id
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _bytes_to_data_url(data: bytes, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


def _clamp_mc_resolution(value: Optional[int]) -> int:
    if value is None:
        value = config.IMAGE_STUDIO_3D_MC_RESOLUTION
    return max(
        config.IMAGE_STUDIO_3D_MC_RESOLUTION_MIN,
        min(config.IMAGE_STUDIO_3D_MC_RESOLUTION_MAX, int(value)),
    )


def _clamp_foreground_ratio(value: Optional[float]) -> float:
    if value is None:
        value = config.IMAGE_STUDIO_3D_FOREGROUND_RATIO
    return max(0.5, min(1.0, float(value)))


def _run_removebg(job: jobs.ImageJob, input_path: Path, out_dir: Path) -> Path:
    """Run the Phase-2 BiRefNet removal recipe on `input_path`, save the cutout
    into `out_dir`, and return its path. Base-independent: only `image_removebg`
    (~1GB) is resident here (the caller already made it so)."""

    def on_progress(event: comfy_driver.ProgressEvent) -> None:
        if event.type == "progress" and event.max:
            frac = _REMOVE_LO + (_REMOVE_HI - _REMOVE_LO) * (event.value / event.max)
            job.update(progress=frac, phase="Removing background (BiRefNet)…")
        _touch_idle()

    images = comfy_driver.run_workflow(
        WORKFLOWS_DIR / f"{config.IMAGE_STUDIO_3D_REMOVEBG_WORKFLOW}.json",
        None,
        input_images={"title:Input Image": input_path},
        on_progress=on_progress,
        save_dir=out_dir,
        workflow_name="image3d_removebg",
    )
    cutout_bytes = images[0].data
    cutout_path = out_dir / "cutout.png"
    cutout_path.write_bytes(cutout_bytes)
    return cutout_path


def _reconstruct_progress(job: jobs.ImageJob) -> Callable[[float, str], None]:
    """Map the reconstructor's 0..1 progress onto the job's [_RECON_LO, _RECON_HI]
    band and re-touch the idle window on every tick."""

    def cb(fraction: float, phase: str) -> None:
        frac = _RECON_LO + (_RECON_HI - _RECON_LO) * max(0.0, min(1.0, fraction))
        job.update(progress=frac, phase=phase)
        _touch_idle()

    return cb


def _mesh_meta(result: triposr.MeshResult, out_dir: Path) -> Dict[str, Any]:
    """The job meta the frontend reads: the mesh files as data URLs + the mesh
    summary + the visible single-object note."""
    glb_bytes = result.glb_path.read_bytes()
    obj_bytes = result.obj_path.read_bytes()
    return {
        "sub_mode": MODE,
        "note": config.IMAGE_STUDIO_3D_SINGLE_OBJECT_NOTE,
        "mesh": {
            "glb": {
                "filename": result.glb_path.name,
                "mime": _GLB_MIME,
                "data_url": _bytes_to_data_url(glb_bytes, _GLB_MIME),
                "bytes": len(glb_bytes),
            },
            "obj": {
                "filename": result.obj_path.name,
                "mime": _OBJ_MIME,
                "data_url": _bytes_to_data_url(obj_bytes, _OBJ_MIME),
                "bytes": len(obj_bytes),
            },
        },
        "mesh_info": result.to_public(),
    }


def _run_reconstruct_job(
    job: jobs.ImageJob,
    input_path: Path,
    *,
    remove_background: bool,
    foreground_ratio: float,
    mc_resolution: int,
) -> None:
    """Background worker: BiRefNet removal (optional) -> TripoSR reconstruction ->
    export + poster. Peak VRAM (the Model-Manager estimate) is logged for the
    Task-4.1 "VRAM ~6GB during, baseline after" evidence -- during reconstruction
    ONLY `image_to_3d` (~6GB) is resident (service policy)."""
    manager = model_manager.get_manager()
    out_dir = _results_dir(job.id)

    # -- Stage A: background removal (reuse Phase-2 BiRefNet) ------------------
    try:
        if remove_background:
            _acquire_edit_models(manager, [config.IMAGE_STUDIO_3D_REMOVEBG_KEY])
            job.update(progress=_REMOVE_LO, phase="Removing background (BiRefNet)…")
            cutout_path = _run_removebg(job, input_path, out_dir)
        else:
            cutout_path = input_path
            job.update(progress=_REMOVE_HI, phase="Using uploaded cutout…")
    except comfy_driver.ComfyError as exc:
        log.warning("image_3d job %s: background removal failed: %s", job.id, exc)
        job.fail(f"background removal failed: {exc}")
        return

    # -- Stage B: TripoSR reconstruction (service policy; ~6GB, nothing else) --
    try:
        triposr.register_with_manager(manager)
        _acquire_edit_models(manager, [config.IMAGE_STUDIO_3D_KEY])
    except (triposr.TripoSRError, model_manager.UnknownModelKeyError) as exc:
        log.warning("image_3d job %s: loading TripoSR failed: %s", job.id, exc)
        job.fail(f"loading TripoSR failed: {exc}")
        return

    est = manager.estimated_vram_gb()
    loaded = manager.status()["loaded_models"]
    log.info("image_3d job %s: TripoSR resident (loaded=%s, est peak VRAM %.2fGB) "
             "-- service policy, nothing else co-resident", job.id, loaded, est)
    job.update_meta(est_vram_gb=est, loaded_models=list(loaded),
                    remove_background=remove_background)
    job.update(progress=_RECON_LO, phase="Reconstructing 3D mesh…")

    try:
        result = triposr.get_reconstructor().reconstruct(
            cutout_path,
            out_dir,
            foreground_ratio=foreground_ratio,
            mc_resolution=mc_resolution,
            on_progress=_reconstruct_progress(job),
        )
    except triposr.TripoSRError as exc:
        log.warning("image_3d job %s: reconstruction failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    # -- Results: the poster as the job image + the mesh files on the meta -----
    preview_bytes = result.preview_path.read_bytes()
    preview = jobs.ImageResult(
        index=0,
        filename=result.preview_path.name,
        mime="image/png",
        data_url=vlm.image_bytes_to_data_url(preview_bytes, "image/png"),
    )
    job.update_meta(**_mesh_meta(result, out_dir), est_vram_gb=manager.estimated_vram_gb())
    job.complete([preview], phase=f"Done — mesh ready ({result.face_count} triangles)")
    log.info("image_3d job %s: complete (%s backend, %d verts / %d tris, glb %dB), "
             "est peak VRAM %.2fGB", job.id, result.backend, result.vertex_count,
             result.face_count, len(result.glb_path.read_bytes()),
             manager.estimated_vram_gb())


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------


@router.post("/reconstruct", response_model=JobResponse)
def reconstruct(payload: ReconstructRequest) -> JobResponse:
    """Reconstruct a 3D mesh from one object photo. Runs BiRefNet background
    removal (reusing the Phase-2 tool) then TripoSR (in-process, ~6GB, service
    policy) and returns a pollable job carrying the `.glb`/`.obj` + a turntable
    poster. A plain `def` handler -- FastAPI runs it in its threadpool so the
    image decode + (possibly slow) model load stay off the event loop, matching
    the other Image Studio handlers."""
    # Enforce the upload-size cap on the raw image bytes before decoding.
    max_bytes = config.IMAGE_STUDIO_3D_MAX_UPLOAD_MB * 1024 * 1024
    approx_bytes = int(len(payload.image) * 3 / 4)  # base64 -> raw estimate
    if approx_bytes > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"image too large (~{approx_bytes // (1024 * 1024)}MB > "
            f"{config.IMAGE_STUDIO_3D_MAX_UPLOAD_MB}MB limit)",
        )
    data, mime, size = _decode_uploaded_image(payload.image)
    input_path = _persist_edit_input(data, mime, "image3d_input")
    foreground_ratio = _clamp_foreground_ratio(payload.foreground_ratio)
    mc_resolution = _clamp_mc_resolution(payload.mc_resolution)

    # Service policy: register the feature, touch the idle window, and lazy-load
    # EXACTLY the first stage's model through the Model Manager. A real load
    # failure surfaces as a clean 503 here, before the background job starts.
    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, config.IMAGE_STUDIO_3D_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=config.IMAGE_STUDIO_3D_FEATURE)
    manager = model_manager.get_manager()
    triposr.register_with_manager(manager)
    first_key = (
        config.IMAGE_STUDIO_3D_REMOVEBG_KEY
        if payload.remove_background
        else config.IMAGE_STUDIO_3D_KEY
    )
    try:
        _acquire_edit_models(manager, [first_key])
    except (comfy_driver.ComfyError, triposr.TripoSRError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    job = jobs.new_job(
        MODE, product_id=PRODUCT_ID,
        meta={
            "sub_mode": MODE,
            "note": config.IMAGE_STUDIO_3D_SINGLE_OBJECT_NOTE,
            "remove_background": payload.remove_background,
            "foreground_ratio": foreground_ratio,
            "mc_resolution": mc_resolution,
            "source_width": size[0],
            "source_height": size[1],
        },
    )
    job.mark_running(phase="Loading models…")
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)
    jobs.run_in_thread(
        job,
        lambda: _run_reconstruct_job(
            job, input_path,
            remove_background=payload.remove_background,
            foreground_ratio=foreground_ratio,
            mc_resolution=mc_resolution,
        ),
    )
    log.info("image_studio: started 'image_3d' job %s (remove_bg=%s, fg=%.2f, mc=%d)",
             job.id, payload.remove_background, foreground_ratio, mc_resolution)
    return _to_response(job)
