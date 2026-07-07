"""service.py -- rPPG heart-rate API router (Task 4.2), mounted under
/api/image_studio/rppg/*.

`01_PROJECT_DESIGN.md` §4.2 "rPPG (rPPG-Toolbox, POS) -- estimate heart rate from
a short face clip; wellness/novelty, not medical" + §4.4 ("upload one image/clip
-> ... an estimated BPM + waveform (with the 'not medical' notice)"). A sibling
of the Image-to-3D and Virtual Staging sub-routers (all live inside Image Studio
and share its session + the shared `GET /api/image_studio/job/{id}` poll).

The one endpoint:

    POST /api/image_studio/rppg/estimate   -> a shared image JOB
        a 20-30s face clip (recorded in the browser via getUserMedia /
        MediaRecorder and uploaded as a base64 `data:video/...` URL, OR a plain
        file upload) -> decode frames + trace the forehead/cheek ROI (roi.py,
        MediaPipe in real mode / a geometric box in mock) -> the POS algorithm +
        signal-quality gate (estimate.py, pure numpy/scipy on CPU) -> the job
        carries the estimated BPM (or an honest "unreliable" result), the
        matplotlib waveform PNG as the job image, and the mandatory
        wellness/novelty + sensitivity notices.

rPPG is CPU-ONLY (MODEL_TABLE key `rppg`, 0GB): the mode acquires it through the
Model Manager exactly like the other modes, so leaving Image Studio / Release
VRAM tears it down -- but because its VRAM estimate is 0GB, the meter stays FLAT
throughout (the Task-4.2 "No GPU load ... zero VRAM use"). The waveform PNG is
embedded as a base64 `data:` URL on the job (the same no-on-disk-footprint,
wiped-on-exit contract every Image Studio result carries), so there is no
file-serving route to path-traversal-guard.

Sandbox note (`dev_phases/01_SANDBOX_WORKFLOW.md`): every line here runs for real
in mock mode -- opencv decodes the clip, the POS estimate + the matplotlib plot
are genuine, and only the landmark precision of the ROI (MediaPipe) is deferred
to Phase 8 (docs/DEFERRED_VERIFICATION.md).
"""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Any, Dict, Tuple

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend import config, idle_policy, model_manager, session, vlm
from backend.products.image_studio import jobs
from backend.products.image_studio.service import (
    PRODUCT_ID,
    JobResponse,
    _acquire_edit_models,
    _job_key,
    _to_response,
)
from backend.products.image_studio.rppg import estimate, roi

log = logging.getLogger("offline_ai.image_studio.rppg")

router = APIRouter(prefix="/api/image_studio/rppg", tags=["image_studio", "rppg"])

# The mode label the shared job carries (its `mode` field).
MODE = "rppg"

# video mime -> file extension (opencv/ffmpeg sniff by content, but a correct
# extension keeps the temp file honest and helps some backends).
_EXT_FOR_VIDEO_MIME: Dict[str, str] = {
    "video/mp4": "mp4",
    "video/webm": "webm",
    "video/quicktime": "mov",
    "video/x-msvideo": "avi",
    "video/x-matroska": "mkv",
    "video/ogg": "ogv",
    "video/mpeg": "mpeg",
}


# ---------------------------------------------------------------------------
# Wire shapes
# ---------------------------------------------------------------------------


class EstimateRequest(BaseModel):
    """One estimate submission. `clip` is the recorded/uploaded face clip as a
    base64 `data:video/...` URL (the browser records webm/mp4 via MediaRecorder,
    or the user picks a video file -- both arrive the same way)."""

    clip: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _touch_idle() -> None:
    idle_policy.get_policy().touch(PRODUCT_ID, feature=config.RPPG_FEATURE)


def _decode_uploaded_clip(data_url: str) -> Tuple[bytes, str]:
    """Decode a base64 `data:video/...` URL -> (bytes, mime). Enforces the
    upload-size cap and that it is a video. Raises a clean 4xx otherwise, so a
    broken upload never reaches a background job."""
    if not isinstance(data_url, str) or not data_url.startswith("data:"):
        raise HTTPException(status_code=422, detail="clip: expected a data: URL")
    try:
        header, b64 = data_url.split(",", 1)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="clip: malformed data URL") from exc
    if ";base64" not in header:
        raise HTTPException(status_code=422, detail="clip: expected base64 data URL")
    mime = header[len("data:"):].split(";", 1)[0].strip().lower() or "application/octet-stream"
    if not mime.startswith("video/"):
        raise HTTPException(
            status_code=422,
            detail=f"clip: expected a video clip, got '{mime}'",
        )
    # Size cap on the raw base64 payload BEFORE decoding.
    max_bytes = config.RPPG_MAX_UPLOAD_MB * 1024 * 1024
    if int(len(b64) * 3 / 4) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"clip too large (> {config.RPPG_MAX_UPLOAD_MB}MB limit)",
        )
    try:
        data = base64.b64decode(b64, validate=False)
    except (ValueError, base64.binascii.Error) as exc:  # type: ignore[attr-defined]
        raise HTTPException(status_code=422, detail="clip: undecodable base64") from exc
    if not data:
        raise HTTPException(status_code=422, detail="clip: empty upload")
    return data, mime


def _persist_clip(data: bytes, mime: str) -> Path:
    """Write the uploaded clip into the session temp folder (wiped on leaving
    Image Studio) so opencv can decode it by path."""
    ext = _EXT_FOR_VIDEO_MIME.get(mime, "webm")
    return session.get_store().save_upload(PRODUCT_ID, f"rppg_clip.{ext}", data)


def _notices() -> Dict[str, str]:
    """The two mandatory notices, from config (single source of truth)."""
    return {
        "not_medical": config.RPPG_NOTICE_NOT_MEDICAL,
        "sensitivity": config.RPPG_NOTICE_SENSITIVITY,
    }


def _base_meta() -> Dict[str, Any]:
    return {
        "sub_mode": MODE,
        "notices": _notices(),
        "target_duration_s": config.RPPG_TARGET_DURATION_S,
    }


# ---------------------------------------------------------------------------
# The background worker
# ---------------------------------------------------------------------------


def _run_estimate_job(job: jobs.ImageJob, clip_path: Path) -> None:
    """Decode -> ROI trace -> POS estimate -> waveform PNG. A too-dark / shaky /
    too-short clip COMPLETES with an honest `reliable=False` result (NOT a job
    failure -- there is a result, just not a number); only an undecodable clip
    fails the job. rPPG is CPU-only, so `est_vram_gb` stays 0.0 throughout (the
    Task-4.2 "zero VRAM use")."""
    manager = model_manager.get_manager()

    def on_progress(fraction: float, phase: str) -> None:
        # roi.extract owns [0.05, 0.95]; keep the tail for estimate + plot.
        job.update(progress=min(0.85, max(0.05, fraction)), phase=phase)
        _touch_idle()

    est_vram = manager.estimated_vram_gb()
    loaded = list(manager.status()["loaded_models"])
    log.info("rppg job %s: extractor resident (loaded=%s, est VRAM %.2fGB -- CPU "
             "only, meter flat)", job.id, loaded, est_vram)
    job.update_meta(est_vram_gb=est_vram, loaded_models=loaded)
    job.update(progress=0.05, phase="Decoding clip…")

    try:
        signal = roi.get_extractor().extract(clip_path, on_progress=on_progress)
    except roi.VideoDecodeError as exc:
        log.warning("rppg job %s: decode failed: %s", job.id, exc)
        job.fail(f"could not read the clip: {exc}")
        return
    except roi.RPPGModelMissingError as exc:  # pragma: no cover - real path, Phase 8
        log.warning("rppg job %s: MediaPipe missing: %s", job.id, exc)
        job.fail(str(exc))
        return

    job.update(progress=0.88, phase="Estimating heart rate (POS)…")
    if config.RPPG_MOCK_STAGE_DELAY_S > 0:
        import time
        time.sleep(config.RPPG_MOCK_STAGE_DELAY_S)
    result = estimate.estimate(signal)

    job.update(progress=0.96, phase="Rendering waveform…")
    plot = jobs.ImageResult(
        index=0,
        filename="rppg_waveform.png",
        mime="image/png",
        data_url=vlm.image_bytes_to_data_url(result.plot_png, "image/png"),
    )
    job.update_meta(
        **_base_meta(),
        result=result.to_public(),
        bpm=result.to_public()["bpm"],
        reliable=result.reliable,
        reason=result.reason,
        backend=result.backend,
        est_vram_gb=manager.estimated_vram_gb(),
        loaded_models=list(manager.status()["loaded_models"]),
    )
    if result.reliable:
        phase = f"Done — {result.bpm:.0f} BPM"
    else:
        phase = "Done — unreliable reading"
    job.complete([plot], phase=phase)
    log.info("rppg job %s: complete (reliable=%s bpm=%s backend=%s, est VRAM %.2fGB)",
             job.id, result.reliable,
             None if not result.reliable else round(result.bpm, 1),
             result.backend, manager.estimated_vram_gb())


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------


@router.post("/estimate", response_model=JobResponse)
def estimate_heart_rate(payload: EstimateRequest) -> JobResponse:
    """Estimate a heart rate from a short face clip. Decodes + persists the
    upload, lazy-loads the CPU-only rPPG extractor through the Model Manager
    (0GB -- the meter never moves), and returns a pollable job carrying the BPM +
    waveform PNG + the mandatory notices. A plain `def` handler -- FastAPI runs
    it in its threadpool so the decode + model load stay off the event loop."""
    data, mime = _decode_uploaded_clip(payload.clip)
    clip_path = _persist_clip(data, mime)

    # Service policy: register the feature, touch the idle window, and lazy-load
    # the (0GB, CPU) extractor through the Model Manager. A load failure (e.g.
    # MediaPipe missing in real mode) surfaces as a clean 503 here.
    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, config.RPPG_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=config.RPPG_FEATURE)
    manager = model_manager.get_manager()
    roi.register_with_manager(manager)
    try:
        _acquire_edit_models(manager, [config.RPPG_KEY])
    except (roi.ROIError, model_manager.UnknownModelKeyError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    job = jobs.new_job(
        MODE, product_id=PRODUCT_ID,
        meta={**_base_meta(), "source_mime": mime, "source_bytes": len(data)},
    )
    job.mark_running(phase="Loading…")
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)
    jobs.run_in_thread(job, lambda: _run_estimate_job(job, clip_path))
    log.info("image_studio: started 'rppg' job %s (%s, %d bytes)", job.id, mime, len(data))
    return _to_response(job)
