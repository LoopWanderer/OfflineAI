"""service.py -- Video Studio's Style mode: image filters, and looks redrawn by FLUX.

The owner's decision N (2026-12-15). Two kinds of look:

* Filter looks (`filters.py`): a chain of classic filters applied to every frame, on the
  CPU, the same in mock and real mode. Such a job takes no Model Manager lease, loads
  nothing, and leaves whatever is loaded where it is.
* Redrawn looks (`redraw.py`, `config.VIDEO_STUDIO_REDRAW_LOOKS`): FLUX redraws a few
  frames and optical flow carries them over the clip. A GPU job like Image Studio's: it
  leases the vision model, then the FLUX base, and can be refused while another job runs.

  GET  /api/video_studio/style/presets     the looks, the caps, the expectation copy
  POST /api/video_studio/style             clip + look + strength -> a pollable job
  GET  /api/video_studio/job/{id}          its progress, ETA and clip
  GET  /api/video_studio/result/{id}/{f}   download the clip

The clip keeps its size, frame rate, length and sound, within the caps in
`config.VIDEO_STUDIO_STYLE_*`. Frames go from ffmpeg through the filter and back to
ffmpeg one at a time (`backend/clip_io.py`). Animated WebP/GIF/APNG uploads are read
with Pillow: ffprobe sees one frame in them (KI-020).

The other modes have their own routers: `faceswap.py` and `upscale.py`.
"""

from __future__ import annotations

import base64
import binascii
import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend import (
    clip_io, comfy_driver, config, idle_policy, job_context, model_manager, session, vlm,
)
from backend.products.video_studio import filters, jobs, redraw, render

log = logging.getLogger("offline_ai.video_studio.service")

router = APIRouter(prefix="/api/video_studio", tags=["video_studio"])

PRODUCT_ID = config.VIDEO_STUDIO_PRODUCT_ID
STYLE_FEATURE = "style"  # the idle window of the redrawn looks' models

# How many frames, spread over the clip, a look picks its colours from.
_SAMPLE_FRAMES = 8
_DEFAULT_FPS = 12.0  # an animated image that does not say how fast it plays

WEBP_NOTE = (
    "ffmpeg is not installed, so this clip is an animated WebP instead of an mp4."
)

_DATA_URL_RE = re.compile(r"^data:(?P<mime>[\w/.+-]+);base64,(?P<b64>.+)$", re.DOTALL)

_CLIP_MIME_EXT = {
    "video/mp4": ".mp4", "video/webm": ".webm", "video/quicktime": ".mov",
    "image/gif": ".gif", "image/webp": ".webp", "image/apng": ".png", "image/png": ".png",
}


# ===========================================================================
# What the page shows
# ===========================================================================


def style_capability() -> Dict[str, Any]:
    """The filter looks need no model and no ComfyUI, so only the product's switch
    counts. The redrawn looks have their own check (`redraw_capability`)."""
    if not config.VIDEO_STUDIO_ENABLED:
        return {"available": False, "reason": "Video Studio is disabled by configuration."}
    return {"available": True, "reason": "The filter looks run on the processor: no model is loaded."}


def redraw_capability() -> Dict[str, Any]:
    """A redrawn look needs FLUX (ComfyUI) and the vision model that tells it what is in
    the clip. With placeholder engines (mock mode) both are always there."""
    if config.component_mode("comfy") == "real" and config.component_mode("vlm") != "real":
        return {"available": False, "reason": (
            "This look needs the vision model to describe the clip first, and it is "
            "switched off here (OFFLINE_AI_COMPONENT_MODES=vlm=real).")}
    return {"available": True, "reason": ""}


def style_caps() -> Dict[str, Any]:
    return {
        "mode": "style",
        "presets": config.video_studio_style_presets_public(),
        "default_preset": config.VIDEO_STUDIO_STYLE_DEFAULT_PRESET,
        "strength": {"default": config.VIDEO_STUDIO_STYLE_STRENGTH_DEFAULT, "min": 0.0, "max": 1.0},
        "max_seconds": config.VIDEO_STUDIO_STYLE_MAX_SECONDS,
        "max_frames": config.VIDEO_STUDIO_STYLE_MAX_FRAMES,
        "max_edge": config.VIDEO_STUDIO_STYLE_MAX_EDGE,
        "max_upload_mb": config.VIDEO_STUDIO_MAX_UPLOAD_MB,
        "expectation": config.VIDEO_STUDIO_STYLE_EXPECTATION,
        "audio_preserved": True,
    }


@router.get("/style/presets")
def get_style_presets() -> Dict[str, Any]:
    """The looks, the caps and whether Style is on."""
    return {"caps": style_caps(), "capability": style_capability()}


@router.get("/style/caps")
def get_style_caps() -> Dict[str, Any]:
    """Alias of `/style/presets`, named like the other modes' `/caps`."""
    return get_style_presets()


# ===========================================================================
# Reading the clip
# ===========================================================================


def _decode_clip(data_url: str) -> Tuple[bytes, str]:
    """The uploaded clip's bytes and file extension, or a 422."""
    match = _DATA_URL_RE.match(data_url or "")
    if match is None:
        raise HTTPException(status_code=422,
                            detail="clip: must be a base64 'data:<mime>;base64,...' URL")
    mime = match.group("mime").lower()
    ext = _CLIP_MIME_EXT.get(mime)
    if ext is None:
        raise HTTPException(
            status_code=422,
            detail=f"clip: unsupported clip type '{mime}' (accepted: "
                   f"{', '.join(sorted(_CLIP_MIME_EXT))})")
    try:
        data = base64.b64decode(match.group("b64"))
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"clip: invalid base64 ({exc})") from exc
    if len(data) > config.VIDEO_STUDIO_MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(
            status_code=422,
            detail=f"clip: {len(data) // (1024 * 1024)} MB is over the "
                   f"{config.VIDEO_STUDIO_MAX_UPLOAD_MB} MB limit (keep clips short)")
    if ext == ".png" and not clip_io.is_animated_png(data):
        raise HTTPException(status_code=422, detail=f"clip: {clip_io.STILL_PNG}")
    return data, ext


@dataclass
class _Source:
    """The uploaded clip, capped: `frames` of `size` will be styled."""

    path: Path
    size: Tuple[int, int]
    fps: float
    frames: int
    source_size: Tuple[int, int]
    source_frames: int
    has_audio: bool
    images: Optional[list] = None  # an animated image's frames, already decoded

    def read(self) -> Iterator["Any"]:
        """The frames to style, as BGR arrays of `size`."""
        if self.images is None:
            uneven = clip_io.is_uneven(self.path, self.fps, max_frames=self.frames)
            with clip_io.ClipReader(self.path, self.size, max_frames=self.frames,
                                    constant_fps=self.fps if uneven else None) as reader:
                yield from reader
            return
        import numpy as np
        from PIL import Image

        for image in self.images:
            job_context.check_cancelled()
            if image.size != self.size:
                image = image.resize(self.size, Image.LANCZOS)
            yield np.ascontiguousarray(np.asarray(image)[:, :, ::-1])


def _read_animation(path: Path) -> Tuple[list, float, int]:
    """(RGB frames within the caps, frame rate, the file's own frame count)."""
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(path) as opened:
            total = getattr(opened, "n_frames", 1)
            frames, length_ms = [], 0.0
            limit = min(total, config.VIDEO_STUDIO_STYLE_MAX_FRAMES)
            for i in range(limit):
                job_context.check_cancelled()
                opened.seek(i)
                frames.append(opened.convert("RGB"))
                length_ms += float(opened.info.get("duration") or 0)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise clip_io.ClipError(f"this clip could not be read ({exc})") from exc
    fps = 1000.0 * len(frames) / length_ms if length_ms else _DEFAULT_FPS
    return frames, fps, total


def open_clip(path: Path) -> _Source:
    """Look at the uploaded clip and work out what will be styled."""
    images = None
    if render.is_animated_image_format(path):
        images, fps, total = _read_animation(path)
        width, height = images[0].size
        has_audio = False
    else:
        if clip_io.ffmpeg_path() is None:
            raise clip_io.FfmpegMissingError(
                "ffmpeg is needed to read this video, and it was not found on this computer.")
        info = clip_io.probe_video(path)
        if info is None:
            raise clip_io.ClipError("this clip could not be read: is it a video file?")
        width, height, fps, total = info.width, info.height, info.fps, info.frames
        has_audio = info.has_audio
    frames = min(total, config.video_studio_style_frame_cap(fps))
    scale = min(1.0, config.VIDEO_STUDIO_STYLE_MAX_EDGE / float(max(width, height)))
    return _Source(
        path=path, size=(clip_io.even(width * scale), clip_io.even(height * scale)), fps=fps,
        frames=frames, source_size=(width, height), source_frames=total, has_audio=has_audio,
        images=None if images is None else images[:frames],
    )


# ===========================================================================
# The job
# ===========================================================================


class StyleRequest(BaseModel):
    """`preset` is a look's id; `strength` runs from subtle (0) to strong (1);
    `letterbox` adds cinema bars, for the cinematic look only."""

    clip: str
    preset: str = config.VIDEO_STUDIO_STYLE_DEFAULT_PRESET
    strength: Optional[float] = None
    letterbox: bool = False


class ClipOut(BaseModel):
    filename: str
    mime: str
    data_url: str
    seconds: float
    fps: int
    frames: int
    download_url: str
    download_name: str


class JobResponse(BaseModel):
    id: str
    product_id: str
    mode: str
    status: str
    progress: float
    step: int
    total_steps: int
    phase: str
    eta_seconds: Optional[float]
    elapsed_seconds: Optional[float]
    clips: List[ClipOut]
    error: str
    meta: Dict[str, Any]


def _job_key(job_id: str) -> str:
    """The session-results key of one job: wiped with the session on page exit."""
    return f"video_studio_job:{job_id}"


def _to_response(job: jobs.VideoJob) -> JobResponse:
    return JobResponse(**job.to_public())


def _find_job(job_id: str) -> jobs.VideoJob:
    job = session.get_store().get_result(PRODUCT_ID, _job_key(job_id))
    if not isinstance(job, jobs.VideoJob):
        raise HTTPException(
            status_code=404,
            detail=f"unknown or expired video job '{job_id}' (jobs are wiped on leaving "
                   f"Video Studio)")
    return job


@router.get("/job/{job_id}", response_model=JobResponse)
def get_job(job_id: str) -> JobResponse:
    """Poll one job. 404 once the session is wiped, or after a restart."""
    return _to_response(_find_job(job_id))


def _results_dir(job_id: str) -> Path:
    directory = session.get_store().temp_dir(PRODUCT_ID) / "results" / job_id
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _counted(job: jobs.VideoJob, frames: Iterator[Any], total: int, name: str) -> Iterator[Any]:
    """Pass `frames` through, moving the job's bar once each one is dealt with.
    Each pass over the clip has its own named bar and ETA, like the face swap's."""
    job.set_total_steps(total)
    job.begin_pass(0)
    job.update(phase=f"{name} 0/{total}")
    for i, frame in enumerate(frames, start=1):
        yield frame
        job.step_progress(i, max(total, i), phase=f"{name} {i}/{max(total, i)}")


def _sample(job: jobs.VideoJob, source: _Source) -> list:
    """A few frames spread over the clip, for the look to choose its colours from."""
    wanted = {round(k * (source.frames - 1) / max(1, _SAMPLE_FRAMES - 1))
              for k in range(_SAMPLE_FRAMES)}
    frames = _counted(job, source.read(), source.frames, "Choosing the colours")
    return [frame for i, frame in enumerate(frames) if i in wanted]


def _filtered(job: jobs.VideoJob, source: _Source, look: str, strength: float,
              letterbox: bool) -> Iterator[Any]:
    """The clip's frames through a filter look, one at a time."""
    samples = _sample(job, source) if look in filters.PALETTE_LOOKS else ()
    style = filters.StyleFilter(look, strength, source.size, samples, letterbox=letterbox)
    for frame in _counted(job, source.read(), source.frames, "Applying the look"):
        yield style(frame)


def _only(manager: model_manager.ModelManager, key: str) -> None:
    """Make `key` the only model Video Studio holds: the vision model and FLUX don't fit
    on the card together."""
    loaded = manager.status()
    if loaded["active_product"] == PRODUCT_ID and set(loaded["loaded_models"]) - {key}:
        manager.unload_product(PRODUCT_ID)
    manager.acquire(PRODUCT_ID, [key])


def _redrawn(job: jobs.VideoJob, source: _Source, look: str, strength: float) -> Iterator[Any]:
    """The clip's frames in a look FLUX draws (`redraw.py`), each step with its own bar.
    All of it happens at the working size; only the finished frames are enlarged."""
    import cv2

    size = redraw.working_size(*source.size)
    frames = [cv2.resize(frame, size, interpolation=cv2.INTER_AREA) for frame in
              _counted(job, source.read(), source.frames, "Reading the clip")]
    if not frames:
        return
    scenes = redraw.find_scenes(frames)
    keys = redraw.pick_keyframes(len(frames), scenes, config.VIDEO_STUDIO_REDRAW_INTERVAL)
    pictures = redraw.plan(len(frames), scenes, keys)
    job.update_meta(scenes=len(scenes), keyframes=len(keys))
    if len(pictures) > config.VIDEO_STUDIO_REDRAW_MAX_PICTURES:
        raise redraw.RedrawError(
            f"This clip cuts or flashes too often for an AI-redrawn look ({len(scenes)} scenes). "
            "Use a shorter or calmer clip, or one of the filter looks.")

    manager = model_manager.get_manager()
    _only(manager, config.KB_VLM_KEY)
    descriptions = [redraw.describe(frame) for frame in _counted(
        job, (frames[first] for first in scenes), len(scenes), "Looking at the scene")]
    # The words are the clip's content: they stay out of the log.

    job.update(phase="Loading FLUX…")
    _only(manager, config.VIDEO_STUDIO_REDRAW_KEY)
    work_dir = _results_dir(job.id) / "keyframes"
    work_dir.mkdir(parents=True, exist_ok=True)
    artist = redraw.Redrawer(look, strength, work_dir)
    steps = config.VIDEO_STUDIO_REDRAW_STEPS
    total = len(pictures) * steps
    job.set_total_steps(total)
    job.begin_pass(0)
    for n, picture in enumerate(pictures):
        phase = f"Restyling keyframes {len(artist.redrawn) + len(picture.new)}/{len(keys)}"
        job.step_progress(n * steps, total, phase=phase)
        artist.draw(picture, frames, descriptions[picture.scene],
                    lambda step, n=n, phase=phase: job.step_progress(n * steps + step, total, phase=phase))
        idle_policy.get_policy().touch(PRODUCT_ID, feature=STYLE_FEATURE)
    shutil.rmtree(work_dir, ignore_errors=True)

    for frame in _counted(job, redraw.carry(frames, artist.redrawn), len(frames),
                          "Carrying the look to the frames"):
        yield frame if size == source.size else cv2.resize(
            frame, source.size, interpolation=cv2.INTER_CUBIC)


def _run_style_job(job: jobs.VideoJob, *, clip_path: Path, look: str, strength: float,
                   letterbox: bool) -> None:
    """Background worker: read the clip, style its frames, write the new clip."""
    redrawn = look in config.VIDEO_STUDIO_REDRAW_LOOKS
    try:
        source = open_clip(clip_path)
        truncated = source.source_frames > source.frames
        job.update_meta(
            source_frames=source.source_frames, source_fps=round(source.fps, 3),
            source_resolution=list(source.source_size), source_has_audio=source.has_audio,
        )
        styled = (_redrawn(job, source, look, strength) if redrawn
                  else _filtered(job, source, look, strength, letterbox))
        save_dir = _results_dir(job.id)
        if clip_io.ffmpeg_path() is not None:
            path, mime, note = save_dir / f"style_{look}.mp4", "video/mp4", ""
            with clip_io.Mp4Writer(path, source.size, source.fps,
                                   audio_from=source.path if source.has_audio else None) as out:
                for frame in styled:
                    out.write(frame)
                job.update(phase="Finishing the clip…")
            count = out.frames
            if not count:
                path.unlink(missing_ok=True)
                raise clip_io.ClipError("this clip has no frames that could be read")
        else:
            path, mime, note = save_dir / f"style_{look}.webp", "image/webp", WEBP_NOTE
            count = clip_io.write_webp(styled, path, source.fps)
    except (clip_io.ClipError, redraw.RedrawError, comfy_driver.ComfyError,
            vlm.VLMError, model_manager.ExclusiveGpuLockError) as exc:
        log.warning("video_studio style job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    label = config.video_studio_style_preset(look)["label"]
    seconds = count / source.fps
    job.update_meta(
        clip={"seconds": round(seconds, 3), "fps": round(source.fps, 3), "frames": count,
              "mime": mime, "width": source.size[0], "height": source.size[1]},
        truncated=truncated,
        note=" ".join(filter(None, [f"{config.VIDEO_STUDIO_REDRAW_LABEL}." if redrawn else "", note])),
        truncate_note=(
            f"Only the first {count} of {source.source_frames} frames were styled (the "
            f"{config.VIDEO_STUDIO_STYLE_MAX_SECONDS:g} s / "
            f"{config.VIDEO_STUDIO_STYLE_MAX_FRAMES}-frame limit)." if truncated else ""),
        audio_preserved=source.has_audio,
        audio_note="original audio kept" if source.has_audio else "this clip has no audio track",
    )
    job.complete([jobs.ClipResult(
        filename=path.name, mime=mime, data_url=vlm.image_bytes_to_data_url(path.read_bytes(), mime),
        seconds=seconds, fps=int(round(source.fps)), frames=count,
        download_url=f"/api/video_studio/result/{job.id}/{path.name}",
        download_name=f"video_style_{look}{path.suffix}",
    )], phase=f"Styled clip ready — {label}, {count} frame(s)"
              + (" · audio kept" if source.has_audio else ""))
    log.info("video_studio style job %s: '%s' at strength %.2f, %d/%d frame(s), %dx%d @ %.3ffps, "
             "audio=%s, %s (%s)", job.id, look, strength, count, source.source_frames,
             source.size[0], source.size[1], source.fps, source.has_audio, mime,
             "FLUX keyframes + optical flow" if redrawn else "CPU only, no model")


@router.post("/style", response_model=JobResponse)
def style_transfer(payload: StyleRequest) -> JobResponse:
    """Apply one look to a short clip. Returns a pollable job."""
    capability = style_capability()
    if not capability["available"]:
        raise HTTPException(status_code=409, detail=capability["reason"])
    look = (payload.preset or "").strip()
    preset = config.video_studio_style_preset(look)
    if preset is None:
        raise HTTPException(
            status_code=422,
            detail=f"unknown style '{look}' (choose one of: "
                   f"{', '.join(look['id'] for look in config.video_studio_style_presets_public())})")
    if not payload.clip:
        raise HTTPException(status_code=422, detail="Style needs an input clip")
    redrawn = look in config.VIDEO_STUDIO_REDRAW_LOOKS
    if redrawn and not redraw_capability()["available"]:
        raise HTTPException(status_code=409, detail=redraw_capability()["reason"])
    data, ext = _decode_clip(payload.clip)
    clip_path = session.get_store().save_upload(PRODUCT_ID, f"style_input{ext}", data)
    strength = config.video_studio_style_strength(payload.strength)
    letterbox = bool(payload.letterbox) and look == "cinematic"

    meta: Dict[str, Any] = {
        "mode": "style", "model_keys": [], "redrawn": redrawn,
        "style": {"preset": look, "label": preset["label"], "strength": strength,
                  "letterbox": letterbox},
        "expectation": config.VIDEO_STUDIO_STYLE_EXPECTATION,
    }
    if redrawn:
        # Load the first model now, so that a busy card or a failed start is refused here
        # (503) and not after the job has begun.
        policy = idle_policy.get_policy()
        policy.register_feature(PRODUCT_ID, STYLE_FEATURE, idle_policy.STYLE_SERVICE)
        policy.touch(PRODUCT_ID, feature=STYLE_FEATURE)
        try:
            _only(model_manager.get_manager(), config.KB_VLM_KEY)
        except vlm.VLMError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        meta.update(model_keys=[config.KB_VLM_KEY, config.VIDEO_STUDIO_REDRAW_KEY],
                    est_peak_vram_gb=config.video_studio_redraw_est_peak_vram_gb())

    job = jobs.new_job("style_redraw" if redrawn else "style", product_id=PRODUCT_ID, meta=meta)
    job.mark_running(phase="Reading the clip…")
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)
    jobs.run_in_thread(job, lambda: _run_style_job(
        job, clip_path=clip_path, look=look, strength=strength, letterbox=letterbox,
    ), uses_models=redrawn)
    log.info("video_studio: started '%s' job %s (%s at strength %.2f)", job.mode, job.id, look, strength)
    return _to_response(job)


# ===========================================================================
# Download
# ===========================================================================


@router.get("/result/{job_id}/{name}")
def download_result(job_id: str, name: str) -> FileResponse:
    """Download a styled clip. The file must be inside this job's results folder,
    and the job must still exist in the session."""
    job = _find_job(job_id)
    base = _results_dir(job_id).resolve()
    target = (base / name).resolve()
    if base not in target.parents and target != base:
        raise HTTPException(status_code=400, detail="invalid result path")
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"result file '{name}' not found")
    clip = next((c for c in job.clips if c.filename == name), None)
    return FileResponse(
        path=str(target), media_type=clip.mime if clip else render.clip_mime(name),
        filename=clip.download_name if clip else name,
    )
