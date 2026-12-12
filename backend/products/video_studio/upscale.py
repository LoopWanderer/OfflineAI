"""upscale.py -- Video Studio per-frame Real-ESRGAN upscale (Task 7.3).

`01_PROJECT_DESIGN.md` §6.3 ("Real-ESRGAN per-frame upscale"). A short clip in
-> ffmpeg extracts every frame -> each frame runs through the SAME Real-ESRGAN
recipe Task 2.4 built for Image Studio -> ffmpeg reassembles the upscaled
frames into a clip at the SOURCE fps with the ORIGINAL audio muxed back in:

  POST /api/video_studio/upscale             clip -> a pollable per-frame job
  GET  /api/video_studio/upscale/job/{id}    poll per-frame progress + ETA +
                                              the before/after clips
  GET  /api/video_studio/upscale/caps        hard caps + the expectation copy
  GET  /api/video_studio/upscale/capability  is upscale available? (button gate)
  GET  /api/video_studio/upscale/result/{id}/{f}   download a clip (original
                                                     or upscaled)

What Task 7.3 asks for, all here:

 1. **ffmpeg frame extraction -> Real-ESRGAN 2x per frame (batched) -> ffmpeg
    reassembly with audio muxed back** -- `render.extract_frames()` pulls every
    frame of the input clip to disk; each frame runs through
    `image_studio/workflows/upscale.json` (Task 2.4's Real-ESRGAN recipe,
    reused VERBATIM -- not re-authored) via the shared ComfyUI driver, in
    chunks of `VIDEO_STUDIO_UPSCALE_BATCH_SIZE` frames (the phase text + the
    idle window refresh every chunk); `render.assemble_frames_to_mp4()` muxes
    the upscaled frames back into an mp4 at the SOURCE fps, and
    `render.mux_audio()` remuxes the ORIGINAL audio track if the source had one.
 2. **A pollable job with FRAME-COUNT progress** -- reuses `jobs.VideoJob`
    (frames map onto the step-progress + ETA pipeline, exactly like Task 7.2's
    face swap).
 3. **A duration cap from config** -- `VIDEO_STUDIO_UPSCALE_MAX_SECONDS` /
    `_MAX_FRAMES` clamp the input server-side; a longer upload is upscaled up
    to the cap (with an honest "only the first Ns were upscaled" note), NOT
    silently mangled. The expectation copy says per-frame upscaling is slow.
 4. **VRAM small (ESRGAN only)** -- **base-independent**: acquiring the SAME
    `image_upscale` MODEL_TABLE row Task 2.4 already registered (~0.3-0.5GB)
    loads NEITHER the Wan base NOR any Flux base; acquiring it unloads
    Video Studio's own warm siblings (incl. any exclusive Wan) first.

Sandbox note (`dev_phases/01_SANDBOX_WORKFLOW.md`): the Model Manager
base-independence, the caps clamping, the per-frame job/ETA pipeline, the
before/after clip player + download, and the ffmpeg-absent guards all run FOR
REAL here; only the per-frame Real-ESRGAN pass + real ffmpeg extraction/mux are
mocked (a genuinely-resized + sharpened Pillow clip -- NOT a labelled
placeholder). Every GPU/weights/ffmpeg check is a `docs/DEFERRED_VERIFICATION.md`
row (DV-264..).
"""

from __future__ import annotations

import base64
import binascii
import io
import logging
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend import comfy_driver, config, idle_policy, model_manager, session, vlm
from backend.products.image_studio import enhance as image_enhance
from backend.products.video_studio import jobs, render

log = logging.getLogger("offline_ai.video_studio.upscale")

router = APIRouter(prefix="/api/video_studio/upscale", tags=["video_studio"])

PRODUCT_ID = config.VIDEO_STUDIO_PRODUCT_ID
UPSCALE_KEY = config.VIDEO_STUDIO_UPSCALE_KEY

# Task 2.4's Real-ESRGAN recipe, reused VERBATIM (not re-authored): the same
# `UpscaleModelLoader` -> `ImageUpscaleWithModel` -> `ImageScale` -> `SaveImage`
# graph the Image Studio Edit "Upscale" endpoint already drives one image at a
# time; here it is submitted once per extracted frame.
UPSCALE_WORKFLOW = (
    Path(__file__).resolve().parent.parent / "image_studio" / "workflows" / "upscale.json"
)
# The Enhance option's optional per-frame face restore: Image Studio's GFPGAN
# recipe, reused the same way.
FACERESTORE_WORKFLOW = UPSCALE_WORKFLOW.with_name("facerestore.json")
FACERESTORE_KEY = config.VIDEO_STUDIO_ENHANCE_FACERESTORE_KEY

# Idle-policy feature name. Upscale is service-style: the base-independent
# Real-ESRGAN tool loads on submit and unloads on leaving Video Studio / after
# the ~5-min service idle window.
UPSCALE_FEATURE = "upscale"

# The fallback mock fps when an uploaded animation carries no per-frame duration.
_MOCK_DEFAULT_FPS = 12.0

_DATA_URL_RE = re.compile(r"^data:(?P<mime>[\w/.+-]+);base64,(?P<b64>.+)$", re.DOTALL)

# Accept an input CLIP as any of these -- the sandbox mock produces animated
# webp/gif; real target clips are mp4/webm.
_CLIP_MIME_EXT = {
    "video/mp4": ".mp4", "video/webm": ".webm", "video/quicktime": ".mov",
    "image/gif": ".gif", "image/webp": ".webp", "image/apng": ".png",
}


class UpscaleError(RuntimeError):
    """Everything the upscale engine raises (real recipe failure / mock decode)."""


# ===========================================================================
# Capability gate + caps (mirrors faceswap.faceswap_capability / caps)
# ===========================================================================


def realesrgan_present() -> bool:
    """True iff at least one Real-ESRGAN .pth is installed under the shared
    upscale-models cache (Phase-2 setup) -- the real-mode half of the
    capability gate. Base-independent, so it does NOT depend on any Wan/Flux
    base -- the SAME file check Image Studio's own upscale implicitly relies on
    (it has no capability gate of its own)."""
    return any(
        (config.COMFY_UPSCALE_MODELS_DIR / name).is_file()
        for name in config.IMAGE_STUDIO_EDIT_UPSCALE_MODELS.values()
    )


def upscale_capability() -> Dict[str, Any]:
    """Whether video upscale is OFFERED, and why. Base-independent, so it does
    NOT depend on Wan being installed -- only the shared Real-ESRGAN pack.
    Degrades gracefully (identical shape to the generation / faceswap gates)."""
    mode = config.component_mode("comfy")
    if not config.VIDEO_STUDIO_ENABLED:
        return {"available": False, "installed": realesrgan_present(), "mode": mode,
                "reason": "Video Studio is disabled by configuration."}
    if mode == "mock":
        return {
            "available": True, "installed": False, "mode": "mock",
            "reason": "Sandbox preview — a genuinely resized + sharpened clip "
                      "renders here; the real per-frame Real-ESRGAN upscale "
                      "lands on the production machine (Phase 7/8).",
        }
    if not realesrgan_present():
        return {
            "available": False, "installed": False, "mode": "real",
            "reason": "Real-ESRGAN isn’t installed yet — video upscale lands "
                      "with the Phase 2 / Phase 7 setup.",
        }
    return {"available": True, "installed": True, "mode": "real",
            "reason": "Real-ESRGAN ready (base-independent; shared with Image Studio)."}


def caps() -> Dict[str, Any]:
    """The HARD caps + the honest expectation copy the Upscale pane shows. ONE
    server-side source of truth (mirrors the generation / faceswap caps)."""
    est = config.video_studio_upscale_est_peak_vram_gb()
    return {
        "max_seconds": config.VIDEO_STUDIO_UPSCALE_MAX_SECONDS,
        "max_frames": config.VIDEO_STUDIO_UPSCALE_MAX_FRAMES,
        "max_edge": config.VIDEO_STUDIO_UPSCALE_MAX_EDGE,
        "max_output_edge": config.VIDEO_STUDIO_UPSCALE_MAX_OUTPUT_EDGE,
        "max_upload_mb": config.VIDEO_STUDIO_UPSCALE_MAX_UPLOAD_MB,
        "scale_default": config.VIDEO_STUDIO_UPSCALE_SCALE_DEFAULT,
        "scales": sorted(config.IMAGE_STUDIO_EDIT_UPSCALE_MODELS.keys()),
        "expectation": config.VIDEO_STUDIO_UPSCALE_EXPECTATION,
        "base": "Real-ESRGAN (base-independent; reuses the Image Studio Task-2.4 tool)",
        "base_independent": True,
        "audio_preserved": True,
        "est_peak_vram_gb": est,
        "vram_budget_gb": 16.0,
        "vram_margin_gb": round(16.0 - est, 2),
    }


# ===========================================================================
# Input decoding (pure Python + base64; no engine)
# ===========================================================================


def _decode_clip(data_url: str, *, field: str = "clip") -> Tuple[bytes, str, str]:
    """Decode a base64 `data:` URL for the input clip -- accepts video/* and
    animated image/* (the sandbox mock's own webp/gif). Returns
    (bytes, ext, mime). Enforces the upload-size cap so a huge upload can't
    exhaust memory."""
    match = _DATA_URL_RE.match(data_url or "")
    if match is None:
        raise HTTPException(
            status_code=422,
            detail=f"{field}: must be a base64 'data:<mime>;base64,...' URL",
        )
    mime = match.group("mime").lower()
    ext = _CLIP_MIME_EXT.get(mime)
    if ext is None:
        raise HTTPException(
            status_code=422,
            detail=f"{field}: unsupported clip type '{mime}' (accepted: "
                   f"{', '.join(sorted(_CLIP_MIME_EXT))})",
        )
    try:
        data = base64.b64decode(match.group("b64"))
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"{field}: invalid base64 ({exc})") from exc
    max_bytes = config.VIDEO_STUDIO_UPSCALE_MAX_UPLOAD_MB * 1024 * 1024
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=422,
            detail=f"{field}: clip is {len(data) // (1024 * 1024)}MB — the cap is "
                   f"{config.VIDEO_STUDIO_UPSCALE_MAX_UPLOAD_MB}MB (keep upscale "
                   f"inputs short)",
        )
    return data, ext, mime


# ===========================================================================
# Wire shapes + the job poll
# ===========================================================================


class EnhanceSettings(BaseModel):
    """The Upscale pane's "Enhance" option (2026-12-08): before each frame is
    upscaled, fix exposure/colour (one correction measured over the clip, so
    it cannot flicker), denoise using neighbouring frames, sharpen, and
    optionally restore faces with GFPGAN."""

    auto_fix: bool = True
    denoise: Literal["off", "light", "strong"] = "light"
    sharpen: float = 0.3
    face_restore: bool = False
    face_strength: float = config.IMAGE_STUDIO_EDIT_FACERESTORE_DEFAULT_STRENGTH


class UpscaleRequest(BaseModel):
    """`clip` is the short clip to upscale (base64 data URL). `scale` is the
    Real-ESRGAN factor (2x/4x, default 2x -- the design doc's headline scale).
    `enhance` (optional) cleans each frame up before the upscale. Input
    length/resolution are capped server-side; a client cannot exceed them."""

    clip: str
    scale: int = config.VIDEO_STUDIO_UPSCALE_SCALE_DEFAULT
    enhance: Optional[EnhanceSettings] = None


@dataclass
class VideoEnhance:
    """A validated Enhance option: the CPU frame steps + the face restore."""

    frames: image_enhance.FrameOptions
    face_restore: bool
    face_strength: float

    @classmethod
    def from_settings(cls, settings: Optional[EnhanceSettings]) -> Optional["VideoEnhance"]:
        if settings is None:
            return None
        built = cls(
            frames=image_enhance.FrameOptions.build(
                auto_fix=settings.auto_fix, denoise=settings.denoise, sharpen=settings.sharpen,
            ),
            face_restore=bool(settings.face_restore),
            face_strength=max(0.0, min(1.0, float(settings.face_strength))),
        )
        return built if (built.frames.active or built.face_restore) else None

    def to_meta(self) -> Dict[str, Any]:
        return {
            "auto_fix": self.frames.auto_fix, "denoise": self.frames.denoise,
            "sharpen": round(self.frames.sharpen, 3), "face_restore": self.face_restore,
            "face_strength": round(self.face_strength, 3) if self.face_restore else None,
        }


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
    """Session-results key one upscale job is stored under -- wiped with the
    product's session on page exit (mirrors the generation/faceswap `_job_key`)."""
    return f"video_upscale_job:{job_id}"


def _to_response(job: jobs.VideoJob) -> JobResponse:
    return JobResponse(**job.to_public())


@router.get("/job/{job_id}", response_model=JobResponse)
def get_job(job_id: str) -> JobResponse:
    """Poll one upscale job's live per-frame progress + ETA + the before/after
    clips. 404s once the session is wiped (leaving Video Studio) or after a
    restart."""
    job = session.get_store().get_result(PRODUCT_ID, _job_key(job_id))
    if not isinstance(job, jobs.VideoJob):
        raise HTTPException(
            status_code=404,
            detail=f"unknown or expired upscale job '{job_id}' (jobs are wiped "
                   f"on leaving Video Studio)",
        )
    return _to_response(job)


@router.get("/caps")
def get_caps() -> Dict[str, Any]:
    """The hard caps + the expectation copy + capability (shown in the pane)."""
    return {"caps": caps(), "capability": upscale_capability()}


@router.get("/capability")
def get_capability() -> Dict[str, Any]:
    """Is upscale offered, and why (button gate; base-independent)."""
    return upscale_capability()


# ===========================================================================
# Base-independent acquire -- unload EVERYTHING else first (no Wan/Flux base)
# ===========================================================================


def acquire_upscale_base_independent(
    *, manager: Optional[model_manager.ModelManager] = None, face_restore: bool = False,
) -> Dict[str, Any]:
    """Acquire the small `image_upscale` tool with NO diffusion base resident
    (the Task-7.3 "VRAM small (ESRGAN only)"). If Video Studio itself already
    holds a warm Wan (the exclusive `video` base) or any other sibling, free
    everything first -- a same-product acquire would otherwise co-load and
    leave Wan in VRAM. A DIFFERENT product's models (e.g. a warm Image Studio
    Flux base, or Image Studio's own `image_upscale` acquire) are unloaded by
    the acquire (one-product-at-a-time); a DIFFERENT product's EXCLUSIVE lock
    (LoRA training) makes the acquire raise `ExclusiveGpuLockError` -> a clean
    503. Returns the swap evidence recorded on the job meta."""
    manager = manager or model_manager.get_manager()
    keys = [UPSCALE_KEY] + ([FACERESTORE_KEY] if face_restore else [])
    status0 = manager.status()
    before = list(status0["loaded_models"])
    others = [k for k in before if k not in keys]
    if status0["active_product"] == PRODUCT_ID and others:
        log.info(
            "video_studio upscale: freeing Video Studio's warm sibling(s) %s "
            "(incl. any exclusive Wan) so the upscale runs base-independent", others,
        )
        manager.release_all(unless_busy=True)  # KI-001: refused while a job uses them
    log.info(
        "video_studio upscale: acquiring '%s' base-independent — unloading "
        "everything else first (%s); NO Wan/Flux base loads",
        UPSCALE_KEY, others or "nothing resident",
    )
    status = manager.acquire(PRODUCT_ID, keys, exclusive=False)
    return {
        "before": before,
        "unloaded_others": others,
        "loaded": UPSCALE_KEY,
        "loaded_keys": keys,
        "after": list(status["loaded_models"]),
        "base_independent": True,
        "exclusive": False,
        "exclusive_holder": manager.exclusive_product(),
        "est_vram_gb": status["estimated_vram_gb"],
    }


# ===========================================================================
# Clip probing (ffprobe real / Pillow mock) + capped sizing
# ===========================================================================


@dataclass
class ClipInfo:
    """The input clip's shape, from ffprobe (real) or Pillow (mock/animation)."""

    width: int
    height: int
    fps: float
    frames: int
    has_audio: bool
    seconds: float
    source: str  # "ffprobe" | "pillow" | "pillow-still"


def _ffprobe_clip(path: Path) -> Optional[ClipInfo]:  # pragma: no cover - no ffprobe in the sandbox
    """Probe a real clip's dims/fps/frame-count/audio with ffprobe. None if
    ffprobe is absent (the sandbox) or the probe fails -- the caller falls back
    to the Pillow reader. Reconciled on real hardware in Phase 8."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return None
    import json as _json

    cmd = [
        ffprobe, "-v", "error", "-print_format", "json",
        "-show_streams", "-show_format", str(path),
    ]
    try:
        out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
        data = _json.loads(out)
    except Exception:  # noqa: BLE001 -- any probe failure -> Pillow fallback
        log.warning("ffprobe failed on %s -- falling back to the Pillow reader", path.name)
        return None
    streams = data.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    if v is None:
        return None
    width, height = int(v.get("width", 0)), int(v.get("height", 0))
    num, _, den = str(v.get("avg_frame_rate", "0/1")).partition("/")
    fps = (float(num) / float(den)) if den and float(den) else 0.0
    if fps <= 0:
        fps = _MOCK_DEFAULT_FPS
    frames = int(v.get("nb_frames") or 0)
    seconds = float(data.get("format", {}).get("duration") or 0.0)
    if frames <= 0 and seconds > 0:
        frames = max(1, int(round(seconds * fps)))
    if seconds <= 0 and frames > 0:
        seconds = frames / fps
    return ClipInfo(width, height, fps, max(1, frames), has_audio, seconds, "ffprobe")


def _read_clip_frames_and_fps(path: Path) -> Tuple[list, float]:
    """Read an animation the sandbox can decode with Pillow (webp/gif/apng) into
    RGB frames + the source fps (from the per-frame duration). Returns ([], 0.0)
    for a single image or a codec Pillow can't open (e.g. a real mp4 -- decoded
    only on the production ffmpeg path)."""
    from PIL import Image, ImageSequence, UnidentifiedImageError

    try:
        with Image.open(path) as opened:
            n = getattr(opened, "n_frames", 1)
            if n <= 1:
                return [], 0.0
            opened.seek(0)
            dur = opened.info.get("duration") or 0
            frames = [f.convert("RGB") for f in ImageSequence.Iterator(opened)]
    except (UnidentifiedImageError, OSError, ValueError):
        return [], 0.0
    if len(frames) <= 1:
        return [], 0.0
    fps = (1000.0 / float(dur)) if dur else _MOCK_DEFAULT_FPS
    return frames, fps


def _load_still(path: Path):
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(path) as opened:
            return opened.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise UpscaleError(f"could not read the input image ({exc})") from exc


def probe_clip(path: Path) -> ClipInfo:
    """The input clip's shape: ffprobe on real hardware, else Pillow (the mock
    path). A single-image upload becomes a 1-frame clip. Animated images
    (GIF/WebP/APNG, by magic bytes) always use Pillow: ffprobe reads animated
    WebP and APNG as 1 frame (KI-020)."""
    if not render.is_animated_image_format(path):
        info = _ffprobe_clip(path)
        if info is not None:  # pragma: no cover - real path
            return info
    frames, fps = _read_clip_frames_and_fps(path)
    if frames:
        w, h = frames[0].size
        return ClipInfo(w, h, fps, len(frames), False,
                        len(frames) / max(1e-6, fps), "pillow")
    still = _load_still(path)
    w, h = still.size
    return ClipInfo(w, h, _MOCK_DEFAULT_FPS, 1, False, 1.0 / _MOCK_DEFAULT_FPS, "pillow-still")


def _capped_source_size(info: ClipInfo) -> Tuple[int, int]:
    """The SOURCE (width, height) after the resolution cap (aspect preserved),
    applied BEFORE the scale factor -- so a source above
    `VIDEO_STUDIO_UPSCALE_MAX_EDGE` is downscaled first (cheaper to run through
    a per-frame model), mirroring Image Studio's own working-size clamp."""
    long_edge = max(info.width, info.height)
    if long_edge <= 0:
        return info.width, info.height
    capped = config.video_studio_upscale_working_edge(long_edge)
    if capped >= long_edge:
        return info.width, info.height
    scale = capped / float(long_edge)
    return max(16, int(round(info.width * scale))), max(16, int(round(info.height * scale)))


# ===========================================================================
# The upscale result + the engine dispatch (real per-frame ESRGAN vs mock)
# ===========================================================================


@dataclass
class UpscaleResult:
    """An upscaled clip's bytes + shape + the honesty flags the poll/UI surface."""

    data: bytes
    filename: str
    mime: str
    seconds: float
    fps: float
    frames: int
    width: int
    height: int
    scale: int
    source_frames: int
    processed_frames: int
    truncated: bool
    source_has_audio: bool
    audio_preserved: bool
    path: Optional[Path] = None
    enhance_applied: List[str] = field(default_factory=list)
    enhance_stats: Dict[str, Any] = field(default_factory=dict)


ProgressFn = Callable[[comfy_driver.ProgressEvent], None]
PhaseFn = Callable[[str], None]


def _enhance_pil_frames(frames: list, enhance: Optional[VideoEnhance], on_phase: Optional[PhaseFn]):
    """The CPU half of the Enhance option on in-memory frames. Returns
    (frames, applied, stats); a no-op without the option."""
    if enhance is None or not enhance.frames.active:
        return frames, [], {}
    if on_phase:
        on_phase(f"Enhancing {len(frames)} frame(s) (exposure, noise, sharpness)…")

    def on_frame(i: int, total: int) -> None:
        if on_phase and (i % 8 == 0 or i == total):
            on_phase(f"Cleaning noise: frame {i}/{total}…")

    return image_enhance.enhance_frames(frames, enhance.frames, on_frame=on_frame)


def _real_upscale(
    *, clip_path: Path, info: ClipInfo, frame_cap: int, scale: int, save_dir: Path,
    on_progress: Optional[ProgressFn], on_phase: Optional[PhaseFn],
    enhance: Optional[VideoEnhance] = None,
) -> UpscaleResult:  # pragma: no cover - real path, Phase 7/8
    """ffmpeg extracts the input clip's frames (downscaled to the resolution
    cap) -> each frame runs through Task 2.4's Real-ESRGAN recipe via the
    shared ComfyUI driver, in `VIDEO_STUDIO_UPSCALE_BATCH_SIZE`-frame chunks ->
    ffmpeg reassembles the upscaled frames at the source fps -> the original
    audio is muxed back in if the source had one. Node names + the exact
    per-frame submission cadence are Phase-8 reconciliation items
    (docs/DEFERRED_VERIFICATION.md)."""
    src_w, src_h = _capped_source_size(info)
    scale_to = None if (src_w, src_h) == (info.width, info.height) else (src_w, src_h)
    frames_in_dir = save_dir / "frames_in"
    frames = render.extract_frames(
        clip_path, frames_in_dir, max_frames=frame_cap, scale_to=scale_to,
    )
    if not frames:
        raise UpscaleError("ffmpeg extracted no frames from the input clip")

    applied: List[str] = []
    stats: Dict[str, Any] = {}
    if enhance is not None and enhance.frames.active:
        from PIL import Image

        loaded = []
        for path in frames:
            with Image.open(path) as opened:
                loaded.append(opened.convert("RGB"))
        cleaned, applied, stats = _enhance_pil_frames(loaded, enhance, on_phase)
        for path, image in zip(frames, cleaned):
            image.save(path)

    out_w, out_h = config.video_studio_upscale_output_size(src_w, src_h, scale)
    model_name = config.IMAGE_STUDIO_EDIT_UPSCALE_MODELS[scale]
    frames_out_dir = save_dir / "frames_out"
    frames_out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = save_dir / "frames_raw"  # scratch: the driver's own save-naming

    total = len(frames)
    upscaled_paths: List[Path] = []
    if on_progress:
        on_progress(comfy_driver.ProgressEvent(type="start"))
    restored_dir = save_dir / "frames_restored"
    for i, frame_path in enumerate(frames, start=1):
        if enhance is not None and enhance.face_restore:
            restored = comfy_driver.run_workflow(
                FACERESTORE_WORKFLOW,
                {"title:Restore Face (GFPGAN)": {"visibility": enhance.face_strength}},
                input_images={"title:Input Image": frame_path},
                save_dir=restored_dir, workflow_name="video_enhance_face",
            )
            if not restored:
                raise UpscaleError(f"GFPGAN produced no output for frame {i}/{total}")
            frame_path = restored_dir / f"restored_{i:06d}.png"
            frame_path.write_bytes(restored[0].data)
        params = {
            "title:Load Upscaler": {"model_name": model_name},
            "title:Resize To Target": {"width": out_w, "height": out_h},
        }
        images = comfy_driver.run_workflow(
            UPSCALE_WORKFLOW, params, input_images={"title:Input Image": frame_path},
            save_dir=raw_dir, workflow_name="video_upscale_frame",
        )
        if not images:
            raise UpscaleError(f"Real-ESRGAN produced no output for frame {i}/{total}")
        dest = frames_out_dir / f"frame_{i:06d}.png"
        dest.write_bytes(images[0].data)
        upscaled_paths.append(dest)
        if on_progress:
            on_progress(comfy_driver.ProgressEvent(
                type="progress", node="upscale", value=i, max=total, fraction=i / total,
            ))
        if on_phase and (i % max(1, config.VIDEO_STUDIO_UPSCALE_BATCH_SIZE) == 0 or i == total):
            on_phase(f"Upscaled {i}/{total} frame(s)…")
    if on_progress:
        on_progress(comfy_driver.ProgressEvent(type="executed", node="upscale"))

    fps = int(round(info.fps)) if info.fps > 0 else int(round(_MOCK_DEFAULT_FPS))
    assembled = render.assemble_frames_to_mp4(
        upscaled_paths, fps=fps, out_path=save_dir / "video_upscale_silent.mp4",
    )
    audio_preserved = False
    final = assembled
    if info.has_audio:
        final = render.mux_audio(
            assembled, clip_path, out_path=save_dir / "video_upscale_clip.mp4",
        )
        audio_preserved = True
    data = final.read_bytes()
    processed = len(upscaled_paths)
    return UpscaleResult(
        data=data, filename=final.name, mime="video/mp4",
        seconds=processed / max(1e-6, info.fps), fps=info.fps, frames=processed,
        width=out_w, height=out_h, scale=scale, source_frames=info.frames,
        processed_frames=processed, truncated=info.frames > frame_cap,
        source_has_audio=info.has_audio, audio_preserved=audio_preserved, path=final,
        enhance_applied=applied + (["face restore (GFPGAN, per frame)"]
                                   if enhance is not None and enhance.face_restore else []),
        enhance_stats=stats,
    )


# ---- mock upscale (sandbox) -- a genuinely resized + sharpened Pillow clip -


def _pillow_upscale_frame(frame, out_w: int, out_h: int):
    """A REAL Pillow resize (LANCZOS) to the target size + an optional
    UnsharpMask -- a visual stand-in for Real-ESRGAN's detail recovery, so the
    before/after preview genuinely looks larger and crisper (not a labelled
    placeholder)."""
    from PIL import Image, ImageFilter

    resized = frame.resize((max(1, out_w), max(1, out_h)), Image.LANCZOS)
    if config.VIDEO_STUDIO_UPSCALE_MOCK_SHARPEN:
        resized = resized.filter(ImageFilter.UnsharpMask(radius=2, percent=130, threshold=2))
    return resized


def _write_clip(frames: list, fps: float, out_path: Path) -> Tuple[bytes, str, str]:
    """Write `frames` as an animated WebP (GIF fallback). Returns (bytes,
    filename, mime) -- the same inline-playable format the other Video Studio
    mocks use."""
    if not frames:
        raise UpscaleError("no frames to write")
    duration_ms = max(1, int(round(1000.0 / max(1e-6, fps))))
    buffer = io.BytesIO()
    filename = out_path.with_suffix(".webp").name
    try:
        frames[0].save(
            buffer, format="WEBP", save_all=True, append_images=frames[1:],
            duration=duration_ms, loop=0, method=4, quality=82,
        )
        mime = "image/webp"
    except Exception:  # noqa: BLE001 -- some Pillow builds lack animated WebP; GIF fallback
        log.info("[mock upscale] animated WebP unavailable -- GIF fallback")
        buffer = io.BytesIO()
        frames[0].save(
            buffer, format="GIF", save_all=True, append_images=frames[1:],
            duration=duration_ms, loop=0, disposal=2,
        )
        filename = out_path.with_suffix(".gif").name
        mime = "image/gif"
    return buffer.getvalue(), filename, mime


def _emit_mock_frames(
    total: int, on_progress: Optional[ProgressFn], *, node: str = "51"
) -> None:
    """Emit a synthetic start + per-FRAME progress + executed stream so the
    job's per-frame progress + ETA pipeline runs FOR REAL in the sandbox (the
    real path gets these from each frame's ComfyUI submission completing)."""
    if on_progress is None:
        return
    import time

    delay = float(config.VIDEO_STUDIO_UPSCALE_MOCK_STEP_DELAY_S)
    on_progress(comfy_driver.ProgressEvent(type="start"))
    total = max(1, int(total))
    for i in range(1, total + 1):
        if delay > 0:
            time.sleep(delay)
        on_progress(comfy_driver.ProgressEvent(
            type="progress", node=node, value=i, max=total, fraction=i / total,
        ))
    on_progress(comfy_driver.ProgressEvent(type="executed", node=node))


def _mock_upscale(
    *, clip_path: Path, info: ClipInfo, frame_cap: int, scale: int, save_dir: Path,
    on_progress: Optional[ProgressFn], on_phase: Optional[PhaseFn] = None,
    enhance: Optional[VideoEnhance] = None,
) -> UpscaleResult:
    """Build a genuinely-viewable representative upscaled clip with Pillow (no
    engine): every frame is REALLY resized larger + sharpened, so the
    before/after preview is honest evidence of the plumbing (not a labelled
    placeholder)."""
    frames, fps = _read_clip_frames_and_fps(clip_path)
    if not frames:  # single image / undecodable mp4 in the sandbox -> a short hold
        still = _load_still(clip_path)
        frames, fps = [still] * max(2, min(frame_cap, 8)), info.fps or _MOCK_DEFAULT_FPS
    source_total = len(frames)

    truncated = source_total > frame_cap
    if truncated:
        frames = frames[:frame_cap]

    # The Enhance option's CPU steps run FOR REAL here too; only the per-frame
    # GFPGAN face restore needs the engine (skipped in the sandbox preview).
    frames, applied, stats = _enhance_pil_frames(frames, enhance, on_phase)
    if enhance is not None and enhance.face_restore:
        applied.append("face restore (skipped in the sandbox preview; runs on the real engine)")

    _emit_mock_frames(len(frames), on_progress)

    src_w, src_h = _capped_source_size(info)
    out_w, out_h = config.video_studio_upscale_output_size(src_w, src_h, scale)
    upscaled = [_pillow_upscale_frame(f, out_w, out_h) for f in frames]

    save_dir.mkdir(parents=True, exist_ok=True)
    data, filename, mime = _write_clip(upscaled, fps, save_dir / "video_upscale_clip")
    out_path = save_dir / filename
    out_path.write_bytes(data)
    processed = len(upscaled)
    log.info(
        "[mock upscale] %d-frame %s clip (%d bytes, ~%.2fs @ %.1ffps, %dx%d -> "
        "%dx%d, scale=%dx, truncated=%s)", processed, mime, len(data),
        processed / max(1e-6, fps), fps, info.width, info.height, out_w, out_h,
        scale, truncated,
    )
    return UpscaleResult(
        data=data, filename=filename, mime=mime, seconds=processed / max(1e-6, fps),
        fps=fps, frames=processed, width=out_w, height=out_h, scale=scale,
        source_frames=source_total, processed_frames=processed, truncated=truncated,
        source_has_audio=info.has_audio, audio_preserved=False, path=out_path,
        enhance_applied=applied, enhance_stats=stats,
    )


def upscale_clip(
    *, clip_path: Path, info: ClipInfo, frame_cap: int, scale: int, save_dir: Path,
    on_progress: Optional[ProgressFn] = None, on_phase: Optional[PhaseFn] = None,
    enhance: Optional[VideoEnhance] = None,
) -> UpscaleResult:
    """Upscale `clip_path` `scale`x. Dispatches real (ffmpeg extract -> Task
    2.4's Real-ESRGAN recipe per frame -> ffmpeg reassemble + audio mux) vs
    mock (a representative Pillow resize + sharpen). The service has already
    capped the inputs and acquired the base-independent tool."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    if on_phase:
        on_phase(f"Upscaling up to {frame_cap} frame(s) at {scale}x…")
    if config.component_mode("comfy") == "mock":
        return _mock_upscale(
            clip_path=clip_path, info=info, frame_cap=frame_cap, scale=scale,
            save_dir=save_dir, on_progress=on_progress, on_phase=on_phase, enhance=enhance,
        )
    return _real_upscale(  # pragma: no cover - real path, Phase 7/8
        clip_path=clip_path, info=info, frame_cap=frame_cap, scale=scale,
        save_dir=save_dir, on_progress=on_progress, on_phase=on_phase, enhance=enhance,
    )


# ===========================================================================
# The pollable upscale job
# ===========================================================================


def _results_dir(job_id: str) -> Path:
    directory = session.get_store().temp_dir(PRODUCT_ID) / "upscale_results" / job_id
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _touch_idle() -> None:
    """Re-touch the service idle window so a slow per-frame upscale can't have
    the ~5-min window expire out from under it."""
    idle_policy.get_policy().touch(PRODUCT_ID, feature=UPSCALE_FEATURE)


def _apply_progress(job: jobs.VideoJob, event: comfy_driver.ProgressEvent) -> None:
    """Map a per-frame execution event onto the job's step (=frame) progress."""
    if event.type == "start":
        job.mark_running(phase="Upscaling the clip, frame by frame…")
        job.begin_timing()
    elif event.type == "progress" and event.max:
        job.step_progress(event.value, event.max,
                          phase=f"Upscaling frame {event.value}/{event.max}…")
    elif event.type == "executed":
        job.update(phase="Reassembling the clip & keeping the audio…")


def _clip_result(result: UpscaleResult, *, job_id: str) -> jobs.ClipResult:
    """Wrap the upscaled ("after") clip into the poll-facing result: a base64
    data-URL for the inline player + a guarded download URL for the on-disk
    file."""
    data_url = vlm.image_bytes_to_data_url(result.data, result.mime)
    download_url = f"/api/video_studio/upscale/result/{job_id}/{result.filename}"
    ext = Path(result.filename).suffix or ".webp"
    return jobs.ClipResult(
        filename=result.filename, mime=result.mime, data_url=data_url,
        seconds=result.seconds, fps=int(round(result.fps)), frames=result.frames,
        download_url=download_url, download_name=f"video_upscale_after{ext}",
    )


def _original_clip_result(
    clip_path: Path, mime: str, info: ClipInfo, *, save_dir: Path, job_id: str
) -> jobs.ClipResult:
    """Wrap the ORIGINAL upload into a poll-facing result too -- the "before"
    half of the Task-7.3 side-by-side before/after preview. Copied into the
    job's results dir so it survives the same guarded download route as the
    upscaled clip."""
    ext = Path(clip_path).suffix or ".bin"
    dest = save_dir / f"video_upscale_before{ext}"
    data = clip_path.read_bytes()
    dest.write_bytes(data)
    data_url = vlm.image_bytes_to_data_url(data, mime)
    download_url = f"/api/video_studio/upscale/result/{job_id}/{dest.name}"
    return jobs.ClipResult(
        filename=dest.name, mime=mime, data_url=data_url, seconds=info.seconds,
        fps=int(round(info.fps)), frames=info.frames, download_url=download_url,
        download_name=f"video_upscale_before{ext}",
    )


def _run_upscale_job(
    job: jobs.VideoJob, *, clip_path: Path, clip_mime: str, scale: int,
    enhance: Optional[VideoEnhance] = None,
) -> None:
    """Background worker: probe the clip, cap the frames/resolution, run the
    upscale (real recipe or mock), and record the before/after clips + the
    base-independence + audio evidence on the job meta. The base-independent
    tool is left resident (service-style, warm for another upscale); leaving
    the page / the idle window releases it."""
    manager = model_manager.get_manager()
    save_dir = _results_dir(job.id)

    def on_progress(event: comfy_driver.ProgressEvent) -> None:
        _apply_progress(job, event)
        _touch_idle()

    def on_phase(text: str) -> None:
        job.update(phase=text)
        _touch_idle()

    try:
        info = probe_clip(clip_path)
    except UpscaleError as exc:
        job.fail(str(exc))
        return

    frame_cap = config.video_studio_upscale_frame_cap(info.fps)
    processed_est = min(frame_cap, info.frames)
    job.set_total_steps(processed_est)
    job.update_meta(
        source_frames=info.frames, source_fps=round(info.fps, 3),
        source_seconds=round(info.seconds, 3), source_has_audio=info.has_audio,
        source_resolution=[info.width, info.height], frame_cap=frame_cap,
        will_truncate=info.frames > frame_cap, probe_source=info.source, scale=scale,
    )
    log.info(
        "video_studio upscale job %s: source clip %dx%d, %d frame(s) @ %.1ffps "
        "(audio=%s, probe=%s); frame cap %d, scale=%dx",
        job.id, info.width, info.height, info.frames, info.fps, info.has_audio,
        info.source, frame_cap, scale,
    )

    try:
        result = upscale_clip(
            clip_path=clip_path, info=info, frame_cap=frame_cap, scale=scale,
            save_dir=save_dir, on_progress=on_progress, on_phase=on_phase, enhance=enhance,
        )
    except (UpscaleError, render.RenderError, comfy_driver.ComfyError) as exc:
        log.warning("video_studio upscale job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    before = _original_clip_result(clip_path, clip_mime, info, save_dir=save_dir, job_id=job.id)
    after = _clip_result(result, job_id=job.id)

    est = manager.estimated_vram_gb()
    audio_note = (
        "original audio kept" if result.audio_preserved else
        ("this clip has no audio track" if not result.source_has_audio else
         "the sandbox preview clip has no audio; the real per-frame upscale "
         "keeps the source audio")
    )
    truncate_note = (
        f"Only the first {result.processed_frames} of {result.source_frames} "
        f"frames were upscaled (the {config.VIDEO_STUDIO_UPSCALE_MAX_SECONDS:.0f}s "
        f"/ {config.VIDEO_STUDIO_UPSCALE_MAX_FRAMES}-frame cap)."
        if result.truncated else ""
    )
    job.update_meta(
        clip={"seconds": result.seconds, "fps": result.fps, "frames": result.frames,
              "mime": result.mime, "width": result.width, "height": result.height},
        processed_frames=result.processed_frames, source_frames=result.source_frames,
        truncated=result.truncated, truncate_note=truncate_note, scale=result.scale,
        source_has_audio=result.source_has_audio, audio_preserved=result.audio_preserved,
        audio_note=audio_note, render_mode=config.component_mode("comfy"), est_vram_gb=est,
        enhance_applied=result.enhance_applied, enhance_stats=result.enhance_stats,
    )
    job.complete(
        [before, after],
        phase=f"{'Enhanced and upscaled' if enhance else 'Upscaled'} — "
              f"{result.processed_frames} frame(s) at {result.scale}x"
              + (" · audio kept" if result.audio_preserved else ""),
    )
    log.info(
        "video_studio upscale job %s: %s upscale, %d/%d frame(s) at %dx, %dx%d "
        "@ %.1ffps, audio_preserved=%s, base-independent (est VRAM %.2fGB, no "
        "Wan/Flux base)", job.id, config.component_mode("comfy"),
        result.processed_frames, result.source_frames, result.scale, result.width,
        result.height, result.fps, result.audio_preserved, est,
    )


@router.post("", response_model=JobResponse)
def upscale(payload: UpscaleRequest) -> JobResponse:
    """Per-frame Real-ESRGAN upscale (ffmpeg extract -> Task 2.4's recipe per
    frame -> ffmpeg reassemble with the original audio muxed back).
    **Base-independent**: acquires the small, SHARED `image_upscale` tool
    through the Model Manager -- unloading everything else first (incl. any
    warm Wan base) -- so NO diffusion base is resident. Returns a pollable job
    with per-frame progress."""
    cap = upscale_capability()
    if not cap.get("available"):
        raise HTTPException(status_code=409, detail=str(cap.get("reason",
                            "Video upscale is unavailable in this environment.")))

    clip_bytes, clip_ext, clip_mime = _decode_clip(payload.clip, field="clip")
    scale = config.video_studio_upscale_scale(payload.scale)
    enhance = VideoEnhance.from_settings(payload.enhance)

    store = session.get_store()
    clip_path = store.save_upload(PRODUCT_ID, f"upscale_input{clip_ext}", clip_bytes)

    # Service policy: register + touch the idle window, then acquire the
    # base-independent tool NOW (unloading everything else) so a load failure
    # surfaces as a clean 503 before the (slow) per-frame loop starts.
    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, UPSCALE_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=UPSCALE_FEATURE)
    manager = model_manager.get_manager()
    try:
        swap = acquire_upscale_base_independent(
            manager=manager, face_restore=bool(enhance and enhance.face_restore),
        )
    except comfy_driver.ComfyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    est = config.video_studio_upscale_est_peak_vram_gb()
    job = jobs.new_job("upscale", product_id=PRODUCT_ID, meta={
        "mode": "upscale", "scale": scale,
        "base": "Real-ESRGAN + GFPGAN (base-independent)" if (enhance and enhance.face_restore)
                else "Real-ESRGAN (base-independent)",
        "base_independent": True,
        "model_keys": list(swap["loaded_keys"]), "model_swap": swap,
        "enhance": enhance.to_meta() if enhance else None,
        "exclusive": False, "exclusive_holder": manager.exclusive_product(),
        "est_peak_vram_gb": est, "vram_margin_gb": round(16.0 - est, 2),
        "expectation": config.VIDEO_STUDIO_UPSCALE_EXPECTATION,
        "capability": cap,
    })
    job.mark_running(phase="Loading Real-ESRGAN — per-frame upscaling is slow…")
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)
    jobs.run_in_thread(job, lambda: _run_upscale_job(
        job, clip_path=clip_path, clip_mime=clip_mime, scale=scale, enhance=enhance,
    ))
    log.info(
        "video_studio: started 'upscale' job %s (scale=%dx, unloaded %s)",
        job.id, scale, swap["unloaded_others"] or "nothing",
    )
    return _to_response(job)


# ===========================================================================
# Result download -- stream a clip (original or upscaled) from the session
# temp dir
# ===========================================================================


@router.get("/result/{job_id}/{name}")
def download_result(job_id: str, name: str) -> FileResponse:
    """Download the original ("before") or upscaled ("after") clip (mp4 on real
    hardware; animated WebP/GIF from the sandbox mock). Path-traversal guarded:
    the file MUST resolve inside this job's results dir, and the job must still
    exist in the (un-wiped) session."""
    job = session.get_store().get_result(PRODUCT_ID, _job_key(job_id))
    if not isinstance(job, jobs.VideoJob):
        raise HTTPException(status_code=404, detail=f"unknown or expired upscale job '{job_id}'")
    base = _results_dir(job_id).resolve()
    target = (base / name).resolve()
    if base not in target.parents and target != base:
        raise HTTPException(status_code=400, detail="invalid result path")
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"result file '{name}' not found")
    clip = next((c for c in job.clips if c.filename == name), None)
    mime = clip.mime if clip else render.clip_mime(name)
    download_name = clip.download_name if clip else name
    return FileResponse(path=str(target), media_type=mime, filename=download_name)
