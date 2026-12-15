"""faceswap.py -- Video face swap: per-frame ReActor over a short clip (Task 7.2).

`01_PROJECT_DESIGN.md` §6.2/§6.3 ("video face swap (ReActor)"). A source face
image + a short target clip -> the source face swapped onto the subject on EVERY
frame, returned as a swapped clip with the ORIGINAL AUDIO preserved:

  POST /api/video_studio/faceswap             face + clip -> a pollable job
  GET  /api/video_studio/faceswap/job/{id}    poll per-frame progress + ETA + clip
  GET  /api/video_studio/faceswap/caps        hard caps + the expectation copy
  GET  /api/video_studio/faceswap/capability  is face swap available? (button gate)
  GET  /api/video_studio/faceswap/result/{id}/{f}   download the swapped clip

What Task 7.2 asks for, all here:

 1. **Per-frame swap + reassembly, audio preserved** -- the ReActor video path:
    `workflows/reactor_video_faceswap.json` runs `VHS_LoadVideo` -> batched
    `ReActorFaceSwap` (every frame) -> optional `ReActorRestoreFace` (GFPGAN) ->
    `VHS_VideoCombine`, which muxes the SOURCE clip's audio back in. If a build
    emits frames instead of an mp4, `render.assemble_frames_to_mp4` reassembles
    them and `mux_audio` remuxes the original audio track with ffmpeg.
 2. **Face tracking** -- InsightFace (retinaface) re-detects the face on every
    frame, so the swap follows (tracks) the subject across the clip.
 3. **Optional GFPGAN restore pass per frame** -- the chained `ReActorRestoreFace`
    node; `restore=False` leaves the node out of the graph sent to ComfyUI
    (`faceswap_recipe`, KI-164), so the clip is built from the swap's frames.
 4. **Base-independent -- NO Wan/Flux loaded** -- acquiring the small
    `video_faceswap` tool unloads EVERYTHING else first (incl. any warm Wan base),
    so the swap runs with no diffusion base resident (the Task-7.2 "Done when").
 5. **Hard caps from config + honest expectation copy** -- input length (seconds /
    frame count) + resolution capped server-side; a longer/higher-res upload is
    processed up to the cap (with an honest "only the first Ns were swapped"
    note), NOT silently mangled.
 6. **A pollable job with PER-FRAME progress + ETA** -- reuses `jobs.VideoJob`
    (frames map onto the step-progress + ETA pipeline).

Sandbox note (`dev_phases/01_SANDBOX_WORKFLOW.md`): the Model Manager
base-independence, the caps clamping, the per-frame job/ETA pipeline, the clip
player + download, and the ffmpeg audio-remux GUARD all run FOR REAL here; only
the ReActor swap + real audio remux are mocked (a representative Pillow clip that
composites the source face onto a CONSISTENT tracked region of every frame, so
the swap holds without flicker). Every GPU/weights/quality check is a
`docs/DEFERRED_VERIFICATION.md` row (DV-259..).
"""

from __future__ import annotations

import base64
import binascii
import io
import logging
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend import comfy_driver, config, idle_policy, model_manager, session, vlm
from backend.products.video_studio import jobs, render

log = logging.getLogger("offline_ai.video_studio.faceswap")

router = APIRouter(prefix="/api/video_studio/faceswap", tags=["video_studio"])

PRODUCT_ID = config.VIDEO_STUDIO_PRODUCT_ID
FACESWAP_KEY = config.VIDEO_STUDIO_FACESWAP_KEY
WORKFLOWS_DIR = Path(__file__).resolve().parent / "workflows"
FACESWAP_WORKFLOW = WORKFLOWS_DIR / "reactor_video_faceswap.json"

# Idle-policy feature name. Face swap is service-style: the base-independent
# ReActor tool loads on submit and unloads on leaving Video Studio / after the
# ~5-min service idle window.
FACESWAP_FEATURE = "faceswap"

# The fallback mock fps when an uploaded animation carries no per-frame duration.
_MOCK_DEFAULT_FPS = 12.0

# KI-154 (the owner's decision I, 2026-12-15): one named bar per pass, its ETA
# restarting with each. ComfyUI sends one progress bar per pass over the frames,
# and the recipe's nodes run these passes, in this order within a node: the
# ReActor swap node checks every frame for unsafe content, then analyses the
# target faces, then swaps (ComfyUI-ReActor's nodes.py and
# scripts/reactor_swapper.py), resetting its bar to 0 after each pass. A pass is
# named from the node that sends it (its type, looked up in
# reactor_video_faceswap.json), never from the order of the events overall.
FACESWAP_PASSES: Dict[str, Tuple[str, ...]] = {
    "VHS_LoadVideo": ("Loading frames",),
    "ReActorFaceSwap": ("Checking frames", "Analysing faces", "Swapping faces"),
    "ReActorRestoreFace": ("Restoring faces",),
    "VHS_VideoCombine": ("Writing the clip",),
}
_OTHER_PASS = "Working on the frames"  # a node the table doesn't know

_DATA_URL_RE = re.compile(r"^data:(?P<mime>[\w/.+-]+);base64,(?P<b64>.+)$", re.DOTALL)

# Accept a target CLIP as any of these -- the sandbox mock produces animated
# webp/gif; real target clips are mp4/webm.
_CLIP_MIME_EXT = {
    "video/mp4": ".mp4", "video/webm": ".webm", "video/quicktime": ".mov",
    "image/gif": ".gif", "image/webp": ".webp", "image/apng": ".png",
}


class FaceSwapError(RuntimeError):
    """Everything the swap engine raises (real recipe failure / mock decode)."""


# ===========================================================================
# Capability gate + caps (mirrors service.generation_capability / caps)
# ===========================================================================


def reactor_present() -> bool:
    """True iff the ReActor InSwapper ONNX is installed under the shared
    InsightFace model cache (Phase-2 setup) -- the real-mode half of the
    capability gate, the SAME file the Image Studio face swap probes for."""
    return (config.COMFY_INSIGHTFACE_DIR / config.VIDEO_STUDIO_FACESWAP_SWAP_MODEL).is_file()


def faceswap_capability() -> Dict[str, Any]:
    """Whether video face swap is OFFERED, and why. Base-independent, so it does
    NOT depend on Wan being installed -- only the ReActor pack. Degrades
    gracefully (identical shape to the generation / sweep gates)."""
    mode = config.component_mode("comfy")
    if not config.VIDEO_STUDIO_ENABLED:
        return {"available": False, "installed": reactor_present(), "mode": mode,
                "reason": "Video Studio is disabled by configuration."}
    if mode == "mock":
        return {
            "available": True, "installed": False, "mode": "mock",
            "reason": "Sandbox preview — a representative swapped clip renders here; "
                      "the real per-frame ReActor swap lands on the production "
                      "machine (Phase 7/8).",
        }
    if not reactor_present():
        return {
            "available": False, "installed": False, "mode": "real",
            "reason": "ReActor (InSwapper) isn’t installed yet — video face swap "
                      "lands with the Phase 2 / Phase 7 setup.",
        }
    return {"available": True, "installed": True, "mode": "real",
            "reason": "ReActor + InsightFace ready (base-independent)."}


def caps() -> Dict[str, Any]:
    """The HARD caps + the honest expectation copy the Face Swap pane shows. ONE
    server-side source of truth (mirrors the generation caps)."""
    est = config.video_studio_faceswap_est_peak_vram_gb()
    return {
        "max_seconds": config.VIDEO_STUDIO_FACESWAP_MAX_SECONDS,
        "max_frames": config.VIDEO_STUDIO_FACESWAP_MAX_FRAMES,
        "max_edge": config.VIDEO_STUDIO_FACESWAP_MAX_EDGE,
        "max_upload_mb": config.VIDEO_STUDIO_FACESWAP_MAX_UPLOAD_MB,
        "restore_default": config.VIDEO_STUDIO_FACESWAP_RESTORE_DEFAULT,
        "expectation": config.VIDEO_STUDIO_FACESWAP_EXPECTATION,
        "base": "ReActor + InsightFace (base-independent; no Wan/Flux base)",
        "base_independent": True,
        "audio_preserved": True,
        "est_peak_vram_gb": est,
        "vram_budget_gb": 16.0,
        "vram_margin_gb": round(16.0 - est, 2),
    }


# ===========================================================================
# Input decoding (pure Python + Pillow / base64; no engine)
# ===========================================================================


def _decode_face_image(data_url: str, *, field: str = "face_image") -> bytes:
    """Decode a base64 `data:image/...` URL for the SOURCE face to bytes,
    validating it is a real image (a clean 422 on a malformed upload)."""
    try:
        data, _mime = vlm.data_url_to_image_bytes(data_url)
    except vlm.MemoryGuardError as exc:
        raise HTTPException(status_code=422, detail=f"{field}: {exc}") from exc
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=422, detail=f"{field}: could not decode image data ({exc})"
        ) from exc
    return data


def _decode_clip(data_url: str, *, field: str = "clip") -> Tuple[bytes, str]:
    """Decode a base64 `data:` URL for the TARGET clip -- accepts video/* and
    animated image/* (the sandbox mock's own webp/gif). Returns (bytes, ext).
    Enforces the upload-size cap so a huge upload can't exhaust memory."""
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
    max_bytes = config.VIDEO_STUDIO_FACESWAP_MAX_UPLOAD_MB * 1024 * 1024
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=422,
            detail=f"{field}: clip is {len(data) // (1024 * 1024)}MB — the cap is "
                   f"{config.VIDEO_STUDIO_FACESWAP_MAX_UPLOAD_MB}MB (keep face-swap "
                   f"inputs short)",
        )
    return data, ext


# ===========================================================================
# Wire shapes + the job poll
# ===========================================================================


class FaceSwapRequest(BaseModel):
    """`source_image` is the face to swap FROM (base64 data URL); `clip` is the
    short target clip to swap it ONTO (base64 data URL). `restore` runs the
    optional GFPGAN restore pass over each swapped frame (default on -- a swapped
    face usually benefits); set false to skip it. Input length/resolution are
    capped server-side; a client cannot exceed them."""

    source_image: str
    clip: str
    restore: bool = config.VIDEO_STUDIO_FACESWAP_RESTORE_DEFAULT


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
    """Session-results key one face-swap job is stored under -- wiped with the
    product's session on page exit (mirrors the generation `_job_key`)."""
    return f"video_faceswap_job:{job_id}"


def _to_response(job: jobs.VideoJob) -> JobResponse:
    return JobResponse(**job.to_public())


@router.get("/job/{job_id}", response_model=JobResponse)
def get_job(job_id: str) -> JobResponse:
    """Poll one swap job's live per-frame progress + ETA + result clip. 404s once
    the session is wiped (leaving Video Studio) or after a restart."""
    job = session.get_store().get_result(PRODUCT_ID, _job_key(job_id))
    if not isinstance(job, jobs.VideoJob):
        raise HTTPException(
            status_code=404,
            detail=f"unknown or expired face-swap job '{job_id}' (jobs are wiped "
                   f"on leaving Video Studio)",
        )
    return _to_response(job)


@router.get("/caps")
def get_caps() -> Dict[str, Any]:
    """The hard caps + the expectation copy + capability (shown in the pane)."""
    return {"caps": caps(), "capability": faceswap_capability()}


@router.get("/capability")
def get_capability() -> Dict[str, Any]:
    """Is face swap offered, and why (button gate; base-independent)."""
    return faceswap_capability()


# ===========================================================================
# Base-independent acquire -- unload EVERYTHING else first (no Wan/Flux base)
# ===========================================================================


def acquire_faceswap_base_independent(
    *, manager: Optional[model_manager.ModelManager] = None
) -> Dict[str, Any]:
    """Acquire the small `video_faceswap` tool with NO diffusion base resident
    (the Task-7.2 "runs without any diffusion base loaded"). If Video Studio
    itself already holds a warm Wan (the exclusive `video` base) or any other
    sibling, free everything first -- a same-product acquire would otherwise
    co-load and leave Wan in VRAM. A DIFFERENT product's models are unloaded by
    the acquire (one-product-at-a-time); a DIFFERENT product's EXCLUSIVE lock
    (LoRA training) makes the acquire raise `ExclusiveGpuLockError` -> a clean
    503 (you can't face-swap while the GPU is held for training). Returns the
    swap evidence recorded on the job meta."""
    manager = manager or model_manager.get_manager()
    status0 = manager.status()
    before = list(status0["loaded_models"])
    others = [k for k in before if k != FACESWAP_KEY]
    if status0["active_product"] == PRODUCT_ID and others:
        log.info(
            "video_studio faceswap: freeing Video Studio's warm siblings %s "
            "(incl. any exclusive Wan) so the swap runs base-independent", others,
        )
        manager.release_all(unless_busy=True)  # KI-001: refused while a job uses them
    log.info(
        "video_studio faceswap: acquiring '%s' base-independent — unloading "
        "everything else first (%s); NO Wan/Flux base loads",
        FACESWAP_KEY, others or "nothing resident",
    )
    status = manager.acquire(PRODUCT_ID, [FACESWAP_KEY], exclusive=False)
    return {
        "before": before,
        "unloaded_others": others,
        "loaded": FACESWAP_KEY,
        "after": list(status["loaded_models"]),
        "base_independent": True,
        "exclusive": False,
        "exclusive_holder": manager.exclusive_product(),
        "est_vram_gb": status["estimated_vram_gb"],
    }


# ===========================================================================
# Clip probing (ffprobe real / Pillow mock) + working size
# ===========================================================================


@dataclass
class ClipInfo:
    """The target clip's shape, from ffprobe (real) or Pillow (mock/animation)."""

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
        raise FaceSwapError(f"could not read the input image ({exc})") from exc


def probe_clip(path: Path) -> ClipInfo:
    """The target clip's shape: ffprobe on real hardware, else Pillow (the mock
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


def _capped_working_size(info: ClipInfo) -> Optional[Tuple[int, int]]:
    """The (width, height) to downscale frames to when the source long edge
    exceeds the resolution cap (aspect preserved); None when the source is
    already within the cap (process at native resolution)."""
    long_edge = max(info.width, info.height)
    capped = config.video_studio_faceswap_working_edge(long_edge)
    if capped >= long_edge or long_edge <= 0:
        return None
    scale = capped / float(long_edge)
    return max(16, int(round(info.width * scale))), max(16, int(round(info.height * scale)))


# ===========================================================================
# The swap result + the engine dispatch (real ReActor vs Pillow mock)
# ===========================================================================


@dataclass
class SwapResult:
    """A swapped clip's bytes + shape + the honesty flags the poll/UI surface."""

    data: bytes
    filename: str
    mime: str
    seconds: float
    fps: float
    frames: int
    width: int
    height: int
    source_frames: int
    processed_frames: int
    truncated: bool
    restored: bool
    source_has_audio: bool
    audio_preserved: bool
    path: Optional[Path] = None


def faceswap_recipe(restore: bool) -> Dict[str, dict]:
    """The graph sent to ComfyUI. With `restore` off, the `ReActorRestoreFace`
    node is left out and whatever read its frames reads the swap's instead
    (KI-164): nulled with visibility 0.0, as before, ReActor still ran face
    detection and GFPGAN on every frame (~45 s for 165 frames on the card) and
    then blended none of it in."""
    graph = comfy_driver.load_workflow(FACESWAP_WORKFLOW)
    if restore:
        return graph
    for node_id in [n for n, node in graph.items() if node.get("class_type") == "ReActorRestoreFace"]:
        frames = graph.pop(node_id)["inputs"]["image"]  # [the swap node's id, 0]
        for node in graph.values():
            for name, value in node.get("inputs", {}).items():
                if isinstance(value, list) and len(value) == 2 and str(value[0]) == str(node_id):
                    node["inputs"][name] = list(frames)
    return graph


def _restore_params() -> Dict[str, Any]:
    """The per-frame GFPGAN restore pass's settings (restore on; with it off the
    node isn't in the graph, `faceswap_recipe`)."""
    return {
        "visibility": config.VIDEO_STUDIO_FACESWAP_RESTORE_VISIBILITY,
        "model": config.VIDEO_STUDIO_FACESWAP_RESTORE_MODEL,
        "codeformer_weight": config.VIDEO_STUDIO_FACESWAP_CODEFORMER_WEIGHT,
        "facedetection": config.VIDEO_STUDIO_FACESWAP_FACE_DETECTION,
    }


def mux_audio(
    video_path: Path, source_with_audio: Path, *, out_path: Path
) -> Path:  # pragma: no cover - real path, no ffmpeg in the sandbox
    """Remux the ORIGINAL audio track from `source_with_audio` onto the swapped
    (silent) video with ffmpeg -- the "preserving the original audio track"
    requirement, used only if a build's `VHS_VideoCombine` emitted frames instead
    of a muxed mp4. Raises `render.FfmpegMissingError` if ffmpeg is absent.
    Reconciled on real hardware in Phase 8 (docs/DEFERRED_VERIFICATION.md)."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise render.FfmpegMissingError(
            "ffmpeg is required to remux the source audio onto the swapped clip "
            "but was not found on PATH (it ships with the ComfyUI portable)."
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-i", str(video_path), "-i", str(source_with_audio),
        "-c:v", "copy", "-map", "0:v:0", "-map", "1:a:0?", "-shortest", str(out_path),
    ]
    log.info("remuxing the source audio onto %s via ffmpeg", out_path.name)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    return out_path


ProgressFn = Callable[[comfy_driver.ProgressEvent], None]
PhaseFn = Callable[[str], None]


def _real_swap(
    *, source_face_path: Path, target_clip_path: Path, info: ClipInfo,
    frame_cap: int, restore: bool, save_dir: Path,
    on_progress: Optional[ProgressFn],
) -> SwapResult:  # pragma: no cover - real path, Phase 7/8
    """Run the ReActor per-frame swap recipe through the shared ComfyUI driver.
    The service has already acquired `video_faceswap` base-independent (no
    Wan/Flux resident). `VHS_LoadVideo` caps the frames + downscales to the
    resolution cap; batched `ReActorFaceSwap` swaps every frame (InsightFace
    tracks the face); the optional `ReActorRestoreFace` restores each frame;
    `VHS_VideoCombine` muxes the SOURCE audio back in. Node names are Phase-8
    reconciliation items (docs/DEFERRED_VERIFICATION.md)."""
    uploaded = comfy_driver.upload_image(target_clip_path)  # VHS reads the input dir
    try:
        return _real_swap_uploaded(
            uploaded, source_face_path=source_face_path, target_clip_path=target_clip_path,
            info=info, frame_cap=frame_cap, restore=restore, save_dir=save_dir,
            on_progress=on_progress,
        )
    finally:
        comfy_driver.release_upload(uploaded)  # KI-003: leaves ComfyUI's input/


def _real_swap_uploaded(
    uploaded: "comfy_driver.UploadedImage", *, source_face_path: Path,
    target_clip_path: Path, info: ClipInfo, frame_cap: int, restore: bool,
    save_dir: Path, on_progress: Optional[ProgressFn],
) -> SwapResult:  # pragma: no cover - real path, Phase 7/8
    """`_real_swap`'s body once the target clip is in ComfyUI's input/."""
    working = _capped_working_size(info)
    cw, ch = (working if working is not None else (0, 0))
    fps = int(round(info.fps)) if info.fps > 0 else int(round(_MOCK_DEFAULT_FPS))
    params: Dict[str, dict] = {
        "title:Load Target Video": {
            "video": uploaded.name,
            "frame_load_cap": int(frame_cap),
            "custom_width": int(cw),
            "custom_height": int(ch),
            "force_rate": 0,
            "select_every_nth": 1,
        },
        "title:Face Swap": {
            "enabled": True,
            "swap_model": config.VIDEO_STUDIO_FACESWAP_SWAP_MODEL,
            "facedetection": config.VIDEO_STUDIO_FACESWAP_FACE_DETECTION,
        },
        "title:Video Combine": {"frame_rate": fps},
    }
    if restore:
        params["title:Restore Face (GFPGAN)"] = _restore_params()
    images = comfy_driver.run_workflow(
        faceswap_recipe(restore), params,
        input_images={"title:Source Face": source_face_path},
        on_progress=on_progress, save_dir=save_dir,
        workflow_name="reactor_video_faceswap",
    )
    if not images:
        raise FaceSwapError("the ReActor video face-swap recipe produced no clip")
    clip = images[0]
    filename, mime, path, data = clip.filename, render.clip_mime(clip.filename), clip.path, clip.data
    audio_preserved = info.has_audio  # VHS_VideoCombine muxed the source audio
    processed = min(frame_cap, info.frames)
    if not mime.startswith("video/") and len(images) > 1:
        # A build emitted frames -> assemble at the source fps + remux the audio.
        frame_paths = [img.path for img in images if img.path is not None]
        out = render.assemble_frames_to_mp4(
            frame_paths, fps=fps, out_path=save_dir / "faceswap_clip.mp4")
        if info.has_audio:
            out = mux_audio(out, target_clip_path, out_path=save_dir / "faceswap_clip_audio.mp4")
            audio_preserved = True
        data, filename, mime, path = out.read_bytes(), out.name, "video/mp4", out
        processed = len(frame_paths)
    out_w, out_h = (working if working is not None else (info.width, info.height))
    return SwapResult(
        data=data, filename=filename, mime=mime, seconds=processed / max(1e-6, info.fps),
        fps=info.fps, frames=processed, width=out_w, height=out_h,
        source_frames=info.frames, processed_frames=processed,
        truncated=info.frames > frame_cap, restored=restore,
        source_has_audio=info.has_audio, audio_preserved=audio_preserved, path=path,
    )


# ---- mock swap (sandbox) -- per-frame Pillow face composite ----------------


def _circular_face(source_rgb, diameter: int):
    """A circular crop of the SOURCE face (centre-cropped to square, resized to
    `diameter`) with a soft-edged alpha -- the swapped-face inset composited onto
    every frame. Deterministic, so the swap is temporally stable (no flicker)."""
    from PIL import Image, ImageDraw, ImageFilter

    w, h = source_rgb.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    face = source_rgb.crop((left, top, left + side, top + side)).resize(
        (diameter, diameter), Image.LANCZOS
    ).convert("RGBA")
    mask = Image.new("L", (diameter, diameter), 0)
    ImageDraw.Draw(mask).ellipse((1, 1, diameter - 2, diameter - 2), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(max(1, diameter // 24)))
    face.putalpha(mask)
    return face


def _composite_swap(frame_rgb, face_rgba, centre: Tuple[int, int], restore: bool):
    """Composite the swapped-face inset onto one frame at `centre`. When
    `restore` is on, mildly sharpen the swapped region (a visible GFPGAN-restore
    analogue). Returns the RGB result frame."""
    from PIL import Image, ImageFilter

    frame = frame_rgb.convert("RGBA")
    d = face_rgba.size[0]
    if restore:
        face_rgba = face_rgba.filter(ImageFilter.UnsharpMask(radius=2, percent=140, threshold=2))
        # UnsharpMask drops the alpha channel on some builds -> re-apply a circle.
        if face_rgba.mode != "RGBA":
            circ = _circular_face(face_rgba.convert("RGB"), d)
            face_rgba = circ
    cx, cy = centre
    frame.alpha_composite(face_rgba, (cx - d // 2, cy - d // 2))
    return frame.convert("RGB")


def _scale_frame(frame, working: Optional[Tuple[int, int]]):
    from PIL import Image

    if working is None:
        return frame
    return frame.resize(working, Image.LANCZOS)


def _write_clip(frames: list, fps: float, out_path: Path) -> Tuple[bytes, str, str]:
    """Write `frames` as an animated WebP (GIF fallback). Returns (bytes,
    filename, mime) -- the same inline-playable format the generation mock uses."""
    if not frames:
        raise FaceSwapError("no frames to write")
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
        log.info("[mock faceswap] animated WebP unavailable -- GIF fallback")
        buffer = io.BytesIO()
        frames[0].save(
            buffer, format="GIF", save_all=True, append_images=frames[1:],
            duration=duration_ms, loop=0, disposal=2,
        )
        filename = out_path.with_suffix(".gif").name
        mime = "image/gif"
    return buffer.getvalue(), filename, mime


def _emit_mock_frames(
    total: int, on_progress: Optional[ProgressFn], *, restore: bool = True
) -> None:
    """Emit a synthetic start + per-FRAME progress + executed stream so the job's
    per-pass progress + ETA pipeline runs FOR REAL in the sandbox. It sends the
    passes the real recipe's nodes send (KI-154, seen on machine 3): loading the
    frames, ReActor's check / analysis / swap (its bar reset to 0 after each),
    the restore when it is on, then the clip node's `executed`."""
    if on_progress is None:
        return
    import time

    delay = float(config.VIDEO_STUDIO_FACESWAP_MOCK_STEP_DELAY_S)
    node_of = {kind: node for node, kind in recipe_node_types().items()}
    passes = [("VHS_LoadVideo", 1, False), ("ReActorFaceSwap", 3, True)]
    if restore:
        passes.append(("ReActorRestoreFace", 1, True))
    on_progress(comfy_driver.ProgressEvent(type="start"))
    total = max(1, int(total))
    for kind, count, resets in passes:
        node = node_of[kind]
        for _ in range(count):
            for i in range(1, total + 1):
                if delay > 0:
                    time.sleep(delay)
                on_progress(comfy_driver.ProgressEvent(
                    type="progress", node=node, value=i, max=total, fraction=i / total,
                ))
            if resets:
                on_progress(comfy_driver.ProgressEvent(
                    type="progress", node=node, value=0, max=total, fraction=0.0))
    on_progress(comfy_driver.ProgressEvent(type="executed", node=node_of["VHS_VideoCombine"]))


def _mock_swap(
    *, source_face_path: Path, target_clip_path: Path, info: ClipInfo,
    frame_cap: int, restore: bool, save_dir: Path,
    on_progress: Optional[ProgressFn],
) -> SwapResult:
    """Build a genuinely-viewable representative swapped clip with Pillow (no
    engine): composite a circular crop of the SOURCE face onto a CONSISTENT
    tracked region of every target frame -- so the swap holds across frames
    WITHOUT flicker (the Task-7.2 headline) -- optionally sharpening the swapped
    region when restore is on. Audio: the sandbox animation carries none; the
    real path preserves the source track (recorded honestly in the flags)."""
    source_face = _load_still(source_face_path)

    frames, fps = _read_clip_frames_and_fps(target_clip_path)
    if not frames:  # single image / undecodable mp4 in the sandbox -> a 1-frame hold
        still = _load_still(target_clip_path)
        frames, fps = [still] * max(2, min(frame_cap, 8)), info.fps or _MOCK_DEFAULT_FPS
    source_total = len(frames)

    working = _capped_working_size(info)
    frames = [_scale_frame(f, working) for f in frames]

    truncated = source_total > frame_cap
    if truncated:
        frames = frames[:frame_cap]

    _emit_mock_frames(len(frames), on_progress, restore=restore)

    fw, fh = frames[0].size
    diameter = max(24, int(min(fw, fh) * config.VIDEO_STUDIO_FACESWAP_MOCK_FACE_FRAC))
    face = _circular_face(source_face, diameter)
    centre = (int(fw * config.VIDEO_STUDIO_FACESWAP_MOCK_FACE_CX),
              int(fh * config.VIDEO_STUDIO_FACESWAP_MOCK_FACE_CY))
    swapped = [_composite_swap(f, face, centre, restore) for f in frames]

    save_dir.mkdir(parents=True, exist_ok=True)
    data, filename, mime = _write_clip(swapped, fps, save_dir / "video_faceswap_clip")
    out_path = save_dir / filename
    out_path.write_bytes(data)
    processed = len(swapped)
    log.info(
        "[mock faceswap] %d-frame %s clip (%d bytes, ~%.2fs @ %.1ffps, %dx%d, "
        "restore=%s, truncated=%s)", processed, mime, len(data),
        processed / max(1e-6, fps), fps, fw, fh, restore, truncated,
    )
    return SwapResult(
        data=data, filename=filename, mime=mime, seconds=processed / max(1e-6, fps),
        fps=fps, frames=processed, width=fw, height=fh,
        source_frames=source_total, processed_frames=processed, truncated=truncated,
        restored=restore, source_has_audio=info.has_audio, audio_preserved=False, path=out_path,
    )


def swap_video(
    *, source_face_path: Path, target_clip_path: Path, info: ClipInfo,
    frame_cap: int, restore: bool, save_dir: Path,
    on_progress: Optional[ProgressFn] = None, on_phase: Optional[PhaseFn] = None,
) -> SwapResult:
    """Swap `source_face` onto every frame of `target_clip`. Dispatches real (the
    ReActor recipe via the ComfyUI driver) vs mock (a representative Pillow
    per-frame composite). The service has already capped the inputs and acquired
    the base-independent tool."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    if on_phase:
        on_phase(f"Swapping the face across up to {frame_cap} frame(s)…")
    if config.component_mode("comfy") == "mock":
        return _mock_swap(
            source_face_path=source_face_path, target_clip_path=target_clip_path,
            info=info, frame_cap=frame_cap, restore=restore, save_dir=save_dir,
            on_progress=on_progress,
        )
    return _real_swap(  # pragma: no cover - real path, Phase 7/8
        source_face_path=source_face_path, target_clip_path=target_clip_path,
        info=info, frame_cap=frame_cap, restore=restore, save_dir=save_dir,
        on_progress=on_progress,
    )


# ===========================================================================
# The pollable swap job
# ===========================================================================


def _results_dir(job_id: str) -> Path:
    directory = session.get_store().temp_dir(PRODUCT_ID) / "faceswap_results" / job_id
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _touch_idle() -> None:
    """Re-touch the service idle window so a slow per-frame swap can't have the
    ~5-min window expire out from under it."""
    idle_policy.get_policy().touch(PRODUCT_ID, feature=FACESWAP_FEATURE)


def recipe_node_types(path: Path = FACESWAP_WORKFLOW) -> Dict[str, str]:
    """The recipe's node ids -> their node types (KI-154)."""
    return {
        str(node_id): str(node.get("class_type", ""))
        for node_id, node in comfy_driver.load_workflow(path).items()
        if isinstance(node, dict)
    }


class PassTracker:
    """Turns ComfyUI's progress events into named passes (KI-154). A pass starts
    when the events come from another node, or when the same node's bar starts
    again (it was reset to 0, or its count drops)."""

    def __init__(self, node_types: Dict[str, str]) -> None:
        self._types = node_types
        self._node: Optional[str] = None
        self._index = 0
        self._last = 0
        self._reset = False

    def advance(self, node: Optional[str], value: int) -> Tuple[Optional[str], bool]:
        """(the pass's name, whether this event starts a new pass), or
        (None, False) for a bar reset between passes."""
        if value <= 0:
            self._reset = True
            return None, False
        node = None if node is None else str(node)
        new = False
        if node != self._node:
            self._node, self._index, new = node, 0, True
        elif self._reset or value < self._last:
            self._index, new = self._index + 1, True
        self._reset, self._last = False, value
        names = FACESWAP_PASSES.get(self._types.get(node or "", ""), ())
        name = names[min(self._index, len(names) - 1)] if names else _OTHER_PASS
        return name, new


def _apply_progress(job: jobs.VideoJob, event: comfy_driver.ProgressEvent,
                    passes: PassTracker) -> None:
    """Map a per-frame execution event onto the job: one named bar per pass
    ("Analysing faces 40/165"), the ETA restarting with each pass (KI-154)."""
    if event.type == "start":
        job.mark_running(phase="Swapping the face, frame by frame…")
        job.begin_timing()
    elif event.type == "progress" and event.max:
        name, new = passes.advance(event.node, event.value)
        if name is None:
            return  # a bar reset between two passes
        if new:
            job.begin_pass(event.value)
        job.step_progress(event.value, event.max, phase=f"{name} {event.value}/{event.max}")
    elif event.type == "executed":
        job.update(phase="Reassembling the clip & keeping the audio…")


def _clip_result(result: SwapResult, *, job_id: str) -> jobs.ClipResult:
    """Wrap a swapped clip into the poll-facing result: a base64 data-URL for the
    inline player + a guarded download URL for the on-disk file."""
    data_url = vlm.image_bytes_to_data_url(result.data, result.mime)
    download_url = f"/api/video_studio/faceswap/result/{job_id}/{result.filename}"
    ext = Path(result.filename).suffix or ".webp"
    return jobs.ClipResult(
        filename=result.filename, mime=result.mime, data_url=data_url,
        seconds=result.seconds, fps=int(round(result.fps)), frames=result.frames,
        download_url=download_url, download_name=f"video_faceswap_clip{ext}",
    )


def _run_faceswap_job(
    job: jobs.VideoJob, *, source_face_path: Path, target_clip_path: Path,
    restore: bool,
) -> None:
    """Background worker: probe the clip, cap the frames/resolution, run the swap
    (real recipe or mock), and record the base-independence + audio evidence on
    the job meta. The base-independent tool is left resident (service-style, warm
    for another swap); leaving the page / the idle window releases it."""
    manager = model_manager.get_manager()
    save_dir = _results_dir(job.id)
    passes = PassTracker(recipe_node_types())

    def on_progress(event: comfy_driver.ProgressEvent) -> None:
        _apply_progress(job, event, passes)
        _touch_idle()

    def on_phase(text: str) -> None:
        job.update(phase=text)
        _touch_idle()

    try:
        info = probe_clip(target_clip_path)
    except FaceSwapError as exc:
        job.fail(str(exc))
        return
    frame_cap = config.video_studio_faceswap_frame_cap(info.fps)
    processed_est = min(frame_cap, info.frames)
    job.set_total_steps(processed_est)
    job.update_meta(
        source_frames=info.frames, source_fps=round(info.fps, 3),
        source_seconds=round(info.seconds, 3), source_has_audio=info.has_audio,
        frame_cap=frame_cap, will_truncate=info.frames > frame_cap,
        source_resolution=[info.width, info.height], probe_source=info.source,
    )
    log.info(
        "video_studio faceswap job %s: target clip %dx%d, %d frame(s) @ %.1ffps "
        "(audio=%s, probe=%s); frame cap %d, restore=%s",
        job.id, info.width, info.height, info.frames, info.fps, info.has_audio,
        info.source, frame_cap, restore,
    )

    try:
        result = swap_video(
            source_face_path=source_face_path, target_clip_path=target_clip_path,
            info=info, frame_cap=frame_cap, restore=restore, save_dir=save_dir,
            on_progress=on_progress, on_phase=on_phase,
        )
    except (FaceSwapError, render.RenderError, comfy_driver.ComfyError) as exc:
        log.warning("video_studio faceswap job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    clip_result = _clip_result(result, job_id=job.id)
    est = manager.estimated_vram_gb()
    audio_note = (
        "original audio kept" if result.audio_preserved else
        ("this clip has no audio track" if not result.source_has_audio else
         "the sandbox preview clip has no audio; the real per-frame swap keeps "
         "the source audio")
    )
    truncate_note = (
        f"Only the first {result.processed_frames} of {result.source_frames} "
        f"frames were swapped (the {config.VIDEO_STUDIO_FACESWAP_MAX_SECONDS:.0f}s / "
        f"{config.VIDEO_STUDIO_FACESWAP_MAX_FRAMES}-frame cap)."
        if result.truncated else ""
    )
    job.update_meta(
        clip={"seconds": result.seconds, "fps": result.fps, "frames": result.frames,
              "mime": result.mime, "width": result.width, "height": result.height},
        processed_frames=result.processed_frames, source_frames=result.source_frames,
        truncated=result.truncated, truncate_note=truncate_note,
        restored=result.restored, source_has_audio=result.source_has_audio,
        audio_preserved=result.audio_preserved, audio_note=audio_note,
        render_mode=config.component_mode("comfy"), est_vram_gb=est,
    )
    job.complete(
        [clip_result],
        phase=f"Swapped clip ready — {result.processed_frames} frame(s)"
              + (" · audio kept" if result.audio_preserved else ""),
    )
    log.info(
        "video_studio faceswap job %s: %s swap, %d/%d frame(s), %dx%d @ %.1ffps, "
        "restore=%s, audio_preserved=%s, base-independent (est VRAM %.2fGB, no "
        "Wan/Flux base)", job.id, config.component_mode("comfy"),
        result.processed_frames, result.source_frames, result.width, result.height,
        result.fps, result.restored, result.audio_preserved, est,
    )


@router.post("", response_model=JobResponse)
def faceswap(payload: FaceSwapRequest) -> JobResponse:
    """Video face swap on ReActor (source face -> every frame of a short clip),
    with an optional per-frame GFPGAN restore pass and the original audio kept.
    **Base-independent**: acquires the small `video_faceswap` tool through the
    Model Manager -- unloading everything else first (incl. any warm Wan base) --
    so NO diffusion base is resident. Returns a pollable job with per-frame
    progress."""
    cap = faceswap_capability()
    if not cap.get("available"):
        raise HTTPException(status_code=409, detail=str(cap.get("reason",
                            "Video face swap is unavailable in this environment.")))

    face_bytes = _decode_face_image(payload.source_image, field="source_image")
    clip_bytes, clip_ext = _decode_clip(payload.clip, field="clip")

    store = session.get_store()
    source_face_path = store.save_upload(PRODUCT_ID, "faceswap_source_face.png", face_bytes)
    target_clip_path = store.save_upload(PRODUCT_ID, f"faceswap_target{clip_ext}", clip_bytes)

    # Service policy: register + touch the idle window, then acquire the
    # base-independent tool NOW (unloading everything else) so a load failure
    # surfaces as a clean 503 before the job starts, and a DIFFERENT product's
    # exclusive lock (training) surfaces as the app-wide 503.
    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, FACESWAP_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=FACESWAP_FEATURE)
    manager = model_manager.get_manager()
    try:
        swap = acquire_faceswap_base_independent(manager=manager)
    except comfy_driver.ComfyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    est = config.video_studio_faceswap_est_peak_vram_gb()
    job = jobs.new_job("faceswap", product_id=PRODUCT_ID, meta={
        "mode": "faceswap", "restore": payload.restore,
        "base": "ReActor + InsightFace (base-independent)", "base_independent": True,
        "model_keys": [FACESWAP_KEY], "model_swap": swap,
        "exclusive": False, "exclusive_holder": manager.exclusive_product(),
        "est_peak_vram_gb": est, "vram_margin_gb": round(16.0 - est, 2),
        "expectation": config.VIDEO_STUDIO_FACESWAP_EXPECTATION,
        "capability": cap,
    })
    job.mark_running(phase="Loading ReActor (face swap) — no diffusion base…")
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)
    jobs.run_in_thread(job, lambda: _run_faceswap_job(
        job, source_face_path=source_face_path, target_clip_path=target_clip_path,
        restore=payload.restore,
    ))
    log.info(
        "video_studio: started 'faceswap' job %s (restore=%s, base-independent, "
        "unloaded %s)", job.id, payload.restore, swap["unloaded_others"] or "nothing",
    )
    return _to_response(job)


# ===========================================================================
# Result download -- stream the swapped clip from the session temp dir
# ===========================================================================


@router.get("/result/{job_id}/{name}")
def download_result(job_id: str, name: str) -> FileResponse:
    """Download a swapped clip (mp4 on real hardware; animated WebP/GIF from the
    sandbox mock). Path-traversal guarded: the file MUST resolve inside this
    job's results dir, and the job must still exist in the (un-wiped) session."""
    job = session.get_store().get_result(PRODUCT_ID, _job_key(job_id))
    if not isinstance(job, jobs.VideoJob):
        raise HTTPException(status_code=404, detail=f"unknown or expired face-swap job '{job_id}'")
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
