"""vlm.py -- the VLM brain: llama.cpp serving, async client, memory guard (Task 0.6).

Three pieces (01_PROJECT_DESIGN.md "Why a vision LLM is the single text
brain" / "Backend (in detail) -> Serves the VLM brain / VLM memory guard"):

1. **LlamaServerManager** -- starts `engines/llama_cpp/llama-server.exe`
   with the Qwen2.5-VL-7B-Instruct Q4_K_M backbone GGUF plus its
   mmproj-f16 vision file (both from `models_gguf/`), on a localhost
   port from config, polls `/health` until ready, and stops it cleanly.
   It satisfies the `LlamaServerBackend` protocol from
   `backend/model_manager.py`, so lazy-load, idle-unload, and the
   Release VRAM button all drive the real subprocess through the Model
   Manager -- nothing else may start or stop it.

2. **VLMClient / MockVLMClient** -- an async client for llama-server's
   OpenAI-compatible `/v1/chat/completions` API. Text-only and
   multimodal (base64 `data:` image URLs) messages, streaming and
   non-streaming. `get_client()` picks the implementation from
   `config.component_mode("vlm")`; the mock streams a
   canned-but-parameterized reply (echoes the prompt topic, honors the
   system-prompt persona marker, returns a deterministic caption for
   images) so chat plumbing is fully testable in the sandbox.

3. **The memory guard** -- `apply_memory_guard()` runs before EVERY
   request, in mock and real mode alike (it is pure Python): caps
   images per prompt (`config.VLM_MAX_IMAGES_PER_PROMPT`, default 4),
   downscales every image to a max long edge
   (`config.VLM_IMAGE_MAX_LONG_EDGE`, default 1024 px), and
   `extract_video_frames()` represents a video as at most
   `config.VLM_MAX_VIDEO_FRAMES` (default 8) evenly-spaced frames.
   Defaults are conservative for the 16GB production card -- the sizing
   math lives with the constants in `backend/config.py` section 5.

Model files are NEVER downloaded here. This machine may be offline by
design; if the GGUFs or the engine are missing, a clear
`VLMFilesMissingError` names the exact paths and points at
`scripts/download_all.py` (run on the dev machine, Task 0.12).

Windows note: production runs `llama-server.exe` on Windows, where
`Popen.terminate()` == `TerminateProcess` (no gentle signal exists).
"Graceful" stop therefore means terminate-then-wait; the Model Manager
already falls back to `kill()` if the wait times out.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import copy
import hashlib
import io
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import socket
import threading
import time
from pathlib import Path
from typing import (
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    Dict,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
)

import httpx

from backend import config, job_context
from backend.config import ModelSpec
from backend.model_manager import BackendStopTimeout

log = logging.getLogger("offline_ai.vlm")

# =============================================================================
# llama.cpp BUILD REQUIREMENT (PINNED) -- read before installing the engine
# =============================================================================
# The llama.cpp release unpacked into engines/llama_cpp/ MUST support
# Qwen2.5-VL vision in `llama-server` via mmproj/libmtmd. Concretely it
# needs BOTH of:
#   - llama-server multimodal/vision support via libmtmd
#     (ggml-org/llama.cpp PR #12898, "server : vision support via
#     libmtmd", merged 2025-05-09 -- first shipped in release b5332), and
#   - Qwen2.5-VL model support in the mtmd/clip stack
#     (ggml-org/llama.cpp PR #12402, "llava: Add Qwen2.5VL support").
# => Minimum release: **b5332 (2025-05-09)**; any newer release works and
#    is preferred. Ship the Windows CUDA build (e.g.
#    llama-<tag>-bin-win-cuda-cu12.x-x64.zip + cudart zip) per Task 0.12.
# Sanity check on the machine:  llama-server.exe --version
LLAMA_CPP_MIN_BUILD = "b5332"

# How long a llama-server gets to end by itself before it is killed: at the app's
# stop (KI-101), and one a crashed run left behind (KI-007).
_SHUTDOWN_STOP_S = 10.0
_ORPHAN_STOP_S = 10.0

# One llama-server flag set, built in LlamaServerManager.build_command():
#   -m <backbone.gguf> --mmproj <mmproj-f16.gguf>   the two-file VLM
#   --host/--port                                   localhost, from config
#   --ctx-size / --n-gpu-layers                     sizing, from config
#   --parallel 1                                    single-user app
#   --no-webui                                      FastAPI is the only UI


# -----------------------------------------------------------------------------
# Errors
# -----------------------------------------------------------------------------


class VLMError(RuntimeError):
    """Base class for everything raised by this module."""


class VLMFilesMissingError(VLMError, FileNotFoundError):
    """Engine binary or model file(s) absent. Never triggers a download."""


class VLMServerStartupError(VLMError):
    """llama-server exited or failed to become ready within the timeout."""


class VLMNotRunningError(VLMError):
    """A chat request was made but llama-server is not reachable --
    the caller skipped the Model Manager lazy-load."""


class VLMRequestError(VLMError):
    """llama-server refused or broke off a chat request (KI-011): an HTTP
    error, an error event inside its stream, a read timeout or a dropped
    connection. The message is written for the chat bubble."""


class VLMContextOverflowError(VLMRequestError):
    """The prompt (the message with the conversation, grounding and
    attachments) does not fit the model's context window: llama-server's
    400 "the request exceeds the available context size"."""


class MemoryGuardError(VLMError, ValueError):
    """A request violates the memory guard and was refused."""


class TooManyImagesError(MemoryGuardError):
    """More images in one prompt than the guard allows."""


# -----------------------------------------------------------------------------
# The memory guard (pure Python -- runs for real in mock mode)
# -----------------------------------------------------------------------------

_DATA_URL_RE = re.compile(r"^data:(?P<mime>image/[a-zA-Z0-9.+-]+);base64,(?P<b64>.*)$", re.S)


def image_bytes_to_data_url(data: bytes, mime: str) -> str:
    """Encode raw image bytes as the base64 `data:` URL the OpenAI
    multimodal message format expects (the only image form that works
    offline -- llama-server must never be asked to fetch a URL)."""
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def data_url_to_image_bytes(url: str) -> Tuple[bytes, str]:
    """Decode a base64 image `data:` URL back to `(bytes, mime)`."""
    match = _DATA_URL_RE.match(url)
    if match is None:
        raise MemoryGuardError(
            "image_url is not a base64 image data: URL -- this app runs "
            "offline, so images must be embedded as "
            "'data:image/<type>;base64,...' (remote http(s) URLs and bare "
            "file paths cannot be fetched by llama-server)"
        )
    try:
        return base64.b64decode(match.group("b64")), match.group("mime")
    except (binascii.Error, ValueError) as exc:
        raise MemoryGuardError(f"image data: URL holds invalid base64: {exc}") from exc


def image_file_to_data_url(path: os.PathLike | str) -> str:
    """Read a local image file into a data: URL (helper for feature
    handlers and scripts/test_vlm.py). The guard downscales later --
    this only loads bytes and sniffs the mime from the pixels."""
    p = Path(path)
    if not p.is_file():
        raise VLMFilesMissingError(f"image file not found: {p}")
    data = p.read_bytes()
    from PIL import Image

    with Image.open(io.BytesIO(data)) as img:
        fmt = (img.format or "PNG").lower()
    mime = "image/jpeg" if fmt in ("jpeg", "jpg") else f"image/{fmt}"
    return image_bytes_to_data_url(data, mime)


_EXIF_ORIENTATION = 0x0112  # the tag a camera writes when the photo must be turned


def upright_size(img: Any) -> Tuple[int, int]:
    """An opened image's (width, height) as it is shown. A phone held upright stores the
    photo lying on its side with a note to turn it (KI-207)."""
    width, height = img.size
    return (height, width) if img.getexif().get(_EXIF_ORIENTATION) in (5, 6, 7, 8) else (width, height)


def is_turned(img: Any) -> bool:
    """Whether an opened image is stored another way round than it is shown."""
    return img.getexif().get(_EXIF_ORIENTATION, 1) != 1


def downscale_image_bytes(
    data: bytes, max_long_edge: Optional[int] = None
) -> Tuple[bytes, str]:
    """An image llama-server can read, with its long edge <= `max_long_edge`
    (default `config.VLM_IMAGE_MAX_LONG_EDGE`) and its aspect ratio kept.
    Never upscales.

    A JPEG or PNG within the limit passes through byte-identical. Anything
    else is encoded again, as JPEG quality 90, or PNG when it has
    transparency: a large image, a format llama.cpp's decoder doesn't know
    (WebP, TIFF...), and a photo whose EXIF data says it must be turned, which
    that decoder ignores (KI-005).
    """
    limit = config.VLM_IMAGE_MAX_LONG_EDGE if max_long_edge is None else int(max_long_edge)
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(data)) as img:
        width, height = img.size
        too_large = max(width, height) > limit
        turned = is_turned(img)
        if not too_large and not turned and img.mode != "CMYK" and img.format in ("JPEG", "PNG"):
            return data, f"image/{img.format.lower()}"
        if img.mode.startswith("I;16"):  # 16-bit grey (a scan): convert() alone would clip it to white
            img = ImageOps.exif_transpose(img).convert("I").point(lambda value: value / 256).convert("L")
        if too_large:
            img.thumbnail((limit, limit), Image.LANCZOS)
        if turned:
            img = ImageOps.exif_transpose(img)  # after the thumbnail, which reads a large JPEG at a lower size
        has_alpha = img.mode in ("RGBA", "LA") or (
            img.mode == "P" and "transparency" in img.info
        )
        out = io.BytesIO()
        if has_alpha:
            img.convert("RGBA").save(out, format="PNG")
            mime = "image/png"
        else:
            img.convert("RGB").save(out, format="JPEG", quality=90)
            mime = "image/jpeg"
        if too_large:
            log.info(
                "memory guard: downscaled image %dx%d -> %dx%d (max long edge %d)",
                width, height, img.size[0], img.size[1], limit,
            )
        return out.getvalue(), mime


def apply_memory_guard(
    messages: Sequence[dict],
    *,
    max_images: Optional[int] = None,
    max_long_edge: Optional[int] = None,
) -> List[dict]:
    """The VLM memory guard -- applied before EVERY request.

    Walks OpenAI-format chat `messages` and (1) counts every image part
    across the whole prompt, refusing with `TooManyImagesError` past
    `max_images` (default `config.VLM_MAX_IMAGES_PER_PROMPT`); (2)
    downscales each image to `max_long_edge`; (3) refuses non-data:
    image URLs (offline machine). Returns a guarded copy -- the caller's
    messages are never mutated.

    Callers sending video keyframes (already capped at
    `config.VLM_MAX_VIDEO_FRAMES` by `extract_video_frames()`) pass
    `max_images=config.VLM_MAX_VIDEO_FRAMES`, since a video prompt
    legitimately carries more image parts than a user-image prompt.
    """
    limit = config.VLM_MAX_IMAGES_PER_PROMPT if max_images is None else int(max_images)
    guarded = copy.deepcopy(list(messages))
    image_count = 0
    for message in guarded:
        content = message.get("content")
        if not isinstance(content, list):
            continue  # plain-string content: text only, nothing to guard
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "image_url":
                continue
            image_count += 1
            if image_count > limit:
                raise TooManyImagesError(
                    f"memory guard: prompt has more than {limit} image(s) -- "
                    f"the 16GB VRAM budget caps images per prompt at {limit} "
                    f"(config.VLM_MAX_IMAGES_PER_PROMPT / "
                    f"config.VLM_MAX_VIDEO_FRAMES for video). Remove some "
                    f"images and retry."
                )
            url_holder = part.get("image_url")
            if not isinstance(url_holder, dict) or "url" not in url_holder:
                raise MemoryGuardError(
                    "malformed image part: expected "
                    "{'type': 'image_url', 'image_url': {'url': 'data:...'}}"
                )
            data, _ = data_url_to_image_bytes(url_holder["url"])
            small, mime = downscale_image_bytes(data, max_long_edge=max_long_edge)
            url_holder["url"] = image_bytes_to_data_url(small, mime)
    return guarded


def evenly_spaced_indices(total: int, max_count: int) -> List[int]:
    """Pick <= `max_count` evenly-spaced indices out of `range(total)`,
    always including the first and last when sampling (a video's opening
    and closing frames anchor what it is about)."""
    if total <= 0 or max_count <= 0:
        return []
    if total <= max_count:
        return list(range(total))
    step = (total - 1) / (max_count - 1) if max_count > 1 else 0.0
    return sorted({round(i * step) for i in range(max_count)})


def extract_video_frames(
    path: os.PathLike | str,
    max_frames: Optional[int] = None,
    max_long_edge: Optional[int] = None,
) -> List[str]:
    """Represent a video as at most `max_frames` (default
    `config.VLM_MAX_VIDEO_FRAMES`) evenly-spaced frames, each already
    downscaled to the guard's long edge, returned as image data: URLs
    ready to drop into multimodal messages.

    Uses OpenCV when importable, else the ffmpeg/ffprobe CLI when on
    PATH; raises a clear `VLMError` when neither exists (full keyframe
    ingestion tooling is Task 0.10 -- this is the guard-side cap).
    """
    video = Path(path)
    if not video.is_file():
        raise VLMFilesMissingError(f"video file not found: {video}")
    limit = config.VLM_MAX_VIDEO_FRAMES if max_frames is None else int(max_frames)

    try:
        import cv2  # noqa: F401  (optional until Task 0.10)
    except ImportError:
        cv2 = None

    if cv2 is not None:
        return _extract_frames_cv2(cv2, video, limit, max_long_edge)
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        return _extract_frames_ffmpeg(video, limit, max_long_edge)
    raise VLMError(
        "video frame extraction needs OpenCV (cv2) or ffmpeg+ffprobe on "
        "PATH; neither is available. Install one (Task 0.10 ships opencv "
        "for Knowledge-Base ingestion) -- no download is attempted here."
    )


def _extract_frames_cv2(cv2, video: Path, limit: int, max_long_edge) -> List[str]:
    capture = cv2.VideoCapture(str(video))
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            raise VLMError(f"could not read frame count from video: {video}")
        frames: List[str] = []
        for index in evenly_spaced_indices(total, limit):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                continue
            ok, encoded = cv2.imencode(".png", frame)
            if not ok:
                continue
            small, mime = downscale_image_bytes(
                encoded.tobytes(), max_long_edge=max_long_edge
            )
            frames.append(image_bytes_to_data_url(small, mime))
    finally:
        capture.release()
    if not frames:
        raise VLMError(f"no frames could be decoded from video: {video}")
    log.info("memory guard: video '%s' -> %d frame(s) (cap %d)",
             video.name, len(frames), limit)
    return frames


def _extract_frames_ffmpeg(video: Path, limit: int, max_long_edge) -> List[str]:
    # A stuck ffmpeg must not hold the job forever (KI-006).
    limit_s = config.FFMPEG_FRAME_TIMEOUT_S
    stuck = VLMError(f"reading the video '{video.name}' took too long, so it was stopped")
    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(video)],
            capture_output=True, text=True, timeout=limit_s,
        )
    except subprocess.TimeoutExpired as exc:
        raise stuck from exc
    try:
        duration = float(probe.stdout.strip())
    except ValueError as exc:
        raise VLMError(
            f"ffprobe could not read the duration of {video}: "
            f"{probe.stderr.strip()}"
        ) from exc
    # Sample midpoints of `limit` equal slices so timestamps stay inside
    # the clip even for very short videos.
    timestamps = [duration * (i + 0.5) / limit for i in range(limit)]
    frames: List[str] = []
    with tempfile.TemporaryDirectory(prefix="offline_ai_frames_") as tmp:
        for i, ts in enumerate(timestamps):
            out = Path(tmp) / f"frame_{i:03d}.png"
            try:
                result = subprocess.run(
                    ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{ts:.3f}", "-i", str(video),
                     "-frames:v", "1", "-y", str(out)],
                    capture_output=True, text=True, timeout=limit_s,
                )
            except subprocess.TimeoutExpired as exc:
                raise stuck from exc
            if result.returncode != 0 or not out.is_file():
                continue
            small, mime = downscale_image_bytes(
                out.read_bytes(), max_long_edge=max_long_edge
            )
            frames.append(image_bytes_to_data_url(small, mime))
    if not frames:
        raise VLMError(f"ffmpeg extracted no frames from video: {video}")
    log.info("memory guard: video '%s' -> %d frame(s) (cap %d)",
             video.name, len(frames), limit)
    return frames


# -----------------------------------------------------------------------------
# Message helpers (used by feature handlers, scripts, tests)
# -----------------------------------------------------------------------------


def make_text_message(role: str, text: str) -> dict:
    """A plain text chat message in the OpenAI format."""
    return {"role": role, "content": text}


def make_image_message(text: str, *image_data_urls: str, role: str = "user") -> dict:
    """A multimodal chat message: one text part + N image parts."""
    content: List[dict] = [{"type": "text", "text": text}]
    content.extend(
        {"type": "image_url", "image_url": {"url": url}} for url in image_data_urls
    )
    return {"role": role, "content": content}


# -----------------------------------------------------------------------------
# LlamaServerManager -- the real `llama_server` backend for the Model Manager
# -----------------------------------------------------------------------------


class LlamaServerManager:
    """Owns the llama-server subprocess. Satisfies the
    `model_manager.LlamaServerBackend` protocol (start/stop/kill/
    is_running), so the Model Manager's lazy-load, idle-unload, and
    release-all are the only lifecycle drivers.

    `popen_factory`, `health_check`, `sleep`, and `clock` are injectable
    so the pytest suite exercises startup/readiness/stop logic without a
    real binary (dev_phases/01_SANDBOX_WORKFLOW.md).
    """

    def __init__(
        self,
        *,
        exe: Optional[Path] = None,
        backbone: Optional[Path] = None,
        mmproj: Optional[Path] = None,
        host: Optional[str] = None,
        port: Optional[int] = None,
        ctx_size: Optional[int] = None,
        gpu_layers: Optional[int] = None,
        startup_timeout_s: Optional[float] = None,
        log_path: Optional[Path] = None,
        popen_factory: Optional[Callable[..., Any]] = None,
        health_check: Optional[Callable[[str], bool]] = None,
        port_taken: Optional[Callable[[str, int], bool]] = None,
        pid_file: Optional[Path] = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.exe = Path(exe) if exe is not None else config.LLAMA_SERVER_EXE
        self.backbone = Path(backbone) if backbone is not None else config.VLM_BACKBONE_PATH
        self.mmproj = Path(mmproj) if mmproj is not None else config.VLM_MMPROJ_PATH
        # Explicit constructor paths (tests, experiments) beat the
        # MODEL_TABLE spec's files in _resolve_model_files().
        self._explicit_model_paths = backbone is not None or mmproj is not None
        self.host = host if host is not None else config.VLM_HOST
        self.port = port if port is not None else config.VLM_PORT
        self.ctx_size = ctx_size if ctx_size is not None else config.VLM_CTX_SIZE
        self.gpu_layers = gpu_layers if gpu_layers is not None else config.VLM_GPU_LAYERS
        self.startup_timeout_s = (
            startup_timeout_s if startup_timeout_s is not None
            else config.VLM_STARTUP_TIMEOUT_S
        )
        self.log_path = Path(log_path) if log_path is not None else config.LLAMA_SERVER_LOG
        self._popen = popen_factory if popen_factory is not None else subprocess.Popen
        self._health_check = (
            health_check if health_check is not None else _http_health_check
        )
        self._port_taken = port_taken if port_taken is not None else _port_taken
        # KI-007: where this start is recorded, so that after a crash the next app
        # can stop it. Beside the log when only that is given (the tests).
        if pid_file is not None:
            self.pid_file = Path(pid_file)
        elif log_path is not None:
            self.pid_file = self.log_path.with_suffix(".pid")
        else:
            self.pid_file = config.LLAMA_SERVER_PID_FILE
        self._sleep = sleep
        self._clock = clock
        self._lock = threading.RLock()
        self._closing = threading.Event()  # shutdown() ends a start that is still loading
        self._process: Optional[Any] = None
        self._log_file: Optional[Any] = None
        # Where this start's lines begin in the (appended) log, so a startup
        # error quotes only them, never an earlier run's (KI-157).
        self._log_offset = 0

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    # -- file checks (never download) -----------------------------------------

    def _resolve_model_files(self, spec: Optional[ModelSpec]) -> Tuple[Path, Path]:
        """The two GGUF paths: explicit constructor paths win (tests),
        else the MODEL_TABLE spec's `files` (backbone first, mmproj
        second, both in models_gguf/), else the config defaults."""
        if not self._explicit_model_paths and spec is not None and len(spec.files) >= 2:
            return (
                config.MODELS_GGUF_DIR / spec.files[0],
                config.MODELS_GGUF_DIR / spec.files[1],
            )
        return self.backbone, self.mmproj

    def ensure_files(self, spec: Optional[ModelSpec] = None) -> Tuple[Path, Path]:
        """Fail loudly (and helpfully) if the engine or either model file
        is absent. This is the ONLY reaction to missing files -- the
        production machine may be offline, so nothing is ever fetched."""
        backbone, mmproj = self._resolve_model_files(spec)
        missing = [p for p in (self.exe, backbone, mmproj) if not p.is_file()]
        if missing:
            lines = "\n".join(f"  - {p}" for p in missing)
            raise VLMFilesMissingError(
                f"cannot start the VLM -- required file(s) missing:\n{lines}\n"
                f"No download will be attempted (this machine may be "
                f"offline). Run scripts/download_all.py on the DEV machine "
                f"(Task 0.12) and copy models_gguf/ + engines/llama_cpp/ "
                f"over per docs/INSTALL_OFFLINE.md. The llama.cpp release "
                f"must be >= {LLAMA_CPP_MIN_BUILD} (Qwen2.5-VL vision via "
                f"mmproj/libmtmd)."
            )
        return backbone, mmproj

    # -- command line ----------------------------------------------------------

    def build_command(self, spec: Optional[ModelSpec] = None) -> List[str]:
        backbone, mmproj = self._resolve_model_files(spec)
        return [
            str(self.exe),
            "-m", str(backbone),
            "--mmproj", str(mmproj),
            "--host", self.host,
            "--port", str(self.port),
            "--ctx-size", str(self.ctx_size),
            "--n-gpu-layers", str(self.gpu_layers),
            "--parallel", "1",
            "--no-webui",
        ]

    # -- LlamaServerBackend protocol -------------------------------------------

    def start(self, spec: Optional[ModelSpec] = None) -> None:
        """Spawn llama-server and block until `/health` reports ready
        (or raise `VLMServerStartupError`). Idempotent while running."""
        with self._lock:
            if self.is_running():
                log.info("llama-server already running on %s -- reusing", self.base_url)
                return
            self.ensure_files(spec)
            self.stop_orphan()
            if self._port_taken(self.host, self.port):
                # KI-007: the health check would be answered by whatever is there,
                # and the app would use a server it doesn't control. Not ours to stop.
                raise VLMServerStartupError(
                    f"Another program is already using {self.host}:{self.port}, the port of "
                    f"the app's text model. This app didn't start it, so it was left alone. "
                    f"Close it, or start the app with OFFLINE_AI_VLM_PORT set to a free port."
                )
            command = self.build_command(spec)
            log.info("starting llama-server: %s", " ".join(command))
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_offset = self.log_path.stat().st_size if self.log_path.exists() else 0
            self._log_file = open(self.log_path, "ab")
            popen_kwargs: Dict[str, Any] = dict(
                stdin=subprocess.DEVNULL,
                stdout=self._log_file,
                stderr=subprocess.STDOUT,
            )
            if os.name == "nt":
                # No console window on the production Windows box.
                popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
            try:
                self._process = self._popen(command, **popen_kwargs)
            except OSError as exc:
                self._close_log()
                raise VLMServerStartupError(
                    f"failed to spawn llama-server ({self.exe}): {exc}"
                ) from exc
            self._record_process(command)
            try:
                self._wait_ready()
            except VLMServerStartupError:
                self.kill()
                raise
            log.info("llama-server ready on %s", self.base_url)

    def _wait_ready(self) -> None:
        deadline = self._clock() + self.startup_timeout_s
        while True:
            if self._closing.is_set():
                raise VLMServerStartupError("the app is closing")
            exit_code = self._process.poll()
            if exit_code is not None:
                raise VLMServerStartupError(
                    f"llama-server exited with code {exit_code} during "
                    f"startup. Last log lines ({self.log_path}):\n"
                    f"{self._log_tail(settle_s=1.0)}"
                )
            if self._health_check(self.base_url):
                return
            if self._clock() >= deadline:
                raise VLMServerStartupError(
                    f"llama-server did not become ready within "
                    f"{self.startup_timeout_s:.0f}s (model load off disk can "
                    f"be slow -- raise OFFLINE_AI_VLM_STARTUP_TIMEOUT_S if "
                    f"the machine is just slow). Last log lines "
                    f"({self.log_path}):\n{self._log_tail()}"
                )
            self._sleep(0.5)

    def stop(self, timeout_s: float) -> None:
        """Graceful stop: terminate then wait. Raises `BackendStopTimeout`
        if the process outlives `timeout_s` -- the Model Manager then
        calls `kill()` (its documented fallback path)."""
        with self._lock:
            if self._process is None:
                return
            log.info("stopping llama-server (pid %s)", getattr(self._process, "pid", "?"))
            self._process.terminate()
            try:
                self._process.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired as exc:
                raise BackendStopTimeout(
                    f"llama-server still alive {timeout_s:.0f}s after "
                    f"terminate()"
                ) from exc
            self._forget_process()
            log.info("llama-server stopped")

    def kill(self) -> None:
        """Hard-kill. Safe to call at any time, even with nothing running."""
        with self._lock:
            if self._process is None:
                self._close_log()
                return
            log.warning("hard-killing llama-server (pid %s)",
                        getattr(self._process, "pid", "?"))
            try:
                self._process.kill()
                self._process.wait(timeout=5)
            except Exception:
                log.exception("llama-server hard kill failed")
            self._forget_process()

    def shutdown(self, timeout_s: float) -> None:
        """The app is closing (KI-101): stop llama-server, hard-killing it if it
        doesn't go. A start still loading the model is given up at once instead of
        waited for."""
        self._closing.set()
        try:
            with self._lock:
                try:
                    self.stop(timeout_s)
                except BackendStopTimeout:
                    self.kill()
        finally:
            self._closing.clear()

    def stop_orphan(self) -> bool:
        """KI-007: stop the llama-server an earlier run of this app left behind (a
        crash, a closed window), which would keep its VRAM and port. Only one that
        `pid_file` proves this app started, and whose app is gone; any other is
        left alone. True if one was stopped."""
        from backend import dev_mode

        with self._lock:
            if self._process is not None:
                return False
            orphan = dev_mode.find_orphan(self.pid_file)
            if orphan is None:
                return False
            log.warning("stopping the llama-server (pid %s) that an earlier run of this app "
                        "left running", orphan.pid)
            try:
                orphan.terminate()
                orphan.wait(timeout=_ORPHAN_STOP_S)
            except subprocess.TimeoutExpired:
                orphan.kill()
                try:
                    orphan.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    log.error("the old llama-server (pid %s) did not stop", orphan.pid)
                    return False
            dev_mode.remove_pid_file(self.pid_file, orphan.pid)
            return True

    def _record_process(self, command: List[str]) -> None:
        pid = getattr(self._process, "pid", None)
        if pid is not None:
            from backend import dev_mode

            dev_mode.write_pid_file(self.pid_file, pid, command)

    def _forget_process(self) -> None:
        pid = getattr(self._process, "pid", None)
        self._process = None
        self._close_log()
        if pid is not None:
            from backend import dev_mode

            dev_mode.remove_pid_file(self.pid_file, pid)

    def is_running(self) -> bool:
        with self._lock:
            return self._process is not None and self._process.poll() is None

    def _close_log(self) -> None:
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None

    def _log_tail(self, lines: int = 20, *, settle_s: float = 0.0) -> str:
        """The last lines this start wrote to the log. KI-157: the error used to
        quote the log's last lines whoever wrote them, so a start that failed
        before its own lines were in showed the previous run's. Now only what
        follows this start's offset counts; `settle_s` gives a process that has
        just exited that long for its lines to land."""
        tries = 1 + max(0, int(settle_s / 0.1))
        for attempt in range(tries):
            try:
                with open(self.log_path, "rb") as log_file:
                    size = log_file.seek(0, os.SEEK_END)
                    log_file.seek(self._log_offset if size >= self._log_offset else 0)
                    text = log_file.read().decode(errors="replace")
            except OSError:
                return "(no log file)"
            if text.strip() or attempt == tries - 1:
                break
            self._sleep(0.1)
        return ("\n".join(text.splitlines()[-lines:])
                or "(llama-server wrote nothing to its log)")


def _port_taken(host: str, port: int) -> bool:
    """Does anything accept connections on `host:port`?"""
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


def _http_health_check(base_url: str) -> bool:
    """llama-server readiness: GET /health -> 200 when the model is
    loaded (503 while loading)."""
    try:
        return httpx.get(f"{base_url}/health", timeout=2.0).status_code == 200
    except httpx.HTTPError:
        return False


# -----------------------------------------------------------------------------
# The async chat client (OpenAI-compatible /v1/chat/completions)
# -----------------------------------------------------------------------------


class Reply(str):
    """The model's text, with why it stopped writing: `finish_reason` is "stop" when it
    was done, "length" when it used up `max_tokens`, usually in mid-sentence (KI-186)."""

    finish_reason: str = ""

    def __new__(cls, text: str, finish_reason: str = "") -> "Reply":
        reply = super().__new__(cls, text)
        reply.finish_reason = finish_reason
        return reply


def ran_out_of_room(reply: str) -> bool:
    """Whether the model was cut off by `max_tokens`."""
    return getattr(reply, "finish_reason", "") == "length"


def is_canned(client: Any) -> bool:
    """Whether `client` answers with the sandbox's fixed sentences, which say nothing
    about the text asked for: checking them, or asking again, is pointless."""
    return getattr(client, "canned", False)


class ChatClient(Protocol):
    """What every feature handler codes against; `get_client()` returns
    the mock or the real one. The memory guard runs inside BOTH."""

    async def chat(
        self,
        messages: Sequence[dict],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        max_images: Optional[int] = None,
        repeat_penalty: Optional[float] = None,
    ) -> str: ...

    def chat_stream(
        self,
        messages: Sequence[dict],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        max_images: Optional[int] = None,
    ) -> AsyncIterator[str]: ...


@contextlib.asynccontextmanager
async def _ends_with_its_job():
    """Round a request to llama-server: if the job that waits for it is cancelled, the
    request is broken off, and llama-server, which stays loaded, stops writing. Nothing
    changes outside a job."""
    if job_context.current() is None:
        yield
        return
    loop, task = asyncio.get_running_loop(), asyncio.current_task()
    remove = job_context.on_cancel(lambda: loop.call_soon_threadsafe(task.cancel))
    try:
        yield
    except asyncio.CancelledError:
        job_context.check_cancelled()
        raise
    finally:
        remove()
    job_context.check_cancelled()


class VLMClient:
    """REAL async client for the llama-server OpenAI-compatible API.

    `transport` is injectable (httpx.MockTransport) so request building,
    guard application, and SSE parsing are pytest-verifiable without a
    server; on hardware it is None and httpx talks to localhost.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        *,
        request_timeout_s: Optional[float] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self.base_url = base_url if base_url is not None else config.VLM_BASE_URL
        timeout = (
            request_timeout_s if request_timeout_s is not None
            else config.VLM_REQUEST_TIMEOUT_S
        )
        # Generation dominates; connect fast-fails so a skipped lazy-load
        # surfaces as VLMNotRunningError, not a long hang.
        self._timeout = httpx.Timeout(timeout, connect=5.0)
        self._transport = transport

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=self._timeout, transport=self._transport)

    def _payload(
        self,
        messages: Sequence[dict],
        *,
        stream: bool,
        max_tokens: int,
        temperature: float,
        max_images: Optional[int],
        repeat_penalty: Optional[float] = None,
    ) -> dict:
        guarded = apply_memory_guard(messages, max_images=max_images)
        return {
            # llama-server serves exactly one model; the name is informational.
            "model": "qwen2.5-vl-7b-instruct",
            "messages": guarded,
            "stream": stream,
            "max_tokens": max_tokens,
            "temperature": temperature,
            # Left to the server (no penalty) unless a caller asks for one.
            **({} if repeat_penalty is None else {"repeat_penalty": repeat_penalty}),
        }

    async def chat(
        self,
        messages: Sequence[dict],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        max_images: Optional[int] = None,
        repeat_penalty: Optional[float] = None,
    ) -> str:
        payload = self._payload(
            messages, stream=False, max_tokens=max_tokens,
            temperature=temperature, max_images=max_images, repeat_penalty=repeat_penalty,
        )
        try:
            async with _ends_with_its_job(), self._client() as client:
                response = await client.post(
                    f"{self.base_url}/v1/chat/completions", json=payload
                )
                response.raise_for_status()
                body = response.json()
        except httpx.ConnectError as exc:
            raise self._not_running(exc) from exc
        choice = body["choices"][0]
        return Reply(choice["message"]["content"] or "", choice.get("finish_reason") or "")

    async def chat_stream(
        self,
        messages: Sequence[dict],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        max_images: Optional[int] = None,
    ) -> AsyncIterator[str]:
        """Yield reply tokens as llama-server produces them (SSE `data:`
        lines, `data: [DONE]` terminator)."""
        payload = self._payload(
            messages, stream=True, max_tokens=max_tokens,
            temperature=temperature, max_images=max_images,
        )
        try:
            async with self._client() as client:
                async with client.stream(
                    "POST", f"{self.base_url}/v1/chat/completions", json=payload
                ) as response:
                    if response.status_code >= 400:
                        # KI-011: say why (a context overflow is a 400 whose
                        # body names it), not a bare HTTPStatusError.
                        body = (await response.aread()).decode("utf-8", "replace")
                        raise _request_error(body, status=response.status_code)
                    async for line in response.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        data = line[len("data: "):].strip()
                        if data == "[DONE]":
                            return
                        chunk = json.loads(data)
                        if "error" in chunk:  # llama-server's mid-stream failure
                            raise _request_error(chunk)
                        delta = chunk["choices"][0].get("delta", {})
                        token = delta.get("content")
                        if token:
                            yield token
        except httpx.ConnectError as exc:
            raise self._not_running(exc) from exc
        except httpx.TimeoutException as exc:
            raise VLMRequestError(
                f"The model stopped answering: nothing came back within "
                f"{self._timeout.read or 0:.0f} s ({type(exc).__name__}). Try again."
            ) from exc
        except httpx.HTTPError as exc:
            raise VLMRequestError(
                f"The connection to the model broke off ({type(exc).__name__}: {exc}). "
                f"Try again."
            ) from exc

    def _not_running(self, exc: Exception) -> VLMNotRunningError:
        return VLMNotRunningError(
            f"llama-server is not reachable at {self.base_url} ({exc}). "
            f"The VLM lazy-loads through the Model Manager -- feature "
            f"handlers must call manager.acquire(product_id, ['vlm']) "
            f"before chatting."
        )


class MockVLMClient:
    """Sandbox stand-in (dev_phases/01_SANDBOX_WORKFLOW.md sec 2): no
    subprocess, no HTTP. Streams a canned-but-parameterized reply that
    echoes the prompt topic and honors the system-prompt persona marker;
    returns a deterministic fake caption for images (size + content
    hash, both computed AFTER the guard ran, so tests can assert the
    downscale really happened). The memory guard is the real one.

    `token_delay_s` (default `config.MOCK_STREAM_TOKEN_DELAY_S`) paces
    `chat_stream()` so the dev chat page shows a real typing effect in
    the sandbox; tests pass 0 to keep runs instant."""

    canned = True  # see `is_canned`

    def __init__(self, token_delay_s: Optional[float] = None) -> None:
        self.calls: List[dict] = []
        self.last_guarded_messages: Optional[List[dict]] = None
        self.token_delay_s = (
            config.MOCK_STREAM_TOKEN_DELAY_S if token_delay_s is None
            else float(token_delay_s)
        )

    def _reply(self, messages: Sequence[dict], max_images: Optional[int]) -> str:
        guarded = apply_memory_guard(messages, max_images=max_images)
        self.last_guarded_messages = guarded
        self.calls.append({"messages": guarded})

        system_text = ""
        user_text = ""
        images: List[Tuple[int, int, str]] = []  # (w, h, sha8) per image
        from PIL import Image

        for message in guarded:
            content = message.get("content")
            if message.get("role") == "system" and isinstance(content, str):
                system_text = content
            elif isinstance(content, str):
                user_text = content
            elif isinstance(content, list):
                for part in content:
                    if part.get("type") == "text":
                        user_text = part["text"]
                    elif part.get("type") == "image_url":
                        data, _ = data_url_to_image_bytes(part["image_url"]["url"])
                        with Image.open(io.BytesIO(data)) as img:
                            width, height = img.size
                        digest = hashlib.sha256(data).hexdigest()[:8]
                        images.append((width, height, digest))

        persona = f" (persona: {system_text[:48]})" if system_text else ""

        # Text Hub attachments: files the user attached are folded in AHEAD of
        # everything else, framed by config's header/end lines. The mock tags
        # the reply and reads past the frame, so an attachment-aware reply is
        # assertable in the sandbox. Without the frame nothing changes.
        attached_tag = ""
        if user_text.startswith(config.TEXT_HUB_ATTACH_BLOCK_HEADER):
            end = user_text.find(config.TEXT_HUB_ATTACH_BLOCK_END)
            if end != -1:
                user_text = user_text[end + len(config.TEXT_HUB_ATTACH_BLOCK_END):].strip()
            attached_tag = " [read the attached files]"

        # KB grounding awareness (Task 1.3): when the prompt carries the
        # grounding marker kb_client.py injects, the mock ECHOES THE QUESTION
        # (which sits after the question label, past the retrieved context) and
        # tags the reply as grounded -- so a grounded reply is visibly and
        # assertably grounded in the sandbox, and the model-only path is
        # unchanged. Detected by literal (the mock cannot import kb_client --
        # kb_client imports this module), sharing config's wire-convention
        # constants. For a non-grounded prompt `grounded_tag`/`grounded_note`
        # are empty and `echo` == user_text, so the reply is byte-identical to
        # before this feature.
        grounded = config.KB_GROUNDING_PROMPT_MARKER in user_text
        echo = user_text
        grounded_tag = ""
        grounded_note = ""
        if grounded:
            label = f"\n{config.KB_GROUNDING_QUESTION_LABEL}\n"
            cut = user_text.rfind(label)
            if cut != -1:
                echo = user_text[cut + len(label):].strip()
            grounded_tag = " [grounded on the Knowledge Base]"
            grounded_note = "Answering from the retrieved Knowledge Base context above. "

        if images:
            described = "; ".join(
                f"image {i + 1} is {w}x{h}px (sha256:{d})"
                for i, (w, h, d) in enumerate(images)
            )
            return (
                f"[mock vlm]{persona}{grounded_tag}{attached_tag} I received {len(images)} "
                f"image(s) -- {described} -- in reply to: '{echo[:80]}'. "
                f"{grounded_note}This is a deterministic sandbox caption; run "
                f"with EXECUTION_MODE='real' on the GPU machine for real vision."
            )
        return (
            f"[mock vlm]{persona}{grounded_tag}{attached_tag} You asked about: '{echo[:80]}'. "
            f"{grounded_note}This is a canned sandbox answer; run with "
            f"EXECUTION_MODE='real' on the GPU machine for a real completion."
        )

    async def chat(
        self,
        messages: Sequence[dict],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        max_images: Optional[int] = None,
        repeat_penalty: Optional[float] = None,
    ) -> str:
        return self._reply(messages, max_images)

    async def chat_stream(
        self,
        messages: Sequence[dict],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        max_images: Optional[int] = None,
    ) -> AsyncIterator[str]:
        reply = self._reply(messages, max_images)
        for token in re.findall(r"\S+\s*", reply):
            # A real per-token delay when configured (typing effect / a
            # reply long enough to interrupt); else a bare loop yield so
            # the token stream behaves like a real one for tests.
            await asyncio.sleep(self.token_delay_s if self.token_delay_s > 0 else 0)
            yield token


# -----------------------------------------------------------------------------
# SSE token streaming (Task 0.7)
# -----------------------------------------------------------------------------
# The bridge from a ChatClient's token iterator to the Server-Sent Events
# a browser reads (01_PROJECT_DESIGN.md "Streams chatbot replies (Server-
# Sent Events)"). A FastAPI route wraps `sse_token_stream()` in a
# StreamingResponse(media_type="text/event-stream") -- see
# backend/main.py's POST /api/dev/chat -- and frontend/js/stream.js reads
# it with fetch() + ReadableStream.
#
# Wire format (our OWN protocol between this backend and stream.js --
# deliberately simpler than llama-server's OpenAI SSE, which
# VLMClient.chat_stream has already parsed away into plain tokens):
#
#     data: {"token": "<one token>"}\n\n     one event per token
#     data: {"error": "<message>"}\n\n         a generation error
#     data: [DONE]\n\n                          the terminator
#
# Each token is JSON-encoded so a token that itself contains newlines can
# never break SSE's blank-line ("\n\n") event framing.
#
# CLIENT DISCONNECT stops generation server-side (the task's key
# requirement -- "closing the tab mid-stream stops generation"):
# `is_disconnected` is polled between tokens, and on disconnect the
# generator returns without a [DONE]. Its `finally` closes the underlying
# chat_stream, which for the real VLMClient exits the httpx streaming
# `async with` and aborts the request to llama-server -- so llama.cpp
# stops decoding instead of running the whole completion into a socket
# nobody is reading. uvicorn also cancels the response task on disconnect;
# the same `finally` handles that path (CancelledError) identically.

SSE_DONE = "[DONE]"


def _request_error(body: Any, *, status: Optional[int] = None) -> VLMRequestError:
    """A readable error from llama-server's error reply: `{"error":
    {"message", "type", "n_prompt_tokens", "n_ctx"}}` (KI-011). A context
    overflow becomes `VLMContextOverflowError`."""
    info: Any = body
    if isinstance(body, (str, bytes)):
        try:
            info = json.loads(body)
        except ValueError:
            info = {"message": body if isinstance(body, str) else body.decode("utf-8", "replace")}
    error = info.get("error", info) if isinstance(info, dict) else {}
    if not isinstance(error, dict):
        error = {"message": str(error)}
    message = str(error.get("message") or "").strip()
    kind = str(error.get("type") or "")
    if kind == "exceed_context_size_error" or "context size" in message.lower():
        n_prompt, n_ctx = error.get("n_prompt_tokens"), error.get("n_ctx")
        sizes = (
            f" (it needs about {n_prompt} tokens with the conversation so far; the "
            f"model holds {n_ctx})" if n_prompt and n_ctx else ""
        )
        return VLMContextOverflowError(
            f"This message is too long for the model{sizes}. Send a shorter one."
        )
    where = f"HTTP {status}: " if status else ""
    return VLMRequestError(
        f"The model could not answer ({where}{message[:300] or 'no details'})."
    )


def format_sse(data: str) -> str:
    """One SSE event: a single `data:` field terminated by a blank line."""
    return f"data: {data}\n\n"


async def _aclose_quietly(agen: AsyncIterator[str]) -> None:
    """Close a token async-generator, swallowing ordinary errors from its
    teardown (a broken httpx stream, etc.) so they never mask the reason
    we are unwinding. CancelledError (a BaseException) still propagates."""
    aclose = getattr(agen, "aclose", None)
    if aclose is None:
        return
    try:
        await aclose()
    except Exception:  # noqa: BLE001 -- teardown noise only
        log.debug("error closing token stream (ignored)", exc_info=True)


async def sse_token_stream(
    client: ChatClient,
    messages: Sequence[dict],
    *,
    max_tokens: int = 1024,
    temperature: float = 0.7,
    max_images: Optional[int] = None,
    is_disconnected: Optional[Callable[[], Awaitable[bool]]] = None,
    on_complete: Optional[Callable[[str], Awaitable[None]]] = None,
    prelude: Optional[Sequence[dict]] = None,
    label: str = "chat",
    on_error: Optional[Callable[[str], Awaitable[None]]] = None,
) -> AsyncIterator[str]:
    """Relay `client.chat_stream(messages)` as SSE `data:` events, ending
    with `data: [DONE]`.

    Stops generation the instant `is_disconnected()` reports the browser
    has gone away (no [DONE] then -- nobody is listening). Any failure --
    the VLM not running, a context overflow, a refused request, a timeout,
    the memory guard (KI-011) -- is surfaced in-band as a
    `data: {"error": ...}` event, then `[DONE]`, so the chat bubble shows
    why instead of the stream just stopping.

    `on_error(message)` -- when given -- is awaited once on such a failure
    (not on a disconnect), before the error event. A chat handler uses it
    to drop the user turn it recorded, so the next message is not sent
    with an unanswered (maybe oversized) one again (KI-011).

    `prelude` -- when given -- is a list of JSON-serializable dicts emitted as
    `data:` events BEFORE the first token (still one blank-line-framed event
    each). Text Hub uses it to send `{"sources": [...]}` so the UI can render
    the "grounded on: X" chips the moment the reply starts (Task 1.3); a client
    that doesn't understand the event simply ignores it (the token/`[DONE]`
    protocol is unchanged).

    `on_complete(full_reply)` -- when given -- is awaited once, and ONLY on
    a genuinely finished reply (not on a disconnect, cancel, or error), with
    the full concatenated reply text just before the `[DONE]` terminator. A
    chatbot feature handler uses it to record the assistant turn into the
    ephemeral session and roll the summary (Task 0.8); a hook failure is
    logged, never propagated into the response.
    """
    for event in prelude or ():
        yield format_sse(json.dumps(event))
    stream = client.chat_stream(
        messages, max_tokens=max_tokens, temperature=temperature,
        max_images=max_images,
    )
    tokens = 0
    reply_parts: List[str] = []
    completed = False
    error: Optional[str] = None
    try:
        async for token in stream:
            if is_disconnected is not None and await is_disconnected():
                log.info(
                    "client disconnected mid-stream after %d token(s) -- "
                    "stopping VLM generation (%s)", tokens, label,
                )
                return  # no [DONE]: the browser is gone
            tokens += 1
            reply_parts.append(token)
            yield format_sse(json.dumps({"token": token}))
        completed = True  # the source stream ended normally (a full reply)
    except VLMNotRunningError as exc:
        log.warning("VLM not running while streaming (%s): %s", label, exc)
        error = str(exc)
    except VLMError as exc:  # KI-011: overflow, refused, timeout, memory guard
        log.warning("VLM reply failed after %d token(s) (%s): %s", tokens, label, exc)
        error = str(exc)
    except Exception as exc:  # noqa: BLE001 -- any failure must reach the bubble
        log.exception("VLM reply failed after %d token(s) (%s)", tokens, label)
        error = f"The reply failed ({type(exc).__name__}: {exc})."
    except asyncio.CancelledError:
        # uvicorn cancels the response task when the connection drops; the
        # finally below still closes the source stream (stopping the VLM).
        log.info(
            "stream cancelled after %d token(s) -- stopping VLM generation "
            "(%s)", tokens, label,
        )
        raise
    finally:
        await _aclose_quietly(stream)
    if error is not None:
        if on_error is not None:
            try:
                await on_error(error)
            except Exception:  # noqa: BLE001 -- the error event must still go out
                log.exception("sse_token_stream on_error hook failed (%s)", label)
        yield format_sse(json.dumps({"error": error}))
    elif completed and on_complete is not None:
        try:
            await on_complete("".join(reply_parts))
        except Exception:  # noqa: BLE001 -- a recording failure must not break the reply
            log.exception("sse_token_stream on_complete hook failed (%s)", label)
    yield format_sse(SSE_DONE)


# -----------------------------------------------------------------------------
# Module-level singletons -- what the Model Manager and handlers talk to
# -----------------------------------------------------------------------------

_server_manager: Optional[LlamaServerManager] = None
_client: Optional[ChatClient] = None
_singleton_guard = threading.Lock()


def get_server_manager() -> LlamaServerManager:
    """The app-wide LlamaServerManager. `model_manager` registers this as
    its `llama_server` backend when `component_mode('vlm') == 'real'`."""
    global _server_manager
    with _singleton_guard:
        if _server_manager is None:
            _server_manager = LlamaServerManager()
        return _server_manager


def stop_orphan() -> bool:
    """App start (KI-007): stop the llama-server a crashed run of this app left
    behind. Mock mode starts none, so there is nothing to look for."""
    if config.component_mode("vlm") != "real":
        return False
    try:
        return get_server_manager().stop_orphan()
    except Exception:  # noqa: BLE001 -- the app must start anyway
        log.exception("could not look for a leftover llama-server")
        return False


def shutdown() -> None:
    """App stop (KI-101): stop llama-server if this app started it. A no-op in mock
    mode or when it never started."""
    with _singleton_guard:
        manager = _server_manager
    if manager is None:
        return
    try:
        manager.shutdown(_SHUTDOWN_STOP_S)
    except Exception:  # noqa: BLE001 -- shutdown must always finish
        log.exception("could not stop llama-server")


def get_client() -> ChatClient:
    """The app-wide chat client -- mock or real per
    `config.component_mode('vlm')`. Feature handlers only ever call this."""
    global _client
    with _singleton_guard:
        if _client is None:
            if config.component_mode("vlm") == "real":
                _client = VLMClient()
            else:
                _client = MockVLMClient()
        return _client
