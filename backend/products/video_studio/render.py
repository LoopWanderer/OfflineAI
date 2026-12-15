"""render.py -- Wan2.2 clip rendering: real ComfyUI recipe vs Pillow mock (Task 7.1).

The engine touchpoint for Video Studio generation. `render()` dispatches on
`config.component_mode("comfy")`:

  * **real** (Phase 7/8, `pragma: no cover` in the sandbox) -- runs the matching
    `wan_{t2v,i2v,v2v}.json` recipe through the shared Phase-2 ComfyUI driver
    (`comfy_driver.run_workflow`). The service has already acquired the Wan base
    EXCLUSIVELY (unloading everything else). Wan's `VHS_VideoCombine` node emits
    an `.mp4` directly; if a recipe instead emits a frame batch, `assemble_frames
    _to_mp4()` muxes them with ffmpeg at the source fps (the Task-7.1 "assemble
    frames via ffmpeg if the workflow emits frames").
  * **mock** (sandbox) -- a genuinely-viewable short clip built with pure Pillow,
    NOT a labelled placeholder, so the whole flow (caps, exclusivity, the
    job/ETA pipeline, the clip player + download) is demonstrable without a GPU:
      - **i2v** -> a gentle "Ken Burns" pan/zoom of the ACTUAL uploaded image
        (the sweep's mock philosophy);
      - **t2v** -> a moving prompt-derived gradient card (there is no input image
        to animate, so the clip is synthesized from the prompt);
      - **v2v** -> the uploaded clip's own frames, re-timed with a denoise-scaled
        restyle tint (so the input's MOTION is preserved -- the honest V2V
        promise), or a Ken-Burns of its first frame if the upload is a single
        image / unreadable multi-frame.
    Written as an animated WebP (GIF fallback) so it plays inline everywhere.

Sandbox note (`dev_phases/01_SANDBOX_WORKFLOW.md`): the real path is written now
and first exercised in Phase 8; the mock path proves the plumbing here. All Pillow
work is OS-agnostic; ffmpeg is discovered via `shutil.which` (never assumed) and
its absence surfaces a clear, deferrable error rather than a crash.
"""

from __future__ import annotations

import io
import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from backend import comfy_driver, config
from backend.products.video_studio import recipes

log = logging.getLogger("offline_ai.video_studio.render")

ProgressFn = Callable[[comfy_driver.ProgressEvent], None]
PhaseFn = Callable[[str], None]

_VIDEO_MIME_BY_EXT = {
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".gif": "image/gif",
    ".webp": "image/webp",
}


class RenderError(RuntimeError):
    """Base class for everything this module raises."""


class FfmpegMissingError(RenderError):
    """ffmpeg is needed to assemble frames into an mp4 but is not on PATH."""


_ANIMATED_IMAGE_MAGIC = (b"GIF87a", b"GIF89a", b"\x89PNG\r\n\x1a\n")


def is_animated_image_format(path: Path) -> bool:
    """True if `path` is in an image format that can carry an animation (GIF,
    WebP, PNG/APNG), judged by its magic bytes, not its name. ffmpeg/ffprobe
    can't decode animated WebP and don't count APNG frames, so these clips are
    probed and decoded with Pillow; ffmpeg is used only for real video
    containers (KI-020)."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(12)
    except OSError:
        return False
    return head.startswith(_ANIMATED_IMAGE_MAGIC) or (
        head[:4] == b"RIFF" and head[8:12] == b"WEBP"
    )


def clip_mime(filename: str) -> str:
    """MIME for a clip by extension -- so the frontend renders a `<video>`
    (mp4/webm) or an `<img>` (animated webp/gif). Real Wan emits mp4; the mock
    emits animated webp/gif."""
    return _VIDEO_MIME_BY_EXT.get(Path(filename).suffix.lower(), "video/mp4")


@dataclass
class ClipRender:
    """A rendered clip's bytes + shape (the render layer's output; the service
    wraps it into a `jobs.ClipResult` with data-URL + download wiring)."""

    data: bytes
    filename: str
    mime: str
    seconds: float
    fps: int
    frames: int
    mode: str
    width: int
    height: int
    path: Optional[Path] = None


# ---------------------------------------------------------------------------
# Working size (fit the input aspect to the capped long edge, multiples of 16)
# ---------------------------------------------------------------------------


def _floor16(value: float) -> int:
    return max(16, (int(value) // 16) * 16)


def working_size(edge: int, src_size: Optional[Tuple[int, int]] = None) -> Tuple[int, int]:
    """The render (width, height): the capped long edge, with the input's aspect
    preserved for i2v/v2v (both dims snapped to a multiple of 16 -- Wan's spatial
    requirement). A square `edge x edge` when there is no input (t2v)."""
    edge = config.video_studio_working_edge(edge)
    if not src_size or src_size[0] <= 0 or src_size[1] <= 0:
        return edge, edge
    w, h = src_size
    if w >= h:
        return _floor16(edge), _floor16(edge * h / w)
    return _floor16(edge * w / h), _floor16(edge)


# ---------------------------------------------------------------------------
# ffmpeg frame -> mp4 assembly (real path; deferred to Phase 8 hardware)
# ---------------------------------------------------------------------------


def ffmpeg_available() -> bool:
    """True iff an `ffmpeg` binary is on PATH (the sandbox has none; the
    production machine ships one with the ComfyUI portable / system install)."""
    return shutil.which("ffmpeg") is not None


def assemble_frames_to_mp4(
    frame_paths: List[Path], *, fps: int, out_path: Path
) -> Path:  # pragma: no cover - real path, no ffmpeg in the sandbox
    """Mux an ordered list of frame images into an H.264 mp4 at `fps` with
    ffmpeg (the Task-7.1 "assemble frames via ffmpeg if the workflow emits
    frames"). OS-agnostic (pathlib + a concat demux list, no shell globbing).
    Raises `FfmpegMissingError` if ffmpeg is absent -- the caller decides whether
    to fall back to the raw frames. Reconciled on real hardware in Phase 8."""
    if not frame_paths:
        raise RenderError("assemble_frames_to_mp4: no frames to assemble")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FfmpegMissingError(
            "ffmpeg is required to assemble frames into an mp4 but was not found "
            "on PATH. Install ffmpeg (it ships with the ComfyUI portable) or use "
            "a recipe whose VHS_VideoCombine emits the mp4 directly."
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # A concat-demuxer list avoids relying on zero-padded sequential names.
    list_file = out_path.with_suffix(".frames.txt")
    frame_dur = 1.0 / float(max(1, fps))
    lines = []
    for p in frame_paths:
        lines.append(f"file '{p.resolve().as_posix()}'")
        lines.append(f"duration {frame_dur:.6f}")
    lines.append(f"file '{frame_paths[-1].resolve().as_posix()}'")  # concat quirk: repeat last
    list_file.write_text("\n".join(lines), encoding="utf-8")
    cmd = [
        ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(list_file),
        "-r", str(int(fps)), "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(out_path),
    ]
    log.info("assembling %d frame(s) into %s at %dfps via ffmpeg", len(frame_paths), out_path.name, fps)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    return out_path


def extract_frames(
    clip_path: Path, frames_dir: Path, *, max_frames: int, out_ext: str = "png",
    scale_to: Optional[Tuple[int, int]] = None,
) -> List[Path]:  # pragma: no cover - real path, no ffmpeg in the sandbox
    """Extract up to `max_frames` frames from `clip_path` into `frames_dir` as
    sequentially numbered images (`frame_000001.png`, ...) at the clip's SOURCE
    frame rate -- no resampling, every decoded frame is kept up to the cap --
    via ffmpeg (Task 7.3 "ffmpeg frame extraction"). `scale_to`, if given,
    downscales each frame to that exact (width, height) on extraction (so a
    source above a resolution cap is cheaper to run through a per-frame model
    afterward). Raises `FfmpegMissingError` if ffmpeg is absent. Reconciled on
    real hardware in Phase 8. Animated images (GIF/WebP/APNG) are decoded with
    Pillow instead, since ffmpeg can't decode animated WebP (KI-020)."""
    if is_animated_image_format(clip_path):
        return _extract_animation_frames(
            clip_path, frames_dir, max_frames=max_frames, out_ext=out_ext,
            scale_to=scale_to,
        )
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FfmpegMissingError(
            "ffmpeg is required to extract frames from the input clip but was "
            "not found on PATH (it ships with the ComfyUI portable)."
        )
    frames_dir.mkdir(parents=True, exist_ok=True)
    pattern = frames_dir / f"frame_%06d.{out_ext}"
    cmd = [ffmpeg, "-y", "-i", str(clip_path)]
    if scale_to is not None:
        cmd += ["-vf", f"scale={int(scale_to[0])}:{int(scale_to[1])}"]
    cmd += ["-vframes", str(max(1, int(max_frames))), "-vsync", "0", str(pattern)]
    log.info("extracting up to %d frame(s) from %s via ffmpeg%s", max_frames, clip_path.name,
             f" (scaled to {scale_to[0]}x{scale_to[1]})" if scale_to else "")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    return sorted(frames_dir.glob(f"frame_*.{out_ext}"))


def _extract_animation_frames(
    clip_path: Path, frames_dir: Path, *, max_frames: int, out_ext: str,
    scale_to: Optional[Tuple[int, int]],
) -> List[Path]:
    """`extract_frames` for an animated image, with Pillow: the same numbered
    output, frame cap and optional exact resize as the ffmpeg path."""
    from PIL import Image, ImageSequence

    frames_dir.mkdir(parents=True, exist_ok=True)
    cap = max(1, int(max_frames))
    out: List[Path] = []
    with Image.open(clip_path) as opened:
        for i, frame in enumerate(ImageSequence.Iterator(opened), start=1):
            if i > cap:
                break
            rgb = frame.convert("RGB")
            if scale_to is not None:
                rgb = rgb.resize((int(scale_to[0]), int(scale_to[1])), Image.LANCZOS)
            dest = frames_dir / f"frame_{i:06d}.{out_ext}"
            rgb.save(dest)
            out.append(dest)
    log.info("extracted %d frame(s) from animated image %s via Pillow%s", len(out),
             clip_path.name, f" (scaled to {scale_to[0]}x{scale_to[1]})" if scale_to else "")
    return out


def mux_audio(
    video_path: Path, source_with_audio: Path, *, out_path: Path
) -> Path:  # pragma: no cover - real path, no ffmpeg in the sandbox
    """Remux the ORIGINAL audio track from `source_with_audio` onto the silent
    `video_path` with ffmpeg -- the "original audio muxed back in" step shared
    by every video_studio flow that reassembles frames outside ComfyUI (Task
    7.3 upscale; also usable by a future frame-reassembly flow). Raises
    `FfmpegMissingError` if ffmpeg is absent. Reconciled on real hardware in
    Phase 8."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FfmpegMissingError(
            "ffmpeg is required to remux the source audio onto the assembled "
            "clip but was not found on PATH (it ships with the ComfyUI portable)."
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-i", str(video_path), "-i", str(source_with_audio),
        "-c:v", "copy", "-map", "0:v:0", "-map", "1:a:0?", "-shortest", str(out_path),
    ]
    log.info("remuxing the source audio onto %s via ffmpeg", out_path.name)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    return out_path


# ---------------------------------------------------------------------------
# Real render (Phase 7/8)
# ---------------------------------------------------------------------------


def _real_render(
    *, mode: str, positive: str, negative: str, width: int, height: int,
    length: int, steps: int, seed: int, denoise: float, fps: int,
    input_image_path: Optional[Path], input_clip_path: Optional[Path],
    save_dir: Path, on_progress: Optional[ProgressFn],
) -> ClipRender:  # pragma: no cover - real path, Phase 7/8
    """Run the matching Wan recipe through the ComfyUI driver. The service has
    already acquired the Wan base EXCLUSIVELY. The real client's video-output
    fetch + the exact Wan node names are Phase-8 reconciliation items
    (docs/DEFERRED_VERIFICATION.md)."""
    workflow = recipes.workflow_path(mode)
    if mode == "t2v":
        params = recipes.t2v_params(
            positive=positive, negative=negative, width=width, height=height,
            length=length, steps=steps, seed=seed, fps=fps,
        )
        images = comfy_driver.run_workflow(
            workflow, params, on_progress=on_progress, save_dir=save_dir,
            workflow_name="wan_t2v",
        )
    elif mode == "i2v":
        params = recipes.i2v_params(
            positive=positive, negative=negative, width=width, height=height,
            length=length, steps=steps, seed=seed, fps=fps,
        )
        images = comfy_driver.run_workflow(
            workflow, params, input_images={"title:Source Image": input_image_path},
            on_progress=on_progress, save_dir=save_dir, workflow_name="wan_i2v",
        )
    else:  # v2v -- the input is a CLIP, uploaded into the VHS_LoadVideo `video`
        params = recipes.v2v_params(
            positive=positive, negative=negative, width=width, height=height,
            length=length, steps=steps, seed=seed, denoise=denoise, fps=fps,
        )
        uploaded = comfy_driver.upload_image(input_clip_path)  # VHS reads the input dir
        try:
            params = dict(params)
            params["title:Load Input Video"] = {
                **params.get("title:Load Input Video", {}), "video": uploaded.name,
            }
            images = comfy_driver.run_workflow(
                workflow, params, on_progress=on_progress, save_dir=save_dir,
                workflow_name="wan_v2v",
            )
        finally:
            comfy_driver.release_upload(uploaded)  # KI-003: leaves ComfyUI's input/
    if not images:
        raise RenderError(f"the Wan2.2 {mode} recipe produced no clip")
    clip = images[0]
    # VHS_VideoCombine emits an mp4; if the recipe emitted frames instead,
    # assemble them with ffmpeg at the source fps.
    filename = clip.filename
    mime = clip_mime(filename)
    if not mime.startswith("video/") and len(images) > 1:
        frame_paths = [img.path for img in images if img.path is not None]
        out = assemble_frames_to_mp4(frame_paths, fps=fps, out_path=save_dir / f"{mode}_clip.mp4")
        data = out.read_bytes()
        filename, mime, path = out.name, "video/mp4", out
    else:
        data = clip.data
        path = clip.path
    seconds = length / float(fps)
    return ClipRender(
        data=data, filename=filename, mime=mime, seconds=seconds, fps=fps,
        frames=length, mode=mode, width=width, height=height, path=path,
    )


# ---------------------------------------------------------------------------
# Mock render (sandbox) -- pure Pillow animated clip
# ---------------------------------------------------------------------------


def _load_still(path: Path):
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(path) as opened:
            return opened.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise RenderError(f"could not read the input image ({exc})") from exc


def _read_clip_frames(path: Path) -> list:
    """Read frames from an uploaded clip the sandbox can decode with Pillow
    (animated WebP / GIF / APNG). Returns the RGB frames, or [] if the file is a
    single image or a codec Pillow can't open (e.g. a real mp4 -- decoded only on
    the production ffmpeg path)."""
    from PIL import Image, ImageSequence, UnidentifiedImageError

    try:
        with Image.open(path) as opened:
            frames = [f.convert("RGB") for f in ImageSequence.Iterator(opened)]
    except (UnidentifiedImageError, OSError, ValueError):
        return []
    return frames if len(frames) > 1 else []


def _probe_video_size(path: Path) -> Optional[Tuple[int, int]]:
    """A real clip's (width, height) from ffprobe, or None when ffprobe is
    absent or can't read the file (KI-162)."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return None
    try:
        out = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(path)],
            check=True, capture_output=True, text=True, timeout=30,
        ).stdout
        width, _, height = out.strip().splitlines()[0].partition("x")
        size = (int(width), int(height))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        log.warning("ffprobe could not read the size of %s", Path(path).name)
        return None
    return size if size[0] > 0 and size[1] > 0 else None


def _scale_to_edge(img, edge: int):
    from PIL import Image

    scale = min(1.0, edge / float(max(img.size) or 1))
    if scale < 1.0:
        img = img.resize(
            (max(16, int(img.width * scale)), max(16, int(img.height * scale))),
            Image.LANCZOS,
        )
    return img


def _ken_burns(still, n: int, pan: float):
    """A gentle pan+zoom across `n` frames (the honest 'coming to life' beat)."""
    w, h = still.size
    out = []
    for i in range(n):
        t = i / max(1, n - 1)  # 0..1
        zoom = 1.0 + 0.10 * t
        cw, ch = int(w / zoom), int(h / zoom)
        max_dx = w - cw
        left = int(max_dx * (0.5 + pan * (t - 0.5)))
        left = max(0, min(max_dx, left))
        top = (h - ch) // 2
        from PIL import Image

        out.append(still.crop((left, top, left + cw, top + ch)).resize((w, h), Image.LANCZOS))
    return out


def _prompt_card_frames(prompt: str, width: int, height: int, n: int):
    """A moving prompt-derived gradient card for t2v (no input image). The two
    gradient colors + the drifting highlight are derived from the prompt hash so
    the clip is deterministic and visibly 'about' the prompt."""
    import hashlib

    from PIL import Image, ImageDraw

    digest = hashlib.sha256(prompt.encode("utf-8")).digest()
    c1 = (40 + digest[0] % 120, 40 + digest[1] % 120, 60 + digest[2] % 120)
    c2 = (30 + digest[3] % 90, 30 + digest[4] % 90, 50 + digest[5] % 90)
    text = (prompt.strip() or "text-to-video")[:96]
    frames = []
    for i in range(n):
        t = i / max(1, n - 1)
        img = Image.new("RGB", (width, height), c1)
        draw = ImageDraw.Draw(img)
        for y in range(height):
            f = y / max(1, height - 1)
            draw.line(
                [(0, y), (width, y)],
                fill=(
                    int(c1[0] + (c2[0] - c1[0]) * f),
                    int(c1[1] + (c2[1] - c1[1]) * f),
                    int(c1[2] + (c2[2] - c1[2]) * f),
                ),
            )
        # A drifting highlight bar so there is real motion across the clip.
        bar_x = int((width * 0.15) + (width * 0.6) * t)
        draw.rectangle([bar_x, 0, bar_x + max(8, width // 24), height], fill=(255, 255, 255))
        img = Image.blend(img, Image.new("RGB", (width, height), c2), 0.15)
        draw = ImageDraw.Draw(img)
        # Wrap the prompt text over a few lines.
        words, line, y = text.split(), "", height // 2 - 24
        for word in words:
            trial = f"{line} {word}".strip()
            if len(trial) > max(8, width // 12):
                draw.text((16, y), line, fill=(235, 238, 245))
                y += 18
                line = word
            else:
                line = trial
            if y > height - 40:
                break
        if line and y <= height - 20:
            draw.text((16, y), line, fill=(235, 238, 245))
        draw.text((16, height - 20), "mock text-to-video (Wan2.2 render is Phase 7/8)",
                  fill=(200, 205, 220))
        frames.append(img)
    return frames


def _restyle_frames(frames: list, denoise: float, width: int, height: int):
    """Apply a denoise-scaled restyle tint to the input clip's own frames -- so
    the MOTION is preserved (the honest V2V promise) while the look shifts. A
    higher (bounded) denoise = a stronger restyle."""
    from PIL import Image

    tint = Image.new("RGB", (width, height), (90, 70, 160))  # a cool restyle wash
    out = []
    for f in frames:
        resized = f.resize((width, height), Image.LANCZOS)
        out.append(Image.blend(resized, tint, max(0.05, min(0.6, denoise * 0.6))))
    return out


def _write_animation(frames: list, seconds: float, out_path: Path) -> Tuple[bytes, str, str]:
    """Write `frames` as an animated WebP (GIF fallback). Returns (bytes,
    filename, mime)."""
    if not frames:
        raise RenderError("no frames to write")
    n = len(frames)
    duration_ms = max(1, int(round(1000.0 * seconds / n)))
    buffer = io.BytesIO()
    filename = out_path.with_suffix(".webp").name
    try:
        frames[0].save(
            buffer, format="WEBP", save_all=True, append_images=frames[1:],
            duration=duration_ms, loop=0, method=4, quality=80,
        )
        mime = "image/webp"
    except Exception:  # noqa: BLE001 -- some Pillow builds lack animated WebP; GIF fallback
        log.info("[mock video] animated WebP unavailable -- GIF fallback")
        buffer = io.BytesIO()
        frames[0].save(
            buffer, format="GIF", save_all=True, append_images=frames[1:],
            duration=duration_ms, loop=0, disposal=2,
        )
        filename = out_path.with_suffix(".gif").name
        mime = "image/gif"
    return buffer.getvalue(), filename, mime


def _emit_mock_steps(
    steps: int, on_progress: Optional[ProgressFn], *, node: str = "3"
) -> None:
    """Emit a synthetic start + per-step progress + executed stream so the job's
    step-progress + ETA pipeline runs FOR REAL in the sandbox (the real path gets
    these from the ComfyUI WebSocket). An optional per-step delay lets the demo's
    progress bar + ETA visibly move."""
    if on_progress is None:
        return
    import time

    delay = float(config.VIDEO_STUDIO_MOCK_STEP_DELAY_S)
    on_progress(comfy_driver.ProgressEvent(type="start"))
    steps = max(1, int(steps))
    for i in range(1, steps + 1):
        if delay > 0:
            time.sleep(delay)
        on_progress(comfy_driver.ProgressEvent(
            type="progress", node=node, value=i, max=steps, fraction=i / steps,
        ))
    on_progress(comfy_driver.ProgressEvent(type="executed", node=node))


def _mock_render(
    *, mode: str, prompt: str, width: int, height: int, length: int,
    seconds: float, fps: int, denoise: float, steps: int,
    input_image_path: Optional[Path], input_clip_path: Optional[Path],
    save_dir: Path, on_progress: Optional[ProgressFn],
) -> ClipRender:
    """Build a genuinely-viewable representative clip with Pillow (no engine)."""
    n = max(2, int(config.VIDEO_STUDIO_MOCK_FRAMES))
    edge = int(config.VIDEO_STUDIO_MOCK_EDGE)
    pan = float(config.VIDEO_STUDIO_MOCK_PAN)
    _emit_mock_steps(steps, on_progress)

    if mode == "i2v":
        if input_image_path is None:
            raise RenderError("i2v requires an input image")
        still = _scale_to_edge(_load_still(input_image_path), edge)
        frames = _ken_burns(still, n, pan)
        mw, mh = still.size
    elif mode == "v2v":
        if input_clip_path is None:
            raise RenderError("v2v requires an input clip")
        src = _read_clip_frames(input_clip_path)
        if src:
            src = [_scale_to_edge(f, edge) for f in src]
            base_w, base_h = src[0].size
            # Re-time the input frames to the requested count (preserve motion).
            timed = [src[int(i * (len(src) - 1) / max(1, n - 1))] for i in range(n)]
            frames = _restyle_frames(timed, denoise, base_w, base_h)
            mw, mh = base_w, base_h
        else:  # single image / undecodable multi-frame -> Ken-Burns + restyle
            still = _scale_to_edge(_load_still(input_clip_path), edge)
            kb = _ken_burns(still, n, pan)
            frames = _restyle_frames(kb, denoise, still.size[0], still.size[1])
            mw, mh = still.size
    else:  # t2v
        mw, mh = working_size(edge)  # a square card at the mock edge
        frames = _prompt_card_frames(prompt, mw, mh, n)

    data, filename, mime = _write_animation(
        frames, seconds, save_dir / f"video_{mode}_clip"
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    out_path = save_dir / filename
    out_path.write_bytes(data)
    log.info("[mock video] %s -> %d-frame %s clip (%d bytes, ~%.1fs @ %dfps, %dx%d)",
             mode, n, mime, len(data), seconds, fps, mw, mh)
    return ClipRender(
        data=data, filename=filename, mime=mime, seconds=seconds, fps=fps,
        frames=n, mode=mode, width=mw, height=mh, path=out_path,
    )


# ---------------------------------------------------------------------------
# The public entry point
# ---------------------------------------------------------------------------


def render(
    *,
    mode: str,
    prompt: str,
    negative: str,
    seconds: float,
    edge: int,
    steps: int,
    seed: int,
    denoise: float,
    fps: int,
    input_image_path: Optional[Path] = None,
    input_clip_path: Optional[Path] = None,
    save_dir: Path,
    on_progress: Optional[ProgressFn] = None,
    on_phase: Optional[PhaseFn] = None,
) -> ClipRender:
    """Render one Wan2.2 clip. Dispatches real (the `wan_{mode}.json` recipe via
    the ComfyUI driver) vs mock (a representative Pillow animation). The service
    has already clamped every parameter to the hard caps and acquired the Wan
    base exclusively."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    engine_mode = config.component_mode("comfy")
    fps = int(fps)
    length = config.video_studio_frame_count(seconds, fps)
    seconds = length / float(fps)

    # Working size: fit the input aspect for i2v/v2v; square for t2v.
    src_size = None
    if mode == "i2v" and input_image_path is not None:
        src_size = _load_still(input_image_path).size
    elif mode == "v2v" and input_clip_path is not None:
        frames = _read_clip_frames(input_clip_path)
        if frames:
            src_size = frames[0].size
        else:
            # A real video (mp4/webm/mov): Pillow can't open it, so ask ffprobe.
            # Without its size the render fell back to t2v's square (KI-162).
            src_size = _probe_video_size(input_clip_path)
            if src_size is None:
                try:
                    src_size = _load_still(input_clip_path).size
                except RenderError:
                    src_size = None
    width, height = working_size(edge, src_size)

    if on_phase:
        on_phase(f"Rendering a ~{seconds:.0f}s {mode.upper()} clip on Wan2.2 TI2V-5B…")

    if engine_mode == "mock":
        return _mock_render(
            mode=mode, prompt=prompt, width=width, height=height, length=length,
            seconds=seconds, fps=fps, denoise=denoise, steps=steps,
            input_image_path=input_image_path, input_clip_path=input_clip_path,
            save_dir=save_dir, on_progress=on_progress,
        )
    return _real_render(  # pragma: no cover - real path, Phase 7/8
        mode=mode, positive=prompt, negative=negative, width=width, height=height,
        length=length, steps=steps, seed=seed, denoise=denoise, fps=fps,
        input_image_path=input_image_path, input_clip_path=input_clip_path,
        save_dir=save_dir, on_progress=on_progress,
    )
