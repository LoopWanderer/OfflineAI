"""render.py -- frames in, clip out: what Video Studio's tools share.

Frame extraction, mp4 assembly and the original audio, with ffmpeg (animated
images are decoded with Pillow, KI-020), plus the clip's MIME type. Face Swap and
Upscale run on these; Style streams its frames through `backend/clip_io.py`.

This was Wan2.2's render path too, until the owner's decisions M and N took Wan
out of the app (2026-12-15).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple

from backend import clip_io, job_context

log = logging.getLogger("offline_ai.video_studio.render")

_VIDEO_MIME_BY_EXT = {
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".gif": "image/gif",
    ".webp": "image/webp",
}


class RenderError(RuntimeError):
    """Base class for everything this module raises."""


class FfmpegMissingError(RenderError):
    """ffmpeg is needed for this step but is not on PATH."""


def _run_ffmpeg(args: List[str], *, what: str) -> None:
    """`clip_io.run_ffmpeg`, with this module's errors (the text is for the user)."""
    try:
        clip_io.run_ffmpeg(args, what=what)
    except clip_io.FfmpegMissingError as exc:
        raise FfmpegMissingError(
            "ffmpeg is needed for this video, and it was not found on this computer."
        ) from exc
    except clip_io.ClipError as exc:
        raise RenderError(str(exc)) from exc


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
    (mp4/webm) or an `<img>` (animated webp/gif)."""
    return _VIDEO_MIME_BY_EXT.get(Path(filename).suffix.lower(), "video/mp4")


def read_animation(path: Path, *, default_fps: float) -> Tuple[list, float]:
    """An animated image's frames (RGB) and its frame rate: the average, so frames
    shown for different times still add up to the clip's length (KI-093). ([], 0.0)
    for a single image or a file Pillow can't open, such as a real video."""
    from PIL import Image, ImageSequence, UnidentifiedImageError

    frames, length_ms = [], 0.0
    try:
        with Image.open(path) as opened:
            for frame in ImageSequence.Iterator(opened):
                frames.append(frame.convert("RGB"))
                # Only known once the frame is decoded: WebP has none before that.
                length_ms += float(opened.info.get("duration") or 0)
    except (UnidentifiedImageError, OSError, ValueError):
        return [], 0.0
    if len(frames) <= 1:
        return [], 0.0
    return frames, (1000.0 * len(frames) / length_ms if length_ms else default_fps)


def animation_to_mp4(
    path: Path, out_path: Path, *, fps: float, max_frames: int
) -> Tuple[int, int]:
    """An animated (or still) image as an mp4 of its first `max_frames` frames, for a
    reader that takes only video files. Returns the mp4's size: the picture's,
    less a last odd row or column."""
    import numpy as np
    from PIL import Image, ImageSequence, UnidentifiedImageError

    try:
        with Image.open(path) as opened:
            width, height = (clip_io.even(side - side % 2) for side in opened.size)
            with clip_io.Mp4Writer(out_path, (width, height), fps) as out:
                for i, frame in enumerate(ImageSequence.Iterator(opened)):
                    if i >= max(1, int(max_frames)):
                        break
                    rgb = np.asarray(frame.convert("RGB"))
                    out.write(np.ascontiguousarray(rgb[:height, :width, ::-1]))
    except clip_io.FfmpegMissingError as exc:
        raise FfmpegMissingError(
            "ffmpeg is needed for this clip, and it was not found on this computer."
        ) from exc
    except (clip_io.ClipError, UnidentifiedImageError, OSError, ValueError) as exc:
        raise RenderError(f"this clip could not be read ({exc})") from exc
    return width, height


# ---------------------------------------------------------------------------
# Frames <-> mp4 with ffmpeg
# ---------------------------------------------------------------------------


def assemble_frames_to_mp4(
    frame_paths: List[Path], *, fps: float, out_path: Path
) -> Path:
    """Mux an ordered list of frame images into an H.264 mp4 at exactly `fps`: 29.97
    stays 29.97, or the sound drifts away from the picture (KI-021). Raises
    `FfmpegMissingError` if ffmpeg is absent."""
    if not frame_paths:
        raise RenderError("assemble_frames_to_mp4: no frames to assemble")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # A concat-demuxer list avoids relying on zero-padded sequential names. `-r`
    # before it times the frames: the list's own durations round to 25 fps ticks.
    list_file = out_path.with_suffix(".frames.txt")
    list_file.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in frame_paths), encoding="utf-8")
    log.info("assembling %d frame(s) into %s at %.3ffps via ffmpeg",
             len(frame_paths), out_path.name, fps)
    _run_ffmpeg([
        "-y", "-r", f"{max(1.0, float(fps)):.6f}", "-f", "concat", "-safe", "0",
        "-i", str(list_file),
        "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2",  # yuv420p takes even sizes only
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path),
    ], what="Putting the clip together")
    return out_path


def extract_frames(
    clip_path: Path, frames_dir: Path, *, max_frames: int, out_ext: str = "png",
    scale_to: Optional[Tuple[int, int]] = None, constant_fps: Optional[float] = None,
) -> List[Path]:
    """Extract up to `max_frames` frames from `clip_path` into `frames_dir` as
    sequentially numbered images (`frame_000001.png`, ...) at the clip's SOURCE
    frame rate: every decoded frame is kept up to the cap. `constant_fps` is for a
    clip whose frames come at varying times (`clip_io.is_uneven`): it makes them
    evenly spaced, so the clip put back together keeps its timing (KI-021).
    `scale_to`, if given, downscales each frame to that exact (width, height).
    Raises `FfmpegMissingError` if ffmpeg is absent. Animated images
    (GIF/WebP/APNG) are decoded with Pillow instead, since ffmpeg can't decode
    animated WebP (KI-020)."""
    if is_animated_image_format(clip_path):
        return _extract_animation_frames(
            clip_path, frames_dir, max_frames=max_frames, out_ext=out_ext,
            scale_to=scale_to,
        )
    frames_dir.mkdir(parents=True, exist_ok=True)
    filters = [clip_io.even_rate(constant_fps)] if constant_fps else []
    if scale_to is not None:
        filters.append(f"scale={int(scale_to[0])}:{int(scale_to[1])}")
    args = ["-y", "-i", str(clip_path)]
    if filters:
        args += ["-vf", ",".join(filters)]
    args += ["-vframes", str(max(1, int(max_frames))), "-vsync", "0",
             str(frames_dir / f"frame_%06d.{out_ext}")]
    log.info("extracting up to %d frame(s) from %s via ffmpeg%s", max_frames, clip_path.name,
             f" (scaled to {scale_to[0]}x{scale_to[1]})" if scale_to else "")
    _run_ffmpeg(args, what="Reading the clip")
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
            job_context.check_cancelled()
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
) -> Path:
    """Remux the ORIGINAL audio track from `source_with_audio` onto the silent
    `video_path` with ffmpeg -- the "original audio muxed back in" step shared
    by every video_studio flow that reassembles frames outside ComfyUI. The clip
    stays as long as its pictures: longer sound is cut there. Raises
    `FfmpegMissingError` if ffmpeg is absent."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Not `-shortest`: with a copied picture it ends the sound 0.1 s early (KI-194).
    shape = clip_io.probe_video(video_path)
    length = ["-t", f"{shape.seconds:.6f}"] if shape is not None else ["-shortest"]
    log.info("remuxing the source audio onto %s via ffmpeg", out_path.name)
    _run_ffmpeg([
        "-y", "-i", str(video_path), "-i", str(source_with_audio),
        "-c:v", "copy", "-map", "0:v:0", "-map", "1:a:0?",
        *length, str(out_path),
    ], what="Adding the sound back")
    return out_path
