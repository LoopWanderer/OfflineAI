"""render.py -- frames in, clip out: what Video Studio's tools share.

Frame extraction, mp4 assembly and the original audio, with ffmpeg (animated
images are decoded with Pillow, KI-020), plus the clip's MIME type. Face Swap and
Upscale run on these; Style streams its frames through `backend/clip_io.py`.

This was Wan2.2's render path too, until the owner's decisions M and N took Wan
out of the app (2026-12-15).
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple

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
    (mp4/webm) or an `<img>` (animated webp/gif)."""
    return _VIDEO_MIME_BY_EXT.get(Path(filename).suffix.lower(), "video/mp4")


# ---------------------------------------------------------------------------
# ffmpeg frame -> mp4 assembly (real path; deferred to Phase 8 hardware)
# ---------------------------------------------------------------------------


def assemble_frames_to_mp4(
    frame_paths: List[Path], *, fps: int, out_path: Path
) -> Path:  # pragma: no cover - real path, no ffmpeg in the sandbox
    """Mux an ordered list of frame images into an H.264 mp4 at `fps` with
    ffmpeg. OS-agnostic (pathlib + a concat demux list, no shell globbing).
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
