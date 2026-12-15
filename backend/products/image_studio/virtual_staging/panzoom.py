"""panzoom.py -- Virtual Staging's pan-and-zoom clip: the staged photo, moved in code.

The owner's decision M (2026-12-15): "I don't want to use generative AI model
for walk-through video". This replaced the Wan2.2 camera sweep. No model runs
here, in mock and real mode alike: every frame is a window onto the real staged
photo, scaled to the clip's size. Nothing is drawn that the photo doesn't show.

How a frame is made. A preset gives the window's size and place at each moment
(`view_window`), as fractions of the photo and always inside it, so no frame has
a border. `cv2.warpAffine` then samples that window at sub-pixel positions with
bicubic filtering: a slow move that snapped to whole pixels would shake. The
move eases in and out (`ease`), and it is slow enough to watch.

The clip is an H.264 mp4 (`backend/clip_io.py`). On a machine without ffmpeg it
is an animated WebP, smaller and at half the frame rate, and the job's note
says so.

CPU only: no Model Manager lease, no ComfyUI, no VRAM. The Flux models Staging
has loaded stay where they are.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, Iterator, List, Optional, Tuple

from backend import clip_io, config

if TYPE_CHECKING:  # numpy / cv2 / PIL are imported lazily (structure.py precedent)
    import numpy as np

log = logging.getLogger("offline_ai.image_studio.virtual_staging.panzoom")

# The moves the page offers, in its order.
PRESETS: Dict[str, str] = {
    "push_in": "Push in",
    "pan_right": "Pan left to right",
    "pan_left": "Pan right to left",
}

# The WebP fallback (no ffmpeg): Pillow holds every frame in memory and WebP
# encodes slowly, so the clip is smaller and drops every other frame.
WEBP_MAX_EDGE = 960
WEBP_FPS_DIVISOR = 2
WEBP_NOTE = (
    "ffmpeg isn't installed on this machine, so the clip is an animated WebP picture, "
    "smaller and less smooth than the usual mp4. Install ffmpeg to get an mp4."
)

FrameFn = Callable[[int, int], None]


class PanZoomError(ValueError):
    """A bad request (unknown preset) or a photo that can't be read."""


@dataclass(frozen=True)
class PanZoomClip:
    """The finished clip and its shape."""

    path: Path
    mime: str
    preset: str
    seconds: float
    fps: float
    frames: int
    width: int
    height: int
    note: str = ""

    def to_public(self) -> Dict[str, object]:
        return {
            "preset": self.preset, "label": PRESETS[self.preset], "mime": self.mime,
            "seconds": round(self.seconds, 3), "fps": round(self.fps, 3),
            "frames": self.frames, "width": self.width, "height": self.height,
        }


def presets_public() -> List[Dict[str, str]]:
    return [{"id": key, "label": label} for key, label in PRESETS.items()]


def resolve_preset(preset: Optional[str]) -> str:
    key = (preset or "").strip() or config.IMAGE_STUDIO_PANZOOM_DEFAULT_PRESET
    if key not in PRESETS:
        raise PanZoomError(f"unknown camera move '{key}' (choose one of: {', '.join(PRESETS)})")
    return key


def ease(t: float) -> float:
    """Ease in and out: 0 -> 1 with no speed at either end (smoothstep)."""
    t = min(1.0, max(0.0, float(t)))
    return t * t * (3.0 - 2.0 * t)


def view_window(preset: str, t: float) -> Tuple[float, float, float]:
    """(left, top, size) of the window at moment `t` (0..1), as fractions of the
    photo. The window keeps the photo's shape, so one `size` serves both edges;
    `left + size` and `top + size` never pass 1."""
    largest = max(1.0, float(config.IMAGE_STUDIO_PANZOOM_MAX_ZOOM))
    moved = ease(t)
    if preset == "push_in":
        size = 1.0 / (1.0 + (largest - 1.0) * moved)
        return (1.0 - size) / 2.0, (1.0 - size) / 2.0, size
    size = 1.0 / min(largest, max(1.0, float(config.IMAGE_STUDIO_PANZOOM_PAN_ZOOM)))
    room = 1.0 - size
    return room * (moved if preset == "pan_right" else 1.0 - moved), room / 2.0, size


def clip_size(width: int, height: int, *, max_edge: int) -> Tuple[int, int]:
    """The clip's (width, height): the photo's own, its long edge at most
    `max_edge`, both even (H.264 needs that)."""
    scale = min(1.0, max_edge / float(max(width, height)))
    return clip_io.even(width * scale), clip_io.even(height * scale)


def read_photo(data: bytes) -> "np.ndarray":
    """The photo as an upright BGR array."""
    import numpy as np
    from PIL import Image, ImageOps, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(data)) as opened:
            rgb = np.asarray(ImageOps.exif_transpose(opened).convert("RGB"))
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise PanZoomError(f"could not read the staged photo ({exc})") from exc
    return rgb[:, :, ::-1].copy()


def render_frames(
    photo: "np.ndarray", preset: str, size: Tuple[int, int], frames: int,
) -> Iterator["np.ndarray"]:
    """The clip's frames: the preset's window onto `photo`, scaled to `size`."""
    import cv2
    import numpy as np

    out_w, out_h = size
    # A photo much larger than the clip is first reduced to what the closest
    # view needs; sampling it directly would alias.
    largest = max(1.0, float(config.IMAGE_STUDIO_PANZOOM_MAX_ZOOM))
    want = (int(round(out_w * largest)), int(round(out_h * largest)))
    if photo.shape[1] > want[0] and photo.shape[0] > want[1]:
        photo = cv2.resize(photo, want, interpolation=cv2.INTER_AREA)
    src_h, src_w = photo.shape[:2]
    for i in range(frames):
        left, top, part = view_window(preset, i / max(1, frames - 1))
        # Output pixel centres -> photo pixel centres (hence the halves).
        step_x, step_y = part * src_w / out_w, part * src_h / out_h
        matrix = np.array([
            [step_x, 0.0, left * src_w + 0.5 * step_x - 0.5],
            [0.0, step_y, top * src_h + 0.5 * step_y - 0.5],
        ], np.float64)
        yield cv2.warpAffine(
            photo, matrix, (out_w, out_h),
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE,
        )


def make_clip(
    photo_bytes: bytes, preset: str, save_dir: Path, *, on_frame: Optional[FrameFn] = None,
) -> PanZoomClip:
    """Render the pan-and-zoom clip of a staged photo into `save_dir`."""
    preset = resolve_preset(preset)
    photo = read_photo(photo_bytes)
    height, width = photo.shape[:2]
    seconds = max(0.5, float(config.IMAGE_STUDIO_PANZOOM_SECONDS))
    fps = float(max(1, int(config.IMAGE_STUDIO_PANZOOM_FPS)))
    max_edge = int(config.IMAGE_STUDIO_PANZOOM_MAX_EDGE)
    as_mp4 = clip_io.ffmpeg_path() is not None
    if not as_mp4:
        fps, max_edge = max(1.0, fps / WEBP_FPS_DIVISOR), min(max_edge, WEBP_MAX_EDGE)
    frames = max(2, int(round(seconds * fps)))
    size = clip_size(width, height, max_edge=max_edge)

    def counted() -> Iterator["np.ndarray"]:
        for i, frame in enumerate(render_frames(photo, preset, size, frames), start=1):
            yield frame
            if on_frame:
                on_frame(i, frames)

    if as_mp4:
        path, mime = Path(save_dir) / f"staging_{preset}.mp4", "video/mp4"
        with clip_io.Mp4Writer(path, size, fps) as out:
            for frame in counted():
                out.write(frame)
    else:
        path, mime = Path(save_dir) / f"staging_{preset}.webp", "image/webp"
        clip_io.write_webp(counted(), path, fps)
    log.info("pan-and-zoom: '%s', %d frames at %gfps, %dx%d -> %s (%d bytes)", preset, frames,
             fps, size[0], size[1], path.name, path.stat().st_size)
    return PanZoomClip(
        path=path, mime=mime, preset=preset, seconds=frames / fps, fps=fps, frames=frames,
        width=size[0], height=size[1], note="" if as_mp4 else WEBP_NOTE,
    )
