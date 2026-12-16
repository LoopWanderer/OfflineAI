"""enhance.py -- Image Studio's one-click Enhance: the model-free steps.

Owner request (2026-12-08): an image enhancer. Enhance runs a fixed chain,
each step optional:

  1. **Fix exposure and colour** (here, CPU): stretch the levels, all three
     channels alike, take back part of a colour cast, judged by what is nearly
     grey in the picture, correct a too-dark or too-bright midtone with a
     gamma, and add a touch of saturation. Every correction is limited so a
     photo that is already fine is barely changed.
  2. **Denoise** (here, CPU): OpenCV non-local means on colour images.
  3. **Sharpen** (here, CPU): an unsharp mask.
  4. **AI detail** (optional, `service.py`): a FLUX.1-dev img2img pass at a
     low denoise, which re-draws fine texture while keeping the content.
  5. **Face restore** (optional, `service.py`): the Edit mode's GFPGAN recipe.
  6. **Upscale** (`service.py`): the Edit mode's Real-ESRGAN recipe to the
     requested 1x/2x/4x of the ORIGINAL size.

Steps 1-3 are pure numpy/OpenCV/Pillow, so they run for real in the sandbox
and in the tests; steps 4-6 reuse the existing ComfyUI recipes unchanged.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from backend import config

log = logging.getLogger("offline_ai.image_studio.enhance")

DENOISE_LEVELS = ("off", "light", "strong")


@dataclass
class EnhanceOptions:
    """A validated Enhance request (clamped by `build`)."""

    auto_fix: bool = True
    denoise: str = "light"
    sharpen: float = 0.35
    face_restore: bool = False
    face_strength: float = config.IMAGE_STUDIO_EDIT_FACERESTORE_DEFAULT_STRENGTH
    ai_detail: bool = False
    detail_strength: float = config.IMAGE_STUDIO_ENHANCE_DETAIL_DEFAULT
    detail_prompt: str = ""
    scale: int = config.IMAGE_STUDIO_ENHANCE_DEFAULT_SCALE

    @classmethod
    def build(
        cls,
        *,
        auto_fix: bool = True,
        denoise: str = "light",
        sharpen: float = 0.35,
        face_restore: bool = False,
        face_strength: Optional[float] = None,
        ai_detail: bool = False,
        detail_strength: Optional[float] = None,
        detail_prompt: Optional[str] = None,
        scale: int = config.IMAGE_STUDIO_ENHANCE_DEFAULT_SCALE,
    ) -> "EnhanceOptions":
        level = (denoise or "off").strip().lower()
        if level not in DENOISE_LEVELS:
            raise ValueError(f"denoise must be one of {list(DENOISE_LEVELS)}")
        if int(scale) not in (1, 2, 4):
            raise ValueError("scale must be 1, 2 or 4")
        strength = config.IMAGE_STUDIO_ENHANCE_DETAIL_DEFAULT if detail_strength is None else detail_strength
        face = config.IMAGE_STUDIO_EDIT_FACERESTORE_DEFAULT_STRENGTH if face_strength is None else face_strength
        return cls(
            auto_fix=bool(auto_fix),
            denoise=level,
            sharpen=max(0.0, min(1.0, float(sharpen))),
            face_restore=bool(face_restore),
            face_strength=max(0.0, min(1.0, float(face))),
            ai_detail=bool(ai_detail),
            detail_strength=max(
                config.IMAGE_STUDIO_ENHANCE_DETAIL_MIN,
                min(config.IMAGE_STUDIO_ENHANCE_DETAIL_MAX, float(strength)),
            ),
            detail_prompt=(detail_prompt or "").strip(),
            scale=int(scale),
        )

    def to_meta(self) -> dict:
        return {
            "auto_fix": self.auto_fix,
            "denoise": self.denoise,
            "sharpen": round(self.sharpen, 3),
            "face_restore": self.face_restore,
            "face_strength": round(self.face_strength, 3) if self.face_restore else None,
            "ai_detail": self.ai_detail,
            "detail_strength": round(self.detail_strength, 3) if self.ai_detail else None,
            "scale": self.scale,
        }


@dataclass
class LocalResult:
    image: Image.Image
    applied: List[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def load_upright(source) -> Image.Image:
    """Open an upload (path or file object) and apply its EXIF orientation, so
    a phone photo shot in portrait is processed -- and sized -- upright. (The
    ComfyUI steps get the PNG saved after this, which has no EXIF.)"""
    with Image.open(source) as opened:
        opened.load()
        return ImageOps.exif_transpose(opened)


# ---------------------------------------------------------------------------
# Step 1: exposure and colour
# ---------------------------------------------------------------------------


def _split_alpha(image: Image.Image) -> Tuple[Image.Image, Optional[Image.Image]]:
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        return rgba.convert("RGB"), rgba.getchannel("A")
    return image.convert("RGB"), None


def _with_alpha(rgb: Image.Image, alpha: Optional[Image.Image]) -> Image.Image:
    if alpha is None:
        return rgb
    out = rgb.convert("RGBA")
    out.putalpha(alpha.resize(rgb.size))
    return out


@dataclass
class FixParams:
    """The exposure/colour correction measured from one image or a set of
    frames. Measured once and applied to every frame of a clip, the
    correction cannot flicker from frame to frame."""

    low: float
    high: float
    stretch: float  # 0 to 0.7: how much of the stretched picture is mixed in
    gains: np.ndarray
    gamma: float
    mean_luma: float

    def to_stats(self) -> dict:
        return {
            "levels_low": round(self.low, 3),
            "levels_high": round(self.high, 3),
            "wb_gains": [round(float(g), 3) for g in self.gains],
            "mean_luma_before": round(self.mean_luma, 3),
            "gamma": round(self.gamma, 3),
        }


_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


_TOO_BRIGHT = 0.8  # the mean brightness of a picture that is too bright as a whole


def _levels(arr: np.ndarray, low: float, high: float, stretch: float) -> np.ndarray:
    return arr + stretch * (np.clip((arr - low) / max(high - low, 1e-3), 0.0, 1.0) - arr)


def measure_fix(images: Sequence[Image.Image]) -> FixParams:
    """Measure levels, white balance and exposure over `images` together.

    KI-193: each channel used to be stretched on its own, so a picture without pure
    white got a tint; the white balance took a picture's colours for a cast; and every
    bright picture was darkened toward one mean brightness, a white kitchen as well."""
    pixels = np.concatenate([
        (np.asarray(_split_alpha(img)[0], dtype=np.float32) / 255.0).reshape(-1, 3)
        for img in images
    ])
    # Levels: one stretch for all channels, mixed 70/30 with the original. A picture with
    # a very narrow range (a flat wall, fog, a solid test frame) is left alone: stretching
    # it would only amplify noise.
    low = float(np.percentile(pixels, 0.5, axis=0).min())
    high = float(np.percentile(pixels, 99.5, axis=0).max())
    stretch = 0.7 * float(np.clip((high - low - 0.05) / 0.10, 0.0, 1.0))
    # A bright picture without black in it isn't faded when it has its white.
    low = min(low, 0.12 + (1.0 - high))
    # Black borders and white backgrounds don't count for how bright a picture is.
    luma = pixels @ _LUMA
    counts = (luma > 0.02) & (luma < 0.98)
    if counts.mean() < 0.05:
        counts[:] = True
    levelled = _levels(pixels, low, high, stretch)
    # The stretch may not make a bright picture too bright: the gamma would take that
    # back and darken the rest with it.
    before, after = float(luma[counts].mean()), float((levelled[counts] @ _LUMA).mean())
    if after > max(before, _TOO_BRIGHT):
        stretch *= (max(before, _TOO_BRIGHT) - before) / (after - before)
        levelled = _levels(pixels, low, high, stretch)
    # White balance: what is nearly grey should be grey. Colourful things (wood, grass,
    # skin) say nothing about the light. Half strength, gains limited to 0.8..1.25, and
    # less when there is little grey to go by.
    top, bottom = levelled.max(axis=1), levelled.min(axis=1)
    greyish = np.clip((0.45 - (top - bottom) / np.maximum(top, 1e-3)) / 0.25, 0.0, 1.0)
    greyish[(top < 0.15) | (bottom > 0.98)] = 0.0
    means = (greyish[:, None] * levelled).sum(axis=0) / max(float(greyish.sum()), 1e-3)
    gains = np.clip(float(means.mean()) / np.maximum(means, 1e-3), 0.8, 1.25)
    gains = 1.0 + 0.5 * min(1.0, float(greyish.mean()) / 0.1) * (gains - 1.0)
    # Exposure: a gamma, limited, for a picture that is too dark or too bright as a whole.
    mean_luma = float(np.clip((np.clip(levelled[counts] * gains, 0.0, 1.0) @ _LUMA).mean(), 1e-3, 0.999))
    wanted = float(np.clip(mean_luma, config.IMAGE_STUDIO_ENHANCE_TARGET_LUMA, _TOO_BRIGHT))
    gamma = float(np.clip(np.log(wanted) / np.log(mean_luma), 0.7, 1.2))
    return FixParams(low=low, high=high, stretch=stretch, gains=gains, gamma=gamma, mean_luma=mean_luma)


def apply_fix(image: Image.Image, params: FixParams) -> Image.Image:
    rgb, alpha = _split_alpha(image)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    arr = np.clip(_levels(arr, params.low, params.high, params.stretch) * params.gains, 0.0, 1.0)
    if abs(params.gamma - 1.0) > 0.03:
        arr = np.power(arr, params.gamma)
    # A gentle S-curve for contrast, and +6% saturation.
    arr = arr + 0.08 * (arr - 0.5) * (1.0 - np.abs(2.0 * arr - 1.0))
    luma = (arr @ _LUMA)[..., None]
    arr = np.clip(luma + 1.06 * (arr - luma), 0.0, 1.0)
    out = Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8), "RGB")
    return _with_alpha(out, alpha)


def auto_fix(image: Image.Image) -> Tuple[Image.Image, dict]:
    """Exposure, white balance, contrast and a little saturation, each limited
    so a good photo changes little. Returns the fixed image and what was
    measured/applied (for the job meta and the tests)."""
    params = measure_fix([image])
    return apply_fix(image, params), params.to_stats()


# ---------------------------------------------------------------------------
# Steps 2 and 3: denoise and sharpen
# ---------------------------------------------------------------------------


def denoise(image: Image.Image, level: str) -> Image.Image:
    if level == "off":
        return image
    strength = config.IMAGE_STUDIO_ENHANCE_DENOISE_H[level]
    rgb, alpha = _split_alpha(image)
    try:
        import cv2

        bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
        cleaned = cv2.fastNlMeansDenoisingColored(bgr, None, strength, strength, 7, 21)
        out = Image.fromarray(cv2.cvtColor(cleaned, cv2.COLOR_BGR2RGB))
    except ImportError:  # pragma: no cover -- opencv is a hard requirement
        out = rgb.filter(ImageFilter.MedianFilter(3))
    return _with_alpha(out, alpha)


def sharpen(image: Image.Image, amount: float) -> Image.Image:
    if amount <= 0:
        return image
    rgb, alpha = _split_alpha(image)
    out = rgb.filter(
        ImageFilter.UnsharpMask(radius=1.6, percent=int(40 + 160 * amount), threshold=2)
    )
    return _with_alpha(out, alpha)


def run_local_steps(image: Image.Image, options: EnhanceOptions) -> LocalResult:
    """Steps 1-3 on the CPU. Very large inputs are first shrunk to
    `IMAGE_STUDIO_ENHANCE_MAX_INPUT_EDGE` (the upscale step brings the size
    back up to the requested multiple of the ORIGINAL)."""
    applied: List[str] = []
    stats: dict = {}
    current = image
    longest = max(current.size)
    limit = config.IMAGE_STUDIO_ENHANCE_MAX_INPUT_EDGE
    if longest > limit:
        ratio = limit / float(longest)
        current = current.resize(
            (max(1, int(current.width * ratio)), max(1, int(current.height * ratio))),
            Image.LANCZOS,
        )
        applied.append(f"shrunk to {current.width}x{current.height} for processing")
    if options.auto_fix:
        current, stats = auto_fix(current)
        applied.append("exposure and colour")
    if options.denoise != "off":
        current = denoise(current, options.denoise)
        applied.append(f"denoise ({options.denoise})")
    if options.sharpen > 0:
        current = sharpen(current, options.sharpen)
        applied.append("sharpen")
    return LocalResult(image=current, applied=applied, stats=stats)


def upscale_target(original: Tuple[int, int], scale: int) -> Tuple[int, int]:
    """The final size: `scale` x the ORIGINAL upload, its long edge capped at
    `IMAGE_STUDIO_EDIT_UPSCALE_MAX_EDGE` -- but never below the size the CPU
    steps worked at, so Enhance never hands back a photo smaller than it was
    (only inputs above `IMAGE_STUDIO_ENHANCE_MAX_INPUT_EDGE` come back at that
    edge)."""
    width, height = original[0] * scale, original[1] * scale
    worked_at = min(max(original), config.IMAGE_STUDIO_ENHANCE_MAX_INPUT_EDGE)
    cap = max(config.IMAGE_STUDIO_EDIT_UPSCALE_MAX_EDGE, worked_at)
    longest = max(width, height)
    if longest > cap:
        ratio = cap / float(longest)
        width, height = max(1, int(width * ratio)), max(1, int(height * ratio))
    return width, height


def esrgan_factor(current: Tuple[int, int], target: Tuple[int, int]) -> int:
    """Which Real-ESRGAN model (2x or 4x) reaches `target` from `current`
    without a lossy enlargement afterwards (0 = no model upscale needed)."""
    ratio = max(target[0] / max(1, current[0]), target[1] / max(1, current[1]))
    if ratio <= 1.0:
        return 0
    return 2 if ratio <= 2.0 else 4


# ---------------------------------------------------------------------------
# Video frames (Video Studio's Upscale "Enhance" option, 2026-12-08)
# ---------------------------------------------------------------------------


@dataclass
class FrameOptions:
    """The CPU part of Enhance for a clip (face restore is a model step the
    video service runs per frame)."""

    auto_fix: bool = True
    denoise: str = "light"
    sharpen: float = 0.3

    @classmethod
    def build(cls, *, auto_fix: bool = True, denoise: str = "light", sharpen: float = 0.3) -> "FrameOptions":
        level = (denoise or "off").strip().lower()
        if level not in DENOISE_LEVELS:
            raise ValueError(f"denoise must be one of {list(DENOISE_LEVELS)}")
        return cls(auto_fix=bool(auto_fix), denoise=level, sharpen=max(0.0, min(1.0, float(sharpen))))

    @property
    def active(self) -> bool:
        return self.auto_fix or self.denoise != "off" or self.sharpen > 0


def _sample_for_measure(frames: Sequence[Image.Image]) -> List[Image.Image]:
    count = max(1, config.VIDEO_STUDIO_ENHANCE_MEASURE_FRAMES)
    step = max(1, len(frames) // count)
    picked = list(frames[::step])[:count]
    edge = 480
    small = []
    for frame in picked:
        ratio = min(1.0, edge / float(max(frame.size)))
        small.append(frame if ratio >= 1.0 else frame.resize(
            (max(1, int(frame.width * ratio)), max(1, int(frame.height * ratio))), Image.BILINEAR))
    return small


def _temporal_denoise(frames: List[Image.Image], level: str, on_frame: Optional[Callable[[int, int], None]]) -> List[Image.Image]:
    """OpenCV's multi-frame non-local means: each frame is cleaned using its
    neighbours too, so the noise is removed without crawling from frame to
    frame. The window is mirrored at the clip's ends."""
    import cv2

    strength = config.IMAGE_STUDIO_ENHANCE_DENOISE_H[level]
    window = max(1, config.VIDEO_STUDIO_ENHANCE_TEMPORAL_WINDOW) | 1  # odd
    total = len(frames)
    if total < window or window == 1:
        out = [denoise(f, level) for f in frames]
        if on_frame:
            for i in range(total):
                on_frame(i + 1, total)
        return out
    bgr = [cv2.cvtColor(np.asarray(f.convert("RGB")), cv2.COLOR_RGB2BGR) for f in frames]
    half = window // 2
    out = []
    for i in range(total):
        idx = []
        for k in range(i - half, i + half + 1):
            j = -k if k < 0 else (2 * (total - 1) - k if k >= total else k)
            idx.append(j)
        cleaned = cv2.fastNlMeansDenoisingColoredMulti(
            [bgr[j] for j in idx], half, window, None, strength, strength, 7, 21
        )
        out.append(Image.fromarray(cv2.cvtColor(cleaned, cv2.COLOR_BGR2RGB)))
        if on_frame:
            on_frame(i + 1, total)
    return out


def enhance_frames(
    frames: List[Image.Image],
    options: FrameOptions,
    on_frame: Optional[Callable[[int, int], None]] = None,
) -> Tuple[List[Image.Image], List[str], dict]:
    """Enhance a clip's frames on the CPU: ONE exposure/colour correction
    measured over sample frames and applied to all (no flicker), temporal
    denoise, then sharpen. Returns (frames, applied steps, stats)."""
    applied: List[str] = []
    stats: dict = {}
    out = [f.convert("RGB") for f in frames]
    if not out:
        return out, applied, stats
    if options.auto_fix:
        params = measure_fix(_sample_for_measure(out))
        out = [apply_fix(f, params) for f in out]
        stats = params.to_stats()
        applied.append("exposure and colour (one correction for the whole clip)")
    if options.denoise != "off":
        out = _temporal_denoise(out, options.denoise, on_frame)
        applied.append(f"denoise ({options.denoise}, using neighbouring frames)")
    if options.sharpen > 0:
        out = [sharpen(f, options.sharpen) for f in out]
        applied.append("sharpen")
    return out, applied, stats

