"""enhance.py -- Image Studio's one-click Enhance: the model-free steps.

Owner request (2026-12-08): an image enhancer. Enhance runs a fixed chain,
each step optional:

  1. **Fix exposure and colour** (here, CPU): stretch each channel's levels
     between low/high percentiles, pull the white balance part-way toward
     neutral (grey world), correct a too-dark or too-bright midtone with a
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
from typing import List, Optional, Tuple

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


def auto_fix(image: Image.Image) -> Tuple[Image.Image, dict]:
    """Exposure, white balance, contrast and a little saturation, each limited
    so a good photo changes little. Returns the fixed image and what was
    measured/applied (for the job meta and the tests)."""
    rgb, alpha = _split_alpha(image)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    stats: dict = {}

    # Levels: stretch each channel between its 0.5th and 99.5th percentile,
    # blended with the original so an already-full histogram barely moves.
    low = np.percentile(arr, 0.5, axis=(0, 1))
    high = np.percentile(arr, 99.5, axis=(0, 1))
    span = np.maximum(high - low, 0.05)
    stretched = np.clip((arr - low) / span, 0.0, 1.0)
    arr = 0.7 * stretched + 0.3 * arr
    stats["levels_low"] = [round(float(v), 3) for v in low]
    stats["levels_high"] = [round(float(v), 3) for v in high]

    # White balance (grey world), half strength, gains limited to 0.8..1.25.
    means = arr.reshape(-1, 3).mean(axis=0)
    grey = float(means.mean())
    gains = np.clip(grey / np.maximum(means, 1e-3), 0.8, 1.25)
    gains = 1.0 + 0.5 * (gains - 1.0)
    arr = np.clip(arr * gains, 0.0, 1.0)
    stats["wb_gains"] = [round(float(g), 3) for g in gains]

    # Exposure: a gamma that moves the mean luminance toward ~0.46, limited.
    luma = arr @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    mean_luma = float(np.clip(luma.mean(), 1e-3, 0.999))
    target = config.IMAGE_STUDIO_ENHANCE_TARGET_LUMA
    gamma = float(np.clip(np.log(target) / np.log(mean_luma), 0.7, 1.4))
    if abs(gamma - 1.0) > 0.03:
        arr = np.power(arr, gamma)
    stats["mean_luma_before"] = round(mean_luma, 3)
    stats["gamma"] = round(gamma, 3)

    # A gentle S-curve for contrast, and +6% saturation.
    arr = arr + 0.08 * (arr - 0.5) * (1.0 - np.abs(2.0 * arr - 1.0))
    luma = (arr @ np.array([0.299, 0.587, 0.114], dtype=np.float32))[..., None]
    arr = np.clip(luma + 1.06 * (arr - luma), 0.0, 1.0)

    out = Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8), "RGB")
    return _with_alpha(out, alpha), stats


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
