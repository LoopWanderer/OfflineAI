"""lookaround.py -- Virtual Staging's Street-View-style look-around (2026-12-08).

Owner request: "add a 2D staged-house looking-around feature like Google Maps'
Street View ... made of 2D images, but the user feels it as 3D". Street View is
a set of 360-degree photos (equirectangular panoramas) shown on the inside of a
sphere, with arrows that jump between them. This module builds ONE such 360
image per room; the page links rooms with arrows (`frontend/js/
lookaround_viewer.js`), and the tour can be exported as one offline HTML file.

A room's 360 comes from either source the owner chose:

* **one photo** -- the photo (staged or not) is projected onto the 360 canvas
  at its field of view, and FLUX.1-Fill paints everything the camera did not
  see. Those walls are INVENTED: they match the style, not the real room.
* **a panorama** -- a phone panorama (a cylindrical strip covering up to 360
  degrees) is mapped onto the canvas and Fill adds the ceiling, the floor and
  any missing angle. A 2:1 image covering 360 degrees (a 360 camera) is used
  as it is.

The maths here is pure numpy/OpenCV (runs for real in the sandbox and the
tests); `service.py` runs the model steps (Fill, optional staging, Real-ESRGAN)
and pastes the real pixels back at full resolution at the end, so the part of
the room that was actually photographed stays sharp.

Conventions: an equirectangular image of width W and height H = W/2 maps
column u to longitude lon = (u + 0.5)/W * 360 - 180 degrees (0 = straight
ahead, the centre of the source) and row v to latitude lat = 90 - (v + 0.5)/H
* 180 (positive = up). The viewer uses the same convention for its arrows.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

from backend import config

KINDS = ("photo", "panorama", "equirect")


# The page says the same (KI-230).
STAGE_A_PHOTO = "A panorama can't be staged. Stage a normal photo of the room first, then make the tour from it."


class LookAroundError(ValueError):
    """A request the look-around cannot build from (bad numbers, a tiny image)."""


# ---------------------------------------------------------------------------
# Deciding what the upload is
# ---------------------------------------------------------------------------


def detect_kind(size: Tuple[int, int], requested: str = "auto") -> str:
    """`photo`, `panorama` (a phone strip) or `equirect` (a full 2:1 360 image).
    `requested` "photo"/"panorama" wins; "auto" decides from the aspect ratio."""
    width, height = size
    aspect = width / float(max(1, height))
    if requested == "photo":
        return "photo"
    if requested in ("panorama", "auto"):
        if abs(aspect - 2.0) <= config.IMAGE_STUDIO_LOOKAROUND_EQUIRECT_ASPECT_TOLERANCE:
            return "equirect"
        if requested == "panorama" or aspect >= config.IMAGE_STUDIO_LOOKAROUND_PANORAMA_MIN_ASPECT:
            return "panorama"
        return "photo"
    raise LookAroundError(f"unknown source kind '{requested}' (use auto, photo or panorama)")


def photo_hfov(size: Tuple[int, int], lens_mm: float) -> float:
    """Horizontal field of view (degrees) of a photo taken with a lens of
    `lens_mm` (35 mm-equivalent, the number phones report: about 26 for the
    main camera, 13 for the 0.5x ultra-wide). The 35 mm equivalent is defined
    on the diagonal (43.27 mm), so this holds for any aspect and for portrait
    photos."""
    width, height = size
    if not 8.0 <= lens_mm <= 300.0:
        raise LookAroundError("lens must be between 8 and 300 mm (35 mm-equivalent)")
    focal_px = (lens_mm / 21.633) * (math.hypot(width, height) / 2.0)
    return math.degrees(2.0 * math.atan((width / 2.0) / focal_px))


def exif_lens_mm(image: Image.Image) -> Optional[float]:
    """The 35 mm-equivalent focal length a camera wrote into the EXIF, if any."""
    try:
        value = image.getexif().get_ifd(0x8769).get(0xA405)
    except Exception:  # noqa: BLE001 -- unreadable EXIF is simply absent
        return None
    try:
        lens = float(value)
    except (TypeError, ValueError):
        return None
    return lens if 8.0 <= lens <= 300.0 else None


def guess_coverage(size: Tuple[int, int]) -> float:
    """How many degrees a phone panorama goes around, from its aspect ratio.

    A phone held upright sees about `IMAGE_STUDIO_LOOKAROUND_PANO_VFOV_DEG`
    vertically; a cylindrical strip of that height covering C radians has
    width/height = C / (2 tan(vfov/2)). Rounded to 10 degrees, kept in
    [90, 360]."""
    width, height = size
    vfov = math.radians(config.IMAGE_STUDIO_LOOKAROUND_PANO_VFOV_DEG)
    coverage = math.degrees((width / float(max(1, height))) * 2.0 * math.tan(vfov / 2.0))
    return float(max(90.0, min(360.0, round(coverage / 10.0) * 10.0)))


def ends_meet(pano: Image.Image) -> bool:
    """Whether the left and the right end of a strip show the same spot, so that
    it goes all the way round. `guess_coverage` is too coarse to tell: it read
    350 degrees for a full circle, and the missing 10 became a dark doorway
    (KI-229)."""
    small = pano.convert("RGB").resize((max(64, round(64 * pano.width / pano.height)), 64), Image.BOX)
    arr = np.asarray(small, dtype=np.float32)
    return float(np.abs(arr[:, 0] - arr[:, -1]).mean()) <= config.IMAGE_STUDIO_LOOKAROUND_ENDS_MEET_MAX_DIFF


# ---------------------------------------------------------------------------
# Projection onto the equirectangular canvas
# ---------------------------------------------------------------------------


def equirect_size(width: int) -> Tuple[int, int]:
    """A 2:1 canvas, both edges multiples of 16 (Flux latents are /16)."""
    width = max(64, (int(width) // 32) * 32)
    return width, width // 2


def _lonlat_grid(size: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    width, height = size
    lon = ((np.arange(width, dtype=np.float32) + 0.5) / width) * (2 * np.pi) - np.pi
    lat = (np.pi / 2) - ((np.arange(height, dtype=np.float32) + 0.5) / height) * np.pi
    return np.meshgrid(lon, lat)


def _remap(source: Image.Image, map_x: np.ndarray, map_y: np.ndarray) -> Tuple[Image.Image, np.ndarray]:
    """Sample `source` at (map_x, map_y); returns the canvas and the boolean
    mask of pixels that came from the source."""
    import cv2

    arr = np.asarray(source.convert("RGB"))
    height, width = arr.shape[:2]
    known = (map_x >= 0) & (map_x <= width - 1) & (map_y >= 0) & (map_y <= height - 1)
    xs = np.where(known, map_x, -1).astype(np.float32)
    ys = np.where(known, map_y, -1).astype(np.float32)
    canvas = cv2.remap(arr, xs, ys, interpolation=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=(127, 127, 127))
    return Image.fromarray(canvas, "RGB"), known


def project_photo(photo: Image.Image, size: Tuple[int, int], hfov_deg: float) -> Tuple[Image.Image, np.ndarray]:
    """A normal (pinhole) photo with horizontal field of view `hfov_deg`,
    looking straight ahead at lon 0, lat 0."""
    if not 20.0 <= hfov_deg <= 150.0:
        raise LookAroundError("field of view must be between 20 and 150 degrees")
    lon, lat = _lonlat_grid(size)
    dx = np.cos(lat) * np.sin(lon)
    dy = np.sin(lat)
    dz = np.cos(lat) * np.cos(lon)
    focal = (photo.width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    ahead = dz > 1e-6
    safe_z = np.where(ahead, dz, 1.0)
    map_x = np.where(ahead, photo.width / 2.0 + focal * dx / safe_z - 0.5, -1.0)
    map_y = np.where(ahead, photo.height / 2.0 - focal * dy / safe_z - 0.5, -1.0)
    return _remap(photo, map_x.astype(np.float32), map_y.astype(np.float32))


def project_panorama(pano: Image.Image, size: Tuple[int, int], coverage_deg: float) -> Tuple[Image.Image, np.ndarray]:
    """A phone panorama: a cylindrical strip covering `coverage_deg`
    horizontally, centred on lon 0. Its vertical extent follows from its
    height (same pixels per radian as horizontally)."""
    if not 30.0 <= coverage_deg <= 360.0:
        raise LookAroundError("panorama coverage must be between 30 and 360 degrees")
    lon, lat = _lonlat_grid(size)
    per_radian = pano.width / math.radians(coverage_deg)
    half = math.radians(coverage_deg) / 2.0
    inside = np.abs(lon) <= half
    # Keep away from tan()'s poles; a phone strip never reaches them anyway.
    safe_lat = np.clip(lat, -1.45, 1.45)
    map_x = np.where(inside, pano.width / 2.0 + per_radian * lon - 0.5, -1.0)
    map_y = np.where(inside, pano.height / 2.0 - per_radian * np.tan(safe_lat) - 0.5, -1.0)
    return _remap(pano, map_x.astype(np.float32), map_y.astype(np.float32))


def project_equirect(image: Image.Image, size: Tuple[int, int]) -> Tuple[Image.Image, np.ndarray]:
    """A full 2:1 360 image: just resized; every pixel is known."""
    return image.convert("RGB").resize(size, Image.LANCZOS), np.ones((size[1], size[0]), dtype=bool)


def project(source: Image.Image, kind: str, size: Tuple[int, int], *, fov: float, coverage: float):
    if kind == "photo":
        return project_photo(source, size, fov)
    if kind == "panorama":
        return project_panorama(source, size, coverage)
    if kind == "equirect":
        return project_equirect(source, size)
    raise LookAroundError(f"unknown source kind '{kind}'")


# ---------------------------------------------------------------------------
# Masks for the Fill passes, the seam, and the paste-back
# ---------------------------------------------------------------------------


def fill_mask(known: np.ndarray) -> Image.Image:
    """White = paint. The unknown area grown a few pixels into the known one,
    so Fill blends across the boundary instead of leaving a hard edge."""
    import cv2

    grow = max(1, int(round(known.shape[1] * config.IMAGE_STUDIO_LOOKAROUND_MASK_GROW_FRACTION)))
    unknown = (~known).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
    return Image.fromarray(cv2.dilate(unknown, kernel), "L")


def unknown_fraction(known: np.ndarray) -> float:
    return float(1.0 - known.mean())


def roll_half(image: Image.Image) -> Image.Image:
    """Turn the panorama around by 180 degrees (the left/right seam moves to
    the middle, where Fill can paint across it). Applying it twice is a no-op."""
    arr = np.asarray(image)
    return Image.fromarray(np.roll(arr, arr.shape[1] // 2, axis=1))


def seam_mask(size: Tuple[int, int]) -> Image.Image:
    """Vertical band in the middle of a rolled panorama: white at the seam,
    fading to black on both sides, so the new part has no edge (KI-229)."""
    width, height = size
    half = max(8.0, width * config.IMAGE_STUDIO_LOOKAROUND_SEAM_BAND_FRACTION / 2.0)
    fade = max(1.0, width * config.IMAGE_STUDIO_LOOKAROUND_SEAM_FEATHER_FRACTION)
    from_seam = np.abs(np.arange(width) + 0.5 - width / 2.0)
    level = np.clip((half - from_seam) / fade, 0.0, 1.0)
    level = level * level * (3.0 - 2.0 * level)
    return Image.fromarray(np.tile((level * 255.0).round().astype(np.uint8), (height, 1)), "L")


def paste_back(base: Image.Image, real: Image.Image, known: np.ndarray) -> Image.Image:
    """Blend the real (projected, full-resolution) pixels over the AI result
    inside the known area, with a soft edge pulled slightly inwards."""
    import cv2

    width = base.width
    shrink = max(1, int(width * config.IMAGE_STUDIO_LOOKAROUND_PASTE_SHRINK_FRACTION))
    soft = max(1, int(width * config.IMAGE_STUDIO_LOOKAROUND_PASTE_FEATHER_FRACTION))
    mask = known.astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * shrink + 1, 2 * shrink + 1))
    mask = cv2.erode(mask, kernel)
    alpha = Image.fromarray(mask, "L").filter(ImageFilter.GaussianBlur(soft))
    return Image.composite(real.convert("RGB"), base.convert("RGB"), alpha)


# ---------------------------------------------------------------------------
# The request plan
# ---------------------------------------------------------------------------


@dataclass
class LookAroundPlan:
    kind: str
    fov: float                      # horizontal field of view of a photo, degrees
    lens_mm: float
    coverage: float
    stage: str                      # "none" | "furnish" | "restyle"
    work_size: Tuple[int, int]
    output_size: Tuple[int, int]
    seed: int
    notes: list = field(default_factory=list)
    description: str = ""           # the user's own words for the invented parts
    staged_prompt: Optional[str] = None
    colours: str = ""               # read from the photo (`room_colours.py`)

    @property
    def prompt(self) -> str:
        return fill_prompt(self.description, self.staged_prompt, self.colours)

    @property
    def needs_seam_pass(self) -> bool:
        # A 360 camera image has no seam, and the ends of a strip that goes all
        # the way round are real and meet (KI-229). Anything else was painted there.
        return self.kind == "photo" or (self.kind == "panorama" and self.coverage < 360)

    def to_meta(self) -> dict:
        return {
            "kind": self.kind,
            "fov": round(self.fov, 1) if self.kind == "photo" else None,
            "lens_mm": round(self.lens_mm, 1) if self.kind == "photo" else None,
            "coverage": round(self.coverage, 1) if self.kind == "panorama" else None,
            "stage": self.stage,
            "prompt": self.prompt,
            "work_size": list(self.work_size),
            "output_size": list(self.output_size),
            "invented_walls": self.kind == "photo",
            "notes": list(self.notes),
        }


def fill_prompt(description: str, staged_prompt: Optional[str], colours: str = "") -> str:
    """What Fill paints in the unseen parts: the user's description, else the
    staging prompt (style, room, palette), else a neutral room, these two with the
    colours read from the photo; always framed as one continuous 360 room so the
    new walls continue the photographed ones."""
    base = (description or "").strip()
    if not base:
        base = (staged_prompt or "").strip() or config.IMAGE_STUDIO_LOOKAROUND_DEFAULT_PROMPT
        base = f"{base}, {colours}" if colours else base
    return f"{base}, {config.IMAGE_STUDIO_LOOKAROUND_PROMPT_SUFFIX}"


def build_plan(
    *,
    size: Tuple[int, int],
    kind: str = "auto",
    lens_mm: Optional[float] = None,
    exif_lens: Optional[float] = None,
    coverage: Optional[float] = None,
    ends_match: bool = False,
    stage: str = "none",
    description: str = "",
    staged_prompt: Optional[str] = None,
    seed: Optional[int] = None,
) -> LookAroundPlan:
    if min(size) < config.IMAGE_STUDIO_LOOKAROUND_MIN_EDGE:
        raise LookAroundError(
            f"the image is too small for a 360 view (at least "
            f"{config.IMAGE_STUDIO_LOOKAROUND_MIN_EDGE} px on each side)"
        )
    if stage not in ("none", "furnish", "restyle"):
        raise LookAroundError("stage must be none, furnish or restyle")
    resolved = detect_kind(size, kind)
    notes = []
    lens = float(lens_mm or exif_lens or config.IMAGE_STUDIO_LOOKAROUND_DEFAULT_LENS_MM)
    hfov = photo_hfov(size, lens)
    if stage != "none" and resolved != "photo":
        raise LookAroundError(STAGE_A_PHOTO)
    cover = float(coverage) if coverage else guess_coverage(size)
    if not coverage and ends_match and cover >= config.IMAGE_STUDIO_LOOKAROUND_FULL_CIRCLE_MIN_DEG:
        cover = 360.0
    if resolved == "panorama" and not 30.0 <= cover <= 360.0:
        raise LookAroundError("panorama coverage must be between 30 and 360 degrees")
    if resolved == "photo":
        notes.append("the walls the photo does not show are invented by the AI")
    elif resolved == "panorama" and cover < 360:
        notes.append(f"the {int(360 - cover)} degrees the panorama does not cover are invented by the AI")
    if resolved != "equirect":
        notes.append("the ceiling and floor outside the photo are invented by the AI")
    return LookAroundPlan(
        kind=resolved,
        fov=hfov,
        lens_mm=lens,
        coverage=cover,
        stage=stage,
        work_size=equirect_size(config.IMAGE_STUDIO_LOOKAROUND_WORK_WIDTH),
        output_size=equirect_size(config.IMAGE_STUDIO_LOOKAROUND_OUTPUT_WIDTH),
        seed=int(seed) if seed is not None else random.randint(0, 2**32 - 1),
        notes=notes,
        description=(description or "").strip(),
        staged_prompt=staged_prompt,
    )
