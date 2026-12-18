"""kit.py -- the brand kit, built with Pillow from the chosen logo mark.

No model runs here: the mark (a Flux candidate or the owner's own upload) is
cut out from its plain background, the brand name and tagline are set in a
real font (`fonts.py`), and the pieces are laid out:

    logo_mark.png             the mark alone, transparent
    logo_horizontal.png       mark + name side by side, transparent
    logo_horizontal_light.png on the light brand colour
    logo_horizontal_dark.png  on the dark brand colour (reversed text)
    logo_stacked.png          mark above the name, transparent
    app_icon.png              1024 px rounded square
    social_avatar.png         800 px circle
    palette.png               the colours with roles and hex codes
    business_card.png         3.5 x 2 in at 300 dpi
    product_mockup.jpg        the logo on the owner's product photo (optional;
                              a flat overlay, no perspective; light letters
                              where the photo is dark)
    brand_sheet.png           a one-page guide
    brand.json                name, tagline, voice, palette, fonts
    brand_kit_<name>.zip      all of the above

A glow or a soft shadow has no edge to cut along. Where the picture shows one that the
cut-out would end raggedly, the mark stands on a light tile everywhere but in the
transparent files: a piece of its own drawing, so the glow fades as it was drawn (`Mark`,
KI-253).
"""

from __future__ import annotations

import io
import json
import logging
import zipfile
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from backend import config
from backend.products.atelier.brand_designer import fonts
from backend.products.atelier.brand_designer.concept import _HEX, BrandError
from backend.products.atelier.design_jobs import colour_name

log = logging.getLogger("offline_ai.atelier.brand_designer.kit")

PLACEMENTS = ("center", "top", "bottom", "top-left", "top-right", "bottom-left", "bottom-right")
RGB = Tuple[int, int, int]


# ===========================================================================
# The spec
# ===========================================================================


@dataclass
class KitSpec:
    name: str
    palette: List[Dict[str, str]]
    tagline: str = ""
    font: str = config.BRAND_DEFAULT_FONT
    voice: str = ""
    style: str = ""
    placement: str = "center"
    logo_scale: float = 0.3

    def normalized(self) -> "KitSpec":
        name = " ".join((self.name or "").split())[:40]
        if not name:
            raise BrandError("the brand name is required for the kit")
        palette: List[Dict[str, str]] = []
        for i, colour in enumerate(self.palette or []):
            hex_value = str((colour or {}).get("hex", "")).strip().upper()
            if not _HEX.match(hex_value):
                raise BrandError(f"palette colour {i + 1} is not a hex code like #1F6F5C")
            role = config.BRAND_PALETTE_ROLES[i] if i < len(config.BRAND_PALETTE_ROLES) else f"extra {i - 4}"
            palette.append({"role": role, "hex": hex_value,
                            "name": " ".join(str(colour.get("name") or colour_name(hex_value)).split())[:30]})
        if not 2 <= len(palette) <= 6:
            raise BrandError("the palette needs 2 to 6 colours")
        placement = (self.placement or "center").strip()
        if placement not in PLACEMENTS:
            raise BrandError(f"placement must be one of {list(PLACEMENTS)}")
        return replace(
            self, name=name, palette=palette,
            tagline=" ".join((self.tagline or "").split())[:80],
            font=fonts.resolve_font_id(self.font),
            voice=" ".join((self.voice or "").split())[:600],
            placement=placement,
            logo_scale=max(0.08, min(0.8, float(self.logo_scale))),
        )


# ===========================================================================
# Colour helpers
# ===========================================================================


def hex_rgb(hex_value: str) -> RGB:
    h = hex_value.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def luminance(rgb: Sequence[float]) -> float:
    def channel(c: float) -> float:
        c = c / 255.0
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (channel(float(c)) for c in rgb[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: Sequence[float], b: Sequence[float]) -> float:
    la, lb = luminance(a), luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def readable_on(bg: RGB, candidates: Sequence[RGB]) -> RGB:
    return max(candidates, key=lambda c: contrast(bg, c))


@dataclass
class Colours:
    primary: RGB
    secondary: RGB
    accent: RGB
    dark: RGB
    light: RGB

    @classmethod
    def from_palette(cls, palette: Sequence[Dict[str, str]]) -> "Colours":
        rgbs = [hex_rgb(c["hex"]) for c in palette]
        by_lum = sorted(rgbs, key=luminance)
        dark = by_lum[0] if luminance(by_lum[0]) < 0.12 else (24, 24, 28)
        light = by_lum[-1] if luminance(by_lum[-1]) > 0.75 else (248, 247, 244)
        primary = rgbs[0]
        secondary = rgbs[1] if len(rgbs) > 1 else primary
        accent = rgbs[2] if len(rgbs) > 2 else secondary
        if len(rgbs) >= 5:
            dark, light = rgbs[3], rgbs[4]
            if luminance(dark) > luminance(light):
                dark, light = light, dark
        return cls(primary, secondary, accent, dark, light)


# ===========================================================================
# The mark
# ===========================================================================


# How the plain background is told from the mark, in colour levels (0-255) and pixels.
_FLAT = 10.0       # this close to the background colour is background
_FAINT = 40.0      # a border this different is still a tinted background, not the mark
_SPECK_PX = 16     # a loose piece this small is noise
_FILL = 0.0005     # a pale area is part of the mark from this share of the picture on
_EDGE_PX = 8       # the widest soft edge
_RIM_PX = 9        # the widest light rim an image model leaves around a strong shape
_SHADOW_PX = 12    # how far a shadow's steep parts reach
_SLOPE = 20.0      # a shadow changes less than this over two pixels, a drawn edge more
# Where a cut has no edge to follow (`_frays`), as shares of the mark's size (its diagonal):
_GLOW_CUT = 0.10   # cut through a glow: 0.20 or more in all 11 such marks, 0.03 at most in the others
_SHADOW_CUT = 0.30  # cut through a steeper soft shadow: 0.5 or more in such marks, 0.17 at most in the others
_AROUND = np.ones((3, 3), np.uint8)


def _sides(arr: np.ndarray) -> np.ndarray:
    return np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])


def _grown(mask: np.ndarray, pixels: int = 1) -> np.ndarray:
    import cv2

    return cv2.dilate(mask.astype(np.uint8), np.ones((2 * pixels + 1,) * 2, np.uint8)) > 0


def _pieces(mask: np.ndarray, connectivity: int = 8):
    """(label of each pixel, how many pixels each label has, its box: left, top, width,
    height); label 0 is the rest."""
    import cv2

    _, label, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=connectivity)
    return label, stats[:, cv2.CC_STAT_AREA], stats[:, :4]


def _outside(rgb: np.ndarray, bg: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """The background: pixels of its colour that connect to the image's border. A
    border with a faint gradient has several such colours; each is filled in turn."""
    colours, uncovered = _sides(rgb), _sides(dist) <= _FAINT
    outside = np.zeros(dist.shape, bool)
    shade = bg
    while True:
        label, _, _ = _pieces(np.abs(rgb - shade).max(axis=2) <= _FLAT, connectivity=4)
        at_border = np.unique(_sides(label))
        outside |= np.isin(label, at_border[at_border > 0])
        uncovered &= np.abs(colours - shade).max(axis=1) > 0.8 * _FLAT
        if not uncovered.any():
            return outside
        rest = colours[uncovered]
        shade = rest[np.argmin(np.abs(rest - bg).max(axis=1))]


def _shadows(dist: np.ndarray, outside: np.ndarray) -> np.ndarray:
    """Parts that fade in from the background, such as a soft shadow under the mark.
    A pale fill is at its full strength a few pixels in; a shadow keeps getting
    stronger, and is much stronger further in than it is there."""
    import cv2

    slow = ~outside & (cv2.dilate(dist, _AROUND) - cv2.erode(dist, _AROUND) < _SLOPE)
    label, area, boxes = _pieces(slow, connectivity=4)
    start = slow & _grown(outside)
    found = np.zeros(dist.shape, bool)
    for i in np.unique(label[start]):
        if area[i] < 200:
            continue
        left, top, width, height = boxes[i]
        here = (slice(max(0, top - _SHADOW_PX), top + height + _SHADOW_PX),
                slice(max(0, left - _SHADOW_PX), left + width + _SHADOW_PX))
        piece = label[here] == i
        begin = piece & start[here]
        own = np.where(piece, dist[here], 0.0).astype(np.float32)
        near = cv2.dilate(own, np.ones((9, 9), np.uint8))[begin]
        far = cv2.dilate(own, np.ones((21, 21), np.uint8))[begin]
        strong = np.percentile(own[piece], 90)
        if (strong < 100 and np.median(near) < 0.8 * strong and np.median(near / far) < 0.8
                and np.median(near) - np.median(own[begin]) < 28):
            # Its steepest parts too, up to the mark that throws it.
            part_of_it = ~outside[here] & (dist[here] <= 1.3 * strong)
            for _ in range(_SHADOW_PX):
                piece |= _grown(piece) & part_of_it
            found[here] |= piece
    return found


def _rim(dist: np.ndarray, outside: np.ndarray, fill_px: float) -> np.ndarray:
    """The narrow light (or faint) line an image model leaves between a strong shape and
    the background (KI-233), and the faint outer pixels of the shape's own edge. An area
    wide enough to be a drawn fill, `fill_px` pixels or more, is never part of it."""
    import cv2

    pale = ~outside & (dist <= _FAINT)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_RIM_PX, _RIM_PX))
    label, area, _ = _pieces(cv2.morphologyEx(pale.astype(np.uint8), cv2.MORPH_OPEN, disc))
    fill = area > fill_px
    fill[0] = False
    strongest_near = cv2.dilate(dist, np.ones((2 * _RIM_PX + 1,) * 2, np.uint8))
    may_be = pale & ~_grown(fill[label], 2) & (dist < 0.6 * strongest_near)
    reached = outside.copy()
    for _ in range(_RIM_PX):
        reached |= _grown(reached) & may_be
    return reached & ~outside


def _climb(dist: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(is there a clearly stronger pixel next to this one, the index of the pixel where
    the climb from here, always to the strongest neighbour, ends)."""
    height, width = dist.shape
    here = np.arange(height * width, dtype=np.int32).reshape(height, width)
    padded = np.pad(dist, 1, constant_values=-1.0)
    best, step = dist.copy(), here.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            other = padded[1 + dy:height + 1 + dy, 1 + dx:width + 1 + dx]
            stronger = other > best
            best[stronger] = other[stronger]
            step[stronger] = (here + dy * width + dx)[stronger]
    climbing = best > dist + np.maximum(3.0, 0.08 * dist)
    step = np.where(climbing, step, here).ravel()
    top = here.ravel()
    for _ in range(_EDGE_PX):
        top = step[top]
    return climbing, top.reshape(height, width)


def _cut_out(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(alpha 0-1, colours) of a mark on a plain background (KI-097, KI-233).

    Only background connected to the image's border goes, with the light rim around
    strong shapes and loose specks. Everything else is opaque, also a fill nearly as
    pale as the background, and also background that the mark encloses. Between the two
    the edge is soft: an edge pixel is a mix of the background and of the mark's colour
    just behind it, so it gets that colour and the share it has of it. A soft shadow
    stays a shadow: a see-through dark colour."""
    border = _sides(rgb)
    bg = np.median(border, axis=0)
    dist = np.abs(rgb - bg).max(axis=2).astype(np.float32)
    outside = _outside(rgb, bg, dist)
    alpha, colours = np.zeros(dist.shape), rgb.copy()
    rows, columns = np.flatnonzero((~outside).any(axis=1)), np.flatnonzero((~outside).any(axis=0))
    if rows.size:
        # Only the mark's own part of the picture needs the rest of the work.
        around = (slice(max(0, rows[0] - 2 * _RIM_PX), rows[-1] + 1 + 2 * _RIM_PX),
                  slice(max(0, columns[0] - 2 * _RIM_PX), columns[-1] + 1 + 2 * _RIM_PX))
        noise = float(np.median(np.abs(border - bg).max(axis=1)))
        alpha[around], colours[around] = _cut_edges(
            rgb[around], bg, dist[around], outside[around], noise, _FILL * dist.size)
    return alpha, colours


def _cut_edges(rgb: np.ndarray, bg: np.ndarray, dist: np.ndarray, outside: np.ndarray,
               noise: float, fill_px: float) -> Tuple[np.ndarray, np.ndarray]:
    """`_cut_out` for the part of the picture that holds the mark."""
    import cv2

    shadow = _shadows(dist, outside)
    gone = outside | shadow
    rim = _rim(dist, gone, fill_px)
    gone |= rim

    label, area, _ = _pieces(~gone)
    strongest = np.zeros(len(area))
    np.maximum.at(strongest, label.ravel(), dist.ravel())
    loose = (area <= _SPECK_PX) | ((strongest <= 1.5 * _FAINT) & (area <= fill_px))
    loose[0] = False  # label 0 is what is gone already
    loose = loose[label]
    gone |= loose
    if gone.all():
        return np.zeros(dist.shape), rgb

    # The edge: going inward from the background, pixels that keep getting stronger.
    climbing, top = _climb(dist)
    away, nearest = cv2.distanceTransformWithLabels(
        gone.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    edge = gone & (rim | (away <= 1.5)) & (away <= _EDGE_PX) & ~loose & ~shadow
    reached = gone.copy()
    for _ in range(_EDGE_PX):
        # The weakest neighbour already reached; 999 where there is none.
        before = cv2.erode(np.where(reached, dist, 999.0).astype(np.float32), _AROUND)
        new = ~reached & climbing & (dist > before)
        if not new.any():
            break
        edge |= new
        reached |= new

    # The mark's colour behind each edge pixel, averaged over its neighbours.
    inside = (~gone & ~edge).astype(np.float32)
    share = cv2.blur(inside, (5, 5))[..., None]
    smooth = np.where(share > 0.01, cv2.blur(rgb * inside[..., None], (5, 5)) / np.maximum(share, 0.01), rgb)
    source = np.zeros(int(nearest.max()) + 1, np.int32)
    solid = np.flatnonzero(~gone)
    source[nearest.ravel()[solid]] = solid
    behind = np.where(gone, source[nearest], np.arange(dist.size, dtype=np.int32).reshape(dist.shape))
    mark = smooth.reshape(-1, 3)[top.ravel()[behind.ravel()]].reshape(rgb.shape)

    way = mark - bg
    part = ((rgb - bg) * way).sum(axis=2) / np.maximum((way * way).sum(axis=2), 1.0)
    reach = np.maximum(np.abs(way).max(axis=2), 1.0)
    # A pixel off the line between the two colours is another colour of the mark.
    off = np.abs(rgb - bg - np.clip(part, 0.0, 1.0)[..., None] * way).max(axis=2)
    edge &= gone | (off <= 12.0 + 0.15 * reach)
    least = noise / reach
    part = np.clip((part - least) / np.maximum(1.0 - least, 1e-3), 0.0, 1.0)

    alpha = np.where(gone, 0.0, 1.0)
    alpha[edge] = part[edge]
    colours = np.where(edge[..., None], mark, rgb)
    if shadow.any():
        # The least cover that explains the pixel, and the colour it then has.
        room = np.where(rgb > bg, 255.0 - bg, bg)
        cover = np.clip((np.abs(rgb - bg) / np.maximum(room, 1.0)).max(axis=2), 0.01, 1.0)
        faint = np.clip((dist - 0.8 * _FLAT) / (1.2 * _FLAT), 0.0, 1.0)  # no step where it begins
        alpha[shadow] = (cover * faint)[shadow]
        clean = np.clip((rgb - bg * (1.0 - cover[..., None])) / cover[..., None], 0.0, 255.0)
        colours = np.where(shadow[..., None], clean, colours)
    return alpha, colours


def _mean_at(values: np.ndarray, where: np.ndarray, nearest: float, farthest: float) -> np.ndarray:
    """For each pixel, the mean of `values` nearby in the part of `where` that is this many
    pixels away from its border; NaN where there is nothing of it nearby."""
    import cv2

    depth = cv2.distanceTransform(where.astype(np.uint8), cv2.DIST_L2, 5)
    band = ((depth >= nearest) & (depth <= farthest)).astype(np.float32)
    window = (2 * int(farthest) + 5,) * 2
    count = cv2.boxFilter(band, -1, window, normalize=False)
    total = cv2.boxFilter(values.astype(np.float32) * band, -1, window, normalize=False)
    return np.where(count >= 5, total / np.maximum(count, 1.0), np.nan)


def _frays(rgb: np.ndarray, alpha: np.ndarray) -> bool:
    """Whether the cut-out runs through a glow or a soft shadow (KI-253): along a good part
    of the cut the picture has no edge, it only fades, so the cut is ragged there and leaves
    a light patch on a dark colour. A pale fill has an edge, however faint it is: the
    background is plain just outside it, and the fill no stronger further in."""
    import cv2

    rows, columns = np.flatnonzero((alpha > 0.2).any(axis=1)), np.flatnonzero((alpha > 0.2).any(axis=0))
    if not rows.size:
        return False
    bg = np.median(_sides(rgb), axis=0)
    around = (slice(max(0, rows[0] - 40), rows[-1] + 41), slice(max(0, columns[0] - 40), columns[-1] + 41))
    smooth = cv2.GaussianBlur(rgb[around].astype(np.float32), (0, 0), 1.5)
    dist = np.abs(smooth - bg).max(axis=2).astype(np.float32)
    kept = alpha[around] > 0.5
    cut = kept & _grown(~kept)

    def change(pixels: int) -> np.ndarray:
        window = np.ones((pixels, pixels), np.uint8)
        return (cv2.dilate(smooth, window) - cv2.erode(smooth, window)).max(axis=2)

    wide = change(9)
    with np.errstate(invalid="ignore"):  # NaN: nothing to compare with, so no
        # It is still fading outside the cut.
        glow = cut & (change(5) < 8.0) & (_mean_at(dist, ~kept, 5, 12) > 0.6 * _FLAT)
        # It keeps getting stronger inside, and nothing else of the mark is near.
        stronger = _mean_at(dist, kept, 10, 14) > 1.3 * _mean_at(dist, kept, 3.5, 6)
        alone = cv2.dilate(np.where(kept, wide, 0.0).astype(np.float32), np.ones((21, 21), np.uint8)) < 40.0
        shadow = cut & (wide < 24.0) & stronger & alone
    size = float(np.hypot(rows[-1] - rows[0], columns[-1] - columns[0]))
    return bool(glow.sum() > _GLOW_CUT * size or shadow.sum() > _SHADOW_CUT * size)


@dataclass
class Mark:
    """The mark cut out (`art`, RGBA). When the cut-out frays, also the drawing it came
    from: on any colour the mark then stands on a piece of that (KI-253)."""

    art: Image.Image
    drawing: Optional[np.ndarray] = None
    centre: Tuple[int, int] = (0, 0)      # of the art, in the drawing

    @property
    def shown(self) -> Image.Image:
        """The mark as it stands on a colour or a photo."""
        return self.art if self.drawing is None else self.tile()

    def piece(self, width: int, height: int) -> Image.Image:
        """The drawing around the mark. Past the drawing's own border it goes on as it ends."""
        left, top = self.centre[0] - width // 2, self.centre[1] - height // 2
        rows = np.clip(np.arange(top, top + height), 0, self.drawing.shape[0] - 1)
        columns = np.clip(np.arange(left, left + width), 0, self.drawing.shape[1] - 1)
        return Image.fromarray(self.drawing[rows[:, None], columns[None, :]], "RGB")

    def square(self, share: float) -> Image.Image:
        """The drawing as a square in which the mark takes up `share`."""
        side = round(max(self.art.size) / share)
        return self.piece(side, side)

    def tile(self) -> Image.Image:
        pad = int(max(self.art.size) * 0.12)
        out = self.piece(self.art.width + 2 * pad, self.art.height + 2 * pad).convert("RGBA")
        corners = Image.new("L", (out.width * 4, out.height * 4), 0)
        ImageDraw.Draw(corners).rounded_rectangle([0, 0, corners.width - 1, corners.height - 1],
                                                  radius=int(min(corners.size) * 0.18), fill=255)
        out.putalpha(corners.resize(out.size, Image.LANCZOS))
        return out


def extract_mark(image: Image.Image) -> Image.Image:
    """Cut the mark out of its plain background (or keep an upload's own
    transparency), trim it and pad it. Returns RGBA."""
    return take_mark(image).art


def take_mark(image: Image.Image) -> Mark:
    """`extract_mark`, and what a mark that can't be cut out cleanly needs for a tile."""
    rgba = image.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.float32)
    alpha_in = arr[..., 3] / 255.0
    if alpha_in.min() < 0.98:  # the upload already has transparency
        alpha = alpha_in
        rgb = arr[..., :3]
        frays = False
    else:
        alpha, rgb = _cut_out(arr[..., :3])
        frays = _frays(arr[..., :3], alpha)
    # Trim to the clearly opaque pixels (+ a margin for their soft edge): a faint
    # gradient in a tinted background stays below the threshold (KI-102).
    ys, xs = np.where(alpha > config.BRAND_MARK_TRIM_ALPHA)
    if ys.size == 0:
        raise BrandError("the logo looks empty (nothing stands out from its background)")
    out = np.dstack([rgb, alpha * 255.0]).astype(np.uint8)
    margin = int(config.BRAND_MARK_TRIM_MARGIN_PX)
    height, width = alpha.shape
    box = (max(0, int(xs.min()) - margin), max(0, int(ys.min()) - margin),
           min(width, int(xs.max()) + 1 + margin), min(height, int(ys.max()) + 1 + margin))
    mark = Image.fromarray(out, "RGBA").crop(box)
    pad = max(2, int(0.04 * max(mark.size)))
    canvas = Image.new("RGBA", (mark.width + 2 * pad, mark.height + 2 * pad), (0, 0, 0, 0))
    canvas.paste(mark, (pad, pad), mark)
    if not frays:
        return Mark(canvas)
    drawing = np.asarray(rgba.convert("RGB"))
    return Mark(canvas, drawing, ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2))


def mark_colour(mark: Image.Image) -> RGB:
    arr = np.asarray(mark, dtype=np.float32)
    weight = arr[..., 3:4] / 255.0
    total = float(weight.sum()) or 1.0
    return tuple(int(v) for v in (arr[..., :3] * weight).sum(axis=(0, 1)) / total)


def scale_to(image: Image.Image, *, width: Optional[int] = None, height: Optional[int] = None) -> Image.Image:
    if width is not None:
        ratio = width / image.width
    else:
        ratio = height / image.height
    size = (max(1, round(image.width * ratio)), max(1, round(image.height * ratio)))
    return image.resize(size, Image.LANCZOS)


def fit_box(image: Image.Image, box: Tuple[int, int]) -> Image.Image:
    ratio = min(box[0] / image.width, box[1] / image.height)
    return image.resize((max(1, round(image.width * ratio)), max(1, round(image.height * ratio))), Image.LANCZOS)


# ===========================================================================
# Text
# ===========================================================================


@dataclass
class FontUse:
    font_id: str
    used: Dict[str, str] = field(default_factory=dict)

    def get(self, weight: str, size: int):
        font, source = fonts.load(self.font_id, weight, max(6, int(size)))
        self.used[weight] = source
        return font


def text_size(font, text: str) -> Tuple[int, int, int, int]:
    """(width, height, x offset, y offset) of `text` drawn at (0, 0)."""
    left, top, right, bottom = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), text, font=font)
    return right - left, bottom - top, -left, -top


def fit_font(fu: FontUse, weight: str, text: str, max_width: int, size: int, min_size: int = 10):
    while True:
        font = fu.get(weight, size)
        if text_size(font, text)[0] <= max_width or size <= min_size:
            return font
        size = max(min_size, int(size * 0.92))


def draw_text(draw: ImageDraw.ImageDraw, xy: Tuple[int, int], text: str, font, fill) -> Tuple[int, int]:
    w, h, ox, oy = text_size(font, text)
    draw.text((xy[0] + ox, xy[1] + oy), text, font=font, fill=fill)
    return w, h


def wrap(font, text: str, max_width: int) -> List[str]:
    lines: List[str] = []
    current = ""
    for word in text.split():
        trial = f"{current} {word}".strip()
        if text_size(font, trial)[0] <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def two_lines(font, text: str) -> List[str]:
    """`text` split at the space that makes its longer line shortest (KI-400)."""
    words = text.split()
    if len(words) < 2:
        return [text]
    splits = [(" ".join(words[:k]), " ".join(words[k:])) for k in range(1, len(words))]
    return list(min(splits, key=lambda pair: max(text_size(font, line)[0] for line in pair)))


def text_block(fu: FontUse, name: str, tagline: str, name_rgb: RGB, tag_rgb: RGB,
               name_size: int, align: str = "left", max_width: int = 4000,
               wrap_at: Optional[int] = None) -> Image.Image:
    """The name over the tagline. With `wrap_at` (left-aligned only), a tagline wider than
    both the name and `wrap_at` goes on two lines at its own size (KI-400); without it, a
    tagline wider than `max_width` is set smaller."""
    name_font = fit_font(fu, "title", name, max_width, name_size)
    nw, nh, _, _ = text_size(name_font, name)
    if tagline and wrap_at and align == "left":
        tag_font = fu.get("body", max(10, int(name_size * 0.36)))
        if text_size(tag_font, tagline)[0] > max(nw, wrap_at):
            return _with_two_lines(name, two_lines(tag_font, tagline), name_font, tag_font,
                                   name_rgb, tag_rgb, int(name_size * 0.12))
    tag_font = fit_font(fu, "body", tagline, max_width, max(10, int(name_size * 0.36))) if tagline else None
    tw, th = text_size(tag_font, tagline)[:2] if tagline else (0, 0)
    gap = int(name_size * 0.22) if tagline else 0
    width, height = max(nw, tw) + 4, nh + gap + th + 4
    block = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(block)
    x_name = 0 if align == "left" else (width - nw) // 2
    draw_text(draw, (x_name, 0), name, name_font, name_rgb + (255,))
    if tagline:
        x_tag = 0 if align == "left" else (width - tw) // 2
        draw_text(draw, (x_tag, nh + gap), tagline, tag_font, tag_rgb + (255,))
        block.info["tagline_px"] = getattr(tag_font, "size", None)
    return block


def _with_two_lines(name: str, lines: List[str], name_font, tag_font, name_rgb: RGB, tag_rgb: RGB,
                    gap: int) -> Image.Image:
    """`text_block` with the tagline on two lines, left-aligned, the lines on one pitch."""
    nw, nh, _, _ = text_size(name_font, name)
    ascent, descent = tag_font.getmetrics()
    pitch = ascent + descent
    widths = [text_size(tag_font, line)[0] for line in lines]
    block = Image.new("RGBA", (max([nw] + widths) + 4, nh + gap + pitch * (len(lines) - 1) + ascent + descent + 4),
                      (0, 0, 0, 0))
    draw = ImageDraw.Draw(block)
    draw_text(draw, (0, 0), name, name_font, name_rgb + (255,))
    for i, line in enumerate(lines):
        draw.text((0, nh + gap + i * pitch), line, font=tag_font, fill=tag_rgb + (255,), anchor="la")
    block.info["tagline_lines"] = len(lines)
    return block


# ===========================================================================
# Layouts
# ===========================================================================

# A tagline wider than this many times the horizontal logo's height (and wider than the name)
# goes on two lines there (KI-400, the owner's answer CK): at 80 letters the logo was 3,000 px
# wide instead of 1,100, so the name came out half as large wherever the file has a set width.
LOCKUP_TAGLINE_WRAP = 3.0


def lockup_horizontal(mark: Image.Image, spec: KitSpec, fu: FontUse, name_rgb: RGB, tag_rgb: RGB,
                      height: int = 360) -> Image.Image:
    icon = scale_to(mark, height=height)
    block = text_block(fu, spec.name, spec.tagline, name_rgb, tag_rgb, int(height * 0.5),
                       wrap_at=int(height * LOCKUP_TAGLINE_WRAP))
    gap = int(height * 0.16)
    width = icon.width + gap + block.width
    out = Image.new("RGBA", (width, max(height, block.height)), (0, 0, 0, 0))
    out.paste(icon, (0, (out.height - icon.height) // 2), icon)
    out.alpha_composite(block, (icon.width + gap, max(0, (out.height - block.height) // 2)))
    out.info["tagline_lines"] = block.info.get("tagline_lines", 1 if spec.tagline else 0)
    return out


def lockup_stacked(mark: Image.Image, spec: KitSpec, fu: FontUse, name_rgb: RGB, tag_rgb: RGB,
                   width: int = 900) -> Image.Image:
    icon = fit_box(mark, (int(width * 0.6), int(width * 0.6)))
    block = text_block(fu, spec.name, spec.tagline, name_rgb, tag_rgb, int(width * 0.13),
                       align="center", max_width=width)
    gap = int(width * 0.05)
    out = Image.new("RGBA", (max(width, block.width), icon.height + gap + block.height), (0, 0, 0, 0))
    out.paste(icon, ((out.width - icon.width) // 2, 0), icon)
    out.alpha_composite(block, ((out.width - block.width) // 2, icon.height + gap))
    return out


def on_background(art: Image.Image, bg: RGB, pad_frac: float = 0.18) -> Image.Image:
    pad = int(max(art.size) * pad_frac)
    canvas = Image.new("RGB", (art.width + 2 * pad, art.height + 2 * pad), bg)
    canvas.paste(art, (pad, pad), art)
    return canvas


# A tile behind a mark must stand out this many times more from it than the background does
# (KI-272: a pale mark on a cream card, 1.75, got a white tile, 2.01, that showed it no better).
TILE_MIN_GAIN = 1.5


def chip_if_needed(mark: Image.Image, bg: RGB, light: RGB) -> Image.Image:
    """Put the mark on a light rounded tile when it would vanish on `bg` and the tile shows it
    clearly better (`TILE_MIN_GAIN`)."""
    colour = mark_colour(mark)
    if contrast(colour, bg) >= 2.0 or contrast(colour, light) < TILE_MIN_GAIN * contrast(colour, bg):
        return mark
    pad = int(max(mark.size) * 0.12)
    tile = Image.new("RGBA", (mark.width + 2 * pad, mark.height + 2 * pad), (0, 0, 0, 0))
    ImageDraw.Draw(tile).rounded_rectangle([0, 0, tile.width - 1, tile.height - 1],
                                           radius=int(tile.width * 0.18), fill=light + (255,))
    tile.alpha_composite(mark, (pad, pad))
    return tile


def mark_on(mark: Mark, bg: RGB, light: RGB) -> Image.Image:
    """The mark for the colour `bg`: on its own tile, on a light one where it would
    vanish, or by itself."""
    return mark.tile() if mark.drawing is not None else chip_if_needed(mark.art, bg, light)


def _cut_to_shape(picture: Image.Image, size: int, shape: str, **how) -> Image.Image:
    mask = Image.new("L", (size * 4, size * 4), 0)
    getattr(ImageDraw.Draw(mask), shape)([0, 0, size * 4 - 1, size * 4 - 1], fill=255, **how)
    out = picture.resize((size, size), Image.LANCZOS).convert("RGBA")
    out.putalpha(mask.resize((size, size), Image.LANCZOS))
    return out


def app_icon(mark: Image.Image, bg: RGB, size: int = 1024) -> Image.Image:
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(out).rounded_rectangle([0, 0, size - 1, size - 1], radius=int(size * 0.22), fill=bg + (255,))
    icon = fit_box(mark, (int(size * 0.66), int(size * 0.66)))
    out.alpha_composite(icon, ((size - icon.width) // 2, (size - icon.height) // 2))
    return out


def avatar(mark: Image.Image, bg: RGB, size: int = 800) -> Image.Image:
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(out).ellipse([0, 0, size - 1, size - 1], fill=bg + (255,))
    icon = fit_box(mark, (int(size * 0.6), int(size * 0.6)))
    out.alpha_composite(icon, ((size - icon.width) // 2, (size - icon.height) // 2))
    return out


def palette_sheet(spec: KitSpec, fu: FontUse, width: int = 1600, height: int = 520) -> Image.Image:
    out = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(out)
    count = len(spec.palette)
    swatch_w = width // count
    label_font = fu.get("title", 34)
    small_font = fu.get("body", 28)
    for i, colour in enumerate(spec.palette):
        rgb = hex_rgb(colour["hex"])
        x0 = i * swatch_w
        x1 = width if i == count - 1 else x0 + swatch_w
        draw.rectangle([x0, 0, x1, height], fill=rgb)
        ink = readable_on(rgb, [(255, 255, 255), (20, 20, 20)])
        y = height - 150
        _, h = draw_text(draw, (x0 + 24, y), colour["role"].title(), label_font, ink)
        draw_text(draw, (x0 + 24, y + h + 14), f"{colour['hex']}  {colour['name']}", small_font, ink)
    return out


# The business card prints at 3.5 x 2 in (KI-273): its file says 300 dpi, and a tagline
# smaller than this on it gets a note.
CARD_DPI = 300
CARD_MIN_TAGLINE_PT = 6.0


def business_card(mark: Mark, spec: KitSpec, colours: Colours, fu: FontUse) -> Image.Image:
    """The card, 1050 x 600 px; `info["tagline_pt"]` is the tagline's size in print (or None)."""
    w, h = round(3.5 * CARD_DPI), 2 * CARD_DPI
    out = Image.new("RGB", (w, h), colours.light)
    draw = ImageDraw.Draw(out)
    draw.rectangle([0, h - 36, w, h], fill=colours.primary)
    icon = fit_box(mark_on(mark, colours.light, (255, 255, 255)), (300, 300))
    out.paste(icon, (80, (h - 36 - icon.height) // 2), icon)
    ink = readable_on(colours.light, [colours.dark, (20, 20, 20)])
    block = text_block(fu, spec.name, spec.tagline, ink, ink, 92, max_width=w - icon.width - 220)
    out.paste(block, (80 + icon.width + 60, (h - 36 - block.height) // 2), block)
    px = block.info.get("tagline_px")
    out.info["tagline_pt"] = round(px * 72 / CARD_DPI, 1) if px else None
    return out


def product_mockup(photo: Image.Image, mark: Image.Image, spec: KitSpec, fu: FontUse,
                   inks: Sequence[Tuple[RGB, RGB]]) -> Image.Image:
    """The logo on the photo, with its name and tagline in the first of `inks` that can be
    read where they stand, else in the one that can be read best (KI-215)."""
    photo = photo.convert("RGB")
    if max(photo.size) > 2048:
        photo = fit_box(photo, (2048, 2048))
    lockup = lockup_stacked if spec.placement == "center" else lockup_horizontal

    def placed(icon: Image.Image, ink: Tuple[RGB, RGB]) -> Tuple[Image.Image, Tuple[int, int]]:
        return _placed(photo, lockup(icon, spec, fu, *ink), spec.placement, spec.logo_scale)

    letters, at = placed(Image.new("RGBA", mark.size), inks[0])  # the same without the mark
    left, top, right, bottom = letters.getbbox()
    under = photo.crop((at[0] + left, at[1] + top, at[0] + right, at[1] + bottom))
    shares = [_share_readable(under, name_rgb) for name_rgb, _ in inks]
    good = [i for i, share in enumerate(shares) if share >= _READABLE_SHARE]
    art, at = placed(mark, inks[good[0] if good else int(np.argmax(shares))])
    out = photo.copy()
    out.paste(art, at, art)
    return out


_READABLE_SHARE = 0.75  # letters can be read when this much of what is under them differs enough


def _share_readable(under: Image.Image, ink: RGB) -> float:
    """How much of the picture has a contrast of 3 or more to `ink` (as for large text)."""
    part = np.asarray(under, np.float32) / 255.0
    linear = np.where(part <= 0.03928, part / 12.92, ((part + 0.055) / 1.055) ** 2.4)
    light = linear @ np.array((0.2126, 0.7152, 0.0722), np.float32)
    own = luminance(ink)
    return float(((np.maximum(light, own) + 0.05) / (np.minimum(light, own) + 0.05) >= 3.0).mean())


def _placed(photo: Image.Image, art: Image.Image, placement: str,
            scale: float) -> Tuple[Image.Image, Tuple[int, int]]:
    """(the art in its size on the photo, its top left corner)."""
    art = scale_to(art, width=max(8, int(photo.width * scale)))
    if art.height > photo.height * 0.9:
        art = scale_to(art, height=int(photo.height * 0.9))
    margin_x, margin_y = int(photo.width * 0.05), int(photo.height * 0.05)
    xs = {"left": margin_x, "center": (photo.width - art.width) // 2, "right": photo.width - art.width - margin_x}
    ys = {"top": margin_y, "center": (photo.height - art.height) // 2, "bottom": photo.height - art.height - margin_y}
    vertical, _, horizontal = placement.partition("-")
    if placement in ("top", "bottom"):
        vertical, horizontal = placement, "center"
    elif placement == "center":
        vertical, horizontal = "center", "center"
    return art, (xs[horizontal], ys[vertical])


def brand_sheet(spec: KitSpec, colours: Colours, fu: FontUse, light_lockup: Image.Image,
                dark_lockup: Image.Image, icon: Image.Image) -> Image.Image:
    w = 1600
    margin = 90
    inner = w - 2 * margin
    out_h = 2400
    out = Image.new("RGB", (w, out_h), (255, 255, 255))
    draw = ImageDraw.Draw(out)
    ink = (24, 24, 28)
    muted = (110, 110, 118)
    y = margin
    _, h = draw_text(draw, (margin, y), spec.name, fit_font(fu, "title", spec.name, inner, 96), ink)
    y += h + 18
    if spec.tagline:
        # A tagline wider than the sheet goes on two lines, as in the horizontal logo (KI-400);
        # one long word is set smaller instead.
        tag_font = fu.get("body", 40)
        lines = [spec.tagline] if text_size(tag_font, spec.tagline)[0] <= inner else two_lines(tag_font, spec.tagline)
        if len(lines) == 1:
            _, h = draw_text(draw, (margin, y), spec.tagline, fit_font(fu, "body", spec.tagline, inner, 40), muted)
            y += h
        else:
            ascent, descent = tag_font.getmetrics()
            for line in lines:
                draw.text((margin, y), line, font=tag_font, fill=muted, anchor="la")
                y += ascent + descent
        out.info["tagline_lines"] = len(lines)
    y += 50
    for lockup in (light_lockup, dark_lockup):
        tile = fit_box(lockup, (inner, 380))
        out.paste(tile, (margin, y))
        y += tile.height + 30
    # Palette row.
    sw = inner // len(spec.palette)
    small = fu.get("body", 26)
    for i, colour in enumerate(spec.palette):
        rgb = hex_rgb(colour["hex"])
        x0 = margin + i * sw
        draw.rectangle([x0, y, x0 + sw - 12, y + 150], fill=rgb)
        draw_text(draw, (x0, y + 164), f"{colour['role'].title()}  {colour['hex']}", small, muted)
    y += 230
    # Fonts.
    title_font = fu.get("title", 64)
    body_font = fu.get("body", 34)
    _, h = draw_text(draw, (margin, y), "Aa Bb Cc 123", title_font, ink)
    y += h + 16
    report = fonts.report(spec.font)
    _, h = draw_text(draw, (margin, y), f"Type: {report['name']} -- titles {report['title']}, text {report['body']}",
                     small, muted)
    y += h + 40
    # Icon + voice.
    small_icon = fit_box(icon, (220, 220))
    out.paste(small_icon, (margin, y), small_icon)
    text_x = margin + small_icon.width + 40
    lines = wrap(body_font, spec.voice or "Add a few words on how the brand speaks.", w - margin - text_x)
    ty = y
    for line in lines[:8]:
        _, h = draw_text(draw, (text_x, ty), line, body_font, ink)
        ty += h + 12
    y = max(y + small_icon.height, ty) + margin
    return out.crop((0, 0, w, min(out_h, y)))


# ===========================================================================
# The kit
# ===========================================================================


@dataclass
class KitFile:
    name: str
    label: str
    data: bytes
    mime: str


@dataclass
class KitResult:
    files: List[KitFile]
    zip_name: str
    zip_bytes: bytes
    fonts_used: Dict[str, str]
    notes: List[str]


def _png(image: Image.Image, dpi: Optional[int] = None) -> bytes:
    buf = io.BytesIO()
    image.save(buf, "PNG", optimize=True, **({"dpi": (dpi, dpi)} if dpi else {}))
    return buf.getvalue()


def _jpeg(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, "JPEG", quality=90)
    return buf.getvalue()


def build_kit(logo_png: bytes, spec: KitSpec, product_photo: Optional[bytes] = None) -> KitResult:
    spec = spec.normalized()
    with Image.open(io.BytesIO(logo_png)) as opened:
        taken = take_mark(opened)
    mark = taken.art
    colours = Colours.from_palette(spec.palette)
    fu = FontUse(spec.font)
    dark_ink = readable_on((255, 255, 255), [colours.dark, (20, 20, 20)])
    muted_ink = readable_on((255, 255, 255), [colours.secondary, colours.dark, (90, 90, 96)])
    if contrast(muted_ink, (255, 255, 255)) < 3.0:
        muted_ink = (90, 90, 96)

    horizontal = lockup_horizontal(mark, spec, fu, dark_ink, muted_ink)
    stacked = lockup_stacked(mark, spec, fu, dark_ink, muted_ink)
    light_bg = colours.light
    light_lockup = on_background(lockup_horizontal(taken.shown, spec, fu, dark_ink, muted_ink), light_bg)
    rev_ink = readable_on(colours.dark, [colours.light, (250, 250, 250)])
    dark_mark = mark_on(taken, colours.dark, colours.light)
    dark_lockup = on_background(lockup_horizontal(dark_mark, spec, fu, rev_ink, rev_ink), colours.dark)
    icon_bg = colours.primary if contrast(mark_colour(mark), colours.primary) >= 2.0 else colours.light
    card = business_card(taken, spec, colours, fu)
    if taken.drawing is not None:
        # The icon is the tile: a tile inside a coloured icon would be a frame around a frame.
        icon = _cut_to_shape(taken.square(0.66), 1024, "rounded_rectangle", radius=int(4096 * 0.22))
        round_icon = _cut_to_shape(taken.square(0.6), 800, "ellipse")
    else:
        icon, round_icon = app_icon(mark, icon_bg), avatar(mark, icon_bg)

    files = [
        KitFile("logo_mark.png", "Logo mark (transparent)", _png(mark), "image/png"),
        KitFile("logo_horizontal.png", "Horizontal logo (transparent)", _png(horizontal), "image/png"),
        KitFile("logo_horizontal_light.png", "Horizontal logo on light", _png(light_lockup), "image/png"),
        KitFile("logo_horizontal_dark.png", "Horizontal logo on dark", _png(dark_lockup), "image/png"),
        KitFile("logo_stacked.png", "Stacked logo (transparent)", _png(stacked), "image/png"),
        KitFile("app_icon.png", "App icon", _png(icon), "image/png"),
        KitFile("social_avatar.png", "Social avatar", _png(round_icon), "image/png"),
        KitFile("palette.png", "Colour palette", _png(palette_sheet(spec, fu)), "image/png"),
        KitFile("business_card.png", "Business card (3.5 x 2 in)", _png(card, dpi=CARD_DPI), "image/png"),
    ]
    notes: List[str] = []
    if card.info["tagline_pt"] is not None and card.info["tagline_pt"] < CARD_MIN_TAGLINE_PT:
        notes.append(f"On the business card the tagline is only {card.info['tagline_pt']:g} pt high, too small "
                     f"to read in print. A shorter tagline is set larger.")
    if taken.drawing is not None:
        notes.append("This mark has a soft glow or shadow that can't be cut out cleanly, so it stands on a "
                     "light tile. In the transparent files it has no tile, and the edge of the glow or shadow "
                     "can look ragged on any background.")
    if product_photo:
        with Image.open(io.BytesIO(product_photo)) as photo:
            mock = product_mockup(photo, taken.shown, spec, fu, [(dark_ink, muted_ink), (rev_ink, rev_ink)])
        files.append(KitFile("product_mockup.jpg", "On your product", _jpeg(mock), "image/jpeg"))
        notes.append("The product mockup is a flat overlay: it does not follow curves or perspective.")
    files.append(KitFile("brand_sheet.png", "Brand sheet",
                         _png(brand_sheet(spec, colours, fu, light_lockup, dark_lockup, icon)), "image/png"))

    report = fonts.report(spec.font)
    brand = {
        "name": spec.name, "tagline": spec.tagline, "voice": spec.voice, "logo_style": spec.style,
        "palette": spec.palette,
        "fonts": {"id": spec.font, "name": report["name"], "title_file": report["title"],
                  "body_file": report["body"]},
    }
    files.append(KitFile("brand.json", "Brand data (JSON)",
                         json.dumps(brand, indent=2, ensure_ascii=False).encode("utf-8"), "application/json"))
    if fonts.BUILT_IN in (report["title"], report["body"]):
        notes.append(
            f"No font file for '{report['name']}' was found, so the built-in font was used. Add one "
            f"to backend/products/atelier/brand_designer/fonts/ (see its README) and build again."
        )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.writestr(f.name, f.data)
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in spec.name).strip("_")[:40] or "brand"
    return KitResult(files=files, zip_name=f"brand_kit_{safe}.zip", zip_bytes=buf.getvalue(),
                     fonts_used=dict(fu.used), notes=notes)
