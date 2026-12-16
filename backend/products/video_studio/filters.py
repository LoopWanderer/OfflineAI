"""filters.py -- Video Studio's Style looks as classic image filters (no model).

The owner's decision N (2026-12-15): Style runs on the CPU, in mock and real mode
alike. Each look is a chain of ordinary filters (edge-preserving smoothing, colour
quantisation, line extraction, a texture) applied frame by frame.

Keeping the frames steady is the main job: a filter with a threshold in it turns
the faint noise of a video into shimmer. So:

- the colours a look quantises to are chosen once, from frames sampled across the
  whole clip, and every threshold is a short ramp rather than a step;
- paper, canvas and grain are one fixed pattern, the same on every frame;
- `_Steady` averages each frame with the ones before it wherever the picture
  barely changes, before the filter (so it sees no noise) and after it (so what is
  left does not show). Where something moves, or at a cut, the new frame wins.

Every random pattern has a fixed seed: the same clip gives the same result.

`StyleFilter(look, strength, size, samples)` is built once per clip and then
called once per frame, in order. Frames are BGR uint8 arrays. Only the looks in
`PALETTE_LOOKS` need the sample frames.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Dict, Optional, Sequence, Tuple

if TYPE_CHECKING:  # numpy / cv2 are imported lazily, like the other engine modules
    import numpy as np

_SEED = 20261215
# The sizes below (blur radii, line widths, texture scales) are for a clip whose
# long edge is this many pixels; they scale with the clip.
_REFERENCE_EDGE = 640.0


# ---------------------------------------------------------------------------
# Building blocks (float32 BGR, 0..1, unless they say otherwise)
# ---------------------------------------------------------------------------


def _ramp(x: "np.ndarray", low: float, high: float) -> "np.ndarray":
    """0 below `low`, 1 above `high`, smooth between."""
    import numpy as np

    t = np.clip((x - low) / max(1e-6, high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _luma(img: "np.ndarray") -> "np.ndarray":
    import cv2

    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _blur(img: "np.ndarray", sigma: float) -> "np.ndarray":
    import cv2

    return cv2.GaussianBlur(img, (0, 0), max(0.3, sigma), borderType=cv2.BORDER_REFLECT)


def _saturate(img: "np.ndarray", amount: float) -> "np.ndarray":
    grey = _luma(img)[..., None]
    return grey + (img - grey) * amount


def _noise(shape: Tuple[int, int], sigma: float, seed: int) -> "np.ndarray":
    """A fixed noise field blurred to `sigma`, mean 0, standard deviation 1."""
    import numpy as np

    field = np.random.default_rng(_SEED + seed).standard_normal(shape).astype(np.float32)
    if sigma > 0.3:
        field = _blur(field, sigma)
    return (field - field.mean()) / (field.std() + 1e-6)


def smooth_along(guide: "np.ndarray", image: "np.ndarray", radius: int) -> "np.ndarray":
    """`image` smoothed over `radius` pixels, except across `guide`'s edges (a guided
    filter; `guide` is grey, 0..1)."""
    import cv2

    def mean(a):
        return cv2.blur(a, (2 * radius + 1, 2 * radius + 1), borderType=cv2.BORDER_REFLECT)

    g, of_g, of_image = guide[..., None], mean(guide)[..., None], mean(image)
    spread = mean(guide * guide)[..., None] - of_g * of_g
    slope = (mean(g * image) - of_g * of_image) / (spread + 0.01)
    return mean(slope) * g + mean(of_image - slope * of_g)


class _Steady:
    """Averages over time where the picture barely changes."""

    def __init__(self, scale: float, *, keep: float = 0.85) -> None:
        self._scale, self._keep = scale, keep
        self._source: Optional["np.ndarray"] = None
        self._result: Optional["np.ndarray"] = None
        self._new: Optional["np.ndarray"] = None  # each pixel's share of the new frame

    def source(self, frame: "np.ndarray") -> "np.ndarray":
        """The frame with its noise averaged away (float32, 0..1)."""
        import cv2
        import numpy as np

        frame = frame.astype(np.float32) / 255.0
        if self._source is None:
            self._source, self._new = frame, None
            return frame
        change = cv2.absdiff(frame, self._source).max(axis=2)
        change = _blur(change, 2.0 * self._scale)
        moved = _ramp(change, 0.012, 0.045)
        if moved.mean() > 0.75:  # a cut: nothing of the old scene may show through
            moved[:] = 1.0
        self._new = (1.0 - self._keep * (1.0 - moved))[..., None]
        self._source = self._source + (frame - self._source) * self._new
        return self._source

    def result(self, styled: "np.ndarray") -> "np.ndarray":
        if self._result is None or self._new is None:
            self._result = styled
        else:
            self._result = self._result + (styled - self._result) * self._new
        return self._result


def _smooth_regions(img: "np.ndarray", scale: float, rounds: int, colour: float) -> "np.ndarray":
    """Flatten regions, keep their edges: repeated small bilateral filters."""
    import cv2

    size = max(5, int(round(4 * scale)) * 2 + 1)
    for _ in range(rounds):
        img = cv2.bilateralFilter(img, size, colour, 3.0 * scale, borderType=cv2.BORDER_REFLECT)
    return img


def _lines(grey: "np.ndarray", width: float, *, level: float, soft: float) -> "np.ndarray":
    """Ink lines, 1 on paper and 0 in the ink: a difference of Gaussians (dark
    detail about `width` px wide) with a soft threshold at `level`."""
    fine, coarse = _blur(grey, width), _blur(grey, width * 1.6)
    return 1.0 - _ramp(coarse - fine, level, level + soft)


def _kuwahara(img: "np.ndarray", radius: int, sharpness: float = 8.0) -> "np.ndarray":
    """The painterly filter: each pixel takes the colour of the calmest of the
    eight directions around it, blended so neighbouring pixels agree. Patches of
    paint form, and edges stay sharp."""
    import cv2
    import numpy as np

    ys, xs = np.mgrid[-radius:radius + 1, -radius:radius + 1].astype(np.float32)
    dist, angle = np.hypot(xs, ys), np.arctan2(ys, xs)
    disc = np.exp(-dist ** 2 / (2 * (radius / 2.0) ** 2)) * (dist <= radius + 0.5)
    total = np.zeros_like(img)
    weights = np.zeros(img.shape[:2], np.float32)
    square = (img * img)
    for k in range(8):
        turn = np.angle(np.exp(1j * (angle - k * np.pi / 4)))
        kernel = disc * np.exp(-turn ** 2 / (2 * 0.45 ** 2))
        kernel[radius, radius] = disc[radius, radius] * 0.5
        kernel = (kernel / kernel.sum()).astype(np.float32)
        mean = cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REFLECT)
        var = cv2.filter2D(square, -1, kernel, borderType=cv2.BORDER_REFLECT) - mean * mean
        spread = np.sqrt(np.maximum(var.sum(axis=2), 0.0))
        w = 1.0 / (1.0 + (40.0 * spread) ** sharpness)
        total += mean * w[..., None]
        weights += w
    return total / np.maximum(weights, 1e-12)[..., None]


def _patches(img: "np.ndarray", broad: float, fine: float, scale: float) -> "np.ndarray":
    """Patches of paint about `broad` px wide, with a finer brush (`fine` px) where the
    picture has small detail: eyes, lips, lettering, the edges of things."""
    import cv2

    height, width = img.shape[:2]
    # The broad brush has no fine detail to lose, so it can work on half the size.
    small = cv2.resize(img, (max(1, width // 2), max(1, height // 2)), interpolation=cv2.INTER_AREA)
    coarse = cv2.resize(_kuwahara(small, max(2, int(round(broad * scale / 2)))), (width, height),
                        interpolation=cv2.INTER_LINEAR)
    detailed = _kuwahara(img, max(2, int(round(fine * scale))))
    grey = _luma(img)
    detail = _blur(cv2.absdiff(_blur(grey, 0.8 * scale), _blur(grey, 3.0 * scale)), 1.5 * scale)
    return coarse + (detailed - coarse) * _ramp(detail, 0.008, 0.030)[..., None]


def _strokes(grey: "np.ndarray", noise: "np.ndarray", scale: float, length: int) -> "np.ndarray":
    """`noise` combed along the picture's contours: the bristle marks of a brush."""
    import cv2
    import numpy as np

    gx = cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3)
    # On a flat wall the direction would be the direction of the noise, in swirls. The
    # small constant is a slanted stroke that wins there and nowhere else.
    xx, yy, xy = (_blur(v, 6.0 * scale) + slant for v, slant in
                  ((gx * gx, 0.5e-3), (gy * gy, 1.5e-3), (gx * gy, 0.87e-3)))
    across = 0.5 * np.arctan2(2 * xy, xx - yy + 1e-6)  # the direction of most change
    tx, ty = -np.sin(across), np.cos(across)
    h, w = grey.shape
    grid_y, grid_x = np.mgrid[0:h, 0:w].astype(np.float32)
    total = noise.copy()
    for sign in (1.0, -1.0):
        x, y = grid_x.copy(), grid_y.copy()
        for _ in range(length):
            x += sign * tx * scale
            y += sign * ty * scale
            total += cv2.remap(noise, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return total / np.sqrt(2.0 * length + 1.0)


class _Palette:
    """A fixed set of colours and a lookup table onto them. k-means picks them once
    from the sample frames; each colour moves to a soft-edged choice of the nearest
    one, so a pixel between two of them does not flip back and forth."""

    def __init__(self, samples: Sequence["np.ndarray"], count: int, softness: float,
                 tone: float = 0.0) -> None:
        """`tone`: a colour (not a grey) that stands for a wider range of lightness than
        this is split into tones, so lit skin isn't painted in the colour of its shade."""
        import cv2
        import numpy as np

        small = [cv2.resize(s, (96, 96), interpolation=cv2.INTER_AREA) for s in samples]
        pixels = np.concatenate([s.reshape(-1, 3) for s in small])
        # A wall has far more pixels than a face: give each colour the root of its
        # share, so k-means spends its colours on both.
        bins = (pixels >> 3).astype(np.int32) @ np.int32([1024, 32, 1])
        colours, where, counts = np.unique(bins, return_index=True, return_counts=True)
        repeat = np.ceil(np.sqrt(counts)).astype(int)
        pixels = np.repeat(pixels[where], repeat, axis=0)[None].astype(np.float32)
        # Hue counts for more than lightness: a shaded cheek stays skin, not grey,
        # and the soft light on a wall does not break it into patches.
        weigh = np.float32([0.65, 1.7, 1.7])
        lab = cv2.cvtColor(pixels / 255.0, cv2.COLOR_BGR2LAB)[0] * weigh
        cv2.setRNGSeed(_SEED)
        _, nearest, centres = cv2.kmeans(
            lab, min(count, len(lab)), None,
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.2), 3,
            cv2.KMEANS_PP_CENTERS)
        if tone:
            centres = np.concatenate([self._tones(lab[nearest[:, 0] == i], tone * weigh[0], 13 * weigh[1])
                                      for i in range(len(centres))])
        axis = (np.arange(64, dtype=np.float32) + 0.5) / 64.0
        cube = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(1, -1, 3)
        cube_lab = cv2.cvtColor(cube.astype(np.float32), cv2.COLOR_BGR2LAB)[0] * weigh
        dist = ((cube_lab[:, None] - centres[None]) ** 2).sum(-1)
        share = np.exp(-(dist - dist.min(1, keepdims=True)) / (2 * softness ** 2))
        share /= share.sum(1, keepdims=True)
        table = cv2.cvtColor((share @ centres / weigh)[None].astype(np.float32), cv2.COLOR_LAB2BGR)[0]
        self.table = np.clip(table, 0.0, 1.0)

    @staticmethod
    def _tones(own: "np.ndarray", tone: float, grey: float) -> "np.ndarray":
        """The colour(s) for the pixels `own` (weighed Lab), darkest first."""
        import numpy as np

        low, high = np.percentile(own[:, 0], (5, 95))
        count = int(round((high - low) / tone))
        if count < 2 or np.hypot(*own[:, 1:].mean(0)) < grey:
            return own.mean(0)[None]
        band = np.clip((own[:, 0] - low) / (high - low) * count, 0, count - 1).astype(int)
        tones = [own[band == b] for b in range(count) if (band == b).any()]
        colours = np.float32([t.mean(0) for t in tones])
        colours[-1, 0] = np.percentile(tones[-1][:, 0], 70)  # the lit part, not its edge
        return colours

    def __call__(self, img: "np.ndarray") -> "np.ndarray":
        import numpy as np

        i = np.clip(img * 64.0, 0, 63).astype(np.int32)
        return self.table[(i[..., 0] << 12) | (i[..., 1] << 6) | i[..., 2]]


# ---------------------------------------------------------------------------
# The looks: each `_look(ctx)` prepares what stays fixed and returns the filter
# ---------------------------------------------------------------------------


class _Clip:
    """What a look needs to know about the clip."""

    def __init__(self, size: Tuple[int, int], strength: float,
                 samples: Sequence["np.ndarray"]) -> None:
        self.samples = samples
        self.width, self.height = int(size[0]), int(size[1])
        self.shape = (self.height, self.width)
        self.scale = max(0.5, max(self.shape) / _REFERENCE_EDGE)
        self.strength = strength

    def between(self, subtle: float, strong: float) -> float:
        return subtle + (strong - subtle) * self.strength


_Filter = Callable[["np.ndarray"], "np.ndarray"]
# (the part averaged over time, the fixed finish laid on top)
_Look = Tuple[_Filter, _Filter]


def _cinematic(c: _Clip) -> _Look:
    import numpy as np

    amount = c.between(0.45, 1.25)
    grain = _noise(c.shape, 0.6 * c.scale, 1)[..., None] * 0.016 * c.between(0.6, 1.4)

    def grade(img):
        x = np.clip(img, 0.0, 1.0)
        # A filmic curve: a steeper middle, rolled-off ends.
        x = x + (x * x * (3.0 - 2.0 * x) - x) * min(1.0, 0.6 * amount)
        light = _luma(x)[..., None]
        shadows = 1.0 - _ramp(light, 0.10, 0.65)
        warm = _ramp(light, 0.25, 0.65) * (1.0 - 0.75 * _ramp(light, 0.80, 1.0))  # whites stay white
        x = x + amount * (shadows * np.float32([0.060, 0.022, -0.050])
                          + warm * np.float32([-0.075, 0.004, 0.050]))
        # Cool colours lean teal, warm ones orange; then lift the blacks a little.
        x = _saturate(x, 1.0 + 0.10 * amount)
        return 0.020 * amount + x * (1.0 - 0.045 * amount)

    def finish(img):
        light = _luma(np.clip(img, 0, 1))[..., None]
        return img + grain * (0.5 + 2.0 * light * (1.0 - light))

    return grade, finish


def _watercolor(c: _Clip) -> _Look:
    import cv2
    import numpy as np

    s = c.scale
    grid_y, grid_x = np.mgrid[0:c.height, 0:c.width].astype(np.float32)
    wobble = c.between(0.5, 1.3) * s
    # No wobble at the rim of the picture, where it would bend a straight border.
    rim_y, rim_x = (np.minimum(g, n - 1 - g) / (14.0 * s) for g, n in ((grid_y, c.height), (grid_x, c.width)))
    wobble = wobble * np.clip(np.minimum(rim_y, rim_x) - 0.3, 0.0, 1.0)
    map_x = (grid_x + wobble * _noise(c.shape, 9 * s, 2)).astype(np.float32)
    map_y = (grid_y + wobble * _noise(c.shape, 9 * s, 3)).astype(np.float32)
    wash = (_noise(c.shape, 22 * s, 4) * 0.55 + _noise(c.shape, 7 * s, 5) * 0.45)[..., None]
    fibres = _noise(c.shape, 0.7 * s, 6) * 0.6 + _noise(c.shape, 1.8 * s, 7) * 0.7
    lit = cv2.Sobel(fibres, cv2.CV_32F, 1, 0) + cv2.Sobel(fibres, cv2.CV_32F, 0, 1)  # from one corner
    paper = (lit / (lit.std() + 1e-6))[..., None] * c.between(0.012, 0.030)
    sigma_s, sigma_r = c.between(12, 30) * s, c.between(0.14, 0.28)

    def paint(img):
        flat = cv2.edgePreservingFilter(_to_bytes(img), flags=cv2.RECURS_FILTER, sigma_s=min(200.0, sigma_s),
                                        sigma_r=sigma_r).astype(np.float32) / 255.0
        flat = cv2.remap(flat, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        # Pigment gathers where a wash ends: darker rims along the edges.
        soft = _luma(_blur(flat, 1.2 * s))
        rim = cv2.magnitude(cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1))
        rim = _ramp(_blur(rim, 0.8 * s) * s, 0.10, 0.80)[..., None]
        # Pigment is thin: lift towards the paper, keep the colour.
        thin = _saturate(1.0 - (1.0 - flat) * c.between(0.95, 0.83), c.between(1.08, 1.30))
        # The fine brush on top: eyes, lips, lettering, kept as darker paint.
        detail = 1.0 - _lines(_luma(img), 1.1 * s, level=0.010, soft=0.050)[..., None]
        light = _luma(flat)[..., None]  # dark paint covers: washes show in the light
        density = (1.0 + wash * c.between(0.05, 0.15) * (0.25 + 0.75 * light)
                   + rim * c.between(0.25, 0.60)
                   + detail * c.between(0.45, 0.65))
        return 1.0 - np.clip(1.0 - thin, 0.0, 1.0) * density

    def finish(img):
        white = np.float32([0.955, 0.982, 0.992])  # warm paper (BGR)
        return np.clip(img, 0, 1) * white + paper

    return paint, finish


def _oil_painting(c: _Clip) -> _Look:
    import numpy as np

    s = c.scale
    broad, fine = c.between(3.0, 6.5), c.between(1.2, 2.2)
    bristle_noise = _noise(c.shape, 1.0 * s, 8)
    grid_y, grid_x = np.mgrid[0:c.height, 0:c.width].astype(np.float32)
    period = max(2.5, 3.2 * s)
    weave = np.sin(2 * np.pi * grid_x / period) * np.sin(2 * np.pi * grid_y / period)
    weave = (weave + 0.35 * _noise(c.shape, 0.8 * s, 9))[..., None] * c.between(0.008, 0.016)
    relief = c.between(0.014, 0.036)

    def paint(img):
        painted = _patches(np.clip(img, 0, 1), broad, fine, s)
        grey = _luma(painted)
        marks = _strokes(_luma(_blur(img, 1.5 * s)), bristle_noise, s, 7)
        painted = _saturate(painted, c.between(1.08, 1.28))
        painted = painted + (painted * painted * (3 - 2 * painted) - painted) * c.between(0.12, 0.4)
        # Bare white (a page, a blown-out sky) has no paint to show a brush in.
        paint_there = (0.35 + 0.65 * grey) * (1.0 - 0.8 * _ramp(grey, 0.93, 1.0))
        return painted + (marks * paint_there)[..., None] * relief

    return paint, lambda img: img + weave


def _comic_ink(c: _Clip) -> _Look:
    import numpy as np

    s = c.scale
    palette = _Palette(c.samples, 7, 5.0)
    levels = np.float32([0.10, 0.36, 0.66, 0.96])
    cuts = (0.20, 0.42, 0.66)

    def ink(img):
        flat = _smooth_regions(np.clip(img, 0, 1), s, 3, 0.10)
        grey = _luma(flat)
        # A few flat tones, with the darkest filled in solid black.
        tone = np.full(grey.shape, levels[0], np.float32)
        for cut, low, high in zip(cuts, levels, levels[1:]):
            tone += (high - low) * _ramp(grey, cut - 0.025, cut + 0.025)
        colour = palette(flat)
        tinted = colour * (tone / np.maximum(_luma(colour), 0.08))[..., None]
        toned = _saturate(np.clip(tinted, 0, 1), c.between(1.0, 1.1))
        toned = flat + (toned - flat) * c.between(0.55, 1.0)
        pen = _lines(_blur(_luma(np.clip(img, 0, 1)), 0.6 * s), c.between(0.8, 1.25) * s,
                     level=c.between(0.012, 0.005), soft=0.014)
        return toned * (1.0 - (1.0 - pen) * c.between(0.75, 0.97))[..., None]

    return ink, lambda img: img


def _vector(c: _Clip) -> _Look:
    import cv2
    import numpy as np

    s = c.scale
    broad, fine = c.between(2.5, 5.0), c.between(1.0, 1.5)
    near, around = round(12 * s), 2 * round(9 * s) + 1
    tidy = max(3, int(round(c.between(0.9, 1.6) * s)) * 2 + 1)

    def shapes(img):
        """Smooth patches with one hue to an area: a face is one skin colour with a
        shade, not red, mauve and grey patches."""
        img = np.clip(img, 0, 1)
        lab = cv2.cvtColor(_patches(_smooth_regions(img, s, 2, 0.12), broad, fine, s), cv2.COLOR_BGR2LAB)
        # An area's hue and light are broad, so half the size is enough for them.
        half = cv2.resize(_to_bytes(img), (max(1, c.width // 2), max(1, c.height // 2)), interpolation=cv2.INTER_AREA)
        area = cv2.edgePreservingFilter(half, flags=cv2.RECURS_FILTER, sigma_s=12.5 * s, sigma_r=0.35)
        hue, light = (cv2.cvtColor(cv2.resize(a, (c.width, c.height)).astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
                      for a in (cv2.medianBlur(area, near // 2 * 2 + 1), area))
        lab[..., 1:] = smooth_along(lab[..., 0] / 100, hue[..., 1:], near)
        lab[..., 0] += (light[..., 0] - lab[..., 0]) * 0.3
        return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), 0, 1)

    palette = _Palette([_to_bytes(shapes(f.astype(np.float32) / 255)) for f in c.samples],
                       int(round(c.between(22, 12))), 2.0, tone=10.0)

    def flatten(img):
        flat = _saturate(palette(shapes(img)), c.between(1.05, 1.25))
        # Round off the shapes: no specks, no jagged outlines.
        flat = _blur(cv2.medianBlur(_to_bytes(flat), min(tidy, 31)).astype(np.float32) / 255, 0.5 * s)
        # Then what is small and darker or lighter than its surroundings, as shapes of
        # their own: eyes, brows, lips, teeth, lettering. Rounding off would lose them.
        img = np.clip(img, 0, 1)
        own, grey = _blur(img, 0.6 * s), _luma(img)
        stands_out = _luma(own) - cv2.medianBlur(_to_bytes(grey), around).astype(np.float32) / 255
        dark, light = (_ramp(sign * stands_out, 0.07, 0.12)[..., None] for sign in (-1, 1))
        flat = flat + (0.85 * own ** 1.4 - flat) * dark
        return flat + (np.minimum(own * 1.3, 1) - flat) * light

    return flatten, lambda img: img


def _cartoon(c: _Clip) -> _Look:
    import numpy as np

    s = c.scale
    steps = c.between(9.0, 5.0)

    def draw(img):
        img = np.clip(img, 0, 1)
        flat = _smooth_regions(img, s, 5, 0.11)
        grey = _luma(flat)
        # Cel shading: the light in bands, the colour left whole.
        at = grey * steps
        band = np.floor(at)
        level = (band + _ramp(at - band, 0.40, 0.60) + 0.0) / steps
        shaded = flat * ((0.15 * grey + 0.85 * level + 0.02) / np.maximum(grey, 0.04))[..., None]
        shaded = _saturate(np.clip(shaded, 0, 1), c.between(1.25, 1.65))
        shaded = np.clip(shaded, 0, 1) ** 0.92
        pen = _lines(_luma(_smooth_regions(img, s, 1, 0.08)), c.between(1.0, 1.7) * s,
                     level=c.between(0.014, 0.008), soft=0.012)
        return shaded * (1.0 - (1.0 - pen) * c.between(0.7, 0.92))[..., None]

    return draw, lambda img: img


def _to_bytes(img: "np.ndarray") -> "np.ndarray":
    import numpy as np

    return np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)


# The ids match config.VIDEO_STUDIO_STYLE_PRESETS, which holds their names.
LOOKS: Dict[str, Callable[[_Clip], _Look]] = {
    "cinematic": _cinematic,
    "watercolor": _watercolor,
    "oil_painting": _oil_painting,
    "comic_ink": _comic_ink,
    "vector": _vector,
    "cartoon": _cartoon,
}
# The looks that choose their colours from frames sampled across the clip.
PALETTE_LOOKS = frozenset({"comic_ink", "vector"})


class StyleFilter:
    """One look over one clip. Call it with each frame, in order."""

    def __init__(self, look: str, strength: float, size: Tuple[int, int],
                 samples: Sequence["np.ndarray"] = (), *, letterbox: bool = False) -> None:
        if look in PALETTE_LOOKS and not len(samples):
            raise ValueError(f"the '{look}' look needs sample frames to choose its colours from")
        clip = _Clip(size, min(1.0, max(0.0, float(strength))), samples)
        self._filter, self._finish = LOOKS[look](clip)
        self._steady = _Steady(clip.scale)
        self._bar = 0
        if letterbox:  # 2.39:1 bars over the picture: the clip keeps its size
            self._bar = max(0, int(round((clip.height - clip.width / 2.39) / 2)))

    def __call__(self, frame: "np.ndarray") -> "np.ndarray":
        styled = self._steady.result(self._filter(self._steady.source(frame)))
        out = _to_bytes(self._finish(styled))
        if self._bar:
            out[:self._bar] = 0
            out[-self._bar:] = 0
        return out
