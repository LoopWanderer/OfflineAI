"""multiview.py -- Virtual Staging multi-view: consistent angles + optional sweep (Task 3.4).

`01_PROJECT_DESIGN.md` §4.2b row "Multi-view staging" (Flux.1-dev **GGUF Q5_K_S**
+ depth ControlNet, **seed/style locked**; Wan2.2 sweep) and §4.4's HONEST LIMIT
("no free-roam 3D walkthrough from one photo"); `02_DEVELOPMENT_PLAN.md` Phase 3
risk "Single-photo 3D navigation -> multi-view = consistent stills + short clip;
say so in UI". Two features under one honest promise -- consistent extra STILLS +
a short CLIP, NOT a 3D walkthrough:

  1. **ANGLES.** From the staged result, generate N alternate viewpoints by
     WARPING the staged still and the room's depth map as a MODEST camera move
     (small translations/rotations only -- the plausible range is documented in
     `plan_angles` and enforced by `plan_angles`/`AnglePlan`), then RE-RENDERING
     with the **SAME seed, style prompt, LoRAs, and ControlNet stack LOCKED** so
     the furnishing stays consistent across angles (the risk-register mitigation).
     Runs on the shared Flux.1-dev GGUF Q5_K_S control base (`image_control`) +
     Union depth ControlNet conditioned on the WARPED depth map, starting from the
     WARPED still (KI-115 option C: `warp_angle_inputs`): the strip the move
     uncovers is filled and re-rendered fully, the rest gets a light touch (a
     per-pixel DifferentialDiffusion mask); Q4_K_M on OOM (exactly like Task-3.2
     staging). The per-angle re-render is a full ControlNet render, so multiple
     angles run one after another on the resident base (no reload).

  2. **SWEEP (optional).** Feed the staged still into Wan2.2 TI2V-5B (GGUF Q8) for
     a short (~3-5s) gentle camera-sweep clip. Wan needs ~12-14GB and CANNOT
     co-reside with the ~14GB Flux stack, so the Model Manager UNLOADS the Flux
     control base first, loads Wan, and reloads the control base on return -- an
     explicit, logged load-swap orchestrated by the service (the ColQwen-ingest
     precedent). Gated behind `sweep_capability()` so the button degrades
     gracefully until Phase 7 installs Wan.

The honest limit made concrete: a single photo carries no true 3D, so only a
MODEST parallax is believable -- beyond the documented range the depth warp tears
(disocclusion holes the re-render cannot invent). The angle presets stay within
the range; the UI says so verbatim-close (`IMAGE_STUDIO_MULTIVIEW_HONEST_LIMIT`).

Sandbox seam (`dev_phases/01_SANDBOX_WORKFLOW.md` §1-2): the ONLY engine
touchpoints are the re-render (`multiview.json`) and the sweep (`sweep.json`) via
`comfy_driver.run_workflow`. Following the structure.py / place_furniture.py mock
philosophy, both ALSO carry a genuinely-representative pure-Pillow mock derived
from the ACTUAL staged still -- an angle is the warped, filled still the real
render starts from (`warp_angle_inputs`, the SAME transform as its depth map), so
the sandbox angles move exactly as the real ones do, and the sweep is a gentle
"Ken Burns" pan/zoom animated WebP (a real short clip). Everything else -- angle
planning + range clamping, the depth-map warp, the seed/style/LoRA/ControlNet
lock, the sequential per-angle orchestration, the Q4_K_M fallback, and the sweep
capability gate -- runs FOR REAL in the sandbox. Real Flux depth-locked re-render
quality, real Wan2.2 clip quality, measured VRAM, and the real Flux<->Wan swap on
hardware are Phase-8 ledger rows (`docs/DEFERRED_VERIFICATION.md`). OS-agnostic
(`pathlib`); no model file is ever downloaded here.
"""

from __future__ import annotations

import io
import logging
import math
import os
import random
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Sequence, Tuple

from backend import comfy_driver, config
from backend.products.image_studio.virtual_staging import staging, structure

if TYPE_CHECKING:  # PIL / numpy / cv2 imported lazily inside functions (structure.py precedent)
    import numpy as np
    from PIL.Image import Image as PILImage

log = logging.getLogger("offline_ai.image_studio.virtual_staging.multiview")

# The re-render + sweep recipes live alongside this module.
WORKFLOWS_DIR = Path(__file__).resolve().parent / "workflows"

# A ComfyUI progress-event callback (same shape staging.py / service.py use).
ProgressFn = Callable[[comfy_driver.ProgressEvent], None]

# Sandbox-only forced-OOM sentinel node id for the multiview recipes (mirrors
# staging._MOCK_OOM_NODE_ID) -- so the documented Q5_K_S->Q4_K_M fallback is
# exercised for real in the sandbox by raising the resolution. Never in real mode.
_MOCK_OOM_NODE_ID = "__mock_multiview_oom__"

# The inset margin (fraction of each edge) the MOCK SWEEP's Ken-Burns window
# leaves as headroom so its pan/zoom frames sample from inside the image (no
# black edge). The ANGLES no longer use it (KI-115): an inset window magnified
# every angle 1.15-1.45x and made "step back" zoom in; they use the full-frame
# warp (`warp_full_frame`) and fill the strip the move uncovers instead.
_VIEW_INSET = 0.12

# FLUX's sigma shift (ComfyUI's flux1-dev model sampling, simple scheduler): it
# converts an img2img denoise into the DifferentialDiffusion mask value with the
# same effect (`denoise_mask_value`).
_FLUX_SIGMA_SHIFT = 1.15

# The long edge (px) the still's uncovered strip is inpainted at (`_fill_uncovered`).
_FILL_MAX_EDGE = 512

# The depth map's continuation into the uncovered strip (`_extend_slope`,
# `warp_depth_map`), in px at a 1024 px long edge: the edge's slope is measured
# over the last BAND px and smoothed along the edge (Gaussian SMOOTH px), capped
# at CAP levels per px, and eased off over EASE px.
_DEPTH_SLOPE_BAND_PX = 24
_DEPTH_EDGE_SMOOTH_PX = 24.0
_DEPTH_SLOPE_CAP = 1.5
_DEPTH_EASE_PX = 64.0


class MultiviewError(ValueError):
    """A bad multi-view request (unknown style/room/palette, an undecodable
    staged still, a bad angle count). Surfaced by the service as a 422."""


class SweepUnavailableError(RuntimeError):
    """The camera sweep was requested but Wan2.2 is not available (not installed
    yet, or disabled). The service maps this to a clean 409 so the button gates
    gracefully rather than 500-ing (the Task-3.4 "or the button is cleanly
    gated")."""


# ===========================================================================
# Small atomic-write helpers (mirror place_furniture.py's / structure.py's)
# ===========================================================================


def _write_bytes_atomic(data: bytes, path: Path) -> None:
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{threading.get_ident()}")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _save_atomic(image: "PILImage", path: Path, *, fmt: str = "PNG", **save_kwargs) -> None:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, **save_kwargs)
    _write_bytes_atomic(buffer.getvalue(), path)


# ===========================================================================
# Angle planning -- the documented plausible viewpoint range
# ===========================================================================


@dataclass(frozen=True)
class AnglePlan:
    """One alternate viewpoint: a MODEST camera move within the plausible range
    (§4.4's honest limit made concrete). `pan`/`tilt` are horizontal/vertical
    camera shifts as a fraction of the frame; `yaw` is a small horizontal turn in
    degrees (the keystone a real camera turn makes, `_full_view_quad`); `zoom` is
    a gentle dolly in/out as a scale factor around 1.0. All are already CLAMPED to the configured range by
    `plan_angles`, so a downstream warp can trust them."""

    key: str
    label: str
    pan: float
    tilt: float
    yaw: float
    zoom: float

    def to_public(self) -> Dict[str, object]:
        return {
            "key": self.key,
            "label": self.label,
            "pan": round(self.pan, 4),
            "tilt": round(self.tilt, 4),
            "yaw": round(self.yaw, 4),
            "zoom": round(self.zoom, 4),
        }

    @property
    def is_identity(self) -> bool:
        """True iff this angle is (essentially) the original viewpoint -- no move."""
        return (
            abs(self.pan) < 1e-6
            and abs(self.tilt) < 1e-6
            and abs(self.yaw) < 1e-6
            and abs(self.zoom) < 1e-6
        )


def _clampf(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def angle_presets() -> List[Dict[str, object]]:
    """The named angle presets the UI's "generate angles" button offers, in
    order (JSON-safe `{key, label}`), so the frontend can show which shifts it
    will render. The move magnitudes stay server-side (already range-bounded)."""
    return [
        {"key": str(a.get("key")), "label": str(a.get("label", a.get("key")))}
        for a in config.IMAGE_STUDIO_MULTIVIEW_ANGLES
    ]


def _clamp_angle(raw: Dict[str, object]) -> AnglePlan:
    """Clamp a raw angle spec to the DOCUMENTED plausible range (the honest limit
    enforced in code): pan/tilt/zoom to +/- their max fraction, yaw to +/- the max
    degrees. So even an out-of-range config/request can never ask for an
    implausible warp that would tear the geometry."""
    return AnglePlan(
        key=str(raw.get("key", "angle")),
        label=str(raw.get("label", raw.get("key", "Angle"))),
        pan=_clampf(raw.get("pan", 0.0) or 0.0,
                    -config.IMAGE_STUDIO_MULTIVIEW_MAX_PAN, config.IMAGE_STUDIO_MULTIVIEW_MAX_PAN),
        tilt=_clampf(raw.get("tilt", 0.0) or 0.0,
                     -config.IMAGE_STUDIO_MULTIVIEW_MAX_TILT, config.IMAGE_STUDIO_MULTIVIEW_MAX_TILT),
        yaw=_clampf(raw.get("yaw", 0.0) or 0.0,
                    -config.IMAGE_STUDIO_MULTIVIEW_MAX_YAW_DEG, config.IMAGE_STUDIO_MULTIVIEW_MAX_YAW_DEG),
        zoom=_clampf(raw.get("zoom", 0.0) or 0.0,
                     -config.IMAGE_STUDIO_MULTIVIEW_MAX_ZOOM, config.IMAGE_STUDIO_MULTIVIEW_MAX_ZOOM),
    )


def plausible_range() -> Dict[str, float]:
    """The documented plausible viewpoint range, JSON-safe -- surfaced to the UI
    (and the tests) so "modest translations/rotations only" is concrete, not
    vague. Beyond this a single photo cannot be believably re-projected."""
    return {
        "max_pan": config.IMAGE_STUDIO_MULTIVIEW_MAX_PAN,
        "max_tilt": config.IMAGE_STUDIO_MULTIVIEW_MAX_TILT,
        "max_yaw_deg": config.IMAGE_STUDIO_MULTIVIEW_MAX_YAW_DEG,
        "max_zoom": config.IMAGE_STUDIO_MULTIVIEW_MAX_ZOOM,
    }


def resolve_angle_count(count: Optional[int]) -> int:
    """Normalise the requested extra-angle count to [1, MAX], defaulting to the
    configured default (3 -- the Task-3.4 "3 extra angles per room")."""
    if count is None:
        return config.IMAGE_STUDIO_MULTIVIEW_DEFAULT_ANGLES
    try:
        n = int(count)
    except (TypeError, ValueError) as exc:
        raise MultiviewError(f"angle count must be an integer, got {count!r}") from exc
    if n < 1:
        raise MultiviewError("angle count must be at least 1")
    return min(n, config.IMAGE_STUDIO_MULTIVIEW_MAX_ANGLES)


def plan_angles(count: Optional[int] = None) -> List[AnglePlan]:
    """The N alternate viewpoints to render, clamped to the plausible range.

    Takes the first `count` (default 3) configured presets -- each a MODEST camera
    move (a small pan/tilt/yaw/zoom well within the honest range). If `count`
    exceeds the number of presets, later angles cycle the presets with a gentle
    magnitude ramp so a large request still yields DISTINCT viewpoints without
    ever leaving the plausible range (the clamp guarantees it)."""
    n = resolve_angle_count(count)
    presets = list(config.IMAGE_STUDIO_MULTIVIEW_ANGLES)
    if not presets:  # defensive: an empty override -> a single gentle pan
        presets = [{"key": "pan_right", "label": "Pan right", "pan": 0.06,
                    "tilt": 0.0, "yaw": 3.0, "zoom": 0.0}]
    out: List[AnglePlan] = []
    for i in range(n):
        base = dict(presets[i % len(presets)])
        if i >= len(presets):
            # Second lap: nudge the magnitude so the extra angle is distinct from
            # its first-lap twin (still clamped to range below).
            ramp = 1.0 + 0.4 * (i // len(presets))
            for f in ("pan", "tilt", "yaw", "zoom"):
                base[f] = (base.get(f, 0.0) or 0.0) * ramp
            base["key"] = f"{base.get('key', 'angle')}_{i}"
        out.append(_clamp_angle(base))
    return out


# ===========================================================================
# The mock sweep's Ken-Burns window -- a modest sub-window -> full frame
# ===========================================================================


def _view_quad(width: int, height: int, angle: AnglePlan) -> Tuple[float, ...]:
    """The SOURCE quadrilateral (in input pixels) that PIL's QUAD transform maps
    onto the full output frame for the MOCK SWEEP's Ken-Burns frames.

    A shifted/scaled sub-window of the image is stretched to the full frame, so
    the clip pans and dollies WITHOUT a black border (the window stays inside the
    image thanks to `_VIEW_INSET` headroom + a final clamp). The angles do not use
    this (KI-115): see `_full_view_quad`. Returned as PIL's 8-tuple in QUAD order:
    upper-left, lower-left, lower-right, upper-right.

      * zoom > 0 (step closer) -> a SMALLER central window (magnify);
        zoom < 0 (step back)   -> a LARGER window.
      * pan  > 0 (camera right) -> sample from further right (scene moves left).
      * tilt > 0 (camera down)  -> sample from lower down.
      * yaw  != 0 -> a horizontal keystone (one vertical edge wider) so the frame
        reads as a small turn, not just a slide.
    """
    m = _VIEW_INSET
    cx, cy = width / 2.0, height / 2.0
    left, right = m * width, (1.0 - m) * width
    top, bottom = m * height, (1.0 - m) * height

    # zoom about the centre (contract for step-in, expand for step-back).
    scale = 1.0 - angle.zoom
    def _zoom(x: float, y: float) -> Tuple[float, float]:
        return (cx + (x - cx) * scale, cy + (y - cy) * scale)

    tl = _zoom(left, top)
    tr = _zoom(right, top)
    br = _zoom(right, bottom)
    bl = _zoom(left, bottom)

    # pan / tilt: slide the whole window.
    dx, dy = angle.pan * width, angle.tilt * height
    tl = (tl[0] + dx, tl[1] + dy)
    tr = (tr[0] + dx, tr[1] + dy)
    br = (br[0] + dx, br[1] + dy)
    bl = (bl[0] + dx, bl[1] + dy)

    # yaw: horizontal keystone -- push the left corners left and right corners
    # right (widen one vertical edge) so the shift reads as a turn.
    yaw_shift = (angle.yaw / 45.0) * (right - left) * 0.5
    tl = (tl[0] - yaw_shift, tl[1])
    bl = (bl[0] - yaw_shift, bl[1])
    tr = (tr[0] + yaw_shift, tr[1])
    br = (br[0] + yaw_shift, br[1])

    def _clamp(pt: Tuple[float, float]) -> Tuple[float, float]:
        return (min(max(pt[0], 0.0), float(width)), min(max(pt[1], 0.0), float(height)))

    tl, bl, br, tr = _clamp(tl), _clamp(bl), _clamp(br), _clamp(tr)
    # PIL QUAD order: upper-left, lower-left, lower-right, upper-right.
    return (tl[0], tl[1], bl[0], bl[1], br[0], br[1], tr[0], tr[1])


def _warp_view(image: "PILImage", angle: AnglePlan) -> "PILImage":
    """One Ken-Burns frame of the mock sweep (pure Pillow, borderless, bicubic)."""
    from PIL import Image

    quad = _view_quad(image.width, image.height, angle)
    return image.transform(
        (image.width, image.height), Image.QUAD, quad, resample=Image.BICUBIC
    )


# ===========================================================================
# The angle warp -- the whole frame moved as a camera would (KI-115 option C)
# ===========================================================================


def _full_view_quad(width: int, height: int, angle: AnglePlan) -> Tuple[float, ...]:
    """The SOURCE quadrilateral (PIL QUAD order: upper-left, lower-left,
    lower-right, upper-right) that maps the WHOLE frame to `angle`'s viewpoint.

    The identity angle is the frame itself, so a move shows the room from the
    moved camera at the photo's own scale (no magnification):

      * yaw  -- a real turn about the camera's vertical axis: each output corner
        is a ray rotated by `yaw` degrees and projected back with the focal
        length of a `IMAGE_STUDIO_MULTIVIEW_HFOV_DEG` lens, so one side of the
        frame grows taller than the other (a keystone), not a sideways stretch;
      * zoom -- scales about the centre: > 0 steps in (a smaller window,
        magnified), < 0 steps back (a larger window, so more of the room shows);
      * pan / tilt -- slide the frame (pan > 0 = camera right, the scene moves
        left; tilt > 0 = camera down).

    Corners may land outside the image: the strip they uncover is what
    `warp_full_frame` reports as not valid and `_fill_uncovered` fills."""
    focal = (width / 2.0) / math.tan(math.radians(config.IMAGE_STUDIO_MULTIVIEW_HFOV_DEG / 2.0))
    cx, cy = width / 2.0, height / 2.0
    theta = math.radians(angle.yaw)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    scale = 1.0 - angle.zoom
    dx, dy = angle.pan * width, angle.tilt * height

    def _corner(x: float, y: float) -> Tuple[float, float]:
        rx, ry = (x - cx) / focal, (y - cy) / focal
        sx = rx * cos_t + sin_t
        sz = -rx * sin_t + cos_t
        px, py = cx + focal * sx / sz, cy + focal * ry / sz
        px, py = cx + (px - cx) * scale, cy + (py - cy) * scale
        return px + dx, py + dy

    ul, ll, lr, ur = (_corner(0.0, 0.0), _corner(0.0, float(height)),
                      _corner(float(width), float(height)), _corner(float(width), 0.0))
    return (ul[0], ul[1], ll[0], ll[1], lr[0], lr[1], ur[0], ur[1])


def warp_full_frame(image: "PILImage", angle: AnglePlan) -> Tuple["PILImage", "np.ndarray"]:
    """Warp `image` to `angle`'s viewpoint over the whole frame (bicubic).
    Returns `(warped, valid)`: `valid` is a bool HxW array, False over the strip
    the move uncovered (black in `warped` until `_fill_uncovered` fills it)."""
    import numpy as np
    from PIL import Image

    quad = _full_view_quad(image.width, image.height, angle)
    warped = image.transform(image.size, Image.QUAD, quad, resample=Image.BICUBIC)
    coverage = Image.new("L", image.size, 255).transform(
        image.size, Image.QUAD, quad, resample=Image.BILINEAR, fillcolor=0
    )
    return warped, np.asarray(coverage) >= 250


def _fill_uncovered(image: "PILImage", valid: "np.ndarray") -> "PILImage":
    """Fill the still's uncovered strip by Telea inpainting (OpenCV): it
    continues the nearby colours, so a wall runs on into the strip instead of
    ending in a black edge. (The depth map is not filled this way: see
    `warp_depth_map`.)

    The inpaint runs at a long edge of at most `_FILL_MAX_EDGE` px and only the
    hole takes the upscaled fill (the real pixels are untouched): a full-size
    Telea took ~0.3-0.8 s per image on the pod, and the detail it adds is not
    used -- the strip sits under mask value 1.0, where the sampler starts from
    pure noise. A low-res pixel counts as hole
    unless every full-res pixel under it is real, so the fill is never mixed
    with the warp's black border."""
    import cv2
    import numpy as np
    from PIL import Image

    if valid.all():
        return image
    pixels = np.ascontiguousarray(np.asarray(image.convert("RGB")))
    height, width = valid.shape
    hole = cv2.dilate((~valid).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    factor = max(1, int(math.ceil(max(width, height) / float(_FILL_MAX_EDGE))))
    small_w, small_h = max(1, width // factor), max(1, height // factor)
    small = cv2.resize(pixels, (small_w, small_h), interpolation=cv2.INTER_AREA)
    small_hole = cv2.resize(hole.astype(np.uint8), (small_w, small_h),
                            interpolation=cv2.INTER_AREA) if factor == 1 else (
        cv2.dilate(hole.astype(np.uint8), np.ones((factor, factor), np.uint8))
        [factor // 2::factor, factor // 2::factor][:small_h, :small_w])
    filled_small = cv2.inpaint(small, (small_hole > 0).astype(np.uint8) * 255,
                               config.IMAGE_STUDIO_MULTIVIEW_FILL_RADIUS_PX, cv2.INPAINT_TELEA)
    filled = cv2.resize(filled_small, (width, height), interpolation=cv2.INTER_LINEAR)
    out = pixels.copy()
    out[hole] = filled[hole]
    return Image.fromarray(out)


def denoise_mask_value(denoise: float) -> float:
    """The DifferentialDiffusion mask value equivalent to an img2img at `denoise`
    on FLUX (simple scheduler, sigma shift `_FLUX_SIGMA_SHIFT`): with the sampler
    at denoise 1.0, a pixel whose mask value is m stays pinned to the noised
    start image until the sigma falls to m, which is where an img2img at
    `denoise` starts. 0.45 -> 0.721; 1.0 -> 1.0."""
    d = min(max(float(denoise), 1e-4), 1.0)
    if d >= 1.0:
        return 1.0
    e = math.exp(_FLUX_SIGMA_SHIFT)
    return e / (e + (1.0 / d - 1.0))


def _scaled_px(px: int, image_size: Tuple[int, int]) -> int:
    """A pixel size given for a 1024 px long edge, scaled to `image_size`."""
    return max(0, int(round(px * max(image_size) / 1024.0)))


def denoise_mask(valid: "np.ndarray", interior: float) -> "PILImage":
    """The per-pixel denoise mask (RGB, white = re-render fully): `interior` (the
    light touch, `denoise_mask_value(options.denoise)`) where the warped still
    is real, rising to the mask value of `IMAGE_STUDIO_MULTIVIEW_EDGE_DENOISE`
    (1.0 by default: from pure noise) over the uncovered strip grown by
    `IMAGE_STUDIO_MULTIVIEW_EDGE_GROW_PX` and feathered by
    `..._EDGE_FEATHER_PX` -- so the fill and the seam next to it are redrawn
    as part of the room rather than kept as a smear."""
    import cv2
    import numpy as np
    from PIL import Image

    size = (valid.shape[1], valid.shape[0])
    grow, feather = (_scaled_px(config.IMAGE_STUDIO_MULTIVIEW_EDGE_GROW_PX, size),
                     _scaled_px(config.IMAGE_STUDIO_MULTIVIEW_EDGE_FEATHER_PX, size))
    empty = (~valid).astype(np.uint8)
    if grow and empty.any():
        empty = cv2.dilate(empty, np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))
    strip = empty.astype(np.float32)
    if feather and empty.any():
        k = 2 * int(2 * feather) + 1
        strip = np.clip(cv2.GaussianBlur(strip, (k, k), feather) * 2.0, 0.0, 1.0)
    edge = denoise_mask_value(config.IMAGE_STUDIO_MULTIVIEW_EDGE_DENOISE)
    mask = np.maximum(float(interior), strip * edge)
    return Image.fromarray((mask * 255.0).round().astype(np.uint8)).convert("RGB")


def _open_rgb(path: Path, what: str) -> "PILImage":
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(path) as opened:
            return opened.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise MultiviewError(f"could not read the {what} ({exc})") from exc


def _extend_slope(values: "np.ndarray", pad: int, axis: int, scale: float) -> "np.ndarray":
    """`values` (a 2-D depth map, float, 0-255) grown by `pad` px at both ends of
    `axis`. Each new pixel carries on the edge's slope, eased off: at k px out
    it is `edge + slope * L * (1 - exp(-k / L))`, so the slope runs on unbroken
    at the edge (no crease) and levels off over L = `_DEPTH_EASE_PX` px. The
    slope is capped at `_DEPTH_SLOPE_CAP` and smoothed along the edge, so a leaf
    or a chair leg touching the frame can't throw a streak across the strip, and
    L shrinks where the map would otherwise run past 0 or 255, so it never
    clips. `scale` is the map's long edge / 1024 (the constants are given for
    1024 px)."""
    import cv2
    import numpy as np

    if pad <= 0:
        return values
    a = np.moveaxis(values, axis, -1)
    n = a.shape[-1]
    band = max(1, min(int(round(_DEPTH_SLOPE_BAND_PX * scale)), n - 5))
    sigma = max(0.5, _DEPTH_EDGE_SMOOTH_PX * scale)
    ease = max(1.0, _DEPTH_EASE_PX * scale)
    cap = _DEPTH_SLOPE_CAP / max(scale, 1e-6)
    k = np.arange(1, pad + 1, dtype=np.float32)

    def _smooth(col: "np.ndarray") -> "np.ndarray":
        return cv2.GaussianBlur(np.ascontiguousarray(col, dtype=np.float32).reshape(-1, 1),
                                (1, 0), sigma).reshape(col.shape)

    def _side(edge: "np.ndarray", inner: "np.ndarray") -> "np.ndarray":
        # `edge` is the mean of the last 4 px, centred 1.5 px inside the last one
        slope = np.clip(_smooth((edge - inner) / band), -cap, cap)
        e = np.clip(_smooth(edge) + 1.5 * slope, 0.0, 255.0)
        room = np.maximum(np.where(slope > 0, 255.0 - e, e), 0.0)
        length = np.clip(room / np.maximum(np.abs(slope), 1e-6), 1e-3, ease)
        return e[..., None] + (slope * length)[..., None] * (
            1.0 - np.exp(-k / length[..., None]))

    lo = _side(a[..., :4].mean(-1), a[..., band:band + 4].mean(-1))[..., ::-1]
    hi = _side(a[..., -4:].mean(-1), a[..., n - band - 4:n - band].mean(-1))
    return np.moveaxis(np.concatenate([lo, a, hi], axis=-1), -1, axis)


def warp_depth_map(depth_path: Path, angle: AnglePlan, *, out_path: Path) -> Path:
    """Warp the room's depth map to `angle`'s viewpoint (the full-frame camera
    move), then save it. This is the geometry the depth ControlNet re-renders
    from -- shifting the depth (not inventing new depth) is what keeps the
    multi-view HONEST: a modest re-projection of the one photo's geometry, never
    a fabricated 3D scene. Same in mock and real mode.

    The strip the move uncovers is NOT inpainted like the still's: a flat fill
    leaves a crease where the depth ramp stops, and the ControlNet draws that
    crease as a frame or moulding line around the picture (the 2026-12-10 app
    runs). Instead the map is first grown past its edges by carrying each edge's
    slope on and easing it off (`_extend_slope`) -- a wall, floor or ceiling is
    a plane, whose depth map is close to linear in the image -- and the grown
    map is warped, so the strip continues the planes it borders."""
    import numpy as np
    from PIL import Image

    depth = _open_rgb(depth_path, "depth map").convert("L")
    width, height = depth.size
    scale = max(width, height) / 1024.0
    quad = _full_view_quad(width, height, angle)
    xs, ys = quad[0::2], quad[1::2]
    pad_x = int(math.ceil(max(0.0, -min(xs), max(xs) - width))) + 2
    pad_y = int(math.ceil(max(0.0, -min(ys), max(ys) - height))) + 2
    grown = _extend_slope(np.asarray(depth, dtype=np.float32), pad_x, axis=1, scale=scale)
    grown = _extend_slope(grown, pad_y, axis=0, scale=scale)
    shifted = tuple(v + (pad_x if i % 2 == 0 else pad_y) for i, v in enumerate(quad))
    warped = Image.fromarray(np.ascontiguousarray(grown, dtype=np.float32), mode="F").transform(
        (width, height), Image.QUAD, shifted, resample=Image.BILINEAR)
    out = np.clip(np.asarray(warped, dtype=np.float32), 0.0, 255.0).round().astype(np.uint8)
    _save_atomic(Image.fromarray(out).convert("RGB"), out_path)
    return out_path


@dataclass(frozen=True)
class AngleInputs:
    """What one angle's re-render starts from (all saved under the job's dir)."""

    start_path: Path      # the staged still warped to the angle, uncovered strip filled
    depth_path: Path      # the depth map warped the same way
    mask_path: Path       # the per-pixel denoise mask (white = re-render fully)
    uncovered: float      # the fraction of the frame the move uncovered


def warp_angle_inputs(
    staged_still_path: Path, depth_path: Path, angle: AnglePlan, *,
    denoise: float, save_dir: Path, index: int,
) -> AngleInputs:
    """Make one angle's inputs (KI-115 option C): the staged still and its depth
    map warped as the camera move, the uncovered strip filled, and the denoise
    mask that re-renders that strip fully and the rest at `denoise`. The real
    path starts its render from `start_path`; the mock returns it as the angle."""
    still = _open_rgb(staged_still_path, "staged still")
    warped, valid = warp_full_frame(still, angle)
    start_path = save_dir / f"angle_{index:02d}_start.png"
    _save_atomic(_fill_uncovered(warped, valid), start_path)
    mask_path = save_dir / f"angle_{index:02d}_mask.png"
    _save_atomic(denoise_mask(valid, denoise_mask_value(denoise)), mask_path)
    depth_out = warp_depth_map(depth_path, angle, out_path=save_dir / f"angle_{index:02d}_depth.png")
    return AngleInputs(start_path=start_path, depth_path=depth_out, mask_path=mask_path,
                       uncovered=float(1.0 - valid.mean()))


# ===========================================================================
# Peak-VRAM estimates (reuse the shared control-base estimates)
# ===========================================================================


def base_vram_gb(base: str) -> float:
    """The resident Flux control-base footprint estimate for the GGUF quant used
    (shared with staging: multi-view runs on the SAME `image_control` base)."""
    return staging.base_vram_gb(base)


def angle_pass_vram_gb(base: str) -> float:
    """One angle's re-render peak = the control base + the single depth ControlNet
    (no IP-Adapter) -- comfortably < 16GB, like a Task-3.2 geometry pass without
    the second ControlNet."""
    return round(base_vram_gb(base) + config.IMAGE_STUDIO_CN_CONTROLNET_VRAM_GB, 2)


def sweep_vram_gb() -> float:
    """The estimated peak while the Wan sweep renders -- MODEL_TABLE['video'] (the
    Flux stack is UNLOADED first, so the two bases never stack)."""
    return round(config.MODEL_TABLE[config.IMAGE_STUDIO_SWEEP_KEY].vram_gb, 2)


# ===========================================================================
# The locked re-render options (seed / style / LoRA / ControlNet all locked)
# ===========================================================================


@dataclass
class MultiviewOptions:
    """A validated multi-view request the orchestrator runs (built by `plan()`).

    The consistency contract: `seed`, `prompt` (carrying the locked style +
    palette), `lora`, `depth_strength` and `denoise` are LOCKED and shared across
    EVERY angle, so the N re-renders read as one room (Phase-3 risk mitigation)."""

    seed: int
    style: str
    room: str
    palette: str
    prompt: str
    negative_prompt: str
    denoise: float
    depth_strength: float
    guidance: float
    angle_count: int
    lora: Optional[staging.StyleLora]

    def to_public(self) -> Dict[str, object]:
        return {
            "seed": self.seed,
            "style": self.style,
            "room": self.room,
            "palette": self.palette,
            "prompt": self.prompt,
            "denoise": self.denoise,
            "depth_strength": self.depth_strength,
            "guidance": self.guidance,
            "angle_count": self.angle_count,
            "lora": self.lora.filename if self.lora else None,
            "lora_strength": self.lora.strength if self.lora else None,
            "seed_locked": True,
            "style_locked": True,
        }


def build_prompt(style: str, palette: str) -> str:
    """The re-render prompt: the consistency-focused base
    (`IMAGE_STUDIO_MULTIVIEW_PROMPT`) + the SAME style + palette fragments that
    produced the staged still, so the LOCKED style carries across angles. The
    per-angle camera MOVE is carried entirely by the warped depth map, so the
    prompt names no viewpoint (it must be identical for every angle)."""
    style_fragment = staging._fragment(config.IMAGE_STUDIO_STAGING_STYLE_PRESETS, style)
    palette_fragment = staging._fragment(config.IMAGE_STUDIO_STAGING_PALETTES, palette)
    text = f"{config.IMAGE_STUDIO_MULTIVIEW_PROMPT}, {style_fragment}, {palette_fragment}"
    return staging._clean_prompt(text)


def plan(
    *,
    style: Optional[str] = None,
    room: Optional[str] = None,
    palette: Optional[str] = None,
    lora_filename: Optional[str] = None,
    angle_count: Optional[int] = None,
    seed: Optional[int] = None,
) -> MultiviewOptions:
    """Validate + normalise a multi-view request into `MultiviewOptions` (pure --
    no engine, no I/O beyond the LoRA store existence check). The style/room/
    palette/LoRA are the staging selections that produced the staged still, so the
    re-render locks the SAME look; `seed` (from the staging job) is locked across
    all angles (a fresh one is chosen once if omitted). Raises `MultiviewError`."""
    try:
        style_key = staging.resolve_style(style)
        room_key = staging.resolve_room(room)
        palette_key = staging.resolve_palette(palette)
    except staging.StagingError as exc:
        raise MultiviewError(str(exc)) from exc
    count = resolve_angle_count(angle_count)
    return MultiviewOptions(
        seed=int(seed) if seed is not None else random.randint(0, 2**32 - 1),
        style=style_key,
        room=room_key,
        palette=palette_key,
        prompt=build_prompt(style_key, palette_key),
        negative_prompt=config.IMAGE_STUDIO_MULTIVIEW_NEGATIVE_PROMPT,
        denoise=round(config.IMAGE_STUDIO_MULTIVIEW_DENOISE, 4),
        depth_strength=round(config.IMAGE_STUDIO_MULTIVIEW_DEPTH_STRENGTH, 4),
        guidance=round(config.IMAGE_STUDIO_MULTIVIEW_GUIDANCE, 4),
        angle_count=count,
        lora=staging.resolve_style_lora(style_key, override_filename=lora_filename),
    )


# ===========================================================================
# The re-render seam -- one Q5_K_S pass with the Q4_K_M OOM fallback (§4.3)
# ===========================================================================


def _q4km_variant(workflow: Dict[str, dict]) -> Dict[str, dict]:
    """A copy of the multiview recipe with the diffusion loader's `unet_name`
    swapped to the lighter Q4_K_M quant (the shared control-base OOM fallback)."""
    return comfy_driver.inject_params(
        workflow, {"title:Load Diffusion Model": {"unet_name": config.IMAGE_STUDIO_CN_Q4KM_UNET}}
    )


def _should_force_mock_oom(width: int, height: int) -> bool:
    """Sandbox only: at/above the Q5_K_S OOM edge, force the MOCK ComfyUI to OOM
    on the Q5_K_S primary so the documented Q5_K_S->Q4_K_M fallback is exercised
    for real (mirrors staging._should_force_mock_oom). Never fires in real mode."""
    edge = config.IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX
    return (
        config.component_mode("comfy") == "mock"
        and edge > 0
        and max(width, height) >= edge
    )


def _multiview_workflow_path(*, with_lora: bool) -> Path:
    base = config.IMAGE_STUDIO_MULTIVIEW_WORKFLOW
    name = f"{base}_lora" if with_lora else base
    return WORKFLOWS_DIR / f"{name}.json"


def _render_params(options: MultiviewOptions, working: Tuple[int, int]) -> Dict[str, dict]:
    """The per-angle injection set (title-addressed). The SAME seed/prompt/
    depth-strength are injected for EVERY angle (locked); only the warped inputs
    differ, so the consistency is guaranteed by construction. The sampler runs at
    denoise 1.0: the light touch (`options.denoise`) is carried per pixel by the
    "Denoise Mask" upload through DifferentialDiffusion, so the uncovered strip
    can be re-rendered fully in the same pass."""
    width, height = working
    params: Dict[str, dict] = {
        "title:Positive Prompt": {"text": options.prompt},
        "title:Negative Prompt": {"text": options.negative_prompt},
        "title:Flux Guidance": {"guidance": options.guidance},
        "title:Union Type": {"type": config.IMAGE_STUDIO_MULTIVIEW_UNION_DEPTH_TYPE},
        "title:Apply Union Depth": {"strength": options.depth_strength},
        "title:Resize Input": {"width": width, "height": height},
        "title:Sampler": {"seed": options.seed, "steps": config.IMAGE_STUDIO_MULTIVIEW_STEPS,
                          "denoise": 1.0},
    }
    if options.lora is not None:
        params["title:Style LoRA"] = {
            "lora_name": options.lora.filename, "strength_model": options.lora.strength
        }
    return params


def _real_render_angle(
    *,
    options: MultiviewOptions,
    inputs: AngleInputs,
    working: Tuple[int, int],
    save_dir: Path,
    workflow_name: str,
    on_progress: Optional[ProgressFn],
    force_base: Optional[str],
    force_oom: bool,
) -> Tuple[List[comfy_driver.ComfyImage], str]:
    """REAL path: run the depth-locked re-render recipe (`multiview.json` /
    `_lora`) through the ComfyUI driver -- Flux Q5_K_S + Union depth ControlNet on
    the WARPED depth map, starting from the WARPED still with the per-pixel denoise
    mask (KI-115: the unwarped still kept every angle where it was), with the
    locked seed/style/LoRA -- and the Q5_K_S->Q4_K_M OOM fallback. Returns
    `(images, base_used)`."""
    extra_known = [options.lora.filename] if options.lora else []
    input_images = {
        "title:Staged Image": inputs.start_path,
        "title:Depth Map": inputs.depth_path,
        "title:Denoise Mask": inputs.mask_path,
    }
    params = _render_params(options, working)
    workflow_path = _multiview_workflow_path(with_lora=options.lora is not None)

    if force_base == "q4km":
        wf = _q4km_variant(comfy_driver.load_workflow(workflow_path))
        images = comfy_driver.run_workflow(
            wf, params, input_images=input_images, on_progress=on_progress,
            save_dir=save_dir, workflow_name=workflow_name, extra_known_models=extra_known,
        )
        return images, "Q4_K_M"

    q5 = comfy_driver.load_workflow(workflow_path)
    primary = q5
    if force_oom:
        primary = comfy_driver.add_mock_oom_sentinel(
            comfy_driver.load_workflow(workflow_path), node_id=_MOCK_OOM_NODE_ID
        )
    try:
        images = comfy_driver.run_workflow(
            primary, params, input_images=input_images, on_progress=on_progress,
            save_dir=save_dir, workflow_name=workflow_name, extra_known_models=extra_known,
        )
        return images, "Q5_K_S"
    except comfy_driver.ComfyOutOfMemoryError as exc:
        log.warning("multiview %s: Q5_K_S OOM (%s) -- freeing ComfyUI VRAM and "
                    "retrying on Q4_K_M (%s)", workflow_name,
                    exc.exception_message or "OOM", config.IMAGE_STUDIO_CN_Q4KM_UNET)
        try:
            comfy_driver.get_client().free_memory()
        except Exception:  # noqa: BLE001 -- best-effort; the retry proceeds regardless
            log.debug("free_memory before the Q4_K_M retry failed (continuing)", exc_info=True)
        images = comfy_driver.run_workflow(
            _q4km_variant(q5), params, input_images=input_images, on_progress=on_progress,
            save_dir=save_dir, workflow_name=workflow_name, extra_known_models=extra_known,
        )
        return images, "Q4_K_M"


def _mock_render_angle(inputs: AngleInputs, angle: AnglePlan, out_path: Path) -> Path:
    """MOCK path: the angle is the warped, filled still the REAL render starts
    from (`warp_angle_inputs`) -- the ACTUAL staged room seen from the moved
    camera, at the photo's own scale, with the uncovered strip filled -- so the
    sandbox angles move exactly as the real ones do (KI-115 keeps the two paths
    in step). The real path's light re-render on top is the only difference."""
    _write_bytes_atomic(inputs.start_path.read_bytes(), out_path)
    log.info("[mock multiview] angle '%s' -> %s (the warped start image; %.1f%% uncovered)",
             angle.key, out_path.name, 100.0 * inputs.uncovered)
    return out_path


# ===========================================================================
# The angles orchestrator -- warp depth + re-render per angle, seed/style locked
# ===========================================================================


@dataclass
class MultiviewResult:
    """The N alternate-angle renders + the evidence the service records."""

    images: List[comfy_driver.ComfyImage]
    warped_depths: List[comfy_driver.ComfyImage]
    options: MultiviewOptions
    angles: List[AnglePlan]
    base_used: str
    est_peak_vram_gb: float
    passes: List[dict]


def run_multiview(
    *,
    options: MultiviewOptions,
    maps: structure.StructureMaps,
    save_dir: Path,
    angles: Optional[Sequence[AnglePlan]] = None,
    on_progress: Optional[ProgressFn] = None,
    on_phase: Optional[Callable[[str], None]] = None,
) -> MultiviewResult:
    """Generate the alternate-angle stills from the staged result.

    For each planned angle: WARP the staged still and the room's depth map to
    that modest viewpoint (`warp_angle_inputs`: the whole frame moved as a camera
    would, the uncovered strip filled), then RE-RENDER from the warped still
    through the depth ControlNet -- the strip fully, the rest lightly -- with the
    SAME seed / style prompt / LoRAs / ControlNet stack LOCKED (only the warped
    inputs differ), so every angle reads as the same staged room. Renders run one
    after another on the resident control base (no reload); once one angle
    downgrades to Q4_K_M on OOM, the rest stay on Q4_K_M. The mock returns the
    warped start image itself.

    `maps` (from Task-3.1 structure extraction on the STAGED still) supplies the
    depth map + the working size + the staged still (its cached `source.png`)."""
    working = (maps.working_width, maps.working_height)
    width, height = working
    force_oom = _should_force_mock_oom(width, height)
    plans = list(angles) if angles is not None else plan_angles(options.angle_count)
    mode = config.component_mode("comfy")
    log.info(
        "multiview: %d angle(s) at %dx%d, seed LOCKED %d, style='%s', lora=%s, "
        "light-touch denoise=%.2f (mask %.3f; the uncovered strip 1.0), depth strength=%.2f; "
        "each re-render est %.2fGB (base + depth "
        "CN) < %.0fGB; mode=%s",
        len(plans), width, height, options.seed, options.style,
        options.lora.filename if options.lora else None, options.denoise,
        denoise_mask_value(options.denoise), options.depth_strength, angle_pass_vram_gb("Q5_K_S"),
        config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB, mode,
    )

    images: List[comfy_driver.ComfyImage] = []
    warped_depths: List[comfy_driver.ComfyImage] = []
    passes: List[dict] = []
    base_used = "Q5_K_S"
    for index, angle in enumerate(plans):
        if on_phase:
            on_phase(f"Angle {index + 1}/{len(plans)} — {angle.label} "
                     f"(depth-locked re-render)…")
        # 1. Warp the still + depth map to this viewpoint, fill the uncovered
        #    strip and make the denoise mask (Pillow + OpenCV, both modes).
        inputs = warp_angle_inputs(maps.source_path, maps.depth_path, angle,
                                   denoise=options.denoise, save_dir=save_dir, index=index)
        warped_depths.append(comfy_driver.ComfyImage(
            filename=inputs.depth_path.name,
            data=inputs.depth_path.read_bytes(),
            meta={"angle": angle.key, "kind": "warped_depth"},
        ))

        # 2. Re-render from the warped still with the locked seed/style/LoRA + the
        #    warped depth. Once a prior angle downgraded, this one skips straight
        #    to Q4_K_M.
        force_base = "q4km" if base_used == "Q4_K_M" else None
        p_images, p_base = _real_render_angle(
            options=options,
            inputs=inputs,
            working=working,
            save_dir=save_dir,
            workflow_name=f"multiview_angle_{index:02d}",
            on_progress=on_progress,
            force_base=force_base,
            force_oom=(force_oom and force_base is None),
        )
        if p_base == "Q4_K_M":
            base_used = "Q4_K_M"
        if not p_images:
            raise comfy_driver.ComfyExecutionError(
                f"multiview angle {index} ({angle.key}) produced no image"
            )
        render = p_images[0]

        # 3. In MOCK mode, replace the driver placeholder with the warped start
        #    image -- the ACTUAL staged room from the moved camera, as the real
        #    render starts from it (place_furniture composite precedent). REAL mode
        #    keeps the Flux render of that start.
        if mode == "mock":
            angle_path = save_dir / f"angle_{index:02d}.png"
            _mock_render_angle(inputs, angle, angle_path)
            # The representative warp IS the output (place_furniture composite
            # precedent); the driver placeholder from the validated recipe run
            # above is discarded. The bytes are what the result embeds -- no second
            # on-disk write (the file is already at `angle_path`).
            render = comfy_driver.ComfyImage(
                filename=f"angle_{index:02d}.png",
                data=angle_path.read_bytes(),
                path=angle_path,
                node_id=render.node_id,
                meta={"workflow": "multiview", "mode": "mock", "angle": angle.key,
                      "representative": True},
            )
        render.meta = {**(render.meta or {}), "angle": angle.key, "angle_label": angle.label}
        images.append(render)
        passes.append({"angle": angle.key, "base": p_base,
                       "est_vram_gb": angle_pass_vram_gb(p_base),
                       "uncovered_pct": round(100.0 * inputs.uncovered, 1)})

    est_peak = max((p["est_vram_gb"] for p in passes), default=angle_pass_vram_gb("Q5_K_S"))
    log.info(
        "multiview: done -- %d angle(s) via %s base, est peak VRAM %.2fGB (< %.0fGB: %s), "
        "seed %d locked across all angles",
        len(images), base_used, est_peak, config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB,
        est_peak < config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB, options.seed,
    )
    return MultiviewResult(
        images=images,
        warped_depths=warped_depths,
        options=options,
        angles=plans,
        base_used=base_used,
        est_peak_vram_gb=est_peak,
        passes=passes,
    )


# ===========================================================================
# Sweep -- the optional Wan2.2 camera-sweep clip (capability-gated)
# ===========================================================================


def wan_model_present() -> bool:
    """True iff the Wan2.2 diffusion GGUF is installed in ComfyUI's models/unet/
    (`config.WAN22_VIDEO_GGUF_DIR`, KI-124). The real-mode half of the capability gate."""
    return (config.WAN22_VIDEO_GGUF_DIR / config.IMAGE_STUDIO_SWEEP_WAN_UNET).is_file()


def sweep_capability() -> Dict[str, object]:
    """Whether the camera-sweep button should be OFFERED, and why -- the gate that
    lets the feature degrade gracefully until Phase 7 installs Wan2.2.

      * disabled by config      -> unavailable.
      * mock mode               -> AVAILABLE (a representative clip renders in the
        sandbox so the whole flow + the Flux<->Wan swap are demonstrable).
      * real mode + Wan present  -> AVAILABLE.
      * real mode + Wan missing  -> UNAVAILABLE, with an honest "lands with Phase 7"
        reason (the button is cleanly gated, no error).
    """
    mode = config.component_mode("comfy")
    if not config.IMAGE_STUDIO_SWEEP_ENABLED:
        return {"available": False, "installed": wan_model_present(), "mode": mode,
                "reason": "The camera sweep is disabled by configuration."}
    if mode == "mock":
        return {
            "available": True, "installed": False, "mode": "mock",
            "reason": "Sandbox preview — a representative sweep clip renders here; "
                      "the real Wan2.2 clip lands with Phase 7 (Video Studio).",
        }
    if not wan_model_present():
        return {
            "available": False, "installed": False, "mode": "real",
            "reason": "Wan2.2 TI2V-5B isn’t installed yet — the camera-sweep clip "
                      "lands with the Phase 7 (Video Studio) setup.",
        }
    return {"available": True, "installed": True, "mode": "real",
            "reason": "Wan2.2 TI2V-5B ready."}


@dataclass
class SweepResult:
    """The rendered sweep clip + the evidence the service records."""

    clip: comfy_driver.ComfyImage
    mime: str
    seconds: float
    fps: int
    frames: int
    mode: str
    est_peak_vram_gb: float


def _sweep_params(working: Tuple[int, int], *, frames: int) -> Dict[str, dict]:
    width, height = working
    return {
        "title:Positive Prompt": {"text": config.IMAGE_STUDIO_SWEEP_PROMPT},
        "title:Negative Prompt": {"text": config.IMAGE_STUDIO_SWEEP_NEGATIVE_PROMPT},
        "title:Resize Input": {"width": width, "height": height},
        "title:Wan Image To Video": {"width": width, "height": height, "length": frames},
        "title:Sampler": {"steps": config.IMAGE_STUDIO_SWEEP_STEPS},
        "title:Video Combine": {"frame_rate": config.IMAGE_STUDIO_SWEEP_FPS},
    }


def _sweep_working_size(width: int, height: int) -> Tuple[int, int]:
    """The sweep render size: the staged still scaled so its LONG edge fits
    `IMAGE_STUDIO_SWEEP_EDGE` (Wan's happy resolution, below the 1024px staging
    edge), each edge floored to /16 (video latents), aspect preserved."""
    edge = config.IMAGE_STUDIO_SWEEP_EDGE
    scale = min(1.0, edge / float(max(width, height) or 1))

    def _floor16(v: float) -> int:
        return max(16, (int(v) // 16) * 16)

    return _floor16(width * scale), _floor16(height * scale)


def _real_sweep(
    staged_still_path: Path,
    *,
    working: Tuple[int, int],
    frames: int,
    save_dir: Path,
    on_progress: Optional[ProgressFn],
) -> comfy_driver.ComfyImage:
    """REAL path (Phase 7/8): run the Wan2.2 TI2V-5B sweep recipe (`sweep.json`)
    through the ComfyUI driver and return the produced clip. The service has
    already swapped the Model Manager to the Wan base (`video`) -- unloading the
    Flux stack first. The real client's video-output fetch + the exact Wan node
    names are Phase-7/8 reconciliation items (docs/DEFERRED_VERIFICATION.md)."""
    workflow_path = WORKFLOWS_DIR / f"{config.IMAGE_STUDIO_SWEEP_WORKFLOW}.json"
    images = comfy_driver.run_workflow(
        workflow_path,
        _sweep_params(working, frames=frames),
        input_images={"title:Staged Image": staged_still_path},
        on_progress=on_progress,
        save_dir=save_dir,
        workflow_name="staging_sweep",
    )
    if not images:
        raise comfy_driver.ComfyExecutionError(
            "staging sweep: the Wan2.2 recipe produced no clip"
        )
    return images[0]


def _mock_sweep(
    staged_still_path: Path, *, frames: int, seconds: float, out_path: Path
) -> comfy_driver.ComfyImage:
    """MOCK path: a genuinely-viewable short clip from the ACTUAL staged still --
    a gentle "Ken Burns" pan+zoom across the frames, written as an animated WebP
    (GIF fallback). NOT a labelled placeholder: a real gentle-sweep animation of
    the real staged room, so the whole sweep flow, the Flux<->Wan swap, and the UI
    clip player are demonstrable in the sandbox. Real Wan2.2 render is Phase 7/8."""
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(staged_still_path) as opened:
            still = opened.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise MultiviewError(f"could not read the staged still ({exc})") from exc

    # Scale the source down so the clip's base64 data-URL stays light.
    edge = config.IMAGE_STUDIO_SWEEP_MOCK_EDGE
    scale = min(1.0, edge / float(max(still.size) or 1))
    if scale < 1.0:
        still = still.resize(
            (max(16, int(still.width * scale)), max(16, int(still.height * scale))),
            Image.LANCZOS,
        )

    n = max(2, frames)
    pan = config.IMAGE_STUDIO_SWEEP_MOCK_PAN
    frame_imgs: List["PILImage"] = []
    for i in range(n):
        t = i / (n - 1)  # 0..1
        # A gentle left->right pan with a slight steady dolly-in (the honest,
        # non-fly-through sweep). Reuse the shared viewpoint warp per frame.
        angle = AnglePlan(
            key=f"sweep_{i}", label="sweep",
            pan=pan * (t - 0.5), tilt=0.0, yaw=0.0, zoom=0.06 * t,
        )
        frame_imgs.append(_warp_view(still, angle))

    duration_ms = max(1, int(round(1000.0 * seconds / n)))
    filename = "staging_sweep.webp"
    buffer = io.BytesIO()
    try:
        frame_imgs[0].save(
            buffer, format="WEBP", save_all=True, append_images=frame_imgs[1:],
            duration=duration_ms, loop=0, method=4, quality=80,
        )
        mime = "image/webp"
    except Exception:  # noqa: BLE001 -- some Pillow builds lack animated WebP; GIF fallback
        log.info("[mock sweep] animated WebP unavailable -- falling back to GIF")
        buffer = io.BytesIO()
        frame_imgs[0].save(
            buffer, format="GIF", save_all=True, append_images=frame_imgs[1:],
            duration=duration_ms, loop=0, disposal=2,
        )
        filename = "staging_sweep.gif"
        mime = "image/gif"
    data = buffer.getvalue()
    out_path = out_path.with_name(filename)
    _write_bytes_atomic(data, out_path)
    log.info("[mock sweep] %d-frame gentle Ken-Burns clip -> %s (%d bytes, %s)",
             n, out_path.name, len(data), mime)
    return comfy_driver.ComfyImage(
        filename=filename, data=data, path=out_path,
        meta={"workflow": "sweep", "mode": "mock", "kind": "clip", "mime": mime,
              "representative": True, "frames": n},
    )


def clip_mime(filename: str) -> str:
    """The MIME type for a sweep clip by extension -- so the frontend renders a
    `<video>` (mp4/webm) or an `<img>` (animated webp/gif). Real Wan produces mp4;
    the sandbox mock produces animated webp/gif."""
    ext = Path(filename).suffix.lower()
    return {
        ".mp4": "video/mp4",
        ".webm": "video/webm",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }.get(ext, "video/mp4")


def run_sweep(
    *,
    staged_still_path: Path,
    save_dir: Path,
    on_progress: Optional[ProgressFn] = None,
    on_phase: Optional[Callable[[str], None]] = None,
) -> SweepResult:
    """Render the optional gentle camera-sweep clip from the staged still.

    Dispatches real (`sweep.json` via the ComfyUI driver -- the service has already
    swapped the Model Manager to the Wan base, unloading the Flux stack first) vs
    mock (a representative animated-WebP Ken-Burns clip). Raises
    `SweepUnavailableError` if the sweep is not available (the capability gate) --
    the service maps it to a clean 409. Takes the staged still DIRECTLY (a sweep is
    a Wan image-to-video: it needs the picture, not the geometry maps), so it never
    loads the structure preprocessors."""
    cap = sweep_capability()
    if not cap.get("available"):
        raise SweepUnavailableError(str(cap.get("reason", "The camera sweep is unavailable.")))

    from PIL import Image, UnidentifiedImageError

    mode = config.component_mode("comfy")
    seconds = float(config.IMAGE_STUDIO_SWEEP_SECONDS)
    fps = int(config.IMAGE_STUDIO_SWEEP_FPS)
    if mode == "mock":
        frames = max(2, int(config.IMAGE_STUDIO_SWEEP_MOCK_FRAMES))
    else:
        frames = max(2, int(round(seconds * fps)))
    if on_phase:
        on_phase(f"Rendering a ~{seconds:.0f}s camera sweep (Wan2.2 TI2V-5B)…")

    if mode == "mock":
        clip = _mock_sweep(staged_still_path, frames=frames, seconds=seconds,
                           out_path=save_dir / "staging_sweep.webp")
    else:
        try:
            with Image.open(staged_still_path) as opened:
                size = opened.size
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise MultiviewError(f"could not read the staged still ({exc})") from exc
        working = _sweep_working_size(size[0], size[1])
        clip = _real_sweep(staged_still_path, working=working, frames=frames,
                           save_dir=save_dir, on_progress=on_progress)
    mime = str((clip.meta or {}).get("mime") or clip_mime(clip.filename))
    log.info("staging sweep: done -- %s clip (%s, ~%.0fs @ %dfps, %d frames), est peak "
             "VRAM %.2fGB (< %.0fGB)", mode, mime, seconds, fps, frames, sweep_vram_gb(),
             config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB)
    return SweepResult(
        clip=clip, mime=mime, seconds=seconds, fps=fps, frames=frames, mode=mode,
        est_peak_vram_gb=sweep_vram_gb(),
    )
