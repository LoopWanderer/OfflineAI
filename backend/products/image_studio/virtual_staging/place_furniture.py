"""place_furniture.py -- Virtual Staging "Place My Furniture" (Task 3.3 ⭐).

`01_PROJECT_DESIGN.md` §4.2b row "Place My Furniture (masked)" -- FLUX.1-Fill-dev
**GGUF Q5_K_S** + IP-Adapter + depth ControlNet + Fill inpaint -- the stacked
case the format rule (§4.3 "base + stacked ControlNet/IP-Adapter -> GGUF Q5_K_S")
exists for; and the Phase 3 risk "furniture placement realism". This is the
differentiator: the user brushes a placement MASK on the (staged or original)
room image and uploads a SPECIFIC furniture product image, and the piece is
composited into the masked region realistically -- recognisably THE uploaded
piece (IP-Adapter carries its identity), with plausible perspective/shadowing
(depth ControlNet from the Task-3.1 cache keeps the floor plane honest), and the
rest of the image untouched outside the mask.

**Preprocessing (BiRefNet).** The furniture image is background-removed to an
RGBA cutout FIRST, so ONLY the object conditions the IP-Adapter (a plain product
photo's white backdrop would otherwise leak into the generation). This runs on
the base-independent `image_removebg` tool (shared with Edit's remove-background)
BEFORE the Fill base loads -- the service acquires it, calls `cutout_furniture`,
then swaps to the Fill control base.

**Sequential passes at 1024px (§4.3).** The full stack -- Fill base + depth
ControlNet + IP-Adapter -- lands at the design's ~13-15GB and busts stability at
1024px co-resident, so it is split into two SEQUENTIAL passes (mirrors staging):

  * **Pass 1 -- placement:** Fill inpaint of the masked region + depth ControlNet
    (base + 1 CN). The prompt describes the placement ("a <object> standing on
    the floor against the wall, matching the room's lighting"); the depth map
    keeps perspective/floor plane honest. Establishes WHERE + at what scale the
    object sits (the mask size is the size cue) with honest perspective.
  * **Pass 2 -- identity:** ComfyUI's VRAM is freed (the depth CN unloads), then
    the SAME mask is re-inpainted conditioned on the furniture cutout via
    IP-Adapter (base + IP-Adapter), img2img-seeded from pass 1 so the placement/
    perspective carry while the object's TRUE appearance is pushed on. This is
    what makes the placed item recognisably the uploaded piece.

Both passes carry the **Q5_K_S -> Q4_K_M OOM fallback** (a `unet_name` swap on
the same recipe); once pass 1 downgrades, pass 2 stays on Q4_K_M. The stacked
would-be peak (base + depth CN + IP-Adapter) is computed + returned as the
design's ~13-15GB evidence the sequential split avoids co-residing.

**Untouched outside the mask.** After the passes, the final render is composited
back onto the ORIGINAL room image THROUGH the mask (pure Pillow, a slight edge
feather), so every pixel outside the (feathered) mask is byte-identical to the
original -- the Task-3.3 "Done when" guarantee, enforced in Python rather than
trusted to the model's latent bleed. Works identically in mock and real mode.

**Scale/orientation cue.** The size of the brushed region IS the size cue -- a
bigger mask places a bigger object. The mask's bounding-box coverage + aspect
are surfaced on the result meta and documented in the UI; a strongly
portrait/landscape mask also folds a "tall"/"wide" hint into the prompt so the
mask's shape genuinely steers the object.

Sandbox seam (`dev_phases/01_SANDBOX_WORKFLOW.md` §1-2): the ONLY engine
touchpoints are `cutout_furniture` (BiRefNet -- real via `removebg.json`, mock a
representative pure-Pillow RGBA cutout) and `comfy_driver.run_workflow` (the two
Fill passes -- Task 2.1's mock validates the recipes + returns labelled
placeholders). Everything else -- prompt building, mask stats + validation, the
size/orientation cue, the sequential-pass orchestration, the Q4_K_M fallback,
and the mask composite (the untouched-outside-mask guarantee) -- runs FOR REAL in
the sandbox. Real render quality + measured VRAM are Phase-8 ledger rows
(`docs/DEFERRED_VERIFICATION.md` DV-141..). OS-agnostic (`pathlib`); no model
file is ever downloaded here.
"""

from __future__ import annotations

import io
import logging
import os
import random
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Sequence, Tuple

from backend import comfy_driver, config
from backend.products.image_studio.virtual_staging import structure

if TYPE_CHECKING:  # PIL imported lazily inside functions (structure.py precedent)
    from PIL.Image import Image as PILImage

log = logging.getLogger("offline_ai.image_studio.virtual_staging.place_furniture")

# The two sequential-pass recipes live alongside this module.
WORKFLOWS_DIR = Path(__file__).resolve().parent / "workflows"
# The shared Image Studio recipes (one level up) -- the BiRefNet cutout reuses
# Edit's removebg.json rather than duplicating it.
IMAGE_STUDIO_WORKFLOWS_DIR = WORKFLOWS_DIR.parent.parent / "workflows"

# A ComfyUI progress-event callback (same shape staging.py / service.py use).
ProgressFn = Callable[[comfy_driver.ProgressEvent], None]

# Sandbox-only forced-OOM sentinel node id for the place-furniture recipes
# (mirrors staging._MOCK_OOM_NODE_ID) -- so the documented Q5_K_S->Q4_K_M
# fallback is exercised for real in the sandbox by raising the resolution.
_MOCK_OOM_NODE_ID = "__mock_place_oom__"


class PlaceFurnitureError(ValueError):
    """A bad Place-My-Furniture request (unknown placement, an undecodable/empty
    mask, a mask that covers too little of the image). Surfaced as a 422."""


# ===========================================================================
# Placement selection + the placement prompt
# ===========================================================================


def placements() -> Dict[str, str]:
    """The placement pickers the UI renders (`{key: label}`)."""
    return {k: v.get("label", k) for k, v in config.IMAGE_STUDIO_PLACE_PLACEMENTS.items()}


def resolve_placement(name: Optional[str]) -> str:
    """Validate + normalise a placement key, defaulting to the configured
    default ("on the floor, against the wall") for `None`/empty."""
    key = (name or "").strip().lower() or config.IMAGE_STUDIO_PLACE_DEFAULT_PLACEMENT
    if key not in config.IMAGE_STUDIO_PLACE_PLACEMENTS:
        raise PlaceFurnitureError(
            f"unknown placement {name!r}; expected one of "
            f"{sorted(config.IMAGE_STUDIO_PLACE_PLACEMENTS)}"
        )
    return key


def resolve_object(label: Optional[str]) -> str:
    """Normalise the user's object noun (e.g. "sofa"), defaulting to the generic
    "piece of furniture". Collapsed to a single clean line, length-capped so a
    pasted paragraph can't blow up the prompt."""
    text = " ".join((label or "").split()).strip()
    if not text:
        return config.IMAGE_STUDIO_PLACE_DEFAULT_OBJECT
    return text[:120]


def _orientation_hint(aspect: float) -> str:
    """A "tall"/"wide"/"" size-shape hint from the mask bounding box's aspect
    (width / height): a strongly portrait mask -> "tall", strongly landscape ->
    "wide". Folded into the prompt so the mask's SHAPE steers the object, and
    documented as part of the size cue."""
    if aspect <= 0:
        return ""
    if aspect >= config.IMAGE_STUDIO_PLACE_WIDE_ASPECT:
        return "wide"
    if aspect <= config.IMAGE_STUDIO_PLACE_TALL_ASPECT:
        return "tall"
    return ""


def build_prompt(object_label: str, placement: str, *, orientation_hint: str = "") -> str:
    """Assemble the placement prompt from the resolved object + placement (+ an
    optional tall/wide orientation hint from the mask shape). Mirrors the design
    doc's example "a <object> standing on the floor against the wall, matching
    the room's lighting"."""
    obj = resolve_object(object_label)
    # Prepend the size-shape hint unless the object already carries it (so a user
    # who typed "tall floor lamp" doesn't get "tall tall floor lamp").
    if orientation_hint and orientation_hint not in obj.lower().split():
        obj = f"{orientation_hint} {obj}"
    placement_fragment = config.IMAGE_STUDIO_PLACE_PLACEMENTS.get(
        resolve_placement(placement), {}
    ).get("prompt", "standing on the floor")
    return config.IMAGE_STUDIO_PLACE_PROMPT_TEMPLATE.format(
        object=obj, placement=placement_fragment
    )


# ===========================================================================
# Small atomic-write helpers (mirror structure.py's, so a concurrent reader
# never sees a torn PNG)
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


def _save_png_atomic(image: "PILImage", path: Path) -> None:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    _write_bytes_atomic(buffer.getvalue(), path)


# ===========================================================================
# The placement mask -- decode, align to the working size, stats + validation
# ===========================================================================


@dataclass(frozen=True)
class MaskStats:
    """Where + how big the brushed placement region is, at the working size.

    `coverage` is the white fraction of the image (the size cue's magnitude);
    `bbox` is (left, top, right, bottom) in working px; `aspect` is the bbox
    width/height (the size cue's shape). All JSON-safe for the result meta so the
    UI can document "the mask size/shape is the size cue"."""

    width: int
    height: int
    coverage: float
    bbox: Tuple[int, int, int, int]
    aspect: float

    @property
    def bbox_width(self) -> int:
        return max(0, self.bbox[2] - self.bbox[0])

    @property
    def bbox_height(self) -> int:
        return max(0, self.bbox[3] - self.bbox[1])

    def to_public(self) -> Dict[str, object]:
        return {
            "coverage": round(self.coverage, 4),
            "bbox": list(self.bbox),
            "bbox_width": self.bbox_width,
            "bbox_height": self.bbox_height,
            "aspect": round(self.aspect, 3),
        }


def _binarize(mask_l: "PILImage") -> "PILImage":
    """A brushed mask is already near-binary (white strokes on black); threshold
    it hard so a JPEG-ish grey halo doesn't count as a partial placement region."""
    return mask_l.point(lambda p: 255 if p >= 128 else 0)


def validate_mask(mask_bytes: bytes) -> float:
    """Endpoint-side pre-check: the brushed mask must decode, be non-empty, and
    cover at least the configured minimum fraction of the image (a resolution-
    independent white-pixel ratio) -- so a missing/blank/stray-dot mask is a clean
    422 BEFORE any model loads, not a mid-job failure. Returns the coverage
    fraction. Raises `PlaceFurnitureError`. `prepare_mask` (in the worker) is the
    authoritative working-size version used by the passes."""
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(mask_bytes)) as img:
            img.load()
            mask_l = _binarize(img.convert("L"))
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise PlaceFurnitureError(f"could not decode the placement mask ({exc})") from exc
    if mask_l.getbbox() is None:
        raise PlaceFurnitureError(
            "the placement mask is empty -- brush the region where the furniture "
            "should go, then try again"
        )
    coverage = mask_l.histogram()[255] / (float(mask_l.width * mask_l.height) or 1.0)
    if coverage < config.IMAGE_STUDIO_PLACE_MIN_MASK_COVERAGE:
        raise PlaceFurnitureError(
            f"the placement mask is too small ({coverage:.3%} of the image); brush "
            f"a larger region so the furniture has room to sit"
        )
    return coverage


def prepare_mask(
    mask_bytes: bytes, *, working: Tuple[int, int], out_path: Path
) -> MaskStats:
    """Decode the brushed mask, align it to the room's WORKING size (nearest, so
    it stays binary), write it as an RGB PNG (the recipe's `ImageToMask` reads the
    red channel), and return its `MaskStats`. Raises `PlaceFurnitureError` for an
    undecodable/empty mask or one that covers less than the configured minimum
    (a stray dot isn't a usable placement region)."""
    from PIL import Image, UnidentifiedImageError

    width, height = working
    try:
        with Image.open(io.BytesIO(mask_bytes)) as img:
            img.load()
            mask_l = img.convert("L")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise PlaceFurnitureError(f"could not decode the placement mask ({exc})") from exc

    if mask_l.size != (width, height):
        mask_l = mask_l.resize((width, height), Image.NEAREST)
    mask_l = _binarize(mask_l)

    bbox = mask_l.getbbox()  # None when fully black (nothing painted)
    if bbox is None:
        raise PlaceFurnitureError(
            "the placement mask is empty -- brush the region where the furniture "
            "should go, then try again"
        )
    total = float(width * height) or 1.0
    # White pixel count via the histogram (index 255) -- no numpy dependency.
    white = mask_l.histogram()[255]
    coverage = white / total
    if coverage < config.IMAGE_STUDIO_PLACE_MIN_MASK_COVERAGE:
        raise PlaceFurnitureError(
            f"the placement mask is too small ({coverage:.3%} of the image); brush "
            f"a larger region so the furniture has room to sit"
        )
    bbox_w = max(1, bbox[2] - bbox[0])
    bbox_h = max(1, bbox[3] - bbox[1])
    stats = MaskStats(
        width=width, height=height, coverage=coverage, bbox=bbox,
        aspect=bbox_w / bbox_h,
    )
    _save_png_atomic(mask_l.convert("RGB"), out_path)
    log.info(
        "place furniture: mask aligned to %dx%d -- coverage %.2f%%, bbox %s (aspect %.2f)",
        width, height, coverage * 100.0, bbox, stats.aspect,
    )
    return stats


# ===========================================================================
# Furniture background removal (BiRefNet) -- the contract: real / mock cutout
# ===========================================================================


def cutout_furniture(
    furniture_path: Path,
    *,
    out_dir: Path,
    on_progress: Optional[ProgressFn] = None,
) -> Path:
    """Background-remove the furniture image to an RGBA cutout (transparent
    background) so ONLY the object conditions the IP-Adapter. Dispatches real
    (BiRefNet via `removebg.json`) vs mock (a representative pure-Pillow cutout)
    on `config.component_mode("comfy")`. Returns the cutout PNG path.

    The caller (service) makes the base-independent `image_removebg` tool
    resident BEFORE calling this; the Fill control base loads AFTER, so the
    cutout never co-resides with the Fill stack."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "furniture_cutout.png"
    if config.component_mode("comfy") == "real":
        return _real_cutout(furniture_path, out_path=out_path, on_progress=on_progress)
    return _mock_cutout(furniture_path, out_path=out_path)


def _real_cutout(
    furniture_path: Path,
    *,
    out_path: Path,
    on_progress: Optional[ProgressFn] = None,
) -> Path:
    """REAL path (Phase 8): run the shared BiRefNet remove-background recipe
    (`removebg.json`) through the ComfyUI driver and save the RGBA cutout. Loads
    only the small BiRefNet model (base-independent) -- the service made it
    resident. The exact node/widget names reconcile in Phase 8."""
    workflow_path = IMAGE_STUDIO_WORKFLOWS_DIR / f"{config.IMAGE_STUDIO_PLACE_CUTOUT_WORKFLOW}.json"
    images = comfy_driver.run_workflow(
        workflow_path,
        None,
        input_images={"title:Input Image": furniture_path},
        on_progress=on_progress,
        save_dir=out_path.parent,
        workflow_name="place_furniture_cutout",
    )
    if not images:
        raise comfy_driver.ComfyExecutionError(
            "place furniture: the BiRefNet cutout recipe produced no image"
        )
    _write_bytes_atomic(images[0].data, out_path)
    return out_path


def _mock_cutout(furniture_path: Path, *, out_path: Path) -> Path:
    """MOCK path: a genuinely-representative RGBA cutout from the ACTUAL furniture
    image (pure Pillow, not a labelled placeholder) -- background-colour keying
    against the corner backdrop (a product photo's plain background drops out) with
    a centred safety region so a full-frame / busy object is never erased. The
    object's real pixels are preserved in RGB; only alpha changes. So "only the
    object conditions the generation" is meaningful in the sandbox and the whole
    flow runs end to end. Real BiRefNet segmentation is Phase 8."""
    from PIL import Image, ImageDraw, ImageFilter, ImageStat

    with Image.open(furniture_path) as opened:
        rgb = opened.convert("RGB")
    # Cap the working size so a huge product photo doesn't blow up (IP-Adapter's
    # CLIP-vision resizes internally anyway).
    edge = max(rgb.size)
    cap = config.IMAGE_STUDIO_PLACE_CUTOUT_MAX_EDGE
    if edge > cap:
        scale = cap / float(edge)
        rgb = rgb.resize(
            (max(1, int(rgb.width * scale)), max(1, int(rgb.height * scale))), Image.LANCZOS
        )
    width, height = rgb.size

    # Background colour = the average of the four corner patches (a product photo's
    # backdrop). Alpha keeps pixels that differ from it by more than the threshold.
    patch = max(2, min(width, height) // 20)
    corners = [
        rgb.crop((0, 0, patch, patch)),
        rgb.crop((width - patch, 0, width, patch)),
        rgb.crop((0, height - patch, patch, height)),
        rgb.crop((width - patch, height - patch, width, height)),
    ]
    sums = [0.0, 0.0, 0.0]
    for c in corners:
        for i, channel_mean in enumerate(ImageStat.Stat(c).mean[:3]):
            sums[i] += channel_mean
    bg = tuple(int(round(v / len(corners))) for v in sums)

    threshold = config.IMAGE_STUDIO_PLACE_CUTOUT_KEY_THRESHOLD
    alpha = Image.new("L", (width, height), 0)
    alpha_px = alpha.load()
    src = rgb.load()
    for y in range(height):
        for x in range(width):
            r, g, b = src[x, y]
            dist = abs(r - bg[0]) + abs(g - bg[1]) + abs(b - bg[2])
            if dist > threshold:
                alpha_px[x, y] = 255
    # Smooth speckle, then re-threshold to a clean matte.
    alpha = alpha.filter(ImageFilter.GaussianBlur(1.5)).point(lambda p: 255 if p >= 96 else 0)

    opaque_frac = alpha.histogram()[255] / (float(width * height) or 1.0)
    # Degenerate keying (object same colour as the backdrop, or the backdrop is
    # busy so almost everything survives): fall back to a centred ellipse so the
    # object core is always kept -- a representative cutout, never an empty one.
    if opaque_frac < 0.02 or opaque_frac > 0.98:
        alpha = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(alpha)
        inset_x = int(width * 0.08)
        inset_y = int(height * 0.08)
        draw.ellipse([inset_x, inset_y, width - inset_x, height - inset_y], fill=255)
        log.info(
            "[mock place cutout] corner-key degenerate (%.1f%% opaque) -- centred "
            "ellipse fallback", opaque_frac * 100.0,
        )

    cutout = rgb.convert("RGBA")
    cutout.putalpha(alpha)
    _save_png_atomic(cutout, out_path)
    log.info("[mock place cutout] RGBA cutout %s -> %s (bg~%s)", cutout.size, out_path.name, bg)
    return out_path


# ===========================================================================
# Peak-VRAM estimates (the finer per-pass counterpart to the MM estimate)
# ===========================================================================


def base_vram_gb(base: str) -> float:
    """The resident Fill base footprint estimate for the GGUF quant used."""
    if base == "Q4_K_M":
        return config.IMAGE_STUDIO_PLACE_Q4KM_BASE_VRAM_GB
    return config.IMAGE_STUDIO_PLACE_Q5KS_BASE_VRAM_GB


def placement_pass_vram_gb(base: str) -> float:
    """Pass 1 peak = Fill base + the single depth ControlNet."""
    return round(base_vram_gb(base) + config.IMAGE_STUDIO_CN_CONTROLNET_VRAM_GB, 2)


def identity_pass_vram_gb(base: str) -> float:
    """Pass 2 peak = Fill base + the IP-Adapter (NO ControlNet loaded)."""
    return round(base_vram_gb(base) + config.IMAGE_STUDIO_CN_IPADAPTER_VRAM_GB, 2)


def stacked_vram_gb(base: str) -> float:
    """The would-be STACKED peak had the passes NOT been split: Fill base + depth
    ControlNet + IP-Adapter -- the design doc's ~13-15GB place-furniture case that
    the sequential split keeps from co-residing (§4.2b / §4.3)."""
    total = (
        base_vram_gb(base)
        + config.IMAGE_STUDIO_CN_CONTROLNET_VRAM_GB
        + config.IMAGE_STUDIO_CN_IPADAPTER_VRAM_GB
    )
    return round(total, 2)


# ===========================================================================
# The validated request + the result
# ===========================================================================


@dataclass
class PlaceOptions:
    """A validated Place-My-Furniture request the orchestrator runs (built by
    `plan()`; pure -- no engine, no I/O)."""

    object_label: str
    placement: str
    prompt: str
    negative_prompt: str
    orientation_hint: str
    depth_strength: float
    placement_denoise: float
    identity_denoise: float
    ip_weight: float
    seed: int

    def to_public(self) -> Dict[str, object]:
        return {
            "object": self.object_label,
            "placement": self.placement,
            "prompt": self.prompt,
            "orientation_hint": self.orientation_hint or None,
            "depth_strength": self.depth_strength,
            "placement_denoise": self.placement_denoise,
            "identity_denoise": self.identity_denoise,
            "ip_weight": self.ip_weight,
            "seed": self.seed,
        }


def plan(
    *,
    object_label: Optional[str] = None,
    placement: Optional[str] = None,
    mask_stats: Optional[MaskStats] = None,
    seed: Optional[int] = None,
) -> PlaceOptions:
    """Validate + normalise a Place-My-Furniture request into `PlaceOptions`.

    `mask_stats` (from `prepare_mask`) supplies the size-cue shape: a strongly
    portrait/landscape mask folds a "tall"/"wide" hint into the prompt. Raises
    `PlaceFurnitureError` on a bad placement/object."""
    placement_key = resolve_placement(placement)
    object_norm = resolve_object(object_label)
    orientation = _orientation_hint(mask_stats.aspect) if mask_stats is not None else ""
    return PlaceOptions(
        object_label=object_norm,
        placement=placement_key,
        prompt=build_prompt(object_norm, placement_key, orientation_hint=orientation),
        negative_prompt=config.IMAGE_STUDIO_PLACE_NEGATIVE_PROMPT,
        orientation_hint=orientation,
        depth_strength=round(config.IMAGE_STUDIO_PLACE_DEPTH_STRENGTH, 4),
        placement_denoise=round(config.IMAGE_STUDIO_PLACE_PLACEMENT_DENOISE, 4),
        identity_denoise=round(config.IMAGE_STUDIO_PLACE_IDENTITY_DENOISE, 4),
        ip_weight=round(config.IMAGE_STUDIO_PLACE_IP_WEIGHT, 4),
        seed=int(seed) if seed is not None else random.randint(0, 2**32 - 1),
    )


@dataclass
class PlaceResult:
    """The placed render + the evidence the service records on the job."""

    images: List[comfy_driver.ComfyImage]
    options: PlaceOptions
    mask_stats: MaskStats
    base_used: str
    passes: List[dict]
    est_peak_vram_gb: float
    est_stacked_vram_gb: float
    freed_between_passes: bool
    composited: bool


# ===========================================================================
# The engine seam -- one Q5_K_S pass with the Q4_K_M OOM fallback (§4.3)
# ===========================================================================


def _q4km_variant(workflow: Dict[str, dict]) -> Dict[str, dict]:
    """A copy of a place-furniture recipe with the Fill loader's `unet_name`
    swapped to the lighter Q4_K_M quant -- the deep OOM fallback (§4.3). Only the
    `UnetLoaderGGUF` widget changes."""
    return comfy_driver.inject_params(
        workflow, {"title:Load Fill Model": {"unet_name": config.IMAGE_STUDIO_PLACE_Q4KM_UNET}}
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


def _run_pass(
    *,
    workflow_path: Path,
    params: Dict[str, dict],
    input_images: Dict[str, Path],
    on_progress: Optional[ProgressFn],
    save_dir: Path,
    workflow_name: str,
    force_base: Optional[str] = None,
    force_oom: bool = False,
) -> Tuple[List[comfy_driver.ComfyImage], str]:
    """Run ONE place-furniture recipe with the Q5_K_S -> Q4_K_M OOM fallback.

    Returns `(images, base_used)`. `force_base="q4km"` skips straight to Q4_K_M
    (used for pass 2 once pass 1 already downgraded). On a Q5_K_S OOM ComfyUI's
    VRAM is freed BEFORE the Q4_K_M reload so the OOM'd weights never stack with
    the retry. Non-OOM errors propagate. Mirrors `staging._run_pass`."""
    if force_base == "q4km":
        wf = _q4km_variant(comfy_driver.load_workflow(workflow_path))
        images = comfy_driver.run_workflow(
            wf, params, input_images=input_images, on_progress=on_progress,
            save_dir=save_dir, workflow_name=workflow_name,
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
            save_dir=save_dir, workflow_name=workflow_name,
        )
        return images, "Q5_K_S"
    except comfy_driver.ComfyOutOfMemoryError as exc:
        log.warning("place furniture %s: Q5_K_S OOM (%s) -- freeing ComfyUI VRAM and "
                    "retrying on Q4_K_M (%s)", workflow_name,
                    exc.exception_message or "OOM", config.IMAGE_STUDIO_PLACE_Q4KM_UNET)
        try:
            comfy_driver.get_client().free_memory()
        except Exception:  # noqa: BLE001 -- best-effort; the retry proceeds regardless
            log.debug("free_memory before the Q4_K_M retry failed (continuing)", exc_info=True)
        images = comfy_driver.run_workflow(
            _q4km_variant(q5), params, input_images=input_images, on_progress=on_progress,
            save_dir=save_dir, workflow_name=workflow_name,
        )
        return images, "Q4_K_M"


# ===========================================================================
# Pass param builders
# ===========================================================================


def _placement_params(options: PlaceOptions, working: Tuple[int, int]) -> Dict[str, dict]:
    width, height = working
    return {
        "title:Positive Prompt": {"text": options.prompt},
        "title:Negative Prompt": {"text": options.negative_prompt},
        "title:Flux Guidance": {"guidance": config.IMAGE_STUDIO_PLACE_GUIDANCE},
        "title:Union Type": {"type": config.IMAGE_STUDIO_PLACE_UNION_DEPTH_TYPE},
        "title:Apply Union Depth": {"strength": options.depth_strength},
        "title:Resize Input": {"width": width, "height": height},
        "title:Resize Mask": {"width": width, "height": height},
        "title:Sampler": {"seed": options.seed, "steps": config.IMAGE_STUDIO_PLACE_STEPS,
                          "denoise": options.placement_denoise},
    }


def _identity_params(options: PlaceOptions, working: Tuple[int, int]) -> Dict[str, dict]:
    width, height = working
    return {
        "title:Positive Prompt": {"text": options.prompt},
        "title:Negative Prompt": {"text": options.negative_prompt},
        "title:Flux Guidance": {"guidance": config.IMAGE_STUDIO_PLACE_GUIDANCE},
        "title:IP-Adapter Apply": {"ip_scale": options.ip_weight},
        "title:Resize Input": {"width": width, "height": height},
        "title:Resize Mask": {"width": width, "height": height},
        "title:Sampler": {"seed": options.seed, "steps": config.IMAGE_STUDIO_PLACE_STEPS,
                          "denoise": options.identity_denoise},
    }


# ===========================================================================
# The mask composite -- the "untouched outside the mask" guarantee (pure Pillow)
# ===========================================================================


def composite_over_original(
    *,
    original_path: Path,
    rendered: bytes,
    mask_path: Path,
    working: Tuple[int, int],
) -> bytes:
    """Composite the rendered pass over the ORIGINAL room image THROUGH the mask,
    so every pixel outside the (feathered) mask is byte-identical to the original
    -- the Task-3.3 "the rest of the image is untouched outside the mask"
    guarantee, enforced in Python (not trusted to the model's latent bleed).

    The mask edge is feathered by `IMAGE_STUDIO_PLACE_MASK_FEATHER_PX` so the
    placed object blends into the room -- but the feather is clipped to the INSIDE
    of the brushed region (`ImageChops.darker` of the blur and the hard mask), so
    the soft transition falls within the brush and EVERY pixel the user did not
    brush is byte-identical to the original. Returns PNG bytes."""
    from PIL import Image, ImageChops, ImageFilter

    width, height = working
    with Image.open(original_path) as opened:
        base = opened.convert("RGB").resize((width, height), Image.LANCZOS) \
            if opened.size != (width, height) else opened.convert("RGB")
    with Image.open(io.BytesIO(rendered)) as opened:
        render = opened.convert("RGB")
        if render.size != (width, height):
            render = render.resize((width, height), Image.LANCZOS)
    with Image.open(mask_path) as opened:
        mask = opened.convert("L")
        if mask.size != (width, height):
            mask = mask.resize((width, height), Image.NEAREST)
    mask = _binarize(mask)

    feather = max(0, config.IMAGE_STUDIO_PLACE_MASK_FEATHER_PX)
    if feather:
        # Blur (spreads both ways), then clip to the hard mask so the feather only
        # softens the INNER edge -- outside the brush the blend is exactly 0, so
        # `paste` with it leaves those pixels untouched.
        blend = ImageChops.darker(mask.filter(ImageFilter.GaussianBlur(feather)), mask)
    else:
        blend = mask

    out = base.copy()
    out.paste(render, (0, 0), blend)
    buffer = io.BytesIO()
    out.save(buffer, format="PNG")
    return buffer.getvalue()


# ===========================================================================
# The orchestrator -- sequential passes (placement depth-CN -> identity IP-Adapter)
# ===========================================================================


def run_place_furniture(
    *,
    options: PlaceOptions,
    maps: structure.StructureMaps,
    mask_path: Path,
    mask_stats: MaskStats,
    cutout_path: Path,
    save_dir: Path,
    on_progress: Optional[ProgressFn] = None,
    on_phase: Optional[Callable[[str], None]] = None,
) -> PlaceResult:
    """Place the furniture as two SEQUENTIAL passes (§4.3), then composite the
    result back onto the original room through the mask.

    Pass 1 places the object with the depth ControlNet (base + 1 CN), conditioned
    on the Task-3.1 depth map so perspective/floor plane stay honest. ComfyUI's
    VRAM is then freed and pass 2 re-inpaints the SAME mask conditioned on the
    furniture cutout via IP-Adapter (base + IP-Adapter), img2img-seeded from pass
    1 so the placement carries while the object's identity is pushed on -- so the
    stacked Fill + depth CN + IP-Adapter never co-resides (that busts 16GB at
    1024px). Both passes carry the Q5_K_S -> Q4_K_M OOM fallback; once pass 1
    downgrades, pass 2 stays on Q4_K_M. Finally the render is composited onto the
    original through the mask (untouched outside the mask).

    Raises `comfy_driver.ComfyError` on an engine failure. Peak-VRAM ESTIMATES are
    returned for the "<16GB" evidence; the REAL peak is a Phase-8 measurement."""
    working = (maps.working_width, maps.working_height)
    width, height = working
    force_oom = _should_force_mock_oom(width, height)
    est_stacked = stacked_vram_gb("Q5_K_S")
    log.info(
        "place furniture: object=%r placement=%r at %dx%d (mask %.1f%%, aspect %.2f%s); "
        "sequential -- placement pass est %.2fGB (base + depth CN), identity pass est "
        "%.2fGB (base + IP-Adapter) vs would-be stacked %.2fGB (< %.0fGB)",
        options.object_label, options.placement, width, height, mask_stats.coverage * 100.0,
        mask_stats.aspect, f", {options.orientation_hint}" if options.orientation_hint else "",
        placement_pass_vram_gb("Q5_K_S"), identity_pass_vram_gb("Q5_K_S"),
        est_stacked, config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB,
    )

    # -- Pass 1: placement (Fill inpaint + depth ControlNet) --------------------
    if on_phase:
        on_phase("Pass 1/2 — placement (Fill + depth ControlNet)…")
    p1_images, p1_base = _run_pass(
        workflow_path=WORKFLOWS_DIR / f"{config.IMAGE_STUDIO_PLACE_PLACEMENT_WORKFLOW}.json",
        params=_placement_params(options, working),
        input_images={
            "title:Room Image": maps.source_path,
            "title:Mask Image": mask_path,
            "title:Depth Map": maps.depth_path,
        },
        on_progress=on_progress,
        save_dir=save_dir,
        workflow_name="place_furniture_placement",
        force_oom=force_oom,
    )
    if not p1_images:
        raise comfy_driver.ComfyExecutionError(
            "place furniture placement pass produced no image"
        )
    passes = [{"name": "placement_depth_controlnet", "base": p1_base,
               "est_vram_gb": placement_pass_vram_gb(p1_base)}]
    final_render = p1_images[0]
    freed_between = False

    # -- Pass 2: identity (Fill inpaint + IP-Adapter on the furniture cutout) ----
    # Persist pass 1's placement so pass 2 img2img's from it, then FREE ComfyUI's
    # VRAM so the depth ControlNet unloads BEFORE the IP-Adapter loads -- the
    # mechanism that keeps the two control stacks from ever co-residing.
    pass1_path = save_dir / "place_pass1.png"
    _write_bytes_atomic(p1_images[0].data, pass1_path)
    try:
        comfy_driver.get_client().free_memory()
        freed_between = True
    except Exception:  # noqa: BLE001 -- best-effort; pass 2 proceeds regardless
        log.debug("free_memory between place-furniture passes failed (continuing)", exc_info=True)

    if on_phase:
        on_phase("Pass 2/2 — identity (IP-Adapter on the furniture)…")
    force_base = "q4km" if p1_base == "Q4_K_M" else None
    p2_images, p2_base = _run_pass(
        workflow_path=WORKFLOWS_DIR / f"{config.IMAGE_STUDIO_PLACE_IDENTITY_WORKFLOW}.json",
        params=_identity_params(options, working),
        input_images={
            "title:Base Image": pass1_path,
            "title:Mask Image": mask_path,
            "title:Furniture Cutout": cutout_path,
        },
        on_progress=on_progress,
        save_dir=save_dir,
        workflow_name="place_furniture_identity",
        force_base=force_base,
        # Don't force a second mock OOM once pass 1 already downgraded.
        force_oom=(force_oom and force_base is None),
    )
    if p2_images:
        final_render = p2_images[0]
        passes.append({"name": "ipadapter_identity", "base": p2_base,
                       "est_vram_gb": identity_pass_vram_gb(p2_base)})
    else:
        # The identity pass produced nothing -- keep pass 1's placement (better than
        # failing the whole job) but don't claim the pass ran.
        log.warning("place furniture: IP-Adapter identity pass produced no image -- "
                    "returning the placement render only")

    # -- Composite the render back onto the original through the mask -----------
    if on_phase:
        on_phase("Compositing (keeping the rest of the room untouched)…")
    composited = False
    try:
        merged = composite_over_original(
            original_path=maps.source_path, rendered=final_render.data,
            mask_path=mask_path, working=working,
        )
        final_image = comfy_driver.ComfyImage(
            filename="placed_furniture.png",
            data=merged,
            node_id=final_render.node_id,
            meta={"workflow": "place_furniture", "mode": config.component_mode("comfy"),
                  "composited": True},
        )
        final_image.save(save_dir)
        composited = True
    except Exception as exc:  # noqa: BLE001 -- never lose the render over a composite hiccup
        log.warning("place furniture: mask composite failed (%s) -- returning the raw "
                    "render (outside-mask pixels not guaranteed)", exc)
        final_image = final_render

    base_used = "Q4_K_M" if any(p["base"] == "Q4_K_M" for p in passes) else "Q5_K_S"
    est_peak = max(p["est_vram_gb"] for p in passes)
    log.info(
        "place furniture: done -- %s base, %d pass(es), est peak VRAM %.2fGB vs stacked "
        "%.2fGB (< %.0fGB: %s), composited=%s",
        base_used, len(passes), est_peak, est_stacked, config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB,
        est_peak < config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB, composited,
    )
    return PlaceResult(
        images=[final_image],
        options=options,
        mask_stats=mask_stats,
        base_used=base_used,
        passes=passes,
        est_peak_vram_gb=est_peak,
        est_stacked_vram_gb=est_stacked,
        freed_between_passes=freed_between,
        composited=composited,
    )
