"""structure.py -- Virtual Staging structure extraction (Task 3.1 ⭐).

`01_PROJECT_DESIGN.md` §4.2 "Virtual Staging" (upload a room photo -> structure
(MLSD+depth) extracted -> stage) and §4.3 ("MistoLine Flux for lineart/straight-
line -- the MLSD-equivalent for architecture"); `02_DEVELOPMENT_PLAN.md` Phase 3
(geometry drift is risk #1). This module turns ONE uploaded room photo into the
two control maps that keep a staged room's geometry LOCKED, so every later
staging op (furnish / restyle / exterior / Place My Furniture / multi-view --
Tasks 3.2-3.4) can restyle the contents without warping the walls:

  1. an **MLSD/lineart map** -- straight architectural lines (walls, windows,
     door frames) -- fed to **MistoLine Flux** (the MLSD-equivalent);
  2. a **depth map** -- fed to **ControlNet Union Pro 2.0**'s depth mode.

Both are extracted with the **controlnet_aux** preprocessors, then **cached per
upload** (in the ephemeral session store) so the second and every subsequent
staging op on the SAME photo reuses them WITHOUT re-preprocessing -- the Task-3.1
"Done when": "cached reuse verified (second op skips preprocessing, log line)".

Large / portrait / landscape photos are **downscaled to the working resolution**
(`config.IMAGE_STUDIO_STRUCTURE_WORKING_EDGE`, long edge, aspect preserved, each
edge floored to /16 so the maps line up with the Flux latents downstream) BEFORE
preprocessing, so a 24MP phone photo can't blow up the preprocessor or the VRAM.

Sandbox seam (`dev_phases/01_SANDBOX_WORKFLOW.md` §1-2): the preprocessors are a
model touchpoint, so extraction sits behind ONE contract -- `extract_structure()`
-- with two implementations selected by `config.component_mode("structure")`:

  * **real** -> `_real_extract_map`: runs the blind-authored preprocess-only
    recipes (`workflows/structure_lines.json` / `structure_depth.json`:
    LoadImage -> controlnet_aux `AIO_Preprocessor` -> SaveImage, NO Flux base,
    NO sampler) through the shared ComfyUI driver, injecting the preprocessor
    name. Base-independent -- it loads only the small MLSD / Depth-Anything-V2
    preprocessor, never the ~8GB Flux control base. First run in Phase 8 (the
    exact node/preprocessor names reconcile then; `docs/DEFERRED_VERIFICATION.md`).
  * **mock** -> `_mock_line_map` / `_mock_depth_map`: genuinely-usable
    representative maps built from the ACTUAL photo with pure Pillow (edge-detect
    -> crisp white lines on black for the line map; a heavily-blurred luminance
    blended with a vertical near/far gradient for the depth proxy). NOT the
    generic labelled ComfyUI placeholder -- a real map derived from the real
    pixels (the tryon_prep.py precedent), so the caching, the debug image
    endpoint, and the UI structure preview all run end to end in the sandbox and
    "inspect extraction quality" is meaningful. Real MLSD/depth quality is
    deferred to Phase 8.

Both implementations honour the same contract: given the room photo, write a
`line.png` + a `depth.png` (RGB) at the downscaled working size into the upload's
cache dir, and return a `StructureMaps`. OS-agnostic (`pathlib`); no model file
is ever downloaded here.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, Optional, Tuple

from backend import comfy_driver, config
from backend.session import SessionStore, get_store

if TYPE_CHECKING:  # PIL is imported lazily inside functions (tryon_prep.py precedent),
    from PIL.Image import Image as PILImage  # so this hint never forces an eager import

log = logging.getLogger("offline_ai.image_studio.virtual_staging.structure")

# The preprocess-only recipes live alongside this module.
WORKFLOWS_DIR = Path(__file__).resolve().parent / "workflows"

# Session-results key prefix one upload's cached maps are stored under -- wiped
# with the rest of the product's session on page exit (mirrors service `_job_key`).
CACHE_KEY_PREFIX = "staging_structure:"

# The three files an extraction writes into the upload's cache dir.
SOURCE_FILENAME = "source.png"
LINE_FILENAME = "line.png"
DEPTH_FILENAME = "depth.png"

# The `which` selectors the debug endpoint / callers address a map by.
MAP_KINDS = ("source", "line", "depth")

# The coarse two-stage progress contract structure.py reports through (stage
# label, fraction 0..1) -- mode-agnostic, so the service maps it onto the
# pollable job identically whether the real preprocessors or the mock ran.
ProgressFn = Callable[[str, float], None]


class StructureError(ValueError):
    """Raised for a bad structure request (unknown line preprocessor, an
    undecodable photo). Surfaced by the service as a 422."""


# ===========================================================================
# The result
# ===========================================================================


@dataclass(frozen=True)
class StructureMaps:
    """The extracted (or cache-reused) control maps for one uploaded room photo.

    `upload_key` is the stable per-photo id (content hash) the cache + the debug
    endpoint key off; `cache_key` folds in the working resolution + preprocessor
    + mode so a config change re-extracts instead of serving a stale map.
    `from_cache` is True when this was served from the session cache (the second
    staging op on the same photo) -- the "skipped preprocessing" signal.
    """

    upload_key: str
    cache_key: str
    source_path: Path
    line_path: Path
    depth_path: Path
    working_width: int
    working_height: int
    orientation: str  # "portrait" | "landscape" | "square"
    line_preprocessor: str  # the selected key: "mlsd" | "lineart"
    line_preprocessor_node: str  # the controlnet_aux name, e.g. "M-LSDPreprocessor"
    depth_preprocessor_node: str  # e.g. "DepthAnythingV2Preprocessor"
    mode: str  # "mock" | "real"
    from_cache: bool = False
    meta: Dict[str, object] = field(default_factory=dict)

    def map_path(self, which: str) -> Path:
        """The on-disk path for a map `which` in `MAP_KINDS`."""
        if which == "source":
            return self.source_path
        if which == "line":
            return self.line_path
        if which == "depth":
            return self.depth_path
        raise StructureError(
            f"unknown structure map {which!r}; expected one of {MAP_KINDS}"
        )

    def files_exist(self) -> bool:
        """True iff all three PNGs are still on disk (a wipe removes them)."""
        return all(self.map_path(w).is_file() for w in MAP_KINDS)

    def with_from_cache(self, value: bool) -> "StructureMaps":
        """A copy with `from_cache` flipped (frozen dataclass)."""
        return replace(self, from_cache=value)

    def to_public(self) -> Dict[str, object]:
        """A JSON-safe summary for the job meta / API (no absolute paths)."""
        return {
            "upload_key": self.upload_key,
            "working_width": self.working_width,
            "working_height": self.working_height,
            "orientation": self.orientation,
            "line_preprocessor": self.line_preprocessor,
            "line_preprocessor_node": self.line_preprocessor_node,
            "depth_preprocessor_node": self.depth_preprocessor_node,
            "mode": self.mode,
            "from_cache": self.from_cache,
        }


# ===========================================================================
# Line-preprocessor selection + keys
# ===========================================================================


def line_preprocessors() -> Dict[str, str]:
    """The supported line-map preprocessors (`{key: controlnet_aux name}`)."""
    return dict(config.IMAGE_STUDIO_STRUCTURE_LINE_PREPROCESSORS)


def resolve_line_preprocessor(name: Optional[str]) -> str:
    """Validate + normalise a line-preprocessor key, defaulting to the configured
    default (MLSD -- straight architectural lines) for `None`/empty. Raises
    `StructureError` for an unknown key."""
    if name is None or not str(name).strip():
        return config.IMAGE_STUDIO_STRUCTURE_DEFAULT_LINE
    key = str(name).strip().lower()
    if key not in config.IMAGE_STUDIO_STRUCTURE_LINE_PREPROCESSORS:
        raise StructureError(
            f"unknown line preprocessor {name!r}; expected one of "
            f"{sorted(config.IMAGE_STUDIO_STRUCTURE_LINE_PREPROCESSORS)}"
        )
    return key


def compute_upload_key(image_bytes: bytes) -> str:
    """The stable per-photo cache id: a short content hash. The SAME photo always
    yields the SAME key (so a re-upload hits the cache), and it is safe as a URL
    path segment for the debug endpoint (hex only)."""
    return hashlib.sha256(image_bytes).hexdigest()[:16]


def _cache_key(upload_key: str, working: Tuple[int, int], line_key: str, mode: str) -> str:
    """The full cache key: the photo id folded with everything that would change
    the maps, so a working-resolution / preprocessor / mode change re-extracts."""
    width, height = working
    return f"{upload_key}:{width}x{height}:{line_key}:{mode}"


# ===========================================================================
# Downscale to the working resolution (portrait / landscape / large photos)
# ===========================================================================


def _round_down_16(value: float) -> int:
    """Largest multiple of 16 <= `value` (>= 16). Flux latents are /16, so the
    working maps are aligned to 16px to line up with the staging canvas."""
    return max(16, (int(value) // 16) * 16)


def working_size(width: int, height: int) -> Tuple[int, int]:
    """The resolution the photo is preprocessed at: `width`x`height` scaled so the
    LONG edge fits `config.IMAGE_STUDIO_STRUCTURE_WORKING_EDGE`, aspect ratio
    preserved, each edge floored to a multiple of 16 (>= MIN_EDGE). A small photo
    is NOT upscaled (scale is capped at 1.0), so portrait, landscape, and huge
    photos are each handled: only oversized ones shrink."""
    edge = config.IMAGE_STUDIO_STRUCTURE_WORKING_EDGE
    if width <= 0 or height <= 0:
        floored = _round_down_16(edge)
        return floored, floored
    scale = min(1.0, edge / float(max(width, height)))
    # Align the min-edge floor to /16 too, so BOTH operands of the max() below are
    # multiples of 16 and the result always is -- even if MIN_EDGE is overridden to
    # a non-16 value (the "each edge floored to /16" invariant the docstring promises).
    min_edge = _round_down_16(config.IMAGE_STUDIO_STRUCTURE_MIN_EDGE)

    def clamp(value: float) -> int:
        return max(min_edge, _round_down_16(value))

    return clamp(width * scale), clamp(height * scale)


def orientation_of(width: int, height: int) -> str:
    if height > width:
        return "portrait"
    if width > height:
        return "landscape"
    return "square"


def _decode_and_downscale(
    image_bytes: bytes,
) -> Tuple["PILImage", Tuple[int, int], Tuple[int, int]]:
    """Decode the upload, apply its EXIF orientation, and downscale to the working
    size; return `(downscaled_RGB_image, original_size, working_size)`. Raises
    `StructureError` for an undecodable photo.

    EXIF transpose matters for staging: a portrait phone photo is usually stored
    landscape with an Orientation tag, and browsers auto-rotate it for display --
    so without `exif_transpose` the maps would come out rotated 90° from the room
    the user sees, defeating the geometry lock. We bake the rotation into the
    pixels here (a no-op for photos with no/normal EXIF), so the source, the maps,
    and the browser's upload thumbnail all agree on orientation."""
    from PIL import Image, ImageOps, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img.load()
            source = ImageOps.exif_transpose(img).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise StructureError(f"could not decode room photo ({exc})") from exc

    original = source.size  # (w, h) -- post-transpose, so orientation is honest
    target = working_size(*original)
    if target != original:
        source = source.resize(target, Image.LANCZOS)
    return source, original, target


# ===========================================================================
# The contract: extract (real via ComfyUI / mock via Pillow), cached per upload
# ===========================================================================


def get_cached(
    upload_key: str, *, store: Optional[SessionStore] = None, product_id: str = "image_studio"
) -> Optional[StructureMaps]:
    """The cached `StructureMaps` for an upload key, or None. Used by the debug
    endpoint to resolve a map file by key. Returns None if the maps were wiped
    (their files no longer exist) so a stale cache entry never serves a 404-path."""
    store = store or get_store()
    cached = store.get_result(product_id, CACHE_KEY_PREFIX + upload_key)
    if isinstance(cached, StructureMaps) and cached.files_exist():
        return cached
    return None


def peek_cache(
    image_bytes: bytes,
    *,
    line_preprocessor: Optional[str] = None,
    store: Optional[SessionStore] = None,
    product_id: str = "image_studio",
) -> Optional[StructureMaps]:
    """Would `extract_structure` be a CACHE HIT for this photo + settings? Returns
    the cached `StructureMaps` (with `from_cache=True`) iff so, else None -- WITHOUT
    decoding the full image or preprocessing. The staging endpoint calls this to
    decide whether it can skip the model load + the worker entirely (the "second
    op skips preprocessing" fast path), using the EXACT same hit condition as
    `extract_structure` (same `cache_key`), so the two never disagree."""
    from PIL import Image, UnidentifiedImageError

    store = store or get_store()
    line_key = resolve_line_preprocessor(line_preprocessor)
    mode = config.component_mode("structure")
    upload_key = compute_upload_key(image_bytes)
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            size = img.size  # header only -- no full decode
            orientation = img.getexif().get(0x0112)  # EXIF Orientation tag
    except (UnidentifiedImageError, OSError, ValueError):
        return None  # let extract_structure raise the proper StructureError
    # `extract_structure` applies `ImageOps.exif_transpose` BEFORE measuring,
    # which SWAPS width/height for the 90°/270° orientations (tags 5-8) -- the
    # common portrait-phone / real-estate case. Mirror that swap from the tag
    # alone (still no full decode) so a rotated photo isn't a false cache MISS;
    # otherwise peek_cache and extract_structure disagree on the working size and
    # the "second op skips preprocessing" fast path never fires for such photos.
    if orientation in (5, 6, 7, 8):
        size = (size[1], size[0])
    cache_key = _cache_key(upload_key, working_size(*size), line_key, mode)
    cached = store.get_result(product_id, CACHE_KEY_PREFIX + upload_key)
    if (
        isinstance(cached, StructureMaps)
        and cached.cache_key == cache_key
        and cached.files_exist()
    ):
        return cached.with_from_cache(True)
    return None


def extract_structure(
    image_bytes: bytes,
    *,
    line_preprocessor: Optional[str] = None,
    store: Optional[SessionStore] = None,
    product_id: str = "image_studio",
    on_progress: Optional[ProgressFn] = None,
    force: bool = False,
) -> StructureMaps:
    """Extract (or cache-reuse) the line + depth control maps for one room photo.

    The heart of Task 3.1. Steps: hash the upload -> if the session cache already
    holds maps for this photo at the same working res / preprocessor / mode (and
    the files still exist), RETURN them WITHOUT re-preprocessing and log the reuse
    (the "second op skips preprocessing" guarantee); otherwise downscale to the
    working resolution, run the line + depth preprocessors (real via the ComfyUI
    driver, mock via Pillow), cache the result under the upload key, and return.

    `force=True` re-extracts even on a cache hit (a "re-extract" button). Dispatch
    is on `config.component_mode("structure")`. Raises `StructureError` on a bad
    request (undecodable photo, unknown preprocessor)."""
    store = store or get_store()
    line_key = resolve_line_preprocessor(line_preprocessor)
    mode = config.component_mode("structure")
    upload_key = compute_upload_key(image_bytes)

    # -- decode + downscale FIRST (validates the photo, fixes the working size) --
    source_img, original_size, target = _decode_and_downscale(image_bytes)
    cache_key = _cache_key(upload_key, target, line_key, mode)

    # -- cache lookup: the same photo + same settings reuses, skipping prep ------
    cached = store.get_result(product_id, CACHE_KEY_PREFIX + upload_key)
    if (
        not force
        and isinstance(cached, StructureMaps)
        and cached.cache_key == cache_key
        and cached.files_exist()
    ):
        log.info(
            "staging structure: CACHE HIT for upload %s (%dx%d, line=%s, %s) -- "
            "reusing maps, SKIPPING preprocessing",
            upload_key, target[0], target[1], line_key, mode,
        )
        if on_progress is not None:
            on_progress("Reusing cached structure maps", 1.0)
        return cached.with_from_cache(True)

    # -- miss: extract fresh ----------------------------------------------------
    line_node = config.IMAGE_STUDIO_STRUCTURE_LINE_PREPROCESSORS[line_key]
    depth_node = config.IMAGE_STUDIO_STRUCTURE_DEPTH_PREPROCESSOR
    cache_dir = _cache_dir(store, product_id, upload_key)
    source_path = cache_dir / SOURCE_FILENAME
    _save_png_atomic(source_img, source_path)

    log.info(
        "staging structure: extracting maps for upload %s -- photo %dx%d -> working "
        "%dx%d (%s), line=%s (%s) + depth (%s), mode=%s",
        upload_key, original_size[0], original_size[1], target[0], target[1],
        orientation_of(*target), line_key, line_node, depth_node, mode,
    )

    line_path = cache_dir / LINE_FILENAME
    depth_path = cache_dir / DEPTH_FILENAME

    if on_progress is not None:
        on_progress("Extracting line map (architecture)…", 0.1)
    if mode == "real":
        _real_extract_map(
            source_path,
            preprocessor=line_node,
            workflow_name=config.IMAGE_STUDIO_STRUCTURE_LINE_WORKFLOW,
            out_path=line_path,
            working=target,
        )
    else:
        _mock_line_map(source_img, line_path)

    if on_progress is not None:
        on_progress("Extracting depth map…", 0.55)
    if mode == "real":
        _real_extract_map(
            source_path,
            preprocessor=depth_node,
            workflow_name=config.IMAGE_STUDIO_STRUCTURE_DEPTH_WORKFLOW,
            out_path=depth_path,
            working=target,
        )
    else:
        _mock_depth_map(source_img, depth_path)

    maps = StructureMaps(
        upload_key=upload_key,
        cache_key=cache_key,
        source_path=source_path,
        line_path=line_path,
        depth_path=depth_path,
        working_width=target[0],
        working_height=target[1],
        orientation=orientation_of(*target),
        line_preprocessor=line_key,
        line_preprocessor_node=line_node,
        depth_preprocessor_node=depth_node,
        mode=mode,
        from_cache=False,
        meta={
            "original_width": original_size[0],
            "original_height": original_size[1],
        },
    )
    store.record_result(product_id, CACHE_KEY_PREFIX + upload_key, maps)
    if on_progress is not None:
        on_progress("Structure maps ready", 0.95)
    log.info(
        "staging structure: cached maps for upload %s under '%s%s' (cache_key=%s)",
        upload_key, CACHE_KEY_PREFIX, upload_key, cache_key,
    )
    return maps


def _cache_dir(store: SessionStore, product_id: str, upload_key: str) -> Path:
    """The per-upload cache dir under the session temp tree (wiped on product
    exit, like every other transient output). One dir per photo, so a re-extract
    overwrites in place and the debug endpoint has a stable location."""
    directory = store.temp_dir(product_id) / "staging_structure" / upload_key
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _write_bytes_atomic(data: bytes, path: Path) -> None:
    """Write bytes to `path` atomically: write a per-thread-unique temp file in the
    SAME dir, then `os.replace` it into place (atomic on POSIX and Windows). Because
    the per-upload cache dir uses fixed map filenames, a re-extract (or a rare
    concurrent extraction of the same photo) rewrites the same path; the atomic
    swap means a concurrent reader -- another staging op's `_maps_to_results`
    reading the cached map, or the debug endpoint -- always sees a COMPLETE file
    (the old one or the new one), never a half-written / torn PNG."""
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{threading.get_ident()}")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        if tmp.exists():  # os.replace consumed it on success; clean up on failure
            try:
                tmp.unlink()
            except OSError:
                pass


def _save_png_atomic(image: "PILImage", path: Path) -> None:
    """Encode a PIL image to PNG and write it atomically (`_write_bytes_atomic`)."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    _write_bytes_atomic(buffer.getvalue(), path)


# ===========================================================================
# The REAL path -- controlnet_aux preprocessors through the ComfyUI driver
# ===========================================================================


def _real_extract_map(
    source_path: Path,
    *,
    preprocessor: str,
    workflow_name: str,
    out_path: Path,
    working: Tuple[int, int],
) -> Path:
    """REAL path (Phase 8): run a preprocess-only recipe (LoadImage -> controlnet_
    aux `AIO_Preprocessor` -> SaveImage) through the shared ComfyUI driver,
    injecting the `preprocessor` name + the working resolution, and save the
    returned map. Loads ONLY the small preprocessor -- never the Flux base. The
    exact node/preprocessor names are blind-authored (§5) and reconciled in
    Phase 8 against the installed controlnet_aux node."""
    workflow_path = WORKFLOWS_DIR / f"{workflow_name}.json"
    images = comfy_driver.run_workflow(
        workflow_path,
        {"title:Preprocessor": {"preprocessor": preprocessor, "resolution": max(working)}},
        input_images={"title:Room Photo": source_path},
        save_dir=out_path.parent,
        workflow_name=workflow_name,
    )
    if not images:
        raise comfy_driver.ComfyExecutionError(
            f"structure recipe '{workflow_name}' produced no map image"
        )
    _write_bytes_atomic(images[0].data, out_path)
    return out_path


def depth_map_of(image_path: Path, out_path: Path) -> Path:
    """The depth map alone, of a picture that is made during a job (the wider still of
    the extra angles, KI-258). Not cached, and in the preprocessor's own size."""
    from PIL import Image

    if config.component_mode("structure") != "real":
        with Image.open(image_path) as img:
            return _mock_depth_map(img.convert("RGB"), out_path)
    with Image.open(image_path) as img:
        size = img.size
    return _real_extract_map(
        image_path, preprocessor=config.IMAGE_STUDIO_STRUCTURE_DEPTH_PREPROCESSOR,
        workflow_name=config.IMAGE_STUDIO_STRUCTURE_DEPTH_WORKFLOW, out_path=out_path, working=size)


def room_at_working_size(image_bytes: bytes) -> "PILImage":
    """The photo as the maps are read from it: upright and at the working size."""
    return _decode_and_downscale(image_bytes)[0]


# ===========================================================================
# The MOCK path -- representative maps from the real photo (pure Pillow)
# ===========================================================================


def _mock_line_map(source_img: "PILImage", out_path: Path) -> Path:
    """MOCK line map: edge-detect the photo into crisp WHITE architectural lines
    on BLACK (the canny/MLSD-style convention MistoLine expects). A slight blur
    first suppresses pixel speckle so the lines read as structure, not noise; the
    threshold keeps only strong edges. A genuinely-usable representative map from
    the ACTUAL photo (not a labelled placeholder), so the UI preview + quality
    inspection are meaningful in the sandbox. Real MLSD is Phase 8."""
    from PIL import ImageFilter, ImageOps

    gray = source_img.convert("L").filter(ImageFilter.GaussianBlur(1.0))
    edges = ImageOps.autocontrast(gray.filter(ImageFilter.FIND_EDGES))
    threshold = max(0, min(255, config.IMAGE_STUDIO_STRUCTURE_MOCK_LINE_THRESHOLD))
    lines = edges.point(lambda p: 255 if p >= threshold else 0)
    # FIND_EDGES leaves a bright 1px frame (the image border) -- zero it so the
    # map isn't ringed by a false rectangle.
    lines = _zero_border(lines)
    _save_png_atomic(lines.convert("RGB"), out_path)
    log.info("[mock structure] line map -> %s (%s)", out_path.name, lines.size)
    return out_path


def _mock_depth_map(source_img: "PILImage", out_path: Path) -> Path:
    """MOCK depth map: a smooth grayscale PROXY -- heavily-blurred luminance
    (depth is smooth, not textured) blended with a vertical near/far gradient
    (interior rooms tend nearer at the bottom/floor -> brighter). Honestly a
    heuristic proxy (real monocular depth needs the Depth-Anything model, Phase
    8), but derived from the ACTUAL photo, so it is near=bright / far=dark like a
    real depth map and drives the whole plumbing + UI preview for real."""
    from PIL import Image, ImageFilter, ImageOps

    blur = max(0.0, config.IMAGE_STUDIO_STRUCTURE_MOCK_DEPTH_BLUR)
    smoothed = ImageOps.autocontrast(source_img.convert("L").filter(ImageFilter.GaussianBlur(blur)))
    width, height = smoothed.size
    gradient = _vertical_gradient(width, height)  # dark top (far) -> bright bottom (near)
    alpha = max(0.0, min(1.0, config.IMAGE_STUDIO_STRUCTURE_MOCK_DEPTH_GRADIENT))
    depth = Image.blend(smoothed, gradient, alpha)
    _save_png_atomic(depth.convert("RGB"), out_path)
    log.info("[mock structure] depth map -> %s (%s, proxy)", out_path.name, depth.size)
    return out_path


def _zero_border(image: "PILImage", width: int = 1) -> "PILImage":
    """Paint a `width`px black frame around a mask (kills FIND_EDGES' border ring)."""
    from PIL import ImageDraw

    draw = ImageDraw.Draw(image)
    w, h = image.size
    for i in range(max(1, width)):
        draw.rectangle([i, i, w - 1 - i, h - 1 - i], outline=0)
    return image


def _vertical_gradient(width: int, height: int) -> "PILImage":
    """A `width`x`height` grayscale gradient: black (0) at the TOP -> white (255)
    at the BOTTOM (far -> near for the depth proxy). Built row by row so it needs
    no numpy and no Pillow-version-specific helper."""
    from PIL import Image, ImageDraw

    gradient = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(gradient)
    denom = max(1, height - 1)
    for y in range(height):
        draw.line([(0, y), (width, y)], fill=int(round(255 * y / denom)))
    return gradient
