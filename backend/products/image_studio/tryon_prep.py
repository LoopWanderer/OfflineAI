"""tryon_prep.py -- the Try-On mask/densepose prep helper (Task 2.6).

`01_PROJECT_DESIGN.md` §4.2b "Virtual try-on": FLUX.1-Fill-dev fp8 + the
CatVTON-Flux LoRA + **mask/densepose prep**. CatVTON-Flux is an *inpainting*
try-on: it regenerates the person's clothing region conditioned on the garment,
so it needs an **agnostic mask** -- the region of the person photo to repaint
(the current clothes), built the way the original CatVTON automasker does it
(SCHP human-parsing + DensePose, parameterised by garment `cloth_type`). This
module owns that preprocessing step, "automatic first, with a manual mask-brush
fallback" (the manual mask -- from the Task 2.4 canvas -- is handled by the
service; this module is the AUTOMATIC path plus the shared category/prompt logic).

Sandbox seam (`dev_phases/01_SANDBOX_WORKFLOW.md` §1-2): the automatic masker is
a model touchpoint (SCHP + DensePose), so it sits behind ONE contract --
`build_agnostic_mask()` -- with two implementations selected by
`config.component_mode("tryon_mask")`:

  * **real**  -> `_real_agnostic_mask`: runs the blind-authored `tryon_mask.json`
    recipe through the shared ComfyUI driver (SCHP parsing + DensePose -> agnostic
    mask by `cloth_type`). Loads only the small parsing/densepose models, never the
    11GB Fill base. Executed for the first time in Phase 8 (the exact parsing node
    classes are reconciled then; `docs/DEFERRED_VERIFICATION.md`).
  * **mock**  -> `_geometric_agnostic_mask`: a deterministic, pure-Pillow clothing
    mask -- a rounded torso/limb region over the category's vertical band of the
    person silhouette. This is a REAL binary mask (not a labelled placeholder), so
    the whole try-on flow -- auto-mask preview, the manual-brush fallback, and the
    Fill inpaint plumbing -- runs end to end in the sandbox and is assertable in
    tests.

Both implementations honour the same contract: given a person image path + a
garment category, return a black/white mask PNG on disk (white = the clothing
region to regenerate) at the person image's own resolution, so it lines up 1:1
with the photo (the workflow resizes it alongside the person). OS-agnostic
(`pathlib`); no model files are ever downloaded here.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from backend import comfy_driver, config, vlm
from backend.products.image_studio import garment_words

log = logging.getLogger("offline_ai.image_studio.tryon_prep")

# The recipe the REAL automatic masker runs (SCHP human-parsing + DensePose ->
# agnostic mask). Lives alongside the other Image Studio recipes.
_MASK_WORKFLOW = "tryon_mask"


class TryOnCategoryError(ValueError):
    """Raised for an unknown garment category (surfaced by the service as 422)."""


def categories() -> List[str]:
    """The supported garment categories (`upper` / `lower` / `overall`)."""
    return list(config.IMAGE_STUDIO_TRYON_CATEGORIES.keys())


def resolve_category(category: Optional[str]) -> str:
    """Validate + normalise a garment category, falling back to the configured
    default for `None`/empty. Raises `TryOnCategoryError` for an unknown value."""
    if category is None or not str(category).strip():
        return config.IMAGE_STUDIO_TRYON_DEFAULT_CATEGORY
    key = str(category).strip().lower()
    if key not in config.IMAGE_STUDIO_TRYON_CATEGORIES:
        raise TryOnCategoryError(
            f"unknown garment category {category!r}; expected one of {categories()}"
        )
    return key


def category_spec(category: str) -> Dict:
    """The `IMAGE_STUDIO_TRYON_CATEGORIES` entry for a resolved category."""
    return config.IMAGE_STUDIO_TRYON_CATEGORIES[resolve_category(category)]


def garment_prompt(category: str, description: str = "") -> str:
    """The text of a try-on: the person wears the garment `description` tells of, or,
    without one, the category's general words. The garment's picture alone often isn't
    enough: the model then draws a white T-shirt (KI-248, `garment_words.py`)."""
    garment = garment_words.tidy(description) or category_spec(category)["prompt_noun"]
    return config.IMAGE_STUDIO_TRYON_PROMPT_TEMPLATE.replace("{garment}", garment)


def cloth_type(category: str) -> str:
    """The CatVTON / SCHP+DensePose `cloth_type` for this category."""
    return category_spec(category)["cloth_type"]


def _person_size(person_path: Path) -> Tuple[int, int]:
    from PIL import Image

    with Image.open(person_path) as img:
        return vlm.upright_size(img)


# ===========================================================================
# The garment's half of the picture
# ===========================================================================

_WHITE = (255, 255, 255)


def fit_garment(garment_path: Path, size: Tuple[int, int]) -> Path:
    """The garment picture for a person canvas of `size`: in its own shape, in the
    middle, with white around it (KI-208; the recipe alone would stretch it).
    Transparent parts become white too. An opaque picture that already has the
    person's shape is returned as it is."""
    from PIL import Image, ImageOps

    width, height = size
    with Image.open(garment_path) as opened:
        picture = ImageOps.exif_transpose(opened)
        if picture.mode.startswith("I;16"):  # 16-bit grey: convert() alone would clip it to white
            picture = picture.convert("I").point(lambda value: value / 256).convert("L")
        see_through = False
        if picture.has_transparency_data:
            picture = picture.convert("RGBA")
            see_through = picture.getchannel("A").getextrema()[0] < 255
            if see_through:
                picture = Image.alpha_composite(Image.new("RGBA", picture.size, _WHITE + (255,)), picture)
        picture = picture.convert("RGB")

    stretch = (picture.width * height) / (picture.height * width)
    if max(stretch, 1 / stretch) - 1 <= config.IMAGE_STUDIO_TRYON_GARMENT_SHAPE_TOLERANCE:
        if not see_through:
            return garment_path
        fitted = picture
    else:
        scale = min(width / picture.width, height / picture.height)
        inner = (max(1, min(width, round(picture.width * scale))),
                 max(1, min(height, round(picture.height * scale))))
        fitted = Image.new("RGB", (width, height), _WHITE)
        fitted.paste(picture.resize(inner, Image.LANCZOS),
                     ((width - inner[0]) // 2, (height - inner[1]) // 2))
    # Beside the upload, so that it goes when the session does. The whole file name
    # is in it: a .png and a .jpg of the same name are two garments.
    out = garment_path.with_name(f"{garment_path.name}_fitted.png")
    fitted.save(out, format="PNG")
    return out


# ===========================================================================
# The contract: automatic agnostic-mask build (real via ComfyUI / mock via Pillow)
# ===========================================================================


def build_agnostic_mask(
    person_path: Path,
    *,
    category: str,
    out_dir: Path,
    on_progress: Optional[Callable[[comfy_driver.ProgressEvent], None]] = None,
) -> Path:
    """Detect the clothing region on the person photo and write the agnostic
    inpaint mask (white = the region to regenerate) as a PNG in `out_dir`, at
    the person image's own resolution. Dispatches real vs mock on
    `config.component_mode("tryon_mask")`. Returns the mask path."""
    category = resolve_category(category)
    out_dir.mkdir(parents=True, exist_ok=True)
    if config.component_mode("tryon_mask") == "real":
        return _real_agnostic_mask(
            person_path, category=category, out_dir=out_dir, on_progress=on_progress
        )
    return _geometric_agnostic_mask(person_path, category=category, out_dir=out_dir)


def _real_agnostic_mask(
    person_path: Path,
    *,
    category: str,
    out_dir: Path,
    on_progress: Optional[Callable[[comfy_driver.ProgressEvent], None]] = None,
) -> Path:
    """REAL path (Phase 8): run the SCHP-parsing + DensePose agnostic-mask recipe
    (`tryon_mask.json`) through the shared ComfyUI driver, injecting the garment
    `cloth_type`, and save the returned mask. Loads only the small parsing/
    densepose models -- NOT the Fill base. The exact parsing node classes are
    blind-authored (§5) and reconciled in Phase 8 against the installed nodes."""
    workflow_path = Path(__file__).resolve().parent / "workflows" / f"{_MASK_WORKFLOW}.json"
    images = comfy_driver.run_workflow(
        workflow_path,
        {"title:Cloth Type": {"cloth_type": cloth_type(category)}},
        input_images={"title:Person Image": person_path},
        on_progress=on_progress,
        save_dir=out_dir,
        workflow_name=_MASK_WORKFLOW,
    )
    if not images:
        raise comfy_driver.ComfyExecutionError("tryon_mask recipe produced no mask image")
    mask_path = out_dir / "auto_mask.png"
    mask_path.write_bytes(images[0].data)
    return mask_path


def _geometric_agnostic_mask(person_path: Path, *, category: str, out_dir: Path) -> Path:
    """MOCK path: a deterministic clothing-region mask (pure Pillow) -- a rounded
    torso/limb region over the category's vertical band of the person, inset from
    the sides so it reads as a body region rather than a full-width block. White =
    the region the Fill inpaint regenerates; black elsewhere. A genuinely usable
    binary mask (the sandbox demo shows it; tests assert its geometry)."""
    from PIL import Image, ImageDraw

    width, height = _person_size(person_path)
    width = max(1, width)
    height = max(1, height)
    top_frac, bottom_frac = category_spec(category)["band"]
    top = int(round(top_frac * height))
    bottom = int(round(bottom_frac * height))
    inset = int(round(config.IMAGE_STUDIO_TRYON_MASK_SIDE_INSET * width))
    left = min(inset, max(0, width // 2 - 1))
    right = max(width - inset, left + 1)
    top = max(0, min(top, height - 1))
    bottom = max(top + 1, min(bottom, height))

    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    radius = max(1, int(round(0.12 * (right - left))))
    box = [left, top, max(left + 1, right - 1), max(top + 1, bottom - 1)]
    try:
        draw.rounded_rectangle(box, radius=radius, fill=255)
    except (AttributeError, TypeError):  # very old Pillow without rounded_rectangle
        draw.rectangle(box, fill=255)

    mask_path = out_dir / "auto_mask.png"
    mask.save(mask_path, format="PNG")
    log.info(
        "[mock tryon_mask] geometric agnostic mask for category '%s' at %dx%d "
        "(band y=%d..%d, x=%d..%d) -> %s",
        category, width, height, top, bottom, left, right, mask_path.name,
    )
    return mask_path
