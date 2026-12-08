"""tryon.py -- put the designed pieces on the uploaded person, one pass each.

Order: the lower-body piece (or the dress) first, then the top, outerwear
last (`catalog.tryon_order`). Each pass is Image Studio's CatVTON-Flux try-on
(`image_studio.service.run_tryon_pass`) on FLUX.1-Fill fp8, and its output is
the person for the next pass.

Masks (white = repaint):
  * "outline" (default) -- BiRefNet cuts the person out once; the mask is the
    silhouette inside the piece's body band (`CLOTHES_OUTLINE_BANDS`, measured
    from the top of the head), widened a little so a looser garment fits.
    Uses only models that run today.
  * "auto" -- Image Studio's clothing parser (`tryon_prep`), which needs the
    CatVTON mask pack (KI-049). Any piece whose auto mask fails falls back to
    the outline mask; the job says so.

All masks are made from the ORIGINAL photo before the Fill base loads, so the
models load in order, one at a time: [BiRefNet] -> FLUX.1-Fill + CatVTON ->
[Real-ESRGAN for the optional 2x].
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
from PIL import Image

from backend import comfy_driver, config, model_manager, session
from backend.products.atelier import design_jobs
from backend.products.atelier.clothes_designer import catalog
from backend.products.image_studio import service as image_service
from backend.products.image_studio import tryon_prep

log = logging.getLogger("offline_ai.atelier.clothes_designer.tryon")

PRODUCT_ID = config.CLOTHES_PRODUCT_ID
IMAGE_WORKFLOWS = Path(__file__).resolve().parents[2] / "image_studio" / "workflows"
REMOVEBG_WORKFLOW = IMAGE_WORKFLOWS / "removebg.json"
UPSCALE_WORKFLOW = IMAGE_WORKFLOWS / "upscale.json"


class TryOnError(RuntimeError):
    """A try-on step failed (the job reports it)."""


# ===========================================================================
# The outline mask
# ===========================================================================


def silhouette_from_cutout(cutout: Image.Image) -> np.ndarray:
    """Boolean person mask from a cut-out. An image without transparency (the
    sandbox placeholder) counts as all person."""
    rgba = cutout.convert("RGBA")
    alpha = np.asarray(rgba)[..., 3]
    if alpha.min() > 250:
        return np.ones(alpha.shape, dtype=bool)
    return alpha > 128


def outline_mask(person: np.ndarray, category: str) -> Image.Image:
    """The piece's body band of the silhouette, widened by the band's `grow`."""
    import cv2

    spec = config.CLOTHES_OUTLINE_BANDS[category]
    rows = np.where(person.any(axis=1))[0]
    if rows.size == 0:
        raise TryOnError("no person was found in the photo (the cut-out is empty)")
    top, bottom = int(rows.min()), int(rows.max())
    height = bottom - top + 1
    y0 = top + int(round(spec["band"][0] * height))
    y1 = top + int(round(spec["band"][1] * height))
    band = person.copy()
    band[:y0] = False
    band[y1 + 1:] = False
    grow = max(1, int(round(spec["grow"] * height)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
    widened = cv2.dilate(band.astype(np.uint8) * 255, kernel)
    # Never grow up into the face; the lower edge may grow (a longer hem).
    widened[:y0] = 0
    return Image.fromarray(widened, "L")


# ===========================================================================
# The chain
# ===========================================================================


@dataclass
class Garment:
    piece: str
    image: bytes
    description: str = ""

    @property
    def category(self) -> str:
        return config.CLOTHES_PIECES[self.piece]["category"]


@dataclass
class TryOnStep:
    piece: str
    category: str
    mask_source: str
    mask_png: bytes
    image_png: bytes


@dataclass
class TryOnResult:
    final_png: bytes
    width: int
    height: int
    steps: List[TryOnStep] = field(default_factory=list)
    model_order: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


def _png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


PhaseFn = Callable[[float, str], None]


def run_chain(
    person_png: bytes,
    garments: List[Garment],
    *,
    mask_mode: str,
    upscale: bool,
    save_dir: Path,
    on_phase: Optional[PhaseFn] = None,
    manager: Optional[model_manager.ModelManager] = None,
) -> TryOnResult:
    manager = manager or model_manager.get_manager()
    store = session.get_store()
    on_phase = on_phase or (lambda _f, _p: None)
    order = catalog.tryon_order([g.piece for g in garments])
    by_piece = {g.piece: g for g in garments}
    keys_used: List[str] = []
    notes: List[str] = []

    def use(key: str) -> None:
        design_jobs.acquire_only(manager, PRODUCT_ID, [key], config.CLOTHES_ENGINE_KEYS)
        if not keys_used or keys_used[-1] != key:
            keys_used.append(key)

    with Image.open(io.BytesIO(person_png)) as opened:
        person = opened.convert("RGB")
    person_path = store.save_upload(PRODUCT_ID, "clothes_person.png", _png(person))

    # -- 1. Masks, from the original photo -----------------------------------
    masks: Dict[str, Image.Image] = {}
    sources: Dict[str, str] = {}
    if mask_mode == "auto":
        on_phase(0.05, "Finding the clothing areas…")
        for piece in order:
            category = by_piece[piece].category
            try:
                path = tryon_prep.build_agnostic_mask(person_path, category=category,
                                                      out_dir=save_dir / f"auto_{piece}")
                with Image.open(path) as m:
                    masks[piece] = m.convert("L").resize(person.size, Image.NEAREST)
                sources[piece] = "auto"
            except comfy_driver.ComfyError as exc:
                log.warning("clothes try-on: auto mask for %s failed (%s) -- using the outline", piece, exc)
                notes.append(f"The automatic mask failed for the {piece} ({exc}); the body outline was used.")
    missing = [p for p in order if p not in masks]
    if missing:
        on_phase(0.1, "Cutting the person out (body outline)…")
        use(config.CLOTHES_OUTLINE_KEY)
        cut = comfy_driver.run_workflow(
            REMOVEBG_WORKFLOW, {}, input_images={"title:Input Image": person_path},
            save_dir=save_dir / "outline", workflow_name="clothes_outline",
        )
        if not cut:
            raise TryOnError("the person cut-out returned no image")
        with Image.open(io.BytesIO(cut[0].data)) as cutout:
            silhouette = silhouette_from_cutout(cutout.resize(person.size, Image.NEAREST))
        for piece in missing:
            masks[piece] = outline_mask(silhouette, by_piece[piece].category)
            sources[piece] = "outline"

    # -- 2. One CatVTON pass per piece ---------------------------------------
    use(config.CLOTHES_TRYON_KEY)
    current_path = person_path
    current = person
    steps: List[TryOnStep] = []
    for i, piece in enumerate(order, start=1):
        garment = by_piece[piece]
        name = config.CLOTHES_PIECES[piece]["name"].lower()
        on_phase(0.15 + 0.7 * (i - 1) / len(order), f"Trying on the {name} ({i}/{len(order)})…")
        mask = masks[piece].resize(current.size, Image.NEAREST)
        mask_path = store.save_upload(PRODUCT_ID, f"clothes_mask_{piece}.png", _png(mask))
        garment_path = store.save_upload(PRODUCT_ID, f"clothes_garment_{piece}.png", garment.image)
        images = image_service.run_tryon_pass(
            current_path, garment_path, mask_path,
            category=garment.category,
            prompt=catalog.tryon_prompt(garment.description, garment.category),
            save_dir=save_dir / f"pass_{i}_{piece}", workflow_name="clothes_tryon",
        )
        if not images:
            raise TryOnError(f"the try-on pass for the {name} returned no image")
        with Image.open(io.BytesIO(images[0].data)) as out:
            current = out.convert("RGB")
        current_path = store.save_upload(PRODUCT_ID, f"clothes_after_{piece}.png", _png(current))
        steps.append(TryOnStep(piece=piece, category=garment.category, mask_source=sources[piece],
                               mask_png=_png(mask), image_png=_png(current)))

    # -- 3. Optional 2x ------------------------------------------------------
    if upscale:
        on_phase(0.9, "Upscaling the result 2×…")
        use(config.CLOTHES_UPSCALE_KEY)
        scale = config.CLOTHES_UPSCALE_SCALE
        width, height = current.width * scale, current.height * scale
        up = comfy_driver.run_workflow(
            UPSCALE_WORKFLOW,
            {"title:Load Upscaler": {"model_name": config.IMAGE_STUDIO_EDIT_UPSCALE_MODELS[scale]},
             "title:Resize To Target": {"width": width, "height": height}},
            input_images={"title:Input Image": current_path},
            save_dir=save_dir / "upscale", workflow_name="clothes_upscale",
        )
        if not up:
            raise TryOnError("the upscale returned no image")
        with Image.open(io.BytesIO(up[0].data)) as out:
            current = out.convert("RGB")
            if current.size != (width, height):
                current = current.resize((width, height), Image.LANCZOS)

    return TryOnResult(final_png=_png(current), width=current.width, height=current.height,
                       steps=steps, model_order=keys_used, notes=notes)
