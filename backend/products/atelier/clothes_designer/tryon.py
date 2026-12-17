"""tryon.py -- put the designed pieces on the uploaded person, one pass each.

Order: the lower-body piece (or the dress) first, then the top, outerwear
last (`catalog.tryon_order`). Each pass is Image Studio's CatVTON-Flux try-on
(`image_studio.service.run_tryon_pass`) on FLUX.1-Fill fp8, and its output is
the person for the next pass.

Masks (white = repaint):
  * "outline" (default) -- BiRefNet cuts the person out once; the mask is the
    silhouette inside the piece's body band (`CLOTHES_OUTLINE_BANDS`, measured
    from the top of the head), widened a little so a looser garment fits. For
    the lower body and for dresses up to "midi" it ends at the top of the shoes
    (`shoe_top`).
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


def _extent(person: np.ndarray) -> tuple:
    """(the row of the top of the head, the height of the person) in px."""
    rows = np.where(person.any(axis=1))[0]
    if rows.size == 0:
        raise TryOnError("no person was found in the photo (the cut-out is empty)")
    return int(rows.min()), int(rows.max()) - int(rows.min()) + 1


def shoe_top(photo: Image.Image, person: np.ndarray) -> Optional[int]:
    """The row where the old trousers end and the shoes begin, or None: the lowest clear
    change of colour on the person just above the ground, to a colour that isn't the
    one on the calves. The lowest, so that a lighter turn-up is still trousers."""
    import cv2

    top, height = _extent(person)
    lab = cv2.cvtColor(np.asarray(photo.convert("RGB")).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    window = max(2, int(round(0.025 * height)))

    def colour(y0: int, y1: int, of=np.median) -> Optional[np.ndarray]:
        pixels = lab[max(0, y0):y1][person[max(0, y0):y1]]
        return of(pixels, axis=0) if len(pixels) >= window else None

    def change(y: int, of=np.median) -> float:
        above, below = colour(y - window, y, of), colour(y, y + window, of)
        return float(np.linalg.norm(above - below)) if above is not None and below is not None else 0.0

    calves = colour(top + int(0.80 * height), top + int(0.88 * height))
    if calves is None:
        return None
    low, high = (top + int(round(f * height)) for f in config.CLOTHES_SHOE_TOP_RANGE)
    changes = {y: change(y) for y in range(low - 1, high + 2)}
    enough = max(config.CLOTHES_SHOE_TOP_CONTRAST, 0.5 * max(changes.values()))
    for y in range(high, low - 1, -1):
        if changes[y] >= enough and changes[y] >= max(changes[y - 1], changes[y + 1]):
            below = colour(y, y + window)
            if np.linalg.norm(below - calves) >= config.CLOTHES_SHOE_TOP_CONTRAST:
                # The median is sure of the change, but not of its row; the mean is.
                return max(range(y - window, y + 1), key=lambda row: change(row, np.mean))
    return None


def _widest_piece(row: np.ndarray) -> int:
    """The length of the longest unbroken stretch of the person in a row, in px."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], row.astype(np.int8), [0]])))
    return int((edges[1::2] - edges[::2]).max(initial=0))


def _end_at_shoes(photo: Optional[Image.Image], person: np.ndarray, *, dress: bool = False) -> int:
    """The last row to paint for a piece that leaves the shoes alone."""
    top, height = _extent(person)
    margin = int(round(config.CLOTHES_SHOE_TOP_MARGIN * height))
    found = shoe_top(photo, person) if photo is not None else None
    if found is not None:
        return found + margin
    if top + height >= person.shape[0] - margin:
        return person.shape[0] - 1  # no feet in the photo: what is at its edge are the trousers
    end = top + int(round(config.CLOTHES_SHOE_TOP_DEFAULT * height))
    if dress:
        hips = top + int(round(config.CLOTHES_OUTLINE_HIPS * height))
        if _widest_piece(person[end]) >= 0.85 * person[hips].sum():
            # One piece, about as wide at the ground as the hips: an old gown that hides
            # the shoes. It has to go, down to its hem.
            return top + height - 1
    return end


def outline_mask(person: np.ndarray, category: str, photo: Optional[Image.Image] = None,
                 end: Optional[float] = None, keep_shoes: bool = False) -> Image.Image:
    """The piece's body band of the silhouette, widened by the band's `grow`. A piece of
    the lower body ends where the shoes begin, which the `photo` tells; so does a dress
    with `keep_shoes`. `end` is for a piece that is longer than its band (a long coat, a
    tunic): it ends there, and below the hips it hangs across the gap between the legs."""
    import cv2

    spec = config.CLOTHES_OUTLINE_BANDS[category]
    top, height = _extent(person)
    y0 = top + int(round(spec["band"][0] * height))
    y1 = top + int(round((end or spec["band"][1]) * height))
    shoes = category == "lower" or keep_shoes
    if shoes:
        y1 = min(y1, _end_at_shoes(photo, person, dress=category == "overall"))
    band = person.copy()
    band[:y0] = False
    band[y1 + 1:] = False
    if end:
        for y in range(top + int(round(config.CLOTHES_OUTLINE_HIPS * height)), min(y1 + 1, len(band))):
            across = np.flatnonzero(band[y])
            if across.size:
                band[y, across[0]:across[-1] + 1] = True
    grow = max(1, int(round(spec["grow"] * height)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
    widened = cv2.dilate(band.astype(np.uint8) * 255, kernel)
    # Never grow up into the face; the lower edge may grow (a longer hem), but not over
    # the shoes.
    widened[:y0] = 0
    if shoes:
        widened[y1 + 1:] = 0
    return Image.fromarray(widened, "L")


# ===========================================================================
# The chain
# ===========================================================================


@dataclass
class Garment:
    piece: str
    image: bytes
    description: str = ""
    length: str = ""  # as chosen in the design ("knee length")

    @property
    def category(self) -> str:
        return config.CLOTHES_PIECES[self.piece]["category"]

    @property
    def outline_end(self) -> Optional[float]:
        """Where the outline ends when the piece is longer than its category's band."""
        return config.CLOTHES_OUTLINE_LENGTHS.get(self.piece, {}).get(self.length)

    @property
    def keeps_shoes(self) -> bool:
        return self.category == "lower" or (
            self.piece == "dress" and self.length in config.CLOTHES_DRESS_KEEPS_SHOES)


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
            masks[piece] = outline_mask(silhouette, by_piece[piece].category, person,
                                        by_piece[piece].outline_end, by_piece[piece].keeps_shoes)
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
