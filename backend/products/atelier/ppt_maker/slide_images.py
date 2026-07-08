"""slide_images.py -- optional Flux images for slides carrying an image-prompt.

`01_PROJECT_DESIGN.md` §7.2 item 5 + `dev_phases/PHASE_6_ATELIER.md` Task 6.3:
"generate images for slides that carry an image-prompt via the Flux T2I recipe
(user toggle; batch then release, per the Model Manager)". This is the optional
image half of PPT Maker, and -- like the Language Teacher's `lesson_render.py`
flashcards -- it owns the VRAM discipline: Flux is acquired ONCE for the whole
batch, then RELEASED, so PPT Maker never holds Flux resident beyond the batch
(§7.1 "never exceeds 16GB").

The recipe reuses the shared Flux **T2I workflow**
(`image_studio/workflows/generate_t2i.json`) through `comfy_driver`, at a wide
slide-banner size -- well under the fp8 OOM edge, so no Q5_K_S fallback is
needed (same reasoning as the Language Teacher flashcards).

Engine acquisition goes through `acquire_engine()`, which -- because PPT Maker's
two engines (VLM + Flux) share ONE product id (`config.PPT_MAKER_PRODUCT_ID`),
so the Model Manager's one-PRODUCT rule never fires on a within-PPT-Maker
change -- explicitly unloads the resident SIBLING (the VLM, left from authoring)
before loading Flux. The unload/load lines the Model Manager logs are the
"engine swaps logged correctly" evidence.

Sandbox (`dev_phases/01_SANDBOX_WORKFLOW.md`): `comfy_driver`'s MockComfyClient
returns labelled placeholder PNGs, so the whole batch -- the swap, the release,
the per-slide result plumbing -- runs end to end here; only image QUALITY is a
Phase-8 ledger row.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from backend import comfy_driver, config, model_manager, vlm
from backend.products.atelier.ppt_maker import outline as ol

log = logging.getLogger("offline_ai.atelier.ppt_maker.images")

PRODUCT_ID = config.PPT_MAKER_PRODUCT_ID

# The shared Flux T2I recipe (Image Studio owns the file; PPT Maker reuses it,
# per §7.3). Resolved relative to this package so there is no import of Image
# Studio's service module (which would pull heavy deps).
_IMAGE_STUDIO_WORKFLOWS = (
    Path(__file__).resolve().parents[1].parent / "image_studio" / "workflows"
)
SLIDE_IMAGE_WORKFLOW = _IMAGE_STUDIO_WORKFLOWS / "generate_t2i.json"

# A progress callback: (fraction 0..1, phase label) -- mirrors lesson_render.
ProgressCb = Callable[[float, str], None]


def _noop_progress(_fraction: float, _phase: str) -> None:  # pragma: no cover - trivial
    pass


class SlideImageError(RuntimeError):
    """Base class for everything this module raises."""


# ===========================================================================
# Engine acquisition -- Flux only, swapping out the VLM first
# ===========================================================================


def acquire_engine(target_key: str, *, manager=None, product_id: Optional[str] = None) -> dict:
    """Make `target_key` the ONLY PPT Maker engine resident under `product_id`,
    unloading any resident SIBLING from `PPT_MAKER_ENGINE_KEYS` first (the
    within-product swap the Model Manager's one-PRODUCT rule does not cover).
    Returns the post-acquire status. This is the single choke point that keeps
    the VLM and Flux from ever co-residing beyond budget."""
    manager = manager or model_manager.get_manager()
    product_id = product_id or PRODUCT_ID
    status = manager.status()
    loaded = set(status["loaded_models"])
    resident_others = loaded - {target_key}
    if status["active_product"] == product_id and resident_others:
        log.info(
            "PPT Maker: swapping engine -- unloading %s before loading '%s' "
            "(one engine at a time, §7.1)",
            sorted(resident_others), target_key,
        )
        manager.unload_product(product_id)
    return manager.acquire(product_id, [target_key])


def release_engines(*, manager=None, product_id: Optional[str] = None) -> bool:
    """Unload whatever PPT Maker engine is resident (the "then RELEASE" step
    after the image batch). Returns True iff something was actually unloaded."""
    manager = manager or model_manager.get_manager()
    product_id = product_id or PRODUCT_ID
    return manager.unload_product(product_id)


# ===========================================================================
# The image batch: Flux T2I per image-prompt slide, then RELEASE
# ===========================================================================


def _full_prompt(prompt: str) -> str:
    return f"{prompt}. {config.PPT_MAKER_IMAGE_STYLE}"


def _stable_seed(text: str) -> int:
    """A deterministic per-prompt seed so a re-render of the same slide image is
    reproducible (and the mock placeholder is stable)."""
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest(), 16) % (2**32)


def _image_params(prompt: str) -> Dict[str, dict]:
    """Inject into the shared generate_t2i recipe by node title (the same titles
    Image Studio's generate + the Language Teacher flashcards use)."""
    return {
        "title:Positive Prompt": {"text": _full_prompt(prompt)},
        "title:Flux Guidance": {"guidance": float(config.PPT_MAKER_IMAGE_GUIDANCE)},
        "title:Sampler": {
            "seed": _stable_seed(prompt),
            "steps": int(config.PPT_MAKER_IMAGE_STEPS),
            "denoise": 1.0,
        },
        "title:Empty Latent": {
            "width": int(config.PPT_MAKER_IMAGE_WIDTH),
            "height": int(config.PPT_MAKER_IMAGE_HEIGHT),
            "batch_size": 1,
        },
    }


def render_slide_images(
    deck: Dict[str, Any],
    *,
    save_dir: Path,
    manager=None,
    on_progress: Optional[ProgressCb] = None,
    only_indices: Optional[List[int]] = None,
    acquire: bool = True,
    release: bool = True,
) -> List[Dict[str, Any]]:
    """Batch-generate a Flux image per image-prompt slide in `deck`, returning
    `[{slide_index, title, prompt, data_url}]`. Acquires Flux (`image_primary`)
    ONCE for the whole batch (swapping out the VLM first) unless `acquire=False`,
    and RELEASES it afterward unless `release=False` -- the exact "batch then
    release" the task pins.

    `only_indices` limits the batch to specific slide indices (a per-slide
    regenerate); None does every image-prompt slide. A deck with no image-prompt
    slides is a no-op (returns []), and the toggle-off case never calls this.
    """
    progress = on_progress or _noop_progress
    manager = manager or model_manager.get_manager()
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    slides = ol.image_prompt_slides(deck)
    if only_indices is not None:
        wanted = set(only_indices)
        slides = [s for s in slides if s["index"] in wanted]
    if not slides:
        return []

    if acquire:
        acquire_engine(config.PPT_MAKER_IMAGE_KEY, manager=manager)
    log.info(
        "PPT Maker: batching %d slide image(s) via Flux (est VRAM %.2fGB)",
        len(slides), manager.estimated_vram_gb(),
    )
    results: List[Dict[str, Any]] = []
    total = len(slides)
    try:
        for idx, slide in enumerate(slides):
            label = slide.get("title") or slide["prompt"][:24]
            progress(idx / total, f"Drawing image {idx + 1}/{total}: {label}")
            try:
                images = comfy_driver.run_workflow(
                    SLIDE_IMAGE_WORKFLOW,
                    _image_params(slide["prompt"]),
                    save_dir=save_dir / f"slide_{slide['index']}",
                    workflow_name="ppt_maker_slide_image",
                )
            except comfy_driver.ComfyError as exc:
                raise SlideImageError(
                    f"slide image generation failed for slide {slide['index']}: {exc}"
                ) from exc
            if not images:
                raise SlideImageError(
                    f"slide image generation returned no image for slide {slide['index']}"
                )
            image = images[0]
            results.append(
                {
                    "slide_index": slide["index"],
                    "title": slide.get("title", ""),
                    "prompt": slide["prompt"],
                    "data_url": vlm.image_bytes_to_data_url(image.data, "image/png"),
                }
            )
        progress(1.0, "Slide images done")
    finally:
        if release:
            released = release_engines(manager=manager)
            log.info("PPT Maker: released Flux after slide images (unloaded=%s)", released)
    log.info("PPT Maker: %d slide image(s) rendered", len(results))
    return results
