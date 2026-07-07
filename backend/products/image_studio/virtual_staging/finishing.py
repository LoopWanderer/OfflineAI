"""finishing.py -- Virtual Staging finishing loop: touch-up (Task 3.5).

`01_PROJECT_DESIGN.md` §4.4's staging journey ("refine -> upscale -> export").
"Touch up" reopens the Task-2.4 mask-brush inpaint on the CURRENT staged/placed
result, but on the Fill **GGUF Q5_K_S** base (`image_place` -- the SAME
MODEL_TABLE row / weights file Place My Furniture already loads) instead of
Task 2.4's fp8 Fill base, so a touch-up stays in the control-heavy format every
other staging op uses (§4.3) and shares a warm base with Place My Furniture (no
reload if it's already resident). A single PLAIN masked-inpaint pass -- no
ControlNet / IP-Adapter stack -- with the SAME sampler shape (steps/guidance/
denoise) as Task 2.4's `IMAGE_STUDIO_EDIT_INPAINT_*`, so only the base format
changes. Q5_K_S -> Q4_K_M is the OOM fallback, mirroring every other staging
pass (`staging.py` / `place_furniture.py`'s `_run_pass`).

"Upscale" needs NO module here -- it is Task 2.4's Real-ESRGAN recipe verbatim
(base-independent, `image_upscale`); `virtual_staging/service.py` composes
`image_studio.service._build_upscale_plan` directly for it, so there is nothing
to add beyond thin HTTP glue.

Sandbox seam (`dev_phases/01_SANDBOX_WORKFLOW.md`): the ONLY engine touchpoint
is `comfy_driver.run_workflow` (Task 2.1's mock validates the recipe, simulates
progress, and returns a labelled Pillow placeholder), so the working-size math,
the Q4_K_M fallback, and the VRAM estimate all run FOR REAL in the sandbox. Real
render quality + measured VRAM are Phase-8 ledger rows
(`docs/DEFERRED_VERIFICATION.md`). OS-agnostic (`pathlib`); no model file is
downloaded here.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from backend import comfy_driver, config
from backend.products.image_studio.service import _edit_working_size
from backend.products.image_studio.virtual_staging import place_furniture

log = logging.getLogger("offline_ai.image_studio.virtual_staging.finishing")

# The touch-up recipe lives alongside the other staging workflows.
WORKFLOWS_DIR = Path(__file__).resolve().parent / "workflows"

# A ComfyUI progress-event callback (same shape staging.py / place_furniture.py use).
ProgressFn = Callable[[comfy_driver.ProgressEvent], None]

# Sandbox-only forced-OOM sentinel node id for the touch-up recipe (mirrors
# staging._MOCK_OOM_NODE_ID / place_furniture._MOCK_OOM_NODE_ID) -- so the
# documented Q5_K_S->Q4_K_M fallback is exercised for real in the sandbox by
# raising the resolution.
_MOCK_OOM_NODE_ID = "__mock_touchup_oom__"


class FinishingError(ValueError):
    """A bad finishing-loop request. Surfaced by the service as a 422."""


# ===========================================================================
# Working-size math -- REUSES image_studio.service._edit_working_size (the
# virtual_staging/service.py module already imports several private helpers
# across this exact module boundary), so touch-up runs at the SAME Fill-family
# budget Task 2.4's inpaint uses with ONE source of truth for the policy.
# ===========================================================================

working_size = _edit_working_size


# ===========================================================================
# Peak-VRAM estimate -- base only (no ControlNet/IP-Adapter stack here), REUSES
# Place My Furniture's per-quant Fill-base estimate directly (the SAME weights
# file / MODEL_TABLE row, and place_furniture is a sibling module already
# imported by virtual_staging/service.py -- one source of truth, not a copy).
# ===========================================================================

base_vram_gb = place_furniture.base_vram_gb


# ===========================================================================
# The engine seam -- one Q5_K_S pass with the Q4_K_M OOM fallback (§4.3)
# ===========================================================================


def _q4km_variant(workflow: Dict[str, dict]) -> Dict[str, dict]:
    """A copy of the touch-up recipe with the Fill loader's `unet_name` swapped
    to the lighter Q4_K_M quant -- the design's deep OOM fallback (§4.3). Only
    the `UnetLoaderGGUF` widget changes (mirrors place_furniture._q4km_variant)."""
    return comfy_driver.inject_params(
        workflow, {"title:Load Fill Model": {"unet_name": config.IMAGE_STUDIO_PLACE_Q4KM_UNET}}
    )


def _should_force_mock_oom(width: int, height: int) -> bool:
    """Sandbox only: at/above the shared Q5_K_S OOM edge, force the MOCK
    ComfyUI to OOM on the Q5_K_S primary so the documented Q5_K_S->Q4_K_M
    fallback is exercised for real (mirrors staging._should_force_mock_oom /
    place_furniture's). Never fires in real mode."""
    edge = config.IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX
    return (
        config.component_mode("comfy") == "mock"
        and edge > 0
        and max(width, height) >= edge
    )


@dataclass
class TouchUpResult:
    """The touched-up render + the evidence the service records on the job."""

    images: List[comfy_driver.ComfyImage]
    base_used: str
    working_size: Tuple[int, int]
    est_peak_vram_gb: float


def run_touch_up(
    *,
    image_path: Path,
    mask_path: Path,
    prompt: str,
    size: Tuple[int, int],
    save_dir: Path,
    on_progress: Optional[ProgressFn] = None,
) -> TouchUpResult:
    """Mask-brush inpaint the CURRENT staged/placed result on the Fill GGUF
    Q5_K_S base (Task 2.4's inpaint, staying in the control-heavy format) --
    ONE plain pass, no ControlNet/IP-Adapter. Q5_K_S -> Q4_K_M on OOM (ComfyUI's
    VRAM is freed before the retry, mirrors every other staging OOM fallback).

    Raises `comfy_driver.ComfyError` on an engine failure (the caller marks the
    job failed). Peak-VRAM is an ESTIMATE for the "<16GB" evidence; the REAL
    peak is a Phase-8 measurement (`docs/DEFERRED_VERIFICATION.md`)."""
    width, height = working_size(size)
    params = {
        "title:Positive Prompt": {"text": prompt},
        "title:Flux Guidance": {"guidance": config.IMAGE_STUDIO_EDIT_INPAINT_GUIDANCE},
        "title:Sampler": {
            "seed": random.randint(0, 2**32 - 1),
            "steps": config.IMAGE_STUDIO_EDIT_INPAINT_STEPS,
            "denoise": config.IMAGE_STUDIO_EDIT_INPAINT_DENOISE,
        },
        "title:Resize Input": {"width": width, "height": height},
        "title:Resize Mask": {"width": width, "height": height},
    }
    input_images = {"title:Input Image": image_path, "title:Mask Image": mask_path}
    workflow_path = WORKFLOWS_DIR / f"{config.IMAGE_STUDIO_TOUCHUP_WORKFLOW}.json"
    force_oom = _should_force_mock_oom(width, height)

    log.info(
        "staging touch-up: Fill Q5_K_S inpaint at %dx%d (control-heavy format, no "
        "ControlNet/IP-Adapter); est %.2fGB (< %.0fGB)",
        width, height, base_vram_gb("Q5_K_S"), config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB,
    )

    q5 = comfy_driver.load_workflow(workflow_path)
    primary = q5
    if force_oom:
        primary = comfy_driver.add_mock_oom_sentinel(
            comfy_driver.load_workflow(workflow_path), node_id=_MOCK_OOM_NODE_ID
        )
    try:
        images = comfy_driver.run_workflow(
            primary, params, input_images=input_images, on_progress=on_progress,
            save_dir=save_dir, workflow_name="staging_touch_up",
        )
        base_used = "Q5_K_S"
    except comfy_driver.ComfyOutOfMemoryError as exc:
        log.warning("staging touch-up: Q5_K_S OOM (%s) -- freeing ComfyUI VRAM and "
                    "retrying on Q4_K_M (%s)", exc.exception_message or "OOM",
                    config.IMAGE_STUDIO_PLACE_Q4KM_UNET)
        try:
            comfy_driver.get_client().free_memory()
        except Exception:  # noqa: BLE001 -- best-effort; the retry proceeds regardless
            log.debug("free_memory before the Q4_K_M retry failed (continuing)", exc_info=True)
        images = comfy_driver.run_workflow(
            _q4km_variant(q5), params, input_images=input_images, on_progress=on_progress,
            save_dir=save_dir, workflow_name="staging_touch_up",
        )
        base_used = "Q4_K_M"

    if not images:
        raise comfy_driver.ComfyExecutionError("staging touch-up produced no image")

    est_peak = base_vram_gb(base_used)
    log.info("staging touch-up: done -- %s base, est peak VRAM %.2fGB (< %.0fGB: %s)",
             base_used, est_peak, config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB,
             est_peak < config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB)
    return TouchUpResult(
        images=images, base_used=base_used, working_size=(width, height),
        est_peak_vram_gb=est_peak,
    )
