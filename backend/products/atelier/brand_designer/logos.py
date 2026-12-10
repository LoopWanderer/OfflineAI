"""logos.py -- text-free logo marks from Flux (the shared T2I recipe).

Flux cannot spell reliably, so the mark is drawn WITHOUT text (a monogram
may carry one letter) on a plain light grey background (not white: KI-102,
FLUX softens some marks on white), and the brand name is set
later in a real font by `kit.py`. Up to four candidates come from one batched
run of Image Studio's `generate_t2i.json` recipe, on the fp8 Flux base
(`BRAND_IMAGE_KEY`), loaded alone under the Brand Designer's product scope.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from backend import comfy_driver, config, model_manager
from backend.products.atelier import design_jobs
from backend.products.atelier.brand_designer.concept import BrandError, colour_name

log = logging.getLogger("offline_ai.atelier.brand_designer.logos")

PRODUCT_ID = config.BRAND_PRODUCT_ID
T2I_WORKFLOW = (
    Path(__file__).resolve().parents[2] / "image_studio" / "workflows" / "generate_t2i.json"
)


def _join(words: Sequence[str]) -> str:
    words = [w for w in words if w]
    if len(words) <= 1:
        return "".join(words)
    return ", ".join(words[:-1]) + " and " + words[-1]


def build_logo_prompt(
    idea: str, *, style: str, moods: Sequence[str], palette: Sequence[str], name: str = "",
) -> str:
    """The Flux prompt for one logo idea. `palette` holds hex codes (turned
    into colour names; at most three, the mark's own colours)."""
    style = (style or "").strip() or config.BRAND_DEFAULT_LOGO_STYLE
    spec = config.BRAND_LOGO_STYLES.get(style)
    if spec is None:
        raise BrandError(f"unknown logo style '{style}'")
    idea = " ".join((idea or "").split())[:400]
    if not idea:
        raise BrandError("a logo idea (what the mark should show) is required")
    letter = next((c.upper() for c in (name or "") if c.isalpha()), "A")
    names: List[str] = []
    for hex_value in palette[:3]:
        named = colour_name(hex_value)
        if named and named not in names:
            names.append(named)
    return config.BRAND_LOGO_PROMPT_TEMPLATE.format(
        style=spec["prompt"].format(letter=letter),
        subject=idea,
        moods=_join(list(moods)[:3]) or "clean",
        colours=_join(names) + " colours" if names else "two flat colours",
        no_text="" if style == "monogram" else config.BRAND_LOGO_NO_TEXT,
    )


def logo_params(prompt: str, *, seed: int, count: int) -> Dict[str, dict]:
    size = int(config.BRAND_LOGO_SIZE)
    return {
        "title:Positive Prompt": {"text": prompt},
        "title:Negative Prompt": {"text": config.BRAND_LOGO_NEGATIVE_PROMPT},
        "title:Flux Guidance": {"guidance": float(config.BRAND_LOGO_GUIDANCE)},
        "title:Sampler": {"seed": int(seed), "steps": int(config.BRAND_LOGO_STEPS), "denoise": 1.0},
        "title:Empty Latent": {"width": size, "height": size, "batch_size": int(count)},
    }


def clamp_count(count: Optional[int]) -> int:
    if count is None:
        return config.BRAND_LOGO_DEFAULT_CANDIDATES
    return max(1, min(config.BRAND_LOGO_MAX_CANDIDATES, int(count)))


def new_seed() -> int:
    return random.randint(0, 2**32 - 1)


def acquire_flux(manager: Optional[model_manager.ModelManager] = None) -> dict:
    manager = manager or model_manager.get_manager()
    return design_jobs.acquire_only(manager, PRODUCT_ID, [config.BRAND_IMAGE_KEY], config.BRAND_ENGINE_KEYS)


def render_logos(
    prompt: str, *, count: int, seed: int, save_dir: Path,
    on_progress: Optional[Callable[[comfy_driver.ProgressEvent], None]] = None,
) -> List[bytes]:
    """Run the batched T2I recipe; returns PNG bytes per candidate (Flux must
    already be acquired)."""
    images = comfy_driver.run_workflow(
        T2I_WORKFLOW, logo_params(prompt, seed=seed, count=count),
        on_progress=on_progress, save_dir=save_dir, workflow_name="brand_logo",
    )
    if not images:
        raise comfy_driver.ComfyExecutionError("the logo recipe returned no image")
    return [img.data for img in images[:count]]
