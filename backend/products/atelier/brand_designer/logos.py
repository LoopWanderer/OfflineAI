"""logos.py -- text-free logo marks from Flux (the shared T2I recipe).

Flux cannot spell reliably, so the mark is drawn WITHOUT text (a monogram
may carry one letter) on a plain light grey background (not white: KI-102,
FLUX softens some marks on white), and the brand name is set
later in a real font by `kit.py`. Up to four candidates come from one batched
run of Image Studio's `generate_t2i.json` recipe, on the fp8 Flux base
(`BRAND_IMAGE_KEY`), loaded alone under the Brand Designer's product scope.

A glow or a soft shadow fades out into the background, and no cut-out can tell where it
ends (KI-253). So the prompt asks for a mark without them, and an idea that names one
("a small glowing lamp") is drawn without it ("a small lamp"). Rays and beams stay: a sun
or a lighthouse lives from them, and as solid shapes they can be cut out.
"""

from __future__ import annotations

import logging
import random
import re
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


# Words for light and shadow as an effect, not as the thing the mark shows.
_HOW = (r"(?:(?:very|soft|softly|warm|warmly|gentle|gently|bright|brightly|faint|faintly|subtle|subtly|light|lightly|"
        r"golden|yellow|orange|long|deep|dark|small|slight|slightly|delicate|diffuse|blurred|inner|outer|radiant|"
        r"luminous|glowing|drop|cast|contact|neon|ambient|smooth),?\s+)*")
_LIT = r"(?:glowing|glowy|luminous|illuminated|radiant|shining|gleaming|shimmering|backlit)"
_LIGHT = r"(?:glow|aura|shimmer|halo\s+of\s+light)"
# What only sounds like one: rays and beams, "shining its light over the waves", the glow-worm.
_NO_EFFECT = re.compile(
    r"\b(?:(?:rays?|beams?|shafts?)\s+of\s+(?:\w+\s+)?light|glow[-\s]?worms?"
    r"|(?:shining|shines?|casting|casts?|throwing|throws?)\s+(?:(?:its|the|an?|their|his|her)\s+)?(?:\w+\s+)?(?:light|rays?|beams?))\b",
    re.IGNORECASE)
# What such a phrase goes on with: "… around the flame", "… on the ground beneath".
_WHERE = (r"(?:\s+(?:around|behind|above|below|beneath|under|underneath|on|onto|over|across|at|from|inside|within|about)\b"
          r"(?:(?!\s+(?:and|with|that|which|while|holding|standing|sitting)\b)[^,.;])*)?")
_BEFORE = (r"(?:\s*,)?(?:\s*\b(?:and|with|in|casting|throwing|giving\s+off|emitting|surrounded\s+by|wrapped\s+in|"
           r"bathed\s+in|over|against))*\s*")
_EFFECTS = [re.compile(pattern, re.IGNORECASE) for pattern in (
    # "the warm glow of a lantern" is the lantern
    rf"\b(?:an?\s+|the\s+|its\s+)?{_HOW}(?:{_LIGHT}|light)\s+(?:of|from)\s+(?=(?:an?|the|its)\b)",
    # ", a soft shadow on the ground beneath", "with a golden glow around the flame"
    rf"{_BEFORE}\b(?:an?\s+|the\s+|its\s+|some\s+)?{_HOW}{_LIGHT}\b(?![-\w]){_WHERE}",
    rf"{_BEFORE}\b(?:an?\s+|its\s+|some\s+)?{_HOW}shadows?\b(?![-\w]|\s+(?:of|\w+er\b|\w+et\b|play|theat)){_WHERE}",
    rf"{_BEFORE}\b(?:an?\s+|the\s+)?{_HOW}gradient\s+(?:background|backdrop|sky)\b",
    # "a glowing lamp", "a small, illuminated dot"
    rf",?\s*\b(?:(?:softly|warmly|gently|brightly|faintly|very)\s+)?{_LIT},?"
    rf"(?=\s+(?!\w+ly\b|(?:in|at|on|and|from|with|over|its|the|an?|their|his|her|down|out|through)\b)\w)",
    # "that glows softly in the dark", "glowing softly" after its noun
    rf"\s*,?\s*\b(?:that|which)\s+(?:softly\s+|warmly\s+|gently\s+)?(?:glows?|shines?|gleams?)\b(?:\s+\w+ly\b)?"
    rf"(?:\s+(?:in\s+the\s+dark(?:ness)?|at\s+night))?",
    rf"\s*,?\s*\b(?:softly\s+|warmly\s+|gently\s+)?{_LIT}(?:\s+\w+ly\b)?(?=\s*(?:[,.;]|$|\b(?:in|at|on|and|from|with|over)\b))",
)]


def without_light_effects(idea: str) -> str:
    """`idea` without a glow, a shadow or a gradient background. Everything else in it
    stays; an idea that is nothing but such an effect stays as it is."""
    kept: List[str] = []

    def keep(match: "re.Match[str]") -> str:
        kept.append(match.group(0))
        return f"KEPT{len(kept) - 1}X"

    marked = flat = _NO_EFFECT.sub(keep, idea)
    for effect in _EFFECTS:
        flat = effect.sub(" ", flat)
    if flat == marked:
        return idea
    flat = re.sub(r"KEPT(\d+)X", lambda m: kept[int(m.group(1))], flat)
    flat = re.sub(r"\s+(?=[,.;])", "", " ".join(flat.split()))
    flat = re.sub(r"([,;])(?:\s*[,;])+", r"\1", flat)
    flat = re.sub(r"(?:[\s,;]+|\b(?:and|with|in|on|a|an|the)\b)+$", "", flat.strip(" ,;"))
    flat = re.sub(r"^(?:and|with|in)\s+", "", flat)
    # "a glowing orb" is "an orb" now.
    flat = re.sub(r"\b([Aa])n?\s+(?=([a-z]+))", lambda m: m.group(1) + (
        "n " if re.match(r"[aeio]|u(?!ni|s[eu])|hour", m.group(2)) and not re.match(r"one|eu", m.group(2)) else " "), flat)
    return flat if re.search(r"[^\W\d_]{3}", flat) else idea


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
    flat = without_light_effects(idea)
    if flat != idea:
        log.info("brand logo: %r is drawn as %r: light and shadow can't be cut out", idea, flat)
    letter = next((c.upper() for c in (name or "") if c.isalpha()), "A")
    names: List[str] = []
    for hex_value in palette[:3]:
        named = colour_name(hex_value)
        if named and named not in names:
            names.append(named)
    return config.BRAND_LOGO_PROMPT_TEMPLATE.format(
        style=spec["prompt"].format(letter=letter),
        subject=flat,
        moods=_join(list(moods)[:3]) or "clean",
        colours=_join(names) + " colours" if names else "two flat colours",
        flat=config.BRAND_LOGO_FLAT,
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
