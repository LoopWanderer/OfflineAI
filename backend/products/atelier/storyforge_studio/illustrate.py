"""illustrate.py -- per-page Flux illustration with the consistency stack (Task 6.4).

`01_PROJECT_DESIGN.md` §7.2 item 6 + §4.2b + `dev_phases/PHASE_6_ATELIER.md`
Task 6.4. Cross-page character consistency is the NAMED risk; story.py owns the
prompt-level half (canonical description blocks), and this module owns the
MODEL-level half -- the four-part consistency stack:

  1. **Style LoRA** (always) -- the chosen look (realistic/photoreal, cinematic,
     Pixar/Disney-3D, anime, vector), a `LoraLoaderModelOnly` node in the recipe
     (`config.STORYFORGE_STYLES`).
  2. **Optional character LoRA** (from the Phase-2 trainer, §4.2b) -- a second
     chained `LoraLoaderModelOnly`, resolved through Image Studio's shared LoRA
     store (`subject_infer.resolve_lora`), applied to every character-bearing
     page from page one.
  3. **IP-Adapter conditioned on the first accepted character image** -- once a
     character reference image exists (the first character-bearing page's output,
     auto-accepted, or one the user explicitly accepts), every SUBSEQUENT
     character-bearing page stacks the IP-Adapter on it to lock the look.
  4. **A FIXED seed per character-bearing page family** -- all pages sharing the
     same set of recurring characters use ONE deterministic seed
     (`page_family_seed`), so composition stays consistent; a per-page
     "regenerate" for a miss perturbs it by a variation counter.

**The fp8 -> Q5_K_S switch (§4.2b, the task's headline requirement).** Storyforge
runs on the fp8 base (`image_primary`); *when the IP-Adapter is stacked* the page
DROPS to GGUF Q5_K_S (`image_control`) -- fp8 + IP-Adapter busts 16GB, Q5_K_S +
IP-Adapter fits (§4.3 "the VRAM math"). This is a DETERMINISTIC base selection
(not an OOM fallback): `select_base()` chooses the base + recipe variant from
whether the IP-Adapter is stacked, and LOGS the switch. In a normal book the
first character page renders on fp8 (no reference yet -> no IP) and pages 2..N
render on Q5_K_S (IP stacked on the accepted reference) -- so the switch is
plainly visible in the log, which is the Task-6.4 "Done when".

VRAM discipline (§7.1 "never exceeds 16GB"): only ONE base is resident at a time.
`acquire_base()` -- because Storyforge's engines share ONE product id, so the
Model Manager's one-PRODUCT rule never fires on a within-Storyforge base change
-- explicitly unloads the resident SIBLING (the VLM from authoring, or the other
Flux base) before loading the target base. The unload/load lines the Model
Manager logs are the "engine swaps logged correctly" evidence.

Sandbox (`01_SANDBOX_WORKFLOW.md`): `comfy_driver`'s MockComfyClient returns
labelled placeholder PNGs, so the whole per-page pipeline -- the base swaps, the
recipe selection, the reference auto-capture, the batch -- runs end to end here;
only illustration QUALITY + real cross-page identity are Phase-8 ledger rows.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from backend import comfy_driver, config, model_manager, vlm
from backend.products.atelier.storyforge_studio import story as story_mod

log = logging.getLogger("offline_ai.atelier.storyforge.illustrate")

PRODUCT_ID = config.STORYFORGE_PRODUCT_ID
WORKFLOWS_DIR = Path(__file__).resolve().parent / "workflows"

# Recipe basenames keyed by (has_character_lora, has_ip_adapter). The IP-Adapter
# variants are Q5_K_S (the fp8 -> Q5_K_S switch); the non-IP variants are fp8.
_WORKFLOW_BY_STACK: Dict[tuple, str] = {
    (False, False): "illustrate",
    (True, False): "illustrate_char",
    (False, True): "illustrate_ip_q5ks",
    (True, True): "illustrate_char_ip_q5ks",
}

# Node titles the params/inputs are injected into (identical across variants).
_STYLE_LORA_TITLE = "title:Load Style LoRA"
_CHAR_LORA_TITLE = "title:Load Character LoRA"
_REFERENCE_IMAGE_TITLE = "title:Reference Image"
_IP_APPLY_TITLE = "title:IP-Adapter Apply"
_IP_LOAD_TITLE = "title:Load IP-Adapter"

ProgressCb = Callable[[float, str], None]


def _noop_progress(_fraction: float, _phase: str) -> None:  # pragma: no cover - trivial
    pass


class IllustrateError(RuntimeError):
    """Base class for everything this module raises."""


class UnknownStyleError(IllustrateError, ValueError):
    """A style id outside `config.STORYFORGE_STYLES`."""


# ===========================================================================
# Styles
# ===========================================================================


def resolve_style(style_id: Optional[str]) -> Dict[str, Any]:
    """Return the style entry (with its id) for `style_id`, defaulting to
    `config.STORYFORGE_DEFAULT_STYLE`. Raises `UnknownStyleError` for an
    unknown id."""
    sid = (style_id or "").strip() or config.STORYFORGE_DEFAULT_STYLE
    style = config.STORYFORGE_STYLES.get(sid)
    if style is None:
        raise UnknownStyleError(
            f"unknown style '{style_id}' -- must be one of "
            f"{list(config.STORYFORGE_STYLES)}"
        )
    return {"id": sid, **style}


def list_styles() -> List[Dict[str, Any]]:
    """The style catalog for the form (pure data)."""
    return [
        {"id": sid, "name": s["name"], "lora_file": s["lora_file"]}
        for sid, s in config.STORYFORGE_STYLES.items()
    ]


# ===========================================================================
# Fixed per-character-family seed (§7.2 "a FIXED seed per ... page family")
# ===========================================================================


def page_family_seed(story_id: str, character_ids: List[str], *, variation: int = 0) -> int:
    """A deterministic seed for a page "family" -- the SORTED set of recurring
    characters on the page. Every page featuring the same character(s) gets the
    SAME seed, so composition/identity stays consistent across pages. `variation`
    (a per-page regenerate counter for a miss) perturbs it reproducibly."""
    family = ",".join(sorted(set(character_ids))) or "_scene_"
    key = f"{config.STORYFORGE_SEED_SALT}:{story_id}:{family}:{variation}"
    return int(hashlib.sha1(key.encode("utf-8")).hexdigest(), 16) % (2**32)


# ===========================================================================
# The fp8 -> Q5_K_S base switch (§4.2b)
# ===========================================================================


@dataclass(frozen=True)
class BaseChoice:
    """The base a page renders on. `tag` is 'fp8' | 'q5ks'; `model_key` is the
    Model-Manager key to acquire; `reason` is the human line logged/reported."""

    tag: str
    model_key: str
    reason: str


def select_base(has_ip_adapter: bool, *, log_switch: bool = True) -> BaseChoice:
    """Choose the Flux base for a page from whether the IP-Adapter is stacked
    (§4.2b "Storyforge is fp8 but drops to Q5_K_S when the IP-Adapter is
    stacked"). Deterministic, not an OOM fallback. Logs the switch when the
    IP-Adapter forces the drop, so the Task-6.4 "Done when" ("the fp8->Q5_K_S
    switch fires when IP-Adapter stacks (log)") is observable."""
    if has_ip_adapter and config.STORYFORGE_IP_STACK_DROPS_TO_Q5KS:
        if log_switch:
            log.info(
                "Storyforge: IP-Adapter stacked -> dropping fp8 -> Q5_K_S "
                "(base '%s' -> '%s'); fp8+IP-Adapter busts 16GB, Q5_K_S+IP-Adapter "
                "fits (§4.2b/§4.3)",
                config.STORYFORGE_IMAGE_PRIMARY_KEY, config.STORYFORGE_IMAGE_CONTROL_KEY,
            )
        return BaseChoice(
            tag="q5ks",
            model_key=config.STORYFORGE_IMAGE_CONTROL_KEY,
            reason="IP-Adapter stacked → Q5_K_S (fp8+IP-Adapter would bust 16GB)",
        )
    return BaseChoice(
        tag="fp8",
        model_key=config.STORYFORGE_IMAGE_PRIMARY_KEY,
        reason="fp8 base (no IP-Adapter stacked)",
    )


# ===========================================================================
# Engine acquisition -- one Storyforge base/engine resident at a time
# ===========================================================================


def acquire_base(target_key: str, *, manager=None, product_id: Optional[str] = None) -> dict:
    """Make `target_key` the ONLY Storyforge engine resident under `product_id`,
    unloading any resident SIBLING from `STORYFORGE_ENGINE_KEYS` first (the
    within-product swap the Model Manager's one-PRODUCT rule does not cover --
    the VLM left from authoring, or the OTHER Flux base on an fp8<->Q5_K_S
    switch). Returns the post-acquire status. This is the single choke point that
    keeps the two bases (and the VLM) from ever co-residing beyond budget."""
    manager = manager or model_manager.get_manager()
    product_id = product_id or PRODUCT_ID
    status = manager.status()
    loaded = set(status["loaded_models"])
    resident_others = loaded & (set(config.STORYFORGE_ENGINE_KEYS) - {target_key})
    if status["active_product"] == product_id and resident_others:
        log.info(
            "Storyforge: swapping engine -- unloading %s before loading '%s' "
            "(one engine at a time, §7.1)",
            sorted(resident_others), target_key,
        )
        manager.unload_product(product_id)
    return manager.acquire(product_id, [target_key])


def release_engines(*, manager=None, product_id: Optional[str] = None) -> bool:
    """Unload whatever Storyforge engine is resident (the "then RELEASE" step
    after the illustration batch). Returns True iff something was unloaded."""
    manager = manager or model_manager.get_manager()
    product_id = product_id or PRODUCT_ID
    return manager.unload_product(product_id)


# ===========================================================================
# The per-page recipe plan (pure -- mirrors subject_infer.build_plan)
# ===========================================================================


@dataclass
class CharacterLora:
    """A resolved uploaded/trained character LoRA. `filename` is what the recipe's
    `LoraLoaderModelOnly` loads; `strength` is its weight."""

    id: str
    filename: str
    strength: float = config.STORYFORGE_CHARACTER_LORA_STRENGTH


@dataclass
class PagePlan:
    """The validated per-page render, ready for `comfy_driver.run_workflow`."""

    page_index: int
    workflow_path: Path
    params: Dict[str, dict]
    base: BaseChoice
    has_ip_adapter: bool
    has_character_lora: bool
    seed: int
    style_id: str
    input_images: Dict[str, Path] = field(default_factory=dict)
    extra_known_models: List[str] = field(default_factory=list)


def full_page_prompt(illustration_prompt: str, style: Dict[str, Any]) -> str:
    """The final positive prompt: the page's canonical-block+scene prompt (from
    story.compose_page_prompt) + the chosen style's look suffix + trigger."""
    parts = [illustration_prompt.strip()]
    trigger = (style.get("trigger") or "").strip()
    if trigger:
        parts.append(trigger)
    suffix = (style.get("prompt_suffix") or "").strip()
    if suffix:
        parts.append(suffix)
    return ", ".join(p for p in parts if p)


def build_page_plan(
    page: Dict[str, Any],
    *,
    story_id: str,
    style: Dict[str, Any],
    character_lora: Optional[CharacterLora],
    reference_image_path: Optional[Path],
    variation: int = 0,
) -> PagePlan:
    """Shape the recipe + params for ONE page's consistency stack. Pure over the
    filesystem/config: chooses the workflow variant from (has_char_lora,
    has_ip_adapter), the base from `select_base`, and the fixed family seed."""
    character_ids = list(page.get("character_ids") or [])
    has_char = bool(character_ids)
    # The character LoRA applies to every character-bearing page from page one;
    # the IP-Adapter only once a reference image exists (page 2..N in a book).
    use_char_lora = has_char and character_lora is not None
    use_ip = has_char and reference_image_path is not None

    base = select_base(use_ip)
    workflow_name = _WORKFLOW_BY_STACK[(use_char_lora, use_ip)]
    workflow_path = WORKFLOWS_DIR / f"{workflow_name}.json"

    seed = page_family_seed(story_id, character_ids, variation=variation)
    prompt = full_page_prompt(page.get("illustration_prompt", ""), style)

    params: Dict[str, dict] = {
        "title:Positive Prompt": {"text": prompt},
        "title:Negative Prompt": {"text": config.STORYFORGE_NEGATIVE_PROMPT},
        "title:Flux Guidance": {"guidance": float(config.STORYFORGE_IMAGE_GUIDANCE)},
        "title:Sampler": {
            "seed": int(seed),
            "steps": int(config.STORYFORGE_IMAGE_STEPS),
            "denoise": 1.0,
        },
        "title:Empty Latent": {
            "width": int(config.STORYFORGE_IMAGE_WIDTH),
            "height": int(config.STORYFORGE_IMAGE_HEIGHT),
            "batch_size": 1,
        },
        _STYLE_LORA_TITLE: {
            "lora_name": style["lora_file"],
            "strength_model": float(style.get("strength", 0.9)),
        },
    }

    extra_known: List[str] = []
    input_images: Dict[str, Path] = {}
    if use_char_lora and character_lora is not None:
        params[_CHAR_LORA_TITLE] = {
            "lora_name": character_lora.filename,
            "strength_model": float(character_lora.strength),
        }
        extra_known.append(character_lora.filename)
    if use_ip and reference_image_path is not None:
        params[_IP_LOAD_TITLE] = {"ipadatper": config.STORYFORGE_IP_ADAPTER}
        params[_IP_APPLY_TITLE] = {"ip_scale": float(config.STORYFORGE_IP_ADAPTER_WEIGHT)}
        input_images[_REFERENCE_IMAGE_TITLE] = Path(reference_image_path)

    return PagePlan(
        page_index=int(page.get("index", 0)),
        workflow_path=workflow_path,
        params=params,
        base=base,
        has_ip_adapter=use_ip,
        has_character_lora=use_char_lora,
        seed=int(seed),
        style_id=style["id"],
        input_images=input_images,
        extra_known_models=extra_known,
    )


# ===========================================================================
# Character-LoRA resolution (reuses Image Studio's shared store)
# ===========================================================================


def resolve_character_lora(lora_id: Optional[str]) -> Optional[CharacterLora]:
    """`None` if no character LoRA was requested. Otherwise the resolved store
    entry (via Image Studio's `subject_infer.resolve_lora`, so a LoRA trained by
    the Phase-2 trainer OR uploaded here is indistinguishable). Raises
    `subject_train.UnknownLoraError` for an id not in the store."""
    if lora_id is None or not str(lora_id).strip():
        return None
    # Import lazily so a bare `illustrate` import (plan/seed tests) does not pull
    # Image Studio's subject modules.
    from backend.products.image_studio import subject_infer

    ref = subject_infer.resolve_lora(str(lora_id).strip())
    if ref is None:  # pragma: no cover - resolve_lora only returns None for empty id
        return None
    return CharacterLora(id=ref.id, filename=ref.filename)


# ===========================================================================
# Render ONE page
# ===========================================================================


def _page_result(
    page: Dict[str, Any], plan: PagePlan, image: comfy_driver.ComfyImage
) -> Dict[str, Any]:
    return {
        "page_index": plan.page_index,
        "text": page.get("text", ""),
        "data_url": vlm.image_bytes_to_data_url(image.data, "image/png"),
        "style": plan.style_id,
        "base": plan.base.tag,
        "base_key": plan.base.model_key,
        "ip_adapter": plan.has_ip_adapter,
        "character_lora": plan.has_character_lora,
        "seed": plan.seed,
        # The local path so a batch can auto-capture the first character image as
        # the reference for subsequent pages (not sent to the client).
        "_image_path": str(image.path) if image.path else None,
    }


def illustrate_page(
    page: Dict[str, Any],
    *,
    story_id: str,
    style: Dict[str, Any],
    save_dir: Path,
    character_lora: Optional[CharacterLora] = None,
    reference_image_path: Optional[Path] = None,
    variation: int = 0,
    manager=None,
    acquire: bool = True,
    on_progress: Optional[ProgressCb] = None,
) -> Dict[str, Any]:
    """Render ONE page's illustration through its consistency stack. Acquires the
    chosen base (fp8 or Q5_K_S, swapping any resident sibling first) unless
    `acquire=False`. Returns a result dict (with a private `_image_path` the
    batch uses to auto-capture the reference)."""
    manager = manager or model_manager.get_manager()
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    progress = on_progress or _noop_progress

    plan = build_page_plan(
        page,
        story_id=story_id,
        style=style,
        character_lora=character_lora,
        reference_image_path=reference_image_path,
        variation=variation,
    )
    if acquire:
        acquire_base(plan.base.model_key, manager=manager)
    progress(0.1, f"Illustrating page {plan.page_index + 1} ({plan.base.tag})…")
    log.info(
        "Storyforge: page %d on %s base '%s' (style=%s, char_lora=%s, ip_adapter=%s, "
        "seed=%d, est VRAM %.2fGB)",
        plan.page_index + 1, plan.base.tag, plan.base.model_key, plan.style_id,
        plan.has_character_lora, plan.has_ip_adapter, plan.seed,
        manager.estimated_vram_gb(),
    )
    try:
        images = comfy_driver.run_workflow(
            plan.workflow_path,
            plan.params,
            input_images={k: v for k, v in plan.input_images.items()} or None,
            save_dir=save_dir / f"page_{plan.page_index}",
            workflow_name=f"storyforge_{plan.workflow_path.stem}",
            extra_known_models=plan.extra_known_models or None,
        )
    except comfy_driver.ComfyError as exc:
        raise IllustrateError(
            f"illustration failed for page {plan.page_index + 1}: {exc}"
        ) from exc
    if not images:
        raise IllustrateError(
            f"illustration returned no image for page {plan.page_index + 1}"
        )
    progress(1.0, f"Page {plan.page_index + 1} done")
    return _page_result(page, plan, images[0])


# ===========================================================================
# Render the WHOLE book (the batch that demonstrates the switch)
# ===========================================================================


def illustrate_story(
    story: Dict[str, Any],
    *,
    style_id: Optional[str] = None,
    character_lora_id: Optional[str] = None,
    reference_image_path: Optional[Path] = None,
    save_dir: Path,
    manager=None,
    on_progress: Optional[ProgressCb] = None,
    only_indices: Optional[List[int]] = None,
    variation: int = 0,
    release: bool = True,
) -> List[Dict[str, Any]]:
    """Illustrate the book page by page, applying the full consistency stack.

    Auto-captures the "first accepted character image" (§7.2): if no
    `reference_image_path` is supplied, the FIRST character-bearing page renders
    on fp8 (no IP-Adapter yet) and its output becomes the reference; every
    subsequent character-bearing page then stacks the IP-Adapter on it and drops
    to Q5_K_S -- so the fp8->Q5_K_S switch fires from page 2 onward and is logged.
    `only_indices` limits the batch (a targeted re-render); None does every page.
    `variation` > 0 perturbs every page's family seed (a regenerate for a miss,
    KI-131); 0 keeps the fixed seeds.
    """
    manager = manager or model_manager.get_manager()
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    progress = on_progress or _noop_progress

    style = resolve_style(style_id)
    character_lora = resolve_character_lora(character_lora_id)
    story_id = story.get("id") or "story"
    pages = list(story.get("pages", []))
    if only_indices is not None:
        wanted = set(only_indices)
        pages = [p for p in pages if int(p.get("index", -1)) in wanted]
    if not pages:
        return []

    reference = Path(reference_image_path) if reference_image_path else None
    results: List[Dict[str, Any]] = []
    total = len(pages)
    log.info(
        "Storyforge: illustrating %d page(s) of '%s' in style '%s' (char_lora=%s, "
        "seeded reference=%s)",
        total, story.get("title", story_id), style["id"],
        character_lora.id if character_lora else None,
        bool(reference),
    )
    try:
        for i, page in enumerate(pages):
            progress(i / total, f"Illustrating page {i + 1}/{total}…")
            result = illustrate_page(
                page,
                story_id=story_id,
                style=style,
                save_dir=save_dir,
                character_lora=character_lora,
                reference_image_path=reference,
                variation=variation,
                manager=manager,
                acquire=True,  # each page acquires its own base (fp8/Q5_K_S swap)
            )
            results.append(result)
            # Auto-capture the first character-bearing page as the reference so
            # every SUBSEQUENT character page locks to it via the IP-Adapter.
            if reference is None and (page.get("character_ids") or []):
                path = result.get("_image_path")
                if path:
                    reference = Path(path)
                    log.info(
                        "Storyforge: captured page %d as the character reference "
                        "image -- subsequent character pages will stack the "
                        "IP-Adapter (fp8 -> Q5_K_S)",
                        int(page.get("index", i)) + 1,
                    )
        progress(1.0, "Illustrations done")
    finally:
        if release:
            released = release_engines(manager=manager)
            log.info("Storyforge: released Flux after illustrations (unloaded=%s)", released)

    switched = sum(1 for r in results if r["base"] == "q5ks")
    log.info(
        "Storyforge: %d page(s) illustrated (%d on fp8, %d on Q5_K_S via the "
        "IP-Adapter switch), est peak VRAM %.2fGB",
        len(results), len(results) - switched, switched, manager.estimated_vram_gb(),
    )
    return results


def strip_private(result: Dict[str, Any]) -> Dict[str, Any]:
    """A page result without the private `_image_path` (what the API returns)."""
    return {k: v for k, v in result.items() if not k.startswith("_")}
