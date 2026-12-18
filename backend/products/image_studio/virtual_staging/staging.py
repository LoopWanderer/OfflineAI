"""staging.py -- Virtual Staging generation: furnish / restyle / exterior (Task 3.2 ⭐).

`01_PROJECT_DESIGN.md` §4.2 "Virtual Staging", §4.2b row "Virtual Staging", §4.3's
VRAM note; `02_DEVELOPMENT_PLAN.md` Phase 3 (geometry drift is risk #1). This is
the product's #1-priority workflow's core generation step -- it turns a room
photo and its Task-3.1 structure maps (line + depth) into a staged room while
keeping the room itself:

  * **furnish**  -- an EMPTY room -> a fully furnished, styled room.
  * **restyle**  -- a FURNISHED room -> the same layout in a new style.
  * **exterior** -- an exterior photo -> lawn / facade / sky dressing.

Two recipes, chosen per mode by `config.IMAGE_STUDIO_STAGING_MODE_SAMPLER`:

  * **fill_band** (furnish + restyle; KI-109) -- FLUX.1 **Fill** re-draws a BAND
    over the floor of the photo itself (from `band_top` of the height down),
    with the Union depth ControlNet on the room's depth map
    (`workflows/fill_band.json`, the Fill base `image_place`). The walls,
    windows, doors and ceiling above the band are the photo's own pixels, so
    they cannot drift; inside the band the depth map holds the floor line and
    the openings while Fill draws the furniture. The old empty-latent recipe
    held an empty room's floor empty (the depth map of an empty room has no
    furniture in it), and its restyle kept the old furniture.
  * **control** (exterior) -- the Flux.1-dev control base with **MistoLine**
    (lineart/MLSD, the straight architectural lines) chained into **ControlNet
    Union Pro 2.0** in **depth** mode, img2img from the photo.

A **style preset** (modern / scandinavian / farmhouse / luxury / minimalist /
...) contributes a prompt fragment AND, optionally, an interior style LoRA from
the shared `loras/` store; a room type + palette complete the prompt. Two
phrases from the VLM (`describe.py`, run by the service before FLUX loads) can
join it: the photo's floor ("on the existing polished grey concrete floor", so
Fill keeps the floor it re-draws) and the look of an optional style reference
(in place of the palette; KI-111: an IP-Adapter pass never carried the
reference's look, a text description did).

One pass per job, with the **Q5_K_S -> Q4_K_M OOM fallback** (a `unet_name`
swap on the same recipe: the Fill quants for fill_band, the dev quants for
control).

**Control-strength sliders.** fill_band: structure fidelity scales the depth
strength around the mode's default; creativity moves the band's top (more
creativity -> a taller band). control: fidelity is the ControlNet strength
(with a high floor) and creativity the img2img denoise. Only the defaults are
measured on the card.

Sandbox seam (`dev_phases/01_SANDBOX_WORKFLOW.md`): the ONLY engine touchpoint is
`comfy_driver.run_workflow` (Task 2.1's mock validates the recipe, simulates
progress, and returns a labelled Pillow placeholder), so prompt building, preset
/ room / palette / LoRA resolution, the slider maths, the band mask and the
Q4_K_M fallback ALL run for real in the sandbox. Real render quality + measured
VRAM are ledger rows (`docs/DEFERRED_VERIFICATION.md`). OS-agnostic (`pathlib`);
no model file is downloaded here.
"""

from __future__ import annotations

import io
import logging
import random
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from backend import comfy_driver, config
from backend.products.image_studio.virtual_staging import structure

log = logging.getLogger("offline_ai.image_studio.virtual_staging.staging")

# The staging recipes live alongside this module.
WORKFLOWS_DIR = Path(__file__).resolve().parent / "workflows"

# The three generation modes (pass 1 recipe basenames come from config).
MODES: Tuple[str, ...] = ("furnish", "restyle", "exterior")

# A ComfyUI progress-event callback (same shape structure.py / service.py use).
ProgressFn = Callable[[comfy_driver.ProgressEvent], None]

# Sandbox-only forced-OOM sentinel node id for the staging recipes (mirrors
# service._MOCK_CN_OOM_NODE_ID -- so the documented Q5_K_S->Q4_K_M fallback is
# exercised for real in the sandbox by raising the resolution).
_MOCK_OOM_NODE_ID = "__mock_staging_oom__"


class StagingError(ValueError):
    """A bad staging request (unknown mode / preset / room / palette / aspect).
    Surfaced by the service as a 422."""


# ===========================================================================
# Selection resolution -- style preset / room / palette / exterior aspects
# ===========================================================================


def style_presets() -> Dict[str, dict]:
    """The style presets as a JSON-safe map `{key: {label, has_lora}}` for the
    UI's preset picker (the prompt fragment + LoRA filename stay server-side)."""
    out: Dict[str, dict] = {}
    for key, preset in config.IMAGE_STUDIO_STAGING_STYLE_PRESETS.items():
        out[key] = {"label": preset.get("label", key.title()),
                    "has_lora": bool(preset.get("lora"))}
    return out


def room_types() -> Dict[str, str]:
    return {k: v.get("label", k) for k, v in config.IMAGE_STUDIO_STAGING_ROOM_TYPES.items()}


def palettes() -> Dict[str, str]:
    return {k: v.get("label", k) for k, v in config.IMAGE_STUDIO_STAGING_PALETTES.items()}


def exterior_aspects() -> Dict[str, str]:
    """The exterior dressing toggles the UI offers: every aspect except the
    hidden ones (`IMAGE_STUDIO_STAGING_HIDDEN_EXTERIOR_ASPECTS`, KI-109)."""
    hidden = set(config.IMAGE_STUDIO_STAGING_HIDDEN_EXTERIOR_ASPECTS)
    return {k: v.get("label", k) for k, v in config.IMAGE_STUDIO_STAGING_EXTERIOR_ASPECTS.items()
            if k not in hidden}


def default_exterior_aspects() -> List[str]:
    """The aspects an exterior dresses when the request names none: the
    configured defaults minus the hidden ones."""
    hidden = set(config.IMAGE_STUDIO_STAGING_HIDDEN_EXTERIOR_ASPECTS)
    return [a for a in config.IMAGE_STUDIO_STAGING_DEFAULT_EXTERIOR_ASPECTS if a not in hidden]


def resolve_mode(mode: Optional[str]) -> str:
    key = (mode or "").strip().lower()
    if key not in MODES:
        raise StagingError(f"unknown staging mode {mode!r}; expected one of {list(MODES)}")
    return key


def resolve_style(name: Optional[str]) -> str:
    key = (name or "").strip().lower() or config.IMAGE_STUDIO_STAGING_DEFAULT_STYLE
    if key not in config.IMAGE_STUDIO_STAGING_STYLE_PRESETS:
        raise StagingError(
            f"unknown style preset {name!r}; expected one of "
            f"{sorted(config.IMAGE_STUDIO_STAGING_STYLE_PRESETS)}"
        )
    return key


def resolve_room(name: Optional[str]) -> str:
    key = (name or "").strip().lower() or config.IMAGE_STUDIO_STAGING_DEFAULT_ROOM
    if key not in config.IMAGE_STUDIO_STAGING_ROOM_TYPES:
        raise StagingError(
            f"unknown room type {name!r}; expected one of "
            f"{sorted(config.IMAGE_STUDIO_STAGING_ROOM_TYPES)}"
        )
    return key


def resolve_palette(name: Optional[str]) -> str:
    key = (name or "").strip().lower() or config.IMAGE_STUDIO_STAGING_DEFAULT_PALETTE
    if key not in config.IMAGE_STUDIO_STAGING_PALETTES:
        raise StagingError(
            f"unknown palette {name!r}; expected one of "
            f"{sorted(config.IMAGE_STUDIO_STAGING_PALETTES)}"
        )
    return key


def resolve_exterior_aspects(names: Optional[Sequence[str]]) -> List[str]:
    """Validate + de-duplicate the exterior dressing toggles (lawn/facade/sky),
    preserving the canonical config order. `None` -> the defaults the UI offers
    (`default_exterior_aspects`). A hidden aspect named explicitly is still
    accepted (the smoke scripts and comparison sheets use them)."""
    if names is None:
        names = default_exterior_aspects()
    requested = {str(n).strip().lower() for n in names if str(n).strip()}
    unknown = requested - set(config.IMAGE_STUDIO_STAGING_EXTERIOR_ASPECTS)
    if unknown:
        raise StagingError(
            f"unknown exterior aspect(s) {sorted(unknown)}; expected a subset of "
            f"{sorted(config.IMAGE_STUDIO_STAGING_EXTERIOR_ASPECTS)}"
        )
    # Canonical order, filtered to the requested set.
    return [k for k in config.IMAGE_STUDIO_STAGING_EXTERIOR_ASPECTS if k in requested]


# ===========================================================================
# Prompt building -- assemble the furnishing / restyle / exterior prompt
# ===========================================================================


def _fragment(table: Dict[str, dict], key: str) -> str:
    return str(table.get(key, {}).get("prompt", "")).strip()


def _clean_prompt(text: str) -> str:
    """Collapse the empty-fragment holes a template leaves (dropped room/palette)
    into a clean comma-separated prompt: no doubled commas, no leading/trailing
    comma, single spaces."""
    parts = [seg.strip() for seg in text.split(",")]
    parts = [seg for seg in parts if seg]
    return ", ".join(" ".join(seg.split()) for seg in parts)


def build_prompt(
    mode: str,
    *,
    style: str,
    room: str,
    palette: str,
    aspects: Optional[Sequence[str]] = None,
    floor: str = "",
    reference: str = "",
) -> str:
    """Assemble the staged prompt from the resolved selections. furnish/restyle
    use the room + style + palette (+ the floor phrase in {floor}); exterior uses
    the style + aspect fragments + palette. `reference` (the VLM's description of
    a style reference, `describe.reference_phrase`) takes the palette's place.
    Empty fragments (room 'auto', palette 'none', no aspects, no floor) are
    dropped cleanly so the prompt never carries a dangling comma."""
    style_fragment = _fragment(config.IMAGE_STUDIO_STAGING_STYLE_PRESETS, style)
    palette_fragment = (reference or "").strip() or _fragment(
        config.IMAGE_STUDIO_STAGING_PALETTES, palette
    )
    if mode == "exterior":
        # The style presets are INTERIOR-design fragments; for an exterior the
        # short preset LABEL ("modern", "farmhouse") reads as the right
        # architectural aesthetic ("a farmhouse-style home"), while lawn/facade/
        # sky aspects carry the actual exterior dressing.
        style_label = config.IMAGE_STUDIO_STAGING_STYLE_PRESETS.get(style, {}).get(
            "label", style
        ).lower()
        aspect_fragments = [
            _fragment(config.IMAGE_STUDIO_STAGING_EXTERIOR_ASPECTS, a)
            for a in (aspects or [])
        ]
        template = config.IMAGE_STUDIO_STAGING_EXTERIOR_TEMPLATE
        text = template.format(
            style=style_label,
            aspects=", ".join(f for f in aspect_fragments if f),
            palette=palette_fragment,
            floor=(floor or "").strip(),
        )
    else:
        room_fragment = _fragment(config.IMAGE_STUDIO_STAGING_ROOM_TYPES, room)
        template = (
            config.IMAGE_STUDIO_STAGING_RESTYLE_TEMPLATE
            if mode == "restyle"
            else config.IMAGE_STUDIO_STAGING_FURNISH_TEMPLATE
        )
        text = template.format(room=room_fragment, style=style_fragment,
                               palette=palette_fragment, floor=(floor or "").strip())
    return _clean_prompt(text)


# ===========================================================================
# Control-strength sliders -> ControlNet strength + sampler denoise/guidance
# ===========================================================================


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def control_strength(structure_fidelity: float) -> float:
    """Map the structure-fidelity slider [0,1] onto the ControlNet `strength` for
    the geometry pass, on [MIN, MAX]. The floor is deliberately HIGH so even the
    most 'creative' setting keeps walls/windows/doors meaningfully locked (safe
    default biased to geometry fidelity -- Phase 3's risk #1)."""
    lo = config.IMAGE_STUDIO_STAGING_MIN_CONTROL_STRENGTH
    hi = config.IMAGE_STUDIO_STAGING_MAX_CONTROL_STRENGTH
    return round(lo + _clamp01(structure_fidelity) * (hi - lo), 4)


def depth_strength(structure_fidelity: float) -> float:
    """The depth ControlNet's strength -- the lineart CN's strength scaled by the
    depth factor (lineart carries the hard edges; depth is a softer plane assist)."""
    return round(control_strength(structure_fidelity) * config.IMAGE_STUDIO_STAGING_DEPTH_STRENGTH_FACTOR, 4)


def mode_recipe(mode: str) -> str:
    """The mode's recipe: "fill_band" (furnish/restyle by default) or "control"
    (exterior; and any mode whose config entry names no recipe)."""
    return str(config.IMAGE_STUDIO_STAGING_MODE_SAMPLER[mode].get("recipe", "control"))


def mode_model_key(mode: str) -> str:
    """The Model Manager key the mode renders on: the Fill base for fill_band,
    the shared Flux.1-dev control base for control."""
    if mode_recipe(mode) == "fill_band":
        return config.IMAGE_STUDIO_PLACE_KEY
    return config.IMAGE_STUDIO_STAGING_KEY


def band_top(mode: str, creativity: float) -> float:
    """fill_band: the top of the re-drawn band as a fraction of the height. The
    mode's `band_top` at the default creativity; each unit of creativity above
    the default raises it by `band_span` (a taller band: more of the room is
    re-drawn), each unit below lowers it; clamped to [band_top_min, band_top_max]."""
    cfg = config.IMAGE_STUDIO_STAGING_MODE_SAMPLER[mode]
    top = float(cfg.get("band_top", 0.45)) - (
        _clamp01(creativity) - config.IMAGE_STUDIO_STAGING_DEFAULT_CREATIVITY
    ) * float(cfg.get("band_span", 0.2))
    lo = float(cfg.get("band_top_min", 0.25))
    hi = float(cfg.get("band_top_max", 0.6))
    return round(max(lo, min(hi, top)), 4)


def fill_depth_strength(mode: str, structure_fidelity: float) -> float:
    """fill_band: the Union depth strength. The mode's `depth` at the default
    structure fidelity, scaled by control_strength(fidelity) /
    control_strength(default), clamped to [0, 1]."""
    cfg = config.IMAGE_STUDIO_STAGING_MODE_SAMPLER[mode]
    default = control_strength(config.IMAGE_STUDIO_STAGING_DEFAULT_STRUCTURE_FIDELITY)
    ratio = control_strength(structure_fidelity) / default if default > 0 else 1.0
    return round(max(0.0, min(1.0, float(cfg.get("depth", 0.75)) * ratio)), 4)


def sampler_params(mode: str, creativity: float) -> Tuple[float, float]:
    """Map the creativity slider [0,1] onto `(denoise, guidance)` for `mode`:

    * fill_band -- Fill re-draws the band from scratch: denoise 1.0, Fill's
      guidance (IMAGE_STUDIO_PLACE_GUIDANCE); creativity moves the band instead
      (`band_top`).
    * an empty-latent control recipe (the old furnish) -- denoise fixed at 1.0;
      creativity loosens `guidance` (higher creativity -> lower guidance).
    * img2img control (exterior; the old restyle) -- creativity IS the `denoise`
      (how far the render diverges from the photo while ControlNet holds the
      layout), between the mode's denoise_min/max; guidance is the mode's value.
    """
    cfg = config.IMAGE_STUDIO_STAGING_MODE_SAMPLER[mode]
    c = _clamp01(creativity)
    if mode_recipe(mode) == "fill_band":
        return 1.0, round(float(config.IMAGE_STUDIO_PLACE_GUIDANCE), 4)
    if cfg.get("latent") == "empty":
        denoise = float(cfg.get("denoise", 1.0))
        g_lo = float(cfg.get("guidance_min", 2.5))
        g_hi = float(cfg.get("guidance_max", 4.5))
        guidance = g_hi - c * (g_hi - g_lo)  # more creativity -> lower guidance
    else:
        d_lo = float(cfg.get("denoise_min", 0.5))
        d_hi = float(cfg.get("denoise_max", 0.9))
        denoise = d_lo + c * (d_hi - d_lo)
        guidance = float(cfg.get("guidance", 3.5))
    return round(denoise, 4), round(guidance, 4)


# ===========================================================================
# Interior style LoRA resolution (the shared loras/ store)
# ===========================================================================


@dataclass(frozen=True)
class StyleLora:
    """A resolved interior style LoRA to attach in the geometry pass. `filename`
    is what `LoraLoaderModelOnly` loads (verified on disk in the shared store);
    `strength` is the applied model strength (clamped)."""

    filename: str
    strength: float
    style: str


def loras_dir() -> Path:
    """The shared LoRA store (`IMAGE_STUDIO_LORAS_DIR`, §4.5) -- the SAME store the
    Custom-Subject trainer/uploader publishes to and Infer reads from."""
    return Path(config.IMAGE_STUDIO_LORAS_DIR)


def resolve_style_lora(style: str, *, override_filename: Optional[str] = None) -> Optional[StyleLora]:
    """Resolve the interior style LoRA for a preset, or `None` for a prompt-only
    render. The preset's `lora` filename (or `override_filename`) is looked up in
    the shared store; it is attached ONLY IF the file actually exists there.

    The interior LoRAs are OPTIONAL Civitai downloads (Phase 8), NOT part of the
    offline-bundle manifest, so a preset whose LoRA is not present simply runs
    prompt-only -- a missing LoRA is never an error (the design's "+ optional
    interior style LoRAs from loras/"). Mirrors `subject_infer.resolve_lora`'s
    store lookup; the resolved filename rides `run_workflow`'s
    `extra_known_models=` so mock-mode strict validation accepts the dynamic
    filename without weakening it for the fixed loaders."""
    preset = config.IMAGE_STUDIO_STAGING_STYLE_PRESETS.get(style, {})
    filename = (override_filename or preset.get("lora") or "").strip()
    if not filename:
        return None
    path = loras_dir() / filename
    if not path.is_file():
        log.info("staging: style preset '%s' names LoRA '%s' but it is not in the "
                 "store (%s) -- rendering PROMPT-ONLY", style, filename, loras_dir())
        return None
    strength = float(preset.get("lora_strength", 0.8))
    strength = max(0.0, min(config.IMAGE_STUDIO_STAGING_MAX_LORA_STRENGTH, strength))
    return StyleLora(filename=filename, strength=round(strength, 4), style=style)


# ===========================================================================
# Peak-VRAM estimates (the finer per-pass counterpart to the MM estimate)
# ===========================================================================


def base_vram_gb(base: str) -> float:
    """The resident Flux.1-dev control base footprint for the GGUF quant used."""
    if base == "Q4_K_M":
        return config.IMAGE_STUDIO_CN_Q4KM_BASE_VRAM_GB
    return config.IMAGE_STUDIO_CN_Q5KS_BASE_VRAM_GB


def geometry_pass_vram_gb(base: str) -> float:
    """control recipe peak = the dev base + the two co-resident ControlNets
    (MistoLine + Union)."""
    total = base_vram_gb(base) + (
        config.IMAGE_STUDIO_STAGING_CONTROLNET_COUNT * config.IMAGE_STUDIO_CN_CONTROLNET_VRAM_GB
    )
    return round(total, 2)


def fill_pass_vram_gb(base: str) -> float:
    """fill_band peak = the Fill base + the Union depth ControlNet (the same
    stack as Place My Furniture's old placement pass)."""
    fill_base = (config.IMAGE_STUDIO_PLACE_Q4KM_BASE_VRAM_GB if base == "Q4_K_M"
                 else config.IMAGE_STUDIO_PLACE_Q5KS_BASE_VRAM_GB)
    return round(fill_base + config.IMAGE_STUDIO_CN_CONTROLNET_VRAM_GB, 2)


def pass_vram_gb(mode: str, base: str) -> float:
    """The mode's one-pass peak estimate for the quant used."""
    if mode_recipe(mode) == "fill_band":
        return fill_pass_vram_gb(base)
    return geometry_pass_vram_gb(base)


# ===========================================================================
# The validated request + the result
# ===========================================================================


@dataclass
class StagingOptions:
    """A validated staging request the orchestrator runs (built by `plan()`;
    `with_descriptions()` adds the VLM's floor / reference phrases)."""

    mode: str
    recipe: str  # "fill_band" | "control"
    latent: str  # "fill" | "empty" | "img2img"
    style: str
    room: str
    palette: str
    exterior_aspects: List[str]
    structure_fidelity: float
    creativity: float
    seed: int
    prompt: str
    negative_prompt: str
    control_strength: Optional[float]  # MistoLine (control recipe only)
    depth_strength: float
    denoise: float
    guidance: float
    band_top: Optional[float]  # fill_band only
    lora: Optional[StyleLora]
    has_reference: bool
    floor: str = ""  # the floor phrase ("on the existing ... floor"), or ""
    reference: str = ""  # the reference phrase ("in the style of the reference: ..."), or ""

    def to_public(self) -> Dict[str, object]:
        """A JSON-safe summary for the job meta / API."""
        return {
            "mode": self.mode,
            "recipe": self.recipe,
            "style": self.style,
            "room": self.room,
            "palette": self.palette,
            "exterior_aspects": list(self.exterior_aspects),
            "structure_fidelity": round(self.structure_fidelity, 4),
            "creativity": round(self.creativity, 4),
            "seed": self.seed,
            "prompt": self.prompt,
            "control_strength": self.control_strength,
            "depth_strength": self.depth_strength,
            "denoise": self.denoise,
            "guidance": self.guidance,
            "band_top": self.band_top,
            "lora": self.lora.filename if self.lora else None,
            "lora_strength": self.lora.strength if self.lora else None,
            "has_reference": self.has_reference,
            "floor": self.floor or None,
            "reference": self.reference or None,
        }


def plan(
    *,
    mode: str,
    style: Optional[str] = None,
    room: Optional[str] = None,
    palette: Optional[str] = None,
    exterior_aspects: Optional[Sequence[str]] = None,
    structure_fidelity: Optional[float] = None,
    creativity: Optional[float] = None,
    seed: Optional[int] = None,
    has_reference: bool = False,
    lora_filename: Optional[str] = None,
) -> StagingOptions:
    """Validate + normalise a staging request into a `StagingOptions` (pure --
    no engine, no I/O beyond the LoRA store existence check). Raises
    `StagingError` on any bad selection."""
    mode_key = resolve_mode(mode)
    style_key = resolve_style(style)
    room_key = resolve_room(room)
    palette_key = resolve_palette(palette)
    aspects = resolve_exterior_aspects(exterior_aspects) if mode_key == "exterior" else []
    fidelity = (
        config.IMAGE_STUDIO_STAGING_DEFAULT_STRUCTURE_FIDELITY
        if structure_fidelity is None else _clamp01(structure_fidelity)
    )
    creative = (
        config.IMAGE_STUDIO_STAGING_DEFAULT_CREATIVITY
        if creativity is None else _clamp01(creativity)
    )
    recipe = mode_recipe(mode_key)
    fill = recipe == "fill_band"
    denoise, guidance = sampler_params(mode_key, creative)
    return StagingOptions(
        mode=mode_key,
        recipe=recipe,
        latent=("fill" if fill else
                config.IMAGE_STUDIO_STAGING_MODE_SAMPLER[mode_key].get("latent", "img2img")),
        style=style_key,
        room=room_key,
        palette=palette_key,
        exterior_aspects=aspects,
        structure_fidelity=fidelity,
        creativity=creative,
        seed=int(seed) if seed is not None else random.randint(0, 2**32 - 1),
        prompt=build_prompt(mode_key, style=style_key, room=room_key,
                            palette=palette_key, aspects=aspects),
        negative_prompt=config.IMAGE_STUDIO_STAGING_NEGATIVE_PROMPT,
        control_strength=None if fill else control_strength(fidelity),
        depth_strength=(fill_depth_strength(mode_key, fidelity) if fill
                        else depth_strength(fidelity)),
        denoise=denoise,
        guidance=guidance,
        band_top=band_top(mode_key, creative) if fill else None,
        lora=resolve_style_lora(style_key, override_filename=lora_filename),
        has_reference=bool(has_reference),
    )


def with_descriptions(options: StagingOptions, *, floor: str = "",
                      reference: str = "") -> StagingOptions:
    """`options` with the VLM's phrases folded into the prompt: `floor` (the
    floor phrase, furnish/restyle templates' {floor}) and `reference` (the
    style reference's description, in the palette's place). Empty strings
    leave the prompt as `plan()` built it."""
    floor = (floor or "").strip()
    reference = (reference or "").strip()
    return replace(
        options, floor=floor, reference=reference,
        prompt=build_prompt(options.mode, style=options.style, room=options.room,
                            palette=options.palette, aspects=options.exterior_aspects,
                            floor=floor, reference=reference),
    )


@dataclass
class StagingResult:
    """The staged render + the evidence the service records on the job. The
    service derives working size / upload key / downgraded from `maps` and
    `base_used` itself, so those are deliberately NOT duplicated here. One pass
    per job: `est_stacked_vram_gb` equals the peak (nothing is stacked or
    split), `sequential_passes` and `freed_between_passes` are False."""

    images: List[comfy_driver.ComfyImage]
    options: StagingOptions
    base_used: str
    sequential_passes: bool
    passes: List[dict]
    est_peak_vram_gb: float
    est_stacked_vram_gb: float
    freed_between_passes: bool


# ===========================================================================
# The engine seam -- one Q5_K_S pass with the Q4_K_M OOM fallback (§4.3)
# ===========================================================================


@dataclass(frozen=True)
class _Loader:
    """Which diffusion loader a recipe has and its Q4_K_M fallback file."""

    title: str
    q4km_unet: str


def _loader_for(recipe: str) -> _Loader:
    if recipe == "fill_band":
        return _Loader("Load Fill Model", config.IMAGE_STUDIO_PLACE_Q4KM_UNET)
    return _Loader("Load Diffusion Model", config.IMAGE_STUDIO_CN_Q4KM_UNET)


def _q4km_variant(workflow: Dict[str, dict], loader: Optional[_Loader] = None) -> Dict[str, dict]:
    """A copy of a staging recipe with the diffusion loader's `unet_name` swapped
    to the lighter Q4_K_M quant -- the design's deep OOM fallback (§4.3). Only the
    `UnetLoaderGGUF` widget changes, so ONE param set injects into both quants."""
    loader = loader or _loader_for("control")
    return comfy_driver.inject_params(
        workflow, {f"title:{loader.title}": {"unet_name": loader.q4km_unet}}
    )


def _should_force_mock_oom(width: int, height: int) -> bool:
    """Sandbox only: at/above the Q5_K_S OOM edge, force the MOCK ComfyUI to OOM
    on the Q5_K_S primary so the documented Q5_K_S->Q4_K_M fallback is exercised
    for real (mirrors service._should_force_cn_mock_oom). Never fires in real
    mode."""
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
    extra_known_models: Sequence[str],
    on_progress: Optional[ProgressFn],
    save_dir: Path,
    workflow_name: str,
    loader: Optional[_Loader] = None,
    force_base: Optional[str] = None,
    force_oom: bool = False,
) -> Tuple[List[comfy_driver.ComfyImage], str]:
    """Run ONE staging recipe with the Q5_K_S -> Q4_K_M OOM fallback (§4.3).

    Returns `(images, base_used)` where `base_used` is `"Q5_K_S"` or `"Q4_K_M"`.
    `loader` names the recipe's diffusion loader and its Q4_K_M file (the dev
    control base by default). `force_base="q4km"` skips straight to Q4_K_M.
    On a Q5_K_S OOM ComfyUI's VRAM is freed (POST /free) BEFORE the Q4_K_M reload
    so the OOM'd weights never stack with the retry. Non-OOM errors propagate."""
    loader = loader or _loader_for("control")
    known = list(extra_known_models)
    if force_base == "q4km":
        wf = _q4km_variant(comfy_driver.load_workflow(workflow_path), loader)
        images = comfy_driver.run_workflow(
            wf, params, input_images=input_images, on_progress=on_progress,
            save_dir=save_dir, workflow_name=workflow_name, extra_known_models=known,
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
            save_dir=save_dir, workflow_name=workflow_name, extra_known_models=known,
        )
        return images, "Q5_K_S"
    except comfy_driver.ComfyOutOfMemoryError as exc:
        log.warning("staging %s: Q5_K_S OOM (%s) -- freeing ComfyUI VRAM and "
                    "retrying on Q4_K_M (%s)", workflow_name,
                    exc.exception_message or "OOM", loader.q4km_unet)
        try:
            comfy_driver.get_client().free_memory()
        except Exception:  # noqa: BLE001 -- best-effort; the retry proceeds regardless
            log.debug("free_memory before the Q4_K_M retry failed (continuing)", exc_info=True)
        images = comfy_driver.run_workflow(
            _q4km_variant(q5, loader), params, input_images=input_images,
            on_progress=on_progress, save_dir=save_dir, workflow_name=workflow_name,
            extra_known_models=known,
        )
        return images, "Q4_K_M"


# ===========================================================================
# Recipe plumbing (mode -> workflow file + params + input images)
# ===========================================================================


def _workflow_path(mode: str, *, with_lora: bool) -> Path:
    base = config.IMAGE_STUDIO_STAGING_MODE_SAMPLER[mode]["workflow"]
    name = f"{base}_lora" if with_lora else base
    return WORKFLOWS_DIR / f"{name}.json"


# "Keep this" (KI-270, the owner's answer CG): what the user brushes on the Furnish page
# is taken out of the band, so it stays the photo (fitted units, a radiator ...). A brush
# over nearly all of the band would leave nothing to furnish.
KEEP_MODES: Tuple[str, ...] = ("furnish",)
KEEP_MAX_SHARE: float = 0.98


def read_keep(keep: bytes):
    """The brushed "keep" mask (a PNG, white = keep) as a binary PIL "L" image.
    Raises `StagingError` when it can't be read."""
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(keep)) as opened:
            opened.load()
            return opened.convert("L").point(lambda v: 255 if v >= 128 else 0)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise StagingError(f"could not read the 'Keep this' brush ({exc})") from exc


def kept_share(keep: bytes, top: float) -> float:
    """The share of the band (from `top` of the height down) that the brush keeps."""
    brushed = read_keep(keep)
    band = brushed.crop((0, int(top * brushed.height), brushed.width, brushed.height))
    return round(band.histogram()[255] / float(band.width * band.height or 1), 4)


def check_keep(mode: str, keep: bytes, top: Optional[float]) -> Tuple[Optional[bytes], float]:
    """The endpoint's check of a "Keep this" brush: `(keep, share of the band kept)`, or
    `(None, 0.0)` when nothing is brushed. Raises `StagingError` for another mode than
    Furnish, a mask that can't be read, or one that keeps (nearly) all of the band."""
    if mode not in KEEP_MODES:
        raise StagingError("'Keep this' works with Furnish only")
    if read_keep(keep).getbbox() is None:
        return None, 0.0
    share = kept_share(keep, top or 0.0)
    if share >= KEEP_MAX_SHARE:
        raise StagingError("The 'Keep this' brush covers all of the lower part of the picture, so there is "
                           "nothing left to furnish. Brush less, or clear it.")
    return keep, share


def write_band_mask(maps: structure.StructureMaps, top: float, out_path: Path,
                    keep: Optional[bytes] = None) -> Path:
    """The fill_band mask at the working size: white from `int(top * height)` to
    the bottom, black above, a hard edge, saved as RGB (the recipe's
    `ImageToMask` reads the red channel). What `keep` (a brushed PNG, white =
    keep; KI-270) covers is black: it stays the photo. Returns `out_path`."""
    from PIL import Image, ImageChops, ImageDraw

    width, height = maps.working_width, maps.working_height
    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).rectangle([0, int(top * height), width, height], fill=255)
    if keep is not None:
        brushed = read_keep(keep)
        if brushed.size != (width, height):
            brushed = brushed.resize((width, height), Image.NEAREST)
        mask = ImageChops.subtract(mask, brushed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mask.convert("RGB").save(out_path, format="PNG")
    return out_path


def _fill_params(options: StagingOptions, maps: structure.StructureMaps) -> Dict[str, dict]:
    """The fill_band injection set (title-addressed): the prompt, Fill's
    guidance, the Union depth strength, the working size for the photo and the
    mask, and the sampler."""
    width, height = maps.working_width, maps.working_height
    params: Dict[str, dict] = {
        "title:Positive Prompt": {"text": options.prompt},
        "title:Negative Prompt": {"text": options.negative_prompt},
        "title:Flux Guidance": {"guidance": options.guidance},
        "title:Union Type": {"type": config.IMAGE_STUDIO_STAGING_UNION_DEPTH_TYPE},
        "title:Apply Union Depth": {"strength": options.depth_strength},
        "title:Resize Input": {"width": width, "height": height},
        "title:Resize Mask": {"width": width, "height": height},
        "title:Sampler": {"seed": options.seed, "steps": config.IMAGE_STUDIO_STAGING_STEPS,
                          "denoise": options.denoise},
    }
    if options.lora is not None:
        params["title:Style LoRA"] = {
            "lora_name": options.lora.filename, "strength_model": options.lora.strength
        }
    return params


def _control_params(options: StagingOptions, maps: structure.StructureMaps) -> Dict[str, dict]:
    """The control-recipe injection set (title-addressed). Locks geometry with
    the two ControlNets' strengths, sets the prompt + sampler, and sizes the
    render to the structure maps' working resolution so the output aligns with
    the line map for the overlay fidelity check."""
    width, height = maps.working_width, maps.working_height
    params: Dict[str, dict] = {
        "title:Positive Prompt": {"text": options.prompt},
        "title:Negative Prompt": {"text": options.negative_prompt},
        "title:Flux Guidance": {"guidance": options.guidance},
        "title:Apply MistoLine": {"strength": options.control_strength},
        "title:Union Type": {"type": config.IMAGE_STUDIO_STAGING_UNION_DEPTH_TYPE},
        "title:Apply Union Depth": {"strength": options.depth_strength},
        "title:Sampler": {"seed": options.seed, "steps": config.IMAGE_STUDIO_STAGING_STEPS,
                          "denoise": options.denoise},
    }
    if options.latent == "empty":
        params["title:Empty Latent"] = {"width": width, "height": height, "batch_size": 1}
    else:
        params["title:Resize Input"] = {"width": width, "height": height}
    if options.lora is not None:
        params["title:Style LoRA"] = {
            "lora_name": options.lora.filename, "strength_model": options.lora.strength
        }
    return params


def _control_input_images(options: StagingOptions, maps: structure.StructureMaps) -> Dict[str, Path]:
    """The control-recipe uploads: the two structure maps always (they condition
    the ControlNets); the room photo too for img2img. An empty-latent recipe
    needs no room image -- only the maps."""
    images: Dict[str, Path] = {
        "title:Line Map": maps.line_path,
        "title:Depth Map": maps.depth_path,
    }
    if options.latent != "empty":
        images["title:Room Image"] = maps.source_path
    return images


# ===========================================================================
# The orchestrator -- one pass (fill_band or control)
# ===========================================================================


def run_staging(
    *,
    options: StagingOptions,
    maps: structure.StructureMaps,
    save_dir: Path,
    on_progress: Optional[ProgressFn] = None,
    on_phase: Optional[Callable[[str], None]] = None,
    keep: Optional[bytes] = None,
) -> StagingResult:
    """Run a staging generation: ONE pass of the mode's recipe, with the
    Q5_K_S -> Q4_K_M OOM fallback.

    fill_band writes the band mask (`staging_band_mask.png` in `save_dir`; what
    the "Keep this" brush `keep` covers is left out of it, KI-270) and
    re-draws it with Fill + Union depth on the room photo; control renders with
    MistoLine + Union depth. The prompt already carries any floor / reference
    phrase (`with_descriptions`).

    Raises `comfy_driver.ComfyError` on an engine failure (the caller marks the job
    failed). Peak-VRAM ESTIMATES are computed + returned; the REAL peak is a
    measurement (`docs/DEFERRED_VERIFICATION.md`)."""
    width, height = maps.working_width, maps.working_height
    force_oom = _should_force_mock_oom(width, height)
    extra_known = [options.lora.filename] if options.lora else []
    fill = options.recipe == "fill_band"
    est = pass_vram_gb(options.mode, "Q5_K_S")

    if fill:
        mask_path = write_band_mask(maps, options.band_top or 0.0,
                                    save_dir / "staging_band_mask.png", keep=keep)
        params = _fill_params(options, maps)
        input_images = {
            "title:Room Image": maps.source_path,
            "title:Mask Image": mask_path,
            "title:Depth Map": maps.depth_path,
        }
        log.info(
            "staging %s: Fill band from %.0f%% down at %dx%d, depth=%.2f (fidelity=%.2f), "
            "creativity=%.2f, lora=%s, floor=%r, reference=%s; est peak %.2fGB (< %.0fGB)",
            options.mode, (options.band_top or 0.0) * 100.0, width, height,
            options.depth_strength, options.structure_fidelity, options.creativity,
            options.lora.filename if options.lora else None, options.floor or None,
            bool(options.reference), est, config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB,
        )
        phase, pass_name = "Staging (Fill on the floor band + depth)…", "fill_band"
    else:
        params = _control_params(options, maps)
        input_images = _control_input_images(options, maps)
        log.info(
            "staging %s: geometry pass (MistoLine + Union depth) at %dx%d, fidelity=%.2f "
            "(strength=%.2f/%.2f), creativity=%.2f (denoise=%.2f), lora=%s, reference=%s; "
            "est peak %.2fGB (< %.0fGB)",
            options.mode, width, height, options.structure_fidelity,
            options.control_strength or 0.0, options.depth_strength, options.creativity,
            options.denoise, options.lora.filename if options.lora else None,
            bool(options.reference), est, config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB,
        )
        phase, pass_name = "Staging (MistoLine + Union depth)…", "geometry_controlnet"

    if on_phase:
        on_phase(phase)
    images, base = _run_pass(
        workflow_path=_workflow_path(options.mode, with_lora=options.lora is not None),
        params=params,
        input_images=input_images,
        extra_known_models=extra_known,
        on_progress=on_progress,
        save_dir=save_dir,
        workflow_name=f"staging_{options.mode}",
        loader=_loader_for(options.recipe),
        force_oom=force_oom,
    )
    if not images:
        raise comfy_driver.ComfyExecutionError(
            f"staging {options.mode} {pass_name} pass produced no image"
        )

    est_peak = pass_vram_gb(options.mode, base)
    passes = [{"name": pass_name, "base": base, "est_vram_gb": est_peak}]
    log.info(
        "staging %s: done -- %d image(s) via %s base, 1 pass (%s), est peak VRAM "
        "%.2fGB (< %.0fGB: %s)",
        options.mode, len(images), base, pass_name, est_peak,
        config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB, est_peak < config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB,
    )
    return StagingResult(
        images=images,
        options=options,
        base_used=base,
        sequential_passes=False,
        passes=passes,
        est_peak_vram_gb=est_peak,
        est_stacked_vram_gb=est_peak,
        freed_between_passes=False,
    )
