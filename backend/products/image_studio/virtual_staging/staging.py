"""staging.py -- Virtual Staging generation: furnish / restyle / exterior (Task 3.2 ⭐).

`01_PROJECT_DESIGN.md` §4.2 "Virtual Staging", §4.2b row "Virtual Staging" (Flux
GGUF Q5_K_S + MistoLine lineart + Union depth + IP-Adapter, sequential), §4.3's
VRAM note; `02_DEVELOPMENT_PLAN.md` Phase 3 (geometry drift is risk #1). This is
the product's #1-priority workflow's core generation step -- it turns the
Task-3.1 structure maps (line + depth) into a staged room while keeping the
geometry LOCKED:

  * **furnish**  -- an EMPTY room + its structure maps -> a fully furnished,
    styled room, generated from the locked structure (empty latent).
  * **restyle**  -- a FURNISHED room -> a style swap that keeps the layout
    (img2img at a higher denoise; ControlNet + the img2img base hold the walls).
  * **exterior** -- an exterior photo -> lawn / facade / sky dressing (img2img at
    a more conservative denoise; keep the house, dress its setting).

All three lock geometry with the SAME control stack, conditioned on the Task-3.1
maps: **MistoLine** (lineart/MLSD -- the straight architectural lines) chained
into **ControlNet Union Pro 2.0** in **depth** mode (the 3D plane layout). A
**style preset** (modern / scandinavian / farmhouse / luxury / minimalist / ...)
contributes a prompt fragment AND, optionally, an interior style LoRA from the
shared `loras/` store; a room type + palette complete the prompt.

**Sequential passes (§4.3).** At 1024px the ControlNet pass and any IP-Adapter /
reference pass run SEQUENTIALLY, never stacked -- MistoLine + Union depth +
IP-Adapter co-resident busts 16GB, but base + max(2 ControlNets, IP-Adapter)
fits. Pass 1 is the geometry ControlNet render; if a reference image is supplied,
ComfyUI's VRAM is freed and pass 2 img2img-restyles pass 1's output toward the
reference via IP-Adapter (no ControlNet loaded). Both passes inherit the control
tasks' **Q5_K_S -> Q4_K_M OOM fallback** (a `unet_name` swap on the same recipe).

**Control-strength sliders** (structure fidelity vs. creativity) map onto the
ControlNet strength and the sampler denoise/guidance, with SAFE DEFAULTS BIASED
TOWARD GEOMETRY FIDELITY (the control-strength floor stays high, so even the most
"creative" setting keeps walls/windows/doors meaningfully locked).

Sandbox seam (`dev_phases/01_SANDBOX_WORKFLOW.md`): the ONLY engine touchpoint is
`comfy_driver.run_workflow` (Task 2.1's mock validates the recipe, simulates
progress, and returns a labelled Pillow placeholder), so prompt building, preset
/ room / palette / LoRA resolution, the slider maths, the sequential-pass
orchestration, and the Q4_K_M fallback ALL run for real in the sandbox. Real
render quality + measured VRAM are Phase-8 ledger rows (`docs/DEFERRED_
VERIFICATION.md`). OS-agnostic (`pathlib`); no model file is downloaded here.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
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
    return {k: v.get("label", k) for k, v in config.IMAGE_STUDIO_STAGING_EXTERIOR_ASPECTS.items()}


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
    preserving the canonical config order. `None` -> the configured defaults."""
    if names is None:
        names = config.IMAGE_STUDIO_STAGING_DEFAULT_EXTERIOR_ASPECTS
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
) -> str:
    """Assemble the staged prompt from the resolved selections. furnish/restyle
    use the room + style + palette; exterior uses the style + aspect fragments +
    palette. Empty fragments (room 'auto', palette 'none', no aspects) are
    dropped cleanly so the prompt never carries a dangling comma."""
    style_fragment = _fragment(config.IMAGE_STUDIO_STAGING_STYLE_PRESETS, style)
    palette_fragment = _fragment(config.IMAGE_STUDIO_STAGING_PALETTES, palette)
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
        )
    else:
        room_fragment = _fragment(config.IMAGE_STUDIO_STAGING_ROOM_TYPES, room)
        template = (
            config.IMAGE_STUDIO_STAGING_RESTYLE_TEMPLATE
            if mode == "restyle"
            else config.IMAGE_STUDIO_STAGING_FURNISH_TEMPLATE
        )
        text = template.format(room=room_fragment, style=style_fragment, palette=palette_fragment)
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


def sampler_params(mode: str, creativity: float) -> Tuple[float, float]:
    """Map the creativity slider [0,1] onto `(denoise, guidance)` for `mode`:

    * furnish  -- generated from the locked structure (empty latent), so denoise
      is fixed at 1.0 and creativity loosens `guidance` (higher creativity ->
      lower guidance -> looser prompt adherence), between guidance_min/max.
    * restyle / exterior -- img2img, so creativity IS the `denoise` (how far the
      restyle diverges from the source while ControlNet holds the layout), between
      the per-mode denoise_min/max; guidance is the mode's fixed value.
    """
    cfg = config.IMAGE_STUDIO_STAGING_MODE_SAMPLER[mode]
    c = _clamp01(creativity)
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
# Peak-VRAM estimate (the finer per-pass counterpart to the MM estimate)
# ===========================================================================


def base_vram_gb(base: str) -> float:
    """The resident Flux base footprint estimate for the GGUF quant used."""
    if base == "Q4_K_M":
        return config.IMAGE_STUDIO_CN_Q4KM_BASE_VRAM_GB
    return config.IMAGE_STUDIO_CN_Q5KS_BASE_VRAM_GB


def geometry_pass_vram_gb(base: str) -> float:
    """Pass 1 peak = base + the two co-resident ControlNets (MistoLine + Union)."""
    total = base_vram_gb(base) + (
        config.IMAGE_STUDIO_STAGING_CONTROLNET_COUNT * config.IMAGE_STUDIO_CN_CONTROLNET_VRAM_GB
    )
    return round(total, 2)


def reference_pass_vram_gb(base: str) -> float:
    """Pass 2 peak = base + the IP-Adapter (NO ControlNet loaded)."""
    return round(base_vram_gb(base) + config.IMAGE_STUDIO_CN_IPADAPTER_VRAM_GB, 2)


def stacked_vram_gb(base: str) -> float:
    """The would-be STACKED peak had the passes NOT been split: base + both
    ControlNets + the IP-Adapter -- the number that busts 16GB and is exactly why
    staging runs sequentially at 1024px (§4.3)."""
    total = (
        base_vram_gb(base)
        + config.IMAGE_STUDIO_STAGING_CONTROLNET_COUNT * config.IMAGE_STUDIO_CN_CONTROLNET_VRAM_GB
        + config.IMAGE_STUDIO_CN_IPADAPTER_VRAM_GB
    )
    return round(total, 2)


# ===========================================================================
# The validated request + the result
# ===========================================================================


@dataclass
class StagingOptions:
    """A validated staging request the orchestrator runs (built by `plan()`)."""

    mode: str
    latent: str  # "empty" (furnish, from-scratch) | "img2img" (restyle/exterior)
    style: str
    room: str
    palette: str
    exterior_aspects: List[str]
    structure_fidelity: float
    creativity: float
    seed: int
    prompt: str
    negative_prompt: str
    control_strength: float
    depth_strength: float
    denoise: float
    guidance: float
    lora: Optional[StyleLora]
    has_reference: bool

    def to_public(self) -> Dict[str, object]:
        """A JSON-safe summary for the job meta / API."""
        return {
            "mode": self.mode,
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
            "lora": self.lora.filename if self.lora else None,
            "lora_strength": self.lora.strength if self.lora else None,
            "has_reference": self.has_reference,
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
    denoise, guidance = sampler_params(mode_key, creative)
    return StagingOptions(
        mode=mode_key,
        latent=config.IMAGE_STUDIO_STAGING_MODE_SAMPLER[mode_key].get("latent", "img2img"),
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
        control_strength=control_strength(fidelity),
        depth_strength=depth_strength(fidelity),
        denoise=denoise,
        guidance=guidance,
        lora=resolve_style_lora(style_key, override_filename=lora_filename),
        has_reference=bool(has_reference),
    )


@dataclass
class StagingResult:
    """The staged render + the evidence the service records on the job. The
    service derives working size / upload key / downgraded from `maps` and
    `base_used` itself, so those are deliberately NOT duplicated here."""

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


def _q4km_variant(workflow: Dict[str, dict]) -> Dict[str, dict]:
    """A copy of a staging recipe with the diffusion loader's `unet_name` swapped
    to the lighter Q4_K_M quant -- the design's deep OOM fallback (§4.3). Only the
    `UnetLoaderGGUF` widget changes, so ONE param set injects into both quants."""
    return comfy_driver.inject_params(
        workflow, {"title:Load Diffusion Model": {"unet_name": config.IMAGE_STUDIO_CN_Q4KM_UNET}}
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
    force_base: Optional[str] = None,
    force_oom: bool = False,
) -> Tuple[List[comfy_driver.ComfyImage], str]:
    """Run ONE staging recipe with the Q5_K_S -> Q4_K_M OOM fallback (§4.3).

    Returns `(images, base_used)` where `base_used` is `"Q5_K_S"` or `"Q4_K_M"`.
    `force_base="q4km"` skips straight to Q4_K_M (used for a later sequential pass
    once an earlier pass already downgraded, so the whole run stays on one quant).
    On a Q5_K_S OOM ComfyUI's VRAM is freed (POST /free) BEFORE the Q4_K_M reload
    so the OOM'd weights never stack with the retry. Non-OOM errors propagate."""
    known = list(extra_known_models)
    if force_base == "q4km":
        wf = _q4km_variant(comfy_driver.load_workflow(workflow_path))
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
                    exc.exception_message or "OOM", config.IMAGE_STUDIO_CN_Q4KM_UNET)
        try:
            comfy_driver.get_client().free_memory()
        except Exception:  # noqa: BLE001 -- best-effort; the retry proceeds regardless
            log.debug("free_memory before the Q4_K_M retry failed (continuing)", exc_info=True)
        images = comfy_driver.run_workflow(
            _q4km_variant(q5), params, input_images=input_images, on_progress=on_progress,
            save_dir=save_dir, workflow_name=workflow_name, extra_known_models=known,
        )
        return images, "Q4_K_M"


# ===========================================================================
# Pass-1 recipe plumbing (mode -> workflow file + params + input images)
# ===========================================================================


def _pass1_workflow_path(mode: str, *, with_lora: bool) -> Path:
    base = config.IMAGE_STUDIO_STAGING_MODE_SAMPLER[mode]["workflow"]
    name = f"{base}_lora" if with_lora else base
    return WORKFLOWS_DIR / f"{name}.json"


def _pass1_params(options: StagingOptions, maps: structure.StructureMaps) -> Dict[str, dict]:
    """The pass-1 injection set (title-addressed). Locks geometry with the two
    ControlNets' strengths, sets the prompt + sampler, and sizes the render to the
    structure maps' working resolution so the output aligns with the line map for
    the overlay fidelity check."""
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


def _pass1_input_images(options: StagingOptions, maps: structure.StructureMaps) -> Dict[str, Path]:
    """The pass-1 uploads: the two structure maps always (they condition the
    ControlNets); the source room photo too for the img2img modes (restyle /
    exterior). furnish is empty-latent, so it needs no room image -- only the maps."""
    images: Dict[str, Path] = {
        "title:Line Map": maps.line_path,
        "title:Depth Map": maps.depth_path,
    }
    if options.latent != "empty":
        images["title:Room Image"] = maps.source_path
    return images


def _ref_params(options: StagingOptions, maps: structure.StructureMaps) -> Dict[str, dict]:
    return {
        "title:Positive Prompt": {"text": options.prompt},
        "title:Negative Prompt": {"text": options.negative_prompt},
        "title:Flux Guidance": {"guidance": options.guidance},
        "title:Resize Input": {"width": maps.working_width, "height": maps.working_height},
        "title:IP-Adapter Apply": {"ip_scale": config.IMAGE_STUDIO_STAGING_REF_WEIGHT},
        "title:Sampler": {"seed": options.seed, "steps": config.IMAGE_STUDIO_STAGING_STEPS,
                          "denoise": config.IMAGE_STUDIO_STAGING_REF_DENOISE},
    }


# ===========================================================================
# The orchestrator -- sequential passes (geometry ControlNet [+ IP-Adapter ref])
# ===========================================================================


def run_staging(
    *,
    options: StagingOptions,
    maps: structure.StructureMaps,
    save_dir: Path,
    reference_path: Optional[Path] = None,
    on_progress: Optional[ProgressFn] = None,
    on_phase: Optional[Callable[[str], None]] = None,
) -> StagingResult:
    """Run a staging generation as SEQUENTIAL passes (§4.3).

    Pass 1 is always the geometry ControlNet render (MistoLine + Union depth,
    conditioned on the Task-3.1 maps). If a `reference_path` is supplied, ComfyUI's
    VRAM is freed and pass 2 img2img-restyles pass 1's output toward the reference
    via IP-Adapter, with NO ControlNet loaded -- so the stacked MistoLine + Union +
    IP-Adapter never co-resides (that busts 16GB). Both passes carry the
    Q5_K_S -> Q4_K_M OOM fallback; once pass 1 downgrades, pass 2 stays on Q4_K_M.

    Raises `comfy_driver.ComfyError` on an engine failure (the caller marks the job
    failed). Peak-VRAM ESTIMATES are computed + returned for the "<16GB" evidence;
    the REAL peak is a Phase-8 measurement (`docs/DEFERRED_VERIFICATION.md`)."""
    width, height = maps.working_width, maps.working_height
    force_oom = _should_force_mock_oom(width, height)
    extra_known = [options.lora.filename] if options.lora else []
    with_reference = reference_path is not None and options.has_reference

    est_stacked = stacked_vram_gb("Q5_K_S")
    log.info(
        "staging %s: geometry pass (MistoLine + Union depth) at %dx%d, fidelity=%.2f "
        "(strength=%.2f/%.2f), creativity=%.2f (denoise=%.2f), lora=%s, reference=%s; "
        "sequential peak est %.2fGB vs would-be stacked %.2fGB (< %.0fGB)",
        options.mode, width, height, options.structure_fidelity, options.control_strength,
        options.depth_strength, options.creativity, options.denoise,
        options.lora.filename if options.lora else None, with_reference,
        geometry_pass_vram_gb("Q5_K_S"), est_stacked, config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB,
    )

    # -- Pass 1: the geometry ControlNet render -----------------------------
    if on_phase:
        on_phase("Pass 1/2 — geometry (MistoLine + Union depth)…"
                 if with_reference else "Staging (MistoLine + Union depth)…")
    p1_images, p1_base = _run_pass(
        workflow_path=_pass1_workflow_path(options.mode, with_lora=options.lora is not None),
        params=_pass1_params(options, maps),
        input_images=_pass1_input_images(options, maps),
        extra_known_models=extra_known,
        on_progress=on_progress,
        save_dir=save_dir,
        workflow_name=f"staging_{options.mode}",
        force_oom=force_oom,
    )
    if not p1_images:
        raise comfy_driver.ComfyExecutionError(
            f"staging {options.mode} geometry pass produced no image"
        )

    passes = [{"name": "geometry_controlnet", "base": p1_base,
               "est_vram_gb": geometry_pass_vram_gb(p1_base)}]
    result_images = p1_images
    freed_between = False

    # -- Pass 2: the optional IP-Adapter reference pass (sequential) ---------
    if with_reference:
        # Persist pass 1's output so pass 2 img2img's from it, then FREE ComfyUI's
        # VRAM so the ControlNets unload BEFORE the IP-Adapter loads -- the
        # mechanism that keeps the two control stacks from ever co-residing.
        pass1_path = save_dir / "staging_pass1.png"
        pass1_path.write_bytes(p1_images[0].data)
        try:
            comfy_driver.get_client().free_memory()
            freed_between = True
        except Exception:  # noqa: BLE001 -- best-effort; pass 2 proceeds regardless
            log.debug("free_memory between staging passes failed (continuing)", exc_info=True)

        if on_phase:
            on_phase("Pass 2/2 — reference (IP-Adapter)…")
        force_base = "q4km" if p1_base == "Q4_K_M" else None
        p2_images, p2_base = _run_pass(
            workflow_path=WORKFLOWS_DIR / f"{config.IMAGE_STUDIO_STAGING_REF_WORKFLOW}.json",
            params=_ref_params(options, maps),
            input_images={"title:Base Image": pass1_path, "title:Reference Image": reference_path},
            extra_known_models=[],
            on_progress=on_progress,
            save_dir=save_dir,
            workflow_name=f"staging_{options.mode}_ref",
            force_base=force_base,
            # Don't force a second mock OOM once pass 1 already downgraded.
            force_oom=(force_oom and force_base is None),
        )
        if p2_images:
            result_images = p2_images
            passes.append({"name": "ipadapter_reference", "base": p2_base,
                           "est_vram_gb": reference_pass_vram_gb(p2_base)})
        else:
            # The reference pass produced nothing -- keep pass 1's geometry render
            # (better than failing the whole job for an optional restyle pass) but
            # do NOT claim the pass ran (below, sequential_passes reflects what
            # actually contributed, not what was requested).
            log.warning("staging %s: IP-Adapter reference pass produced no image -- "
                        "returning the geometry render only", options.mode)

    # `sequential_passes` reflects the passes that ACTUALLY contributed (pass 2
    # may have produced nothing), so the job never mislabels a geometry-only
    # result as a sequential ControlNet + IP-Adapter render.
    sequential = len(passes) > 1
    base_used = "Q4_K_M" if any(p["base"] == "Q4_K_M" for p in passes) else "Q5_K_S"
    est_peak = max(p["est_vram_gb"] for p in passes)
    log.info(
        "staging %s: done -- %d image(s) via %s base, %d pass(es), est peak VRAM "
        "%.2fGB vs stacked %.2fGB (< %.0fGB: %s)",
        options.mode, len(result_images), base_used, len(passes), est_peak, est_stacked,
        config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB, est_peak < config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB,
    )
    return StagingResult(
        images=result_images,
        options=options,
        base_used=base_used,
        sequential_passes=sequential,
        passes=passes,
        est_peak_vram_gb=est_peak,
        est_stacked_vram_gb=est_stacked,
        freed_between_passes=freed_between,
    )
