"""photo_tools.py -- wedding photo tools reusing Image Studio recipes (Task 6.5).

`01_PROJECT_DESIGN.md` §7.2 item 2 + `dev_phases/PHASE_6_ATELIER.md` Task 6.5:
"Photo tools -- direct reuse of Image Studio's restore/retouch/background
recipes, surfaced with wedding presets". This is the strictest "orchestrate, do
not rebuild" tab: every preset dispatches to the SAME ComfyUI workflow JSON +
`MODEL_TABLE` key Image Studio's Edit mode (Task 2.4) already uses, driven
through the shared `comfy_driver`. No new recipe, no new loader -- Wedding only
adds wedding-friendly PRESETS (`config.WEDDING_PHOTO_PRESETS`) over the existing
engines:

  * ``retouch``   -> `facerestore.json` (GFPGAN, base-independent)
  * ``restore``   -> `facerestore.json` THEN `upscale.json` (a two-pass repair +
                     enlarge; each base-independent, load-swapped between passes)
  * ``enhance``   -> `upscale.json` (Real-ESRGAN 2x/4x, base-independent)
  * ``removebg``  -> `removebg.json` (BiRefNet -> transparent PNG, base-independent)
  * ``replacebg`` -> `replacebg.json` (BiRefNet removal + FLUX.1-Fill recompose)

VRAM discipline (§7.1): each pass makes EXACTLY its recipe's keys resident under
Wedding's OWN product-scope, unloading any resident SIBLING first
(`_acquire_photo_models`), so a base-independent tool never leaves a heavier
base resident -- the same "plain upscale never pulls 11GB of fp8 into VRAM"
guarantee Image Studio's Edit mode makes, now under the Wedding scope. The
unload/load lines the Model Manager logs are the "clean engine hand-offs"
evidence (the restore two-pass shows a within-tab GFPGAN->Real-ESRGAN swap).

Sandbox (`01_SANDBOX_WORKFLOW.md`): `comfy_driver`'s MockComfyClient returns
labelled placeholder PNGs, so the whole dispatch -- recipe selection, param
injection, the two-pass restore, the swaps, the session plumbing -- runs end to
end here; only real restore/upscale/recompose QUALITY are Phase-8 ledger rows
(DV-237).
"""

from __future__ import annotations

import io
import logging
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from backend import comfy_driver, config, model_manager, vlm

log = logging.getLogger("offline_ai.atelier.wedding.photo_tools")

PRODUCT_ID = config.WEDDING_PRODUCT_ID

# Image Studio owns the Edit recipes; Wedding reuses the SAME files (§7.3).
# Resolved relative to this package so there is no import of Image Studio's
# service module (which would pull heavy deps).
_IMAGE_STUDIO_WORKFLOWS = (
    Path(__file__).resolve().parents[1].parent / "image_studio" / "workflows"
)

ProgressCb = Callable[[float, str], None]


def _noop_progress(_fraction: float, _phase: str) -> None:  # pragma: no cover - trivial
    pass


class PhotoToolError(RuntimeError):
    """Base class for everything this module raises."""


class UnknownPresetError(PhotoToolError, ValueError):
    """A preset id outside `config.WEDDING_PHOTO_PRESETS`."""


def resolve_preset(preset_id: Optional[str]) -> Dict[str, Any]:
    """Return the preset entry (with its id) for `preset_id`, defaulting to
    `config.WEDDING_DEFAULT_PHOTO_PRESET`. Raises `UnknownPresetError`."""
    pid = (preset_id or "").strip() or config.WEDDING_DEFAULT_PHOTO_PRESET
    preset = config.WEDDING_PHOTO_PRESETS.get(pid)
    if preset is None:
        raise UnknownPresetError(
            f"unknown photo preset '{preset_id}' -- must be one of "
            f"{list(config.WEDDING_PHOTO_PRESETS)}"
        )
    return {"id": pid, **preset}


# ===========================================================================
# Engine acquisition -- exactly this pass's keys, swapping out any sibling first
# ===========================================================================


def _acquire_photo_models(keys: List[str], *, manager=None, product_id: Optional[str] = None) -> dict:
    """Make EXACTLY `keys` resident for Wedding, unloading any resident set that
    differs (a heavier base left by another tab, or the previous photo pass's
    tool) first -- the "base-independent tool never leaves a heavier base
    resident" guarantee, under the Wedding scope. Returns the post-acquire
    status."""
    manager = manager or model_manager.get_manager()
    product_id = product_id or PRODUCT_ID
    desired = list(dict.fromkeys(keys))
    status = manager.status()
    if status["active_product"] == product_id and set(status["loaded_models"]) != set(desired):
        log.info(
            "Wedding: swapping engine -- unloading %s before loading %s "
            "(one engine at a time, §7.1)",
            sorted(status["loaded_models"]), desired,
        )
        manager.unload_product(product_id)
    return manager.acquire(product_id, desired)


def release_engine(*, manager=None, product_id: Optional[str] = None) -> bool:
    """Unload whatever Wedding engine is resident (the "then RELEASE" step after
    a photo pass). Returns True iff something was unloaded."""
    manager = manager or model_manager.get_manager()
    product_id = product_id or PRODUCT_ID
    return manager.unload_product(product_id)


# ===========================================================================
# Image helpers (pure Pillow; no engine)
# ===========================================================================


def decode_image(data_url: str) -> Tuple[bytes, str, Tuple[int, int]]:
    """Decode a base64 `data:image/...` URL -> `(bytes, mime, (w, h))`. Raises
    `PhotoToolError` for a malformed/undecodable image."""
    try:
        data, mime = vlm.data_url_to_image_bytes(data_url)
    except vlm.MemoryGuardError as exc:
        raise PhotoToolError(f"image: {exc}") from exc
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            size = vlm.upright_size(img)  # ComfyUI turns the photo the same way
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise PhotoToolError(f"image: could not decode ({exc})") from exc
    return data, mime, size


_EXT_FOR_MIME = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp", "image/bmp": "bmp"}


def _round_down_16(value: float) -> int:
    return max(16, (int(value) // 16) * 16)


def _fill_working_size(size: Tuple[int, int]) -> Tuple[int, int]:
    """The resolution the Fill-based recompose runs at (mirrors Image Studio's
    `_edit_working_size`): `size` scaled to fit `IMAGE_STUDIO_EDIT_FILL_MAX_EDGE`,
    each edge rounded down to a multiple of 16."""
    width, height = size
    max_edge = config.IMAGE_STUDIO_EDIT_FILL_MAX_EDGE
    if width <= 0 or height <= 0:
        edge = _round_down_16(max_edge)
        return edge, edge
    scale = min(1.0, max_edge / max(width, height))
    return _round_down_16(width * scale), _round_down_16(height * scale)


def _upscale_target(size: Tuple[int, int], scale: int) -> Tuple[int, int]:
    """input*scale, clamped so a big photo at 4x can't ask for an absurd canvas
    (mirrors Image Studio's `_build_upscale_plan`)."""
    width, height = size
    target_w, target_h = width * scale, height * scale
    max_edge = config.IMAGE_STUDIO_EDIT_UPSCALE_MAX_EDGE
    longest = max(target_w, target_h)
    if longest > max_edge:
        shrink = max_edge / longest
        target_w = max(1, int(target_w * shrink))
        target_h = max(1, int(target_h * shrink))
    return int(target_w), int(target_h)


# ===========================================================================
# One recipe pass (reuses an Image Studio workflow JSON verbatim)
# ===========================================================================


@dataclass
class _Pass:
    """One ComfyUI recipe pass: the reused workflow file, what to inject, the
    input image, and the Model Manager keys to make resident."""

    name: str
    workflow: Path
    params: Dict[str, dict]
    input_images: Dict[str, Path]
    model_keys: List[str]
    base_independent: bool


def _edit_seed() -> int:
    return random.randint(0, 2**32 - 1)


def _facerestore_pass(input_path: Path) -> _Pass:
    return _Pass(
        name="facerestore",
        workflow=_IMAGE_STUDIO_WORKFLOWS / "facerestore.json",
        params={"title:Restore Face (GFPGAN)": {"visibility": float(config.WEDDING_PHOTO_RESTORE_STRENGTH)}},
        input_images={"title:Input Image": input_path},
        model_keys=[config.WEDDING_PHOTO_FACERESTORE_KEY],
        base_independent=True,
    )


def _upscale_pass(input_path: Path, size: Tuple[int, int], scale: int) -> _Pass:
    target_w, target_h = _upscale_target(size, scale)
    model_name = config.IMAGE_STUDIO_EDIT_UPSCALE_MODELS[scale]
    return _Pass(
        name="upscale",
        workflow=_IMAGE_STUDIO_WORKFLOWS / "upscale.json",
        params={
            "title:Load Upscaler": {"model_name": model_name},
            "title:Resize To Target": {"width": target_w, "height": target_h},
        },
        input_images={"title:Input Image": input_path},
        model_keys=[config.WEDDING_PHOTO_UPSCALE_KEY],
        base_independent=True,
    )


def _removebg_pass(input_path: Path) -> _Pass:
    return _Pass(
        name="removebg",
        workflow=_IMAGE_STUDIO_WORKFLOWS / "removebg.json",
        params={},
        input_images={"title:Input Image": input_path},
        model_keys=[config.WEDDING_PHOTO_REMOVEBG_KEY],
        base_independent=True,
    )


def _replacebg_pass(input_path: Path, prompt: str, size: Tuple[int, int]) -> _Pass:
    width, height = _fill_working_size(size)
    return _Pass(
        name="replacebg",
        workflow=_IMAGE_STUDIO_WORKFLOWS / "replacebg.json",
        params={
            # The same mask softening as Image Studio's replace-background
            # (`image_studio.service.replacebg_mask_params`, KI-121).
            "title:Soften Background Mask": {
                "expand": int(config.IMAGE_STUDIO_EDIT_REPLACEBG_MASK_GROW_PX),
                "blur_radius": float(config.IMAGE_STUDIO_EDIT_REPLACEBG_MASK_FEATHER_PX),
            },
            "title:Positive Prompt": {"text": prompt},
            "title:Flux Guidance": {"guidance": config.IMAGE_STUDIO_EDIT_INPAINT_GUIDANCE},
            "title:Sampler": {
                "seed": _edit_seed(),
                "steps": config.IMAGE_STUDIO_EDIT_INPAINT_STEPS,
                "denoise": config.IMAGE_STUDIO_EDIT_INPAINT_DENOISE,
            },
            "title:Resize Input": {"width": width, "height": height},
        },
        input_images={"title:Input Image": input_path},
        # BiRefNet removal pass + Fill recompose (both < 16GB together).
        model_keys=[config.WEDDING_PHOTO_REMOVEBG_KEY, config.WEDDING_PHOTO_INPAINT_KEY],
        base_independent=False,
    )


# What the page says while a pass runs.
_PASS_LABELS = {
    "facerestore": "Repairing faces",
    "upscale": "Enlarging",
    "removebg": "Removing the background",
    "replacebg": "Painting the new background",
}


def _run_pass(pass_: _Pass, *, save_dir: Path, manager, on_progress: ProgressCb,
              band: Tuple[float, float] = (0.1, 1.0)) -> comfy_driver.ComfyImage:
    """Acquire exactly this pass's models (swapping out any sibling), run the
    reused recipe, and return the result image. `band` is the pass's share of
    the whole bar; only the sampler's steps (an upscale: its tiles) move it (KI-228)."""
    label, (low, high) = _PASS_LABELS[pass_.name], band
    on_progress(low, f"{label}…")
    _acquire_photo_models(pass_.model_keys, manager=manager)
    log.info(
        "Wedding photo: pass '%s' via Image Studio recipe %s (keys=%s, "
        "base_independent=%s, est VRAM %.2fGB)",
        pass_.name, pass_.workflow.name, pass_.model_keys, pass_.base_independent,
        manager.estimated_vram_gb(),
    )

    def _cb(event: comfy_driver.ProgressEvent) -> None:
        if event.type == "progress" and event.max and event.main:
            on_progress(low + (high - low) * event.value / event.max,
                        f"{label}… step {event.value}/{event.max}")

    try:
        images = comfy_driver.run_workflow(
            pass_.workflow,
            pass_.params or None,
            input_images=pass_.input_images or None,
            on_progress=_cb,
            save_dir=Path(save_dir) / pass_.name,
            workflow_name=f"wedding_photo_{pass_.name}",
        )
    except comfy_driver.ComfyError as exc:
        raise PhotoToolError(f"photo '{pass_.name}' failed: {exc}") from exc
    if not images:
        raise PhotoToolError(f"photo '{pass_.name}' returned no image")
    return images[0]


# ===========================================================================
# The whole photo op (one or two passes), the service's entry point
# ===========================================================================


@dataclass
class PhotoResult:
    """One finished photo op: the result PNG + the facts the UI/tests read."""

    image: comfy_driver.ComfyImage
    preset_id: str
    passes: List[str]
    base_independent: bool
    mime: str
    meta: Dict[str, Any] = field(default_factory=dict)

    def data_url(self) -> str:
        return vlm.image_bytes_to_data_url(self.image.data, self.mime)


def run_photo_tool(
    preset_id: str,
    image_data_url: str,
    *,
    save_dir: Path,
    prompt: str = "",
    scale: int = 2,
    manager=None,
    on_progress: Optional[ProgressCb] = None,
    release: bool = True,
) -> PhotoResult:
    """Run a wedding photo preset over the uploaded image, reusing Image Studio's
    recipes. `restore` chains facerestore -> upscale (a within-tab engine swap);
    the others are a single pass. `prompt` is required for `replacebg`; `scale`
    (2/4) applies to `enhance`. Returns a `PhotoResult`."""
    preset = resolve_preset(preset_id)
    manager = manager or model_manager.get_manager()
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    progress = on_progress or _noop_progress
    scale = 4 if int(scale) == 4 else 2

    data, mime, size = decode_image(image_data_url)
    from backend import session

    ext = _EXT_FOR_MIME.get(mime, "png")
    input_path = session.get_store().save_upload(PRODUCT_ID, f"wedding_photo_input.{ext}", data)

    recipe = preset["recipe"]
    passes_run: List[str] = []
    base_independent = bool(preset["base_independent"])

    try:
        if recipe == "restore":
            # Two passes: repair faces (GFPGAN) THEN enlarge (Real-ESRGAN). The
            # swap between them is the clean within-tab engine hand-off.
            restored = _run_pass(_facerestore_pass(input_path), save_dir=save_dir,
                                  manager=manager, on_progress=progress, band=(0.1, 0.55))
            mid_path = save_dir / "restored.png"
            mid_path.write_bytes(restored.data)
            passes_run.append("facerestore")
            result = _run_pass(_upscale_pass(mid_path, restored_size(restored, size), scale),
                               save_dir=save_dir, manager=manager, on_progress=progress, band=(0.55, 1.0))
            passes_run.append("upscale")
        elif recipe == "facerestore":
            result = _run_pass(_facerestore_pass(input_path), save_dir=save_dir,
                               manager=manager, on_progress=progress)
            passes_run.append("facerestore")
        elif recipe == "upscale":
            result = _run_pass(_upscale_pass(input_path, size, scale), save_dir=save_dir,
                               manager=manager, on_progress=progress)
            passes_run.append("upscale")
        elif recipe == "removebg":
            result = _run_pass(_removebg_pass(input_path), save_dir=save_dir,
                               manager=manager, on_progress=progress)
            passes_run.append("removebg")
        elif recipe == "replacebg":
            if not (prompt or "").strip():
                raise PhotoToolError("a description of the new background is required for 'replacebg'")
            result = _run_pass(_replacebg_pass(input_path, prompt.strip(), size),
                               save_dir=save_dir, manager=manager, on_progress=progress)
            passes_run.append("replacebg")
        else:  # pragma: no cover - resolve_preset gates the recipe set
            raise PhotoToolError(f"unsupported photo recipe '{recipe}'")
    finally:
        if release:
            released = release_engine(manager=manager)
            log.info("Wedding photo: released engine after '%s' (unloaded=%s)", preset["id"], released)

    out_mime = comfy_driver._guess_image_mime(Path(result.filename))
    if not out_mime.startswith("image/"):
        out_mime = "image/png"
    progress(1.0, "Photo ready")
    log.info(
        "Wedding photo: '%s' done via %s (est peak VRAM %.2fGB)",
        preset["id"], passes_run, manager.estimated_vram_gb(),
    )
    return PhotoResult(
        image=result,
        preset_id=preset["id"],
        passes=passes_run,
        base_independent=base_independent,
        mime=out_mime,
        meta={"preset_name": preset["name"], "est_vram_gb": manager.estimated_vram_gb()},
    )


def restored_size(image: comfy_driver.ComfyImage, fallback: Tuple[int, int]) -> Tuple[int, int]:
    """The pixel size of an intermediate pass's output (so the upscale target is
    computed off the ACTUAL restored image), falling back to the input size."""
    try:
        from PIL import Image

        with Image.open(io.BytesIO(image.data)) as img:
            return img.size
    except Exception:  # noqa: BLE001 - a placeholder that won't reopen -> use the input size
        return fallback
