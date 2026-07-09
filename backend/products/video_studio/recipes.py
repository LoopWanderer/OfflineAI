"""recipes.py -- the Wan2.2 workflow recipes, importable by other modules (Task 7.1).

The three Video Studio generation recipes live in `workflows/` as saved
API-format ComfyUI workflow JSONs. This module is the ONE place that names them
and knows how to inject their parameters, so the recipes are **importable by
other products** without reaching into `service.py`:

  * The Phase-3 Virtual-Staging camera sweep (`image_studio/virtual_staging/
    multiview.py`) and the Phase-6 Storyforge clip button
    (`atelier/storyforge_studio/video.py`) are both Wan **image-to-video** at
    heart -- a still + a prompt -> a short clip. They can import `WAN_I2V_WORKFLOW`
    (+ `i2v_params`) here instead of carrying their own copy, so the canonical
    Wan I2V recipe has a single home (`01_PROJECT_DESIGN.md` §6.2; the Task-7.1
    prompt: "this also serves Phase 3's staging sweep and Storyforge's clip
    button -- keep the recipe importable by those modules"). Those modules keep
    their own thin wrappers (their prompts + working sizes differ), but the
    RECIPE + its injection points now belong here.

The recipes share the same node **titles** across all three sub-modes so a
caller injects by a stable `title:` selector, never a brittle node id:

    title:Positive Prompt   title:Negative Prompt   title:Sampler
    title:Video Combine     title:Source Image (i2v) / Load Input Video (v2v)
    title:Resize Input      title:Wan Image To Video (i2v) /
    title:Empty Wan Latent Video (t2v) / title:Encode Input Frames (v2v)

Node choices + the 16GB offload strategy are documented in `workflows/README.md`.
Sandbox note (`dev_phases/01_SANDBOX_WORKFLOW.md`): these JSONs are blind-authored
from the ComfyUI-GGUF / native-Wan / VideoHelperSuite node docs and reconciled on
the real ComfyUI build in Phase 8 (`docs/DEFERRED_VERIFICATION.md`). The mock
ComfyUI driver validates them (parse, injection targets resolve, model files in
the manifest) so the plumbing is proven here without a GPU.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from backend import config

WORKFLOWS_DIR = Path(__file__).resolve().parent / "workflows"

# The three recipe paths, keyed by sub-mode. Importable by name so other modules
# reference the canonical file, not a hand-built path string.
WAN_T2V_WORKFLOW = WORKFLOWS_DIR / "wan_t2v.json"
WAN_I2V_WORKFLOW = WORKFLOWS_DIR / "wan_i2v.json"
WAN_V2V_WORKFLOW = WORKFLOWS_DIR / "wan_v2v.json"

WORKFLOW_BY_MODE: Dict[str, Path] = {
    "t2v": WAN_T2V_WORKFLOW,
    "i2v": WAN_I2V_WORKFLOW,
    "v2v": WAN_V2V_WORKFLOW,
}


def workflow_path(mode: str) -> Path:
    """The recipe path for a sub-mode ('t2v' | 'i2v' | 'v2v'). Raises KeyError
    for an unknown mode (the service validates the mode before calling)."""
    return WORKFLOW_BY_MODE[mode]


# ---------------------------------------------------------------------------
# Parameter builders -- inject text/size/length/sampler by stable title
# ---------------------------------------------------------------------------
# Each returns the `params` dict `comfy_driver.run_workflow` accepts
# ({"title:<node>": {field: value}}). The service (and any importing module)
# adds the input image/clip via `run_workflow(input_images=...)` or a manual
# upload; these builders own only the scalar injections.


def _sampler_params(*, seed: int, steps: int, denoise: Optional[float]) -> Dict[str, dict]:
    sampler: Dict[str, object] = {
        "seed": int(seed),
        "steps": int(steps),
        "cfg": float(config.VIDEO_STUDIO_CFG),
        "sampler_name": config.VIDEO_STUDIO_SAMPLER,
        "scheduler": config.VIDEO_STUDIO_SCHEDULER,
    }
    if denoise is not None:
        sampler["denoise"] = float(denoise)
    return {"title:Sampler": sampler}


def t2v_params(
    *, positive: str, negative: str, width: int, height: int, length: int,
    steps: int, seed: int, fps: Optional[int] = None,
) -> Dict[str, dict]:
    """Inject a text-to-video render (no input image -- an empty Wan latent)."""
    fps = config.VIDEO_STUDIO_FPS if fps is None else int(fps)
    params: Dict[str, dict] = {
        "title:Positive Prompt": {"text": positive},
        "title:Negative Prompt": {"text": negative},
        "title:Empty Wan Latent Video": {
            "width": int(width), "height": int(height), "length": int(length),
        },
        "title:Video Combine": {"frame_rate": int(fps)},
    }
    params.update(_sampler_params(seed=seed, steps=steps, denoise=1.0))
    return params


def i2v_params(
    *, positive: str, negative: str, width: int, height: int, length: int,
    steps: int, seed: int, fps: Optional[int] = None,
) -> Dict[str, dict]:
    """Inject an image-to-video render (the shared recipe the staging sweep +
    Storyforge clip also drive). The caller uploads the still into
    `title:Source Image` via `run_workflow(input_images=...)`."""
    fps = config.VIDEO_STUDIO_FPS if fps is None else int(fps)
    params: Dict[str, dict] = {
        "title:Positive Prompt": {"text": positive},
        "title:Negative Prompt": {"text": negative},
        "title:Resize Input": {"width": int(width), "height": int(height)},
        "title:Wan Image To Video": {
            "width": int(width), "height": int(height), "length": int(length),
        },
        "title:Video Combine": {"frame_rate": int(fps)},
    }
    params.update(_sampler_params(seed=seed, steps=steps, denoise=1.0))
    return params


def v2v_params(
    *, positive: str, negative: str, width: int, height: int, length: int,
    steps: int, seed: int, denoise: float, fps: Optional[int] = None,
) -> Dict[str, dict]:
    """Inject a video-to-video render with a BOUNDED denoise (so the input
    clip's motion + composition survive). The caller uploads the input clip into
    `title:Load Input Video`'s `video` widget (a manual upload, not the
    `image`-widget `input_images` path -- see the service)."""
    fps = config.VIDEO_STUDIO_FPS if fps is None else int(fps)
    params: Dict[str, dict] = {
        "title:Positive Prompt": {"text": positive},
        "title:Negative Prompt": {"text": negative},
        "title:Resize Input": {"width": int(width), "height": int(height)},
        "title:Load Input Video": {"force_rate": int(fps), "frame_load_cap": int(length)},
        "title:Video Combine": {"frame_rate": int(fps)},
    }
    params.update(_sampler_params(seed=seed, steps=steps, denoise=denoise))
    return params
