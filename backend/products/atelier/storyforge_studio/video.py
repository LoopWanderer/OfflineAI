"""video.py -- the OPTIONAL short Wan2.2 clip from a chosen illustration (Task 6.4).

`01_PROJECT_DESIGN.md` §7.2 item 6 (5): "optional: a short Wan2.2 clip from a
chosen illustration (capability-gated like Phase 3's sweep)". This mirrors the
Virtual Staging camera sweep (`image_studio/virtual_staging/multiview.py`) beat
for beat, so the two read alike and share the SAME capability gate + Flux<->Wan
load-swap:

  * **Capability gate** -- the button is offered only when the clip is available:
    mock mode -> available (a representative animation renders in the sandbox so
    the whole flow + the Flux<->Wan swap are demonstrable); real mode ->
    available only if enabled AND the Wan2.2 diffusion GGUF is present (Phase 7
    setup). Missing -> cleanly gated with an honest "lands with Phase 7" reason.
  * **Flux <-> Wan load-swap** -- Wan (~13GB) cannot co-reside with the Flux base,
    so the service unloads whatever Storyforge had resident before acquiring the
    `video` key; only ONE base is ever resident (§7.1).
  * **Mock clip** -- a genuinely-viewable gentle pan+zoom "Ken Burns" animation
    of the ACTUAL chosen illustration (Pillow), written as an animated WebP (GIF
    fallback) -- NOT a labelled placeholder. So the clip player + the swap are
    demonstrable in the sandbox; real Wan2.2 image-to-video is Phase 7/8.

Reuses the shared `video` MODEL_TABLE row + the sweep's WAN-present filename, so
there is no new heavy-model integration (Task 6.4 is orchestration).
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from backend import comfy_driver, config, model_manager

log = logging.getLogger("offline_ai.atelier.storyforge.video")

PRODUCT_ID = config.STORYFORGE_PRODUCT_ID
WORKFLOWS_DIR = Path(__file__).resolve().parent / "workflows"
ANIMATE_WORKFLOW = WORKFLOWS_DIR / "animate.json"

ProgressFn = Callable[[comfy_driver.ProgressEvent], None]


class VideoError(RuntimeError):
    """Base class for everything this module raises."""


class VideoUnavailableError(VideoError):
    """The clip was requested but is not available (the capability gate) -- the
    service maps it to a clean 409."""


# ---------------------------------------------------------------------------
# Capability gate (mirrors multiview.sweep_capability)
# ---------------------------------------------------------------------------


def wan_model_present() -> bool:
    """True iff the Wan2.2 diffusion GGUF is installed under the shared video
    GGUF cache (Phase 7 setup). The real-mode half of the capability gate --
    reuses the SAME filename the staging sweep probes for."""
    return (config.WAN22_VIDEO_GGUF_DIR / config.IMAGE_STUDIO_SWEEP_WAN_UNET).is_file()


def video_capability() -> Dict[str, Any]:
    """Whether the "animate this page" button should be OFFERED, and why -- the
    gate that lets the feature degrade gracefully until Phase 7 installs Wan2.2
    (identical shape to `multiview.sweep_capability`)."""
    mode = config.component_mode("comfy")
    if not config.STORYFORGE_VIDEO_ENABLED:
        return {"available": False, "installed": wan_model_present(), "mode": mode,
                "reason": "The short animated clip is disabled by configuration."}
    if mode == "mock":
        return {
            "available": True, "installed": False, "mode": "mock",
            "reason": "Sandbox preview — a representative animated clip renders "
                      "here; the real Wan2.2 clip lands with Phase 7 (Video Studio).",
        }
    if not wan_model_present():
        return {
            "available": False, "installed": False, "mode": "real",
            "reason": "Wan2.2 TI2V-5B isn’t installed yet — the animated clip "
                      "lands with the Phase 7 (Video Studio) setup.",
        }
    return {"available": True, "installed": True, "mode": "real",
            "reason": "Wan2.2 TI2V-5B ready."}


def clip_vram_gb() -> float:
    """Estimated peak VRAM while the clip renders -- the shared `video` row."""
    spec = config.MODEL_TABLE.get(config.STORYFORGE_VIDEO_KEY)
    return float(getattr(spec, "vram_gb", 13.0)) if spec else 13.0


@dataclass
class ClipResult:
    """The rendered clip + the evidence the service records."""

    clip: comfy_driver.ComfyImage
    mime: str
    seconds: float
    fps: int
    frames: int
    mode: str
    est_peak_vram_gb: float


def clip_mime(filename: str) -> str:
    """The MIME type for a clip by extension -- so the frontend renders a
    `<video>` (mp4/webm) or an `<img>` (animated webp/gif). Real Wan produces
    mp4; the sandbox mock produces animated webp/gif."""
    ext = Path(filename).suffix.lower()
    return {
        ".mp4": "video/mp4",
        ".webm": "video/webm",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }.get(ext, "video/mp4")


# ---------------------------------------------------------------------------
# Engine acquisition (Flux/VLM -> Wan load-swap)
# ---------------------------------------------------------------------------


def acquire_wan(*, manager=None, product_id: Optional[str] = None) -> dict:
    """Swap the Model Manager to the Wan base under Storyforge's product-scope,
    unloading any resident SIBLING (a Flux base, the VLM, or the TTS engine)
    first so Wan (~13GB) never co-resides (§7.1). Registers nothing new -- `video`
    is a ComfyUI-engine MODEL_TABLE row like the Flux bases."""
    manager = manager or model_manager.get_manager()
    product_id = product_id or PRODUCT_ID
    status = manager.status()
    loaded = set(status["loaded_models"])
    resident_others = loaded & (set(config.STORYFORGE_ENGINE_KEYS) - {config.STORYFORGE_VIDEO_KEY})
    if status["active_product"] == product_id and resident_others:
        log.info(
            "Storyforge: swapping to Wan -- unloading %s before loading '%s' "
            "(Flux<->Wan load-swap, §7.1)",
            sorted(resident_others), config.STORYFORGE_VIDEO_KEY,
        )
        manager.unload_product(product_id)
    return manager.acquire(product_id, [config.STORYFORGE_VIDEO_KEY])


# ---------------------------------------------------------------------------
# Render (real via Wan recipe / mock via a Pillow Ken-Burns animation)
# ---------------------------------------------------------------------------


def _clip_shape() -> tuple:
    seconds = float(config.STORYFORGE_VIDEO_SECONDS)
    fps = int(config.STORYFORGE_VIDEO_FPS)
    return seconds, fps


def _animate_params(working: int, frames: int) -> Dict[str, dict]:
    return {
        "title:Positive Prompt": {"text": config.STORYFORGE_VIDEO_PROMPT},
        "title:Negative Prompt": {"text": config.STORYFORGE_VIDEO_NEGATIVE_PROMPT},
        "title:Resize Input": {"width": working, "height": working},
        "title:Wan Image To Video": {"width": working, "height": working, "length": frames},
        "title:Sampler": {"steps": int(config.STORYFORGE_VIDEO_STEPS)},
        "title:Video Combine": {"frame_rate": int(config.STORYFORGE_VIDEO_FPS)},
    }


def _real_clip(
    image_path: Path, *, working: int, frames: int, save_dir: Path,
    on_progress: Optional[ProgressFn],
) -> comfy_driver.ComfyImage:  # pragma: no cover - real path, Phase 7/8
    """REAL path (Phase 7/8): run the Wan2.2 image-to-video recipe. The service
    has already swapped the Model Manager to the Wan base (unloading Flux first).
    The real client's video-output fetch + exact Wan node names are Phase-7/8
    reconciliation items (docs/DEFERRED_VERIFICATION.md)."""
    images = comfy_driver.run_workflow(
        ANIMATE_WORKFLOW,
        _animate_params(working, frames),
        input_images={"title:Source Image": image_path},
        on_progress=on_progress,
        save_dir=save_dir,
        workflow_name="storyforge_animate",
    )
    if not images:
        raise comfy_driver.ComfyExecutionError(
            "storyforge animate: the Wan2.2 recipe produced no clip"
        )
    return images[0]


def _mock_clip(image_path: Path, *, frames: int, seconds: float, out_path: Path) -> comfy_driver.ComfyImage:
    """MOCK path: a genuinely-viewable gentle pan+zoom animation of the ACTUAL
    chosen illustration (Pillow), written as an animated WebP (GIF fallback) --
    NOT a placeholder. Real Wan2.2 render is Phase 7/8."""
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(image_path) as opened:
            still = opened.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise VideoError(f"could not read the illustration ({exc})") from exc

    edge = 384
    scale = min(1.0, edge / float(max(still.size) or 1))
    if scale < 1.0:
        still = still.resize(
            (max(16, int(still.width * scale)), max(16, int(still.height * scale))),
            Image.LANCZOS,
        )
    w, h = still.size
    n = max(2, frames)
    frame_imgs: List["Image.Image"] = []
    for i in range(n):
        t = i / (n - 1)  # 0..1
        # A slight steady zoom-in with a gentle pan -- the honest "coming to
        # life" beat, not a fly-through.
        zoom = 1.0 + 0.10 * t
        cw, ch = int(w / zoom), int(h / zoom)
        max_dx = w - cw
        left = int(max_dx * (0.5 + 0.25 * (t - 0.5)))
        left = max(0, min(max_dx, left))
        top = (h - ch) // 2
        frame = still.crop((left, top, left + cw, top + ch)).resize((w, h), Image.LANCZOS)
        frame_imgs.append(frame)

    duration_ms = max(1, int(round(1000.0 * seconds / n)))
    filename = "storyforge_clip.webp"
    buffer = io.BytesIO()
    try:
        frame_imgs[0].save(
            buffer, format="WEBP", save_all=True, append_images=frame_imgs[1:],
            duration=duration_ms, loop=0, method=4, quality=80,
        )
        mime = "image/webp"
    except Exception:  # noqa: BLE001 - some Pillow builds lack animated WebP; GIF fallback
        log.info("[mock storyforge clip] animated WebP unavailable -- GIF fallback")
        buffer = io.BytesIO()
        frame_imgs[0].save(
            buffer, format="GIF", save_all=True, append_images=frame_imgs[1:],
            duration=duration_ms, loop=0, disposal=2,
        )
        filename = "storyforge_clip.gif"
        mime = "image/gif"
    data = buffer.getvalue()
    out_path = out_path.with_name(filename)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(data)
    log.info("[mock storyforge clip] %d-frame pan/zoom -> %s (%d bytes, %s)",
             n, out_path.name, len(data), mime)
    return comfy_driver.ComfyImage(
        filename=filename, data=data, path=out_path,
        meta={"workflow": "animate", "mode": "mock", "kind": "clip", "mime": mime,
              "representative": True, "frames": n},
    )


def run_clip(
    *,
    image_path: Path,
    save_dir: Path,
    on_progress: Optional[ProgressFn] = None,
    on_phase: Optional[Callable[[str], None]] = None,
) -> ClipResult:
    """Render the optional short clip from a chosen illustration. Dispatches real
    (`animate.json` via the ComfyUI driver -- the service has already swapped to
    the Wan base) vs mock (a representative animated-WebP pan/zoom). Raises
    `VideoUnavailableError` if the clip is not available (the capability gate)."""
    cap = video_capability()
    if not cap.get("available"):
        raise VideoUnavailableError(str(cap.get("reason", "The animated clip is unavailable.")))

    from PIL import Image, UnidentifiedImageError

    mode = config.component_mode("comfy")
    seconds, fps = _clip_shape()
    if mode == "mock":
        frames = max(2, min(24, int(round(seconds * 6))))  # light: ~6fps preview
    else:
        frames = max(2, int(round(seconds * fps)))
    if on_phase:
        on_phase(f"Rendering a ~{seconds:.0f}s animated clip (Wan2.2 TI2V-5B)…")

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    if mode == "mock":
        clip = _mock_clip(image_path, frames=frames, seconds=seconds,
                          out_path=save_dir / "storyforge_clip.webp")
    else:  # pragma: no cover - real path, Phase 7/8
        try:
            with Image.open(image_path) as opened:
                _ = opened.size
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise VideoError(f"could not read the illustration ({exc})") from exc
        working = int(config.STORYFORGE_VIDEO_EDGE)
        clip = _real_clip(image_path, working=working, frames=frames,
                          save_dir=save_dir, on_progress=on_progress)
    mime = str((clip.meta or {}).get("mime") or clip_mime(clip.filename))
    log.info("storyforge clip: done -- %s clip (%s, ~%.0fs @ %dfps, %d frames), est "
             "peak VRAM %.2fGB", mode, mime, seconds, fps, frames, clip_vram_gb())
    return ClipResult(
        clip=clip, mime=mime, seconds=seconds, fps=fps, frames=frames,
        mode=mode, est_peak_vram_gb=clip_vram_gb(),
    )
