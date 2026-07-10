"""service.py -- Video Studio generation API (Task 7.1: Wan2.2 T2V / I2V / V2V).

`01_PROJECT_DESIGN.md` §6 (Video Studio -- "heaviest workload, most constrained
on 16GB"), `02_DEVELOPMENT_PLAN.md` Phase 7. The core generation product on
Wan2.2 TI2V-5B GGUF Q8 through the shared Phase-2 ComfyUI driver:

  POST /api/video_studio/generate          prompt/image/clip -> a pollable job
  GET  /api/video_studio/job/{id}          poll step progress + ETA + the clip
  GET  /api/video_studio/caps              hard caps + the expectation copy
  GET  /api/video_studio/capability        is generation available? (button gate)
  GET  /api/video_studio/result/{id}/{f}   download the rendered clip (mp4/webp)

Four things this task asks for, all here:

 1. **Three GGUF-Q8 recipes** -- `workflows/wan_{t2v,i2v,v2v}.json`, driven via
    `recipes.py` (which is importable by the Phase-3 staging sweep + the
    Storyforge clip button -- the wan_i2v recipe is the canonical Wan
    image-to-video). Node choices + the 16GB offload strategy: `workflows/
    README.md`.
 2. **HARD caps from config** -- max duration (~5s), max long edge (<=720p), fps
    (24), clamped on every request; the UI shows them plus the expectation line
    "Short, lower-resolution clips -- a render takes several minutes on this
    hardware."
 3. **A long pollable job with step progress + ETA** -- `jobs.VideoJob`
    (`jobs.py`), run in a worker thread; Wan registers with the Model Manager as
    **EXCLUSIVE** -- acquiring it unloads EVERYTHING else first and blocks any
    other product from loading while it is resident.
 4. **A result player + mp4 download** -- the clip is embedded as a data-URL for
    the inline `<video>`/`<img>` player AND written to the session temp dir for
    the guarded download route (real Wan emits mp4; the sandbox mock an animated
    WebP/GIF).

Sandbox note (`dev_phases/01_SANDBOX_WORKFLOW.md`): the Model Manager, the
job/ETA pipeline, the caps clamping, the exclusivity, the clip player + download
all run FOR REAL here; only the Wan render itself is mocked (a representative
Pillow clip via `render.py`). Every GPU/weights/quality check is a
`docs/DEFERRED_VERIFICATION.md` row.
"""

from __future__ import annotations

import base64
import binascii
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend import comfy_driver, config, idle_policy, model_manager, session, vlm
from backend.products.video_studio import jobs, recipes, render

log = logging.getLogger("offline_ai.video_studio.service")

router = APIRouter(prefix="/api/video_studio", tags=["video_studio"])

PRODUCT_ID = config.VIDEO_STUDIO_PRODUCT_ID
VIDEO_KEY = config.VIDEO_STUDIO_MODEL_KEY
WORKFLOWS_DIR = Path(__file__).resolve().parent / "workflows"

# Idle-policy feature name. Generation is service-style: Wan loads on submit and
# unloads on leaving Video Studio / after the ~5-min service idle window. Because
# the acquire is EXCLUSIVE, the idle/leave unload is also what releases the GPU
# lock so another product can load again.
GENERATE_FEATURE = "generate"
# Style mode (Task 7.4) is the SAME exclusive Wan base driven through the V2V
# recipe -- its own idle feature name, but it holds the identical exclusive GPU
# lock as generation (leaving the page / the idle window releases it).
STYLE_FEATURE = "style"

_DATA_URL_RE = re.compile(r"^data:(?P<mime>[\w/.+-]+);base64,(?P<b64>.+)$", re.DOTALL)

# Accept an input CLIP (v2v) as any of these -- the sandbox mock produces
# animated webp/gif; real Wan input clips are mp4/webm.
_CLIP_MIME_EXT = {
    "video/mp4": ".mp4", "video/webm": ".webm", "video/quicktime": ".mov",
    "image/gif": ".gif", "image/webp": ".webp", "image/apng": ".png",
}


# ===========================================================================
# Capability gate (mirrors multiview.sweep_capability / storyforge video)
# ===========================================================================


def wan_model_present() -> bool:
    """True iff the Wan2.2 diffusion GGUF is installed under the shared video
    GGUF cache (Phase 7 setup) -- the real-mode half of the capability gate,
    reusing the SAME file the staging sweep + Storyforge clip probe for."""
    return (config.WAN22_VIDEO_GGUF_DIR / config.VIDEO_STUDIO_WAN_UNET).is_file()


def generation_capability() -> Dict[str, Any]:
    """Whether generation is OFFERED, and why -- so the product degrades
    gracefully until Phase 7 installs Wan2.2 (identical shape to the sweep /
    Storyforge gates)."""
    mode = config.component_mode("comfy")
    if not config.VIDEO_STUDIO_ENABLED:
        return {"available": False, "installed": wan_model_present(), "mode": mode,
                "reason": "Video generation is disabled by configuration."}
    if mode == "mock":
        return {
            "available": True, "installed": False, "mode": "mock",
            "reason": "Sandbox preview — a representative clip renders here; the "
                      "real Wan2.2 render lands on the production GPU (Phase 7/8).",
        }
    if not wan_model_present():
        return {
            "available": False, "installed": False, "mode": "real",
            "reason": "Wan2.2 TI2V-5B isn’t installed yet — video generation "
                      "lands with the Phase 7 (Video Studio) setup.",
        }
    return {"available": True, "installed": True, "mode": "real",
            "reason": "Wan2.2 TI2V-5B ready."}


def caps() -> Dict[str, Any]:
    """The HARD caps + the honest expectation copy the UI shows in every mode.
    ONE server-side source of truth (Task 7.1 item 2)."""
    est = config.video_studio_est_peak_vram_gb()
    return {
        "max_seconds": config.VIDEO_STUDIO_MAX_SECONDS,
        "default_seconds": config.VIDEO_STUDIO_DEFAULT_SECONDS,
        "fps": config.VIDEO_STUDIO_FPS,
        "max_edge": config.VIDEO_STUDIO_MAX_EDGE,
        "default_edge": config.VIDEO_STUDIO_DEFAULT_EDGE,
        "min_edge": config.VIDEO_STUDIO_MIN_EDGE,
        "max_frames": config.video_studio_frame_count(config.VIDEO_STUDIO_MAX_SECONDS),
        "v2v_denoise": {
            "default": config.VIDEO_STUDIO_V2V_DENOISE_DEFAULT,
            "min": config.VIDEO_STUDIO_V2V_DENOISE_MIN,
            "max": config.VIDEO_STUDIO_V2V_DENOISE_MAX,
        },
        "expectation": config.VIDEO_STUDIO_EXPECTATION,
        "base": "Wan2.2 TI2V-5B (GGUF Q8)",
        "exclusive": config.VIDEO_STUDIO_EXCLUSIVE,
        "est_peak_vram_gb": est,
        "vram_budget_gb": 16.0,
        "vram_margin_gb": round(16.0 - est, 2),
        "modes": list(config.VIDEO_STUDIO_WORKFLOWS),
    }


# ===========================================================================
# Input decoding (pure Python + Pillow / base64; no engine)
# ===========================================================================


def _decode_image(data_url: str, *, field: str = "image") -> bytes:
    """Decode a base64 `data:image/...` URL to bytes, validating it is a real
    image (a clean 422 on a malformed upload -- the same contract Image Studio
    uses)."""
    try:
        data, _mime = vlm.data_url_to_image_bytes(data_url)
    except vlm.MemoryGuardError as exc:
        raise HTTPException(status_code=422, detail=f"{field}: {exc}") from exc
    from PIL import Image, UnidentifiedImageError

    import io as _io

    try:
        with Image.open(_io.BytesIO(data)) as img:
            img.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=422, detail=f"{field}: could not decode image data ({exc})"
        ) from exc
    return data


def _decode_clip(data_url: str, *, field: str = "clip") -> Tuple[bytes, str]:
    """Decode a base64 `data:` URL for an input CLIP (v2v) -- accepts video/* and
    animated image/* (the sandbox mock's own webp/gif). Returns (bytes, ext).
    Enforces a size cap so a huge upload can't exhaust memory."""
    match = _DATA_URL_RE.match(data_url or "")
    if match is None:
        raise HTTPException(
            status_code=422,
            detail=f"{field}: must be a base64 'data:<mime>;base64,...' URL",
        )
    mime = match.group("mime").lower()
    ext = _CLIP_MIME_EXT.get(mime)
    if ext is None:
        raise HTTPException(
            status_code=422,
            detail=f"{field}: unsupported clip type '{mime}' (accepted: "
                   f"{', '.join(sorted(_CLIP_MIME_EXT))})",
        )
    try:
        data = base64.b64decode(match.group("b64"))
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"{field}: invalid base64 ({exc})") from exc
    max_bytes = config.VIDEO_STUDIO_MAX_UPLOAD_MB * 1024 * 1024
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=422,
            detail=f"{field}: clip is {len(data) // (1024 * 1024)}MB — the cap is "
                   f"{config.VIDEO_STUDIO_MAX_UPLOAD_MB}MB (keep V2V inputs short)",
        )
    return data, ext


# ===========================================================================
# Wire shapes + the job poll
# ===========================================================================


class GenerateRequest(BaseModel):
    """`mode` picks the sub-flow: `t2v` (prompt only), `i2v` (image + prompt --
    the `image` data URL), `v2v` (short input clip + prompt -- the `clip` data
    URL, bounded `denoise`). `seconds`/`edge`/`steps`/`seed` are clamped to the
    hard caps server-side; a client cannot exceed them."""

    mode: Literal["t2v", "i2v", "v2v"] = "t2v"
    prompt: str = ""
    negative_prompt: Optional[str] = None
    image: Optional[str] = None  # i2v input (base64 data URL)
    clip: Optional[str] = None   # v2v input (base64 data URL)
    seconds: Optional[float] = None
    edge: Optional[int] = None
    steps: Optional[int] = None
    seed: Optional[int] = None
    denoise: Optional[float] = None  # v2v strength (bounded)


class ClipOut(BaseModel):
    filename: str
    mime: str
    data_url: str
    seconds: float
    fps: int
    frames: int
    download_url: str
    download_name: str


class JobResponse(BaseModel):
    id: str
    product_id: str
    mode: str
    status: str
    progress: float
    step: int
    total_steps: int
    phase: str
    eta_seconds: Optional[float]
    elapsed_seconds: Optional[float]
    clips: List[ClipOut]
    error: str
    meta: Dict[str, Any]


def _job_key(job_id: str) -> str:
    """Session-results key one Video Studio job is stored under -- wiped with the
    product's session on page exit (mirrors Image Studio's `_job_key`)."""
    return f"video_studio_job:{job_id}"


def _to_response(job: jobs.VideoJob) -> JobResponse:
    return JobResponse(**job.to_public())


@router.get("/job/{job_id}", response_model=JobResponse)
def get_job(job_id: str) -> JobResponse:
    """Poll one job's live step progress + ETA + result clip. 404s once the
    session is wiped (leaving Video Studio) or after a restart (in-memory only)."""
    job = session.get_store().get_result(PRODUCT_ID, _job_key(job_id))
    if not isinstance(job, jobs.VideoJob):
        raise HTTPException(
            status_code=404,
            detail=f"unknown or expired video job '{job_id}' (jobs are wiped on "
                   f"leaving Video Studio)",
        )
    return _to_response(job)


@router.get("/caps")
def get_caps() -> Dict[str, Any]:
    """The hard caps + the expectation copy + capability (the UI shows the caps
    and the honest render-time expectation in every mode)."""
    return {"caps": caps(), "capability": generation_capability()}


@router.get("/capability")
def get_capability() -> Dict[str, Any]:
    """Is generation offered, and why (button gate; degrades gracefully until
    Wan2.2 is installed in Phase 7)."""
    return generation_capability()


# ===========================================================================
# Exclusive acquisition -- Wan unloads EVERYTHING else first (Task 7.1 item 3)
# ===========================================================================


def acquire_wan_exclusive(
    *, manager: Optional[model_manager.ModelManager] = None
) -> Dict[str, Any]:
    """Acquire the Wan base EXCLUSIVELY for Video Studio: the Model Manager
    unloads everything else first (one-product-at-a-time), then takes the
    exclusive GPU lock so NO other product can load while Wan is resident (§6.1
    "Wan runs alone"). Returns the swap evidence recorded on the job meta.

    If Video Studio itself already holds a resident sibling under this product
    (e.g. the base-independent `video_faceswap` tool left warm by a prior Task-7.2
    swap), it is unloaded first so Wan really does run ALONE -- a same-product
    acquire would otherwise co-load Wan next to the sibling and break the
    "one Wan in VRAM" guarantee."""
    manager = manager or model_manager.get_manager()
    status0 = manager.status()
    before = list(status0["loaded_models"])
    others = [k for k in before if k != VIDEO_KEY]
    # A DIFFERENT product's models are unloaded by the acquire below
    # (one-product-at-a-time). A SAME-product sibling (Video Studio's own
    # base-independent face-swap tool) is not, so free everything first.
    if status0["active_product"] == PRODUCT_ID and others:
        log.info(
            "video_studio: freeing Video Studio's warm sibling(s) %s so Wan runs "
            "alone", others,
        )
        manager.release_all()
    log.info(
        "video_studio: acquiring Wan '%s' EXCLUSIVELY — unloading everything "
        "else first (%s)", VIDEO_KEY, others or "nothing resident",
    )
    status = manager.acquire(
        PRODUCT_ID, [VIDEO_KEY], exclusive=config.VIDEO_STUDIO_EXCLUSIVE
    )
    return {
        "before": before,
        "unloaded_others": others,
        "loaded": VIDEO_KEY,
        "exclusive": config.VIDEO_STUDIO_EXCLUSIVE,
        "exclusive_holder": manager.exclusive_product(),
        "after": list(status["loaded_models"]),
        "est_vram_gb": status["estimated_vram_gb"],
    }


# ===========================================================================
# Generate -- the pollable render job
# ===========================================================================


def _results_dir(job_id: str) -> Path:
    directory = session.get_store().temp_dir(PRODUCT_ID) / "results" / job_id
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _touch_idle(feature: str = GENERATE_FEATURE) -> None:
    """Re-touch the service idle window so a slow multi-minute render can't have
    the ~5-min window expire out from under it. `feature` is the idle-policy
    feature the job registered (`generate` for T2V/I2V/V2V, `style` for the
    Task-7.4 restyle -- both hold the same exclusive Wan lock)."""
    idle_policy.get_policy().touch(PRODUCT_ID, feature=feature)


def _apply_progress(job: jobs.VideoJob, event: comfy_driver.ProgressEvent) -> None:
    """Map a ComfyUI execution event onto the job's step progress + ETA."""
    if event.type == "start":
        job.mark_running(phase="Sampling…")
        job.begin_timing()
    elif event.type == "progress" and event.max:
        job.step_progress(event.value, event.max, phase=f"Sampling… step {event.value}/{event.max}")
    elif event.type == "executed":
        job.update(phase="Decoding & assembling the clip…")


def _clip_result(
    clip: render.ClipRender, *, job_id: str, download_mode: Optional[str] = None
) -> jobs.ClipResult:
    """Wrap a rendered clip into the poll-facing result: a base64 data-URL for
    the inline player + a guarded download URL for the on-disk file.
    `download_mode` overrides the download filename tag (Style mode renders
    through the V2V recipe but downloads as `video_style_clip`)."""
    data_url = vlm.image_bytes_to_data_url(clip.data, clip.mime)
    download_url = f"/api/video_studio/result/{job_id}/{clip.filename}"
    ext = Path(clip.filename).suffix or ".webp"
    tag = download_mode or clip.mode
    return jobs.ClipResult(
        filename=clip.filename, mime=clip.mime, data_url=data_url,
        seconds=clip.seconds, fps=clip.fps, frames=clip.frames,
        download_url=download_url, download_name=f"video_{tag}_clip{ext}",
    )


def _run_generate_job(
    job: jobs.VideoJob,
    *,
    mode: str,
    prompt: str,
    negative: str,
    seconds: float,
    edge: int,
    steps: int,
    seed: int,
    denoise: float,
    image_bytes: Optional[bytes],
    clip_bytes: Optional[bytes],
    clip_ext: str,
    style: Optional[Dict[str, Any]] = None,
) -> None:
    """Background worker: acquire Wan EXCLUSIVELY (unload everything else first),
    render the clip (real recipe or mock), and record the peak-VRAM estimate +
    exclusivity evidence on the job meta. Wan is left resident (service-style,
    warm for iterative generation); leaving the page / the idle window releases
    it (and the exclusive lock).

    `style` (Task 7.4): when present, this render IS a Style-mode restyle -- it
    runs through the SAME V2V recipe (`mode="v2v"`) with the preset's composed
    prompt + tuned denoise already baked into `prompt`/`negative`/`denoise`; the
    dict is only for meta + the download/phase label, so Style stays a thin layer
    with no new engine path."""
    label = "style" if style else mode
    feature = STYLE_FEATURE if style else GENERATE_FEATURE
    manager = model_manager.get_manager()
    store = session.get_store()
    save_dir = _results_dir(job.id)

    def on_progress(event: comfy_driver.ProgressEvent) -> None:
        _apply_progress(job, event)
        _touch_idle(feature)

    def on_phase(text: str) -> None:
        job.update(phase=text)
        _touch_idle(feature)

    # -- exclusive acquire: unload EVERYTHING else first ----------------------
    job.mark_running(phase="Unloading everything else, loading Wan2.2 TI2V-5B (~13GB)…")
    try:
        swap = acquire_wan_exclusive(manager=manager)
    except model_manager.ExclusiveGpuLockError as exc:
        job.fail(str(exc))
        return
    except comfy_driver.ComfyError as exc:
        log.warning("video_studio job %s: Wan load failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    est = manager.estimated_vram_gb()
    job.update_meta(
        model_swap=swap, est_vram_gb=est,
        est_peak_vram_gb=config.video_studio_est_peak_vram_gb(),
        vram_margin_gb=round(16.0 - config.video_studio_est_peak_vram_gb(), 2),
        base="Wan2.2 TI2V-5B (GGUF Q8)", exclusive=config.VIDEO_STUDIO_EXCLUSIVE,
        exclusive_holder=manager.exclusive_product(),
        expectation=config.VIDEO_STUDIO_EXPECTATION,
    )
    if style is not None:
        job.update_meta(style=style)
    log.info(
        "video_studio job %s: Wan resident EXCLUSIVELY (holder=%s), everything "
        "else unloaded (%s); est VRAM %.2fGB (peak est %.2fGB, margin %.2fGB < 16GB)",
        job.id, manager.exclusive_product(), swap["unloaded_others"], est,
        config.video_studio_est_peak_vram_gb(),
        16.0 - config.video_studio_est_peak_vram_gb(),
    )

    # Persist the inputs to the session temp dir (i2v image / v2v clip).
    image_path = clip_path = None
    if image_bytes is not None:
        image_path = store.save_upload(PRODUCT_ID, "video_input.png", image_bytes)
    if clip_bytes is not None:
        clip_path = store.save_upload(PRODUCT_ID, f"video_input{clip_ext}", clip_bytes)

    # Seed the total steps so the progress bar has a scale before step 1 lands.
    job.set_total_steps(steps)

    try:
        result = render.render(
            mode=mode, prompt=prompt, negative=negative, seconds=seconds, edge=edge,
            steps=steps, seed=seed, denoise=denoise, fps=config.VIDEO_STUDIO_FPS,
            input_image_path=image_path, input_clip_path=clip_path,
            save_dir=save_dir, on_progress=on_progress, on_phase=on_phase,
        )
    except (render.RenderError, comfy_driver.ComfyError) as exc:
        log.warning("video_studio job %s (%s) failed: %s", job.id, mode, exc)
        job.fail(str(exc))
        return

    clip_result = _clip_result(result, job_id=job.id, download_mode=label)
    job.update_meta(
        clip={"seconds": result.seconds, "fps": result.fps, "frames": result.frames,
              "mode": result.mode, "mime": result.mime,
              "width": result.width, "height": result.height},
        render_mode=config.component_mode("comfy"),
        est_vram_gb=manager.estimated_vram_gb(),
    )
    if style is not None:
        done_phase = (f"Styled clip ready — {style['label']} @ strength "
                      f"{style['strength']:.2f} ({result.mime})")
    else:
        done_phase = f"Clip ready — ~{result.seconds:.0f}s {mode.upper()} ({result.mime})"
    job.complete([clip_result], phase=done_phase)
    log.info(
        "video_studio job %s: %s %s clip (%s, ~%.0fs @ %dfps, %d frames, %dx%d), "
        "est peak VRAM %.2fGB (margin %.2fGB < 16GB)",
        job.id, config.component_mode("comfy"), label, result.mime, result.seconds,
        result.fps, result.frames, result.width, result.height,
        config.video_studio_est_peak_vram_gb(),
        16.0 - config.video_studio_est_peak_vram_gb(),
    )


@router.post("/generate", response_model=JobResponse)
def generate(payload: GenerateRequest) -> JobResponse:
    """Generate a short clip on Wan2.2 TI2V-5B (T2V / I2V / V2V). Validates +
    CLAMPS every parameter to the hard caps, gates on the capability check (409
    if Wan isn't available), then starts a pollable job that acquires Wan
    EXCLUSIVELY (unloading everything else first) and renders. Returns the job
    immediately (a render takes several minutes)."""
    mode = payload.mode
    prompt = (payload.prompt or "").strip()
    # T2V needs a prompt; V2V needs a prompt (the restyle direction); I2V can
    # animate an image with the default motion prompt, so its prompt is optional.
    if not prompt and mode != "i2v":
        raise HTTPException(status_code=422, detail="prompt must not be empty")

    cap = generation_capability()
    if not cap.get("available"):
        raise HTTPException(status_code=409, detail=str(cap.get("reason",
                            "Video generation is unavailable in this environment.")))

    # Decode + validate the per-mode input.
    image_bytes = clip_bytes = None
    clip_ext = ""
    if mode == "i2v":
        if not payload.image:
            raise HTTPException(status_code=422, detail="i2v requires an input image")
        image_bytes = _decode_image(payload.image, field="image")
    elif mode == "v2v":
        if not payload.clip:
            raise HTTPException(status_code=422, detail="v2v requires an input clip")
        clip_bytes, clip_ext = _decode_clip(payload.clip, field="clip")

    # Clamp to the hard caps (server-side; a client cannot exceed them).
    seconds = config.video_studio_seconds(payload.seconds)
    edge = config.video_studio_working_edge(payload.edge)
    steps = max(1, min(config.VIDEO_STUDIO_MAX_STEPS,
                       payload.steps if payload.steps else config.VIDEO_STUDIO_STEPS))
    seed = int(payload.seed) if payload.seed is not None else config.video_studio_default_seed()
    denoise = config.video_studio_v2v_denoise(payload.denoise) if mode == "v2v" else 1.0
    negative = (payload.negative_prompt or config.VIDEO_STUDIO_NEGATIVE_PROMPT).strip()
    positive = prompt or _default_prompt(mode)

    # Service policy: register + touch the idle window. The EXCLUSIVE acquire
    # itself happens inside the worker (it can take real time on hardware).
    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, GENERATE_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=GENERATE_FEATURE)

    est = config.video_studio_est_peak_vram_gb()
    job = jobs.new_job(mode, product_id=PRODUCT_ID, meta={
        "mode": mode, "prompt": positive, "negative_prompt": negative,
        "seconds": seconds, "edge": edge, "steps": steps, "seed": seed,
        "denoise": denoise if mode == "v2v" else None, "fps": config.VIDEO_STUDIO_FPS,
        "frames": config.video_studio_frame_count(seconds), "base": "Wan2.2 TI2V-5B (GGUF Q8)",
        "capability": cap, "exclusive": config.VIDEO_STUDIO_EXCLUSIVE,
        "est_peak_vram_gb": est, "vram_margin_gb": round(16.0 - est, 2),
        "expectation": config.VIDEO_STUDIO_EXPECTATION,
    })
    job.mark_running(phase="Queued — a render takes several minutes on this hardware")
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)
    jobs.run_in_thread(job, lambda: _run_generate_job(
        job, mode=mode, prompt=positive, negative=negative, seconds=seconds, edge=edge,
        steps=steps, seed=seed, denoise=denoise, image_bytes=image_bytes,
        clip_bytes=clip_bytes, clip_ext=clip_ext,
    ))
    log.info("video_studio: started '%s' job %s (~%.0fs @ %dfps, edge %d, steps %d)",
             mode, job.id, seconds, config.VIDEO_STUDIO_FPS, edge, steps)
    return _to_response(job)


def _default_prompt(mode: str) -> str:
    return {
        "t2v": config.VIDEO_STUDIO_T2V_PROMPT,
        "i2v": config.VIDEO_STUDIO_I2V_PROMPT,
        "v2v": config.VIDEO_STUDIO_V2V_PROMPT,
    }.get(mode, config.VIDEO_STUDIO_T2V_PROMPT)


# ===========================================================================
# Style mode (Task 7.4) -- a THIN preset layer over the Task-7.1 V2V recipe
# ===========================================================================
# `01_PROJECT_DESIGN.md` §6.2 ("video style transfer"). Style mode is NOT a new
# pipeline: it is the Wan V2V recipe (`wan_v2v.json`) driven with a STYLE PRESET's
# prompt fragment + a TUNED bounded denoise, plus a subtle<->strong strength
# slider. The preset + strength are resolved to a composed prompt + a denoise
# clamped inside the motion-preserving V2V window (`config.video_studio_style_*`),
# then handed to the SAME exclusive-Wan render path (`_run_generate_job`) as
# generation -- so every guarantee (caps, exclusivity, the job/ETA pipeline, the
# player + download) is inherited, not re-implemented. Real restyle quality is a
# Phase-8 ledger row (docs/DEFERRED_VERIFICATION.md DV-270..).


class StyleRequest(BaseModel):
    """Restyle a short input clip via a style PRESET (base64 `clip` data URL).
    `preset` is a `VIDEO_STUDIO_STYLE_PRESETS` id; `strength` is the normalized
    subtle<->strong slider (0..1, clamped) that positions the denoise inside the
    preset's tuned window. `prompt` is OPTIONAL extra detail folded into the style
    direction. `seconds`/`edge`/`steps`/`seed` are clamped to the same hard caps
    as generation; a client cannot exceed them."""

    clip: str
    preset: str = config.VIDEO_STUDIO_STYLE_DEFAULT_PRESET
    strength: Optional[float] = None
    prompt: Optional[str] = None  # optional extra style detail
    negative_prompt: Optional[str] = None
    seconds: Optional[float] = None
    edge: Optional[int] = None
    steps: Optional[int] = None
    seed: Optional[int] = None


def style_caps() -> Dict[str, Any]:
    """The Style pane's caps: the SAME generation caps (Style runs the exclusive
    Wan base) plus the preset list + the strength-slider shape. ONE server-side
    source of truth."""
    return {
        **caps(),
        "presets": config.video_studio_style_presets_public(),
        "default_preset": config.VIDEO_STUDIO_STYLE_DEFAULT_PRESET,
        "strength": {
            "default": config.VIDEO_STUDIO_STYLE_STRENGTH_DEFAULT,
            "min": 0.0,
            "max": 1.0,
        },
        "expectation": config.VIDEO_STUDIO_STYLE_EXPECTATION,
        "mode": "style",
    }


@router.get("/style/presets")
def get_style_presets() -> Dict[str, Any]:
    """The style presets + caps + capability the Style pane shows (clip upload,
    preset picker, strength). Capability mirrors generation (Style is the same
    exclusive Wan base)."""
    return {"caps": style_caps(), "capability": generation_capability()}


@router.get("/style/caps")
def get_style_caps() -> Dict[str, Any]:
    """Alias of `/style/presets` (caps + presets + capability) for symmetry with
    the other Video Studio modes' `/caps`."""
    return {"caps": style_caps(), "capability": generation_capability()}


def _compose_style_prompt(preset: Dict[str, Any], extra: str) -> str:
    """The composed positive prompt: the preset's style fragment + any optional
    user detail + the motion/composition-preserving clause (the honest V2V
    promise). Deduped, non-empty parts joined."""
    parts: List[str] = [str(preset.get("prompt", "")).strip()]
    extra = (extra or "").strip()
    if extra:
        parts.append(extra)
    parts.append("preserving the original motion and composition, smooth "
                 "consistent frames")
    return ", ".join(p for p in parts if p)


def _compose_style_negative(preset: Dict[str, Any], base: str) -> str:
    """The composed negative: the base V2V negative (or the user's override) +
    the preset's own away-from-the-wrong-look fragment."""
    base = (base or config.VIDEO_STUDIO_NEGATIVE_PROMPT).strip()
    extra = str(preset.get("negative", "")).strip()
    return f"{base}, {extra}" if extra else base


@router.post("/style", response_model=JobResponse)
def style_transfer(payload: StyleRequest) -> JobResponse:
    """Restyle a short clip in a chosen STYLE PRESET at a subtle<->strong
    strength -- a THIN layer over the Task-7.1 V2V recipe. Validates the preset +
    clip, clamps every parameter to the hard caps, maps (preset, strength) -> a
    bounded denoise + a composed prompt, then starts the SAME pollable
    exclusive-Wan job generation uses. Poll it at `/api/video_studio/job/{id}`
    and download at `/api/video_studio/result/{id}/{name}` (shared routes)."""
    cap = generation_capability()
    if not cap.get("available"):
        raise HTTPException(status_code=409, detail=str(cap.get("reason",
                            "Video style transfer is unavailable in this environment.")))

    preset_id = (payload.preset or "").strip()
    preset = config.video_studio_style_preset(preset_id)
    if preset is None:
        raise HTTPException(
            status_code=422,
            detail=f"unknown style preset '{preset_id}' (choose one of: "
                   f"{', '.join(config.VIDEO_STUDIO_STYLE_PRESETS)})",
        )
    if not payload.clip:
        raise HTTPException(status_code=422, detail="style transfer requires an input clip")
    clip_bytes, clip_ext = _decode_clip(payload.clip, field="clip")

    # Clamp to the hard caps (server-side; a client cannot exceed them).
    seconds = config.video_studio_seconds(payload.seconds)
    edge = config.video_studio_working_edge(payload.edge)
    steps = max(1, min(config.VIDEO_STUDIO_MAX_STEPS,
                       payload.steps if payload.steps else config.VIDEO_STUDIO_STEPS))
    seed = int(payload.seed) if payload.seed is not None else config.video_studio_default_seed()

    # (preset, strength) -> a bounded, motion-preserving denoise + composed prompt.
    strength = config.video_studio_style_strength(payload.strength)
    denoise = config.video_studio_style_denoise(preset_id, strength)
    positive = _compose_style_prompt(preset, payload.prompt or "")
    negative = _compose_style_negative(preset, payload.negative_prompt or "")

    style_block: Dict[str, Any] = {
        "preset": preset_id,
        "label": preset["label"],
        "description": preset.get("description", ""),
        "strength": strength,
        "denoise": denoise,
        "denoise_window": [
            config.video_studio_v2v_denoise(preset.get("denoise_lo", config.VIDEO_STUDIO_V2V_DENOISE_MIN)),
            config.video_studio_v2v_denoise(preset.get("denoise_hi", config.VIDEO_STUDIO_V2V_DENOISE_MAX)),
        ],
        "prompt_fragment": preset.get("prompt", ""),
        "extra_prompt": (payload.prompt or "").strip(),
        "composed_prompt": positive,
    }

    # Service policy: register + touch the idle window. The EXCLUSIVE acquire
    # itself happens inside the worker (it can take real time on hardware).
    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, STYLE_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=STYLE_FEATURE)

    est = config.video_studio_est_peak_vram_gb()
    job = jobs.new_job("style", product_id=PRODUCT_ID, meta={
        "mode": "style", "prompt": positive, "negative_prompt": negative,
        "seconds": seconds, "edge": edge, "steps": steps, "seed": seed,
        "denoise": denoise, "fps": config.VIDEO_STUDIO_FPS,
        "frames": config.video_studio_frame_count(seconds), "base": "Wan2.2 TI2V-5B (GGUF Q8)",
        "style": style_block, "capability": cap, "exclusive": config.VIDEO_STUDIO_EXCLUSIVE,
        "est_peak_vram_gb": est, "vram_margin_gb": round(16.0 - est, 2),
        "expectation": config.VIDEO_STUDIO_STYLE_EXPECTATION,
    })
    job.mark_running(phase=f"Queued — restyling as {preset['label']} (a render takes "
                           f"several minutes on this hardware)")
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)
    # Style renders through the V2V recipe: same exclusive-Wan path, preset prompt
    # + tuned denoise baked in, `style` carried only for meta + the download label.
    jobs.run_in_thread(job, lambda: _run_generate_job(
        job, mode="v2v", prompt=positive, negative=negative, seconds=seconds, edge=edge,
        steps=steps, seed=seed, denoise=denoise, image_bytes=None,
        clip_bytes=clip_bytes, clip_ext=clip_ext, style=style_block,
    ))
    log.info(
        "video_studio: started 'style' job %s (preset=%s, strength=%.2f -> denoise "
        "%.3f, ~%.0fs @ %dfps, edge %d, steps %d)", job.id, preset_id, strength,
        denoise, seconds, config.VIDEO_STUDIO_FPS, edge, steps,
    )
    return _to_response(job)


# ===========================================================================
# Result download -- stream the rendered clip from the session temp dir
# ===========================================================================


@router.get("/result/{job_id}/{name}")
def download_result(job_id: str, name: str) -> FileResponse:
    """Download a rendered clip (mp4 on real hardware; animated WebP/GIF from the
    sandbox mock). Path-traversal guarded: the file MUST resolve inside this
    job's results dir, and the job must still exist in the (un-wiped) session."""
    job = session.get_store().get_result(PRODUCT_ID, _job_key(job_id))
    if not isinstance(job, jobs.VideoJob):
        raise HTTPException(status_code=404, detail=f"unknown or expired video job '{job_id}'")
    base = _results_dir(job_id).resolve()
    target = (base / name).resolve()
    if base not in target.parents and target != base:
        raise HTTPException(status_code=400, detail="invalid result path")
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"result file '{name}' not found")
    clip = next((c for c in job.clips if c.filename == name), None)
    mime = clip.mime if clip else render.clip_mime(name)
    download_name = clip.download_name if clip else name
    return FileResponse(
        path=str(target), media_type=mime,
        filename=download_name,
    )
