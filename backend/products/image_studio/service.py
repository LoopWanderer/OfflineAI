"""service.py -- Image Studio API router (Task 2.2 mode-switcher shell).

`01_PROJECT_DESIGN.md` §4.2 "Modes / Features" and §4.4 "UX / User Journey":
Image Studio opens on a mode switcher (Generate / Edit / Try-On / Custom
Subject / Face Swap, plus Virtual Staging / Image-to-3D / rPPG as "coming
soon" placeholders) with no model loaded; **submitting a mode's form** is
what lazy-loads models. This module is the router behind the five active
modes' forms, mounted in `backend/main.py`.

**Generate is real as of Task 2.3**: `POST /generate` (T2I / img2img /
reference-guided) loads the Flux base through the Model Manager (service
policy) and submits a saved ComfyUI workflow recipe via `backend.comfy_driver`
-- including the documented fp8->Q5_K_S OOM fallback for reference-guided at
the fp8 edge (`01_PROJECT_DESIGN.md` §4.3). Every OTHER submit endpoint below
is still a **stub**, mirroring the Task 1.1 Text Hub routing-shell precedent:
it validates input and starts a small background job that simulates progress
and renders a Pillow placeholder image (or, for Custom-Subject training, a
simulated epoch/loss progression) -- with **no Model Manager, ComfyUI, or
Knowledge-Base involvement**. Tasks 2.4-2.9 swap each remaining stub's job
*runner* for a real ComfyUI workflow submission the same way, keeping this
request/response shape and the shared `GET /api/image_studio/job/{id}` poll.

Endpoint -> task map (so each later task's diff here stays small):

    POST /api/image_studio/generate        Task 2.3 (T2I / img2img / reference)  [REAL]
    POST /api/image_studio/inpaint         Task 2.4 (inpaint/outpaint, FLUX.1-Fill)
    POST /api/image_studio/removebg        Task 2.4 (BiRefNet removal/replace)
    POST /api/image_studio/upscale         Task 2.4 (Real-ESRGAN, base-independent)
    POST /api/image_studio/facerestore     Task 2.4 (GFPGAN, base-independent)
    POST /api/image_studio/tryon           Task 2.6 (CatVTON-Flux)
    POST /api/image_studio/subject/train   Task 2.7 (FluxGym + VLM captioning)
    POST /api/image_studio/subject/infer   Task 2.8 (LoRA picker + Flux fp8)
    GET  /api/image_studio/subject/loras   Task 2.7/2.8 (the shared loras/ store)
    POST /api/image_studio/faceswap        Task 2.9 (ReActor, base-independent)
    POST /api/image_studio/childface       Task 2.9 (PuLID-Flux novelty)
    GET  /api/image_studio/job/{id}        shared poll surface for all of the above

Every image the stub produces is embedded as a base64 `data:` URL directly in
the job's JSON payload -- no on-disk footprint and no file-serving route, so
there is nothing here to path-traversal-guard; the job itself lives in the
ephemeral `SessionStore` (`backend/session.py`) and is dropped the moment the
user leaves Image Studio (`POST /api/session/wipe`), same as every other
transient result (`01_PROJECT_DESIGN.md` §4.4 "Live inputs/outputs are wiped
on exit").
"""

from __future__ import annotations

import io
import logging
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend import comfy_driver, config, idle_policy, model_manager, session, vlm
from backend.products.image_studio import jobs

log = logging.getLogger("offline_ai.image_studio")

router = APIRouter(prefix="/api/image_studio", tags=["image_studio"])

PRODUCT_ID = "image_studio"

# The API-format ComfyUI workflow recipes for this product live here (Task
# 2.3+ add generate_*.json; Tasks 2.4-2.9 add the edit/try-on/etc. recipes).
WORKFLOWS_DIR = Path(__file__).resolve().parent / "workflows"

# Idle-policy feature name for the Generate mode. Generate is **service-style**
# (`backend/idle_policy.py`): the Flux base loads on submit and unloads on
# leaving Image Studio / after the ~5-min service idle window -- iterative
# generation keeps it resident while the user works (each submit re-touches).
GENERATE_FEATURE = "generate"


def _job_key(job_id: str) -> str:
    """Session-results key one Image Studio job is stored under -- wiped with
    the rest of the product's session on page exit (mirrors Text Hub's
    `_job_key`, `backend/products/text_hub/service.py`)."""
    return f"image_studio_job:{job_id}"


# ===========================================================================
# Image decoding / placeholder rendering (pure Python + Pillow; no engine)
# ===========================================================================


def _decode_uploaded_image(data_url: str, *, field: str = "image") -> Tuple[bytes, str, Tuple[int, int]]:
    """Decode a base64 `data:image/...` URL and return `(bytes, mime, (w, h))`.
    Raises a clean 422 for a malformed data URL or an undecodable image --
    the same contract `vlm.data_url_to_image_bytes` / the memory guard use,
    so a broken upload never reaches a background job."""
    try:
        data, mime = vlm.data_url_to_image_bytes(data_url)
    except vlm.MemoryGuardError as exc:
        raise HTTPException(status_code=422, detail=f"{field}: {exc}") from exc
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()  # decodes pixel data -- catches truncated/corrupt files
            size = img.size
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=422, detail=f"{field}: could not decode image data ({exc})"
        ) from exc
    return data, mime, size


def _validate_images(
    images: Optional[List[str]],
    *,
    min_count: int = 0,
    max_count: Optional[int] = None,
    field: str = "images",
) -> List[str]:
    items = list(images or [])
    if len(items) < min_count:
        raise HTTPException(
            status_code=422,
            detail=f"{field}: at least {min_count} image(s) required, got {len(items)}",
        )
    limit = config.IMAGE_STUDIO_MAX_IMAGES_PER_REQUEST if max_count is None else max_count
    if len(items) > limit:
        raise HTTPException(
            status_code=422, detail=f"{field}: at most {limit} image(s) allowed, got {len(items)}"
        )
    return items


def _clamp_size(size: Tuple[int, int]) -> Tuple[int, int]:
    """Scale `size` down to fit `IMAGE_STUDIO_STUB_MAX_PLACEHOLDER_EDGE` (never
    up), preserving aspect ratio -- so an edit/try-on/face-swap placeholder
    echoes the uploaded input's shape without ever rendering a huge canvas."""
    width, height = size
    if width <= 0 or height <= 0:
        flat = config.IMAGE_STUDIO_STUB_IMAGE_SIZE
        return flat, flat
    max_edge = config.IMAGE_STUDIO_STUB_MAX_PLACEHOLDER_EDGE
    scale = min(1.0, max_edge / max(width, height))
    return max(64, int(width * scale)), max(64, int(height * scale))


# Meta keys worth printing on a placeholder (kept short + stable so the
# rendered PNG is a useful at-a-glance record of what was injected).
_INTERESTING_META_KEYS: Tuple[str, ...] = (
    "sub_mode", "prompt", "steps", "guidance", "width", "height", "seed",
    "scale", "strength", "direction", "outpaint", "replace", "age", "kind",
    "trigger_word", "lora_id",
)


def _render_placeholder(mode: str, meta: Dict[str, Any], index: int, size: Tuple[int, int]) -> bytes:
    """A labelled Pillow placeholder PNG -- the same sandbox convention as
    `comfy_driver.MockComfyClient._render_placeholder`: a bordered rect plus
    a few text lines naming the mode and the notable injected params, so a
    human (or a test) can tell at a glance what request produced it."""
    from PIL import Image, ImageDraw

    width, height = size
    image = Image.new("RGB", (width, height), (32, 34, 40))
    draw = ImageDraw.Draw(image)
    draw.rectangle([2, 2, width - 3, height - 3], outline=(120, 130, 200), width=3)
    lines = [
        "OFFLINE AI -- mock Image Studio",
        f"mode: {mode}",
        f"placeholder #{index + 1} ({width}x{height})",
        "Task 2.3+ wires the real Flux/ComfyUI render.",
    ]
    for key in _INTERESTING_META_KEYS:
        value = meta.get(key)
        if value in (None, ""):
            continue
        text = f"  {key} = {value}"
        lines.append(text if len(text) <= 46 else text[:43] + "...")
    y = 10
    for line in lines:
        draw.text((10, y), line, fill=(220, 224, 235))
        y += 15
        if y > height - 16:
            break
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


# ===========================================================================
# The shared stub job machinery
# ===========================================================================


def _run_render_job(job: jobs.ImageJob, *, batch: int, size: Tuple[int, int]) -> None:
    """Simulate a render: a few progress steps (mirrors
    `comfy_driver`'s `COMFY_MOCK_STEPS`/`COMFY_MOCK_STEP_DELAY_S` pattern), then
    `batch` Pillow placeholder images."""
    steps = max(1, config.IMAGE_STUDIO_STUB_STEPS)
    delay = config.IMAGE_STUDIO_STUB_STEP_DELAY_S
    job.mark_running(phase="Preparing...")
    for i in range(1, steps + 1):
        if delay:
            time.sleep(delay)
        job.update(progress=i / steps, phase=f"Rendering... step {i}/{steps}")
    results = [
        jobs.ImageResult(
            index=idx,
            filename=f"{job.mode}_{job.id}_{idx:02d}.png",
            mime="image/png",
            data_url=vlm.image_bytes_to_data_url(
                _render_placeholder(job.mode, job.meta, idx, size), "image/png"
            ),
        )
        for idx in range(batch)
    ]
    phase = f"Done -- {batch} image{'s' if batch != 1 else ''}" if batch else "Done"
    job.complete(results, phase=phase)


def _run_training_job(job: jobs.ImageJob, *, epochs: int) -> None:
    """Simulate Custom-Subject training progress (epoch/loss lines) -- no
    images, no real FluxGym subprocess until Task 2.7."""
    job.mark_running(phase="Preparing dataset...")
    epochs = max(1, epochs)
    loss = 0.45
    for epoch in range(1, epochs + 1):
        if config.IMAGE_STUDIO_STUB_STEP_DELAY_S:
            time.sleep(config.IMAGE_STUDIO_STUB_STEP_DELAY_S)
        loss = round(max(0.02, loss - 0.45 / epochs), 3)
        job.update_meta(epoch=epoch, loss=loss)  # thread-safe (poll reads meta concurrently)
        job.update(progress=epoch / epochs, phase=f"Training epoch {epoch}/{epochs} -- loss {loss}")
    job.complete(
        [],
        phase=(
            f"Training complete -- final loss {loss} "
            f"(caption review + a downloadable .safetensors land in Task 2.7)"
        ),
    )


def _start_job(mode: str, meta: Dict[str, Any], *, runner: Callable[[jobs.ImageJob], None]) -> jobs.ImageJob:
    """Create a job, stash it in the ephemeral session (wiped on product
    exit), and run `runner(job)` in a background thread. Any exception the
    runner lets escape fails the job instead of crashing the request (the
    request already returned by the time the worker runs)."""
    job = jobs.new_job(mode, product_id=PRODUCT_ID, meta=meta)
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)

    def worker() -> None:
        try:
            runner(job)
        except Exception as exc:  # noqa: BLE001 -- a stub failure must not crash the thread
            log.exception("image_studio job %s (%s) failed", job.id, job.mode)
            if not job.is_terminal:
                job.fail(str(exc))

    jobs.run_in_thread(job, worker)
    log.info("image_studio: started '%s' job %s", mode, job.id)
    return job


# ===========================================================================
# Wire shapes (shared response) + the job poll
# ===========================================================================


class ImageResultOut(BaseModel):
    index: int
    filename: str
    mime: str
    data_url: str


class JobResponse(BaseModel):
    id: str
    product_id: str
    mode: str
    status: str
    progress: float
    phase: str
    images: List[ImageResultOut]
    error: str
    meta: Dict[str, Any]


def _to_response(job: jobs.ImageJob) -> JobResponse:
    return JobResponse(**job.to_public())


@router.get("/job/{job_id}", response_model=JobResponse)
def get_job(job_id: str) -> JobResponse:
    """Poll one job's live progress + result -- shared by every mode's
    frontend pane. 404s once the session is wiped (page exit); jobs never
    survive a restart either (in-memory only)."""
    job = session.get_store().get_result(PRODUCT_ID, _job_key(job_id))
    if not isinstance(job, jobs.ImageJob):
        raise HTTPException(
            status_code=404,
            detail=f"unknown or expired image job '{job_id}' (jobs are wiped on "
            f"leaving Image Studio)",
        )
    return _to_response(job)


# ===========================================================================
# Generate -- T2I / img2img / reference-guided  (Task 2.3, REAL ComfyUI path)
# ===========================================================================
# The Flux Generate mode, on the **fp8** base (`image_primary`): text-to-image,
# image-to-image (+ denoise strength), and reference-guided (IP-Adapter for
# content/style carry + optional ControlNet Union Pro 2.0 in depth/canny/pose
# mode). Reference-guided at 1024px sits at the fp8 edge, so on a CUDA OOM the
# driver retries once with the **GGUF Q5_K_S** base (`image_control`) variant of
# the same recipe and logs the downgrade (`01_PROJECT_DESIGN.md` §4.2b/§4.3).
# The recipes live in workflows/generate_{t2i,i2i,ref}.json (+ *_q5ks.json
# fallbacks); their injection points are documented in workflows/README.md.

# sub_mode -> recipe basename (the fp8 primary; "_q5ks" is appended for the
# GGUF Q5_K_S fallback variant).
_GEN_WORKFLOW_BASENAME: Dict[str, str] = {
    "t2i": "generate_t2i",
    "i2i": "generate_i2i",
    "reference": "generate_ref",
}

# The sandbox-only OOM-force sentinel node id (see _load_generate_workflow).
_MOCK_OOM_NODE_ID = "__mock_oom__"

_EXT_FOR_MIME: Dict[str, str] = {
    "image/png": "png", "image/jpeg": "jpg", "image/webp": "webp", "image/bmp": "bmp",
}


class GenerateRequest(BaseModel):
    """`mode` picks the sub-flow (`01_PROJECT_DESIGN.md` §4.2 "Generate"):
    `t2i` (text-to-image, no input image needed), `i2i` (image-to-image, one
    input image + `denoise` strength), `reference` (reference-guided via
    IP-Adapter, plus optional ControlNet `control` in depth/canny/pose mode,
    1-2 reference images -- the frontend's dropzone caps this at 2 and the
    endpoint rejects a 3rd). `images` holds the input/reference image(s) as
    base64 data URLs; for reference the first is the IP-Adapter content/style
    source and the second (if any) is the ControlNet structure source."""

    mode: Literal["t2i", "i2i", "reference"] = "t2i"
    prompt: str
    images: Optional[List[str]] = None
    width: int = config.IMAGE_STUDIO_GEN_DEFAULT_WIDTH
    height: int = config.IMAGE_STUDIO_GEN_DEFAULT_HEIGHT
    steps: int = config.IMAGE_STUDIO_GEN_DEFAULT_STEPS
    guidance: float = config.IMAGE_STUDIO_GEN_DEFAULT_GUIDANCE
    seed: Optional[int] = None
    batch: int = 1
    denoise: Optional[float] = None  # img2img strength; ignored for t2i/reference
    control: Literal["none", "depth", "canny", "pose"] = "none"  # reference structure


@dataclass
class _GenerateSpec:
    """The validated + clamped Generate request the background worker runs."""

    sub_mode: str
    prompt: str
    width: int
    height: int
    steps: int
    guidance: float
    seed: int
    batch: int
    denoise: float
    control: str
    ip_weight: float
    control_strength: float
    input_image_path: Optional[Path]
    control_image_path: Optional[Path]
    num_input_images: int


def _clamp_edge(value: int) -> int:
    return max(
        config.IMAGE_STUDIO_GEN_MIN_EDGE,
        min(config.IMAGE_STUDIO_GEN_MAX_EDGE, int(value)),
    )


def _persist_generate_inputs(
    decoded: List[Tuple[bytes, str, Tuple[int, int]]]
) -> List[Path]:
    """Write the (already-validated) input/reference images to the session temp
    folder -- wiped on leaving Image Studio (`session.wipe`) -- so `run_workflow`
    can upload them to ComfyUI by path. Returns the saved paths in order (empty
    for pure text-to-image). Only the first two are used (IP-Adapter + control)."""
    store = session.get_store()
    paths: List[Path] = []
    for i, (data, mime, _size) in enumerate(decoded[:2]):
        ext = _EXT_FOR_MIME.get(mime, "png")
        paths.append(store.save_upload(PRODUCT_ID, f"generate_input_{i}.{ext}", data))
    return paths


def _build_generate_spec(payload: GenerateRequest, input_paths: List[Path]) -> _GenerateSpec:
    mode = payload.mode
    if mode == "i2i":
        batch = 1  # img2img is one-in-one-out
        denoise = payload.denoise if payload.denoise is not None else config.IMAGE_STUDIO_GEN_DEFAULT_I2I_DENOISE
        denoise = max(0.0, min(1.0, float(denoise)))
    else:
        batch = max(1, min(config.IMAGE_STUDIO_MAX_BATCH, int(payload.batch)))
        denoise = 1.0  # t2i / reference generate from scratch
    input_path = input_paths[0] if input_paths else None
    control_path = input_paths[1] if len(input_paths) > 1 else input_path
    return _GenerateSpec(
        sub_mode=mode,
        prompt=payload.prompt.strip(),
        width=_clamp_edge(payload.width),
        height=_clamp_edge(payload.height),
        steps=max(config.IMAGE_STUDIO_GEN_MIN_STEPS, min(config.IMAGE_STUDIO_GEN_MAX_STEPS, int(payload.steps))),
        guidance=max(0.0, min(config.IMAGE_STUDIO_GEN_MAX_GUIDANCE, float(payload.guidance))),
        seed=int(payload.seed) if payload.seed is not None else random.randint(0, 2**32 - 1),
        batch=batch,
        denoise=denoise,
        control=payload.control if mode == "reference" else "none",
        ip_weight=config.IMAGE_STUDIO_GEN_DEFAULT_IP_WEIGHT,
        control_strength=config.IMAGE_STUDIO_GEN_DEFAULT_CONTROL_STRENGTH,
        input_image_path=input_path,
        control_image_path=control_path,
        num_input_images=len(input_paths),
    )


def _generate_params(spec: _GenerateSpec) -> Dict[str, dict]:
    """Map the spec onto the recipe's injection targets (addressed by node
    `_meta.title`; identical titles across the fp8 and Q5_K_S variants, so ONE
    param set injects into both). See workflows/README.md for the full table."""
    params: Dict[str, dict] = {
        "title:Positive Prompt": {"text": spec.prompt},
        "title:Flux Guidance": {"guidance": spec.guidance},
        "title:Sampler": {"seed": spec.seed, "steps": spec.steps, "denoise": spec.denoise},
    }
    if spec.sub_mode in ("t2i", "reference"):
        params["title:Empty Latent"] = {
            "width": spec.width, "height": spec.height, "batch_size": spec.batch,
        }
    if spec.sub_mode == "i2i":
        params["title:Resize Input"] = {"width": spec.width, "height": spec.height}
    if spec.sub_mode == "reference":
        params["title:IP-Adapter Apply"] = {"weight": spec.ip_weight}
        modes = config.IMAGE_STUDIO_GEN_CONTROL_MODES
        if spec.control in modes:
            union_type, preprocessor = modes[spec.control]
            params["title:Union Type"] = {"type": union_type}
            params["title:Structure Preprocessor"] = {"preprocessor": preprocessor}
            params["title:Apply ControlNet"] = {"strength": spec.control_strength}
        else:
            # IP-Adapter only: null ControlNet's influence with strength 0. NB
            # the recipe's ControlNet + preprocessor nodes still LOAD + RUN on
            # real hardware (the graph is static) -- their output is just inert.
            # Splitting an IP-Adapter-only recipe to skip that VRAM/compute is a
            # documented Phase-8 optimisation (workflows/README.md).
            params["title:Apply ControlNet"] = {"strength": 0.0}
    return params


def _generate_input_images(spec: _GenerateSpec) -> Optional[Dict[str, Path]]:
    """`{node_selector: local_path}` for `run_workflow` to upload + inject."""
    if spec.sub_mode == "i2i" and spec.input_image_path is not None:
        return {"title:Input Image": spec.input_image_path}
    if spec.sub_mode == "reference" and spec.input_image_path is not None:
        return {
            "title:Reference Image": spec.input_image_path,
            "title:Control Image": spec.control_image_path or spec.input_image_path,
        }
    return None


def _should_force_mock_oom(spec: _GenerateSpec) -> bool:
    """Sandbox only: at/above the fp8 OOM edge, force the MOCK ComfyUI to OOM on
    the fp8 primary so the fp8->Q5_K_S fallback is exercised (the Task-2.3
    "force it by raising resolution"). Never fires in real mode."""
    edge = config.IMAGE_STUDIO_GEN_FP8_OOM_EDGE_PX
    return (
        config.component_mode("comfy") == "mock"
        and edge > 0
        and max(spec.width, spec.height) >= edge
    )


def _generate_workflow_path(spec: _GenerateSpec, base: str) -> Path:
    """The recipe file for this sub-mode + base ('fp8' | 'q5ks')."""
    name = _GEN_WORKFLOW_BASENAME[spec.sub_mode]
    if base == "q5ks":
        name += "_q5ks"
    return WORKFLOWS_DIR / f"{name}.json"


def _load_generate_workflow(spec: _GenerateSpec, base: str) -> Dict[str, dict]:
    """Load the recipe for this sub-mode + base ('fp8' | 'q5ks'). In the
    sandbox, a high-resolution fp8 run gets an OOM sentinel node appended so the
    mock raises `ComfyOutOfMemoryError` and the fallback path runs for real."""
    workflow = comfy_driver.load_workflow(_generate_workflow_path(spec, base))
    if base == "fp8" and _should_force_mock_oom(spec):
        comfy_driver.add_mock_oom_sentinel(workflow, node_id=_MOCK_OOM_NODE_ID)
    return workflow


def _generate_results_dir(job_id: str) -> Path:
    """Per-job output dir under the session temp folder (wiped on product exit)."""
    directory = session.get_store().temp_dir(PRODUCT_ID) / "results" / job_id
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _apply_comfy_progress(job: jobs.ImageJob, event: comfy_driver.ProgressEvent) -> None:
    """Map a ComfyUI execution event onto the pollable ImageJob's progress."""
    if event.type == "start":
        job.mark_running(phase="Sampling…")
    elif event.type == "progress" and event.max:
        job.update(
            progress=event.value / event.max,
            phase=f"Sampling… step {event.value}/{event.max}",
        )
    elif event.type == "executed":
        job.update(phase="Decoding & saving…")


def _comfy_image_to_result(img: comfy_driver.ComfyImage, index: int) -> jobs.ImageResult:
    """Embed a fetched ComfyUI image as an in-memory base64 `data:` URL (same
    no-on-disk-footprint contract every Image Studio result carries). Mime comes
    from the driver's own filename->mime map (one source of truth)."""
    mime = comfy_driver._guess_image_mime(Path(img.filename))
    if not mime.startswith("image/"):
        mime = "image/png"  # ComfyUI SaveImage defaults to PNG
    return jobs.ImageResult(
        index=index,
        filename=img.filename,
        mime=mime,
        data_url=vlm.image_bytes_to_data_url(img.data, mime),
    )


def _touch_generate_idle() -> None:
    """Re-touch the service idle window so a slow multi-step render (or the
    fallback retry) can't have the ~5-min window expire out from under it."""
    idle_policy.get_policy().touch(PRODUCT_ID, feature=GENERATE_FEATURE)


def _run_generate_job(job: jobs.ImageJob, spec: _GenerateSpec) -> None:
    """Background worker: submit the fp8 recipe via the driver, and on a CUDA
    OOM (reference-guided at the fp8 edge / a raised resolution) retry once with
    the GGUF Q5_K_S variant -- swapping the Model Manager to `image_control` so
    the VRAM meter never shows the two bases stacked. Peak VRAM (the Model
    Manager estimate) is logged per run for the Task-2.3 "<16GB" evidence."""
    manager = model_manager.get_manager()
    est = manager.estimated_vram_gb()
    log.info("generate %s job %s: fp8 primary (image_primary), est peak VRAM %.2fGB",
             spec.sub_mode, job.id, est)
    job.update_meta(est_vram_gb=est)

    def on_progress(event: comfy_driver.ProgressEvent) -> None:
        _apply_comfy_progress(job, event)
        _touch_generate_idle()

    def on_downgrade(exc: comfy_driver.ComfyOutOfMemoryError) -> None:
        # fp8 busted VRAM at this resolution -> swap to the GGUF Q5_K_S base and
        # retry (design doc §4.3). unload_product frees the OOM'd fp8 from
        # ComfyUI (POST /free) BEFORE image_control loads, so peak stays <16GB.
        log.warning("generate %s job %s: fp8 OOM at %dx%d -- downgrading to GGUF "
                    "Q5_K_S. %s", spec.sub_mode, job.id, spec.width, spec.height, exc)
        manager.unload_product(PRODUCT_ID)
        manager.acquire(PRODUCT_ID, [config.IMAGE_STUDIO_GEN_FALLBACK_KEY])
        _touch_generate_idle()
        job.update_meta(downgraded=True, base="Q5_K_S", est_vram_gb=manager.estimated_vram_gb())
        job.update(phase="fp8 OOM — retrying on GGUF Q5_K_S…")

    try:
        # Primary is a loaded dict (it may carry the sandbox OOM sentinel);
        # the Q5_K_S fallback is passed as a PATH so it is only read on an
        # actual downgrade and the driver's downgrade log names the file.
        images, variant = comfy_driver.run_workflow_with_fallback(
            _load_generate_workflow(spec, "fp8"),
            _generate_workflow_path(spec, "q5ks"),
            _generate_params(spec),
            input_images=_generate_input_images(spec),
            on_progress=on_progress,
            save_dir=_generate_results_dir(job.id),
            workflow_name=f"generate_{spec.sub_mode}",
            on_downgrade=on_downgrade,
        )
    except comfy_driver.ComfyError as exc:
        log.warning("generate %s job %s failed: %s", spec.sub_mode, job.id, exc)
        job.fail(str(exc))
        return

    results = [_comfy_image_to_result(img, i) for i, img in enumerate(images)]
    base = "Q5_K_S" if variant == "fallback" else "fp8"
    job.update_meta(variant=variant, base=base, est_vram_gb=manager.estimated_vram_gb())
    tag = " (Q5_K_S fallback)" if variant == "fallback" else ""
    job.complete(
        results,
        phase=f"Done — {len(results)} image{'s' if len(results) != 1 else ''}{tag}",
    )
    log.info("generate %s job %s: %d image(s) via %s base, est peak VRAM %.2fGB%s",
             spec.sub_mode, job.id, len(results), base,
             manager.estimated_vram_gb(), " [downgraded]" if variant == "fallback" else "")


@router.post("/generate", response_model=JobResponse)
def generate(payload: GenerateRequest) -> JobResponse:
    """Generate images on Flux (T2I / img2img / reference-guided). Loads the
    fp8 base through the Model Manager (service policy), submits the matching
    recipe via the ComfyUI driver, and returns a pollable job. Reference-guided
    at the fp8 edge falls back to GGUF Q5_K_S on OOM.

    A plain `def` handler: FastAPI runs it in its threadpool, so the CPU-bound
    image decode, the temp-file writes, and the (possibly slow) Model-Manager
    load all stay off the event loop -- matching the other Image Studio
    handlers, no manual `to_thread` juggling."""
    prompt = payload.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=422, detail="prompt must not be empty")
    min_images = 1 if payload.mode in ("i2i", "reference") else 0
    # Reference takes 1-2 images (IP-Adapter source [+ ControlNet structure],
    # §4.2b) -- cap it at 2 so a 3rd+ is rejected loudly rather than silently
    # dropped by the [:2] slice downstream. t2i/i2i keep the default cap.
    max_images = 2 if payload.mode == "reference" else None
    images = _validate_images(
        payload.images, min_count=min_images, max_count=max_images, field="images"
    )
    decoded = [_decode_uploaded_image(url, field="images") for url in images]
    input_paths = _persist_generate_inputs(decoded)
    spec = _build_generate_spec(payload, input_paths)

    # Service policy (backend/idle_policy.py): register the Generate feature,
    # touch its idle window, and lazy-load the fp8 Flux base through the Model
    # Manager. A real load failure (missing weights / ComfyUI portable) surfaces
    # as a clean 503 here, before the background job starts.
    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, GENERATE_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=GENERATE_FEATURE)
    manager = model_manager.get_manager()
    try:
        manager.acquire(PRODUCT_ID, [config.IMAGE_STUDIO_GEN_PRIMARY_KEY])
    except comfy_driver.ComfyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    job = jobs.new_job(
        "generate", product_id=PRODUCT_ID,
        meta={
            "sub_mode": spec.sub_mode, "prompt": spec.prompt,
            "width": spec.width, "height": spec.height, "steps": spec.steps,
            "guidance": spec.guidance, "seed": spec.seed, "batch": spec.batch,
            "denoise": spec.denoise, "control": spec.control,
            "num_input_images": spec.num_input_images, "base": "fp8",
        },
    )
    job.mark_running(phase="Loading Flux (fp8)…")
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)
    jobs.run_in_thread(job, lambda: _run_generate_job(job, spec))
    log.info("image_studio: started 'generate' (%s) job %s at %dx%d",
             spec.sub_mode, job.id, spec.width, spec.height)
    return _to_response(job)


# ===========================================================================
# Edit -- inpaint/outpaint, background removal/replace, upscale, face restore
# (Task 2.4 wires FLUX.1-Fill / BiRefNet / Real-ESRGAN / GFPGAN)
# ===========================================================================


class InpaintRequest(BaseModel):
    image: str
    prompt: str = ""
    outpaint: bool = False
    direction: Literal["up", "down", "left", "right", "all"] = "all"


@router.post("/inpaint", response_model=JobResponse)
def inpaint(payload: InpaintRequest) -> JobResponse:
    _, _, size = _decode_uploaded_image(payload.image)
    prompt = payload.prompt.strip()
    mode = "outpaint" if payload.outpaint else "inpaint"
    # Outpainting extends the canvas in the chosen direction -- roughly widen
    # (or heighten) the placeholder so the padding is visible even in mock mode.
    out_size = size
    if payload.outpaint:
        w, h = size
        out_size = (int(w * 1.4), h) if payload.direction in ("left", "right") else (
            (w, int(h * 1.4)) if payload.direction in ("up", "down") else (int(w * 1.25), int(h * 1.25))
        )
    job = _start_job(
        mode,
        {"prompt": prompt or None, "outpaint": payload.outpaint, "direction": payload.direction if payload.outpaint else None},
        runner=lambda j: _run_render_job(j, batch=1, size=_clamp_size(out_size)),
    )
    return _to_response(job)


class RemoveBgRequest(BaseModel):
    image: str
    replace: bool = False
    prompt: Optional[str] = None


@router.post("/removebg", response_model=JobResponse)
def removebg(payload: RemoveBgRequest) -> JobResponse:
    prompt = (payload.prompt or "").strip()
    if payload.replace and not prompt:
        raise HTTPException(status_code=422, detail="prompt is required when replace=true")
    _, _, size = _decode_uploaded_image(payload.image)
    mode = "replacebg" if payload.replace else "removebg"
    job = _start_job(
        mode,
        {"prompt": prompt or None, "replace": payload.replace},
        runner=lambda j: _run_render_job(j, batch=1, size=_clamp_size(size)),
    )
    return _to_response(job)


class UpscaleRequest(BaseModel):
    image: str
    scale: Literal[2, 4] = 2


@router.post("/upscale", response_model=JobResponse)
def upscale(payload: UpscaleRequest) -> JobResponse:
    _, _, size = _decode_uploaded_image(payload.image)
    upscaled = (size[0] * payload.scale, size[1] * payload.scale)
    job = _start_job(
        "upscale",
        {"scale": payload.scale},
        runner=lambda j: _run_render_job(j, batch=1, size=_clamp_size(upscaled)),
    )
    return _to_response(job)


class FaceRestoreRequest(BaseModel):
    image: str
    strength: float = 0.7


@router.post("/facerestore", response_model=JobResponse)
def facerestore(payload: FaceRestoreRequest) -> JobResponse:
    _, _, size = _decode_uploaded_image(payload.image)
    strength = max(0.0, min(1.0, payload.strength))
    job = _start_job(
        "facerestore",
        {"strength": strength},
        runner=lambda j: _run_render_job(j, batch=1, size=_clamp_size(size)),
    )
    return _to_response(job)


# ===========================================================================
# Try-On (Task 2.6 wires CatVTON-Flux on FLUX.1-Fill)
# ===========================================================================


class TryOnRequest(BaseModel):
    person_image: str
    garment_image: str


@router.post("/tryon", response_model=JobResponse)
def tryon(payload: TryOnRequest) -> JobResponse:
    _, _, person_size = _decode_uploaded_image(payload.person_image, field="person_image")
    _decode_uploaded_image(payload.garment_image, field="garment_image")
    job = _start_job(
        "tryon", {}, runner=lambda j: _run_render_job(j, batch=1, size=_clamp_size(person_size))
    )
    return _to_response(job)


# ===========================================================================
# Custom Subject -- train (Task 2.7, FluxGym) + infer (Task 2.8, Flux fp8)
# ===========================================================================


class SubjectTrainRequest(BaseModel):
    kind: Literal["person", "object"] = "person"
    name: str
    trigger_word: str
    images: List[str] = Field(default_factory=list)


@router.post("/subject/train", response_model=JobResponse)
def subject_train(payload: SubjectTrainRequest) -> JobResponse:
    name = payload.name.strip()
    trigger_word = payload.trigger_word.strip()
    if not name:
        raise HTTPException(status_code=422, detail="name must not be empty")
    if not trigger_word:
        raise HTTPException(status_code=422, detail="trigger_word must not be empty")
    images = _validate_images(
        payload.images,
        min_count=config.IMAGE_STUDIO_MIN_SUBJECT_IMAGES,
        max_count=config.IMAGE_STUDIO_MAX_SUBJECT_IMAGES,
        field="images",
    )
    for url in images:
        _decode_uploaded_image(url, field="images")

    job = _start_job(
        "subject_train",
        {"kind": payload.kind, "name": name, "trigger_word": trigger_word, "image_count": len(images)},
        runner=lambda j: _run_training_job(j, epochs=config.IMAGE_STUDIO_STUB_TRAIN_EPOCHS),
    )
    return _to_response(job)


class SubjectInferRequest(BaseModel):
    lora_id: Optional[str] = None
    prompt: str
    strength: float = 0.8
    width: int = 1024
    height: int = 1024


@router.post("/subject/infer", response_model=JobResponse)
def subject_infer(payload: SubjectInferRequest) -> JobResponse:
    prompt = payload.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=422, detail="prompt must not be empty")
    strength = max(0.0, min(1.5, payload.strength))
    # Like generate() -- there is no input image here, so the requested
    # canvas size is honored directly rather than run through _clamp_size
    # (that helper is for echoing an UPLOADED image's own dimensions in
    # edit/try-on/face-swap, not for a text-prompted render).
    width = max(256, min(1536, int(payload.width)))
    height = max(256, min(1536, int(payload.height)))
    job = _start_job(
        "subject_infer",
        {"lora_id": payload.lora_id, "prompt": prompt, "strength": strength},
        runner=lambda j: _run_render_job(j, batch=1, size=(width, height)),
    )
    return _to_response(job)


class LoraInfo(BaseModel):
    id: str
    label: str
    trigger_word: Optional[str] = None


class LoraListResponse(BaseModel):
    loras: List[LoraInfo]


@router.get("/subject/loras", response_model=LoraListResponse)
def list_loras() -> LoraListResponse:
    """The shared `loras/` store's contents for the Infer picker -- pure data
    (loads no model). Task 2.7 populates this store; nothing has been
    trained yet in this stub, so it starts empty (the frontend shows an
    empty-state hint rather than a broken picker)."""
    return LoraListResponse(loras=[])


# ===========================================================================
# Face swap (Task 2.9, ReActor) + child-face novelty (Task 2.9, PuLID-Flux)
# ===========================================================================


class FaceSwapRequest(BaseModel):
    source_image: str
    target_image: str


@router.post("/faceswap", response_model=JobResponse)
def faceswap(payload: FaceSwapRequest) -> JobResponse:
    _decode_uploaded_image(payload.source_image, field="source_image")
    _, _, size = _decode_uploaded_image(payload.target_image, field="target_image")
    job = _start_job(
        "faceswap", {}, runner=lambda j: _run_render_job(j, batch=1, size=_clamp_size(size))
    )
    return _to_response(job)


class ChildFaceRequest(BaseModel):
    parent_a_image: str
    parent_b_image: str
    age: int = 6


@router.post("/childface", response_model=JobResponse)
def childface(payload: ChildFaceRequest) -> JobResponse:
    _, _, size = _decode_uploaded_image(payload.parent_a_image, field="parent_a_image")
    _decode_uploaded_image(payload.parent_b_image, field="parent_b_image")
    age = max(0, min(17, int(payload.age)))
    job = _start_job(
        "childface",
        {"age": age, "novelty": True},
        runner=lambda j: _run_render_job(j, batch=1, size=_clamp_size(size)),
    )
    return _to_response(job)
