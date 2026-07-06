"""service.py -- Image Studio API router (Task 2.2 mode-switcher shell).

`01_PROJECT_DESIGN.md` §4.2 "Modes / Features" and §4.4 "UX / User Journey":
Image Studio opens on a mode switcher (Generate / Edit / Try-On / Custom
Subject / Face Swap, plus Virtual Staging / Image-to-3D / rPPG as "coming
soon" placeholders) with no model loaded; **submitting a mode's form** is
what lazy-loads models. This module is the router behind the five active
modes' forms, mounted in `backend/main.py`.

Every submit endpoint below is a **stub**, mirroring the Task 1.1 Text Hub
routing-shell precedent: it validates input and starts a small background
job that simulates progress and renders a Pillow placeholder image (or, for
Custom-Subject training, a simulated epoch/loss progression) -- with **no
Model Manager, ComfyUI, or Knowledge-Base involvement**. Tasks 2.3-2.9 swap
each stub's job *runner* for a real ComfyUI workflow submission (through the
Model Manager's service policy and `backend.comfy_driver`), keeping this same
request/response shape and the shared `GET /api/image_studio/job/{id}` poll
-- later phases only add the real render call inside `_start_job`.

Endpoint -> future task map (so each later task's diff here stays small):

    POST /api/image_studio/generate        Task 2.3 (T2I / img2img / reference)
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
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend import config, session, vlm
from backend.products.image_studio import jobs

log = logging.getLogger("offline_ai.image_studio")

router = APIRouter(prefix="/api/image_studio", tags=["image_studio"])

PRODUCT_ID = "image_studio"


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
        job.update_meta(epoch=epoch, loss=loss)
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
# Generate (Task 2.3 wires the real fp8/GGUF Flux recipes)
# ===========================================================================


class GenerateRequest(BaseModel):
    """`mode` picks the sub-flow (`01_PROJECT_DESIGN.md` §4.2 "Generate"):
    `t2i` (text-to-image, no input image needed), `i2i` (image-to-image, one
    input image), `reference` (reference-guided via IP-Adapter/ControlNet,
    one or more reference images -- the frontend's dropzone caps this at 2).
    `images` holds the input/reference image(s) as base64 data URLs."""

    mode: Literal["t2i", "i2i", "reference"] = "t2i"
    prompt: str
    images: Optional[List[str]] = None
    width: int = 1024
    height: int = 1024
    steps: int = 25
    guidance: float = 3.5
    seed: Optional[int] = None
    batch: int = 1


@router.post("/generate", response_model=JobResponse)
def generate(payload: GenerateRequest) -> JobResponse:
    prompt = payload.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=422, detail="prompt must not be empty")
    min_images = 1 if payload.mode in ("i2i", "reference") else 0
    images = _validate_images(payload.images, min_count=min_images, field="images")
    for url in images:
        _decode_uploaded_image(url, field="images")

    width = max(256, min(1536, int(payload.width)))
    height = max(256, min(1536, int(payload.height)))
    steps = max(1, min(60, int(payload.steps)))
    guidance = max(0.0, min(20.0, float(payload.guidance)))
    batch = max(1, min(config.IMAGE_STUDIO_MAX_BATCH, int(payload.batch)))

    job = _start_job(
        "generate",
        {
            "sub_mode": payload.mode, "prompt": prompt, "width": width, "height": height,
            "steps": steps, "guidance": guidance, "seed": payload.seed, "batch": batch,
            "num_input_images": len(images),
        },
        runner=lambda j: _run_render_job(j, batch=batch, size=(width, height)),
    )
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
