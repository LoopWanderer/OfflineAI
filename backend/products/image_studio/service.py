"""service.py -- Image Studio API router (Task 2.2 mode-switcher shell).

`01_PROJECT_DESIGN.md` §4.2 "Modes / Features" and §4.4 "UX / User Journey":
Image Studio opens on a mode switcher (Generate / Edit / Try-On / Custom
Subject / Face Swap / Virtual Staging / Image-to-3D / Enhance) with no model
loaded; **submitting a mode's form** is
what lazy-loads models. This module is the router behind the five active
modes' forms, mounted in `backend/main.py`.

**Every submit endpoint is now REAL** (Tasks 2.3-2.9 wired them in turn):
each loads exactly its mode's models through the Model Manager (service
policy) and submits a saved API-format ComfyUI workflow recipe via
`backend.comfy_driver` -- including the documented OOM fallbacks (fp8->Q5_K_S
for reference-guided at the fp8 edge, Q5_K_S->Q4_K_M for the control-heavy
Q5_K_S tasks; `01_PROJECT_DESIGN.md` §4.3). Custom-Subject *training* (Task
2.7) is the one long-running exception: it orchestrates a FluxGym subprocess
under an exclusive GPU lock rather than a single workflow submission. Every
endpoint keeps the same request/response shape and the shared
`GET /api/image_studio/job/{id}` poll, so the frontend never had to change as
each mode went from the Task-2.2 shell to its real recipe.

Endpoint -> task map (so each later task's diff here stays small):

    POST /api/image_studio/generate        Task 2.3 (T2I / img2img / reference)  [REAL]
    POST /api/image_studio/inpaint         Task 2.4 (inpaint/outpaint, FLUX.1-Fill)  [REAL]
    POST /api/image_studio/removebg        Task 2.4 (BiRefNet removal/replace)  [REAL]
    POST /api/image_studio/upscale         Task 2.4 (Real-ESRGAN, base-independent)  [REAL]
    POST /api/image_studio/facerestore     Task 2.4 (GFPGAN, base-independent)  [REAL]
    POST /api/image_studio/enhance         2026-12-08 (CPU fix/denoise/sharpen + optional
                                           Flux detail, GFPGAN, Real-ESRGAN)  [REAL]
    POST /api/image_studio/sketch          Task 2.5 (sketch-to-image, Q5_K_S + ControlNet)  [REAL]
    POST /api/image_studio/style           Task 2.5 (style transfer, Q5_K_S + ControlNet [+IP-Adapter])  [REAL]
    POST /api/image_studio/tryon           Task 2.6 (CatVTON-Flux)  [REAL]
    POST /api/image_studio/subject/caption Task 2.7 (VLM auto-caption + trigger token)  [REAL]
    POST /api/image_studio/subject/train   Task 2.7 (FluxGym subprocess, exclusive GPU)  [REAL]
    GET  /api/image_studio/subject/train/status   Task 2.7 (re-attach to an overnight run)
    POST /api/image_studio/subject/train/cancel   Task 2.7 (abort the run)
    GET  /api/image_studio/subject/lora/{id}/download  Task 2.7 (the .safetensors)
    POST /api/image_studio/subject/lora/upload  Task 2.8 (upload an external .safetensors)  [REAL]
    POST /api/image_studio/subject/infer   Task 2.8 (LoRA picker + Flux fp8)  [REAL]
    GET  /api/image_studio/subject/loras   Task 2.7/2.8 (the shared loras/ store)  [REAL]
    POST /api/image_studio/faceswap        Task 2.9 (ReActor, base-independent)  [REAL]
    POST /api/image_studio/childface       Task 2.9 (PuLID-Flux novelty, Q5_K_S)  [REAL]
    GET  /api/image_studio/job/{id}        shared poll surface for all of the above

Every result image is embedded as a base64 `data:` URL directly in the job's
JSON payload -- no on-disk footprint (beyond the driver's per-job save dir under
the session temp tree) and no file-serving route, so there is nothing here to
path-traversal-guard; the job itself lives in the ephemeral `SessionStore`
(`backend/session.py`) and is dropped the moment the user leaves Image Studio
(`POST /api/session/wipe`), same as every other transient result
(`01_PROJECT_DESIGN.md` §4.4 "Live inputs/outputs are wiped on exit").
"""

from __future__ import annotations

import io
import logging
import random
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel, Field

from backend import comfy_driver, config, idle_policy, model_manager, session, vlm
from backend.products.image_studio import caption, enhance, jobs, subject_infer, subject_train, tryon_prep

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

# Idle-policy feature name for the Edit mode (Task 2.4). Also service-style:
# each Edit submit lazy-loads exactly its sub-mode's model set (the FLUX.1-Fill
# base for inpaint/outpaint/replace, or a small base-independent tool for
# upscale/restore/removebg) and keeps it warm for iterative editing until the
# user leaves Image Studio / the ~5-min idle window expires.
EDIT_FEATURE = "edit"

# Idle-policy feature name for the control-heavy modes (Task 2.5: sketch-to-image
# + style transfer). Service-style like Generate/Edit: each submit lazy-loads the
# Flux GGUF Q5_K_S control base (`image_control`) and keeps it warm for iterative
# work until the user leaves Image Studio / the ~5-min idle window expires.
CONTROL_FEATURE = "control"

# Idle-policy feature name for the Try-On mode (Task 2.6). Service-style like the
# others: each try-on submit lazy-loads the FLUX.1-Fill-dev fp8 base
# (`image_inpaint`, shared with Edit -- the CatVTON LoRA attaches inside the
# workflow) and keeps it warm for iterative try-ons until the user leaves Image
# Studio / the ~5-min idle window expires.
TRYON_FEATURE = "tryon"

# Idle-policy feature name for the Custom-Subject CAPTIONING step (Task 2.7).
# Service-style: auto-captioning lazy-loads the VLM and keeps it warm while the
# user iterates on the caption table. TRAINING itself is deliberately NOT an
# idle-policy feature -- it runs for hours under the exclusive `lora_train`
# acquisition (its own product id), and only completion, Cancel, or Release
# VRAM may end it (see backend/products/image_studio/subject_train.py).
SUBJECT_FEATURE = "subject"

# Idle-policy feature name for Custom-Subject INFERENCE (Task 2.8). Service-style
# like Generate: each infer submit lazy-loads the fp8 base (`image_primary`,
# SHARED with Generate -- a LoRA is not its own Model-Manager row, see config.py
# §15g) and keeps it warm for iterative generation until the user leaves Image
# Studio / the ~5-min idle window expires. Distinct from SUBJECT_FEATURE
# (captioning, VLM) even though both live under the Custom Subject pane -- they
# load different models.
SUBJECT_INFER_FEATURE = "subject_infer"

# Idle-policy feature name for the Face Swap mode (Task 2.9). Service-style like
# the base-independent Edit tools: each swap submit lazy-loads EXACTLY the small
# `image_faceswap` tool (ReActor + InsightFace, NO Flux base) and keeps it warm
# for iterative swaps until the user leaves Image Studio / the ~5-min idle window
# expires. This is the "face swap runs without the Flux base loaded" guarantee.
FACESWAP_FEATURE = "faceswap"

# Idle-policy feature name for the Child-face novelty (Task 2.9). Service-style
# like sketch/style: each child-face submit lazy-loads the Flux GGUF Q5_K_S
# control base (`image_control`, SHARED with sketch/style -- PuLID-Flux attaches
# inside the workflow) and keeps it warm until the user leaves Image Studio / the
# ~5-min idle window expires.
CHILDFACE_FEATURE = "childface"


def _job_key(job_id: str) -> str:
    """Session-results key one Image Studio job is stored under -- wiped with
    the rest of the product's session on page exit (mirrors Text Hub's
    `_job_key`, `backend/products/text_hub/service.py`)."""
    return f"image_studio_job:{job_id}"


# ===========================================================================
# Image decoding (pure Python + Pillow; no engine)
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
    survive a restart either (in-memory only). Exception: TRAINING jobs
    (Task 2.7) also live in `subject_train`'s registry, so an overnight run
    stays pollable after a wipe dropped it from the session (the run itself
    is never killed by leaving the page)."""
    job = session.get_store().get_result(PRODUCT_ID, _job_key(job_id))
    if not isinstance(job, jobs.ImageJob):
        job = subject_train.get_training_job(job_id)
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
        params["title:Load IP-Adapter"] = {"ipadatper": config.IMAGE_STUDIO_GEN_IP_ADAPTER}
        params["title:IP-Adapter Apply"] = {"ip_scale": spec.ip_weight}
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
# (Task 2.4, REAL ComfyUI path: FLUX.1-Fill / BiRefNet / Real-ESRGAN / GFPGAN)
# ===========================================================================
# The Edit mode replaces the Task-2.2 placeholder jobs with real ComfyUI
# workflow submissions through the Model Manager (service policy) and the
# driver -- exactly like Generate (Task 2.3), keeping the same request/response
# shape and the shared job poll. The recipes live in workflows/{inpaint,
# outpaint,removebg,replacebg,upscale,facerestore}.json (see workflows/README).
#
# The **One Model & Format Rule** split (`01_PROJECT_DESIGN.md` §4.2b) is the
# heart of this task:
#   * inpaint / outpaint / background-REPLACE -> FLUX.1-Fill-dev fp8
#     (`image_inpaint`); replace also loads BiRefNet for the removal pass.
#   * upscale / face-restore / background-REMOVAL are **base-independent**:
#     Real-ESRGAN / GFPGAN / BiRefNet each in their OWN small MODEL_TABLE row
#     (`image_upscale`/`image_facerestore`/`image_removebg`), and their recipes
#     load NO Flux checkpoint. `_acquire_edit_models` makes EXACTLY the
#     sub-mode's keys resident (unloading a heavier base left over from Generate
#     or another Edit sub-mode first), so "plain upscale never pulls 11GB of fp8
#     into VRAM" and the meter shows only the small tool while it runs.


def _touch_edit_idle() -> None:
    """Re-touch the Edit service idle window (mirrors `_touch_generate_idle`) so
    a slow Fill/BiRefNet run can't have the ~5-min window expire mid-job."""
    idle_policy.get_policy().touch(PRODUCT_ID, feature=EDIT_FEATURE)


def _edit_results_dir(job_id: str) -> Path:
    """Per-job output dir under the session temp folder (wiped on product exit)."""
    directory = session.get_store().temp_dir(PRODUCT_ID) / "results" / job_id
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _persist_edit_input(data: bytes, mime: str, name: str) -> Path:
    """Write an (already-validated) Edit input/mask image to the session temp
    folder -- wiped on leaving Image Studio -- so `run_workflow` can upload it to
    ComfyUI by path. `save_upload` auto-suffixes on name collisions, so
    concurrent edits never clobber each other's input."""
    ext = _EXT_FOR_MIME.get(mime, "png")
    return session.get_store().save_upload(PRODUCT_ID, f"{name}.{ext}", data)


def _round_down_16(value: float) -> int:
    """Largest multiple of 16 <= `value` (>=16). Flux latents are /16, so the
    working resolution and outpaint pads are aligned to 16px."""
    return max(16, (int(value) // 16) * 16)


def _edit_working_size(size: Tuple[int, int]) -> Tuple[int, int]:
    """The resolution the Fill-based sub-modes run at: `size` scaled to fit
    `IMAGE_STUDIO_EDIT_FILL_MAX_EDGE`, each edge rounded DOWN to a multiple of
    16, so a huge upload can't bust VRAM and the latents align."""
    width, height = size
    if width <= 0 or height <= 0:
        edge = _round_down_16(config.IMAGE_STUDIO_EDIT_FILL_MAX_EDGE)
        return edge, edge
    max_edge = config.IMAGE_STUDIO_EDIT_FILL_MAX_EDGE
    scale = min(1.0, max_edge / max(width, height))
    return _round_down_16(width * scale), _round_down_16(height * scale)


def _outpaint_pads(width: int, height: int, direction: str) -> Tuple[int, int, int, int]:
    """(left, top, right, bottom) pad pixels for an outpaint of a `width`x
    `height` canvas in `direction`. A single side is padded by
    `IMAGE_STUDIO_EDIT_OUTPAINT_FRACTION` of the relevant edge; "all" pads every
    side by half that (symmetric growth). Each pad is aligned to 16px."""
    frac = config.IMAGE_STUDIO_EDIT_OUTPAINT_FRACTION

    def pad(value: float) -> int:
        return _round_down_16(value) if value >= 16 else 0

    if direction == "left":
        return pad(width * frac), 0, 0, 0
    if direction == "right":
        return 0, 0, pad(width * frac), 0
    if direction == "up":
        return 0, pad(height * frac), 0, 0
    if direction == "down":
        return 0, 0, 0, pad(height * frac)
    # "all": grow every side by half the fraction (symmetric).
    px_w = pad(width * frac / 2.0)
    px_h = pad(height * frac / 2.0)
    return px_w, px_h, px_w, px_h


def _acquire_edit_models(manager: model_manager.ModelManager, keys: List[str]) -> dict:
    """Make EXACTLY `keys` resident for Image Studio. If the product already
    holds a DIFFERENT set (the warm Flux base from Generate, or another Edit
    sub-mode's models), unload it first -- so a base-independent tool never
    leaves a heavier base resident. This is the "plain upscale never pulls 11GB
    of fp8 into VRAM" guarantee (Task 2.4 "Done when": the base-independent
    tools run with the Flux base UNLOADED, verifiable on the meter). A plain
    `acquire` would only ADD keys within the same product (it unloads solely on
    a cross-product switch), so the pre-unload is what keeps the set exact."""
    desired = list(dict.fromkeys(keys))
    status = manager.status()
    if status["active_product"] == PRODUCT_ID and set(status["loaded_models"]) != set(desired):
        manager.unload_product(PRODUCT_ID)
    return manager.acquire(PRODUCT_ID, desired)


@dataclass
class _EditPlan:
    """One Edit submission's validated ComfyUI plan: which recipe, what to
    inject, which input images to upload, and which Model Manager keys to make
    resident. `base_independent` is True when NO key is a Flux base -- the
    upscale/restore/removebg tools -- so the meter never shows a Flux footprint."""

    sub_mode: str
    workflow_name: str
    workflow_path: Path
    params: Dict[str, dict]
    input_images: Dict[str, Path]
    model_keys: List[str]
    base_label: str
    base_independent: bool


def _edit_workflow_path(name: str) -> Path:
    return WORKFLOWS_DIR / f"{name}.json"


def _edit_seed() -> int:
    return random.randint(0, 2**32 - 1)


def _build_inpaint_plan(input_path: Path, mask_path: Path, prompt: str, size: Tuple[int, int]) -> _EditPlan:
    """FLUX.1-Fill-dev fp8 inpaint driven by the frontend's PAINTED mask (white
    = the region to regenerate). Both image and mask are resized to the same
    working resolution so they stay pixel-aligned."""
    width, height = _edit_working_size(size)
    params = {
        "title:Positive Prompt": {"text": prompt},
        "title:Flux Guidance": {"guidance": config.IMAGE_STUDIO_EDIT_INPAINT_GUIDANCE},
        "title:Sampler": {
            "seed": _edit_seed(),
            "steps": config.IMAGE_STUDIO_EDIT_INPAINT_STEPS,
            "denoise": config.IMAGE_STUDIO_EDIT_INPAINT_DENOISE,
        },
        "title:Resize Input": {"width": width, "height": height},
        "title:Resize Mask": {"width": width, "height": height},
    }
    return _EditPlan(
        sub_mode="inpaint",
        workflow_name="inpaint",
        workflow_path=_edit_workflow_path("inpaint"),
        params=params,
        input_images={"title:Input Image": input_path, "title:Mask Image": mask_path},
        model_keys=[config.IMAGE_STUDIO_EDIT_INPAINT_KEY],
        base_label="FLUX.1-Fill-dev fp8",
        base_independent=False,
    )


def _build_outpaint_plan(input_path: Path, prompt: str, direction: str, size: Tuple[int, int]) -> _EditPlan:
    """FLUX.1-Fill-dev fp8 outpaint: pad the (working-resolution) canvas in
    `direction` and let Fill generate the new region. The padded canvas size is
    injected into the terminal Resize Result node so the output (and the mock
    placeholder) match the extended dimensions."""
    width, height = _edit_working_size(size)
    left, top, right, bottom = _outpaint_pads(width, height, direction)
    padded_w = width + left + right
    padded_h = height + top + bottom
    params = {
        "title:Positive Prompt": {"text": prompt},
        "title:Flux Guidance": {"guidance": config.IMAGE_STUDIO_EDIT_INPAINT_GUIDANCE},
        "title:Sampler": {
            "seed": _edit_seed(),
            "steps": config.IMAGE_STUDIO_EDIT_INPAINT_STEPS,
            "denoise": config.IMAGE_STUDIO_EDIT_INPAINT_DENOISE,
        },
        "title:Resize Input": {"width": width, "height": height},
        "title:Pad For Outpaint": {
            "left": left, "top": top, "right": right, "bottom": bottom,
            "feathering": config.IMAGE_STUDIO_EDIT_OUTPAINT_FEATHER,
        },
        "title:Resize Result": {"width": padded_w, "height": padded_h},
    }
    return _EditPlan(
        sub_mode="outpaint",
        workflow_name="outpaint",
        workflow_path=_edit_workflow_path("outpaint"),
        params=params,
        input_images={"title:Input Image": input_path},
        model_keys=[config.IMAGE_STUDIO_EDIT_INPAINT_KEY],
        base_label="FLUX.1-Fill-dev fp8",
        base_independent=False,
    )


def _build_removebg_plan(input_path: Path) -> _EditPlan:
    """BiRefNet background removal -> transparent PNG. **Base-independent**: the
    recipe loads NO Flux checkpoint, so only `image_removebg` (~1GB) is made
    resident."""
    return _EditPlan(
        sub_mode="removebg",
        workflow_name="removebg",
        workflow_path=_edit_workflow_path("removebg"),
        params={},
        input_images={"title:Input Image": input_path},
        model_keys=[config.IMAGE_STUDIO_EDIT_REMOVEBG_KEY],
        base_label="BiRefNet (base-independent)",
        base_independent=True,
    )


def _build_replacebg_plan(input_path: Path, prompt: str, size: Tuple[int, int]) -> _EditPlan:
    """Background REPLACEMENT: chain BiRefNet removal -> FLUX.1-Fill re-composition
    from `prompt`. The subject mask is inverted and Fill regenerates only the
    background region, so the subject is preserved. Loads BiRefNet + Fill."""
    width, height = _edit_working_size(size)
    params = {
        "title:Positive Prompt": {"text": prompt},
        "title:Flux Guidance": {"guidance": config.IMAGE_STUDIO_EDIT_INPAINT_GUIDANCE},
        "title:Sampler": {
            "seed": _edit_seed(),
            "steps": config.IMAGE_STUDIO_EDIT_INPAINT_STEPS,
            "denoise": config.IMAGE_STUDIO_EDIT_INPAINT_DENOISE,
        },
        "title:Resize Input": {"width": width, "height": height},
    }
    return _EditPlan(
        sub_mode="replacebg",
        workflow_name="replacebg",
        workflow_path=_edit_workflow_path("replacebg"),
        params=params,
        input_images={"title:Input Image": input_path},
        # BiRefNet removal pass + Fill re-composition (both < 16GB together).
        model_keys=[config.IMAGE_STUDIO_EDIT_REMOVEBG_KEY, config.IMAGE_STUDIO_EDIT_INPAINT_KEY],
        base_label="BiRefNet + FLUX.1-Fill-dev fp8",
        base_independent=False,
    )


def _build_upscale_plan(input_path: Path, scale: int, size: Tuple[int, int]) -> _EditPlan:
    """Real-ESRGAN 2x/4x. **Base-independent**: only `image_upscale` (~0.5GB)
    loads, NO Flux base. The scale picks the native Real-ESRGAN model, and the
    terminal ImageScale normalizes to exactly input*scale (clamped to a max
    edge so a big photo at 4x can't ask for an absurd canvas)."""
    width, height = size
    target_w, target_h = width * scale, height * scale
    max_edge = config.IMAGE_STUDIO_EDIT_UPSCALE_MAX_EDGE
    longest = max(target_w, target_h)
    if longest > max_edge:
        shrink = max_edge / longest
        target_w = max(1, int(target_w * shrink))
        target_h = max(1, int(target_h * shrink))
    model_name = config.IMAGE_STUDIO_EDIT_UPSCALE_MODELS[scale]
    params = {
        "title:Load Upscaler": {"model_name": model_name},
        "title:Resize To Target": {"width": target_w, "height": target_h},
    }
    return _EditPlan(
        sub_mode="upscale",
        workflow_name="upscale",
        workflow_path=_edit_workflow_path("upscale"),
        params=params,
        input_images={"title:Input Image": input_path},
        model_keys=[config.IMAGE_STUDIO_EDIT_UPSCALE_KEY],
        base_label="Real-ESRGAN (base-independent)",
        base_independent=True,
    )


def _build_facerestore_plan(input_path: Path, strength: float) -> _EditPlan:
    """GFPGAN face/blemish restoration with a strength (restore visibility)
    control. **Base-independent**: only `image_facerestore` (~1GB) loads, NO
    Flux base."""
    params = {"title:Restore Face (GFPGAN)": {"visibility": strength}}
    return _EditPlan(
        sub_mode="facerestore",
        workflow_name="facerestore",
        workflow_path=_edit_workflow_path("facerestore"),
        params=params,
        input_images={"title:Input Image": input_path},
        model_keys=[config.IMAGE_STUDIO_EDIT_FACERESTORE_KEY],
        base_label="GFPGAN (base-independent)",
        base_independent=True,
    )


def _run_edit_workflow(
    job: jobs.ImageJob,
    plan: _EditPlan,
    *,
    on_idle_touch: Optional[Callable[[], None]] = None,
    results_dir: Optional[Path] = None,
    complete_phase: Optional[str] = None,
    log_prefix: str = "edit",
) -> None:
    """Background worker: submit the Edit recipe via the driver and complete the
    job with the result image(s). Peak VRAM (the Model Manager estimate) is
    logged per run for the Task-2.4 "<16GB / base-independent" evidence. No
    fp8->Q5_K_S fallback here (unlike Generate): the Fill base fits 16GB and the
    base-independent tools are tiny, so an OOM would surface as a readable error.

    `on_idle_touch` / `results_dir` / `complete_phase` / `log_prefix` default to
    Edit's own (touch `_touch_edit_idle`, Edit's per-job results dir, "Done — N
    image(s)", the `"edit_"`-prefixed workflow name + `"edit ..."` log lines).
    Task 3.5's staging finishing loop reuses this function VERBATIM for its
    "Upscale" endpoint (Task 2.4's Real-ESRGAN recipe, composed verbatim) by
    overriding all four, rather than duplicating the whole function for a
    different idle-touch callback / results dir / phase string / log label."""
    manager = model_manager.get_manager()
    est = manager.estimated_vram_gb()
    log.info("%s %s job %s: %s, est peak VRAM %.2fGB (base_independent=%s)",
             log_prefix, plan.sub_mode, job.id, plan.base_label, est, plan.base_independent)
    job.update_meta(est_vram_gb=est)

    touch_idle = on_idle_touch or _touch_edit_idle

    def on_progress(event: comfy_driver.ProgressEvent) -> None:
        _apply_comfy_progress(job, event)
        touch_idle()

    try:
        images = comfy_driver.run_workflow(
            plan.workflow_path,
            plan.params or None,
            input_images=plan.input_images or None,
            on_progress=on_progress,
            save_dir=results_dir or _edit_results_dir(job.id),
            workflow_name=f"{log_prefix}_{plan.workflow_name}",
        )
    except comfy_driver.ComfyError as exc:
        log.warning("%s %s job %s failed: %s", log_prefix, plan.sub_mode, job.id, exc)
        job.fail(str(exc))
        return

    results = [_comfy_image_to_result(img, i) for i, img in enumerate(images)]
    job.update_meta(est_vram_gb=manager.estimated_vram_gb())
    default_phase = f"Done — {len(results)} image{'s' if len(results) != 1 else ''}"
    job.complete(results, phase=complete_phase or default_phase)
    log.info("%s %s job %s: %d image(s) via %s, est peak VRAM %.2fGB",
             log_prefix, plan.sub_mode, job.id, len(results), plan.base_label,
             manager.estimated_vram_gb())


def _launch_edit_job(mode: str, meta: Dict[str, Any], plan: _EditPlan, load_phase: str) -> jobs.ImageJob:
    """Register the Edit service feature, lazy-load EXACTLY this sub-mode's
    models (a real load failure surfaces as a 503 before the job starts, like
    Generate), then create + start the pollable job. `_acquire_edit_models`
    guarantees the meter shows only this sub-mode's footprint."""
    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, EDIT_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=EDIT_FEATURE)
    manager = model_manager.get_manager()
    try:
        _acquire_edit_models(manager, plan.model_keys)
    except comfy_driver.ComfyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    full_meta = dict(meta)
    full_meta.update(
        {
            "base": plan.base_label,
            "base_independent": plan.base_independent,
            "model_keys": list(plan.model_keys),
        }
    )
    job = jobs.new_job(mode, product_id=PRODUCT_ID, meta=full_meta)
    job.mark_running(phase=load_phase)
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)
    jobs.run_in_thread(job, lambda: _run_edit_workflow(job, plan))
    log.info("image_studio: started edit '%s' job %s (keys=%s, base_independent=%s)",
             mode, job.id, plan.model_keys, plan.base_independent)
    return job


class InpaintRequest(BaseModel):
    """`01_PROJECT_DESIGN.md` §4.2b "Inpaint / outpaint". `outpaint=false`
    (default) is mask-brush inpainting: `mask` is the frontend canvas's painted
    PNG (white = the region to regenerate) and is REQUIRED. `outpaint=true`
    extends the canvas in `direction` (the mask is generated from the padding,
    so no painted mask is needed). `prompt` guides what the region becomes (may
    be empty for a context-aware fill)."""

    image: str
    mask: Optional[str] = None
    prompt: str = ""
    outpaint: bool = False
    direction: Literal["up", "down", "left", "right", "all"] = "all"


@router.post("/inpaint", response_model=JobResponse)
def inpaint(payload: InpaintRequest) -> JobResponse:
    """Inpaint (painted mask) or outpaint (canvas padding) on FLUX.1-Fill-dev
    fp8. Loads the Fill base through the Model Manager and runs the matching
    recipe via the driver."""
    data, mime, size = _decode_uploaded_image(payload.image)
    prompt = payload.prompt.strip()
    input_path = _persist_edit_input(data, mime, "edit_input")

    if payload.outpaint:
        plan = _build_outpaint_plan(input_path, prompt, payload.direction, size)
        meta = {
            "sub_mode": "outpaint", "prompt": prompt or None,
            "outpaint": True, "direction": payload.direction,
        }
        job = _launch_edit_job("outpaint", meta, plan, "Loading FLUX.1-Fill (fp8)…")
        return _to_response(job)

    # Inpaint requires the painted mask -- the whole point is that it respects
    # the brushed region precisely (Task 2.4 "Done when").
    if not payload.mask or not payload.mask.strip():
        raise HTTPException(
            status_code=422,
            detail="a painted mask is required for inpaint (paint the region to "
            "change on the canvas); pass outpaint=true to extend the canvas instead",
        )
    mask_data, mask_mime, _mask_size = _decode_uploaded_image(payload.mask, field="mask")
    mask_path = _persist_edit_input(mask_data, mask_mime, "edit_mask")
    plan = _build_inpaint_plan(input_path, mask_path, prompt, size)
    meta = {"sub_mode": "inpaint", "prompt": prompt or None, "outpaint": False}
    job = _launch_edit_job("inpaint", meta, plan, "Loading FLUX.1-Fill (fp8)…")
    return _to_response(job)


class RemoveBgRequest(BaseModel):
    image: str
    replace: bool = False
    prompt: Optional[str] = None


@router.post("/removebg", response_model=JobResponse)
def removebg(payload: RemoveBgRequest) -> JobResponse:
    """Background removal (BiRefNet -> transparent PNG, base-independent) or
    replacement (`replace=true`: BiRefNet removal chained into a FLUX.1-Fill
    re-composition from `prompt`). Removal loads NO Flux base -- only the small
    BiRefNet tool -- so the meter never shows an 11GB footprint for a plain
    remove-background."""
    prompt = (payload.prompt or "").strip()
    if payload.replace and not prompt:
        raise HTTPException(status_code=422, detail="prompt is required when replace=true")
    data, mime, size = _decode_uploaded_image(payload.image)
    input_path = _persist_edit_input(data, mime, "edit_input")

    if payload.replace:
        plan = _build_replacebg_plan(input_path, prompt, size)
        meta = {"sub_mode": "replacebg", "prompt": prompt, "replace": True}
        job = _launch_edit_job("replacebg", meta, plan, "Loading BiRefNet + FLUX.1-Fill…")
    else:
        plan = _build_removebg_plan(input_path)
        meta = {"sub_mode": "removebg", "replace": False}
        job = _launch_edit_job("removebg", meta, plan, "Loading BiRefNet…")
    return _to_response(job)


class UpscaleRequest(BaseModel):
    image: str
    scale: Literal[2, 4] = 2


@router.post("/upscale", response_model=JobResponse)
def upscale(payload: UpscaleRequest) -> JobResponse:
    """2x/4x upscale via Real-ESRGAN. **Base-independent**: loads only the small
    `image_upscale` tool, NO Flux base -- verify on the meter (Task 2.4 "Done
    when": plain upscale never pulls 11GB of fp8 into VRAM)."""
    data, mime, size = _decode_uploaded_image(payload.image)
    input_path = _persist_edit_input(data, mime, "edit_input")
    plan = _build_upscale_plan(input_path, int(payload.scale), size)
    meta = {"sub_mode": "upscale", "scale": int(payload.scale)}
    job = _launch_edit_job("upscale", meta, plan, "Loading Real-ESRGAN…")
    return _to_response(job)


class FaceRestoreRequest(BaseModel):
    image: str
    strength: float = config.IMAGE_STUDIO_EDIT_FACERESTORE_DEFAULT_STRENGTH


@router.post("/facerestore", response_model=JobResponse)
def facerestore(payload: FaceRestoreRequest) -> JobResponse:
    """Face/blemish restoration via GFPGAN with a strength control.
    **Base-independent**: loads only the small `image_facerestore` tool, NO Flux
    base."""
    data, mime, size = _decode_uploaded_image(payload.image)
    strength = max(0.0, min(1.0, float(payload.strength)))
    input_path = _persist_edit_input(data, mime, "edit_input")
    plan = _build_facerestore_plan(input_path, strength)
    meta = {"sub_mode": "facerestore", "strength": strength}
    job = _launch_edit_job("facerestore", meta, plan, "Loading GFPGAN…")
    return _to_response(job)


# ===========================================================================
# Enhance -- one-click photo enhancer (owner request, 2026-12-08)
# ===========================================================================
# A fixed chain, each step optional (see enhance.py for the CPU steps):
#   1-3. exposure/colour, denoise, sharpen -- CPU, no model loaded;
#   4.   AI detail -- Generate's img2img recipe on the fp8 base at a LOW denoise;
#   5.   face restore -- Edit's GFPGAN recipe;
#   6.   upscale -- Edit's Real-ESRGAN recipe, to scale x the ORIGINAL size.
# Each model step makes EXACTLY its own key resident (`_acquire_edit_models`),
# so the chain never stacks the Flux base with the small tools. With AI detail
# and face restore off and scale 1 the whole job is CPU-only.

ENHANCE_FEATURE = EDIT_FEATURE  # same service-style idle window as Edit


@dataclass
class _EnhancePlan:
    input_path: Path
    original_size: Tuple[int, int]
    options: enhance.EnhanceOptions


def _enhance_step_progress(job: jobs.ImageJob, label: str, low: float, high: float):
    """A ComfyUI progress callback that maps the step's sampler progress into
    the [low, high] slice of the whole Enhance job's bar."""

    def on_progress(event: comfy_driver.ProgressEvent) -> None:
        if event.type == "progress" and event.max:
            job.update(
                progress=low + (high - low) * (event.value / event.max),
                phase=f"{label}… step {event.value}/{event.max}",
            )
        elif event.type == "executed":
            job.update(progress=high, phase=f"{label}… saving")
        _touch_edit_idle()

    return on_progress


def _enhance_model_step(
    job: jobs.ImageJob,
    *,
    label: str,
    key: str,
    workflow: str,
    params: Dict[str, dict],
    current: Path,
    band: Tuple[float, float],
    used: List[str],
) -> Path:
    """Run one ComfyUI step of the Enhance chain on `current` and return the
    path of its output (saved to the session temp folder)."""
    job.update(progress=band[0], phase=f"Loading for {label.lower()}…")
    _acquire_edit_models(model_manager.get_manager(), [key])
    used.append(key)
    images = comfy_driver.run_workflow(
        _edit_workflow_path(workflow),
        params,
        input_images={"title:Input Image": current},
        on_progress=_enhance_step_progress(job, label, *band),
        save_dir=_edit_results_dir(job.id),
        workflow_name=f"enhance_{workflow}",
    )
    if not images:
        raise comfy_driver.ComfyError(f"{label} produced no image")
    return session.get_store().save_upload(PRODUCT_ID, f"enhance_{workflow}.png", images[0].data)


def _run_enhance_job(job: jobs.ImageJob, plan: _EnhancePlan) -> None:
    options = plan.options
    store = session.get_store()
    used: List[str] = []
    target = enhance.upscale_target(plan.original_size, options.scale)

    # Steps 1-3 on the CPU.
    job.update(progress=0.02, phase="Fixing exposure, colour and noise…")
    local = enhance.run_local_steps(enhance.load_upright(plan.input_path), options)
    applied = list(local.applied)
    current = store.save_upload(PRODUCT_ID, "enhance_local.png", _png_bytes(local.image))
    current_size = local.image.size
    _touch_edit_idle()

    # Bands of the progress bar for the model steps that will run.
    steps = [name for name, on in (
        ("detail", options.ai_detail),
        ("face", options.face_restore),
        ("upscale", enhance.esrgan_factor(current_size, target) > 0 or options.ai_detail or options.face_restore),
    ) if on]
    edges = [0.15 + 0.85 * i / max(1, len(steps)) for i in range(len(steps) + 1)]
    band = dict(zip(steps, zip(edges, edges[1:])))

    try:
        if options.ai_detail:
            width, height = _edit_working_size(current_size)
            current = _enhance_model_step(
                job, label="AI detail", key=config.IMAGE_STUDIO_GEN_PRIMARY_KEY,
                workflow="generate_i2i",
                params={
                    "title:Positive Prompt": {
                        "text": options.detail_prompt or config.IMAGE_STUDIO_ENHANCE_DETAIL_PROMPT
                    },
                    "title:Flux Guidance": {"guidance": config.IMAGE_STUDIO_ENHANCE_DETAIL_GUIDANCE},
                    "title:Sampler": {
                        "seed": _edit_seed(),
                        "steps": config.IMAGE_STUDIO_ENHANCE_DETAIL_STEPS,
                        "denoise": options.detail_strength,
                    },
                    "title:Resize Input": {"width": width, "height": height},
                },
                current=current, band=band["detail"], used=used,
            )
            applied.append(f"AI detail ({options.detail_strength:.2f})")
        if options.face_restore:
            current = _enhance_model_step(
                job, label="Face restore", key=config.IMAGE_STUDIO_EDIT_FACERESTORE_KEY,
                workflow="facerestore",
                params={"title:Restore Face (GFPGAN)": {"visibility": options.face_strength}},
                current=current, band=band["face"], used=used,
            )
            applied.append("face restore")
        with Image.open(current) as opened:
            current_size = opened.size
        factor = enhance.esrgan_factor(current_size, target)
        if factor:
            current = _enhance_model_step(
                job, label="Upscale", key=config.IMAGE_STUDIO_EDIT_UPSCALE_KEY,
                workflow="upscale",
                params={
                    "title:Load Upscaler": {"model_name": config.IMAGE_STUDIO_EDIT_UPSCALE_MODELS[factor]},
                    "title:Resize To Target": {"width": target[0], "height": target[1]},
                },
                current=current, band=band.get("upscale", (0.15, 1.0)), used=used,
            )
            applied.append(f"upscale (Real-ESRGAN {factor}x)")
    except comfy_driver.ComfyError as exc:
        log.warning("enhance job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    with Image.open(current) as opened:
        final = opened.copy()
    if final.size != target:
        # A small step down (or the CPU-only path at scale 1 after a shrink)
        # needs no model: Lanczos to the exact target.
        final = final.resize(target, Image.LANCZOS)
    data = _png_bytes(final)
    result = jobs.ImageResult(
        index=0, filename=f"enhanced_{job.id}.png", mime="image/png",
        data_url=vlm.image_bytes_to_data_url(data, "image/png"),
    )
    manager = model_manager.get_manager()
    job.update_meta(
        applied=applied, stats=local.stats, models_used=used,
        output_size=list(final.size), base_independent=(config.IMAGE_STUDIO_GEN_PRIMARY_KEY not in used),
        est_vram_gb=manager.estimated_vram_gb(),
    )
    job.complete([result], phase=f"Done — {final.width}x{final.height}")
    log.info("enhance job %s: %s -> %dx%d (models %s)", job.id, ", ".join(applied) or "no change",
             final.width, final.height, used or "none")


def _png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class EnhanceRequest(BaseModel):
    image: str
    auto_fix: bool = True
    denoise: Literal["off", "light", "strong"] = "light"
    sharpen: float = 0.35
    face_restore: bool = False
    face_strength: float = config.IMAGE_STUDIO_EDIT_FACERESTORE_DEFAULT_STRENGTH
    ai_detail: bool = False
    detail_strength: float = config.IMAGE_STUDIO_ENHANCE_DETAIL_DEFAULT
    detail_prompt: str = ""
    scale: Literal[1, 2, 4] = config.IMAGE_STUDIO_ENHANCE_DEFAULT_SCALE


@router.post("/enhance", response_model=JobResponse)
def enhance_photo(payload: EnhanceRequest) -> JobResponse:
    """One-click enhance: exposure/colour, denoise and sharpen on the CPU, then
    the optional model steps (AI detail on Flux fp8, GFPGAN face restore) and a
    Real-ESRGAN upscale to 1x/2x/4x the original. Models load one step at a
    time inside the job, never stacked."""
    data, mime, _size = _decode_uploaded_image(payload.image)
    size = enhance.load_upright(io.BytesIO(data)).size  # EXIF-rotated phone photos
    options = enhance.EnhanceOptions.build(
        auto_fix=payload.auto_fix, denoise=payload.denoise, sharpen=payload.sharpen,
        face_restore=payload.face_restore, face_strength=payload.face_strength,
        ai_detail=payload.ai_detail, detail_strength=payload.detail_strength,
        detail_prompt=payload.detail_prompt, scale=int(payload.scale),
    )
    if not (options.auto_fix or options.denoise != "off" or options.sharpen > 0
            or options.face_restore or options.ai_detail or options.scale > 1):
        raise HTTPException(status_code=422, detail="every Enhance step is switched off")
    input_path = _persist_edit_input(data, mime, "enhance_input")
    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, ENHANCE_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=ENHANCE_FEATURE)
    meta = {"sub_mode": "enhance", "input_size": list(size),
            "target_size": list(enhance.upscale_target(size, options.scale))}
    meta.update(options.to_meta())
    job = jobs.new_job("enhance", product_id=PRODUCT_ID, meta=meta)
    job.mark_running(phase="Starting…")
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)
    jobs.run_in_thread(job, lambda: _run_enhance_job(job, _EnhancePlan(input_path, size, options)))
    log.info("image_studio: started 'enhance' job %s (%s)", job.id, options.to_meta())
    return _to_response(job)


# ===========================================================================
# Control-heavy tasks on GGUF Q5_K_S -- sketch-to-image + style transfer
# (Task 2.5, REAL ComfyUI path: Flux.1-dev GGUF Q5_K_S + ControlNet [+IP-Adapter])
# ===========================================================================
# The two Phase-2 tasks the "One Model & Format Rule" (`01_PROJECT_DESIGN.md`
# §4.2b) forces onto the **GGUF Q5_K_S** base (`image_control`) rather than fp8:
# base + a ControlNet (+ IP-Adapter) on fp8 busts 16GB, but on Q5_K_S it lands
# ~13-15GB and fits (§4.3 "Why the split exists"). This establishes the Q5_K_S +
# ControlNet(+IP-Adapter) stack and the **sequential-pass** pattern Phase 3
# (Virtual Staging) reuses.
#
#   * sketch-to-image (`/sketch`) -- a rough sketch -> a coherent render, driven
#     by MistoLine (lineart/MLSD, the architecture-focused default) OR ControlNet
#     Union Pro 2.0, with an MLSD/lineart controlnet_aux preprocessor. Single
#     ControlNet pass; peak ~= base + ControlNet (~13GB).
#   * style transfer (`/style`) -- Union ControlNet (soft-edge/depth from the
#     CONTENT image) + a style prompt; an OPTIONAL style-reference image adds
#     IP-Adapter. When ControlNet AND IP-Adapter would stack at 1024px they are
#     run as **sequential passes** (structure pass, then style pass) exactly as
#     the design prescribes, so the two control models never co-reside -- peak
#     stays ~= base + max(ControlNet, IP-Adapter) instead of base + both.
#
# OOM fallback (§4.3): on a CUDA OOM the SAME recipe is retried with the loader's
# `unet_name` swapped Q5_K_S -> **Q4_K_M** (~6.9GB) -- a filename injection, not a
# second recipe (contrast Generate's fp8->Q5_K_S loader-NODE swap). Peak VRAM (an
# estimate from config component footprints) is logged per run/pass; the REAL
# peak is a Phase-8 measurement (docs/DEFERRED_VERIFICATION.md).

WORKFLOWS_SKETCH_MISTOLINE = "sketch"
WORKFLOWS_SKETCH_UNION = "sketch_union"
WORKFLOWS_STYLE_CN = "style_cn"
WORKFLOWS_STYLE_CN_IP = "style_cn_ip"

# The sandbox-only forced-OOM sentinel node id for the control recipes (mirrors
# Generate's _MOCK_OOM_NODE_ID; see _should_force_cn_mock_oom).
_MOCK_CN_OOM_NODE_ID = "__mock_cn_oom__"


def _touch_control_idle() -> None:
    """Re-touch the control (sketch/style) service idle window (mirrors
    `_touch_edit_idle`) so a slow multi-pass Q5_K_S render can't have the ~5-min
    window expire mid-job."""
    idle_policy.get_policy().touch(PRODUCT_ID, feature=CONTROL_FEATURE)


def _cn_base_vram_gb(base_used: str) -> float:
    """The resident base footprint estimate for the GGUF quant actually used."""
    if base_used == "Q4_K_M":
        return config.IMAGE_STUDIO_CN_Q4KM_BASE_VRAM_GB
    return config.IMAGE_STUDIO_CN_Q5KS_BASE_VRAM_GB


def _cn_vram_estimate(base_used: str, *, controlnet: bool, ipadapter: bool) -> float:
    """Estimated peak VRAM (GB) for one control pass = base + the control models
    resident during it. The finer, per-pass counterpart to the Model Manager's
    coarse `image_control` estimate; it is what proves a SEQUENTIAL run (base +
    one control model at a time) is lighter than a STACKED one (base + both).
    Config-driven + env-overridable so Phase 8 reconciles it against nvidia-smi."""
    total = _cn_base_vram_gb(base_used)
    if controlnet:
        total += config.IMAGE_STUDIO_CN_CONTROLNET_VRAM_GB
    if ipadapter:
        total += config.IMAGE_STUDIO_CN_IPADAPTER_VRAM_GB
    return round(total, 2)


def _control_workflow_path(name: str) -> Path:
    return WORKFLOWS_DIR / f"{name}.json"


def _q4km_variant(workflow: Dict[str, dict]) -> Dict[str, dict]:
    """Return a copy of a Q5_K_S control recipe with the diffusion loader's
    `unet_name` swapped to the lighter Q4_K_M quant -- the design's deep OOM
    fallback (§4.3). Only the `UnetLoaderGGUF` widget changes (same node, same
    graph), so ONE param set injects into both quants."""
    return comfy_driver.inject_params(
        workflow,
        {"title:Load Diffusion Model": {"unet_name": config.IMAGE_STUDIO_CN_Q4KM_UNET}},
    )


def _should_force_cn_mock_oom(width: int, height: int) -> bool:
    """Sandbox only: at/above the Q5_K_S OOM edge, force the MOCK ComfyUI to OOM
    on the Q5_K_S primary so the documented Q5_K_S->Q4_K_M fallback is exercised
    for real in the sandbox (the "force it by raising resolution" lever, mirrors
    Generate's `_should_force_mock_oom`). Never fires in real mode."""
    edge = config.IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX
    return (
        config.component_mode("comfy") == "mock"
        and edge > 0
        and max(width, height) >= edge
    )


def _cn_working_size(width: int, height: int) -> Tuple[int, int]:
    """Clamp a requested control-task canvas into [MIN_EDGE, MAX_EDGE] with each
    edge floored to a multiple of 16 (Flux latents are /16)."""
    def clamp(value: int) -> int:
        return _round_down_16(
            max(config.IMAGE_STUDIO_CN_MIN_EDGE, min(config.IMAGE_STUDIO_CN_MAX_EDGE, int(value)))
        )

    return clamp(width), clamp(height)


def _run_control_workflow(
    job: jobs.ImageJob,
    *,
    workflow_name: str,
    workflow_path: Path,
    params: Dict[str, dict],
    input_images: Dict[str, Path],
    on_progress: Callable[[comfy_driver.ProgressEvent], None],
    save_dir: Path,
    force_base: Optional[str] = None,
    force_oom: bool = False,
    touch_idle: Optional[Callable[[], None]] = None,
) -> Tuple[List[comfy_driver.ComfyImage], str]:
    """Run ONE Q5_K_S control recipe with the Q4_K_M OOM fallback (§4.3).

    Returns `(images, base_used)` where `base_used` is `"Q5_K_S"` or `"Q4_K_M"`.
    `force_base="q4km"` skips straight to Q4_K_M (used for a later sequential
    pass once an earlier pass already downgraded, so the whole run stays on the
    lighter quant). `touch_idle` re-touches the CALLER's service idle window on
    the OOM retry (so a slow downgrade can't let the window expire mid-job);
    defaults to the sketch/style control feature, but child-face (Task 2.9)
    passes its own -- it reuses this helper but registers its own idle feature.

    This is the documented OOM-fallback contract (`comfy_driver.
    run_workflow_with_fallback`, design doc §4.3), inlined so (a) the Q5_K_S ->
    Q4_K_M swap is a `unet_name` injection on the SAME recipe rather than a second
    file, and (b) the downgrade log names the file, not the whole graph. On a
    Q5_K_S OOM ComfyUI's VRAM is freed (POST /free) BEFORE the Q4_K_M reload, so
    the OOM'd weights never stack with the retry. Non-OOM errors propagate."""
    touch_idle = touch_idle or _touch_control_idle
    if force_base == "q4km":
        wf = _q4km_variant(comfy_driver.load_workflow(workflow_path))
        images = comfy_driver.run_workflow(
            wf, params, input_images=input_images, on_progress=on_progress,
            save_dir=save_dir, workflow_name=workflow_name,
        )
        return images, "Q4_K_M"

    q5 = comfy_driver.load_workflow(workflow_path)
    primary = q5
    if force_oom:
        # Sandbox: make the mock OOM on the Q5_K_S primary so the fallback runs.
        primary = comfy_driver.add_mock_oom_sentinel(
            comfy_driver.load_workflow(workflow_path), node_id=_MOCK_CN_OOM_NODE_ID
        )
    try:
        images = comfy_driver.run_workflow(
            primary, params, input_images=input_images, on_progress=on_progress,
            save_dir=save_dir, workflow_name=workflow_name,
        )
        return images, "Q5_K_S"
    except comfy_driver.ComfyOutOfMemoryError as exc:
        log.warning("control %s job %s: Q5_K_S OOM (%s) -- freeing ComfyUI VRAM "
                    "and retrying on Q4_K_M (%s)", workflow_name, job.id,
                    exc.exception_message or "OOM", config.IMAGE_STUDIO_CN_Q4KM_UNET)
        try:
            comfy_driver.get_client().free_memory()
        except Exception:  # noqa: BLE001 -- the free is best-effort; the retry proceeds
            log.debug("free_memory before the Q4_K_M retry failed (continuing)", exc_info=True)
        touch_idle()
        job.update(phase="Q5_K_S OOM — retrying on Q4_K_M…")
        # Retry once on a CLEAN Q4_K_M copy (built from the un-sentinelled q5).
        images = comfy_driver.run_workflow(
            _q4km_variant(q5), params, input_images=input_images, on_progress=on_progress,
            save_dir=save_dir, workflow_name=workflow_name,
        )
        return images, "Q4_K_M"


# --- Sketch-to-image -------------------------------------------------------


@dataclass
class _SketchPlan:
    control: str            # "mistoline" | "union"
    preprocessor: str       # "mlsd" | "lineart" | "scribble"
    union_type: Optional[str]
    workflow_name: str
    workflow_path: Path
    params: Dict[str, dict]
    sketch_path: Path
    width: int
    height: int
    force_oom: bool


def _build_sketch_plan(
    sketch_path: Path, prompt: str, control: str, preprocessor: str, size: Tuple[int, int]
) -> _SketchPlan:
    """Sketch-to-image on Flux GGUF Q5_K_S: a controlnet_aux MLSD/lineart
    preprocessor cleans the user's sketch into a line map, and MistoLine (default,
    architecture) or Union Pro 2.0 conditions Flux on it. Single ControlNet pass
    (no IP-Adapter), generated from an empty latent guided by the lines + prompt."""
    width, height = _cn_working_size(*size)
    control_cfg = config.IMAGE_STUDIO_SKETCH_CONTROL[control]
    workflow_name = control_cfg["workflow"]
    union_type = control_cfg["union_type"]
    preprocessor_node = config.IMAGE_STUDIO_SKETCH_PREPROCESSORS[preprocessor]
    params: Dict[str, dict] = {
        "title:Positive Prompt": {"text": prompt},
        "title:Flux Guidance": {"guidance": config.IMAGE_STUDIO_SKETCH_GUIDANCE},
        "title:Sampler": {
            "seed": _edit_seed(),
            "steps": config.IMAGE_STUDIO_SKETCH_STEPS,
            "denoise": 1.0,
        },
        "title:Empty Latent": {"width": width, "height": height, "batch_size": 1},
        "title:Line Preprocessor": {"preprocessor": preprocessor_node},
        "title:Apply ControlNet": {"strength": config.IMAGE_STUDIO_SKETCH_CONTROL_STRENGTH},
    }
    # Only the Union recipe carries a SetUnionControlNetType node (MistoLine is a
    # dedicated lineart ControlNet with no union-type selector).
    if union_type is not None:
        params["title:Union Type"] = {"type": union_type}
    return _SketchPlan(
        control=control,
        preprocessor=preprocessor,
        union_type=union_type,
        workflow_name=workflow_name,
        workflow_path=_control_workflow_path(workflow_name),
        params=params,
        sketch_path=sketch_path,
        width=width,
        height=height,
        force_oom=_should_force_cn_mock_oom(width, height),
    )


def _run_sketch_job(job: jobs.ImageJob, plan: _SketchPlan) -> None:
    """Background worker: one Q5_K_S ControlNet pass (Q4_K_M on OOM). Peak VRAM
    (estimate) is logged for the Task-2.5 "<16GB" evidence."""
    manager = model_manager.get_manager()
    est = _cn_vram_estimate("Q5_K_S", controlnet=True, ipadapter=False)
    log.info("sketch job %s: Q5_K_S + %s ControlNet (%s prep), est peak VRAM "
             "%.2fGB (MM estimate %.2fGB)", job.id, plan.control, plan.preprocessor,
             est, manager.estimated_vram_gb())
    job.update_meta(est_peak_vram_gb=est, est_vram_gb=manager.estimated_vram_gb())

    def on_progress(event: comfy_driver.ProgressEvent) -> None:
        _apply_comfy_progress(job, event)
        _touch_control_idle()

    try:
        images, base_used = _run_control_workflow(
            job,
            workflow_name=f"sketch_{plan.control}",
            workflow_path=plan.workflow_path,
            params=plan.params,
            input_images={"title:Sketch Image": plan.sketch_path},
            on_progress=on_progress,
            save_dir=_edit_results_dir(job.id),
            force_oom=plan.force_oom,
        )
    except comfy_driver.ComfyError as exc:
        log.warning("sketch job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    peak = _cn_vram_estimate(base_used, controlnet=True, ipadapter=False)
    results = [_comfy_image_to_result(img, i) for i, img in enumerate(images)]
    job.update_meta(
        base=base_used, control=plan.control, preprocessor=plan.preprocessor,
        sequential_passes=False, downgraded=(base_used == "Q4_K_M"),
        est_peak_vram_gb=peak, est_vram_gb=manager.estimated_vram_gb(),
    )
    tag = " (Q4_K_M fallback)" if base_used == "Q4_K_M" else ""
    job.complete(results, phase=f"Done — {len(results)} image{'s' if len(results) != 1 else ''}{tag}")
    log.info("sketch job %s: %d image(s) via %s base, est peak VRAM %.2fGB%s "
             "(< %.0fGB: %s)", job.id, len(results), base_used, peak, tag,
             config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB, peak < config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB)


# --- Style transfer via ControlNet (+ optional IP-Adapter, sequential passes) --


@dataclass
class _StylePlan:
    structure: str          # "softedge" | "depth"
    union_type: str
    preprocessor: str
    has_style_ref: bool
    stacked_at_1024: bool
    cn_params: Dict[str, dict]
    ip_params: Dict[str, dict]
    content_path: Path
    style_ref_path: Optional[Path]
    width: int
    height: int
    force_oom: bool


def _build_style_plan(
    content_path: Path,
    style_prompt: str,
    structure: str,
    style_ref_path: Optional[Path],
    size: Tuple[int, int],
    seed: Optional[int] = None,
) -> _StylePlan:
    """Style transfer on Flux GGUF Q5_K_S: Union ControlNet extracts the CONTENT
    image's structure (soft-edge/depth) so the render preserves layout while the
    style prompt (and, optionally, a style-reference image via IP-Adapter) sets
    the look. When a style reference is supplied the ControlNet + IP-Adapter would
    stack; at/above the stack edge (1024px) they run as SEQUENTIAL passes."""
    width, height = _cn_working_size(*size)
    union_type, preprocessor_node = config.IMAGE_STUDIO_STYLE_STRUCTURE[structure]
    seed = _edit_seed() if seed is None else int(seed)
    cn_params: Dict[str, dict] = {
        "title:Positive Prompt": {"text": style_prompt},
        "title:Flux Guidance": {"guidance": config.IMAGE_STUDIO_STYLE_GUIDANCE},
        "title:Sampler": {"seed": seed, "steps": config.IMAGE_STUDIO_STYLE_STEPS, "denoise": 1.0},
        "title:Empty Latent": {"width": width, "height": height, "batch_size": 1},
        "title:Union Type": {"type": union_type},
        "title:Structure Preprocessor": {"preprocessor": preprocessor_node},
        "title:Apply ControlNet": {"strength": config.IMAGE_STUDIO_STYLE_CONTROL_STRENGTH},
    }
    # The IP-Adapter pass (pass 2) img2img-restyles pass 1's structure-preserving
    # output toward the style reference; low denoise keeps pass 1's structure.
    ip_params: Dict[str, dict] = {
        "title:Positive Prompt": {"text": style_prompt},
        "title:Flux Guidance": {"guidance": config.IMAGE_STUDIO_STYLE_GUIDANCE},
        "title:Sampler": {
            "seed": seed,
            "steps": config.IMAGE_STUDIO_STYLE_STEPS,
            "denoise": config.IMAGE_STUDIO_STYLE_IP_DENOISE,
        },
        "title:Resize Input": {"width": width, "height": height},
        "title:Load IP-Adapter": {"ipadatper": config.IMAGE_STUDIO_STYLE_IP_ADAPTER},
        "title:IP-Adapter Apply": {"ip_scale": config.IMAGE_STUDIO_STYLE_IP_WEIGHT},
    }
    return _StylePlan(
        structure=structure,
        union_type=union_type,
        preprocessor=preprocessor_node,
        has_style_ref=style_ref_path is not None,
        stacked_at_1024=max(width, height) >= config.IMAGE_STUDIO_CN_STACK_EDGE_PX,
        cn_params=cn_params,
        ip_params=ip_params,
        content_path=content_path,
        style_ref_path=style_ref_path,
        width=width,
        height=height,
        force_oom=_should_force_cn_mock_oom(width, height),
    )


def _run_style_job(job: jobs.ImageJob, plan: _StylePlan) -> None:
    """Background worker for style transfer.

    * No style reference -> a single Union-ControlNet pass (structure from the
      content image + the style prompt).
    * A style reference -> the ControlNet + IP-Adapter SEQUENTIAL passes
      (`01_PROJECT_DESIGN.md` §4.3): pass 1 is the ControlNet structure pass;
      ComfyUI's VRAM is then freed; pass 2 img2img-restyles pass 1's output
      toward the reference via IP-Adapter, with NO ControlNet loaded. The two
      control models never co-reside, so peak VRAM = base + max(ControlNet,
      IP-Adapter) instead of the stacked base + both -- the whole point of the
      pattern. Peak (estimate) + the would-be stacked peak are both logged so the
      design's "~13-15GB stacked, <16GB" prediction is verifiable."""
    manager = model_manager.get_manager()
    save_dir = _edit_results_dir(job.id)

    def on_progress(event: comfy_driver.ProgressEvent) -> None:
        _apply_comfy_progress(job, event)
        _touch_control_idle()

    # -- single pass (ControlNet only) --------------------------------------
    if not plan.has_style_ref:
        est = _cn_vram_estimate("Q5_K_S", controlnet=True, ipadapter=False)
        log.info("style job %s: single ControlNet pass (%s), est peak VRAM %.2fGB",
                 job.id, plan.structure, est)
        job.update_meta(sequential_passes=False, structure=plan.structure,
                        est_peak_vram_gb=est, est_vram_gb=manager.estimated_vram_gb())
        try:
            images, base_used = _run_control_workflow(
                job, workflow_name="style_cn", workflow_path=_control_workflow_path(WORKFLOWS_STYLE_CN),
                params=plan.cn_params, input_images={"title:Content Image": plan.content_path},
                on_progress=on_progress, save_dir=save_dir, force_oom=plan.force_oom,
            )
        except comfy_driver.ComfyError as exc:
            log.warning("style job %s failed: %s", job.id, exc)
            job.fail(str(exc))
            return
        peak = _cn_vram_estimate(base_used, controlnet=True, ipadapter=False)
        results = [_comfy_image_to_result(img, i) for i, img in enumerate(images)]
        job.update_meta(base=base_used, downgraded=(base_used == "Q4_K_M"), est_peak_vram_gb=peak)
        tag = " (Q4_K_M fallback)" if base_used == "Q4_K_M" else ""
        job.complete(results, phase=f"Done — {len(results)} image{'s' if len(results) != 1 else ''}{tag}")
        log.info("style job %s: %d image(s) via %s base, est peak VRAM %.2fGB%s",
                 job.id, len(results), base_used, peak, tag)
        return

    # -- SEQUENTIAL passes (ControlNet then IP-Adapter) ---------------------
    est_stacked = _cn_vram_estimate("Q5_K_S", controlnet=True, ipadapter=True)
    est_seq_peak = max(
        _cn_vram_estimate("Q5_K_S", controlnet=True, ipadapter=False),
        _cn_vram_estimate("Q5_K_S", controlnet=False, ipadapter=True),
    )
    log.info("style job %s: ControlNet + IP-Adapter at %dx%d -> SEQUENTIAL passes "
             "(§4.3). Est stacked-in-one-pass %.2fGB vs sequential peak %.2fGB "
             "(both < %.0fGB)", job.id, plan.width, plan.height, est_stacked,
             est_seq_peak, config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB)
    job.update_meta(
        sequential_passes=True, structure=plan.structure, stacked_at_1024=plan.stacked_at_1024,
        est_stacked_vram_gb=est_stacked, est_peak_vram_gb=est_seq_peak,
        est_vram_gb=manager.estimated_vram_gb(),
    )

    try:
        # Pass 1: ControlNet structure pass.
        job.update(phase="Pass 1/2 — structure (ControlNet)…")
        p1_images, p1_base = _run_control_workflow(
            job, workflow_name="style_cn_pass1", workflow_path=_control_workflow_path(WORKFLOWS_STYLE_CN),
            params=plan.cn_params, input_images={"title:Content Image": plan.content_path},
            on_progress=on_progress, save_dir=save_dir, force_oom=plan.force_oom,
        )
        if not p1_images:
            job.fail("style transfer pass 1 (ControlNet) produced no image")
            return

        # Persist pass 1's output so pass 2 can img2img from it, then FREE
        # ComfyUI's VRAM so the ControlNet unloads before the IP-Adapter loads --
        # this is the mechanism that keeps the two control models from co-residing.
        pass1_path = session.get_store().save_upload(PRODUCT_ID, "style_pass1.png", p1_images[0].data)
        try:
            comfy_driver.get_client().free_memory()
        except Exception:  # noqa: BLE001 -- best-effort; pass 2 proceeds regardless
            log.debug("free_memory between style passes failed (continuing)", exc_info=True)

        # Pass 2: IP-Adapter style pass (img2img from pass 1, NO ControlNet). If
        # pass 1 already downgraded to Q4_K_M, stay there for the whole run.
        job.update(phase="Pass 2/2 — style (IP-Adapter)…")
        _touch_control_idle()
        force_base = "q4km" if p1_base == "Q4_K_M" else None
        p2_images, p2_base = _run_control_workflow(
            job, workflow_name="style_cn_pass2_ip", workflow_path=_control_workflow_path(WORKFLOWS_STYLE_CN_IP),
            params=plan.ip_params,
            input_images={"title:Base Image": pass1_path, "title:Style Reference": plan.style_ref_path},
            on_progress=on_progress, save_dir=save_dir, force_base=force_base,
            # Don't force a second mock OOM once pass 1 already downgraded.
            force_oom=(plan.force_oom and force_base is None),
        )
    except comfy_driver.ComfyError as exc:
        log.warning("style job %s (sequential) failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    base_used = "Q4_K_M" if "Q4_K_M" in (p1_base, p2_base) else "Q5_K_S"
    actual_peak = max(
        _cn_vram_estimate(p1_base, controlnet=True, ipadapter=False),
        _cn_vram_estimate(p2_base, controlnet=False, ipadapter=True),
    )
    results = [_comfy_image_to_result(img, i) for i, img in enumerate(p2_images)]
    job.update_meta(
        base=base_used, downgraded=(base_used == "Q4_K_M"),
        est_peak_vram_gb=actual_peak, freed_between_passes=True,
        passes=[
            {"name": "controlnet", "base": p1_base,
             "est_vram_gb": _cn_vram_estimate(p1_base, controlnet=True, ipadapter=False)},
            {"name": "ipadapter", "base": p2_base,
             "est_vram_gb": _cn_vram_estimate(p2_base, controlnet=False, ipadapter=True)},
        ],
    )
    tag = " (Q4_K_M fallback)" if base_used == "Q4_K_M" else ""
    job.complete(
        results,
        phase=f"Done — {len(results)} image{'s' if len(results) != 1 else ''} "
              f"(sequential ControlNet+IP-Adapter{tag})",
    )
    log.info("style job %s: %d image(s) via %s (sequential), est peak VRAM %.2fGB "
             "vs stacked %.2fGB%s (< %.0fGB: %s)", job.id, len(results), base_used,
             actual_peak, est_stacked, tag, config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB,
             actual_peak < config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB)


def _launch_control_job(
    mode: str, meta: Dict[str, Any], runner: Callable[[jobs.ImageJob], None], load_phase: str
) -> jobs.ImageJob:
    """Register the control (sketch/style) service feature, lazy-load EXACTLY the
    Q5_K_S control base (`image_control`) -- unloading any warm fp8/Fill base from
    Generate/Edit first, so the meter shows only the control base -- then create +
    start the pollable job. A real load failure surfaces as a 503 before the job
    starts (mirrors Generate/Edit)."""
    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, CONTROL_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=CONTROL_FEATURE)
    manager = model_manager.get_manager()
    try:
        _acquire_edit_models(manager, [config.IMAGE_STUDIO_CONTROL_KEY])
    except comfy_driver.ComfyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    full_meta = dict(meta)
    full_meta.update({"base": "Q5_K_S", "model_keys": [config.IMAGE_STUDIO_CONTROL_KEY]})
    job = jobs.new_job(mode, product_id=PRODUCT_ID, meta=full_meta)
    job.mark_running(phase=load_phase)
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)
    jobs.run_in_thread(job, lambda: runner(job))
    log.info("image_studio: started control '%s' job %s (base=image_control Q5_K_S)", mode, job.id)
    return job


class SketchRequest(BaseModel):
    """`01_PROJECT_DESIGN.md` §4.2b "Sketch-to-image". `image` is the user's
    rough sketch (base64 data URL). `control` picks the line-control model:
    `mistoline` (default, architecture/rooms -- the MLSD-equivalent) or `union`
    (ControlNet Union Pro 2.0, general). `preprocessor` is the controlnet_aux
    line extractor: `mlsd` (straight architectural lines, default), `lineart`, or
    `scribble`. `prompt` describes the render the lines should become."""

    image: str
    prompt: str
    control: Literal["mistoline", "union"] = config.IMAGE_STUDIO_SKETCH_DEFAULT_CONTROL
    preprocessor: Literal["mlsd", "lineart", "scribble"] = config.IMAGE_STUDIO_SKETCH_DEFAULT_PREPROCESSOR
    width: int = config.IMAGE_STUDIO_CN_DEFAULT_EDGE
    height: int = config.IMAGE_STUDIO_CN_DEFAULT_EDGE


@router.post("/sketch", response_model=JobResponse)
def sketch(payload: SketchRequest) -> JobResponse:
    """Sketch-to-image on Flux GGUF Q5_K_S + ControlNet (MistoLine or Union Pro
    2.0) with an MLSD/lineart preprocessor. Loads the Q5_K_S control base through
    the Model Manager and runs a single ControlNet pass via the driver (Q4_K_M on
    OOM). A rough room sketch becomes a coherent render."""
    prompt = payload.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=422, detail="prompt must not be empty")
    data, mime, _size = _decode_uploaded_image(payload.image, field="image")
    sketch_path = _persist_edit_input(data, mime, "sketch_input")
    # The output canvas is the REQUESTED size (the sketch is resized onto it by
    # the ControlNet/preprocessor), not the sketch's own pixels -- mirrors
    # Generate honoring payload.width/height rather than the upload's size.
    plan = _build_sketch_plan(
        sketch_path, prompt, payload.control, payload.preprocessor,
        (payload.width, payload.height),
    )
    meta = {
        "sub_mode": "sketch", "prompt": prompt, "control": plan.control,
        "preprocessor": plan.preprocessor, "width": plan.width, "height": plan.height,
    }
    job = _launch_control_job(
        "sketch", meta, lambda j: _run_sketch_job(j, plan), "Loading Flux (GGUF Q5_K_S)…"
    )
    return _to_response(job)


class StyleRequest(BaseModel):
    """`01_PROJECT_DESIGN.md` §4.2b "Style transfer (ControlNet)". `image` is the
    CONTENT image whose structure is preserved; `prompt` is the target style.
    `structure` picks what the Union ControlNet extracts from the content:
    `softedge` (default) or `depth`. `style_reference` (optional) is a style image
    fed through IP-Adapter -- when present, the ControlNet + IP-Adapter run as
    SEQUENTIAL passes at 1024px so peak VRAM never stacks both control models."""

    image: str
    prompt: str
    structure: Literal["softedge", "depth"] = config.IMAGE_STUDIO_STYLE_DEFAULT_STRUCTURE
    style_reference: Optional[str] = None
    width: int = config.IMAGE_STUDIO_CN_DEFAULT_EDGE
    height: int = config.IMAGE_STUDIO_CN_DEFAULT_EDGE
    # Sampler seed for both passes; None = random per job (as before). Lets a
    # strength/adapter comparison hold everything else fixed.
    seed: Optional[int] = Field(default=None, ge=0, le=2**32 - 1)


@router.post("/style", response_model=JobResponse)
def style(payload: StyleRequest) -> JobResponse:
    """Style transfer on Flux GGUF Q5_K_S: Union ControlNet (soft-edge/depth from
    the content image) + the style prompt preserves structure while restyling; an
    optional style-reference image adds IP-Adapter, run as SEQUENTIAL passes at
    1024px (§4.3). Loads the Q5_K_S control base through the Model Manager;
    Q4_K_M on OOM."""
    prompt = payload.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=422, detail="prompt (target style) must not be empty")
    data, mime, _size = _decode_uploaded_image(payload.image, field="image")
    content_path = _persist_edit_input(data, mime, "style_content")

    style_ref_path: Optional[Path] = None
    if payload.style_reference and payload.style_reference.strip():
        ref_data, ref_mime, _ref_size = _decode_uploaded_image(
            payload.style_reference, field="style_reference"
        )
        style_ref_path = _persist_edit_input(ref_data, ref_mime, "style_reference")

    # The output canvas is the REQUESTED size (the content image is resized onto
    # it), not the content's own pixels -- and it is what the stacked-vs-sequential
    # 1024px decision keys off (mirrors Generate honoring payload.width/height).
    plan = _build_style_plan(
        content_path, prompt, payload.structure, style_ref_path,
        (payload.width, payload.height), seed=payload.seed,
    )
    meta = {
        "sub_mode": "style", "prompt": prompt, "structure": plan.structure,
        "has_style_ref": plan.has_style_ref, "width": plan.width, "height": plan.height,
        "seed": plan.cn_params["title:Sampler"]["seed"],
    }
    job = _launch_control_job(
        "style", meta, lambda j: _run_style_job(j, plan), "Loading Flux (GGUF Q5_K_S)…"
    )
    return _to_response(job)


# ===========================================================================
# Try-On -- CatVTON-Flux on FLUX.1-Fill-dev  (Task 2.6, REAL ComfyUI path)
# ===========================================================================
# Virtual try-on (`01_PROJECT_DESIGN.md` §4.2 "Try-On", §4.2b "Virtual try-on"):
# person photo + garment image -> the garment worn, via the **CatVTON-Flux LoRA**
# on the **FLUX.1-Fill-dev fp8** base (`image_inpaint`, shared with Edit). The
# risk-register note prefers CatVTON over IDM-VTON on 16GB precisely because it is
# a small LoRA on a base already in the bundle (full IDM-VTON weights need ~40GB),
# so the meter shows the ~11GB Fill base and nothing more -- <16GB throughout.
#
# CatVTON is an *inpainting* try-on: it regenerates the person's clothing region
# (the "agnostic mask") conditioned on the garment, which is concatenated beside
# the person so the model can copy its texture (workflows/tryon.json). Two mask
# sources (design: "automatic first, with a manual mask-brush fallback"):
#   * automatic -- `tryon_prep.build_agnostic_mask` detects the clothing region by
#     garment category (mask/densepose-style prep; real via the SCHP+DensePose
#     `tryon_mask.json` recipe, mock via a geometric mask -- see tryon_prep.py);
#   * manual    -- the painted mask from the Task 2.4 canvas, passed as `mask`.
# The clothes-designer flow (§4.2) is a frontend orchestration: the "design a
# garment" sub-pane generates a garment via the Generate T2I recipe (POST
# /generate) and feeds the result into the garment slot in one click -- no new
# endpoint, it reuses the proven Generate plumbing.


@dataclass
class _TryOnPlan:
    """One try-on submission's validated plan: the working resolution, the
    injected recipe params, the input image paths, the resolved garment category,
    and the manual mask path (None -> auto-detect the clothing region)."""

    category: str
    prompt: str
    person_path: Path
    garment_path: Path
    manual_mask_path: Optional[Path]
    width: int
    height: int
    params: Dict[str, dict]


def _touch_tryon_idle() -> None:
    """Re-touch the Try-On service idle window (mirrors `_touch_edit_idle`) so a
    slow mask-prep + Fill inpaint can't have the ~5-min window expire mid-job."""
    idle_policy.get_policy().touch(PRODUCT_ID, feature=TRYON_FEATURE)


def _tryon_working_size(size: Tuple[int, int]) -> Tuple[int, int]:
    """The PERSON canvas resolution the try-on runs at: `size` scaled to fit
    `IMAGE_STUDIO_TRYON_MAX_EDGE`, each edge floored to a multiple of 16. Kept
    conservative because CatVTON concatenates the garment beside the person, so
    the combined canvas is ~2x wide -- this keeps the doubled canvas within 16GB
    on the Fill base."""
    width, height = size
    if width <= 0 or height <= 0:
        edge = _round_down_16(config.IMAGE_STUDIO_TRYON_MAX_EDGE)
        return edge, edge
    max_edge = config.IMAGE_STUDIO_TRYON_MAX_EDGE
    scale = min(1.0, max_edge / max(width, height))
    return _round_down_16(width * scale), _round_down_16(height * scale)


def _build_tryon_plan(
    person_path: Path,
    garment_path: Path,
    manual_mask_path: Optional[Path],
    category: str,
    prompt: str,
    person_size: Tuple[int, int],
) -> _TryOnPlan:
    """Map a try-on request onto the CatVTON-Flux recipe's injection targets.
    Person, garment, and mask are all resized to the same working resolution so
    they stay pixel-aligned in the concat; the combined zero-mask canvas is twice
    the working width (person half + garment half), and the terminal crop pulls
    the person half back out at the working resolution."""
    width, height = _tryon_working_size(person_size)
    params: Dict[str, dict] = {
        "title:Positive Prompt": {"text": prompt},
        "title:Flux Guidance": {"guidance": config.IMAGE_STUDIO_TRYON_GUIDANCE},
        "title:Sampler": {
            "seed": _edit_seed(),
            "steps": config.IMAGE_STUDIO_TRYON_STEPS,
            "denoise": config.IMAGE_STUDIO_TRYON_DENOISE,
        },
        "title:Apply CatVTON LoRA": {
            "lora_name": config.IMAGE_STUDIO_TRYON_LORA,
            "strength_model": config.IMAGE_STUDIO_TRYON_LORA_STRENGTH,
        },
        "title:Resize Person": {"width": width, "height": height},
        "title:Resize Garment": {"width": width, "height": height},
        "title:Resize Mask": {"width": width, "height": height},
        "title:Combined Zero Mask": {"width": width * 2, "height": height},
        "title:Crop Person": {"width": width, "height": height},
    }
    return _TryOnPlan(
        category=category,
        prompt=prompt,
        person_path=person_path,
        garment_path=garment_path,
        manual_mask_path=manual_mask_path,
        width=width,
        height=height,
        params=params,
    )


def _run_tryon_job(job: jobs.ImageJob, plan: _TryOnPlan) -> None:
    """Background worker: (1) resolve the agnostic mask -- the painted manual mask
    if supplied, else auto-detect the clothing region via `tryon_prep`; (2) run
    the CatVTON-Flux masked inpaint (`tryon.json`: FLUX.1-Fill-dev fp8 + the
    CatVTON LoRA, garment concatenated beside the person). Peak VRAM (the Model
    Manager estimate) is logged for the Task-2.6 "<16GB" evidence."""
    manager = model_manager.get_manager()
    save_dir = _edit_results_dir(job.id)
    est = manager.estimated_vram_gb()
    log.info("tryon job %s: FLUX.1-Fill-dev fp8 + CatVTON LoRA, category=%s, "
             "mask=%s, est peak VRAM %.2fGB", job.id, plan.category,
             "manual" if plan.manual_mask_path else "auto", est)
    job.update_meta(est_vram_gb=est)

    def on_progress(event: comfy_driver.ProgressEvent) -> None:
        _apply_comfy_progress(job, event)
        _touch_tryon_idle()

    # -- Step 1: the agnostic mask (clothing region to regenerate) --------------
    try:
        if plan.manual_mask_path is not None:
            job.update(phase="Using the painted mask…")
            mask_path = plan.manual_mask_path  # already uniquely named via save_upload
            mask_source = "manual"
        else:
            job.update(phase="Detecting the clothing region…")
            auto_mask = tryon_prep.build_agnostic_mask(
                plan.person_path, category=plan.category, out_dir=save_dir,
                on_progress=on_progress,
            )
            # Give the auto mask a UNIQUE upload basename. ComfyUI's input/ dir is
            # flat and keyed on filename (upload_image overwrites by name), so the
            # helper's fixed "auto_mask.png" could let a concurrent try-on clobber
            # this job's mask in ComfyUI. save_upload auto-suffixes to a unique name,
            # exactly like the person/garment inputs, so each job's mask is distinct.
            mask_path = session.get_store().save_upload(
                PRODUCT_ID, "tryon_auto_mask.png", auto_mask.read_bytes()
            )
            mask_source = "auto"
            # Real mode: the SCHP/DensePose parsing models are cached in ComfyUI's
            # VRAM after the mask recipe. Free them before the Fill inpaint so they
            # don't co-reside with the ~11GB Fill base at peak (mirrors the
            # style-transfer sequential passes, §4.3). No-op / nothing loaded in mock.
            if config.component_mode("comfy") == "real":
                try:
                    comfy_driver.get_client().free_memory()
                except Exception:  # noqa: BLE001 -- best-effort; the inpaint proceeds
                    log.debug("free_memory after mask prep failed (continuing)", exc_info=True)
    except comfy_driver.ComfyError as exc:
        log.warning("tryon job %s: mask prep failed: %s", job.id, exc)
        job.fail(f"clothing-region detection failed: {exc}")
        return
    job.update_meta(mask_source=mask_source, category=plan.category)
    _touch_tryon_idle()

    # -- Step 2: the CatVTON-Flux masked inpaint --------------------------------
    try:
        images = comfy_driver.run_workflow(
            WORKFLOWS_DIR / "tryon.json",
            plan.params,
            input_images={
                "title:Person Image": plan.person_path,
                "title:Garment Image": plan.garment_path,
                "title:Mask Image": mask_path,
            },
            on_progress=on_progress,
            save_dir=save_dir,
            workflow_name="tryon",
        )
    except comfy_driver.ComfyError as exc:
        log.warning("tryon job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    results = [_comfy_image_to_result(img, i) for i, img in enumerate(images)]
    job.update_meta(est_vram_gb=manager.estimated_vram_gb(), base="FLUX.1-Fill-dev fp8 + CatVTON LoRA")
    job.complete(
        results,
        phase=f"Done — {len(results)} try-on result{'s' if len(results) != 1 else ''}",
    )
    log.info("tryon job %s: %d image(s) via FLUX.1-Fill + CatVTON LoRA (mask=%s), "
             "est peak VRAM %.2fGB", job.id, len(results), mask_source,
             manager.estimated_vram_gb())


def run_tryon_pass(
    person_path: Path,
    garment_path: Path,
    mask_path: Path,
    *,
    category: str,
    prompt: str,
    save_dir: Path,
    on_progress: Optional[Callable[[comfy_driver.ProgressEvent], None]] = None,
    workflow_name: str = "tryon",
) -> List[comfy_driver.ComfyImage]:
    """One CatVTON-Flux pass with a ready mask -- the same plan and recipe as
    the Try-On mode's step 2. The caller has already acquired
    `IMAGE_STUDIO_TRYON_KEY`. Used by Atelier's Clothes Designer (2026-12-08),
    which chains one pass per garment piece."""
    with Image.open(person_path) as img:
        person_size = img.size
    plan = _build_tryon_plan(person_path, garment_path, mask_path, category, prompt, person_size)
    return comfy_driver.run_workflow(
        WORKFLOWS_DIR / "tryon.json",
        plan.params,
        input_images={
            "title:Person Image": person_path,
            "title:Garment Image": garment_path,
            "title:Mask Image": mask_path,
        },
        on_progress=on_progress,
        save_dir=save_dir,
        workflow_name=workflow_name,
    )


class TryOnRequest(BaseModel):
    """`01_PROJECT_DESIGN.md` §4.2b "Virtual try-on". `person_image` +
    `garment_image` are base64 data URLs. `category` picks which body region the
    agnostic mask covers (`upper` / `lower` / `overall`). `mask` (optional) is the
    painted mask-brush PNG from the Task 2.4 canvas -- when present it is used
    directly (the manual fallback); when absent the clothing region is
    auto-detected. `prompt` (optional) overrides the category's fill caption."""

    person_image: str
    garment_image: str
    category: str = config.IMAGE_STUDIO_TRYON_DEFAULT_CATEGORY
    mask: Optional[str] = None
    prompt: Optional[str] = None


@router.post("/tryon", response_model=JobResponse)
def tryon(payload: TryOnRequest) -> JobResponse:
    """Virtual try-on on FLUX.1-Fill-dev fp8 + the CatVTON-Flux LoRA. Loads the
    Fill base through the Model Manager (service policy), builds the agnostic mask
    (auto, or the painted manual mask), and runs the CatVTON masked inpaint via
    the driver. Returns a pollable job."""
    person_data, person_mime, person_size = _decode_uploaded_image(
        payload.person_image, field="person_image"
    )
    garment_data, garment_mime, _garment_size = _decode_uploaded_image(
        payload.garment_image, field="garment_image"
    )
    try:
        category = tryon_prep.resolve_category(payload.category)
    except tryon_prep.TryOnCategoryError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    person_path = _persist_edit_input(person_data, person_mime, "tryon_person")
    garment_path = _persist_edit_input(garment_data, garment_mime, "tryon_garment")
    manual_mask_path: Optional[Path] = None
    if payload.mask and payload.mask.strip():
        mask_data, mask_mime, _mask_size = _decode_uploaded_image(payload.mask, field="mask")
        manual_mask_path = _persist_edit_input(mask_data, mask_mime, "tryon_mask")

    prompt = (payload.prompt or "").strip() or tryon_prep.garment_prompt(category)
    plan = _build_tryon_plan(
        person_path, garment_path, manual_mask_path, category, prompt, person_size
    )

    # Service policy: register the Try-On feature, touch its idle window, and
    # lazy-load EXACTLY the Fill base -- unloading any warm fp8/Q5_K_S base from
    # Generate/Edit/Control first, so the meter shows only the try-on footprint.
    # A real load failure surfaces as a clean 503 before the job starts.
    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, TRYON_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=TRYON_FEATURE)
    manager = model_manager.get_manager()
    try:
        _acquire_edit_models(manager, [config.IMAGE_STUDIO_TRYON_KEY])
    except comfy_driver.ComfyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    job = jobs.new_job(
        "tryon", product_id=PRODUCT_ID,
        meta={
            "sub_mode": "tryon", "category": category,
            "mask_source": "manual" if manual_mask_path else "auto",
            "prompt": prompt, "base": "FLUX.1-Fill-dev fp8 + CatVTON LoRA",
            "model_keys": [config.IMAGE_STUDIO_TRYON_KEY],
        },
    )
    job.mark_running(phase="Loading FLUX.1-Fill + CatVTON LoRA…")
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)
    jobs.run_in_thread(job, lambda: _run_tryon_job(job, plan))
    log.info("image_studio: started 'tryon' job %s (category=%s, mask=%s)",
             job.id, category, "manual" if manual_mask_path else "auto")
    return _to_response(job)


class TryOnMaskRequest(BaseModel):
    person_image: str
    category: str = config.IMAGE_STUDIO_TRYON_DEFAULT_CATEGORY


class TryOnMaskResponse(BaseModel):
    mask: str
    width: int
    height: int
    category: str


@router.post("/tryon/mask", response_model=TryOnMaskResponse)
def tryon_mask(payload: TryOnMaskRequest) -> TryOnMaskResponse:
    """Auto-detect the clothing region on the person photo and return the agnostic
    mask (white = the region try-on regenerates) so the frontend can show it and
    let the user accept it or switch to the manual mask-brush fallback. Loads NO
    Fill base -- only the small mask/densepose prep (mock: pure Pillow; real: the
    SCHP+DensePose recipe) -- so previewing a mask never pulls the 11GB base."""
    person_data, person_mime, person_size = _decode_uploaded_image(
        payload.person_image, field="person_image"
    )
    try:
        category = tryon_prep.resolve_category(payload.category)
    except tryon_prep.TryOnCategoryError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    person_path = _persist_edit_input(person_data, person_mime, "tryon_person")
    # A unique per-request dir so concurrent previews never read back each other's
    # mask (the helper writes a fixed basename; the dir keeps them distinct).
    out_dir = session.get_store().temp_dir(PRODUCT_ID) / "results" / f"mask_preview_{uuid.uuid4().hex[:8]}"
    try:
        mask_path = tryon_prep.build_agnostic_mask(
            person_path, category=category, out_dir=out_dir
        )
    except comfy_driver.ComfyError as exc:
        # Real mode: the SCHP/DensePose recipe needs the ComfyUI engine running
        # (started when a try-on job runs). Surface as a readable 503.
        raise HTTPException(
            status_code=503,
            detail=f"automatic masking is unavailable ({exc}); submit a try-on to "
            f"start the engine, or paint a mask manually",
        ) from exc

    return TryOnMaskResponse(
        mask=vlm.image_bytes_to_data_url(mask_path.read_bytes(), "image/png"),
        width=person_size[0],
        height=person_size[1],
        category=category,
    )


# ===========================================================================
# Custom Subject -- train (Task 2.7, FluxGym + VLM captioning) [REAL]
#                    + infer (Task 2.8, Flux fp8)
# ===========================================================================
# The §4.4 journey, enforced by the endpoint shapes themselves: Person/Object
# toggle -> upload 10-30 images -> POST /subject/caption (VLM auto-captions,
# memory-guarded, unique trigger token) -> the UI's caption REVIEW table (the
# mandatory step -- /subject/train REQUIRES the reviewed captions and rejects
# any that lost the trigger token) -> POST /subject/train (FluxGym subprocess
# on the fp8 base, exclusive-GPU lock, hours-long pollable job with a loss
# curve) -> the .safetensors lands in the shared loras/ store -> GET
# /subject/lora/{id}/download.


def _touch_subject_idle() -> None:
    """Re-touch the Custom-Subject CAPTIONING idle window (the VLM stays warm
    while the user iterates on captions). Training never touches this -- it is
    not idle-governed at all (subject_train.py)."""
    idle_policy.get_policy().touch(PRODUCT_ID, feature=SUBJECT_FEATURE)


class SubjectCaptionRequest(BaseModel):
    """`kind` picks the Person/Object caption prompt; `name` seeds the unique
    trigger token (unless the caller pins `trigger_word` -- e.g. re-captioning
    after an edit). `images` are the training photos as base64 data URLs."""

    kind: Literal["person", "object"] = "person"
    name: str
    images: List[str] = Field(default_factory=list)
    trigger_word: Optional[str] = None


def _run_caption_job(job: jobs.ImageJob, images: List[str], kind: str, trigger_word: str) -> None:
    """Background worker: VLM-caption every image (one guarded prompt each),
    advancing the bar per image. The finished captions land in `meta.captions`
    for the review table -- nothing is trained here."""
    job.mark_running(phase=f"Captioning image 1/{len(images)}…")

    def on_progress(done: int, total: int) -> None:
        job.update(
            progress=done / total,
            phase=f"Captioning image {min(done + 1, total)}/{total}…" if done < total
            else "Captions ready — review them before training",
        )
        _touch_subject_idle()

    captions = caption.caption_images(
        images, kind=kind, trigger_word=trigger_word, on_progress=on_progress
    )
    job.update_meta(captions=captions, trigger_word=trigger_word, kind=kind)
    job.complete(
        [],
        phase=(
            f"Captioned {len(captions)} image(s) — review/edit every caption, "
            f"then start training"
        ),
    )


@router.post("/subject/caption", response_model=JobResponse)
def subject_caption(payload: SubjectCaptionRequest) -> JobResponse:
    """Auto-caption the uploaded training images with the VLM (lazy-loaded
    through the Model Manager; the memory guard downscales each image and
    caps every prompt at one image). Returns a pollable job whose
    `meta.captions` feed the MANDATORY review table -- training is a separate
    POST that requires the (edited) captions back."""
    name = payload.name.strip()
    if not name:
        raise HTTPException(status_code=422, detail="name must not be empty")
    images = _validate_images(
        payload.images,
        min_count=config.IMAGE_STUDIO_MIN_SUBJECT_IMAGES,
        max_count=config.IMAGE_STUDIO_MAX_SUBJECT_IMAGES,
        field="images",
    )
    for url in images:
        _decode_uploaded_image(url, field="images")
    trigger_word = (payload.trigger_word or "").strip() or caption.make_trigger_token(name)

    # Service policy: captioning lazy-loads the VLM on submit (a training-set
    # caption pass is real VLM work) and keeps it warm for caption iteration.
    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, SUBJECT_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=SUBJECT_FEATURE)
    manager = model_manager.get_manager()
    try:
        manager.acquire(PRODUCT_ID, [config.KB_VLM_KEY])
    except model_manager.ExclusiveGpuLockError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    job = jobs.new_job(
        "subject_caption",
        product_id=PRODUCT_ID,
        meta={"kind": payload.kind, "name": name, "trigger_word": trigger_word,
              "image_count": len(images)},
    )
    job.mark_running(phase="Loading the VLM…")
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)
    jobs.run_in_thread(
        job, lambda: _run_caption_job(job, images, payload.kind, trigger_word)
    )
    log.info("image_studio: started 'subject_caption' job %s (%d image(s), kind=%s)",
             job.id, len(images), payload.kind)
    return _to_response(job)


class SubjectTrainRequest(BaseModel):
    """The REVIEWED training request: `captions` must pair 1:1 with `images`
    and every caption must still carry `trigger_word` -- the review step is
    mandatory, not decorative (§4.4: auto-caption -> review -> train)."""

    kind: Literal["person", "object"] = "person"
    name: str
    trigger_word: str
    images: List[str] = Field(default_factory=list)
    captions: List[str] = Field(default_factory=list)


@router.post("/subject/train", response_model=JobResponse)
def subject_train_endpoint(payload: SubjectTrainRequest) -> JobResponse:
    """Start the FluxGym LoRA training run (hours -- the UI says so). Builds
    the kohya dataset from the images + REVIEWED captions, acquires the
    `lora_train` row EXCLUSIVELY (nothing else can load until the run ends),
    and launches the trainer subprocess in the 16GB fp8 profile. Returns a
    pollable job carrying step/epoch/loss progress and, on completion, the
    stored LoRA's id + download URL."""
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
    captions = [c.strip() for c in payload.captions]
    if len(captions) != len(images):
        raise HTTPException(
            status_code=422,
            detail=(
                f"captions ({len(captions)}) must pair 1:1 with images "
                f"({len(images)}) — auto-caption first (POST /subject/caption), "
                f"review the captions, then train (the review step is mandatory)"
            ),
        )
    for index, text in enumerate(captions):
        if not text:
            raise HTTPException(
                status_code=422, detail=f"captions[{index}] is empty — every image needs a caption"
            )
        if trigger_word not in text:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"captions[{index}] lost the trigger word '{trigger_word}' — "
                    f"the LoRA only learns to answer to the trigger if every "
                    f"caption contains it (re-add it, or re-run auto-caption)"
                ),
            )
    decoded: List[tuple] = []
    for url in images:
        data, mime, _size = _decode_uploaded_image(url, field="images")
        decoded.append((data, mime))

    preset = subject_train.resolve_preset(payload.kind)
    job = jobs.new_job(
        "subject_train",
        product_id=PRODUCT_ID,
        meta={
            "kind": payload.kind, "name": name, "trigger_word": trigger_word,
            "image_count": len(images),
            "preset": {k: preset[k] for k in
                       ("network_dim", "learning_rate", "max_train_epochs",
                        "num_repeats", "resolution")},
            "trainer_mode": config.component_mode("fluxgym"),
            "exclusive_product": config.IMAGE_STUDIO_TRAIN_PRODUCT_ID,
            "loss_history": [],
        },
    )
    # One run at a time -- registering is the atomic check (409 on a second).
    try:
        run = subject_train.create_run(
            job, kind=payload.kind, name=name, trigger_word=trigger_word,
            images=decoded, captions=captions,
        )
    except subject_train.TrainingBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    # The exclusive-GPU acquisition (§4.2b: training needs the whole card).
    # One-product-at-a-time unloads whatever Image Studio had resident (e.g.
    # the VLM from captioning) FIRST; then the lock refuses every other
    # product until the run ends. A preflight failure (FluxGym missing in
    # real mode) surfaces as a clean 503 before the job starts.
    manager = model_manager.get_manager()
    subject_train.register_with_manager(manager)
    try:
        manager.acquire(
            config.IMAGE_STUDIO_TRAIN_PRODUCT_ID,
            [config.IMAGE_STUDIO_TRAIN_KEY],
            exclusive=True,
        )
    except model_manager.ExclusiveGpuLockError as exc:
        job.cancel()
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except subject_train.TrainingError as exc:
        job.cancel()
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    job.mark_running(phase="GPU reserved — preparing the training run…")
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)
    jobs.run_in_thread(job, lambda: subject_train.run_training(run))
    log.info(
        "image_studio: started 'subject_train' job %s (%s '%s', trigger=%s, "
        "%d image(s), exclusive lock held by '%s')",
        job.id, payload.kind, name, trigger_word, len(images),
        config.IMAGE_STUDIO_TRAIN_PRODUCT_ID,
    )
    return _to_response(job)


class SubjectTrainStatusResponse(BaseModel):
    """`GET /subject/train/status`: whether a run is live, plus the active or
    most recent run's job -- lets a reopened page re-attach to an overnight
    run after the session wipe dropped it from the normal poll store."""

    active: bool
    job: Optional[JobResponse] = None


@router.get("/subject/train/status", response_model=SubjectTrainStatusResponse)
def subject_train_status() -> SubjectTrainStatusResponse:
    run = subject_train.current_run()
    if run is None:
        return SubjectTrainStatusResponse(active=False, job=None)
    return SubjectTrainStatusResponse(
        active=not run.job.is_terminal, job=_to_response(run.job)
    )


class SubjectTrainCancelRequest(BaseModel):
    job_id: Optional[str] = None  # default: the active run


@router.post("/subject/train/cancel", response_model=SubjectTrainStatusResponse)
def subject_train_cancel(payload: SubjectTrainCancelRequest) -> SubjectTrainStatusResponse:
    """Abort the running training job (terminates the trainer subprocess and
    releases the exclusive GPU lock). 404 when nothing is running."""
    if not subject_train.cancel_training(payload.job_id, reason="cancel endpoint"):
        raise HTTPException(status_code=404, detail="no training run is in progress")
    run = subject_train.current_run()
    return SubjectTrainStatusResponse(
        active=run is not None and not run.job.is_terminal,
        job=_to_response(run.job) if run else None,
    )


class SubjectInferRequest(BaseModel):
    """`01_PROJECT_DESIGN.md` §4.2b "Custom Subject -- inference": the Generate
    T2I recipe (Task 2.3) plus a LoRA loader. `lora_id` names an entry in the
    shared `loras/` store (a Task-2.7 trained LoRA, or one uploaded via
    `POST /subject/lora/upload`); omitted/blank runs a plain T2I render with no
    LoRA attached (byte-identical to Generate's t2i sub-mode)."""

    lora_id: Optional[str] = None
    prompt: str
    strength: float = config.IMAGE_STUDIO_SUBJECT_INFER_DEFAULT_STRENGTH
    width: int = config.IMAGE_STUDIO_GEN_DEFAULT_WIDTH
    height: int = config.IMAGE_STUDIO_GEN_DEFAULT_HEIGHT
    steps: int = config.IMAGE_STUDIO_GEN_DEFAULT_STEPS
    guidance: float = config.IMAGE_STUDIO_GEN_DEFAULT_GUIDANCE
    seed: Optional[int] = None
    batch: int = 1


def _touch_subject_infer_idle() -> None:
    """Re-touch the Custom-Subject INFER idle window (mirrors
    `_touch_generate_idle`) so a slow LoRA render can't have the ~5-min window
    expire out from under it."""
    idle_policy.get_policy().touch(PRODUCT_ID, feature=SUBJECT_INFER_FEATURE)


def _run_subject_infer_job(job: jobs.ImageJob, plan: subject_infer.InferPlan) -> None:
    """Background worker: submit the T2I-or-LoRA recipe via the driver. No
    fp8->Q5_K_S fallback here (unlike Generate) -- the design doc's inference
    row names none; a small LoRA rides comfortably inside the fp8 headroom
    Generate T2I already fits."""
    manager = model_manager.get_manager()
    est = manager.estimated_vram_gb()
    lora_bit = ""
    if plan.lora is not None:
        strength = plan.params[subject_infer.LORA_NODE_TITLE]["strength_model"]
        lora_bit = f" + LoRA '{plan.lora.id}' (strength {strength})"
    log.info("subject_infer job %s: fp8 base%s, est peak VRAM %.2fGB", job.id, lora_bit, est)
    job.update_meta(est_vram_gb=est)

    def on_progress(event: comfy_driver.ProgressEvent) -> None:
        _apply_comfy_progress(job, event)
        _touch_subject_infer_idle()

    try:
        images = comfy_driver.run_workflow(
            plan.workflow_path,
            plan.params,
            on_progress=on_progress,
            save_dir=_generate_results_dir(job.id),
            workflow_name="subject_infer" if plan.lora else "subject_infer_t2i",
            extra_known_models=plan.extra_known_models or None,
        )
    except comfy_driver.ComfyError as exc:
        log.warning("subject_infer job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    results = [_comfy_image_to_result(img, i) for i, img in enumerate(images)]
    job.update_meta(est_vram_gb=manager.estimated_vram_gb())
    job.complete(
        results,
        phase=f"Done — {len(results)} image{'s' if len(results) != 1 else ''}",
    )
    log.info("subject_infer job %s: %d image(s), est peak VRAM %.2fGB",
             job.id, len(results), manager.estimated_vram_gb())


@router.post("/subject/infer", response_model=JobResponse)
def subject_infer_endpoint(payload: SubjectInferRequest) -> JobResponse:
    """Generate on the Flux fp8 base, optionally through a Custom-Subject LoRA
    (Task 2.7 trained or Task 2.8 uploaded). Loads the SAME fp8 base Generate
    uses (`image_primary`) through the Model Manager and runs the matching
    recipe via the ComfyUI driver -- a plain T2I render (`generate_t2i.json`)
    when no LoRA is picked, or `subject_infer.json` (T2I + a
    `LoraLoaderModelOnly` node) when one is. An unknown `lora_id` is a 404
    (mirrors the download endpoint's error for the same case)."""
    prompt = payload.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=422, detail="prompt must not be empty")
    try:
        lora = subject_infer.resolve_lora(payload.lora_id)
    except subject_train.UnknownLoraError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    strength = max(
        config.IMAGE_STUDIO_SUBJECT_INFER_MIN_STRENGTH,
        min(config.IMAGE_STUDIO_SUBJECT_INFER_MAX_STRENGTH, float(payload.strength)),
    )
    # Like generate() -- there is no input image here, so the requested canvas
    # size/steps/guidance are clamped exactly like Generate's edge clamps (a
    # text-prompted render, not one whose shape echoes an uploaded image).
    width = _clamp_edge(payload.width)
    height = _clamp_edge(payload.height)
    steps = max(config.IMAGE_STUDIO_GEN_MIN_STEPS, min(config.IMAGE_STUDIO_GEN_MAX_STEPS, int(payload.steps)))
    guidance = max(0.0, min(config.IMAGE_STUDIO_GEN_MAX_GUIDANCE, float(payload.guidance)))
    seed = int(payload.seed) if payload.seed is not None else random.randint(0, 2**32 - 1)
    batch = max(1, min(config.IMAGE_STUDIO_MAX_BATCH, int(payload.batch)))

    plan = subject_infer.build_plan(
        prompt=prompt, width=width, height=height, steps=steps, guidance=guidance,
        seed=seed, batch=batch, strength=strength, lora=lora,
    )

    # Service policy: register the Infer feature, touch its idle window, and
    # lazy-load EXACTLY the fp8 base -- unloading a warm VLM left over from
    # captioning, or a Q5_K_S base from Edit/Control, first (the LoRA itself is
    # not a separate Model-Manager row, config.py §15g). A real load failure,
    # or an in-progress EXCLUSIVE training run holding the whole GPU, surfaces
    # as a clean 503 before the job starts.
    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, SUBJECT_INFER_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=SUBJECT_INFER_FEATURE)
    manager = model_manager.get_manager()
    try:
        _acquire_edit_models(manager, [config.IMAGE_STUDIO_GEN_PRIMARY_KEY])
    except (comfy_driver.ComfyError, model_manager.ExclusiveGpuLockError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    job = jobs.new_job(
        "subject_infer", product_id=PRODUCT_ID,
        meta={
            "lora_id": lora.id if lora else None,
            "trigger_word": lora.trigger_word if lora else None,
            "prompt": prompt, "strength": strength if lora else None,
            "width": width, "height": height, "steps": steps, "guidance": guidance,
            "seed": seed, "batch": batch, "base": "fp8",
        },
    )
    job.mark_running(phase="Loading Flux (fp8)…")
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)
    jobs.run_in_thread(job, lambda: _run_subject_infer_job(job, plan))
    log.info("image_studio: started 'subject_infer' job %s (lora=%s)",
             job.id, lora.id if lora else None)
    return _to_response(job)


class LoraInfo(BaseModel):
    id: str
    label: str
    trigger_word: Optional[str] = None
    kind: Optional[str] = None
    filename: Optional[str] = None
    size_bytes: Optional[int] = None


class LoraListResponse(BaseModel):
    loras: List[LoraInfo]


@router.get("/subject/loras", response_model=LoraListResponse)
def list_loras() -> LoraListResponse:
    """The shared `loras/` store's contents (newest first) for the Infer
    picker (Task 2.8) and the download list -- pure data, loads no model.
    Trained runs land here with a sidecar carrying the trigger word; a
    `.safetensors` dropped in manually (the dev-machine import path,
    docs/FLUXGYM_SETUP.md) lists fine without one."""
    return LoraListResponse(loras=[LoraInfo(**entry) for entry in subject_train.list_loras()])


@router.get("/subject/lora/{lora_id}/download")
def download_lora(lora_id: str) -> FileResponse:
    """Download a stored LoRA's `.safetensors` (the §4.4 "download the LoRA"
    step). Served STRICTLY from inside the shared store -- the id is a plain
    validated stem, never a path."""
    try:
        path = subject_train.lora_path(lora_id)
    except subject_train.UnknownLoraError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(
        path,
        media_type="application/octet-stream",
        filename=path.name,
    )


@router.post("/subject/lora/upload", response_model=LoraInfo)
async def upload_lora(
    file: UploadFile = File(...),
    label: str = Form(""),
    trigger_word: str = Form(""),
    kind: str = Form(""),
) -> LoraInfo:
    """Upload an external Flux LoRA `.safetensors` into the shared store (the
    §4.4 "...or upload a LoRA and generate" slot) -- validated (a real
    safetensors header sniff + a size cap, `subject_infer.publish_uploaded_lora`)
    and published exactly like a Task-2.7 trained LoRA: immediately visible in
    `GET /subject/loras`, the Infer picker (with `trigger_word` pre-filling the
    prompt when supplied), and the download endpoint. Synchronous -- this is a
    validated file write, no Model Manager / ComfyUI touchpoint and no job."""
    data = await file.read()
    try:
        entry = subject_infer.publish_uploaded_lora(
            data,
            filename=file.filename or "upload.safetensors",
            max_bytes=config.IMAGE_STUDIO_SUBJECT_INFER_MAX_UPLOAD_MB * 1024 * 1024,
            label=label.strip() or None,
            trigger_word=trigger_word.strip() or None,
            kind=kind.strip() or None,
        )
    except subject_infer.LoraTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except subject_infer.InvalidLoraFileError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    log.info("image_studio: uploaded LoRA '%s' published to the shared store", entry["id"])
    return LoraInfo(**entry)


# ===========================================================================
# Face swap (Task 2.9, ReActor) + child-face novelty (Task 2.9, PuLID-Flux)
# (REAL ComfyUI path)
# ===========================================================================
# `01_PROJECT_DESIGN.md` §4.2 "Face swap; child-face 'guess' (novelty)", §4.2b
# row "Child-face novelty (blend)", and Appendix C (ReActor/InsightFace are
# research/non-commercial -- fine for personal use). Two tasks under one pane:
#
#   * FACE SWAP (`/faceswap`) -- ReActor's `ReActorFaceSwap` swaps a source face
#     onto a target photo (InSwapper ONNX + InsightFace) with an OPTIONAL GFPGAN
#     restore pass (workflows/faceswap.json). **Base-independent**: only the
#     small `image_faceswap` tool loads -- NO Flux checkpoint -- so the meter
#     never shows an 11GB footprint. `_acquire_edit_models` makes exactly that
#     key resident (unloading any warm Flux/Fill base first), the "face swap runs
#     without the Flux base loaded" guarantee (Task-2.9 "Done when").
#   * CHILD-FACE NOVELTY (`/childface`) -- PuLID-Flux (+ EVA-CLIP + InsightFace
#     AntelopeV2) on the Flux **GGUF Q5_K_S** control base (`image_control`,
#     SHARED with sketch/style): two parent face embeddings are blended by two
#     chained `ApplyPulidFlux` passes, with an age/child-conditioned prompt
#     (workflows/childface.json). A clearly-labelled NOVELTY -- the job meta and
#     the UI both carry "For fun -- not a prediction." Q5_K_S -> Q4_K_M OOM
#     fallback like the other control tasks (reuses `_run_control_workflow`).


def _touch_faceswap_idle() -> None:
    """Re-touch the Face Swap service idle window (mirrors `_touch_edit_idle`) so
    a slow swap + restore can't have the ~5-min window expire mid-job."""
    idle_policy.get_policy().touch(PRODUCT_ID, feature=FACESWAP_FEATURE)


def _touch_childface_idle() -> None:
    """Re-touch the Child-face service idle window so a slow Q5_K_S PuLID render
    (or the Q4_K_M fallback) can't have the ~5-min window expire mid-job."""
    idle_policy.get_policy().touch(PRODUCT_ID, feature=CHILDFACE_FEATURE)


# --- Face swap -------------------------------------------------------------


class FaceSwapRequest(BaseModel):
    """`01_PROJECT_DESIGN.md` §4.2 "Face swap". `source_image` is the face to
    swap FROM; `target_image` is the photo to swap it ONTO (both base64 data
    URLs). `restore` runs the optional GFPGAN restore pass over the swapped face
    (default on -- a swapped face usually benefits); set false to skip it."""

    source_image: str
    target_image: str
    restore: bool = config.IMAGE_STUDIO_FACESWAP_RESTORE_DEFAULT


def _faceswap_params(restore: bool) -> Dict[str, dict]:
    """Inject the optional GFPGAN restore strength. The recipe always carries the
    `ReActorRestoreFace` node; `restore=False` nulls it with visibility 0.0 (the
    graph is static -- truly pruning the node is a Phase-8 optimisation, mirroring
    Generate's strength-0 ControlNet). The swap itself is fixed by the recipe."""
    visibility = config.IMAGE_STUDIO_FACESWAP_RESTORE_VISIBILITY if restore else 0.0
    return {
        "title:Restore Face (GFPGAN)": {
            "visibility": visibility,
            "codeformer_weight": config.IMAGE_STUDIO_FACESWAP_CODEFORMER_WEIGHT,
        }
    }


def _run_faceswap_job(
    job: jobs.ImageJob, source_path: Path, target_path: Path, restore: bool
) -> None:
    """Background worker: run the ReActor swap (base-independent) via the driver.
    Peak VRAM (the Model Manager estimate) is logged for the Task-2.9
    "base-independent / no Flux base" evidence -- no fp8/Q5_K_S fallback here (the
    ReActor tool is tiny and loads no Flux base, so an OOM is a readable error)."""
    manager = model_manager.get_manager()
    est = manager.estimated_vram_gb()
    log.info("faceswap job %s: ReActor + InsightFace (base-independent), restore=%s, "
             "est peak VRAM %.2fGB", job.id, restore, est)
    job.update_meta(est_vram_gb=est)

    def on_progress(event: comfy_driver.ProgressEvent) -> None:
        _apply_comfy_progress(job, event)
        _touch_faceswap_idle()

    try:
        images = comfy_driver.run_workflow(
            WORKFLOWS_DIR / "faceswap.json",
            _faceswap_params(restore),
            input_images={
                "title:Source Face": source_path,
                "title:Target Image": target_path,
            },
            on_progress=on_progress,
            save_dir=_edit_results_dir(job.id),
            workflow_name="faceswap",
        )
    except comfy_driver.ComfyError as exc:
        log.warning("faceswap job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    results = [_comfy_image_to_result(img, i) for i, img in enumerate(images)]
    job.update_meta(est_vram_gb=manager.estimated_vram_gb(), base="ReActor (base-independent)")
    job.complete(
        results,
        phase=f"Done — {len(results)} swapped image{'s' if len(results) != 1 else ''}",
    )
    log.info("faceswap job %s: %d image(s) via ReActor (base-independent), est peak "
             "VRAM %.2fGB", job.id, len(results), manager.estimated_vram_gb())


@router.post("/faceswap", response_model=JobResponse)
def faceswap(payload: FaceSwapRequest) -> JobResponse:
    """Face swap on ReActor (source face -> target photo) with an optional GFPGAN
    restore pass. **Base-independent**: loads only the small `image_faceswap` tool
    through the Model Manager -- NO Flux base -- and runs faceswap.json via the
    driver. Returns a pollable job."""
    source_data, source_mime, _source_size = _decode_uploaded_image(
        payload.source_image, field="source_image"
    )
    target_data, target_mime, _target_size = _decode_uploaded_image(
        payload.target_image, field="target_image"
    )
    source_path = _persist_edit_input(source_data, source_mime, "faceswap_source")
    target_path = _persist_edit_input(target_data, target_mime, "faceswap_target")

    # Service policy: register the Face Swap feature, touch its idle window, and
    # lazy-load EXACTLY the base-independent `image_faceswap` tool -- unloading any
    # warm Flux/Fill base from another mode first, so the meter shows NO Flux
    # footprint. A real load failure surfaces as a clean 503 before the job starts.
    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, FACESWAP_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=FACESWAP_FEATURE)
    manager = model_manager.get_manager()
    try:
        _acquire_edit_models(manager, [config.IMAGE_STUDIO_FACESWAP_KEY])
    except comfy_driver.ComfyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    job = jobs.new_job(
        "faceswap", product_id=PRODUCT_ID,
        meta={
            "sub_mode": "faceswap", "restore": payload.restore,
            "base": "ReActor (base-independent)", "base_independent": True,
            "model_keys": [config.IMAGE_STUDIO_FACESWAP_KEY],
        },
    )
    job.mark_running(phase="Loading ReActor (face swap)…")
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)
    jobs.run_in_thread(
        job, lambda: _run_faceswap_job(job, source_path, target_path, payload.restore)
    )
    log.info("image_studio: started 'faceswap' job %s (restore=%s, base-independent)",
             job.id, payload.restore)
    return _to_response(job)


# --- Child-face novelty ----------------------------------------------------


class ChildFaceRequest(BaseModel):
    """`01_PROJECT_DESIGN.md` §4.2b "Child-face novelty (blend)". `parent_a_image`
    + `parent_b_image` are the two parents' photos (base64 data URLs); `age` (the
    frontend's 0-17 slider) conditions the prompt for how old the guessed child
    looks. A NOVELTY, not a prediction (the result carries the disclaimer)."""

    parent_a_image: str
    parent_b_image: str
    age: int = config.IMAGE_STUDIO_CHILDFACE_DEFAULT_AGE
    width: int = config.IMAGE_STUDIO_CHILDFACE_DEFAULT_EDGE
    height: int = config.IMAGE_STUDIO_CHILDFACE_DEFAULT_EDGE


def _childface_age_phrase(age: int) -> str:
    """Turn the clamped age into a descriptive noun phrase for the prompt, e.g.
    6 -> "a 6-year-old young child"; 0 -> the dedicated newborn phrase (a
    "0-year-old baby" reads oddly). Bands are `config.IMAGE_STUDIO_CHILDFACE_AGE_BANDS`."""
    if age <= 0:
        return config.IMAGE_STUDIO_CHILDFACE_NEWBORN_PHRASE
    for max_age, noun in config.IMAGE_STUDIO_CHILDFACE_AGE_BANDS:
        if age <= max_age:
            return f"a {age}-year-old {noun}"
    # Past the last band (shouldn't happen after clamping) -> the last noun.
    return f"a {age}-year-old {config.IMAGE_STUDIO_CHILDFACE_AGE_BANDS[-1][1]}"


def _childface_prompt(age: int) -> str:
    return config.IMAGE_STUDIO_CHILDFACE_PROMPT_TEMPLATE.format(
        age_phrase=_childface_age_phrase(age)
    )


def _childface_params(prompt: str, width: int, height: int) -> Dict[str, dict]:
    """Map a child-face request onto childface.json's injection targets (by title;
    the same titles the Q4_K_M fallback's loader swap addresses). The two parents'
    identities are blended by the two `Apply PuLID Parent {A,B}` passes at the
    configured weights; the prompt sets age/framing (the face comes from PuLID)."""
    return {
        "title:Positive Prompt": {"text": prompt},
        "title:Negative Prompt": {"text": config.IMAGE_STUDIO_CHILDFACE_NEGATIVE_PROMPT},
        "title:Flux Guidance": {"guidance": config.IMAGE_STUDIO_CHILDFACE_GUIDANCE},
        "title:Sampler": {
            "seed": _edit_seed(),
            "steps": config.IMAGE_STUDIO_CHILDFACE_STEPS,
            "denoise": 1.0,
        },
        "title:Empty Latent": {"width": width, "height": height, "batch_size": 1},
        "title:Apply PuLID Parent A": {"weight": config.IMAGE_STUDIO_CHILDFACE_PULID_WEIGHT_A},
        "title:Apply PuLID Parent B": {"weight": config.IMAGE_STUDIO_CHILDFACE_PULID_WEIGHT_B},
    }


def _childface_vram_estimate(base_used: str) -> float:
    """Estimated peak VRAM (GB) = the Q5_K_S/Q4_K_M base + the PuLID stack
    (PuLID-Flux + EVA-CLIP + InsightFace AntelopeV2). The finer per-run counterpart
    to the Model Manager's coarse `image_control` estimate (mirrors the Task-2.5
    `_cn_vram_estimate`); the REAL peak is a Phase-8 nvidia-smi measurement."""
    return round(_cn_base_vram_gb(base_used) + config.IMAGE_STUDIO_CHILDFACE_PULID_VRAM_GB, 2)


def _run_childface_job(
    job: jobs.ImageJob, parent_a_path: Path, parent_b_path: Path, age: int,
    width: int, height: int,
) -> None:
    """Background worker: the two-parent PuLID-Flux blend on Q5_K_S (Q4_K_M on
    OOM), age-conditioned. Reuses `_run_control_workflow` (the shared control OOM
    fallback) since child-face is a control-heavy Q5_K_S task. Peak VRAM (base +
    PuLID stack estimate) is logged for the Task-2.9 "<16GB" evidence."""
    manager = model_manager.get_manager()
    prompt = _childface_prompt(age)
    est = _childface_vram_estimate("Q5_K_S")
    log.info("childface job %s: Q5_K_S + PuLID-Flux two-parent blend (age %d), est "
             "peak VRAM %.2fGB (MM estimate %.2fGB) -- NOVELTY", job.id, age, est,
             manager.estimated_vram_gb())
    job.update_meta(
        est_peak_vram_gb=est, est_vram_gb=manager.estimated_vram_gb(), prompt=prompt,
    )

    def on_progress(event: comfy_driver.ProgressEvent) -> None:
        _apply_comfy_progress(job, event)
        _touch_childface_idle()

    try:
        images, base_used = _run_control_workflow(
            job,
            workflow_name="childface",
            workflow_path=WORKFLOWS_DIR / "childface.json",
            params=_childface_params(prompt, width, height),
            input_images={
                "title:Parent A": parent_a_path,
                "title:Parent B": parent_b_path,
            },
            on_progress=on_progress,
            save_dir=_edit_results_dir(job.id),
            force_oom=_should_force_cn_mock_oom(width, height),
            touch_idle=_touch_childface_idle,
        )
    except comfy_driver.ComfyError as exc:
        log.warning("childface job %s failed: %s", job.id, exc)
        job.fail(str(exc))
        return

    peak = _childface_vram_estimate(base_used)
    results = [_comfy_image_to_result(img, i) for i, img in enumerate(images)]
    job.update_meta(
        base=base_used, downgraded=(base_used == "Q4_K_M"),
        est_peak_vram_gb=peak, est_vram_gb=manager.estimated_vram_gb(),
    )
    tag = " (Q4_K_M fallback)" if base_used == "Q4_K_M" else ""
    job.complete(
        results,
        phase=f"Done — {len(results)} child-face guess{'es' if len(results) != 1 else ''}"
              f"{tag} · {config.IMAGE_STUDIO_CHILDFACE_DISCLAIMER}",
    )
    log.info("childface job %s: %d image(s) via %s base, est peak VRAM %.2fGB%s "
             "(< %.0fGB: %s)", job.id, len(results), base_used, peak, tag,
             config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB, peak < config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB)


@router.post("/childface", response_model=JobResponse)
def childface(payload: ChildFaceRequest) -> JobResponse:
    """Child-face novelty: blend two parent faces into a plausible child, on Flux
    GGUF Q5_K_S + PuLID-Flux, age-conditioned. Loads the Q5_K_S control base
    through the Model Manager (service policy) and runs childface.json via the
    driver (Q4_K_M on OOM). Clearly a NOVELTY, not a prediction -- the job meta
    carries the disclaimer. Returns a pollable job."""
    parent_a_data, parent_a_mime, _pa_size = _decode_uploaded_image(
        payload.parent_a_image, field="parent_a_image"
    )
    parent_b_data, parent_b_mime, _pb_size = _decode_uploaded_image(
        payload.parent_b_image, field="parent_b_image"
    )
    age = max(
        config.IMAGE_STUDIO_CHILDFACE_MIN_AGE,
        min(config.IMAGE_STUDIO_CHILDFACE_MAX_AGE, int(payload.age)),
    )
    width, height = _cn_working_size(payload.width, payload.height)
    parent_a_path = _persist_edit_input(parent_a_data, parent_a_mime, "childface_parent_a")
    parent_b_path = _persist_edit_input(parent_b_data, parent_b_mime, "childface_parent_b")

    # Service policy: register the Child-face feature, touch its idle window, and
    # lazy-load EXACTLY the Q5_K_S control base -- unloading any warm fp8/Fill base
    # from another mode first, so the meter shows only the Q5_K_S footprint (PuLID
    # attaches inside the workflow). A real load failure surfaces as a clean 503.
    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, CHILDFACE_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=CHILDFACE_FEATURE)
    manager = model_manager.get_manager()
    try:
        _acquire_edit_models(manager, [config.IMAGE_STUDIO_CHILDFACE_KEY])
    except comfy_driver.ComfyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    job = jobs.new_job(
        "childface", product_id=PRODUCT_ID,
        meta={
            "sub_mode": "childface", "age": age, "novelty": True,
            "disclaimer": config.IMAGE_STUDIO_CHILDFACE_DISCLAIMER,
            "width": width, "height": height, "base": "Q5_K_S",
            "model_keys": [config.IMAGE_STUDIO_CHILDFACE_KEY],
        },
    )
    job.mark_running(phase="Loading Flux (GGUF Q5_K_S) + PuLID-Flux…")
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)
    jobs.run_in_thread(
        job, lambda: _run_childface_job(job, parent_a_path, parent_b_path, age, width, height)
    )
    log.info("image_studio: started 'childface' job %s (age=%d, NOVELTY)", job.id, age)
    return _to_response(job)
