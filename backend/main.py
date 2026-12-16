"""main.py -- FastAPI app: stub API routes + the static dashboard shell.

Serves the API under `/api/...` and mounts `frontend/` as the static site
(so `frontend/index.html` renders at `/`, and `frontend/pages/<id>.html`,
`frontend/css/...`, `frontend/js/...` are served at their matching paths --
no build step, nothing fetched from a CDN).

Task 0.2 built the shell (six hardcoded products + routes); Task 0.3 wired
the resource meters; Task 0.4 the Model Manager (/api/vram/release,
/api/models/status); Task 0.5 the lazy-load/idle-unload policy (lifespan
sweeper, activate touches-but-never-loads, wipe unloads service-style
models immediately, /api/dev/submit as the stand-in feature handler);
Task 0.7 the end-to-end SSE token stream (/api/dev/chat, a chatbot-style
feature handler that lazy-loads the VLM and streams its reply
token-by-token as text/event-stream). Task 0.8 wires the ephemeral
session wipe: POST /api/session/wipe now clears the product's in-memory
session and securely deletes its temp-uploads folder (backend/session.py)
in addition to the Task 0.5 service-style model unload.

See `01_PROJECT_DESIGN.md` "Technical Stack", "Frontend (in detail)", and
"UX / User Journey" for the full spec.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend import (
    comfy_driver,
    config,
    dev_mode,
    idle_policy,
    job_context,
    model_manager,
    origin_guard,
    resource_monitor,
    session,
    vlm,
)
from backend.knowledge_base import kb_service
from backend.knowledge_base import lifecycle as kb_lifecycle
from backend.products import atelier
from backend.products.audio_studio import service as audio_studio_service
from backend.products.image_studio import service as image_studio_service
from backend.products.image_studio import subject_train
from backend.products.image_studio.virtual_staging import service as virtual_staging_service
from backend.products.text_hub import service as text_hub_service
from backend.products.video_studio import faceswap as video_studio_faceswap_service
from backend.products.video_studio import service as video_studio_service
from backend.products.video_studio import upscale as video_studio_upscale_service


APP_LOGGER = "offline_ai"
APP_LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def configure_app_logging(level: int = logging.INFO) -> bool:
    """Give the app's ``offline_ai.*`` loggers a console handler (KI-136).

    uvicorn's own logging config sets up only its ``uvicorn.*`` loggers, so
    without this the app's INFO lines (model loads and unloads, session wipes,
    cache hits, idle unloads) inherit the root's WARNING level and never reach
    the launcher's console. If the root logger already has a handler (a script
    that called ``logging.basicConfig``, or pytest's capture), the lines
    already go somewhere and nothing is added, so nothing prints twice.
    Returns True when the handler was added.
    """
    app_log = logging.getLogger(APP_LOGGER)
    if app_log.handlers or logging.getLogger().handlers:
        return False
    handler = logging.StreamHandler()  # stderr, beside uvicorn's own lines
    handler.setFormatter(logging.Formatter(APP_LOG_FORMAT, datefmt="%H:%M:%S"))
    app_log.addHandler(handler)
    if app_log.level == logging.NOTSET:
        app_log.setLevel(level)
    return True


configure_app_logging()


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    # Task 0.9: the shared Knowledge Base is ephemeral across restarts --
    # wipe store/ on BOTH ends of the lifespan. The startup wipe is the
    # crash safety net (a crash may have skipped clean shutdown); the
    # shutdown wipe leaves nothing behind (01_PROJECT_DESIGN.md §8.2 /
    # Appendix A). backend/knowledge_base/lifecycle.py owns the wipe.
    kb_lifecycle.on_startup()
    # KI-007: a crash can leave the app's llama-server running with its VRAM.
    await asyncio.to_thread(vlm.stop_orphan)
    # KI-149: nothing of a session survives a restart (01_PROJECT_DESIGN.md §2,
    # §7.4). A page wipes its product when it is left; a Ctrl+C or a crash with
    # a page open skipped that, so wipe every session's temp files here (the
    # crash safety net) and again at stop.
    session.wipe_on_app_start_or_stop("app start")
    # KI-003: delete the app's own leftovers in ComfyUI's input/ and output/
    # folders (a crash or a failed run can leave some); other files stay.
    comfy_driver.sweep_app_files("app start")
    # KI-042: delete training photos a run left behind (a crash skipped its
    # cleanup).
    subject_train.sweep_leftover_datasets()

    # Task 0.5: the idle-unload sweeper -- a background asyncio task that
    # wakes every config.IDLE_SWEEP_INTERVAL_S (30s) and unloads products
    # whose chatbot/service idle window has expired (backend/idle_policy.py).
    app.state.idle_sweeper = asyncio.create_task(
        idle_policy.run_sweeper(idle_policy.get_policy())
    )
    try:
        yield
    finally:
        app.state.idle_sweeper.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await app.state.idle_sweeper
        # KI-042: a running LoRA training would outlive the app (its trainer
        # runs in a process group of its own) -- stop it and let it delete
        # its photos. Off the event loop: it waits for the trainer.
        await asyncio.to_thread(subject_train.stop_for_app_exit)
        # KI-034: stop every other job too, the Knowledge Base documents being
        # indexed or waiting included (a session wipe leaves those alone), so
        # none writes into the store after its wipe below.
        await asyncio.to_thread(job_context.cancel_all, job_context.CLOSED, "app stop")
        # KI-149: the session wipe at stop -- it cancels every running job
        # (KI-002) and deletes the whole temp root, before ComfyUI goes.
        session.wipe_on_app_start_or_stop("app stop")
        if config.DEV_RELOAD:
            # Dev mode: this shutdown is usually a code reload. Free the GPU
            # but keep ComfyUI's process for the next worker to adopt (a cold
            # start takes minutes). Ctrl+C still stops it with the server.
            dev_mode.on_reload_shutdown()
        else:
            # KI-101: llama-server first. Ctrl+C reaches it too, but a SIGTERM to
            # the app alone (a service manager, `kill`) used to leave it running
            # with its VRAM and port. A no-op in mock mode / when never started.
            await asyncio.to_thread(vlm.shutdown)
            # Task 2.1: full-stop the ComfyUI portable subprocess on shutdown
            # (release_all only frees its VRAM and keeps it warm; a clean exit
            # must kill the process). A no-op in mock mode / when never started.
            comfy_driver.shutdown()
        comfy_driver.sweep_app_files("app stop", force=True)  # KI-003
        # Waits for the documents stopped above, then wipes the store (KI-034).
        await asyncio.to_thread(kb_lifecycle.on_shutdown)


app = FastAPI(title="OFFLINE AI", lifespan=lifespan)
app.add_middleware(origin_guard.OriginGuard)  # KI-004: no requests from other web pages

# KI-003: a session wipe also sweeps the app's leftover files out of ComfyUI's
# input/ and output/ folders (deferred while a ComfyUI run is in flight).
session.add_wipe_hook(
    "comfy_app_files", lambda _product_id: comfy_driver.sweep_app_files("session wipe")
)


# Task 2.7: while a Custom-Subject LoRA training run
# holds the GPU exclusively, EVERY other product's model acquire raises
# ExclusiveGpuLockError. Map it app-wide to a readable 503 so any submit
# (Text Hub chat, a KB ingest, another Image Studio mode, ...) tells the
# user what holds the GPU (KI-133) instead of surfacing a 500.
@app.exception_handler(model_manager.ExclusiveGpuLockError)
async def _exclusive_gpu_lock_handler(request: Request, exc: model_manager.ExclusiveGpuLockError):
    from fastapi.responses import JSONResponse

    return JSONResponse(status_code=503, content={"detail": str(exc)})


# ---------------------------------------------------------------------------
# Product catalog -- the six dashboard tiles.
# ---------------------------------------------------------------------------
# Source of truth for the tile grid: 01_PROJECT_DESIGN.md "The six dashboard
# tiles at a glance". The frontend fetches this list rather than hardcoding
# it twice.


class Product(BaseModel):
    id: str
    name: str
    description: str


PRODUCTS: list[Product] = [
    Product(
        id="text_hub",
        name="Text Hub",
        description=(
            "Chat personas, translation, novel and essay writing. The "
            "Chatbot and the Essay Writer can ground their answers on the "
            "shared Knowledge Base when you switch it on."
        ),
    ),
    Product(
        id="image_studio",
        name="Image Studio",
        description=(
            "Generate, edit, enhance, upscale, and restore images -- plus "
            "Virtual Staging (with a 360-degree look-around tour)."
        ),
    ),
    Product(
        id="audio_studio",
        name="Audio Studio",
        description=(
            "Text-to-speech with voice cloning, transcription, "
            "and music generation."
        ),
    ),
    Product(
        id="video_studio",
        name="Video Studio",
        description=(
            "Video face swap, upscale with enhancement, and style "
            "transfer."
        ),
    ),
    Product(
        id="atelier",
        name="Atelier",
        description=(
            "The creative suite: Language Teacher, Wedding, Brand "
            "Designer, and Clothes Designer."
        ),
    ),
    Product(
        id="knowledge_base",
        name="Knowledge Base",
        description=(
            "The shared document store that Text Hub's Chatbot and Essay "
            "Writer (when switched on) and Wedding's planner can ground "
            "their answers on. Add, browse, and manage files here."
        ),
    ),
]

_PRODUCTS_BY_ID: dict[str, Product] = {product.id: product for product in PRODUCTS}


# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------


class ActivateResponse(BaseModel):
    status: str
    product_id: str


class WipeRequest(BaseModel):
    product_id: Optional[str] = None


class WipeResponse(BaseModel):
    status: str


class ResourceReading(BaseModel):
    used_gb: float
    total_gb: float


class ResourcesResponse(BaseModel):
    vram: ResourceReading
    ram: ResourceReading


class VramReleaseResponse(BaseModel):
    status: str


class ModelsStatusResponse(BaseModel):
    active_product: Optional[str]
    loaded_models: list[str]
    estimated_vram_gb: float


class JobCancelResponse(BaseModel):
    stopped: bool  # False: it had already ended
    message: str   # what the page says


class RunningJobsResponse(BaseModel):
    # The plain names of the jobs running now, oldest first (B6, the owner
    # 2026-12-15): the Release VRAM button asks before it stops them.
    running_jobs: list[str]


class DevSubmitRequest(BaseModel):
    product_id: str
    style: Literal["chatbot", "service"] = "service"
    model_keys: list[str] = ["vlm"]


class DevSubmitResponse(BaseModel):
    status: str
    product_id: str
    style: str
    loaded_models: list[str]
    estimated_vram_gb: float
    seconds_until_idle_unload: Optional[float]


class DevChatRequest(BaseModel):
    prompt: str
    system: Optional[str] = None
    product_id: str = "text_hub"


# SSE response headers: keep proxies/browsers from buffering the stream so
# tokens reach the bubble the moment they are produced (X-Accel-Buffering
# is nginx's opt-out; no-cache stops any intermediary from caching a live
# stream). Content-Type is set by StreamingResponse's media_type.
SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
}


@app.get("/api/products", response_model=list[Product])
def list_products() -> list[Product]:
    return PRODUCTS


@app.post("/api/products/{product_id}/activate", response_model=ActivateResponse)
def activate_product(product_id: str) -> ActivateResponse:
    if product_id not in _PRODUCTS_BY_ID:
        raise HTTPException(status_code=404, detail=f"Unknown product '{product_id}'")
    # Activation NEVER loads a model ("When models load and unload",
    # 01_PROJECT_DESIGN.md): loading happens only inside feature handlers,
    # on the first chat message / input submission. Opening a product is
    # still a product action, so it touches the idle policy -- refreshing
    # the window of anything this product already has resident (a bare
    # touch on an untracked product is a no-op).
    idle_policy.get_policy().touch(product_id)
    return ActivateResponse(status="ok", product_id=product_id)


@app.post("/api/session/wipe", response_model=WipeResponse)
def wipe_session(payload: Optional[WipeRequest] = None) -> WipeResponse:
    # Task 0.8: leaving a product wipes its ephemeral session. The
    # in-memory chat turns / rolling summary / transient results are
    # dropped and the per-session temp-uploads folder is securely deleted
    # (backend/session.py). THEN the idle policy's product_left() unloads
    # service-style models immediately (chatbot-style lingers for its
    # ~10-minute idle window; the sweeper handles it) -- Task 0.5.
    #
    # The browser fires this on page-leave via navigator.sendBeacon
    # (frontend/js/session_wipe.js), always carrying the product id. A call
    # with no product id (belt-and-suspenders / manual) wipes every
    # ephemeral session + the temp root; model lifetime is then left to the
    # idle policy / Release VRAM.
    store = session.get_store()
    if payload is not None and payload.product_id:
        store.wipe(payload.product_id)
        idle_policy.get_policy().product_left(payload.product_id)
    else:
        store.wipe_all()
    return WipeResponse(status="ok")


@app.get("/api/resources", response_model=ResourcesResponse)
def get_resources() -> ResourcesResponse:
    return ResourcesResponse(**resource_monitor.get_resources())


@app.post("/api/vram/release", response_model=VramReleaseResponse)
def release_vram() -> VramReleaseResponse:
    # Task 0.4: the dashboard button now really frees everything -- every
    # in-process unloader runs, the CUDA cache is cleared, ComfyUI is told
    # to free memory, and the llama-server subprocess is stopped (hard-kill
    # fallback). See backend/model_manager.py release_all().
    # First every running job stops, on every page (the owner's answer O,
    # 2026-12-15): one that went on would load its models again.
    job_context.cancel_all()
    model_manager.get_manager().release_all()
    return VramReleaseResponse(status="ok")


@app.get("/api/models/status", response_model=ModelsStatusResponse)
def models_status() -> ModelsStatusResponse:
    # Model Manager introspection for the UI (Task 0.4): which product is
    # active, which models are resident, and their estimated VRAM cost.
    return ModelsStatusResponse(**model_manager.get_manager().status())


@app.get("/api/jobs/running", response_model=RunningJobsResponse)
def running_jobs() -> RunningJobsResponse:
    # B6 (the owner, 2026-12-15): the Release VRAM button stays the panic
    # button, but asks first while any job is running (frontend/js/release_vram.js).
    return RunningJobsResponse(running_jobs=job_context.running_job_names())


@app.post("/api/jobs/{job_id}/cancel", response_model=JobCancelResponse)
def cancel_job(job_id: str) -> JobCancelResponse:
    # P (the owner, 2026-12-16): the Cancel button beside a job's progress bar, on every
    # page. Only that job stops; the models it used stay loaded. A job that has just ended
    # by itself is no error: the page's next look at it shows its result.
    stopped = job_context.cancel_job(job_id)
    return JobCancelResponse(stopped=bool(stopped), message=stopped[0].why if stopped else "")


@app.post("/api/dev/submit", response_model=DevSubmitResponse)
def dev_submit(payload: DevSubmitRequest) -> DevSubmitResponse:
    # Task 0.5 dev/demo route: a stand-in FEATURE HANDLER (the real ones
    # arrive with the products, Task 0.7 onward). This is the reference
    # lazy-load pattern every handler follows -- register the feature's
    # style, touch the idle policy, THEN acquire -- and it is what makes
    # the manual check runnable: a fake submission loads models (VRAM
    # meter rises), the sweeper auto-unloads after the idle window.
    if payload.product_id not in _PRODUCTS_BY_ID:
        raise HTTPException(
            status_code=404, detail=f"Unknown product '{payload.product_id}'"
        )
    policy = idle_policy.get_policy()
    feature = f"dev_{payload.style}"
    policy.register_feature(payload.product_id, feature, payload.style)
    policy.touch(payload.product_id, feature=feature)
    try:
        status = model_manager.get_manager().acquire(
            payload.product_id, payload.model_keys
        )
    except model_manager.UnknownModelKeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return DevSubmitResponse(
        status="ok",
        product_id=payload.product_id,
        style=payload.style,
        loaded_models=status["loaded_models"],
        estimated_vram_gb=status["estimated_vram_gb"],
        seconds_until_idle_unload=policy.seconds_until_unload(payload.product_id),
    )


@app.post("/api/dev/chat")
async def dev_chat(payload: DevChatRequest, request: Request) -> StreamingResponse:
    # Task 0.7: the reference CHATBOT-style feature handler + the end-to-end
    # SSE token-streaming demo (before Text Hub exists). Chatbot-style means:
    # register the feature, touch the idle policy, lazy-load the VLM on THIS
    # first message, then stream the reply token-by-token as
    # text/event-stream. The models linger for the 10-minute chatbot idle
    # window (config.CHATBOT_IDLE_UNLOAD_S); the sweeper unloads them.
    #
    # Task 0.8: this handler is now session-aware. The user turn is recorded
    # into the ephemeral in-memory session (backend/session.py) and the VLM
    # is prompted with the session's assembled context -- the rolling
    # summary of older turns plus the recent turns verbatim -- so the bot
    # can synthesize earlier answers. When the reply finishes, the assistant
    # turn is recorded and the summary is rolled if the history is over
    # threshold. Leaving the page (POST /api/session/wipe) drops all of it.
    #
    # `frontend/pages/dev_chat.html` drives this via `frontend/js/stream.js`;
    # the token stream itself is `vlm.sse_token_stream()`, which stops
    # generation server-side the moment the browser disconnects.
    if payload.product_id not in _PRODUCTS_BY_ID:
        raise HTTPException(
            status_code=404, detail=f"Unknown product '{payload.product_id}'"
        )
    if not payload.prompt.strip():
        raise HTTPException(status_code=422, detail="prompt must not be empty")

    policy = idle_policy.get_policy()
    feature = "dev_chat"
    policy.register_feature(payload.product_id, feature, idle_policy.STYLE_CHATBOT)
    policy.touch(payload.product_id, feature=feature)

    # Record the user turn, then assemble the prompt from the session's
    # rolling summary + verbatim history (in memory only -- never on disk).
    store = session.get_store()
    user_turn = store.add_turn(payload.product_id, "user", payload.prompt)
    messages = store.build_chat_messages(
        payload.product_id, system=payload.system
    )

    # Lazy-load the VLM through the Model Manager (every feature handler's
    # pattern). In real mode acquire() spawns llama-server and can block for
    # tens of seconds, so it runs off the event loop. A load failure (e.g.
    # missing GGUFs on the production box) surfaces as a clean HTTP error
    # HERE, before the event-stream opens, rather than a half-broken stream.
    manager = model_manager.get_manager()
    try:
        await asyncio.to_thread(manager.acquire, payload.product_id, ["vlm"])
    except Exception as exc:
        store.drop_turn(payload.product_id, user_turn)  # KI-011: it got no reply
        if isinstance(exc, vlm.VLMError):
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        raise

    async def record_reply(reply: str) -> None:
        # Only fires on a genuinely finished reply (not a mid-stream
        # disconnect). Store the assistant turn, then compress the oldest
        # turns into the rolling summary if the history is over threshold.
        # KI-015: a chat that was wiped meanwhile gets neither.
        if store.add_reply(payload.product_id, user_turn, reply) is not None:
            await session.maybe_roll_summary(payload.product_id)

    async def forget_message(_error: str) -> None:
        store.drop_turn(payload.product_id, user_turn)  # KI-011: the reply failed

    stream = vlm.sse_token_stream(
        vlm.get_client(),
        messages,
        is_disconnected=request.is_disconnected,
        on_complete=record_reply,
        label=payload.product_id,
        on_error=forget_message,
    )
    return StreamingResponse(
        stream, media_type="text/event-stream", headers=SSE_HEADERS
    )


# ---------------------------------------------------------------------------
# Shared Knowledge Base API (Task 0.9)
# ---------------------------------------------------------------------------
# The shared RAG service (the Chatbot and Essay Writer when switched on, and
# Wedding's planner, ground on it): add/list/query/delete/clear
# plus the path-traversal-safe original file server, all under /api/kb/*
# (backend/knowledge_base/kb_service.py). Included before the static mount
# so the API routes win.

app.include_router(kb_service.router)


# ---------------------------------------------------------------------------
# Text Hub (Task 1.1 -- routing shell)
# ---------------------------------------------------------------------------
# Four stub endpoints under /api/text_hub/* -- chat/translate/novel/essay --
# behind the four cards on frontend/pages/text_hub.html
# (backend/products/text_hub/service.py). Every later Phase-1 task replaces
# one stub's body with real logic without changing this router's mount point.

app.include_router(text_hub_service.router)


# ---------------------------------------------------------------------------
# ComfyUI driver -- image/video job progress poll (Task 2.1)
# ---------------------------------------------------------------------------
# The shared image/video engine's async progress surface: GET
# /api/comfy/job/{id} (and /api/comfy/jobs) report a running workflow's live
# progress (backend/comfy_driver.py). Phase-2 Image Studio endpoints (Task
# 2.3+) submit jobs via comfy_driver.submit_workflow_job() and the frontend
# polls these routes for the progress bar.

app.include_router(comfy_driver.router)


# ---------------------------------------------------------------------------
# Image Studio (Task 2.2 -- mode-switcher shell)
# ---------------------------------------------------------------------------
# One stub endpoint per mode under /api/image_studio/* -- generate / inpaint /
# removebg / upscale / facerestore / tryon / subject train+infer / faceswap
# -- plus the shared GET /api/image_studio/job/{id} poll every mode
# pane's progress bar reads (backend/products/image_studio/service.py). Each
# stub validates input and renders a placeholder image with no Model Manager
# involvement; Tasks 2.3-2.9 replace each stub's job runner with a real
# ComfyUI-driven render without changing this router's mount point or the
# request/response shapes.

app.include_router(image_studio_service.router)


# ---------------------------------------------------------------------------
# Virtual Staging (Phase 3 -- the #1-priority Image Studio mode)
# ---------------------------------------------------------------------------
# The staging sub-router under /api/image_studio/staging/* -- Task 3.1 wires
# structure extraction (room photo -> the cached line + depth control maps that
# lock geometry) + its debug map endpoint; later 3.x tasks add furnish/restyle/
# exterior, Place My Furniture, multi-view, touch-up/upscale and the look-around
# tour alongside it (backend/products/image_studio/virtual_staging/service.py).
# There is no AB-723 disclosure export: the owner dropped Task 3.6. Its
# jobs share Image Studio's session + the GET /api/image_studio/job/{id} poll.

app.include_router(virtual_staging_service.router)


# ---------------------------------------------------------------------------
# Audio Studio (Phase 5 -- Task 5.1 tab shell)
# ---------------------------------------------------------------------------
# One endpoint per tab under /api/audio_studio/* -- tts / transcribe /
# clone / music -- plus the shared voices picker and the
# GET /api/audio_studio/job/{id} poll every tab's progress bar reads
# (backend/products/audio_studio/service.py). Tasks 5.2, 5.3 and 5.5 replaced
# each Task-5.1 stub's job runner with a real XTTS-v2/faster-whisper/ACE-Step
# call without changing this router's mount point or shapes. (The Convert
# Voice tab, RVC, was removed on 2026-12-12.)

app.include_router(audio_studio_service.router)


# ---------------------------------------------------------------------------
# Atelier (Task 6.1 -- picker + sub-module switch shell)
# ---------------------------------------------------------------------------
# GET /api/atelier/modules + GET /api/atelier/{module}/status + POST
# /api/atelier/switch (backend/products/atelier/service.py), aggregated via
# backend/products/atelier/__init__.py. Each of the four sub-modules
# (Language Teacher, Wedding, Brand Designer, Clothes Designer) is its OWN product-scope with the Model Manager/idle
# policy/session store; switching sub-modules unloads + wipes the previous
# one. Tasks 6.2-6.7 add each sub-module's real feature router under
# /api/atelier/<module>/... alongside this shell without moving this mount
# point.

app.include_router(atelier.router)


# ---------------------------------------------------------------------------
# Video Studio -- Style: six image-filter looks on the CPU
# ---------------------------------------------------------------------------
# POST /api/video_studio/style (a pollable job) + /style/presets + /job/{id} +
# /result/{id}/{name} download (backend/products/video_studio/service.py). No
# model and no lease: the filters (filters.py) run the same in mock and real mode.
# Face swap and upscale add their routers below.

app.include_router(video_studio_service.router)


# ---------------------------------------------------------------------------
# Video Studio -- Face Swap (Task 7.2 -- per-frame ReActor, base-independent)
# ---------------------------------------------------------------------------
# POST /api/video_studio/faceswap (a pollable per-frame job) + /faceswap/job/{id}
# + /faceswap/caps + /faceswap/capability + /faceswap/result/{id}/{name} download
# (backend/products/video_studio/faceswap.py). A source face + a short target clip
# -> the face swapped onto the subject on EVERY frame, with the original audio
# kept. **Base-independent**: acquiring the small `video_faceswap` tool unloads
# everything else first, so NO diffusion base is
# resident -- the Task-7.2 "runs without any diffusion base loaded".

app.include_router(video_studio_faceswap_service.router)


# ---------------------------------------------------------------------------
# Video Studio -- Upscale (Task 7.3 -- per-frame Real-ESRGAN, base-independent)
# ---------------------------------------------------------------------------
# POST /api/video_studio/upscale (a pollable per-frame job) + /upscale/job/{id}
# + /upscale/caps + /upscale/capability + /upscale/result/{id}/{name} download
# (backend/products/video_studio/upscale.py). A short clip in -> ffmpeg frame
# extraction -> each frame through Task 2.4's Real-ESRGAN recipe (reused
# verbatim) -> ffmpeg reassembly at the source fps with the original audio
# muxed back in. **Base-independent**: acquiring the small, SHARED
# `image_upscale` tool unloads everything else first,
# so VRAM stays small (ESRGAN only).

app.include_router(video_studio_upscale_service.router)


# ---------------------------------------------------------------------------
# Static frontend
# ---------------------------------------------------------------------------
# Mounted last (after the /api/* routes above) so those routes always take
# priority; everything else -- "/" for index.html, "/css/...", "/js/...",
# "/pages/..." -- is served straight out of frontend/ with no build step.

# Dev mode (`./start_offline_ai.sh --dev`, backend/dev_mode.py): the state
# route open pages poll, and a StaticFiles that adds their refresh script and
# turns off browser caching. A normal launch serves the plain StaticFiles.
if config.DEV_RELOAD:
    app.include_router(dev_mode.router)
    dev_mode.install_log_filter()
_static_files = dev_mode.DevStaticFiles if config.DEV_RELOAD else StaticFiles
app.mount("/", _static_files(directory=config.FRONTEND_DIR, html=True), name="frontend")
