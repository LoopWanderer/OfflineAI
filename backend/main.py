"""main.py -- FastAPI app: stub API routes + the static dashboard shell.

Serves the API under `/api/...` and mounts `frontend/` as the static site
(so `frontend/index.html` renders at `/`, and `frontend/pages/<id>.html`,
`frontend/css/...`, `frontend/js/...` are served at their matching paths --
no build step, nothing fetched from a CDN).

This is Task 0.2 (`dev_phases/PHASE_0_FOUNDATION.md`): the six products are
hardcoded metadata (id/name/description) and the activate/wipe routes are
no-op stubs. Model loading, the resource meters, and real session handling
land in later Phase 0 tasks (0.3 onward) behind these same routes.

See `01_PROJECT_DESIGN.md` "Technical Stack", "Frontend (in detail)", and
"UX / User Journey" for the full spec.
"""

from __future__ import annotations

from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend import config, model_manager, resource_monitor

app = FastAPI(title="OFFLINE AI")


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
            "Chat personas, translation, novel and essay writing -- all "
            "grounded in the shared Knowledge Base."
        ),
    ),
    Product(
        id="image_studio",
        name="Image Studio",
        description=(
            "Generate, edit, upscale, and restore images -- plus Virtual "
            "Staging, Image-to-3D, and rPPG."
        ),
    ),
    Product(
        id="audio_studio",
        name="Audio Studio",
        description=(
            "Text-to-speech with voice cloning, transcription, "
            "voice/singing conversion, and music generation."
        ),
    ),
    Product(
        id="video_studio",
        name="Video Studio",
        description=(
            "Text/image-to-video, video face swap, upscale, and style "
            "transfer."
        ),
    ),
    Product(
        id="atelier",
        name="Atelier",
        description=(
            "The creative & coaching suite: Language Teacher, Wedding, "
            "Dance Coach, Acting Coach, PPT Maker, and Storyforge Studio."
        ),
    ),
    Product(
        id="knowledge_base",
        name="Knowledge Base",
        description=(
            "The shared document store every text task can ground its "
            "answers on. Add, browse, and manage files here."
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


@app.get("/api/products", response_model=list[Product])
def list_products() -> list[Product]:
    return PRODUCTS


@app.post("/api/products/{product_id}/activate", response_model=ActivateResponse)
def activate_product(product_id: str) -> ActivateResponse:
    if product_id not in _PRODUCTS_BY_ID:
        raise HTTPException(status_code=404, detail=f"Unknown product '{product_id}'")
    # Stub: activation never loads a model. Per "When models load and
    # unload" in 01_PROJECT_DESIGN.md, loading only happens on the user's
    # first chat message / first submission inside the product itself (the
    # Model Manager + lazy-load policy arrive in Tasks 0.4-0.5). This route
    # only confirms the product exists so the dashboard can navigate to it.
    return ActivateResponse(status="ok", product_id=product_id)


@app.post("/api/session/wipe", response_model=WipeResponse)
def wipe_session(payload: Optional[WipeRequest] = None) -> WipeResponse:
    # Stub: no-op. Real ephemeral in-memory session/temp-file wipe lands in
    # Task 0.8 (backend/session.py) and the KB store wipe in Task 0.9.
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
    model_manager.get_manager().release_all()
    return VramReleaseResponse(status="ok")


@app.get("/api/models/status", response_model=ModelsStatusResponse)
def models_status() -> ModelsStatusResponse:
    # Model Manager introspection for the UI (Task 0.4): which product is
    # active, which models are resident, and their estimated VRAM cost.
    return ModelsStatusResponse(**model_manager.get_manager().status())


# ---------------------------------------------------------------------------
# Static frontend
# ---------------------------------------------------------------------------
# Mounted last (after the /api/* routes above) so those routes always take
# priority; everything else -- "/" for index.html, "/css/...", "/js/...",
# "/pages/..." -- is served straight out of frontend/ with no build step.

app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")
