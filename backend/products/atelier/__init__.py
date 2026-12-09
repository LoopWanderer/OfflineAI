"""Atelier -- router aggregation (Task 6.1).

`backend/main.py` mounts a SINGLE router from this package
(`from backend.products import atelier` / `app.include_router(atelier.router)`)
under `/api/atelier/...`. This module is the aggregation point: the picker +
switch hook (`service.py`) live directly on it, and each sub-module adds its
OWN router -- mounted under `/api/atelier/<its module id>/...`, matching
`service.SUB_MODULES` -- via `router.include_router(...)` here, without ever
changing this package's mount point in `backend/main.py`.

Sub-modules: Language Teacher, Wedding, Storyforge Studio, Brand Designer and
Clothes Designer. PPT Maker, Dance Coach and Acting Coach were removed, and
Brand Designer and Clothes Designer added, on 2026-12-08 (owner decision).

See `01_PROJECT_DESIGN.md` §7 "Atelier" and `dev_phases/PHASE_6_ATELIER.md`.
"""

from __future__ import annotations

from fastapi import APIRouter

from backend.products.atelier import service

from backend.products.atelier.brand_designer import service as brand_designer_service
from backend.products.atelier.clothes_designer import service as clothes_designer_service
from backend.products.atelier.language_teacher import service as language_teacher_service
from backend.products.atelier.storyforge_studio import service as storyforge_service
from backend.products.atelier.wedding import service as wedding_service

router = APIRouter()
router.include_router(service.router)

# Language Teacher, mounted under /api/atelier/language_teacher/...
router.include_router(language_teacher_service.router)

# Storyforge Studio, mounted under /api/atelier/storyforge_studio/...
router.include_router(storyforge_service.router)

# Wedding, mounted under /api/atelier/wedding/...
router.include_router(wedding_service.router)

# Brand Designer, mounted under /api/atelier/brand_designer/...
router.include_router(brand_designer_service.router)

# Clothes Designer, mounted under /api/atelier/clothes_designer/...
router.include_router(clothes_designer_service.router)

__all__ = ["router", "service"]
