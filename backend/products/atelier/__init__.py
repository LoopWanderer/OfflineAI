"""Atelier -- router aggregation (Task 6.1).

`backend/main.py` mounts a SINGLE router from this package
(`from backend.products import atelier` / `app.include_router(atelier.router)`)
under `/api/atelier/...`. This module is the aggregation point: Task 6.1's
own routes (the picker + switch hook, `service.py`) live directly on it,
and each sub-module task (6.2 Language Teacher, 6.3 PPT Maker, 6.4
Storyforge Studio, 6.5 Wedding, 6.6 Dance Coach, 6.7 Acting Coach) adds its
OWN router -- mounted under `/api/atelier/<its module id>/...`, matching
`service.SUB_MODULES` -- via `router.include_router(...)` here, without
ever changing this package's mount point in `backend/main.py`.

See `01_PROJECT_DESIGN.md` §7 "Atelier" and `dev_phases/PHASE_6_ATELIER.md`.
"""

from __future__ import annotations

from fastapi import APIRouter

from backend.products.atelier import service

from backend.products.atelier.language_teacher import service as language_teacher_service
from backend.products.atelier.ppt_maker import service as ppt_maker_service
from backend.products.atelier.storyforge_studio import service as storyforge_service
from backend.products.atelier.wedding import service as wedding_service
from backend.products.atelier.dance_coach import service as dance_coach_service
from backend.products.atelier.acting_coach import service as acting_coach_service

router = APIRouter()
router.include_router(service.router)

# Task 6.2 -- Language Teacher, mounted under /api/atelier/language_teacher/...
router.include_router(language_teacher_service.router)

# Task 6.3 -- PPT Maker, mounted under /api/atelier/ppt_maker/...
router.include_router(ppt_maker_service.router)

# Task 6.4 -- Storyforge Studio, mounted under /api/atelier/storyforge_studio/...
router.include_router(storyforge_service.router)

# Task 6.5 -- Wedding, mounted under /api/atelier/wedding/...
router.include_router(wedding_service.router)

# Task 6.6 -- Dance Coach, mounted under /api/atelier/dance_coach/...
router.include_router(dance_coach_service.router)

# Task 6.7 -- Acting Coach, mounted under /api/atelier/acting_coach/...
router.include_router(acting_coach_service.router)

__all__ = ["router", "service"]
