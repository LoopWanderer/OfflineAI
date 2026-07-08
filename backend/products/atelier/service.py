"""service.py -- Atelier picker + sub-module switch (Task 6.1).

`01_PROJECT_DESIGN.md` §7.1 "Product Objective" / §7.4 "UX / User Journey":
Atelier is an **umbrella**, not one always-loaded product. Each of its six
sub-modules (Language Teacher, Wedding, Dance Coach, Acting Coach, PPT
Maker, Storyforge Studio) is its OWN product-scope with the Model
Manager/idle policy/session store -- distinct from the umbrella "atelier"
id the dashboard tile itself uses (`backend/main.py::PRODUCTS`) -- so that
loading one sub-module's models never drags another's along, and leaving
one sub-module for another unloads + wipes exactly that one.

This module is the router BEHIND the picker (mounted in `backend/main.py`
via `backend/products/atelier/__init__.py`'s aggregation). It owns three
routes:

    GET  /api/atelier/modules            -- the six picker cards (pure data).
    GET  /api/atelier/{module}/status    -- introspection: is this
                                            sub-module's product-scope
                                            currently active, and what (if
                                            anything) is resident for it.
                                            Loads nothing.
    POST /api/atelier/switch             -- the picker's module-switch hook:
                                            opening a sub-module (or
                                            returning to the bare picker)
                                            first unloads + wipes the
                                            PREVIOUS sub-module.

Every actual feature (course authoring, invitations, pose scoring, ...)
lands in Tasks 6.2-6.7 as its own router, `include_router()`-ed alongside
this one in `__init__.py` under `/api/atelier/<its module id>/...` --
this task only builds the shell they attach to. Opening any view loads no
model (the lazy-load rule): nothing here ever calls
`model_manager.acquire()`.

The switch endpoint fires two hooks for the sub-module being left:

  - the UNLOAD hook -- `ModelManager.unload_product()` -- which ALWAYS
    logs a line, whether or not that sub-module had anything resident, so
    the switch is observable in the logs even before any sub-module wires
    real models (Tasks 6.2+ add the `acquire()` calls this actually frees).
  - the SESSION-WIPE hook -- `SessionStore.wipe()`, the same drop-the-
    ephemeral-session + secure-delete-temp-uploads path
    `frontend/js/session_wipe.js` beacons to `POST /api/session/wipe` on
    page exit (`backend/session.py`) -- fired here explicitly on an
    in-page module switch rather than waiting for the whole Atelier page
    to close.

Sandbox note (`dev_phases/01_SANDBOX_WORKFLOW.md`): every touchpoint here
(`model_manager`, `idle_policy`, `session`) already runs for real in mock
mode (their own modules' docstrings explain why), so this router's switch
bookkeeping is fully exercised by pytest with no mocking of its own.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend import idle_policy, model_manager, session

log = logging.getLogger("offline_ai.atelier")

router = APIRouter(prefix="/api/atelier", tags=["atelier"])


class SubModuleInfo(BaseModel):
    """One picker card. Pure data -- `GET /modules` loads no model."""

    id: str
    name: str
    description: str
    icon: str


# The six cards, in the order named throughout 01_PROJECT_DESIGN.md §7.2 /
# PHASE_6_ATELIER.md's Task 6.1 prompt. Descriptions are the one-line
# summaries from §7.2; the honest-limit notes for dance/acting/pronunciation
# belong to their own sub-module views (Tasks 6.2/6.6/6.7), not this picker.
SUB_MODULES: List[SubModuleInfo] = [
    SubModuleInfo(
        id="language_teacher",
        name="Language Teacher",
        description=(
            "Self-authoring courses + multi-modal lessons for English, "
            "Spanish, French, German, Russian, Chinese, and Japanese, with "
            "speaking-practice feedback."
        ),
        icon="\U0001F5E3️",  # speaking head
    ),
    SubModuleInfo(
        id="wedding",
        name="Wedding",
        description=(
            "Full-lifecycle wedding helper: planning, invitations, photo "
            "retouch, highlight reels, custom songs, and talking-photo "
            "keepsakes."
        ),
        icon="\U0001F492",  # wedding
    ),
    SubModuleInfo(
        id="dance_coach",
        name="Dance Coach",
        description=(
            "Record a practice attempt against a reference clip for a "
            "match score and per-limb feedback -- an objective mirror, not "
            "expert critique."
        ),
        icon="\U0001F483",  # dancer
    ),
    SubModuleInfo(
        id="acting_coach",
        name="Acting Coach",
        description=(
            "A voiced scene partner plus objective delivery signals "
            "(emotion, expression, pacing) -- not a judgment of \"good "
            "acting.\""
        ),
        icon="\U0001F3AD",  # theater masks
    ),
    SubModuleInfo(
        id="ppt_maker",
        name="PPT Maker",
        description=(
            "An outline turns into an editable slide deck (.pptx/PDF), "
            "with optional generated slide images."
        ),
        icon="\U0001F4CA",  # bar chart
    ),
    SubModuleInfo(
        id="storyforge_studio",
        name="Storyforge Studio",
        description=(
            "An illustrated storybook with a consistent recurring "
            "character across pages, exported as a narrated PDF book."
        ),
        icon="\U0001F4D6",  # open book
    ),
]

_BY_ID = {module.id: module for module in SUB_MODULES}


def product_id_for(module_id: str) -> str:
    """The Model-Manager/idle-policy/session product-scope id for a
    sub-module. Distinct from the umbrella "atelier" dashboard-tile id
    (`backend/main.py::PRODUCTS`) -- each sub-module is its OWN scope, per
    01_PROJECT_DESIGN.md §7.1: "each sub-module loads only its own
    models"."""
    return f"atelier_{module_id}"


def _module_or_404(module_id: str) -> SubModuleInfo:
    module = _BY_ID.get(module_id)
    if module is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Unknown Atelier sub-module '{module_id}' -- must be one "
                f"of {sorted(_BY_ID)}"
            ),
        )
    return module


@router.get("/modules", response_model=List[SubModuleInfo])
def list_modules() -> List[SubModuleInfo]:
    """The six picker cards. Loads no model (the lazy-load rule)."""
    return SUB_MODULES


class ModuleStatus(BaseModel):
    """Introspection for a sub-module's view: is ITS product-scope
    currently the one the Model Manager holds resident, and if so what.
    `loaded_models`/`estimated_vram_gb` are zeroed when this sub-module
    is not the active one -- residency never leaks across sub-modules."""

    module: str
    product_id: str
    active: bool
    loaded_models: List[str]
    estimated_vram_gb: float


@router.get("/{module_id}/status", response_model=ModuleStatus)
def module_status(module_id: str) -> ModuleStatus:
    """Opening a sub-module's view loads nothing -- this just reports
    whatever the Model Manager already knows, so the empty view (and
    Task 6.1's manual VRAM-flat check) can show it stayed at zero."""
    module = _module_or_404(module_id)
    product_id = product_id_for(module.id)
    manager_status = model_manager.get_manager().status()
    active = manager_status["active_product"] == product_id
    return ModuleStatus(
        module=module.id,
        product_id=product_id,
        active=active,
        loaded_models=manager_status["loaded_models"] if active else [],
        estimated_vram_gb=manager_status["estimated_vram_gb"] if active else 0.0,
    )


class SwitchRequest(BaseModel):
    """`to_module` is the sub-module being opened (null/omitted == the
    user returned to the bare picker, no sub-module open). `from_module`
    is the sub-module being LEFT (null/omitted == there was none, e.g.
    the very first card opened from the picker)."""

    to_module: Optional[str] = None
    from_module: Optional[str] = None


class SwitchResponse(BaseModel):
    status: str
    to_module: Optional[str]
    from_module: Optional[str]
    unloaded: bool
    wiped_turns: int
    wiped_results: int


@router.post("/switch", response_model=SwitchResponse)
def switch_module(payload: SwitchRequest) -> SwitchResponse:
    """The picker's module-switch hook. Validates both ids (when given),
    then -- if a sub-module is actually being LEFT for a different one --
    fires the unload hook and the session-wipe hook for it, in that order,
    before touching the idle policy for the sub-module being entered.

    Opening a sub-module never loads a model here; only that sub-module's
    OWN feature handlers (Tasks 6.2+) call `model_manager.acquire()`, on
    submit.
    """
    to_module = _module_or_404(payload.to_module).id if payload.to_module else None
    from_module = _module_or_404(payload.from_module).id if payload.from_module else None

    unloaded = False
    wipe_stats = {"turns": 0, "results": 0, "had_temp_dir": 0}

    if from_module and from_module != to_module:
        prev_product_id = product_id_for(from_module)

        # Service-style models (if any of Tasks 6.2+'s feature handlers
        # registered activity for this sub-module) unload immediately --
        # the same rule leaving any product applies (backend/idle_policy.py
        # product_left(), mirroring backend/main.py's wipe_session route).
        idle_policy.get_policy().product_left(prev_product_id)

        # The unload hook. ModelManager.unload_product() ALWAYS logs a
        # line -- "unloading X" when something was resident, "nothing to
        # unload" otherwise -- so the switch is observable in the logs
        # from Task 6.1 onward, before any sub-module has real models to
        # free.
        unloaded = model_manager.get_manager().unload_product(prev_product_id)

        # The session-wipe hook: drop the previous sub-module's ephemeral
        # session (any transient results/turns Tasks 6.2+ record under its
        # product-scope) and securely delete its temp-uploads folder --
        # the identical path session_wipe.js beacons on page exit, fired
        # here explicitly on an in-page switch.
        wipe_stats = session.get_store().wipe(prev_product_id)

        log.info(
            "atelier: left '%s' -> '%s' -- unload hook fired (unloaded=%s); "
            "session wiped (%d turn(s), %d result(s))",
            from_module, to_module or "(picker)", unloaded,
            wipe_stats["turns"], wipe_stats["results"],
        )

    if to_module:
        # A generic touch only -- never loads anything (a bare touch on a
        # product with nothing resident is a no-op, per idle_policy.py).
        idle_policy.get_policy().touch(product_id_for(to_module))

    return SwitchResponse(
        status="ok",
        to_module=to_module,
        from_module=from_module,
        unloaded=unloaded,
        wiped_turns=wipe_stats["turns"],
        wiped_results=wipe_stats["results"],
    )
