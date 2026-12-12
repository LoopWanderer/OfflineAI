"""Tests for the Atelier picker + sub-module switch shell (Task 6.1).

01_PROJECT_DESIGN.md §7.1/§7.4 + `dev_phases/PHASE_6_ATELIER.md` Task 6.1:
Atelier is an umbrella, not one product -- each of its sub-modules is
its OWN product-scope with the Model Manager/idle policy/session store, so
that opening one never drags another's models along and switching away
from one unloads + wipes exactly that one.

`backend/products/atelier/service.py` is the router under test: it never
calls `model_manager.acquire()` itself (opening a sub-module loads
nothing -- only its own future feature handlers, Tasks 6.2+, will), so the
Model Manager / idle policy / session store here are the REAL app-wide
singletons (mirroring `tests/test_text_hub.py`'s `chat_env` fixture) --
this task's "Done when" is exercised for real, not against a fake.
"""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient

from backend import config, idle_policy, model_manager, resource_monitor, session
from backend.main import app
from backend.products.atelier import service as atelier_service

client = TestClient(app)

# PPT Maker, Dance Coach and Acting Coach were removed, and Brand Designer and
# Clothes Designer added, on 2026-12-08. Storyforge Studio was removed on
# 2026-12-12.
REMOVED_MODULE_IDS = {"ppt_maker", "dance_coach", "acting_coach", "storyforge_studio"}
EXPECTED_MODULE_IDS = {
    "language_teacher",
    "wedding",
    "brand_designer",
    "clothes_designer",
}


@pytest.fixture()
def atelier_env(monkeypatch):
    """Fresh app-wide Model Manager / idle policy / session store for every
    test -- the switch hook touches all three global singletons."""
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    manager = model_manager.get_manager()
    policy = idle_policy.get_policy()
    store = session.get_store()
    manager.release_all()
    policy.clear()
    store.wipe_all()
    yield
    manager.release_all()
    policy.clear()
    store.wipe_all()


# ---------------------------------------------------------------------------
# GET /api/atelier/modules -- the picker cards (loads nothing)
# ---------------------------------------------------------------------------


def test_list_modules_returns_the_expected_modules(atelier_env):
    response = client.get("/api/atelier/modules")
    assert response.status_code == 200
    body = response.json()
    assert len(body) == len(EXPECTED_MODULE_IDS)
    assert {item["id"] for item in body} == EXPECTED_MODULE_IDS
    for item in body:
        assert item["name"]
        assert item["description"]
        assert item["icon"]
    # Pure data -- listing the cards never touches the Model Manager.
    assert model_manager.get_manager().status()["active_product"] is None


def test_product_id_for_scopes_each_module_distinctly():
    ids = {atelier_service.product_id_for(m) for m in EXPECTED_MODULE_IDS}
    assert len(ids) == len(EXPECTED_MODULE_IDS)
    for module in EXPECTED_MODULE_IDS:
        assert atelier_service.product_id_for(module) == f"atelier_{module}"
    # Distinct from the umbrella dashboard-tile id.
    assert "atelier" not in ids


# ---------------------------------------------------------------------------
# GET /api/atelier/{module}/status -- introspection only, loads nothing
# ---------------------------------------------------------------------------


def test_removed_modules_are_gone(atelier_env):
    for module_id in REMOVED_MODULE_IDS:
        assert client.get(f"/api/atelier/{module_id}/status").status_code == 404
        resp = client.post("/api/atelier/switch", json={"to_module": module_id})
        assert resp.status_code == 404


def test_storyforge_studio_was_removed(atelier_env):
    """The owner removed Storyforge Studio on 2026-12-12: no card, no view, no
    routes, no settings, no backend package and no style LoRAs in the manifest."""
    import importlib

    for method, path in (
        ("get", "/api/atelier/storyforge_studio/config"),
        ("get", "/api/atelier/storyforge_studio/stories"),
        ("post", "/api/atelier/storyforge_studio/story"),
        ("post", "/api/atelier/storyforge_studio/illustrate"),
        ("post", "/api/atelier/storyforge_studio/narrate"),
    ):
        assert getattr(client, method)(path).status_code in (404, 405), path
    assert "storyforge_studio" not in {m["id"] for m in client.get("/api/atelier/modules").json()}

    page = client.get("/pages/atelier.html").text
    assert "storyforge_studio" not in page and 'id="sf-' not in page
    assert client.get("/js/atelier_storyforge_studio.js").status_code == 404
    css = client.get("/css/style.css").text
    assert ".sf-" not in css and "#sf-" not in css

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("backend.products.atelier.storyforge_studio.service")
    assert not [name for name in dir(config) if name.startswith("STORYFORGE")]
    for name in ("flux_realism_lora.safetensors", "flux_cinematic_lora.safetensors",
                 "flux_pixar_3d_lora.safetensors", "flux_anime_lora.safetensors",
                 "flux_vector_lora.safetensors"):
        assert name not in config.COMFY_AUX_MODEL_FILES, name


def test_module_status_unknown_module_404(atelier_env):
    response = client.get("/api/atelier/not_a_real_module/status")
    assert response.status_code == 404


@pytest.mark.parametrize("module_id", sorted(EXPECTED_MODULE_IDS))
def test_module_status_reports_inactive_with_nothing_loaded(atelier_env, module_id):
    response = client.get(f"/api/atelier/{module_id}/status")
    assert response.status_code == 200
    body = response.json()
    assert body == {
        "module": module_id,
        "product_id": f"atelier_{module_id}",
        "active": False,
        "loaded_models": [],
        "estimated_vram_gb": 0.0,
    }


def test_module_status_reflects_residency_only_for_the_active_sub_module(atelier_env):
    product_id = atelier_service.product_id_for("wedding")
    model_manager.get_manager().acquire(product_id, ["vlm"])

    response = client.get("/api/atelier/wedding/status")
    body = response.json()
    assert body["active"] is True
    assert body["loaded_models"] == ["vlm"]
    assert body["estimated_vram_gb"] > 0.0

    # A DIFFERENT sub-module's status must never see this residency --
    # each sub-module is its own product-scope (01_PROJECT_DESIGN.md §7.1).
    other = client.get("/api/atelier/language_teacher/status").json()
    assert other["active"] is False
    assert other["loaded_models"] == []
    assert other["estimated_vram_gb"] == 0.0


# ---------------------------------------------------------------------------
# POST /api/atelier/switch -- the module-switch hook
# ---------------------------------------------------------------------------


def test_switch_rejects_unknown_to_module(atelier_env):
    response = client.post("/api/atelier/switch", json={"to_module": "nope"})
    assert response.status_code == 404


def test_switch_rejects_unknown_from_module(atelier_env):
    response = client.post(
        "/api/atelier/switch",
        json={"to_module": "wedding", "from_module": "nope"},
    )
    assert response.status_code == 404


def test_opening_the_first_module_from_the_picker_loads_nothing(atelier_env):
    response = client.post("/api/atelier/switch", json={"to_module": "brand_designer"})
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "to_module": "brand_designer",
        "from_module": None,
        "unloaded": False,
        "wiped_turns": 0,
        "wiped_results": 0,
    }
    assert model_manager.get_manager().status()["active_product"] is None


def test_switching_to_the_same_module_is_a_noop(atelier_env):
    response = client.post(
        "/api/atelier/switch",
        json={"to_module": "wedding", "from_module": "wedding"},
    )
    body = response.json()
    assert body["unloaded"] is False
    assert body["wiped_turns"] == 0
    assert body["wiped_results"] == 0


def test_switch_fires_the_unload_hook_log_line_even_with_nothing_resident(
    atelier_env, caplog
):
    # Task 6.1's Done-when: "switching modules fires the unload hook (log
    # line)". ModelManager.unload_product() always logs, whether or not
    # anything was actually resident -- the state every sub-module is in
    # before Task 6.2+ wires real acquire() calls, so the hook must still
    # be observably firing today.
    with caplog.at_level(logging.INFO, logger="offline_ai.model_manager"):
        response = client.post(
            "/api/atelier/switch",
            json={"to_module": "wedding", "from_module": "language_teacher"},
        )
    assert response.status_code == 200
    assert response.json()["unloaded"] is False

    prev_id = atelier_service.product_id_for("language_teacher")
    unload_lines = [
        record.message
        for record in caplog.records
        if record.name == "offline_ai.model_manager"
        and f"unload_product('{prev_id}')" in record.message
    ]
    assert unload_lines, "expected ModelManager.unload_product to log a line on switch"
    assert "nothing to unload" in unload_lines[0]


def test_switch_unloads_and_wipes_the_previous_module_when_something_was_loaded(
    atelier_env, caplog
):
    prev_id = atelier_service.product_id_for("language_teacher")
    manager = model_manager.get_manager()
    manager.acquire(prev_id, ["vlm"])
    session.get_store().add_turn(prev_id, "user", "hola")
    session.get_store().record_result(prev_id, "some_key", "some_value")

    with caplog.at_level(logging.INFO, logger="offline_ai.model_manager"):
        response = client.post(
            "/api/atelier/switch",
            json={"to_module": "wedding", "from_module": "language_teacher"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["unloaded"] is True
    assert body["wiped_turns"] == 1
    assert body["wiped_results"] == 1

    # The unload actually happened -- the Model Manager holds nothing now
    # (opening "wedding" itself never acquires anything either).
    status = manager.status()
    assert status["active_product"] is None
    assert status["loaded_models"] == []

    # The session-wipe hook actually ran.
    assert session.get_store().has_session(prev_id) is False

    unload_lines = [
        record.message
        for record in caplog.records
        if record.name == "offline_ai.model_manager"
        and f"unloading '{prev_id}'" in record.message
    ]
    assert unload_lines


def test_returning_to_the_picker_also_fires_the_hooks(atelier_env):
    prev_id = atelier_service.product_id_for("language_teacher")
    model_manager.get_manager().acquire(prev_id, ["vlm"])
    session.get_store().add_turn(prev_id, "user", "hi")

    response = client.post(
        "/api/atelier/switch",
        json={"to_module": None, "from_module": "language_teacher"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["to_module"] is None
    assert body["unloaded"] is True
    assert body["wiped_turns"] == 1
    assert session.get_store().has_session(prev_id) is False


# ---------------------------------------------------------------------------
# Frontend wiring -- the picker page + JS are served locally, no CDN
# ---------------------------------------------------------------------------


def test_atelier_page_renders_every_card_and_view():
    page = client.get("/pages/atelier.html")
    assert page.status_code == 200
    for module_id in EXPECTED_MODULE_IDS:
        assert f'data-module="{module_id}"' in page.text
        assert f'id="view-{module_id}"' in page.text
        assert f'id="atelier-status-{module_id}"' in page.text
    for module_id in REMOVED_MODULE_IDS:
        assert f'data-module="{module_id}"' not in page.text
        assert f'id="view-{module_id}"' not in page.text
    assert "/js/atelier.js" in page.text
    assert "http://" not in page.text and "https://" not in page.text


def test_page_leave_wipes_the_open_modules_session_id(atelier_env):
    """KI-130: the pagehide wipe sent the card's data-module ("wedding"), but
    every sub-module's session is "atelier_<module>", so leaving the page wiped
    nothing. The page now sends `atelierActiveProductId()`."""
    import re

    page = client.get("/pages/atelier.html").text
    js = client.get("/js/atelier.js").text
    assert "OfflineAI.wipeOnExit(() => OfflineAI.atelierActiveProductId())" in page
    assert "wipeOnExit(() => OfflineAI.atelierActiveModule())" not in page
    assert "atelierActiveProductId = () =>" in js
    assert "activeModule ? `atelier_${activeModule}` : null" in js
    # Every card the JS can make active maps onto the backend's session id.
    cards = re.findall(r'class="hub-card" data-module="([a-z_]+)"', page)
    assert sorted(cards) == sorted(m.id for m in atelier_service.SUB_MODULES)
    for module in cards:
        assert f"atelier_{module}" == atelier_service.product_id_for(module)

    # And that id is the one that wipes: the beacon's payload with the session id
    # drops the turns; the bare module id (the old payload) left them in place.
    store = session.get_store()
    session_id = atelier_service.product_id_for("wedding")
    store.add_turn(session_id, "user", "our venue is the old mill")
    client.post("/api/session/wipe", json={"product_id": "wedding"})
    assert store.has_session(session_id) is True
    client.post("/api/session/wipe", json={"product_id": session_id})
    assert store.has_session(session_id) is False


def test_atelier_js_is_served_locally_and_calls_the_switch_endpoint():
    js = client.get("/js/atelier.js")
    assert js.status_code == 200
    assert "/api/atelier/switch" in js.text
    assert "/api/atelier/modules" in js.text
    assert "atelierActiveModule" in js.text
    assert "http://" not in js.text and "https://" not in js.text
