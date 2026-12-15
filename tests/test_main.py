"""Tests for backend.main (Task 0.2 -- FastAPI app + static dashboard shell)."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import config
from backend.main import PRODUCTS, app

EXPECTED_PRODUCT_IDS = {
    "text_hub",
    "image_studio",
    "audio_studio",
    "video_studio",
    "atelier",
    "knowledge_base",
}

client = TestClient(app)


def test_products_list_has_the_six_expected_products():
    assert {p.id for p in PRODUCTS} == EXPECTED_PRODUCT_IDS
    assert len(PRODUCTS) == 6
    for product in PRODUCTS:
        assert product.name
        assert product.description


def test_get_api_products_returns_six_products_with_id_name_description():
    response = client.get("/api/products")
    assert response.status_code == 200
    body = response.json()
    assert len(body) == 6
    ids = {item["id"] for item in body}
    assert ids == EXPECTED_PRODUCT_IDS
    for item in body:
        assert set(item.keys()) == {"id", "name", "description"}
        assert item["name"]
        assert item["description"]


def test_activate_known_product_returns_ok_and_loads_nothing():
    response = client.post("/api/products/text_hub/activate")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "product_id": "text_hub"}


def test_activate_unknown_product_returns_404():
    response = client.post("/api/products/does_not_exist/activate")
    assert response.status_code == 404


def test_session_wipe_without_a_body_returns_ok():
    response = client.post("/api/session/wipe")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_session_wipe_accepts_a_product_id_body():
    # With nothing loaded/tracked this is a safe no-op; the Task 0.5
    # service-unload behavior is covered in the section below.
    response = client.post("/api/session/wipe", json={"product_id": "text_hub"})
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_dashboard_index_served_at_root():
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "OFFLINE AI" in response.text
    assert "tile-grid" in response.text


def test_static_css_and_js_are_served_locally_no_cdn():
    css = client.get("/css/style.css")
    assert css.status_code == 200
    js = client.get("/js/api.js")
    assert js.status_code == 200

    # "No CDN links" -- every asset the dashboard references must resolve
    # to a local frontend/ file, never an external http(s) URL.
    index = client.get("/").text
    assert "cdn." not in index.lower()
    assert "http://" not in index and "https://" not in index


def test_every_product_has_a_stub_page_reachable_over_http():
    for product in PRODUCTS:
        response = client.get(f"/pages/{product.id}.html")
        assert response.status_code == 200, product.id
        assert product.name in response.text


def test_frontend_dir_used_for_mount_matches_config():
    assert config.FRONTEND_DIR == Path(__file__).resolve().parent.parent / "frontend"
    assert (config.FRONTEND_DIR / "index.html").is_file()


# ---------------------------------------------------------------------------
# Task 0.3 -- resource monitor + live meters + Release VRAM button
# ---------------------------------------------------------------------------


def test_get_api_resources_returns_vram_and_ram_used_total_gb():
    response = client.get("/api/resources")
    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {"vram", "ram"}
    for key in ("vram", "ram"):
        assert set(body[key].keys()) == {"used_gb", "total_gb"}
        assert isinstance(body[key]["used_gb"], (int, float))
        assert isinstance(body[key]["total_gb"], (int, float))
        assert body[key]["total_gb"] >= 0
        assert body[key]["used_gb"] >= 0


def test_post_api_vram_release_returns_ok():
    response = client.post("/api/vram/release")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_resource_meter_and_release_vram_js_are_served_locally():
    for name in ("resource_meter.js", "release_vram.js"):
        response = client.get(f"/js/{name}")
        assert response.status_code == 200, name
        assert "text/javascript" in response.headers["content-type"] or (
            "application/javascript" in response.headers["content-type"]
        )


def test_every_page_includes_and_enables_the_meters_and_release_button():
    pages = ["/"] + [f"/pages/{product.id}.html" for product in PRODUCTS]
    for page in pages:
        html = client.get(page).text
        assert "resource_meter.js" in html, page
        assert "release_vram.js" in html, page
        assert 'id="vram-fill"' in html and 'id="ram-fill"' in html, page
        assert 'id="release-vram-btn"' in html, page
        assert 'release-vram-btn" disabled' not in html, page


# ---------------------------------------------------------------------------
# Task 0.4 -- Model Manager core: /api/vram/release wiring + introspection
# ---------------------------------------------------------------------------


def test_get_api_models_status_reports_the_model_manager_state():
    from backend import model_manager

    manager = model_manager.get_manager()
    manager.release_all()

    response = client.get("/api/models/status")
    assert response.status_code == 200
    assert response.json() == {
        "active_product": None,
        "loaded_models": [],
        "estimated_vram_gb": 0.0,
    }


def test_post_api_vram_release_really_releases_via_the_model_manager(monkeypatch):
    # End-to-end through HTTP, mock mode: acquire a product's models, see
    # them on /api/models/status AND on the /api/resources VRAM meter
    # (no-GPU fallback reads the Model Manager estimate), then click
    # "Release VRAM" and watch both return to baseline.
    from backend import model_manager, resource_monitor

    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    manager = model_manager.get_manager()
    try:
        manager.acquire("text_hub", ["vlm"])

        status = client.get("/api/models/status").json()
        assert status["active_product"] == "text_hub"
        assert status["loaded_models"] == ["vlm"]
        assert status["estimated_vram_gb"] == 6.05
        assert client.get("/api/resources").json()["vram"]["used_gb"] == 6.05

        response = client.post("/api/vram/release")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}
    finally:
        manager.release_all()

    assert client.get("/api/models/status").json() == {
        "active_product": None,
        "loaded_models": [],
        "estimated_vram_gb": 0.0,
    }
    assert client.get("/api/resources").json()["vram"]["used_gb"] == 0.0


# ---------------------------------------------------------------------------
# Task 0.5 -- lazy-load + idle-unload policy hooks
# ---------------------------------------------------------------------------


@pytest.fixture()
def clean_policy_and_manager(monkeypatch, tmp_path):
    """Fresh app-wide manager/policy/session state, VRAM meter on the no-GPU
    fallback (reads the Model Manager estimate), cleanup guaranteed. The
    session store's temp root is redirected to a throwaway dir so the
    session-aware dev chat handler (Task 0.8) never writes the repo tree."""
    from backend import idle_policy, model_manager, resource_monitor, session

    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    store = session.get_store()
    monkeypatch.setattr(store, "tmp_root", tmp_path / "session_tmp")
    manager = model_manager.get_manager()
    policy = idle_policy.get_policy()
    manager.release_all()
    policy.clear()
    store.wipe_all()
    yield policy, manager
    manager.release_all()
    policy.clear()
    store.wipe_all()


def test_activate_touches_the_policy_but_loads_nothing(clean_policy_and_manager):
    # The manual check's first half: opening a product keeps VRAM flat.
    response = client.post("/api/products/image_studio/activate")
    assert response.status_code == 200

    assert client.get("/api/models/status").json() == {
        "active_product": None,
        "loaded_models": [],
        "estimated_vram_gb": 0.0,
    }
    assert client.get("/api/resources").json()["vram"]["used_gb"] == 0.0


def test_dev_submit_lazy_loads_inside_the_feature_handler(clean_policy_and_manager):
    # The manual check's second half: a fake service submission loads
    # (the meter rises) -- loading happens ONLY inside feature handlers.
    response = client.post(
        "/api/dev/submit",
        json={
            "product_id": "image_studio",
            "style": "service",
            "model_keys": ["image_control"],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["loaded_models"] == ["image_control"]
    assert body["estimated_vram_gb"] == 14.0
    assert body["seconds_until_idle_unload"] == pytest.approx(
        config.SERVICE_IDLE_UNLOAD_S, abs=2.0
    )
    assert client.get("/api/resources").json()["vram"]["used_gb"] == 14.0


def test_wipe_with_a_product_id_unloads_service_models_immediately(
    clean_policy_and_manager,
):
    client.post(
        "/api/dev/submit",
        json={"product_id": "image_studio", "style": "service",
              "model_keys": ["image_control"]},
    )
    assert client.get("/api/models/status").json()["loaded_models"] == [
        "image_control"
    ]

    response = client.post("/api/session/wipe", json={"product_id": "image_studio"})
    assert response.status_code == 200

    assert client.get("/api/models/status").json() == {
        "active_product": None,
        "loaded_models": [],
        "estimated_vram_gb": 0.0,
    }
    assert client.get("/api/resources").json()["vram"]["used_gb"] == 0.0


def test_wipe_keeps_chatbot_models_resident_for_their_idle_window(
    clean_policy_and_manager,
):
    client.post(
        "/api/dev/submit",
        json={"product_id": "text_hub", "style": "chatbot", "model_keys": ["vlm"]},
    )
    response = client.post("/api/session/wipe", json={"product_id": "text_hub"})
    assert response.status_code == 200

    # Chatbot-style models linger; only the ~10-minute idle rule (the
    # sweeper) unloads them.
    assert client.get("/api/models/status").json()["loaded_models"] == ["vlm"]


def test_dev_submit_rejects_unknown_products_and_model_keys(
    clean_policy_and_manager,
):
    assert (
        client.post("/api/dev/submit", json={"product_id": "nope"}).status_code
        == 404
    )
    response = client.post(
        "/api/dev/submit",
        json={"product_id": "text_hub", "model_keys": ["not_a_model"]},
    )
    assert response.status_code == 400
    assert client.get("/api/models/status").json()["loaded_models"] == []


def test_lifespan_starts_and_stops_the_idle_sweeper(clean_policy_and_manager):
    # TestClient used as a context manager runs the lifespan: the sweeper
    # task must be running while the app is up and cancelled on shutdown.
    with TestClient(app) as lifespan_client:
        task = app.state.idle_sweeper
        assert not task.done()
        assert lifespan_client.get("/api/products").status_code == 200
    assert task.done()


# ---------------------------------------------------------------------------
# Task 0.7 -- SSE token streaming end-to-end (POST /api/dev/chat)
# ---------------------------------------------------------------------------


@pytest.fixture()
def fast_mock_vlm(monkeypatch):
    """Install a zero-delay mock VLM client as the app-wide client so the
    route tests stream instantly and deterministically (the config default
    adds a per-token delay for the live typing effect on the page)."""
    from backend import vlm

    monkeypatch.setattr(vlm, "_client", vlm.MockVLMClient(token_delay_s=0))
    yield
    monkeypatch.setattr(vlm, "_client", None)


def _sse_tokens(body: str) -> list[str]:
    """Pull the streamed token strings out of an SSE response body."""
    import json

    tokens: list[str] = []
    for block in body.split("\n\n"):
        line = block.strip()
        if not line.startswith("data:"):
            continue
        data = line[len("data:"):].strip()
        if not data or data == "[DONE]":
            continue
        payload = json.loads(data)
        if "token" in payload:
            tokens.append(payload["token"])
    return tokens


def test_dev_chat_streams_sse_and_lazy_loads_the_vlm(
    clean_policy_and_manager, fast_mock_vlm
):
    _, manager = clean_policy_and_manager
    # Lazy-load: nothing is resident before the first message.
    assert manager.status()["loaded_models"] == []

    response = client.post(
        "/api/dev/chat", json={"prompt": "tell me about the Roman Empire"}
    )
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert response.headers.get("cache-control") == "no-cache"

    body = response.text
    assert "data: " in body
    assert body.rstrip().endswith("data: [DONE]")  # clean terminator

    reply = "".join(_sse_tokens(body))
    assert reply  # at least one token streamed
    assert "Roman Empire" in reply  # the mock echoes the prompt topic
    assert "[mock vlm]" in reply

    # The first message lazy-loaded the VLM (chatbot-style) -- visible on
    # the VRAM meter (no-GPU fallback reads the Model Manager estimate).
    assert manager.status()["loaded_models"] == ["vlm"]
    assert manager.status()["active_product"] == "text_hub"
    assert client.get("/api/resources").json()["vram"]["used_gb"] == 6.05


def test_dev_chat_passes_the_system_persona_to_the_vlm(
    clean_policy_and_manager, fast_mock_vlm
):
    response = client.post(
        "/api/dev/chat",
        json={"prompt": "ahoy", "system": "You are PirateGPT."},
    )
    assert response.status_code == 200
    reply = "".join(_sse_tokens(response.text))
    assert "persona: You are PirateGPT" in reply


def test_dev_chat_rejects_unknown_product_and_loads_nothing(
    clean_policy_and_manager, fast_mock_vlm
):
    _, manager = clean_policy_and_manager
    response = client.post(
        "/api/dev/chat", json={"prompt": "hi", "product_id": "does_not_exist"}
    )
    assert response.status_code == 404
    assert manager.status()["loaded_models"] == []


def test_dev_chat_rejects_empty_prompt_and_loads_nothing(
    clean_policy_and_manager, fast_mock_vlm
):
    _, manager = clean_policy_and_manager
    assert client.post("/api/dev/chat", json={"prompt": "   "}).status_code == 422
    # a missing prompt field is a pydantic 422 as well
    assert client.post("/api/dev/chat", json={}).status_code == 422
    assert manager.status()["loaded_models"] == []


def test_dev_chat_page_and_stream_js_are_served_locally_no_cdn():
    page = client.get("/pages/dev_chat.html")
    assert page.status_code == 200
    assert "Dev Chat" in page.text
    assert "/js/stream.js" in page.text
    # no CDN / external assets on the dev page
    assert "cdn." not in page.text.lower()
    assert "http://" not in page.text and "https://" not in page.text

    js = client.get("/js/stream.js")
    assert js.status_code == 200
    assert "streamChat" in js.text


# ---------------------------------------------------------------------------
# KI-136: the app's INFO lines reach the launcher's console
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_import_probe(prelude: str) -> str:
    """Import backend.main in a fresh interpreter after ``prelude`` set up
    logging, log one INFO line on an app logger, and return stderr."""
    import os
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent(prelude) + textwrap.dedent(
        """
        import logging
        import backend.main  # noqa: F401
        logging.getLogger("offline_ai.session").info("ki136-probe-line")
        """
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    return result.stderr


def test_app_info_lines_show_under_uvicorns_own_logging_config():
    # What the launcher does: uvicorn applies its LOGGING_CONFIG (handlers on
    # uvicorn.* only), then imports backend.main:app.
    stderr = _run_import_probe(
        """
        import logging.config
        from uvicorn.config import LOGGING_CONFIG
        logging.config.dictConfig(LOGGING_CONFIG)
        """
    )
    lines = [line for line in stderr.splitlines() if "ki136-probe-line" in line]
    assert len(lines) == 1, stderr[-2000:]
    assert "INFO" in lines[0] and "offline_ai.session" in lines[0]


def test_app_logging_adds_nothing_when_the_root_logger_is_already_set_up():
    # A script that called logging.basicConfig first (the demos) already sees
    # the lines; the app must not print each one twice.
    stderr = _run_import_probe(
        """
        import logging
        logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
        """
    )
    lines = [line for line in stderr.splitlines() if "ki136-probe-line" in line]
    assert lines == ["offline_ai.session: ki136-probe-line"], stderr[-2000:]


def test_tile_texts_say_which_features_use_the_knowledge_base():
    # The owner decision of 2026-12-08: only the Chatbot and the Essay Writer
    # ground on the KB, behind a switch that is off by default (plus Wedding's
    # planner). The tiles used to say "all grounded" / "every text task".
    by_id = {p.id: p.description for p in PRODUCTS}
    text_hub, kb = by_id["text_hub"], by_id["knowledge_base"]
    assert "all grounded" not in text_hub
    assert "Chatbot" in text_hub and "Essay Writer" in text_hub and "switch" in text_hub
    assert "every text task" not in kb
    assert "Chatbot" in kb and "Essay" in kb and "Wedding" in kb


def test_edit_intro_no_longer_promises_a_future_task():
    page = client.get("/pages/image_studio.html").text
    assert "once Task 2.4 lands" not in page
    assert "run\n            without the Flux base loaded." in page


def test_app_start_stop_and_a_session_wipe_sweep_the_apps_comfy_files(tmp_path, monkeypatch):
    # KI-003: the app's own leftovers leave ComfyUI's input/ and output/ on
    # start, on a session wipe and on stop; any other file stays.
    from backend import comfy_driver, session

    # The session store's temp root apart from the mock's ComfyUI stand-ins:
    # the app's start and stop wipe the whole temp root (KI-149), and in the
    # real app ComfyUI's folders are outside it.
    monkeypatch.setattr(session.get_store(), "tmp_root", tmp_path / "sessions")
    monkeypatch.setattr(config, "SESSION_TMP_DIR", tmp_path / "session_tmp")
    monkeypatch.setattr(comfy_driver, "_app_files", comfy_driver._AppFiles())
    dirs = comfy_driver.comfy_file_dirs()
    for folder in dirs.values():
        folder.mkdir(parents=True)
    (dirs["input"] / "users_own.png").write_bytes(b"x")
    (dirs["output"] / "offline_ai_generate_t2i_00007_.png").write_bytes(b"x")

    def names(folder):
        return sorted(p.name for p in folder.iterdir())

    with TestClient(app) as live:
        assert names(dirs["output"]) == []  # swept on start
        (dirs["input"] / "offline_ai_in_0123456789abcdef.png").write_bytes(b"x")
        live.post("/api/session/wipe", json={"product_id": "image_studio"})
        assert names(dirs["input"]) == ["users_own.png"]  # swept on the wipe
        (dirs["output"] / "offline_ai_upscale_00001_.png").write_bytes(b"x")
    assert names(dirs["output"]) == []  # swept on stop
    assert names(dirs["input"]) == ["users_own.png"]


# ---------------------------------------------------------------------------
# KI-149 -- the app's start and stop wipe every session's temp files
# ---------------------------------------------------------------------------


@pytest.fixture()
def session_root(tmp_path, monkeypatch):
    """The app-wide store's temp root in a throwaway folder, the store empty
    before and after."""
    from backend import session

    store = session.get_store()
    monkeypatch.setattr(store, "tmp_root", tmp_path / "session_tmp")
    store.wipe_all()
    yield store
    session.SessionStore.wipe_all(store)  # the class's: a test may replace the store's


def _files_under(root):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def test_app_start_deletes_what_a_crash_left_in_the_session_temp_folder(session_root):
    # KI-149: a Ctrl+C or a crash with a page open left that product's uploads
    # and results on disk; the next start must delete them, comfy_results/ too.
    root = session_root.tmp_root
    for name in ("image_studio/edit_input_1.png", "image_studio/result.png",
                 "comfy_results/offline_ai_generate_t2i_00001_.png"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(b"left by a crash")
    with TestClient(app) as live:
        assert not root.exists()
        assert live.get("/api/products").status_code == 200


def test_app_stop_wipes_the_session_of_a_page_still_open(session_root):
    # KI-149: stopping the server with Image Studio open (no page-leave wipe)
    # must still drop the session and securely delete its files.
    with TestClient(app):
        session_root.save_upload("image_studio", "room.png", b"\x89PNG upload")
        session_root.record_result("image_studio", "job:1", {"images": ["..."]})
        session_root.add_turn("text_hub", "user", "a private question")
        assert _files_under(session_root.tmp_root) == ["image_studio/room.png"]
    assert not session_root.tmp_root.exists()
    assert session_root.product_ids() == []


def test_app_stop_cancels_a_running_job_before_its_files_go(session_root):
    # KI-149 with KI-002: the stop wipe is wipe_all(), so a job still running
    # reads cancelled and can write nothing more into the session.
    from backend import job_context

    with TestClient(app):
        ticket = job_context.open_ticket("image_studio", job_id="stop-test")
    try:
        assert ticket.is_cancelled
    finally:
        job_context.close_ticket(ticket)


def test_a_failed_start_or_stop_wipe_never_stops_the_app(session_root, monkeypatch):
    # Like the Knowledge Base's wipe: logged, never raised.
    def broken():
        raise OSError("disk gone")

    monkeypatch.setattr(session_root, "wipe_all", broken)
    with TestClient(app) as live:
        assert live.get("/api/products").status_code == 200
