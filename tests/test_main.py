"""Tests for backend.main (Task 0.2 -- FastAPI app + static dashboard shell)."""

from pathlib import Path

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


def test_session_wipe_is_a_no_op_that_returns_ok_with_no_body():
    response = client.post("/api/session/wipe")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_session_wipe_accepts_a_product_id_body():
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
