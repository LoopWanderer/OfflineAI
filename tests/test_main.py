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
