"""Tests for the Text Hub routing shell (Task 1.1).

Covers `backend/products/text_hub/service.py` (the four stub endpoints,
mounted in `backend/main.py`) and `frontend/pages/text_hub.html` /
`frontend/js/text_hub.js` (the four-card shell). See
`dev_phases/PHASE_1_TEXT_HUB.md` Task 1.1 and `01_PROJECT_DESIGN.md` §3.4.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.main import PRODUCTS, app

client = TestClient(app)

TEXT_HUB_PRODUCT = next(p for p in PRODUCTS if p.id == "text_hub")


# ---------------------------------------------------------------------------
# POST /api/text_hub/chat
# ---------------------------------------------------------------------------


def test_chat_stub_echoes_the_message_in_general_mode():
    response = client.post("/api/text_hub/chat", json={"message": "hello there"})
    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {"reply", "persona"}
    assert body["persona"] is None
    assert "hello there" in body["reply"]
    assert "general mode" in body["reply"]


def test_chat_stub_notes_the_persona_when_given():
    response = client.post(
        "/api/text_hub/chat",
        json={"message": "hi", "persona": "software_engineer"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["persona"] == "software_engineer"
    assert "software_engineer" in body["reply"]


def test_chat_rejects_empty_message():
    assert client.post("/api/text_hub/chat", json={"message": "   "}).status_code == 422
    # A missing required field is a pydantic 422 too.
    assert client.post("/api/text_hub/chat", json={}).status_code == 422


# ---------------------------------------------------------------------------
# POST /api/text_hub/translate
# ---------------------------------------------------------------------------


def test_translate_stub_echoes_text_and_languages():
    response = client.post(
        "/api/text_hub/translate",
        json={"text": "hello world", "target_lang": "spanish"},
    )
    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {"translated_text", "source_lang", "target_lang"}
    assert body["source_lang"] == "auto"  # default when omitted
    assert body["target_lang"] == "spanish"
    assert "hello world" in body["translated_text"]


def test_translate_accepts_an_explicit_source_lang_and_register():
    response = client.post(
        "/api/text_hub/translate",
        json={
            "text": "bonjour",
            "source_lang": "french",
            "target_lang": "english",
            "register": "formal",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["source_lang"] == "french"
    assert body["target_lang"] == "english"


def test_translate_rejects_empty_text():
    response = client.post(
        "/api/text_hub/translate", json={"text": "  ", "target_lang": "spanish"}
    )
    assert response.status_code == 422


def test_translate_rejects_missing_target_lang():
    response = client.post("/api/text_hub/translate", json={"text": "hello"})
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# POST /api/text_hub/novel
# ---------------------------------------------------------------------------


def test_novel_stub_echoes_the_premise():
    response = client.post(
        "/api/text_hub/novel", json={"premise": "a robot learns to paint"}
    )
    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {"draft"}
    assert "a robot learns to paint" in body["draft"]


def test_novel_accepts_all_optional_fields():
    response = client.post(
        "/api/text_hub/novel",
        json={
            "premise": "a detective in a floating city",
            "genre": "mystery",
            "target_chapters": 5,
            "words_per_chapter": 1500,
            "style_notes": "first person, noir tone",
        },
    )
    assert response.status_code == 200


def test_novel_rejects_empty_premise():
    assert client.post("/api/text_hub/novel", json={"premise": "  "}).status_code == 422
    assert client.post("/api/text_hub/novel", json={}).status_code == 422


# ---------------------------------------------------------------------------
# POST /api/text_hub/essay
# ---------------------------------------------------------------------------


def test_essay_stub_echoes_the_topic():
    response = client.post(
        "/api/text_hub/essay", json={"topic": "the economics of remote work"}
    )
    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {"essay"}
    assert "the economics of remote work" in body["essay"]


def test_essay_accepts_all_optional_fields():
    response = client.post(
        "/api/text_hub/essay",
        json={
            "topic": "climate policy",
            "essay_type": "argumentative",
            "target_words": 1200,
            "tone": "formal",
            "extra_instructions": "cite two counterarguments",
        },
    )
    assert response.status_code == 200


def test_essay_rejects_empty_topic():
    assert client.post("/api/text_hub/essay", json={"topic": " "}).status_code == 422
    assert client.post("/api/text_hub/essay", json={}).status_code == 422


# ---------------------------------------------------------------------------
# The lazy-load rule: opening the page AND submitting a stub load nothing.
# ---------------------------------------------------------------------------


@pytest.fixture()
def clean_manager(monkeypatch):
    """A fresh Model Manager + the no-GPU VRAM fallback, cleaned up after."""
    from backend import model_manager, resource_monitor

    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    manager = model_manager.get_manager()
    manager.release_all()
    yield manager
    manager.release_all()


def test_activate_text_hub_loads_nothing(clean_manager):
    response = client.post("/api/products/text_hub/activate")
    assert response.status_code == 200

    assert client.get("/api/models/status").json() == {
        "active_product": None,
        "loaded_models": [],
        "estimated_vram_gb": 0.0,
    }
    assert client.get("/api/resources").json()["vram"]["used_gb"] == 0.0


def test_stub_endpoints_never_touch_the_model_manager(clean_manager):
    client.post("/api/text_hub/chat", json={"message": "hello"})
    client.post(
        "/api/text_hub/translate", json={"text": "hi", "target_lang": "spanish"}
    )
    client.post("/api/text_hub/novel", json={"premise": "a premise"})
    client.post("/api/text_hub/essay", json={"topic": "a topic"})

    assert clean_manager.status() == {
        "active_product": None,
        "loaded_models": [],
        "estimated_vram_gb": 0.0,
    }
    assert client.get("/api/resources").json()["vram"]["used_gb"] == 0.0


# ---------------------------------------------------------------------------
# The page: four cards, four views, meters, no CDN.
# ---------------------------------------------------------------------------

CARD_VIEWS = ("chatbot", "translate", "novel", "essay")


def test_text_hub_page_renders_with_title_and_meters():
    response = client.get("/pages/text_hub.html")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    html = response.text
    assert TEXT_HUB_PRODUCT.name in html
    assert 'id="vram-fill"' in html and 'id="ram-fill"' in html
    assert 'id="release-vram-btn"' in html


def test_text_hub_page_has_all_four_cards():
    html = client.get("/pages/text_hub.html").text
    for view in CARD_VIEWS:
        assert f'class="hub-card" data-view="{view}"' in html, view
    assert "Chatbot" in html
    assert "Translation" in html
    assert "Novel Writer" in html
    assert "Essay Writer" in html


def test_text_hub_page_has_all_four_views():
    html = client.get("/pages/text_hub.html").text
    for view in CARD_VIEWS:
        assert f'id="view-{view}"' in html, view
    # Chat layout for Chatbot; form + result layout for the other three.
    assert 'id="chat-log"' in html and 'id="chat-form"' in html
    for prefix in ("translate", "novel", "essay"):
        assert f'id="{prefix}-form"' in html, prefix
        assert f'id="{prefix}-result"' in html, prefix
        assert f'id="{prefix}-output"' in html, prefix


def test_text_hub_page_includes_text_hub_js_and_wires_session_wipe():
    html = client.get("/pages/text_hub.html").text
    assert "/js/text_hub.js" in html
    assert 'OfflineAI.wipeOnExit("text_hub")' in html


def test_text_hub_page_has_no_cdn_or_external_assets():
    html = client.get("/pages/text_hub.html").text
    assert "cdn." not in html.lower()
    assert "http://" not in html and "https://" not in html


def test_text_hub_js_is_served_locally_with_js_content_type():
    response = client.get("/js/text_hub.js")
    assert response.status_code == 200
    assert (
        "text/javascript" in response.headers["content-type"]
        or "application/javascript" in response.headers["content-type"]
    )
    assert "textHubApi" in response.text


def test_text_hub_js_calls_all_four_stub_routes():
    js = client.get("/js/text_hub.js").text
    for path in (
        "/api/text_hub/chat",
        "/api/text_hub/translate",
        "/api/text_hub/novel",
        "/api/text_hub/essay",
    ):
        assert path in js, path
