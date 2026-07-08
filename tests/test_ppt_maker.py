"""Tests for the Atelier PPT Maker sub-module (Task 6.3).

01_PROJECT_DESIGN.md §7.2 item 5 + dev_phases/PHASE_6_ATELIER.md Task 6.3:
VLM -> schema-enforced slide JSON (validated + auto-retry), python-pptx render
with built-in themes + speaker notes + optional Flux slide images (one engine at
a time), and PDF export via LibreOffice with a documented pptx-only fallback.
Everything model-facing runs against the sandbox mocks (vlm/comfy), and the
python-pptx render runs FOR REAL (§3 of the sandbox workflow); only image/deck
QUALITY and REAL LibreOffice PDF conversion are Phase-8 ledger rows.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging

import pytest
from fastapi.testclient import TestClient

from backend import config, idle_policy, model_manager, resource_monitor, session
from backend.main import app
from backend.products.atelier.ppt_maker import jobs, outline as ol
from backend.products.atelier.ppt_maker import render_pptx, slide_images

client = TestClient(app)

BASE = "/api/atelier/ppt_maker"
PPT_PRODUCT = config.PPT_MAKER_PRODUCT_ID


@pytest.fixture()
def ppt_env(monkeypatch):
    """Fresh app-wide Model Manager / idle policy / session store per test."""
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
# A stub ChatClient for the REAL author's parse/validate/retry loop
# ---------------------------------------------------------------------------


class StubClient:
    """A `vlm.ChatClient`-shaped stub returning a scripted sequence of replies,
    so `VLMDeckAuthor`'s real loop (parse + validate + auto-retry) runs for real
    in the sandbox without the mock VLM."""

    def __init__(self, replies):
        self._replies = list(replies)
        self.calls = []

    async def chat(self, messages, *, max_tokens=1024, temperature=0.7, max_images=None):
        self.calls.append(messages)
        if self._replies:
            return self._replies.pop(0)
        return "not json"

    async def chat_stream(self, messages, **kwargs):  # pragma: no cover - unused
        yield await self.chat(messages, **kwargs)


def _valid_deck_json(topic="RAG systems", n=10):
    return ol.deck_to_json(ol.build_mock_deck(ol.DeckSpec(topic=topic, slide_count=n).normalized()))


# ===========================================================================
# Schema + validation
# ===========================================================================


def test_mock_deck_is_schema_valid_across_sizes():
    for n in (config.PPT_MAKER_MIN_SLIDES, 5, 10, config.PPT_MAKER_MAX_SLIDES):
        deck = ol.build_mock_deck(ol.DeckSpec(topic="Widgets", slide_count=n).normalized())
        assert ol.validate_deck(deck) == [], f"n={n} should validate"
        slides = deck["slides"]
        assert slides[0]["type"] == "title"
        assert slides[1]["type"] == "agenda"
        assert slides[-1]["type"] == "closing"
        assert all(s["type"] == "content" for s in slides[2:-1])
        # Every content slide carries bullets + speaker notes.
        for s in slides[2:-1]:
            assert s["bullets"] and s["speaker_notes"].strip()


def test_deck_has_at_least_three_image_prompt_slides_for_default_size():
    # The Task-6.3 manual test is "a 10-slide deck with 3 generated images".
    deck = ol.build_mock_deck(ol.DeckSpec(topic="Widgets", slide_count=10).normalized())
    assert len(ol.image_prompt_slides(deck)) == 3


def test_validate_deck_flags_position_and_field_errors():
    errors = ol.validate_deck(
        {
            "title": "",
            "tone": "nonsense",
            "slides": [
                {"type": "content", "title": "wrong first", "bullets": ["x"], "speaker_notes": "n"},
                {"type": "agenda", "title": "Agenda", "bullets": ["a"]},
                {"type": "content", "title": "c", "bullets": ["b"], "speaker_notes": "n"},
                {"type": "content", "title": "not a closing", "bullets": ["b"], "speaker_notes": "n"},
            ],
        }
    )
    joined = " ".join(errors)
    assert "title:" in joined
    assert "tone:" in joined
    assert "FIRST slide must be a 'title'" in joined
    assert "LAST slide must be a 'closing'" in joined


def test_validate_deck_flags_content_without_bullets_or_notes():
    deck = ol.build_mock_deck(ol.DeckSpec(topic="X", slide_count=6).normalized())
    deck["slides"][2]["bullets"] = []
    deck["slides"][3].pop("speaker_notes")
    errors = ol.validate_deck(deck)
    assert any("bullets" in e for e in errors)
    assert any("speaker_notes" in e for e in errors)


def test_validate_deck_enforces_bullet_ceiling():
    deck = ol.build_mock_deck(ol.DeckSpec(topic="X", slide_count=6).normalized())
    deck["slides"][2]["bullets"] = ["b"] * (config.PPT_MAKER_MAX_BULLETS + 1)
    assert any("at most" in e and "bullets" in e for e in ol.validate_deck(deck))


def test_slide_count_is_clamped_to_bounds():
    assert ol.DeckSpec(topic="x", slide_count=1).normalized().slide_count == config.PPT_MAKER_MIN_SLIDES
    assert ol.DeckSpec(topic="x", slide_count=999).normalized().slide_count == config.PPT_MAKER_MAX_SLIDES


def test_unsupported_tone_and_empty_topic_rejected():
    with pytest.raises(ol.UnsupportedToneError):
        ol.DeckSpec(topic="x", tone="sarcastic").normalized()
    with pytest.raises(ol.OutlineError):
        ol.DeckSpec(topic="  ").normalized()


# ===========================================================================
# Reply parsing
# ===========================================================================


def test_parse_deck_json_handles_fenced_and_chatty_replies():
    import json

    obj = {"a": 1}
    assert ol.parse_deck_json(json.dumps(obj)) == obj
    assert ol.parse_deck_json("```json\n" + json.dumps(obj) + "\n```") == obj
    assert ol.parse_deck_json("Sure!\n" + json.dumps(obj) + "\nEnjoy.") == obj
    with pytest.raises(ol.DeckParseError):
        ol.parse_deck_json("no json here")


# ===========================================================================
# The authors (real loop + mock)
# ===========================================================================


def test_vlm_author_succeeds_on_first_valid_reply():
    stub = StubClient([_valid_deck_json()])
    author = ol.VLMDeckAuthor(stub)
    deck = asyncio.run(author.author(ol.DeckSpec(topic="RAG systems", slide_count=10)))
    assert ol.validate_deck(deck) == []
    assert deck["id"].startswith("deck-")
    assert len(stub.calls) == 1


def test_vlm_author_auto_retries_with_the_error_in_the_reprompt():
    # First reply is malformed (empty slides); second is valid. The retry must
    # carry the validation error text (the auto-retry contract).
    bad = '{"title":"t","slides":[]}'
    stub = StubClient([bad, _valid_deck_json()])
    author = ol.VLMDeckAuthor(stub, max_retries=2)
    deck = asyncio.run(author.author(ol.DeckSpec(topic="RAG", slide_count=10)))
    assert ol.validate_deck(deck) == []
    assert len(stub.calls) == 2
    retry_user = stub.calls[1][-1]["content"]
    assert "did NOT satisfy the schema" in retry_user
    assert "slides" in retry_user


def test_vlm_author_raises_after_exhausting_retries():
    stub = StubClient(["garbage", "still garbage", "nope"])
    author = ol.VLMDeckAuthor(stub, max_retries=2)
    with pytest.raises(ol.OutlineError):
        asyncio.run(author.author(ol.DeckSpec(topic="RAG")))
    assert len(stub.calls) == 3  # 1 initial + 2 retries


def test_get_author_picks_mock_in_mock_mode_and_real_with_explicit_client():
    assert isinstance(ol.get_author(), ol.MockDeckAuthor)
    assert isinstance(ol.get_author(StubClient([])), ol.VLMDeckAuthor)


def test_grounding_context_is_injected_into_the_authoring_prompt():
    spec = ol.DeckSpec(topic="RAG", slide_count=6).normalized()
    messages = ol.build_authoring_messages(spec, grounding_context="KB CONTEXT HERE")
    assert "KB CONTEXT HERE" in messages[-1]["content"]


# ===========================================================================
# Export / import round-trip
# ===========================================================================


def test_deck_export_import_roundtrip_and_rekeys_id():
    deck = ol.normalize_deck(ol.build_mock_deck(ol.DeckSpec(topic="Widgets", slide_count=8).normalized()))
    text = ol.deck_to_json(deck)
    reimported = ol.deck_from_json(text)
    assert ol.validate_deck(reimported) == []
    assert reimported["id"] != deck["id"]
    assert reimported["title"] == deck["title"]


def test_deck_from_json_rejects_invalid():
    with pytest.raises(ol.DeckParseError):
        ol.deck_from_json("{ not json")
    with pytest.raises(ol.DeckValidationError):
        ol.deck_from_json('{"title":"t"}')


# ===========================================================================
# render_pptx: real python-pptx render (editable text + notes + images)
# ===========================================================================


def test_render_deck_produces_openable_pptx_with_notes(ppt_env, tmp_path):
    deck = ol.normalize_deck(ol.build_mock_deck(ol.DeckSpec(topic="Widgets", slide_count=10).normalized()))
    path = render_pptx.render_deck(deck, out_path=tmp_path / "d.pptx", theme="aurora")
    assert path.is_file() and path.stat().st_size > 0
    from pptx import Presentation

    prs = Presentation(str(path))
    assert len(list(prs.slides)) == 10
    # Speaker notes present on every content slide.
    notes = sum(
        1 for s in prs.slides if s.has_notes_slide and s.notes_slide.notes_text_frame.text.strip()
    )
    assert notes == 7  # the 7 content slides carry notes
    # Editable text runs exist (not a flattened image).
    assert any(sh.has_text_frame and sh.text_frame.text.strip() for s in prs.slides for sh in s.shapes)


def test_render_deck_embeds_slide_images(ppt_env, tmp_path):
    deck = ol.normalize_deck(ol.build_mock_deck(ol.DeckSpec(topic="Widgets", slide_count=10).normalized()))
    # A tiny valid PNG per image-prompt slide.
    png = _tiny_png()
    images = {s["index"]: png for s in ol.image_prompt_slides(deck)}
    path = render_pptx.render_deck(deck, out_path=tmp_path / "d.pptx", images=images)
    from pptx import Presentation

    prs = Presentation(str(path))
    pics = sum(1 for s in prs.slides for sh in s.shapes if sh.shape_type == 13)  # PICTURE
    assert pics == 3


def test_render_deck_rejects_invalid_deck(tmp_path):
    with pytest.raises(render_pptx.RenderError):
        render_pptx.render_deck({"title": "t", "slides": []}, out_path=tmp_path / "x.pptx")


def test_resolve_theme_defaults_unknown_to_default():
    assert render_pptx.resolve_theme("aurora")["id"] == "aurora"
    assert render_pptx.resolve_theme("does_not_exist")["id"] == config.PPT_MAKER_DEFAULT_THEME
    assert render_pptx.resolve_theme(None)["id"] == config.PPT_MAKER_DEFAULT_THEME


def test_all_three_themes_render(ppt_env, tmp_path):
    deck = ol.normalize_deck(ol.build_mock_deck(ol.DeckSpec(topic="X", slide_count=6).normalized()))
    for theme_id in config.PPT_MAKER_THEMES:
        path = render_pptx.render_deck(deck, out_path=tmp_path / f"{theme_id}.pptx", theme=theme_id)
        assert path.stat().st_size > 0


# ===========================================================================
# render_pptx: PDF export capability gate + documented fallback
# ===========================================================================


def test_pdf_export_unavailable_raises_documented_error(tmp_path, monkeypatch):
    # Force "no LibreOffice on PATH" -> the pptx-only fallback error.
    monkeypatch.setattr(render_pptx.shutil, "which", lambda name: None)
    assert render_pptx.pdf_export_available() is False
    deck = ol.normalize_deck(ol.build_mock_deck(ol.DeckSpec(topic="X", slide_count=6).normalized()))
    pptx = render_pptx.render_deck(deck, out_path=tmp_path / "d.pptx")
    with pytest.raises(render_pptx.PdfExportUnavailableError):
        render_pptx.export_pdf(pptx)


def test_find_libreoffice_probes_configured_binaries(monkeypatch):
    seen = []

    def fake_which(name):
        seen.append(name)
        return "/usr/bin/soffice" if name == "soffice" else None

    monkeypatch.setattr(render_pptx.shutil, "which", fake_which)
    assert render_pptx.find_libreoffice() == "/usr/bin/soffice"
    assert "soffice" in seen


# ===========================================================================
# slide_images: engine sequencing (VLM -> swap to Flux -> release), one at a time
# ===========================================================================


def test_slide_images_swaps_out_vlm_then_releases_flux(ppt_env, caplog, tmp_path):
    deck = ol.normalize_deck(ol.build_mock_deck(ol.DeckSpec(topic="X", slide_count=10).normalized()))
    manager = model_manager.get_manager()
    # Pretend authoring left the VLM resident under this product.
    slide_images.acquire_engine(config.PPT_MAKER_VLM_KEY, manager=manager)

    with caplog.at_level(logging.INFO):
        images = slide_images.render_slide_images(deck, save_dir=tmp_path, manager=manager)

    assert len(images) == 3
    assert all(i["data_url"].startswith("data:image/png;base64,") for i in images)
    # After the batch, Flux is RELEASED -- nothing resident under this product.
    status = manager.status()
    assert status["loaded_models"] == []
    assert status["estimated_vram_gb"] <= 16.0

    text = "\n".join(r.message for r in caplog.records)
    assert "swapping engine" in text  # the VLM->Flux within-product swap fired
    assert "released Flux" in text


def test_slide_images_noop_when_no_image_prompts(ppt_env, tmp_path):
    deck = ol.normalize_deck(ol.build_mock_deck(ol.DeckSpec(topic="X", slide_count=6).normalized()))
    for s in deck["slides"]:
        s.pop("image_prompt", None)
    assert slide_images.render_slide_images(deck, save_dir=tmp_path) == []


# ===========================================================================
# API: config / outline / decks / edit / images / render / export-import
# ===========================================================================


def test_config_endpoint_exposes_form_data(ppt_env):
    body = client.get(f"{BASE}/config").json()
    assert set(body["tones"]) == set(config.PPT_MAKER_TONES)
    assert {t["id"] for t in body["themes"]} == set(config.PPT_MAKER_THEMES)
    assert body["default_slides"] == config.PPT_MAKER_DEFAULT_SLIDES
    assert isinstance(body["pdf_available"], bool)
    assert "LibreOffice" in body["pdf_unavailable_note"]


def _outline(topic="RAG systems", audience="engineers", slide_count=10, tone="professional", **kw):
    resp = client.post(
        f"{BASE}/outline",
        json={"topic": topic, "audience": audience, "slide_count": slide_count, "tone": tone, **kw},
    )
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["id"]
    assert jobs.join(job_id, timeout=30)
    done = client.get(f"{BASE}/job/{job_id}").json()
    assert done["status"] == "complete", done
    return done["result"]["deck"]


def test_outline_then_list_and_fetch_deck(ppt_env):
    deck = _outline()
    assert ol.validate_deck(deck) == []
    listing = client.get(f"{BASE}/decks").json()["decks"]
    assert any(d["id"] == deck["id"] for d in listing)
    fetched = client.get(f"{BASE}/deck/{deck['id']}").json()
    assert fetched["id"] == deck["id"]


def test_outline_rejects_bad_input(ppt_env):
    assert client.post(f"{BASE}/outline", json={"topic": " "}).status_code == 422
    assert client.post(f"{BASE}/outline", json={"topic": "x", "tone": "sarcastic"}).status_code == 422


def test_edit_outline_persists_and_revalidates(ppt_env):
    deck = _outline()
    deck["slides"][2]["title"] = "Edited title"
    resp = client.put(f"{BASE}/deck/{deck['id']}", json={"deck": deck})
    assert resp.status_code == 200, resp.text
    assert resp.json()["deck"]["slides"][2]["title"] == "Edited title"
    # A broken edit is rejected.
    deck["slides"] = []
    assert client.put(f"{BASE}/deck/{deck['id']}", json={"deck": deck}).status_code == 422


def test_images_endpoint_generates_and_caches(ppt_env):
    deck = _outline()
    resp = client.post(f"{BASE}/images", json={"deck_id": deck["id"]})
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["id"]
    assert jobs.join(job_id, timeout=60)
    done = client.get(f"{BASE}/job/{job_id}").json()
    assert done["status"] == "complete", done
    assert done["result"]["generated"] == 3
    assert done["result"]["images"][0]["data_url"].startswith("data:image/")
    # Second request is served from cache (no Flux run).
    second = client.post(f"{BASE}/images", json={"deck_id": deck["id"]}).json()
    assert second["status"] == "complete"
    assert second["meta"].get("cached") is True


def test_images_rejects_deck_without_image_prompts(ppt_env):
    deck = _outline()
    for s in deck["slides"]:
        s.pop("image_prompt", None)
    client.put(f"{BASE}/deck/{deck['id']}", json={"deck": deck})
    assert client.post(f"{BASE}/images", json={"deck_id": deck["id"]}).status_code == 422


def test_render_returns_editable_pptx_download(ppt_env):
    deck = _outline()
    resp = client.post(f"{BASE}/render", json={"deck_id": deck["id"], "theme": "meadow"})
    job_id = resp.json()["id"]
    assert jobs.join(job_id, timeout=60)
    done = client.get(f"{BASE}/job/{job_id}").json()
    assert done["status"] == "complete", done
    pptx = done["result"]["pptx"]
    assert pptx["data_url"].startswith(
        "data:application/vnd.openxmlformats-officedocument.presentationml.presentation;base64,"
    )
    # The downloaded bytes open as a real presentation.
    raw = base64.b64decode(pptx["data_url"].split(",", 1)[1])
    from pptx import Presentation

    prs = Presentation(io.BytesIO(raw))
    assert len(list(prs.slides)) == len(deck["slides"])


def test_render_with_images_embeds_them(ppt_env):
    deck = _outline()
    imgs = client.post(f"{BASE}/images", json={"deck_id": deck["id"]}).json()
    assert jobs.join(imgs["id"], timeout=60)
    resp = client.post(
        f"{BASE}/render", json={"deck_id": deck["id"], "include_images": True}
    )
    assert jobs.join(resp.json()["id"], timeout=60)
    done = client.get(f"{BASE}/job/{resp.json()['id']}").json()
    assert done["result"]["image_count"] == 3
    raw = base64.b64decode(done["result"]["pptx"]["data_url"].split(",", 1)[1])
    from pptx import Presentation

    prs = Presentation(io.BytesIO(raw))
    pics = sum(1 for s in prs.slides for sh in s.shapes if sh.shape_type == 13)
    assert pics == 3


def test_render_pdf_falls_back_cleanly_when_conversion_unavailable(ppt_env, monkeypatch):
    # Force no-LibreOffice so PDF export takes the documented pptx-only fallback.
    monkeypatch.setattr(render_pptx.shutil, "which", lambda name: None)
    deck = _outline()
    resp = client.post(f"{BASE}/render", json={"deck_id": deck["id"], "include_pdf": True})
    assert jobs.join(resp.json()["id"], timeout=60)
    done = client.get(f"{BASE}/job/{resp.json()['id']}").json()
    assert done["status"] == "complete", done
    assert done["result"]["pdf"] is None
    assert "LibreOffice" in done["result"]["pdf_note"]  # the honest note
    # ...but the .pptx is always produced.
    assert done["result"]["pptx"]["bytes"] > 0


def test_render_unknown_deck_404(ppt_env):
    assert client.post(f"{BASE}/render", json={"deck_id": "nope"}).status_code == 404


def test_export_and_import_via_api(ppt_env):
    deck = _outline(topic="Widgets", slide_count=8)
    export = client.get(f"{BASE}/deck/{deck['id']}/export").json()
    assert export["data_url"].startswith("data:application/json;base64,")
    assert export["filename"].endswith(".oaideck.json")
    imported = client.post(f"{BASE}/import", json={"deck": deck})
    assert imported.status_code == 200, imported.text
    assert imported.json()["summary"]["slide_count"] == 8


def test_import_rejects_invalid_deck(ppt_env):
    assert client.post(f"{BASE}/import", json={"deck": {"title": "t"}}).status_code == 422


def test_delete_deck(ppt_env):
    deck = _outline()
    assert client.delete(f"{BASE}/deck/{deck['id']}").status_code == 200
    assert client.get(f"{BASE}/deck/{deck['id']}").status_code == 404


# ===========================================================================
# KB grounding: source notes ground on the shared KB (Task 6.3 "Done when")
# ===========================================================================


def test_outline_grounds_source_notes_on_the_kb(ppt_env, monkeypatch, tmp_path):
    # Ingest a document into an ISOLATED temp KB (swapped for the singleton the
    # outline job grounds through), then author with source notes that hit it ->
    # the outline job reports grounded=True with the source attributed.
    from backend.knowledge_base import kb_service, retrieve

    kb = kb_service.KnowledgeBase(
        store_dir=tmp_path / "kb",
        retriever=retrieve.Retriever(index_dir=tmp_path / "kb" / "index"),
    )
    monkeypatch.setattr(kb_service, "_kb", kb)  # get_kb() -> this temp KB
    kb.add(
        filename="nimbus.txt",
        content_type="text/plain",
        data=(
            b"Project Nimbus is our internal rain-forecasting platform. It "
            b"ingests radar data and produces hourly precipitation maps for "
            b"field teams."
        ),
    )

    resp = client.post(
        f"{BASE}/outline",
        json={
            "topic": "Project Nimbus overview",
            "audience": "field teams",
            "slide_count": 8,
            "tone": "professional",
            "source_notes": "rain-forecasting platform radar precipitation maps",
        },
    )
    job_id = resp.json()["id"]
    assert jobs.join(job_id, timeout=30)
    done = client.get(f"{BASE}/job/{job_id}").json()
    assert done["status"] == "complete", done
    assert done["meta"]["grounded"] is True
    assert done["result"]["sources"], "expected at least one grounded source"


# ===========================================================================
# Switching sub-modules wipes the deck library (Task 6.1 hook)
# ===========================================================================


def test_leaving_ppt_maker_wipes_its_decks(ppt_env):
    _outline()
    assert client.get(f"{BASE}/decks").json()["decks"]
    client.post("/api/atelier/switch", json={"to_module": "wedding", "from_module": "ppt_maker"})
    assert client.get(f"{BASE}/decks").json()["decks"] == []


# ===========================================================================
# Frontend wiring -- local assets only, PPT Maker UI present
# ===========================================================================


def test_atelier_page_has_ppt_maker_ui():
    page = client.get("/pages/atelier.html").text
    for id_ in ("ppt-outline-form", "ppt-topic", "ppt-slide-count", "ppt-tone",
                "ppt-outline-editor", "ppt-render-btn"):
        assert f'id="{id_}"' in page, id_
    assert "/js/atelier_ppt_maker.js" in page


def test_ppt_maker_js_served_locally():
    js = client.get("/js/atelier_ppt_maker.js").text
    assert f"{BASE}/outline" in js
    assert f"{BASE}/render" in js
    assert "http://" not in js and "https://" not in js


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _tiny_png() -> bytes:
    """A 1x1 white PNG (enough for python-pptx to embed as a real picture)."""
    return base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )
