"""Tests for Text Hub KB grounding with automatic fallback (Task 1.3).

`dev_phases/PHASE_1_TEXT_HUB.md` Task 1.3 and `01_PROJECT_DESIGN.md` §3.2
"Knowledge-Base grounding with fallback" / §8.2 "Query".

`backend/products/text_hub/kb_client.py` is the grounding layer every Text Hub
feature calls: it queries the shared KB, keeps hits at/above a relevance
threshold, assembles a bounded context block (retrieved text with source names
+ the real image/keyframe files via `resolve_media`), and returns source
metadata for the UI's "grounded on: X" chips -- or an EMPTY grounding (empty
KB / nothing relevant) so the caller answers model-only with zero user-visible
difference. There is NO toggle: grounding is always attempted.

The three cases the task names -- **empty KB -> model-only**, **relevant hits
-> context included**, **image hit -> media attached** -- are covered against a
hermetic `FakeKB` (deterministic scores) AND against a real temp-backed
`KnowledgeBase` (the real FAISS + `resolve_media` path). Route-level tests then
prove the chat flow grounds every message and streams the sources prelude for
the chips. Everything runs FOR REAL in the sandbox (mock embedder / mock VLM);
only real bge-m3 semantics and the real grounded answer are deferred (Phase 8,
docs/DEFERRED_VERIFICATION.md).
"""

from __future__ import annotations

import base64
import io
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import (
    config,
    idle_policy,
    model_manager,
    resource_monitor,
    session,
    vlm,
)
from backend.knowledge_base import kb_service, retrieve
from backend.main import app
from backend.products.text_hub import kb_client

client = TestClient(app)


# ---------------------------------------------------------------------------
# A hermetic fake KB exposing exactly the surface kb_client.ground() uses.
# ---------------------------------------------------------------------------


def _hit(
    doc_id,
    text,
    score,
    *,
    media_type="text",
    chunk_index=0,
    metadata=None,
    media_file=None,
    source_file=None,
):
    """One KB query hit dict (the shape `Retriever.query` returns), plus a
    private `_media_file` the FakeKB's resolve_media promotes to `media_path`."""
    return {
        "doc_id": doc_id,
        "chunk_text": text,
        "score": score,
        "media_type": media_type,
        "chunk_index": chunk_index,
        "source_file": source_file or f"originals/{doc_id}/{doc_id}",
        "added_at": "2026-01-01T00:00:00+00:00",
        "metadata": metadata or {},
        "_media_file": media_file,
    }


class FakeKB:
    """A minimal stand-in for `KnowledgeBase`: `query` returns the pre-seeded
    hits verbatim (scores are fixed, so threshold behaviour is deterministic
    and independent of any embedder), `resolve_media` attaches the seeded
    `media_path` for visual hits (mirroring the real one), and `get_doc`
    yields a record with the display filename."""

    def __init__(self, hits=(), names=None):
        self._hits = [dict(h) for h in hits]
        self._names = dict(names or {})

    def query(self, text, k=None):
        limit = len(self._hits) if k is None else int(k)
        return [dict(h) for h in self._hits[:limit]]

    def resolve_media(self, hits):
        out = []
        for hit in hits:
            hit = dict(hit)
            if hit.get("media_type") in kb_client._VISUAL_MEDIA_TYPES and hit.get(
                "_media_file"
            ):
                hit["media_path"] = hit["_media_file"]
            out.append(hit)
        return out

    def get_doc(self, doc_id):
        name = self._names.get(doc_id)
        return SimpleNamespace(original_filename=name) if name else None


def _png_file(tmp_path, name="red.png", size=(80, 80), colour="red"):
    path = tmp_path / name
    Image.new("RGB", size, colour).save(path, format="PNG")
    return path


# ===========================================================================
# The three core cases the task names -- against the FAKE KB (deterministic)
# ===========================================================================


def test_empty_kb_grounds_nothing_and_falls_back_to_model_only():
    result = kb_client.ground("what is the smallest planet?", 2000, kb=FakeKB(hits=[]))
    assert result.grounded is False
    assert result.context_block == ""
    assert result.image_data_urls == []
    assert result.sources == []
    assert result.source_payload == []
    assert result.considered == 0


def test_relevant_hits_are_included_with_source_attribution():
    kb = FakeKB(
        hits=[
            _hit("d1", "Paris is the capital of France.", 0.81,
                 source_file="originals/d1/france.txt"),
        ],
        names={"d1": "france.txt"},
    )
    result = kb_client.ground("capital of France", 2000, kb=kb, min_score=0.30)
    assert result.grounded is True
    # The retrieved chunk text and its SOURCE NAME are both in the context.
    assert "Paris is the capital of France." in result.context_block
    assert "france.txt" in result.context_block
    assert config.KB_GROUNDING_PROMPT_MARKER in result.context_block
    # Source metadata for the chips.
    assert result.source_payload == [
        {
            "doc_id": "d1",
            "name": "france.txt",
            "media_type": "text",
            "score": 0.81,
            "detail": "",
            "has_media": False,
        }
    ]


def test_image_hit_attaches_the_actual_media(tmp_path):
    img = _png_file(tmp_path)
    kb = FakeKB(
        hits=[
            _hit("img1", "a red square photograph", 0.72, media_type="image",
                 media_file=str(img), source_file="originals/img1/red.png"),
        ],
        names={"img1": "red.png"},
    )
    result = kb_client.ground("the red square image", 2000, kb=kb, min_score=0.30)
    assert result.grounded is True
    # The ORIGINAL pixels were resolved and attached (not just the caption).
    assert len(result.image_data_urls) == 1
    assert result.image_data_urls[0].startswith("data:image/")
    assert result.sources[0].has_media is True
    assert result.context_block.count("image attached below") == 1
    # apply_to_messages folds an image_url part into the user turn, guard-safe.
    grounded = result.apply_to_messages([vlm.make_text_message("user", "the red square image")])
    parts = grounded[-1]["content"]
    assert [p["type"] for p in parts] == ["text", "image_url"]
    vlm.apply_memory_guard(grounded)  # would raise if it busted the guard


# KI-188: the highest score an unrelated question got from the real bge-m3 was 0.435,
# the lowest of a relevant one 0.464. The limit lies between them, in both places.
_UNRELATED = _hit("d1", "Opening hours of the town museum.", 0.435,
                  source_file="originals/d1/museum.txt")
_RELATED = _hit("d2", "The boiler is serviced every March.", 0.464,
                source_file="originals/d2/boiler.txt")


def _measured_kb(*hits):
    return FakeKB(hits=hits, names={"d1": "museum.txt", "d2": "boiler.txt"})


def test_chat_and_essays_leave_out_a_document_that_only_scores_like_an_unrelated_one():
    both = kb_client.ground("when is the boiler serviced?", 2000, kb=_measured_kb(_RELATED, _UNRELATED))
    assert both.source_names() == ["boiler.txt"]
    assert "museum" not in both.context_block
    assert kb_client.ground("a question about neither", 2000, kb=_measured_kb(_UNRELATED)).grounded is False


def test_the_wedding_planner_leaves_out_the_same_documents(monkeypatch):
    from backend.products.atelier.wedding import planner

    monkeypatch.setattr(kb_service, "_kb", _measured_kb(_RELATED, _UNRELATED))
    context, sources = planner.ground_query("when is the boiler serviced?")
    assert [s["name"] for s in sources] == ["boiler.txt"]
    assert "boiler" in context and "museum" not in context
    monkeypatch.setattr(kb_service, "_kb", _measured_kb(_UNRELATED))
    assert planner.ground_query("a question about neither") == ("", [])


def test_below_threshold_hits_fall_back_to_model_only():
    kb = FakeKB(hits=[_hit("d1", "only weakly related text", 0.12)])
    result = kb_client.ground("unrelated query", 2000, kb=kb, min_score=0.30)
    assert result.grounded is False
    assert result.context_block == ""
    # It DID look (the KB was not empty) -- it just found nothing relevant.
    assert result.considered == 1


# ===========================================================================
# GroundingResult.apply_to_messages + assembly details
# ===========================================================================


def test_apply_to_messages_is_a_noop_when_not_grounded():
    messages = [
        vlm.make_text_message("system", "You are helpful."),
        vlm.make_text_message("user", "hello"),
    ]
    out = kb_client.ground("q", 2000, kb=FakeKB(hits=[])).apply_to_messages(messages)
    assert out == messages  # byte-identical -> model-only, zero visible diff


def test_apply_prepends_context_and_keeps_system_prompt_untouched():
    kb = FakeKB(hits=[_hit("d1", "Mercury is the smallest planet.", 0.8)],
                names={"d1": "planets.txt"})
    result = kb_client.ground("smallest planet", 2000, kb=kb, min_score=0.30)
    messages = [
        vlm.make_text_message("system", "You are helpful."),
        vlm.make_text_message("user", "What is the smallest planet?"),
    ]
    out = result.apply_to_messages(messages)
    assert out[0] == messages[0]  # persona/system message untouched
    user_text = out[-1]["content"][0]["text"]
    assert "Mercury is the smallest planet." in user_text  # context first
    assert user_text.rstrip().endswith("What is the smallest planet?")  # question last
    assert config.KB_GROUNDING_QUESTION_LABEL in user_text


def test_apply_preserves_user_dropped_images_ahead_of_kb_images(tmp_path):
    img = _png_file(tmp_path)
    kb = FakeKB(hits=[_hit("img1", "a photo", 0.7, media_type="image",
                           media_file=str(img))], names={"img1": "red.png"})
    result = kb_client.ground("photo", 2000, kb=kb, min_score=0.30)
    # A user message that already carries a dropped image (multimodal).
    user_msg = vlm.make_image_message("look at this", _data_url(48, 48))
    out = result.apply_to_messages([user_msg])
    kinds = [p["type"] for p in out[-1]["content"]]
    # text, then the user's own image, then the KB image.
    assert kinds == ["text", "image_url", "image_url"]


def test_text_budget_bounds_the_injected_context():
    kb = FakeKB(
        hits=[_hit("d1", "A" * 400, 0.9), _hit("d2", "B" * 400, 0.8)],
        names={"d1": "one.txt", "d2": "two.txt"},
    )
    # ~50 tokens * KB_CHARS_PER_TOKEN chars = ~200 char budget -> only the
    # first hit (truncated) fits; the second is over budget and dropped.
    result = kb_client.ground("q", 50, kb=kb, min_score=0.30)
    assert result.grounded is True
    assert len(result.sources) == 1
    assert result.sources[0].name == "one.txt"
    assert "…" in result.context_block  # the first chunk was truncated
    assert "B" * 400 not in result.context_block  # the second chunk never appears


def test_max_images_caps_attached_media(tmp_path):
    a, b = _png_file(tmp_path, "a.png"), _png_file(tmp_path, "b.png", colour="blue")
    kb = FakeKB(
        hits=[
            _hit("i1", "first image", 0.9, media_type="image", media_file=str(a)),
            _hit("i2", "second image", 0.8, media_type="image", media_file=str(b)),
        ],
        names={"i1": "a.png", "i2": "b.png"},
    )
    result = kb_client.ground("images", 2000, kb=kb, min_score=0.30, max_images=1)
    assert len(result.image_data_urls) == 1  # capped
    assert result.sources[0].has_media is True
    assert result.sources[1].has_media is False  # over the image budget -> caption only


def test_source_names_dedupe_and_locators():
    kb = FakeKB(
        hits=[
            _hit("d1", "page one text", 0.8, metadata={"page": 1}),
            _hit("d1", "page three text", 0.7, metadata={"page": 3}),
            _hit("v1", "a keyframe caption", 0.6, media_type="video_keyframe",
                 metadata={"timecode": 65.0}),
        ],
        names={"d1": "report.pdf", "v1": "clip.mp4"},
    )
    result = kb_client.ground("q", 2000, kb=kb, min_score=0.30)
    # Two chunks from report.pdf -> the source name shows once in the chips list.
    assert result.source_names() == ["report.pdf", "clip.mp4"]
    # Locators: page for the doc, mm:ss timecode for the keyframe.
    details = {s.name: s.detail for s in result.sources}
    assert details["clip.mp4"] == "1:05"
    assert any(s.detail == "p.1" for s in result.sources)


def test_grounding_never_raises_swallows_a_kb_error():
    class ExplodingKB:
        def query(self, text, k=None):
            raise RuntimeError("index on fire")

    result = kb_client.ground("q", 2000, kb=ExplodingKB())
    assert result.grounded is False  # degrades to model-only, never propagates


def test_blank_query_grounds_nothing():
    assert kb_client.ground("   ", 2000, kb=FakeKB(hits=[_hit("d", "x", 0.9)])).grounded is False


# ===========================================================================
# The same three cases against a REAL temp-backed KnowledgeBase
# (the real FAISS index + resolve_media path -- only the embedder is mocked)
# ===========================================================================


@pytest.fixture()
def temp_kb(tmp_path):
    return kb_service.KnowledgeBase(
        store_dir=tmp_path / "kb",
        retriever=retrieve.Retriever(index_dir=tmp_path / "kb" / "index"),
    )


def test_real_kb_empty_is_model_only(temp_kb):
    assert kb_client.ground("anything at all", 2000, kb=temp_kb).grounded is False


def test_real_kb_text_grounding_end_to_end(temp_kb):
    temp_kb.add(filename="planets.txt", content_type="text/plain",
                data=b"The smallest planet in our Solar System is Mercury, closest to the Sun.")
    temp_kb.add(filename="cooking.txt", content_type="text/plain",
                data=b"To make a roux, melt butter and whisk in an equal weight of flour.")
    result = kb_client.ground(
        "What is the smallest planet in the Solar System?", 2000, kb=temp_kb
    )
    assert result.grounded is True
    assert "Mercury" in result.context_block
    assert result.source_names() == ["planets.txt"]  # cooking.txt below threshold


def test_real_kb_image_grounding_resolves_the_original_pixels(temp_kb, monkeypatch):
    monkeypatch.setattr(config, "TEXT_HUB_KB_MIN_SCORE", 0.30)  # the mock embedder scores lower
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "red").save(buf, format="PNG")
    temp_kb.add(filename="red.png", content_type="image/png", data=buf.getvalue())
    # The mock caption indexes the caption-prompt words (subjects/objects/
    # colours/setting) -- a "describe this image" query overlaps them and
    # clears the floor. (Real bge-m3 + a real caption would match a natural
    # question semantically; that quality is the Phase-8 deferral, DV-046.)
    result = kb_client.ground(
        "describe this image in detail mention main subjects notable objects "
        "colours text setting",
        2000,
        kb=temp_kb,
    )
    assert result.grounded is True
    assert result.image_data_urls and result.image_data_urls[0].startswith("data:image/")
    assert result.sources[0].has_media is True
    assert result.sources[0].name == "red.png"


# ===========================================================================
# Visual packs ON (KI-032): blended hits carry fused RANK scores (~0.016 per
# channel), so the floor must be checked against the bge-m3 cosine instead.
# ===========================================================================


def _pdf_bytes(pages) -> bytes:
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    pdf = canvas.Canvas(buf)
    for text in pages:
        pdf.drawString(72, 720, text)
        pdf.showPage()
    pdf.save()
    return buf.getvalue()


@pytest.fixture()
def visual_kb(tmp_path):
    """A real KB (mock embedders) with BOTH visual packs enabled."""
    from backend.knowledge_base import colqwen_index, ingest

    model_manager.get_manager().release_all()
    ingest.reset_progress()
    store = tmp_path / "kb"
    siglip = retrieve.SiglipVisualStore(index_dir=store / "index", enabled=True)
    colqwen = colqwen_index.ColqwenPageStore(
        index_dir=store / "index", store_dir=store, enabled=True,
    )
    kb = kb_service.KnowledgeBase(
        store_dir=store, retriever=retrieve.Retriever(index_dir=store / "index"),
        siglip_store=siglip, colqwen_store=colqwen,
    )
    assert siglip.available and colqwen.enabled
    yield kb
    model_manager.get_manager().release_all()
    ingest.reset_progress()


def test_visual_pack_on_text_grounding_still_fires(visual_kb):
    visual_kb.add(filename="planets.txt", content_type="text/plain",
                  data=b"The smallest planet in our Solar System is Mercury, closest to the Sun.")
    visual_kb.add(filename="cooking.txt", content_type="text/plain",
                  data=b"To make a roux, melt butter and whisk in an equal weight of flour.")
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "red").save(buf, format="PNG")
    visual_kb.add(filename="red.png", content_type="image/png", data=buf.getvalue())

    question = "What is the smallest planet in the Solar System?"
    hits = visual_kb.query(question, config.TEXT_HUB_KB_QUERY_K)
    assert all(h["score"] < config.TEXT_HUB_KB_MIN_SCORE for h in hits)  # fused ranks
    result = kb_client.ground(question, 2000, kb=visual_kb)
    assert result.grounded is True
    assert "Mercury" in result.context_block
    # cooking.txt is below the cosine floor; red.png was surfaced only by the
    # SigLIP channel and its document has no hit over the floor.
    assert result.source_names() == ["planets.txt"]


def test_visual_only_page_hits_ground_only_alongside_their_own_doc(visual_kb):
    charts = visual_kb.add(filename="charts.pdf", content_type="application/pdf",
                           data=_pdf_bytes(["Revenue chart: Q3 revenue growth of 20 percent."]))
    recipes = visual_kb.add(filename="recipes.pdf", content_type="application/pdf",
                            data=_pdf_bytes(["Bake the bread for forty minutes."]))
    result = kb_client.ground("revenue growth chart", 2000, kb=visual_kb)
    assert result.grounded is True
    pages = [s for s in result.sources if s.media_type == "pdf_page"]
    # The ColQwen page of the relevant PDF rides along (with its image) ...
    assert pages and all(s.doc_id == charts.doc_id for s in pages)
    assert pages[0].has_media is True
    # ... but the unrelated PDF's pages, which ColQwen also returns, do not.
    assert all(s.doc_id != recipes.doc_id for s in result.sources)


# ===========================================================================
# Integration through the chat route -- every message is grounded (Task 1.2 path)
# ===========================================================================


@pytest.fixture()
def grounded_chat_env(monkeypatch, tmp_path):
    """A fresh app-wide manager/policy/session, the no-GPU VRAM fallback, a
    zero-delay mock VLM, and -- the piece this file needs -- the KB SINGLETON
    swapped for an isolated temp-backed KnowledgeBase so the chat route grounds
    against a store this test controls."""
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    kb = kb_service.KnowledgeBase(
        store_dir=tmp_path / "kb",
        retriever=retrieve.Retriever(index_dir=tmp_path / "kb" / "index"),
    )
    monkeypatch.setattr(kb_service, "_kb", kb)  # get_kb() -> this temp KB
    store = session.get_store()
    monkeypatch.setattr(store, "tmp_root", tmp_path / "session_tmp")
    mock = vlm.MockVLMClient(token_delay_s=0)
    monkeypatch.setattr(vlm, "_client", mock)
    manager = model_manager.get_manager()
    policy = idle_policy.get_policy()
    manager.release_all()
    policy.clear()
    store.wipe_all()
    yield SimpleNamespace(kb=kb, mock=mock, manager=manager, policy=policy, store=store)
    manager.release_all()
    policy.clear()
    store.wipe_all()


def _sse_events(body):
    events = []
    for block in body.split("\n\n"):
        line = block.strip()
        if not line.startswith("data:"):
            continue
        data = line[len("data:"):].strip()
        if data and data != "[DONE]":
            events.append(json.loads(data))
    return events


def _sse_reply(body):
    return "".join(e["token"] for e in _sse_events(body) if "token" in e)


def _sources_of(body):
    return next((e["sources"] for e in _sse_events(body) if "sources" in e), None)


def _text_of(messages):
    parts = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    parts.append(part["text"])
    return "\n".join(parts)


def _data_url(width, height, colour="red"):
    image = Image.new("RGB", (width, height), colour)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def test_chat_is_model_only_with_no_sources_event_when_kb_empty(grounded_chat_env):
    response = client.post(
        "/api/text_hub/chat", json={"use_kb": True, "message": "tell me about the Roman Empire"}
    )
    assert response.status_code == 200
    body = response.text
    assert _sources_of(body) is None  # no grounding prelude
    # The prompt the VLM saw carries NO grounding context.
    sent = _text_of(grounded_chat_env.mock.calls[-1]["messages"])
    assert config.KB_GROUNDING_PROMPT_MARKER not in sent
    assert "Roman Empire" in _sse_reply(body)


def test_chat_grounds_and_streams_sources_when_kb_has_relevant_content(grounded_chat_env):
    grounded_chat_env.kb.add(
        filename="planet_facts.txt", content_type="text/plain",
        data=b"The smallest planet in our Solar System is Mercury. It is the "
             b"closest planet to the Sun.",
    )
    body = client.post(
        "/api/text_hub/chat",
        json={"use_kb": True, "message": "What is the smallest planet in the Solar System?"},
    ).text
    # The sources prelude drives the "grounded on: X" chips.
    sources = _sources_of(body)
    assert sources and sources[0]["name"] == "planet_facts.txt"
    assert sources[0]["has_media"] is False
    # The retrieved fact + source reached the VLM prompt.
    sent = _text_of(grounded_chat_env.mock.calls[-1]["messages"])
    assert "Mercury" in sent and "planet_facts.txt" in sent
    assert config.KB_GROUNDING_PROMPT_MARKER in sent
    # And the (mock) reply is visibly grounded.
    assert "grounded on the Knowledge Base" in _sse_reply(body)


def test_chat_grounding_attaches_a_kb_image_to_the_vlm_within_the_guard(grounded_chat_env, monkeypatch):
    monkeypatch.setattr(config, "TEXT_HUB_KB_MIN_SCORE", 0.30)  # the mock embedder scores lower
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "red").save(buf, format="PNG")
    grounded_chat_env.kb.add(
        filename="red.png", content_type="image/png", data=buf.getvalue()
    )
    body = client.post(
        "/api/text_hub/chat",
        json={"use_kb": True, "message": "describe this image in detail mention main subjects "
                         "notable objects colours text setting"},
    ).text
    # An image_url part (the resolved original) reached the VLM.
    sent_messages = grounded_chat_env.mock.calls[-1]["messages"]
    image_parts = [
        part
        for message in sent_messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "image_url"
    ]
    assert len(image_parts) >= 1
    sources = _sources_of(body)
    assert sources and any(s["has_media"] for s in sources)


def test_chat_grounding_and_a_dropped_image_stay_within_the_guard(grounded_chat_env):
    # A KB image plus a user-dropped image: total images must stay <= the guard
    # cap (the KB image budget is what's left after the dropped image).
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "red").save(buf, format="PNG")
    grounded_chat_env.kb.add(
        filename="red.png", content_type="image/png", data=buf.getvalue()
    )
    response = client.post(
        "/api/text_hub/chat",
        json={
            "use_kb": True,
            "message": "describe this image in detail mention main subjects "
                       "notable objects colours text setting",
            "images": [_data_url(50, 50)],
        },
    )
    assert response.status_code == 200
    sent_messages = grounded_chat_env.mock.calls[-1]["messages"]
    total_images = sum(
        1
        for message in sent_messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "image_url"
    )
    assert total_images <= config.VLM_MAX_IMAGES_PER_PROMPT


def test_chat_below_threshold_content_is_model_only(grounded_chat_env):
    grounded_chat_env.kb.add(
        filename="cooking.txt", content_type="text/plain",
        data=b"To make a roux, melt butter and whisk in an equal weight of flour.",
    )
    body = client.post(
        "/api/text_hub/chat", json={"use_kb": True, "message": "tell me a joke about penguins"}
    ).text
    assert _sources_of(body) is None  # nothing relevant -> model-only, no chips
    assert config.KB_GROUNDING_PROMPT_MARKER not in _text_of(
        grounded_chat_env.mock.calls[-1]["messages"]
    )


def test_chat_still_answers_when_grounding_errors(grounded_chat_env, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(grounded_chat_env.kb, "query", boom)
    response = client.post("/api/text_hub/chat", json={"use_kb": True, "message": "anything at all"})
    assert response.status_code == 200
    body = response.text
    assert _sources_of(body) is None
    assert _sse_reply(body)  # answered model-only despite the KB blowing up


def test_grounding_applies_under_a_persona_too(grounded_chat_env):
    grounded_chat_env.kb.add(
        filename="mercury.txt", content_type="text/plain",
        data=b"The smallest planet in our Solar System is Mercury.",
    )
    body = client.post(
        "/api/text_hub/chat",
        json={"use_kb": True, "message": "what is the smallest planet in the Solar System?",
              "persona": "history"},
    ).text
    assert _sources_of(body)  # grounding is persona-independent
    sent = grounded_chat_env.mock.calls[-1]["messages"]
    # Persona system prompt still leads; grounding rode into the user turn.
    from backend.products.text_hub import personas
    assert sent[0]["content"].startswith(
        personas.PERSONAS["history"].system_prompt.split("\n")[0]
    )
    assert "Mercury" in _text_of(sent)


def test_chat_ignores_the_kb_when_the_switch_is_off(grounded_chat_env):
    # Owner decision 2026-12-08: the Chatbot grounds on the KB ONLY when the
    # user switches "Use Knowledge Base" on; it is off by default.
    grounded_chat_env.kb.add(
        filename="planet_facts.txt", content_type="text/plain",
        data=b"The smallest planet in our Solar System is Mercury. It is the "
             b"closest planet to the Sun.",
    )
    for payload in (
        {"message": "What is the smallest planet in the Solar System?"},
        {"message": "What is the smallest planet in the Solar System?", "use_kb": False},
    ):
        body = client.post("/api/text_hub/chat", json=payload).text
        assert _sources_of(body) is None
        sent = _text_of(grounded_chat_env.mock.calls[-1]["messages"])
        assert config.KB_GROUNDING_PROMPT_MARKER not in sent
        assert "Mercury" not in sent
        assert "grounded on the Knowledge Base" not in _sse_reply(body)


# ===========================================================================
# The UI contract: chips are wired, and the KB switch is on Chat + Essay only
# ===========================================================================


def test_stream_js_handles_the_sources_prelude_event():
    js = client.get("/js/stream.js").text
    assert "onSources" in js
    assert "parsed.sources" in js


def test_text_hub_js_renders_grounding_chips_from_sources():
    js = client.get("/js/text_hub.js").text
    assert "renderGroundingChips" in js
    assert "onSources" in js
    assert "grounded-chip" in js  # the chip element class it builds


def test_grounding_chips_are_styled():
    css = client.get("/css/style.css").text
    assert ".grounded-chip" in css
    assert ".grounded-chips" in css


def test_kb_switch_exists_only_for_chat_and_essay_and_starts_off():
    # Owner decision 2026-12-08: a "Use Knowledge Base" switch on the Chatbot
    # and the Essay Writer, unchecked by default; Translation and the Novel
    # Writer have none (they never use the KB).
    import re

    html = client.get("/pages/text_hub.html").text
    checkboxes = re.findall(r'<input[^>]*type="checkbox"[^>]*>', html)
    ids = sorted(re.search(r'id="([^"]+)"', box).group(1) for box in checkboxes)
    assert ids == ["chat-use-kb", "essay-use-kb"]
    for box in checkboxes:
        assert "checked" not in box  # off by default
    translate = html[html.index('id="view-translate"'):html.index('id="view-novel"')]
    novel = html[html.index('id="view-novel"'):html.index('id="view-essay"')]
    for section in (translate, novel):
        assert 'type="checkbox"' not in section
        assert "grounded-chips" not in section
    js = client.get("/js/text_hub.js").text
    assert "use_kb" in js
