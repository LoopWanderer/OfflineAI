"""Tests for files attached straight into the Chatbot and the Essay Writer.

Owner request (2026-12-08): upload files directly in the Chatbot and the Essay
Writer, without adding them to the Knowledge Base first. Covers
`backend/products/text_hub/attachments.py` (parsing, the per-feature session
lists, the excerpt picker, the prompt folding), the routes in `service.py`
(`/api/text_hub/attachments/{chat|essay}`), and how the chat turn and the
essay calls use the files. Everything runs for real in the sandbox against the
mock VLM; only the real model's use of the excerpts is a hardware check.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import config, idle_policy, model_manager, resource_monitor, session, vlm
from backend.knowledge_base import kb_service, retrieve
from backend.main import app
from backend.products.text_hub import attachments, jobs, writers

client = TestClient(app)

LYRICS = (
    "Lantern Song (a made-up song for the tests)\n\n"
    "Verse one: the harbour lights are burning low,\n"
    "the paper boats drift where the cold tides go.\n\n"
    "Chorus: carry the lantern, carry it home,\n"
    "over the water, never alone."
)


def run(coro):
    return asyncio.run(coro)


def _png_bytes(width: int = 32, height: int = 32, colour: str = "blue") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(buffer, format="PNG")
    return buffer.getvalue()


def _docx_bytes(paragraphs, table_rows=()) -> bytes:
    import docx

    document = docx.Document()
    for text in paragraphs:
        document.add_paragraph(text)
    if table_rows:
        table = document.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r, row in enumerate(table_rows):
            for c, value in enumerate(row):
                table.cell(r, c).text = value
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _pdf_bytes(pages) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    for text in pages:
        pdf.drawString(72, 760, text)
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def _sse_events(body: str) -> list:
    events = []
    for block in body.split("\n\n"):
        line = block.strip()
        if line.startswith("data:"):
            data = line[len("data:"):].strip()
            if data and data != "[DONE]":
                events.append(json.loads(data))
    return events


def _sse_reply(body: str) -> str:
    return "".join(e["token"] for e in _sse_events(body) if "token" in e)


def _text_of(messages) -> str:
    parts = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.extend(p["text"] for p in content if p.get("type") == "text")
    return "\n".join(parts)


def _image_count(messages) -> int:
    return sum(
        1
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "image_url"
    )


@pytest.fixture()
def store(monkeypatch, tmp_path):
    the_store = session.get_store()
    monkeypatch.setattr(the_store, "tmp_root", tmp_path / "session_tmp")
    the_store.wipe_all()
    yield the_store
    the_store.wipe_all()


@pytest.fixture()
def hub_env(monkeypatch, tmp_path):
    """Route-level isolation (mirrors test_writers.essay_env): no-GPU VRAM
    fallback, an isolated empty KB, a throwaway session root, a zero-delay
    mock VLM, fresh manager/policy/session state."""
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    kb = kb_service.KnowledgeBase(
        store_dir=tmp_path / "kb",
        retriever=retrieve.Retriever(index_dir=tmp_path / "kb" / "index"),
    )
    monkeypatch.setattr(kb_service, "_kb", kb)
    monkeypatch.setattr(config, "ESSAY_MOCK_SECTION_DELAY_S", 0)
    the_store = session.get_store()
    monkeypatch.setattr(the_store, "tmp_root", tmp_path / "session_tmp")
    mock = vlm.MockVLMClient(token_delay_s=0)
    monkeypatch.setattr(vlm, "_client", mock)
    manager = model_manager.get_manager()
    policy = idle_policy.get_policy()
    manager.release_all()
    policy.clear()
    the_store.wipe_all()
    yield SimpleNamespace(kb=kb, mock=mock, manager=manager, policy=policy, store=the_store)
    manager.release_all()
    policy.clear()
    the_store.wipe_all()


# ===========================================================================
# Parsing
# ===========================================================================


def test_plain_text_and_lyrics_files_parse_whole(store):
    for name in ("song.txt", "song.md", "song.lrc", "notes.srt"):
        item = attachments.parse_upload(name, LYRICS.encode("utf-8"), scope="chat", store=store)
        assert item.kind == "document"
        assert "carry the lantern" in item.text
        assert item.truncated is False
        public = item.to_public()
        assert public["name"] == name and public["approx_tokens"] > 0
        assert "text" not in public  # the text itself never goes back to the UI


def test_html_is_reduced_to_text(store):
    raw = b"<html><head><style>p{color:red}</style><script>alert(1)</script></head>" \
          b"<body><h1>Title</h1><p>Body &amp; soul</p></body></html>"
    item = attachments.parse_upload("page.html", raw, scope="chat", store=store)
    assert "Title" in item.text and "Body & soul" in item.text
    assert "<p>" not in item.text and "alert" not in item.text and "color:red" not in item.text


def test_docx_paragraphs_and_tables_are_read(store):
    data = _docx_bytes(["First paragraph.", "Second paragraph."], [["Key", "Value"]])
    item = attachments.parse_upload("report.docx", data, scope="essay", store=store)
    assert "First paragraph." in item.text and "Second paragraph." in item.text
    assert "Key | Value" in item.text


def test_pdf_pages_are_read_with_page_labels_and_the_temp_file_is_removed(store):
    data = _pdf_bytes(["Alpha page text here.", "Beta page text here."])
    item = attachments.parse_upload("paper.pdf", data, scope="chat", store=store)
    assert item.pages == 2
    assert "[page 1]" in item.text and "Alpha page" in item.text
    assert "[page 2]" in item.text and "Beta page" in item.text
    uploads = list((store.tmp_root).rglob("attach_*")) if store.tmp_root.exists() else []
    assert uploads == []


def test_long_text_is_truncated_and_flagged(store, monkeypatch):
    monkeypatch.setattr(config, "TEXT_HUB_ATTACH_MAX_CHARS", 50)
    item = attachments.parse_upload("long.txt", b"x" * 200, scope="chat", store=store)
    assert len(item.text) == 50
    assert item.truncated is True


@pytest.mark.parametrize(
    "name,data,match",
    [
        ("empty.txt", b"", "empty"),
        ("blank.txt", b"   \n  ", "no extractable text"),
        ("program.exe", b"MZ\x90\x00", "unsupported file type"),
        ("broken.docx", b"not a zip at all", "could not read"),
    ],
)
def test_bad_files_are_refused_with_a_clear_reason(store, name, data, match):
    with pytest.raises(attachments.AttachmentError, match=match):
        attachments.parse_upload(name, data, scope="chat", store=store)


def test_oversized_files_are_refused(store, monkeypatch):
    monkeypatch.setattr(config, "TEXT_HUB_ATTACH_MAX_BYTES", 10)
    with pytest.raises(attachments.AttachmentError, match="limit"):
        attachments.parse_upload("big.txt", b"y" * 11, scope="chat", store=store)


def test_images_attach_to_the_essay_but_not_the_chat(store):
    png = _png_bytes()
    with pytest.raises(attachments.AttachmentError, match="image button"):
        attachments.parse_upload("photo.png", png, scope="chat", store=store)
    item = attachments.parse_upload("photo.png", png, scope="essay", store=store)
    assert item.kind == "image"
    assert item.data_url.startswith("data:image/png;base64,")


def test_unknown_scope_is_refused(store):
    with pytest.raises(attachments.AttachmentError, match="unknown attachment target"):
        attachments.parse_upload("a.txt", b"hi", scope="novel", store=store)


# ===========================================================================
# The per-feature session lists
# ===========================================================================


def _doc(name: str, text: str) -> attachments.Attachment:
    return attachments.Attachment(
        id=f"att-{name}", name=name, kind="document", size_bytes=len(text), text=text
    )


def test_lists_are_per_feature_and_support_add_remove_clear(store):
    attachments.add_attachment("chat", _doc("a.txt", "alpha"), store)
    attachments.add_attachment("chat", _doc("b.txt", "beta"), store)
    attachments.add_attachment("essay", _doc("c.txt", "gamma"), store)
    assert [a.name for a in attachments.list_attachments("chat", store)] == ["a.txt", "b.txt"]
    assert [a.name for a in attachments.list_attachments("essay", store)] == ["c.txt"]
    assert attachments.remove_attachment("chat", "att-a.txt", store) is True
    assert attachments.remove_attachment("chat", "att-a.txt", store) is False
    assert [a.name for a in attachments.list_attachments("chat", store)] == ["b.txt"]
    assert attachments.clear_attachments("essay", store) == 1
    assert attachments.list_attachments("essay", store) == []


def test_the_file_count_is_capped(store, monkeypatch):
    monkeypatch.setattr(config, "TEXT_HUB_ATTACH_MAX_FILES", 2)
    attachments.add_attachment("chat", _doc("1.txt", "one"), store)
    attachments.add_attachment("chat", _doc("2.txt", "two"), store)
    with pytest.raises(attachments.AttachmentError, match="at most 2"):
        attachments.add_attachment("chat", _doc("3.txt", "three"), store)


def test_a_session_wipe_clears_the_lists(store):
    attachments.add_attachment("chat", _doc("a.txt", "alpha"), store)
    store.wipe("text_hub")
    assert attachments.list_attachments("chat", store) == []


# ===========================================================================
# The excerpt picker + prompt folding
# ===========================================================================


def test_small_files_go_in_whole_inside_the_frame():
    excerpt = attachments.excerpt_block(
        [_doc("song.txt", LYRICS), _doc("notes.txt", "Tempo is 92 bpm.")], "the chorus", 4000
    )
    assert excerpt.whole is True
    assert excerpt.used == ["song.txt", "notes.txt"]
    assert excerpt.block.startswith(config.TEXT_HUB_ATTACH_BLOCK_HEADER)
    assert excerpt.block.rstrip().endswith(config.TEXT_HUB_ATTACH_BLOCK_END)
    assert LYRICS in excerpt.block and "Tempo is 92 bpm." in excerpt.block


def test_no_documents_means_no_block():
    image = attachments.Attachment(
        id="img", name="x.png", kind="image", size_bytes=3, data_url="data:image/png;base64,AA=="
    )
    assert attachments.excerpt_block([], "q", 4000).has_content is False
    assert attachments.excerpt_block([image], "q", 4000).has_content is False


def test_large_files_send_the_passages_that_match_the_query(monkeypatch):
    monkeypatch.setattr(config, "TEXT_HUB_ATTACH_PASSAGE_CHARS", 200)
    filler = [f"Paragraph {i} talks about ordinary weather and gardening." for i in range(60)]
    filler.insert(37, "The secret ingredient of the festival soup is smoked paprika.")
    doc = _doc("handbook.txt", "\n\n".join(filler))
    excerpt = attachments.excerpt_block([doc], "what is the festival soup secret ingredient", 150)
    assert excerpt.whole is False
    assert excerpt.used == ["handbook.txt"]
    assert "smoked paprika" in excerpt.block
    assert "Paragraph 0 " in excerpt.block  # the opening passage is kept for orientation
    assert len(excerpt.block) < len(doc.text)
    assert "-- excerpts]" in excerpt.block


def test_apply_to_messages_folds_into_the_last_user_turn_only():
    excerpt = attachments.excerpt_block([_doc("song.txt", LYRICS)], "chorus", 4000)
    messages = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "earlier"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": [
            {"type": "text", "text": "What does the chorus say?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
        ]},
    ]
    out = attachments.apply_to_messages(messages, excerpt)
    assert out[1]["content"] == "earlier"
    last = out[-1]["content"]
    assert last[0]["text"].startswith(config.TEXT_HUB_ATTACH_BLOCK_HEADER)
    assert last[0]["text"].endswith("What does the chorus say?")
    assert last[1]["type"] == "image_url"  # the user's image is kept
    assert messages[-1]["content"][0]["text"] == "What does the chorus say?"  # input untouched


def test_the_mock_vlm_recognises_the_frame_and_answers_the_question():
    excerpt = attachments.excerpt_block([_doc("song.txt", LYRICS)], "chorus", 4000)
    messages = attachments.apply_to_messages(
        [{"role": "user", "content": "What does the chorus say?"}], excerpt
    )
    reply = run(vlm.MockVLMClient(token_delay_s=0).chat(messages))
    assert "[read the attached files]" in reply
    assert "What does the chorus say?" in reply
    assert "Lantern Song" not in reply  # it echoes the question, not the file


# ===========================================================================
# Routes
# ===========================================================================


def test_attach_list_and_remove_over_http(hub_env):
    response = client.post(
        "/api/text_hub/attachments/chat",
        files=[("files", ("song.txt", LYRICS.encode("utf-8"), "text/plain")),
               ("files", ("notes.md", b"# Notes\n\nTempo 92.", "text/markdown"))],
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["scope"] == "chat"
    assert [a["name"] for a in body["attachments"]] == ["song.txt", "notes.md"]
    assert ".pdf" in body["accepts"] and ".png" not in body["accepts"]
    assert client.get("/api/text_hub/attachments/essay").json()["attachments"] == []
    assert ".png" in client.get("/api/text_hub/attachments/essay").json()["accepts"]

    first_id = body["attachments"][0]["id"]
    after = client.delete(f"/api/text_hub/attachments/chat/{first_id}")
    assert after.status_code == 200
    assert [a["name"] for a in after.json()["attachments"]] == ["notes.md"]
    assert client.delete(f"/api/text_hub/attachments/chat/{first_id}").status_code == 404
    cleared = client.delete("/api/text_hub/attachments/chat")
    assert cleared.json()["attachments"] == []
    # Attaching loads no model.
    assert hub_env.manager.status()["loaded_models"] == []


def test_attachment_route_errors(hub_env, monkeypatch):
    assert client.get("/api/text_hub/attachments/novel").status_code == 404
    bad = client.post(
        "/api/text_hub/attachments/chat",
        files=[("files", ("tool.exe", b"MZ", "application/octet-stream"))],
    )
    assert bad.status_code == 422 and "unsupported" in bad.json()["detail"]
    picture = client.post(
        "/api/text_hub/attachments/chat",
        files=[("files", ("photo.png", _png_bytes(), "image/png"))],
    )
    assert picture.status_code == 422
    monkeypatch.setattr(config, "TEXT_HUB_ATTACH_MAX_BYTES", 8)
    big = client.post(
        "/api/text_hub/attachments/chat",
        files=[("files", ("big.txt", b"z" * 64, "text/plain"))],
    )
    assert big.status_code == 413


def test_chat_reads_the_attached_lyrics_and_says_so(hub_env):
    client.post(
        "/api/text_hub/attachments/chat",
        files=[("files", ("lantern_song.txt", LYRICS.encode("utf-8"), "text/plain"))],
    )
    body = client.post(
        "/api/text_hub/chat",
        json={"message": "Quote the chorus exactly.", "persona": "musician"},
    ).text
    events = _sse_events(body)
    assert {"attachments": ["lantern_song.txt"]} in events
    assert not any("sources" in e for e in events)  # KB switch off: no KB grounding
    sent = hub_env.mock.calls[-1]["messages"]
    assert "carry the lantern, carry it home" in _text_of(sent)
    reply = _sse_reply(body)
    assert "[read the attached files]" in reply and "Quote the chorus exactly." in reply
    # The file text is NOT stored in the chat history (each turn re-excerpts).
    turns = hub_env.store.get_turns("text_hub")
    assert turns and all("carry the lantern" not in t.content for t in turns)


def test_chat_with_no_attachments_sends_no_attachment_event(hub_env):
    body = client.post("/api/text_hub/chat", json={"message": "hello"}).text
    assert not any("attachments" in e for e in _sse_events(body))
    assert config.TEXT_HUB_ATTACH_BLOCK_HEADER not in _text_of(hub_env.mock.calls[-1]["messages"])


def test_chat_attachments_survive_a_persona_switch(hub_env):
    client.post(
        "/api/text_hub/attachments/chat",
        files=[("files", ("lantern_song.txt", LYRICS.encode("utf-8"), "text/plain"))],
    )
    client.post("/api/text_hub/chat/persona", json={"persona": "artist"})
    names = [a["name"] for a in client.get("/api/text_hub/attachments/chat").json()["attachments"]]
    assert names == ["lantern_song.txt"]


def test_chat_attachments_and_the_kb_switch_work_together(hub_env):
    hub_env.kb.add(
        filename="planet_facts.txt", content_type="text/plain",
        data=b"The smallest planet in our Solar System is Mercury. It is the "
             b"closest planet to the Sun.",
    )
    client.post(
        "/api/text_hub/attachments/chat",
        files=[("files", ("notes.txt", b"My notes: Mercury has no moons.", "text/plain"))],
    )
    body = client.post(
        "/api/text_hub/chat",
        json={"message": "What is the smallest planet in the Solar System?", "use_kb": True},
    ).text
    events = _sse_events(body)
    assert any("sources" in e for e in events)
    assert {"attachments": ["notes.txt"]} in events
    sent = _text_of(hub_env.mock.calls[-1]["messages"])
    assert sent.index(config.TEXT_HUB_ATTACH_BLOCK_HEADER) < sent.index(
        config.KB_GROUNDING_PROMPT_MARKER
    )
    reply = _sse_reply(body)
    assert "[grounded on the Knowledge Base]" in reply
    assert "[read the attached files]" in reply
    assert "smallest planet" in reply


# ===========================================================================
# Essay Writer
# ===========================================================================


def test_essay_uses_the_attached_document_in_every_call(hub_env):
    doc = _doc("field_notes.txt", "Field notes: the river otters returned to Elm Creek in 2024.")
    spec = writers.EssaySpec.build(topic="river otters", target_words=800, attachments=[doc])
    mock = vlm.MockVLMClient(token_delay_s=0)
    result = run(writers.run_essay(spec, client=mock))
    assert len(mock.calls) >= 3  # outline + sections
    for call in mock.calls:
        sent = _text_of(call["messages"])
        assert "river otters returned to Elm Creek" in sent
        assert config.KB_GROUNDING_PROMPT_MARKER not in sent  # KB switch off
    assert result.attachments_used == ["field_notes.txt"]
    assert result.to_public()["attachments_used"] == ["field_notes.txt"]


def test_essay_attached_images_ride_along_within_the_guard(hub_env, monkeypatch):
    image = attachments.Attachment(
        id="img", name="chart.png", kind="image", size_bytes=10,
        data_url="data:image/png;base64," + base64.b64encode(_png_bytes()).decode("ascii"),
    )
    spec = writers.EssaySpec.build(topic="a chart", target_words=600, attachments=[image] * 9)
    mock = vlm.MockVLMClient(token_delay_s=0)
    run(writers.run_essay(spec, client=mock))
    for call in mock.calls:
        assert 1 <= _image_count(call["messages"]) <= config.VLM_MAX_IMAGES_PER_PROMPT


def test_essay_route_snapshots_the_attached_files(hub_env):
    client.post(
        "/api/text_hub/attachments/essay",
        files=[("files", ("field_notes.txt",
                          b"Field notes: the river otters returned to Elm Creek in 2024.",
                          "text/plain"))],
    )
    response = client.post(
        "/api/text_hub/essay", json={"topic": "river otters", "target_words": 600}
    )
    assert response.status_code == 200, response.text
    job_id = response.json()["id"]
    assert response.json()["meta"]["attachments"] == ["field_notes.txt"]
    assert jobs.join(job_id, timeout=20)
    job = client.get(f"/api/text_hub/job/{job_id}").json()
    assert job["status"] == "complete"
    assert job["result"]["attachments_used"] == ["field_notes.txt"]
    assert job["result"]["use_kb"] is False


def test_essay_revision_reads_files_attached_after_the_essay(hub_env):
    response = client.post(
        "/api/text_hub/essay", json={"topic": "river otters", "target_words": 600}
    )
    job_id = response.json()["id"]
    assert jobs.join(job_id, timeout=20)
    assert client.get(f"/api/text_hub/job/{job_id}").json()["result"]["attachments_used"] == []
    client.post(
        "/api/text_hub/attachments/essay",
        files=[("files", ("survey.txt", b"Survey: 14 otter dens counted in March.", "text/plain"))],
    )
    revised = client.post(
        f"/api/text_hub/essay/{job_id}/revise",
        json={"section_index": 1, "instruction": "add the otter den survey count"},
    )
    assert revised.status_code == 200, revised.text
    assert revised.json()["result"]["attachments_used"] == ["survey.txt"]
    assert "14 otter dens" in _text_of(hub_env.mock.calls[-1]["messages"])


def test_cjk_text_is_budgeted_per_character_and_matched_by_bigrams(monkeypatch):
    # A Chinese document: ~1 token per character, not per 4 characters, so the
    # excerpt can never blow the context window; and a Chinese query (no spaces)
    # still finds its passage through character bigrams.
    assert attachments.approx_tokens("天气很好") == 4
    assert attachments.approx_tokens("abcd") == 1
    monkeypatch.setattr(config, "TEXT_HUB_ATTACH_PASSAGE_CHARS", 60)
    paragraphs = ["今天的天气很好，我们去公园散步。" * 3 for _ in range(30)]
    paragraphs.insert(20, "节日汤的秘密配料是烟熏辣椒粉。")
    doc = _doc("notes_zh.txt", "\n\n".join(paragraphs))
    excerpt = attachments.excerpt_block([doc], "节日汤的秘密配料是什么", 200)
    assert excerpt.whole is False
    assert "烟熏辣椒粉" in excerpt.block
    body = excerpt.block.replace(config.TEXT_HUB_ATTACH_BLOCK_HEADER, "").replace(
        config.TEXT_HUB_ATTACH_BLOCK_END, ""
    )
    assert attachments.approx_tokens(body) <= 200 + 40  # labels/separators only
