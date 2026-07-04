"""Tests for the Knowledge Base frontend page (Task 0.11).

The page itself (`frontend/pages/knowledge_base.html` + `frontend/js/kb.js`)
is plain HTML/JS with no build step, so these tests cover the two things that
keep it honest in the sandbox:

1. **Served assets + contract.** The page and `kb.js` are served locally
   (no CDN), the page keeps the always-present resource meters / Release VRAM
   button (like every page), wires in `kb.js`, and exposes the dropzone,
   Clear button, and per-item list container `kb.js` drives.

2. **The live /api/kb/* flow the frontend performs**, end to end over HTTP
   (`TestClient`), asserting the exact response *shapes* `kb.js` reads:
   `POST /api/kb/add` -> `document.{doc_id,url,openable_in_tab,...}`; the
   per-item progress polled from `GET /api/kb/status/{doc_id}`
   (`state`/`stage`/`progress`) advancing to `complete`; `GET /api/kb/list`;
   opening the original via `GET /api/kb/file/{doc_id}`; `DELETE /api/kb/{id}`;
   `POST /api/kb/clear`; and the list empty after Clear. A video upload
   demonstrates progress advancing through captioning/transcription stages.

Backend behavior (chunking, captioning, traversal safety, ...) is covered by
`tests/test_knowledge_base.py` / `tests/test_kb_ingest.py`; here we pin the
contract the frontend depends on so a backend change can't silently break the
page.
"""

from __future__ import annotations

import io
import struct
import time
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import config
from backend.knowledge_base import ingest, kb_service, retrieve
from backend.main import PRODUCTS, app

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"

client = TestClient(app)


# ---------------------------------------------------------------------------
# Media sample helpers (mirrors tests/test_kb_ingest.py)
# ---------------------------------------------------------------------------


def make_png() -> bytes:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (48, 48), "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse((8, 8, 40, 40), fill="red")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def make_wav(seconds: float = 3.0, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = int(seconds * rate)
        w.writeframes(struct.pack("<%dh" % frames, *([0] * frames)))
    return buf.getvalue()


def make_fake_mp4() -> bytes:
    """A placeholder mp4 (valid ftyp box, no real track) -- the mock video
    ingestor synthesizes keyframes + transcript from it in the sandbox."""
    return b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 128


# ---------------------------------------------------------------------------
# Isolation: point the app's KB singletons at a temp store per test.
# ---------------------------------------------------------------------------


@pytest.fixture
def kb_store(tmp_path, monkeypatch):
    store = tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    (store / "README.md").write_text("test store\n", encoding="utf-8")
    monkeypatch.setattr(config, "KB_STORE_DIR", store)
    monkeypatch.setattr(config, "KB_INDEX_DIR", store / "index")
    monkeypatch.setattr(config, "KB_ORIGINALS_DIR", store / "originals")
    kb_service.reset()
    retrieve.reset()
    ingest.reset_progress()
    yield store
    kb_service.reset()
    retrieve.reset()
    ingest.reset_progress()


def wait_ingest(c, doc_id, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        state = c.get(f"/api/kb/status/{doc_id}").json()["state"]
        if state in ("complete", "error"):
            return state
        time.sleep(0.02)
    return c.get(f"/api/kb/status/{doc_id}").json()["state"]


# ===========================================================================
# 1. Served assets + page contract
# ===========================================================================


def test_kb_js_is_served_locally():
    response = client.get("/js/kb.js")
    assert response.status_code == 200
    ctype = response.headers["content-type"]
    assert "javascript" in ctype
    assert "OfflineAI" in response.text  # namespaced, no framework globals


def test_kb_page_served_and_wires_kb_js():
    html = client.get("/pages/knowledge_base.html").text
    assert "/js/kb.js" in html
    # No externally-loaded assets: every src=/href= is a local path (starts
    # with "/"), never an http(s):// or protocol-relative (//) URL. (Checking
    # actual attribute values, not comment prose that may say "no cdn".)
    for attr in ("src=", "href="):
        idx = 0
        while True:
            idx = html.find(attr, idx)
            if idx == -1:
                break
            value = html[idx + len(attr):]
            assert value and value[0] in "\"'", f"unquoted {attr}"
            url = value[1:].split(value[0], 1)[0]
            assert not url.startswith(("http://", "https://", "//")), url
            idx += len(attr)


def test_kb_page_keeps_meters_and_release_button_like_every_page():
    # Mirrors tests/test_main.py's cross-page invariant for the new page.
    html = client.get("/pages/knowledge_base.html").text
    assert "resource_meter.js" in html
    assert "release_vram.js" in html
    assert 'id="vram-fill"' in html and 'id="ram-fill"' in html
    assert 'id="release-vram-btn"' in html
    assert 'release-vram-btn" disabled' not in html


def test_kb_page_has_the_upload_list_and_clear_controls():
    html = client.get("/pages/knowledge_base.html").text
    # Drag-and-drop / file-picker upload.
    assert 'id="kb-dropzone"' in html
    assert 'id="kb-file-input"' in html
    assert "multiple" in html
    # Managed item list + empty state.
    assert 'id="kb-list"' in html
    assert 'id="kb-empty"' in html
    # Clear Knowledge Base button.
    assert 'id="kb-clear-btn"' in html
    assert "Clear Knowledge Base" in html


def test_kb_page_accept_covers_every_ingestable_extension():
    html = client.get("/pages/knowledge_base.html").text
    kb_service.ensure_media_ingestors()
    for ext in kb_service.supported_extensions():
        assert ext in html, ext


def test_knowledge_base_still_in_product_catalog():
    # The dashboard tile must still resolve to this page.
    assert any(p.id == "knowledge_base" for p in PRODUCTS)


# ===========================================================================
# 2. The live /api/kb/* flow kb.js drives, end to end
# ===========================================================================


def test_add_returns_the_document_shape_kb_js_reads(kb_store):
    with TestClient(app) as c:
        r = c.post("/api/kb/add", files={"file": ("notes.txt", b"hello world", "text/plain")})
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "queued"
        doc = body["document"]
        # Every field kb.js touches when it builds a row.
        for key in (
            "doc_id", "original_filename", "media_type", "size_bytes",
            "status", "url", "openable_in_tab", "num_chunks",
        ):
            assert key in doc, key
        assert doc["url"] == f"/api/kb/file/{doc['doc_id']}"
        assert doc["openable_in_tab"] is True  # .txt renders inline


def test_upload_progresses_then_lists_complete(kb_store):
    with TestClient(app) as c:
        r = c.post("/api/kb/add", files={"file": ("notes.txt", b"alpha beta gamma", "text/plain")})
        doc_id = r.json()["document"]["doc_id"]

        # The status poll (what kb.js does) carries the fields the progress
        # bar / badge read, and settles at complete with progress 1.0.
        status = c.get(f"/api/kb/status/{doc_id}").json()
        for key in ("state", "stage", "progress", "num_chunks", "detail", "error"):
            assert key in status, key
        assert wait_ingest(c, doc_id) == "complete"
        final = c.get(f"/api/kb/status/{doc_id}").json()
        assert final["progress"] == 1.0
        assert final["num_chunks"] >= 1

        # The list reflects it as complete with a real chunk count.
        listing = c.get("/api/kb/list").json()
        assert listing["documents"][0]["status"] == "complete"
        assert listing["documents"][0]["num_chunks"] >= 1


def test_video_upload_shows_captioning_and_transcription_progress(kb_store, monkeypatch):
    # Slow the mock ingest stages a touch so the intermediate stages are
    # observable (the "video shows progress through captioning/transcription"
    # Done-when item) -- the same knob scripts/test_kb_ingest.py uses.
    monkeypatch.setattr(config, "KB_MOCK_INGEST_STAGE_DELAY_S", 0.05)
    with TestClient(app) as c:
        r = c.post("/api/kb/add", files={"file": ("clip.mp4", make_fake_mp4(), "video/mp4")})
        doc_id = r.json()["document"]["doc_id"]
        assert r.json()["document"]["media_type"] == "video"

        stages = set()
        deadline = time.time() + 10.0
        while time.time() < deadline:
            s = c.get(f"/api/kb/status/{doc_id}").json()
            stages.add(s["stage"])
            if s["state"] in ("complete", "error"):
                break
            time.sleep(0.02)

        assert wait_ingest(c, doc_id) == "complete"
        # The video pipeline advanced through both keyframe captioning and
        # audio transcription (not just queued -> complete).
        joined = " ".join(stages).lower()
        assert "caption" in joined
        assert "transcrib" in joined


def test_open_file_serves_the_original_inline(kb_store):
    with TestClient(app) as c:
        payload = b"the quick brown fox"
        r = c.post("/api/kb/add", files={"file": ("doc.txt", payload, "text/plain")})
        doc = r.json()["document"]
        wait_ingest(c, doc["doc_id"])

        served = c.get(doc["url"])
        assert served.status_code == 200
        assert served.content == payload
        assert served.headers["content-type"].startswith("text/plain")
        assert "inline" in served.headers.get("content-disposition", "")


def test_docx_is_labelled_download_not_open(kb_store):
    # kb.js labels the button "Download" when openable_in_tab is False.
    with TestClient(app) as c:
        import docx

        buf = io.BytesIO()
        d = docx.Document()
        d.add_paragraph("hello from a docx")
        d.save(buf)
        r = c.post(
            "/api/kb/add",
            files={
                "file": (
                    "report.docx",
                    buf.getvalue(),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
        doc = r.json()["document"]
        assert doc["openable_in_tab"] is False
        wait_ingest(c, doc["doc_id"])
        served = c.get(doc["url"])
        assert "attachment" in served.headers.get("content-disposition", "")


def test_unsupported_type_is_rejected_with_415(kb_store):
    # kb.js surfaces this as "not a supported file type".
    with TestClient(app) as c:
        r = c.post("/api/kb/add", files={"file": ("archive.zip", b"PK\x03\x04", "application/zip")})
        assert r.status_code == 415


def test_delete_removes_one_item(kb_store):
    with TestClient(app) as c:
        r = c.post("/api/kb/add", files={"file": ("a.txt", b"aaa", "text/plain")})
        doc_id = r.json()["document"]["doc_id"]
        wait_ingest(c, doc_id)
        assert len(c.get("/api/kb/list").json()["documents"]) == 1

        assert c.delete(f"/api/kb/{doc_id}").status_code == 200
        assert c.get("/api/kb/list").json()["documents"] == []
        # A second delete (kb.js tolerates 404 as "already gone").
        assert c.delete(f"/api/kb/{doc_id}").status_code == 404


def test_clear_empties_the_list(kb_store):
    with TestClient(app) as c:
        for i in range(3):
            c.post("/api/kb/add", files={"file": (f"f{i}.txt", b"data", "text/plain")})
        # Let them settle so nothing is mid-ingest when we clear.
        for doc in c.get("/api/kb/list").json()["documents"]:
            wait_ingest(c, doc["doc_id"])
        assert len(c.get("/api/kb/list").json()["documents"]) == 3

        cleared = c.post("/api/kb/clear")
        assert cleared.status_code == 200
        assert cleared.json()["removed"] == 3
        assert c.get("/api/kb/list").json()["documents"] == []


def test_list_empty_after_restart(kb_store):
    # The KB is wiped on server start AND stop -- a doc added in one lifespan
    # is gone after a "restart" (the frontend's list is empty after restart).
    with TestClient(app) as c:
        c.post("/api/kb/add", files={"file": ("keep.txt", b"data", "text/plain")})
        assert len(c.get("/api/kb/list").json()["documents"]) == 1
    # New lifespan == server restart: startup wipe clears the store.
    with TestClient(app) as c:
        assert c.get("/api/kb/list").json()["documents"] == []
