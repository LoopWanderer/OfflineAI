"""Knowledge Base uploads are capped and streamed (KI-033); a delete or a clear that
can't finish says so and can be repeated (KI-035, KI-036)."""

from __future__ import annotations

import asyncio
import errno
import io
import re
import tracemalloc
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import config, uploads
from backend.knowledge_base import ingest, kb_service, lifecycle, retrieve
from backend.main import app

client = TestClient(app)
MB = 1024 * 1024


@pytest.fixture()
def store(monkeypatch, tmp_path):
    root = tmp_path / "store"
    root.mkdir()
    monkeypatch.setattr(config, "KB_STORE_DIR", root)
    monkeypatch.setattr(config, "KB_INDEX_DIR", root / "index")
    monkeypatch.setattr(config, "KB_ORIGINALS_DIR", root / "originals")
    monkeypatch.setattr(lifecycle, "_DELETE_RETRY_S", 0.0)
    retrieve.reset()
    kb_service.reset()
    ingest.reset_progress()
    yield root
    for future in list(kb_service._pending_futures):
        future.result(20)
    retrieve.reset()
    kb_service.reset()
    ingest.reset_progress()


@pytest.fixture()
def two_mb(monkeypatch):
    monkeypatch.setattr(config, "KB_MAX_UPLOAD_MB", 2)


def _add(data, name="notes.txt", mime="text/plain"):
    return client.post("/api/kb/add", files={"file": (name, data, mime)})


def _add_and_wait(data, name="notes.txt"):
    reply = _add(data, name)
    assert reply.status_code == 200, reply.text
    for future in list(kb_service._pending_futures):
        future.result(20)
    return reply.json()["document"]["doc_id"]


def _originals(store):
    root = store / "originals"
    return sorted(p.name for p in root.rglob("*") if p.is_file()) if root.exists() else []


# ---------------------------------------------------------------------------
# KI-033: the cap, and the way to disk
# ---------------------------------------------------------------------------


def test_the_default_cap_takes_ordinary_videos():
    assert config.KB_MAX_UPLOAD_MB == 4096


def test_a_file_over_the_cap_is_refused_with_a_plain_message(store, two_mb):
    reply = _add(b"x" * (2 * MB + 1))  # inside the form's allowance: the copy counts it
    assert reply.status_code == 413
    assert reply.json()["detail"] == "'notes.txt' is too large: the limit is 2 MB per file."
    assert _originals(store) == []
    assert client.get("/api/kb/list").json()["documents"] == []


def test_a_file_at_the_cap_is_taken(store, two_mb):
    assert _add(b"word " * (2 * MB // 5), name="big.txt").status_code == 200


def test_a_declared_size_over_the_cap_is_refused_before_the_body_is_read(store, two_mb):
    read = []

    async def call():
        sent = []

        async def receive():
            read.append(1)
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            sent.append(message)

        await app({
            "type": "http", "method": "POST", "path": "/api/kb/add", "raw_path": b"/api/kb/add",
            "query_string": b"", "http_version": "1.1", "scheme": "http", "root_path": "",
            "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 8000),
            "headers": [(b"host", b"127.0.0.1:8000"), (b"content-length", str(50 * MB).encode()),
                        (b"content-type", b"multipart/form-data; boundary=x")],
        }, receive, send)
        return sent

    sent = asyncio.run(call())
    assert sent[0]["status"] == 413
    assert b"the limit is 2 MB per file" in sent[1]["body"]
    assert read == []


def test_a_body_that_never_says_its_size_is_cut_off_at_the_cap(store, two_mb):
    produced = []

    def body():
        yield (b'--x\r\nContent-Disposition: form-data; name="file"; filename="a.txt"\r\n'
               b"Content-Type: text/plain\r\n\r\n")
        for _ in range(40):
            produced.append(1)
            yield b"x" * MB
        yield b"\r\n--x--\r\n"

    reply = client.post("/api/kb/add", content=body(),
                        headers={"content-type": "multipart/form-data; boundary=x"})
    assert reply.status_code == 413
    assert "the limit is 2 MB" in reply.json()["detail"]
    assert _originals(store) == []


def test_the_copy_into_the_store_runs_off_the_event_loop(store, monkeypatch):
    real, on_loop = uploads.save_stream, []

    def watched(*args, **kwargs):
        try:
            asyncio.get_running_loop()
            on_loop.append(True)
        except RuntimeError:
            on_loop.append(False)
        return real(*args, **kwargs)

    monkeypatch.setattr(uploads, "save_stream", watched)
    assert _add(b"hello").status_code == 200
    assert on_loop == [False]


def test_the_copy_holds_only_a_piece_at_a_time(tmp_path):
    source = tmp_path / "clip.mp4"
    with open(source, "wb") as out:
        out.truncate(64 * MB)
    with open(source, "rb") as stream:
        tracemalloc.start()
        size = uploads.save_stream(stream, tmp_path / "copy.mp4", limit=65 * MB)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    assert size == 64 * MB == (tmp_path / "copy.mp4").stat().st_size
    assert peak < 8 * MB


def test_a_full_disk_says_so_and_leaves_nothing(store, monkeypatch):
    def full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(uploads, "save_stream", full)
    reply = _add(b"hello")
    assert (reply.status_code, reply.json()["detail"]) == (507, uploads.DISK_FULL)
    assert list((store / "originals").iterdir()) == []


def test_an_unsupported_type_is_still_a_415(store):
    assert _add(b"x", name="setup.exe", mime="application/octet-stream").status_code == 415


def test_the_page_knows_the_cap_and_checks_before_sending(store):
    assert client.get("/api/kb/list").json()["max_upload_bytes"] == config.KB_MAX_UPLOAD_MB * MB
    js = (config.FRONTEND_DIR / "js" / "kb.js").read_text(encoding="utf-8")
    body = js[js.index("async function uploadOne"):]
    assert body.index("file.size > maxUploadBytes") < body.index("kbApi.add(file)")


def test_sizes_read_the_way_people_say_them():
    assert [uploads.size_text(n) for n in (4096 * MB, 1536 * MB, 2 * MB, 512)] == [
        "4 GB", "1.5 GB", "2 MB", "512 bytes"]


# ---------------------------------------------------------------------------
# KI-036, KI-035: delete and clear
# ---------------------------------------------------------------------------


def _hits(text):
    return client.post("/api/kb/query", json={"text": text}).json()["hits"]


def test_a_delete_that_fails_in_the_index_can_be_repeated(store, monkeypatch):
    doc_id = _add_and_wait(b"The harbour master keeps the tide tables.")
    retriever = retrieve.get_retriever()
    real = retriever.remove_doc

    def broken(_doc_id):
        raise RuntimeError("index file is read-only")

    monkeypatch.setattr(retriever, "remove_doc", broken)
    with pytest.raises(RuntimeError):
        client.delete(f"/api/kb/{doc_id}")
    assert [d["doc_id"] for d in client.get("/api/kb/list").json()["documents"]] == [doc_id]

    monkeypatch.setattr(retriever, "remove_doc", real)
    assert client.delete(f"/api/kb/{doc_id}").status_code == 200
    assert _hits("tide tables") == [] and _originals(store) == []
    assert client.get("/api/kb/list").json()["documents"] == []


@pytest.fixture()
def held_open(monkeypatch):
    """Names in here can't be deleted, the way Windows locks a file in use."""
    names = set()
    real = Path.unlink

    def unlink(self, *args, **kwargs):
        if self.name in names:
            raise PermissionError(errno.EACCES, "used by another process", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    return names


def test_a_file_in_use_keeps_its_document_listed_until_it_can_go(store, held_open):
    doc_id = _add_and_wait(b"The harbour master keeps the tide tables.", "tides.txt")
    held_open.add("tides.txt")
    reply = client.delete(f"/api/kb/{doc_id}")
    assert reply.status_code == 409
    assert "'tides.txt'" in reply.json()["detail"] and "Close it and delete it again" in reply.json()["detail"]
    assert _hits("tide tables") == []  # already out of the search
    assert [d["num_chunks"] for d in client.get("/api/kb/list").json()["documents"]] == [0]

    held_open.clear()
    assert client.delete(f"/api/kb/{doc_id}").status_code == 200
    assert _originals(store) == []


def test_a_clear_names_the_files_it_could_not_delete(store, held_open):
    _add_and_wait(b"first document", "free.txt")
    _add_and_wait(b"second document", "held.txt")
    held_open.add("held.txt")
    reply = client.post("/api/kb/clear")
    assert reply.status_code == 409 and "'held.txt'" in reply.json()["detail"]
    assert "free.txt" not in reply.json()["detail"]
    assert _originals(store) == ["held.txt"]
    assert [d["filename"] for d in client.get("/api/kb/list").json()["documents"]] == ["held.txt"]

    held_open.clear()
    assert client.post("/api/kb/clear").json() == {"status": "ok", "removed": 1}
    assert _originals(store) == []


def test_the_page_shows_why_a_delete_or_clear_could_not_finish():
    js = (config.FRONTEND_DIR / "js" / "kb.js").read_text(encoding="utf-8")
    assert len(re.findall(r"err\.status === 409 \? err\.detail", js)) == 2
