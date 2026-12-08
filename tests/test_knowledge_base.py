"""Tests for the shared Knowledge Base core (Task 0.9).

Everything here runs FOR REAL in the sandbox (dev_phases/01_SANDBOX_WORKFLOW.md
§2): FAISS (faiss-cpu) indexing/retrieval/removal/persistence, the chunker,
the path-traversal guard, the file server, the manifest, the store
lifecycle wipe, and the FastAPI routes. The ONLY mocked touchpoint is the
embedder -- the sandbox `MockEmbedder` (deterministic feature-hashing) stands
in for real bge-m3, whose semantic-quality ranking is deferred to Phase 8
(docs/DEFERRED_VERIFICATION.md rows DV-017..DV-018).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import config
from backend.knowledge_base import file_server, kb_service, lifecycle, retrieve
from backend.knowledge_base.retrieve import Chunk, MockEmbedder, Retriever


# ---------------------------------------------------------------------------
# fixtures / helpers
# ---------------------------------------------------------------------------


def make_kb(tmp_path: Path) -> kb_service.KnowledgeBase:
    """A KnowledgeBase wired to an isolated temp store with the mock
    embedder (no singletons, no config mutation)."""
    store = tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    (store / "README.md").write_text("test store\n", encoding="utf-8")
    retr = Retriever(index_dir=store / "index", embedder=MockEmbedder())
    return kb_service.KnowledgeBase(store_dir=store, retriever=retr)


def add_txt(kb: kb_service.KnowledgeBase, name: str, text: str) -> str:
    rec = kb.add(filename=name, content_type="text/plain",
                 data=text.encode("utf-8"))
    return rec.doc_id


FRANCE = "The capital of France is Paris. Paris sits on the river Seine."
GERMANY = "Berlin is the capital of Germany and its largest city."
BIOLOGY = "Photosynthesis converts sunlight into chemical energy in green plants."


@pytest.fixture
def kb_store(tmp_path, monkeypatch):
    """Point the app singletons' config paths at a temp store and reset them,
    so TestClient(main.app) exercises the real routes against isolated disk."""
    store = tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    (store / "README.md").write_text("test store\n", encoding="utf-8")
    monkeypatch.setattr(config, "KB_STORE_DIR", store)
    monkeypatch.setattr(config, "KB_INDEX_DIR", store / "index")
    monkeypatch.setattr(config, "KB_ORIGINALS_DIR", store / "originals")
    kb_service.reset()
    retrieve.reset()
    yield store
    kb_service.reset()
    retrieve.reset()


# ===========================================================================
# The embedder (sandbox mock)
# ===========================================================================


def test_mock_embedder_is_deterministic_and_normalized():
    emb = MockEmbedder(dim=256)
    a = emb.embed(["the capital of France"])
    b = emb.embed(["the capital of France"])
    assert a.shape == (1, 256)
    assert (a == b).all()  # deterministic
    import numpy as np
    assert abs(float(np.linalg.norm(a[0])) - 1.0) < 1e-5  # L2-normalized


def test_mock_embedder_carries_lexical_signal():
    # Shared vocabulary -> higher cosine than unrelated text (the property
    # that makes "query returns the right chunk" honest in the sandbox).
    emb = MockEmbedder(dim=1024)
    import numpy as np
    q = emb.embed(["capital city of France Paris"])[0]
    france = emb.embed([FRANCE])[0]
    biology = emb.embed([BIOLOGY])[0]
    assert float(q @ france) > float(q @ biology)


def test_mock_embedder_empty_batch():
    emb = MockEmbedder(dim=32)
    out = emb.embed([])
    assert out.shape == (0, 32)


def test_build_embedder_defaults_to_mock():
    emb = retrieve.build_embedder()
    assert isinstance(emb, MockEmbedder)
    assert emb.dim == config.KB_EMBEDDING_DIM


# ===========================================================================
# The chunker
# ===========================================================================


def test_chunk_text_empty_and_whitespace():
    assert kb_service.chunk_text("") == []
    assert kb_service.chunk_text("   \n\n  \t ") == []


def test_chunk_text_short_text_is_one_chunk():
    chunks = kb_service.chunk_text("A short note.")
    assert chunks == ["A short note."]


def test_chunk_text_packs_paragraphs_and_respects_budget():
    paras = "\n\n".join(f"Paragraph {i} " + "word " * 20 for i in range(10))
    chunks = kb_service.chunk_text(paras, max_chars=200, overlap=20)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)


def test_chunk_text_hard_splits_an_oversized_paragraph_with_overlap():
    big = "x" * 1000
    chunks = kb_service.chunk_text(big, max_chars=200, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    # overlap: consecutive chunks share a tail/head (step = max-overlap = 150)
    assert chunks[0][-50:] == chunks[1][:50]


# ===========================================================================
# Retriever: add / query / delete / clear / persistence
# ===========================================================================


def test_retriever_add_and_query_returns_the_right_chunk(tmp_path):
    r = Retriever(index_dir=tmp_path / "index", embedder=MockEmbedder())
    r.add_chunks("doc_fr", [FRANCE], source_file="originals/doc_fr/fr.txt")
    r.add_chunks("doc_de", [GERMANY], source_file="originals/doc_de/de.txt")
    r.add_chunks("doc_bio", [BIOLOGY], source_file="originals/doc_bio/bio.txt")

    hits = r.query("What is the capital of France?", k=3)
    assert hits, "expected at least one hit"
    assert hits[0]["doc_id"] == "doc_fr"
    assert "Paris" in hits[0]["chunk_text"]
    assert hits[0]["source_file"] == "originals/doc_fr/fr.txt"
    assert hits[0]["media_type"] == "text"
    assert -1.0 <= hits[0]["score"] <= 1.0001
    # scores are sorted descending
    assert all(hits[i]["score"] >= hits[i + 1]["score"] for i in range(len(hits) - 1))


def test_retriever_query_empty_index_returns_empty(tmp_path):
    r = Retriever(index_dir=tmp_path / "index", embedder=MockEmbedder())
    assert r.query("anything", k=5) == []


def test_retriever_add_chunk_objects_records_media_type_and_metadata(tmp_path):
    r = Retriever(index_dir=tmp_path / "index", embedder=MockEmbedder())
    r.add_chunks("d", [Chunk(text="a caption", media_type="image_caption",
                             metadata={"page": 2})])
    hits = r.query("caption", k=1)
    assert hits[0]["media_type"] == "image_caption"
    assert hits[0]["metadata"] == {"page": 2}


def test_retriever_k_clamped_and_zero(tmp_path):
    r = Retriever(index_dir=tmp_path / "index", embedder=MockEmbedder())
    r.add_chunks("d", [FRANCE, GERMANY])
    assert r.query("capital", k=0) == []
    assert len(r.query("capital", k=99)) == 2  # never more than exists


def test_retriever_remove_doc(tmp_path):
    r = Retriever(index_dir=tmp_path / "index", embedder=MockEmbedder())
    r.add_chunks("keep", [FRANCE])
    r.add_chunks("drop", [GERMANY, BIOLOGY])
    assert r.chunk_count() == 3
    removed = r.remove_doc("drop")
    assert removed == 2
    assert r.chunk_count() == 1
    assert r.doc_ids() == ["keep"]
    # the dropped chunks are gone from search
    for hit in r.query("Germany photosynthesis", k=5):
        assert hit["doc_id"] != "drop"
    assert r.remove_doc("nonexistent") == 0


def test_retriever_clear(tmp_path):
    r = Retriever(index_dir=tmp_path / "index", embedder=MockEmbedder())
    r.add_chunks("a", [FRANCE, GERMANY])
    r.clear()
    assert r.chunk_count() == 0
    assert r.query("capital", k=5) == []
    assert r.doc_ids() == []


def test_retriever_persists_and_reloads_from_disk(tmp_path):
    index_dir = tmp_path / "index"
    r1 = Retriever(index_dir=index_dir, embedder=MockEmbedder())
    r1.add_chunks("doc_fr", [FRANCE], source_file="originals/doc_fr/fr.txt")
    assert (index_dir / config.KB_FAISS_PATH.name).is_file()
    assert (index_dir / config.KB_META_PATH.name).is_file()

    r2 = Retriever(index_dir=index_dir, embedder=MockEmbedder())
    assert r2.chunk_count() == 1
    hits = r2.query("capital of France", k=1)
    assert hits[0]["doc_id"] == "doc_fr"
    assert hits[0]["source_file"] == "originals/doc_fr/fr.txt"


def test_retriever_add_empty_chunks_is_noop(tmp_path):
    r = Retriever(index_dir=tmp_path / "index", embedder=MockEmbedder())
    assert r.add_chunks("d", []) == []
    assert r.chunk_count() == 0


# ===========================================================================
# The pluggable ingest interface
# ===========================================================================


def test_plain_text_ingestor_supports_only_txt():
    ing = kb_service.PlainTextIngestor()
    assert ing.supports(filename="notes.txt", content_type="text/plain")
    assert ing.supports(filename="NOTES.TXT", content_type=None)
    assert not ing.supports(filename="scan.pdf", content_type="application/pdf")


def test_find_ingestor_and_supported_extensions():
    # Task 0.10 registers the multi-modal ingestors behind the same
    # interface; ensure they are present so the assertions are order-independent.
    kb_service.ensure_media_ingestors()
    assert isinstance(kb_service.find_ingestor(filename="a.txt", content_type=None),
                      kb_service.PlainTextIngestor)
    # docx is now supported (Task 0.10, python-docx); an unknown type is not.
    assert kb_service.find_ingestor(filename="a.docx", content_type=None) is not None
    assert kb_service.find_ingestor(filename="a.xyz", content_type=None) is None
    exts = kb_service.supported_extensions()
    assert ".txt" in exts and ".pdf" in exts and ".mp4" in exts and ".wav" in exts


def test_register_ingestor_is_pluggable(tmp_path):
    class MarkdownIngestor:
        name = "markdown"
        extensions = (".md",)

        def supports(self, *, filename, content_type):
            return Path(filename).suffix.lower() == ".md"

        def ingest(self, *, doc_id, path, filename):
            return kb_service.IngestResult(
                chunks=[Chunk(text=path.read_text(encoding="utf-8"))],
                media_type="text",
            )

    original = list(kb_service.INGESTORS)
    try:
        kb_service.register_ingestor(MarkdownIngestor())
        kb = make_kb(tmp_path)
        rec = kb.add(filename="readme.md", content_type="text/markdown",
                     data=b"# Title\n\nHello world")
        assert rec.num_chunks == 1
        assert kb.query("Hello", k=1)[0]["doc_id"] == rec.doc_id
    finally:
        kb_service.INGESTORS[:] = original


# ===========================================================================
# KnowledgeBase facade: add / list / delete / clear
# ===========================================================================


def test_kb_add_txt_indexes_and_stores_original(tmp_path):
    kb = make_kb(tmp_path)
    rec = kb.add(filename="france.txt", content_type="text/plain",
                 data=FRANCE.encode("utf-8"))
    assert rec.num_chunks == 1
    assert rec.media_type == "text"
    assert rec.content_type.startswith("text/plain")
    assert rec.disposition == "inline"
    assert rec.size_bytes == len(FRANCE.encode("utf-8"))
    # the original really landed inside store/originals/<doc_id>/
    original = kb.store_dir / rec.stored_path
    assert original.is_file()
    assert original.read_text(encoding="utf-8") == FRANCE


def test_kb_add_rejects_unsupported_type(tmp_path):
    kb = make_kb(tmp_path)
    # .xyz is claimed by no ingestor (docx/pdf/images/av are all supported now).
    with pytest.raises(kb_service.UnsupportedMediaTypeError):
        kb.add(filename="report.xyz", content_type="application/octet-stream",
               data=b"\x00\x01\x02")


def test_kb_add_query_delete_clear_cycle(tmp_path):
    kb = make_kb(tmp_path)
    fr = add_txt(kb, "fr.txt", FRANCE)
    de = add_txt(kb, "de.txt", GERMANY)
    assert {r.doc_id for r in kb.list_docs()} == {fr, de}

    hits = kb.query("capital of France", k=2)
    assert hits[0]["doc_id"] == fr

    # delete removes from the index AND deletes the original from disk
    doc_dir = kb.originals_dir / fr
    assert doc_dir.is_dir()
    assert kb.delete(fr) is True
    assert not doc_dir.exists()
    assert {r.doc_id for r in kb.list_docs()} == {de}
    assert all(h["doc_id"] != fr for h in kb.query("France Paris", k=5))
    assert kb.delete(fr) is False  # already gone

    removed = kb.clear()
    assert removed == 1
    assert kb.list_docs() == []
    assert kb.query("anything", k=5) == []
    # every original is gone too
    assert not any(kb.originals_dir.iterdir())


def test_kb_add_persists_manifest_across_reload(tmp_path):
    kb = make_kb(tmp_path)
    doc_id = add_txt(kb, "fr.txt", FRANCE)
    # a fresh facade over the same store reads the manifest back
    retr = Retriever(index_dir=kb.index_dir, embedder=MockEmbedder())
    kb2 = kb_service.KnowledgeBase(store_dir=kb.store_dir, retriever=retr)
    docs = kb2.list_docs()
    assert len(docs) == 1
    assert docs[0].doc_id == doc_id
    assert docs[0].original_filename == "fr.txt"


def test_kb_sanitizes_stored_filename(tmp_path):
    kb = make_kb(tmp_path)
    # a crafted name with directory components must not escape the doc folder
    rec = kb.add(filename="../../evil name!.txt", content_type="text/plain",
                 data=b"hi")
    assert "/" not in rec.filename and "\\" not in rec.filename
    assert ".." not in rec.filename
    stored = kb.store_dir / rec.stored_path
    assert stored.is_file()
    # the file stays inside originals/<doc_id>/
    assert kb.originals_dir.resolve() in stored.resolve().parents


class _BlockingIngestor:
    """Reads the original, then blocks until released, then (like the video
    ingestor's keyframes or ColQwen's pages) writes a sidecar folder next to
    the original before returning its chunk."""

    name = "blocking"
    extensions = (".blk",)

    def __init__(self) -> None:
        import threading

        self.started = threading.Event()
        self.release = threading.Event()

    def supports(self, *, filename, content_type):
        return Path(filename).suffix.lower() == ".blk"

    def ingest(self, *, doc_id, path, filename):
        text = path.read_text(encoding="utf-8")
        self.started.set()
        assert self.release.wait(10), "test never released the ingest"
        sidecar = path.parent / "keyframes"
        sidecar.mkdir(parents=True, exist_ok=True)
        (sidecar / "frame_0000.jpg").write_bytes(b"jpeg")
        return kb_service.IngestResult(chunks=[Chunk(text=text)], media_type="text")


@pytest.mark.parametrize("action", ["delete", "clear"])
def test_delete_or_clear_during_ingest_discards_its_results(tmp_path, action):
    """KI-030: a document deleted (or the KB cleared) while it is ingesting
    must not come back: the late ingest adds no chunks, recreates no folders
    and leaves no manifest entry or progress record behind."""
    import threading

    blocking = _BlockingIngestor()
    original = list(kb_service.INGESTORS)
    try:
        kb_service.register_ingestor(blocking)
        kb = make_kb(tmp_path)
        rec = kb.stage_upload(filename="secret.blk", content_type="text/plain",
                              data=b"The vault code is 4711.")
        worker = threading.Thread(target=kb.run_ingest, args=(rec.doc_id,))
        worker.start()
        assert blocking.started.wait(10), "ingest never started"
        if action == "delete":
            assert kb.delete(rec.doc_id) is True
        else:
            assert kb.clear() == 1
        blocking.release.set()
        worker.join(10)
        assert not worker.is_alive()

        assert kb.list_docs() == []
        assert kb.retriever.chunk_count(rec.doc_id) == 0
        assert all(h["doc_id"] != rec.doc_id for h in kb.query("vault code", k=5))
        assert not (kb.originals_dir / rec.doc_id).exists()
        assert kb.status(rec.doc_id) is None
        # ... and the persisted index agrees.
        reloaded = Retriever(index_dir=kb.index_dir, embedder=MockEmbedder())
        assert reloaded.chunk_count(rec.doc_id) == 0
    finally:
        blocking.release.set()
        kb_service.INGESTORS[:] = original


def test_delete_while_visual_packs_index_discards_the_ingest(tmp_path, monkeypatch):
    """KI-030: a delete that lands after the text chunks were indexed but
    while a visual pack runs (ColQwen writes page images next to the
    original) must not leave the pack's folder or a 'complete' doc behind."""
    kb = make_kb(tmp_path)

    def delete_then_write_pages(doc_id, record, result, progress):
        assert kb.delete(doc_id) is True
        pages = kb.originals_dir / doc_id / "pages"
        pages.mkdir(parents=True, exist_ok=True)
        (pages / "page_0001.jpg").write_bytes(b"jpeg")

    monkeypatch.setattr(kb, "_index_visual_packs", delete_then_write_pages)
    rec = kb.stage_upload(filename="fr.txt", content_type="text/plain",
                          data=FRANCE.encode("utf-8"))
    assert kb.run_ingest(rec.doc_id) is None
    assert kb.list_docs() == []
    assert kb.retriever.chunk_count(rec.doc_id) == 0
    assert not (kb.originals_dir / rec.doc_id).exists()


# ===========================================================================
# Path-traversal guard + file server
# ===========================================================================


@pytest.mark.parametrize("evil", [
    "../../etc/passwd",
    "../../../etc/passwd",
    "..",
    "../secret",
    "/etc/passwd",
    "foo/../../bar",
])
def test_safe_resolve_rejects_escapes(tmp_path, evil):
    base = tmp_path / "store"
    base.mkdir()
    with pytest.raises(file_server.PathTraversalError):
        file_server.safe_resolve(base, evil)


def test_safe_resolve_allows_inside_paths(tmp_path):
    base = tmp_path / "store"
    (base / "originals" / "abc").mkdir(parents=True)
    resolved = file_server.safe_resolve(base, "originals/abc/file.txt")
    assert base.resolve() in resolved.parents


def test_resolve_original_rejects_tampered_manifest(tmp_path):
    kb = make_kb(tmp_path)
    doc_id = add_txt(kb, "fr.txt", FRANCE)
    # simulate a corrupted/hostile manifest entry pointing outside the store
    kb._docs[doc_id].stored_path = "../../../etc/passwd"
    with pytest.raises(file_server.PathTraversalError):
        kb.resolve_original(doc_id)


def test_resolve_original_unknown_doc_raises(tmp_path):
    kb = make_kb(tmp_path)
    with pytest.raises(kb_service.DocumentNotFoundError):
        kb.resolve_original("does-not-exist")


def test_content_type_and_disposition_mapping():
    cases = {
        "a.pdf": ("application/pdf", "inline"),
        "a.txt": ("text/plain; charset=utf-8", "inline"),
        "a.png": ("image/png", "inline"),
        "a.jpg": ("image/jpeg", "inline"),
        "a.mp4": ("video/mp4", "inline"),
        "a.mp3": ("audio/mpeg", "inline"),
        "a.wav": ("audio/wav", "inline"),
        "a.docx": (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "attachment",
        ),
        "a.unknownext": ("application/octet-stream", "attachment"),
    }
    for name, expected in cases.items():
        assert file_server.content_type_and_disposition(name) == expected


# ===========================================================================
# FastAPI routes (real app, isolated store)
# ===========================================================================


def _wait_ingest(client, doc_id, timeout=10.0):
    """Poll GET /api/kb/status/{doc_id} until ingestion is done (Task 0.10
    ingestion is async: `POST /api/kb/add` returns a `queued` record and the
    heavy work finishes in the background)."""
    import time

    deadline = time.time() + timeout
    while time.time() < deadline:
        state = client.get(f"/api/kb/status/{doc_id}").json()["state"]
        if state in ("complete", "error"):
            return state
        time.sleep(0.02)
    return client.get(f"/api/kb/status/{doc_id}").json()["state"]


def test_route_add_list_query_file_delete_clear(kb_store):
    from backend.main import app

    with TestClient(app) as client:
        r = client.post("/api/kb/add", files={
            "file": ("france.txt", FRANCE.encode("utf-8"), "text/plain"),
        })
        assert r.status_code == 200, r.text
        doc = r.json()["document"]
        doc_id = doc["doc_id"]
        # async ingestion: staged as queued, then completes in the background
        assert r.json()["status"] == "queued"
        assert doc["openable_in_tab"] is True
        assert doc["url"] == f"/api/kb/file/{doc_id}"
        assert _wait_ingest(client, doc_id) == "complete"

        r = client.get("/api/kb/list")
        assert r.status_code == 200
        body = r.json()
        assert len(body["documents"]) == 1
        assert body["stats"]["documents"] == 1
        assert body["stats"]["chunks"] == 1

        r = client.post("/api/kb/query", json={"text": "capital of France", "k": 3})
        assert r.status_code == 200
        hits = r.json()["hits"]
        assert hits and hits[0]["doc_id"] == doc_id
        assert "Paris" in hits[0]["chunk_text"]

        r = client.get(f"/api/kb/file/{doc_id}")
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/plain")
        assert "inline" in r.headers["content-disposition"]
        assert r.content == FRANCE.encode("utf-8")

        r = client.delete(f"/api/kb/{doc_id}")
        assert r.status_code == 200
        assert client.get("/api/kb/list").json()["documents"] == []

        r = client.delete(f"/api/kb/{doc_id}")
        assert r.status_code == 404


def test_route_clear(kb_store):
    from backend.main import app

    with TestClient(app) as client:
        a = client.post("/api/kb/add",
                        files={"file": ("a.txt", b"alpha", "text/plain")})
        b = client.post("/api/kb/add",
                        files={"file": ("b.txt", b"bravo", "text/plain")})
        assert len(client.get("/api/kb/list").json()["documents"]) == 2
        # let both finish ingesting before clearing (avoid racing the workers)
        _wait_ingest(client, a.json()["document"]["doc_id"])
        _wait_ingest(client, b.json()["document"]["doc_id"])

        r = client.post("/api/kb/clear")
        assert r.status_code == 200
        assert r.json() == {"status": "ok", "removed": 2}
        assert client.get("/api/kb/list").json()["documents"] == []


def test_route_add_unsupported_type_returns_415(kb_store):
    from backend.main import app

    with TestClient(app) as client:
        r = client.post("/api/kb/add", files={
            "file": ("report.xyz", b"\x00\x01\x02", "application/octet-stream"),
        })
        assert r.status_code == 415


def test_route_query_empty_text_returns_422(kb_store):
    from backend.main import app

    with TestClient(app) as client:
        r = client.post("/api/kb/query", json={"text": "   "})
        assert r.status_code == 422


def test_route_file_traversal_attempt_is_rejected(kb_store):
    from backend.main import app

    with TestClient(app) as client:
        for evil in [
            "..%2f..%2f..%2fetc%2fpasswd",
            "..%2F..%2Fetc%2Fpasswd",
            "nonexistent-doc-id",
        ]:
            r = client.get(f"/api/kb/file/{evil}")
            assert r.status_code in (403, 404), (evil, r.status_code)
            # crucially, it never serves an out-of-store file
            assert b"root:" not in r.content


# ===========================================================================
# Lifecycle: wipe on startup AND shutdown -> restart empties the KB
# ===========================================================================


def test_wipe_store_removes_runtime_data_but_keeps_readme(tmp_path):
    store = tmp_path / "store"
    (store / "index").mkdir(parents=True)
    (store / "originals" / "doc1").mkdir(parents=True)
    (store / "index" / "kb.faiss").write_bytes(b"binary")
    (store / "index" / "kb_meta.json").write_text("{}")
    (store / "originals" / "doc1" / "a.txt").write_text("hi")
    (store / "README.md").write_text("keep me")

    lifecycle.wipe_store(store)

    assert (store / "README.md").is_file()
    assert (store / "README.md").read_text() == "keep me"
    assert not (store / "index" / "kb.faiss").exists()
    assert not (store / "originals" / "doc1").exists()
    # the empty layout is recreated
    assert (store / "index").is_dir()
    assert (store / "originals").is_dir()
    assert not any((store / "originals").iterdir())


def test_wipe_store_handles_missing_store(tmp_path):
    store = tmp_path / "does_not_exist_yet"
    lifecycle.wipe_store(store)  # must not raise
    assert (store / "index").is_dir()
    assert (store / "originals").is_dir()


def test_restarting_the_server_empties_the_kb(kb_store):
    from backend.main import app

    # First "run": add a document, confirm it's there.
    with TestClient(app) as client:
        r = client.post("/api/kb/add",
                        files={"file": ("fr.txt", FRANCE.encode(), "text/plain")})
        _wait_ingest(client, r.json()["document"]["doc_id"])
        assert len(client.get("/api/kb/list").json()["documents"]) == 1
    # Exiting the context ran the shutdown wipe. Reset the singletons the way
    # a brand-new process would start fresh, then "restart":
    kb_service.reset()
    retrieve.reset()
    with TestClient(app) as client:  # startup wipe (crash safety net) fires here
        assert client.get("/api/kb/list").json()["documents"] == []
        # the index is genuinely empty, not just the manifest
        assert client.get("/api/kb/list").json()["stats"]["chunks"] == 0


def test_startup_wipe_clears_leftover_store_from_a_crash(kb_store):
    # Simulate a crash that left index files behind, then boot the app.
    store = kb_store
    (store / "index").mkdir(parents=True, exist_ok=True)
    (store / "index" / "kb.faiss").write_bytes(b"leftover")
    (store / "originals" / "ghost").mkdir(parents=True, exist_ok=True)
    (store / "originals" / "ghost" / "x.txt").write_text("stale")

    from backend.main import app
    with TestClient(app) as client:  # on_startup -> wipe_store
        assert client.get("/api/kb/list").json()["documents"] == []
    assert not (store / "index" / "kb.faiss").exists()
    assert not (store / "originals" / "ghost").exists()


# ===========================================================================
# Privacy invariant: conversation text never enters the KB
# ===========================================================================


def test_conversation_text_never_written_to_kb(tmp_path):
    # There is no API from a session/chat into the KB -- the only ingress is
    # an explicit file upload via KnowledgeBase.add(). This asserts the KB
    # module exposes no chat/session write path and that a fresh store holds
    # nothing until an explicit add().
    kb = make_kb(tmp_path)
    assert kb.list_docs() == []
    assert kb.query("anything", k=5) == []
    # kb_service must not import the session store (no conversation ingress).
    import backend.knowledge_base.kb_service as mod
    src = Path(mod.__file__).read_text(encoding="utf-8")
    assert "import session" not in src and "from backend import session" not in src
    assert "backend.session" not in src
