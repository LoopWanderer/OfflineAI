"""Tests for the optional Knowledge-Base visual packs (Task 0.13, §8.3).

Everything here runs FOR REAL in the sandbox
(dev_phases/01_SANDBOX_WORKFLOW.md §2): the SECOND FAISS index
(`VisualIndex`), the rank-fusion blend, the Model-Manager VLM-unload load-swap
ordering, page rendering/storage, `resolve_media` grounding, and the
delete/clear/lifecycle plumbing. The mocked touchpoints are only the embedding
VECTORS -- `MockSiglipEmbedder` derives colour tokens from an image's ACTUAL
pixels (so "found by look, not by caption" is a real property in the sandbox),
and `MockColqwenEmbedder` feature-hashes each page's extracted text. Real
google/siglip2 + vidore/colqwen2.5 semantic quality and the real GPU swap are
deferred to Phase 8 (docs/DEFERRED_VERIFICATION.md DV-031..DV-035).

The two master flags default OFF: the FIRST group proves that with them off
NOTHING changes (no second index, query unchanged).
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest

from backend import config, model_manager
from backend.knowledge_base import colqwen_index, ingest, kb_service, lifecycle, retrieve
from backend.knowledge_base.retrieve import (
    MockEmbedder,
    MockSiglipEmbedder,
    Retriever,
    SiglipVisualStore,
    VisualIndex,
    blend_hits,
)


# ---------------------------------------------------------------------------
# Sample media builders (all real, generated in-process)
# ---------------------------------------------------------------------------


def make_image(color: str, shape: str = "ellipse", size=(320, 240)) -> bytes:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    box = (size[0] // 4, size[1] // 4, size[0] * 3 // 4, size[1] * 3 // 4)
    (draw.ellipse if shape == "ellipse" else draw.rectangle)(box, fill=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_pdf(pages_text) -> bytes:
    """A minimal, valid, multi-page PDF whose text pypdf/pdfplumber extract."""
    def esc(s):
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    n_pages = len(pages_text)
    page_obj_start = 4
    content_obj_start = page_obj_start + n_pages
    kids = " ".join(f"{page_obj_start + i} 0 R" for i in range(n_pages))
    objs = [
        (1, "<< /Type /Catalog /Pages 2 0 R >>"),
        (2, f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>"),
        (3, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"),
    ]
    for i, text in enumerate(pages_text):
        page_obj = page_obj_start + i
        content_obj = content_obj_start + i
        objs.append((page_obj,
                     f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                     f"/Resources << /Font << /F1 3 0 R >> >> "
                     f"/Contents {content_obj} 0 R >>"))
        stream = f"BT /F1 12 Tf 72 720 Td ({esc(text)}) Tj ET"
        objs.append((content_obj,
                     f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream"))
    objs.sort()
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = {}
    for num, body in objs:
        offsets[num] = out.tell()
        out.write(f"{num} 0 obj\n{body}\nendobj\n".encode("latin-1"))
    xref_pos = out.tell()
    max_obj = max(o[0] for o in objs)
    out.write(f"xref\n0 {max_obj + 1}\n".encode())
    out.write(b"0000000000 65535 f \n")
    for num in range(1, max_obj + 1):
        out.write(f"{offsets[num]:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {max_obj + 1} /Root 1 0 R >>\n"
              f"startxref\n{xref_pos}\n%%EOF\n".encode())
    return out.getvalue()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _isolate_singletons():
    """Reset the shared Model-Manager + visual-pack singletons per test."""
    model_manager.get_manager().release_all()
    retrieve.reset_siglip_store()
    colqwen_index.reset_colqwen_store()
    ingest.reset_progress()
    yield
    model_manager.get_manager().release_all()
    retrieve.reset_siglip_store()
    colqwen_index.reset_colqwen_store()
    ingest.reset_progress()


def make_kb(tmp_path: Path, *, siglip=None, colqwen=None) -> kb_service.KnowledgeBase:
    store = tmp_path / "store"
    (store / "index").mkdir(parents=True, exist_ok=True)
    (store / "README.md").write_text("test store\n", encoding="utf-8")
    retr = Retriever(index_dir=store / "index", embedder=MockEmbedder())
    return kb_service.KnowledgeBase(
        store_dir=store, retriever=retr, siglip_store=siglip, colqwen_store=colqwen,
    )


# ===========================================================================
# GROUP 1 -- flags OFF: nothing changes (the core guarantee)
# ===========================================================================


def test_flags_default_off():
    assert config.KB_SIGLIP_ENABLED is False
    assert config.KB_COLQWEN_ENABLED is False


def test_flags_off_no_second_index_and_query_unchanged(tmp_path):
    kb = make_kb(tmp_path)  # per-instance stores follow config (both OFF)
    kb.add(filename="red.png", content_type="image/png", data=make_image("red"))
    kb.add(filename="note.txt", content_type="text/plain",
           data=b"Berlin is the capital of Germany.")
    # No visual index files were created.
    index_dir = kb.index_dir
    assert not (index_dir / config.KB_SIGLIP_FAISS_PATH.name).exists()
    assert not (index_dir / config.KB_COLQWEN_FAISS_PATH.name).exists()
    # query is EXACTLY the retriever's text search (identity, order preserved).
    q = "capital of Germany"
    assert kb.query(q, k=3) == kb.retriever.query(q, 3)
    # no retrieval_sources tag is added when the packs are off
    hits = kb.query(q, k=3)
    assert all("retrieval_sources" not in (h.get("metadata") or {}) for h in hits)


def test_flags_off_visual_stores_are_noops(tmp_path):
    store = SiglipVisualStore(index_dir=tmp_path, enabled=False)
    assert store.available is False
    assert store.index_images("d", [{"image_bytes": make_image("red")}]) == 0
    assert store.query_text("anything") == []
    cq = colqwen_index.ColqwenPageStore(index_dir=tmp_path, store_dir=tmp_path, enabled=False)
    assert cq.enabled is False
    assert cq.query_text("anything") == []


# ===========================================================================
# GROUP 2 -- mock SigLIP embedder matches images by APPEARANCE
# ===========================================================================


def test_mock_siglip_matches_query_to_image_by_colour():
    emb = MockSiglipEmbedder()
    red = emb.embed_images([make_image("red")])
    blue = emb.embed_images([make_image("blue")])
    q = emb.embed_texts(["a photo of a red round shape"])[0]
    assert float(red[0] @ q) > float(blue[0] @ q)  # red image wins for a red query


def test_mock_siglip_is_deterministic_and_normalized():
    emb = MockSiglipEmbedder()
    a = emb.embed_images([make_image("green")])
    b = emb.embed_images([make_image("green")])
    assert np.allclose(a, b)  # deterministic
    assert a.shape == (1, config.KB_SIGLIP_DIM)
    assert float(np.linalg.norm(a[0])) == pytest.approx(1.0, abs=1e-5)


# ===========================================================================
# GROUP 3 -- VisualIndex (the second FAISS index) runs for real
# ===========================================================================


def test_visual_index_add_search_persist_reload(tmp_path):
    fp, mp = tmp_path / "v.faiss", tmp_path / "v.json"
    idx = VisualIndex(dim=8, faiss_path=fp, meta_path=mp, name="t")
    v = np.eye(8, dtype="float32")[:3]
    ids = idx.add(v, [
        {"doc_id": "a", "media_type": "image", "chunk_index": 0, "chunk_text": "one"},
        {"doc_id": "a", "media_type": "image", "chunk_index": 1, "chunk_text": "two"},
        {"doc_id": "b", "media_type": "image", "chunk_index": 0, "chunk_text": "three"},
    ])
    assert len(ids) == 3
    hits = idx.search(np.eye(8, dtype="float32")[0:1], 2)
    assert hits[0]["chunk_text"] == "one" and hits[0]["score"] == pytest.approx(1.0)
    assert "faiss_id" not in hits[0]
    # persisted -> reloadable by dim from the sidecar (no embedder needed)
    reopened = VisualIndex.open_if_present(fp, mp, name="t")
    assert reopened is not None and reopened.count() == 3
    assert reopened.remove_doc("a") == 2 and reopened.count() == 1
    reopened.clear()
    assert reopened.count() == 0


def test_visual_index_open_if_present_absent(tmp_path):
    assert VisualIndex.open_if_present(tmp_path / "no.faiss", tmp_path / "no.json") is None


# ===========================================================================
# GROUP 4 -- SiglipVisualStore end-to-end
# ===========================================================================


def test_siglip_store_index_and_query(tmp_path):
    store = SiglipVisualStore(index_dir=tmp_path, enabled=True)
    assert store.available is True
    n = store.index_image(
        "doc1", make_image("red"),
        source_file="originals/doc1/red.png", media_type="image",
        chunk_index=0, chunk_text="a placeholder caption with no colour word",
    )
    assert n == 1 and store.count() == 1
    hits = store.query_text("a bright red circle", k=3)
    assert hits and hits[0]["doc_id"] == "doc1"
    assert hits[0]["media_type"] == "image"
    assert hits[0]["metadata"]["retrieval_source"] == "siglip-visual"
    assert store.remove_doc("doc1") == 1 and store.count() == 0


def test_siglip_store_disabled_never_touches_disk(tmp_path):
    store = SiglipVisualStore(index_dir=tmp_path, enabled=False)
    store.index_image("d", make_image("red"), source_file="x", media_type="image")
    assert list(tmp_path.glob("*.faiss")) == []


def test_siglip_real_mode_missing_weights_degrades_to_noop(tmp_path, monkeypatch):
    # Flag ON, component mode 'real', but the weights can't be loaded. The real
    # embedder builds lazily, so the weights failure surfaces at first USE ->
    # both ingest and query degrade to a no-op (no crash), and the store marks
    # itself unavailable thereafter. KI-143: the load is made to fail here, so
    # the test no longer depends on the machine's HF cache (with the packs
    # downloaded it loaded the real model).
    monkeypatch.setitem(config.COMPONENT_MODE, "siglip", "real")
    try:
        import transformers
    except ImportError:
        pass  # no transformers: the embedder already degrades
    else:
        def _missing(*_args, **_kwargs):
            raise OSError("no such model in the offline cache")

        monkeypatch.setattr(transformers.AutoModel, "from_pretrained", _missing)
        monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", _missing)
    store = SiglipVisualStore(index_dir=tmp_path, enabled=True)
    assert store.index_image("d", make_image("red"), source_file="x",
                             media_type="image") == 0
    assert store.query_text("red") == []
    assert store.available is False  # disabled after the failed attempt


@pytest.mark.parametrize("wrapped", [False, True], ids=["transformers4", "transformers5"])
def test_siglip_embedder_reads_features_from_either_transformers_api(wrapped):
    # KI-144: transformers 5 returns a BaseModelOutputWithPooling from
    # get_image_features / get_text_features (pooler_output is the embedding);
    # the embedder called .norm() on it and crashed at the first image.
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from backend.knowledge_base.retrieve import SiglipEmbedder

    class _Inputs(dict):
        def to(self, _device):
            return self

    class _Model:
        def _out(self, vec):
            tensor = torch.tensor([vec], dtype=torch.float32)
            return SimpleNamespace(pooler_output=tensor, last_hidden_state=None) if wrapped else tensor

        def get_image_features(self, **_inputs):
            return self._out([3.0, 4.0])

        def get_text_features(self, **_inputs):
            return self._out([0.0, 2.0])

    embedder = SiglipEmbedder(dim=2)
    embedder._model = _Model()  # noqa: SLF001 -- skip the real load
    embedder._processor = lambda **_kw: _Inputs()  # noqa: SLF001
    image = embedder.embed_images([make_image("red")])
    text = embedder.embed_texts(["red"])
    assert image.shape == (1, 2) and text.shape == (1, 2)
    assert image[0].tolist() == pytest.approx([0.6, 0.8])  # normalized
    assert text[0].tolist() == pytest.approx([0.0, 1.0])


# ===========================================================================
# GROUP 5 -- blend_hits (Reciprocal Rank Fusion)
# ===========================================================================


def _hit(doc, mt, ci, score=0.5):
    return {"doc_id": doc, "media_type": mt, "chunk_index": ci, "chunk_text": f"{doc}-{ci}",
            "source_file": None, "added_at": "t", "metadata": {}, "score": score}


def test_blend_passthrough_when_no_visual_lists():
    text = [_hit("a", "text", 0), _hit("b", "text", 1)]
    out = blend_hits(text, [], k=5)
    assert [h["doc_id"] for h in out] == ["a", "b"]
    assert out[0]["metadata"]["retrieval_sources"] == ["text"]


def test_blend_merges_same_item_across_channels():
    img = _hit("img", "image", 0)
    text = [_hit("a", "text", 0), img]
    visual = [dict(img)]  # same (doc, media_type, chunk_index) -> merges
    out = blend_hits(text, [("siglip", visual)], k=5)
    merged = [h for h in out if h["doc_id"] == "img"][0]
    assert set(merged["metadata"]["retrieval_sources"]) == {"text", "siglip"}
    # found in two channels -> ranks at/above a single-channel hit
    assert out[0]["doc_id"] == "img"


def test_blend_surfaces_a_visual_only_hit():
    text = [_hit("a", "text", 0), _hit("b", "text", 1)]
    visual = [_hit("v", "image", 0)]  # only in the visual channel
    out = blend_hits(text, [("siglip", visual)], k=3)
    assert "v" in [h["doc_id"] for h in out]
    v = [h for h in out if h["doc_id"] == "v"][0]
    assert v["metadata"]["retrieval_sources"] == ["siglip"]


def test_blend_keeps_the_text_cosine_apart_from_the_fused_score():
    """KI-032: the fused RRF score replaces `score`, so the text channel's
    cosine is kept in `cosine` (None for a visual-only hit) for the floor."""
    img = _hit("img", "image", 0, score=0.41)
    text = [_hit("a", "text", 0, score=0.72), img]
    visual = [dict(img, score=0.12), _hit("v", "image", 0, score=0.09)]
    out = {h["doc_id"]: h for h in blend_hits(text, [("siglip", visual)], k=5)}
    assert out["a"]["cosine"] == pytest.approx(0.72)
    assert out["img"]["cosine"] == pytest.approx(0.41)  # merged: text cosine kept
    assert out["v"]["cosine"] is None                   # only SigLIP found it
    assert all(h["score"] < 0.05 for h in out.values())  # fused ranks


# ===========================================================================
# GROUP 6 -- ColQwen mock embedder + page rendering
# ===========================================================================


def test_mock_colqwen_embeds_pages_and_query():
    emb = colqwen_index.MockColqwenEmbedder()
    pages = [colqwen_index.PageRender(1, "quarterly revenue chart", b""),
             colqwen_index.PageRender(2, "table of expenses", b"")]
    vecs = emb.embed_pages(pages)
    assert vecs.shape == (2, config.KB_COLQWEN_DIM)
    q = emb.embed_query("revenue chart")
    assert q.shape == (1, config.KB_COLQWEN_DIM)
    assert float(vecs[0] @ q[0]) > float(vecs[1] @ q[0])  # page 1 matches better


def test_render_pdf_pages_synthesises_in_sandbox(tmp_path):
    pdf = tmp_path / "c.pdf"
    pdf.write_bytes(make_pdf(["chart page one", "table page two"]))
    pages = colqwen_index.render_pdf_pages(pdf)
    assert len(pages) == 2
    assert pages[0].page == 1 and pages[0].image_bytes  # a real (synthetic) image
    from PIL import Image
    with Image.open(io.BytesIO(pages[0].image_bytes)) as im:
        assert im.size[0] > 0


# ===========================================================================
# GROUP 7 -- ColQwen the load-swap ordering (the task's headline)
# ===========================================================================


def test_colqwen_swap_ordering_and_reload_nothing(tmp_path, monkeypatch):
    events = []

    class RecLlama:  # records the VLM (llama_server) lifecycle
        def __init__(self):
            self.running = False

        def start(self, spec):
            events.append("vlm.load")
            self.running = True

        def stop(self, timeout_s):
            events.append("vlm.unload")
            self.running = False

        def kill(self):
            events.append("vlm.kill")
            self.running = False

        def is_running(self):
            return self.running

    class RecColqwen(colqwen_index.MockColqwenEmbedder):  # records ColQwen lifecycle
        def load(self):
            events.append("colqwen.load")

        def unload(self):
            events.append("colqwen.unload")

    monkeypatch.setattr(colqwen_index, "_colqwen_model", RecColqwen())
    manager = model_manager.ModelManager(llama_server=RecLlama())

    # A prior chat/ingest left the VLM resident under the KB ingest product.
    manager.acquire(config.KB_INGEST_PRODUCT_ID, [config.KB_VLM_KEY])
    assert manager.status()["loaded_models"] == ["vlm"]

    store = colqwen_index.ColqwenPageStore(
        index_dir=tmp_path / "index", store_dir=tmp_path / "store",
        manager=manager, enabled=True,
    )
    (tmp_path / "store").mkdir(exist_ok=True)
    pdf = tmp_path / "charts.pdf"
    pdf.write_bytes(make_pdf(["Quarterly revenue chart grew in Q3.",
                              "Expense table by department."]))
    n = store.ingest_pdf("docX", pdf, source_file="originals/docX/charts.pdf")

    assert n == 2
    # The exact swap ordering: VLM unloaded BEFORE ColQwen loads; ColQwen
    # loaded then unloaded; and the VLM is NOT reloaded (it lazy-reloads later).
    assert events == ["vlm.load", "vlm.unload", "colqwen.load", "colqwen.unload"]
    assert manager.status()["loaded_models"] == []      # reload nothing
    assert manager.status()["active_product"] is None
    # Page hits return and are grounded on stored page images.
    hits = store.query_text("revenue chart", k=3)
    assert hits and all(h["media_type"] == "pdf_page" for h in hits)
    assert (tmp_path / "store" / "originals" / "docX" / "pages" / "page_0001.jpg").is_file()


def test_colqwen_ingest_noop_when_disabled(tmp_path):
    manager = model_manager.ModelManager()
    store = colqwen_index.ColqwenPageStore(
        index_dir=tmp_path / "index", store_dir=tmp_path / "store",
        manager=manager, enabled=False,
    )
    pdf = tmp_path / "c.pdf"
    pdf.write_bytes(make_pdf(["page"]))
    assert store.ingest_pdf("d", pdf) == 0
    assert store.query_text("page") == []
    assert manager.status()["loaded_models"] == []  # no swap happened


# ===========================================================================
# GROUP 8 -- KnowledgeBase integration
# ===========================================================================


def test_kb_siglip_finds_image_by_look_not_by_caption(tmp_path):
    """The SigLIP 'Done when': a query by VISUAL description finds an image
    whose caption never mentions it."""
    siglip = SiglipVisualStore(index_dir=tmp_path / "store" / "index", enabled=True)
    kb = make_kb(tmp_path, siglip=siglip)
    img_rec = kb.add(filename="mystery.png", content_type="image/png",
                     data=make_image("red"))
    # Many text distractors, none about red/circles.
    for i, topic in enumerate([
        "Berlin is the capital of Germany.",
        "Photosynthesis converts sunlight to energy in plants.",
        "The stock market rose on Tuesday afternoon.",
        "Mount Everest is the tallest mountain on Earth.",
        "The recipe calls for two cups of flour and sugar.",
        "Quantum computing uses qubits for computation.",
    ]):
        kb.add(filename=f"d{i}.txt", content_type="text/plain", data=topic.encode())

    # The bge-m3 caption for the image never says 'red' or 'circle'.
    caption = [c for c in kb.retriever.query("image", k=10)
               if c["doc_id"] == img_rec.doc_id][0]["chunk_text"].lower()
    assert "red" not in caption and "circle" not in caption

    hits = kb.query("a photo of a bright red round shape", k=5)
    image_hits = [h for h in hits if h["doc_id"] == img_rec.doc_id]
    assert image_hits, "the red image was not surfaced at all"
    # It came via the SigLIP VISUAL channel (that is the whole point).
    assert "siglip" in image_hits[0]["metadata"]["retrieval_sources"]


def test_kb_colqwen_pdf_pages_indexed_and_grounded(tmp_path):
    """The ColQwen 'Done when': ingesting a chart-heavy PDF indexes pages and
    page hits return (grounded on the stored page image)."""
    colq = colqwen_index.ColqwenPageStore(
        index_dir=tmp_path / "store" / "index",
        store_dir=tmp_path / "store", enabled=True,
    )
    kb = make_kb(tmp_path, colqwen=colq)
    rec = kb.add(
        filename="charts.pdf", content_type="application/pdf",
        data=make_pdf(["Revenue chart: Q3 growth of 20 percent.",
                       "Expense breakdown table by team."]),
    )
    assert colq.count() == 2  # both pages indexed as images
    hits = kb.query("revenue growth chart", k=5)
    page_hits = [h for h in hits if h["media_type"] == "pdf_page"]
    assert page_hits, "no ColQwen page hits returned"
    assert "colqwen" in page_hits[0]["metadata"]["retrieval_sources"]
    # resolve_media grounds a page hit on the stored rendered page image.
    resolved = kb.resolve_media(page_hits)
    assert Path(resolved[0]["media_path"]).is_file()
    assert rec.doc_id in resolved[0]["media_path"]


def test_kb_delete_and_clear_remove_visual_entries(tmp_path):
    siglip = SiglipVisualStore(index_dir=tmp_path / "store" / "index", enabled=True)
    colq = colqwen_index.ColqwenPageStore(
        index_dir=tmp_path / "store" / "index", store_dir=tmp_path / "store", enabled=True)
    kb = make_kb(tmp_path, siglip=siglip, colqwen=colq)
    img = kb.add(filename="a.png", content_type="image/png", data=make_image("green"))
    kb.add(filename="b.pdf", content_type="application/pdf", data=make_pdf(["one", "two"]))
    assert siglip.count() == 1 and colq.count() == 2
    kb.delete(img.doc_id)
    assert siglip.count() == 0 and colq.count() == 2
    kb.clear()
    assert siglip.count() == 0 and colq.count() == 0


def test_kb_stats_report_visual_counts_when_enabled(tmp_path):
    siglip = SiglipVisualStore(index_dir=tmp_path / "store" / "index", enabled=True)
    kb = make_kb(tmp_path, siglip=siglip)
    kb.add(filename="a.png", content_type="image/png", data=make_image("blue"))
    stats = kb.stats()
    assert stats["siglip_vectors"] == 1
    assert "colqwen_pages" not in stats  # ColQwen store not enabled here


# ===========================================================================
# GROUP 9 -- lifecycle wipe clears the visual indexes + resets singletons
# ===========================================================================


def test_lifecycle_wipe_removes_visual_indexes(tmp_path, monkeypatch):
    store = tmp_path / "store"
    (store / "index").mkdir(parents=True)
    (store / "README.md").write_text("keep me\n")
    monkeypatch.setattr(config, "KB_STORE_DIR", store)
    monkeypatch.setattr(config, "KB_INDEX_DIR", store / "index")
    monkeypatch.setattr(config, "KB_ORIGINALS_DIR", store / "originals")
    monkeypatch.setattr(config, "KB_SIGLIP_ENABLED", True)

    kb_service.reset()
    retrieve.reset()
    retrieve.reset_siglip_store()
    kb = kb_service.get_kb()
    kb.add(filename="a.png", content_type="image/png", data=make_image("red"))
    assert (store / "index" / config.KB_SIGLIP_FAISS_PATH.name).exists()

    lifecycle.wipe_store(store, reason="test")
    # The visual index files are gone; README survives; singletons reset.
    assert not (store / "index" / config.KB_SIGLIP_FAISS_PATH.name).exists()
    assert (store / "README.md").is_file()
    kb_service.reset()
    retrieve.reset()
    retrieve.reset_siglip_store()


# ===========================================================================
# GROUP 10 -- download_all.py --packs
# ===========================================================================


def test_packs_manifest_has_both_packs_with_valid_repo_ids():
    from scripts import download_all

    packs = {m.key: m for m in download_all.build_packs_manifest()}
    # the KB visual packs (+ ColQwen's base model) and the Higgs audio pack
    assert set(packs) == {"siglip", "colqwen", "colqwen_base", "higgs", "higgs_tokenizer"}
    assert all(m.pack for m in packs.values())
    assert download_all.validate_repo_id(packs["siglip"].repo_id)
    assert download_all.validate_repo_id(packs["colqwen"].repo_id)
    # repo ids track the app's config so a fetch lands where the app loads it
    assert packs["siglip"].repo_id == config.KB_SIGLIP_MODEL
    assert packs["colqwen"].repo_id == config.KB_COLQWEN_MODEL


def test_packs_are_absent_from_the_phase_manifest():
    from scripts import download_all

    phase_keys = {m.key for m in download_all.build_manifest()}
    assert "siglip" not in phase_keys and "colqwen" not in phase_keys


def test_select_models_includes_packs_only_with_flag():
    from scripts import download_all

    base = download_all.build_arg_parser().parse_args(["--phase", "1"])
    with_packs = download_all.build_arg_parser().parse_args(["--phase", "1", "--packs"])
    assert {m.key for m in download_all.select_models(base)} == {"vlm", "embeddings", "stt"}
    assert {m.key for m in download_all.select_models(with_packs)} == {
        "vlm", "embeddings", "stt", "siglip", "colqwen", "colqwen_base", "higgs", "higgs_tokenizer"}


def test_packs_integrity_expectations_report_missing_in_sandbox(tmp_path):
    from scripts import download_all

    # KI-143: an empty HF cache, not the machine's (which may hold the packs).
    ok, results = download_all.run_integrity_check(
        download_all.build_packs_manifest(hf_home_dir=tmp_path / "hf_home"))
    assert ok is False  # nothing downloaded in an empty cache
    assert {"siglip", "colqwen"} <= {r.label.split(":")[0] for r in results}
