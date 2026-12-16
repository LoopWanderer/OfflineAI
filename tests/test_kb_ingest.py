"""Tests for the multi-modal Knowledge Base ingestion pipeline (Task 0.10).

Everything here runs FOR REAL in the sandbox
(dev_phases/01_SANDBOX_WORKFLOW.md §2): document parsing (pypdf/pdfplumber/
python-docx), the token chunker, the progress registry, FAISS indexing,
`resolve_media`, the async `/api/kb/add` + `/api/kb/status/{doc_id}` route
plumbing, and the Model-Manager acquisition bookkeeping. The mocked
touchpoints are the VLM captioner (`vlm.MockVLMClient` -> deterministic
caption), whisper (`MockTranscriber` -> deterministic timestamped segments),
and video keyframe decode (synthetic frames -- the sandbox has no OpenCV/
ffmpeg). Real caption grounding, real whisper output, and real keyframe
decode are deferred to Phase 8 (docs/DEFERRED_VERIFICATION.md DV-019..DV-023).
"""

from __future__ import annotations

import io
import math
import os
import struct
import time
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import config, model_manager
from backend.knowledge_base import ingest, kb_service, retrieve
from backend.knowledge_base.retrieve import MockEmbedder, Retriever


# ---------------------------------------------------------------------------
# Sample media builders (all real, all generated in-process)
# ---------------------------------------------------------------------------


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


def make_docx(paragraphs) -> bytes:
    import docx

    document = docx.Document()
    for para in paragraphs:
        document.add_paragraph(para)
    buf = io.BytesIO()
    document.save(buf)
    return buf.getvalue()


def make_png() -> bytes:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (320, 240), "white")
    ImageDraw.Draw(image).ellipse((90, 60, 230, 180), fill="red")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def make_wav(seconds=3.0, rate=16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = b"".join(
            struct.pack("<h", int(2000 * math.sin(2 * math.pi * 220 * i / rate)))
            for i in range(int(rate * seconds))
        )
        w.writeframes(frames)
    return buf.getvalue()


def make_fake_mp4() -> bytes:
    """A placeholder mp4: valid ftyp box, no real video track. In the
    sandbox the keyframer synthesizes frames and the mock whisper fabricates
    segments, so the bytes need only exist and be servable."""
    return b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 128


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def make_kb(tmp_path: Path) -> kb_service.KnowledgeBase:
    store = tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    (store / "README.md").write_text("test store\n", encoding="utf-8")
    retr = Retriever(index_dir=store / "index", embedder=MockEmbedder())
    kb = kb_service.KnowledgeBase(store_dir=store, retriever=retr)
    ingest.reset_progress()
    ingest.reset_transcriber()
    return kb


@pytest.fixture(autouse=True)
def _clean_manager_and_ingest():
    """Isolate the shared Model Manager + ingest singletons per test so KB
    acquisitions (vlm/stt under 'knowledge_base') never leak across tests."""
    model_manager.get_manager().release_all()
    ingest.reset_progress()
    ingest.reset_transcriber()
    yield
    model_manager.get_manager().release_all()
    ingest.reset_progress()
    ingest.reset_transcriber()


@pytest.fixture
def kb_store(tmp_path, monkeypatch):
    """Point the app singletons at an isolated temp store (for TestClient)."""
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


def wait_ingest(client, doc_id, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        state = client.get(f"/api/kb/status/{doc_id}").json()["state"]
        if state in ("complete", "error"):
            return state
        time.sleep(0.02)
    return client.get(f"/api/kb/status/{doc_id}").json()["state"]


# ===========================================================================
# Config + registration
# ===========================================================================


def test_media_ingestors_registered_and_cover_every_type():
    kb_service.ensure_media_ingestors()
    exts = set(kb_service.supported_extensions())
    for ext in (".txt", ".pdf", ".docx", ".png", ".jpg", ".mp4", ".mp3", ".wav"):
        assert ext in exts, ext


def test_register_all_is_idempotent():
    kb_service.ensure_media_ingestors()
    before = len(kb_service.INGESTORS)
    ingest.register_all()
    ingest.register_all()
    assert len(kb_service.INGESTORS) == before


def test_chunk_document_text_uses_token_budget():
    # ~500 tokens x 4 chars ~= 2000 chars per chunk
    text = "word " * 2000  # ~10000 chars
    chunks = kb_service.chunk_document_text(text)
    budget = config.KB_CHUNK_TOKENS * config.KB_CHARS_PER_TOKEN
    assert len(chunks) > 1
    assert all(len(c) <= budget for c in chunks)


# ===========================================================================
# Progress registry
# ===========================================================================


def test_progress_registry_lifecycle():
    reg = ingest.IngestProgressRegistry()
    reg.start("d1", filename="a.mp4", media_type="video")
    assert reg.get("d1").state == ingest.STATE_QUEUED
    reg.update("d1", state=ingest.STATE_PROCESSING, stage="captioning", progress=0.5)
    job = reg.get("d1")
    assert job.state == ingest.STATE_PROCESSING and job.stage == "captioning"
    assert job.progress == 0.5
    reg.complete("d1", num_chunks=7)
    done = reg.get("d1")
    assert done.state == ingest.STATE_COMPLETE and done.progress == 1.0
    assert done.num_chunks == 7
    reg.remove("d1")
    assert reg.get("d1") is None


def test_progress_progress_is_clamped():
    reg = ingest.IngestProgressRegistry()
    reg.start("d", filename="x", media_type="text")
    reg.update("d", progress=5.0)
    assert reg.get("d").progress == 1.0
    reg.update("d", progress=-1.0)
    assert reg.get("d").progress == 0.0


def test_progress_fail_records_error():
    reg = ingest.IngestProgressRegistry()
    reg.start("d", filename="x", media_type="audio")
    reg.fail("d", "boom")
    job = reg.get("d")
    assert job.state == ingest.STATE_ERROR and job.error == "boom"


# ===========================================================================
# Transcriber (mock) + duration probe + keyframe math
# ===========================================================================


def test_probe_duration_reads_wav_exactly(tmp_path):
    wav = tmp_path / "a.wav"
    wav.write_bytes(make_wav(seconds=2.0))
    assert abs(ingest.probe_duration(wav) - 2.0) < 0.05


def test_probe_duration_falls_back_for_unknown(tmp_path):
    fake = tmp_path / "x.mp4"
    fake.write_bytes(make_fake_mp4())
    assert ingest.probe_duration(fake) == config.KB_MOCK_MEDIA_DURATION_S


def test_mock_transcriber_deterministic_timestamped_segments(tmp_path):
    wav = tmp_path / "a.wav"
    wav.write_bytes(make_wav(seconds=8.0))
    t = ingest.MockTranscriber()
    segs = t.transcribe(wav).segments
    assert len(segs) == math.ceil(8.0 / config.KB_MOCK_SEGMENT_S)
    # monotonic, non-overlapping timecodes inside the clip
    assert segs[0].start == 0.0
    assert all(s.end <= 8.05 for s in segs)
    assert all(segs[i].end <= segs[i + 1].start + 1e-6 for i in range(len(segs) - 1))
    # deterministic
    assert [s.text for s in t.transcribe(wav).segments] == [s.text for s in segs]


def test_mock_transcriber_language_hint_pins_and_auto_detect_is_deterministic(tmp_path):
    wav = tmp_path / "a.wav"
    wav.write_bytes(make_wav(seconds=2.0))
    t = ingest.MockTranscriber()
    hinted = t.transcribe(wav, language="fr")
    assert hinted.language == "fr"
    assert hinted.language_probability == 1.0
    auto1 = t.transcribe(wav)
    auto2 = t.transcribe(wav)
    assert auto1.language == auto2.language  # deterministic, content-derived
    assert auto1.language_probability < 1.0


def test_mock_transcriber_on_segment_callback_fires_per_segment(tmp_path):
    wav = tmp_path / "a.wav"
    wav.write_bytes(make_wav(seconds=8.0))
    t = ingest.MockTranscriber()
    seen = []
    result = t.transcribe(wav, on_segment=seen.append)
    assert seen == result.segments


def test_build_transcriber_defaults_to_mock():
    assert isinstance(ingest.build_transcriber(), ingest.MockTranscriber)


def test_keyframe_timecodes_capped_and_inside_clip():
    tcs = ingest.keyframe_timecodes(duration=100.0, interval_s=5.0, max_frames=12)
    assert len(tcs) == 12                       # capped
    assert all(0 < t < 100 for t in tcs)        # strictly inside
    assert tcs == sorted(tcs)
    # short clip -> one mid-point frame
    assert ingest.keyframe_timecodes(3.0, 5.0, 12) == [1.5]


def test_extract_keyframes_synth_fallback_yields_jpegs(tmp_path):
    fake = tmp_path / "clip.mp4"
    fake.write_bytes(make_fake_mp4())
    frames = ingest.extract_keyframes(fake)
    assert frames, "expected synthetic keyframes in the sandbox"
    from PIL import Image

    for timecode, jpeg in frames:
        assert isinstance(timecode, float)
        with Image.open(io.BytesIO(jpeg)) as img:
            assert img.format == "JPEG"


def test_caption_image_bytes_uses_mock_vlm():
    caption = ingest.caption_image_bytes(make_png(), "image/png")
    assert caption and "mock vlm" in caption.lower()


# ===========================================================================
# Document ingestion (PDF / DOCX / TXT) -- runs for real
# ===========================================================================


def test_pdf_ingest_keeps_page_numbers(tmp_path):
    kb = make_kb(tmp_path)
    pdf = make_pdf([
        "Paris is the capital of France and sits on the Seine.",
        "Berlin is the capital of Germany.",
    ])
    rec = kb.add(filename="capitals.pdf", content_type="application/pdf", data=pdf)
    assert rec.status == "complete"
    assert rec.media_type == "document"
    assert rec.num_chunks == 2
    hits = kb.query("capital of France", k=3)
    assert hits[0]["chunk_text"].startswith("Paris")
    assert hits[0]["metadata"]["page"] == 1
    # the German page carries page 2
    de = [h for h in kb.query("Germany Berlin", k=3) if "Berlin" in h["chunk_text"]]
    assert de and de[0]["metadata"]["page"] == 2


def test_docx_ingest(tmp_path):
    kb = make_kb(tmp_path)
    docx_bytes = make_docx([
        "The mitochondria is the powerhouse of the cell.",
        "Chlorophyll makes plants green.",
    ])
    rec = kb.add(
        filename="bio.docx",
        content_type=("application/vnd.openxmlformats-officedocument"
                      ".wordprocessingml.document"),
        data=docx_bytes,
    )
    assert rec.status == "complete" and rec.media_type == "document"
    assert rec.num_chunks >= 1
    assert "powerhouse" in kb.query("powerhouse of the cell", k=1)[0]["chunk_text"]


def test_txt_ingest_media_type_text(tmp_path):
    kb = make_kb(tmp_path)
    rec = kb.add(filename="n.txt", content_type="text/plain",
                 data=b"The capital of France is Paris.")
    assert rec.media_type == "text" and rec.num_chunks == 1


# ===========================================================================
# Image ingestion -- caption indexed, original resolvable to pixels
# ===========================================================================


def test_image_ingest_captions_and_resolves_to_original(tmp_path):
    kb = make_kb(tmp_path)
    rec = kb.add(filename="circle.png", content_type="image/png", data=make_png())
    assert rec.status == "complete"
    assert rec.media_type == "image"
    assert rec.num_chunks == 1
    # the caption (mock) is indexed; the hit is an image
    hits = kb.query("image received", k=1)
    assert hits and hits[0]["media_type"] == "image"
    # resolve_media points the hit at the stored ORIGINAL image (the pixels)
    resolved = kb.resolve_media(hits)
    media_path = resolved[0]["media_path"]
    assert Path(media_path).is_file()
    assert Path(media_path).read_bytes() == make_png()


# ===========================================================================
# Video ingestion -- keyframes captioned + transcript, both with timecodes
# ===========================================================================


def test_video_ingest_keyframes_and_transcript(tmp_path):
    kb = make_kb(tmp_path)
    rec = kb.add(filename="clip.mp4", content_type="video/mp4", data=make_fake_mp4())
    assert rec.status == "complete"
    assert rec.media_type == "video"

    all_hits = kb.query("keyframe transcript segment", k=50)
    keyframes = [h for h in all_hits if h["media_type"] == "video_keyframe"]
    segments = [h for h in all_hits if h["media_type"] == "audio_segment"]
    assert keyframes, "expected at least one captioned keyframe"
    assert segments, "expected at least one transcript segment"

    # keyframes carry a timecode and a stored frame image
    kf = keyframes[0]
    assert "timecode" in kf["metadata"] and "frame_path" in kf["metadata"]
    # transcript segments carry {start, end} timecodes
    seg = segments[0]
    assert "start" in seg["metadata"] and "end" in seg["metadata"]

    # resolve_media hands back the actual keyframe pixels for a keyframe hit
    resolved = kb.resolve_media(keyframes)
    frame_path = resolved[0]["media_path"]
    assert Path(frame_path).is_file()
    from PIL import Image

    with Image.open(frame_path) as img:
        assert img.format == "JPEG"


def test_video_delete_removes_keyframes_and_chunks(tmp_path):
    kb = make_kb(tmp_path)
    rec = kb.add(filename="clip.mp4", content_type="video/mp4", data=make_fake_mp4())
    doc_dir = kb.originals_dir / rec.doc_id
    assert (doc_dir / "keyframes").is_dir()
    assert kb.delete(rec.doc_id) is True
    assert not doc_dir.exists()
    assert kb.query("keyframe", k=10) == [] or all(
        h["doc_id"] != rec.doc_id for h in kb.query("keyframe", k=10)
    )
    assert ingest.get_progress().get(rec.doc_id) is None


# ===========================================================================
# Audio ingestion -- timestamped transcript segments
# ===========================================================================


def test_audio_ingest_timestamped_segments(tmp_path):
    kb = make_kb(tmp_path)
    rec = kb.add(filename="tone.wav", content_type="audio/wav",
                 data=make_wav(seconds=10.0))
    assert rec.status == "complete" and rec.media_type == "audio"
    hits = kb.query("transcript segment", k=5)
    seg = [h for h in hits if h["media_type"] == "audio_segment"]
    assert seg
    assert seg[0]["metadata"]["end"] >= seg[0]["metadata"]["start"]


# ===========================================================================
# resolve_media -- non-visual hits pass through untouched
# ===========================================================================


def test_resolve_media_passes_through_text_hits(tmp_path):
    kb = make_kb(tmp_path)
    kb.add(filename="n.txt", content_type="text/plain",
           data=b"The capital of France is Paris.")
    hits = kb.query("capital of France", k=1)
    resolved = kb.resolve_media(hits)
    assert "media_path" not in resolved[0]  # text has no pixels


# ===========================================================================
# Model Manager -- ingestion drives whisper + VLM through it
# ===========================================================================


@pytest.mark.parametrize("action", ["delete", "clear"])
def test_video_deleted_mid_ingest_recreates_no_keyframe_folder(tmp_path, monkeypatch, action):
    """KI-030: the video ingestor used mkdir(parents=True) for its keyframes,
    so a delete/clear during keyframe extraction recreated
    originals/<doc_id>/keyframes and the late chunks were indexed anyway."""
    import threading

    started, release = threading.Event(), threading.Event()
    real_extract = ingest.extract_keyframes

    def gated_extract(path, *args, **kwargs):
        frames = real_extract(path, *args, **kwargs)
        started.set()
        assert release.wait(10), "test never released the ingest"
        return frames

    monkeypatch.setattr(ingest, "extract_keyframes", gated_extract)
    kb = make_kb(tmp_path)
    rec = kb.stage_upload(filename="clip.mp4", content_type="video/mp4",
                          data=make_fake_mp4())
    worker = threading.Thread(target=kb.run_ingest, args=(rec.doc_id,))
    worker.start()
    try:
        assert started.wait(10), "keyframe extraction never started"
        if action == "delete":
            assert kb.delete(rec.doc_id) is True
        else:
            assert kb.clear() == 1
    finally:
        release.set()
    worker.join(20)
    assert not worker.is_alive()
    assert not (kb.originals_dir / rec.doc_id).exists()
    assert kb.retriever.chunk_count(rec.doc_id) == 0
    assert kb.list_docs() == []


def test_video_ingest_acquires_vlm_and_whisper_via_manager(tmp_path):
    kb = make_kb(tmp_path)
    manager = model_manager.get_manager()
    kb.add(filename="clip.mp4", content_type="video/mp4", data=make_fake_mp4())
    status = manager.status()
    # both the VLM (captions) and whisper (transcript) resident under the
    # shared KB ingest product id -- co-resident, not one-at-a-time swapped
    assert status["active_product"] == config.KB_INGEST_PRODUCT_ID
    assert config.KB_VLM_KEY in status["loaded_models"]
    assert config.KB_STT_KEY in status["loaded_models"]


def test_audio_ingest_acquires_whisper_via_manager(tmp_path):
    kb = make_kb(tmp_path)
    manager = model_manager.get_manager()
    kb.add(filename="a.wav", content_type="audio/wav", data=make_wav(2.0))
    status = manager.status()
    assert config.KB_STT_KEY in status["loaded_models"]


# ===========================================================================
# Async route: POST /api/kb/add returns queued; status polls to complete
# ===========================================================================


def test_route_async_ingest_reports_progress_to_complete(kb_store):
    from backend.main import app

    with TestClient(app) as client:
        r = client.post("/api/kb/add", files={
            "file": ("clip.mp4", make_fake_mp4(), "video/mp4"),
        })
        assert r.status_code == 200
        assert r.json()["status"] == "queued"
        doc = r.json()["document"]
        assert doc["media_type"] == "video"
        assert doc["status"] == "queued"
        doc_id = doc["doc_id"]

        # status endpoint reports processing then complete
        assert wait_ingest(client, doc_id) == "complete"
        final = client.get(f"/api/kb/status/{doc_id}").json()
        assert final["progress"] == 1.0
        assert final["num_chunks"] > 0

        # the finished doc shows complete + a real chunk count in the list
        docs = client.get("/api/kb/list").json()["documents"]
        assert docs[0]["status"] == "complete"
        assert docs[0]["num_chunks"] > 0


def test_ingest_models_follow_the_service_idle_rule(kb_store, monkeypatch):
    # KI-142: ingestion acquired the VLM (and whisper) under 'knowledge_base'
    # but never registered with the idle policy, so neither the 5-minute
    # window nor leaving the KB page unloaded them.
    from backend import idle_policy
    from backend.main import app

    policy = idle_policy.get_policy()
    policy.clear()
    now = [1000.0]
    monkeypatch.setattr(policy, "_clock", lambda: now[0])
    manager = model_manager.get_manager()
    product = config.KB_INGEST_PRODUCT_ID
    with TestClient(app) as client:
        for name, ct, data in (("pic.png", "image/png", make_png()),
                               ("clip.mp4", "video/mp4", make_fake_mp4())):
            r = client.post("/api/kb/add", files={"file": (name, data, ct)})
            assert wait_ingest(client, r.json()["document"]["doc_id"]) == "complete"
        assert set(manager.status()["loaded_models"]) == {config.KB_VLM_KEY, config.KB_STT_KEY}
        assert not policy.is_busy(product)
        assert policy.seconds_until_unload(product) == pytest.approx(policy.service_idle_s)

        now[0] += policy.service_idle_s - 1
        assert policy.sweep() == []
        now[0] += 2
        assert policy.sweep() == [product]
        assert manager.status()["loaded_models"] == []

        # Leaving the KB page with nothing processing unloads at once.
        r = client.post("/api/kb/add", files={"file": ("pic2.png", make_png(), "image/png")})
        assert wait_ingest(client, r.json()["document"]["doc_id"]) == "complete"
        assert manager.status()["loaded_models"] == [config.KB_VLM_KEY]
        client.post("/api/session/wipe", json={"product_id": "knowledge_base"})
        assert manager.status()["loaded_models"] == []
    policy.clear()


def test_route_status_unknown_doc_returns_404(kb_store):
    from backend.main import app

    with TestClient(app) as client:
        assert client.get("/api/kb/status/nope").status_code == 404


def test_route_each_media_type_ingests(kb_store):
    from backend.main import app

    samples = [
        ("doc.pdf", "application/pdf",
         make_pdf(["Paris is the capital of France."]), "document"),
        ("pic.png", "image/png", make_png(), "image"),
        ("clip.mp4", "video/mp4", make_fake_mp4(), "video"),
        ("tone.wav", "audio/wav", make_wav(4.0), "audio"),
    ]
    with TestClient(app) as client:
        for name, ct, data, expected_media in samples:
            r = client.post("/api/kb/add", files={"file": (name, data, ct)})
            assert r.status_code == 200, (name, r.text)
            doc_id = r.json()["document"]["doc_id"]
            assert r.json()["document"]["media_type"] == expected_media
            assert wait_ingest(client, doc_id) == "complete", name
        # all four are indexed and listed complete
        docs = client.get("/api/kb/list").json()["documents"]
        assert len(docs) == 4
        assert all(d["status"] == "complete" for d in docs)


# ===========================================================================
# Ephemeral: the progress registry is wiped with the store
# ===========================================================================


def test_lifecycle_wipe_clears_progress(kb_store):
    from backend.knowledge_base import lifecycle

    ingest.get_progress().start("ghost", filename="x.mp4", media_type="video")
    assert ingest.get_progress().get("ghost") is not None
    lifecycle.wipe_store(kb_store, reason="test")
    assert ingest.get_progress().get("ghost") is None


# ===========================================================================
# Error path: a corrupt document is marked error, not crashed
# ===========================================================================


@pytest.mark.parametrize("name,ctype,ext", [
    ("отчёт.pdf", "application/pdf", ".pdf"),
    ("日本語.txt", "text/plain", ".txt"),
])
def test_non_latin_filename_keeps_its_extension_and_ingests(tmp_path, name, ctype, ext):
    """KI-031: a name written entirely in a non-Latin script used to lose its
    extension when sanitized (`отчёт.pdf` -> `pdf`), so the upload was accepted
    and then ingest always failed."""
    kb = make_kb(tmp_path)
    text = "Paris is the capital of France and sits on the Seine."
    data = make_pdf([text]) if ext == ".pdf" else text.encode("utf-8")
    rec = kb.add(filename=name, content_type=ctype, data=data)
    assert rec.status == "complete", kb.status(rec.doc_id)
    assert rec.num_chunks >= 1
    assert rec.filename.endswith(ext) and len(rec.filename) > len(ext)
    assert rec.original_filename == name
    assert (kb.store_dir / rec.stored_path).is_file()
    hits = kb.query("capital of France", k=1)
    assert hits and hits[0]["doc_id"] == rec.doc_id


def test_corrupt_pdf_marks_error(tmp_path):
    kb = make_kb(tmp_path)
    rec = kb.add(filename="broken.pdf", content_type="application/pdf",
                 data=b"%PDF-1.4 not really a pdf")
    assert rec.status == "error"
    status = kb.status(rec.doc_id)
    assert status["state"] == "error" and status["error"]


def test_a_stuck_ffmpeg_does_not_hold_an_ingest_forever(tmp_path, monkeypatch):
    # KI-006: no time limit on ffprobe or on any keyframe.
    folder = tmp_path / "bin"
    folder.mkdir()
    (folder / "ffmpeg").write_text("#!/bin/sh\nexec sleep 20\n")
    (folder / "ffprobe").write_text("#!/bin/sh\nexec sleep 20\n")
    for exe in folder.iterdir():
        exe.chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(config, "FFMPEG_FRAME_TIMEOUT_S", 0.3, raising=False)
    start = time.monotonic()
    assert ingest._extract_keyframes_ffmpeg(tmp_path / "clip.mp4", 1.0, 8, None) is None
    assert time.monotonic() - start < 10
