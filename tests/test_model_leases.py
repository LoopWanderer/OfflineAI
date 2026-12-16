"""A running job's models can't be unloaded under it (KI-001).

The owner's rule (2026-12-12): refuse a request that would evict a model a
running job holds, at once, with a clear busy message naming what is running.
No queueing, and the running job is not cancelled.
"""

from __future__ import annotations

import threading

import pytest
from fastapi.testclient import TestClient

from backend import config, idle_policy, job_context, model_manager, resource_monitor, session
from backend.main import app
from backend.products.audio_studio import jobs as audio_jobs


@pytest.fixture()
def manager(monkeypatch, tmp_path):
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    store = session.get_store()
    monkeypatch.setattr(store, "tmp_root", tmp_path / "session_tmp")
    live = model_manager.get_manager()
    policy = idle_policy.get_policy()
    live.release_all()
    policy.clear()
    yield live
    live.release_all()
    policy.clear()
    store.wipe_all()


def _hold(manager, product_id, keys, label):
    """A running job of `product_id` that loaded `keys` and keeps them until
    the returned event is set."""
    started, done = threading.Event(), threading.Event()
    ticket = job_context.open_ticket(product_id, job_id=label, label=label)

    def worker():
        with job_context.bound(ticket):
            manager.acquire(product_id, keys)
            started.set()
            done.wait(10)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    assert started.wait(5)
    return ticket, done, thread


def test_another_products_request_is_refused_while_a_job_uses_the_models(manager):
    ticket, done, thread = _hold(manager, "audio_studio", ["music"], "the Audio Studio music generation")
    try:
        with pytest.raises(model_manager.ModelBusyError) as refused:
            manager.acquire("image_studio", ["image_primary"])
        # B8 (the owner, 2026-12-15): plain, with no internal names.
        assert str(refused.value) == (
            "Busy: the Audio Studio music generation is still running. "
            "Try again when it finishes.")
        assert manager.status()["loaded_models"] == ["music"]  # nothing was unloaded
        assert manager.in_use() == {"the Audio Studio music generation": ["music"]}
    finally:
        done.set()
        thread.join(5)
    manager.acquire("image_studio", ["image_primary"])  # free again once the job ended
    assert manager.status()["loaded_models"] == ["image_primary"]


def test_the_internal_detail_of_a_refusal_goes_to_the_log_only(manager, caplog):
    """B8 (the owner, 2026-12-15): the user's message has no model keys, product ids
    or what the load would unload; the log has them all."""
    ticket, done, thread = _hold(manager, "audio_studio", ["music"], "the Audio Studio music generation")
    try:
        with caplog.at_level("INFO", logger="offline_ai.model_manager"):
            with pytest.raises(model_manager.ModelBusyError) as refused:
                manager.acquire("image_studio", ["image_primary"])
        message = str(refused.value)
        for internal in ("image_studio", "image_primary", "audio_studio", "['music']", "unload"):
            assert internal not in message
        logged = " ".join(r.getMessage() for r in caplog.records if "refused" in r.getMessage())
        for internal in ("loading for 'image_studio'", "'audio_studio' job", "['music']", "unload"):
            assert internal in logged
    finally:
        done.set()
        thread.join(5)


def test_a_same_product_swap_or_clearing_the_gpu_is_refused_too(manager):
    ticket, done, thread = _hold(manager, "audio_studio", ["music"], "the Audio Studio music generation")
    try:
        with pytest.raises(model_manager.ModelBusyError):
            manager.unload_product("audio_studio")  # e.g. Transcribe's swap to whisper
        with pytest.raises(model_manager.ModelBusyError):
            manager.release_all(unless_busy=True)  # e.g. a Video Studio mode clearing the GPU
        assert manager.status()["loaded_models"] == ["music"]
    finally:
        done.set()
        thread.join(5)


def test_a_job_may_still_swap_its_own_models(manager):
    ticket = job_context.open_ticket("audio_studio", job_id="own", label="the Audio Studio music generation")
    with job_context.bound(ticket):
        manager.acquire("audio_studio", ["music"])
        assert manager.unload_product("audio_studio") is True  # its own swap
        manager.acquire("audio_studio", ["stt"])
        assert manager.in_use() == {"the Audio Studio music generation": ["music", "stt"]}
    assert manager.in_use() == {}  # released when the job ended


def test_the_release_vram_button_still_frees_everything(manager):
    ticket, done, thread = _hold(manager, "audio_studio", ["music"], "the Audio Studio music generation")
    try:
        manager.release_all()  # the panic button
        assert manager.status()["loaded_models"] == []
    finally:
        done.set()
        thread.join(5)


def test_a_cancelled_jobs_lease_no_longer_counts(manager):
    ticket, done, thread = _hold(manager, "audio_studio", ["music"], "the Audio Studio music generation")
    try:
        job_context.cancel_product("audio_studio")  # a session wipe
        manager.acquire("image_studio", ["image_primary"])
        assert manager.status()["loaded_models"] == ["image_primary"]
    finally:
        done.set()
        thread.join(5)


def test_a_job_leases_what_its_request_loaded_before_it_started(manager):
    manager.acquire("audio_studio", ["music"])  # the request handler's acquire
    job = audio_jobs.new_job("music")
    release = threading.Event()
    audio_jobs.run_in_thread(job, lambda: release.wait(10))
    try:
        with pytest.raises(model_manager.ModelBusyError) as refused:
            manager.acquire("text_hub", ["vlm"])
        assert "the Audio Studio music generation" in str(refused.value)
    finally:
        release.set()
        assert audio_jobs.join(job.id, 5)
    assert manager.in_use() == {}


def test_the_busy_refusal_reaches_the_user_as_a_readable_503(manager):
    manager.acquire("audio_studio", ["music"])
    job = audio_jobs.new_job("music")
    release = threading.Event()
    audio_jobs.run_in_thread(job, lambda: release.wait(10))
    try:
        client = TestClient(app)
        response = client.post("/api/dev/submit", json={
            "product_id": "text_hub", "style": "service", "model_keys": ["vlm"],
        })
        assert response.status_code == 503
        assert response.json()["detail"] == (
            "Busy: the Audio Studio music generation is still running. "
            "Try again when it finishes.")
    finally:
        release.set()
        assert audio_jobs.join(job.id, 5)


def test_the_idle_sweeper_keeps_models_a_job_still_uses(manager):
    ticket, done, thread = _hold(manager, "audio_studio", ["music"], "the Audio Studio music generation")
    clock = [1000.0]
    policy = idle_policy.IdlePolicy(manager, clock=lambda: clock[0])
    try:
        policy.register_feature("audio_studio", "music", idle_policy.STYLE_SERVICE)
        policy.touch("audio_studio", feature="music")
        clock[0] += 10_000
        assert policy.sweep() == []  # refused: kept, and looked at again later
        assert manager.status()["loaded_models"] == ["music"]
        assert policy.seconds_until_unload("audio_studio") is not None
    finally:
        done.set()
        thread.join(5)


def test_leaving_a_product_keeps_models_another_job_uses_and_unloads_them_later(manager):
    ticket, done, thread = _hold(manager, "audio_studio", ["music"], "the Audio Studio music generation")
    clock = [1000.0]
    policy = idle_policy.IdlePolicy(manager, clock=lambda: clock[0])
    try:
        policy.register_feature("audio_studio", "music", idle_policy.STYLE_SERVICE)
        policy.touch("audio_studio", feature="music")
        assert policy.product_left("audio_studio") is False  # refused: the job still runs
        assert manager.status()["loaded_models"] == ["music"]
        assert policy.seconds_until_unload("audio_studio") is not None  # still tracked
    finally:
        done.set()
        thread.join(5)
    clock[0] += 10_000
    assert policy.sweep() == ["audio_studio"]  # unloaded once the job ended
    assert manager.status()["loaded_models"] == []


def test_a_knowledge_base_document_holds_only_the_models_it_loaded(manager, tmp_path, monkeypatch):
    from backend.knowledge_base import ingest
    from tests.test_kb_ingest import make_kb, make_png

    started, release = threading.Event(), threading.Event()
    real_caption = ingest.caption_image_bytes

    def gated_caption(*args, **kwargs):
        started.set()
        assert release.wait(10)
        return real_caption(*args, **kwargs)

    monkeypatch.setattr(ingest, "caption_image_bytes", gated_caption)
    kb = make_kb(tmp_path)
    ingest.reset_progress()
    rec = kb.stage_upload(filename="circle.png", content_type="image/png", data=make_png())
    worker = threading.Thread(target=kb.run_ingest, args=(rec.doc_id,), daemon=True)
    worker.start()
    try:
        assert started.wait(10)
        with pytest.raises(model_manager.ModelBusyError) as refused:
            manager.acquire("text_hub", ["vlm"])
        assert str(refused.value).startswith(
            "Busy: the Knowledge Base's document processing is still running.")
    finally:
        release.set()
        worker.join(20)
    assert not worker.is_alive()
    assert kb.get_doc(rec.doc_id).status == "complete"

    # A text document loads no model, so it holds back nothing the image left
    # resident: a chat may take the GPU while it processes.
    text = kb.stage_upload(filename="notes.txt", content_type="text/plain", data=b"plain notes")
    real_held = kb._run_ingest_held
    taken = {}

    def held_then_chat(*args, **kwargs):
        def chat():  # a chat request, on its own thread
            try:
                manager.acquire("text_hub", ["vlm"])
                taken["chat"] = True
            except model_manager.ModelBusyError as exc:
                taken["refused"] = str(exc)

        other = threading.Thread(target=chat)
        other.start()
        other.join(5)
        return real_held(*args, **kwargs)

    monkeypatch.setattr(kb, "_run_ingest_held", held_then_chat)
    kb.run_ingest(text.doc_id)
    assert taken == {"chat": True}
    assert manager.status()["active_product"] == "text_hub"
    ingest.reset_progress()
    ingest.reset_transcriber()


def test_a_job_that_outlives_its_unloaded_model_frees_the_cuda_cache_when_it_ends(manager, monkeypatch):
    """KI-168: Release VRAM during a song unloaded ACE-Step, but the render in
    flight kept the weights until it returned, so the unload's cache clear could
    not free them; after the song the card stayed at 8.3 GB with nothing loaded.
    The job's end now clears the cache for an in-process model it held that was
    unloaded meanwhile -- and only then."""
    clears = []
    monkeypatch.setattr(model_manager, "_clear_cuda_cache", lambda: clears.append(1) or True)
    ticket, done, thread = _hold(manager, "audio_studio", ["music"], "the Audio Studio music generation")
    manager.release_all()  # the panic button, mid-job
    clears.clear()
    done.set()
    thread.join(60)  # it collects garbage first, which takes a while on a busy machine
    assert not thread.is_alive()
    assert clears == [1]

    # A job whose model is still loaded when it ends leaves the cache alone.
    ticket, done, thread = _hold(manager, "audio_studio", ["music"], "the Audio Studio music generation")
    done.set()
    thread.join(5)
    assert clears == [1]
    assert manager.status()["loaded_models"] == ["music"]
