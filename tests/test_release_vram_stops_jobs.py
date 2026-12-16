"""Release VRAM stops every running job, on every page (the owner's answer O,
2026-12-15), so nothing loads a model again behind the button's back.

Leaving a page stops that page's jobs (`test_job_cancel.py`); the button stops
all of them, LoRA training and Knowledge Base documents included. The page is
still open, so the job says why it ended.
"""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import (
    comfy_driver, config, idle_policy, job_context, model_manager, resource_monitor, session,
)
from backend.main import app
from backend.products.atelier import design_jobs
from backend.products.atelier.language_teacher import jobs as language_jobs
from backend.products.atelier.wedding import jobs as wedding_jobs
from backend.products.audio_studio import jobs as audio_jobs
from backend.products.image_studio import jobs as image_jobs
from backend.products.text_hub import jobs as text_jobs
from backend.products.video_studio import jobs as video_jobs

client = TestClient(app)
WHY = "Stopped: Release VRAM freed the GPU."
FRONTEND_JS = Path(__file__).resolve().parents[1] / "frontend" / "js"


@pytest.fixture()
def manager(monkeypatch, tmp_path):
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    store = session.get_store()
    monkeypatch.setattr(store, "tmp_root", tmp_path / "session_tmp")
    live = model_manager.get_manager()
    policy = idle_policy.get_policy()
    live.release_all()
    policy.clear()
    store.wipe_all()
    yield live
    live.release_all()
    policy.clear()
    store.wipe_all()


def _release_vram():
    assert client.post("/api/vram/release").json() == {"status": "ok"}


RUNNERS = {  # product: (its job runner, a new job, the model it uses)
    "image_studio": (image_jobs, lambda: image_jobs.new_job("generate"), "image_primary"),
    "audio_studio": (audio_jobs, lambda: audio_jobs.new_job("music"), "music"),
    "video_studio": (video_jobs, lambda: video_jobs.new_job("style"), "image_primary"),
    "text_hub": (text_jobs, lambda: text_jobs.new_job("text_hub", "essay"), "vlm"),
    config.WEDDING_PRODUCT_ID: (wedding_jobs, lambda: wedding_jobs.new_job("plan"), "vlm"),
    config.LANGUAGE_TEACHER_PRODUCT_ID: (language_jobs, lambda: language_jobs.new_job("course"), "vlm"),
    config.BRAND_PRODUCT_ID: (design_jobs, lambda: design_jobs.new_job("brand", "logo"), "image_primary"),
}


@pytest.mark.parametrize("product", RUNNERS)
def test_every_products_job_stops_and_loads_nothing_more(manager, product):
    runner, new_job, model = RUNNERS[product]
    extra = {"product_id": product} if runner is design_jobs else {}
    started, go_on = threading.Event(), threading.Event()
    job = new_job()

    def worker():
        manager.acquire(product, [model])
        started.set()
        go_on.wait(10)
        try:
            manager.acquire(product, [model])  # the next step loads its model again
        except job_context.JobCancelledError as exc:
            job.fail(f"the next step failed: {exc}")  # as many workers do

    runner.run_in_thread(job, worker, **extra)
    assert started.wait(5)
    _release_vram()
    go_on.set()
    assert runner.join(job.id, 5)
    assert manager.status()["loaded_models"] == []
    public = job.to_public()
    assert public["status"] in ("cancelled", "error") and public["error"] == WHY

    after = new_job()
    runner.run_in_thread(after, lambda: manager.acquire(product, [model]), **extra)
    assert runner.join(after.id, 5)
    assert after.to_public()["error"] == "" and manager.status()["loaded_models"] == [model]


def test_a_stopped_job_stays_stopped_and_the_page_keeps_its_other_results(manager):
    store = session.get_store()
    upload = store.save_upload("image_studio", "mine.png", b"x")
    store.record_result("image_studio", "earlier", "a finished picture")
    started, go_on = threading.Event(), threading.Event()
    job = image_jobs.new_job("generate")

    def worker():
        started.set()
        go_on.wait(10)
        job.mark_running(phase="Next step")
        job.complete([])

    image_jobs.run_in_thread(job, worker)
    assert started.wait(5)
    _release_vram()
    assert job.to_public()["status"] == "cancelled"  # at once, not when the thread notices
    go_on.set()
    assert image_jobs.join(job.id, 5)
    assert job.to_public()["status"] == "cancelled" and job.error == WHY
    assert upload.read_bytes() == b"x"  # the page is still open
    assert store.get_result("image_studio", "earlier") == "a finished picture"


def test_a_job_whose_model_is_still_loading_does_not_start(manager, monkeypatch):
    """Most requests load their model first and start their job then: the button waits
    for that load, and the job must not follow it."""
    loading, go_on, real = threading.Event(), threading.Event(), manager._load_locked

    def slow(key):
        loading.set()
        go_on.wait(10)
        real(key)

    monkeypatch.setattr(manager, "_load_locked", slow)
    answers = {}
    body = {"topic": "Why lighthouses have stripes"}
    request = threading.Thread(target=lambda: answers.update(essay=client.post("/api/text_hub/essay", json=body)))
    request.start()
    assert loading.wait(5)
    button = threading.Thread(target=_release_vram)
    button.start()
    time.sleep(0.2)
    go_on.set()
    request.join(10)
    button.join(10)
    assert answers["essay"].status_code == 503 and answers["essay"].json()["detail"] == WHY
    assert manager.status()["loaded_models"] == [] and job_context.open_tickets() == []
    monkeypatch.undo()
    assert client.post("/api/text_hub/essay", json=body).status_code == 200  # the next one starts


def test_multi_view_draws_no_further_angle(manager, monkeypatch):
    from tests.test_virtual_staging import _staged_png

    ordinary, runs = comfy_driver.run_workflow, []

    def run(*args, **kwargs):
        runs.append(1)
        if len(runs) == 2:
            _release_vram()
        return ordinary(*args, **kwargs)

    monkeypatch.setattr(comfy_driver, "run_workflow", run)
    url, body = "/api/image_studio/staging/multiview", {"image": _staged_png(), "angles": 4}
    first = client.post(url, json=body).json()["id"]
    assert image_jobs.join(first, 30)
    job = client.get(f"/api/image_studio/job/{first}").json()
    assert (job["status"], job["error"]) == ("cancelled", WHY)
    assert len(runs) == 2 and manager.status()["loaded_models"] == []

    second = client.post(url, json=body).json()["id"]
    assert image_jobs.join(second, 30)
    assert client.get(f"/api/image_studio/job/{second}").json()["status"] == "complete"


def test_an_overnight_training_stops_with_its_trainer_and_its_photos(manager, monkeypatch, tmp_path):
    from backend.products.image_studio import subject_train
    from tests.test_job_cancel import _png_data_url

    monkeypatch.setattr(config, "IMAGE_STUDIO_LORAS_DIR", tmp_path / "loras")
    monkeypatch.setattr(config, "IMAGE_STUDIO_TRAIN_RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(config, "FLUXGYM_MOCK_STEP_DELAY_S", 0.2)
    with subject_train._runs_lock:
        subject_train._runs.clear()
    response = client.post("/api/image_studio/subject/train", json={
        "kind": "person", "name": "Marco", "trigger_word": "mrc0person",
        "images": [_png_data_url(c) for c in ("red", "green", "blue")],
        "captions": ["mrc0person, a photo"] * 3,
    })
    assert response.status_code == 200, response.text
    run = subject_train.current_run()
    try:
        deadline = time.monotonic() + 10
        while run.proc is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert run.proc is not None
        _release_vram()
        assert run.proc.poll() is not None  # the trainer is gone when the button is done
        assert image_jobs.join(run.job.id, 15)
        public = run.job.to_public()
        assert (public["status"], public["error"]) == ("cancelled", WHY)
        assert not (run.run_dir / "dataset").exists()
        assert manager.exclusive_product() is None
    finally:
        subject_train.cancel_training(reason="test teardown")
        with subject_train._runs_lock:
            subject_train._runs.clear()


def test_knowledge_base_documents_stop_the_waiting_ones_too(manager, monkeypatch, tmp_path):
    from backend.knowledge_base import ingest, kb_service
    from tests.test_kb_ingest import make_kb, make_png

    started, go_on, captions = threading.Event(), threading.Event(), []
    real_caption = ingest.caption_image_bytes

    def gated(*args, **kwargs):
        captions.append(1)
        started.set()
        assert go_on.wait(10)
        return real_caption(*args, **kwargs)

    monkeypatch.setattr(ingest, "caption_image_bytes", gated)
    kb = make_kb(tmp_path)
    ingest.reset_progress()
    workers = kb_service.get_ingest_executor()._max_workers

    def add(name):
        doc_id = kb.stage_upload(filename=name, content_type="image/png", data=make_png()).doc_id
        kb_service.schedule_ingest(kb, doc_id)
        return doc_id

    def finish():
        for future in list(kb_service._pending_futures):
            future.result(20)

    docs = [add(f"{i}.png") for i in range(workers + 2)]  # two more than run at once
    assert started.wait(10)
    _release_vram()
    go_on.set()
    finish()
    assert len(captions) <= workers and manager.status()["loaded_models"] == []
    for doc_id in docs:
        assert ingest.get_progress().get(doc_id).error == WHY
        assert kb.get_doc(doc_id).status != "complete"
    assert job_context.open_tickets() == []

    after = add("after.png")
    finish()
    assert kb.get_doc(after).status == "complete"
    ingest.reset_progress()


def test_every_page_shows_why_its_job_stopped():
    for name in ("image_studio", "audio_studio", "video_upscale", "video_faceswap", "video_style"):
        js = (FRONTEND_JS / f"{name}.js").read_text(encoding="utf-8")
        branch = js[js.index('job.status === "cancelled"'):][:200]
        assert 'job.error || "cancelled"' in branch, name
    js = (FRONTEND_JS / "text_hub.js").read_text(encoding="utf-8")
    for kind in ("novel", "essay"):
        assert re.search(r'"cancelled"\) \{\s+if \(job\.error\) \{\s+showError\("%s", job\.error\)' % kind, js)
