"""A session wipe cancels the product's running jobs (KI-002).

The owner's rule (2026-12-12): on a session wipe, cancel any running job of
that product at once, free the GPU and discard everything it produced. These
tests drive the shared machinery (`backend/job_context.py`) through the real
product runners, the session store, the Model Manager, the ComfyUI driver and
the HTTP routes, in mock mode.
"""

from __future__ import annotations

import json
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import (
    comfy_driver, config, idle_policy, job_context, model_manager, resource_monitor, session,
)
from backend.main import app
from backend.products.atelier.wedding import jobs as wedding_jobs
from backend.products.image_studio import jobs as image_jobs


@pytest.fixture()
def store(monkeypatch, tmp_path):
    """The app's session store on a throwaway temp root, with the Model
    Manager and the idle policy reset around each test."""
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    live = session.get_store()
    monkeypatch.setattr(live, "tmp_root", tmp_path / "session_tmp")
    monkeypatch.setattr(config, "SESSION_TMP_DIR", tmp_path / "comfy_root")
    monkeypatch.setattr(comfy_driver, "_app_files", comfy_driver._AppFiles())
    manager = model_manager.get_manager()
    policy = idle_policy.get_policy()
    manager.release_all()
    policy.clear()
    live.wipe_all()
    yield live
    manager.release_all()
    policy.clear()
    live.wipe_all()


def _start_blocked_job(store, after_release):
    """An Image Studio job that writes a partial result into its session,
    signals, waits for the test, then runs `after_release(folder)`."""
    job = image_jobs.new_job("generate")
    started, release = threading.Event(), threading.Event()

    def worker():
        folder = store.temp_dir("image_studio")
        (folder / "partial.png").write_bytes(b"x")
        started.set()
        release.wait(5)
        after_release(folder)

    image_jobs.run_in_thread(job, worker)
    assert started.wait(5)
    return job, release


def test_a_wipe_cancels_the_running_job_and_its_late_writes_never_land(store):
    seen = {}

    def late(folder):
        try:
            store.record_result("image_studio", "late", "result")
        except job_context.JobCancelledError:
            seen["store_refused"] = True
            # A write straight into the folder it captured before the wipe:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "late.png").write_bytes(b"x")
            raise

    job, release = _start_blocked_job(store, late)
    store.wipe("image_studio")
    assert job.to_public()["status"] == "cancelled"  # at once, not when the thread notices
    release.set()
    assert image_jobs.join(job.id, 5)
    assert seen == {"store_refused": True}
    assert not store.has_session("image_studio")
    assert not (store.tmp_root / "image_studio").exists()  # what it left went with it
    assert job.to_public()["status"] == "cancelled"
    assert job_context.open_tickets("image_studio") == []


def test_a_session_started_after_the_wipe_keeps_its_files(store):
    def late(folder):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "late.png").write_bytes(b"x")
        job_context.check_cancelled()

    job, release = _start_blocked_job(store, late)
    store.wipe("image_studio")
    new_upload = store.save_upload("image_studio", "new.png", b"y")  # the user came back
    release.set()
    assert image_jobs.join(job.id, 5)
    assert new_upload.read_bytes() == b"y"


def test_a_wipe_leaves_other_products_jobs_and_an_overnight_training_alone(store):
    other = job_context.open_ticket("text_hub", job_id="t1")
    training = job_context.open_ticket("image_studio", job_id="train", cancel_on_wipe=False)
    try:
        store.wipe("image_studio")
        assert not other.is_cancelled and not training.is_cancelled
        store.wipe_all()
        assert other.is_cancelled and not training.is_cancelled
    finally:
        job_context.close_ticket(other)
        job_context.close_ticket(training)


def test_the_training_route_opts_out_of_the_wipe(store, monkeypatch, tmp_path):
    # An overnight LoRA training goes on after the page closes (Task 2.7).
    from backend.products.image_studio import service as image_service
    from backend.products.image_studio import subject_train

    monkeypatch.setattr(config, "IMAGE_STUDIO_LORAS_DIR", tmp_path / "loras")
    monkeypatch.setattr(config, "IMAGE_STUDIO_TRAIN_RUNS_DIR", tmp_path / "training_runs")
    with subject_train._runs_lock:
        subject_train._runs.clear()
    seen = {}
    real_run = image_jobs.run_in_thread

    def spy(job, worker, **kwargs):
        seen[job.mode] = kwargs.get("cancel_on_wipe", True)
        return real_run(job, worker, **kwargs)

    monkeypatch.setattr(image_service.jobs, "run_in_thread", spy)
    client = TestClient(app)
    images = [_png_data_url(c) for c in ("red", "green", "blue")]
    response = client.post("/api/image_studio/subject/train", json={
        "kind": "person", "name": "Marco", "trigger_word": "mrc0person",
        "images": images, "captions": ["mrc0person, a photo"] * 3,
    })
    assert response.status_code == 200, response.text
    job_id = response.json()["id"]
    try:
        store.wipe("image_studio")  # leaving the page mid-training
        assert image_jobs.join(job_id, 30)
        assert seen == {"subject_train": False}
        assert subject_train.get_training_job(job_id).to_public()["status"] == "complete"
    finally:
        subject_train.cancel_training(reason="test teardown")
        with subject_train._runs_lock:
            subject_train._runs.clear()


def test_a_cancelled_job_loads_no_model(store):
    manager = model_manager.get_manager()
    ticket = job_context.open_ticket("image_studio")
    with job_context.bound(ticket):
        job_context.cancel_product("image_studio")
        with pytest.raises(job_context.JobCancelledError):
            manager.acquire("image_studio", ["image_primary"])
    assert manager.status()["loaded_models"] == []


def test_a_wipe_stops_a_comfyui_run_at_its_next_step(store, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "COMFY_MOCK_STEPS", 200)
    monkeypatch.setattr(config, "COMFY_MOCK_STEP_DELAY_S", 0.02)
    src = tmp_path / "photo.png"
    Image.new("RGB", (16, 16), "red").save(src)
    wf = {
        "1": {"class_type": "LoadImage", "inputs": {"image": ""}, "_meta": {"title": "In"}},
        "2": {"class_type": "SaveImage",
              "inputs": {"filename_prefix": "offline_ai_test", "images": ["1", 0]}},
    }
    job = image_jobs.new_job("generate")
    first_step, outcome = threading.Event(), {}
    out = tmp_path / "out"

    def worker():
        try:
            comfy_driver.run_workflow(
                wf, input_images={"title:In": src}, client=comfy_driver.MockComfyClient(),
                save_dir=out, on_progress=lambda event: first_step.set(),
            )
        except job_context.JobCancelledError:
            outcome["stopped"] = True
            raise

    began = time.monotonic()
    image_jobs.run_in_thread(job, worker)
    assert first_step.wait(5)
    store.wipe("image_studio")
    assert image_jobs.join(job.id, 5)
    assert outcome == {"stopped": True}
    assert time.monotonic() - began < 200 * 0.02  # it did not sit out all 200 steps
    assert not out.exists() or not any(out.iterdir())  # no result saved
    dirs = comfy_driver.comfy_file_dirs()
    assert not any(dirs["input"].iterdir())  # its upload left ComfyUI's input/ (KI-003)


def test_leaving_the_page_mid_job_cancels_it_and_unloads_its_model(store, monkeypatch):
    monkeypatch.setattr(config, "COMFY_MOCK_STEPS", 200)
    monkeypatch.setattr(config, "COMFY_MOCK_STEP_DELAY_S", 0.02)
    client = TestClient(app)
    response = client.post("/api/image_studio/generate", json={"prompt": "a red fox"})
    assert response.status_code == 200, response.text
    job_id = response.json()["id"]
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if model_manager.get_manager().status()["loaded_models"]:
            break
        time.sleep(0.01)
    assert model_manager.get_manager().status()["loaded_models"] == ["image_primary"]
    began = time.monotonic()
    client.post("/api/session/wipe", json={"product_id": "image_studio"})
    assert image_jobs.join(job_id, 5)
    assert time.monotonic() - began < 2  # stopped at its next step, not after 4 s of steps
    assert client.get(f"/api/image_studio/job/{job_id}").status_code == 404
    assert client.get("/api/models/status").json()["loaded_models"] == []
    assert not (store.tmp_root / "image_studio").exists()


def test_switching_atelier_modules_cancels_the_old_modules_job_before_the_unload(store, monkeypatch):
    policy = idle_policy.get_policy()
    real_left = policy.product_left
    order = []

    def spy(product_id):
        order.append(("product_left", product_id))
        return real_left(product_id)

    monkeypatch.setattr(policy, "product_left", spy)
    job = wedding_jobs.new_job("plan")
    started, release, outcome = threading.Event(), threading.Event(), {}

    def worker():
        started.set()
        release.wait(5)
        try:
            model_manager.get_manager().acquire(config.WEDDING_PRODUCT_ID, ["vlm"])
        except job_context.JobCancelledError:
            outcome["load_refused"] = True
            raise

    client = TestClient(app)
    assert client.post("/api/atelier/switch", json={"to_module": "wedding"}).status_code == 200
    wedding_jobs.run_in_thread(job, worker)
    assert started.wait(5)
    ticket = job_context.open_tickets(config.WEDDING_PRODUCT_ID)[0]
    real_cancel = job_context.cancel_product

    def cancel_spy(product_id):
        order.append(("cancel", product_id))
        return real_cancel(product_id)

    monkeypatch.setattr(job_context, "cancel_product", cancel_spy)
    assert client.post(
        "/api/atelier/switch", json={"from_module": "wedding", "to_module": "brand_designer"}).status_code == 200
    assert ticket.is_cancelled
    assert order.index(("cancel", config.WEDDING_PRODUCT_ID)) < order.index(
        ("product_left", config.WEDDING_PRODUCT_ID))
    release.set()
    assert wedding_jobs.join(job.id, 5)
    assert outcome == {"load_refused": True}
    assert "vlm" not in model_manager.get_manager().status()["loaded_models"]
    assert job.to_public()["status"] == "error"


class _EndlessProgressWS:
    """ComfyUI's WebSocket for a run that never ends: one progress frame for
    `prompt_id` every 20 ms."""

    def __init__(self, prompt_id):
        self.prompt_id = prompt_id
        self.step = 0
        self.closed = False

    def settimeout(self, value):
        pass

    def recv(self):
        time.sleep(0.02)
        self.step += 1
        return json.dumps({"type": "progress", "data": {
            "value": self.step, "max": 100_000, "prompt_id": self.prompt_id, "node": "3"}})

    def close(self):
        self.closed = True


def _real_client(handler, ws=None):
    return comfy_driver.ComfyClient(
        "http://comfy.test:8188", client_id="cid",
        http_transport=httpx.MockTransport(handler), ws_factory=lambda url: ws,
    )


def test_a_wipe_interrupts_the_real_comfyui_prompt_its_job_was_waiting_on(store):
    calls = []

    def handler(request):
        body = json.loads(request.content) if request.content else None
        calls.append((request.method, request.url.path, body))
        if request.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "p1", "node_errors": {}})
        if request.url.path == "/queue" and request.method == "GET":
            return httpx.Response(200, json={
                "queue_running": [[0, "p1", {}, {}, []]], "queue_pending": []})
        return httpx.Response(200, json={})

    ws = _EndlessProgressWS("p1")
    client = _real_client(handler, ws)
    wf = {
        "1": {"class_type": "EmptyImage", "inputs": {"width": 64, "height": 64}},
        "2": {"class_type": "SaveImage",
              "inputs": {"filename_prefix": "offline_ai_test", "images": ["1", 0]}},
    }
    job = image_jobs.new_job("generate")
    first_step, outcome = threading.Event(), {}

    def worker():
        try:
            client.execute_workflow(wf, on_event=lambda event: first_step.set())
        except job_context.JobCancelledError:
            outcome["stopped"] = True
            raise

    image_jobs.run_in_thread(job, worker)
    assert first_step.wait(5)
    store.wipe("image_studio")
    assert image_jobs.join(job.id, 5)
    assert outcome == {"stopped": True}
    assert ws.closed
    assert ("POST", "/queue", {"delete": ["p1"]}) in calls  # off the queue if still waiting
    assert ("POST", "/interrupt", None) in calls  # and stopped, since it is the one running
    assert not any(path.startswith("/history") or path == "/view" for _, path, _ in calls)


def test_the_interrupt_leaves_another_running_prompt_alone_and_never_raises():
    calls = []

    def handler(request):
        calls.append((request.method, request.url.path))
        if request.method == "GET":
            return httpx.Response(200, json={"queue_running": [[0, "someone-else", {}, {}, []]]})
        return httpx.Response(200, json={})

    _real_client(handler).interrupt("p1")
    assert calls == [("POST", "/queue"), ("GET", "/queue")]  # no /interrupt

    def down(request):
        raise httpx.ConnectError("refused")

    _real_client(down).interrupt("p1")  # ComfyUI gone: logged, not raised


def _png_data_url(colour: str) -> str:
    import base64
    import io

    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), colour).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
