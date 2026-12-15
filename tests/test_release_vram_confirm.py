"""Release VRAM asks first while a job runs (the owner's decision B6, 2026-12-15).

"Release VRAM stays the panic button. When any job is running, the page first asks
'A job is running. Stop it and free the GPU?'. Cancel does nothing; OK frees the
GPU as now. With no job running, no question."

The backend part: GET /api/jobs/running says which jobs run (`running_jobs`, their
plain names). The page part (frontend/js/release_vram.js) reads it before it frees;
these tests check its source, and the session's BRINGUP_LOG entry records a run of
the real script in headless Chrome with fetch and confirm stubbed.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import idle_policy, job_context, model_manager, resource_monitor, session
from backend.main import app
from backend.products.audio_studio import jobs as audio_jobs

FRONTEND_JS = Path(__file__).resolve().parents[1] / "frontend" / "js"
QUESTION = "A job is running. Stop it and free the GPU?"


@pytest.fixture()
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    monkeypatch.setattr(session.get_store(), "tmp_root", tmp_path / "session_tmp")
    manager = model_manager.get_manager()
    manager.release_all()
    idle_policy.get_policy().clear()
    yield TestClient(app)
    manager.release_all()
    idle_policy.get_policy().clear()
    session.get_store().wipe_all()


def _running_music_job():
    """A running Audio Studio music job that holds the `music` model until the
    returned event is set."""
    model_manager.get_manager().acquire("audio_studio", ["music"])
    job = audio_jobs.new_job("music")
    release = threading.Event()
    audio_jobs.run_in_thread(job, lambda: release.wait(10))
    return job, release


def test_no_job_is_listed_when_none_runs(client):
    assert client.get("/api/jobs/running").json() == {"running_jobs": []}


def test_a_running_job_is_listed_by_its_plain_name_until_it_ends(client):
    job, release = _running_music_job()
    try:
        assert client.get("/api/jobs/running").json()["running_jobs"] == [
            "the Audio Studio music generation"]
    finally:
        release.set()
        assert audio_jobs.join(job.id, 5)
    assert client.get("/api/jobs/running").json()["running_jobs"] == []


def test_a_job_a_wipe_cancelled_is_not_listed(client):
    started, release = threading.Event(), threading.Event()
    ticket = job_context.open_ticket("video_studio", job_id="j1", label="the Video Studio face swap")

    def worker():
        with job_context.bound(ticket):
            started.set()
            release.wait(10)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    try:
        assert started.wait(5)
        assert job_context.running_job_names() == ["the Video Studio face swap"]
        job_context.cancel_product("video_studio")  # leaving the page
        assert client.get("/api/jobs/running").json()["running_jobs"] == []
    finally:
        release.set()
        thread.join(5)


def test_ok_still_frees_the_gpu_while_a_job_runs(client):
    """OK frees the GPU as before: the button's request is unchanged."""
    job, release = _running_music_job()
    try:
        assert client.post("/api/vram/release").json() == {"status": "ok"}
        assert client.get("/api/models/status").json()["loaded_models"] == []
    finally:
        release.set()
        assert audio_jobs.join(job.id, 5)


def test_the_page_asks_only_while_a_job_runs():
    js = (FRONTEND_JS / "release_vram.js").read_text(encoding="utf-8")
    assert f'"{QUESTION}"' in js
    click = js[js.index("async function onReleaseClick"):js.index("function init()")]
    # It checks for running jobs, asks only when there are some, does nothing on
    # Cancel, and only then frees the GPU.
    ask = click.index("running.length > 0 && !global.confirm(CONFIRM_WHILE_A_JOB_RUNS)")
    assert click.index("await jobsRunning()") < ask < click.index("releaseVram()")
    assert re.search(r"confirm\(CONFIRM_WHILE_A_JOB_RUNS\)\)\s*\{\s*return;", click)
    check = js[js.index("async function jobsRunning"):js.index("async function onReleaseClick")]
    assert "getRunningJobs()" in check and "running_jobs" in check
    api = (FRONTEND_JS / "api.js").read_text(encoding="utf-8")
    assert re.search(r'getRunningJobs\(\)\s*\{\s*return requestJSON\("/api/jobs/running"\);', api)
