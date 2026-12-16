"""What the app's stop leaves behind: nothing (KI-034, KI-145, KI-101, KI-007).

Documents being indexed are stopped before the Knowledge Base is wiped, files that
vanish during the wipe count as gone, and llama-server ends with the app, or, after
a crash, at the next start. The llama-servers here are stand-in Python processes.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import config, dev_mode, job_context, vlm
from backend.knowledge_base import ingest, kb_service, lifecycle, retrieve
from backend.main import app
from tests.test_kb_ingest import make_png

SLEEPER = [sys.executable, "-c", "import time; time.sleep(120)"]


def _files(root: Path):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


# ---------------------------------------------------------------------------
# KI-034: documents still being indexed at the stop
# ---------------------------------------------------------------------------


@pytest.fixture()
def store(monkeypatch, tmp_path):
    """The app-wide Knowledge Base in a folder of its own."""
    root = tmp_path / "store"
    monkeypatch.setattr(config, "KB_STORE_DIR", root)
    monkeypatch.setattr(config, "KB_INDEX_DIR", root / "index")
    monkeypatch.setattr(config, "KB_ORIGINALS_DIR", root / "originals")
    retrieve.reset()
    kb_service.reset()
    ingest.reset_progress()
    yield root
    retrieve.reset()
    kb_service.reset()
    ingest.reset_progress()


@pytest.fixture()
def gated_caption(monkeypatch):
    """Captioning waits for `go_on`, so a document is held mid-way."""
    class Gate:
        started, go_on, captions = threading.Event(), threading.Event(), []

    real = ingest.caption_image_bytes

    def caption(*args, **kwargs):
        Gate.captions.append(1)
        Gate.started.set()
        assert Gate.go_on.wait(20)
        return real(*args, **kwargs)

    monkeypatch.setattr(ingest, "caption_image_bytes", caption)
    yield Gate
    Gate.go_on.set()


def _upload(client, name):
    reply = client.post("/api/kb/add", files={"file": (name, make_png(), "image/png")})
    assert reply.status_code == 200, reply.text
    return reply.json()["document"]["doc_id"]


def _drain():
    for future in list(kb_service._pending_futures):
        future.result(20)


def test_the_stop_waits_for_the_document_being_indexed(store, gated_caption):
    workers = kb_service.get_ingest_executor()._max_workers
    with TestClient(app) as client:
        for i in range(workers + 2):  # two more than run at once
            _upload(client, f"{i}.png")
        assert gated_caption.started.wait(10)
        # It ends only once the stop is under way.
        stop_begun = threading.Timer(0.5, gated_caption.go_on.set)
        stop_begun.start()
    assert kb_service._pending_futures == set()
    assert _files(store) == []
    assert len(gated_caption.captions) <= workers  # the waiting ones never began
    assert job_context.open_tickets(config.KB_INGEST_PRODUCT_ID) == []


def test_a_document_that_outlasts_the_wait_leaves_nothing_either(store, gated_caption, monkeypatch):
    monkeypatch.setattr(kb_service, "STOP_WAIT_S", 0.2)
    with TestClient(app) as client:
        _upload(client, "slow.png")
        assert gated_caption.started.wait(10)
    assert _files(store) == []  # wiped without waiting for ever
    # What the stuck step might still write goes in the second wipe.
    (store / "originals" / "late").mkdir(parents=True)
    (store / "originals" / "late" / "frame.jpg").write_bytes(b"late")
    gated_caption.go_on.set()
    _drain()
    for _ in range(50):
        if not _files(store):
            break
        time.sleep(0.1)
    assert _files(store) == []


def test_the_second_wipe_never_reaches_into_the_next_start(store, gated_caption, monkeypatch):
    monkeypatch.setattr(kb_service, "STOP_WAIT_S", 0.2)
    with TestClient(app) as client:
        _upload(client, "slow.png")
        assert gated_caption.started.wait(10)
    with TestClient(app) as client:
        (store / "originals" / "new").mkdir(parents=True)
        (store / "originals" / "new" / "kept.txt").write_bytes(b"the next run's")
        gated_caption.go_on.set()
        _drain()
        time.sleep(0.2)
        assert _files(store) == ["originals/new/kept.txt"]
    assert _files(store) == []


# ---------------------------------------------------------------------------
# KI-145, KI-035: the wipe itself
# ---------------------------------------------------------------------------


def test_a_file_that_vanishes_during_the_wipe_counts_as_gone(tmp_path, monkeypatch, caplog):
    index = tmp_path / "store" / "index"
    index.mkdir(parents=True)
    for name in ("kb.faiss.tmp", "kb_meta.json"):
        (index / name).write_bytes(b"x")
    real_unlink = Path.unlink
    renamed = []

    def unlink(self, *args, **kwargs):
        if self.name == "kb.faiss.tmp" and not renamed:
            renamed.append(1)  # the ingest thread renames it just before we get there
            os.replace(self, self.with_name("kb.faiss"))
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    left = lifecycle.wipe_store(tmp_path / "store", reason="test")
    assert renamed and left == []
    assert _files(tmp_path / "store") == []
    assert not [r for r in caplog.records if r.levelname == "ERROR"]


def test_the_wipe_says_what_it_could_not_delete(tmp_path, monkeypatch, caplog):
    originals = tmp_path / "store" / "originals"
    originals.mkdir(parents=True)
    (originals / "open.pdf").write_bytes(b"x")
    (originals / "free.pdf").write_bytes(b"x")
    real_unlink = Path.unlink

    def unlink(self, *args, **kwargs):
        if self.name == "open.pdf":
            raise PermissionError(13, "used by another process", str(self))
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    monkeypatch.setattr(lifecycle, "_DELETE_RETRY_S", 0.0)
    left = lifecycle.wipe_store(tmp_path / "store", reason="test")
    assert originals / "open.pdf" in left
    assert not (originals / "free.pdf").exists()
    assert "open.pdf" in caplog.text and "could not be deleted" in caplog.text


def test_a_short_lock_is_waited_out(tmp_path, monkeypatch):
    folder = tmp_path / "doc"
    folder.mkdir()
    (folder / "busy.mp4").write_bytes(b"x")
    real_unlink, refusals = Path.unlink, []

    def unlink(self, *args, **kwargs):
        if not refusals:
            refusals.append(1)
            raise PermissionError(13, "used by another process", str(self))
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    assert lifecycle.remove_tree(folder) == []
    assert not folder.exists()


# ---------------------------------------------------------------------------
# KI-101, KI-007: llama-server
# ---------------------------------------------------------------------------


def _manager(tmp_path, *, health=lambda url: True, popen=None, port_taken=lambda h, p: False):
    for name in ("llama-server", "backbone.gguf", "mmproj.gguf"):
        (tmp_path / name).write_bytes(b"stand-in")
    return vlm.LlamaServerManager(
        exe=tmp_path / "llama-server", backbone=tmp_path / "backbone.gguf",
        mmproj=tmp_path / "mmproj.gguf", log_path=tmp_path / "llama-server.log",
        popen_factory=popen or (lambda cmd, **kw: subprocess.Popen(SLEEPER, **kw)),
        health_check=health, port_taken=port_taken,
    )


def _end(process):
    if process is not None and process.poll() is None:
        process.kill()
        process.wait(10)


def test_the_apps_stop_ends_llama_server(tmp_path, monkeypatch):
    manager = _manager(tmp_path)
    monkeypatch.setattr(vlm, "_server_manager", manager)
    process = None
    try:
        with TestClient(app):
            manager.start()
            process = manager._process
            assert process.poll() is None
        assert process.poll() is not None
        assert not manager.is_running()
    finally:
        _end(process)


def test_the_stop_kills_a_llama_server_that_ignores_it(tmp_path, monkeypatch):
    stubborn = [sys.executable, "-c",
                "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "print('ready', flush=True); time.sleep(120)"]
    manager = _manager(tmp_path, popen=lambda cmd, **kw: subprocess.Popen(stubborn, **kw))
    monkeypatch.setattr(vlm, "_SHUTDOWN_STOP_S", 0.5)
    monkeypatch.setattr(vlm, "_server_manager", manager)
    manager.start()
    process = manager._process
    try:
        for _ in range(100):
            if b"ready" in (tmp_path / "llama-server.log").read_bytes():
                break
            time.sleep(0.05)
        vlm.shutdown()
        assert process.poll() is not None
    finally:
        _end(process)


def test_the_stop_does_not_wait_for_a_model_still_loading(tmp_path, monkeypatch):
    loading, errors = threading.Event(), []

    def never_ready(url):
        loading.set()
        return False

    manager = _manager(tmp_path, health=never_ready)
    monkeypatch.setattr(vlm, "_server_manager", manager)

    def load():
        try:
            manager.start()
        except vlm.VLMServerStartupError as exc:
            errors.append(str(exc))

    thread = threading.Thread(target=load, daemon=True)
    thread.start()
    assert loading.wait(10)
    process = manager._process
    try:
        begun = time.monotonic()
        vlm.shutdown()
        assert time.monotonic() - begun < 10
        thread.join(10)
        assert process.poll() is not None
        assert errors == ["the app is closing"]
    finally:
        _end(process)


@pytest.fixture()
def orphan(tmp_path):
    """A process with a pid file that says an app which is gone started it."""
    process = subprocess.Popen(SLEEPER)
    pid_file = tmp_path / "llama-server.pid"
    # The spawned interpreter takes a moment to show its own command line.
    for _ in range(100):
        dev_mode.write_pid_file(pid_file, process.pid, SLEEPER)
        if dev_mode.find_recorded_process(pid_file)[0] is not None:
            break
        time.sleep(0.05)
    dead = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"],
                          capture_output=True, text=True, check=True)
    record = json.loads(pid_file.read_text())
    record["app"] = {"pid": int(dead.stdout), "started": 1.0, "cmd": ["the app that crashed"]}
    pid_file.write_text(json.dumps(record))
    yield process, pid_file, record
    _end(process)


def test_the_next_start_stops_what_a_crash_left_running(tmp_path, monkeypatch, orphan):
    process, pid_file, _record = orphan
    monkeypatch.setattr(vlm, "_server_manager", _manager(tmp_path))
    monkeypatch.setattr(config, "component_mode", lambda name: "real" if name == "vlm" else "mock")
    threading.Thread(target=process.wait, daemon=True).start()  # reap it, as init would
    with TestClient(app):
        assert process.poll() is not None
        assert not pid_file.exists()


def test_a_llama_server_another_running_app_started_is_left_alone(tmp_path, orphan):
    process, pid_file, record = orphan
    record["app"] = dev_mode._describe_process(os.getpid())  # that app is alive
    pid_file.write_text(json.dumps(record))
    assert not _manager(tmp_path).stop_orphan()
    assert process.poll() is None and pid_file.exists()


@pytest.mark.parametrize("change", [
    {"cmd": ["/somebody/else/llama-server", "--port", "8080"]},  # the pid is another program's now
    {"started": 12345.0},  # same command line, but not the process the app started
    {"started": None},
])
def test_a_llama_server_the_file_does_not_prove_is_left_alone(tmp_path, orphan, change):
    process, pid_file, record = orphan
    pid_file.write_text(json.dumps({**record, **change}))
    assert not _manager(tmp_path).stop_orphan()
    assert process.poll() is None


def test_someone_elses_llama_server_on_the_port_is_never_used_or_stopped(tmp_path):
    """The health check used to be answered by it, and the app then talked to a
    server it doesn't control."""
    spawned = []
    manager = _manager(tmp_path, popen=lambda *a, **kw: spawned.append(a),
                       port_taken=lambda host, port: True)
    with pytest.raises(vlm.VLMServerStartupError, match="Another program is already using") as caught:
        manager.start()
    assert "OFFLINE_AI_VLM_PORT" in str(caught.value)
    assert spawned == [] and not manager.is_running()


def test_the_real_port_check_sees_a_listener():
    import socket

    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        port = server.getsockname()[1]
        assert vlm._port_taken("127.0.0.1", port)
    assert not vlm._port_taken("127.0.0.1", port)


def test_a_normal_stop_forgets_the_process(tmp_path):
    manager = _manager(tmp_path)
    manager.start()
    process = manager._process
    try:
        assert json.loads(manager.pid_file.read_text())["pid"] == process.pid
        manager.stop(timeout_s=10)
        assert not manager.pid_file.exists()
    finally:
        _end(process)
