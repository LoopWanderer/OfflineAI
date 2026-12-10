"""Dev mode (backend/dev_mode.py, `./start_offline_ai.sh --dev`): backend
reloads keep ComfyUI warm, open pages refresh themselves, and nothing changes
when dev mode is off."""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import comfy_driver as cd
from backend import config, dev_mode

REPO_ROOT = Path(__file__).resolve().parents[1]


class FakeProc:
    def __init__(self, pid=4242):
        self.pid = pid
        self._poll = None
        self.killed = False
        self.terminated = False

    def poll(self):
        return self._poll

    def terminate(self):
        self.terminated = True
        self._poll = 0

    def kill(self):
        self.killed = True
        self._poll = -9

    def wait(self, timeout=None):
        return self._poll


@pytest.fixture
def comfy_files(tmp_path):
    py, main = tmp_path / "python", tmp_path / "main.py"
    py.write_text("#!fake")
    main.write_text("# fake ComfyUI")
    return py, main


def make_manager(comfy_files, pid_file, spawned):
    py, main = comfy_files

    def popen(cmd, **kwargs):
        proc = FakeProc(pid=5000 + len(spawned))
        spawned.append((cmd, proc))
        return proc

    holder = {}

    def answers_while_our_process_runs(url):
        # Nothing else serves ComfyUI on the port (KI-114): it answers only
        # while the manager's own process (spawned or adopted) runs.
        proc = holder["mgr"]._process
        return proc is not None and proc.poll() is None

    holder["mgr"] = cd.ComfyUIManager(
        python_exe=py, main_script=main, host="127.0.0.1", port=8188,
        popen_factory=popen, health_check=answers_while_our_process_runs, sleep=lambda s: None,
        pid_file=pid_file, log_path=pid_file.parent / "comfy.log",
    )
    return holder["mgr"]


# ---------------------------------------------------------------------------
# Adopting ComfyUI across a reload
# ---------------------------------------------------------------------------


def test_pid_file_names_a_live_process_and_its_command(tmp_path):
    cmd = [sys.executable, "-c", "import time; time.sleep(60)"]
    proc = subprocess.Popen(cmd)
    pid_file = tmp_path / "x.pid"
    try:
        dev_mode.write_pid_file(pid_file, proc.pid, cmd)
        adopted, recorded = dev_mode.find_recorded_process(pid_file)
        assert adopted is not None and adopted.pid == proc.pid and recorded == cmd
        assert adopted.poll() is None
        adopted.terminate()
        adopted.wait(timeout=10)
        proc.wait(timeout=10)
        assert adopted.poll() == 0
    finally:
        if proc.poll() is None:
            proc.kill()


def test_pid_file_for_another_program_is_ignored_and_removed(tmp_path):
    pid_file = tmp_path / "x.pid"
    # Our own pid is alive, but it is not running the recorded command line
    # (the pid was reused by something else): never adopt it.
    dev_mode.write_pid_file(pid_file, os.getpid(), ["/no/such/comfy", "main.py"])
    assert dev_mode.find_recorded_process(pid_file) == (None, [])
    assert not pid_file.exists()
    assert dev_mode.find_recorded_process(tmp_path / "missing.pid") == (None, [])


def test_remove_pid_file_only_when_it_names_that_pid(tmp_path):
    pid_file = tmp_path / "x.pid"
    dev_mode.write_pid_file(pid_file, 111, ["a"])
    dev_mode.remove_pid_file(pid_file, 222)
    assert pid_file.exists()
    dev_mode.remove_pid_file(pid_file, 111)
    assert not pid_file.exists()


def test_spawn_records_the_process_and_stop_forgets_it(comfy_files, tmp_path):
    spawned = []
    mgr = make_manager(comfy_files, tmp_path / "comfy.pid", spawned)
    mgr.start()
    (cmd, proc), = spawned
    assert json.loads((tmp_path / "comfy.pid").read_text()) == {"pid": proc.pid, "cmd": cmd}
    mgr.stop(timeout_s=1)
    assert not (tmp_path / "comfy.pid").exists()


def test_next_worker_adopts_the_running_comfyui(comfy_files, tmp_path, monkeypatch):
    spawned = []
    mgr = make_manager(comfy_files, tmp_path / "comfy.pid", spawned)
    survivor = FakeProc(pid=7777)
    monkeypatch.setattr(dev_mode, "find_recorded_process",
                        lambda path: (survivor, mgr.build_command()))
    mgr.load()
    assert spawned == []  # no cold start
    assert mgr.is_running() and mgr._process is survivor


def test_adoption_wins_over_using_the_comfyui_as_an_outside_one(comfy_files, tmp_path, monkeypatch):
    # The adopted survivor is what answers on the port; it must be adopted (so
    # it is stopped at shutdown), not used as an outside ComfyUI (KI-114).
    spawned = []
    mgr = make_manager(comfy_files, tmp_path / "comfy.pid", spawned)
    mgr._health_check = lambda url: True
    survivor = FakeProc(pid=7777)
    monkeypatch.setattr(dev_mode, "find_recorded_process",
                        lambda path: (survivor, mgr.build_command()))
    mgr.load()
    assert spawned == [] and mgr._process is survivor and not mgr._outside
    mgr.stop(timeout_s=1)
    assert survivor.terminated


def test_comfyui_with_an_old_command_line_is_restarted(comfy_files, tmp_path, monkeypatch):
    spawned = []
    mgr = make_manager(comfy_files, tmp_path / "comfy.pid", spawned)
    stale = FakeProc(pid=7777)
    monkeypatch.setattr(dev_mode, "find_recorded_process",
                        lambda path: (stale, mgr.build_command() + ["--old-flag"]))
    mgr.start()
    assert stale.killed
    assert len(spawned) == 1 and mgr._process is spawned[0][1]


def test_pid_file_is_off_outside_dev_mode(comfy_files, monkeypatch):
    monkeypatch.setattr(config, "DEV_RELOAD", False)
    py, main = comfy_files
    assert cd.ComfyUIManager(python_exe=py, main_script=main).pid_file is None
    monkeypatch.setattr(config, "DEV_RELOAD", True)
    assert cd.ComfyUIManager(python_exe=py, main_script=main).pid_file == config.COMFY_PID_FILE


# ---------------------------------------------------------------------------
# What a reload does at shutdown
# ---------------------------------------------------------------------------


def _run_lifespan(monkeypatch, dev):
    from backend import main
    from backend.knowledge_base import lifecycle as kb_lifecycle

    calls = []
    monkeypatch.setattr(config, "DEV_RELOAD", dev)
    monkeypatch.setattr(kb_lifecycle, "on_startup", lambda: None)
    monkeypatch.setattr(kb_lifecycle, "on_shutdown", lambda: None)
    monkeypatch.setattr(cd, "shutdown", lambda: calls.append("comfy_shutdown"))
    monkeypatch.setattr(dev_mode, "on_reload_shutdown", lambda: calls.append("dev_release"))
    with TestClient(main.app):
        pass
    return calls


def test_reload_frees_the_gpu_but_keeps_comfyui(monkeypatch):
    assert _run_lifespan(monkeypatch, dev=True) == ["dev_release"]


def test_normal_shutdown_still_stops_comfyui(monkeypatch):
    assert _run_lifespan(monkeypatch, dev=False) == ["comfy_shutdown"]


def test_on_reload_shutdown_stops_trainers_and_engines_and_never_raises(monkeypatch):
    from backend import model_manager
    from backend.products.audio_studio import voice_convert
    from backend.products.image_studio import subject_train

    calls = []

    def boom(**kw):
        calls.append(("lora", kw["reason"]))
        raise RuntimeError("boom")

    class Mgr:
        def release_engine_processes(self):
            calls.append("engines")

        def release_all(self):  # pragma: no cover -- must not be used
            calls.append("release_all")

    monkeypatch.setattr(subject_train, "cancel_training", boom)
    monkeypatch.setattr(voice_convert, "cancel_training",
                        lambda **kw: calls.append(("voice", kw["reason"])))
    monkeypatch.setattr(model_manager, "get_manager", lambda: Mgr())
    dev_mode.on_reload_shutdown()  # the failing first step does not stop the rest
    assert calls == [("lora", "backend reloading"), ("voice", "backend reloading"), "engines"]


# ---------------------------------------------------------------------------
# Pages refresh themselves
# ---------------------------------------------------------------------------


@pytest.fixture
def frontend(tmp_path):
    root = tmp_path / "frontend"
    (root / "css").mkdir(parents=True)
    (root / "js").mkdir()
    (root / "pages").mkdir()
    (root / "index.html").write_text("<html><body><p>home</p></body></html>")
    (root / "pages" / "a.html").write_text("<html><BODY>page</BODY></html>")
    (root / "css" / "style.css").write_text("body{}")
    (root / "js" / "app.js").write_text("var a = 1;")
    return root


def _touch(path: Path, text: str, mtime: int) -> None:
    path.write_text(text)
    os.utime(path, ns=(mtime, mtime))


def test_html_gets_the_refresh_script_and_nothing_is_cached(frontend):
    app = FastAPI()
    app.mount("/", dev_mode.DevStaticFiles(directory=frontend, html=True))
    client = TestClient(app)
    for url in ("/", "/pages/a.html"):
        r = client.get(url)
        assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"
        body = r.text
        assert "dev mode: auto-refresh" in body and "/api/dev/state" in body
        assert body.lower().index("dev mode: auto-refresh") < body.lower().rindex("</body>")
    js = client.get("/js/app.js")
    assert js.text == "var a = 1;" and js.headers["cache-control"] == "no-cache"


def test_css_edits_and_other_edits_are_told_apart(frontend):
    before = dev_mode.frontend_signature(frontend)
    _touch(frontend / "css" / "style.css", "body{color:red}", 2_000_000_000_000_000_000)
    after_css = dev_mode.frontend_signature(frontend)
    assert after_css["sig"] == before["sig"] and after_css["css_sig"] != before["css_sig"]
    _touch(frontend / "js" / "app.js", "var a = 2;", 2_000_000_000_000_000_000)
    after_js = dev_mode.frontend_signature(frontend)
    assert after_js["sig"] != after_css["sig"] and after_js["css_sig"] == after_css["css_sig"]
    (frontend / "js" / ".app.js.swp").write_text("x")  # editor swap files don't count
    assert dev_mode.frontend_signature(frontend) == after_js


def test_state_route_reports_this_workers_boot_id(frontend, monkeypatch):
    monkeypatch.setattr(config, "FRONTEND_DIR", frontend)
    app = FastAPI()
    app.include_router(dev_mode.router)
    state = TestClient(app).get("/api/dev/state").json()
    assert state == {"boot_id": dev_mode.BOOT_ID, **dev_mode.frontend_signature(frontend)}


def test_the_poll_stays_out_of_the_access_log():
    f = dev_mode._QuietPoll()

    def rec(path):
        return logging.LogRecord("uvicorn.access", logging.INFO, "", 0,
                                 '%s - "%s %s HTTP/%s" %d',
                                 ("127.0.0.1:5", "GET", path, "1.1", 200), None)

    assert not f.filter(rec("/api/dev/state"))
    assert f.filter(rec("/api/products"))


def test_normal_launch_serves_the_plain_frontend():
    # main.py picks DevStaticFiles only when DEV_RELOAD is on at import.
    from starlette.staticfiles import StaticFiles

    from backend import main

    frontend_mount = next(r for r in main.app.routes if getattr(r, "name", "") == "frontend")
    expected = dev_mode.DevStaticFiles if config.DEV_RELOAD else StaticFiles
    assert type(frontend_mount.app) is expected
    if not config.DEV_RELOAD:
        assert not any(getattr(r, "path", "") == "/api/dev/state" for r in main.app.routes)


# ---------------------------------------------------------------------------
# The launcher flag
# ---------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize("dev", [False, True])
def test_launcher_dev_flag(tmp_path, dev):
    shutil.copy(REPO_ROOT / "start_offline_ai.sh", tmp_path / "start_offline_ai.sh")
    bin_dir = tmp_path / "env" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "activate").write_text(f'export PATH="{bin_dir}:$PATH"\n')
    fake = bin_dir / "uvicorn"
    fake.write_text('#!/usr/bin/env bash\necho "ARGS=$*"\necho "DEV=${OFFLINE_AI_DEV_RELOAD:-}"\n')
    fake.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("OFFLINE_AI_")}
    args = ["bash", str(tmp_path / "start_offline_ai.sh")] + (["--dev"] if dev else [])
    out = subprocess.run(args, capture_output=True, text=True, env=env, timeout=60).stdout
    assert "--host 127.0.0.1 --port 8000" in out  # never anything but loopback
    if dev:
        assert "--reload --reload-dir backend" in out and "DEV=1" in out
    else:
        assert "--reload" not in out and "DEV=\n" in out
