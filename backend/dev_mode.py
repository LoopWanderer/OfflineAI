"""Dev mode: see code and config edits in the running app straight away.

Enabled by `./start_offline_ai.sh --dev` (sets OFFLINE_AI_DEV_RELOAD=1 and runs
uvicorn with --reload over backend/). Off by default; with it off, nothing in
this module runs and the app behaves exactly as before.

What dev mode adds:

* **Backend restarts** -- uvicorn's reloader restarts the worker whenever a
  `*.py` file under backend/ is saved, `config.py` included. Workflow JSON and
  the frontend are read from disk per request, so they need no restart.
* **Open pages refresh themselves** -- every HTML page served gets a small
  script (dev_mode_client.js) that polls `GET /api/dev/state`. A new boot id
  (the backend restarted) or a changed HTML/JS file reloads the page; a
  CSS-only change swaps the stylesheets in place. Static files are served with
  `Cache-Control: no-cache`, so the browser never shows a stale copy.
* **ComfyUI stays warm across restarts** -- a cold ComfyUI start takes
  minutes. On a reload the old worker stops llama-server and any training
  run and has ComfyUI free its models, but leaves ComfyUI's process running;
  the new worker adopts it through `config.COMFY_PID_FILE`, but only if its
  pid is alive *and* runs exactly the command line this backend would spawn
  now (so a changed ComfyUI setting in config.py restarts it).

Stop the dev server with Ctrl+C: the signal reaches the whole process group,
ComfyUI included. Each restart still wipes the Knowledge Base and drops
in-memory jobs and sessions, as any restart does.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import time
import uuid
from pathlib import Path
from typing import Optional, Sequence

from fastapi import APIRouter
from starlette.responses import HTMLResponse, Response
from starlette.staticfiles import StaticFiles

from backend import config

log = logging.getLogger(__name__)

# A new value per worker process: the page compares it to notice a restart.
BOOT_ID = uuid.uuid4().hex

CLIENT_SCRIPT_PATH = Path(__file__).with_name("dev_mode_client.js")
STATE_PATH = "/api/dev/state"


# ---------------------------------------------------------------------------
# Adopting an engine process a previous worker started
# ---------------------------------------------------------------------------


class AdoptedProcess:
    """A Popen-like handle on a process this worker did not start (it is not
    our child), so ComfyUIManager's poll/terminate/kill/wait keep working."""

    def __init__(self, pid: int) -> None:
        import psutil

        self.pid = pid
        self._proc = psutil.Process(pid)

    def poll(self) -> Optional[int]:
        import psutil

        try:
            if self._proc.is_running() and self._proc.status() != psutil.STATUS_ZOMBIE:
                return None
        except psutil.Error:
            pass
        return 0  # the real exit code belongs to the process's actual parent

    def terminate(self) -> None:
        import psutil

        try:
            self._proc.terminate()
        except psutil.NoSuchProcess:
            pass

    def kill(self) -> None:
        import psutil

        try:
            self._proc.kill()
        except psutil.NoSuchProcess:
            pass

    def wait(self, timeout: Optional[float] = None) -> Optional[int]:
        # Polls rather than psutil's wait(): a zombie no one has reaped yet
        # still "exists" for psutil, but poll() counts it as exited.
        deadline = None if timeout is None else time.monotonic() + timeout
        while self.poll() is None:
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(f"pid {self.pid}", timeout)
            time.sleep(0.1)
        return 0


def _describe_process(pid: int) -> dict:
    """What names one process for good (the system hands pids out again)."""
    import psutil

    proc = psutil.Process(pid)
    return {"pid": pid, "started": proc.create_time(), "cmd": proc.cmdline()}


def _still_running(record: dict) -> bool:
    """Is the process `_describe_process` recorded still there? A clock change can
    move a start time, so the same pid with the same command line counts too."""
    import psutil

    try:
        if psutil.Process(int(record["pid"])).status() == psutil.STATUS_ZOMBIE:
            return False
        now = _describe_process(int(record["pid"]))
    except psutil.NoSuchProcess:
        return False
    return abs(now["started"] - float(record["started"])) < 5.0 or now["cmd"] == record["cmd"]


def write_pid_file(path: Path, pid: int, command: Sequence[str]) -> None:
    """Record a spawned engine's pid and exact command line, and which app
    process started it (KI-007)."""
    record = {"pid": pid, "cmd": list(command)}
    try:
        record["app"] = _describe_process(os.getpid())
        record["started"] = _describe_process(pid)["started"]
    except Exception:  # noqa: BLE001 -- psutil missing, or it ended at once
        log.debug("no start time for pid %s", pid, exc_info=True)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record), encoding="utf-8")
    except OSError:
        log.warning("could not write %s -- a later start will not know pid %s", path, pid)


def remove_pid_file(path: Path, pid: Optional[int] = None) -> None:
    """Delete the pid file (only if it still names `pid`, when given)."""
    try:
        if pid is not None:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("pid") != pid:
                return
        path.unlink()
    except (OSError, ValueError):
        pass


def find_recorded_process(path: Path) -> tuple[Optional[AdoptedProcess], list]:
    """The live process a pid file names, and the command line it recorded.

    Returns `(None, [])` when there is no file, the pid is gone, or the pid now
    belongs to some other program (its command line differs from the recorded
    one). A stale file is deleted.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        pid, recorded = int(data["pid"]), list(data["cmd"])
    except (OSError, ValueError, KeyError, TypeError):
        return None, []
    try:
        import psutil

        live_cmd = psutil.Process(pid).cmdline()
    except Exception:  # noqa: BLE001 -- gone, no access, or psutil missing
        live_cmd = None
    if live_cmd != recorded:
        remove_pid_file(path)
        return None, []
    return AdoptedProcess(pid), recorded


def find_orphan(path: Path) -> Optional[AdoptedProcess]:
    """The engine a pid file names, if it outlived the app process that started it
    (KI-007). None unless all of it checks out: the process that runs under that
    pid has the recorded command line and start time, and the app that started it
    is gone. While that app still runs, the engine is in use, not an orphan. Any
    doubt means None."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if _still_running(data["app"]):
            return None
        proc, _command = find_recorded_process(path)
        if proc is None:
            return None
        started = _describe_process(proc.pid)["started"]
        return proc if abs(started - float(data["started"])) < 5.0 else None
    except Exception:  # noqa: BLE001 -- no file, an old one, no access, or it just ended
        return None


# ---------------------------------------------------------------------------
# Restart hook (main.py's lifespan calls this instead of comfy_driver.shutdown)
# ---------------------------------------------------------------------------


def on_reload_shutdown() -> None:
    """Free the GPU for the next worker but keep ComfyUI's process warm.

    Only what outlives this worker needs handling: a training subprocess is
    stopped, llama-server is stopped, ComfyUI frees its models. The worker's
    own in-process models are freed by its exit."""
    from backend import model_manager
    from backend.products.image_studio import subject_train

    steps = (
        ("stop a LoRA training run",
         lambda: subject_train.cancel_training(reason="backend reloading")),
        ("release the engine processes",
         lambda: model_manager.get_manager().release_engine_processes()),
    )
    for what, step in steps:
        try:
            step()
        except Exception:  # noqa: BLE001 -- shutdown must always finish
            log.exception("dev reload: could not %s", what)
    log.info("dev reload: engine VRAM released; ComfyUI (if running) kept for the next worker")


# ---------------------------------------------------------------------------
# What open pages poll
# ---------------------------------------------------------------------------


def frontend_signature(root: Optional[Path] = None) -> dict:
    """Fingerprints of the frontend files: `sig` over everything but CSS and
    `css_sig` over the stylesheets (a CSS edit is swapped in, not reloaded)."""
    root = Path(root) if root is not None else config.FRONTEND_DIR
    other, css = hashlib.sha1(), hashlib.sha1()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for name in sorted(filenames):
            if name.startswith(".") or name.endswith("~"):
                continue  # editor swap / backup files
            full = Path(dirpath) / name
            try:
                st = full.stat()
            except OSError:
                continue
            line = f"{full.relative_to(root).as_posix()}:{st.st_mtime_ns}:{st.st_size}\n"
            (css if name.endswith(".css") else other).update(line.encode())
    return {"sig": other.hexdigest()[:16], "css_sig": css.hexdigest()[:16]}


router = APIRouter(prefix="/api/dev", tags=["dev"])


@router.get("/state")
def dev_state() -> dict:
    return {"boot_id": BOOT_ID, **frontend_signature()}


class _QuietPoll(logging.Filter):
    """Keep the once-a-second page poll out of uvicorn's access log."""

    def filter(self, record: logging.LogRecord) -> bool:
        return STATE_PATH not in record.getMessage()


def install_log_filter() -> None:
    logging.getLogger("uvicorn.access").addFilter(_QuietPoll())


# ---------------------------------------------------------------------------
# The frontend, served with the refresh script and no browser caching
# ---------------------------------------------------------------------------


def client_snippet() -> str:
    js = CLIENT_SCRIPT_PATH.read_text(encoding="utf-8")
    js = js.replace("__STATE_PATH__", STATE_PATH).replace(
        "__POLL_MS__", str(max(200, int(config.DEV_RELOAD_POLL_MS)))
    )
    return f"<script>/* dev mode: auto-refresh */\n{js}</script>\n"


def inject_snippet(html: str) -> str:
    snippet = client_snippet()
    idx = html.lower().rfind("</body>")
    return html[:idx] + snippet + html[idx:] if idx != -1 else html + snippet


class DevStaticFiles(StaticFiles):
    """StaticFiles that adds the refresh script to every HTML page and tells
    the browser to revalidate every file (304s keep that cheap)."""

    def file_response(self, full_path, stat_result, scope, status_code: int = 200) -> Response:
        if str(full_path).lower().endswith(".html"):
            html = Path(full_path).read_text(encoding="utf-8", errors="replace")
            return HTMLResponse(
                inject_snippet(html),
                status_code=status_code,
                headers={"Cache-Control": "no-cache"},
            )
        response = super().file_response(full_path, stat_result, scope, status_code)
        response.headers["Cache-Control"] = "no-cache"
        return response
