"""Keep the whole suite out of the app's real runtime folders (KI-151).

`backend.config` reads its folders once, at import, and they default to folders
inside the repo. Tests that start the app's lifespan wipe some of them: the
session temp root, `session_tmp/` (KI-149), the Knowledge Base's `store/`, and
the photos under `training_runs/` that no run in their own process owns
(KI-042). In a checkout where the app is running, that deleted the live app's
files.

pytest imports this file before any test module, so before `backend.config`.
The variables are always replaced, never only defaulted: a shell that exports
the live app's own folder must not bring the suite back into it. Tests that
start a script of their own pass `os.environ` on, so the scripts stay out too.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

assert "backend.config" not in sys.modules, (
    "backend.config was imported before tests/conftest.py could redirect its folders"
)

RUNTIME_ROOT = Path(tempfile.mkdtemp(prefix="offline_ai_tests_"))

os.environ["OFFLINE_AI_SESSION_TMP_DIR"] = str(RUNTIME_ROOT / "session_tmp")
# Follows SESSION_TMP_DIR unless a shell sets it by itself.
os.environ.pop("OFFLINE_AI_COMFY_RESULTS_DIR", None)
os.environ["OFFLINE_AI_KB_STORE_DIR"] = str(RUNTIME_ROOT / "kb_store")
os.environ["OFFLINE_AI_IMAGE_STUDIO_TRAIN_RUNS_DIR"] = str(RUNTIME_ROOT / "training_runs")
os.environ["OFFLINE_AI_IMAGE_STUDIO_LORAS_DIR"] = str(RUNTIME_ROOT / "loras")
# The ComfyUI tests start stand-in processes, and each opens this log.
os.environ["OFFLINE_AI_COMFY_LOG"] = str(RUNTIME_ROOT / "comfyui.log")


def pytest_unconfigure(config):
    shutil.rmtree(RUNTIME_ROOT, ignore_errors=True)


@pytest.fixture(params=[False, True], ids=["job_in_thread", "job_ends_before_the_reply"])
def either_order(request, monkeypatch):
    """Runs a test in both orders of a race (KI-158): a submitted job runs in a thread,
    and a fast mock can end before the submit's reply is built, which then reads
    `complete`. Call it with the product's `jobs` module before submitting."""

    def apply(jobs):
        if not request.param:
            return
        start = jobs.run_in_thread

        def start_and_wait(job, worker, **kwargs):
            thread = start(job, worker, **kwargs)
            thread.join(30)
            return thread

        monkeypatch.setattr(jobs, "run_in_thread", start_and_wait)

    return apply


@pytest.fixture()
def in_browser(tmp_path):
    """Runs page JavaScript in a real browser, without a window, the graphics card or the
    network. `in_browser(script, files=[...])` loads the given frontend/js files, runs
    `script` as the body of an async function and returns what it returns (as JSON).
    Skipped where Chrome isn't installed."""
    import html
    import json
    import re
    import shutil
    import subprocess
    from pathlib import Path

    # The program itself first: `google-chrome` on the path can be a start script of the
    # desktop, which touches the user's own profile and may use the graphics card.
    names = ("/opt/google/chrome/google-chrome", "google-chrome", "chromium", "chromium-browser")
    chrome = next(filter(None, map(shutil.which, names)), None)
    if chrome is None:
        pytest.skip("Chrome is not installed")
    js_dir = Path(__file__).resolve().parents[1] / "frontend" / "js"

    def run_script(script, *, files=(), body=""):
        page = tmp_path / "page.html"
        page.write_text(
            "<!DOCTYPE html><meta charset='utf-8'><body>" + body + "<pre id='out'></pre>"
            + "".join(f"<script src='{(js_dir / name).as_uri()}'></script>" for name in files)
            # "</script" inside a string would end the tag.
            + "<script>(async () => {" + script.replace("</script", "<\\/script") + "})().then("
            "(value) => ({ value }), (err) => ({ error: String((err && err.stack) || err) })"
            ").then((r) => { document.getElementById('out').textContent = JSON.stringify(r); });</script>",
            encoding="utf-8",
        )
        command = [
            chrome, "--headless", "--disable-gpu", "--no-sandbox", "--no-first-run",
            "--disable-background-networking", "--proxy-server=127.0.0.1:9",
            f"--user-data-dir={tmp_path / 'chrome'}", "--virtual-time-budget=20000",
            "--dump-dom", page.as_uri(),
        ]
        # Chrome 108 sometimes dumps before it has opened the page ("Failed to serialize
        # document"). Only that is tried again, never an answer from the page.
        for _ in range(8):
            done = subprocess.run(command, capture_output=True, text=True, timeout=90)
            if "<html" in done.stdout or "Failed to serialize document" not in done.stderr:
                break
        found = re.search(r'<pre id="out">(.*?)</pre>', done.stdout, re.DOTALL)
        assert found and found.group(1), f"the page gave no answer: {done.stderr[-800:]}"
        result = json.loads(html.unescape(found.group(1)))
        assert "error" not in result, result["error"]
        return result.get("value")

    return run_script


# Stands in for the server while a page runs in `open_page`: `answer(method, path, body)`
# is the test's own; every request is kept in `window.calls`.
_PAGE_SERVER = """
window.calls = [];
window.later = (ms) => new Promise((done) => setTimeout(done, ms));
// Chrome's clock runs ahead here while a file is read or a picture decoded, so a fixed
// wait can be over before they are done. This waits for the thing itself.
window.until = async (ready, what) => {
  for (let i = 0; i < 1500; i++) {
    const found = await ready();
    if (found) return found;
    for (let burn = 0, x = 0; burn < 300000; burn++) x += Math.sqrt(burn);
    await later(10);
  }
  throw new Error('waited too long for ' + (what || ready));
};
window.byId = (id) => document.getElementById(id);
window.shown = (el) => Boolean(el && el.checkVisibility());
window.fetch = async (url, options) => {
  const method = ((options && options.method) || 'GET').toUpperCase();
  const path = String(url).replace(/^file:\\/\\//, '');
  let body = options && options.body;
  try { body = JSON.parse(body); } catch (err) { /* a form, or nothing */ }
  window.calls.push(method + ' ' + path);
  const found = await answer(method, path, body);
  const [status, data] = Array.isArray(found) && typeof found[0] === 'number' ? found : [200, found];
  return {
    ok: status < 400, status, statusText: 'status ' + status, body: null,
    headers: new Headers({ 'content-type': 'application/json' }),
    json: async () => (data === undefined ? {} : JSON.parse(JSON.stringify(data))),
    text: async () => JSON.stringify(data), blob: async () => new Blob([JSON.stringify(data)]),
  };
};
"""


@pytest.fixture()
def open_page(in_browser):
    """Opens one of the app's own pages, with its own scripts and styles, in `in_browser`.
    `answers` is JavaScript that defines `answer(method, path, body)`; `script` then works
    the page and returns what it saw."""
    import re
    from pathlib import Path

    frontend = Path(__file__).resolve().parents[1] / "frontend"

    def run_page(name, script, *, answers="const answer = () => ({});"):
        text = (frontend / name).read_text(encoding="utf-8")
        style = (frontend / "css" / "style.css").as_uri()
        before, body = re.search(r"(.*?)<body[^>]*>(.*)</body>", text, re.DOTALL).groups()
        scripts = re.findall(r"<script\b.*?</script>", before, re.DOTALL)
        body = "".join(scripts) + body
        body = body.replace('src="/js/', f'src="{(frontend / "js").as_uri()}/')
        # The server first: a page asks it for things as soon as it is open.
        head = f"<link rel='stylesheet' href='{style}'><script>{_PAGE_SERVER}{answers}</script>"
        # The page's own scripts start once the document is complete.
        return in_browser("await later(100);" + script, body=head + body)

    return run_page


@pytest.fixture()
def trail(monkeypatch):
    """Every (progress, phase) a job goes through, with ComfyUI sending what it really
    sent on the card: a bar of its own for each thing it prepares, then the sampler's."""
    from backend import comfy_driver as cd
    from backend.products.image_studio import jobs

    seen = []
    real_update, real_start = jobs.ImageJob.update, jobs.ImageJob.mark_running
    real_run = cd.MockComfyClient.execute_workflow

    def update(self, **values):
        real_update(self, **values)
        seen.append((self.progress, self.phase))

    def mark_running(self, **values):
        real_start(self, **values)
        seen.append((self.progress, self.phase))

    def execute(self, workflow, *, on_event=None, **kwargs):
        kinds = {"AIO_Preprocessor": (1,), "LoadFluxIPAdapter": (6, 34), "LoadImage": (1,)}
        started = [False]

        def relay(event):
            on_event(event)
            if event.type == "start" and not started[0]:
                started[0] = True
                for node_id, node in workflow.items():
                    for steps in kinds.get(node["class_type"], ()):
                        for value in range(1, steps + 1):
                            on_event(cd.ProgressEvent(type="progress", node=node_id, value=value, max=steps,
                                                      fraction=value / steps))

        return real_run(self, workflow, on_event=relay, **kwargs)

    monkeypatch.setattr(jobs.ImageJob, "update", update)
    monkeypatch.setattr(jobs.ImageJob, "mark_running", mark_running)
    monkeypatch.setattr(cd.MockComfyClient, "execute_workflow", execute)
    return seen
