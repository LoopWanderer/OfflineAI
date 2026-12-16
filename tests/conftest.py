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
