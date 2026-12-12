"""The mock-mode demo scripts that had gone stale run clean again.

`demo_text_hub.py` expected the Task 1.1 stub routes (KI-095); `demo_wedding.py`
demoed the removed Keepsakes, `demo_image_studio.py` trained without the
reviewed captions and expected Try-On / Custom Subject / Face Swap to load
nothing, and `demo_packaging.py` expected its integrity check to fail on a
machine that has the Phase 1 models (KI-138). Each runs here in its own
process in mock mode, with the GPU hidden and the session temp root, the LoRA
store and the training runs pointed at a temp folder.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = REPO / "scripts"

FIXED_DEMOS = (
    "demo_text_hub.py",      # KI-095
    "demo_wedding.py",       # KI-138
    "demo_image_studio.py",  # KI-138
    "demo_packaging.py",     # KI-138
)


@pytest.mark.parametrize("script", FIXED_DEMOS)
def test_the_fixed_demo_scripts_pass_in_mock_mode(script, tmp_path):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OFFLINE_AI_EXECUTION_MODE="mock",
        OFFLINE_AI_SESSION_TMP_DIR=str(tmp_path / "session_tmp"),
        OFFLINE_AI_IMAGE_STUDIO_LORAS_DIR=str(tmp_path / "loras"),
        OFFLINE_AI_IMAGE_STUDIO_TRAIN_RUNS_DIR=str(tmp_path / "training_runs"),
    )
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / script)],
        cwd=str(REPO), env=env, capture_output=True, text=True, timeout=300,
    )
    output = (result.stdout + result.stderr)[-4000:]
    assert result.returncode == 0, f"{script} exited {result.returncode}:\n{output}"
    assert "Traceback" not in result.stderr, output
