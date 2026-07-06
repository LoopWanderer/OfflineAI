"""Tests for scripts/verify_phase1.py (Task 1.7 -- Phase 1 offline verify).

`verify_phase1.py` deliberately shortens the chatbot/service idle-unload
windows via `os.environ.setdefault(...)` BEFORE its own `from backend import
config` line (so `backend/config.py`'s module-level constants pick them up
at first import -- see the script's own docstring). That makes it, like
`scripts/demo_text_hub_chat.py` and its Task 1.2-1.6 siblings, a "run me,
don't import pieces of me" artifact: merely importing it into THIS shared
pytest process (which collects and imports dozens of other test modules that
read `backend.config`'s DEFAULT 600s/300s idle windows) would permanently
mutate `os.environ` and freeze `backend.config` on the SHORTENED values for
the rest of the test session, breaking unrelated tests
(`tests/test_idle_policy.py`, `tests/test_config.py`) depending on
collection order. So -- unlike `tests/test_verify_phase0.py`, whose script
never mutates the environment and is safe to import in-process -- this file
verifies `verify_phase1.py` ENTIRELY by running it as a real subprocess
(`python scripts/verify_phase1.py`), exactly as a human/CI would invoke it.
A green run here IS the mock-mode demo `verify_phase1.py` itself is; the
real-hardware run (network cable out, real engines) is Phase 8, rows
DV-040 .. DV-070.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "verify_phase1.py"


def test_script_is_syntactically_valid_python():
    # A fast, side-effect-free smoke test (parses, never executes/imports)
    # that catches a typo without paying the full subprocess run below.
    source = _SCRIPT_PATH.read_text(encoding="utf-8")
    ast.parse(source, filename=str(_SCRIPT_PATH))


def test_full_verify_passes_thirteen_of_thirteen_in_mock_mode():
    result = subprocess.run(
        [sys.executable, str(_SCRIPT_PATH)],
        cwd=str(_REPO_ROOT), capture_output=True, text=True, timeout=180,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "PHASE 1 OFFLINE VERIFY: PASS  (13/13 checks passed)" in output, output
    fail_lines = [line for line in output.splitlines() if "[FAIL]" in line]
    assert not fail_lines, fail_lines
    # Every check ran under its stable P1-xx id -- no P1-?? crash placeholder.
    for i in range(1, 14):
        assert f"P1-{i:02d}" in output, f"missing P1-{i:02d} in output:\n{output}"


def test_running_twice_in_a_row_is_independently_green():
    # Each run boots a fresh in-process app (TestClient) inside its own
    # subprocess, so back-to-back runs must not interfere with each other
    # (no leftover state on disk or in a shared singleton across processes).
    for _ in range(2):
        result = subprocess.run(
            [sys.executable, str(_SCRIPT_PATH)],
            cwd=str(_REPO_ROOT), capture_output=True, text=True, timeout=180,
        )
        assert result.returncode == 0, result.stdout + result.stderr
