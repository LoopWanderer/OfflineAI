"""Tests for scripts/verify_phase4.py (Task 4.3 -- Phase 4 offline verify).

Like `tests/test_verify_phase3.py` (and unlike `test_verify_phase0.py`), this
runs `verify_phase4.py` ENTIRELY as a real subprocess (`python
scripts/verify_phase4.py`), exactly as a human / CI would invoke it -- so a
single boot of the in-process app drives the whole checklist without any
import-order interference with the rest of this shared pytest session. A green
run here IS the mock-mode demo `verify_phase4.py` itself is; the real-hardware
run (network cable out, real TripoSR/MediaPipe) is Phase 8, rows
DV-166..DV-178.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "verify_phase4.py"


def test_script_is_syntactically_valid_python():
    source = _SCRIPT_PATH.read_text(encoding="utf-8")
    ast.parse(source, filename=str(_SCRIPT_PATH))


def _run_script(timeout: float = 180.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(_SCRIPT_PATH)],
        cwd=str(_REPO_ROOT), capture_output=True, text=True, timeout=timeout,
    )


def test_full_verify_passes_in_mock_mode():
    result = _run_script()
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "PHASE 4 OFFLINE VERIFY: PASS  (13 passed, 0 failed / 13 checks)" in output, output
    fail_lines = [line for line in output.splitlines() if "[FAIL]" in line]
    assert not fail_lines, fail_lines
    for i in range(1, 14):
        assert f"P4-{i:02d}" in output, f"missing P4-{i:02d} in output:\n{output}"
    assert "P4-??" not in output, output


def test_image_to_3d_and_rppg_both_covered():
    # A content-level spot check on top of the PASS count: the mesh+turntable
    # journey and the good/bad-clip rPPG journey both actually ran.
    result = _run_script()
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "3/3 photos -> valid downloadable .glb/.obj" in output, output
    assert "reliable=True, BPM=" in output, output
    assert "reliable=False, bpm=None" in output, output


def test_peak_vram_within_phase4_budget():
    result = _run_script()
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "Peak VRAM observed: 6.00GB / 6GB budget" in output, output


def test_triposr_unload_asserted_from_logs():
    # The task's own "TripoSR unloads on exit" wording -- P4-05 requires the
    # literal unload log line to have been captured, not just a VRAM reading.
    result = _run_script()
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    line = next((l for l in output.splitlines() if "P4-05" in l and "[" in l), "")
    assert "[PASS]" in line, (line, output)


def test_running_twice_in_a_row_is_independently_green():
    for _ in range(2):
        result = _run_script()
        assert result.returncode == 0, result.stdout + result.stderr
