"""Tests for scripts/verify_phase5.py (Task 5.6 -- Phase 5 offline verify).

Like `tests/test_verify_phase4.py`, this runs `verify_phase5.py` ENTIRELY as a
real subprocess (`python scripts/verify_phase5.py`), exactly as a human / CI
would invoke it -- so a single boot of the in-process app drives the whole
checklist without any import-order interference with the rest of this shared
pytest session (the script also shortens the service idle window via
`os.environ.setdefault(...)` before importing `backend.config`, which must
not leak into the shared pytest process). A green run here IS the mock-mode
demo `verify_phase5.py` itself is; the real-hardware run (network cable out,
real XTTS-v2/whisper/RVC/ACE-Step) is Phase 8, rows DV-180..DV-221.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "verify_phase5.py"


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
    assert "PHASE 5 OFFLINE VERIFY: PASS  (15 passed, 0 failed / 15 checks)" in output, output
    fail_lines = [line for line in output.splitlines() if "[FAIL]" in line]
    assert not fail_lines, fail_lines
    for i in range(1, 16):
        assert f"P5-{i:02d}" in output, f"missing P5-{i:02d} in output:\n{output}"
    assert "P5-??" not in output, output


def test_all_five_tabs_covered():
    # A content-level spot check on top of the PASS count: every tab's own
    # journey actually ran (TTS/Clone/Transcribe/Convert/Music).
    result = _run_script()
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "7/7 languages" in output, output
    assert "the reference clip demonstrably shapes the output" in output, output
    assert ".srt has '-->' timecodes" in output, output
    assert "speech profile" in output and "singing profile" in output, output
    assert "instrumental track" in output and "sung track" in output, output
    assert "mixed the vocal over it" in output, output


def test_engine_swap_is_asserted_from_logs():
    # The task's own "verify from Model Manager logs that XTTS->RVC->ACE
    # transitions unload predecessors" wording -- P5-11 requires the literal
    # swap log lines to have been captured, not just a loaded_models reading.
    result = _run_script()
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    line = next((l for l in output.splitlines() if "P5-11" in l and "[" in l), "")
    assert "[PASS]" in line, (line, output)
    assert "unloading ['tts'] before loading 'stt'" in output, output
    assert "unloading ['stt'] before loading 'voice_conversion'" in output, output
    assert "unloading ['voice_conversion'] before loading 'music'" in output, output


def test_idle_unload_asserted_from_logs():
    result = _run_script()
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    line = next((l for l in output.splitlines() if "P5-12" in l and "[" in l), "")
    assert "[PASS]" in line, (line, output)


def test_peak_vram_within_phase5_budget():
    result = _run_script()
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "Peak VRAM observed: 5.00GB / 8GB budget" in output, output


def test_running_twice_in_a_row_is_independently_green():
    for _ in range(2):
        result = _run_script()
        assert result.returncode == 0, result.stdout + result.stderr
