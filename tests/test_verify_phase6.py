"""Tests for scripts/verify_phase6.py (Task 6.8 -- Phase 6 offline verify).

Like `tests/test_verify_phase5.py`, this runs `verify_phase6.py` ENTIRELY as
a real subprocess (`python scripts/verify_phase6.py`), exactly as a human /
CI would invoke it -- so a single boot of the in-process app drives the
whole sub-module journey without any import-order interference with the
rest of this shared pytest session. A green run here IS the mock-mode demo
`verify_phase6.py` itself is; the real-hardware run (network cable out, real
Qwen2.5-VL/Flux/XTTS/whisper/ACE-Step) is Phase 8, rows DV-211..DV-250.

The PPT Maker, Dance Coach and Acting Coach scenarios were removed with
those sub-modules on 2026-12-08; the Brand Designer (P6-09) and Clothes
Designer (P6-10) scenarios were added the same day (DV-284..DV-289).
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "verify_phase6.py"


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
    assert "PHASE 6 OFFLINE VERIFY: PASS  (10 passed, 0 failed / 10 checks)" in output, output
    fail_lines = [line for line in output.splitlines() if "[FAIL]" in line]
    assert not fail_lines, fail_lines
    for i in range(1, 11):
        assert f"P6-{i:02d}" in output, f"missing P6-{i:02d} in output:\n{output}"
    assert "P6-??" not in output, output


def test_every_scenario_covered():
    # A content-level spot check on top of the PASS count: every
    # sub-module's own end-to-end scenario actually ran, and the removed
    # sub-modules left no trace.
    result = _run_script()
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "authored a Spanish A1 course" in output, output
    assert "an 8-page childbook authored" in output and "fp8->Q5_K_S switch fired" in output, output
    assert "first-dance song generated" in output, output
    assert "4 logo marks drawn with the VLM swapped out for Flux" in output, output
    assert "a brand kit of 12 file(s) plus a zip" in output, output
    assert "both tried on in order ['bottom', 'top'] with outline masks" in output, output
    for gone in ("PPT Maker", "Dance Coach", "Acting Coach", "keepsake"):
        assert gone not in output, (gone, output)


def test_honest_pronunciation_notice_present_verbatim():
    result = _run_script()
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "Offline pronunciation scoring is approximate" in output, output
    assert "word-level, not phoneme-level" in output, output


def test_sub_module_switching_is_asserted_from_logs():
    # The task's own "sub-module switching unloads the predecessor (logs)"
    # wording -- every switch check requires the literal atelier switch log
    # line.
    result = _run_script()
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    for line in ("P6-04", "P6-05", "P6-06", "P6-07", "P6-10"):
        row = next((l for l in output.splitlines() if line in l and "[" in l), "")
        assert "[PASS]" in row, (row, output)


def test_storyforge_fp8_to_q5ks_switch_asserted_from_logs():
    result = _run_script()
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "page 1 on fp8 as the captured reference" in output, output
    assert "pages 2-8 on Q5_K_S with the IP-Adapter" in output, output


def test_peak_vram_within_phase6_budget():
    result = _run_script()
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "Peak VRAM observed: 14.50GB / 16GB budget" in output, output
    for scenario in (
        "Language Teacher: 14.50GB", "Storyforge Studio: 14.50GB", "Wedding: 14.50GB",
        "Brand Designer: 14.50GB", "Clothes Designer: 14.50GB",
    ):
        assert scenario in output, output


def test_peak_budget_check_runs_last():
    # P6-08 reads every scenario's peak, so it must come after P6-09/P6-10.
    result = _run_script()
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    order = [line.split()[1] for line in output.splitlines() if line.strip().startswith("[PASS] P6-")]
    assert order[-1] == "P6-08", order
    assert order.index("P6-09") < order.index("P6-10") < order.index("P6-08"), order


def test_running_twice_in_a_row_is_independently_green():
    for _ in range(2):
        result = _run_script()
        assert result.returncode == 0, result.stdout + result.stderr
