"""Tests for scripts/verify_phase6.py (Task 6.8 -- Phase 6 offline verify).

Like `tests/test_verify_phase5.py`, this runs `verify_phase6.py` ENTIRELY as
a real subprocess (`python scripts/verify_phase6.py`), exactly as a human /
CI would invoke it -- so a single boot of the in-process app drives the
whole six-sub-module journey without any import-order interference with the
rest of this shared pytest session. A green run here IS the mock-mode demo
`verify_phase6.py` itself is; the real-hardware run (network cable out, real
Qwen2.5-VL/Flux/XTTS/whisper/ACE-Step/MediaPipe/wav2vec2/ViT) is Phase 8,
rows DV-211..DV-250.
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
    assert "PHASE 6 OFFLINE VERIFY: PASS  (11 passed, 0 failed / 11 checks)" in output, output
    fail_lines = [line for line in output.splitlines() if "[FAIL]" in line]
    assert not fail_lines, fail_lines
    for i in range(1, 12):
        assert f"P6-{i:02d}" in output, f"missing P6-{i:02d} in output:\n{output}"
    assert "P6-??" not in output, output


def test_all_six_scenarios_covered():
    # A content-level spot check on top of the PASS count: every
    # sub-module's own end-to-end scenario actually ran.
    result = _run_script()
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "authored a Spanish A1 course" in output, output
    assert "10 slides confirmed via python-pptx" in output, output
    assert "an 8-page childbook authored" in output and "fp8->Q5_K_S switch fired" in output, output
    assert "first-dance song generated" in output, output
    assert "matching attempt scored" in output and "deliberately-off attempt" in output, output
    assert "6-line two-hander scene generated" in output, output


def test_honest_limit_notices_present_verbatim():
    # Task 6.8's own "Done when": pronunciation, dance mirror, acting
    # signals -- all three, verbatim.
    result = _run_script()
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "Offline pronunciation scoring is approximate" in output, output
    assert "word-level, not phoneme-level" in output, output
    assert "objective practice mirror" in output, output
    assert "does not judge artistry" in output, output
    assert "objective signals from small models" in output, output
    assert "not a judgment of good acting" in output, output


def test_sub_module_switching_is_asserted_from_logs():
    # The task's own "sub-module switching unloads the predecessor (logs)"
    # wording -- P6-04..P6-08 require the literal atelier switch log line,
    # and P6-07 additionally requires the REAL unload_product log line
    # (Wedding's ACE-Step music engine is genuinely resident going in).
    result = _run_script()
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    for line in (
        "P6-04", "P6-05", "P6-06", "P6-07", "P6-08",
    ):
        row = next((l for l in output.splitlines() if line in l and "[" in l), "")
        assert "[PASS]" in row, (row, output)
    assert "unload_product: unloading 'atelier_wedding' (music)" in output, output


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
        "Language Teacher: 14.50GB", "PPT Maker: 14.50GB", "Storyforge Studio: 14.50GB",
        "Wedding: 14.50GB", "Dance Coach: 0.00GB", "Acting Coach: 6.05GB",
    ):
        assert scenario in output, output


def test_running_twice_in_a_row_is_independently_green():
    for _ in range(2):
        result = _run_script()
        assert result.returncode == 0, result.stdout + result.stderr
