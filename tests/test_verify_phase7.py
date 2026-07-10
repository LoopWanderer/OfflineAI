"""Tests for scripts/verify_phase7.py (Task 7.5 -- Phase 7 offline verify).

Like `tests/test_verify_phase6.py`, this runs `verify_phase7.py` ENTIRELY as a
real subprocess (`python scripts/verify_phase7.py`), exactly as a human / CI
would invoke it -- so a single boot of the in-process app drives the whole
eight-job journey (T2V, I2V, V2V, Face Swap, Upscale, Style, the exclusivity
swaps, the Phase-3 sweep, the Phase-6 Storyforge clip) without any
import-order interference with the rest of this shared pytest session. A
green run here IS the mock-mode demo `verify_phase7.py` itself is; the
real-hardware run (network cable out, real Wan2.2/ReActor/Real-ESRGAN) is
Phase 8, rows DV-154, DV-232, DV-251..DV-275.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "verify_phase7.py"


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
    assert "PHASE 7 OFFLINE VERIFY: PASS  (13 passed, 0 failed / 13 checks)" in output, output
    fail_lines = [line for line in output.splitlines() if "[FAIL]" in line]
    assert not fail_lines, fail_lines
    for i in range(1, 14):
        assert f"P7-{i:02d}" in output, f"missing P7-{i:02d} in output:\n{output}"
    assert "P7-??" not in output, output


def test_all_eight_jobs_covered():
    # A content-level spot check on top of the PASS count: every job actually
    # rendered a clip / completed.
    result = _run_script()
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "one t2v job rendered" in output, output
    assert "one i2v job rendered" in output, output
    assert "one v2v job restyled" in output, output
    assert "one swap job completed" in output, output
    assert "one 2x upscale job completed" in output, output
    assert "one style job restyled" in output, output
    assert "sweep_capability().available == True" in output, output
    assert "video_capability().available == True" in output, output


def test_expectation_copy_present_in_every_mode():
    # Task 7.5's own "expectation copy visible in every mode".
    result = _run_script()
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "Short, lower-resolution clips" in output and "several minutes" in output
    assert "every frame" in output  # Face Swap
    assert "Per-frame upscaling is slow" in output  # Upscale


def test_wan_exclusivity_unloads_vlm_and_flux_is_asserted_from_logs():
    # The task's own "Wan exclusivity verified (acquiring it unloads the
    # VLM/Flux, logs)" wording -- P7-08 requires BOTH swaps, log-verified.
    result = _run_script()
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    row = next((l for l in output.splitlines() if "P7-08" in l and "[" in l), "")
    assert "[PASS]" in row, (row, output)
    assert "unloaded a resident VLM" in output, output
    assert "unloaded_others=['vlm']" in output, output
    assert "a resident Flux base" in output, output
    assert "unloaded_others=['image_primary']" in output, output
    assert "video_studio: acquiring Wan ... EXCLUSIVELY" in output, output


def test_gated_features_flip_live_is_asserted_from_logs():
    # The task's own "Phase-3 staging sweep and Phase-6 Storyforge clip
    # buttons are now live and produce clips" wording.
    result = _run_script()
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    for line in ("P7-09", "P7-10"):
        row = next((l for l in output.splitlines() if line in l and "[" in l), "")
        assert "[PASS]" in row, (row, output)
    assert "Flux<->Wan load-swap" in output, output
    assert "Storyforge: swapping to Wan" in output, output


def test_peak_vram_within_phase7_budget_and_worst_case_recorded():
    result = _run_script()
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "Peak VRAM observed: 14.00GB / 16GB budget" in output, output
    for job in (
        "T2V: 13.00GB", "I2V: 13.00GB", "V2V: 13.00GB", "Face Swap: 2.00GB",
        "Upscale: 0.50GB", "Style: 13.00GB", "Staging sweep (Phase 3): 14.00GB",
        "Storyforge clip (Phase 6): 13.00GB",
    ):
        assert job in output, output
    assert "WORST CASE: Staging sweep (Phase 3) at 14.00GB" in output, output


def test_release_vram_and_wipe_clean_pass():
    result = _run_script()
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    for line in ("P7-11", "P7-12"):
        row = next((l for l in output.splitlines() if line in l and "[" in l), "")
        assert "[PASS]" in row, (row, output)


def test_running_twice_in_a_row_is_independently_green():
    for _ in range(2):
        result = _run_script()
        assert result.returncode == 0, result.stdout + result.stderr
