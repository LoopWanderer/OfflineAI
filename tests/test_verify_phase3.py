"""Tests for scripts/verify_phase3.py (Task 3.7 -- Phase 3 offline verify).

`verify_phase3.py` redirects the shared interior-style-LoRA store to a scratch
temp dir via `os.environ.setdefault(...)` BEFORE its own `from backend import
config` line (see the script's own docstring), exactly like
`scripts/verify_phase2.py`. Merely importing it into THIS shared pytest process
(which imports dozens of other test modules that read
`backend.config.IMAGE_STUDIO_LORAS_DIR`) would permanently redirect that
module-level constant for the rest of the session depending on collection
order. So -- like `tests/test_verify_phase1.py` / `test_verify_phase2.py` and
unlike `tests/test_verify_phase0.py` -- this file verifies `verify_phase3.py`
ENTIRELY by running it as a real subprocess (`python scripts/verify_phase3.py`),
exactly as a human / CI would invoke it. A green run here IS the mock-mode demo
`verify_phase3.py` itself is; the real-hardware run (network cable out, real
Flux/ComfyUI/Wan engines) is Phase 8, rows DV-129..DV-165.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "verify_phase3.py"


def test_script_is_syntactically_valid_python():
    # A fast, side-effect-free smoke test (parses, never executes/imports) that
    # catches a typo without paying the full subprocess run below.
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
    # 17 real checks pass, 1 (P3-15 export) is an HONEST skip, none fail.
    assert "PHASE 3 OFFLINE VERIFY: PASS  (17 passed, 1 skipped, 0 failed / 18 checks)" in output, output
    fail_lines = [line for line in output.splitlines() if "[FAIL]" in line]
    assert not fail_lines, fail_lines
    # Every check ran under its stable P3-xx id -- no P3-?? crash placeholder.
    for i in range(1, 19):
        assert f"P3-{i:02d}" in output, f"missing P3-{i:02d} in output:\n{output}"
    assert "P3-??" not in output, output


def test_disclosure_export_is_skipped_not_faked():
    # The whole point of the owner's Task-3.6 scoping decision: the export +
    # disclosure step must be reported as an explicit SKIP (feature absent),
    # NEVER dressed up as a pass. This guards rule 5 of the sandbox workflow.
    result = _run_script()
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    p3_15 = [line for line in output.splitlines() if "P3-15" in line]
    assert p3_15, output
    assert any("[SKIP]" in line for line in p3_15), p3_15
    assert not any("[PASS]" in line for line in p3_15), p3_15
    # ...and the run is explicit that this is the intentional Task-3.6 scope-out.
    assert "Task 3.6" in output and "out of scope" in output, output


def test_stacked_cases_flagged_and_peak_under_budget():
    # A content-level spot check on top of the PASS count: the whole journey
    # stays under the 16GB budget at its per-pass peak, and the design doc's
    # ~13-15GB stacked cases (the exterior geometry pass ~15.5GB + the furnish /
    # restyle Fill band ~13.5GB) are explicitly identified; Place My Furniture's
    # one blend pass (~12.6GB) is below the band since KI-113.
    result = _run_script()
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "Peak VRAM observed: 15.50GB / 16GB budget" in output, output
    # The per-step VRAM table flags the stacked-control cases.
    p3_18 = next((line for line in output.splitlines()
                  if "stacked cases flagged" in line), "")
    for needle in ("furnish", "restyle", "exterior", "15.5GB", "13.5GB"):
        assert needle in p3_18, (needle, p3_18)
    assert "place furniture" not in p3_18, p3_18


def test_swap_and_fallback_asserted_from_logs():
    # The task's "verified from logs" wording: the Flux<->Wan swap ordering and
    # the Q4_K_M OOM fallback both pass, which (per the script) requires their
    # literal server-log lines to have been captured.
    result = _run_script()
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    for cid in ("P3-08", "P3-11"):
        line = next((l for l in output.splitlines() if cid in l and "[" in l), "")
        assert "[PASS]" in line, (cid, line)


def test_running_twice_in_a_row_is_independently_green():
    # Each run boots a fresh in-process app (TestClient) inside its own
    # subprocess, so back-to-back runs must not interfere (no leftover state on
    # disk or in a shared singleton across processes).
    for _ in range(2):
        result = _run_script()
        assert result.returncode == 0, result.stdout + result.stderr


def test_script_never_writes_into_the_real_shared_lora_store():
    # verify_phase3 redirects OFFLINE_AI_IMAGE_STUDIO_LORAS_DIR to a scratch temp
    # dir at import time; staging's optional style-LoRA lookup must never touch
    # (or create anything in) the real backend/products/image_studio/loras/ tree.
    real_store = _REPO_ROOT / "backend" / "products" / "image_studio" / "loras"
    before = {p.name for p in real_store.glob("*")} if real_store.exists() else set()
    result = _run_script()
    assert result.returncode == 0, result.stdout + result.stderr
    after = {p.name for p in real_store.glob("*")} if real_store.exists() else set()
    assert after == before, f"verify_phase3.py polluted the real LoRA store: {after - before}"
