"""Tests for scripts/verify_phase2.py (Task 2.10 -- Phase 2 offline verify).

`verify_phase2.py` redirects the shared LoRA / training-run stores to a
scratch temp dir via `os.environ.setdefault(...)` BEFORE its own `from
backend import config` line (see the script's own docstring), exactly like
`scripts/demo_subject_train.py` / `demo_subject_infer.py`. Merely importing
it into THIS shared pytest process (which collects and imports dozens of
other test modules that read `backend.config.IMAGE_STUDIO_LORAS_DIR`) would
permanently redirect that module-level constant for the rest of the test
session, depending on collection order. So -- like
`tests/test_verify_phase1.py` and unlike `tests/test_verify_phase0.py` --
this file verifies `verify_phase2.py` ENTIRELY by running it as a real
subprocess (`python scripts/verify_phase2.py`), exactly as a human/CI would
invoke it. A green run here IS the mock-mode demo `verify_phase2.py` itself
is; the real-hardware run (network cable out, real engines) is Phase 8,
rows DV-124..DV-128 (plus the per-task rows DV-078..DV-123).
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "verify_phase2.py"


def test_script_is_syntactically_valid_python():
    # A fast, side-effect-free smoke test (parses, never executes/imports)
    # that catches a typo without paying the full subprocess run below.
    source = _SCRIPT_PATH.read_text(encoding="utf-8")
    ast.parse(source, filename=str(_SCRIPT_PATH))


def _run_script(timeout: float = 180.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(_SCRIPT_PATH)],
        cwd=str(_REPO_ROOT), capture_output=True, text=True, timeout=timeout,
    )


def test_full_verify_passes_twentyone_of_twentyone_in_mock_mode():
    result = _run_script()
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "PHASE 2 OFFLINE VERIFY: PASS  (21/21 checks passed)" in output, output
    fail_lines = [line for line in output.splitlines() if "[FAIL]" in line]
    assert not fail_lines, fail_lines
    # Every check ran under its stable P2-xx id -- no P2-?? crash placeholder.
    for i in range(1, 22):
        assert f"P2-{i:02d}" in output, f"missing P2-{i:02d} in output:\n{output}"


def test_every_flux_mode_reports_its_documented_base_and_stays_under_budget():
    # A content-level spot check on top of the PASS/FAIL count: the printed
    # per-mode VRAM table shows the §4.2b-prescribed base for the
    # fp8/Q5_K_S/base-independent representatives, and the whole run stays
    # under the 16GB production budget.
    result = _run_script()
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "Peak VRAM observed: 14.50GB / 16GB budget" in output, output
    expectations = [
        ("Generate: text-to-image (T2I)", "fp8", "image_primary"),
        ("Edit: inpaint (painted mask)", "FLUX.1-Fill-dev fp8", "image_inpaint"),
        ("Edit: upscale 4x (Real-ESRGAN)", "Real-ESRGAN (base-independent)", "image_upscale"),
        ("Sketch-to-image (Q5_K_S + MistoLine/MLSD)", "Q5_K_S", "image_control"),
        ("Face swap (ReActor, base-independent)", "ReActor (base-independent)", "image_faceswap"),
    ]
    for mode, base, key in expectations:
        rows = [line for line in output.splitlines() if line.strip().startswith(mode)]
        assert rows, f"no VRAM table row for {mode!r} in:\n{output}"
        assert base in rows[0] and key in rows[0], (mode, rows[0])


def test_running_twice_in_a_row_is_independently_green():
    # Each run boots a fresh in-process app (TestClient) inside its own
    # subprocess, so back-to-back runs must not interfere with each other
    # (no leftover state on disk or in a shared singleton across processes).
    for _ in range(2):
        result = _run_script()
        assert result.returncode == 0, result.stdout + result.stderr


def test_script_never_writes_into_the_real_shared_lora_store():
    # The LoRA it uploads for Custom-Subject inference (P2-17) must land in
    # the scratch temp dir the script redirects to at import time, NEVER in
    # the real backend/products/image_studio/loras/ tree.
    real_store = _REPO_ROOT / "backend" / "products" / "image_studio" / "loras"
    before = {p.name for p in real_store.glob("*") if p.name != "README.md"}
    result = _run_script()
    assert result.returncode == 0, result.stdout + result.stderr
    after = {p.name for p in real_store.glob("*") if p.name != "README.md"}
    assert after == before, f"verify_phase2.py polluted the real LoRA store: {after - before}"
