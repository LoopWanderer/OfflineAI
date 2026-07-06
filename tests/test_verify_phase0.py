"""Tests for scripts/verify_phase0.py (Task 0.14 -- Phase 0 offline verify).

The sandbox tier proves the verifier itself: its in-process checks (memory
guard, session-wipe semantics, restart-wipe logic) run for real here, and one
integration test boots the real app under uvicorn and drives every HTTP check
end-to-end -- so a green run of this file IS the mock-mode demo that
`verify_phase0.py` PASSES. The real-hardware run (network cable out, real
engines) is Phase 8, rows DV-036..DV-039.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

# scripts/ is not a package -- load verify_phase0 by path.
_SPEC = importlib.util.spec_from_file_location(
    "verify_phase0", _REPO_ROOT / "scripts" / "verify_phase0.py"
)
verify_phase0 = importlib.util.module_from_spec(_SPEC)
# Register before exec so @dataclass can resolve `cls.__module__` via
# sys.modules (dataclasses looks the module up there during class creation).
sys.modules["verify_phase0"] = verify_phase0
_SPEC.loader.exec_module(verify_phase0)  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# Fast, server-free unit tests (the in-process checks + helpers)
# ---------------------------------------------------------------------------


def test_sample_media_builders_produce_valid_bytes():
    pdf = verify_phase0.make_pdf(["hello", "world"])
    assert pdf.startswith(b"%PDF-1.4") and b"%%EOF" in pdf
    png = verify_phase0.make_png()
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    big = verify_phase0.make_big_png(long_edge=2000)
    from PIL import Image
    import io

    with Image.open(io.BytesIO(big)) as img:
        assert max(img.size) == 2000  # oversized on purpose -> guard must shrink it
    wav = verify_phase0.make_wav(seconds=1.0)
    assert wav[:4] == b"RIFF" and wav[8:12] == b"WAVE"
    assert verify_phase0.make_mp4()[4:8] == b"ftyp"


def test_free_port_prefers_the_requested_port_when_free():
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        free = s.getsockname()[1]
    # The port is free again after the with-block closes it.
    assert verify_phase0._free_port(free) == free


def test_free_port_falls_back_when_requested_is_busy():
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
        busy.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        taken = busy.getsockname()[1]
        chosen = verify_phase0._free_port(taken)
        assert chosen != taken and isinstance(chosen, int)


def test_memory_guard_check_passes_in_process():
    # Pure-Python check: downscale + per-prompt image cap. No server needed.
    result = verify_phase0.check_memory_guard(None, verify_phase0.Context())
    assert result.passed, result.detail
    assert result.check_id == "P0-06"


def test_session_wipe_semantics_check_passes_in_process():
    result = verify_phase0.check_session_wipe_semantics(
        None, verify_phase0.Context()
    )
    assert result.passed, result.detail
    assert result.check_id == "P0-12"


def test_restart_wipe_logic_check_passes_without_a_server():
    # server=None -> the external-mode branch proves lifecycle.wipe_store.
    result = verify_phase0.check_restart_empties_kb(
        None, verify_phase0.Context(), server=None
    )
    assert result.passed, result.detail
    assert result.check_id == "P0-14"


# ---------------------------------------------------------------------------
# Integration: boot the real app under uvicorn and run every HTTP check
# ---------------------------------------------------------------------------


@pytest.fixture
def managed_server(tmp_path):
    """A real `uvicorn backend.main:app` subprocess on a free port."""
    port = verify_phase0._free_port(8000)
    server = verify_phase0.ManagedServer("127.0.0.1", port, tmp_path / "uvicorn.log")
    try:
        server.start()
    except Exception as exc:  # pragma: no cover - surfaced as a clear failure
        log = (tmp_path / "uvicorn.log")
        tail = log.read_text(errors="replace")[-2000:] if log.exists() else "(no log)"
        pytest.fail(f"could not boot the app under uvicorn: {exc}\n{tail}")
    yield server
    server.stop()


def test_full_verify_all_checks_pass_in_mock_mode(managed_server):
    api = verify_phase0.Api(managed_server.base_url, timeout_s=60.0)
    results = verify_phase0.run_checks(api, server=managed_server)

    assert len(results) == 14
    failed = [(r.check_id, r.name, r.detail) for r in results if not r.passed]
    assert not failed, f"checks failed: {failed}"
    # Every check carries the stable P0-xx id (no P0-?? crash placeholders).
    assert all(r.check_id.startswith("P0-") and r.check_id != "P0-??"
               for r in results), [r.check_id for r in results]


def test_main_returns_zero_when_it_boots_its_own_server():
    # End-to-end: main() spawns, checks, restarts, stops, and returns 0.
    assert verify_phase0.main([]) == 0
