"""Tests for scripts/verify_offline_install.py (Task 0.12).

The verifier is the "verify imports" step of install_offline.bat, kept in
Python so it's testable in the sandbox (01_SANDBOX_WORKFLOW.md §3). The core
import tier (ending in `import backend.main`) runs for real here — the whole
app import graph is exercised; only the real Windows venv/pip-install and the
model weights are deferred (ledger DV-029, DV-030).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import verify_offline_install as voi  # noqa: E402


def test_check_imports_reports_ok_and_failures():
    lines = {c.label: c for c in voi.check_imports(("os", "sys", "no_such_mod_xyz"))}
    assert lines["import os"].ok is True
    assert lines["import sys"].ok is True
    assert lines["import no_such_mod_xyz"].ok is False
    assert "ModuleNotFoundError" in lines["import no_such_mod_xyz"].detail


def test_core_imports_end_with_backend_main():
    # `import backend.main` is the definitive "the app can boot" check.
    assert voi.CORE_IMPORTS[-1] == "backend.main"
    assert "backend.config" in voi.CORE_IMPORTS
    assert "fastapi" in voi.CORE_IMPORTS
    assert "faiss" in voi.CORE_IMPORTS


def test_core_imports_all_present_in_this_sandbox():
    # The sandbox has the Phase-0 core wheels installed, so the whole core
    # tier — including importing the FastAPI app — must pass for real.
    results = voi.check_imports(voi.CORE_IMPORTS)
    failed = [c.label for c in results if not c.ok]
    assert failed == [], f"core imports failed: {failed}"


def test_check_offline_env_pass_and_fail(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", "/some/cache")
    assert all(c.ok for c in voi.check_offline_env())

    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.delenv("HF_HOME", raising=False)
    lines = {c.label: c for c in voi.check_offline_env()}
    assert lines["env HF_HUB_OFFLINE=1"].ok is False
    assert lines["env HF_HOME set"].ok is False


def test_main_core_tier_passes_in_sandbox(capsys):
    # env is set by importing backend.config; core wheels are installed.
    rc = voi.main([])
    out = capsys.readouterr().out
    assert rc == 0
    assert "VERIFY: PASS" in out


def test_main_strict_fails_when_heavy_wheels_absent(capsys, monkeypatch):
    # Simulate sentence-transformers / faster-whisper being absent (rather
    # than assuming this sandbox's venv never has them installed -- Task
    # 0.10 lists both as plain requirements.txt dependencies, so a fully
    # provisioned venv legitimately has them) -- --strict (which makes the
    # KB tier fatal) must fail honestly when a heavy wheel is missing.
    real_import_module = voi.importlib.import_module

    def fake_import_module(name, *args, **kwargs):
        if name in ("sentence_transformers", "faster_whisper"):
            raise ImportError(f"simulated missing wheel: {name}")
        return real_import_module(name, *args, **kwargs)

    monkeypatch.setattr(voi.importlib, "import_module", fake_import_module)
    rc = voi.main(["--strict"])
    assert rc == 1
    assert "VERIFY: FAIL" in capsys.readouterr().out


def _empty_model_caches(tmp_path, monkeypatch):
    # Hermetic: the real models_gguf/ + hf_home/ may be populated on a GPU box.
    from backend import config

    monkeypatch.setattr(config, "MODELS_GGUF_DIR", tmp_path / "models_gguf")
    monkeypatch.setattr(config, "HF_HOME_DIR", tmp_path / "hf_home")


def test_require_models_fails_when_weights_absent(capsys, tmp_path, monkeypatch):
    _empty_model_caches(tmp_path, monkeypatch)
    rc = voi.main(["--require-models", "--phase", "1"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "model" in out.lower()


def test_check_models_reuses_download_all_and_reports_missing(tmp_path, monkeypatch):
    _empty_model_caches(tmp_path, monkeypatch)
    lines = voi.check_models(1)
    assert lines and all(not c.ok for c in lines)  # nothing downloaded in sandbox


# ---------------------------------------------------------------------------
# requirements.txt (KI-080)
# ---------------------------------------------------------------------------

_REQUIREMENTS = Path(__file__).resolve().parent.parent / "requirements.txt"


def _active_requirements() -> dict:
    """{distribution name (lower-case, extras dropped): specifier text} for
    every uncommented line of requirements.txt."""
    import re

    out = {}
    for raw in _REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.match(r"^([A-Za-z0-9._-]+)(\[[^\]]*\])?\s*(.*)$", line)
        assert m, f"unparseable requirements line: {raw!r}"
        out[m.group(1).lower()] = m.group(3).strip()
    return out


def test_requirements_list_the_lazily_imported_audio_packages():
    # Real-mode code imports this lazily (music mix + Storyforge narration:
    # pydub), so nothing fails until real mode. soundfile left with Acting
    # Coach on 2026-12-08.
    active = _active_requirements()
    assert "pydub" in active
    for gone in ("soundfile", "python-pptx", "scipy", "matplotlib"):
        assert gone not in active, gone


def test_every_active_requirement_is_version_bounded():
    active = _active_requirements()
    unpinned = sorted(name for name, spec in active.items() if not spec)
    assert unpinned == []
    assert active["av"] == "<19"  # KI-083's known-bad bound stays as it is
    # Compatible-release pins everywhere else.
    assert all(spec.startswith("~=") for name, spec in active.items() if name != "av")
