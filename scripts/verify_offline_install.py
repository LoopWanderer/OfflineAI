"""Offline-install verifier (Task 0.12).

The "verify imports" step of ``scripts/install_offline.bat`` — kept in Python
so the logic is testable in the sandbox (``dev_phases/01_SANDBOX_WORKFLOW.md``
§3: keep ``.bat`` thin, put logic in a Python entry point). Run after the
offline ``pip install`` on the production machine::

    python scripts/verify_offline_install.py           # core checks
    python scripts/verify_offline_install.py --require-models --phase 1

What it verifies, in tiers:

1. **Offline env** — ``HF_HUB_OFFLINE=1``, ``TRANSFORMERS_OFFLINE=1``, and
   ``HF_HOME`` are set (importing ``backend.config`` sets them; the check
   confirms the process actually carries them).
2. **Core imports** — the packages the app needs to boot, ending with the
   definitive ``import backend.main`` (if that succeeds the FastAPI app can
   start). A failure here is fatal (exit 1).
3. **Knowledge-Base / heavy imports** — sentence-transformers, faster-whisper,
   pypdf/pdfplumber/python-docx, OpenCV. Reported but NOT fatal by default
   (some are added by later phases; ``--strict`` makes them fatal too).
4. **Model files** (optional, ``--require-models``) — reuses
   ``scripts/download_all.py``'s integrity check for the selected phase.

Exit code 0 = every required tier passed; 1 = a required check failed.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import sys
from dataclasses import dataclass
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS_DIR.parent))  # repo root -> `import backend...`
sys.path.insert(0, str(_SCRIPTS_DIR))          # this dir -> `import download_all`

from backend import config  # noqa: E402  (sets the offline env switches)

# Core packages the app imports to boot. `import backend.main` at the end is
# the definitive check — it transitively pulls fastapi/faiss/numpy/etc. The
# explicit list in front of it just yields clearer per-package diagnostics.
# An entry may be a tuple of alternative import names (any one satisfies it —
# e.g. python-multipart exposes both `python_multipart` and the older
# `multipart`; we prefer the new name to avoid its deprecation warning).
CORE_IMPORTS: tuple = (
    "fastapi",
    "uvicorn",
    "httpx",
    ("python_multipart", "multipart"),  # python-multipart
    "PIL",             # pillow
    "numpy",
    "faiss",           # faiss-cpu
    "psutil",
    "pynvml",
    "backend.config",
    "backend.main",    # definitive: the whole app import graph
)

# Second-tier imports (KB ingestion + embeddings + transcription). Present in
# requirements.txt from Phase 0; reported but non-fatal by default because a
# broken heavy wheel shouldn't block the core-serving smoke test, and later
# phases add more (torch, diffusers, ...).
KB_IMPORTS: tuple[str, ...] = (
    "sentence_transformers",  # bge-m3
    "faster_whisper",         # transcription
    "pypdf",
    "pdfplumber",
    "docx",                   # python-docx
    "cv2",                    # opencv-python-headless
)


@dataclass(frozen=True)
class CheckLine:
    ok: bool
    label: str
    detail: str


def check_offline_env() -> list[CheckLine]:
    """Confirm the offline runtime switches are set (config sets them)."""
    lines: list[CheckLine] = []
    expected = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        **config.NO_REPORTING_ENV,
    }
    for name, want in expected.items():
        got = os.environ.get(name)
        lines.append(
            CheckLine(got == want, f"env {name}={want}",
                      "ok" if got == want else f"is {got!r}")
        )
    hf_home = os.environ.get("HF_HOME")
    lines.append(
        CheckLine(bool(hf_home), "env HF_HOME set",
                  hf_home or "NOT SET")
    )
    return lines


def check_imports(names: tuple) -> list[CheckLine]:
    """Try to import each module; report ok/failure without raising.

    An entry may be a single module name or a tuple of alternatives (any one
    importing satisfies the check); the label uses the first (preferred) name.
    """
    lines: list[CheckLine] = []
    for entry in names:
        alternatives = (entry,) if isinstance(entry, str) else tuple(entry)
        label = f"import {alternatives[0]}"
        last_exc: Exception | None = None
        for name in alternatives:
            try:
                importlib.import_module(name)
                last_exc = None
                break
            except Exception as exc:  # ImportError or a deeper failure
                last_exc = exc
        if last_exc is None:
            lines.append(CheckLine(True, label, "ok"))
        else:
            lines.append(
                CheckLine(False, label, f"{type(last_exc).__name__}: {last_exc}")
            )
    return lines


def check_models(phase: int) -> list[CheckLine]:
    """Reuse download_all's integrity check for the selected phase."""
    import download_all  # local import so a broken import here isn't fatal to tier 1/2

    models = download_all.models_for_phase(phase)
    _, results = download_all.run_integrity_check(download_all.checked_models(models))
    lines: list[CheckLine] = []
    for r in results:
        actual = download_all.human(r.actual_bytes) if r.actual_bytes is not None else "MISSING"
        lines.append(CheckLine(r.ok, f"model {r.label}", f"{actual} ({r.detail})"))
    return lines


def _print_tier(title: str, lines: list[CheckLine]) -> bool:
    print(f"\n[{title}]")
    for line in lines:
        mark = "OK  " if line.ok else "FAIL"
        print(f"  {mark} {line.label} — {line.detail}")
    return all(line.ok for line in lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--phase", type=int, default=1,
                        help="phase whose model set to check with --require-models")
    parser.add_argument("--require-models", action="store_true",
                        help="fail if the phase's model files are missing/incomplete")
    parser.add_argument("--strict", action="store_true",
                        help="treat KB/heavy import failures as fatal too")
    args = parser.parse_args(argv)

    print("OFFLINE AI — offline install verification")
    print(f"  python: {sys.version.split()[0]}  ({sys.executable})")
    print(f"  EXECUTION_MODE={config.EXECUTION_MODE}")

    env_ok = _print_tier("1. offline environment", check_offline_env())
    core_ok = _print_tier("2. core imports (app boot)", check_imports(CORE_IMPORTS))
    kb_lines = check_imports(KB_IMPORTS)
    kb_ok = _print_tier("3. knowledge-base / heavy imports", kb_lines)

    models_ok = True
    if args.require_models:
        models_ok = _print_tier(f"4. model files (through phase {args.phase})",
                                check_models(args.phase))

    required_ok = env_ok and core_ok
    if args.strict:
        required_ok = required_ok and kb_ok
    if args.require_models:
        required_ok = required_ok and models_ok

    print("\n" + "=" * 60)
    if required_ok:
        launcher = "start_offline_ai.bat" if os.name == "nt" else "./start_offline_ai.sh"
        print("VERIFY: PASS — the offline install is ready. "
              f"Run {launcher}.")
        if not kb_ok and not args.strict:
            print("  (note: some KB/heavy imports failed — fine if those "
                  "phases aren't installed yet; re-run with --strict to enforce.)")
        return 0
    print("VERIFY: FAIL — see the FAIL lines above.")
    if not core_ok:
        if os.name == "nt":
            print("  Core imports failed: re-run scripts\\install_offline.bat "
                  "(pip install --no-index --find-links=.\\wheelhouse -r requirements.txt).")
        else:
            print("  Core imports failed: re-run scripts/install_offline.sh "
                  "(pip install --no-index --find-links=./wheelhouse -r requirements.txt).")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
