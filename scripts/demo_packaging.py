"""Mock-mode demo for Task 0.12 — offline packaging pipeline.

Run from the repo root:

    python scripts/demo_packaging.py

Walks the whole packaging pipeline in the Claude Code on web sandbox (no GPU,
no weights, no network — dev_phases/01_SANDBOX_WORKFLOW.md §5). It shows:

1. the `--phase 1` download plan (the three required models, config-consistent
   target paths);
2. the `--phase 2` gated extension (the Flux stack) with its one-time HF
   login/license notes;
3. the integrity check FAILing honestly against an empty temp model tree;
4. the SAME integrity check going GREEN against a fabricated temp model tree
   (proving the check works — the sandbox can't download the real GB files);
5. the offline-install verifier's core tier passing (`import backend.main`).

The `.bat` scripts (build_wheelhouse / install_offline) are authored but not
executed here — they are Windows-only; Phase 8 runs them for real.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS.parent))
sys.path.insert(0, str(_SCRIPTS))

import download_all  # noqa: E402
import verify_offline_install as voi  # noqa: E402


def rule(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def main() -> int:
    rule("1. `download_all.py --phase 1 --dry-run` — the required model set")
    print(download_all.format_plan(1, download_all.models_for_phase(1)))

    rule("2. `download_all.py --phase 2 --dry-run` — gated Flux extension")
    # Just the models introduced at phase 2, to spotlight the gated notes.
    p1 = {m.key for m in download_all.models_for_phase(1)}
    new_in_p2 = [m for m in download_all.models_for_phase(2) if m.key not in p1]
    print(download_all.format_plan(2, new_in_p2))

    rule("3. integrity check with NO weights on disk (honest FAIL)")
    import tempfile

    # An empty temp tree, not this machine's model folders: on a machine that
    # has the Phase-1 models the check would (rightly) pass (KI-138).
    with tempfile.TemporaryDirectory() as empty:
        empty_path = Path(empty)
        bare = download_all.models_for_phase(1, download_all.build_manifest(
            models_gguf_dir=empty_path / "models_gguf", hf_home_dir=empty_path / "hf_home"))
        ok, results = download_all.run_integrity_check(bare)
        print(download_all.format_check(bare, results))
    assert ok is False, "expected a FAIL with no weights present"

    rule("4. integrity check against a fabricated temp model tree (GREEN)")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        gguf = tmp_path / "models_gguf"
        hf = tmp_path / "hf_home"
        # Tiny stand-in files with a matching tiny manifest so the check goes
        # green without writing multi-GB fixtures.
        fake = [
            download_all.ModelDownload(
                key="vlm", title="VLM (fabricated)",
                repo_id="ggml-org/Qwen2.5-VL-7B-Instruct-GGUF",
                kind="gguf_files", phase_introduced=0, license="x", dest_dir=gguf,
                gguf_files=(
                    download_all.GgufFile("backbone.gguf", ("backbone.gguf",), 16, 16),
                    download_all.GgufFile("mmproj.gguf", ("mmproj.gguf",), 8, 8),
                ),
            ),
            download_all.ModelDownload(
                key="embeddings", title="bge-m3 (fabricated)", repo_id="BAAI/bge-m3",
                kind="hf_snapshot", phase_introduced=0, license="x", hf_home=hf,
                sentinels=(download_all.SnapshotSentinel(("pytorch_model.bin",), 12, 12),),
            ),
        ]
        (gguf).mkdir(parents=True, exist_ok=True)
        (gguf / "backbone.gguf").write_bytes(b"\0" * 16)
        (gguf / "mmproj.gguf").write_bytes(b"\0" * 8)
        snap = download_all.hf_cache_repo_dir(hf, "BAAI/bge-m3") / "snapshots" / "rev"
        snap.mkdir(parents=True, exist_ok=True)
        (snap / "pytorch_model.bin").write_bytes(b"\0" * 12)

        ok2, results2 = download_all.run_integrity_check(fake)
        print(download_all.format_check(fake, results2))
        assert ok2 is True, "fabricated tree should pass"

    rule("5. offline-install verifier — core tier (import backend.main)")
    env_ok = all(c.ok for c in voi.check_offline_env())
    core = voi.check_imports(voi.CORE_IMPORTS)
    for line in core:
        print(f"  {'OK  ' if line.ok else 'FAIL'} {line.label} — {line.detail}")
    core_ok = all(c.ok for c in core)
    print(f"\noffline env set: {env_ok}   core imports (app boot): {core_ok}")
    assert env_ok and core_ok, "core verifier tier should pass in the sandbox"

    rule("DONE — packaging pipeline dry-run-verified in the sandbox")
    print("Real download / wheelhouse / offline install run in Phase 8 "
          "(docs/DEFERRED_VERIFICATION.md DV-025..DV-030).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
