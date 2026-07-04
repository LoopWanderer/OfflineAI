# scripts/

Packaging + per-phase verification scripts (all Windows-first: `.bat` /
plain Python, no Docker, no Node).

| Script | Purpose | Built in |
|---|---|---|
| `demo_model_manager.py` | mock-mode demo: one-product-at-a-time + release-all | Task 0.4 |
| `demo_idle_policy.py` | mock-mode demo: lazy-load + idle-unload (shortened windows) | Task 0.5 |
| `demo_session.py` | mock-mode demo: ephemeral sessions + rolling summary + wipe | Task 0.8 |
| `demo_kb.py` | mock-mode demo: KB add/query/serve/delete/clear + lifecycle wipe | Task 0.9 |
| `download_all.py` | fetch models into `hf_home/` + `models_gguf/` (`--phase N`) | Task 0.12 |
| `build_wheelhouse.bat` | `pip download -r requirements.txt -d wheelhouse` | Task 0.12 |
| `install_offline.bat` | venv + `pip install --no-index` from the wheelhouse | Task 0.12 |
| `verify_phase*.py` | per-phase offline checks (authored 0-7, run for real in Phase 8) | Tasks 0.14, 1.7, 2.10, ... |

