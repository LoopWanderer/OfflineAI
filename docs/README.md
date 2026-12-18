# docs/

Start with **`PROJECT_STATUS.md`**. It says where the project stands and what to do next.

| Doc | What |
|---|---|
| `PROJECT_STATUS.md` | the roadmap with every task, its status and who it waits for; state per product and engine; how to resume; next tasks |
| `BRINGUP_LOG.md` | dated log of real-hardware work: what was run, found and fixed |
| `KNOWN_ISSUES.md` | register of every known defect (KI-xxx): severity, location, status |
| `OWNER_DECISIONS.md` | what is open for the owner, the standing rules for the work, and the decisions made and built |
| `DEFERRED_VERIFICATION.md` | the Phase-8 hardware-check ledger (DV-xxx); every sandbox task appended rows; 🐧 marks checks passed on Linux |
| `INSTALL_LINUX.md` | **the install guide**: launchers, llama.cpp CUDA build, ComfyUI setup, mock/real switches, verified results |
| `VRAM_MEASURED.md` | what every job takes on the 16 GB card: peak VRAM, RAM and time, the forced fallbacks, where the model estimates are off (Task 8.4) |
| `MODEL_SOURCES.md` | every model file: source repo, destination, size, license |
| `COMFYUI_CUSTOM_NODES.md` | ComfyUI node packs (with the versions tested), model folders, offline rules |
| `FLUXGYM_SETUP.md` | trainer install (LoRA training) |
| `VERIFY_PHASE0.md` … `VERIFY_PHASE7.md` | per-phase offline acceptance checklists (with `scripts/verify_phaseN.py`; Phases 2, 3, 5, 6 and 7 also run in real mode since KI-148's fix, 2026-12-15); Phase 4's is a retired note, its features were removed |
| `verify_phase6_screenshots/` | reference screenshots for the Phase 6 checklist |
| `ACCEPTANCE.md` | the whole app once before sign-off (Task 9.1): how to run `scripts/acceptance.py` and read its report, and the checklist by hand, product by product |
| `TROUBLESHOOTING.md` | the problems met while building and installing the app, each with its fix (Task 9.3) |
| `LICENSES.md` | the licence of every model, engine and library; what to replace or license before any commercial use (Task 9.3) |
| `SIZE_REPORT.md` | what the install takes on disk against the size targets, what could go, and what the owner chose (Task 9.2, CS) |

Still to be written in Phase 9: `SIZE_REPORT.md`.
