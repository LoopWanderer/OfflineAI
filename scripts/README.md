# scripts/

Packaging + per-phase verification scripts (all Windows-first: `.bat` /
plain Python, no Docker, no Node).

| Script | Purpose | Built in |
|---|---|---|
| `demo_model_manager.py` | mock-mode demo: one-product-at-a-time + release-all | Task 0.4 |
| `demo_idle_policy.py` | mock-mode demo: lazy-load + idle-unload (shortened windows) | Task 0.5 |
| `demo_session.py` | mock-mode demo: ephemeral sessions + rolling summary + wipe | Task 0.8 |
| `demo_kb.py` | mock-mode demo: KB add/query/serve/delete/clear + lifecycle wipe | Task 0.9 |
| `demo_visual_packs.py` | mock-mode demo: optional visual packs — flags off (no change), SigLIP-2 find-by-look, ColQwen VLM-unload swap sequence | Task 0.13 |
| `demo_kb_grounding.py` | mock-mode demo: Text Hub KB grounding with automatic fallback — model-only (empty KB) vs grounded + attributed (after adding the doc), the relevance-floor fallback, image grounding, and no toggle | Task 1.3 |
| `demo_music.py` | mock-mode demo: Make Music — text→instrumental, +lyrics→sung, retake/repaint/extend on a prior result, and the "your vocal + generated backing" mix; VRAM loads on submit and returns to baseline on leave | Task 5.5 |
| `test_vlm.py` | acceptance: text + image prompt through the VLM (mock here, real on GPU) | Task 0.6 |
| `test_kb_ingest.py` | acceptance: ingest one of each media type (doc/image/video/audio) with visible progress + a query per type + grounded image answer | Task 0.10 |
| `download_all.py` | fetch models into `hf_home/` + `models_gguf/` (`--phase N`, `--packs`, `--dry-run`, `--check-only`) | Task 0.12 / 0.13 |
| `build_wheelhouse.bat` | `pip download -r requirements.txt -d wheelhouse` (dev machine) | Task 0.12 |
| `install_offline.bat` | venv + `pip install --no-index` from the wheelhouse (prod machine) | Task 0.12 |
| `verify_offline_install.py` | offline import/app-boot + model-file check (called by `install_offline.bat`) | Task 0.12 |
| `demo_packaging.py` | mock-mode demo: download plan + gated notes + integrity check (fail/green) + verifier | Task 0.12 |
| `verify_phase0.py` | Phase-0 offline verification: boots the app + prints PASS/FAIL for 14 API-level checks (dashboard, meters, VLM text+streaming, memory guard, KB ingest/query/delete/clear, session wipe, Release VRAM, restart empties KB) — pairs with `docs/VERIFY_PHASE0.md` | Task 0.14 |
| `verify_phase1.py` | Phase-1 (Text Hub) offline verification: boots the app in-process + prints PASS/FAIL for 13 API-level checks (personas + routing, chat streaming/recall, persona-switch clear, seven-language translation, essay + 2-chapter novel, KB-grounded answer offline, chatbot/service idle unload, Release VRAM, session wipe, peak VRAM) — pairs with `docs/VERIFY_PHASE1.md` | Task 1.7 |
| `verify_phase*.py` | later per-phase offline checks (authored in-phase, run for real in Phase 8) | Tasks 2.10, 3.7, ... |

