# scripts/

Packaging, download, smoke-test and per-phase verification scripts: plain Python plus `.bat`
(Windows, the design target) and `.sh` (Linux bring-up) launchers. No Docker, no Node.

The table below lists the Phase 0–1 scripts. Later phases added one `demo_<feature>.py` (mock-mode
demo) and one `verify_phaseN.py` per phase; each script's docstring says what it does. The
Phase 8 hardware bring-up scripts are listed in the second table.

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

## Hardware bring-up (Phase 8)

How to use these, stage by stage: `docs/INSTALL_LINUX.md`. Results: `docs/BRINGUP_LOG.md`.

| Script | Purpose |
|---|---|
| `install_offline.sh`, `build_wheelhouse.sh` | Linux mirrors of the `.bat` files |
| `build_llama_cpp_linux.sh` | build `llama-server` with CUDA from source and bundle the CUDA runtime into `engines/llama_cpp/lib/` |
| `setup_comfyui_linux.sh` | clone ComfyUI, create its venv, install the ten custom-node packs at the tested commits (`LATEST=1`: upstream master), apply `patches/` |
| `patches/<pack>-*.patch` | local fixes to upstream node packs (today: `x-flux-comfyui-attn-mask.patch`, KI-088) |
| `download_comfy_models.py` | every ComfyUI model file the recipes use: `--list` shows status; download with `--group` / `--only` |
| `check_workflows.py` | validate every recipe against a running ComfyUI's `/object_info` without executing (node types, inputs, links, model filenames) |
| `localize_comfyui_venv.sh` | copy ComfyUI's venv to local disk for fast starts on network storage (RunPod) |
| `test_comfy_driver.py` | driver round-trip: start ComfyUI headless, run `trivial.json`, fetch the image, stop |
| `test_generate.py` | Generate matrix on real FLUX: `t2i`, `i2i`, `reference --control depth|canny|pose`, `reference-all`, `oom-fallback`, `all`. Options: `--timeout S` (default 1800; a longer value also raises the driver's per-prompt limit, `COMFY_EXECUTION_TIMEOUT_S`, for the run), `--seed N`, `--size WxH`, `--prompt TEXT`, `--image P [P ...]` (one run per photo), `--ip-weight W [W ...]`, `--ip-adapter FILE` (one run per IP-Adapter strength, models kept loaded), `--out DIR` (save the results), `--verbose` (backend log lines with timestamps) |
| `test_edit.py` | Edit matrix: inpaint, outpaint, replacebg, removebg, upscale, facerestore. `--timeout S` (default 1800; a longer value also raises the driver's per-prompt limit, `COMFY_EXECUTION_TIMEOUT_S`, for the run) |
| `test_sketch_style.py` | sketch / style matrix: `sketch-mistoline`, `sketch-union`, `style-cn`, `style-stacked`, `style-oom`, `all`. Options: `--image`, `--style-ref`, `--timeout S` (default 1800; a longer value also raises the driver's per-prompt limit for the run), `--seed N`, `--prompt TEXT`, `--ip-adapter FILE [FILE ...]` and `--ip-weight W [W ...]` (style-reference cases; one job per file × strength), `--out DIR`. `style-stacked` ran for real on 2026-12-09; the sketch cases and `style-cn` not yet |
| `test_staging.py` | Virtual Staging through the real endpoints, one job per command: `furnish`, `restyle`, `exterior` (`--image ROOM`, optional `--reference REF`, a style reference the VLM describes for the prompt, `--style`, `--room`, `--palette`, `--lora`), `place` (`--image ROOM --furniture PIECE`, `--mask MASK` or `--mask-box L,T,R,B`, `--object`, `--placement`; prints how many pixels outside the mask changed, must be 0) and `multiview` (`--image STAGED --angles N`). Options: `--timeout S` (default 1800; also raises the driver's per-prompt limit; a cold job wants ~3600), `--seed N`, `--size PX` (the structure working long edge), `--out DIR` (result, the job's intermediate files such as the band mask or the pasted room, source/line/depth maps, meta JSON), `--expect-q4km` (fail unless the job finished on the Q4_K_M fallback with every pass on Q4_K_M). It prints the VLM's floor and reference descriptions and the prompt. Needs `structure=real` as well as `comfy=real` (KI-108), and `vlm=real` for furnish/restyle (it warns otherwise). Every case ran for real on 2026-12-10/11 (BRINGUP_LOG) |
| `test_storyforge_ip.py` | Storyforge character consistency: page 1 on fp8 becomes the reference, later pages stack the IP-Adapter on Q5_K_S. Options: `--style ID`, `--character`, `--scene ...`, `--reference PATH`, `--ip-adapter FILE [FILE ...]`, `--ip-weight W [W ...]` (the later pages render once per file × strength), `--out DIR`, `--verbose`. Ran for real on 2026-12-09 (pixar_3d) |
| `test_tryon.py`, `test_subject_infer.py` | the next Image Studio matrices (not yet run for real) |

Run the `test_*.py` matrices with `OFFLINE_AI_COMPONENT_MODES=comfy=real` (`comfy=real,structure=real,vlm=real` for
`test_staging.py`); only one ComfyUI can
run at a time (port 8188), so run them one after another.
