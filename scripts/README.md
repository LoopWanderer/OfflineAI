# scripts/

Packaging, download, smoke-test and per-phase verification scripts: plain Python plus `.bat`
(Windows, the design target) and `.sh` (Linux bring-up) launchers. No Docker, no Node.

The table below lists the Phase 0–1 scripts. Later phases added one `demo_<feature>.py` (mock-mode
demo) and one `verify_phaseN.py` per phase (none for Phase 4 since its features were removed); Virtual Staging's demos are named `<feature>_demo.py`
(`staging_structure_demo.py`, `staging_demo.py`, `place_furniture_demo.py`, `multiview_demo.py`,
`finishing_demo.py`). Each script's docstring says what it does. All 34 pass in mock mode (2026-12-12,
after the KI-095 and KI-138 fixes). The Phase 8 hardware bring-up scripts are listed in the second table.

| Script | Purpose | Built in |
|---|---|---|
| `demo_model_manager.py` | mock-mode demo: one-product-at-a-time + release-all | Task 0.4 |
| `demo_idle_policy.py` | mock-mode demo: lazy-load + idle-unload (shortened windows) | Task 0.5 |
| `demo_session.py` | mock-mode demo: ephemeral sessions + rolling summary + wipe | Task 0.8 |
| `demo_kb.py` | mock-mode demo: KB add/query/serve/delete/clear + lifecycle wipe | Task 0.9 |
| `demo_visual_packs.py` | mock-mode demo: optional visual packs — flags off (no change), SigLIP-2 find-by-look, ColQwen VLM-unload swap sequence | Task 0.13 |
| `demo_kb_grounding.py` | mock-mode demo: Text Hub KB grounding with automatic fallback — model-only (empty KB) vs grounded + attributed (after adding the doc), the relevance-floor fallback, image grounding, and the "Use Knowledge Base" switch (off by default; Chatbot and Essay only) | Task 1.3 |
| `demo_music.py` | mock-mode demo: Make Music — text→instrumental, +lyrics→sung, retake/repaint/extend on a prior result, and the "your vocal + generated backing" mix; VRAM loads on submit and returns to baseline on leave | Task 5.5 |
| `test_vlm.py` | acceptance: text + image prompt through the VLM (mock here, real on GPU). `--image PATH` asks about a local photo instead of the generated red circle; `--stream` uses the streaming API | Task 0.6 |
| `test_kb_ingest.py` | acceptance: ingest one of each media type (doc/image/video/audio) with visible progress + a query per type + grounded image answer. `--keep` keeps the temp KB store | Task 0.10 |
| `download_all.py` | fetch models into `hf_home/`, `models_gguf/` and `engines/fluxgym/models/` (`--phase N`, `--packs`, `--only KEY`, `--dry-run`/`--list`, `--check-only`, `--models-dir`, `--hf-home`) | Task 0.12 / 0.13 |
| `build_wheelhouse.bat` | `pip download -r requirements.txt -d wheelhouse` (dev machine) | Task 0.12 |
| `install_offline.bat` | venv + `pip install --no-index` from the wheelhouse (prod machine) | Task 0.12 |
| `verify_offline_install.py` | offline import/app-boot + model-file check (called by `install_offline.bat`; `--phase N`, `--require-models`, `--strict`) | Task 0.12 |
| `demo_packaging.py` | mock-mode demo: download plan + gated notes + integrity check (fail/green) + verifier | Task 0.12 |
| `verify_phase0.py` | Phase-0 offline verification: boots the app + prints PASS/FAIL for 14 API-level checks (dashboard, meters, VLM text+streaming, memory guard, KB ingest/query/delete/clear, session wipe, Release VRAM, restart empties KB) — pairs with `docs/VERIFY_PHASE0.md` | Task 0.14 |
| `verify_phase1.py` | Phase-1 (Text Hub) offline verification: boots the app in-process + prints PASS/FAIL for 13 API-level checks (personas + routing, chat streaming/recall, persona-switch clear, seven-language translation, essay + 2-chapter novel, KB-grounded answer offline, chatbot/service idle unload, Release VRAM, session wipe, peak VRAM) — pairs with `docs/VERIFY_PHASE1.md` | Task 1.7 |
| `verify_phase*.py` | later per-phase offline checks (authored in-phase, run for real in Phase 8; none has run in real mode yet, and as written they can't pass there, KI-148): Phase 2 has 20 checks, 3 has 18, 5 has 13, 6 has 9, 7 has 9 (Phase 4's script went with Image-to-3D on 2026-12-12) | Tasks 2.10, 3.7, ... |
| `mock_fluxgym.py` | not run by hand: the stand-in trainer that Custom Subject's training launches as a real subprocess in mock mode (`fluxgym=mock`), printing kohya-shaped log lines | Task 2.7 |

## Hardware bring-up (Phase 8)

How to use these, stage by stage: `docs/INSTALL_LINUX.md`. Results: `docs/BRINGUP_LOG.md`.

| Script | Purpose |
|---|---|
| `install_offline.sh`, `build_wheelhouse.sh` | Linux mirrors of the `.bat` files |
| `build_llama_cpp_linux.sh` | build `llama-server` with CUDA from source and bundle the CUDA runtime into `engines/llama_cpp/lib/` |
| `setup_comfyui_linux.sh` | clone ComfyUI, create its venv, install the nine custom-node packs at the tested commits (`LATEST=1`: upstream master), apply `patches/` |
| `patches/<pack>-*.patch` | local fixes to upstream node packs: `x-flux-comfyui-attn-mask.patch` (KI-088). (PuLID-Flux's patch left with the pack on 2026-12-12.) |
| `download_comfy_models.py` | every ComfyUI model file the recipes and node packs use (43 entries in 10 groups): `--list` shows status, `--check` exits 1 if a selected file is missing; download with `--group` / `--only` |
| `model_store.py` | not run by hand: the optional model store the two downloaders use (`model_store.local` or `OFFLINE_AI_MODEL_STORE`: files go to another disk, a symlink stays at the usual path; `MODEL_SOURCES.md`) |
| `check_workflows.py` | validate every recipe against a running ComfyUI's `/object_info` without executing (node types, inputs, links, model filenames). Options: `--host`, `--port`, `--object-info FILE`, `--save-object-info FILE`, `--only STEM`, `-q`. Starting ComfyUI by hand for it: `docs/INSTALL_LINUX.md` §4a |
| `localize_comfyui_venv.sh` | copy ComfyUI's venv to local disk for fast starts on network storage (RunPod) |
| `test_comfy_driver.py` | driver round-trip: start ComfyUI headless, run `trivial.json` (or `--workflow PATH`), fetch the image, stop |
| `test_generate.py` | Generate matrix on real FLUX: `t2i`, `i2i`, `reference --control depth|canny|pose`, `reference-all`, `oom-fallback`, `all`. Options: `--timeout S` (default 1800; a longer value also raises the driver's per-prompt limit, `COMFY_EXECUTION_TIMEOUT_S`, for the run), `--seed N`, `--size WxH`, `--prompt TEXT`, `--image P [P ...]` (one run per photo), `--ip-weight W [W ...]` (one run per IP-Adapter strength, models kept loaded), `--ip-adapter FILE` (the IP-Adapter checkpoint; default `config.IMAGE_STUDIO_GEN_IP_ADAPTER`, v2), `--out DIR` (save the results), `--verbose` (backend log lines with timestamps) |
| `test_edit.py` | Edit matrix: inpaint, outpaint, replacebg, removebg, upscale, facerestore. `--image P`, `--out DIR` (each sub-mode's result), `--prompt TEXT` (inpaint, outpaint, replacebg), `--mask PATH` (a painted inpaint mask, white = regenerate; the built-in ellipse lands on a face in a portrait), `--strength S` (face restore), `--seed N` (pinned in the script's process: the Edit endpoints have no seed field), `--timeout S` (default 1800; a longer value also raises the driver's per-prompt limit, `COMFY_EXECUTION_TIMEOUT_S`, for the run) |
| `test_sketch_style.py` | sketch / style matrix: `sketch-mistoline`, `sketch-union`, `style-cn`, `style-stacked`, `style-oom`, `all`. Options: `--image`, `--style-ref`, `--timeout S` (default 1800; a longer value also raises the driver's per-prompt limit for the run), `--seed N`, `--prompt TEXT`, `--ip-adapter FILE [FILE ...]` and `--ip-weight W [W ...]` (style-reference cases; one job per file × strength), `--out DIR`. `style-stacked` ran for real on 2026-12-09; the sketch cases and `style-cn` not yet |
| `test_staging.py` | Virtual Staging through the real endpoints, one job per command: `furnish`, `restyle`, `exterior` (`--image ROOM`, optional `--reference REF`, a style reference the VLM describes for the prompt, `--style`, `--room`, `--palette`, `--lora`), `place` (`--image ROOM --furniture PIECE`, `--mask MASK` or `--mask-box L,T,R,B`, `--object`, `--placement`; prints how many pixels outside the mask changed, must be 0), `multiview` (`--image STAGED --angles N`), and the finishing steps on a given image: `touchup` (`--mask` or `--touch-box L,T,R,B`, `--prompt`), `touchup-fp8` (the same mask through Edit's fp8 inpaint, for comparison), `upscale` (`--scale 2|4`) and `sweep` (the camera clip). `--then STEP...` chains finishing steps on the staged result in the same process (the base stays warm), `--refine N` re-runs the mode N more times without a reload (`--refine-styles` cycles presets; `--refine-same-seed` keeps `--seed` for each instead of stepping it) and `--aspects lawn facade sky` picks exterior aspects. Options: `--timeout S` (default 1800; also raises the driver's per-prompt limit; a cold job wants ~3600), `--seed N`, `--size PX` (the structure working long edge), `--out DIR` (result, the job's intermediate files such as the band mask or the pasted room, source/line/depth maps, meta JSON), `--expect-q4km` (fail unless the job finished on the Q4_K_M fallback with every pass on Q4_K_M). It prints the VLM's floor and reference descriptions and the prompt. Needs `structure=real` as well as `comfy=real` (KI-108), and `vlm=real` for furnish/restyle (it warns otherwise). Every case ran for real on 2026-12-10/11 (BRINGUP_LOG) |
| `test_tryon.py` | Try-on matrix: `p1g1`, `p1g2`, `p2g1`, `p2g2`, `manual`, `mask`, `designer`, `all` (several at once run in one process). Options: `--timeout S` (default 1800, KI-090; also raises the driver's per-prompt limit), `--seed N` (the try-on API has no seed field, so it pins the service's edit seed in this process), `--person`/`--person2`, `--garment`/`--garment2`, `--garment2-category`, `--masks DIR` (painted masks `person{1,2}_{upper,lower,overall}.png`; every try-on case then uses them, the automatic mask being KI-049's), `--design-prompt`/`--design-category`, `--out DIR` (results, inputs, masks, meta) |
| `test_subject_infer.py` | Custom Subject inference: `none`, `lora`, `strengths`, `upload`, `404`, `switch` (VLM captioning of ≥ 3 photos, then a render: DV-116; needs `vlm=real`), `release` (a render, then `POST /api/vram/release`: DV-073), `all`. Options: `--timeout S` (default 1800, KI-090), `--seed N`, `--prompt TEXT`, `--lora-id ID`, `--upload-file PATH` with `--trigger`/`--label` (a real LoRA; later cases in the run use it), `--strengths W ...`, `--caption-image P ...`, `--out DIR`, `--verbose`. The upload slot caps files at 512 MB |
| `bringup/measure.sh` | run one GPU job and record it: `measure.sh <label> <command...>` prints wall time, the card's peak VRAM (`nvidia-smi` every `INTERVAL` s, default 2; GB = MiB ÷ 1000) and the cgroup's peak RSS, and keeps the output in `~/bringup_inputs/runs/<label>.{out,summary}`. It refuses to start unless the card is idle and ports 8000, 8188 and 8080 are free |
| `bringup/make_inputs.sh` | make the Virtual Staging bring-up photos (three empty rooms, two furnished rooms, two houses, the armchair, the sofa, the art-deco reference) with the app's FLUX Generate at seed 20261210, into `~/bringup_inputs/staging/inputs/` (outside the repo); `make_inputs.sh empty_room sofa` makes only those, and existing files are kept. Needs `comfy` real. Written on machine 3 (2026-12-15) after machine 2's inputs were lost, and the synthetic face-swap source face (`faceswap_source`) into `~/bringup_inputs/people/` |
| `bringup/fetch_video_inputs.sh` | download the Video Studio bring-up clips (two CC BY-SA 4.0 Wikimedia Commons videos) and cut them to the face-swap and upscale limits, into `~/bringup_inputs/video/` (outside the repo) with `CREDITS.txt`. Needs the network and `ffmpeg`. Real footage is allowed for video targets only (the owner, 2026-12-15, `OWNER_DECISIONS.md`) |
| `test_faceswap.py` | Face swap through the real endpoints (the real-mode twin of `demo_faceswap.py`): `swap`, `swap-norestore`, `after-generate` (a Generate first, so the swap must unload the fp8 base: DV-118), `all`. Options: `--source`, `--target` (made faces only, never real people), `--seed N` (pinned like `test_tryon.py`), `--timeout S`, `--out DIR`, `--verbose`. (The child-face cases left with the feature on 2026-12-12.) |

The ComfyUI smoke scripts (`test_comfy_driver.py`, `test_generate.py`, `test_edit.py`, `test_sketch_style.py`,
`test_tryon.py`, `test_subject_infer.py`) also take `--slow`: in mock mode only, a pause between the simulated
steps so the progress is visible. The staging demos (`*_demo.py`) take `--out DIR` and `--keep`.

Run the `test_*.py` matrices with `OFFLINE_AI_COMPONENT_MODES=comfy=real` (`comfy=real,structure=real,vlm=real` for
`test_staging.py`); only one ComfyUI can
run at a time (port 8188), so run them one after another.
