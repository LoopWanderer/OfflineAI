# Phase 8 — Hardware Bring-Up (first contact with the real machine)

> Phases 0–7 were built entirely in Claude Code on web against the mock engine layer (`01_SANDBOX_WORKFLOW.md`). **This phase is where the software meets the production machine for the first time**: install the environment, download every model, flip components from `mock` to `real` one at a time, reconcile everything that was authored blind (ComfyUI workflow JSONs, engine configs, `.bat` scripts), and walk the entire Deferred Verification Ledger.
>
> This is a real work phase — budget one to two weeks of run-paste-fix loops. The working style changes here: **you run commands on the production/dev machine and paste output, logs, and errors back into the Claude Code session** (which still has the repo). Claude cannot execute anything on your hardware; it reads what you paste and edits the code.

**Objective:** every row in `docs/DEFERRED_VERIFICATION.md` is ✅, every per-phase `verify_phaseN` script passes for real, and `EXECUTION_MODE="real"` is the production default — clearing the way for Phase 9 final acceptance.

**Prerequisites:** Phases 0–7 sandbox-complete; the production machine (16GB NVIDIA RTX, 64GB RAM, Windows 10/11) assembled; temporarily-networked access for the one-time downloads (this phase includes the dev-machine download step from the install plan — if you have only the one machine, it plays both roles: download while networked, then verify disconnected).

**Working loop for every task here:** run the named script on the machine → paste the full output into the Claude session → Claude diagnoses and edits → pull/copy the fix → re-run. Keep one Claude session per task; paste *complete* logs, not summaries.

---

## Task 8.1 — Environment install + model downloads
**What:** first real execution of the Phase-0 packaging work: Python + NVIDIA driver install, wheelhouse build, venv install, then `scripts/download_all.py` for every phase's models (including GATED HF logins), llama.cpp release and ComfyUI portable + custom nodes placed under `engines/`.
**Model · Effort:** Claude Opus 4.8 · `high`
**Prompt (start of session):**
> We are beginning hardware bring-up per `dev_phases/PHASE_8_HARDWARE_BRINGUP.md` — the code has never run outside the Linux sandbox. I will run commands on the Windows production machine and paste results. Task: get the environment installed and all models downloaded. Walk me through executing, in order: `scripts/build_wheelhouse.bat`, `scripts/install_offline.bat` (or the networked equivalent for this bring-up), `scripts/download_all.py --phase 7` (everything), and the llama.cpp/ComfyUI placement per `docs/INSTALL_OFFLINE.md`. For each step tell me exactly what to run and what output to expect; I'll paste what actually happens. Fix scripts as we hit Windows/reality issues (these `.bat` files and download ids were authored blind — expect breakage and fix it in the repo, not with one-off shell hacks). Finish with the integrity check listing all expected model files present with sizes.
**Done when:** venv installs from the wheelhouse; every model file from the Master Download List is on disk and passes the integrity check; engines unpacked with all custom nodes.

## Task 8.2 — Engine smoke tests + component-by-component mock→real flip ⭐
**What:** flip `COMPONENT_MODE` entries to `real` one at a time in dependency order — embeddings → whisper → VLM/llama-server → ComfyUI → TTS → ACE-Step → Wan (RVC left with Convert Voice on 2026-12-12, TripoSR with Image-to-3D the same day) — running each component's smoke script (`scripts/test_vlm.py`, `scripts/test_comfy_driver.py`, etc.) before moving on. The Model Manager, meters, and policies switch from estimated to real VRAM.
**Model · Effort:** Claude Opus 4.8 · `xhigh` — **escalation candidate: Fable 5** for llama.cpp vision wiring or ComfyUI node/OOM problems (the two riskiest integrations, both first-run here).
**Prompt (start of session):**
> Hardware bring-up Task 8.2 per `PHASE_8_HARDWARE_BRINGUP.md`. All engines are installed (Task 8.1 complete). Flip components from mock to real ONE AT A TIME in this order: embeddings, whisper, vlm, comfy, tts, music, wan — for each: tell me the `COMPONENT_MODE` change, the smoke script to run, and the expected output; I paste the real output; you fix until green, then we advance. Special attention: (a) the VLM — confirm the llama.cpp build actually serves Qwen2.5-VL vision via the mmproj (the pinned-version risk from the plan); text prompt AND image prompt must both answer; (b) ComfyUI — the driver must start it headless, run the trivial test workflow, and free memory on command; missing/renamed custom nodes get fixed in the install docs too; (c) after each flip, `/api/resources` must show REAL VRAM and Release VRAM must return to baseline — paste the meter values and I'll sanity-check them against the MODEL_TABLE estimates, updating estimates where reality disagrees. Update each component's ledger rows to ✅ as it passes.
**Done when:** every component runs real; all smoke scripts green; measured VRAM per component recorded back into `MODEL_TABLE`; Release VRAM verified at baseline after each.

## Task 8.3 — Blind-artifact reconciliation: ComfyUI workflows + engine configs ⭐
**What:** the expected-breakage pass: every workflow JSON (generate/edit/try-on/staging/place-furniture/multiview/sweep/wan/…) authored in the sandbox gets executed for real and fixed. Method: run via the driver → on node errors, open the ComfyUI web UI, repair the graph interactively, re-export API-format JSON, diff, and commit. Same treatment for FluxGym/XTTS configs (RVC left with Convert Voice on 2026-12-12).
**Model · Effort:** Claude Opus 4.8 · `xhigh` — **escalation candidate: Fable 5** if a workflow family (e.g. the staging control stack) resists repeated repair.
**Prompt (start of session):**
> Hardware bring-up Task 8.3 per `PHASE_8_HARDWARE_BRINGUP.md`. All engines pass smoke tests. Now reconcile every blind-authored ComfyUI workflow, in this order (simplest first, each unblocking the next): generate_t2i → generate_i2i → generate_ref → inpaint → removebg/upscale/facerestore → sketch/style_cn → tryon → subject_infer → faceswap (childface was removed on 2026-12-12) → staging furnish/restyle/exterior → place_furniture → multiview → wan_v2v (Style) / wan_i2v (sweep) → sweep. (wan_t2v has had no caller since Generate was removed on 2026-12-08, and wan_i2v has none either: the staging sweep runs its own `virtual_staging/workflows/sweep.json`. Since 2026-12-11 staging and Place render in one pass, and Style with a reference is one stacked pass, KI-105.) For each: give me the driver test command; I paste the result or ComfyUI's error; you propose the JSON fix (or tell me what to change in the ComfyUI web UI so I can re-export the API JSON and paste it back for diffing/cleanup). Enforce the format rule while we fix: fp8 vs Q5_K_S per the §4.2b table, T5 in RAM, sequential passes at 1024px on the stacked stacks, Q4_K_M fallback wired. Log peak VRAM per workflow as we go and flag anything over budget for Task 8.4. Update ledger rows as workflows pass.
**Done when:** every workflow produces a real, visually-correct output via the driver; per-workflow VRAM logged; all workflow ledger rows ✅.

## Task 8.4 — VRAM tuning + policy validation under real load
**What:** the measured-reality pass: confirm the 16GB envelope across the worst cases (staging stacked stack, Wan, VLM with images), exercise the OOM fallbacks for real, validate lazy-load/idle-unload/one-product-at-a-time and product-switch orderings with real weights, and tune resolutions/pass-ordering where estimates were wrong.
**Model · Effort:** Claude Opus 4.8 · `xhigh` (use `max` only if a stubborn OOM defies diagnosis)
**Prompt (start of session):**
> Hardware bring-up Task 8.4 per `PHASE_8_HARDWARE_BRINGUP.md`. Workflows all run (8.3). Now validate the memory story end-to-end with real weights: (1) I'll run the worst-case list you give me (staging place-furniture at 1024px, multiview, Wan v2v (Style) at cap, VLM with max-guard images, try-on) while polling `/api/resources` — build me a small `scripts/vram_probe.py` that records the peak per run; (2) force each OOM fallback path at least once (tell me how to provoke each) and verify the downgrade actually engages; (3) product-switch matrix: Text Hub → Image Studio → Audio → Video → back, asserting from Model Manager logs that predecessors unload before successors load and the meter never exceeds 16GB; (4) idle-unload and Release VRAM timings for real. Where reality busts an estimate, tune (resolution step-down, pass ordering, quant fallback default) and update both config and the design-doc-derived comments. Produce `docs/VRAM_MEASURED.md` with the final table.
**Done when:** no operation exceeds 16GB; every fallback demonstrated; switch matrix clean; measured table committed.

## Task 8.5 — Walk the per-phase offline verifications for real
**What:** run `verify_phase0` … `verify_phase7` scripts + checklists (no Phase 4 script since 2026-12-12: its features were removed) on the machine, network disconnected, in order — the first true execution of the per-phase gates. Fix what fails (paste-loop), re-run until each is green.
**Model · Effort:** Claude Opus 4.8 · `high` per failure session (escalate effort only on hard failures)
**Prompt (start of session, one per phase or as needed):**
> Hardware bring-up Task 8.5 per `PHASE_8_HARDWARE_BRINGUP.md`. Network is physically disconnected. I'm running `scripts/verify_phaseN.py` and the `docs/VERIFY_PHASEN.md` checklist for phase N and will paste the report/failures. Diagnose and fix; keep fixes minimal and re-runnable; after edits I re-run the phase script from the top. When green, mark the phase's ledger rows ✅ and tag `phaseN-hw-verified`.
**Done when:** all eight phase verifications green offline; ledger fully ✅; `EXECUTION_MODE="real"` set as the production default (mock kept available for future dev).

---

## Phase exit criteria
- Tasks 8.1–8.5 done; `docs/DEFERRED_VERIFICATION.md` shows no ⬜ rows; tagged `phase-8-hw-bringup-complete`.
- Proceed to `PHASE_9_FINAL_ACCEPTANCE.md` — which now runs against a system whose every component has already passed once.
