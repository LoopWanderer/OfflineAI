# Phase 9 — Final Offline Acceptance

> **Status (2026-12-18):** 9.1 is built (`scripts/acceptance.py`, `docs/ACCEPTANCE.md`; on machine 3's card: DV-436), and 9.3 is written and built (`docs/TROUBLESHOOTING.md`, `docs/LICENSES.md`, `scripts/export_product.py`, the product READMEs checked against the code); 9.2 is built as a report (`scripts/size_audit.py`, `docs/SIZE_REPORT.md`; nothing deleted; from its §4 the owner chose C and E, CS: KI-300 is fixed, the install guide deletes the login after the downloads, and DV-438 checks both on the owner's PC); 9.4 is not started. The target is Linux since 2026-12-17 (the owner's decision), so read `.bat` as `.sh` below. Phase 8 is done except for the runs without a network (`docs/PROJECT_STATUS.md` §2 and §6). The sign-off needs the owner's Ubuntu PC. Since this was written:
> - The staging disclosure export (Task 3.6) is out of scope, so the checklist has no disclosure label to check.
> - The server wipes `session_tmp/` when it starts and stops (KI-149, fixed 2026-12-15). On purpose, only the LoRA store survives a restart.
> - The `verify_phase*.py` scripts run in real mode (KI-148, fixed 2026-12-15; their options are in the note at the top of `PHASE_8_HARDWARE_BRINGUP.md`), so `acceptance.py` can build on them and on `scripts/verify_common.py`.
> - Phase 4 has no features left, so there is nothing to accept there.
> - The owner's answers of 2026-12-17 (`docs/OWNER_DECISIONS.md` CA to CF) change this phase: the optional packs are not in 1.0; repeating novels and wrong facts in courses are accepted as known limits; there is **no encrypted archive and no PyArmor** (so Task 9.3's bundle script is dropped, and so is its install rehearsal from the archive); the final machine is the owner's own Ubuntu PC.

> The closing gate from `02_DEVELOPMENT_PLAN.md`: **physically disconnect the network and run every product end-to-end** — every product opens → loads models → runs one task → unloads → wipes the session; Release VRAM frees all GPU memory; nothing survives a restart (except the LoRA store, on purpose). Plus final packaging of the shippable bundle.

**Objective:** a signed-off, fully-offline production install: fresh machine, encrypted-bundle install, full acceptance suite green, size targets met, handover documentation complete.

**Prerequisites:** Phases 0–7 sandbox-complete AND Phase 8 (hardware bring-up, `PHASE_8_HARDWARE_BRINGUP.md`) fully green — every component, workflow, and per-phase verification has already passed once on the real machine before this phase begins.

---

## Task 9.1 — Master acceptance suite
**What:** consolidate the per-phase verifications into one master acceptance run: `docs/ACCEPTANCE.md` (the human checklist, ordered by product) + `scripts/acceptance.py` (drives every API-level check in sequence, records per-step peak VRAM, timing, and PASS/FAIL, and emits a report file).
**Model · Effort:** Claude Opus 4.8 · `high`
**Prompt:**
> Read `02_DEVELOPMENT_PLAN.md` "Phased Roadmap" (Phase 9), "Definition of Done (per product)", and every `docs/VERIFY_PHASE*.md` we wrote (Phase 4's is a retired note). Build the master acceptance suite: (1) `scripts/acceptance.py` — runs one representative end-to-end task per feature across all six products in sequence, asserting for each product the five Definition-of-Done criteria: opens from the dashboard with lazy-load; performs its core task; unloads on leave; Release VRAM frees everything; session/temp wiped on exit — plus the global invariants: only one product's models ever resident (assert from Model Manager state between steps), KB and `session_tmp/` wiped on restart (the script restarts the server mid-run and checks), and peak VRAM <16GB at every step; emits `acceptance_report.md` with timings, VRAM peaks, and PASS/FAIL per item; (2) `docs/ACCEPTANCE.md` — the human-run checklist for everything the script can't drive (visual quality spot-checks, honest-limit notices present, browser network tab shows zero external requests). The whole suite must be runnable with the network cable physically out.
**Done when:** the script completes on the production machine offline with a full report; the human checklist is executable in under half a day.

## Task 9.2 — Size audit + pruning
**What:** hit the size targets (lean core ≈ 40–55GB; full suite ≈ 150–200GB): audit what's on disk, prune caches/tests/duplicate weights, verify one-model-per-job holds (no duplicated checkpoints), and document the lean-core vs. optional-packs split.
**Model · Effort:** Claude Opus 4.8 · `high`
**Prompt:**
> Read `01_PROJECT_DESIGN.md` "Reducing total size" and `02_DEVELOPMENT_PLAN.md` "Size-Reduction Plan". Write and run `scripts/size_audit.py`: walk the install (env/, hf_home/, models_gguf/, engines/, wheelhouse/) and produce a size report grouped by component and by the MODEL_TABLE job each weight serves; flag (a) any model file not mapped to a job (candidate duplicate/orphan), (b) pip caches, test dirs, and non-CUDA torch remnants to strip, (c) anything counted in the lean core vs. optional packs (Higgs, SigLIP/ColQwen; the only style LoRA left is `interior_style`; MuseTalk and MimicMotion left with their features on 2026-12-08, RVC, PuLID-Flux and TripoSR on 2026-12-12, Wan2.2 on 2026-12-15) per the design doc's list. Known already: the CatVTON masker models of `--group tryon` are used by nothing (KI-049), and an install from before 2026-12-15 may still hold Wan's three files. Then apply the safe prunes, re-run, and commit the before/after report to `docs/SIZE_REPORT.md` with the lean-core and full-suite totals against the 40–55GB / 150–200GB targets. If a target is missed, list the largest offenders with concrete options — don't delete anything ambiguous without asking me.
**Done when:** targets met or deviations explained; report committed; the app still fully passes Task 9.1 after pruning.

## Task 9.3 — Ship bundle + handover docs
**What:** the final deliverables: the encrypted transit archive procedure executed for real (7-Zip AES-256, `-mhe=on`, password by separate channel), optional PyArmor obfuscation, a clean-machine install rehearsal, and the handover documentation set (per-product READMEs up to date, the "hand over one product" zip procedure, troubleshooting guide).
**Model · Effort:** Claude Opus 4.8 · `high`
**Prompt:**
> Read `01_PROJECT_DESIGN.md` Appendix B (Code Protection), Appendix C (Licensing note), and "Project Folder Structure" (the per-product hand-off property). Produce the ship bundle and handover set: (1) `scripts/make_bundle.bat` — assembles the production bundle (code + wheelhouse + hf_home + models_gguf + engines + static frontend, minus gitignored dev artifacts and the Hugging Face login in `hf_home/`: `token` and `stored_tokens`), optionally runs PyArmor over `backend/` (flag-controlled; document the honest limit from Appendix B — this defeats casual inspection only), and packs it as a 7-Zip AES-256 archive with filename encryption (`-mhe=on`), printing the checklist reminder to send the password by a separate channel; (2) `scripts/export_product.py <product>` — zips one product's backend folder + its frontend page(s) + its workflow files + a generated manifest of the SHARED components it references (model cache entries, engines) so "hand over Virtual Staging" is one command, per the design doc's hand-off goal; (3) check every per-product `README.md` against the code (they are all written: purpose, endpoints, models used from the MODEL_TABLE, workflows, known limits); (4) `docs/TROUBLESHOOTING.md` — the failure modes we actually hit during development (OOM fallbacks, llama.cpp version pin, ComfyUI node issues, GATED-repo downloads, driver install; `docs/KNOWN_ISSUES.md` and `docs/INSTALL_LINUX.md` are the sources), each with its fix; (5) `docs/LICENSES.md` — the Appendix C table of non-commercial components with the "swap if ever commercialized" note. Finish with a clean-machine rehearsal script: the exact order of operations for a from-scratch install, referencing `docs/INSTALL_OFFLINE.md`.
**Done when:** a from-scratch install on a clean production-spec machine from the encrypted bundle passes Task 9.1; `export_product.py` output for Virtual Staging is verified self-describing; all docs committed.

## Task 9.4 — Final sign-off run
**What:** the ceremony: network cable out, fresh boot, full acceptance suite + human checklist, sign the report.
**Model · Effort:** none needed for the run itself — use **Claude Opus 4.8 · `max`** only if failures need debugging (final-stage correctness beats cost).
**Procedure (no prompt — this one is yours):**
> 1. Fresh boot of the production machine, network physically disconnected.
> 2. Run `scripts/acceptance.py`; execute `docs/ACCEPTANCE.md` by hand.
> 3. Any failure → open a Claude session (Opus 4.8, effort `max`), paste the failing report section + logs, fix, re-run the affected product's phase verification, then re-run acceptance from the top.
> 4. When fully green: date-stamp and commit `acceptance_report.md`, tag `v1.0-offline-accepted`.
**Done when:** the tagged report is green end-to-end on the disconnected machine.

---

## Project exit criteria
- Acceptance report green offline; size report within targets or signed-off deviations; encrypted bundle produced and rehearsed on a clean machine; per-product hand-off verified; tag `v1.0-offline-accepted` pushed.
