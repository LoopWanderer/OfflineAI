# Sandbox Workflow — developing OFFLINE AI in Claude Code on web (no GPU until the end)

> **Why this document exists.** All development for Phases 0–7 happens in **Claude Code on web**. The cloud sandbox where Claude writes and runs code is a Linux container with **no GPU, no room for multi-GB model weights, and no llama.cpp/ComfyUI runtimes** — and there is no separate dev machine to test on until the project is nearly done. The production target is a Windows machine with a 16GB NVIDIA card that only enters the picture at the end.
>
> This document defines how every task in `PHASE_0` … `PHASE_7` is executed under that constraint. **It amends every prompt in those documents.** Read it once, then paste the Prompt Addendum (§6) together with every task prompt.
>
> **Today (2026-12-17):** Phases 0–7 are finished, so nobody needs the Addendum (§6) or the loop (§7) for them any more. Work goes on at a real Linux machine with the target card, and is committed straight on `main`: `docs/OWNER_DECISIONS.md` "How to work" and `docs/PROJECT_STATUS.md` §5 say how. What still holds for every change: both a real path and a mock, a green test suite, and a ledger row (§4) for each check that needs the hardware.

---

## 1. The core strategy: mock-first, contract-frozen, verify-later

Everything model- or GPU-dependent is built behind an interface with **two implementations**: the real one (written now, executed only in Phase 8) and a **mock** that runs in the sandbox. All application logic — routing, sessions, the Model Manager's bookkeeping, the KB, every frontend page, every job/progress pipeline — is fully testable in the sandbox against the mocks. The real integrations are exercised for the first time in **Phase 8 — Hardware Bring-Up** (`PHASE_8_HARDWARE_BRINGUP.md`), where every deferred check is walked in order.

Three consequences:

1. **Two-tier "Done when".** Every task's acceptance criteria split into:
   - **Done (sandbox):** unit/contract tests green + a mock-mode end-to-end demo in the sandbox. This is what closes the task during Phases 0–7.
   - **Deferred (hardware):** anything requiring the GPU, real weights, real engines, VRAM measurement, output quality, or Windows specifics. These are **not skipped** — they are recorded in the ledger (§4) and executed in Phase 8.
2. **Contracts are frozen early.** The mock and the real implementation share an interface (a Python protocol/ABC per engine). Contract tests pin the interface so Phase 8 is a config flip plus debugging, not a rewrite.
3. **Some artifacts are authored blind.** ComfyUI workflow JSONs, llama-server launch flags, FluxGym/RVC configs, and the `.bat` scripts are written from documentation and Claude's knowledge without ever being executed. **Expect a real reconciliation pass in Phase 8** — the phase budgets time for exactly that. This is normal, not a failure.

## 2. Execution modes (`MOCK` / `REAL`)

`backend/config.py` carries `EXECUTION_MODE` — global default plus per-component overrides:

```python
EXECUTION_MODE = "mock"            # sandbox default; "real" on production hardware
COMPONENT_MODE = {                  # optional per-component override
    "vlm": "mock", "comfy": "mock", "whisper": "mock", "tts": "mock",
    "rvc": "mock", "music": "mock", "triposr": "mock", "embeddings": "mock",
}
```

> **As built (2026-12-12):** `COMPONENT_MODE` has 11 keys (`vlm`, `embeddings`, `whisper`, `comfy`,
> `tryon_mask`, `structure`, `fluxgym`, `tts`, `music`, `siglip`, `colqwen`); `rvc` left with
> Convert Voice on 2026-12-12 and `triposr` with Image-to-3D the same day. `config.py` rebuilds the dict from `EXECUTION_MODE` at import, so editing it
> does nothing: switch with `OFFLINE_AI_EXECUTION_MODE` or `OFFLINE_AI_COMPONENT_MODES` (`docs/INSTALL_LINUX.md` §2).

**Build this in Phase 0, Task 0.1** (it's one config block) and give every engine wrapper its mock in the same task that builds the wrapper. The mock layer is not throwaway — it stays useful forever for frontend work and CI.

What each mock must do (minimum bar — the mocks are behavior mocks, not `return None` stubs):

| Component | Mock behavior |
|---|---|
| **VLM / llama-server** (`vlm.py`) | No subprocess. Streams a canned-but-parameterized token sequence (echoes the prompt topic, honors persona/system-prompt markers so chat tests can assert routing); accepts image inputs and returns a deterministic fake caption; enforces the real memory guard (the guard is pure Python — it runs for real in mock mode). |
| **ComfyUI driver** (`comfy_driver.py`) | No subprocess. **Validates the workflow JSON** (file exists, parses, every parameter-injection target node id/title resolves, referenced model filenames exist in the MODEL_TABLE manifest); simulates progress events; returns placeholder PNGs generated with Pillow (labeled with workflow name + injected params so tests can assert plumbing). |
| **Whisper / STT** | Returns deterministic timestamped segments derived from the input filename/duration (probe duration with ffprobe if available, else fake it). |
| **XTTS / TTS** | Writes a valid short WAV (tone or silence) tagged with the requested language/voice in a sidecar JSON; honors the `synthesize()` contract. |
| **ACE-Step / FluxGym / etc.** | Same pattern: valid output file of the right type (wav; a LoRA from the stand-in trainer `scripts/mock_fluxgym.py`) + sidecar recording the inputs received. (RVC, TripoSR and MuseTalk were removed with their features on 2026-12-08 and 2026-12-12.) |
| **Embeddings (bge-m3)** | Deterministic hash-based pseudo-embeddings so FAISS indexing/retrieval logic runs for real (ranking is meaningless; the plumbing isn't). If the sandbox allows the ~2GB download, a per-component flip to `real` is a bonus, never a requirement. |
| **Resource monitor** | This one is a feature, not a fake: in mock mode without a GPU `/api/resources` reports the **Model Manager's estimated VRAM** for whatever is "loaded" (from `MODEL_TABLE` estimates); whenever a GPU is visible it reads the real card through NVML, even in mock mode (`/api/models/status` always reports the estimates). The meters, one-product-at-a-time behavior, lazy-load, idle-unload, and Release VRAM are all fully observable in the sandbox. |
| **Model Manager** | Runs **for real** in mock mode — loaders/unloaders are the mocks, but acquisition ordering, locking, policies, and release-all are the true code paths under test. |

## 3. What runs REAL in the sandbox (test it properly, no excuses)

FastAPI + routing, the entire static frontend, sessions/wipes/rolling-summary logic (VLM-summarization mocked), KB chunking/parsing (pypdf, python-docx), FAISS, the file server + path-traversal guard, SSE streaming plumbing (mock token source), job/progress framework, Pillow rendering, pydub/ffmpeg assembly, size-audit and export scripts (against fixture trees; Phase 9, not written yet). (The pose math, python-pptx, the PDF books and the disclosure labeling once listed here left with Dance Coach, PPT Maker, Storyforge and Task 3.6.) **The pytest suite must be green in the sandbox at all times** — that is the project's only continuously-running safety net until Phase 8.

**Windows caveat** *(out of date: the target is Linux since 2026-12-17)***:** the sandbox is Linux; production is Windows. All Python must be OS-agnostic (`pathlib`, no hardcoded separators, subprocess handling that works on both). `.bat` files are authored but never executed in the sandbox — keep them thin (activate venv → call a Python entry point) so almost all logic is testable.

## 4. The Deferred Verification Ledger

`docs/DEFERRED_VERIFICATION.md` — a single append-only table every task writes into:

```
| ID | Phase.Task | Check | How to run | Expected | Status |
|----|-----------|-------|-----------|----------|--------|
| DV-012 | 0.6 | VLM answers an image prompt <16GB | scripts/test_vlm.py | correct answer; peak VRAM logged | ⬜ pending |
```

Rules: every "Deferred (hardware)" item gets a row **in the same commit** that closes the task's sandbox tier; the per-phase `verify_phaseN` scripts/checklists are still **written** in their phase (they're just not run); Phase 8 walks the ledger top to bottom and flips ⬜ → ✅/❌. *(As built: 🐧 pass, partial or fail is a result on Linux, the target since 2026-12-17, and final; ➖ retired is a removed feature or a Windows-only check.)*

## 5. Impact on the phase documents

- **Every task in Phases 0–7:** the prompt is executed as written **plus the Addendum below**. Where a prompt says *"I'll run it on the GPU machine and paste output"* or *"demonstrate on the GPU machine"*, read: **write the script/test-matrix now, register the ledger rows, demo the mock path instead.** Where "Done when" names VRAM, output quality, or real engines, those items move to the ledger.
- **Per-phase offline-verification tasks** (0.14, 1.7, 2.10, 3.7, 4.3, 5.6, 6.8, 7.5): still done in-phase — they *produce* the doc + script; execution defers to Phase 8.
- **Training tasks** (2.7 FluxGym; 5.4 RVC train until its removal on 2026-12-12): orchestration + progress parsing + UI are sandbox-testable against a mock trainer process (a script that emits FluxGym/RVC-shaped log lines); real training is ledger work.
- **Download/packaging tasks** (0.12): scripts are authored and dry-run-tested (`--dry-run` flag that lists what it *would* fetch and verifies URLs/repo ids syntactically); real downloads happen at the start of Phase 8.
- **Model & effort recommendations are unchanged**, with one nuance: because Claude cannot see real outputs while authoring workflow JSONs and engine configs, do **not** drop below the recommended effort on ⭐ tasks — careful blind authorship is what keeps Phase 8 short. Phase 8 debugging works by you running scripts on the production machine and pasting logs/errors back into the Claude Code session.

## 6. The Prompt Addendum (paste this with EVERY task prompt in Phases 0–7)

> **Sandbox constraint (applies to this whole task):** We are in Claude Code on web — no GPU, no model weights, no llama.cpp/ComfyUI/other engine binaries, Linux sandbox targeting Windows production. Follow `dev_phases/01_SANDBOX_WORKFLOW.md`: (1) implement the real code path fully, but put every engine/model touchpoint behind the established interface and provide/extend the behavior mock so the feature runs end-to-end in `EXECUTION_MODE="mock"`; (2) write OS-agnostic Python; author but do not execute `.bat`/engine-specific artifacts; (3) prove the task with pytest + a mock-mode demo I can run here; (4) for every check that needs real hardware, models, or engines, add a row to `docs/DEFERRED_VERIFICATION.md` (ID, check, exact command, expected result) instead of attempting it; (5) never fake a pass — if something cannot be verified in the sandbox, say so and ledger it.
>
> **Delivery (end of this task — do this yourself, without asking):** when the sandbox-tier "Done when" items pass, (a) run the FULL pytest suite one last time — it must be green, not just this task's tests; (b) commit everything on this session's branch with the message `feat(phaseN): <task id> <task name>` (e.g. `feat(phase0): 0.4 Model Manager core`), body listing what was built, the sandbox verification evidence, and any `DEFERRED_VERIFICATION.md` rows added; (c) push the branch and open a pull request against `main` titled the same as the commit, with a short body: summary, how it was verified in mock mode, and deferred items. Then give me the PR link and stop — I merge manually on GitHub. Do not merge, do not start the next task.

## 7. The per-task session loop (your entire manual workload)

With the Delivery clause above, Claude handles git end-to-end and your role per task reduces to three actions:

```
1. OPEN    a new Claude Code on web session on the repo (fresh session per task —
           it clones the latest main, so the previous task's merge is already in).
2. PASTE   the task's prompt from its PHASE_N doc + the Prompt Addendum (§6).
           Answer Claude's questions; review the mock-mode demo evidence it shows.
3. MERGE   the PR Claude opens, on GitHub web. Then start the next task.
```

Rules that keep this loop safe:

- **Merge before you open the next dependent session.** Each new session clones `main`; an unmerged predecessor means the new session builds on stale code. Tasks marked **[parallel-ok]** may run as concurrent sessions/PRs, but merge them one at a time and let the later PR's session (or a quick follow-up ask) resolve conflicts if both touched shared files (`main.py`, `config.py` are the usual suspects).
- **One task, one session, one PR.** If a task turns out bigger than a session can finish cleanly, tell Claude to deliver a working subset as the PR and note the remainder — don't let sessions sprawl across tasks.
- **Don't merge a red PR.** The Delivery clause requires the full pytest suite green before the PR is opened; if a PR shows failing evidence or the description hedges ("should work"), reply in that session and make it finish rather than merging.
- **The ledger travels with the code.** Every PR that defers hardware checks must include its `DEFERRED_VERIFICATION.md` rows — that file accumulating on `main` is Phase 8's to-do list, so a PR with GPU-dependent work and no new ledger rows is a review flag.

## 8. Revised phase flow

```
Phases 0–7   built + sandbox-verified in Claude Code on web (mock mode, ledger filling up)
Phase 8      HARDWARE BRING-UP (PHASE_8_HARDWARE_BRINGUP.md) — first real machine contact:
             install → download → flip components mock→real one by one → reconcile blind-authored
             artifacts → walk the entire ledger → per-phase offline verifies for real
Phase 9      FINAL ACCEPTANCE (PHASE_9_FINAL_ACCEPTANCE.md) — unchanged in content, renumbered
```

Plan for Phase 8 to be a **real work phase, not a checkbox** — typically one to two weeks of run-paste-fix loops, dominated by ComfyUI workflow reconciliation and VRAM tuning. That is the deliberate price of GPU-free development, and it is much cheaper than it sounds because every interface, test, and script already exists.
