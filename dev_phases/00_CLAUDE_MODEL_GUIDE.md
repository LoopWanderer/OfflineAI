# OFFLINE AI — Claude Development Guide (read this before any phase document)

> **What this document is.** The companion to the per-phase documents in this folder. It explains **which Claude model and which effort level to use for each kind of task**, how the phase documents are structured, and how to work with Claude effectively on this project. The phase documents (`PHASE_0_...` → `PHASE_9_...`) each break one phase of `02_DEVELOPMENT_PLAN.md` into small, individually promptable tasks.
>
> **⚠️ Read `01_SANDBOX_WORKFLOW.md` next — it is mandatory.** All of Phases 0–7 are developed in **Claude Code on web**, with no GPU, no model weights, and no dev machine to test on until the end. That document defines the mock-first workflow, the two-tier "Done when" criteria, the Deferred Verification Ledger, and a Prompt Addendum you paste alongside **every** task prompt in the phase docs. Real-hardware verification is consolidated into Phase 8 (`PHASE_8_HARDWARE_BRINGUP.md`); final acceptance is Phase 9.
>
> **Today (2026-12-17):** Phases 0–7 are finished; this guide and their documents are kept as the record of how they were built. To pick up work, start at `docs/PROJECT_STATUS.md` (what is next) and `docs/OWNER_DECISIONS.md` "How to work" (the owner's rules). Since the hardware bring-up, Claude runs the commands on the Linux machine itself and commits straight on `main`, without pull requests. The target is Linux since 2026-12-17, not Windows. Still to do from this folder: the runs without a network (Phase 8), and Phase 9.

---

## 1. The Claude models you will use

All development is done with Claude (Claude Code or the claude.ai coding surface). As of mid-2026 these are the relevant models:

| Model | ID | Cost (in/out per 1M tokens) | Role in this project |
|---|---|---|---|
| **Claude Opus 4.8** | `claude-opus-4-8` | $5 / $25 | **The default workhorse.** Use it for every real implementation task unless a task says otherwise. State-of-the-art long-horizon coding; handles multi-file backend work, ComfyUI pipeline wiring, and debugging. |
| **Claude Sonnet 5** | `claude-sonnet-5` | $3 / $15 (intro $2 / $10 through Aug 2026) | **The boilerplate model.** Near-Opus coding quality at lower cost. Use for well-specified, self-contained tasks: static frontend pages, simple service wrappers, scripts, README/docs, test checklists. |
| **Claude Haiku 4.5** | `claude-haiku-4-5` | $1 / $5 | Trivial mechanical edits only (renames, config value changes). Rarely worth switching to — staying on Sonnet is fine. |
| **Claude Fable 5** | `claude-fable-5` | $10 / $50 | **Optional escalation model** for the 3–4 genuinely hardest tasks (marked in the phase docs). Anthropic's most capable model; best at long autonomous runs and gnarly debugging. Use only if Opus 4.8 gets stuck or if you want a first-shot architecture done right. Note: it has extra safety classifiers and requires 30-day data retention on the API. |

*(2026-12-17: newer models are out. For the tasks still to do, read "Opus 4.8" as Claude Opus 5.5 (`claude-opus-5-5`), "Sonnet 5" as Claude Sonnet 5.5 (`claude-sonnet-5-5`), "Haiku 4.5" as Claude Haiku 5.5 (`claude-haiku-5-5`) and "Fable 5" as Claude Fable 5.2 (`claude-fable-5-2`). The prices below are the older models'.)*

**Rule of thumb:** *Opus 4.8 by default. Sonnet 5 when the task is fully specified and self-contained. Fable 5 only where a phase doc explicitly marks "escalation candidate" and Opus struggled.*

## 2. Effort levels

Claude 4.7+ models expose an **effort** control (`low | medium | high | xhigh | max`). In Claude Code the default is `xhigh`; on the API it defaults to `high`. What they mean in practice:

| Effort | Use for | Behavior |
|---|---|---|
| `low` | Trivial edits, config tweaks, doc formatting | Fast, terse, minimal tool calls |
| `medium` | Simple well-specified tasks (a static HTML page, a small script) | Balanced; scopes work to exactly what was asked |
| `high` | Most implementation tasks | The sweet spot for quality vs. token cost |
| `xhigh` | Hard coding/agentic tasks — multi-file features, pipeline debugging, anything touching the Model Manager or VRAM budgets | More thinking, more tool use, more self-verification. **Best setting for the hardest coding work.** |
| `max` | Only when correctness matters more than anything (final acceptance debugging) | Can overthink; use sparingly |

Every task in the phase documents carries a **`Model · Effort`** line. When a task says `Opus 4.8 · xhigh`, run that task in a session with Opus 4.8 at xhigh effort (in Claude Code: default model + default effort is already Opus-tier at xhigh — just confirm with `/model`; drop effort for cheap tasks rather than raising it for hard ones).

## 3. How the phase documents are structured

Each `PHASE_N_*.md` contains:

1. **Objective & scope** — what exists at the end of the phase.
2. **Prerequisites** — which earlier tasks must be done, which models/files must be on disk.
3. **Task list** — small tasks (half-day to two-day each), each with:
   - **What** — the deliverable in one or two sentences.
   - **Files** — where the code lives (matches the folder structure in `01_PROJECT_DESIGN.md`).
   - **Model · Effort** — the recommended Claude model and effort level.
   - **Prompt** — a ready-to-paste prompt for Claude. Paste it verbatim, then answer Claude's questions.
   - **Done when** — concrete acceptance criteria.
4. **Phase exit: offline verification** — the network-disconnected test that closes the phase (non-negotiable, per `02_DEVELOPMENT_PLAN.md`).

## 4. Working conventions with Claude (important)

These conventions are baked into the prompts; follow them so sessions stay effective:

1. **One task per session, one PR per task — you never touch git.** Start a fresh Claude Code on web session for each task, paste the task prompt + the Prompt Addendum from `01_SANDBOX_WORKFLOW.md` §6, and Claude does the rest including committing, pushing, and opening the PR; your only manual step is merging on GitHub web, then opening the next session (which clones the just-merged `main`). The full loop and its safety rules are in `01_SANDBOX_WORKFLOW.md` §7. The prompts always tell Claude to first read `01_PROJECT_DESIGN.md` and `02_DEVELOPMENT_PLAN.md` (and the relevant phase doc), so context is re-established cheaply.
2. **The design docs are the source of truth.** Every prompt points Claude at the "One Model & Format Rule" table and the relevant product section. If Claude proposes a different AI model or format, stop it and point back at the table.
3. **Give the full task up front.** Opus 4.8 and Fable 5 perform best with one well-specified initial message rather than drip-fed requirements. The prompts in these docs are written that way — paste the whole prompt, don't summarize it.
4. **Make Claude verify — at the sandbox tier.** Prompts end with "run it and prove it works." During Phases 0–7 that means: pytest green + a mock-mode end-to-end demo in the Claude Code sandbox (per `01_SANDBOX_WORKFLOW.md`). Anything needing the GPU, real weights, or real engines is **not skipped and not faked** — Claude writes the test script now and registers it in `docs/DEFERRED_VERIFICATION.md`; you run those scripts on the real machine in Phase 8 and paste the output back for debugging. Never accept a claimed pass on something the sandbox can't actually run.
5. **VRAM is the hard constraint.** Any task that loads models must respect the 16GB ceiling and the fp8-vs-GGUF rule in the design doc. Prompts include the relevant VRAM budget; if Claude's implementation would exceed it, that's a bug.
6. **Windows-native, fully offline.** No Docker, no Node, no network calls in production code paths. Prompts remind Claude of this; watch for accidental `pip install` at runtime, HF downloads without `HF_HUB_OFFLINE=1`, or CDN links in HTML.
7. **Claude commits and delivers; you merge.** After a task passes its sandbox-tier "Done when" criteria, Claude itself commits (`feat(phaseN): <task id> <name>`), pushes its session branch, and opens the PR — that instruction lives in the Prompt Addendum's Delivery clause, so it applies to every task automatically. Merge each PR on GitHub web before starting the next dependent task; never merge a PR whose description lacks green test evidence.

## 5. Suggested order

Follow the phases in order — the sequencing in `02_DEVELOPMENT_PLAN.md` is dependency-driven:

```
                ┌─ built in Claude Code on web, mock mode (01_SANDBOX_WORKFLOW.md) ─┐
Phase 0  Foundation            → PHASE_0_FOUNDATION.md
Phase 1  Text Hub              → PHASE_1_TEXT_HUB.md
Phase 2  Image Studio core     → PHASE_2_IMAGE_STUDIO_CORE.md
Phase 3  Virtual Staging  [#1] → PHASE_3_VIRTUAL_STAGING.md
Phase 4  Image-to-3D + rPPG (both removed)  → PHASE_4_IMAGE3D_RPPG.md
Phase 5  Audio Studio          → PHASE_5_AUDIO_STUDIO.md
Phase 6  Atelier               → PHASE_6_ATELIER.md
Phase 7  Video Studio          → PHASE_7_VIDEO_STUDIO.md
                └───────────────────────────────────────────────────────────────────┘
Phase 8  Hardware bring-up     → PHASE_8_HARDWARE_BRINGUP.md   (first contact with the
                                 real machine: install, download, mock→real, walk the
                                 Deferred Verification Ledger + all per-phase verifies)
Phase 9  Final acceptance      → PHASE_9_FINAL_ACCEPTANCE.md
```

Within a phase, tasks are ordered by dependency; tasks marked **[parallel-ok]** can be done in any order once their prerequisites are met.

## 6. Cost expectations

Rough guidance so nothing surprises you:

- **Sonnet 5 tasks** typically cost cents to a couple of dollars per task.
- **Opus 4.8 `high` tasks** typically single-digit dollars; **`xhigh` tasks** can be $5–20 when they involve long debugging loops.
- **Fable 5** is ~2× Opus per token and thinks longer — reserve it for the marked escalation candidates.

The single biggest cost saver: **paste the design-doc sections the task needs into the prompt** (or let Claude read the files) once per session, and keep sessions scoped to one task so context stays small.
