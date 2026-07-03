# Deferred Verification Ledger

Append-only. Every task built under `dev_phases/01_SANDBOX_WORKFLOW.md`
that touches real hardware, model weights, or an external engine (GPU,
llama.cpp, ComfyUI, XTTS, RVC, ...) adds a row here instead of attempting
the check in the Claude Code on web sandbox. Phase 8
(`dev_phases/PHASE_8_HARDWARE_BRINGUP.md`) walks this table top to bottom
on the real 16GB production machine and flips each `⬜ pending` to
`✅ pass` / `❌ fail`.

| ID | Phase.Task | Check | How to run | Expected | Status |
|----|-----------|-------|-----------|----------|--------|

## Task 0.1 — Repository skeleton + config

No hardware-, model-, or GPU-dependent checks in this task. Everything in
its "Done when" (directory tree matches the design doc; `python -c
"import backend.config"` runs and prints the resolved paths) runs and is
verified directly in the sandbox. No rows added.
