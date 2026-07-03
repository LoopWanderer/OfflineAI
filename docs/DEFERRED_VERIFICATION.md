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
| DV-001 | 0.2 | `start_offline_ai.bat` activates `env\`, sets the offline env vars, boots uvicorn on port 8000, and auto-opens the default browser on a real Windows machine | Double-click `start_offline_ai.bat` (or run it from `cmd.exe`) after `scripts\install_offline.bat` has created `env\` | A browser window opens at `http://127.0.0.1:8000/` showing the six-tile dashboard within a few seconds; no console errors in the `cmd` window | ⬜ pending |

## Task 0.1 — Repository skeleton + config

No hardware-, model-, or GPU-dependent checks in this task. Everything in
its "Done when" (directory tree matches the design doc; `python -c
"import backend.config"` runs and prints the resolved paths) runs and is
verified directly in the sandbox. No rows added.

## Task 0.2 — FastAPI app + static dashboard shell

Everything in this task's sandbox-tier "Done when" is verified directly
in the sandbox: `uvicorn backend.main:app` served the dashboard on
`127.0.0.1:8000`; all six tiles render (confirmed with a headless
Chromium run via Playwright); clicking a tile POSTs `/api/products/{id}
/activate` then navigates to its stub page under `frontend/pages/`; the
Playwright network log showed only `127.0.0.1:8000` requests, i.e. zero
external network requests. `pytest tests/test_main.py` covers the API
contract (24/24 tests green, full suite).

The one deferred item is `start_offline_ai.bat` itself (row DV-001
above) — it is Windows batch calling `env\Scripts\activate.bat` and
`uvicorn`, which cannot run in this Linux sandbox and was authored blind
per `dev_phases/01_SANDBOX_WORKFLOW.md` §5.
