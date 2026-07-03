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
| DV-002 | 0.3 | `GET /api/resources` VRAM reading (`pynvml`) matches `nvidia-smi` on the real 16GB NVIDIA production machine | With the server running, in another terminal: `nvidia-smi --query-gpu=memory.used,memory.total --format=csv` alongside `curl http://127.0.0.1:8000/api/resources` (or just watch the VRAM bar in the browser) | `vram.used_gb`/`vram.total_gb` track `nvidia-smi`'s used/total (MiB→GB) within ~0.1GB rounding, and the bar visibly rises while a product's models are loaded and drops back to baseline after Release VRAM | ⬜ pending |
| DV-003 | 0.3 | `POST /api/vram/release` actually frees GPU memory (today it is a no-op stub; Task 0.4 wires it to `model_manager.release_all()`) | Load a product's models, note the VRAM bar, click "Release VRAM", watch the bar and cross-check with `nvidia-smi` | VRAM bar drops to baseline (~0GB used) immediately after the click | ⬜ pending |
| DV-004 | 0.4 | Acquiring product B after product A visibly unloads A first with REAL engines (one-product-at-a-time on real hardware) | In real mode, load product A's models (e.g. first Text Hub chat message), then trigger a product B action (e.g. an image generation); watch the server log and `nvidia-smi` (or the VRAM bar) side by side | The log shows the `one-product-at-a-time: ... unloading ... first` line and all of A's unload lines BEFORE any of B's `loading ...` lines; the VRAM meter visibly dips to ~baseline between A and B, then rises to B's footprint | ⬜ pending |
| DV-005 | 0.4 | `release_all()` hard-kill fallback works against a real wedged `llama-server.exe` on Windows | With the VLM loaded, make the llama-server unresponsive to a graceful stop (e.g. suspend the process with Process Explorer, or point the stop at a hung instance), then `curl -X POST http://127.0.0.1:8000/api/vram/release` | Log shows `graceful llama-server stop failed/timed out (10s) -- falling back to hard kill` then `llama-server hard-killed`; the process is gone from Task Manager and VRAM returns to baseline | ⬜ pending |
| DV-006 | 0.4 | `torch.cuda.empty_cache()` runs for real inside `release_all()` on the GPU box (in the sandbox torch is absent and the step logs a graceful skip) | With torch installed and any in-process model loaded, POST `/api/vram/release` and check the log | Log shows `torch.cuda.empty_cache() done` (not the "torch not installed" skip line); no exception | ⬜ pending |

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

## Task 0.3 — Resource monitor + live meters + Release VRAM button (frontend half)

Verified directly in the sandbox: `GET /api/resources` returns
`{vram: {used_gb, total_gb}, ram: {used_gb, total_gb}}`; RAM numbers are
real `psutil` readings (confirmed live and changing across two polls 2s
apart). This Linux sandbox has no NVIDIA driver, so `pynvml.nvmlInit()`
fails and `get_vram()` falls back gracefully to the documented dev/mock
path (`0.0` used against the production card's `16.0`GB capacity,
optionally sourced from the Model Manager's estimated usage once Task
0.4 exposes it) — exactly the "no-GPU case for dev" the task asks for,
and the mock-resource-monitor behavior specified in
`dev_phases/01_SANDBOX_WORKFLOW.md` §2. `pytest` covers both branches of
`get_vram()` (real-pynvml-reading and no-GPU-fallback) with a fake NVML
module standing in for the driver, plus byte→GB conversion, plus every
`_query_gpu_vram_via_pynvml()` failure mode (absent module, init
failure, no device). `POST /api/vram/release` is a stub returning
`{"status": "ok"}` per the task's own instructions — the real
`model_manager.release_all()` wiring is Task 0.4.

A headless-Chromium (Playwright) run against the live server confirmed:
the VRAM/RAM bars render and update on the dashboard *and* on every
product stub page (`text_hub.html`, `knowledge_base.html` checked
directly, same markup/scripts on all six); the Release VRAM button is
enabled (no longer the Task 0.2 disabled placeholder), POSTs on click,
and flashes "Released!" before reverting; zero external network
requests were made (dashboard load + button click both stayed on
`127.0.0.1:8000`). `pytest tests/test_resource_monitor.py` and the
Task-0.3 additions to `tests/test_main.py` cover the same contract
(38/38 tests green, full suite).

Deferred to Phase 8 (rows DV-002, DV-003 above): confirming the real
`pynvml` reading against `nvidia-smi` on the actual 16GB NVIDIA card, and
confirming Release VRAM drops the bar to baseline once Task 0.4 wires it
to a real `release_all()` — both require hardware this sandbox does not
have.

## Task 0.4 — Model Manager core

Verified directly in the sandbox (mock mode, per
`dev_phases/01_SANDBOX_WORKFLOW.md` §2 the Model Manager itself runs
**for real** here — only the engine touchpoints are mocks):
`pytest tests/test_model_manager.py` simulates two fake products over a
fake MODEL_TABLE covering all three serving kinds and asserts
one-product-at-a-time (every unload of product A strictly precedes any
load of product B in the recorded event log), idempotent re-acquire,
release-all in the task-spec order (in-process unloaders →
`torch.cuda.empty_cache()` → ComfyUI free-memory → llama-server stop),
the graceful-stop→hard-kill fallback, failure isolation (a raising
unloader never aborts the rest of a release), and thread-safety (8
threads × 25 alternating acquires replayed against the single-owner
invariant, plus an acquire/release_all interleaving stress). Route tests
in `tests/test_main.py` prove `POST /api/vram/release` →
`release_all()` end-to-end over HTTP, and that the no-GPU VRAM meter
(`/api/resources`, which reads the Model Manager's estimate) rises to
6.05GB when `text_hub` acquires the VLM and returns to 0.0 after Release
VRAM — the sandbox-tier version of "the VRAM meter returns to baseline".
Full suite green (58/58). `python scripts/demo_model_manager.py` is the
runnable mock-mode demo; its log lines show the
`one-product-at-a-time: 'image_studio' is switching in -- unloading
'text_hub' (vlm) first` ordering the task's "Done when" asks for.

Deferred to Phase 8 (rows DV-004, DV-005, DV-006 above, plus DV-003
which this task wired up as promised): everything that needs the real
16GB card, real weights, or real engine processes — real-engine
unload-ordering visible on `nvidia-smi`, the hard-kill fallback against
a genuinely wedged `llama-server.exe` on Windows, and the real
`torch.cuda.empty_cache()` call (torch is not installed in this
sandbox; the step logs a graceful skip). The real `LlamaServerBackend` /
`ComfyUIBackend` implementations are Task 0.6 and Phase 2 work by
design — this task ships the frozen protocols plus behavior mocks.
