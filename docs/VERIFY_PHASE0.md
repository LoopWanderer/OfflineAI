# Verify Phase 0 — offline foundation checklist

The phase-closing acceptance test for **Phase 0 — Foundation**. Run it on the
**production-spec machine** (Windows, 16 GB NVIDIA card) with the **network
cable physically out**. When every box below is ticked, Phase 0 is done.

> **What Phase 0 delivers (the thing under test):** `start_offline_ai.bat`
> launches a FastAPI backend that serves the six-tile dashboard, shows live
> VRAM/RAM meters, answers text **and image** prompts through the VLM with
> token streaming, ingests documents/images/video/audio into the shared
> Knowledge Base, and frees all GPU memory on demand — **with the network
> unplugged.** Source: `02_DEVELOPMENT_PLAN.md` → "Phase 0 — Foundation →
> Offline verify" and "Definition of Done"; `dev_phases/PHASE_0_FOUNDATION.md`.

> **Sandbox status (read once).** This checklist and its helper
> `scripts/verify_phase0.py` were authored in Claude Code on web (Linux, no
> GPU) per `dev_phases/01_SANDBOX_WORKFLOW.md`. In the sandbox the script runs
> **for real in mock mode** — every routing / KB / session / Model-Manager /
> streaming code path executes; only the engine *outputs* (the VLM's answer,
> the image caption, the transcript) and the VRAM *numbers* (estimates, not a
> `pynvml` reading) are mocked. So a green run here proves the **plumbing**,
> not the model quality or the real gigabytes. The three things that need the
> card — a real VLM answer, real peak VRAM < 16 GB, the real `pynvml` meter —
> are the deferred rows **DV-036 … DV-039** (plus the per-feature rows they
> reference) in `docs/DEFERRED_VERIFICATION.md`, confirmed by re-running this
> exact checklist in **real mode** in Phase 8.

---

## 0. Preconditions

> **Server log lines.** The manual steps below that read the server log mean the console the
> launcher runs in. The app's own lines (`offline_ai.*`: model loads and unloads, session wipes,
> cache hits, idle unloads) print there at INFO with a time stamp, beside uvicorn's own lines
> (KI-136, fixed 2026-12-12). The automated script captures them in-process as before.

- [ ] **Offline install is complete.** The bundle was unpacked and
  `scripts\install_offline.bat` ran to completion, then
  `python scripts\verify_offline_install.py --require-models --phase 1`
  printed **`VERIFY: PASS`** — the wheelhouse install + Phase-1 model files are
  in place. (Full walkthrough: `docs/INSTALL_OFFLINE.md`.)
- [ ] **Real mode is selected.** On the production machine,
  `set OFFLINE_AI_EXECUTION_MODE=real` (or
  `set OFFLINE_AI_COMPONENT_MODES=vlm=real,embeddings=real,whisper=real`) in the
  shell before launching. Editing `COMPONENT_MODE` in `backend/config.py` has no
  effect: `EXECUTION_MODE` overwrites it at import. That way the
  real llama.cpp / faster-whisper / bge-m3 engines are used. *(In the sandbox
  this stays `mock`; the checklist still runs, proving plumbing.)*
- [ ] **The network is physically disconnected.** Pull the Ethernet cable and
  disable Wi-Fi **before** launching. Everything below must work with **zero**
  network access (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` are set by
  `start_offline_ai.bat` and `backend/config.py`). **DV-037.**

---

## 1. One-command automated verification

Most of this checklist is automated by `scripts/verify_phase0.py`. It boots the
app the same way `start_offline_ai.bat` does (minus the browser), drives every
API-level check, and prints **PASS/FAIL per item**.

**Option A — let the script boot the app (simplest):**

```bat
python scripts\verify_phase0.py
```

**Option B — verify the instance `start_offline_ai.bat` already launched:**

```bat
start_offline_ai.bat
python scripts\verify_phase0.py --base-url http://127.0.0.1:8000
```

In **real** mode add `--video <an mp4 with speech> --audio <a recording with speech>`: the
script's own stand-ins hold no frames and no speech, so a real decoder has nothing to read.
With Option B, set the engine mode (§0) in the script's window too: it can't see the mode of the
app that is already running.

- [ ] The script finishes with **`PHASE 0 OFFLINE VERIFY: PASS (14/14 checks
  passed)`** and exit code 0. **DV-036.**

The 14 automated checks and the manual/UI item each backs:

| ID | Automated check | Manual/UI item it supports | Real-HW row |
|----|-----------------|----------------------------|-------------|
| P0-01 | Offline env switches + full app import graph | §2 install | DV-029/030 |
| P0-02 | Dashboard renders: six tiles, all assets local (no CDN) | §3 | DV-001 |
| P0-03 | Live VRAM/RAM meters (`GET /api/resources`) | §4 | DV-002 |
| P0-04 | VLM answers a **text** prompt, **streamed** token-by-token | §5, §6 | DV-010/014 |
| P0-05 | The VLM lazy-loaded and sits within the 16 GB budget | §6 | DV-012 |
| P0-06 | VLM **memory guard** enforced (downscale + image cap) | §6 | DV-012 |
| P0-07 | KB ingests one **document / image / video / audio** each | §7 | DV-019/021/022 |
| P0-08 | Grounded KB query returns hits + serves the original media | §7 | DV-018/020 |
| P0-09 | KB **per-item delete** | §8 | — |
| P0-10 | **Clear** Knowledge Base | §8 | — |
| P0-11 | **Session wipe** endpoint (leaving a product) | §9 | DV-008 |
| P0-12 | Session wipe **semantics** — nothing session-related survives | §9 | — |
| P0-13 | **Release VRAM** returns the meter to baseline | §10 | DV-003/013 |
| P0-14 | A **server restart empties the KB** (ephemeral) | §11 | — |

The remaining sections are the **human eyeball** checks the script cannot make
(the browser opens, the bar visibly moves, the reply types out) plus the exact
per-item expectations. Tick each after you observe it. **DV-039.**

---

## 2. Fresh offline install from the wheelhouse

- [ ] `scripts\install_offline.bat` created `env\` and installed every
  requirement with `pip install --no-index --find-links=.\wheelhouse` — **no
  network**. (DV-029.)
- [ ] `python scripts\verify_offline_install.py --require-models --phase 1`
  prints **`VERIFY: PASS`** (offline env + core imports through
  `import backend.main` + the four Phase-1 model files present). (DV-030.)

*Automated echo:* **P0-01** re-confirms the offline switches and that the whole
app import graph loads.

## 3. `start_offline_ai.bat` boots and the dashboard renders

- [ ] Double-click / run **`start_offline_ai.bat`**. A **browser window opens**
  at `http://127.0.0.1:8000/` within a few seconds; the `cmd` window shows no
  errors. (DV-001.)
- [ ] The **six tiles** render: **Text Hub, Image Studio, Audio Studio, Video
  Studio, Atelier, Knowledge Base**.
- [ ] Browser dev-tools **Network** tab shows **only** `127.0.0.1:8000`
  requests — no CDN, no external host.

*Automated echo:* **P0-02** (six products, HTML has the tile grid, CSS/JS served
locally, no `http(s)://`/`cdn.` in the page).

## 4. Meters live

- [ ] The top bar shows two bars — **VRAM** and **RAM** — with numeric labels,
  updating roughly every 2 seconds on every page.
- [ ] On the 16 GB card the VRAM total reads ~16 GB and tracks `nvidia-smi`
  (`nvidia-smi --query-gpu=memory.used,memory.total --format=csv`). **DV-002.**

*Automated echo:* **P0-03** (`GET /api/resources` returns well-formed
`{vram,ram}` used/total and captures the baseline for §10).

## 5. Streaming works

- [ ] Open `http://127.0.0.1:8000/pages/dev_chat.html`, type a message, press
  Enter. The reply fills the bubble **token-by-token** (a visible typing
  effect), not in one lump. **DV-014.**
- [ ] Closing the tab mid-reply **stops** generation server-side (the `cmd`
  log shows `client disconnected mid-stream … stopping VLM generation`, or,
  when uvicorn cancels the response first, `stream cancelled after N token(s)
  -- stopping VLM generation`).
  **DV-015.**

*Automated echo:* **P0-04** (`POST /api/dev/chat` yields ≥2 `data:` token events
then `data: [DONE]`).

## 6. VLM answers a text prompt AND an image prompt within 16 GB

- [ ] **Text:** `python scripts\test_vlm.py` — the TEXT PROMPT answer names
  **Paris**. **DV-010.**
- [ ] **Image:** the same run's IMAGE PROMPT answer describes **a red circle**
  (shape + colour) — the mmproj vision wiring works end-to-end. **DV-011.**
- [ ] **Within 16 GB:** watch `nvidia-smi -l 1` during the image prompt — peak
  VRAM stays **< 16 GB** (memory-guard defaults: max 4 images/prompt, 1024 px
  long edge, ctx 16384). **DV-012.**
- [ ] The image path is also exercised through the API by KB image ingestion
  (§7): the VLM captions the uploaded image and the caption is retrievable.

*Automated echo:* **P0-04** (text answer + lazy-load), **P0-05** (loaded VLM
within the 16 GB budget), **P0-06** (the memory guard downscales an oversized
image and refuses more than 4 images per prompt — the pure-Python code that
holds the budget).

## 7. KB ingests one doc/image/video/audio each and grounded query works

- [ ] Open `http://127.0.0.1:8000/pages/knowledge_base.html`. Upload one of
  each: a **document** (PDF/DOCX/TXT), an **image**, a short **video** (with
  speech), an **audio** file (mp3/wav). Each item's progress bar advances
  through its real stages (parsing / captioning keyframes / transcribing) to
  **Ready · N chunks**. **DV-019 / DV-021 / DV-022 / DV-024.**
- [ ] In **Text Hub → Chatbot**, tick **Use Knowledge Base** (off by default) and ask
  a question whose answer lives in the uploaded **image** — the answer
  is **grounded on the actual image** (names the red circle), not just its
  caption. **DV-020.**
- [ ] Each item's **Open** button opens a browser-renderable original in a new
  tab (PDF/image/mp4/mp3/wav); a DOCX is offered as **Download**.
- [ ] Add a video and click **Cancel** beside its bar: it reads **Stopped**, nothing of it
  is found, and its file can still be opened and deleted. **DV-318.**

*Automated echo:* **P0-07** (all four media types reach `complete` with ≥1
indexed chunk), **P0-08** (a grounded query returns hits and the original image
is served back for pixel-grounding via `/api/kb/file/{id}`).

## 8. Per-item delete + Clear work

- [ ] **Delete** one item — it disappears from the list and its original is
  gone; a repeated delete of the same id 404s.
- [ ] **Clear Knowledge Base** (with the confirm dialog) empties the list.

*Automated echo:* **P0-09** (delete removes exactly one; re-delete → 404),
**P0-10** (Clear empties the store).

## 9. Session wipe on exit

- [ ] On the dev chat page (§5), hold a short conversation, then **leave the
  page** (close the tab / navigate away). The `cmd` log shows the session
  wiped (`session 'text_hub': WIPED …`) — the browser's `pagehide` beacon hit
  `POST /api/session/wipe`.
- [ ] Nothing session-related remains on disk: the per-session temp-uploads
  folder is empty/gone; chat text was never written to the KB.

*Automated echo:* **P0-11** (the wipe endpoint accepts a product id and a bare
call), **P0-12** (against the real `SessionStore`: memory cleared, the temp
upload securely deleted, the temp root removed).

## 10. Release VRAM returns the meter to baseline

- [ ] With a product's models resident (e.g. after a chat message), note the
  VRAM bar, then click **Release VRAM** on the dashboard. The bar drops back to
  **baseline** within seconds and `nvidia-smi` confirms the GPU memory is
  freed (llama-server stopped). **DV-003 / DV-013.**
- [ ] Start a job (e.g. an Image Studio Generate) and click **Release VRAM** while
  it runs: the page first asks "A job is running. Stop it and free the GPU?".
  **Cancel** changes nothing (the job goes on); **OK** stops every running job, on
  every page, and frees the GPU as above; the job's page says "Stopped: Release
  VRAM freed the GPU." and the next job starts normally (the owner's answer O).
  With no job running there is no question (the owner's decision B6,
  2026-12-15). **DV-295** case (4).

*Automated echo:* **P0-13** (load a model → `POST /api/vram/release` →
`loaded_models == []`, `estimated_vram_gb == 0`, meter back to the baseline
captured in §4).

## 11. Server restart empties the KB

- [ ] Add a document to the KB (§7), confirm it's listed. **Stop the server**
  (`Ctrl-C` in the `cmd` window), then **relaunch** `start_offline_ai.bat`.
  Open the Knowledge Base page — it is **empty**. Nothing survives a restart
  (the store is wiped on both server stop and start).
- [ ] Stop the server while a product page with an upload or a result is still open: the
  `session_tmp\` folder holds no files afterwards, and the log has a line
  `session: app stop wipe -- …`. The same happens at every start, so a crash leaves
  nothing behind either (KI-149).

*Automated echo:* **P0-14** (add a doc → bounce the uvicorn process → the fresh
server's `GET /api/kb/list` is empty).

---

## 12. Whole-product offline round-trip (Definition of Done)

- [ ] With the **cable still out**, open a product, run **one** action, watch
  the VRAM meter **rise** (lazy-load), then **Release VRAM** and watch it drop
  to baseline. The full round-trip — open → load → task → unload → wipe —
  completes offline. **DV-036 / DV-037.**
- [ ] Windows only, once, with the network **on** (before or after this checklist): make one
  picture and one transcription and watch the connections of `python.exe` (Resource Monitor →
  Network). None goes outside. What onnxruntime may hand to Windows itself:
  `docs/INSTALL_OFFLINE.md` §3.6. **DV-324.**

---

## Exit criteria

- [ ] `scripts\verify_phase0.py` → **PASS (14/14)** in **real** mode with the
  network out (**DV-036**).
- [ ] Every manual box above ticked (**DV-037 / DV-039** and the per-feature DV
  rows they cite).
- [ ] Committed and tagged **`phase-0-complete`**
  (`dev_phases/PHASE_0_FOUNDATION.md` → "Phase exit criteria").

> **In the sandbox now:** run `python scripts/verify_phase0.py` (mock mode) —
> it prints `PHASE 0 OFFLINE VERIFY: PASS (14/14)`, proving every code path.
> The real-engine / real-VRAM / cable-out confirmations are **DV-036 … DV-039**
> in `docs/DEFERRED_VERIFICATION.md`, walked in Phase 8.
