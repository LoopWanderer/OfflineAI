# Verify Phase 7 — Video Studio offline checklist

The phase-closing acceptance test for **Phase 7 — Video Studio** (Face Swap,
Upscale, Style) plus the feature it flips live: Phase 3's Virtual Staging
camera sweep. The user-facing Generate mode (T2V/I2V/V2V) and Phase 6's
Storyforge clip button were removed on 2026-12-08 (owner decision), with
their checks and ledger rows (DV-232, DV-251, DV-252, DV-258, now
`➖ retired`); the Wan render core they shared stays, because Style runs on
it. Run it on the **production-spec machine** (Windows, 16 GB NVIDIA
card) with the **network cable physically out**, after `docs/VERIFY_PHASE0.md`
through `VERIFY_PHASE6.md` are green (Phase 4 has no checklist: its features were
removed). When every box below is ticked, Phase 7
is done.

> **What Phase 7 delivers (the thing under test):** the Video Studio tile —
> ReActor video face swap, Real-ESRGAN per-frame upscale, and a style-preset
> layer over the Wan2.2 TI2V-5B (GGUF Q8) video-to-video recipe
> (`dev_phases/PHASE_7_VIDEO_STUDIO.md`, Tasks 7.1–7.4) — all
> offline within a 16GB budget, with Wan registered EXCLUSIVE (acquiring it
> unloads every other product first and blocks anything else from loading
> while it is resident, `backend/products/video_studio/service.py`). Face
> Swap and Upscale are deliberately BASE-INDEPENDENT (their own small
> ReActor/Real-ESRGAN `MODEL_TABLE` rows) so they never pull in Wan or Flux.
> Style is a thin preset layer over the Task-7.1 V2V recipe, not a new
> pipeline. This task (7.5) also flips a previously capability-gated button
> live now that Wan2.2 is built: the Task-3.4 Virtual Staging camera sweep,
> which uses the same Flux↔Wan load-swap pattern.
>
> Source: `02_DEVELOPMENT_PLAN.md` → "Phase 7 → Offline verify";
> `dev_phases/PHASE_7_VIDEO_STUDIO.md` Task 7.5's own "Done when", minus the
> removed features: *network disconnected — face swap, upscale, and style each
> render one capped job; peak VRAM per job recorded (expect 12–16GB for Wan
> jobs — record the worst case); Wan exclusivity verified (acquiring it
> unloads the VLM/Flux, logs); the Phase-3 staging sweep is now live and
> produces clips; expectation copy visible in every mode; Release VRAM →
> baseline; wipes clean.*

> **Sandbox status (read once).** This checklist and its helper
> `scripts/verify_phase7.py` were authored in Claude Code on web (Linux, no
> GPU) per `dev_phases/01_SANDBOX_WORKFLOW.md`. In the sandbox the script runs
> **for real** in mock mode — every routing / Model-Manager / idle-policy /
> session / exclusivity / base-independence code path executes for every
> job (Face Swap, Upscale, Style, the staging sweep), including Wan's EXCLUSIVE acquire unloading a resident VLM
> and, separately, a resident Flux base (both proven with real Model-Manager
> log lines), the two base-independent tools proving only their own small
> footprint is ever resident, and the Flux↔Wan load-swap for the sweep. Only
> each engine's own *output* is mocked: Wan renders a representative Pillow
> clip (Style — the input clip's own frames, re-timed with a denoise-scaled tint), ReActor composites a temporally-stable
> face-swap region, Real-ESRGAN genuinely resizes+sharpens each frame, and the
> sweep renders a Ken-Burns pan/zoom of the real staged still. So a green run
> here proves the **plumbing, the jobs' orchestration, the exclusivity +
> base-independence guarantees, the gated sweep flip, and the VRAM
> accounting** — not real Wan/ReActor/Real-ESRGAN render **quality**
> or real gigabytes. Everything that needs the real engines, real weights,
> real render quality, or `nvidia-smi` is registered in
> `docs/DEFERRED_VERIFICATION.md` (the live Phase-7 rows among **DV-253…DV-273**
> from Tasks 7.1–7.4, plus this task's **DV-274…DV-275**) and confirmed by re-running
> this exact checklist in **real mode** in Phase 8.

---

## 0. Preconditions

> **Server log lines.** The manual steps below that read the server log mean the console the
> launcher runs in. The app's own lines (`offline_ai.*`: model loads and unloads, session wipes,
> cache hits, idle unloads) print there at INFO with a time stamp, beside uvicorn's own lines
> (KI-136, fixed 2026-12-12). The automated script captures them in-process as before.

- [ ] **Phases 0–6 are green** on this machine (Phase 4 has no checklist).
- [ ] **Real mode is selected**, with the Phase-7 model files present:
  `OFFLINE_AI_EXECUTION_MODE=real` (or the `COMPONENT_MODE` override for
  `comfy`) so real Wan2.2 TI2V-5B / ReActor / Real-ESRGAN are used, with
  `WAN22_VIDEO_GGUF_DIR` holding the Wan pack. *(In the sandbox this stays
  `mock`; the checklist still runs, proving plumbing + exclusivity +
  base-independence + the gated sweep flip + VRAM accounting.)*
- [ ] **The network is physically disconnected.** Pull the Ethernet cable
  and disable Wi-Fi **before** running the checklist. **DV-274.**

---

## 1. One-command automated verification

Most of this checklist is automated by `scripts/verify_phase7.py`. It boots
Video Studio in-process, drives **every job in sequence** (Face Swap →
Upscale → Style → the exclusivity swap-back-and-forth → the Phase-3 sweep),
and prints **PASS / FAIL** per item.

```bat
python scripts\verify_phase7.py
```

- [ ] The script finishes with **`PHASE 7 OFFLINE VERIFY: PASS (9 passed,
  0 failed / 9 checks)`** and exit code 0. **DV-274.**

> **Real mode** (KI-148, 2026-12-15). Set the engines real for the run
> (`OFFLINE_AI_COMPONENT_MODES=comfy=real,structure=real,vlm=real`) and give the
> script real inputs: `--clip` (an mp4/webm/mov: an animated WebP can't reach
> `VHS_LoadVideo`, KI-093), `--face-source` (a photo with one clear face) and
> `--staged-image` (a staged room for the pan-and-zoom clip), plus `--out DIR` to save
> every clip, to look at. Each job waits up to `--timeout S` (1800 s by default
> with an engine real, 60 s in mock mode). "Nothing loaded" (P7-07, P7-08) is the
> run's starting reading plus 1 GB. On machine 3 it passed 9/9 in 28 min (peak
> 14.54 GB): `BRINGUP_LOG.md` 2026-12-15.

The 9 automated checks and the manual/UI item each backs:

| ID | Automated check | Manual/UI item | Real-HW row |
|----|-----------------|----------------|-------------|
| P7-01 | Offline environment | §0 | DV-274 |
| P7-02 | Face Swap: one capped job renders, base-independent | §2 | DV-259, DV-260, DV-262 |
| P7-03 | Upscale: one capped job renders, base-independent (plain and with Enhance) | §3 | DV-264, DV-267, DV-283 |
| P7-04 | Style: one capped job renders (preset over V2V); expectation copy present | §4 | DV-253, DV-270, DV-271, DV-272, DV-273 |
| P7-05 | Wan exclusivity: unloads a resident VLM, and separately a resident Flux base, first (logged); holds the GPU alone | §5 | DV-254 |
| P7-06 | Phase-3 staging sweep is now live (Flux↔Wan swap, produces a clip) | §6 | DV-154 |
| P7-07 | Release VRAM → baseline from a warm state | §7 | DV-253..DV-273 |
| P7-08 | Leaving Video Studio wipes every sub-mode's jobs + unloads whatever was resident | §8 | DV-274 |
| P7-09 | Peak VRAM stayed ≤16GB in EVERY job; worst-case margin recorded | §9 | DV-275 |

The remaining sections are the **human eyeball** checks the script cannot
make (the rendered clips actually look right, the expectation copy reads
honestly in the UI, a real webcam/mic round-trip is not needed here) plus the
exact per-item expectations and the committed peak-VRAM table. Tick each
after you observe it.

---

## 2. Face Swap — base-independent

- [ ] Open `http://127.0.0.1:8000/pages/video_studio.html` → **Face Swap**
  (the default mode). The expectation line mentions per-**frame**
  processing (verbatim-close: *"...every frame..."*), visible before any job
  runs.
- [ ] Upload a source face + a short target clip, run the swap. The face is
  swapped on every frame; the job shows per-frame progress. **DV-259,
  DV-260.**
- [ ] Confirm (server log / VRAM meter) that **no Wan or Flux base** is
  loaded during the swap — only the small ReActor tool. **DV-262.**

*Automated echo:* **P7-02** (`caps.base_independent == true`; after the job,
`model_manager.status().loaded_models == ["video_faceswap"]` — nothing else
resident; `job.meta.base_independent == true`).

## 3. Upscale — base-independent

- [ ] Open **Upscale**. The expectation line says per-frame upscaling is
  **slow** (visible before any job runs).
- [ ] Upload a short clip, upscale 2x. A before/after preview shows genuinely
  larger/sharper frames; progress is accurate. **DV-264.**
- [ ] Confirm **no Wan or Flux base** is loaded — only Real-ESRGAN.
  **DV-267.**
- [ ] Tick **Enhance too** on a dim, noisy phone clip (Light noise reduction,
  sharpen 0.3) and upscale again. The after clip is brighter and cleaner, with
  **no flicker in brightness or colour** and no crawling noise between frames.
  Then tick **Restore faces** on a clip with a face: the face is cleaner, and
  any flicker on small or turning faces is noted. **DV-283.**

*Automated echo:* **P7-03** (`caps.base_independent == true`; after a plain
job and an Enhance job, `model_manager.status().loaded_models ==
["image_upscale"]`; `job.meta.base_independent == true`; the Enhance job's
`meta.enhance_applied` lists exposure/colour, denoise and sharpen).

## 4. Style — a preset over the V2V recipe

- [ ] Open **Style**. The render-time expectation line reads
  (verbatim-close): *"Short, lower-resolution clips — a render takes several
  minutes on this hardware."* **visible before any job runs.**
- [ ] Upload a clip, pick a preset (e.g. Cinematic), set strength to the
  midpoint, run it. The clip visibly restyles while keeping its motion/
  content recognizable. **DV-270, DV-271, DV-272.**
- [ ] Confirm Style loads **only** the Wan `video` base (exclusive lock) — no
  extra model file. **DV-273.**

*Automated echo:* **P7-04** (`GET /style/presets` lists presets + the
expectation copy; `POST /style` completes with a restyled clip;
`job.meta.style.preset` records the chosen preset).

## 5. Wan exclusivity — unloads the VLM/Flux first, holds the GPU alone

- [ ] With a VLM chat resident (Text Hub), open Video Studio and run a Style
  job. The server log shows the VLM's unload **before** `loading 'video'`.
- [ ] With an Image Studio Flux base resident, run another Style job. The log
  shows the Flux base's unload before Wan loads.
- [ ] While Wan is resident, attempt another product's action (e.g. an Image
  Studio generate). It is refused with a 503: "Busy: Video Studio's video
  model is using the whole GPU. Leave Video Studio or press Release VRAM, then
  try again." (KI-133; plain wording since B8, 2026-12-15).
- [ ] While a Style render is running, submit a Face Swap: it is refused with a
  503 "Busy: the Video Studio restyle is still running. Try again when it
  finishes.", and the render
  goes on undisturbed (KI-001: a running job's models are leased). **DV-295.**

*Automated echo:* **P7-05** — the strongest exclusivity evidence in the run:
two swaps proven back-to-back, one with a resident VLM, one with a resident
Flux base. Log excerpt from an actual sandbox run
(`python scripts/verify_phase7.py`, mock mode):

```
one-product-at-a-time: 'video_studio' is switching in -- unloading 'text_hub' (vlm) first
video_studio: acquiring Wan 'video' EXCLUSIVELY — unloading everything else first (['vlm'])
exclusive GPU lock taken by 'video_studio' -- no other product can load models until it releases
```

and, on the second swap:

```
one-product-at-a-time: 'video_studio' is switching in -- unloading 'image_studio' (image_primary) first
video_studio: acquiring Wan 'video' EXCLUSIVELY — unloading everything else first (['image_primary'])
```

Both times `model_manager.get_manager().status().loaded_models == ['video']`
afterward — Wan runs **alone** — and a same-window `acquire()` from another
product raises `ExclusiveGpuLockError` until `release_all()` / leaving Video
Studio. **DV-254.**

## 6. The gated-feature flip — the Phase 3 sweep

- [ ] Open Virtual Staging (Image Studio), stage a room, then run the
  **camera sweep**. It is no longer gated (Wan2.2 is installed): a short
  clip renders via the logged Flux↔Wan load-swap. **DV-154.**

*Automated echo:* **P7-06** (`GET /api/image_studio/staging/sweep/capability`
→ `available: true`; `POST /sweep` on a plain staged-still image completes
with a rendered clip; the log contains `"staging sweep job … Flux stack
unloaded, Wan resident"`).

## 7. Release VRAM returns to baseline

- [ ] With Wan resident (from a Style job), click **Release VRAM** on the
  dashboard. The bar drops to baseline within seconds, the exclusive lock
  clears, and `nvidia-smi` confirms the GPU memory is freed.

*Automated echo:* **P7-07** (warm a Style job → `loaded_models` non-empty +
`exclusive_product() == 'video_studio'` → `POST /api/vram/release` →
`loaded_models == []`, `estimated_vram_gb == 0`, `exclusive_product() is
None`).

## 8. Leaving Video Studio wipes clean

- [ ] After running through Face Swap + Upscale + Style, navigate
  back to the dashboard (leaving Video Studio entirely). Every job's data is
  gone; nothing survives a page exit.
- [ ] Leave Video Studio while a job is still rendering: the log shows
  "session wipe: cancelled the Video Studio <job>" (e.g. "the Video Studio
  face swap") and "ComfyUI:
  interrupted prompt …", and the GPU goes idle (KI-002). **DV-294.**
- [ ] After a Face Swap and a Style run, ComfyUI's `input/` and `output/`
  folders hold no `offline_ai_*` files (KI-003). **DV-293.**

*Automated echo:* **P7-08** (with a Style job AND a face-swap job both on
record, `POST /api/session/wipe {"product_id": "video_studio"}` 404s both
job polls; `model_manager.status().loaded_models == []`; VRAM meter at
`0.00GB`).

---

## 9. Peak VRAM across the phase

Per Task 7.5's own headline — "peak VRAM per job recorded (expect 12–16GB for
Wan jobs — record the worst case)". Read from the Model Manager's own
load-time log line (`"loading '%s' via %s for product '%s' (est %.2fGB)"`),
not a post-hoc poll (mirrors `verify_phase6.py`'s own finding on why a
post-hoc poll can understate a burst-load engine).

| Job | Dominant engine | Sandbox peak (log-derived estimate) | Real peak (Phase 8) |
|---|---|--:|--:|
| Face Swap | ReActor + InsightFace (`video_faceswap`, base-independent) | 2.00 GB | ____ GB |
| Upscale | Real-ESRGAN (`image_upscale`, base-independent) | 0.50 GB | ____ GB |
| Style | Wan2.2 TI2V-5B (`video`, GGUF Q8, exclusive) | 13.00 GB | ____ GB |
| Staging sweep (Phase 3) | Wan2.2 TI2V-5B during the swap; the reload on return of the Flux base loaded before the sweep (KI-127; P7-06 starts from the multi-view's `image_control`, Q5_K_S) is the taller of the two loads | 14.00 GB | ____ GB |
| **WORST CASE** | Staging sweep's Flux control-base reload-on-return (`image_control`) | **14.00 GB** | ____ GB |

- [ ] `scripts\verify_phase7.py`'s own printed table (mock: reproduced above,
  worst case **14.00GB / 16GB budget**, margin **2.00GB**) is reproduced, and
  the "Real peak VRAM" column above is filled in from `nvidia-smi -l 1`
  while running §2–§6 once each in real mode, network out. **DV-275.**

*Automated echo:* **P7-09** (every job's own peak ≤ the 16GB budget; the
worst case is identified by name with its margin; a peak recorded for every
job).

---

## Exit criteria

- [ ] `scripts\verify_phase7.py` → **PASS (9 passed, 0 failed)** in **real**
  mode with the network out (**DV-274**).
- [ ] Every manual box above ticked (the per-task rows they cite —
  DV-154, the live rows among DV-253…DV-273, plus DV-274…DV-275 from this
  task).
- [ ] The committed peak-VRAM table (§9) has its "Real peak VRAM" column
  filled in from the production machine, and the worst-case margin is
  recorded in `dev_phases/PHASE_7_VIDEO_STUDIO.md`'s own "Done when" sense.
- [ ] The exclusivity log excerpts (§5) and the sweep's gated-feature-flip
  log excerpt (§6) are reproduced on the real machine with the real engines,
  confirming the same ordering.
- [ ] Committed and tagged **`phase-7-complete`**
  (`dev_phases/PHASE_7_VIDEO_STUDIO.md` → "Phase exit criteria").

> **In the sandbox now:** `python scripts/verify_phase7.py` (mock mode)
> prints `PHASE 7 OFFLINE VERIFY: PASS (9 passed, 0 failed / 9 checks)` and
> reports a **worst-case peak of 14.00GB / 16GB budget** (margin 2.00GB —
> the Staging sweep's Flux control-base reload-on-return, not Wan itself)
> across every job — proving one capped Face-Swap/Upscale/Style job each,
> end to end, offline; Wan's exclusive acquire unloading a
> resident VLM and, separately, a resident Flux base (both log-verified) and
> then holding the GPU alone; Face Swap and Upscale running with ONLY their
> own small tool resident (no Wan/Flux); the Phase-3 staging sweep now live
> and producing clips via the logged Flux↔Wan load-swap; the honest render-time expectation copy
> present in every mode; Release VRAM returning to baseline; and leaving
> Video Studio wiping every job clean. The real-engine / real-quality /
> real-VRAM / real-browser / cable-out confirmations are **DV-154 and the
> live rows among DV-253…DV-275** in `docs/DEFERRED_VERIFICATION.md`, walked in Phase 8.
