# Verify Phase 7 — Video Studio offline checklist

The phase-closing acceptance test for **Phase 7 — Video Studio** (Generate
T2V/I2V/V2V, Face Swap, Upscale, Style) plus the two features it flips live:
Phase 3's Virtual Staging camera sweep and Phase 6's Storyforge Studio clip
button. Run it on the **production-spec machine** (Windows, 16 GB NVIDIA
card) with the **network cable physically out**, after `docs/VERIFY_PHASE0.md`
through `VERIFY_PHASE6.md` are green. When every box below is ticked, Phase 7
is done.

> **What Phase 7 delivers (the thing under test):** the Video Studio tile —
> Wan2.2 TI2V-5B (GGUF Q8) text/image/video-to-video generation, ReActor video
> face swap, Real-ESRGAN per-frame upscale, and a style-preset layer over the
> V2V recipe (`dev_phases/PHASE_7_VIDEO_STUDIO.md`, Tasks 7.1–7.4) — all
> offline within a 16GB budget, with Wan registered EXCLUSIVE (acquiring it
> unloads every other product first and blocks anything else from loading
> while it is resident, `backend/products/video_studio/service.py`). Face
> Swap and Upscale are deliberately BASE-INDEPENDENT (their own small
> ReActor/Real-ESRGAN `MODEL_TABLE` rows) so they never pull in Wan or Flux.
> Style is a thin preset layer over the Task-7.1 V2V recipe, not a new
> pipeline. This task (7.5) also flips two previously capability-gated
> buttons live now that Wan2.2 is built: the Task-3.4 Virtual Staging camera
> sweep and the Task-6.4 Storyforge Studio "animate this page" clip, both of
> which share the exact same Flux↔Wan load-swap pattern generation uses.
>
> Source: `02_DEVELOPMENT_PLAN.md` → "Phase 7 → Offline verify";
> `dev_phases/PHASE_7_VIDEO_STUDIO.md` Task 7.5's own "Done when": *network
> disconnected — T2V, I2V, V2V, face swap, upscale, and style each render one
> capped job; peak VRAM per job recorded (expect 12–16GB for Wan jobs —
> record the worst case); Wan exclusivity verified (acquiring it unloads the
> VLM/Flux, logs); the Phase-3 staging sweep and Phase-6 Storyforge clip
> buttons are now live and produce clips; expectation copy visible in every
> mode; Release VRAM → baseline; wipes clean.*

> **Sandbox status (read once).** This checklist and its helper
> `scripts/verify_phase7.py` were authored in Claude Code on web (Linux, no
> GPU) per `dev_phases/01_SANDBOX_WORKFLOW.md`. In the sandbox the script runs
> **for real** in mock mode — every routing / Model-Manager / idle-policy /
> session / exclusivity / base-independence code path executes for all eight
> jobs (T2V, I2V, V2V, Face Swap, Upscale, Style, the staging sweep, the
> Storyforge clip), including Wan's EXCLUSIVE acquire unloading a resident VLM
> and, separately, a resident Flux base (both proven with real Model-Manager
> log lines), the two base-independent tools proving only their own small
> footprint is ever resident, and the two Flux↔Wan load-swaps for the sweep +
> Storyforge clip. Only each engine's own *output* is mocked: Wan renders a
> representative Pillow clip (T2V/I2V/V2V/Style — a synthetic pattern for
> T2V/V2V, a Ken-Burns pan/zoom of the real upload for I2V), ReActor
> composites a temporally-stable face-swap region, Real-ESRGAN genuinely
> resizes+sharpens each frame, and the sweep/Storyforge clip render a
> Ken-Burns pan/zoom of the real staged still / illustrated page. So a green
> run here proves the **plumbing, the eight jobs' orchestration, the
> exclusivity + base-independence guarantees, the two gated-feature flips, and
> the VRAM accounting** — not real Wan/ReActor/Real-ESRGAN render **quality**
> or real gigabytes. Everything that needs the real engines, real weights,
> real render quality, or `nvidia-smi` is registered in
> `docs/DEFERRED_VERIFICATION.md` (Phase-7 rows **DV-251…DV-273** from Tasks
> 7.1–7.4, plus this task's **DV-274…DV-275**) and confirmed by re-running
> this exact checklist in **real mode** in Phase 8.

---

## 0. Preconditions

- [ ] **Phases 0–6 are green** on this machine.
- [ ] **Real mode is selected**, with the Phase-7 model files present:
  `OFFLINE_AI_EXECUTION_MODE=real` (or the `COMPONENT_MODE` override for
  `comfy`) so real Wan2.2 TI2V-5B / ReActor / Real-ESRGAN are used, with
  `WAN22_VIDEO_GGUF_DIR` holding the Wan pack. *(In the sandbox this stays
  `mock`; the checklist still runs, proving plumbing + exclusivity +
  base-independence + the two gated-feature flips + VRAM accounting.)*
- [ ] **The network is physically disconnected.** Pull the Ethernet cable
  and disable Wi-Fi **before** running the checklist. **DV-274.**

---

## 1. One-command automated verification

Most of this checklist is automated by `scripts/verify_phase7.py`. It boots
Video Studio in-process, drives **all eight jobs in sequence** (T2V → I2V →
V2V → Face Swap → Upscale → Style → the exclusivity swap-back-and-forth →
the Phase-3 sweep → the Phase-6 Storyforge clip), and prints **PASS / FAIL**
per item.

```bat
python scripts\verify_phase7.py
```

- [ ] The script finishes with **`PHASE 7 OFFLINE VERIFY: PASS (13 passed,
  0 failed / 13 checks)`** and exit code 0. **DV-274.**

The 13 automated checks and the manual/UI item each backs:

| ID | Automated check | Manual/UI item | Real-HW row |
|----|-----------------|----------------|-------------|
| P7-01 | Offline environment | §0 | DV-274 |
| P7-02 | T2V: one capped job renders; expectation copy present; peak VRAM logged | §2 | DV-251 |
| P7-03 | I2V: one capped job renders from an image | §2 | DV-252 |
| P7-04 | V2V: one capped job renders from a clip | §2 | DV-253 |
| P7-05 | Face Swap: one capped job renders, base-independent | §3 | DV-259, DV-260, DV-262 |
| P7-06 | Upscale: one capped job renders, base-independent | §4 | DV-264, DV-267 |
| P7-07 | Style: one capped job renders (preset over V2V) | §5 | DV-270, DV-271, DV-272, DV-273 |
| P7-08 | Wan exclusivity: unloads a resident VLM, and separately a resident Flux base, first (logged); holds the GPU alone | §6 | DV-254 |
| P7-09 | Phase-3 staging sweep is now live (Flux↔Wan swap, produces a clip) | §7 | DV-154 |
| P7-10 | Phase-6 Storyforge clip button is now live (Flux↔Wan swap, produces a clip) | §7 | DV-232 |
| P7-11 | Release VRAM → baseline from a warm state | §8 | DV-251..DV-273 |
| P7-12 | Leaving Video Studio wipes every sub-mode's jobs + unloads whatever was resident | §9 | DV-274 |
| P7-13 | Peak VRAM stayed ≤16GB in EVERY job; worst-case margin recorded | §10 | DV-275 |

The remaining sections are the **human eyeball** checks the script cannot
make (the rendered clips actually look right, the expectation copy reads
honestly in the UI, a real webcam/mic round-trip is not needed here) plus the
exact per-item expectations and the committed peak-VRAM table. Tick each
after you observe it.

---

## 2. Generate — T2V / I2V / V2V, one capped clip each

- [ ] Open `http://127.0.0.1:8000/pages/video_studio.html` → **Generate**.
  The expectation line reads (verbatim-close): *"Short, lower-resolution
  clips — a render takes several minutes on this hardware."* **visible before
  any job runs.**
- [ ] **Text → Video**: prompt a simple scene at the capped settings (≤5s,
  ≤720p). A watchable clip renders; the job shows step progress + a
  counting-down ETA. **DV-251.**
- [ ] **Image → Video**: upload a still, prompt gentle motion. The still
  comes to life with subtle motion. **DV-252.**
- [ ] **Video → Video**: upload a short clip, prompt a restyle at a mid
  denoise. The output keeps the input's motion/composition while the look
  shifts. **DV-253.**

*Automated echo:* **P7-02/P7-03/P7-04** (`GET /api/video_studio/caps` exposes
the hard caps + the expectation copy containing "several minutes";
`POST /generate` with `mode=t2v/i2v/v2v` each completes with a rendered clip
`data:` URL; peak VRAM read from the Model Manager's own load-time log line).

## 3. Face Swap — base-independent

- [ ] Open **Face Swap**. The expectation line mentions per-**frame**
  processing (verbatim-close: *"...every frame..."*), visible before any job
  runs.
- [ ] Upload a source face + a short target clip, run the swap. The face is
  swapped on every frame; the job shows per-frame progress. **DV-259,
  DV-260.**
- [ ] Confirm (server log / VRAM meter) that **no Wan or Flux base** is
  loaded during the swap — only the small ReActor tool. **DV-262.**

*Automated echo:* **P7-05** (`caps.base_independent == true`; after the job,
`model_manager.status().loaded_models == ["video_faceswap"]` — nothing else
resident; `job.meta.base_independent == true`).

## 4. Upscale — base-independent

- [ ] Open **Upscale**. The expectation line says per-frame upscaling is
  **slow** (visible before any job runs).
- [ ] Upload a short clip, upscale 2x. A before/after preview shows genuinely
  larger/sharper frames; progress is accurate. **DV-264.**
- [ ] Confirm **no Wan or Flux base** is loaded — only Real-ESRGAN.
  **DV-267.**

*Automated echo:* **P7-06** (`caps.base_independent == true`; after the job,
`model_manager.status().loaded_models == ["image_upscale"]`; `job.meta.
base_independent == true`).

## 5. Style — a preset over the V2V recipe

- [ ] Open **Style**. The same render-time expectation line as Generate is
  visible.
- [ ] Upload a clip, pick a preset (e.g. Cinematic), set strength to the
  midpoint, run it. The clip visibly restyles while keeping its motion/
  content recognizable. **DV-270, DV-271, DV-272.**
- [ ] Confirm Style loads **only** the Wan `video` base (the same exclusive
  lock as Generate) — no extra model file. **DV-273.**

*Automated echo:* **P7-07** (`GET /style/presets` lists presets + the
expectation copy; `POST /style` completes with a restyled clip;
`job.meta.style.preset` records the chosen preset).

## 6. Wan exclusivity — unloads the VLM/Flux first, holds the GPU alone

- [ ] With a VLM chat resident (Text Hub), open Video Studio and generate a
  clip. The server log shows the VLM's unload **before** `loading 'video'`.
- [ ] With an Image Studio Flux base resident, generate another clip. The log
  shows the Flux base's unload before Wan loads.
- [ ] While Wan is resident, attempt another product's action (e.g. an Image
  Studio generate). It is refused with a clear "GPU held exclusively"
  message until Video Studio is left / Release VRAM is pressed.

*Automated echo:* **P7-08** — the strongest exclusivity evidence in the run:
two swaps proven back-to-back, one with a resident VLM, one with a resident
Flux base. Log excerpt from an actual sandbox run
(`python scripts/verify_phase7.py`, mock mode):

```
one-product-at-a-time: 'video_studio' is switching in -- unloading 'text_hub' (vlm) first
video_studio: acquiring Wan 'video' EXCLUSIVELY -- unloading everything else first (['vlm'])
exclusive GPU lock taken by 'video_studio' -- no other product can load models until it releases
```

and, on the second swap:

```
one-product-at-a-time: 'video_studio' is switching in -- unloading 'image_studio' (image_primary) first
video_studio: acquiring Wan 'video' EXCLUSIVELY -- unloading everything else first (['image_primary'])
```

Both times `model_manager.get_manager().status().loaded_models == ['video']`
afterward — Wan runs **alone** — and a same-window `acquire()` from another
product raises `ExclusiveGpuLockError` until `release_all()` / leaving Video
Studio. **DV-254.**

## 7. The two gated-feature flips — Phase 3 sweep + Phase 6 Storyforge clip

- [ ] Open Virtual Staging (Image Studio), stage a room, then run the
  **camera sweep**. It is no longer gated (Wan2.2 is installed): a short
  clip renders via the logged Flux↔Wan load-swap. **DV-154.**
- [ ] Open Storyforge Studio (Atelier), author + illustrate a page, then
  click **"Animate this page."** It is no longer gated: a short clip renders
  via the logged Flux↔Wan load-swap. **DV-232.**

*Automated echo:* **P7-09** (`GET /api/image_studio/staging/sweep/capability`
→ `available: true`; `POST /sweep` on a plain staged-still image completes
with a rendered clip; the log contains `"staging sweep job … Flux stack
unloaded, Wan resident"`). **P7-10** (`GET /api/atelier/storyforge_studio/
config` → `video.available: true`; author → illustrate → `POST /video`
completes with a rendered clip; the log contains `"Storyforge: swapping to
Wan"`).

## 8. Release VRAM returns to baseline

- [ ] With Wan resident (from a Generate job), click **Release VRAM** on the
  dashboard. The bar drops to baseline within seconds, the exclusive lock
  clears, and `nvidia-smi` confirms the GPU memory is freed.

*Automated echo:* **P7-11** (warm a t2v job → `loaded_models` non-empty +
`exclusive_product() == 'video_studio'` → `POST /api/vram/release` →
`loaded_models == []`, `estimated_vram_gb == 0`, `exclusive_product() is
None`).

## 9. Leaving Video Studio wipes clean

- [ ] After running through Generate + Face Swap + Upscale + Style, navigate
  back to the dashboard (leaving Video Studio entirely). Every job's data is
  gone; nothing survives a page exit.

*Automated echo:* **P7-12** (with a t2v job AND a face-swap job both on
record, `POST /api/session/wipe {"product_id": "video_studio"}` 404s both
job polls; `model_manager.status().loaded_models == []`; VRAM meter at
`0.00GB`).

---

## 10. Peak VRAM across the phase

Per Task 7.5's own headline — "peak VRAM per job recorded (expect 12–16GB for
Wan jobs — record the worst case)". Read from the Model Manager's own
load-time log line (`"loading '%s' via %s for product '%s' (est %.2fGB)"`),
not a post-hoc poll (mirrors `verify_phase6.py`'s own finding on why a
post-hoc poll can understate a burst-load engine).

| Job | Dominant engine | Sandbox peak (log-derived estimate) | Real peak (Phase 8) |
|---|---|--:|--:|
| T2V | Wan2.2 TI2V-5B (`video`, GGUF Q8) | 13.00 GB | ____ GB |
| I2V | Wan2.2 TI2V-5B (`video`, GGUF Q8) | 13.00 GB | ____ GB |
| V2V | Wan2.2 TI2V-5B (`video`, GGUF Q8) | 13.00 GB | ____ GB |
| Face Swap | ReActor + InsightFace (`video_faceswap`, base-independent) | 2.00 GB | ____ GB |
| Upscale | Real-ESRGAN (`image_upscale`, base-independent) | 0.50 GB | ____ GB |
| Style | Wan2.2 TI2V-5B (`video`, GGUF Q8, same exclusive base as Generate) | 13.00 GB | ____ GB |
| Staging sweep (Phase 3) | Wan2.2 TI2V-5B during the swap; the Flux control base (`image_control`, Q5_K_S) reload-on-return is the taller of the two loads | 14.00 GB | ____ GB |
| Storyforge clip (Phase 6) | Wan2.2 TI2V-5B (`video`, Flux↔Wan swap) | 13.00 GB | ____ GB |
| **WORST CASE** | Staging sweep's Flux control-base reload-on-return (`image_control`) | **14.00 GB** | ____ GB |

- [ ] `scripts\verify_phase7.py`'s own printed table (mock: reproduced above,
  worst case **14.00GB / 16GB budget**, margin **2.00GB**) is reproduced, and
  the "Real peak VRAM" column above is filled in from `nvidia-smi -l 1`
  while running §2–§7 once each in real mode, network out. **DV-275.**

*Automated echo:* **P7-13** (every job's own peak ≤ the 16GB budget; the
worst case is identified by name with its margin; exactly 8 job peaks
recorded).

---

## Exit criteria

- [ ] `scripts\verify_phase7.py` → **PASS (13 passed, 0 failed)** in **real**
  mode with the network out (**DV-274**).
- [ ] Every manual box above ticked (the per-task rows they cite —
  DV-154, DV-232, DV-251…DV-273, plus DV-274…DV-275 from this task).
- [ ] The committed peak-VRAM table (§10) has its "Real peak VRAM" column
  filled in from the production machine, and the worst-case margin is
  recorded in `dev_phases/PHASE_7_VIDEO_STUDIO.md`'s own "Done when" sense.
- [ ] The exclusivity log excerpts (§6) and the two gated-feature-flip log
  excerpts (§7) are reproduced on the real machine with the real engines,
  confirming the same ordering.
- [ ] Committed and tagged **`phase-7-complete`**
  (`dev_phases/PHASE_7_VIDEO_STUDIO.md` → "Phase exit criteria").

> **In the sandbox now:** `python scripts/verify_phase7.py` (mock mode)
> prints `PHASE 7 OFFLINE VERIFY: PASS (13 passed, 0 failed / 13 checks)` and
> reports a **worst-case peak of 14.00GB / 16GB budget** (margin 2.00GB —
> the Staging sweep's Flux control-base reload-on-return, not Wan itself)
> across all eight jobs — proving one capped T2V/I2V/V2V/Face-Swap/Upscale/
> Style job each, end to end, offline; Wan's exclusive acquire unloading a
> resident VLM and, separately, a resident Flux base (both log-verified) and
> then holding the GPU alone; Face Swap and Upscale running with ONLY their
> own small tool resident (no Wan/Flux); the Phase-3 staging sweep and
> Phase-6 Storyforge clip buttons both now live and producing clips via the
> same logged Flux↔Wan load-swap; the honest render-time expectation copy
> present in every mode; Release VRAM returning to baseline; and leaving
> Video Studio wiping every job clean. The real-engine / real-quality /
> real-VRAM / real-browser / cable-out confirmations are **DV-154, DV-232,
> DV-251…DV-275** in `docs/DEFERRED_VERIFICATION.md`, walked in Phase 8.
