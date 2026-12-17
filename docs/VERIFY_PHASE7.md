# Verify Phase 7 — Video Studio offline checklist

The phase-closing acceptance test for **Phase 7 — Video Studio** (Face Swap,
Upscale, Style), plus Virtual Staging's clip. Run it on the **production-spec
machine** (Linux, 16 GB NVIDIA card) with the **network cable physically
out**, after `docs/VERIFY_PHASE0.md` through `VERIFY_PHASE6.md` are green (Phase 4
has no checklist: its features were removed). When every box below is ticked,
Phase 7 is done.

> **What is under test:** ReActor video face swap, Real-ESRGAN per-frame upscale,
> Style's six filter looks and its Anime look, all offline. Face Swap and Upscale are
> **base-independent**: each loads its own small tool and never a Flux base. Style's
> filter looks and Virtual Staging's pan-and-zoom clip load **no model at all**, so
> they leave whatever is on the card alone. Style's Anime look loads the vision model and
> then Image Studio's FLUX base.
>
> **What changed.** Generate (T2V/I2V/V2V) went on 2026-12-08. Wan2.2, which Style
> and the staging camera sweep still ran on, went on 2026-12-15 (the owner's
> decisions M and N), with its exclusive GPU lock and the Flux↔Wan swap. Their
> ledger rows are `➖ retired`. P7-04, P7-05 and P7-06 keep their numbers and now
> check the filter looks, that they need no GPU, and the pan-and-zoom clip. P7-10 is new:
> the Anime look.

> **Sandbox status (read once).** `scripts/verify_phase7.py` runs in mock mode
> without a GPU. The routes, the Model Manager, the jobs, the session wipe, **Style
> and the staging clip** run for real there; only the engines' output is mocked
> (ReActor composites a face-swap region, Real-ESRGAN's stand-in resizes and sharpens
> each frame), and the VRAM numbers are the Model Manager's estimates. Real quality
> and real gigabytes are rows in `docs/DEFERRED_VERIFICATION.md` (the live ones among
> **DV-259…DV-275**, plus **DV-283**, **DV-303**, **DV-304** and **DV-305**), confirmed by running
> this checklist in **real mode**.

---

## 0. Preconditions

> **Server log lines.** The manual steps below that read the server log mean the console the
> launcher runs in. The app's own lines (`offline_ai.*`: model loads and unloads, session wipes,
> cache hits, idle unloads) print there at INFO with a time stamp, beside uvicorn's own lines
> (KI-136, fixed 2026-12-12). The automated script captures them in-process as before.

- [ ] **Phases 0–6 are green** on this machine (Phase 4 has no checklist).
- [ ] **Real mode is selected**, with the Phase-7 model files present:
  `OFFLINE_AI_EXECUTION_MODE=real` (or
  `OFFLINE_AI_COMPONENT_MODES=comfy=real,structure=real,vlm=real`) so the real ReActor,
  Real-ESRGAN, FLUX and vision model are used.
- [ ] **The network is physically disconnected.** Pull the Ethernet cable
  and disable Wi-Fi **before** running the checklist. **DV-274.**

---

## 1. One-command automated verification

Most of this checklist is automated by `scripts/verify_phase7.py`. It boots
Video Studio in-process, drives **every job in sequence** (Face Swap →
Upscale → Style's six filter looks → Style beside a loaded model → Style's Anime →
the staging clip),
and prints **PASS / FAIL** per item.

```bash
env/bin/python scripts/verify_phase7.py
```

Stop the app first: the script boots its own copy in-process, whose start and
stop wipe the app's session files and Knowledge Base.

- [ ] The script finishes with **`PHASE 7 OFFLINE VERIFY: PASS (10 passed,
  0 failed / 10 checks)`** and exit code 0. **DV-274.**

> **Real mode** (KI-148, 2026-12-15). Set the engines real for the run
> (`OFFLINE_AI_COMPONENT_MODES=comfy=real,structure=real,vlm=real`) and give the
> script real inputs: `--clip` (a short clip of one person, with sound: the script's own
> stand-in is a few plain colours), `--face-source` (a photo with one clear face) and
> `--staged-image` (a staged room for the pan-and-zoom clip), plus `--out DIR` to save
> every clip, to look at. Each job waits up to `--timeout S` (1800 s by default
> with an engine real, 60 s in mock mode). "Nothing loaded" (P7-07, P7-08) is the
> run's starting reading plus 1 GB. Results on machine 3: `BRINGUP_LOG.md` 2026-12-15
> and 2026-12-16 (10 of 10).

The 10 automated checks and the manual/UI item each backs:

| ID | Automated check | Manual/UI item | Real-HW row |
|----|-----------------|----------------|-------------|
| P7-01 | Offline environment | §0 | DV-274 |
| P7-02 | Face Swap: one capped job renders, base-independent | §2 | DV-259, DV-260, DV-262 |
| P7-03 | Upscale: one capped job renders, base-independent (plain and with Enhance) | §3 | DV-264, DV-267, DV-283 |
| P7-04 | Style: all six filter looks render, no model loaded; expectation copy present | §4 | DV-304 |
| P7-05 | Style needs no GPU: a loaded VLM, then a loaded Flux base, stays loaded | §5 | DV-304 |
| P7-06 | Phase-3 staging clip: pan and zoom, no model; the Flux base stays loaded | §6 | DV-303 |
| P7-07 | Release VRAM → baseline from a warm state | §7 | DV-259..DV-269 |
| P7-08 | Leaving Video Studio wipes every sub-mode's jobs + unloads whatever was resident | §8 | DV-274 |
| P7-09 | Peak VRAM stayed ≤16GB in EVERY job; worst-case margin recorded | §9 | DV-275 |
| P7-10 | Style's Anime: FLUX redraws the keyframes; size, length and sound kept; labelled | §4 | DV-305 |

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
- [ ] Swap once on a clip without sound and once on an animated PNG or WebP: both work, at
  the clip's own speed, and the page says "This clip has no audio track." **DV-308,
  DV-325, DV-384.**
- [ ] Confirm (server log / VRAM meter) that **no Flux base** is
  loaded during the swap — only the small ReActor tool. **DV-262.**

*Automated echo:* **P7-02** (`caps.base_independent == true`; after the job,
`model_manager.status().loaded_models == ["video_faceswap"]` — nothing else
resident; `job.meta.base_independent == true`).

## 3. Upscale — base-independent

- [ ] Open **Upscale**. The expectation line says per-frame upscaling is
  **slow** (visible before any job runs).
- [ ] Upload a short clip, upscale 2x. A before/after preview shows genuinely
  larger/sharper frames; progress is accurate. The result's long side stops at 2560 px;
  where that cuts the size asked for, the page says so. **DV-264, DV-325.**
- [ ] Confirm **no Flux base** is loaded — only Real-ESRGAN.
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

## 4. Style — six filter looks and Anime

- [ ] Open **Style**. The expectation line (verbatim-close: *"Six looks are classic image
  filters over your own footage: nothing is invented… Anime is redrawn by AI on the graphics
  card."*) is **visible before any job runs.**
- [ ] Upload a short clip and run each look: Cinematic film-look, Watercolor, Oil
  painting, Ink comic, Flat vector, Cartoon. Each reads as itself, and **nothing
  shimmers**: still parts of the picture stay still, with no crawling texture or
  colours. The audio is kept, and the clip's size and length are the original's.
  **DV-304.**
- [ ] Run one look at the slider's subtle end and its strong end: the difference is
  plain. Tick **Add cinema bars (2.39:1)** with Cinematic: black bars, top and bottom.
- [ ] For these six the bars are named ("Choosing the colours", "Applying the look 40/165"), and the
  VRAM meter doesn't move.

- [ ] Pick **Anime**: its card says "Redrawn by AI: faces and details may change", and the line
  under the looks gives the VRAM and the time. Run it on a short clip of one person, not a
  close-up: it reads as anime, the person stays the same one, with their own skin colour, the
  room and the movement are kept, the sound is kept, and nothing flickers or leaves a ghost.
  The bars read "Looking at the scene", "Restyling keyframes 4/7", "Carrying the look to the
  frames 40/60". **DV-305.**

*Automated echo:* **P7-10** (an Anime job: the clip's size, frames and sound, the label, only
the FLUX base loaded after it), and **P7-04** (`GET /style/presets` lists the six looks and the
expectation copy; a job per look ends in an mp4 with the clip's frames and sound;
the log shows no model load and no ComfyUI workflow).

## 5. Style's filter looks need no GPU

- [ ] With a VLM chat resident (Text Hub), run a Style job with a filter look. The VRAM meter stays where
  it was and the next chat reply starts at once: the VLM was never unloaded.
- [ ] While a Face Swap is running, submit a Style job: it runs beside it. The other
  way round too: a Style job blocks nothing.

*Automated echo:* **P7-05** (a Style job with the VLM loaded, then one with the Flux
base loaded: the same model is loaded after each, the VRAM reading didn't move, and no
GPU lock was taken).

## 6. Virtual Staging's pan-and-zoom clip

- [ ] Open Virtual Staging (Image Studio), stage a room, then make the **pan-and-zoom
  clip**: smooth, no border, nothing in it that isn't in the photo. The staging Flux
  base stays loaded. **DV-303.**

*Automated echo:* **P7-06** (`POST /api/image_studio/staging/sweep` on a staged image
makes the clip; multi-view's Flux base is still loaded after it; no ComfyUI workflow in
the log).

## 7. Release VRAM returns to baseline

- [ ] With a tool resident (from a Face Swap), click **Release VRAM** in the page's top
  bar (not on the dashboard: leaving Video Studio already unloads it, KI-130). The bar
  drops to baseline within seconds, and `nvidia-smi` confirms the
  GPU memory is freed.
- [ ] Start an **Anime** clip and click **Release VRAM** once FLUX is drawing; answer **OK**.
  The card empties within seconds and stays empty, and the page says "Stopped: Release VRAM
  freed the GPU." Start a Face Swap: it runs as usual (the owner's answer O).
- [ ] Start a Face Swap and click **Cancel** beside its bar: within seconds the GPU is
  quiet and the page says "Stopped: you cancelled it." **DV-318.**

*Automated echo:* **P7-07** (warm a Face Swap job → `loaded_models` non-empty →
`POST /api/vram/release` → `loaded_models == []`, `estimated_vram_gb == 0`).

## 8. Leaving Video Studio wipes clean

- [ ] After running through Face Swap + Upscale + Style, navigate
  back to the dashboard (leaving Video Studio entirely). Every job's data is
  gone; nothing survives a page exit.
- [ ] Leave Video Studio while a job is still rendering: the log shows
  "session wipe: cancelled the Video Studio <job>" (e.g. "the Video Studio
  face swap") and "ComfyUI:
  interrupted prompt …", and the GPU goes idle (KI-002). **DV-294.**
- [ ] After a Face Swap, ComfyUI's `input/` and `output/`
  folders hold no `offline_ai_*` files (KI-003). **DV-293.**

*Automated echo:* **P7-08** (with a Style job AND a face-swap job both on
record, `POST /api/session/wipe {"product_id": "video_studio"}` 404s both
job polls; `model_manager.status().loaded_models == []`; VRAM meter at
`0.00GB`).

---

## 9. Peak VRAM across the phase

Read from the Model Manager's own load-time log line (`"loading '%s' via %s for
product '%s' (est %.2fGB)"`), not a post-hoc poll (mirrors `verify_phase6.py`'s own
finding on why a post-hoc poll can understate a burst-load engine).

| Job | Dominant engine | Sandbox peak (log-derived estimate) | Real peak |
|---|---|--:|--:|
| Face Swap | ReActor + InsightFace (`video_faceswap`, base-independent) | 2.00 GB | 3.85 GB ¹ |
| Upscale | Real-ESRGAN (`image_upscale`, base-independent) | 4.90 GB (4×) | 1.01 GB (2×) ¹ |
| Style, the filter looks | none (CPU) | +0 GB | +0 GB ¹ |
| Style, Anime | the vision model, then FLUX Q5_K_S + ControlNet (`image_control`) | 14.00 GB | 15.40 GB ¹ |
| Staging clip (Phase 3) | none (CPU) | +0 GB | +0 GB ¹ |
| **WORST CASE** | Style, Anime | **14.00 GB** | 15.40 GB ¹ |

¹ Machine 3 (RTX 2000 Ada 16 GB), 2026-12-15, the whole card, `nvidia-smi`. The run's own
overall peak is higher (14.50 GB in mock mode) because P7-05 and P7-06 load a Flux base to
show that Style and the clip leave it alone.

- [ ] `scripts/verify_phase7.py`'s own printed table (mock: worst case **14.00GB / 16GB
  budget**, margin **2.00GB**) is reproduced, and the "Real peak" column is confirmed
  from `nvidia-smi -l 1` while running §2–§6 once each in real mode, network out.
  **DV-275.**

*Automated echo:* **P7-09** (every job's own peak ≤ the 16GB budget; the
worst case is identified by name with its margin; a peak recorded for every
job).

---

## Exit criteria

- [ ] `scripts/verify_phase7.py` → **PASS (10 passed, 0 failed)** in **real**
  mode with the network out (**DV-274**).
- [ ] Every manual box above ticked (the rows they cite: the live ones among
  DV-259…DV-275, DV-283, DV-303…DV-305, DV-308, DV-318, DV-325, DV-384).
- [ ] The peak-VRAM table (§9) has its "Real peak" column filled in from the
  production machine.
- [ ] Committed and tagged **`phase-7-complete`**
  (`dev_phases/PHASE_7_VIDEO_STUDIO.md` → "Phase exit criteria").

> **In the sandbox now:** `python scripts/verify_phase7.py` (mock mode) prints
> `PHASE 7 OFFLINE VERIFY: PASS (10 passed, 0 failed / 10 checks)` and a **worst-case
> job peak of 14.00GB / 16GB budget** (Style's Anime). It proves one capped Face Swap and
> Upscale job with only their own small tool loaded, the six filter looks and the
> staging clip for real with no model loaded, the Anime look with its FLUX and vision model
> mocked, a loaded VLM and a loaded Flux base left
> alone by Style, the expectation copy in every mode, Release VRAM back to baseline,
> and leaving Video Studio wiping every job. The real engines, real VRAM, a real
> browser and the cable out are rows in `docs/DEFERRED_VERIFICATION.md`.
