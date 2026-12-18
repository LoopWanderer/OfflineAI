# VRAM measured (Task 8.4)

What every job of OFFLINE AI takes on a 16 GB card: the card's peak memory, the container's peak RAM and the time,
measured on the card under Linux. It closes Task 8.4 (`dev_phases/PHASE_8_HARDWARE_BRINGUP.md`). The evidence for each
number is in `BRINGUP_LOG.md` and `DEFERRED_VERIFICATION.md`; this page brings it together.

**The answer: every job fits.** The highest peak of a single job is **15.94 GB** (the Brand Designer's four logos, and a
Clothes Designer design: FLUX at 1024²), and the highest of any run **15.95 GB** (`verify_phase6.py`, the same logos),
against the card's 16.38 GB (16,380 MiB). No job ran out of memory unless one was forced to, and then the app switched to
the smaller model and finished (§3). The highest RAM of a job is **20.7 GB** (the Clothes Designer's try-on), of a run since
2026-12-17 the same, and 22.8 GB for the Image Studio run of 2026-12-16, against the container's 31 GB (30.3 GB before
KI-195 was fixed).

## 1. How it was measured

| | |
|---|---|
| Card | NVIDIA RTX 2000 Ada, 16 GB (16,380 MiB), driver 595.112.13, CUDA 13.2 |
| Machine | machine 3, a container on a rented machine; RAM capped at 31.0 GB (cgroup v1) |
| Engines | ComfyUI 0.47.0 with its default flags (dynamic VRAM on), llama.cpp build 13063, the app's real mode |
| VRAM | the whole card by `nvidia-smi`, every 0.2 s within each job (every 2 s for a whole run); GB = MiB ÷ 1000, as in every entry of the log |
| RAM | the container's `total_rss` (cgroup v1 `memory.stat`), the figure its 31 GB cap applies to |
| Time | from the POST to the job's end, starting from an empty card: model loads are included |
| Each job | Release VRAM first, wait until the card is under 0.9 GB, then one job at the page's defaults |

Tools: `~/bringup_inputs/dv_checks/tools/g6_modes.py` (Image Studio, 2026-12-16) and `g17_jobs.py` (everything else,
2026-12-18: `run_g17_vram` to `run_g17_vram4`), both through the app's HTTP API, with `scripts/bringup/measure.sh` around
each run. A few rows come from earlier runs, named where they appear. On another card, run the same two tools again (§6):
the peaks belong to this card and its driver.

The **estimate** is the Model Manager's figure for the models a job loads (`config.MODEL_TABLE`, `vram_gb`). The VRAM bar
doesn't show it: the bar reads the card. Where the two differ by more than 1 GB, see §5.

## 2. Every job

One job at a time from an empty card, at the page's defaults, so the time includes loading the models. "Card" is the
whole card's peak during the job, "estimate" the Model Manager's figure for the models the job loads (bold where the
card goes more than 1 GB over it, §5). RAM is the container's peak during the job; for Image Studio the run kept only
its own peak, **22.8 GB**, which bounds each of its jobs, and for Enhance its run's, 8.1 GB.

**Image Studio** (`run_g6_modes`, 2026-12-16; Enhance `run_g9_enhance`, 2026-12-16; training 2026-12-15)

| Job | Time | Card | Estimate | RAM |
|---|--:|--:|--:|--:|
| Generate, text to image | 167 s | 14.44 GB | 14.5 | ≤ 22.8 GB |
| Generate, image to image | 171 s | 14.47 GB | 14.5 | ≤ 22.8 GB |
| Generate with a reference picture | 249 s | 15.36 GB | 14.5 | ≤ 22.8 GB |
| Generate with a reference and depth (the highest in Image Studio) | 251 s | **15.81 GB** | **14.5** | ≤ 22.8 GB |
| Inpaint | 141 s | 13.80 GB | **11.0** | ≤ 22.8 GB |
| Outpaint | 126 s | 14.09 GB | **11.0** | ≤ 22.8 GB |
| Remove background | 3 s | 4.09 GB | **1.0** | ≤ 22.8 GB |
| Replace background | 138 s | 14.54 GB | **12.0** | ≤ 22.8 GB |
| Upscale 4× | 12 s | 4.35 GB | 4.9 | ≤ 22.8 GB |
| Face restore | 2 s | 1.21 GB | 1.0 | ≤ 22.8 GB |
| Sketch | 225 s | 13.54 GB | 14.0 | ≤ 22.8 GB |
| Style transfer | 199 s | 13.25 GB | 14.0 | ≤ 22.8 GB |
| Style transfer with a style picture | 282 s | 13.73 GB | 14.0 | ≤ 22.8 GB |
| Try-on | 145 s | 13.88 GB | **11.0** | ≤ 22.8 GB |
| Face swap | 7 s | 3.22 GB | **2.0** | ≤ 22.8 GB |
| Enhance, a dim photo 2× | 14 s | 1.06 GB | 4.9 | ≤ 8.1 GB |
| Enhance a portrait with AI detail (0.25 / 0.45) | 138 / 140 s | 12.47 / 12.86 GB | 14.5 | ≤ 8.1 GB |
| Enhance a portrait without AI detail | 9 s | 4.53 GB | 4.9 | ≤ 8.1 GB |
| Custom Subject: auto-caption (`run_g17_vram`) | 11 s | 7.42 GB | **6.05** | 8.0 GB |
| Custom Subject: training (`fluxgym_person_train`) | 1,629 s | 13.97 GB | 15.5 | 16.8 GB |
| Custom Subject: a picture with the subject | 149 s | 14.68 GB | 14.5 | ≤ 22.8 GB |

**Virtual Staging** (`run_g17_vram`, 2026-12-18; extra angles DV-411, 2026-12-17)

| Job | Time | Card | Estimate | RAM |
|---|--:|--:|--:|--:|
| Room analysis (the structure maps) | 15 s | 2.09 GB | 1.5 | 5.8 GB |
| Furnish | 174 s | 12.38 GB | 13.5 | 9.2 GB |
| Restyle | 185 s | 12.38 GB | 13.5 | 9.8 GB |
| Exterior | 192 s | 14.56 GB | 14.0 | 13.6 GB |
| Place My Furniture | 228 s | 11.26 GB | 13.5 | 9.8 GB |
| Touch-up | 149 s | 10.33 GB | 13.5 | 8.0 GB |
| Upscale | 2 s | 0.80 GB | 4.9 | 6.0 GB |
| Pan-and-zoom clip (on the processor) | 2 s | 0.16 GB | 0 | 6.5 GB |
| Look-around 360° view | 221 s | 14.83 GB | **11.0** | 16.7 GB |
| Extra angles, a set of three (first set; the same again 280 s) | 618 s | 12.38 GB | 14.0 | 16.0 GB |

**Chat and Text Hub** (`run_g17_vram`, 2026-12-18, but the novel: `run_g17_vram2`)

| Job | Time | Card | Estimate | RAM |
|---|--:|--:|--:|--:|
| Chat, one answer | 13 s | 7.36 GB | **6.05** | 7.6 GB |
| Chat about a picture | 6 s | 7.41 GB | **6.05** | 7.5 GB |
| Translation | 27 s | 7.36 GB | **6.05** | 6.7 GB |
| Essay | 26 s | 7.36 GB | **6.05** | 7.3 GB |
| Novel draft, three chapters of about 800 words | 154 s | 7.22 GB | **6.05** | 4.0 GB |

**Knowledge Base** (`run_g17_vram3`, `run_g17_vram4`, 2026-12-18; the video DV-023, 2026-12-16)

| Job | Time | Card | Estimate | RAM |
|---|--:|--:|--:|--:|
| A text document (a one-page PDF): embeddings on the processor | 9 s | 0.00 GB | 0 | 3.6 GB |
| A picture, described by the chat model | 15 s | 7.26 GB | **6.05** | 4.9 GB |
| A 60 s video: the chat model and faster-whisper together (`verify_phase0.py`) | – | 12.05 GB | **8.55** | ≤ 9.6 GB |

**Audio Studio** (`run_g17_vram2`, 2026-12-18; the 60 s song KI-165, 2026-12-15)

| Job | Time | Card | Estimate | RAM |
|---|--:|--:|--:|--:|
| Text to speech, one sentence (5.4 s of speech) | 13 s | 2.10 GB | 2.5 | 7.4 GB |
| Transcription of a 30 s recording | 6 s | 3.81 GB | **2.5** | 6.7 GB |
| Music, a 30 s song | 19 s | 9.28 GB | 8.5 | 5.8 GB |
| Music, a 60 s song (for about a second, as it is decoded) | – | 10.36 GB | **8.5** | – |
| Vocal mix (the music model still loaded) | 2 s | 8.19 GB | 8.5 | 5.8 GB |

**Video Studio** (`run_g17_vram2`, 2026-12-18; face swap KI-153, redraw `style_anime_round2*`, 2026-12-15 and 16)

| Job | Time | Card | Estimate | RAM |
|---|--:|--:|--:|--:|
| Upscale 2×, a 3.8 s clip (93 frames, to 1280 × 736) | 88 s | 0.91 GB | 4.9 | 6.3 GB |
| Style filter, a 2 s clip (on the processor) | 2 s | 0.27 GB | 0 | 5.9 GB |
| Face swap, 165 frames | 111 s | 3.85 GB | **2.0** | – |
| AI redraw, a 5.5 s clip | 525 s | 14.40 GB | 14.0 | ≤ 13.3 GB |
| AI redraw, a 2 s clip with cuts | 448 s | 12.67 GB | 14.0 | ≤ 17.7 GB |

**Atelier** (`run_g17_vram2`, `run_g17_vram3`, 2026-12-18; speaking practice group 5, 2026-12-16)

| Job | Time | Card | Estimate | RAM |
|---|--:|--:|--:|--:|
| Language Teacher: a course (Spanish A1) | 51 s | 7.48 GB | **6.05** | 6.2 GB |
| Language Teacher: a lesson's pictures and audio (3 pictures, 6 clips) | 272 s | 13.34 GB | 14.5 | 11.0 GB |
| Language Teacher: speaking practice on the page (not a job) | 47 s | 3.47 GB | – | 5.1 GB |
| Wedding: a checklist | 26 s | 7.48 GB | **6.05** | 6.7 GB |
| Wedding: an invitation | 114 s | 13.89 GB | 14.5 | 10.2 GB |
| Wedding: a photo restored (faces, then 2×) | 6 s | 1.53 GB | 4.9 | 7.1 GB |
| Wedding: a 30 s song | 17 s | 9.64 GB | **8.5** | 8.6 GB |
| Brand Designer: a concept | 13 s | 7.21 GB | **6.05** | 4.1 GB |
| Brand Designer: four logos (the highest job, with the next but one) | 291 s | **15.94 GB** | **14.5** | 9.8 GB |
| Clothes Designer: a photo analysis | 11 s | 7.78 GB | **6.05** | 7.6 GB |
| Clothes Designer: a design (one shirt) | 165 s | **15.94 GB** | **14.5** | 9.7 GB |
| Clothes Designer: a try-on (the highest RAM) | 148 s | 14.16 GB | **11.0** | **20.7 GB** |

Every picture, sound and text of these runs was looked at: nothing broken (sheets `run_g17_vram/` and
`run_g17_vram2/sheet.png`).

## 3. The fallbacks to smaller models, forced

When a FLUX job runs out of memory, the app frees ComfyUI and runs the same recipe again on the next smaller model
(`run_workflow_with_fallback`): fp8 → Q5_K_S for Generate, Q5_K_S → Q4_K_M for the ControlNet, staging and Fill recipes.
With ComfyUI's default flags (dynamic VRAM) a job streams weights rather than run out of memory, so every forced case
below started ComfyUI with `--highvram` and, where needed, held part of the card in a second process (`torch.empty`). The
holds fit this card; on another, size them from a run with nothing held (`PROJECT_STATUS.md` §6, "Practical notes").

| Job | Forced how | What happened | Time | Card | Where |
|---|---|---|---|---|---|
| Generate, reference + depth at 1536² (DV-075) | `--highvram`, nothing held | fp8 ran out at 15.74 GB; the driver switched to `generate_ref_q5ks.json`, which finished: `base=Q5_K_S`, `downgraded=True` | 315 s | 15.74 GB | machine 2, 2026-12-11 |
| Sketch at 1536² (DV-094) | `--highvram`, 3.5 GiB held | Q5_K_S ran out after 262 s; "retrying on Q4_K_M", which loaded in full and finished | 673 s | 15.92 GB | pod, 2026-12-10 |
| Furnish with a reference (DV-137) | 2.0 GiB held | Q5_K_S ran out at the first step; Q4_K_M finished (3.0 GiB was too much: both ran out, KI-110's plain message) | 856 s | 15.89 GB | pod, 2026-12-10 |
| Furnish, `fill_band` (KI-112) | 5.5 GiB held | Q5_K_S failed with KI-112's device error, now caught; Fill Q4_K_M finished. With 7.0 GiB both failed and the job ended with KI-110's message | 492 s | 15.86 GB | pod, 2026-12-11 |
| Place My Furniture (DV-145) | 6.4 GiB held | Fill Q5_K_S ran out; Fill Q4_K_M finished, 0 pixels changed outside the mask | 510 s | – | machine 2, 2026-12-11 |
| Extra angles, three (DV-151) | 5.0 GiB held | Q5_K_S ran out at angle 1; Q4_K_M did all three | 651 s | 15.89 GB | pod, 2026-12-10 |
| Touch-up (DV-157) | 7.5 GiB held | Fill Q5_K_S ran out; Q4_K_M finished with the same plant | 295 s | – | machine 2, 2026-12-11 |
| Generate at 1024² (group 6) | `--highvram`, nothing held | no switch: fp8 still fits at 1024² | 202 s | 14.42 GB | machine 3, 2026-12-16 |

The recipes have changed since the pod's runs (one pass instead of two, KI-105), but the fallback path has not. The
one unforced out-of-memory seen on the current code was a job sent the moment another product's job was stopped:
KI-157, fixed and checked (DV-299).

## 4. Loading, unloading and switching (machine 3, 2026-12-16)

| What | Result | Ledger |
|---|---|---|
| Release VRAM with the chat model loaded | 7,200 → 4 MiB in 1.6 s; the bar followed at 2.3 s | DV-003 |
| Release VRAM during jobs | every running job stops ("Stopped: Release VRAM freed the GPU."); nothing loaded again in the 25–60 s watched | answer O, 2026-12-16 |
| A chat, then a Generate | `unloading 'text_hub' (vlm) first`, llama-server stopped, then `loading 'image_primary'`: 7,200 → 4 → 12,392 MiB | DV-004 |
| Leaving Image Studio after a picture | card freed in 0.9 s (11,684 → 190 MiB); leaving a chat keeps the chat model for its 600 s window | DV-008 |
| The idle unload, windows shortened to 40 s | 11.7 GB → 196 MiB 43.1 s after the job ended | DV-007 |
| The chat model and faster-whisper together, taking in a 60 s video | peak 12.05 GB, no out-of-memory | DV-023 |
| A product switch while a job runs | the job stops; the next waits until the card is free (KI-157); peaks 12.13, 0.98, 10.36, 7.35, 13.45 GB | DV-294, DV-299 |
| The VRAM bar against `nvidia-smi` | read 0.42 GB high (KI-184); since the fix the same to 0.01 GB: 0.0, 7.03 and 0.14 GB against 4, 7,202 and 140 MiB (its GB is 1,024 MiB) | DV-002, DV-317 |

## 5. Where the estimate is off

The VRAM bar reads the card itself (KI-184, DV-317). The estimate, summed over the models loaded, shows in Atelier's
"Loaded models: … (~N GB)" line, in the log and in a job's meta, and on the bar only when the card can't be read. No
decision reads it: models unload one product at a time (§4), so a wrong estimate has never caused an out-of-memory. These
jobs go more than 1 GB above it:

| Models (estimate) | Jobs | Card |
|---|---|---|
| `vlm` (6.05) | chat, a picture in chat, translation, essay, novel, auto-caption, a picture in the Knowledge Base, the course, the checklist, the concept, the photo analysis | 7.21–7.78 GB |
| `vlm` + `stt` (8.55) | a 60 s video in the Knowledge Base | 12.05 GB |
| `image_inpaint` (11.0) | Inpaint, Outpaint, Try-on, the Clothes Designer's try-on, the look-around | 13.80–14.83 GB |
| `image_removebg` + `image_inpaint` (12.0) | Replace background | 14.54 GB |
| `image_removebg` (1.0) | Remove background | 4.09 GB |
| `image_primary` (14.5) | Generate with a reference and depth, the four logos, a Clothes Designer design | 15.81–15.94 GB |
| `image_faceswap`, `video_faceswap` (2.0) | Face swap; the video face swap | 3.22; 3.85 GB |
| `stt` (2.5) | Transcription | 3.81 GB |
| `music` (8.5) | the Wedding song; a 60 s song as it is decoded | 9.64; 10.36 GB |

The other way round, the estimate is more than 1 GB above the card for Furnish, Restyle, Place My Furniture, Touch-up and
the extra angles (13.5 and 14.0 against 10.33–12.38 GB), the upscales (4.9 against 0.80–1.06 GB), a lesson's pictures
(14.5 against 13.34) and the training (15.5 against 13.97).

For FLUX, ComfyUI's dynamic VRAM keeps as much of the model on the card as fits, so those peaks follow the free memory as
well as the model. The chat model's don't: llama.cpp sets aside its whole context (16,384 tokens) when it loads, so every
job with it lands between 7.2 and 7.8 GB. KI-350 records these gaps; KI-165 recorded the audio engines' earlier ones.

## 6. On another machine

The peaks above belong to this card, its driver and ComfyUI 0.47's dynamic VRAM. The tools live in
`~/bringup_inputs/dv_checks/tools`, which comes with the copy of `~/bringup_inputs` (`PROJECT_STATUS.md` §6), with the
FLUX-made people they use. On the owner's PC (`PROJECT_STATUS.md` §4a), with the app installed and its models in place:

```bash
cd ~/Documents/OfflineAI; T=~/bringup_inputs/dv_checks/tools; B=~/bringup_inputs/dv_checks
export MODES=vlm=real,embeddings=real,whisper=real,comfy=real,structure=real,tts=real,music=real
mkdir -p $B/run_pc_modes $B/run_pc_jobs
scripts/bringup/measure.sh pc_modes $T/run_job.sh $B/run_pc_modes $T/g6_modes.py
scripts/bringup/measure.sh pc_jobs  $T/run_job.sh $B/run_pc_jobs  $T/g17_jobs.py
```

About 50 minutes each. Each job's line in `client.out` starts with `===` and gives its time, peak and estimate; the
SUMMARY table at the end lists them. If a peak comes within 0.3 GB of the card's size, look at that job first.
