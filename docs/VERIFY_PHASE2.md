# Verify Phase 2 — Image Studio core offline checklist

The phase-closing acceptance test for **Phase 2 — Image Studio (core)**. Run
it on the **production-spec machine** (Linux, 16 GB NVIDIA card) with the
**network cable physically out**, after `docs/VERIFY_PHASE0.md` and
`docs/VERIFY_PHASE1.md` are green. When every box below is ticked, Phase 2
is done.

> **What Phase 2 delivers (the thing under test):** the Image Studio mode
> switcher — **Generate** (T2I / img2img / reference-guided), **Edit**
> (inpaint / outpaint / background removal+replace / upscale / face
> restore), the **control-heavy** modes forced onto Flux GGUF Q5_K_S
> (sketch-to-image, style transfer), **Try-On** (CatVTON-Flux), **Custom
> Subject** (trainer + inference), and **Face Swap** (the child-face
> novelty was removed on 2026-12-12, owner decision) — all running **with the network unplugged**, each lazy-loading exactly the
> models `01_PROJECT_DESIGN.md` §4.2b prescribes and nothing more. Source:
> `02_DEVELOPMENT_PLAN.md` → "Phase 2 — Image Studio (core)" (Offline
> verify + VRAM budget) and "Definition of Done";
> `dev_phases/PHASE_2_IMAGE_STUDIO_CORE.md` Task 2.10.

> **Sandbox status (read once).** This checklist and its helper
> `scripts/verify_phase2.py` were authored in Claude Code on web (Linux, no
> GPU) per `dev_phases/01_SANDBOX_WORKFLOW.md`. In the sandbox the script
> runs **for real in mock mode** — every routing / Model-Manager /
> idle-policy / job / session code path executes, including the **exact
> fp8-vs-Q5_K_S/base-independent SELECTION LOGIC** (which MODEL_TABLE
> key(s) each mode acquires); only the engine *outputs* (the rendered
> pixels) and the VRAM *numbers* (the Model Manager's `MODEL_TABLE`
> estimates, not a `pynvml` reading) are mocked. So a green run here proves
> the **plumbing and the selection logic**, not render quality or the real
> gigabytes. Everything that needs the real Flux/ComfyUI weights, the
> 16 GB card, or `nvidia-smi` is registered in
> `docs/DEFERRED_VERIFICATION.md` (rows **DV-124…DV-128**, plus the
> per-task rows **DV-078…DV-123** from Tasks 2.3–2.9; DV-098, the
> automatic try-on mask, and DV-120…DV-122, the child face, are retired) and confirmed by
> re-running this exact checklist in **real mode** in Phase 8.
>
> **Training (Task 2.7) is out of scope here on purpose** — per the task's
> own wording, "Training is verified separately by its own overnight run
> log" (`docs/DEFERRED_VERIFICATION.md` rows DV-103…DV-110). §7 below
> instead exercises **Custom Subject *inference*** through an uploaded
> external LoRA (exactly Task 2.8's "upload a LoRA and generate" path), so
> the real LoRA-loader-node code path is proven without depending on the
> FluxGym subprocess.

---

## 0. Preconditions

> **Server log lines.** The manual steps below that read the server log mean the console the
> launcher runs in. The app's own lines (`offline_ai.*`: model loads and unloads, session wipes,
> cache hits, idle unloads) print there at INFO with a time stamp, beside uvicorn's own lines
> (KI-136, fixed 2026-12-12). The automated script captures them in-process as before.

- [ ] **Phase 0 and Phase 1 are green.** `docs/VERIFY_PHASE0.md` and
  `docs/VERIFY_PHASE1.md` both passed on this machine.
- [ ] **Real mode is selected**, with the Phase-2 model files present:
  `OFFLINE_AI_EXECUTION_MODE=real` (or
  `OFFLINE_AI_COMPONENT_MODES=comfy=real,vlm=real`) so the real ComfyUI + Flux
  fp8/GGUF weights are used.
  With the first one, also set `OFFLINE_AI_COMPONENT_MODES=tryon_mask=mock`: the automatic
  try-on mask can't run (KI-049), and the script's try-on check sends no painted one.
  *(In the sandbox this stays `mock`; the checklist still runs, proving
  plumbing + selection logic.)*
- [ ] **The network is physically disconnected.** Pull the Ethernet cable
  and disable Wi-Fi **before** running the checklist. **DV-125.**

---

## 1. One-command automated verification

Most of this checklist is automated by `scripts/verify_phase2.py`. It boots
Image Studio in-process, drives every mode except Enhance and Virtual Staging
(Phase 3 has its own checklist) through the real API surface,
and prints **PASS/FAIL per item**.

```bash
env/bin/python scripts/verify_phase2.py
```

Stop the app first: the script boots its own copy in-process, whose start and
stop wipe the app's session files and Knowledge Base.

- [ ] The script finishes with **`PHASE 2 OFFLINE VERIFY: PASS (20/20
  checks passed)`** and exit code 0. **DV-124.**

> **Real mode** (KI-148, 2026-12-15). Set the engines real for the run, e.g.
> `OFFLINE_AI_COMPONENT_MODES=comfy=real,vlm=real` (on Linux through
> `scripts/bringup/measure.sh`), and pass `--out DIR` to save every job's
> picture: look at each, since a job that completes can still be wrong. Each job
> waits up to `--timeout S` (1800 s by default with an engine real, 60 s in mock
> mode; ComfyUI's per-prompt limit is raised to match). `--face-source` and
> `--face-target` give Face Swap two real faces (the drawn stand-ins have none;
> synthetic only: `scripts/bringup/make_inputs.sh faceswap_source faceswap_target`).
> With ComfyUI real, P2-16 uses a LoRA already in the app's store (`--lora-id`,
> else the first; SKIP if the store is empty), because ComfyUI sees only that
> store. The meter then reads the card, so "nothing loaded" (P2-02, P2-18) is the
> run's starting reading plus 1 GB (the ComfyUI kept warm after `/free`). Results on
> machine 3: `BRINGUP_LOG.md` 2026-12-15.

The 20 automated checks and the manual/UI item each backs:

| ID | Automated check | Manual/UI item it supports | Real-HW row |
|----|-----------------|----------------------------|-------------|
| P2-01 | Offline environment | §0 | DV-125 |
| P2-02 | Opening Image Studio loads no model | §2 | — |
| P2-03 | Generate: T2I | §3 | DV-077/DV-078 |
| P2-04 | Generate: img2img | §3 | DV-077/DV-078 |
| P2-05 | Generate: reference-guided (IP-Adapter + ControlNet) | §3 | DV-077…DV-079 |
| P2-06 | Edit: inpaint | §4 | DV-082, DV-088/DV-089 |
| P2-07 | Edit: outpaint | §4 | DV-083, DV-088/DV-089 |
| P2-08 | Edit: background removal (BiRefNet, base-independent) | §4, §6 | DV-084 |
| P2-09 | Edit: background replacement (BiRefNet + Fill) | §4 | DV-085 |
| P2-10 | Edit: upscale 4× (Real-ESRGAN, base-independent) | §4, §6 | DV-086 |
| P2-11 | Edit: face restore (GFPGAN, base-independent) | §4, §6 | DV-087 |
| P2-12 | Sketch-to-image (Q5_K_S + MistoLine/MLSD) | §5 | DV-090…DV-091 |
| P2-13 | Style transfer with a reference (Q5_K_S + ControlNet + IP-Adapter) | §5 | DV-092…DV-093 |
| P2-14 | Try-On (CatVTON-Flux on FLUX.1-Fill) | §5 | DV-097…DV-100 |
| P2-15 | Face swap (ReActor, base-independent) | §6 | DV-117…DV-119 |
| P2-16 | Custom Subject inference (uploaded LoRA + Flux fp8) | §7 | DV-111…DV-116 |
| P2-17 | Image Studio → Text Hub unloads image models before the VLM loads | §8 | DV-128 |
| P2-18 | Release VRAM → baseline | §9 | DV-003/DV-013 |
| P2-19 | Session wipe clears uploads/results | §10 | — |
| P2-20 | Peak VRAM stayed within the 16GB budget | §5–§7 (VRAM column) | DV-126 |

The remaining sections are the **human eyeball** checks the script cannot
make (results look plausible, the mask-brush canvas paints) plus the
exact per-item expectations. Tick each after
you observe it. **DV-127.**

---

## 2. Opening Image Studio loads no model

- [ ] Open `http://127.0.0.1:8000/pages/image_studio.html`. The mode
  switcher renders its nine modes (Generate / Edit / Sketch → Image / Style
  Transfer / Try-On / Custom Subject / Face Swap / Virtual Staging /
  Enhance). Virtual Staging went live in Phase 3, so no "coming soon" badge
  remains. (The rPPG mode was removed on 2026-12-08, Image-to-3D on
  2026-12-12.) The VRAM meter stays at baseline
  until a form is submitted.

*Automated echo:* **P2-02** (`GET /api/models/status` after activating +
listing the LoRA picker shows `loaded_models: []`, `estimated_vram_gb: 0`).

## 3. Generate: T2I, img2img, reference-guided all produce correct images

- [ ] **T2I** — a text prompt alone produces a matching image on the
  **fp8** base (`image_primary`).
- [ ] **img2img** — an uploaded photo + a prompt + `denoise` produces a
  recognisable variation of the input, still on fp8. With **Size** left at
  "Same as your photo" (already chosen) the result has the photo's shape, and
  nothing is stretched. **DV-371.**
- [ ] **Reference-guided** — one reference image via IP-Adapter (content/
  style carry), optionally with ControlNet depth/canny/pose, produces an
  image that visibly carries the reference's content/style/structure.
- [ ] Force the documented fp8→Q5_K_S fallback — the job completes on
  `image_control` with `meta.downgraded == true`. In mock mode, raise the
  resolution past `IMAGE_STUDIO_GEN_FP8_OOM_EDGE_PX` (a mock-only sentinel:
  it never fires in real mode). On the card, start ComfyUI with
  `OFFLINE_AI_COMFY_EXTRA_ARGS=--highvram` so ComfyUI 0.47 runs out of
  memory instead of streaming weights (`PROJECT_STATUS.md` §6, "Practical
  notes"), and ask for a reference with depth at 1536²: at 1024² fp8 still
  fits.

*Automated echo:* **P2-03/04/05** (each sub-mode completes with ≥1 image on
EXACTLY `image_primary`, `meta.base == "fp8"`, and the `"fp8 primary
(image_primary)"` log line present).

## 4. Edit: inpaint/outpaint, background, upscale, face restore

- [ ] **Inpaint** — paint a mask region on the canvas; only that region
  changes, guided by the prompt.
- [ ] **Outpaint** — extend the canvas in a chosen direction; the new
  region blends with the original.
- [ ] **Background removal** — returns a clean transparent-background PNG.
- [ ] **Background replacement** — the subject is preserved while the
  background becomes the prompted scene.
- [ ] **Upscale** 2×/4× — output dimensions are exactly input×scale (long edge
  capped at 4096 px) with real added detail (not a naive resize).
- [ ] **Face restore** — the strength slider visibly changes how much the
  face is restored.
- [ ] **Enhance** (a mode of its own, not driven by the script) — with **Fix exposure
  and colour** ticked, a dim, noisy photo comes back brighter and cleaner; a good
  photo stays nearly as it was. Both run without a Flux base; only **AI detail**
  loads one. **DV-279, DV-372.**

*Automated echo:* **P2-06/07** (`image_inpaint`, `meta.base ==
"FLUX.1-Fill-dev fp8"`), **P2-08** (`image_removebg` alone, `meta.base ==
"BiRefNet (base-independent)"`, `meta.base_independent == true`), **P2-09**
(`image_removebg` + `image_inpaint` together, `meta.base == "BiRefNet +
FLUX.1-Fill-dev fp8"`), **P2-10** (`image_upscale` alone), **P2-11**
(`image_facerestore` alone).

## 5. Control-heavy (Q5_K_S) and Try-On

- [ ] **Sketch-to-image** — a rough room sketch becomes a coherent,
  photorealistic render on **Flux GGUF Q5_K_S** + a line ControlNet
  (MistoLine/MLSD default).
- [ ] **Style transfer** — the content image's structure (soft-edge/depth)
  is preserved while the prompt restyles it; with a style-reference image
  added, confirm the **one stacked pass** (`meta.stacked == true`; the
  ControlNet and IP-Adapter together, KI-105) carries the reference's look
  while the layout holds, under 16GB (measured 12.3–13.8GB at 1024²).
- [ ] **Try-On** — person + garment photos produce the garment plausibly
  worn. Paint the mask by hand: the automatic mask isn't offered (KI-049).
  Leave **Describe the garment** empty once: the app fills it with its own words from
  the garment's picture; correct them and try again. **DV-386, DV-402.**

*Automated echo:* **P2-12** (`image_control`, `meta.base == "Q5_K_S"`, log
line `"Q5_K_S + mistoline ControlNet"`), **P2-13** (`image_control`,
`meta.base == "Q5_K_S"` and a `"Q5_K_S"` log line for a 1024px
style-reference request; the one stacked pass, `meta.stacked`, is the
manual box above, not asserted by the script),
and **P2-14** (`image_inpaint`, `meta.base == "FLUX.1-Fill-dev fp8 + CatVTON
LoRA"`).

## 6. Base-independent tools run with NO Flux base loaded

- [ ] With a Flux base warm (e.g. right after a Generate T2I), submit an
  **upscale** — the VRAM bar visibly **drops** from ~14.5GB to about 1 to 5GB
  before rising again (the base is unloaded, never stacked). Repeat for
  **face restore**, **background removal**, and **face swap**. Wait for each
  job to finish first: while one runs, a mode that would unload its models is
  refused with a 503 "Busy: the Image Studio … is still running. Try again when
  it finishes." (KI-001).

*Automated echo:* **P2-08/10/11** (`meta.base_independent == true`,
`estimated_vram_gb` ≤ ~2GB — never the ~11-14.5GB a Flux base would show)
and **P2-15** (face swap: after the session wipe that follows the previous
mode's check, the swap's `loaded_models` shows ONLY `image_faceswap`, with
no Flux base; log line `"ReActor + InsightFace (base-independent)"`. The
"warm base is unloaded, not stacked" case is the manual box above and
`test_faceswap.py after-generate`).

## 7. Custom Subject inference (Task 2.8) — training is verified separately

- [ ] Train a LoRA per Task 2.7's own overnight-run procedure (or import
  one per `docs/FLUXGYM_SETUP.md` §4), then in the Infer pane pick it and
  generate with its trigger word — the render visibly resembles the
  trained subject. **DV-111.**
- [ ] The strength slider changes influence — compare a low- and
  high-strength render at the same seed. **DV-112.**

*Automated echo:* **P2-16** proves the plumbing this section depends on
without needing a real overnight training run: it uploads a tiny external
`.safetensors` (Task 2.8's "upload a LoRA and generate" path — the same
mechanism a Task-2.7-trained or externally-downloaded LoRA uses), then
generates through it on the **fp8** base (`image_primary`, same key
Generate uses), confirming `meta.lora_id` matches the uploaded LoRA and the
`"fp8 base"` log line is present. Training's own overnight run log is
**DV-103…DV-110**, ticked separately from this checklist per Task 2.10's
own instruction.

## 8. Switching Image Studio → Text Hub unloads image models first

- [ ] With a Flux base warm in Image Studio, switch to **Text Hub** and
  send a chat message. The VRAM bar visibly **drops** to baseline and then
  rises only to the VLM's ~6GB footprint — the Flux base is freed before
  the VLM loads, never stacked.

*Automated echo:* **P2-17** — a Generate T2I loads `image_primary` under
`active_product == "image_studio"`; a Text Hub chat then shows
`loaded_models == ["vlm"]` and `active_product == "text_hub"`, with the
Model Manager's own `"one-product-at-a-time: 'text_hub' is switching in --
unloading 'image_studio' ... first"` log line captured as proof.

## 9. Release VRAM returns to baseline

- [ ] With any Image Studio model resident, click **Release VRAM** in the page's
  top bar (not on the dashboard: leaving Image Studio already unloads its models,
  KI-130). The bar drops back to baseline within seconds and `nvidia-smi`
  confirms the GPU memory is freed.
- [ ] Start a Generate of 4 images and click **Cancel** beside its bar: within
  seconds the GPU is quiet and the page says "Stopped: you cancelled it."; the
  next Generate runs as usual. **DV-318.**

*Automated echo:* **P2-18** (`POST /api/vram/release` → `loaded_models ==
[]`, `estimated_vram_gb == 0`, meter back to the pre-load baseline).

## 10. Session wipe clears uploads and results

- [ ] Run an inpaint (uploads an image + a painted mask), then **leave
  Image Studio** (close the tab / navigate away). The per-session
  temp-uploads folder (which held the upload + mask) is gone; a later poll
  of the job's id 404s. A job still running when you leave is cancelled
  (KI-002, **DV-294**), and ComfyUI's `input/` and `output/` hold no
  `offline_ai_*` files after a run (KI-003, **DV-293**).

*Automated echo:* **P2-19** (the inpaint job's uploaded image+mask and its
rendered result both exist pre-wipe; after leaving the product the
temp-uploads folder is gone and the job poll 404s).

---

## 11. The committed VRAM table (per-task fp8-vs-Q5_K_S selection)

Per `01_PROJECT_DESIGN.md` §4.2b / §4.3 — every Flux/ComfyUI mode's
Model-Manager key(s) and base format, with the sandbox's estimated peak
(from `config.MODEL_TABLE`, summed exactly as the Model Manager does) next
to the real Phase-8 reading. **Sandbox column reproduced verbatim by
`python scripts/verify_phase2.py`'s own printed table; regenerate it
alongside this table's assertions if `MODEL_TABLE` estimates ever change.**

| Mode | §4.2b format | Model Manager key(s) | Base-independent | Sandbox est. VRAM | Real peak VRAM (Phase 8) |
|---|---|---|---|---:|---:|
| Text-to-image | fp8 | `image_primary` | no | 14.50 GB | 14.44 GB |
| Image-to-image | fp8 | `image_primary` | no | 14.50 GB | 14.47 GB |
| Reference-guided gen | fp8 (→Q5_K_S on OOM) | `image_primary` | no | 14.50 GB | 15.36 GB (15.81 with depth) |
| Inpaint | FLUX.1-Fill-dev fp8 | `image_inpaint` | no | 11.00 GB | 13.80 GB |
| Outpaint | FLUX.1-Fill-dev fp8 | `image_inpaint` | no | 11.00 GB | 14.09 GB |
| Background removal | BiRefNet | `image_removebg` | **yes** | 1.00 GB | 4.09 GB |
| Background replacement | BiRefNet + Fill fp8 | `image_removebg` + `image_inpaint` | no | 12.00 GB | 14.54 GB |
| Upscale 2×/4× | Real-ESRGAN | `image_upscale` | **yes** | 4.90 GB | 4.35 GB |
| Face restore | GFPGAN | `image_facerestore` | **yes** | 1.00 GB | 1.21 GB |
| Sketch-to-image | Flux GGUF **Q5_K_S** | `image_control` | no | 14.00 GB | 13.54 GB |
| Style transfer (ControlNet) | Flux GGUF **Q5_K_S** | `image_control` | no | 14.00 GB | 13.25 GB (13.73 with a style picture) |
| Virtual try-on | FLUX.1-Fill-dev fp8 + CatVTON LoRA | `image_inpaint` | no | 11.00 GB | 13.88 GB |
| Custom Subject — inference | fp8 + LoRA | `image_primary` | no | 14.50 GB | 14.68 GB |
| Face swap | ReActor + InsightFace | `image_faceswap` | **yes** | 2.00 GB | 3.22 GB |

All fourteen rows sit comfortably under the 16GB budget in the sandbox
estimate; every row's Model-Manager key(s) exactly match
`01_PROJECT_DESIGN.md` §4.2b's per-task model map (asserted by
`scripts/verify_phase2.py` P2-03…P2-16, each also cross-checked against the
literal `offline_ai.image_studio`/`offline_ai.model_manager` log line a
Phase-8 operator would read). Custom Subject **training** (Task 2.7) is not
a row here — it always needs the whole 16GB card exclusively and is
verified by its own overnight run log (DV-103…DV-110), not this table.

Measured on machine 3 (RTX 2000 Ada, 16 GB), 2026-12-16, `nvidia-smi` five times a second, each mode from an empty card at
the page's default sizes; upscale is 4× from 1024×1024. GB = MiB / 1000, with the part ComfyUI always holds (under 0.5 GB). Every
mode stays under 16 GB. The Fill modes take about 3 GB more than their estimate, and three of the four small tools up to 3 GB
more than theirs; neither matters for the budget, because only one of them is loaded at a time.

> Fill in the "Real peak VRAM (Phase 8)" column from `nvidia-smi -l 1` (or
> the dashboard bar) while running each mode once in real mode with the
> network out — this is **DV-126**.

---

## 12. Whole-product offline round-trip (Definition of Done)

- [ ] With the **cable still out**, open Image Studio, run **one mode from
  each group** (Generate, Edit, a control-heavy mode, Try-On, Custom
  Subject inference, Face Swap), one after another (wait for each job: a
  mode that would unload a running job's models is refused, KI-001), watch
  the VRAM meter **rise** on each lazy-load and correctly swap (never stack)
  between modes, then
  **Release VRAM** and watch it drop to baseline. The full round-trip —
  open → load → task → unload → wipe — completes offline. **DV-124/DV-125.**

---

## Exit criteria

- [ ] `scripts/verify_phase2.py` → **PASS (20/20)** in **real** mode with
  the network out (**DV-124**).
- [ ] Every manual box above ticked (**DV-125/DV-127** and the per-task DV
  rows they cite — DV-078…DV-123, DV-279, DV-318, DV-371, DV-372, DV-386, DV-402).
- [ ] The committed VRAM table (§11) has its "Real peak VRAM" column filled
  in from the production machine (**DV-126**).
- [ ] The Image-Studio → Text-Hub product-switch re-confirmed with both
  REAL engines resident (**DV-128**).
- [ ] Custom Subject **training**'s own overnight run log is green
  (`docs/DEFERRED_VERIFICATION.md` DV-103…DV-110) — verified separately,
  per Task 2.10's own instruction, not part of this script.
- [ ] Committed and tagged **`phase-2-complete`**
  (`dev_phases/PHASE_2_IMAGE_STUDIO_CORE.md` → "Phase exit criteria").

> **In the sandbox now:** `python scripts/verify_phase2.py` (mock mode)
> prints `PHASE 2 OFFLINE VERIFY: PASS (20/20 checks passed)` and reports
> **peak VRAM 14.50GB / 16GB budget** — the Model Manager's estimate for
> the largest single mode (the fp8 base alone), proving every mode's
> plumbing AND its fp8-vs-Q5_K_S/base-independent selection logic. The
> real-engine / real-VRAM / cable-out confirmations are **DV-124…DV-128**
> in `docs/DEFERRED_VERIFICATION.md`, walked in Phase 8.
