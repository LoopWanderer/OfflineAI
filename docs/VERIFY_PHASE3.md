# Verify Phase 3 — Virtual Staging offline checklist

The phase-closing acceptance test for **Phase 3 — Image Studio → Virtual
Staging mode** (the owner's #1-priority workflow). Run it on the
**production-spec machine** (Linux, 16 GB NVIDIA card) with the **network
cable physically out**, after `docs/VERIFY_PHASE0.md`, `VERIFY_PHASE1.md`, and
`VERIFY_PHASE2.md` are green. When every box below is ticked, Phase 3 is done.

> **What Phase 3 delivers (the thing under test):** the full staging journey on
> one room photo — **upload → structure extraction → furnish / restyle /
> exterior → Place My Furniture (masked placement) → multi-view (consistent
> angles + the optional pan-and-zoom clip) → touch-up → upscale** — all
> running **with the network unplugged**, each lazy-loading exactly the models
> `01_PROJECT_DESIGN.md` §4.2b prescribes (GGUF **Q5_K_S** bases, T5 in RAM,
> one pass per step at 1024px with a **Q4_K_M** OOM fallback) and nothing more.
> Since 2026-12-11 (KI-109, KI-111, KI-113, KI-115): furnish and restyle run
> FLUX.1-**Fill** on a band over the floor + Union depth, after the VLM names the
> floor (and describes a style reference); exterior runs the Flux control base +
> MistoLine + Union depth, multi-view the control base + Union depth (since
> 2026-12-17 after one Fill pass that widens the still, KI-258); Place My
> Furniture pastes the cutout and
> blends it with one Fill + IP-Adapter pass. Source: `02_DEVELOPMENT_PLAN.md` → "Phase 3 — Image Studio → Virtual
> Staging mode" (Offline verify + VRAM budget) and "Definition of Done";
> `dev_phases/PHASE_3_VIRTUAL_STAGING.md` Task 3.7.

> **Sandbox status (read once).** This checklist and its helper
> `scripts/verify_phase3.py` were authored in Claude Code on web (Linux, no GPU)
> per `dev_phases/01_SANDBOX_WORKFLOW.md`. In the sandbox the script runs **for
> real in mock mode** — every routing / Model-Manager / idle-policy / job /
> session / **structure-cache** code path executes, including the **VLM
> description step and the Q5_K_S→Q4_K_M OOM fallback**, and the pan-and-zoom clip is
> made for real; only the engine *outputs* (the rendered pixels / clip) and the
> VRAM *numbers* (the Model Manager's `MODEL_TABLE` estimates, not a `pynvml`
> reading) are mocked. So a green run here proves the **plumbing, the
> fallback/swap orchestration, and the VRAM accounting** — not render
> quality or the real gigabytes. Everything that needs the real
> Flux/ComfyUI weights, the 16 GB card, or `nvidia-smi` is registered in
> `docs/DEFERRED_VERIFICATION.md` (Phase-3 rows **DV-129…DV-158**, plus this
> task's **DV-159…DV-165**) and confirmed by re-running this exact checklist in
> **real mode** in Phase 8.

> **Task 3.6 (AB-723 disclosure export + retained original) is intentionally
> OUT OF SCOPE.** The project owner decided the disclosure-export path is not
> needed for this project, so Task 3.6 was **not implemented** — there is no
> `disclosure.py` and no `/api/image_studio/staging/export` route. The staging
> journey therefore ends at **upscale**, not export. This checklist does not
> fake that step: **§9 is a SKIP**, and `scripts/verify_phase3.py`'s **P3-15**
> reports `SKIP` (never `PASS`) after confirming — from the app's OpenAPI schema
> — that no export/disclosure route exists. If the disclosure export is ever
> added, un-skip §9 and P3-15 (the label-on-every-export + retained-original +
> no-bypass unit test would be verified here). ⚠️ If any staged image is ever
> used in a real property listing, the California AB-723 "virtually staged"
> disclosure obligation still applies — confirm with a professional; the code
> not implementing it does not remove the legal duty (`01_PROJECT_DESIGN.md`
> Appendix C).

---

## 0. Preconditions

> **Server log lines.** The manual steps below that read the server log mean the console the
> launcher runs in. The app's own lines (`offline_ai.*`: model loads and unloads, session wipes,
> cache hits, idle unloads) print there at INFO with a time stamp, beside uvicorn's own lines
> (KI-136, fixed 2026-12-12). The automated script captures them in-process as before.

- [ ] **Phases 0, 1, and 2 are green** on this machine.
- [ ] **Real mode is selected**, with the Phase-3 model files present:
  `OFFLINE_AI_EXECUTION_MODE=real` (or
  `OFFLINE_AI_COMPONENT_MODES=comfy=real,structure=real,vlm=real`)
  so the real ComfyUI + Flux GGUF Q5_K_S/Q4_K_M weights,
  the MistoLine / Union-depth ControlNets, the IP-Adapter and BiRefNet
  are used. *(In the sandbox this stays `mock`; the
  checklist still runs, proving plumbing + orchestration + VRAM accounting.)*
- [ ] **The network is physically disconnected.** Pull the Ethernet cable and
  disable Wi-Fi **before** running the checklist. **DV-159.**

---

## 1. One-command automated verification

Most of this checklist is automated by `scripts/verify_phase3.py`. It boots
Image Studio in-process, drives the **whole staging journey on one room photo
in order** (without wiping between steps, so the per-upload structure cache is
reused and the mode's base stays resident for "refine again": the Fill base for
furnish/restyle, the control base for exterior), and prints
**PASS / FAIL / SKIP per item**.

```bash
env/bin/python scripts/verify_phase3.py
```

Stop the app first: the script boots its own copy in-process, whose start and
stop wipe the app's session files and Knowledge Base.

- [ ] The script finishes with **`PHASE 3 OFFLINE VERIFY: PASS (17 passed, 1
  skipped, 0 failed / 18 checks)`** and exit code 0. **DV-159.**
  *(The 1 skip is P3-15 — the intentionally out-of-scope Task-3.6 export. In real
  mode P3-08 is skipped too: 16 passed, 2 skipped, see below.)*

> **Real mode** (KI-148, 2026-12-15). Set the staging engines real for the run
> (`OFFLINE_AI_COMPONENT_MODES=comfy=real,structure=real,vlm=real`) and give the
> script photos: `--room`, `--exterior`, `--reference` and `--furniture`
> (`scripts/bringup/make_inputs.sh` makes a set), plus `--out DIR` to save every
> picture and the three clips, to look at. Each job waits up to `--timeout S`
> (1800 s by default with an engine real, 30 s in mock mode). One more SKIP is
> expected there: P3-08, because the mock forces its OOM through a size threshold
> a real card ignores (`scripts/test_staging.py --expect-q4km` checks the fallback
> on the card). "Nothing loaded" (P3-02,
> P3-16) is the run's starting reading plus 1 GB. Results on machine 3:
> `BRINGUP_LOG.md` 2026-12-15.

The 18 automated checks and the manual/UI item each backs:

| ID | Automated check | Manual/UI item | Real-HW row |
|----|-----------------|----------------|-------------|
| P3-01 | Offline environment | §0 | DV-159 |
| P3-02 | Opening the staging pane loads no model | §2 | — |
| P3-03 | Structure extraction (base-independent, no Flux base) | §3 | DV-129…DV-132 |
| P3-04 | Structure cache reuse (2nd op skips preprocessing) | §3 | DV-132 |
| P3-05 | Furnish (empty room → furnished) | §4 | DV-133…DV-136 |
| P3-06 | Restyle **with a reference** — the VLM's description in the palette's place | §4 | DV-134/DV-136 |
| P3-07 | Exterior staging | §4 | DV-140 |
| P3-08 | **Q4_K_M OOM fallback** path (forced downgrade) | §4 | DV-137/DV-145/DV-151/DV-157 |
| P3-09 | Place My Furniture (masked placement, paste + blend) | §5 | DV-141…DV-147 |
| P3-10 | Multi-view (3 consistent angles, seed locked) | §6 | DV-148…DV-152 |
| P3-11 | Pan-and-zoom clip (three camera moves, no model) | §6 | DV-303 |
| P3-12 | Touch-up (Fill Q5_K_S finishing inpaint) | §7 | DV-155…DV-157 |
| P3-13 | Upscale (base-independent, Flux unloaded first) | §7 | DV-158 |
| P3-14 | Geometry-fidelity spot check (lineart overlay) | §8 | DV-133/DV-165 |
| P3-15 | **Export with disclosure + original — SKIPPED (Task 3.6 out of scope)** | §9 | — |
| P3-16 | Release VRAM → baseline | §10 | DV-159/DV-163 |
| P3-17 | Session wipe clears uploads/results/**structure cache** | §11 | DV-160 |
| P3-18 | Per-step peak VRAM stayed <16GB (~13–15GB cases flagged) | §12 | DV-161 |

The remaining sections are the **human eyeball** checks the script cannot make
(results look plausible, geometry doesn't drift, the clip is a smooth pan and zoom)
plus the exact per-item expectations. Tick each after you observe it. **DV-162.**

---

## 2. Opening the staging pane loads no model

- [ ] Open `http://127.0.0.1:8000/pages/image_studio.html`, choose **Virtual
  Staging**. The staging pane renders with the style / room / palette / aspect
  pickers, the structure-fidelity vs creativity sliders (defaults biased toward
  fidelity), and the multi-view **honest-limit** notice ("consistent stills — not
  a 3D walkthrough"). The VRAM meter stays at baseline until
  a photo is submitted.

*Automated echo:* **P3-02** (`GET /api/image_studio/staging/presets` after
activating Image Studio → `loaded_models: []`, `estimated_vram_gb: 0`).

## 3. Structure extraction + cached reuse

- [ ] Upload a room photo. The **structure** step returns a clean **line map**
  (straight architectural lines — walls, windows, door frames, via MistoLine's
  MLSD preprocessor) and a **depth map** (near/far planes, via
  Depth-Anything-V2), visible in the collapsible **Structure preview** after
  **Preview structure maps**. The VRAM
  meter shows only the **~1.5GB** base-independent preprocessors — **no ~8GB
  Flux base**. **DV-129/DV-130/DV-131/DV-132.**
- [ ] Run a second staging op on the **same** photo — the server log shows
  `staging structure: CACHE HIT … WITHOUT loading models or preprocessing`; no
  re-preprocessing, no model load. **DV-132.**

*Automated echo:* **P3-03** (2 maps on EXACTLY `image_structure`, est ≤1.5GB,
`from_cache == false`, the base-independent-preprocessors log line) and **P3-04**
(re-POST → `from_cache == true`, the CACHE-HIT log line, nothing loaded).

## 4. Furnish / restyle / exterior — geometry locked, one pass, Q4_K_M fallback

- [ ] **Furnish** an empty room in a style preset → a coherent, style-faithful
  furnished room on the photo's **own floor**; **walls/windows/doors stay put**
  (overlay the line map, §8). The VLM names the floor first ("Reading the room
  (VLM)…"; `meta.staging.floor`), then one **FLUX.1-Fill GGUF Q5_K_S** pass
  (`image_place`) re-draws the band from 45 % of the height down with Union
  depth. **DV-133/DV-134.**
- [ ] **Restyle** a furnished room → what sits low in the frame is swapped for
  the style while the room is kept (the same recipe from 40 % down). Add a
  **style-reference image**: the VLM's description of it replaces the palette in
  the prompt (`meta.staging.reference`), still one pass, and the reference's
  colours and materials show in the furniture. **DV-134/DV-136.**
- [ ] **Exterior** — facade dressing keeps the house structure (Flux
  GGUF Q5_K_S control base, `image_control`, MistoLine + Union depth). The lawn
  and sky choices are hidden in the pane since 2026-12-12 (KI-109: they barely
  change the picture); P3-07 still names all three through the API. **DV-140.**
- [ ] **Force a Q5_K_S→Q4_K_M OOM fallback** (push the resolution / VRAM
  headroom until the pass OOMs): the log shows `Q5_K_S OOM … retrying on
  Q4_K_M`, the render completes on Q4_K_M (`meta.base == "Q4_K_M"`,
  `meta.downgraded == true`). **DV-137.**
- [ ] **Refine again** re-submits the same photo with NO structure
  re-preprocessing, NO VLM reload (the descriptions are cached) and NO Flux
  reload — the base stays resident (service policy). **DV-138.**

*Automated echo:* **P3-05** (furnish → one Fill band pass on `image_place`,
`base == "Q5_K_S"`, a floor phrase in the prompt, est peak 13.5GB), **P3-06**
(restyle + reference → one pass with the reference's description in the prompt),
**P3-07** (exterior → `image_control`, est peak 15.5GB), **P3-08** (forced OOM →
completes on Q4_K_M, downgraded, the `Q5_K_S OOM … retrying on Q4_K_M` log line).

## 5. Place My Furniture — paste + blend

- [ ] Brush a placement mask on the room, upload a specific furniture product
  image. The piece is **background-removed** (BiRefNet cutout), **pasted** into
  the mask (scaled to fit its box) and **blended** in by one Fill + IP-Adapter
  pass (v2 at 1.0, denoise 0.65, or 0.45 when the mask covers under 10 % of the
  picture, KI-125): it reads as **THE uploaded piece** (colour,
  type, pose), sits on the floor with **plausible perspective + shadow**, and
  **the rest of the image is untouched** outside the mask. **DV-141/DV-142/DV-146.**
- [ ] Confirm the **one pass** (`meta.passes` = `paste_blend`) and that it
  **composites** back through the mask. Peak est ~12.6GB (Fill base +
  IP-Adapter). **DV-143.**
- [ ] The **mask size** is the size cue — a bigger brushed region places a bigger
  object. **DV-147.**

*Automated echo:* **P3-09** (Fill Q5_K_S `image_place`, one paste + blend pass,
`composited == true`, peak ~12.6GB).

## 6. Multi-view — consistent angles + the pan-and-zoom clip

- [ ] Generate **3 extra angles** of the staged room — each reads as the **same
  room** (same furniture, palette, style) from a modest shifted viewpoint, not a
  re-imagined room. The SAME **seed / style / LoRA / ControlNet** are locked
  across every angle. The default angles are pan left, pan right and step
  closer. FLUX Fill first paints the still wider, once, and every angle is cut
  from that picture (KI-258): the new part at the side joins the room, without a
  dark strip or a hard edge. If the widening fails, the page says that a view may
  show a strip. **DV-148/DV-149/DV-399.**
- [ ] The two **honest-limit** notices are visible: the angles are consistent stills, the
  clip pans and zooms over the photo, and neither is a 3D walkthrough.
- [ ] Make a **pan-and-zoom clip** with each camera move: **Push in** (the default),
  **Pan left to right**, **Pan right to left**. Each is 5 s, the photo's own size (long
  edge up to 1920 px), smooth from start to stop, with no border at any edge and nothing
  in it that isn't in the photo. The VRAM meter doesn't move and the Flux base staging
  had loaded stays loaded: no model runs. **DV-303.**
- [ ] **Look-around tour** (not driven by the script): build a 360° view from one photo, then
  from a panorama, and drag around. The photographed part is sharp, the rest goes on in its
  colours, the view stops at 52° up and down, and a panorama can't be staged. Link two
  rooms with an arrow and **Export tour**: the file opens offline, on a phone too.
  **DV-280…DV-282, DV-373, DV-392.**

*Automated echo:* **P3-10** (3 angles, seed locked, `image_control`, honest-limit
in meta), **P3-11** (all three moves: an mp4 of the set length and size, the loaded
models and the VRAM the same before and after, no ComfyUI workflow in the log).

## 7. Touch-up + upscale (finishing loop)

- [ ] **Touch up** — brush an artifact on the staged result and repaint it; the
  masked region regenerates convincingly with no visible seam, on the **Fill GGUF
  Q5_K_S** base (`image_place`, shared with Place My Furniture — no reload if warm;
  a single plain pass ~11GB, no ControlNet/IP-Adapter). **DV-155/DV-157.**
- [ ] **Upscale** 2×/4× — output dimensions are exactly input×scale with real
  added detail. The VRAM bar visibly **drops** (the Flux/Fill base is unloaded
  **first**) before Real-ESRGAN's small footprint (1 to 5 GB) rises — **no Flux base
  loaded** during upscale. **DV-158.**
- [ ] Every touch-up/upscale output becomes the pane's new "current result"; the
  **undo** stack steps back through the chain (session-held, wiped on exit).

*Automated echo:* **P3-12** (touch-up → `image_place`, `base == "Q5_K_S"`), **P3-13**
(upscale → `image_upscale` alone, `base_independent == true`, est 4.9GB — no
~11–14GB base resident).

## 8. Geometry-fidelity spot check (lineart overlay)

- [ ] Overlay each photo's **line map** at ~50% opacity on its **staged result**
  (`scripts/test_staging.py furnish --image ROOM.jpg --out staged`, then
  composite `staged/*_line.png` on `staged/*_after.png` in an image editor;
  `staging_demo.py` renders synthetic rooms, not your photos). The staged
  render's walls, window frames, and door frames sit **ON** the line-map edges —
  no warped/extra/moved openings. Furnish and restyle keep everything above the
  Fill band as the photo's own pixels and hold the band with Union depth;
  exterior holds the facade with MistoLine + Union depth. If any drift: for
  furnish/restyle raise `depth` or lower `band_top` through
  `OFFLINE_AI_IMAGE_STUDIO_STAGING_MODE_SAMPLER` (JSON); for exterior raise the
  fidelity default (`IMAGE_STUDIO_STAGING_DEFAULT_STRUCTURE_FIDELITY`) or
  `IMAGE_STUDIO_STAGING_MIN_CONTROL_STRENGTH`. **DV-133/DV-165.**

*Automated echo:* **P3-14** proves the **alignment precondition** the overlay
depends on — the furnish render is sized to the structure line map (same working
resolution / aspect), so an overlay lines up — and writes the actual overlay
artifact (the line edges tinted over the render) to the run's scratch dir. The
real geometry-DRIFT judgement is the human check above (**DV-133**).

## 9. Export with disclosure + retained original — SKIPPED (Task 3.6 out of scope)

- [x] **Intentionally not verified.** Task 3.6 (the AB-723 disclosure export +
  retained original) was **not implemented** — the owner scoped it out as
  unnecessary for this project. There is no export endpoint and no `disclosure.py`.
  `scripts/verify_phase3.py` **P3-15** confirms this from the OpenAPI schema and
  reports **SKIP** (not PASS) — the run never claims a capability that doesn't
  exist. **No DV row** (nothing to defer). *If the export is ever built, restore
  this section: every staged export path (furnish/restyle/exterior/placement/
  multi-view stills) must carry the visible "Virtually Staged — image digitally
  altered" label + ship the retained original + pass the no-bypass unit test, and
  a new DV row would gate the real-mode run.* ⚠️ The AB-723 legal disclosure duty
  for real listings is unaffected by this scoping decision — see the header note.

## 10. Release VRAM returns to baseline

- [ ] With a staging model resident (the ~13–15GB Fill or control base), click **Release
  VRAM** in the page's top bar (not on the dashboard: leaving Image Studio already
  unloads its models, KI-130). The bar drops to baseline within seconds and
  `nvidia-smi` confirms the GPU memory is freed. **DV-163.**
- [ ] Furnish a room and click **Cancel** beside its bar: within seconds the GPU is
  quiet and the page says "Stopped: you cancelled it."; the next job runs as
  usual. **DV-318.**

*Automated echo:* **P3-16** (stage → `POST /api/vram/release` → `loaded_models ==
[]`, `estimated_vram_gb == 0`, meter back to baseline).

## 11. Session wipe clears uploads, results, and the structure cache

- [ ] Run a structure + furnish job, then **leave Image Studio** (close the tab /
  navigate away). The per-session temp folder (uploads + rendered results) is
  gone, a later poll of the job id 404s, **and** the cached structure maps are
  gone (the debug map endpoint 404s). Nothing survives a page exit. **DV-160.**
  The VLM's floor / reference descriptions are dropped too (KI-137); a job still
  running when you leave is cancelled (KI-002, **DV-294**); and ComfyUI's
  `input/` and `output/` hold no `offline_ai_*` files after a run (KI-003,
  **DV-293**).

*Automated echo:* **P3-17** (uploads + result + cached line map all exist
pre-wipe; after leaving the product the temp folder is gone, the job poll 404s,
and `GET …/structure/{key}/map/line` 404s).

---

## 12. The committed VRAM table + the tuned settings

Per `01_PROJECT_DESIGN.md` §4.2b / §4.3 — every staging step's Model-Manager
key(s) and base format, with the sandbox's estimates next to the real Phase-8
reading. **The "Resident" column is the Model Manager's rolled-up
`MODEL_TABLE` estimate (what the meter shows); the "Pass peak" column is the
finer per-pass estimate the module computes (base + the co-resident control
models) — the conservative figure the <16GB budget is judged against; the
"Would-be stacked" column is everything the step holds at once (since
2026-12-11 every step is one pass, so it equals the pass peak). Sandbox columns
as `python scripts/verify_phase3.py` prints them; the VLM row is the Model
Manager's estimate and the exterior-fallback row the module's
(`staging.pass_vram_gb` on Q4_K_M).**

| Journey step | §4.2b format | MM key(s) | Base-indep | Resident | **Pass peak** | Would-be stacked | Real peak (Phase 8) |
|---|---|---|:--:|--:|--:|--:|--:|
| Structure extraction | controlnet_aux MLSD + Depth-Anything-V2 | `image_structure` | **yes** | 1.5 GB | 1.5 GB | — | 2.09–2.29 GB ¹ |
| VLM description (furnish/restyle) | Qwen2.5-VL-7B Q4_K_M (llama-server) | `vlm` | — | 6.05 GB | — | *(stopped before FLUX loads)* | 7.41 GB ³ |
| Furnish (Fill band) | FLUX.1-Fill **Q5_K_S** + Union depth | `image_place` | no | 13.5 GB | **13.5 GB** | 13.5 GB | 11.16–11.29 GB ³ |
| Restyle (Fill band, ± reference) | FLUX.1-Fill **Q5_K_S** + Union depth | `image_place` | no | 13.5 GB | **13.5 GB** | 13.5 GB | 11.20–11.23 GB ³ |
| Exterior (geometry pass) | Flux GGUF **Q5_K_S** + MistoLine + Union depth | `image_control` | no | 14.0 GB | **15.5 GB** | 15.5 GB | 14.49 GB ¹ |
| Furnish/restyle — **Q4_K_M OOM fallback** | FLUX.1-Fill **Q4_K_M** + Union depth | `image_place` | no | 13.5 GB | 12.1 GB | — | ~9.73 GB ⁴ |
| Exterior — **Q4_K_M OOM fallback** | Flux GGUF **Q4_K_M** + ControlNets | `image_control` | no | 14.0 GB | 14.1 GB | — | ~13.0 GB ² |
| Place My Furniture (paste + blend) | FLUX.1-Fill **Q5_K_S** + IP-Adapter v2 | `image_place` | no | 13.5 GB | **12.6 GB** | 12.6 GB | 10.17–10.88 GB ³ |
| Multi-view (per angle) | Flux GGUF **Q5_K_S** + depth ControlNet | `image_control` | no | 14.0 GB | 13.0 GB | — | 11.26–12.41 GB ¹ ³ ⁷ |
| Pan-and-zoom clip | none (CPU) | — | **yes** | unchanged | +0 GB | — | +0 GB ⁶ |
| Touch-up | FLUX.1-Fill **Q5_K_S** (plain inpaint) | `image_place` | no | 13.5 GB | 11.0 GB | — | 9.2–10.4 GB ⁵ |
| Upscale | Real-ESRGAN | `image_upscale` | **yes** | 4.9 GB | 4.9 GB | — | 0.80 GB ⁵ |

¹ Measured on the Linux bring-up pod (RTX 2000 Ada 16 GB, 2026-12-10): `nvidia-smi` every 2 s, the
whole card, a 1024×768 room or house photo (the 1024 working long edge), ComfyUI started with `--highvram`
(models kept resident; the default dynamic VRAM would likely read lower). `BRINGUP_LOG.md`, DV-135/136/137, DV-143, DV-150.
With a style LoRA (the `_lora` recipes, `interior_style.safetensors` at 0.8, DV-135) the exterior pass read 14.81–15.04 GB,
and sampling was 35% slower (5.03 against 3.72 s/step). Structure steps on the house photo: 1.81 GB.
² ComfyUI's share while a second process held 2.0 GiB to force the Q5_K_S OOM (DV-137, on the old
furnish geometry recipe, which is the exterior one): the card read 15.15 GB. Q4_K_M is only ~1.4 GB lighter
than Q5_K_S on the card. Place My Furniture on Fill Q4_K_M (5.0 GiB held, DV-145): ComfyUI's share was
~10.7 GB on the old placement pass. Multi-view on Q4_K_M (5.0 GiB held, DV-151): ~9.6–10.7 GB per angle.
³ The same pod and method, 2026-12-11, the recipes as they are now (`BRINGUP_LOG.md` 2026-12-11): each figure
is the job's peak through the app, the VLM step included. With the LoRA (`fill_band_lora.json`) furnish read
11.52 GB and sampled 47 % slower. Place includes the BiRefNet cutout (2.38 GB). Multi-view on the new
angle recipe: 11.26 GB (2026-12-10 runs of the same recipe: 12.31–12.41 GB).
⁴ Forced on the pod on 2026-12-11 (the KI-112 re-check, `BRINGUP_LOG.md`): a `fill_band` furnish with 5.5 GiB held hit
the device-mismatch OOM on Q5_K_S, fell back and finished on Fill Q4_K_M in 492 s; ComfyUI's share was ~9.73 GB while
sampling (DV-137). It is the same `Load Fill Model` / file as Place's fallback (DV-145).
⁵ Measured on machine 2 (the same card model, 2026-12-11, `BRINGUP_LOG.md`), ComfyUI on its default flags, `nvidia-smi` every 2 s. Touch-up on the Fill Q5_K_S base, two boxes; with `--highvram` 9.2 GB, and its forced Q4_K_M fallback ran (DV-157). Upscale 2× from the warm Fill base, which was unloaded first. Place's one-pass blend on Q5_K_S read 10.1–12.1 GB there, and its forced Q4_K_M fallback ran too (DV-145).
⁶ Measured on machine 3 (2026-12-15): 10,302 MiB before, during and after each clip, 1.7–8.8 s a clip.
It replaced the Wan2.2 camera sweep (14.38 GB) the same day.
⁷ Since 2026-12-17 FLUX Fill (`image_place`) first paints the still wider, before the angles and never beside them: up to
11.3 GB, the angles up to 12.5 GB (machine 3, DV-399).

Every row's **Pass peak** sits under the 16GB budget in the sandbox estimate;
the **peak of the whole journey is the exterior geometry pass at ~15.5GB** (the
two co-resident ControlNets), the tightest case. The **~13–15GB stacked cases**
the task asks to identify are flagged automatically by `verify_phase3.py` P3-18:
**exterior (~15.5GB) and furnish/restyle (~13.5GB)**; Place My Furniture is one
~12.6GB pass since 2026-12-11. Every row's
MM key matches §4.2b's per-task model map (asserted by P3-03…P3-13, each also
cross-checked against the literal server-log line a Phase-8 operator reads).

> Fill in the "Real peak VRAM (Phase 8)" column from `nvidia-smi -l 1` (or the
> dashboard bar) while running each step once in real mode, network out — this is
> **DV-161**.

### Final tuned settings (what keeps every step <16GB)

These are the shipped settings that hold the whole journey under budget. In the
sandbox estimate **no step exceeds 16GB**, so no step-down was forced here; the
tuning levers below are documented so Phase 8 can apply them if a **real** peak
lands over budget (the task's "where a step exceeds budget, tune … and document
the final settings"). All are `backend/config.py` knobs / env overrides.

1. **Format — Q5_K_S, never fp8, T5 in RAM.** All staging control tasks use the
   Flux GGUF **Q5_K_S** base (`image_control` / `image_place`), not fp8. fp8 +
   ControlNet busts 16GB; Q5_K_S + ControlNets ≈ 13–15GB fits.
2. **Working resolution = 1024px long edge**
   (`IMAGE_STUDIO_STRUCTURE_WORKING_EDGE = 1024`). The structure maps and every
   staging render are sized to this (each edge floored to /16 for the Flux
   latents). **This is the resolution step-down lever:** if the real geometry
   pass OOMs at 1024, step this down toward 896/768 and re-measure.
3. **One pass per step** (since 2026-12-11). Furnish and restyle are one Fill +
   Union depth pass (~13.5GB est, 11.2–11.5GB measured), exterior one geometry
   pass (~15.5GB est, 14.5–15.0GB), Place one Fill + IP-Adapter pass (~12.6GB
   est, 10.2–10.9GB). The VLM that describes the floor and the reference runs
   before, alone, and is stopped before FLUX loads. Earlier recipes split the
   ControlNet and IP-Adapter work into sequential passes with ComfyUI's VRAM
   freed between them; nothing needs that split now.
4. **Q4_K_M OOM fallback** (`IMAGE_STUDIO_CN_Q4KM_UNET` /
   `IMAGE_STUDIO_PLACE_Q4KM_UNET`). On a CUDA OOM the service frees ComfyUI's
   VRAM and retries the same recipe on the lighter Q4_K_M quant (only ~1.4GB
   lighter on the card); multi-view's later angles stay on Q4_K_M once one
   downgrades.
5. **Base-independent finishing.** Upscale unloads the Flux/Fill base first and
   runs Real-ESRGAN alone (1 to 5 GB).

**VRAM-estimate knobs** (tune in Phase 8 only if the measured peaks diverge from
the estimates above): `IMAGE_STUDIO_CN_Q5KS_BASE_VRAM_GB` (10.5),
`IMAGE_STUDIO_CN_Q4KM_BASE_VRAM_GB` (9.1), `IMAGE_STUDIO_PLACE_Q5KS_BASE_VRAM_GB`
(11.0), `IMAGE_STUDIO_PLACE_Q4KM_BASE_VRAM_GB` (9.6),
`IMAGE_STUDIO_CN_CONTROLNET_VRAM_GB` (2.5), `IMAGE_STUDIO_CN_IPADAPTER_VRAM_GB`
(1.6), the ControlNet count per recipe (fill_band 1 = Union; control 2 = MistoLine
+ Union). **DV-161/DV-164.**

---

## 13. Whole-product offline round-trip (Definition of Done)

- [ ] With the **cable still out**, run the whole journey on one photo: upload →
  structure → furnish → Place My Furniture → multi-view (+ the pan-and-zoom
  clip) → touch-up → upscale. Watch the VRAM meter **rise** on each
  lazy-load and correctly **swap (never stack)** between steps (structure
  preprocessors → VLM (floor / reference description) → Fill Q5_K_S base
  (furnish) → [structure preprocessors, for a new image] → BiRefNet → Fill Q5_K_S
  (Place) → [the same Fill base, widening the still] → structure preprocessors → Q5_K_S
  control base (multi-view)
  → (the clip loads nothing) → Fill Q5_K_S
  (touch-up) → Real-ESRGAN), then **Release VRAM** and watch it drop to baseline, then leave
  the product and confirm the session is wiped. The full round-trip — open → load
  → task → unload → wipe — completes offline. **DV-162/DV-165.**

---

## Exit criteria

- [ ] `scripts/verify_phase3.py` → **PASS (16 passed, 2 skipped, 0 failed)** in
  **real** mode with the network out (**DV-159**; P3-08 is the second skip, §1).
- [ ] Every manual box above ticked (**DV-162** and the per-task rows they cite —
  the live ones among DV-129…DV-158 (DV-153 and DV-154, the old camera sweep, are
  retired), plus DV-280…DV-282, DV-303, DV-318, DV-373, DV-392 and DV-399).
- [ ] The committed VRAM table (§12) has its "Real peak VRAM" column filled in
  from the production machine, and any over-budget step tuned with the §12 levers
  and re-documented (**DV-161/DV-164**).
- [ ] Committed and tagged **`phase-3-complete`**
  (`dev_phases/PHASE_3_VIRTUAL_STAGING.md` → "Phase exit criteria").

> **In the sandbox now:** `python scripts/verify_phase3.py` (mock mode) prints
> `PHASE 3 OFFLINE VERIFY: PASS (17 passed, 1 skipped, 0 failed / 18 checks)` and
> reports **peak VRAM 15.50GB / 16GB budget** — the exterior geometry pass, the
> journey's tightest step — proving every staging step's plumbing, the
> VLM-description / Q4_K_M-fallback orchestration, the pan-and-zoom clip,
> and the VRAM accounting. The 1 skip is the intentionally out-of-scope Task-3.6
> export. The real-engine / real-VRAM / cable-out confirmations are
> **DV-129…DV-165** in `docs/DEFERRED_VERIFICATION.md`, walked in Phase 8.
