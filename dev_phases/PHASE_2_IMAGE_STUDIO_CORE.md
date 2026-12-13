# Phase 2 — Image Studio (core)

> The shared image engine everything else reuses: Flux.1-dev on ComfyUI in API mode. **fp8 is the primary base** (training + all tasks that fit 16GB); **GGUF Q5_K_S** only for control-heavy tasks. Generate / Edit / Try-On / Custom Subject trainer / Face swap.
>
> Reference: `01_PROJECT_DESIGN.md` §4 "Image Studio" (esp. §4.2b per-task model map and §4.3 VRAM notes); `02_DEVELOPMENT_PLAN.md` "Phase 2" + risk register rows on fp8+ControlNet and LoRA training.

> **⚠️ Claude Code on web / sandbox development.** Phases 0–7 are built entirely in Claude Code on web — **no GPU, no model weights, no runnable engines** until the end of the project. Apply `01_SANDBOX_WORKFLOW.md` to every task below: paste its Prompt Addendum with each prompt, build against the mock engine layer, satisfy the sandbox-tier "Done when" items, and move every GPU/model-dependent check into `docs/DEFERRED_VERIFICATION.md`. Where a prompt says "run on the GPU machine and paste the output," read it as: *write the script now, defer the run to Phase 8 (hardware bring-up).* The per-phase offline-verification task still writes its script/checklist — execution happens in Phase 8.

**Objective:** Image Studio opens with a mode switcher; Generate, Edit, Try-On, Custom Subject (train + infer), and Face Swap all work within 16GB. This phase also builds the ComfyUI driver that Phases 3, 6, and 7 reuse.

**Prerequisites:** Phase 0 (Model Manager, ComfyUI portable installed under `engines/comfyui/`); Phase-2 downloads: FLUX.1-dev fp8 (~11GB, GATED), `city96/FLUX.1-dev-gguf` Q5_K_S (~8.3GB), T5 GGUF + clip_l, VAE, ControlNet Union Pro 2.0 FP8, MistoLine, IP-Adapter (+ x-flux-comfyui), FLUX.1-Fill-dev, CatVTON-Flux LoRA, PuLID-Flux (+ InsightFace AntelopeV2; removed 2026-12-12 with child face), BiRefNet, Real-ESRGAN, GFPGAN, ReActor, ComfyUI-GGUF node, controlnet_aux node, FluxGym.

**VRAM budget:** ~7–14GB depending on task; **rule: base + stacked ControlNet/IP-Adapter → GGUF Q5_K_S; everything else → fp8; T5 always offloaded to system RAM.**

---

## Task 2.1 — ComfyUI API driver ⭐
**What:** the shared engine wrapper: start/stop ComfyUI portable as a subprocess (Model Manager backend `comfyui`), submit saved workflow-JSON "recipes" with parameter injection via the ComfyUI HTTP/WebSocket API, collect output images, poll progress, and call ComfyUI's free-memory endpoint between products.
**Files:** `backend/comfy_driver.py`, Model Manager integration, config (comfy path/port).
**Model · Effort:** Claude Opus 4.8 · `xhigh` — **escalation candidate: Fable 5** if ComfyUI API/WebSocket wiring fights back. Everything image/video for the rest of the project sits on this.
**Prompt:**
> Read `01_PROJECT_DESIGN.md` "Backend → Image/video engine: ComfyUI in API mode" and §4.3. Implement `backend/comfy_driver.py`: (1) `ComfyUIManager` — start `engines/comfyui/` portable headless (`--listen 127.0.0.1 --port <config>`, plus flags to disable any update/network behavior), wait for readiness, stop cleanly; register with the Model Manager as the `comfyui` backend so lazy-load/idle-unload/release-all apply, where "release" = POST its free-memory API (unload models + soft cache clear) and full stop kills the process; (2) `run_workflow(workflow_path, params) -> images` — load a saved API-format workflow JSON from a product's `workflows/` folder, inject parameters (prompt text, seeds, input image paths, LoRA names, denoise, sizes) by addressing node ids/titles, submit via `/prompt`, track execution over the WebSocket for progress callbacks, and fetch resulting images; (3) upload helper for input images; (4) robust error surfacing — node errors and OOM must propagate as readable exceptions, and OOM must trigger a documented fallback hook (caller retries with a lighter workflow variant); (5) an async progress interface the frontend can poll per job. Also document (README in the module) the required custom nodes: ComfyUI-GGUF (+ a MultiGPU/DisTorch node for T5→RAM offload), controlnet_aux, x-flux-comfyui, MistoControlNet-Flux-dev, ReActor, PuLID-Flux — with install-into-portable instructions for the offline bundle. Write `scripts/test_comfy_driver.py` running a trivial bundled workflow — I'll run it on the GPU machine and paste output.
**Done when:** driver starts/stops ComfyUI via the Model Manager; a test workflow round-trips with progress events; free-memory drops VRAM (visible on the meter); OOM surfaces as a typed exception.

## Task 2.2 — Image Studio page + mode switcher
**What:** `frontend/pages/image_studio.html` with the mode switcher (Generate / Edit / Try-On / Custom Subject / Face Swap / Virtual Staging / Image-to-3D / rPPG — the last three as placeholders for Phases 3–4; rPPG and Image-to-3D were later removed, on 2026-12-08 and 2026-12-12), shared upload/preview/result components, per-mode forms.
**Files:** `frontend/pages/image_studio.html`, `frontend/js/image_studio.js`.
**Model · Effort:** Claude Sonnet 5 · `high` **[parallel-ok with 2.1]**
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §4.2 and §4.4. Build the Image Studio frontend shell: a mode switcher across the top (Generate, Edit, Try-On, Custom Subject, Face Swap, Virtual Staging, Image-to-3D, rPPG — the last three visible but marked "coming soon"), and for each active mode a form pane (inputs vary per mode — text prompt, image upload with preview, sliders for size/steps where relevant) and a results pane (grid of outputs, click to zoom, download button, "use as input" button for iterative editing). A shared progress bar driven by polling the backend job API. Opening the page or switching modes must load no models — only Submit does. Include the resource meter and exit-wipe hooks. Plain HTML/CSS/JS.
**Done when:** all mode panes render and switch cleanly; forms POST to (stub) endpoints; VRAM flat until submit.

## Task 2.3 — Generate: T2I, img2img, reference-guided
**What:** the Generate mode on Flux.1-dev **fp8**: text-to-image, image-to-image, and reference-guided (IP-Adapter for content/style carry, ControlNet depth/canny/pose) — with the documented fp8-edge fallback: single-reference at 1024px drops to Q5_K_S on OOM.
**Files:** `backend/products/image_studio/{service.py, workflows/generate_*.json}`.
**Model · Effort:** Claude Opus 4.8 · `xhigh`
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §4.2 "Generate", §4.2b (rows: Text-to-image, Image-to-image, Reference-guided gen), and §4.3's VRAM note. Using the ComfyUI driver from Task 2.1, implement Generate: (1) three workflow recipes in `backend/products/image_studio/workflows/` — `generate_t2i.json` (Flux.1-dev fp8 + T5-GGUF-offloaded-to-RAM + clip_l + VAE), `generate_i2i.json` (adds load-image + denoise strength), `generate_ref.json` (adds IP-Adapter with CLIP-vision, and optional ControlNet Union Pro 2.0 in depth/canny/pose mode with the matching aux preprocessor); (2) `POST /api/image_studio/generate` taking mode + prompt + optional images + params, running through the Model Manager (service policy) and the driver; (3) the OOM fallback required by the design doc: reference-guided at 1024px sits at the fp8 edge — on OOM, retry once with the Q5_K_S variant of the workflow and log the downgrade; (4) sensible defaults (1024×1024, steps/guidance per Flux norms) and presets for common aspect ratios. Wire the Generate pane. Provide a manual test matrix (one command per sub-mode) for me to run on the GPU machine.
**Done when:** all three sub-modes produce correct images on the GPU machine; peak VRAM logged per sub-mode stays <16GB; the OOM fallback path is exercised at least once (force it by raising resolution).

## Task 2.4 — Edit: inpaint/outpaint, background, upscale, face restore
**What:** the Edit mode: inpaint/outpaint on FLUX.1-Fill-dev fp8 (mask-brush UI), background removal/replacement (BiRefNet + Fill), 2×/4× upscale (Real-ESRGAN), blemish/face restoration (GFPGAN). The base-independent tools (BiRefNet/ESRGAN/GFPGAN) load WITHOUT the Flux base.
**Files:** `backend/products/image_studio/{service.py, workflows/inpaint.json, workflows/removebg.json, workflows/upscale.json, workflows/facerestore.json}`, mask-brush canvas in the frontend.
**Model · Effort:** Claude Opus 4.8 · `high`
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §4.2 "Edit", §4.2b rows (Inpaint/outpaint, Background replacement) and the "base-independent" list. Implement the Edit mode: (1) inpaint/outpaint — a frontend mask-brush canvas over the uploaded image (paint the region, adjustable brush, plus an outpaint mode that pads the canvas in a chosen direction), backend workflow on FLUX.1-Fill-dev fp8; (2) background removal via BiRefNet returning a transparent PNG, and background replacement chaining removal → Fill-based re-composition from a text prompt; (3) upscale 2×/4× via Real-ESRGAN; (4) face restore via GFPGAN with strength control. Critical: BiRefNet, Real-ESRGAN, and GFPGAN are base-independent — their workflows must NOT load any Flux checkpoint, and the Model Manager must account for their (small) footprints separately so e.g. plain upscale never pulls 11GB of fp8 into VRAM. Every edit result offers "use as input" for iterative chains. Manual test matrix per sub-mode for the GPU machine.
**Done when:** each sub-mode works; upscale/restore/removebg run with the Flux base UNLOADED (verify on the meter); inpaint respects the painted mask precisely.

## Task 2.5 — Control-heavy tasks on GGUF: sketch-to-image + style transfer
**What:** the two Phase-2 tasks that must run on Flux **GGUF Q5_K_S** per the format rule: sketch-to-image (MistoLine/Union + MLSD-preprocessed lineart) and style transfer via ControlNet. Establishes the Q5_K_S+ControlNet(+IP-Adapter) stack and the sequential-pass pattern Phase 3 depends on.
**Files:** `backend/products/image_studio/workflows/{sketch.json, style_cn.json}`, service endpoints.
**Model · Effort:** Claude Opus 4.8 · `xhigh`
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §4.2b rows "Sketch-to-image" and "Style transfer (ControlNet)", plus the "Why the split exists" VRAM math in "The One Model & Format Rule". Implement: (1) `sketch.json` — Flux.1-dev **GGUF Q5_K_S** (ComfyUI-GGUF loader) + T5-in-RAM, driven by ControlNet Union Pro 2.0 or MistoLine with an MLSD/lineart preprocessor (controlnet_aux) on the user's sketch; (2) `style_cn.json` — Q5_K_S + Union ControlNet (soft-edge/depth from the content image) + the style prompt; optional style reference image via IP-Adapter — and when ControlNet AND IP-Adapter stack at 1024px, run them as **sequential passes** exactly as the design doc prescribes, with Q4_K_M as the OOM fallback variant; (3) endpoints + frontend panes for both. Log peak VRAM per run; the design doc predicts ~13–15GB for the stacked case — verify. Manual test matrix for the GPU machine.
**Done when:** a rough room sketch becomes a coherent render; style transfer preserves structure; stacked runs stay <16GB with the sequential-pass path demonstrably used at 1024px.

## Task 2.6 — Try-On (CatVTON-Flux on FLUX.1-Fill)
**What:** virtual try-on: person photo + garment image → dressed result, via the CatVTON-Flux LoRA on FLUX.1-Fill-dev, with automatic person/garment masking prep; plus the "clothes designer" flow (generate a garment with Flux, then try it on).
**Files:** `backend/products/image_studio/workflows/tryon.json`, mask/densepose prep helper, endpoints + pane.
**Model · Effort:** Claude Opus 4.8 · `xhigh`
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §4.2 "Try-On" and §4.2b row "Virtual try-on" (FLUX.1-Fill-dev fp8 + CatVTON-Flux LoRA + mask/densepose prep), and the risk-register note preferring CatVTON over IDM-VTON on 16GB. Implement Try-On: (1) preprocessing — detect the clothing region on the person photo and build the inpaint mask (use the mask/densepose-style prep the CatVTON-Flux workflow expects; automatic first, with a manual mask-brush fallback reusing the Task 2.4 canvas); (2) `tryon.json` — FLUX.1-Fill-dev fp8 with the CatVTON-Flux LoRA from `models/loras/`, garment image conditioning, masked generation; (3) the clothes-designer flow: a "design a garment" sub-pane that generates a garment image via the Generate T2I recipe, then feeds it into try-on in one click; (4) endpoint + pane (person upload, garment upload or designed garment, result with before/after slider). Manual test matrix (2 people × 2 garments) for the GPU machine.
**Done when:** try-on results are plausible on the test matrix; automatic masking works on standing full/half-body photos with the manual fallback available; <16GB throughout.

## Task 2.7 — Custom Subject trainer (FluxGym + VLM captioning) ⭐
**What:** the Person/Object LoRA trainer: upload 10–30 images → VLM auto-captions → user reviews/edits captions → FluxGym trains on the **fp8** base (GGUF cannot train) → downloadable `.safetensors`. Long-running job with progress; the design doc says train overnight or on the dev machine.
**Files:** `backend/products/image_studio/{caption.py, subject_train.py}`, trainer pane.
**Model · Effort:** Claude Opus 4.8 · `xhigh` — **escalation candidate: Fable 5** if FluxGym orchestration/VRAM tuning on 16GB proves fragile.
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §4.2 "Custom Subject", §4.2b row "Custom Subject — training", §4.4's Custom Subject journey, and `02_DEVELOPMENT_PLAN.md` research note "LoRA training" + risk row "Flux LoRA training (GGUF can't train)". Implement the trainer: (1) `caption.py` — auto-caption each uploaded training image with the VLM (memory-guarded), producing FluxGym-style captions including a unique trigger token; captions surface in the UI for review/edit BEFORE training (mandatory step); (2) `subject_train.py` — orchestrate FluxGym as a subprocess in its low-VRAM (16GB) profile against the **fp8** safetensors base: build its dataset folder (images + edited captions), generate its training config (Person vs Object presets — pick sane epochs/rank/lr for 10–30 images and document the choices), launch, parse progress (steps/epochs/loss) into a pollable job, and register the run with the Model Manager so NOTHING else can load during training (it needs the whole GPU); (3) on completion, move the `.safetensors` into the shared `loras/` store and offer it as a download; (4) trainer pane: Person/Object toggle, image grid upload, caption review table, train button with a clear "this takes hours — leave it running overnight" notice, progress with loss curve, download on finish; (5) a documented alternate path for training on the dev machine and importing the LoRA. Provide the exact FluxGym install/config steps for the offline bundle.
**Done when:** an end-to-end training run on the GPU machine (small epoch count for the test) produces a LoRA whose trigger token generates the subject in Task 2.8; VRAM stays within limits; exclusive-GPU lock verified.

## Task 2.8 — Custom Subject inference (LoRA upload + generate)
**What:** the infer half: pick a trained LoRA from the store or upload one, generate on Flux fp8 with the trigger token.
**Files:** `backend/products/image_studio/{subject_infer.py, workflows/subject_infer.json}`, pane extension.
**Model · Effort:** Claude Sonnet 5 · `high` **[parallel-ok after 2.3]**
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §4.2b row "Custom Subject — inference". Implement `subject_infer.py`: list LoRAs in the shared `loras/` store plus an upload slot for external `.safetensors`; `subject_infer.json` = the Generate T2I recipe with a LoRA loader node (name + strength injected); endpoint + UI (LoRA picker, strength slider, prompt box that pre-inserts the trigger token when known). Reuse the Task 2.3 plumbing — this is a small delta.
**Done when:** a LoRA from Task 2.7 (or any downloaded Flux LoRA) generates its subject; strength slider visibly changes influence.

## Task 2.9 — Face swap (ReActor) + child-face novelty (PuLID)
> **Removed 2026-12-12 (owner decision):** the child-face novelty, its `childface.json` recipe and the PuLID-Flux pack. Face swap stays. The task below is kept as history.

**What:** face swap via ReActor (base-independent), and the child-face "guess" novelty via PuLID-Flux on **Q5_K_S** (two parent faces blended, age-conditioned prompt) — clearly labeled a novelty.
**Files:** `backend/products/image_studio/workflows/{faceswap.json, childface.json}`, endpoints + pane.
**Model · Effort:** Claude Opus 4.8 · `high`
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §4.2 "Face swap; child-face 'guess' (novelty)", §4.2b row "Child-face novelty (blend)", and Appendix C (ReActor/InsightFace are research/non-commercial — fine for personal use). Implement: (1) face swap — ReActor node workflow (base-independent: no Flux checkpoint loaded), source face + target image, optional GFPGAN restore pass; (2) child-face novelty — PuLID-Flux (+ EVA-CLIP + InsightFace AntelopeV2) on Flux **GGUF Q5_K_S**, blending two parent face embeddings with an age/child-conditioned prompt; label the UI clearly: "For fun — not a prediction."; (3) endpoints + pane (swap: two uploads; child: two uploads + age slider). Manual test matrix for the GPU machine.
**Done when:** swaps look clean on frontal photos; child-face produces a plausible blended child image; the novelty disclaimer is visible; face swap runs without the Flux base loaded.

## Task 2.10 — Phase 2 offline verification
**What:** phase-closing offline checklist + script.
**Model · Effort:** Claude Sonnet 5 · `medium`
**Prompt:**
> Read `02_DEVELOPMENT_PLAN.md` "Phase 2 → Offline verify" and "Definition of Done". Write `docs/VERIFY_PHASE2.md` + `scripts/verify_phase2.py`: network disconnected — every mode (T2I, img2img, reference, inpaint, outpaint, bg removal/replace, upscale, face restore, sketch, style transfer, try-on, subject infer, face swap, child-face) runs one job successfully; per-mode peak VRAM recorded and <16GB; base-independent tools verified to run without Flux loaded; fp8-vs-Q5_K_S selection per task matches the §4.2b table (assert from logs); switching Image Studio → Text Hub unloads image models before the VLM loads; Release VRAM → baseline; session wipe clears uploads/results. Training (2.7) is verified separately by its own overnight run log.
**Done when:** all green offline on the production machine; the VRAM table is committed into the doc.

---

## Phase exit criteria
- Tasks 2.1–2.10 done; verification green; tagged `phase-2-complete`.
- The ComfyUI driver + workflow-recipe pattern is documented well enough that Phase 3 only adds recipes.
