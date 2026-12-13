# Phase 3 — Image Studio → Virtual Staging mode (the #1 priority)

> The owner's top-priority workflow: furnish/restyle/exterior staging of room photos, **Place My Furniture** (masked placement of a specific furniture image), **multi-view** (consistent extra angles + optional sweep clip), refine/upscale, and export with the **California AB-723 disclosure** and retained original.
>
> Reference: `01_PROJECT_DESIGN.md` §4.2 "Virtual Staging", §4.2b rows (Virtual Staging, Place My Furniture, Multi-view staging), §4.4; `02_DEVELOPMENT_PLAN.md` "Phase 3" + risk register (geometry drift, placement realism, multi-view consistency, over-promising navigation, disclosure day one).

> **⚠️ Claude Code on web / sandbox development.** Phases 0–7 are built entirely in Claude Code on web — **no GPU, no model weights, no runnable engines** until the end of the project. Apply `01_SANDBOX_WORKFLOW.md` to every task below: paste its Prompt Addendum with each prompt, build against the mock engine layer, satisfy the sandbox-tier "Done when" items, and move every GPU/model-dependent check into `docs/DEFERRED_VERIFICATION.md`. Where a prompt says "run on the GPU machine and paste the output," read it as: *write the script now, defer the run to Phase 8 (hardware bring-up).* The per-phase offline-verification task still writes its script/checklist — execution happens in Phase 8.

**Objective:** a realtor-grade staging mode inside Image Studio: upload a room photo → structure extraction → stage/restyle → optionally place specific furniture → optionally generate consistent extra angles/sweep → refine → upscale → export with the disclosure label + original.

**Prerequisites:** Phase 2 complete (ComfyUI driver, Q5_K_S control stack, sequential-pass pattern, Fill inpaint, upscale). Downloads: interior style LoRAs (Civitai, Flux.1 D), Wan2.2 TI2V-5B GGUF Q8 (for the optional sweep — can be deferred with Task 3.4's sweep sub-part to Phase 7 if preferred).

**VRAM budget:** ~8–12GB — everything here is control-heavy → **Flux GGUF Q5_K_S**, never fp8; MistoLine + Union depth + IP-Adapter run as **sequential passes** at 1024px; Q4_K_M fallback on OOM.

---

## Task 3.1 — Structure extraction ⭐
**What:** `structure.py` — from one room photo produce the control maps that keep geometry locked: MLSD/lineart map (walls, windows, straight lines — via controlnet_aux preprocessing feeding MistoLine) and a depth map (for Union Pro depth). Cached per upload so every subsequent staging op reuses them.
**Files:** `backend/products/image_studio/virtual_staging/structure.py`.
**Model · Effort:** Claude Opus 4.8 · `xhigh`
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §4.2 "Virtual Staging" and §4.3 ("MistoLine Flux for lineart/straight-line — the MLSD-equivalent for architecture"), and `02_DEVELOPMENT_PLAN.md` Phase 3 + the staging research note. Implement `backend/products/image_studio/virtual_staging/structure.py`: given an uploaded room photo, run the controlnet_aux preprocessors to produce (1) an MLSD/lineart map suitable for MistoLine Flux (straight architectural lines — walls, windows, door frames) and (2) a depth map for ControlNet Union Pro 2.0's depth mode. Store both in the session cache keyed to the upload so every staging operation on this photo reuses them without re-preprocessing. Expose a debug endpoint returning the maps as images so we can inspect extraction quality, and surface them in a collapsible "structure" preview in the staging UI. Handle portrait/landscape and large photos (downscale to the working resolution from config before preprocessing). Provide a manual test with 3 sample room photos.
**Done when:** clean line + depth maps for typical interior photos; cached reuse verified (second op skips preprocessing, log line); maps visible in the UI preview.

## Task 3.2 — Furnish / Restyle / Exterior staging ⭐
**What:** the core staging generation: empty-room **furnish** (style + room-type prompt), furnished-room **restyle**, and **exterior** staging — Flux Q5_K_S constrained by MistoLine (lineart) + Union depth so geometry doesn't drift, with interior style LoRAs and style presets.
**Files:** `backend/products/image_studio/virtual_staging/workflows/{furnish.json, restyle.json, exterior.json}`, `service.py` endpoints, staging pane.
**Model · Effort:** Claude Opus 4.8 · `xhigh` — **escalation candidate: Fable 5** if geometry drift or prompt/control balance needs deep iteration (this is the product's #1 quality bar).
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §4.2 "Virtual Staging", §4.2b row "Virtual Staging" (Flux GGUF Q5_K_S + MistoLine lineart + Union depth + IP-Adapter, sequential), §4.3's VRAM note, and the Phase 3 risks in `02_DEVELOPMENT_PLAN.md` (geometry drift is risk #1). Implement the three staging workflows on Flux.1-dev **GGUF Q5_K_S** with T5 in RAM: (1) `furnish.json` — empty room + structure maps from Task 3.1 (MistoLine lineart + Union depth) + a furnishing prompt built from user selections (room type, style preset, palette); (2) `restyle.json` — same control stack but higher denoise on a furnished room to swap style while keeping layout; (3) `exterior.json` — exterior photos (lawn, facade dressing, sky) with the same geometry locking. Style presets (modern, scandinavian, farmhouse, luxury, minimalist, etc.) map to prompt fragments + optional interior style LoRAs from `loras/`. At 1024px run the ControlNet pass and any IP-Adapter/reference pass as **sequential passes**, with automatic Q4_K_M fallback on OOM. Control-strength sliders (structure fidelity vs. creativity) exposed in the UI with safe defaults biased toward geometry fidelity. Endpoints `POST /api/image_studio/staging/{furnish|restyle|exterior}` as pollable jobs; results land in the staging pane with before/after slider and "refine again" (models stay resident — service policy). Give me a 6-photo manual test matrix (2 empty rooms, 2 furnished, 2 exteriors × 2 styles).
**Done when:** on the test matrix, walls/windows/doors stay put (overlay the lineart map on outputs to check), furniture is coherent and style-faithful; iterative refine works without reloads; peak VRAM logged <16GB with the sequential-pass path confirmed at 1024px.

## Task 3.3 — Place My Furniture (masked placement) ⭐
**What:** the differentiator: brush a mask where a specific furniture piece should go, upload the furniture image, and composite it realistically — IP-Adapter (carry the furniture's identity) + depth ControlNet + FLUX.1-Fill inpaint on the **Q5_K_S stacked case** the design doc calls out.
**Files:** `backend/products/image_studio/virtual_staging/{place_furniture.py, workflows/place_furniture.json}`, mask UI reuse, endpoint.
**Model · Effort:** Claude Opus 4.8 · `xhigh` — **escalation candidate: Fable 5** (placement realism is a named risk).
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §4.2b row "Place My Furniture (masked)" — FLUX.1-Fill-dev **GGUF Q5_K_S** + IP-Adapter + depth ControlNet + Fill inpaint (this is the stacked case the format rule exists for) — and the Phase 3 risk "furniture placement realism". Implement Place My Furniture: (1) UI — on the staged (or original) room image, the user brushes a placement mask (reuse the Task 2.4 canvas) and uploads a furniture product image; (2) preprocessing — background-remove the furniture image (BiRefNet) so only the object conditions the generation; (3) `place_furniture.json` — Fill-dev Q5_K_S inpainting the masked region, IP-Adapter conditioned on the furniture cutout, depth ControlNet from the Task 3.1 cache keeping perspective/floor plane honest, plus a prompt describing placement ("a <object> standing on the floor against the wall, matching the room's lighting"); sequential passes at 1024px, Q4_K_M fallback; (4) scale/orientation hints — let the user size the mask as the size cue and document its effect; (5) endpoint + pane flow with iterative retry ("regenerate placement", "adjust mask"). Manual test matrix: 3 furniture items × 2 rooms.
**Done when:** the placed item is recognizably THE uploaded piece, perspective and shadowing are plausible, the rest of the image is untouched outside the mask; VRAM <16GB (this stack is the design doc's ~13–15GB case — verify).

## Task 3.4 — Multi-view: consistent angles + optional sweep
**What:** consistent extra viewpoints of the staged room: depth-locked re-renders with **seed + style + ControlNet locked** (risk-register mitigation), and the optional short Wan2.2 camera-sweep clip. Honest-limit copy in the UI: no free-roam 3D walkthrough from one photo.
**Files:** `backend/products/image_studio/virtual_staging/{multiview.py, workflows/multiview.json, workflows/sweep.json}`, endpoint + pane.
**Model · Effort:** Claude Opus 4.8 · `xhigh`
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §4.2b row "Multi-view staging" (Flux Q5_K_S + depth ControlNet, seed/style locked; Wan2.2 sweep) and §4.4's honest limit ("no free-roam 3D walkthrough from one photo"), plus the risk row "Single-photo 3D navigation → multi-view = consistent stills + short clip; say so in UI". Implement multi-view: (1) `multiview.py` — from the staged result, generate N alternate viewpoints by warping/perturbing the depth map to simulate modest camera shifts (small translations/rotations only — document the plausible range), re-rendering with the SAME seed, style prompt, LoRAs, and ControlNet stack locked so furnishing stays consistent across angles; (2) `sweep.json` — optional: feed the staged still into Wan2.2 TI2V-5B (GGUF Q8) for a short (~3–5s) gentle camera-sweep clip; the Model Manager must unload the Flux stack first (Wan needs ~12–14GB) and reload on return — make this swap explicit and logged; if Wan2.2 isn't installed yet, gate the button behind a capability check so the feature degrades gracefully until Phase 7's setup; (3) UI: an angles strip under the staged result + a "generate sweep" button, and the honest-limit notice verbatim-close to the design doc ("consistent stills and a short clip — not a 3D walkthrough"). Manual test on 2 staged rooms.
**Done when:** 3 extra angles per room read as the same staged room (same furniture, palette, style); the sweep clip renders (or the button is cleanly gated); the Flux↔Wan swap shows correct Model Manager ordering; the honest-limit notice is visible.

## Task 3.5 — Refine + upscale finishing loop
**What:** the finishing tools scoped to staging: masked inpaint touch-ups on the staged result (fix artifacts) and final 2×/4× upscale — reusing Phase 2 recipes with staging-session wiring.
**Files:** `virtual_staging/service.py` glue, pane additions.
**Model · Effort:** Claude Sonnet 5 · `high`
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §4.4's staging journey ("refine → upscale → export"). Wire the finishing loop into the staging pane: (1) "Touch up" — opens the Task 2.4 mask-brush inpaint on the current staged result (Fill Q5_K_S variant, staying in the control-heavy format), so artifacts can be painted out or regenerated locally; (2) "Upscale" — the Real-ESRGAN 2×/4× recipe on the final image (Flux unloaded first — it's base-independent); (3) results chain: every refine/upscale output becomes the new "current result" with an undo stack (session-held, wiped on exit). This is mostly composition of existing pieces — keep it thin.
**Done when:** brush-fix and upscale work on staged outputs; undo steps back through the chain; upscale runs without the Flux base loaded.

## Task 3.6 — AB-723 disclosure export + retained original

> **Out of scope (the owner's decision):** not built. There is no `disclosure.py` and no export route; `docs/VERIFY_PHASE3.md` §9 records the skip. If staged images are ever used in a real listing, the disclosure duty still applies.
**What:** the legal export path (day-one requirement per the risk register): every exported staged image carries the "Virtually Staged / digitally altered" disclosure label and is delivered together with the retained original photo (California AB 723 §10140.8, effective Jan 1 2026 — confirm the exact citation, effective date, and applicable jurisdiction with a professional before any real-listing use; see `01_PROJECT_DESIGN.md` Appendix C).
**Files:** `backend/products/image_studio/virtual_staging/disclosure.py`, export UI.
**Model · Effort:** Claude Sonnet 5 · `medium`
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §4.2/§4.4 on the AB-723 export and `02_DEVELOPMENT_PLAN.md` Phase 3 risk "legal compliance (disclosure day one)". Implement `disclosure.py` + the Export flow: (1) render a clear, legible "Virtually Staged — image digitally altered" label onto every exported staged image (corner banner; configurable position/size but NOT removable in the UI), using Pillow with a bundled font (no system-font network fetch); (2) export delivers a zip containing the labeled staged image(s) AND the untouched original photo, named `<name>_staged.png` / `<name>_original.png`; (3) also embed a plain-text disclosure note in the PNG metadata; (4) an Export button on the staging pane covering current result + selected angles. The label must apply to every staged export path — furnish, restyle, exterior, placement, multi-view stills; add a unit test asserting no staging export path bypasses the label, and run it.
**Done when:** exports always carry the visible label + original; the bypass test passes; metadata note present.

## Task 3.7 — Phase 3 offline verification + VRAM tuning
**What:** phase-closing offline verify with special attention to the stacked-control VRAM envelope and swap ordering.
**Model · Effort:** Claude Opus 4.8 · `high`
**Prompt:**
> Read `02_DEVELOPMENT_PLAN.md` "Phase 3 → Offline verify" and "Definition of Done". Write `docs/VERIFY_PHASE3.md` + `scripts/verify_phase3.py`: network disconnected — full staging journey end-to-end (upload → structure → furnish → place furniture → multi-view → touch-up → upscale → export with disclosure + original); geometry-fidelity spot check (lineart overlay); per-step peak VRAM recorded, all <16GB, with the ~13–15GB stacked cases identified; sequential-pass and Q4_K_M fallback paths each exercised once; Flux↔Wan swap ordering verified from logs; Release VRAM → baseline; exports checked for the label + original. Where a step exceeds budget, tune (resolution step-down, pass ordering) and document the final settings in the doc.
**Done when:** the full journey passes offline on the production machine; the committed doc contains the final VRAM table and tuned settings.

---

## Phase exit criteria
- Tasks 3.1–3.7 done; verification green; tagged `phase-3-complete`.
- The #1-priority workflow is demo-ready: one room photo → staged, furnished, multi-angle, legally exportable output.
