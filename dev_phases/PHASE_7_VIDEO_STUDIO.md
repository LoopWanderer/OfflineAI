# Phase 7 — Video Studio

> **Scope note (2026-12-12):** the user-facing Generate mode (T2V/I2V/V2V) and the Storyforge clip button were removed on 2026-12-08 (owner decision). Video Studio has three modes: Face Swap, Upscale (with an optional Enhance pass, added 2026-12-08) and Style. The Wan render core stays for Style; Virtual Staging's camera sweep runs Wan through its own `sweep.json`. Phase 7 verify has 9 checks. The tasks below are kept as the record of what was built.

> The heaviest, most VRAM-constrained product, deliberately last: short T2V/I2V/V2V on Wan2.2 TI2V-5B (GGUF Q8), video face swap (ReActor), per-frame upscale (Real-ESRGAN), and video style transfer. Expectations are set in the UI up front: short, lower-resolution clips, multi-minute renders on 16GB.
>
> Reference: `01_PROJECT_DESIGN.md` §6 "Video Studio"; `02_DEVELOPMENT_PLAN.md` "Phase 7" + risk rows (HunyuanVideo/Wan 14B cut; long/high-res deferred).

> **⚠️ Claude Code on web / sandbox development.** Phases 0–7 are built entirely in Claude Code on web — **no GPU, no model weights, no runnable engines** until the end of the project. Apply `01_SANDBOX_WORKFLOW.md` to every task below: paste its Prompt Addendum with each prompt, build against the mock engine layer, satisfy the sandbox-tier "Done when" items, and move every GPU/model-dependent check into `docs/DEFERRED_VERIFICATION.md`. Where a prompt says "run on the GPU machine and paste the output," read it as: *write the script now, defer the run to Phase 8 (hardware bring-up).* The per-phase offline-verification task still writes its script/checklist — execution happens in Phase 8.

**Objective:** the Video Studio tile offers Generate (T2V/I2V/V2V), Face Swap, Upscale, and Style modes, all offline within 16GB; Phase 3's staging sweep and Phase 6's Storyforge clip button flip from capability-gated to live if they weren't already.

**Prerequisites:** Phases 0 and 2 (Model Manager, ComfyUI driver, ReActor + ESRGAN already installed). Download: `Wan-AI/Wan2.2-TI2V-5B` GGUF Q8 (+ its text encoder/VAE per the ComfyUI-GGUF Wan workflow requirements).

**VRAM budget:** ~12–16GB — tight. Wan runs alone; every other model must be unloaded first.

---

## Task 7.1 — Wan2.2 generation workflows (T2V / I2V / V2V) ⭐
> **Changed 2026-12-08 (owner decision):** the Generate mode's endpoint and pane were removed. The render core and the three recipes stay; only `wan_v2v.json` (Style) has a caller. The task below is kept as history.

**What:** the core generation recipes on Wan2.2 TI2V-5B GGUF Q8 through the ComfyUI driver: text-to-video, image-to-video, and short video-to-video, with hard caps on duration/resolution and honest expectation copy.
**Files:** `backend/products/video_studio/{service.py, workflows/wan_t2v.json, workflows/wan_i2v.json, workflows/wan_v2v.json}`.
**Model · Effort:** Claude Opus 4.8 · `xhigh` — **escalation candidate: Fable 5** if fitting Wan Q8 + encoders into 16GB requires deep offload tuning (the plan calls this phase "hardest").
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §6 in full and `02_DEVELOPMENT_PLAN.md` Phase 7 + the video research note ("short, lower-res, multi-minute renders on 16GB; HunyuanVideo and Wan 14B cut"). Implement Wan2.2 TI2V-5B generation via the Phase-2 ComfyUI driver: (1) three GGUF-Q8 workflow recipes — `wan_t2v.json` (prompt → clip), `wan_i2v.json` (image + prompt → clip; this also serves Phase 3's staging sweep and Storyforge's clip button — keep the recipe importable by those modules), `wan_v2v.json` (short input clip + prompt, bounded denoise); use the ComfyUI-GGUF loader with whatever encoder/VAE offloading the 16GB budget requires and document the node choices; (2) HARD caps from config: max duration (~5s), max resolution (pick what Q8 sustains — likely ≤720p), frame rate; the UI shows them plus the expectation line: "Short, lower-resolution clips — a render takes several minutes on this hardware."; (3) `POST /api/video_studio/generate` as a long pollable job with step progress and ETA; Wan registers with the Model Manager as exclusive — acquiring it unloads EVERYTHING else first; (4) result player + mp4 download (assemble frames via ffmpeg if the workflow emits frames). Manual test: one clip per sub-mode at the capped settings, with peak-VRAM logging.
**Done when:** all three sub-modes render watchable clips on the production machine; peak VRAM ≤16GB (record the margin); exclusivity verified in logs; render-time expectations shown.

## Task 7.2 — Video face swap
**What:** ReActor face swap across every frame of a short clip with temporal-consistency settings, reusing the Phase-2 ReActor install.
**Files:** `backend/products/video_studio/faceswap.py` (+ workflow), Face Swap mode pane.
**Model · Effort:** Claude Opus 4.8 · `high`
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §6.2/§6.3 (ReActor video face swap). Implement video face swap: source face image + short target clip → swapped clip. Use ReActor's video path (or per-frame swap + reassembly with ffmpeg, preserving the original audio track), with face tracking so the swap follows the subject across frames and an optional GFPGAN restore pass per frame; process as a pollable job with per-frame progress. Base-independent — no Wan/Flux loaded (verify). Cap input length/resolution from config with the same honest-expectation copy pattern. Pane: face upload, clip upload, result player + download. Manual test on a 5s clip.
**Done when:** the swap holds across frames without flicker on the test clip; audio preserved; runs without any diffusion base loaded.

## Task 7.3 — Video upscale
**What:** Real-ESRGAN per-frame upscale (2×) with ffmpeg disassembly/reassembly and audio passthrough.
**Files:** `backend/products/video_studio/upscale.py`, Upscale pane.
**Model · Effort:** Claude Sonnet 5 · `high` **[parallel-ok after 7.1]**
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §6.3 ("Real-ESRGAN per-frame upscale"). Implement `backend/products/video_studio/upscale.py`: short clip in → ffmpeg frame extraction → Real-ESRGAN 2× per frame (batched; reuse the Phase-2 integration) → ffmpeg reassembly at the source fps with the original audio muxed back. Pollable job with frame-count progress and a duration cap from config (per-frame upscaling is slow — say so in the UI). Pane: upload, upscale, side-by-side before/after preview, download.
**Done when:** a capped clip upscales cleanly with audio intact; progress accurate; VRAM small (ESRGAN only).

## Task 7.4 — Video style transfer
**What:** style transfer for short clips via the Wan V2V recipe with style prompting (the design doc's "style" feature) — implemented as a preset layer over 7.1's V2V rather than a new pipeline.
**Files:** `backend/products/video_studio/service.py` (style presets), Style pane.
**Model · Effort:** Claude Opus 4.8 · `high`
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §6.2 ("video style transfer"). Implement Style mode as a thin layer on the Task 7.1 V2V recipe: style presets (anime, watercolor, cinematic film-look, claymation, etc.) mapping to prompt fragments + tuned denoise strengths that restyle while preserving motion/content; a strength slider (subtle ↔ strong); the same caps and expectation copy. If quality at preservable denoise levels disappoints, evaluate and document ONE fallback variant (e.g. keyframe-restyle-with-Flux + V2V interpolation) before building anything heavier — do not add new model downloads without flagging it to me first. Pane: clip upload, preset picker, strength, result + download. Manual test: one clip × two presets.
**Done when:** two presets restyle the test clip with recognizable content/motion; settings documented; no unapproved new models.

## Task 7.5 — Phase 7 offline verification + gated-feature unlock
> **Changed 2026-12-08 (owner decision):** with Generate and the Storyforge clip removed, the shipped checklist covers Face Swap, Upscale, Style and the staging sweep (9 checks, `docs/VERIFY_PHASE7.md`). The task below is kept as history.

**What:** phase-closing offline verify, plus flipping the Phase 3 sweep and Phase 6 Storyforge clip buttons live and re-testing them against the real Wan install.
**Model · Effort:** Claude Sonnet 5 · `medium`
**Prompt:**
> Per `02_DEVELOPMENT_PLAN.md` "Phase 7 → Offline verify", write `docs/VERIFY_PHASE7.md` + `scripts/verify_phase7.py`: network disconnected — T2V, I2V, V2V, face swap, upscale, and style each render one capped job; peak VRAM per job recorded (expect 12–16GB for Wan jobs — record the worst case); Wan exclusivity verified (acquiring it unloads the VLM/Flux, logs); the Phase-3 staging sweep and Phase-6 Storyforge clip buttons are now live and produce clips; expectation copy visible in every mode; Release VRAM → baseline; wipes clean.
**Done when:** all green offline; the two previously-gated buttons work; worst-case VRAM margin documented.

---

## Phase exit criteria
- Tasks 7.1–7.5 done; verification green; tagged `phase-7-complete`.
- Every product in the suite is now feature-complete in sandbox terms → proceed to PHASE_8_HARDWARE_BRINGUP.md (first contact with the real machine), then PHASE_9_FINAL_ACCEPTANCE.md.
