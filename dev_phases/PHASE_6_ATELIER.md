# Phase 6 — Atelier (six sub-modules)

> **Scope note (2026-12-12):** Atelier now has **four** sub-modules: Language Teacher (Task 6.2), Wedding (Task 6.5, without its Keepsakes tab), Brand Designer and Clothes Designer. PPT Maker, Dance Coach and Acting Coach (Tasks 6.3, 6.6, 6.7) and Wedding's Keepsakes were removed on 2026-12-08, and Storyforge Studio (Task 6.4) on 2026-12-12 (owner decisions). Brand Designer and Clothes Designer were added on 2026-12-08 and are specified in `docs/PROJECT_STATUS.md` §6a and their READMEs under `backend/products/atelier/`. Phase 6 verify has 9 checks (P6-04 retired). The six-module text below is kept as the record of what was built.

> The creative & coaching umbrella: **Language Teacher, PPT Maker, Storyforge Studio, Wedding, Dance Coach, Acting Coach.** Atelier is orchestration — nearly every heavy engine already exists (VLM, Flux/ComfyUI, XTTS, whisper, ACE-Step, Wan). Each sub-module loads only its own models on submit and unloads on exit/idle, so Atelier never exceeds 16GB.
>
> Reference: `01_PROJECT_DESIGN.md` §7 "Atelier"; `02_DEVELOPMENT_PLAN.md` "Phase 6" + risk rows (pronunciation approximate; dance/acting = objective mirror; character consistency).

> **⚠️ Claude Code on web / sandbox development.** Phases 0–7 are built entirely in Claude Code on web — **no GPU, no model weights, no runnable engines** until the end of the project. Apply `01_SANDBOX_WORKFLOW.md` to every task below: paste its Prompt Addendum with each prompt, build against the mock engine layer, satisfy the sandbox-tier "Done when" items, and move every GPU/model-dependent check into `docs/DEFERRED_VERIFICATION.md`. Where a prompt says "run on the GPU machine and paste the output," read it as: *write the script now, defer the run to Phase 8 (hardware bring-up).* The per-phase offline-verification task still writes its script/checklist — execution happens in Phase 8.

**Objective:** the Atelier tile opens a sub-module picker; all six sub-modules work offline with honest-limit UI copy where the plan requires it.

**Prerequisites:** Phases 0–5 (all engines). New downloads: MediaPipe (pose), `Dpngtm/wav2vec2-emotion-recognition`, `mo-thecreator/vit-Facial-Expression-Recognition`, MuseTalk (lip-sync, optional pack), MimicMotion (optional), reportlab + python-pptx (pip), Storyforge style LoRAs (Civitai Flux.1 D: realistic/photoreal, cinematic, Pixar/Disney 3D, anime, vector).

**Suggested order within the phase:** 6.1 → 6.2 (Language Teacher) → 6.3 (PPT Maker) → 6.4 (Storyforge) → 6.5 (Wedding) → 6.6 (Dance) → 6.7 (Acting) → 6.8 (verify). PPT Maker is the easiest full sub-module — good for momentum after the big Language Teacher build.

---

## Task 6.1 — Atelier shell + sub-module picker
**What:** `frontend/pages/atelier.html` — the picker for the six sub-modules and per-module views; switching sub-modules unloads the previous one.
**Files:** `frontend/pages/atelier.html`, `frontend/js/atelier.js`, `backend/products/atelier/__init__.py` router aggregation.
**Model · Effort:** Claude Sonnet 5 · `medium`
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §7.1/§7.4. Build the Atelier shell: a picker page with six cards (Language Teacher, Wedding, Dance Coach, Acting Coach, PPT Maker, Storyforge Studio), each opening its sub-module view; switching sub-modules must call the session-wipe/unload hook for the previous one (each sub-module registers as its own product-scope with the Model Manager so its models unload on switch). Backend: aggregate per-sub-module routers under `/api/atelier/{module}/...`. Opening any view loads nothing. Resource meter + exit wipes throughout.
**Done when:** picker and empty views render; switching modules fires the unload hook (log line); VRAM flat.

## Task 6.2 — Language Teacher ⭐ (the biggest sub-module)
**What:** self-authoring courses + multi-modal lessons for the 7 languages: VLM writes a course as structured JSON → lessons render with text, Flux flashcard images, and XTTS audio → speaking practice via faster-whisper with **word-level** feedback (honest note: offline pronunciation scoring is approximate).
**Files:** `backend/products/atelier/language_teacher/{course_author.py, lesson_render.py, speaking.py}`, module view.
**Model · Effort:** Claude Opus 4.8 · `xhigh` — split into the three sub-parts below across up to three sessions if one session gets long.
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §7.2 item 1 and `02_DEVELOPMENT_PLAN.md` Phase 6 "Language Teacher". Implement the Language Teacher in three parts: (1) `course_author.py` — the VLM authors a course from `{language (en/es/fr/de/ru/zh/ja), level (A1–C1), focus}` as STRICT JSON (define a schema: units → lessons → items, where items are vocab entries, example sentences, grammar notes, exercises with answers, and flashcard-image prompts); validate against the schema and auto-retry malformed generations with the error in the reprompt; courses persist in the session (with an export/import-as-JSON so a user can keep a course across restarts — the app itself stays ephemeral); (2) `lesson_render.py` — render lessons: text; flashcard images generated lazily per vocab item via the Flux T2I recipe (batch-queued, cached in the session); audio for every foreign-language string via `tts.synthesize()` (XTTS covers all 7 languages) with play buttons; exercises with check-answer logic client-side; (3) `speaking.py` — speaking practice: show the target sentence, record via the shared recorder, transcribe with faster-whisper (language-pinned), align the transcript to the target word-by-word (simple normalized-token alignment), and render per-word ✓/✗ feedback with the exact honest note from the design doc: "Offline pronunciation scoring is approximate — feedback is word-level, not phoneme-level." Mind VRAM sequencing: Flux flashcard generation and XTTS/whisper must swap through the Model Manager, never co-resident with each other beyond budget — batch the image generation, then release, then narrate. Manual test: author a Spanish A1 course, complete one lesson including flashcards, audio, and one speaking exercise.
**Done when:** a generated course is coherent JSON that renders fully (text/images/audio); speaking practice gives sensible word-level feedback; the honest note is visible; engine swaps logged correctly.

## Task 6.3 — PPT Maker
> **Removed 2026-12-08 (owner decision):** PPT Maker, its `ppt_maker/` module and the `python-pptx` requirement. The task below is kept as history.

**What:** VLM → schema-enforced slide JSON → python-pptx → editable .pptx (+ PDF export), optional Flux slide images.
**Files:** `backend/products/atelier/ppt_maker/{outline.py, render_pptx.py, slide_images.py}`, module view.
**Model · Effort:** Claude Opus 4.8 · `high`
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §7.2 item 5 and `02_DEVELOPMENT_PLAN.md` "PPT Maker: VLM → schema-enforced slide JSON → python-pptx → editable PPTX/PDF; optional local images". Implement: (1) `outline.py` — from `{topic, audience, slide_count, tone, source notes (optional, grounded via the shared KB)}` the VLM produces slide JSON against a strict schema (title slide, agenda, content slides with title/bullets/speaker-notes/optional image-prompt, closing); validate + auto-retry on schema violations; show the outline for user edit before rendering; (2) `render_pptx.py` — python-pptx rendering with 2–3 clean built-in themes (bundled fonts/colors; no downloads), speaker notes included, plus PDF export (via LibreOffice headless if bundled, else a documented pptx-only fallback); (3) `slide_images.py` — optional: generate images for slides that carry an image-prompt via the Flux T2I recipe (user toggle; batch then release, per the Model Manager); (4) module view: form → editable outline → render → download .pptx/.pdf. Manual test: a 10-slide deck with 3 generated images.
**Done when:** the deck opens correctly in PowerPoint/LibreOffice with editable text, notes, and images; schema retry path exercised; KB-grounded content works.

## Task 6.4 — Storyforge Studio ⭐
> **Removed 2026-12-12 (owner decision):** Storyforge Studio, its `storyforge_studio/` module, its four `illustrate*.json` recipes and its five style LoRAs. Atelier now has four sub-modules (Language Teacher, Wedding, Brand Designer, Clothes Designer). The task below is kept as history.

**What:** cartoon + cinematic + childbook: VLM story tuned to age/mood → illustrations in a chosen style with **consistent characters** (uploaded character LoRA + IP-Adapter + fixed seed) → reportlab PDF book → XTTS narration → optional short Wan2.2 video. Cross-page character consistency is the named risk.
**Files:** `backend/products/atelier/storyforge_studio/{story.py, illustrate.py, layout.py, narrate.py}`, module view.
**Model · Effort:** Claude Opus 4.8 · `xhigh` — **escalation candidate: Fable 5** for the character-consistency pipeline if drift persists.
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §7.2 item 6 and `02_DEVELOPMENT_PLAN.md` "Storyforge Studio" (risk: cross-page character consistency). Implement Storyforge: (1) `story.py` — VLM writes the story from `{premise, audience age, mood, page count, format: cartoon/cinematic/childbook}` as structured pages: text + an illustration prompt per page that ALWAYS re-describes each recurring character with a canonical description block (generated once, injected verbatim into every page's prompt); (2) `illustrate.py` — per-page Flux generation with the chosen style LoRA (realistic/photoreal, cinematic, Pixar/Disney-3D, anime, vector — from the downloaded set) and the consistency stack: optional uploaded character LoRA (from the Phase-2 trainer), IP-Adapter conditioned on the first accepted character image, and a FIXED seed per character-bearing page family; note §4.2b: Storyforge is fp8 but drops to Q5_K_S when the IP-Adapter is stacked — implement that switch; a per-page "regenerate" button for misses; (3) `layout.py` — reportlab PDF: picture-book layout (image + text per page), cover, title page; bundled fonts; (4) `narrate.py` — XTTS narration of the full book (or per page) via `tts.synthesize()`, downloadable mp3/wav; Higgs used automatically if the optional pack is enabled; (5) optional: a short Wan2.2 clip from a chosen illustration (capability-gated like Phase 3's sweep); (6) module view: story form → page-by-page review (text edit + image regenerate) → export PDF + narration. Manual test: an 8-page childbook with one recurring character in two styles.
**Done when:** the recurring character is recognizably the same across all 8 pages in both styles; PDF and narration export; the fp8→Q5_K_S switch fires when IP-Adapter stacks (log).

## Task 6.5 — Wedding
> **Changed 2026-12-08 (owner decision):** the Keepsakes tab (MuseTalk talking photo) was removed. Wedding has four tabs: Plan, Invite, Photos, Music. The highlight reel was never built.

**What:** the full-lifecycle wedding helper that **orchestrates existing engines only** (no new heavy models): planning/checklists (VLM + KB), invitations (Flux + text), photo retouch/restore (Image Studio recipes), highlight reel (Video Studio-lite via existing recipes/Wan when available), custom song/background music (ACE-Step), talking-photo animations (MuseTalk optional pack).
**Files:** `backend/products/atelier/wedding/{service.py, presets.py}`, module view.
**Model · Effort:** Claude Opus 4.8 · `high`
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §7.2 item 2 — Wedding "orchestrates existing engines (no new heavy models)". Implement the Wedding sub-module as thin orchestration: (1) Planner — VLM chat + generated checklists/timelines/budget tables from `presets.py` templates (guest-list CSV in/out; grounded on the KB so users can add vendor PDFs/quotes); (2) Invitations — Flux T2I with invitation-layout prompts + text overlay via Pillow (bundled fonts), a few preset styles; (3) Photo tools — direct reuse of Image Studio's restore/retouch/background recipes, surfaced with wedding presets; (4) Music — ACE-Step "first dance song" / background sets via `music.generate()` with wedding-tuned prompt presets; (5) Talking photo — OPTIONAL pack: MuseTalk lip-sync (~6–8GB) animating a portrait to a TTS/recorded voice line, capability-gated on weights presence and load-swapped exclusively; (6) module view: lifecycle tabs (Plan / Invite / Photos / Music / Keepsakes). Every heavy call goes through the existing product services or shared engine APIs — if you find yourself writing a new model loader, stop; the only permitted new integration is MuseTalk. Manual test: one checklist, one invitation, one retouched photo, one 60s song.
**Done when:** all lifecycle tabs function through existing engines; MuseTalk (if installed) animates a portrait; Model Manager logs show clean engine hand-offs.

## Task 6.6 — Dance Coach
> **Removed 2026-12-08 (owner decision):** Dance Coach and its `dance_coach/` module. The task below is kept as history.

**What:** VLM instruction + ACE-Step practice music + the feedback loop: record → MediaPipe pose → DTW comparison to a reference → match score + per-limb feedback. Honest framing: objective practice mirror, not expert critique. MimicMotion reference generation optional.
**Files:** `backend/products/atelier/dance_coach/{pose.py, compare.py, reference_gen.py}`, module view.
**Model · Effort:** Claude Opus 4.8 · `xhigh` — pose normalization + DTW scoring is algorithmically the trickiest Atelier piece.
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §7.2 item 3 and the risk row "Dance/acting expert critique — not achievable; objective mirror + score only; say so". Implement Dance Coach: (1) `pose.py` — MediaPipe pose landmarks per frame from user video (upload or webcam recording) and from a reference video; normalize skeletons (scale/translation, torso-relative) so body size and framing don't matter; (2) `compare.py` — DTW alignment of the two pose sequences, an overall match score (0–100), and per-limb breakdown (arms/legs/torso timing + position deltas) rendered as simple guidance ("left arm lags ~0.3s in the chorus"); overlay visualization: user skeleton vs reference skeleton on the user video for playback; (3) `reference_gen.py` — reference sources: user-uploaded dance video (primary), plus OPTIONAL MimicMotion generation of a reference clip from a pose sequence (capability-gated pack); (4) practice music via `music.generate()` presets; VLM chat pane for instruction ("teach me the basic step of X" — text guidance); (5) module view: pick/record reference → record attempt → score + per-limb feedback + overlay playback, with the honest note verbatim-close: "An objective practice mirror — it measures match to the reference, it does not judge artistry." MediaPipe is ~0 GPU; keep it CPU. Manual test with two short clips of the same simple movement (one good match, one deliberately off).
**Done when:** the matching clip scores clearly higher than the off clip; per-limb feedback points at the planted differences; overlay playback works; honest note visible.

## Task 6.7 — Acting Coach
> **Removed 2026-12-08 (owner decision):** Acting Coach and its `acting_coach/` module. The task below is kept as history.

**What:** VLM scene partner (script-following chat + XTTS-voiced cue lines) + delivery feedback: speech-emotion (wav2vec2), facial-expression (ViT), and whisper-based pacing vs. intended delivery. Honest framing: objective signals, not judgment of "good acting."
**Files:** `backend/products/atelier/acting_coach/{scene_partner.py, delivery_feedback.py}`, module view.
**Model · Effort:** Claude Opus 4.8 · `high`
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §7.2 item 4 and `02_DEVELOPMENT_PLAN.md` "Acting Coach". Implement: (1) `scene_partner.py` — the user pastes or generates (VLM) a scene script and picks their character; the VLM plays the other parts in a turn-taking loop, each cue line optionally voiced via `tts.synthesize()` (voice per character from the session voice library); user replies by recording; whisper transcribes to advance the script (fuzzy-match the expected line, tolerate paraphrase); (2) `delivery_feedback.py` — per recorded line: speech-emotion classification via `Dpngtm/wav2vec2-emotion-recognition`, facial-expression classification via `mo-thecreator/vit-Facial-Expression-Recognition` on webcam frames (if the user enables camera), and pacing metrics (words/min, pauses) from whisper timestamps — compared against an "intended delivery" the user selects per line (e.g. angry/sad/calm, fast/slow), reported as objective signals ("detected: mostly neutral; intended: angry") with the honest note: "These are objective signals from small models — not a judgment of good acting."; both classifier models are small, in-process, Model-Manager-registered; (3) module view: script setup → scene run-through (cue audio, record, advance) → per-line feedback panel. Manual test: a 6-line two-hander scene.
**Done when:** a full scene run-through works with voiced cues; feedback shows emotion/expression/pacing vs intent per line; honest note visible; small models swap cleanly with XTTS/whisper.

## Task 6.8 — Phase 6 offline verification
> **Now (2026-12-12):** `scripts/verify_phase6.py` runs 9 checks over the four live sub-modules (Brand Designer P6-09, Clothes Designer P6-10); P6-04 (Storyforge) is retired. Checklist: `docs/VERIFY_PHASE6.md`.

**What:** per-sub-module offline verify (the plan requires "offline verify each").
**Model · Effort:** Claude Sonnet 5 · `medium`
**Prompt:**
> Per `02_DEVELOPMENT_PLAN.md` "Phase 6 → VRAM: each sub-module sequential, ≤16GB; Offline verify each", write `docs/VERIFY_PHASE6.md` + `scripts/verify_phase6.py`: network disconnected — one end-to-end scenario per sub-module (course lesson w/ speaking practice; 10-slide deck; 8-page storybook w/ narration; wedding invitation + song; dance score on two clips; acting scene w/ feedback); per-scenario peak VRAM recorded ≤16GB; sub-module switching unloads the predecessor (logs); all honest-limit notices present (pronunciation, dance mirror, acting signals); Release VRAM → baseline; wipes clean.
**Done when:** all six scenarios green offline; VRAM table + notice screenshots referenced in the doc.

---

## Phase exit criteria
- Tasks 6.1–6.8 done; verification green; tagged `phase-6-complete`.
- Optional packs (Higgs, MuseTalk, MimicMotion) either installed+verified or cleanly capability-gated.

> **Today (2026-12-13):** Tasks 6.1, 6.2, 6.5 and 6.8 stand, plus Brand Designer and Clothes Designer (2026-12-08); 6.3, 6.4, 6.6 and 6.7 were removed. Verification is 9 checks (`docs/VERIFY_PHASE6.md`). No optional pack remains in Atelier: MuseTalk and MimicMotion left with Keepsakes and Dance Coach, and Atelier doesn't use Higgs.
