# Verify Phase 6 — Atelier offline checklist

The phase-closing acceptance test for **Phase 6 — Atelier** (Language
Teacher / PPT Maker / Storyforge Studio / Wedding / Dance Coach / Acting
Coach). Run it on the **production-spec machine** (Windows, 16 GB NVIDIA
card) with the **network cable physically out**, after `docs/VERIFY_PHASE0.md`
through `VERIFY_PHASE5.md` are green. When every box below is ticked, Phase 6
is done.

> **What Phase 6 delivers (the thing under test):** six creative/coaching
> sub-modules under one umbrella tile (`dev_phases/PHASE_6_ATELIER.md`), each
> its **own product-scope** so opening one never drags another's models
> along and switching between them unloads + wipes whichever was left
> (`backend/products/atelier/service.py`, Task 6.1):
>
> - **Language Teacher** — a VLM authors a course as schema-validated JSON
>   for 7 languages; lessons render with text, Flux flashcards, and XTTS
>   audio; speaking practice runs faster-whisper for **word-level**
>   pronunciation feedback (honest note: approximate, not phoneme-level).
> - **PPT Maker** — a VLM outline → schema-enforced slide JSON →
>   `python-pptx` → an editable, real `.pptx` (+ PDF export when LibreOffice
>   is on PATH) with optional Flux slide images.
> - **Storyforge Studio** — a VLM story tuned to age/mood → per-page Flux
>   illustrations with a **consistent recurring character** (canonical
>   description + IP-Adapter + fixed seed, dropping Flux from fp8 to
>   Q5_K_S the instant the IP-Adapter stacks) → a reportlab PDF picture
>   book → XTTS narration.
> - **Wedding** — pure **orchestration** of already-built engines (VLM
>   planning, Flux+Pillow invitations, Image Studio photo tools, ACE-Step
>   music, optional MuseTalk keepsakes) — no new heavy model of its own.
> - **Dance Coach** — MediaPipe pose (CPU, ~0 GPU) + DTW alignment scores a
>   practice attempt against a reference, with per-limb feedback (honest
>   note: an objective practice mirror, not expert critique).
> - **Acting Coach** — a VLM scene partner voices cue lines via XTTS; per
>   recorded line, speech-emotion (wav2vec2) + facial-expression (ViT) +
>   whisper pacing report objective signals against the user's intended
>   delivery (honest note: signals, not a judgment of "good acting").
>
> Every sub-module loads only its own engines, one at a time, so Atelier
> never exceeds the 16GB budget (`01_PROJECT_DESIGN.md` §7.1).
>
> Source: `02_DEVELOPMENT_PLAN.md` → "Phase 6 → VRAM: each sub-module
> sequential, ≤16GB; Offline verify each"; `dev_phases/PHASE_6_ATELIER.md`
> Task 6.8's own "Done when": *network disconnected — one end-to-end
> scenario per sub-module (course lesson w/ speaking practice; 10-slide
> deck; 8-page storybook w/ narration; wedding invitation + song; dance
> score on two clips; acting scene w/ feedback); per-scenario peak VRAM
> recorded ≤16GB; sub-module switching unloads the predecessor (logs); all
> honest-limit notices present (pronunciation, dance mirror, acting
> signals); Release VRAM → baseline; wipes clean.*

> **Sandbox status (read once).** This checklist and its helper
> `scripts/verify_phase6.py` were authored in Claude Code on web (Linux, no
> GPU) per `dev_phases/01_SANDBOX_WORKFLOW.md`. In the sandbox the script
> runs **for real** in mock mode — every routing / Model-Manager /
> idle-policy / session / engine-swap / sub-module-switch code path
> executes for all six sub-modules, including the **one-engine-at-a-time**
> swap within each, the **cross-sub-module switch** (unload + wipe hook),
> and the **VRAM accounting**. Only each engine's own *output* is mocked:
> the VLM authors deterministic-but-schema-valid JSON, Flux/ComfyUI returns
> placeholder PNGs, XTTS writes placeholder-tone WAVs, whisper fabricates a
> transcript from `mock_spoken_text`/probed duration, MediaPipe pose
> recovers synthetic markers from the demo clips, and the SER/FER
> classifiers return a deterministic distribution. So a green run here
> proves the **plumbing, the six scenarios' orchestration, the
> switch-triggered unload/wipe, and the VRAM accounting** — not real
> course/deck/story/invitation/song/dance/acting **quality** or real
> gigabytes. Everything that needs the real engines, real weights, real
> audio/image/video quality, or `nvidia-smi` is registered in
> `docs/DEFERRED_VERIFICATION.md` (Phase-6 rows **DV-211…DV-248** from Tasks
> 6.1–6.7, plus this task's **DV-249…DV-250**) and confirmed by re-running
> this exact checklist in **real mode** in Phase 8.
>
> **A finding this task's peak-VRAM check surfaced.** A naive "poll
> `/api/resources` right after each job completes" approach *understates*
> peak VRAM for burst-load engines: Flux is acquired, used, and **released
> again within the same background-thread job** (e.g. PPT Maker's own log
> line `"PPT Maker: released Flux after slide images"`), so a post-hoc poll
> can land after the release and miss the load entirely. `verify_phase6.py`
> instead reads the Model Manager's own load-time log line —
> `"loading '%s' via %s for product '%s' (est %.2fGB)"`, written the
> instant a model is decided to load — and takes the max estimate seen per
> scenario. This is exactly what a real Phase-8 operator would read off the
> server console (and would corroborate with `nvidia-smi` at that same
> moment), and it is what turned up each scenario's TRUE peak (Flux's
> ~14.5GB fp8 footprint for the four sub-modules that generate images,
> not the ~6GB the naive poll had reported for three of them).
>
> **A second finding.** Not every switch has something real to unload:
> Language Teacher/PPT Maker/Storyforge Studio/Wedding's Flux and VLM calls
> release **immediately** after each job (burst-load), so by the time the
> *next* switch runs there is usually nothing left for `unload_product()`
> to do (`unload_product('atelier_X'): nothing to unload` — correct, not a
> bug). Wedding's ACE-Step music engine is the one exception: like Audio
> Studio's Make Music tab, it stays **resident/warm** after use
> (service-style), so the **Wedding → Dance Coach** switch is the scenario
> where the predecessor-unload claim has something concrete to prove
> against — see §8 below for the exact log excerpt.

---

## 0. Preconditions

- [ ] **Phases 0–5 are green** on this machine.
- [ ] **Real mode is selected**, with the Phase-6 model files present:
  `OFFLINE_AI_EXECUTION_MODE=real` (or the `COMPONENT_MODE` overrides for
  `vlm`/`comfy`/`tts`/`whisper`/`music`) so real Qwen2.5-VL / Flux / XTTS /
  faster-whisper / ACE-Step / MediaPipe / wav2vec2 / ViT are used. *(In the
  sandbox this stays `mock`; the checklist still runs, proving plumbing +
  orchestration + VRAM accounting.)*
- [ ] **The network is physically disconnected.** Pull the Ethernet cable
  and disable Wi-Fi **before** running the checklist. **DV-249.**

---

## 1. One-command automated verification

Most of this checklist is automated by `scripts/verify_phase6.py`. It boots
Atelier in-process, drives **all six sub-module scenarios in sequence**
(switching between them the way a real user would), and prints **PASS /
FAIL per item**.

```bat
python scripts\verify_phase6.py
```

- [ ] The script finishes with **`PHASE 6 OFFLINE VERIFY: PASS (11 passed,
  0 failed / 11 checks)`** and exit code 0. **DV-249.**

The 11 automated checks and the manual/UI item each backs:

| ID | Automated check | Manual/UI item | Real-HW row |
|----|-----------------|----------------|-------------|
| P6-01 | Offline environment | §0 | DV-249 |
| P6-02 | Atelier picker: six modules listed, opening each loads no model | §2 | — |
| P6-03 | Language Teacher: course + lesson + speaking practice, honest pronunciation note present | §3 | DV-211..DV-218 |
| P6-04 | Switch → PPT Maker: unload+wipe log-verified; 10-slide deck + images + PDF | §4 | DV-219..DV-222 |
| P6-05 | Switch → Storyforge Studio: unload+wipe log-verified; 8-page storybook, fp8→Q5_K_S switch fires, narrated + PDF | §5 | DV-223..DV-232 |
| P6-06 | Switch → Wedding: unload+wipe log-verified; invitation + ~60s song | §6 | DV-233..DV-238 |
| P6-07 | Switch → Dance Coach: **real** unload log-verified (music was resident); two clips scored, honest mirror note present | §7 | DV-239..DV-243 |
| P6-08 | Switch → Acting Coach: unload+wipe log-verified; 6-line scene w/ voiced cues + feedback, honest signals note present | §8 | DV-244..DV-248 |
| P6-09 | Release VRAM → baseline from a warm state | §9 | DV-211..DV-248 |
| P6-10 | Leaving Atelier wipes the whole six-sub-module journey clean | §10 | DV-249 |
| P6-11 | Peak VRAM stayed ≤16GB in EVERY scenario (the table in §11) | §11 | DV-250 |

The remaining sections are the **human eyeball** checks the script cannot
make (the authored course/deck/story/invitation actually reads well, the
generated art/audio/song is actually good, a real webcam/mic round-trip)
plus the exact per-item expectations, screenshots of the three honest-limit
notices, and the committed peak-VRAM table. Tick each after you observe it.

---

## 2. Atelier picker: six modules, opening loads nothing

- [ ] Open `http://127.0.0.1:8000/pages/atelier.html`. All six cards
  (Language Teacher, Wedding, Dance Coach, Acting Coach, PPT Maker,
  Storyforge Studio) render; opening any one of them shows only its own
  view with the VRAM meter at baseline until its own form is submitted.

*Automated echo:* **P6-02** (`GET /api/atelier/modules` lists exactly the
six; `GET /api/atelier/{module}/status` reports `active: false,
loaded_models: [], estimated_vram_gb: 0.0` for every module before any
scenario runs).

## 3. Language Teacher — course, lesson, speaking practice

- [ ] Author a Spanish (A1) course focused on "travel and greetings". The
  VLM-authored course is coherent (units → lessons → vocab/exercises).
  **DV-211, DV-213** (schema-retry path).
- [ ] Open a lesson: flashcard images render (Flux, lazily/batched) and
  every foreign-language string has a working play button (XTTS audio).
  **DV-214, DV-215.**
- [ ] Complete one speaking-practice exercise: record the target sentence,
  get per-word ✓/✗ feedback, and see the honest note **exactly**:
  *"Offline pronunciation scoring is approximate — feedback is word-level,
  not phoneme-level."* **DV-217, DV-218.**

  ![Language Teacher speaking practice, pronunciation honest note](verify_phase6_screenshots/language_teacher_pronunciation_note.png)

  *(Real, rendered screenshot from a headless-Chromium Playwright pass
  against a live `uvicorn backend.main:app` in mock mode — the note text
  is read straight from `GET /api/atelier/language_teacher/config` by the
  page's own JS, not hand-typed. Full-page capture; a tight crop of just
  the note is at `verify_phase6_screenshots/crop_language_teacher_pronunciation_note.png`.)*

*Automated echo:* **P6-03** (author a Spanish A1 course focused on "travel
and greetings" → `POST /author`; render unit 0 / lesson 0's media →
`POST /lesson_media`, asserting a `data:image/…` flashcard and a
`data:audio/…` clip; one speaking attempt with `mock_spoken_text` matching
the target → `POST /speaking` returns `score: 100.0` with every word's
`ok: true`, and `note` equals `config.LANGUAGE_TEACHER_PRONUNCIATION_NOTE`
verbatim, confirmed on both `/speaking`'s response AND `GET /config`).

## 4. Switch → PPT Maker — 10-slide deck + images + PDF

- [ ] From Language Teacher, open PPT Maker. The server log shows the
  switch's unload + session-wipe hook firing for Language Teacher.
- [ ] Outline a 10-slide deck (topic/audience/tone), review/edit it, render
  to `.pptx` with 3 generated Flux images, and export PDF (if LibreOffice
  is on PATH). Opens correctly in PowerPoint/LibreOffice with editable
  text, speaker notes, and images. **DV-219, DV-220, DV-222.**

*Automated echo:* **P6-04** (`atelier: left 'language_teacher' ->
'ppt_maker' -- unload hook fired ...` log line present; Language Teacher's
course/job are immediately 404/empty, proving the wipe fired on switch, not
deferred; `POST /outline {"slide_count": 10, ...}` → a deck with exactly 10
slides; `POST /images` then `POST /render {"include_pdf": true}` → the
returned `.pptx` bytes are decoded with `python-pptx` and independently
confirmed to have **10 real slides** — not just an echo of the outline
JSON; PDF is present when LibreOffice is on PATH, else the honest
`pdf_note` and the `.pptx` alone).

## 5. Switch → Storyforge Studio — 8-page storybook w/ narration

- [ ] From PPT Maker, open Storyforge Studio. The server log shows the
  switch's unload + session-wipe hook firing for PPT Maker.
- [ ] Author an 8-page **childbook** with one recurring character
  (premise "a small fox who wants to see the ocean", mood "adventurous").
  Illustrate all 8 pages in one style (e.g. `pixar_3d`). **DV-223, DV-225**
  (⭐ the named cross-page character-consistency risk — real identity needs
  the GPU).
- [ ] Confirm the fp8→Q5_K_S switch: page 1 renders on `image_primary`
  (fp8) as the captured character reference; pages 2–8 render on
  `image_control` (Q5_K_S) once the IP-Adapter stacks. **DV-226.**
- [ ] Export the PDF (cover, title page, one image+text page per story
  page) and narrate the book (XTTS). **DV-229, DV-231.**

*Automated echo:* **P6-05** (`atelier: left 'ppt_maker' ->
'storyforge_studio' -- unload hook fired ...`; PPT Maker's deck is
immediately empty/404; `POST /story {"page_count": 8, "format":
"childbook", ...}` → 8 pages, ≥1 recurring character; `POST /illustrate
{"style": "pixar_3d"}` → job `meta` reports `fp8_pages: 1, q5ks_pages: 7`
and the log contains the literal switch line **quoted verbatim below**;
`POST /narrate` → a `data:audio/…` book WAV; `POST /pdf` → a real
`data:application/pdf;…` file). Log excerpt from an actual sandbox run
(`python scripts/verify_phase6.py`, mock mode):

```
Storyforge: page 1 on fp8 base 'image_primary' (style=pixar_3d, char_lora=False, ip_adapter=False, seed=1843046070, est VRAM 14.50GB)
Storyforge: captured page 1 as the character reference image -- subsequent character pages will stack the IP-Adapter (fp8 -> Q5_K_S)
Storyforge: IP-Adapter stacked -> dropping fp8 -> Q5_K_S (base 'image_primary' -> 'image_control'); fp8+IP-Adapter busts 16GB, Q5_K_S+IP-Adapter fits (§4.2b/§4.3)
Storyforge: 8 page(s) illustrated (1 on fp8, 7 on Q5_K_S via the IP-Adapter switch), est peak VRAM 0.00GB
```

(the "IP-Adapter stacked" line repeats once per Q5_K_S page — 7 times for
an 8-page book; one representative occurrence shown above.)

## 6. Switch → Wedding — invitation + song

- [ ] From Storyforge Studio, open Wedding. The server log shows the
  switch's unload + session-wipe hook firing for Storyforge.
- [ ] Generate one invitation (couple names, date, venue, a preset style)
  — a clean Flux background with the wording composited via Pillow.
  **DV-235, DV-236.**
- [ ] Generate one ~60s first-dance song via `music.generate()`.
  **DV-233 (Wedding's own engines), shared with Audio-Studio-style
  ACE-Step rows.**

*Automated echo:* **P6-06** (`atelier: left 'storyforge_studio' ->
'wedding' -- unload hook fired ...`; Storyforge's story is immediately
empty/404; `POST /invitation {"couple_names": "Alex & Sam", ...}` → a
`data:image/…` invitation; `POST /music {"preset": "first_dance",
"duration_s": 60}` → a 50–70s `data:audio/…` song).

## 7. Switch → Dance Coach — score two clips (match vs. off)

- [ ] From Wedding, open Dance Coach. **Wedding's ACE-Step music engine
  is still resident at this point** (it stays warm after use, like Audio
  Studio's Make Music tab) — the server log should show a REAL unload,
  not just the always-fires hook line.
- [ ] Pick/record a reference clip, then record two attempts of the same
  simple movement — one a faithful match, one deliberately off on one
  limb. The matching clip scores clearly higher; the off clip's per-limb
  feedback names the limb you actually got wrong. **DV-239, DV-240.**
- [ ] Confirm the honest note **exactly**: *"An objective practice mirror
  — it measures match to the reference, it does not judge artistry."*

  ![Dance Coach honest note](verify_phase6_screenshots/dance_coach_honest_note.png)

  *(Real Playwright screenshot; crop at
  `verify_phase6_screenshots/crop_dance_coach_honest_note.png`.)*

*Automated echo:* **P6-07** — the strongest predecessor-unload evidence in
the whole run, because Wedding's music engine genuinely has something to
free (unlike the four burst-load Flux/VLM sub-modules, whose engines are
already released by the time the next switch runs). Log excerpt from an
actual sandbox run:

```
unload_product: unloading 'atelier_wedding' (music)
[mock music] 'unloaded'
unloaded 'music' (in-process)
product_left('atelier_wedding'): service-style -- immediate unload (unloaded)
unload_product('atelier_wedding'): nothing to unload (active_product=None, loaded=[])
session 'atelier_wedding': WIPED (dropped 0 turn(s), 2 result(s); temp folder securely deleted)
atelier: left 'wedding' -> 'dance_coach' -- unload hook fired (unloaded=False); session wiped (0 turn(s), 2 result(s))
```

(`unload_product('atelier_wedding'): nothing to unload` on the SECOND call
and `unloaded=False` on the switch's own summary line are both correct —
`idle_policy.product_left()`, called first, already did the real freeing
one line above; the switch's own redundant call finds nothing left, exactly
as `backend/model_manager.py::unload_product`'s docstring describes.) Then:
`POST /reference/demo {"movement": "arm_raise"}` → a reference; `POST
/attempt {"demo": {"quality": "good"}}` then `{"quality": "off"}` against
the same reference → the good attempt scored **90.8** vs. the off attempt's
**59.7** (a 31.1-point gap), and the off attempt's top-flagged limb
correctly named the planted `left_arm`; `report.honest_note` and `GET
/config`'s `honest_note` both equal `config.DANCE_HONEST_NOTE` verbatim.

## 8. Switch → Acting Coach — 6-line scene w/ feedback

- [ ] From Dance Coach, open Acting Coach. The server log shows the
  switch's unload + session-wipe hook firing for Dance Coach.
- [ ] Generate (or paste) a 6-line two-hander scene, pick your character,
  and run through it: the partner's cue lines are voiced (XTTS); your own
  lines are recorded and transcribed (whisper, fuzzy-matched) to advance.
  **DV-244, DV-246, DV-247.**
- [ ] Each of your recorded lines reports speech-emotion (wav2vec2),
  facial-expression (ViT, if the camera is enabled) and pacing signals
  against your intended delivery. **DV-244, DV-245.**
- [ ] Confirm the honest note **exactly**: *"These are objective signals
  from small models — not a judgment of good acting."*

  ![Acting Coach honest note](verify_phase6_screenshots/acting_coach_honest_note.png)

  *(Real Playwright screenshot; crop at
  `verify_phase6_screenshots/crop_acting_coach_honest_note.png`.)*

*Automated echo:* **P6-08** (`atelier: left 'dance_coach' -> 'acting_coach'
-- unload hook fired ...`; Dance Coach's reference/job are immediately
empty/404; `POST /script/generate {"n_lines": 6, ...}` → a 6-line scene;
the run-through loop alternates `POST /scene/{id}/cue` (a voiced audio
clip) and `POST /scene/{id}/say` (with `mock_spoken_text` matching the
line, `advanced: true`) until `scene.done`; every `say` response's
`feedback.note` and `GET /config`'s `honest_note` both equal
`config.ACTING_HONEST_NOTE` verbatim, alongside the scene's own `note`
field).

## 9. Release VRAM returns to baseline

- [ ] With any sub-module's engine resident, click **Release VRAM** on the
  dashboard. The bar drops to baseline within seconds and `nvidia-smi`
  confirms the GPU memory is freed.

*Automated echo:* **P6-09** (author a short scene → `loaded_models` is
non-empty → `POST /api/vram/release` → `loaded_models == []`,
`estimated_vram_gb == 0`, meter back to baseline).

## 10. Leaving Atelier wipes clean

- [ ] After running through all six sub-modules, navigate back to the
  dashboard (leaving Atelier entirely). Every sub-module's data (courses,
  decks, stories, invitations/jobs, references, scripts/scenes) is gone;
  nothing survives a page exit.

*Automated echo:* **P6-10** — the LAST sub-module (Acting Coach) is wiped
on its own switch-out to the bare picker (`atelier: left 'acting_coach' ->
'(picker)' -- unload hook fired ...`); every EARLIER sub-module was already
proven wiped at its own switch-out point in §4–§8 above (immediate,
not deferred), and this check re-confirms the full set is still empty at
the end of the six-sub-module journey: `GET /courses`, `/decks`,
`/stories`, `/references`, `/scripts` all return empty lists, and
`model_manager.status().loaded_models == []` with the VRAM meter at
`0.00GB`.

---

## 11. Peak VRAM across the phase

Per `dev_phases/PHASE_6_ATELIER.md`'s own header — "each sub-module
sequential, ≤16GB at any moment" — and Task 6.8's headline "per-scenario
peak VRAM recorded ≤16GB". Read from the Model Manager's own load-time log
line (`"loading '%s' via %s for product '%s' (est %.2fGB)"`), not a
post-hoc poll — see the sandbox-status note above for why that distinction
matters.

| Scenario | Dominant engine | Sandbox peak (log-derived estimate) | Real peak (Phase 8) |
|---|---|--:|--:|
| Language Teacher (course + lesson + speaking) | Flux flashcards (`image_primary`, fp8) | 14.50 GB | ____ GB |
| PPT Maker (10-slide deck + images) | Flux slide images (`image_primary`, fp8) | 14.50 GB | ____ GB |
| Storyforge Studio (8-page storybook + narration) | Flux page 1 (`image_primary`, fp8) | 14.50 GB | ____ GB |
| Wedding (invitation + song) | Flux invitation background (`image_primary`, fp8) | 14.50 GB | ____ GB |
| Dance Coach (two clips scored) | MediaPipe pose (CPU, ~0 GPU) | 0.00 GB | ____ GB |
| Acting Coach (6-line scene + feedback) | VLM scene authoring (`vlm`) | 6.05 GB | ____ GB |
| **Overall run peak** | — | **14.50 GB** | ____ GB |

- [ ] `scripts\verify_phase6.py`'s own printed table (mock: reproduced
  above, overall peak **14.50GB / 16GB budget**) is reproduced, and the
  "Real peak VRAM" column above is filled in from `nvidia-smi -l 1` while
  running §3–§8 once each in real mode, network out. **DV-250.**

*Automated echo:* **P6-11** (every scenario's own peak ≤ the 16GB budget;
the overall run's peak also ≤ 16GB; exactly 6 scenario peaks recorded).

---

## Exit criteria

- [ ] `scripts\verify_phase6.py` → **PASS (11 passed, 0 failed)** in
  **real** mode with the network out (**DV-249**).
- [ ] Every manual box above ticked (the per-task rows they cite —
  DV-211…DV-248, plus DV-249…DV-250 from this task).
- [ ] The committed peak-VRAM table (§11) has its "Real peak VRAM" column
  filled in from the production machine.
- [ ] The three honest-limit-notice screenshots (§3, §7, §8) are
  reproduced on the real machine with the real engines, showing the same
  verbatim wording.
- [ ] The predecessor-unload log excerpts (§5, §7) are reproduced on the
  real machine with the real engines, confirming the same ordering.
- [ ] Committed and tagged **`phase-6-complete`**
  (`dev_phases/PHASE_6_ATELIER.md` → "Phase exit criteria").

> **In the sandbox now:** `python scripts/verify_phase6.py` (mock mode)
> prints `PHASE 6 OFFLINE VERIFY: PASS (11 passed, 0 failed / 11 checks)`
> and reports **peak VRAM 14.50GB / 16GB budget** across all six
> scenarios — proving a course+lesson+speaking-practice run, a 10-slide
> deck, an 8-page storybook (with the fp8→Q5_K_S IP-Adapter switch firing
> and logged), a wedding invitation+song, a two-clip dance score (matching
> clip clearly outscoring the deliberately-off one), and a 6-line acting
> scene with per-line delivery feedback, end to end, offline — with every
> sub-module switch unloading + wiping its predecessor (log-verified, and
> for Wedding→Dance Coach, verified against a genuinely-resident engine)
> and all three honest-limit notices present verbatim (screenshotted from
> the real rendered page). The real-engine / real-quality / real-VRAM /
> real-browser / cable-out confirmations are **DV-211…DV-250** in
> `docs/DEFERRED_VERIFICATION.md`, walked in Phase 8.
