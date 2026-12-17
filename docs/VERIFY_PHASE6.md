# Verify Phase 6 — Atelier offline checklist

The phase-closing acceptance test for **Phase 6 — Atelier** (Language
Teacher / Wedding / Brand Designer / Clothes Designer).
Brand Designer and Clothes Designer were added on 2026-12-08 (checks
P6-09/P6-10, §7a/§7b, ledger rows DV-284…DV-289). PPT Maker, Dance Coach and Acting
Coach, Wedding's Keepsakes tab and Storyforge's short-clip output were
removed on 2026-12-08 (owner decision), with their checks and their ledger
rows (DV-218…DV-222, DV-232…DV-234, DV-239…DV-248, now `➖ retired`).
Storyforge Studio was removed on 2026-12-12 (owner decision), with its
check P6-04 (§4 is now a stub) and its rows DV-223…DV-231 (now
`➖ retired`); the other check ids keep their meaning. Run it on the **production-spec machine** (Linux, 16 GB NVIDIA
card) with the **network cable physically out**, after `docs/VERIFY_PHASE0.md`
through `VERIFY_PHASE5.md` are green. When every box below is ticked, Phase 6
is done.

> **What Phase 6 delivers (the thing under test):** creative sub-modules
> under one umbrella tile (`dev_phases/PHASE_6_ATELIER.md`), each
> its **own product-scope** so opening one never drags another's models
> along and switching between them unloads + wipes whichever was left
> (`backend/products/atelier/service.py`, Task 6.1):
>
> - **Language Teacher** — a VLM authors a course as schema-validated JSON
>   for 7 languages; lessons render with text, Flux flashcards, and XTTS
>   audio; speaking practice runs faster-whisper for **word-level**
>   pronunciation feedback (honest note: approximate, not phoneme-level).
> - **Wedding** — pure **orchestration** of already-built engines (VLM
>   planning, Flux+Pillow invitations, Image Studio photo tools, ACE-Step
>   music) — no new heavy model of its own.
> - **Brand Designer** — a VLM brand concept (names, palette, font pairing,
>   logo ideas) → Flux draws **text-free** logo marks → Pillow builds the
>   kit (lockups with the name set in a real font, app icon, palette,
>   business card, brand sheet, optional product mockup, a zip). No new
>   model.
> - **Clothes Designer** — a VLM reads a full-body photo for neutral
>   styling suggestions → the owner picks per-piece options (neckline,
>   sleeve, cut…) → Flux designs each piece → the pieces are tried on the
>   photo one after another (BiRefNet body outline mask → CatVTON on
>   FLUX.1-Fill → optional Real-ESRGAN 2×). No new model.
>
> Every sub-module loads only its own engines, one at a time, so Atelier
> never exceeds the 16GB budget (`01_PROJECT_DESIGN.md` §7.1). Wedding's
> Music unloads a still-warm planner VLM before ACE-Step loads (KI-135, fixed
> 2026-12-12).
>
> Source: `02_DEVELOPMENT_PLAN.md` → "Phase 6 → VRAM: each sub-module
> sequential, ≤16GB; Offline verify each"; `dev_phases/PHASE_6_ATELIER.md`
> Task 6.8's own "Done when", minus the removed sub-modules: *network
> disconnected — one end-to-end scenario per sub-module (course lesson w/
> speaking practice; wedding invitation + song; brand concept → logo marks →
> brand kit; clothes design → try-on); per-scenario peak VRAM recorded ≤16GB; sub-module switching unloads
> the predecessor (logs); the pronunciation honest-limit notice present;
> Release VRAM → baseline; wipes clean.*

> **Sandbox status (read once).** This checklist and its helper
> `scripts/verify_phase6.py` were authored in Claude Code on web (Linux, no
> GPU) per `dev_phases/01_SANDBOX_WORKFLOW.md`. In the sandbox the script
> runs **for real** in mock mode — every routing / Model-Manager /
> idle-policy / session / engine-swap / sub-module-switch code path
> executes for every sub-module, including the **one-engine-at-a-time**
> swap within each, the **cross-sub-module switch** (unload + wipe hook),
> and the **VRAM accounting**. Only each engine's own *output* is mocked:
> the VLM authors deterministic-but-schema-valid JSON, Flux/ComfyUI returns
> placeholder PNGs, XTTS writes placeholder-tone WAVs, and whisper
> fabricates a transcript from `mock_spoken_text`/probed duration. So a green
> run here proves the **plumbing, the scenarios' orchestration, the
> switch-triggered unload/wipe, and the VRAM accounting** — not real
> course/invitation/song **quality** or real gigabytes. Everything that needs the real engines, real weights, real
> audio/image/video quality, or `nvidia-smi` is registered in
> `docs/DEFERRED_VERIFICATION.md` (the live Phase-6 rows among **DV-211…DV-238**
> from Tasks 6.1–6.5, plus this task's **DV-249…DV-250**) and confirmed by re-running
> this checklist in **real mode** in Phase 8 (the script has real-mode checks since
> KI-148's fix, 2026-12-15, and passes on machine 3's card, see §1).
>
> **A finding this task's peak-VRAM check surfaced.** A naive "poll
> `/api/resources` right after each job completes" approach *understates*
> peak VRAM for burst-load engines: Flux is acquired, used, and **released
> again within the same background-thread job** (e.g. Wedding's own log
> line `"Wedding: released Flux after the invitation background"`), so a post-hoc poll
> can land after the release and miss the load entirely. `verify_phase6.py`
> instead reads the Model Manager's own load-time log line —
> `"loading '%s' via %s for product '%s' (est %.2fGB)"`, written the
> instant a model is decided to load — and takes the max estimate seen per
> scenario. This is exactly what a real Phase-8 operator would read off the
> server console (and would corroborate with `nvidia-smi` at that same
> moment), and it is what turned up each scenario's TRUE peak (Flux's
> ~14.5GB fp8 footprint for the sub-modules that generate images, not the
> ~6GB the naive poll had reported).
>
> **A second finding.** Not every switch has something real to unload:
> Language Teacher/Wedding's Flux calls release
> **immediately** after each job (burst-load). Wedding's invitation leaves
> nothing behind; Language Teacher's lesson media releases Flux after the
> flashcards but keeps its XTTS narration engine resident, so the
> Language Teacher → Wedding switch in P6-05 unloads `tts`. Where nothing is
> left, `unload_product('atelier_X'): nothing to unload` is correct, not a bug.
> Wedding's ACE-Step music engine and its Planner VLM are the exceptions:
> they stay **resident/warm** after use (service-style), which is why the
> Release-VRAM check (§6) warms the GPU with a Wedding plan.

---

## 0. Preconditions

> **Server log lines.** The manual steps below that read the server log mean the console the
> launcher runs in. The app's own lines (`offline_ai.*`: model loads and unloads, session wipes,
> cache hits, idle unloads) print there at INFO with a time stamp, beside uvicorn's own lines
> (KI-136, fixed 2026-12-12). The automated script captures them in-process as before.

- [ ] **Phases 0–5 are green** on this machine.
- [ ] **Real mode is selected**, with the Phase-6 model files present:
  `OFFLINE_AI_EXECUTION_MODE=real` (or
  `OFFLINE_AI_COMPONENT_MODES=vlm=real,comfy=real,tts=real,whisper=real,music=real`)
  so real Qwen2.5-VL / Flux / XTTS /
  faster-whisper / ACE-Step are used. *(In the
  sandbox this stays `mock`; the checklist still runs, proving plumbing +
  orchestration + VRAM accounting.)*
- [ ] **The network is physically disconnected.** Pull the Ethernet cable
  and disable Wi-Fi **before** running the checklist. **DV-249.**

---

## 1. One-command automated verification

Most of this checklist is automated by `scripts/verify_phase6.py`. It boots
Atelier in-process, drives **every sub-module scenario in sequence**
(switching between them the way a real user would), and prints **PASS /
FAIL per item**.

```bash
env/bin/python scripts/verify_phase6.py
```

Stop the app first: the script boots its own copy in-process, whose start and
stop wipe the app's session files and Knowledge Base.

- [ ] The script finishes with **`PHASE 6 OFFLINE VERIFY: PASS (9 passed,
  0 failed / 9 checks)`** and exit code 0. **DV-249.** (In real mode, since
  KI-148's fix, 2026-12-15: set the Atelier's engines real, give each job
  `--timeout S` (1800 s by default with an engine real, 60 s in mock mode) and
  P6-03 a recorded answer with `--speech-clip FILE` (with a real whisper and no
  clip, P6-03 is a SKIP: `mock_spoken_text` is honoured only by a mock whisper), and P6-10 a photo of
  one person from head to feet with `--person-photo FILE` (without one the
  try-on isn't run and P6-10 is a SKIP).
  P6-02, P6-06, P6-07 and P6-10 compare the meter with the run's starting reading
  plus 1 GB, after waiting for the card to drop. On machine 3 it passes 9 of 9,
  2026-12-17, twice, DV-385; P6-09's failures, KI-221, are fixed.)

The 9 automated checks, in the order the script runs them (P6-08 reads
every scenario's peak, so it runs last) and the manual/UI item each backs.
P6-04 (Storyforge Studio) was retired on 2026-12-12; the ids were not
renumbered:

| ID | Automated check | Manual/UI item | Real-HW row |
|----|-----------------|----------------|-------------|
| P6-01 | Offline environment | §0 | DV-249 |
| P6-02 | Atelier picker: every module listed, opening each loads no model | §2 | — |
| P6-03 | Language Teacher: course + lesson + speaking practice, honest pronunciation note present | §3 | DV-211..DV-217 |
| P6-05 | Switch Language Teacher → Wedding: unload+wipe log-verified; invitation + ~60s song | §5 | DV-235..DV-238 |
| P6-06 | Release VRAM → baseline from a warm state (a Wedding plan keeps the VLM resident) | §6 | DV-211..DV-238 |
| P6-07 | Leaving Atelier wipes the whole journey clean | §7 | DV-249 |
| P6-09 | Picker → Brand Designer: concept (VLM) → 4 logo marks (Flux, VLM swapped out) → brand kit + zip (no model) | §7a | DV-284..DV-286 |
| P6-10 | Switch → Clothes Designer: unload+wipe log-verified; photo analysis → top + bottom designed → layered try-on (outline masks, one engine at a time); leaving wipes it | §7b | DV-287..DV-289 |
| P6-08 | Peak VRAM stayed ≤16GB in EVERY scenario (the table in §8) | §8 | DV-250 |

The remaining sections are the **human eyeball** checks the script cannot
make (the authored course/invitation actually reads well, the
generated art/audio/song is actually good, a real mic round-trip) plus the
exact per-item expectations, a screenshot of the pronunciation honest-limit
notice, and the committed peak-VRAM table. Tick each after you observe it.

---

## 2. Atelier picker: every module listed, opening loads nothing

- [ ] Open `http://127.0.0.1:8000/pages/atelier.html`. Every card
  (Language Teacher, Wedding, Brand Designer, Clothes Designer) renders; opening any one of
  them shows only its own view with the VRAM meter at baseline until its own
  form is submitted.

*Automated echo:* **P6-02** (`GET /api/atelier/modules` lists exactly the
modules in `service.SUB_MODULES`; `GET /api/atelier/{module}/status` reports `active: false,
loaded_models: [], estimated_vram_gb: 0.0` for every module before any
scenario runs).

## 3. Language Teacher — course, lesson, speaking practice

- [ ] Author a Spanish (A1) course focused on "travel and greetings". The
  VLM-authored course is coherent (units → lessons → vocab/exercises).
  **DV-211, DV-212** (schema-retry path).
- [ ] The course page says that the course is written by AI and should be checked
  (KI-220). Its titles, notes and instructions are in English, whatever language it
  teaches (the owner's answer V). **DV-365.**
- [ ] Open a lesson and click **Prepare flashcards & audio** (opening it shows
  only the text): flashcard images render (Flux, batched) and every
  foreign-language string has a working play button (XTTS audio).
  **DV-213, DV-214.**
- [ ] Complete one speaking-practice exercise (**Record** is there as soon as the lesson
  opens, **DV-369**): record the target sentence,
  get per-word ✓/✗ feedback, and see the honest note **exactly**:
  *"Offline pronunciation scoring is approximate — feedback is word-level,
  not phoneme-level."* **DV-215.**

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
the target → `POST /speaking` returns per-word `ok` flags (all true and
`score: 100.0` in mock mode; the script checks only that the flags exist), and `note` equals `config.LANGUAGE_TEACHER_PRONUNCIATION_NOTE`
verbatim, confirmed on both `/speaking`'s response AND `GET /config`).

## 4. (removed — Storyforge Studio)

Storyforge Studio (an illustrated, narrated storybook with a recurring
character) was removed on 2026-12-12 (owner decision), with its check
(formerly P6-04) and its rows DV-223…DV-231 (now retired). The section
number is kept so the references below stay valid.

## 5. Switch → Wedding — invitation + song

- [ ] From Language Teacher, open Wedding. The server log shows the
  switch's unload + session-wipe hook firing for Language Teacher.
- [ ] Generate one invitation (couple names, date, venue, a preset style)
  — a clean Flux background with the wording composited via Pillow.
  **DV-235, DV-236.**
- [ ] Make one more with names or a venue in another script (accents, Russian, Chinese or
  Japanese; the last two need the font named in `wedding/fonts/README.md`): every letter is
  printed. A sign the fonts don't have, such as an emoji, is
  refused before anything is drawn. **DV-319.**
- [ ] On **Plan**, make a **budget** for 40 guests whose notes name vegetarians and two
  bridal bouquets at different prices. Each line is price × number (× hours) without a
  currency sign; change a number and the estimate and the total follow, also after
  **Save edits**. All menus together are 40, and the two bouquets are marked: **Keep only
  this one** takes the other out of the total. **DV-381, DV-398, DV-405…DV-407.**
- [ ] Generate one ~60s first-dance song via `music.generate()`
  (shared with the Audio Studio ACE-Step rows).

*Automated echo:* **P6-05** (`atelier: left 'language_teacher' ->
'wedding' -- unload hook fired ...`; Language Teacher's course/job are
immediately 404/empty, proving the wipe fired on switch, not deferred; `POST /invitation {"couple_names": "Alex & Sam", ...}` → a
`data:image/…` invitation; `POST /music {"preset": "first_dance",
"duration_s": 60}` → a 50–70s `data:audio/…` song).

## 6. Release VRAM returns to baseline

- [ ] With any sub-module's engine resident (e.g. after a Wedding plan), click
  **Release VRAM** in the Atelier page's top bar (not on the dashboard: leaving
  Atelier already unloads the open sub-module's models, KI-130). The bar drops
  to baseline within seconds and `nvidia-smi` confirms the GPU memory is freed.

*Automated echo:* **P6-06** (author a Wedding checklist → the Planner VLM
stays resident, so `loaded_models` is non-empty → `POST /api/vram/release` → `loaded_models == []`,
`estimated_vram_gb == 0`, meter back to baseline).

## 7. Leaving Atelier wipes clean

- [ ] After running through every sub-module, navigate back to the
  dashboard (leaving Atelier entirely). Every sub-module's data (courses,
  plans, invitations/jobs) is gone; nothing survives a page exit. A job still
  running when you leave or switch sub-modules is cancelled (log:
  `session wipe: cancelled the Wedding song (…)`) and its GPU work stops
  (KI-002, **DV-294**). While a job runs, a second job in the same sub-module
  that needs another engine fails with "Busy: … is still running. Try again when
  it finishes.", and
  a direct request (speaking check, planner chat) gets a 503 with that text
  (KI-001, **DV-295**).
- [ ] Start an invitation and click **Cancel** beside its bar: within seconds the GPU is
  quiet and the page says "Stopped: you cancelled it."; the next one runs as usual.
  **DV-318.**

*Automated echo:* **P6-07** — the LAST sub-module (Wedding) is wiped on
its own switch-out to the bare picker (`atelier: left 'wedding' ->
'(picker)' -- unload hook fired ...`; its plans list is empty and the plan
and job polls 404); every EARLIER sub-module was already proven wiped at its
own switch-out point in §5 above (immediate, not deferred), and this
check re-confirms it is still empty at the end of the journey:
`GET /courses` returns an empty list, and
`model_manager.status().loaded_models == []` with the VRAM meter at
`0.00GB`.

## 7a. Brand Designer — concept, logo marks, brand kit

- [ ] Open Atelier → **Brand Designer**. Describe a product (e.g. "small-batch
  cold brew coffee"), pick up to three **Personality** chips, and click **Get
  ideas**. The
  name ideas, taglines, palette, font pairing and logo ideas read as
  sensible for the product. **DV-284.**
- [ ] Pick a logo idea and draw marks. The marks contain **no lettering**
  (Flux can't spell; the name is set in a real font in the kit). Try the
  monogram style too: one letter only. **DV-285.**
- [ ] Build the kit from one mark, with a product photo. The zip opens; the
  lockups show the name in the chosen font pairing (the kit's notes say
  if it fell back to the built-in font — drop OFL fonts into
  `backend/products/atelier/brand_designer/fonts/` to fix that); the
  mockup puts the logo on the photo as a flat overlay. **DV-286.**

*Automated echo:* **P6-09** (`POST /concept` → only the VLM resident;
`POST /logos {"count": 4}` → 4 PNG candidates with only Flux resident;
`POST /kit` → logo_mark, lockups, app icon, palette, business card, brand
sheet, product mockup, brand.json plus a zip; the script checks the file set,
of the lockups only `logo_horizontal.png`).

## 7b. Clothes Designer — design, then try on

- [ ] From Brand Designer, open **Clothes Designer**. The server log shows
  the switch's unload + session-wipe hook firing for Brand Designer.
- [ ] Upload a real full-body photo and click **Suggest options from my photo**. The
  suggestions are neutral (no comments on weight, looks, age, ethnicity or
  gender) and usable. **DV-287.**
- [ ] Choose a top and a bottom (neckline, sleeve, cut…), design them. Each
  garment is a single piece on a plain background matching the chosen
  options. **DV-288.**
- [ ] Try the chosen variants on. The bottom goes on first, then the top;
  the face, hands and background are kept; the garments follow the body.
  Layered outerwear is approximate. **DV-289.**
- [ ] With new trousers the person's own shoes stay, and a coat ends where its **length**
  says (hip, thigh or knee). **DV-403, DV-404.**

*Automated echo:* **P6-10** (`atelier: left 'brand_designer' ->
'clothes_designer' -- unload hook fired ...`; the Brand Designer job polls
404; `POST /analyze` → suggestions; `POST /design` → a top and a bottom with
2 variants each; `POST /tryon {"mask_mode": "outline"}` → steps in the order
bottom, top, engines `image_removebg` → `image_inpaint` → `image_upscale`;
leaving to the picker wipes the module and the meter returns to `0.00GB`).

---

## 8. Peak VRAM across the phase

Per `dev_phases/PHASE_6_ATELIER.md`'s own header — "each sub-module
sequential, ≤16GB at any moment" — and Task 6.8's headline "per-scenario
peak VRAM recorded ≤16GB". Read from the Model Manager's own load-time log
line (`"loading '%s' via %s for product '%s' (est %.2fGB)"`), not a
post-hoc poll — see the sandbox-status note above for why that distinction
matters.

| Scenario | Dominant engine | Sandbox peak (log-derived estimate) | Real peak (Phase 8) |
|---|---|--:|--:|
| Language Teacher (course + lesson + speaking) | Flux flashcards (`image_primary`, fp8) | 14.50 GB | 13.68 GB ¹ |
| Wedding (invitation + song) | Flux invitation background (`image_primary`, fp8) | 14.50 GB | 14.91 GB ¹ |
| Brand Designer (concept + logo marks + kit) | Flux logo marks (`image_primary`, fp8) | 14.50 GB | 15.94 GB ¹ |
| Clothes Designer (analysis + design + try-on) | Flux garment design (`image_primary`, fp8); try-on on FLUX.1-Fill (11 GB) | 14.50 GB | 15.88 GB ¹ |
| **Overall run peak** | — | **14.50 GB** | 15.94 GB ¹ |

¹ Machine 3 (RTX 2000 Ada 16 GB), 2026-12-16, the whole card, the highest reading of each module (DV-250).

- [ ] `scripts/verify_phase6.py`'s own printed table (mock: reproduced
  above, overall peak **14.50GB / 16GB budget**) is reproduced, and the
  "Real peak VRAM" column above is confirmed from `nvidia-smi -l 1` while
  running §3–§5 and §7a–§7b once each in real mode, network out. **DV-250.**

*Automated echo:* **P6-08** (every scenario's own peak ≤ the 16GB budget;
the overall run's peak also ≤ 16GB; a peak recorded for every scenario).

---

## Exit criteria

- [ ] `scripts/verify_phase6.py` → **PASS (9 passed, 0 failed)** in
  **real** mode with the network out (**DV-249**; real-mode options since KI-148's
  fix, 2026-12-15: `--timeout`, `--speech-clip`, `--person-photo`, `--out`).
- [ ] Every manual box above ticked (the live per-task rows they cite among
  DV-211…DV-238, DV-249…DV-250 from this task, DV-284…DV-289 for
  Brand Designer and Clothes Designer, and the fix rows DV-291, DV-294 (item 5),
  DV-295, DV-298 (the Wedding planner part), DV-318, DV-319, DV-365, DV-369, DV-381,
  DV-398 and DV-403…DV-407).
- [ ] The committed peak-VRAM table (§8) has its "Real peak VRAM" column
  confirmed on the production machine.
- [ ] The pronunciation honest-limit-notice screenshot (§3) is reproduced on
  the real machine with the real engines, showing the same verbatim wording.
- [ ] Committed and tagged **`phase-6-complete`**
  (`dev_phases/PHASE_6_ATELIER.md` → "Phase exit criteria").

> **In the sandbox now:** `python scripts/verify_phase6.py` (mock mode)
> prints `PHASE 6 OFFLINE VERIFY: PASS (9 passed, 0 failed / 9 checks)`
> and reports **peak VRAM 14.50GB / 16GB budget** across every scenario —
> proving a course+lesson+speaking-practice run, a wedding
> invitation+song, a brand concept → logo marks → kit, and a clothes design
> → layered try-on, end to end, offline — with every sub-module switch
> unloading + wiping its predecessor (log-verified) and the pronunciation
> honest-limit notice present verbatim (screenshotted from the real rendered
> page). The real-engine / real-quality / real-VRAM / real-browser / cable-out
> confirmations are the live rows among **DV-211…DV-250** and
> **DV-284…DV-289** in
> `docs/DEFERRED_VERIFICATION.md`, walked in Phase 8.
