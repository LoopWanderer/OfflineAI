# Verify Phase 6 — Atelier offline checklist

The phase-closing acceptance test for **Phase 6 — Atelier** (Language
Teacher / Storyforge Studio / Wedding / Brand Designer / Clothes Designer).
Brand Designer and Clothes Designer were added on 2026-12-08 (checks
P6-09/P6-10, §7a/§7b, ledger rows DV-284…DV-289). PPT Maker, Dance Coach and Acting
Coach, Wedding's Keepsakes tab and Storyforge's short-clip output were
removed on 2026-12-08 (owner decision), with their checks and their ledger
rows (DV-218…DV-222, DV-232…DV-234, DV-239…DV-248, now `➖ retired`). Run it on the **production-spec machine** (Windows, 16 GB NVIDIA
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
> - **Storyforge Studio** — a VLM story tuned to age/mood → per-page Flux
>   illustrations with a **consistent recurring character** (canonical
>   description + IP-Adapter + fixed seed, dropping Flux from fp8 to
>   Q5_K_S the instant the IP-Adapter stacks) → a reportlab PDF picture
>   book → XTTS narration.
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
> never exceeds the 16GB budget (`01_PROJECT_DESIGN.md` §7.1).
>
> Source: `02_DEVELOPMENT_PLAN.md` → "Phase 6 → VRAM: each sub-module
> sequential, ≤16GB; Offline verify each"; `dev_phases/PHASE_6_ATELIER.md`
> Task 6.8's own "Done when", minus the removed sub-modules: *network
> disconnected — one end-to-end scenario per sub-module (course lesson w/
> speaking practice; 8-page storybook w/ narration; wedding invitation +
> song); per-scenario peak VRAM recorded ≤16GB; sub-module switching unloads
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
> course/story/invitation/song **quality** or real gigabytes. Everything that needs the real engines, real weights, real
> audio/image/video quality, or `nvidia-smi` is registered in
> `docs/DEFERRED_VERIFICATION.md` (the live Phase-6 rows among **DV-211…DV-238**
> from Tasks 6.1–6.5, plus this task's **DV-249…DV-250**) and confirmed by re-running
> this exact checklist in **real mode** in Phase 8.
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
> Language Teacher/Storyforge Studio/Wedding's Flux calls release
> **immediately** after each job (burst-load), so by the time the *next*
> switch runs there is usually nothing left for `unload_product()` to do
> (`unload_product('atelier_X'): nothing to unload` — correct, not a bug).
> Wedding's ACE-Step music engine and its Planner VLM are the exceptions:
> they stay **resident/warm** after use (service-style), which is why the
> Release-VRAM check (§6) warms the GPU with a Wedding plan.

---

## 0. Preconditions

- [ ] **Phases 0–5 are green** on this machine.
- [ ] **Real mode is selected**, with the Phase-6 model files present:
  `OFFLINE_AI_EXECUTION_MODE=real` (or the `COMPONENT_MODE` overrides for
  `vlm`/`comfy`/`tts`/`whisper`/`music`) so real Qwen2.5-VL / Flux / XTTS /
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

```bat
python scripts\verify_phase6.py
```

- [ ] The script finishes with **`PHASE 6 OFFLINE VERIFY: PASS (10 passed,
  0 failed / 10 checks)`** and exit code 0. **DV-249.**

The 10 automated checks, in the order the script runs them (P6-08 reads
every scenario's peak, so it runs last) and the manual/UI item each backs:

| ID | Automated check | Manual/UI item | Real-HW row |
|----|-----------------|----------------|-------------|
| P6-01 | Offline environment | §0 | DV-249 |
| P6-02 | Atelier picker: every module listed, opening each loads no model | §2 | — |
| P6-03 | Language Teacher: course + lesson + speaking practice, honest pronunciation note present | §3 | DV-211..DV-217 |
| P6-04 | Switch → Storyforge Studio: unload+wipe log-verified; 8-page storybook, fp8→Q5_K_S switch fires, narrated + PDF | §4 | DV-223..DV-231 |
| P6-05 | Switch → Wedding: unload+wipe log-verified; invitation + ~60s song | §5 | DV-235..DV-238 |
| P6-06 | Release VRAM → baseline from a warm state (a Wedding plan keeps the VLM resident) | §6 | DV-211..DV-238 |
| P6-07 | Leaving Atelier wipes the whole journey clean | §7 | DV-249 |
| P6-09 | Picker → Brand Designer: concept (VLM) → 4 logo marks (Flux, VLM swapped out) → brand kit + zip (no model) | §7a | DV-284..DV-286 |
| P6-10 | Switch → Clothes Designer: unload+wipe log-verified; photo analysis → top + bottom designed → layered try-on (outline masks, one engine at a time); leaving wipes it | §7b | DV-287..DV-289 |
| P6-08 | Peak VRAM stayed ≤16GB in EVERY scenario (the table in §8) | §8 | DV-250 |

The remaining sections are the **human eyeball** checks the script cannot
make (the authored course/story/invitation actually reads well, the
generated art/audio/song is actually good, a real mic round-trip) plus the
exact per-item expectations, a screenshot of the pronunciation honest-limit
notice, and the committed peak-VRAM table. Tick each after you observe it.

---

## 2. Atelier picker: every module listed, opening loads nothing

- [ ] Open `http://127.0.0.1:8000/pages/atelier.html`. Every card
  (Language Teacher, Wedding, Storyforge Studio) renders; opening any one of
  them shows only its own view with the VRAM meter at baseline until its own
  form is submitted.

*Automated echo:* **P6-02** (`GET /api/atelier/modules` lists exactly the
modules in `service.SUB_MODULES`; `GET /api/atelier/{module}/status` reports `active: false,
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
  not phoneme-level."* **DV-217.**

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

## 4. Switch → Storyforge Studio — 8-page storybook w/ narration

- [ ] From Language Teacher, open Storyforge Studio. The server log shows
  the switch's unload + session-wipe hook firing for Language Teacher.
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

*Automated echo:* **P6-04** (`atelier: left 'language_teacher' ->
'storyforge_studio' -- unload hook fired ...`; Language Teacher's
course/job are immediately 404/empty, proving the wipe fired on switch, not
deferred; `POST /story {"page_count": 8, "format":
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

## 5. Switch → Wedding — invitation + song

- [ ] From Storyforge Studio, open Wedding. The server log shows the
  switch's unload + session-wipe hook firing for Storyforge.
- [ ] Generate one invitation (couple names, date, venue, a preset style)
  — a clean Flux background with the wording composited via Pillow.
  **DV-235, DV-236.**
- [ ] Generate one ~60s first-dance song via `music.generate()`
  (shared with the Audio Studio ACE-Step rows).

*Automated echo:* **P6-05** (`atelier: left 'storyforge_studio' ->
'wedding' -- unload hook fired ...`; Storyforge's story is immediately
empty/404; `POST /invitation {"couple_names": "Alex & Sam", ...}` → a
`data:image/…` invitation; `POST /music {"preset": "first_dance",
"duration_s": 60}` → a 50–70s `data:audio/…` song).

## 6. Release VRAM returns to baseline

- [ ] With any sub-module's engine resident, click **Release VRAM** on the
  dashboard. The bar drops to baseline within seconds and `nvidia-smi`
  confirms the GPU memory is freed.

*Automated echo:* **P6-06** (author a Wedding checklist → the Planner VLM
stays resident, so `loaded_models` is non-empty → `POST /api/vram/release` → `loaded_models == []`,
`estimated_vram_gb == 0`, meter back to baseline).

## 7. Leaving Atelier wipes clean

- [ ] After running through every sub-module, navigate back to the
  dashboard (leaving Atelier entirely). Every sub-module's data (courses,
  stories, plans, invitations/jobs) is gone; nothing survives a page exit.

*Automated echo:* **P6-07** — the LAST sub-module (Wedding) is wiped on
its own switch-out to the bare picker (`atelier: left 'wedding' ->
'(picker)' -- unload hook fired ...`; its plans list is empty and the plan
and job polls 404); every EARLIER sub-module was already proven wiped at its
own switch-out point in §4–§5 above (immediate, not deferred), and this
check re-confirms the full set is still empty at the end of the journey:
`GET /courses` and `/stories` return empty lists, and
`model_manager.status().loaded_models == []` with the VRAM meter at
`0.00GB`.

## 7a. Brand Designer — concept, logo marks, brand kit

- [ ] Open Atelier → **Brand Designer**. Describe a product (e.g. "small-batch
  cold brew coffee"), pick up to three moods, and generate a concept. The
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
sheet, product mockup, brand.json plus a zip, with no model loaded).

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
| Language Teacher (course + lesson + speaking) | Flux flashcards (`image_primary`, fp8) | 14.50 GB | ____ GB |
| Storyforge Studio (8-page storybook + narration) | Flux page 1 (`image_primary`, fp8) | 14.50 GB | ____ GB |
| Wedding (invitation + song) | Flux invitation background (`image_primary`, fp8) | 14.50 GB | ____ GB |
| Brand Designer (concept + logo marks + kit) | Flux logo marks (`image_primary`, fp8) | 14.50 GB | ____ GB |
| Clothes Designer (analysis + design + try-on) | Flux garment design (`image_primary`, fp8); try-on on FLUX.1-Fill (11 GB) | 14.50 GB | ____ GB |
| **Overall run peak** | — | **14.50 GB** | ____ GB |

- [ ] `scripts\verify_phase6.py`'s own printed table (mock: reproduced
  above, overall peak **14.50GB / 16GB budget**) is reproduced, and the
  "Real peak VRAM" column above is filled in from `nvidia-smi -l 1` while
  running §3–§5 and §7a–§7b once each in real mode, network out. **DV-250.**

*Automated echo:* **P6-08** (every scenario's own peak ≤ the 16GB budget;
the overall run's peak also ≤ 16GB; a peak recorded for every scenario).

---

## Exit criteria

- [ ] `scripts\verify_phase6.py` → **PASS (10 passed, 0 failed)** in
  **real** mode with the network out (**DV-249**).
- [ ] Every manual box above ticked (the live per-task rows they cite among
  DV-211…DV-238, DV-249…DV-250 from this task, and DV-284…DV-289 for
  Brand Designer and Clothes Designer).
- [ ] The committed peak-VRAM table (§8) has its "Real peak VRAM" column
  filled in from the production machine.
- [ ] The pronunciation honest-limit-notice screenshot (§3) is reproduced on
  the real machine with the real engines, showing the same verbatim wording.
- [ ] The Storyforge log excerpt (§4) is reproduced on the real machine with
  the real engines, confirming the same ordering.
- [ ] Committed and tagged **`phase-6-complete`**
  (`dev_phases/PHASE_6_ATELIER.md` → "Phase exit criteria").

> **In the sandbox now:** `python scripts/verify_phase6.py` (mock mode)
> prints `PHASE 6 OFFLINE VERIFY: PASS (10 passed, 0 failed / 10 checks)`
> and reports **peak VRAM 14.50GB / 16GB budget** across every scenario —
> proving a course+lesson+speaking-practice run, an 8-page storybook (with
> the fp8→Q5_K_S IP-Adapter switch firing and logged), a wedding
> invitation+song, a brand concept → logo marks → kit, and a clothes design
> → layered try-on, end to end, offline — with every sub-module switch
> unloading + wiping its predecessor (log-verified) and the pronunciation
> honest-limit notice present verbatim (screenshotted from the real rendered
> page). The real-engine / real-quality / real-VRAM / real-browser / cable-out
> confirmations are the live rows among **DV-211…DV-250** and
> **DV-284…DV-289** in
> `docs/DEFERRED_VERIFICATION.md`, walked in Phase 8.
