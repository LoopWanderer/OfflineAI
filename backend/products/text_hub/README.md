# Text Hub

All text work: chatbot personas (general + expert) plus service-style translation, novel writer, and essay writer. The Chatbot and the Essay Writer can ground on the shared Knowledge Base when the user switches it on, and read files attached straight to them.

- **Design spec:** `01_PROJECT_DESIGN.md §3`
- **Built in:** `dev_phases/PHASE_1_TEXT_HUB.md`

## Models (`config.MODEL_TABLE`)

The code loads `vlm` (Qwen2.5-VL-7B) for every persona, writer and translation. `python scripts/export_product.py text_hub` lists it with its VRAM, files and licence.

## Status

**Tasks 1.1 (page + routing shell), 1.2 (Chatbot), 1.3 (KB grounding),
1.4 (Translation), 1.5 (Essay Writer), and 1.6 (Novel Writer + long-book
pipeline) are built.** The 2026-12-08 scope update (owner request) added the
"Use Knowledge Base" switch (Chatbot + Essay Writer only, off by default),
took the KB out of Translation and the Novel Writer, added file attachments
to the Chatbot and the Essay Writer, and added the Artist and Musician
personas (see "2026-12-08 additions" below). `service.py` is an `APIRouter` (mounted in
`backend/main.py`) behind the four cards on `frontend/pages/text_hub.html`
(+ `frontend/js/text_hub.js`):

| Route | Card | Status |
|---|---|---|
| `GET  /api/text_hub/personas` | Chatbot | **Task 1.2** — the sixteen selector personas (14 + Artist, Musician) |
| `POST /api/text_hub/chat/persona` | Chatbot | **Task 1.2** — select/unselect (clears the session) |
| `POST /api/text_hub/chat` | Chatbot | **Task 1.2** streaming + **Task 1.3** KB grounding (`use_kb`) + attached files |
| `GET/POST /api/text_hub/attachments/{chat\|essay}` | Chatbot + Essay | **2026-12-08** — list / attach files (session-only) |
| `DELETE /api/text_hub/attachments/{chat\|essay}[/{id}]` | Chatbot + Essay | **2026-12-08** — remove one / all attached files |
| `POST /api/text_hub/translate/start` | Translation | start a translation job; the page uses this one (KI-190) |
| `POST /api/text_hub/translate` | Translation | **Task 1.4** — the same in one response, for scripts (no KB) |
| `POST /api/text_hub/essay` | Essay Writer | **Task 1.5** — start an async essay job |
| `GET  /api/text_hub/job/{id}` | Translation + Essay + Novel | **Task 1.5/1.6** — poll live progress + result (shared) |
| `POST /api/text_hub/essay/{id}/revise` | Essay Writer | **Task 1.5** — regenerate a single section |
| `POST /api/text_hub/novel` | Novel Writer | **Task 1.6** — start a checkpointed async novel job |

Only one essay or novel is written at a time: while one is being written or revised, another one
gets a 409 with a plain message (KI-014). Each job has a Cancel button
(`POST /api/jobs/{id}/cancel`, `backend/main.py`), which stops that job alone.

### Files

| File | What it does |
|---|---|
| `service.py` | the router: the routes above, loading the VLM, idle unload |
| `personas.py` | the persona prompts |
| `kb_client.py` | grounding on the Knowledge Base |
| `attachments.py` | files attached to the chat or an essay |
| `translate.py` | the translation engine |
| `writers.py` | the essay engine |
| `length_wish.py` | reads "twice as long" in a revision as a number of words |
| `longform.py` | the novel engine |
| `prose.py` | asks the model for text and gets all of it: endings, second tries, JSON plans |
| `text_checks.py` | what can be seen about a text without a model: its language, repeats, Chinese characters that slipped in, whether a quote stands in it |
| `jobs.py` | the background job that the page polls |

Shared with other products: `backend/chat_memory.py` (what the user said in a long chat),
`backend/model_json.py` (reads JSON with small slips in it) and `backend/vlm.py` (the model).

### Chatbot (Task 1.2)

- **`personas.py`** — the single source of truth for the sixteen persona
  system prompts (software engineer, architectural consultant, history,
  cooking, movie, politics, sports, finance, economy, health, MathGPT,
  virtual CEO assistant, idea-generator, HR expert, and since 2026-12-08
  artist and musician) plus the general default. Each is a 5–10-line prompt in one consistent shape; sensitive
  domains (finance/health/HR) carry a responsible caveat. KB grounding is
  NOT baked into the prompts — Task 1.3 layers `kb_client.ground()` on top
  of whichever persona is active.
- **`POST /api/text_hub/chat`** streams the reply token-by-token over SSE
  (the Phase-0 `vlm.sse_token_stream` plumbing). The **first message
  lazy-loads the VLM** through the Model Manager (chatbot policy, ~10-min
  idle unload); the answer is **session-aware** (Phase-0 SessionStore:
  verbatim history + rolling summary; what the user said about themselves is kept
  word for word above the summary, `backend/chat_memory.py`, KI-182). A user may **drop image(s)** into a
  message — they pass through the **VLM memory guard** (Qwen2.5-VL is a
  vision model) and are stored in the securely-wiped session temp folder.
- **Persona rules** (`01_PROJECT_DESIGN.md` §3.2): **one persona at a
  time**; none selected == **general**; unselecting returns to general;
  **switching a persona CLEARS the chat** — server-side (the turns and the
  rolling summary, `session.clear_chat`; dropped-image temp files, attached
  files and essay/novel jobs stay until the page-exit wipe, KI-010) and in
  the UI (a visible "session cleared" affordance) —
  because mixing two personas' histories under different system prompts
  confuses the single VLM brain. The `/chat` route enforces the invariant
  defensively even if a client skips `/chat/persona`.
- **When a reply fails** (KI-011, 2026-12-12) the bubble shows `[error] …`: a
  model that can't load (503, e.g. "Busy: … is still running. …"), a refused or broken-off
  request, a timeout, or the memory guard. A message too long for the 16k
  context reads "This message is too long for the model (…). Send a shorter
  one." The failed message stays on screen but is dropped from the history the
  model sees, so the next message works. There is no separate message-size
  cap: the owner chose (2026-12-15) to keep llama-server's 16,384-token context
  check as the limit. Tests:
  `tests/test_chat_errors.py`; real check DV-298.

Opening the page still loads no models (the lazy-load rule); only sending
a chat message does. Verified by `pytest tests/test_personas.py` +
`tests/test_text_hub.py` and the runnable demo
`scripts/demo_text_hub_chat.py` (multi-turn recall, clear-on-switch, image
guard, and a shortened-window idle unload). Real-weight checks (persona
behaviour, real vision, real recall, real VRAM idle-unload): DV-040…DV-043 in
`docs/DEFERRED_VERIFICATION.md`, passed on Linux on 2026-12-16. What DV-041 found (facts
lost in a long chat) is fixed and checked (KI-182, DV-314).

### KB grounding with automatic fallback (Task 1.3)

- **`kb_client.py`** — the one grounding entry point every Text Hub feature
  calls: `ground(query, budget_tokens) -> GroundingResult`. It queries the
  shared Knowledge Base (§8), keeps hits at/above a relevance threshold
  (`config.TEXT_HUB_KB_MIN_SCORE`, 0.45), and assembles a **bounded context
  block** — retrieved text chunks tagged with their **source names** (+ a
  page/timecode locator), and for image/keyframe/PDF-page hits the **actual
  original files** (via `kb.resolve_media`, read into `data:` URLs) so the
  VLM answers grounded on the real pixels. It returns **source metadata**
  for the UI's "grounded on: X" chips. When the KB is empty, or nothing
  clears the threshold, it returns an **empty grounding** and the caller
  answers **model-only** — the automatic fallback.
- **The switch (2026-12-08):** grounding happens ONLY in the Chatbot and the
  Essay Writer, and only when the request's `use_kb` is on (the page's
  **Use Knowledge Base** checkbox, unchecked by default;
  `config.TEXT_HUB_KB_DEFAULT_ON`). Translation and the Novel Writer never
  call `kb_client`. (Before 2026-12-08 grounding was always attempted, with
  no toggle, in all four features.)
- **Wired into `/api/text_hub/chat`**: with the switch on, the user message is
  grounded before generation. `GroundingResult.apply_to_messages()` folds the context block
  into the current user turn (the model reads the retrieved context right
  before the question) and appends the KB image parts (capped to the memory
  guard budget REMAINING after any user-dropped images). The source
  attributions ride out ahead of the reply as an SSE `{"sources": [...]}`
  prelude event → the chips (`frontend/js/{stream.js,text_hub.js}` +
  `.grounded-chip` in `style.css`). Grounding never breaks the chat — a KB
  error degrades to the model-only fallback.

Verified by `pytest tests/test_kb_client.py` (the three named cases — empty
KB → model-only, relevant hits → context included, image hit → media
attached — against both a hermetic `FakeKB` and a real temp KB, plus the
chat-route integration, the switch-off case, and the UI contract: the switch
exists only on Chat + Essay and starts off) and the runnable demo
`scripts/demo_kb_grounding.py` (both paths on the same question, then the
switch off). Real-weight
checks (semantic retrieval, the wrong→right grounded answer, the real
grounded image answer, threshold tuning): DV-044…DV-047 in
`docs/DEFERRED_VERIFICATION.md`, passed on Linux on 2026-12-16. What DV-044 found (chips
from unrelated documents) is fixed by the score of 0.45 (KI-188, DV-327, DV-328).

### Translation (Task 1.4)

- **`translate.py`** translates between the seven languages of the app (English, Spanish,
  French, German, Russian, Chinese, Japanese). The source can be "auto"; the tone can be
  formal or informal. It never uses the Knowledge Base.
- **In parts:** the text is cut at paragraphs into parts of about 700 tokens
  (`TRANSLATE_CHUNK_MAX_TOKENS`), which are translated one after the other and joined again
  with the same gaps.
- **Names:** for a text of several parts, one call first settles how the names that come back
  are translated, and every part is told (KI-185).
- **Checks** (`what_is_wrong`, KI-185): a part in the wrong language, stuck on a phrase, cut
  off, empty or much too short is asked for again in firmer words, then in smaller pieces. What is still
  wrong is told on the page (`notes`). A passage in another language counts from a tenth of
  the part on (KI-238).
- **As a job** (KI-190): the page shows "part 3 of 8" and the translation so far. A cancelled
  one keeps what was translated until then.

Tests: `tests/test_translate.py`, `tests/test_translation_checks.py`; demo:
`scripts/demo_translate.py`.

### Essay Writer (Task 1.5)

- **`writers.py`** — the essay engine `POST /api/text_hub/essay` calls into
  (the essay half; Novel + the long-book pipeline are Task 1.6's
  `longform.py`). The pipeline, per `01_PROJECT_DESIGN.md` §3.2/§3.3:
  1. **Outline** — the VLM drafts a title + one-sentence thesis + ordered
     section plan (Introduction first, Conclusion last) as a compact JSON
     object, **grounded** on the KB via `kb_client.ground()` when the switch
     is on, and on the attached files. The JSON is
     parsed; when it can't be (a chatty model, or the sandbox mock which emits
     no JSON) a **deterministic structural outline** is built from the essay
     type's heading pool, sized to the target length — so the pipeline always
     makes progress. (Only real-model outline *quality* is deferred; the
     mechanism runs for real here.)
  2. **Sections** — each section is written in order with the full outline, the
     thesis, and short **rolling summaries** of the previously written sections
     in context, grounded (switch on) on that section's own subtopic; the
     attached files are excerpted for each section by that subtopic.
  3. **Assemble** — joined under the title with `##` headings, rendered as both
     Markdown (`.md`) and plain text (`.txt`) for the download button.
  A finished essay supports a **"revise section N: `<instruction>`"** follow-up
  (`revise_section`) that regenerates a SINGLE section against the same outline
  + the other sections' summaries + the instruction, reusing the resident VLM. A wish
  about its length ("twice as long", "to about half", "300 words") is given to the model
  as a number of words (`length_wish.py`, KI-240); a result that is far off is asked for
  once more, and the nearer one is kept.
- **`jobs.py`** — the generic async-job machinery (reused by Novel in Task
  1.6). An essay is drafted section by section — too slow for one HTTP
  response — so `POST /essay` creates a **`Job`**, runs it in a background
  **worker thread** (`asyncio.create_task` doesn't keep running after a
  Starlette response returns; a thread does), and returns immediately. The
  `Job` lives in the ephemeral SessionStore, so it is **wiped on page exit**
  with everything else; `GET /job/{id}` polls its live per-section progress and
  final result. Leaving Text Hub cancels the job (KI-002, `backend/job_context.py`):
  it reads `cancelled` at once, and the worker stops at its next checkpoint (the
  next section, a session write, a model load), keeping nothing; a later poll 404s.
- **Model policy** — service-style: **load on submit**, **stay resident** so a
  revision reuses the loaded VLM, **unload on leaving the product / ~5-min
  idle** (`backend/idle_policy.py`; the job re-touches the window per section).
  While the job runs its VLM is leased (KI-001): another product's request that
  would unload it is refused at once with a 503 "Busy: the Text Hub essay is
  still running. Try again when it finishes.", and a Knowledge Base image, video or audio added
  meanwhile fails with that text. Text Hub's own chat and translation still work.

Verified by `pytest tests/test_writers.py` (essay-type
normalization, budgeting, outline JSON-parse + fallback, per-section
generation with rolling summaries, assembly, revision, the `jobs.py`
lifecycle, and the routes — including a gated-mock test that deterministically
catches a section mid-write to prove **live** per-section progress) and the
runnable demo `scripts/demo_essay.py` (a ~1500-word essay grounded on **two**
KB documents — submitted with the switch on — with live progress, a
single-section revision, and idle unload).
The frontend was drive-tested in a real browser (progress → result → grounded
chips → `.md`/`.txt` download → revise, no console errors). Real-weight checks
(real essay quality + length, the model's JSON outline, cross-section
coherence, a real revision rewrite, grounding steering, real VRAM): DV-054…DV-059
in `docs/DEFERRED_VERIFICATION.md`, passed on Linux on 2026-12-16. What DV-057 found
(a revision ignored wishes about length) is fixed (KI-240, DV-383); a wish about
something else still makes the section about half as long again.

### Novel Writer + long-book pipeline (Task 1.6)

- **`longform.py`** — the long-book engine `POST /api/text_hub/novel` calls
  into (the novel sibling of `writers.py`'s essay engine), implementing the
  §3.3 "Long-book method" with the extra machinery a 200–300 page book needs:

  1. **StoryBible** (`StoryBible`) — characters, settings, timeline, style
     rules, and open plot threads, **generated from the premise** (VLM JSON →
     `parse_bible`, with a deterministic structural fallback) and **UPDATED
     after every chapter** (`update_after_chapter`: fold in new cast/settings,
     append a timeline event, add the facts, close the threads the text has
     answered, bump a `revision` counter). Every thread is **one** question, planned
     with its answer and the chapter that gives it. Its `render(budget_tokens=…)` is the
     compact, **token-budgeted** canon block injected into *every* generation call.
  2. **Hierarchical generation, the whole book planned before its first scene**
     (KI-237, KI-239) — premise → **story** (`generate_story`: what is really behind the
     plot, the answer to each question, the story in as many acts as the chapter plan has
     parts, or three, and the ending) → **book outline** in even parts of up to 12 chapters, each part
     with **its own act only** → **all scenes of the book** (`generate_scene_plan`, about 12
     a call, each with one event and one thing that changes) → **scene prose**. A part of a
     plan that tells what an earlier part tells (`text_checks.told_before`, or the same
     title) is asked for once more. Then the whole plan is looked at again, and each chapter that
     still tells an earlier one again is planned anew by itself, with the rest of the plan before
     it (`plan_doubles_anew`, KI-237; `scripts/plan_novels.py` shows what it does without writing
     a book). Only in books of up to 30 chapters, and never the last chapter
     (`OWNER_DECISIONS.md` AD). The last chapters' prompts carry the planned ending.
     Each level asks the VLM for compact JSON and falls back to a deterministic
     **structural planner** when the reply can't be parsed (the sandbox mock
     emits no JSON) — a real template planner that threads **one named cast**
     through every chapter, gives the book a setup→climax→resolution arc, and
     schedules plot threads to open early and resolve by the finale. A chapter that the
     scene plan left out gets its scenes when it is written (`generate_chapter_outline`).
  3. **Notes on every finished chapter** (`record_chapter`, KI-187) — one more
     model call reads the chapter and notes what happened, where everybody and
     everything is now, what is done for good, and the plot questions the text answers.
     The rolling summaries, the bible's
     update and the consistency check come from these notes, not from the plan.
     Chapter *N*'s prompt carries the summaries of chapters 1..*N*−1, "where things are
     now" and "already happened, not again" (`_state_block`), and every
     scene **the end of the scene before it** (`_prev_tail_block`). What is
     still open after the last chapter, the planned ending included, gets one closing scene.
     **An answer counts only with its sentence** (KI-239): the notes must quote it, the
     code looks whether it stands in the chapter (`text_checks.find_quote`), and one short
     call that sees only that passage must find the question answered and quote the
     sentence again (`_confirmed`). A due question that the notes miss is looked for by its
     planned answer. The page shows the sentence in the story bible.
  4. **Retrieval of facts** (`DraftIndex`) — those facts are indexed in a
     **session-local FAISS index** that **reuses the KB embedding utilities**
     (`retrieve.Retriever` + `build_embedder`) **but is a completely SEPARATE
     index** (its own dir under the session temp tree) — **never the shared
     Knowledge Base**. Each scene retrieves the earlier facts closest to it
     (not earlier prose: the model copied that); the index is securely deleted
     with the session on exit.
  5. **Checkpointed async job** — reuses `jobs.py`. Chapters are written
     **incrementally**: after every finished chapter the job **republishes** its
     public result (`Job.checkpoint`), so a poll mid-run can read *and download*
     the draft-so-far. Progress shows chapter/scene. Leaving Text Hub cancels
     the job (KI-002): it stops at its next checkpoint (scene, session write,
     model load) and keeps nothing. The job survives
     within the server session but is **wiped on exit** — the UI carries a
     persistent "download the draft to keep it" warning. The first checkpoint is the plan
     of the whole book; a book that is stopped keeps it, in the download and on the page
     (KI-237).
  6. **Checks on each scene** (`prose.py`, shared with the essay writer) — a
     scene that ran out of room gets its ending (KI-186); one with more than 5 %
     of its text in sentences used before is written once more, and the better
     one is kept (KI-187). The same for a scene of a novel with Chinese characters in
     a book that isn't Chinese or Japanese, which the premise tells (KI-210), and for a scene in another language than the
     premise's (`text_checks.foreign_language`, KI-251). The requests for a book that isn't in English name its language
     from the first one on, the plan's too, and its headings are in it ("Kapitel 1", KI-259), and a try in the wrong one is
     never kept over a better one. Chinese in the plan is put right before the scenes take it up (`put_plan_right`). An
     unreadable plan is asked for a second time; with the notes on a chapter the request says what was wrong (KI-250).
  7. **Token budgeting** (`TokenAccountant`) — every call's estimated
     prompt+output tokens are **computed, logged, and checked against
     `VLM_CTX_SIZE`**; each injected block (bible / summaries / how things stand /
     previous-chapter tail / retrieved facts) is packed to its own token budget so the prompt
     **never overflows**. The per-call records ride out on the result
     (`token_log` / `token_summary`), so "no context overflows" is an assertable
     fact. A `ContextBudgetError` guard refuses any would-be overflow up front.

- **The VALIDATION RUN** — the first deliverable is a **5-chapter novella** we
  check for structural consistency **before** trusting the long path (the
  `02_DEVELOPMENT_PLAN.md` risk-register row *"7B brain vs 14B text depth"*).
  `check_consistency()` gates it: a named cast; a timeline that advances one
  event per chapter, in order; **every plot thread resolved**, which means
  answered in the text; the bible updated once per chapter; no empty chapter;
  usable notes on every chapter; at most 5 % repeated text. What fails is told
  on the page (`book_notes`).

- **Model policy** — service-style: **load on submit**, unload on leaving the
  product / ~5-min idle (`backend/idle_policy.py`; the job re-touches the window
  each chapter/scene). As for essays, the running job's VLM is leased (KI-001), so
  another product's conflicting request gets a 503 "Busy: …" until it ends.

#### Full-length run projection (200–300 pages)

`project_full_length()` projects the wall-clock from the run's real call
profile; the numbers below assume **~275 words/page** and the default
**1500 words/chapter** (override in the request). Once per book the pipeline makes
**one call for the StoryBible, one for the story, one for every 12 chapters of the book
outline, one for every 12 scenes of the scene plan, and one look at the ending**;
then **per chapter** it makes **one call per scene +
one for the notes on the finished chapter** (scenes/chapter ≈
`words_per_chapter / NOVEL_WORDS_PER_SCENE`, default **2** for a 1500-word
chapter → **3 calls/chapter**). On top come one short call for every answer to a plot
question that is checked, parts of the plan that are asked for twice, at most one short call
for every two chapters to plan repeated ones anew, scenes written
twice, endings of cut-off scenes and a closing scene. Every call stays far under
the 16 384-token context window (see the token log), so a full book **never**
approaches an overflow.

| Book size | Words (~275/pg) | Chapters @1500 w/ch | VLM calls* | At 12 s/call† | The default, 20 s/call |
|---|---|---|---|---|---|
| 200 pages | ~55,000 | ~37 | ~125 | ~25 min | ~42 min |
| 250 pages | ~68,750 | ~46 | ~153 | ~31 min | ~51 min |
| 300 pages | ~82,500 | ~55 | ~183 | ~37 min | ~61 min |

\* `3 + chapters/12 + chapters/6 + chapters × (scenes/chapter + 1)` calls, at 2
scenes/chapter; expect 5 to 15 more. Before KI-239's fix it was one call more per chapter (its own
scene outline), so a book of five chapters now takes about as many calls as before (20, and 7 to 10
for checked answers and second tries; it was 22) and a long one fewer. † Measured on the 16 GB card on
2026-12-16 (DV-066), **before** that change: 12.3 and 11.3 s per call, over all
calls of two five-chapter books with chapters of 1,300 to 1,600 words. Measured since (DV-378): a
five-chapter novella takes 27 to 30 calls and 288 to 405 s (before: 249 and 308 s), so still about
12 s per call; the plan of a 60-chapter book takes 7.8 minutes.
`seconds_per_call` in `project_full_length()` still assumes 20 s, on the safe
side. The job is checkpointed and downloadable mid-run. Fewer/longer chapters cut the call count (e.g. 2500 words/chapter → ~22–33
chapters for 200–300 pp).

Verified by `pytest tests/test_longform.py tests/test_prose_checks.py` (spec/clamping, the
StoryBible generate/render-budget/update/parse, name mining, book + chapter
outline fallback and JSON-parse with off-canon dropping, the token-budget guard
+ a full-run "no overflows" assertion, rolling summaries, the **session-local
draft index isolated from the shared KB**, the end-to-end pipeline, the
**5-chapter validation-run consistency gate**, checkpointing, cancellation,
rendering/download, negative consistency cases, the full-length projection, the
check that it never consults the KB, and the routes) and the runnable demo
`scripts/demo_novel.py` (the 5-chapter validation run with live chapter/scene
progress, the consistency report, the token-budget log, the evolving story
bible, draft-index isolation, the full-length projection, a `.md`/`.txt`
download, and the session wipe). Real-weight checks (real prose quality +
reading-level consistency, the model's JSON bible/outline path, real semantic
draft retrieval, real per-chapter wall-clock + the full 200–300 pp run, real
VRAM): DV-060…DV-066 in `docs/DEFERRED_VERIFICATION.md`. **A book of 200 to 300
pages isn't good enough yet** (DV-064, checked a fourth time on 2026-12-17: the plan
gives some chapters twice, and later chapters forget big events); a five-chapter
story has open points too (DV-060).

### 2026-12-08 additions (owner request)

- **Knowledge Base only behind a switch, only in Chat + Essay.** See the KB
  grounding section above. Translation's per-chunk glossary grounding and the
  Novel Writer's premise/scene worldbuilding grounding were removed; their
  responses no longer carry `sources`.
- **Attached files** (`attachments.py`). The Chatbot and the Essay Writer each
  keep a session-only list of files the user attached straight to them (up to
  `TEXT_HUB_ATTACH_MAX_FILES`=8 files of up to 25 MB). Documents (PDF, DOCX,
  TXT/MD, CSV/TSV, JSON, HTML/XML, RTF, LOG, SRT/VTT/LRC) are parsed once on
  upload (PDF with the KB's parser, DOCX with python-docx, the text formats
  decoded directly; text past 400,000 characters is cut); images are accepted
  by the Essay Writer
  (the chat's per-message image drop already covers images). The files are
  wiped with the session on leaving Text Hub, and are independent of the KB
  switch. Each chat turn / essay call gets an excerpt that fits a token budget
  (`TEXT_HUB_ATTACH_CHAT_BUDGET_TOKENS`=4000 / `ESSAY_ATTACH_BUDGET_TOKENS`=2000):
  every file whole when they fit, else the passages that best match the
  message (a small lexical score; CJK text is counted one token per character
  and matched by character bigrams). The excerpt sits in a plain-text frame
  ahead of the user's text; the chat announces the files it read with an
  `{"attachments": [...]}` SSE event (a "read:" chip row), and the essay result
  lists them in `attachments_used`. The file text is not stored in the chat
  history. A persona switch keeps the attached files. The essay job uses the
  files attached when it started; a revision uses the files attached now.
- **Artist and Musician personas.** The Artist teaches drawing, painting,
  colour, composition and art history, and critiques a dropped image of the
  user's work. The Musician teaches theory, instruments, songwriting and music
  history, and gives the lyrics of existing songs. **A 7B model's lyric recall
  is unreliable** (wrong or missing lines), so the Musician's prompt makes it
  say so after every recalled lyric, and to quote pasted or attached lyrics
  exactly instead. The page carries the same note.

Verified by `pytest tests/test_text_hub_attachments.py` (31 tests), the updated
`tests/test_personas.py`, `test_kb_client.py`, `test_translate.py`,
`test_writers.py`, `test_longform.py`, `scripts/verify_phase1.py` (13/13), and a
headless-Chrome drive of the page (attach → chip → chat "read:" chip → remove;
essay with an attached file; no console errors). Real-model checks are
DV-276…DV-278 in `docs/DEFERRED_VERIFICATION.md`.
