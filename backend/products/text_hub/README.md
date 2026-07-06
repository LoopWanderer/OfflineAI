# Text Hub

All text work: chatbot personas (general + expert) plus service-style translation, novel writer, and essay writer, grounded in the shared Knowledge Base.

- **Design spec:** `01_PROJECT_DESIGN.md §3`
- **Built in:** `dev_phases/PHASE_1_TEXT_HUB.md`

## Status

**Tasks 1.1 (page + routing shell), 1.2 (Chatbot), 1.3 (KB grounding),
1.4 (Translation), 1.5 (Essay Writer), and 1.6 (Novel Writer + long-book
pipeline) are built.** `service.py` is an `APIRouter` (mounted in
`backend/main.py`) behind the four cards on `frontend/pages/text_hub.html`
(+ `frontend/js/text_hub.js`):

| Route | Card | Status |
|---|---|---|
| `GET  /api/text_hub/personas` | Chatbot | **Task 1.2** — the fourteen selector personas |
| `POST /api/text_hub/chat/persona` | Chatbot | **Task 1.2** — select/unselect (clears the session) |
| `POST /api/text_hub/chat` | Chatbot | **Task 1.2** streaming + **Task 1.3** KB grounding |
| `POST /api/text_hub/translate` | Translation | **Task 1.4** — chunk → ground → translate → reassemble |
| `POST /api/text_hub/essay` | Essay Writer | **Task 1.5** — start an async essay job |
| `GET  /api/text_hub/job/{id}` | Essay + Novel | **Task 1.5/1.6** — poll live progress + result (shared) |
| `POST /api/text_hub/essay/{id}/revise` | Essay Writer | **Task 1.5** — regenerate a single section |
| `POST /api/text_hub/novel` | Novel Writer | **Task 1.6** — start a checkpointed async novel job |

### Chatbot (Task 1.2)

- **`personas.py`** — the single source of truth for the fourteen persona
  system prompts (software engineer, architectural consultant, history,
  cooking, movie, politics, sports, finance, economy, health, MathGPT,
  virtual CEO assistant, idea-generator, HR expert) plus the general
  default. Each is a 5–10-line prompt in one consistent shape; sensitive
  domains (finance/health/HR) carry a responsible caveat. KB grounding is
  NOT baked into the prompts — Task 1.3 layers `kb_client.ground()` on top
  of whichever persona is active.
- **`POST /api/text_hub/chat`** streams the reply token-by-token over SSE
  (the Phase-0 `vlm.sse_token_stream` plumbing). The **first message
  lazy-loads the VLM** through the Model Manager (chatbot policy, ~10-min
  idle unload); the answer is **session-aware** (Phase-0 SessionStore:
  verbatim history + rolling summary). A user may **drop image(s)** into a
  message — they pass through the **VLM memory guard** (Qwen2.5-VL is a
  vision model) and are stored in the securely-wiped session temp folder.
- **Persona rules** (`01_PROJECT_DESIGN.md` §3.2): **one persona at a
  time**; none selected == **general**; unselecting returns to general;
  **switching a persona CLEARS the session** — server-side (turns, summary,
  dropped images) and in the UI (a visible "session cleared" affordance) —
  because mixing two personas' histories under different system prompts
  confuses the single VLM brain. The `/chat` route enforces the invariant
  defensively even if a client skips `/chat/persona`.

Opening the page still loads no models (the lazy-load rule); only sending
a chat message does. Verified by `pytest tests/test_personas.py` +
`tests/test_text_hub.py` and the runnable demo
`scripts/demo_text_hub_chat.py` (multi-turn recall, clear-on-switch, image
guard, and a shortened-window idle unload). Real-weight checks (persona
behaviour, real vision, real recall, real VRAM idle-unload) are deferred to
Phase 8 — see `docs/DEFERRED_VERIFICATION.md` rows DV-040…DV-043.

### KB grounding with automatic fallback (Task 1.3)

- **`kb_client.py`** — the one grounding entry point every Text Hub feature
  calls: `ground(query, budget_tokens) -> GroundingResult`. It queries the
  shared Knowledge Base (§8), keeps hits at/above a relevance threshold
  (`config.TEXT_HUB_KB_MIN_SCORE`), and assembles a **bounded context
  block** — retrieved text chunks tagged with their **source names** (+ a
  page/timecode locator), and for image/keyframe/PDF-page hits the **actual
  original files** (via `kb.resolve_media`, read into `data:` URLs) so the
  VLM answers grounded on the real pixels. It returns **source metadata**
  for the UI's "grounded on: X" chips. When the KB is empty, or nothing
  clears the threshold, it returns an **empty grounding** and the caller
  answers **model-only with zero user-visible difference** — the automatic
  fallback. There is **no toggle**: grounding is always attempted.
- **Wired into `/api/text_hub/chat`**: every user message is grounded before
  generation. `GroundingResult.apply_to_messages()` folds the context block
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
chat-route integration and the no-toggle UI contract) and the runnable demo
`scripts/demo_kb_grounding.py` (both paths on the same question). Real-weight
checks (semantic retrieval, the wrong→right grounded answer, the real
grounded image answer, threshold tuning) are deferred to Phase 8 — see
`docs/DEFERRED_VERIFICATION.md` rows DV-044…DV-047.

### Essay Writer (Task 1.5)

- **`writers.py`** — the essay engine `POST /api/text_hub/essay` calls into
  (the essay half; Novel + the long-book pipeline are Task 1.6's
  `longform.py`). The pipeline, per `01_PROJECT_DESIGN.md` §3.2/§3.3:
  1. **Outline** — the VLM drafts a title + one-sentence thesis + ordered
     section plan (Introduction first, Conclusion last) as a compact JSON
     object, **grounded** on the KB via `kb_client.ground()`. The JSON is
     parsed; when it can't be (a chatty model, or the sandbox mock which emits
     no JSON) a **deterministic structural outline** is built from the essay
     type's heading pool, sized to the target length — so the pipeline always
     makes progress. (Only real-model outline *quality* is deferred; the
     mechanism runs for real here.)
  2. **Sections** — each section is written in order with the full outline, the
     thesis, and short **rolling summaries** of the previously written sections
     in context, grounded on that section's own subtopic.
  3. **Assemble** — joined under the title with `##` headings, rendered as both
     Markdown (`.md`) and plain text (`.txt`) for the download button.
  A finished essay supports a **"revise section N: `<instruction>`"** follow-up
  (`revise_section`) that regenerates a SINGLE section against the same outline
  + the other sections' summaries + the instruction, reusing the resident VLM.
- **`jobs.py`** — the generic async-job machinery (reused by Novel in Task
  1.6). An essay is drafted section by section — too slow for one HTTP
  response — so `POST /essay` creates a **`Job`**, runs it in a background
  **worker thread** (`asyncio.create_task` doesn't keep running after a
  Starlette response returns; a thread does), and returns immediately. The
  `Job` lives in the ephemeral SessionStore, so it is **wiped on page exit**
  with everything else; `GET /job/{id}` polls its live per-section progress and
  final result, and cancellation is cooperative (a wiped job stops its worker
  at the next section boundary).
- **Model policy** — service-style: **load on submit**, **stay resident** so a
  revision reuses the loaded VLM, **unload on leaving the product / ~5-min
  idle** (`backend/idle_policy.py`; the job re-touches the window per section).

Verified by `pytest tests/test_writers.py` (59 tests: essay-type
normalization, budgeting, outline JSON-parse + fallback, per-section
generation with rolling summaries, assembly, revision, the `jobs.py`
lifecycle, and the routes — including a gated-mock test that deterministically
catches a section mid-write to prove **live** per-section progress) and the
runnable demo `scripts/demo_essay.py` (a ~1500-word essay grounded on **two**
KB documents with live progress, a single-section revision, and idle unload).
The frontend was drive-tested in a real browser (progress → result → grounded
chips → `.md`/`.txt` download → revise, no console errors). Real-weight checks
(real essay quality + length, the model's JSON outline, cross-section
coherence, a real revision rewrite, grounding steering, real VRAM) are deferred
to Phase 8 — see `docs/DEFERRED_VERIFICATION.md` rows DV-054…DV-059.

### Novel Writer + long-book pipeline (Task 1.6)

- **`longform.py`** — the long-book engine `POST /api/text_hub/novel` calls
  into (the novel sibling of `writers.py`'s essay engine), implementing the
  §3.3 "Long-book method" with the extra machinery a 200–300 page book needs:

  1. **StoryBible** (`StoryBible`) — characters, settings, timeline, style
     rules, and open plot threads, **generated from the premise** (VLM JSON →
     `parse_bible`, with a deterministic structural fallback) and **UPDATED
     after every chapter** (`update_after_chapter`: fold in new cast/settings,
     append a timeline event, resolve the threads scheduled for that chapter,
     bump a `revision` counter). Its `render(budget_tokens=…)` is the compact,
     **token-budgeted** canon block injected into *every* generation call.
  2. **Hierarchical generation** — premise → **book outline** (per-chapter
     dramatic arcs) → **per-chapter outline** (scene beats) → **scene prose**.
     Each level asks the VLM for compact JSON and falls back to a deterministic
     **structural planner** when the reply can't be parsed (the sandbox mock
     emits no JSON) — a real template planner that threads **one named cast**
     through every chapter, gives the book a setup→climax→resolution arc, and
     schedules plot threads to open early and resolve by the finale.
  3. **Rolling chapter summaries** — chapter *N*'s prompt carries the summaries
     of chapters 1..*N*−1 **plus the full text of chapter *N*−1's ending**
     (`_prev_tail_block`), so later chapters stay coherent without re-sending
     the whole draft. Summaries are a deterministic structural trim
     (`summarize_chapter`); a VLM-authored prose summary is a real-mode quality
     enhancement (deferred).
  4. **Draft retrieval** (`DraftIndex`) — the draft-so-far is indexed in a
     **session-local FAISS index** that **reuses the KB embedding utilities**
     (`retrieve.Retriever` + `build_embedder`) **but is a completely SEPARATE
     index** (its own dir under the session temp tree) — **never the shared
     Knowledge Base**. Each scene retrieves the most relevant earlier passages
     for continuity; the index is securely deleted with the session on exit.
  5. **Checkpointed async job** — reuses `jobs.py`. Chapters are written
     **incrementally**: after every finished chapter the job **republishes** its
     public result (`Job.checkpoint`), so a poll mid-run can read *and download*
     the draft-so-far. Progress shows chapter/scene; cancellation is cooperative
     (a wiped session stops the worker at the next boundary). The job survives
     within the server session but is **wiped on exit** — the UI carries a
     persistent "download the draft to keep it" warning.
  6. **Token budgeting** (`TokenAccountant`) — every call's estimated
     prompt+output tokens are **computed, logged, and checked against
     `VLM_CTX_SIZE`**; each injected block (bible / summaries / previous-chapter
     tail / retrieved passages) is packed to its own token budget so the prompt
     **never overflows**. The per-call records ride out on the result
     (`token_log` / `token_summary`), so "no context overflows" is an assertable
     fact. A `ContextBudgetError` guard refuses any would-be overflow up front.

- **The VALIDATION RUN** — the first deliverable is a **5-chapter novella** we
  check for structural consistency **before** trusting the long path (the
  `02_DEVELOPMENT_PLAN.md` risk-register row *"7B brain vs 14B text depth"*).
  `check_consistency()` gates it: a named cast; a timeline that advances one
  event per chapter, in order; **every plot thread resolved** (the central one
  at the finale); the bible updated once per chapter; no empty chapter.

- **Model policy** — service-style: **load on submit**, unload on leaving the
  product / ~5-min idle (`backend/idle_policy.py`; the job re-touches the window
  each chapter/scene).

#### Full-length run projection (200–300 pages)

`project_full_length()` projects the wall-clock from the run's real call
profile; the numbers below assume **~275 words/page** and the default
**1500 words/chapter** (override in the request). Up front the pipeline makes
**2 setup calls** (StoryBible + book outline); then **per chapter** it makes
**one chapter-outline call + one call per scene** (scenes/chapter ≈
`words_per_chapter / NOVEL_WORDS_PER_SCENE`, default **2** for a 1500-word
chapter → **3 calls/chapter**). The bible UPDATE after each chapter and the
rolling summary are **deterministic** (no VLM call). Every call stays far under
the 16 384-token context window (the validation run peaks at ~2.8k tokens — see
the token log), so a full book **never** approaches an overflow.

| Book size | Words (~275/pg) | Chapters @1500 w/ch | VLM calls* | Wall-clock @ ~20 s/call† |
|---|---|---|---|---|
| 200 pages | ~55,000 | ~37 | ~113 | ~38 min |
| 250 pages | ~68,750 | ~46 | ~140 | ~47 min |
| 300 pages | ~82,500 | ~55 | ~167 | ~56 min |

\* `2 + chapters × (scenes/chapter + 1)` calls (2 setup + per chapter: 1
chapter-outline + 1/scene; 2 scenes/chapter at 1500 words). † **`seconds_per_call`
is a placeholder for the real ~7B per-call generation time — a Phase-8
measurement (DV-066).** On the 16 GB card, a scene call generates ~1000–2600
output tokens; the real per-call seconds (and hence the real wall-clock — which
is why the job is checkpointed and downloadable mid-run) are measured in Phase
8. Fewer/longer chapters cut the call count (e.g. 2500 words/chapter → ~22–33
chapters for 200–300 pp).

Verified by `pytest tests/test_longform.py` (43 tests: spec/clamping, the
StoryBible generate/render-budget/update/parse, name mining, book + chapter
outline fallback and JSON-parse with off-canon dropping, the token-budget guard
+ a full-run "no overflows" assertion, rolling summaries, the **session-local
draft index isolated from the shared KB**, the end-to-end pipeline, the
**5-chapter validation-run consistency gate**, checkpointing, cancellation,
rendering/download, negative consistency cases, the full-length projection, KB
worldbuilding grounding, and the routes) and the runnable demo
`scripts/demo_novel.py` (the 5-chapter validation run with live chapter/scene
progress, the consistency report, the token-budget log, the evolving story
bible, draft-index isolation, the full-length projection, a `.md`/`.txt`
download, and the session wipe). Real-weight checks (real prose quality +
reading-level consistency, the model's JSON bible/outline path, real semantic
draft retrieval, real per-chapter wall-clock + the full 200–300 pp run, real
VRAM) are deferred to Phase 8 — see `docs/DEFERRED_VERIFICATION.md` rows
DV-060…DV-066.
