# Phase 1 — Text Hub

> All text work through the single VLM brain, grounded on the shared Knowledge Base: streamed **Chatbot** with personas, plus service-style **Translation**, **Novel Writer**, and **Essay Writer** (including the 200–300 page book pipeline).
>
> Reference: `01_PROJECT_DESIGN.md` §3 "Text Hub"; `02_DEVELOPMENT_PLAN.md` "Phase 1".

> **Scope note (2026-12-08, owner decision):** only the Chatbot and the Essay Writer ground on the Knowledge Base, and only with their "Use Knowledge Base" switch on (off by default); Translation and the Novel Writer never use it. The same change added file attachments (Chatbot, Essay Writer) and the Artist and Musician personas (16 in all). Current behaviour: `backend/products/text_hub/README.md`. The tasks below are kept as the record of what was built.

> **⚠️ Claude Code on web / sandbox development.** Phases 0–7 are built entirely in Claude Code on web — **no GPU, no model weights, no runnable engines** until the end of the project. Apply `01_SANDBOX_WORKFLOW.md` to every task below: paste its Prompt Addendum with each prompt, build against the mock engine layer, satisfy the sandbox-tier "Done when" items, and move every GPU/model-dependent check into `docs/DEFERRED_VERIFICATION.md`. Where a prompt says "run on the GPU machine and paste the output," read it as: *write the script now, defer the run to Phase 8 (hardware bring-up).* The per-phase offline-verification task still writes its script/checklist — execution happens in Phase 8.

**Objective:** the Text Hub tile opens a page with four cards (Chatbot / Translation / Novel Writer / Essay Writer). Chat streams token-by-token with persona switching; the three services return finished text. Every feature grounds on the KB when it has content and answers model-only when empty.

**Prerequisites:** Phase 0 complete (VLM serving, SSE streaming, sessions, KB query, Model Manager policies).

**VRAM budget:** ~7–12GB (VLM + vision activation; bge-m3/whisper on CPU).

---

## Task 1.1 — Text Hub page + routing shell
**What:** `frontend/pages/text_hub.html` with the four cards and per-feature views; `backend/products/text_hub/service.py` routing chat vs service endpoints (stubs).
**Files:** `frontend/pages/text_hub.html`, `frontend/js/text_hub.js`, `backend/products/text_hub/service.py`.
**Model · Effort:** Claude Sonnet 5 · `medium`
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §3 (Text Hub), especially §3.4 UX. Build the Text Hub shell: `frontend/pages/text_hub.html` showing four cards — Chatbot, Translation, Novel Writer, Essay Writer — each opening its own view within the page (chat layout for Chatbot; form + result layout for the other three). Create `backend/products/text_hub/service.py` as a FastAPI router with stub endpoints: `POST /api/text_hub/chat` (will stream), `POST /api/text_hub/translate`, `POST /api/text_hub/novel`, `POST /api/text_hub/essay`, mounted in `main.py`. Opening the page must load no models (lazy-load rule). Include the resource meter; wire the page-exit session wipe from Phase 0. Plain HTML/CSS/JS, no CDN.
**Done when:** page renders with four working views; VRAM meter stays flat on open; stubs respond.

## Task 1.2 — Chatbot with personas + session-aware streaming ⭐
**What:** the streamed chatbot: general mode by default; persona selector (one at a time; none = general; unselect → general; **switching personas clears the session**); all 14 personas from the design doc in `personas.py`; session history + rolling summary from Phase 0; first message lazy-loads the VLM; ~10 min idle unload.
**Files:** `backend/products/text_hub/{service.py, personas.py}`, chat UI in `text_hub.js`.
**Model · Effort:** Claude Opus 4.8 · `xhigh`
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §3.2 "Chatbot" and §3.4. Implement the Text Hub chatbot: (1) `personas.py` — system prompts for all 14 personas (software engineer, architectural consultant, history, cooking, movie, politics, sports, finance, economy, health, MathGPT, virtual CEO assistant, idea-generator, HR expert) plus the general default; write each prompt to be genuinely useful, 5–10 lines, with a consistent format; (2) `POST /api/text_hub/chat` — SSE streaming via the Phase-0 plumbing; lazy-loads the VLM through the Model Manager on the first message (chatbot policy, 10-min idle unload); uses the Phase-0 SessionStore with rolling summary for session-aware answers; (3) persona rules exactly as specified: one persona at a time; selecting or unselecting a persona CLEARS the chat session (server and UI) because mixing histories confuses the model; none selected = general; (4) frontend: persona selector chips above the chat, streaming bubbles, a visible "session cleared" affordance on persona switch; (5) users can drop an image into the chat — pass it through the VLM memory guard (this is a vision model). Demonstrate: a multi-turn conversation where turn 3 references turn 1, then a persona switch that provably clears history.
**Done when:** streaming chat works with all personas; the session-recall and clear-on-switch behaviors are demonstrated; idle unload fires (shortened timer in a test).

## Task 1.3 — KB grounding with automatic fallback ⭐
**What:** `kb_client.py` — the grounding layer every Text Hub feature calls: query the shared KB; if it returns hits, build a grounded prompt (retrieved chunks + original images via `resolve_media`) with source attributions; if the KB is empty or has no relevant hits, silently fall back to model-only. No user toggle.
**Files:** `backend/products/text_hub/kb_client.py`, integration into the chat path.
**Model · Effort:** Claude Opus 4.8 · `xhigh`
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §3.2 "Knowledge-Base grounding with fallback" and §8.2 "Query". Implement `backend/products/text_hub/kb_client.py`: `ground(query, budget_tokens) -> GroundingResult` that (1) calls the shared KB `query()`; (2) applies a relevance threshold — below it, or on an empty KB, returns an empty grounding so the caller proceeds model-only with zero user-visible difference; (3) above it, assembles a context block: text chunks with source names, and for image/keyframe hits, the actual image files (via `resolve_media`) to attach to the VLM prompt within the memory guard limits; (4) returns source metadata so the UI can show small "grounded on: X" chips. Integrate into the chat flow from Task 1.2: every user message is grounded before generation. Add pytest with a fake KB covering: empty KB → model-only; relevant hits → context included; image hit → media attached. Run the tests, then demonstrate live: ask a question answered wrongly model-only, add the correcting document to the KB, ask again and show the grounded, attributed answer.
**Done when:** tests pass; the live demo shows both paths; no toggle exists anywhere in the UI.

## Task 1.4 — Translation service
**What:** service-style translation across the supported languages (English, Spanish, French, German, Russian, Chinese, Japanese): submit text + target language → finished translation; loads on submit; 5-min idle unload.
**Files:** `backend/products/text_hub/translate.py`, translate view wiring.
**Model · Effort:** Claude Sonnet 5 · `medium` **[parallel-ok after 1.1]**
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §3.2 "Service-style" and the language list in §7.2 (Language Teacher's seven languages: English, Spanish, French, German, Russian, Chinese, Japanese). Implement `backend/products/text_hub/translate.py`: `POST /api/text_hub/translate` taking `{text, source_lang (auto ok), target_lang, register (formal/informal, optional)}`, lazy-loading the VLM via the Model Manager (service policy), prompting Qwen2.5-VL for a faithful translation (translation only in the output — no commentary), and returning the finished text non-streamed. Chunk long inputs at paragraph boundaries and reassemble so book-length text works. KB grounding applies via `kb_client.ground()` for terminology (e.g. a user-provided glossary document). Wire the frontend view: source textarea, language selectors, result pane with a copy button. Demonstrate a round-trip EN→DE→EN on a test paragraph.
**Done when:** all seven languages translate; a 5k-word input completes via chunking; glossary-in-KB visibly steers terminology.

## Task 1.5 — Essay Writer
**What:** service-style essay generation: topic + type + length + tone → outline → sections → assembled essay, grounded on the KB; progress shown per section.
**Files:** `backend/products/text_hub/writers.py` (essay part), essay view.
**Model · Effort:** Claude Opus 4.8 · `high`
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §3.2 and §3.3. Implement the Essay Writer in `backend/products/text_hub/writers.py`: `POST /api/text_hub/essay` taking `{topic, essay_type (argumentative/expository/etc.), target_words, tone, extra_instructions}`. Pipeline: (1) generate an outline (thesis + section plan) with the VLM, grounded via `kb_client`; (2) generate each section with the outline + previously written sections' summaries in context; (3) assemble with title and headings. Run as an async job with progress polled by the frontend (`GET /api/text_hub/job/{id}`) showing which section is being written; final result rendered with a download-as-.txt/.md button. Service-style model policy (load on submit, stay resident for refinement, 5-min idle unload). Support a "revise section N: <instruction>" follow-up that regenerates only that section. Demonstrate a ~1500-word essay grounded on two KB documents.
**Done when:** essays generate with live per-section progress; revision of a single section works; grounding sources are listed.

## Task 1.6 — Novel Writer + long-book pipeline (200–300 pages) ⭐
**What:** `longform.py` — the long-form method from the design doc: premise → outline → chapter outlines → scene beats → prose, with a **story bible** injected every call, **rolling chapter summaries**, and **retrieval over the draft so far** for consistency. Novel Writer endpoint + progress UI on top. Validate on a short book first (risk-register item: 7B depth).
**Files:** `backend/products/text_hub/{longform.py, writers.py}`, novel view.
**Model · Effort:** Claude Opus 4.8 · `xhigh` — **escalation candidate: Fable 5** for designing the consistency machinery if quality on the short-book validation disappoints.
**Prompt:**
> Read `01_PROJECT_DESIGN.md` §3.2 "Novel Writer", §3.3 "Long-book method", and the risk-register row "7B brain vs 14B text depth" in `02_DEVELOPMENT_PLAN.md`. Implement `backend/products/text_hub/longform.py`: (1) a `StoryBible` structure (characters, settings, timeline, style rules, open plot threads) generated from the premise and UPDATED after every chapter; injected into every generation call; (2) hierarchical generation: premise → book outline → per-chapter outlines → scene beats → scene prose; (3) rolling chapter summaries kept in memory so chapter N sees summaries of 1..N-1 plus full text of N-1's ending; (4) draft retrieval: index the draft-so-far in a session-local FAISS index (reuse the KB embedding utilities but a SEPARATE index — never the shared KB) and retrieve relevant earlier passages per scene for continuity; (5) checkpointed async job: chapters write incrementally, progress shows chapter/scene, the job survives within the server session (but is wiped on exit like everything else — warn the user in the UI to download the draft); (6) `POST /api/text_hub/novel` with `{premise, genre, target_chapters, words_per_chapter, style_notes}` and a download-as-md/txt of the full draft. First deliverable is a VALIDATION RUN: a 5-chapter novella; we check character/plot consistency before trusting the 200–300-page path. Keep every generation call within the VLM's context budget — compute and log token usage per call.
**Done when:** the 5-chapter validation reads consistently (names, timeline, threads resolve); token logs show no context overflows; a full-length run is projected (chapters × time) and documented in the module README.

## Task 1.7 — Phase 1 offline verification
**What:** phase-closing checklist + script, network disconnected — including a KB-grounded answer with the network down.
**Model · Effort:** Claude Sonnet 5 · `medium`
**Prompt:**
> Read `02_DEVELOPMENT_PLAN.md` "Phase 1 → Offline verify" and "Definition of Done". Write `docs/VERIFY_PHASE1.md` + `scripts/verify_phase1.py`: with the network physically disconnected — chatbot streams and recalls within a session; each persona responds in character; persona switch clears the session; translation works for all seven languages (spot-check 3); essay and a 2-chapter novel generate; a KB-grounded answer works offline; VRAM never exceeds 16GB during any of the above (poll `/api/resources` during runs and record the peak); idle unloads fire; Release VRAM returns to baseline; session wipe on exit leaves nothing on disk.
**Done when:** all items pass on the production machine offline; peak VRAM recorded in the doc.

---

## Phase exit criteria
- Tasks 1.1–1.7 done; verification green offline; tagged `phase-1-complete`.
- Known trade-off logged: 7B reasoning depth on long books (accepted per design).
