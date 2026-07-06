# Text Hub

All text work: chatbot personas (general + expert) plus service-style translation, novel writer, and essay writer, grounded in the shared Knowledge Base.

- **Design spec:** `01_PROJECT_DESIGN.md §3`
- **Built in:** `dev_phases/PHASE_1_TEXT_HUB.md`

## Status

**Tasks 1.1 (page + routing shell), 1.2 (Chatbot), and 1.3 (KB grounding)
are built.** `service.py` is an `APIRouter` (mounted in `backend/main.py`)
behind the four cards on `frontend/pages/text_hub.html`
(+ `frontend/js/text_hub.js`):

| Route | Card | Status |
|---|---|---|
| `GET  /api/text_hub/personas` | Chatbot | **Task 1.2** — the fourteen selector personas |
| `POST /api/text_hub/chat/persona` | Chatbot | **Task 1.2** — select/unselect (clears the session) |
| `POST /api/text_hub/chat` | Chatbot | **Task 1.2** streaming + **Task 1.3** KB grounding |
| `POST /api/text_hub/translate` | Translation | Task 1.4 (stub) |
| `POST /api/text_hub/novel` | Novel Writer | Task 1.6 (stub) |
| `POST /api/text_hub/essay` | Essay Writer | Task 1.5 (stub) |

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

Not yet built: `translate.py`, `writers.py`, `longform.py` (Tasks 1.4–1.6).
