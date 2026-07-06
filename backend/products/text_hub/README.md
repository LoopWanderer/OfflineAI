# Text Hub

All text work: chatbot personas (general + expert) plus service-style translation, novel writer, and essay writer, grounded in the shared Knowledge Base.

- **Design spec:** `01_PROJECT_DESIGN.md §3`
- **Built in:** `dev_phases/PHASE_1_TEXT_HUB.md`

## Status

**Task 1.1 (page + routing shell) is built.** `service.py` is an
`APIRouter` (mounted in `backend/main.py`) with one STUB endpoint per
card on `frontend/pages/text_hub.html` (+ `frontend/js/text_hub.js`):

| Route | Card | Real logic lands in |
|---|---|---|
| `POST /api/text_hub/chat` | Chatbot | Task 1.2 (personas, session-aware history, SSE streaming) |
| `POST /api/text_hub/translate` | Translation | Task 1.4 |
| `POST /api/text_hub/novel` | Novel Writer | Task 1.6 (longform pipeline) |
| `POST /api/text_hub/essay` | Essay Writer | Task 1.5 |

Every stub validates its input and echoes a deterministic placeholder --
no Model Manager, session, or Knowledge Base involvement -- so opening
the page and even submitting a form loads no models (the lazy-load rule
in `01_PROJECT_DESIGN.md` "When models load and unload"). The request/
response shapes are already the ones each later task's prompt specifies,
so the frontend built against them today does not need to change shape
later, only substance.

Not yet built: `personas.py`, `translate.py`, `writers.py`,
`kb_client.py`, `longform.py` (Tasks 1.2-1.6).
