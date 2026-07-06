"""service.py -- Text Hub API router: routing shell (Task 1.1).

`01_PROJECT_DESIGN.md` §3 "Text Hub", especially §3.4 "UX / User Journey":
the Text Hub page shows four cards -- Chatbot, Translation, Novel Writer,
Essay Writer -- and opening the page must load no models (the lazy-load
rule from "When models load and unload"). This module is the routing
shell those four cards talk to: one `APIRouter` with a stub endpoint per
card, mounted in `backend/main.py`.

Every endpoint here is a STUB: it validates its input and echoes a
deterministic placeholder with NO Model Manager / session / Knowledge
Base involvement, so neither opening the page nor submitting one of its
forms loads anything (confirmed by `tests/test_text_hub.py`). Real logic
replaces each stub in its own later task, without changing the request/
response shapes fixed here (so the frontend built against them today
keeps working):

    POST /api/text_hub/chat       -- Task 1.2 (personas, session-aware
                                      history, SSE token streaming, lazy
                                      VLM load on the first message).
                                      "(will stream)": this route stays a
                                      plain JSON response until then.
    POST /api/text_hub/translate  -- Task 1.4 (real VLM translation,
                                      paragraph chunking for long inputs,
                                      KB glossary grounding).
    POST /api/text_hub/novel      -- Task 1.6 (the longform story-bible +
                                      rolling-summary + draft-retrieval
                                      pipeline, as an async job).
    POST /api/text_hub/essay      -- Task 1.5 (outline -> per-section
                                      generation, as an async job with
                                      progress).

KB grounding (Task 1.3's `kb_client.ground()`) and the Model Manager
lazy-load pattern (`idle_policy.register_feature/touch` +
`model_manager.acquire`, per `backend/main.py`'s `/api/dev/chat` /
`/api/dev/submit` reference handlers) are deliberately NOT wired in
here -- each is the explicit deliverable of a later task, and wiring them
early would just be redone.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

router = APIRouter(prefix="/api/text_hub", tags=["text_hub"])


# ---------------------------------------------------------------------------
# Chatbot (Task 1.2 replaces this with personas + session + SSE streaming)
# ---------------------------------------------------------------------------


class ChatRequest(BaseModel):
    message: str
    persona: Optional[str] = None


class ChatResponse(BaseModel):
    reply: str
    persona: Optional[str] = None


@router.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    if not payload.message.strip():
        raise HTTPException(status_code=422, detail="message must not be empty")
    persona_note = (
        f" (persona: {payload.persona})" if payload.persona else " (general mode)"
    )
    return ChatResponse(
        reply=(
            f"[stub] Text Hub chat is routing-only for now{persona_note}. "
            f"You said: '{payload.message.strip()}'. Persona switching, "
            f"session-aware history, and live token streaming land in "
            f"Task 1.2."
        ),
        persona=payload.persona,
    )


# ---------------------------------------------------------------------------
# Translation (Task 1.4 replaces this with real VLM translation)
# ---------------------------------------------------------------------------


class TranslateRequest(BaseModel):
    """Field names mirror the exact shape from `PHASE_1_TEXT_HUB.md` Task
    1.4: `{text, source_lang (auto ok), target_lang, register (formal/
    informal, optional)}`. The Python attribute is `formality` --
    `register` collides with an `ABCMeta`-inherited classmethod of the
    same name on every pydantic model class, which triggers a shadow
    warning -- but the JSON wire field stays exactly `register` via
    `alias`, so callers (and Task 1.4) see the field name the design doc
    specifies.
    """

    model_config = ConfigDict(populate_by_name=True)

    text: str
    source_lang: str = "auto"
    target_lang: str
    formality: Optional[str] = Field(default=None, alias="register")


class TranslateResponse(BaseModel):
    translated_text: str
    source_lang: str
    target_lang: str


@router.post("/translate", response_model=TranslateResponse)
def translate(payload: TranslateRequest) -> TranslateResponse:
    if not payload.text.strip():
        raise HTTPException(status_code=422, detail="text must not be empty")
    if not payload.target_lang.strip():
        raise HTTPException(status_code=422, detail="target_lang must not be empty")
    return TranslateResponse(
        translated_text=(
            f"[stub] {payload.source_lang} -> {payload.target_lang} translation "
            f"is routing-only for now. Original text: "
            f"'{payload.text.strip()}'. Real translation lands in Task 1.4."
        ),
        source_lang=payload.source_lang,
        target_lang=payload.target_lang,
    )


# ---------------------------------------------------------------------------
# Novel Writer (Task 1.6 replaces this with the longform pipeline)
# ---------------------------------------------------------------------------


class NovelRequest(BaseModel):
    premise: str
    genre: Optional[str] = None
    target_chapters: Optional[int] = None
    words_per_chapter: Optional[int] = None
    style_notes: Optional[str] = None


class NovelResponse(BaseModel):
    draft: str


@router.post("/novel", response_model=NovelResponse)
def novel(payload: NovelRequest) -> NovelResponse:
    if not payload.premise.strip():
        raise HTTPException(status_code=422, detail="premise must not be empty")
    return NovelResponse(
        draft=(
            f"[stub] Novel Writer is routing-only for now. Premise: "
            f"'{payload.premise.strip()}'. The story-bible + rolling-"
            f"summary + chapter pipeline lands in Task 1.6."
        )
    )


# ---------------------------------------------------------------------------
# Essay Writer (Task 1.5 replaces this with the outline -> sections pipeline)
# ---------------------------------------------------------------------------


class EssayRequest(BaseModel):
    topic: str
    essay_type: Optional[str] = None
    target_words: Optional[int] = None
    tone: Optional[str] = None
    extra_instructions: Optional[str] = None


class EssayResponse(BaseModel):
    essay: str


@router.post("/essay", response_model=EssayResponse)
def essay(payload: EssayRequest) -> EssayResponse:
    if not payload.topic.strip():
        raise HTTPException(status_code=422, detail="topic must not be empty")
    return EssayResponse(
        essay=(
            f"[stub] Essay Writer is routing-only for now. Topic: "
            f"'{payload.topic.strip()}'. The outline -> per-section "
            f"pipeline lands in Task 1.5."
        )
    )
