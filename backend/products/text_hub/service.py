"""service.py -- Text Hub API router: chat (Task 1.2) + translate (Task 1.4).

`01_PROJECT_DESIGN.md` §3 "Text Hub" (§3.2 "Chatbot", §3.4 "UX"): the
Text Hub page has four cards -- Chatbot, Translation, Novel Writer,
Essay Writer. This module is the router behind them, mounted in
`backend/main.py`. Opening the page loads no models (the lazy-load rule);
a model loads only inside a feature handler, on the first chat message /
input submission.

Task 1.2 -- the streamed **Chatbot** -- is now real:

    GET  /api/text_hub/personas       -- the fourteen selector personas
                                         (backend/products/text_hub/personas.py).
    POST /api/text_hub/chat/persona   -- select / unselect a persona. One
                                         persona at a time; none == general;
                                         SWITCHING CLEARS THE SESSION (each
                                         persona has its own system prompt --
                                         mixing histories confuses the model).
    POST /api/text_hub/chat           -- SSE token streaming (the Phase-0
                                         plumbing: vlm.sse_token_stream over a
                                         StreamingResponse). The first message
                                         lazy-loads the VLM through the Model
                                         Manager (chatbot policy, ~10-min idle
                                         unload) and answers session-aware
                                         (Phase-0 SessionStore: verbatim history
                                         + rolling summary). A user may drop
                                         image(s) into a message -- they pass
                                         through the VLM memory guard (Qwen2.5-VL
                                         is a vision model).

Task 1.4 -- service-style **Translation** -- is now real too:

    POST /api/text_hub/translate  -- {text, source_lang (auto ok),
                                      target_lang, register (formal/informal,
                                      optional)} -> the finished translation,
                                      non-streamed. Loads the VLM on submit
                                      (service policy: unload on leaving the
                                      product / ~5-min idle --
                                      backend/idle_policy.py). The actual
                                      chunking / prompting / KB-grounded
                                      terminology / reassembly logic lives in
                                      `backend/products/text_hub/translate.py`
                                      -- this route only adds the lazy-load +
                                      idle-policy bookkeeping around it.

Novel Writer and Essay Writer stay Task-1.1 STUBS here -- real logic lands
in their own tasks without changing these request/response shapes:

    POST /api/text_hub/novel      -- Task 1.6 (longform pipeline).
    POST /api/text_hub/essay      -- Task 1.5 (outline -> sections).

The chat handler follows the reference chatbot-style feature handler
`backend/main.py::dev_chat` (Task 0.7/0.8): register the feature's style,
touch the idle policy, record the user turn into the ephemeral session,
assemble the persona system prompt + rolling summary + verbatim history,
lazy-load the VLM off the event loop, then stream the reply token-by-token
and record the assistant turn (rolling the summary) on completion.

Task 1.3 -- **Knowledge-Base grounding with automatic fallback** -- now
layers on top: EVERY user message is grounded before generation via
`kb_client.ground()` (01_PROJECT_DESIGN.md §3.2 "Knowledge-Base grounding
with fallback"). When the shared KB has relevant content the retrieved
chunks (and the actual image/keyframe originals) are folded into the prompt
and the source attributions ride out ahead of the reply as an SSE
`{"sources": [...]}` prelude event (the UI's "grounded on: X" chips); when
the KB is empty or nothing clears the relevance threshold the grounding is
an empty no-op and the answer is model-only, with ZERO user-visible
difference. There is no toggle anywhere -- grounding is always attempted.
"""

from __future__ import annotations

import asyncio
import logging
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from backend import config, idle_policy, model_manager, session, vlm
from backend.products.text_hub import kb_client, personas
from backend.products.text_hub import translate as translate_engine

log = logging.getLogger("offline_ai.text_hub")

router = APIRouter(prefix="/api/text_hub", tags=["text_hub"])

# The Text Hub product id (the Model Manager / idle policy / session key)
# and the chatbot feature name it registers under. Both match the
# reference wiring in backend/main.py and demo_idle_policy.py.
PRODUCT_ID = "text_hub"
CHAT_FEATURE = "chat"

# The session-results key that remembers which persona the chat session is
# currently in. Stored in the ephemeral SessionStore (memory only), so it
# is wiped on page exit exactly like the chat turns -- a fresh session is
# always general. Kept in the session (not a module global) so it clears
# with the history on a wipe and never leaks across a restart.
_ACTIVE_PERSONA_KEY = "text_hub_active_persona"

# SSE response headers -- keep proxies/browsers from buffering the live
# token stream (mirrors backend/main.py's SSE_HEADERS; defined locally to
# avoid importing main.py, which imports this module).
_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
}

# image/<fmt> -> temp-upload file extension for a dropped chat image.
_MIME_EXT = {
    "image/jpeg": "jpg",
    "image/png": "png",
    "image/webp": "webp",
    "image/gif": "gif",
    "image/bmp": "bmp",
}


# ===========================================================================
# Chatbot (Task 1.2): personas + session-aware SSE streaming + image drop
# ===========================================================================


class PersonaInfo(BaseModel):
    """One selector chip: the wire `id`, a short `label`, and a one-line
    `description`. `GET /api/text_hub/personas` returns the fourteen."""

    id: str
    label: str
    description: str


class PersonaSelectRequest(BaseModel):
    """Select a persona (its id) or unselect (null / "general") -- one at a
    time. Either way the session is cleared."""

    persona: Optional[str] = None


class PersonaSelectResponse(BaseModel):
    persona: Optional[str]  # canonical id, or null for general
    label: str
    description: str
    cleared: bool  # was there any chat history to clear?
    turns_cleared: int
    message: str  # the "session cleared" affordance text for the UI


class ChatRequest(BaseModel):
    """A chat turn. `message` is the user's text (may be empty when
    `images` are attached -- "describe this"). `persona` is the currently
    selected persona id (null == general); if it differs from the session's
    active persona the session is cleared FIRST, so histories never mix.
    `images` are base64 `data:` image URLs the user dropped into the chat
    (the browser's FileReader.readAsDataURL output) -- passed through the
    VLM memory guard before the vision model sees them."""

    message: str = ""
    persona: Optional[str] = None
    images: Optional[List[str]] = None


def _get_active_persona(store: session.SessionStore) -> Optional[str]:
    return store.get_result(PRODUCT_ID, _ACTIVE_PERSONA_KEY, None)


def _set_active_persona(store: session.SessionStore, persona: Optional[str]) -> None:
    store.record_result(PRODUCT_ID, _ACTIVE_PERSONA_KEY, persona)


def _clear_session(store: session.SessionStore) -> int:
    """Clear the chat session (verbatim turns, rolling summary, transient
    results, and any securely-deleted dropped images) and return how many
    turns were dropped. The VLM stays resident -- switching persona resets
    the conversation, it does not leave the product."""
    stats = store.wipe(PRODUCT_ID)
    return int(stats.get("turns", 0))


def _normalize_persona_or_404(persona: Optional[str]) -> Optional[str]:
    try:
        return personas.normalize_persona(persona)
    except personas.UnknownPersonaError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _save_chat_images(store: session.SessionStore, image_urls: List[str]) -> None:
    """Persist dropped chat images into the session's temp-uploads folder --
    the one on-disk foothold, securely deleted on wipe / page exit
    (backend/session.py). Best-effort: the image still reaches the VLM via
    its in-memory data URL, so a temp-save hiccup never fails the chat."""
    for i, url in enumerate(image_urls):
        try:
            data, mime = vlm.data_url_to_image_bytes(url)
            ext = _MIME_EXT.get(mime.lower(), "img")
            store.save_upload(PRODUCT_ID, f"chat_image_{i}.{ext}", data)
        except Exception:  # noqa: BLE001 -- persistence is best-effort
            log.debug("text_hub: could not persist a dropped chat image", exc_info=True)


@router.get("/personas", response_model=List[PersonaInfo])
def get_personas() -> List[PersonaInfo]:
    """The fourteen selector personas (general is the default, not a chip).
    Pure data -- loads no model (the lazy-load rule)."""
    return [
        PersonaInfo(id=p.id, label=p.label, description=p.description)
        for p in personas.list_personas()
    ]


@router.post("/chat/persona", response_model=PersonaSelectResponse)
def select_persona(payload: PersonaSelectRequest) -> PersonaSelectResponse:
    """Select or unselect a persona. One persona at a time; null/general
    means general mode. EITHER WAY the chat session is cleared (server side:
    turns, summary, dropped images) so the two personas' histories never
    mix -- the frontend clears the visible chat and shows a "session
    cleared" affordance in step. Loads no model; the VLM (if resident from
    an earlier message) stays loaded for the next message."""
    persona_id = _normalize_persona_or_404(payload.persona)
    store = session.get_store()
    turns_cleared = _clear_session(store)
    _set_active_persona(store, persona_id)

    resolved = personas.get_persona(persona_id)
    if persona_id is None:
        message = "Session cleared -- back to General mode."
    else:
        message = f"Session cleared -- now chatting with {resolved.label}."
    log.info(
        "text_hub: persona -> %s (cleared %d turn(s))",
        persona_id or "general", turns_cleared,
    )
    return PersonaSelectResponse(
        persona=persona_id,
        label=resolved.label,
        description=resolved.description,
        cleared=turns_cleared > 0,
        turns_cleared=turns_cleared,
        message=message,
    )


@router.post("/chat")
async def chat(payload: ChatRequest, request: Request) -> StreamingResponse:
    """Stream a session-aware, persona-framed chat reply token-by-token
    over SSE (the Phase-0 `vlm.sse_token_stream` plumbing).

    Rules enforced here (01_PROJECT_DESIGN.md §3.2 "Chatbot"):
      - one persona at a time; null/general == general;
      - if the message's persona differs from the session's active persona,
        the session is CLEARED before this turn (defensive -- the UI clears
        via /chat/persona, but the invariant holds regardless of the client);
      - the first message lazy-loads the VLM (chatbot policy, ~10-min idle
        unload); the reply is grounded on the verbatim history + rolling
        summary; dropped images pass through the VLM memory guard.
    """
    persona_id = _normalize_persona_or_404(payload.persona)
    user_message = payload.message.strip()
    images_in = [u for u in (payload.images or []) if u and u.strip()]

    if not user_message and not images_in:
        raise HTTPException(
            status_code=422, detail="message must not be empty (or attach an image)"
        )

    # Cap images per prompt up front (the memory guard would also refuse,
    # but doing it here returns a clean 422 before the SSE stream opens).
    if len(images_in) > config.VLM_MAX_IMAGES_PER_PROMPT:
        raise HTTPException(
            status_code=422,
            detail=(
                f"too many images: {len(images_in)} attached, but the 16GB VRAM "
                f"budget caps a prompt at {config.VLM_MAX_IMAGES_PER_PROMPT} "
                f"image(s)"
            ),
        )

    # The text the VLM sees for this turn, and the text stored in history
    # (which notes an image was discussed without keeping the pixels).
    effective_text = user_message or "Please describe the attached image(s)."
    if images_in and user_message:
        history_text = f"{user_message}\n[attached {len(images_in)} image(s)]"
    elif images_in:
        history_text = f"[attached {len(images_in)} image(s)]"
    else:
        history_text = user_message

    # Build the current turn's multimodal message and run the memory guard
    # as a PRE-FLIGHT so a malformed / oversized image is a clean 422 before
    # any session state is mutated or the stream opens (the guard re-runs
    # for real inside chat_stream; within-limit images pass through).
    current_message: Optional[dict] = None
    if images_in:
        current_message = vlm.make_image_message(effective_text, *images_in)
        try:
            vlm.apply_memory_guard(
                [current_message], max_images=config.VLM_MAX_IMAGES_PER_PROMPT
            )
        except vlm.MemoryGuardError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    store = session.get_store()

    # Clear-on-switch: mixing two personas' histories confuses the model, so
    # if this message's persona differs from the session's active persona,
    # wipe first. (The UI clears via /chat/persona; this keeps the invariant
    # even for a client that skipped it.)
    if persona_id != _get_active_persona(store):
        cleared = _clear_session(store)
        _set_active_persona(store, persona_id)
        if cleared:
            log.info(
                "text_hub: persona changed mid-chat -> %s; cleared %d turn(s)",
                persona_id or "general", cleared,
            )

    # Chatbot-style lazy-load bookkeeping (Task 0.5 pattern).
    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, CHAT_FEATURE, idle_policy.STYLE_CHATBOT)
    policy.touch(PRODUCT_ID, feature=CHAT_FEATURE)

    # Persist dropped images into the session temp folder (wiped on exit /
    # persona switch) -- off the event loop; the guard already validated them.
    if images_in:
        await asyncio.to_thread(_save_chat_images, store, images_in)

    # Record the user turn, then assemble the prompt: persona system prompt
    # + rolling summary + verbatim history (all in memory). Swap the newest
    # turn for the multimodal message so this turn's images reach the VLM.
    store.add_turn(PRODUCT_ID, "user", history_text)
    system_prompt = personas.system_prompt_for(persona_id)
    messages = store.build_chat_messages(PRODUCT_ID, system=system_prompt)
    if current_message is not None:
        messages[-1] = current_message

    # KB grounding with automatic fallback (Task 1.3): ground THIS message on
    # the shared Knowledge Base before generating. Runs off the event loop
    # (bge-m3 retrieval + reading original media off disk). Any KB images are
    # capped to the guard budget REMAINING after the user's dropped images so
    # a grounded prompt never busts the 16GB per-prompt image cap. An empty /
    # irrelevant KB yields an empty grounding -> the prompt is unchanged and
    # the answer is model-only (zero user-visible difference). Grounding never
    # breaks the chat: kb_client.ground() swallows its own errors into the
    # model-only fallback.
    grounding = await asyncio.to_thread(
        kb_client.ground,
        user_message,
        config.TEXT_HUB_KB_GROUNDING_BUDGET_TOKENS,
        max_images=config.VLM_MAX_IMAGES_PER_PROMPT - len(images_in),
    )
    messages = grounding.apply_to_messages(messages)
    prelude = [{"sources": grounding.source_payload}] if grounding.grounded else None
    if grounding.grounded:
        log.info(
            "text_hub: grounded this message on %s", ", ".join(grounding.source_names())
        )

    # Lazy-load the VLM through the Model Manager off the event loop (a real
    # llama-server spawn blocks for tens of seconds). A load failure surfaces
    # as a clean HTTP error HERE, before the event-stream opens.
    manager = model_manager.get_manager()
    try:
        await asyncio.to_thread(manager.acquire, PRODUCT_ID, ["vlm"])
    except vlm.VLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    async def record_reply(reply: str) -> None:
        # Only on a genuinely finished reply (not a mid-stream disconnect):
        # store the assistant turn, then roll the summary if over threshold.
        store.add_turn(PRODUCT_ID, "assistant", reply)
        await session.maybe_roll_summary(PRODUCT_ID)

    stream = vlm.sse_token_stream(
        vlm.get_client(),
        messages,
        is_disconnected=request.is_disconnected,
        on_complete=record_reply,
        prelude=prelude,
        label=PRODUCT_ID,
    )
    return StreamingResponse(
        stream, media_type="text/event-stream", headers=_SSE_HEADERS
    )


# ===========================================================================
# Translation (Task 1.4): chunk -> ground -> translate -> reassemble
# ===========================================================================
# The request/response models and all translation logic (language
# normalization, paragraph chunking, prompting, per-chunk KB grounding for
# terminology, reassembly) live in `translate.py` -- this route only adds
# the service-style Model-Manager lazy-load + idle-policy bookkeeping every
# other feature handler in this product follows.

TRANSLATE_FEATURE = "translate"


@router.post("/translate", response_model=translate_engine.TranslateResponse)
async def translate(
    payload: translate_engine.TranslateRequest,
) -> translate_engine.TranslateResponse:
    """Service-style translation: validate, lazy-load the VLM (service
    policy: load on submit, unload on leaving the product / ~5-min idle --
    `backend/idle_policy.py`), then run `translate.py`'s pipeline. Returns
    the finished translation in one response (service-style features do not
    stream)."""
    if not payload.text.strip():
        raise HTTPException(status_code=422, detail="text must not be empty")
    try:
        translate_engine.normalize_language(payload.target_lang)
        translate_engine.normalize_source_language(payload.source_lang)
        translate_engine.normalize_register(payload.formality)
    except (
        translate_engine.UnknownLanguageError,
        translate_engine.UnknownRegisterError,
    ) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, TRANSLATE_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=TRANSLATE_FEATURE)

    manager = model_manager.get_manager()
    try:
        await asyncio.to_thread(manager.acquire, PRODUCT_ID, ["vlm"])
    except vlm.VLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    def _keep_idle_window_alive(done: int, total: int) -> None:
        # A long, many-chunk document (a book) can take longer to translate
        # than the ~5-min service idle window -- re-touch after every chunk
        # so the sweeper never unloads the VLM out from under an in-flight
        # translation (idle_policy.touch() is a cheap, lock-only call; safe
        # to call synchronously from this async loop).
        policy.touch(PRODUCT_ID, feature=TRANSLATE_FEATURE)

    result = await translate_engine.translate(
        payload.text,
        source_lang=payload.source_lang,
        target_lang=payload.target_lang,
        register=payload.formality,
        on_chunk_done=_keep_idle_window_alive,
    )
    return translate_engine.TranslateResponse(
        translated_text=result.translated_text,
        source_lang=result.source_lang,
        target_lang=result.target_lang,
        sources=result.source_payload,
    )


# ===========================================================================
# Novel Writer (Task 1.6 replaces this stub with the longform pipeline)
# ===========================================================================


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


# ===========================================================================
# Essay Writer (Task 1.5 replaces this stub with outline -> sections)
# ===========================================================================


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
