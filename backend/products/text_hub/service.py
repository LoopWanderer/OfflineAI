"""service.py -- Text Hub API router: chat (Task 1.2) + translate (Task 1.4).

`01_PROJECT_DESIGN.md` §3 "Text Hub" (§3.2 "Chatbot", §3.4 "UX"): the
Text Hub page has four cards -- Chatbot, Translation, Novel Writer,
Essay Writer. This module is the router behind them, mounted in
`backend/main.py`. Opening the page loads no models (the lazy-load rule);
a model loads only inside a feature handler, on the first chat message /
input submission.

Task 1.2 -- the streamed **Chatbot** -- is now real:

    GET  /api/text_hub/personas       -- the sixteen selector personas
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

    POST /api/text_hub/translate/start -- the same as a job, for the page (KI-190)
    POST /api/text_hub/translate  -- {text, source_lang (auto ok),
                                      target_lang, register (formal/informal,
                                      optional)} -> the finished translation,
                                      non-streamed. Loads the VLM on submit
                                      (service policy: unload on leaving the
                                      product / ~5-min idle --
                                      backend/idle_policy.py). The actual
                                      chunking / prompting / reassembly
                                      logic (no Knowledge Base) lives in
                                      `backend/products/text_hub/translate.py`
                                      -- this route only adds the lazy-load +
                                      idle-policy bookkeeping around it.

Task 1.5 -- service-style **Essay Writer** -- is now real too, and is the
first ASYNC-JOB feature (an essay is drafted section by section, too slow for
one HTTP round-trip):

    POST /api/text_hub/essay             -- {topic, essay_type, target_words,
                                            tone, extra_instructions, use_kb}.
                                            Loads the VLM on submit (service
                                            policy), creates a background job
                                            (outline -> per-section generation
                                            -> assembly; KB-grounded only when
                                            use_kb is on; the essay's attached
                                            files always used) and returns the
                                            job immediately.
    GET  /api/text_hub/job/{id}          -- poll a job's live progress (which
                                            section is being written) and, when
                                            complete, its assembled essay +
                                            grounding sources.
    POST /api/text_hub/essay/{id}/revise -- "revise section N: <instruction>":
                                            regenerate a SINGLE section, reusing
                                            the resident VLM (service-style:
                                            stay resident for refinement).

The essay ENGINE (essay types, outline, per-section generation with rolling
summaries, assembly, revision) lives in `writers.py`; the generic async-job
machinery in `jobs.py`; this router only adds the Model-Manager lazy-load, the
idle-policy bookkeeping, and the job/session wiring.

Task 1.6 -- the **Novel Writer** long-book pipeline -- is now real too, and is
the second ASYNC-JOB feature (a novel is drafted chapter by chapter with a
story bible, rolling summaries, and draft retrieval -- far too slow for one
HTTP round-trip, and CHECKPOINTED so a poll mid-run can read/download the
draft-so-far):

    POST /api/text_hub/novel  -- {premise, genre, target_chapters,
                                 words_per_chapter, style_notes}. Loads the VLM
                                 on submit (service policy), builds a
                                 SESSION-LOCAL draft FAISS index (never the
                                 shared KB), creates a checkpointed background
                                 job (bible -> book outline -> per-chapter
                                 {scene beats -> scene prose} -> bible update)
                                 and returns the job immediately. The frontend
                                 polls the SAME GET /job/{id} for chapter/scene
                                 progress and, when complete, the assembled
                                 draft (+ download-as-.md/.txt). The long-book
                                 ENGINE lives in `longform.py`.

The chat handler follows the reference chatbot-style feature handler
`backend/main.py::dev_chat` (Task 0.7/0.8): register the feature's style,
touch the idle policy, record the user turn into the ephemeral session,
assemble the persona system prompt + rolling summary + verbatim history,
lazy-load the VLM off the event loop, then stream the reply token-by-token
and record the assistant turn (rolling the summary) on completion.

Task 1.3 -- **Knowledge-Base grounding with automatic fallback** -- layers on
top, BEHIND A TOGGLE (owner decision, 2026-12-08). Only the Chatbot and the
Essay Writer may ground on the shared KB, and only when the request's `use_kb`
is on (the UI's "Use Knowledge Base" switch; off by default,
`config.TEXT_HUB_KB_DEFAULT_ON`). Translation and the Novel Writer never touch
the KB. With the toggle on, the user message is grounded via
`kb_client.ground()`: when the KB has relevant content the retrieved chunks
(and the actual image/keyframe originals) are folded into the prompt and the
source attributions ride out ahead of the reply as an SSE `{"sources": [...]}`
prelude event (the "grounded on: X" chips); an empty KB, or nothing above the
relevance floor, falls back to a model-only answer.

**Attached files** (2026-12-08): the Chatbot and the Essay Writer each hold a
session-only list of files the user attached straight into them
(`attachments.py`; `POST/GET /api/text_hub/attachments/{chat|essay}`,
`DELETE .../{id}`). Every chat turn / essay call gets an excerpt of them that
fits its token budget, independent of the KB toggle; the chat announces which
files it read with an `{"attachments": [...]}` prelude event.
"""

from __future__ import annotations

import asyncio
import logging
from typing import List, Optional

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from backend import config, idle_policy, model_manager, session, vlm
from backend.products.text_hub import attachments, jobs, kb_client, longform, personas
from backend.products.text_hub import translate as translate_engine
from backend.products.text_hub import writers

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
    `description`. `GET /api/text_hub/personas` returns the sixteen."""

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
    VLM memory guard before the vision model sees them. `use_kb` is the
    "Use Knowledge Base" switch (null -> `config.TEXT_HUB_KB_DEFAULT_ON`, off).
    Files attached to the chat (`/attachments/chat`) are always read."""

    message: str = ""
    persona: Optional[str] = None
    images: Optional[List[str]] = None
    use_kb: Optional[bool] = None


def _kb_switch(use_kb: Optional[bool]) -> bool:
    """The effective "Use Knowledge Base" switch for a request."""
    return config.TEXT_HUB_KB_DEFAULT_ON if use_kb is None else bool(use_kb)


def _get_active_persona(store: session.SessionStore) -> Optional[str]:
    return store.get_result(PRODUCT_ID, _ACTIVE_PERSONA_KEY, None)


def _set_active_persona(store: session.SessionStore, persona: Optional[str]) -> None:
    store.record_result(PRODUCT_ID, _ACTIVE_PERSONA_KEY, persona)


def _clear_session(store: session.SessionStore) -> int:
    """Clear the chat (verbatim turns + rolling summary) and return how many
    turns were dropped. The VLM stays resident -- switching persona resets
    the conversation, it does not leave the product. Essay/novel jobs, their
    drafts and other session files are NOT touched (KI-010): they live until
    the page-exit wipe, like any other Text Hub result."""
    return store.clear_chat(PRODUCT_ID)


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
    """The sixteen selector personas (general is the default, not a chip).
    Pure data -- loads no model (the lazy-load rule)."""
    return [
        PersonaInfo(id=p.id, label=p.label, description=p.description)
        for p in personas.list_personas()
    ]


@router.post("/chat/persona", response_model=PersonaSelectResponse)
def select_persona(payload: PersonaSelectRequest) -> PersonaSelectResponse:
    """Select or unselect a persona. One persona at a time; null/general
    means general mode. EITHER WAY the chat is cleared (server side: turns
    and rolling summary; essay/novel jobs are kept, KI-010) so the two
    personas' histories never mix -- the frontend clears the visible chat
    and shows a "session cleared" affordance in step. Loads no model; the VLM (if resident from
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
        summary; dropped images pass through the VLM memory guard;
      - the Knowledge Base is consulted ONLY when `use_kb` is on;
      - files attached to the chat are excerpted into this turn.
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

    # Persist dropped images into the session temp folder (wiped on page
    # exit; a persona switch leaves them, as it does jobs -- they are never
    # re-sent to the model) -- off the event loop; the guard validated them.
    if images_in:
        await asyncio.to_thread(_save_chat_images, store, images_in)

    # Record the user turn, then assemble the prompt: persona system prompt
    # + rolling summary + verbatim history (all in memory). Swap the newest
    # turn for the multimodal message so this turn's images reach the VLM.
    user_turn = store.add_turn(PRODUCT_ID, "user", history_text)
    system_prompt = personas.system_prompt_for(persona_id)
    messages = store.build_chat_messages(PRODUCT_ID, system=system_prompt)
    if current_message is not None:
        messages[-1] = current_message

    # KB grounding with automatic fallback (Task 1.3), ONLY when the user
    # switched "Use Knowledge Base" on: ground THIS message on the shared KB
    # before generating. Runs off the event loop (bge-m3 retrieval + reading
    # original media off disk). Any KB images are capped to the guard budget
    # REMAINING after the user's dropped images so a grounded prompt never
    # busts the 16GB per-prompt image cap. An empty / irrelevant KB yields an
    # empty grounding -> the answer is model-only. Grounding never breaks the
    # chat: kb_client.ground() swallows its own errors into that fallback.
    prelude: List[dict] = []
    if _kb_switch(payload.use_kb) and user_message:
        grounding = await asyncio.to_thread(
            kb_client.ground,
            user_message,
            config.TEXT_HUB_KB_GROUNDING_BUDGET_TOKENS,
            max_images=config.VLM_MAX_IMAGES_PER_PROMPT - len(images_in),
        )
        messages = grounding.apply_to_messages(messages)
        if grounding.grounded:
            prelude.append({"sources": grounding.source_payload})
            log.info(
                "text_hub: grounded this message on %s",
                ", ".join(grounding.source_names()),
            )

    # Files attached to the chat: an excerpt that fits the budget (all of it
    # when it fits, else the passages that best match this message), placed
    # ahead of everything else in this turn. Not stored in the history -- each
    # turn re-excerpts, so the history stays small.
    attached = attachments.list_attachments(attachments.SCOPE_CHAT, store)
    if attached:
        excerpt = attachments.excerpt_block(
            attached, user_message or effective_text, config.TEXT_HUB_ATTACH_CHAT_BUDGET_TOKENS
        )
        if excerpt.has_content:
            messages = attachments.apply_to_messages(messages, excerpt)
            prelude.append({"attachments": excerpt.used})
            log.info(
                "text_hub: chat turn read %d attached file(s)%s",
                len(excerpt.used), "" if excerpt.whole else " (excerpts)",
            )

    # Lazy-load the VLM through the Model Manager off the event loop (a real
    # llama-server spawn blocks for tens of seconds). A load failure surfaces
    # as a clean HTTP error HERE, before the event-stream opens.
    manager = model_manager.get_manager()
    try:
        await asyncio.to_thread(manager.acquire, PRODUCT_ID, ["vlm"])
    except Exception as exc:
        store.drop_turn(PRODUCT_ID, user_turn)  # KI-011: it got no reply
        if isinstance(exc, vlm.VLMError):
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        raise

    async def record_reply(reply: str) -> None:
        # Only on a genuinely finished reply (not a mid-stream disconnect):
        # store the assistant turn, then roll the summary if over threshold.
        # KI-015: not if the persona was switched, or the session wiped, since
        # the message was sent: the reply belongs to the chat that is gone.
        if store.add_reply(PRODUCT_ID, user_turn, reply) is not None:
            await session.maybe_roll_summary(PRODUCT_ID)

    async def forget_message(_error: str) -> None:
        # KI-011: the reply failed (the error shows in the bubble); drop the
        # message from the history so the next one isn't sent with it again.
        store.drop_turn(PRODUCT_ID, user_turn)

    stream = vlm.sse_token_stream(
        vlm.get_client(),
        messages,
        is_disconnected=request.is_disconnected,
        on_complete=record_reply,
        prelude=prelude or None,
        label=PRODUCT_ID,
        on_error=forget_message,
    )
    return StreamingResponse(
        stream, media_type="text/event-stream", headers=_SSE_HEADERS
    )


# ===========================================================================
# Attached files (Chatbot + Essay Writer), 2026-12-08
# ===========================================================================


class AttachmentList(BaseModel):
    scope: str
    attachments: List[dict]
    max_files: int
    max_bytes: int
    accepts: List[str]


def _attachment_list(scope: str, store: session.SessionStore) -> AttachmentList:
    accepts = list(config.TEXT_HUB_ATTACH_DOC_EXTENSIONS)
    if scope in attachments.IMAGE_SCOPES:
        accepts += list(config.TEXT_HUB_ATTACH_IMAGE_EXTENSIONS)
    return AttachmentList(
        scope=scope,
        attachments=[a.to_public() for a in attachments.list_attachments(scope, store)],
        max_files=config.TEXT_HUB_ATTACH_MAX_FILES,
        max_bytes=config.TEXT_HUB_ATTACH_MAX_BYTES,
        accepts=accepts,
    )


def _scope_or_404(scope: str) -> str:
    key = (scope or "").strip().lower()
    if key not in attachments.SCOPES:
        raise HTTPException(
            status_code=404,
            detail=f"no attachment list '{scope}' (use one of {list(attachments.SCOPES)})",
        )
    return key


async def _read_capped(upload: UploadFile) -> bytes:
    """Read an upload, refusing it once it passes the per-file cap (so a huge
    file is never held whole in memory)."""
    limit = config.TEXT_HUB_ATTACH_MAX_BYTES
    chunks: List[bytes] = []
    total = 0
    while True:
        piece = await upload.read(1024 * 1024)
        if not piece:
            break
        total += len(piece)
        if total > limit:
            raise HTTPException(
                status_code=413,
                detail=f"'{upload.filename}' is over the {limit // (1024 * 1024)} MB per-file limit",
            )
        chunks.append(piece)
    return b"".join(chunks)


@router.get("/attachments/{scope}", response_model=AttachmentList)
def get_attachments(scope: str) -> AttachmentList:
    """The files attached to the Chatbot (`chat`) or the Essay Writer
    (`essay`). Loads no model."""
    scope = _scope_or_404(scope)
    return _attachment_list(scope, session.get_store())


@router.post("/attachments/{scope}", response_model=AttachmentList)
async def add_attachments(scope: str, files: List[UploadFile] = File(...)) -> AttachmentList:
    """Attach one or more files. Each is parsed once (documents -> text,
    images -> kept as an image, Essay Writer only) and held in the session
    until removed or until the user leaves Text Hub. A file that cannot be
    attached fails the whole request with a 422 naming it; files before it in
    the same request stay attached."""
    scope = _scope_or_404(scope)
    store = session.get_store()
    if not files:
        raise HTTPException(status_code=422, detail="no file uploaded")
    for upload in files:
        data = await _read_capped(upload)
        try:
            parsed = await asyncio.to_thread(
                attachments.parse_upload, upload.filename or "file", data,
                scope=scope, store=store,
            )
            attachments.add_attachment(scope, parsed, store)
        except attachments.AttachmentError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _attachment_list(scope, store)


@router.delete("/attachments/{scope}/{attachment_id}", response_model=AttachmentList)
def delete_attachment(scope: str, attachment_id: str) -> AttachmentList:
    """Remove one attached file."""
    scope = _scope_or_404(scope)
    store = session.get_store()
    if not attachments.remove_attachment(scope, attachment_id, store):
        raise HTTPException(status_code=404, detail=f"no attached file '{attachment_id}'")
    return _attachment_list(scope, store)


@router.delete("/attachments/{scope}", response_model=AttachmentList)
def clear_attachment_list(scope: str) -> AttachmentList:
    """Remove every file attached to one feature."""
    scope = _scope_or_404(scope)
    store = session.get_store()
    attachments.clear_attachments(scope, store)
    return _attachment_list(scope, store)


# ===========================================================================
# Translation (Task 1.4): chunk -> translate -> reassemble
# ===========================================================================
# The request/response models and all translation logic (language
# normalization, paragraph chunking, prompting, reassembly) live in
# `translate.py` -- this route only adds
# the service-style Model-Manager lazy-load + idle-policy bookkeeping every
# other feature handler in this product follows.

TRANSLATE_FEATURE = "translate"


async def _ready_to_translate(payload: translate_engine.TranslateRequest) -> None:
    """Validate the request and lazy-load the VLM (service policy: load on submit,
    unload on leaving the product / ~5-min idle -- `backend/idle_policy.py`)."""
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
    try:
        await asyncio.to_thread(model_manager.get_manager().acquire, PRODUCT_ID, ["vlm"])
    except vlm.VLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


async def _translate(payload: translate_engine.TranslateRequest, **callbacks) -> translate_engine.TranslateResponse:
    def _keep_idle_window_alive(done: int, total: int) -> None:
        # A long, many-chunk document (a book) can take longer to translate
        # than the ~5-min service idle window -- re-touch after every chunk
        # so the sweeper never unloads the VLM out from under an in-flight
        # translation (idle_policy.touch() is a cheap, lock-only call; safe
        # to call synchronously from this async loop).
        idle_policy.get_policy().touch(PRODUCT_ID, feature=TRANSLATE_FEATURE)

    result = await translate_engine.translate(
        payload.text,
        source_lang=payload.source_lang,
        target_lang=payload.target_lang,
        register=payload.formality,
        on_chunk_done=_keep_idle_window_alive,
        **callbacks,
    )
    return _translation(result)


def _translation(result: translate_engine.TranslationResult) -> translate_engine.TranslateResponse:
    return translate_engine.TranslateResponse(
        translated_text=result.translated_text, source_lang=result.source_lang,
        target_lang=result.target_lang, notes=result.notes,
    )


@router.post("/translate", response_model=translate_engine.TranslateResponse)
async def translate(
    payload: translate_engine.TranslateRequest,
) -> translate_engine.TranslateResponse:
    """The finished translation in one response, for scripts. The page uses
    `/translate/start`, which shows how far it is (KI-190)."""
    await _ready_to_translate(payload)
    return await _translate(payload)


# Novel Writer (Task 1.6) is the second ASYNC-JOB feature and lands at the
# BOTTOM of this module (after the essay job machinery it reuses: JobResponse,
# the GET /job/{id} poll, the Model-Manager lazy-load + idle-policy pattern).
# Its long-book ENGINE -- the StoryBible, hierarchical generation, rolling
# summaries, the session-local draft FAISS index, and the token budgeting --
# lives in `longform.py`.


# ===========================================================================
# Essay Writer (Task 1.5): async job -> outline -> per-section -> assemble
# ===========================================================================
# The essay ENGINE (outline, per-section generation with rolling summaries,
# assembly, single-section revision) lives in writers.py; the generic
# async-job machinery in jobs.py. This router adds the service-style
# Model-Manager lazy-load + idle-policy bookkeeping (like translate) PLUS the
# job/session wiring: an essay is drafted section by section (too slow for one
# HTTP response), so submit returns a job the frontend polls.

ESSAY_FEATURE = "essay"


class JobResponse(BaseModel):
    """The `Job.to_public()` shape (jobs.py) returned by POST /essay,
    GET /job/{id}, and POST /essay/{id}/revise. `result`/`sections`/`meta`
    are typed loosely because the essay payload shape is owned by
    `writers.EssayResult.to_public()`."""

    id: str
    kind: str
    product_id: str
    status: str
    stage: str
    phase: str
    current: int
    total: int
    sections: List[dict]
    result: Optional[dict]
    error: str
    meta: dict


def _job_key(job_id: str) -> str:
    """Session-results key a Text Hub Job (essay OR novel) is stored under
    (wiped on page exit with the rest of the session -- the privacy rule). Job
    ids are globally unique (`<kind>-<uuid12>`), so ONE key namespace serves
    both async-job features, which is what lets the SHARED `GET /job/{id}` poll
    find either kind. The internal result object (writers.EssayResult /
    longform.NovelResult, needed by revision / download) rides ON the job as its
    artifact, so it is dropped ATOMICALLY with the job on a wipe -- no second
    key a wipe could race."""
    return f"text_hub_job:{job_id}"


def _refuse_while_writing(store: session.SessionStore) -> None:
    """One essay or novel at a time (KI-014): a second one would share the
    language model with the first and slow both down. Raises a 409 with a plain
    message while one is being written or revised. A wipe (leaving the page) and
    Release VRAM both end the running one, so they also clear the way."""
    for job in store.list_results(PRODUCT_ID):
        if isinstance(job, jobs.Job) and job.kind in (ESSAY_FEATURE, NOVEL_FEATURE) and not job.is_terminal:
            name = "An essay" if job.kind == ESSAY_FEATURE else "A novel"
            raise HTTPException(
                status_code=409,
                detail=f"{name} is still being written, and only one can be written at a time. "
                "Wait until it is done, or cancel it, then try again.",
            )


@router.post("/translate/start", response_model=JobResponse)
async def start_translation(payload: translate_engine.TranslateRequest) -> JobResponse:
    """Translate as a job (KI-190): the page polls `GET /job/{id}` for how many parts are
    done and the translation so far, and can cancel it. A cancelled one keeps what was
    translated until then."""
    await _ready_to_translate(payload)
    job = jobs.new_job(PRODUCT_ID, TRANSLATE_FEATURE, meta={"target_lang": payload.target_lang})
    job.mark_running(stage="sections", phase="Reading the text")
    session.get_store().record_result(PRODUCT_ID, _job_key(job.id), job)

    def on_progress(so_far: translate_engine.TranslationResult, done: int, total: int) -> None:
        if done == 0:
            job.set_plan([{"index": i, "heading": f"Part {i}"} for i in range(1, total + 1)])
        else:
            job.mark_section(done, jobs.SECTION_DONE)
            job.set_notes(so_far.notes)
            job.checkpoint(_translation(so_far).model_dump())
        if done < total:
            job.mark_section(done + 1, jobs.SECTION_WRITING, phase=(
                "Translating" if total == 1 else f"Translating part {done + 1} of {total}"))

    async def run() -> None:
        try:
            result = await _translate(payload, on_progress=on_progress)
        except Exception as exc:  # noqa: BLE001 -- ends this job, not the app
            log.exception("translation job %s failed", job.id)
            job.fail(str(exc))
            return
        job.complete(result.model_dump())

    jobs.run_in_thread(job, lambda: asyncio.run(run()))
    log.info("translation job %s started: %d characters into %s", job.id, len(payload.text), payload.target_lang)
    return JobResponse(**job.to_public())


def _touch_essay_idle() -> None:
    """Re-touch the service idle window so a long, many-section essay can't
    have its ~5-min window expire out from under an in-flight job (same guard
    translate uses per chunk)."""
    idle_policy.get_policy().touch(PRODUCT_ID, feature=ESSAY_FEATURE)


def _make_essay_reporter(job: jobs.Job):
    """Map `writers.EssayEvent`s onto the async `Job`'s progress (jobs.py) and
    keep the idle window alive on every tick."""

    def on_event(event: writers.EssayEvent) -> None:
        if event.stage == "outline" and event.outline is not None:
            job.set_plan([
                {"index": i + 1, "heading": s.heading}
                for i, s in enumerate(event.outline.sections)
            ])
            job.set_stage("sections", phase="Outline ready — writing sections")
        elif event.stage == "section_start":
            job.mark_section(
                event.index, jobs.SECTION_WRITING,
                phase=f"Writing section {event.index} of {event.total}: {event.heading}",
            )
        elif event.stage == "section_done":
            job.mark_section(event.index, jobs.SECTION_DONE)
        elif event.stage == "assembling":
            job.set_stage("assembling", phase="Assembling the essay")
        _touch_essay_idle()

    return on_event


async def _run_essay_job(
    job: jobs.Job, spec: writers.EssaySpec, store: session.SessionStore
) -> None:
    """The background worker body (run via `asyncio.run` in a jobs.py worker
    thread). Drives `writers.run_essay`, mirrors its progress onto the job,
    and -- on success -- stores the internal result (for revision) and the
    public payload (for polling). Cancellation is cooperative: if the session
    was wiped (the Job is no longer the one stored under its id) the worker
    stops and stores NOTHING (honoring the wipe)."""

    def is_cancelled() -> bool:  # Release VRAM cancels the job; a wipe drops it too
        return job.is_terminal or store.get_result(PRODUCT_ID, _job_key(job.id)) is not job

    job.mark_running(stage="outline", phase="Planning the outline")
    try:
        result = await writers.run_essay(
            spec, on_event=_make_essay_reporter(job), is_cancelled=is_cancelled,
        )
    except writers.EssayCancelled:
        log.info("essay job %s cancelled mid-generation", job.id)
        job.cancel()
        return
    except Exception as exc:  # noqa: BLE001 -- a generation failure ends this job, not the app
        if is_cancelled():
            # Leaving the page, or Release VRAM, stops llama-server under the running
            # request (KI-002), which then fails: that is the cancel, not a failure (KI-156).
            log.info("essay job %s cancelled mid-generation (its request ended with %s)", job.id, type(exc).__name__)
            job.cancel()
            return
        log.exception("essay job %s failed", job.id)
        job.fail(str(exc))
        return

    # Success. The internal result rides on the job as its artifact (for
    # revision); the public payload is what the poll returns. Both live on the
    # job, which the session drops atomically on a wipe -- if the user already
    # left, this just mutates an orphaned object nobody can reach, and it is
    # GC'd the instant this worker returns. No second store write to race.
    job.set_artifact(result)
    job.complete(
        result.to_public(),
        phase=f"Done — {result.word_count} words, {len(result.sections)} sections",
    )


@router.post("/essay", response_model=JobResponse)
async def essay(payload: writers.EssayRequest) -> JobResponse:
    """Start an essay job: validate, lazy-load the VLM (service policy: load on
    submit, unload on leaving the product / ~5-min idle), create the background
    job, and return it immediately. The frontend polls `GET /job/{id}` for the
    per-section progress and the finished essay. 409 while another essay or
    novel is being written (KI-014)."""
    try:
        spec = writers.EssaySpec.build(
            topic=payload.topic,
            essay_type=payload.essay_type,
            target_words=payload.target_words,
            tone=payload.tone,
            extra_instructions=payload.extra_instructions,
            use_kb=payload.use_kb,
            attachments=attachments.list_attachments(
                attachments.SCOPE_ESSAY, session.get_store()
            ),
        )
    except writers.EssaySpecError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    store = session.get_store()
    _refuse_while_writing(store)

    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, ESSAY_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=ESSAY_FEATURE)

    manager = model_manager.get_manager()
    try:
        await asyncio.to_thread(manager.acquire, PRODUCT_ID, ["vlm"])
    except vlm.VLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    _refuse_while_writing(store)  # again: another submit may have come in meanwhile
    job = jobs.new_job(
        PRODUCT_ID, "essay",
        meta={
            "topic": spec.topic,
            "essay_type": spec.essay_type.code,
            "target_words": spec.target_words,
            "tone": spec.tone,
            "use_kb": spec.use_kb,
            "attachments": [a.name for a in spec.attachments],
        },
    )
    job.mark_running(stage="outline", phase="Planning the outline")
    store.record_result(PRODUCT_ID, _job_key(job.id), job)

    # Background worker THREAD (not asyncio.create_task): the request loop does
    # not keep pumping create_task work after the response is returned, so the
    # job would stall until the next poll. A thread runs to completion
    # independently (see jobs.py). Its own asyncio.run drives the async pipeline.
    jobs.run_in_thread(job, lambda: asyncio.run(_run_essay_job(job, spec, store)))

    log.info(
        "essay job %s started: '%s' (%s, ~%d words)",
        job.id, spec.topic, spec.essay_type.code, spec.target_words,
    )
    return JobResponse(**job.to_public())


@router.get("/job/{job_id}", response_model=JobResponse)
def get_job(job_id: str) -> JobResponse:
    """Poll a text-hub job's live progress + result. 404 once the job's
    session has been wiped (page exit) -- ephemeral like everything else."""
    job = session.get_store().get_result(PRODUCT_ID, _job_key(job_id))
    if not isinstance(job, jobs.Job):
        raise HTTPException(
            status_code=404,
            detail=f"unknown or expired job '{job_id}' (jobs are wiped on "
            f"leaving the product)",
        )
    return JobResponse(**job.to_public())


_REVISING = "This essay is already being revised. Wait until that is done, then try again."


@router.post("/essay/{job_id}/revise", response_model=JobResponse)
async def revise_essay(job_id: str, payload: writers.ReviseRequest) -> JobResponse:
    """Regenerate a SINGLE section of a finished essay ("revise section N:
    <instruction>"), reusing the resident VLM. Runs synchronously (one section
    is quick, like a translation) and updates the same job so a poller sees the
    revised essay. The `command` string or the explicit `section_index` +
    `instruction` fields are both accepted. If the revision fails, for whatever
    reason, the job goes back to complete with the essay as it was (KI-016)."""
    store = session.get_store()
    job = store.get_result(PRODUCT_ID, _job_key(job_id))
    if not isinstance(job, jobs.Job):
        raise HTTPException(
            status_code=404, detail=f"unknown or expired job '{job_id}'"
        )
    result = job.get_artifact()
    if not isinstance(result, writers.EssayResult):
        raise HTTPException(
            status_code=409,
            detail="this essay is not finished yet -- wait for it to complete "
            "before revising a section",
        )
    if not job.is_terminal:
        raise HTTPException(status_code=409, detail=_REVISING)

    # Resolve the target section + instruction from the raw command or the
    # explicit fields.
    section_number = payload.section_index
    instruction = (payload.instruction or "").strip()
    if payload.command:
        parsed = writers.parse_revise_command(payload.command)
        if parsed is not None:
            section_number, instruction = parsed
        elif not instruction:
            raise HTTPException(
                status_code=422,
                detail='could not parse the revision -- use "revise section N: '
                '<instruction>" or send section_index + instruction',
            )
    if section_number is None:
        raise HTTPException(status_code=422, detail="section_index is required")
    if not instruction:
        raise HTTPException(status_code=422, detail="a revision instruction is required")

    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, ESSAY_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=ESSAY_FEATURE)
    manager = model_manager.get_manager()
    try:
        await asyncio.to_thread(manager.acquire, PRODUCT_ID, ["vlm"])
    except vlm.VLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    # No `await` between here and the `try`: from now on every way out ends the job.
    if not job.reopen(stage="revising", phase=f"Revising section {section_number}"):
        raise HTTPException(status_code=409, detail=_REVISING)
    result = job.get_artifact()  # with a revision that finished while the model loaded
    try:
        revised = await writers.revise_section(
            result, section_number, instruction,
            on_event=_make_essay_reporter(job),
            use_kb=payload.use_kb,
            attachments=attachments.list_attachments(attachments.SCOPE_ESSAY, store),
        )
    except IndexError as exc:
        job.complete(result.to_public(), phase="Revision skipped")
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except writers.EssaySpecError as exc:
        job.complete(result.to_public(), phase="Revision skipped")
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except BaseException as exc:  # a cancelled request too: the job must not stay running
        job.complete(result.to_public(), phase="Revision failed, the essay is unchanged")
        if not isinstance(exc, Exception):
            raise
        log.exception("essay job %s: revising section %d failed", job_id, section_number)
        detail = "The section could not be revised, so the essay is unchanged."
        if isinstance(exc, vlm.VLMError):  # its messages are written for the page
            raise HTTPException(status_code=503, detail=f"{detail} {exc}") from exc
        raise HTTPException(status_code=500, detail=f"{detail} Please try again.") from exc

    job.set_artifact(revised)
    job.complete(
        revised.to_public(),
        phase=f"Revised section {section_number} — {revised.word_count} words",
    )
    _touch_essay_idle()
    log.info("essay job %s: revised section %d", job_id, section_number)
    return JobResponse(**job.to_public())


# ===========================================================================
# Novel Writer (Task 1.6): checkpointed async job -> bible -> book outline ->
# per-chapter {scene beats -> scene prose} -> bible update -> assemble
# ===========================================================================
# The long-book ENGINE (StoryBible, hierarchical generation, rolling summaries,
# session-local draft FAISS retrieval, token budgeting) lives in `longform.py`.
# This router adds the service-style Model-Manager lazy-load + idle-policy
# bookkeeping (like essay) PLUS the checkpointed job wiring: a novel is drafted
# chapter by chapter (far too slow for one HTTP response), and each finished
# chapter REPUBLISHES the job's public result so a poll mid-run can read and
# download the draft-so-far. It reuses the SAME JobResponse + GET /job/{id}.

NOVEL_FEATURE = "novel"


def _touch_novel_idle() -> None:
    """Re-touch the service idle window so a long, many-chapter novel can't have
    its ~5-min window expire out from under an in-flight job."""
    idle_policy.get_policy().touch(PRODUCT_ID, feature=NOVEL_FEATURE)


def _make_novel_reporter(job: jobs.Job):
    """Map `longform.NovelEvent`s onto the async `Job`'s progress (jobs.py):
    chapters become the plan items, and the phase line shows chapter/scene."""

    def on_event(event: longform.NovelEvent) -> None:
        if event.stage == "bible":
            job.set_stage("bible", phase="Building the story bible")
        elif event.stage == "story":
            job.set_stage("outline", phase="Working out the story from beginning to end")
        elif event.stage == "planning":
            job.set_stage("outline", phase=(
                "Planning the chapters" if event.last_chapter - event.chapter + 1 >= event.total_chapters
                else f"Planning chapters {event.chapter} to {event.last_chapter} of {event.total_chapters}"
            ))
        elif event.stage == "plan_check":
            job.set_stage("outline", phase="Checking the plan for chapters that repeat each other")
        elif event.stage == "outline" and event.outline is not None:
            job.set_notes(event.notes)
            job.set_plan([
                {"index": p.number, "heading": p.title or f"Chapter {p.number}"}
                for p in event.outline.chapters
            ])
            job.set_stage("chapters", phase="Story bible + outline ready — writing chapters")
        elif event.stage == "scene_plan":
            job.set_stage("outline", phase=(
                "Planning the scenes" if event.last_chapter - event.chapter + 1 >= event.total_chapters
                else f"Planning the scenes of chapters {event.chapter} to {event.last_chapter} of {event.total_chapters}"
            ))
        elif event.stage == "chapter_start":
            job.mark_section(
                event.chapter, jobs.SECTION_WRITING,
                phase=f"Writing chapter {event.chapter} of {event.total_chapters}"
                + ("" if event.title == f"Chapter {event.chapter}" else f": {event.title}"),
            )
        elif event.stage == "scene":
            # Re-mark the SAME chapter writing (idempotent) to refresh the phase
            # with the scene sub-progress and keep `current` on this chapter.
            job.mark_section(
                event.chapter, jobs.SECTION_WRITING,
                phase=(
                    f"Chapter {event.chapter} of {event.total_chapters} · "
                    f"scene {event.scene} of {event.total_scenes}"
                ),
            )
        elif event.stage == "reading":
            job.mark_section(
                event.chapter, jobs.SECTION_WRITING,
                phase=f"Chapter {event.chapter} of {event.total_chapters} · noting what happened",
            )
        elif event.stage == "chapter_done":
            job.mark_section(event.chapter, jobs.SECTION_DONE)
        elif event.stage == "assembling":
            job.set_notes(event.notes)
            job.set_stage("assembling", phase="Assembling the novel")
        _touch_novel_idle()

    return on_event


async def _run_novel_job(
    job: jobs.Job, spec: longform.NovelSpec, store: session.SessionStore
) -> None:
    """The background worker body (run via `asyncio.run` in a jobs.py worker
    thread). Builds the SESSION-LOCAL draft FAISS index under the session temp
    tree (wiped on exit -- NEVER the shared KB), drives `longform.run_novel`
    with per-chapter checkpointing, mirrors its progress onto the job, and -- on
    success -- stores the result. Cancellation is cooperative (the session was
    wiped -> the Job is no longer the one stored under its id; or Release VRAM
    cancelled it) and, either way,
    the draft index is securely deleted when the worker finishes."""

    def is_cancelled() -> bool:  # Release VRAM cancels the job; a wipe drops it too
        return job.is_terminal or store.get_result(PRODUCT_ID, _job_key(job.id)) is not job

    # Session-local draft index: <session temp>/novel_draft/<job id>/. It lives
    # inside the session temp tree, so the page-exit / session wipe securely
    # deletes it with everything else; it is never the shared Knowledge Base.
    draft_dir = (
        store.temp_dir(PRODUCT_ID) / config.NOVEL_DRAFT_INDEX_DIRNAME / job.id
    )

    def checkpoint(result: longform.NovelResult) -> None:
        # Republish the draft-so-far (the privacy warning tells the user to
        # download it); the job stays RUNNING until the final chapter. The first time
        # there is only the plan of the whole book.
        job.checkpoint(
            result.to_public(),
            phase=(
                f"Chapter {len(result.chapters)} of {spec.target_chapters} done "
                f"— {result.word_count} words so far (downloadable)"
            ) if result.chapters else "The plan is ready — writing chapter 1",
        )

    job.mark_running(stage="bible", phase="Building the story bible")
    try:
        draft_index = await asyncio.to_thread(
            longform.DraftIndex.session_local, draft_dir
        )
        result = await longform.run_novel(
            spec, draft_index=draft_index,
            on_event=_make_novel_reporter(job), is_cancelled=is_cancelled,
            checkpoint=checkpoint,
        )
    except longform.NovelCancelled:
        log.info("novel job %s cancelled mid-generation", job.id)
        job.cancel()
        return
    except Exception as exc:  # noqa: BLE001 -- a generation failure ends this job, not the app
        if is_cancelled():
            # Leaving the page, or Release VRAM, stops llama-server under the running
            # request (KI-002), which then fails: that is the cancel, not a failure (KI-156).
            log.info("novel job %s cancelled mid-generation (its request ended with %s)", job.id, type(exc).__name__)
            job.cancel()
            return
        log.exception("novel job %s failed", job.id)
        job.fail(str(exc))
        return
    finally:
        # The finished draft lives in job.result; the working index is no longer
        # needed. Securely delete it now (best-effort -- the session wipe is the
        # guarantee if this races a concurrent wipe).
        try:
            await asyncio.to_thread(session.secure_delete_tree, draft_dir)
        except Exception:  # noqa: BLE001 -- cleanup is best-effort
            log.debug("novel job %s: draft index cleanup skipped", job.id, exc_info=True)

    job.set_artifact(result)
    job.complete(
        result.to_public(),
        phase=(
            f"Done — {result.word_count} words, {len(result.chapters)} chapters "
            f"(download to keep; wiped on exit)"
        ),
    )


@router.post("/novel", response_model=JobResponse)
async def novel(payload: longform.NovelRequest) -> JobResponse:
    """Start a novel job: validate, lazy-load the VLM (service policy: load on
    submit, unload on leaving the product / ~5-min idle), create the
    checkpointed background job, and return it immediately. The frontend polls
    the SAME `GET /job/{id}` for chapter/scene progress and the assembled draft.
    409 while another essay or novel is being written (KI-014).
    """
    try:
        spec = longform.NovelSpec.build(
            premise=payload.premise,
            genre=payload.genre,
            target_chapters=payload.target_chapters,
            words_per_chapter=payload.words_per_chapter,
            style_notes=payload.style_notes,
        )
    except longform.NovelSpecError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    store = session.get_store()
    _refuse_while_writing(store)

    policy = idle_policy.get_policy()
    policy.register_feature(PRODUCT_ID, NOVEL_FEATURE, idle_policy.STYLE_SERVICE)
    policy.touch(PRODUCT_ID, feature=NOVEL_FEATURE)

    manager = model_manager.get_manager()
    try:
        await asyncio.to_thread(manager.acquire, PRODUCT_ID, ["vlm"])
    except vlm.VLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    _refuse_while_writing(store)  # again: another submit may have come in meanwhile
    job = jobs.new_job(
        PRODUCT_ID, "novel",
        meta={
            "premise": spec.premise,
            "genre": spec.genre_display,
            "target_chapters": spec.target_chapters,
            "words_per_chapter": spec.words_per_chapter,
            "target_words": spec.target_words,
        },
    )
    job.mark_running(stage="bible", phase="Building the story bible")
    store.record_result(PRODUCT_ID, _job_key(job.id), job)

    # Background worker THREAD (not asyncio.create_task) -- same rationale as the
    # essay job (jobs.py): the request loop does not keep pumping create_task
    # work after the response is returned. Its own asyncio.run drives the async
    # pipeline.
    jobs.run_in_thread(job, lambda: asyncio.run(_run_novel_job(job, spec, store)))

    log.info(
        "novel job %s started: '%s' (%s, %d chapters × ~%d words)",
        job.id, spec.premise[:60], spec.genre_display,
        spec.target_chapters, spec.words_per_chapter,
    )
    return JobResponse(**job.to_public())
