"""translate.py -- service-style Translation (Task 1.4).

`01_PROJECT_DESIGN.md` §3.2 "Service-style" and §7.2 (the seven languages:
English, Spanish, French, German, Russian, Chinese, Japanese). This module
is the translation ENGINE `backend/products/text_hub/service.py`'s
`POST /api/text_hub/translate` route calls into -- it owns everything
translation-specific (the language registry, paragraph chunking, prompt
construction, per-chunk KB grounding for terminology, and the reassembly),
mirroring how `personas.py` and `kb_client.py` are the logic modules the
chat route calls into. The route itself only adds the Model-Manager
lazy-load and idle-policy bookkeeping (service policy: load on submit,
unload on leaving the product / ~5-min idle), exactly like every other
feature handler in this product.

Pipeline, per `translate()` call:

1. **Validate** `target_lang` (one of the seven), `source_lang` ("auto" or
   one of the seven), and `register` ("formal"/"informal"/absent).
2. **Chunk** the input at paragraph boundaries (`chunk_for_translation`) so
   book-length text is never sent to the VLM in one prompt -- a single
   oversized paragraph falls back to sentence-level, then hard-char
   splitting, so the pipeline always makes progress.
3. **Translate each chunk, IN ORDER** (never concurrently -- llama-server is
   started with `--parallel 1`, so concurrent requests would only queue
   behind each other with no benefit): ground it on the shared Knowledge
   Base for terminology (`kb_client.ground()`, e.g. a user-provided glossary
   document), build a translation-only prompt (no chat-style "cite your
   sources" instruction -- that would leak into the output), call the VLM,
   and clean the reply.
4. **Reassemble** the translated chunks with the same blank-line paragraph
   separator they were split on.

Sandbox note (`dev_phases/01_SANDBOX_WORKFLOW.md` §2): every step above is
pure Python / calls the established `vlm.ChatClient` and `kb_client.ground()`
interfaces, so it runs FOR REAL here against the sandbox `MockVLMClient` --
chunking, reassembly, language/register validation, KB grounding, the
Model-Manager lazy-load, and the idle policy are all genuinely exercised.
Only the *quality* of the generated translation (real Qwen2.5-VL) and of
terminology retrieval (real bge-m3 semantics) are deferred to Phase 8
(`docs/DEFERRED_VERIFICATION.md`).
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, List, Optional

from pydantic import BaseModel, ConfigDict, Field

from backend import config, vlm
from backend.products.text_hub import kb_client

log = logging.getLogger("offline_ai.text_hub.translate")


# ---------------------------------------------------------------------------
# The seven supported languages (01_PROJECT_DESIGN.md §7.2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Language:
    """One supported language: `code` is the canonical wire id (also what
    the frontend's `<select>` already sends, e.g. "german"); `display` is
    the name used in the VLM prompt; `aliases` are additional accepted
    spellings/ISO codes normalized to `code`."""

    code: str
    display: str
    aliases: FrozenSet[str] = field(default_factory=frozenset)


_LANGUAGES: List[Language] = [
    Language("english", "English", frozenset({"en", "eng"})),
    Language("spanish", "Spanish", frozenset({"es", "spa", "castilian"})),
    Language("french", "French", frozenset({"fr", "fra", "fre"})),
    Language("german", "German", frozenset({"de", "ger", "deu"})),
    Language("russian", "Russian", frozenset({"ru", "rus"})),
    Language("chinese", "Chinese", frozenset({"zh", "chi", "zho", "mandarin"})),
    Language("japanese", "Japanese", frozenset({"ja", "jpn"})),
]

# code -> Language, in design-doc order.
LANGUAGES: Dict[str, Language] = {lang.code: lang for lang in _LANGUAGES}

# Every accepted spelling (canonical code, display name, and alias) -> code.
_ALIAS_TO_CODE: Dict[str, str] = {}
for _lang in _LANGUAGES:
    for _alias in {_lang.code, _lang.display.lower(), *_lang.aliases}:
        _ALIAS_TO_CODE[_alias] = _lang.code

# Values meaning "detect the source language" -- `source_lang="auto"` per
# the task's exact request shape, plus a couple of obvious synonyms.
_AUTO_ALIASES = frozenset({"auto", "auto-detect", "autodetect", "detect", ""})

_VALID_REGISTERS = frozenset({"formal", "informal"})


class UnknownLanguageError(ValueError):
    """A `source_lang`/`target_lang` that is not one of the seven (or
    'auto' for source)."""


class UnknownRegisterError(ValueError):
    """A `register` that is neither absent/blank, 'formal', nor 'informal'."""


def normalize_language(value: str) -> Language:
    """Resolve `value` (a code, display name, or alias, case/space-
    insensitive) to its canonical `Language`. Raises `UnknownLanguageError`
    for anything outside the seven supported languages."""
    key = (value or "").strip().lower()
    code = _ALIAS_TO_CODE.get(key)
    if code is None:
        raise UnknownLanguageError(
            f"unknown language '{value}' -- must be one of "
            f"{sorted(LANGUAGES)} (Text Hub supports the same seven "
            f"languages as the Language Teacher)"
        )
    return LANGUAGES[code]


def normalize_source_language(value: str) -> Optional[Language]:
    """Like `normalize_language`, but `None` means "auto" (detect) -- the
    source_lang value the task's request shape explicitly allows."""
    key = (value or "").strip().lower()
    if key in _AUTO_ALIASES:
        return None
    return normalize_language(value)


def normalize_register(value: Optional[str]) -> Optional[str]:
    """`None`/blank -> `None` (no register instruction). Otherwise must be
    'formal' or 'informal' (case-insensitive); anything else raises
    `UnknownRegisterError` rather than silently ignoring a typo."""
    if value is None:
        return None
    key = value.strip().lower()
    if not key:
        return None
    if key not in _VALID_REGISTERS:
        raise UnknownRegisterError(
            f"unknown register '{value}' -- must be 'formal' or 'informal' "
            f"(or omitted)"
        )
    return key


def list_languages() -> List[Language]:
    """The seven supported languages, in design-doc order."""
    return list(_LANGUAGES)


# ---------------------------------------------------------------------------
# Chunking at paragraph boundaries (so book-length text works)
# ---------------------------------------------------------------------------

_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n")
# Sentence boundaries for the oversized-paragraph fallback. Includes CJK
# terminal punctuation (。！？ full-width) alongside ASCII .?! so a giant
# unbroken Chinese/Japanese paragraph still splits sensibly.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s*")


def split_paragraphs(text: str) -> List[str]:
    """Split `text` on blank-line paragraph boundaries, dropping empties."""
    return [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(text.strip()) if p.strip()]


def chunk_for_translation(text: str, *, max_chars: Optional[int] = None) -> List[str]:
    """Group paragraphs into chunks of at most `max_chars` (default derived
    from `config.TRANSLATE_CHUNK_MAX_TOKENS`), never splitting a paragraph
    across a chunk boundary -- UNLESS a single paragraph alone exceeds the
    budget, in which case it is split at sentence boundaries (and, as a last
    resort, hard-wrapped) so the pipeline always makes progress even on a
    single giant unbroken block of text. Returns [] for blank input.
    """
    if max_chars is None:
        max_chars = config.TRANSLATE_CHUNK_MAX_TOKENS * max(1, config.KB_CHARS_PER_TOKEN)
    max_chars = max(1, int(max_chars))

    paragraphs = split_paragraphs(text)
    if not paragraphs:
        return []

    chunks: List[str] = []
    buffer = ""
    for para in paragraphs:
        if len(para) > max_chars:
            if buffer:
                chunks.append(buffer)
                buffer = ""
            chunks.extend(_split_oversized_paragraph(para, max_chars))
            continue
        candidate = f"{buffer}\n\n{para}" if buffer else para
        if buffer and len(candidate) > max_chars:
            chunks.append(buffer)
            buffer = para
        else:
            buffer = candidate
    if buffer:
        chunks.append(buffer)
    return chunks


def _split_oversized_paragraph(paragraph: str, max_chars: int) -> List[str]:
    """A single paragraph longer than the budget: pack whole sentences up to
    the limit. A single sentence still over budget is hard-wrapped at
    `max_chars` (last resort -- keeps the pipeline making progress on
    pathological input, e.g. one giant unbroken line with no punctuation)."""
    sentences = [s for s in _SENTENCE_SPLIT_RE.split(paragraph.strip()) if s]
    pieces: List[str] = []
    buffer = ""
    for sentence in sentences:
        if len(sentence) > max_chars:
            if buffer:
                pieces.append(buffer)
                buffer = ""
            pieces.extend(
                sentence[i:i + max_chars] for i in range(0, len(sentence), max_chars)
            )
            continue
        candidate = f"{buffer} {sentence}" if buffer else sentence
        if buffer and len(candidate) > max_chars:
            pieces.append(buffer)
            buffer = sentence
        else:
            buffer = candidate
    if buffer:
        pieces.append(buffer)
    return pieces


# ---------------------------------------------------------------------------
# Prompting -- written to be correct for the REAL VLM, not just the mock
# ---------------------------------------------------------------------------
# "translation only in the output -- no commentary" is a hard requirement
# (PHASE_1_TEXT_HUB.md Task 1.4), so the system prompt is entirely about the
# translation task, and the KB terminology context below is explicitly
# framed as reference-only -- unlike the chatbot's grounding instruction
# (kb_client.GROUNDING_INSTRUCTION), which tells the model to CITE its
# sources. Reusing that instruction here would push a real model toward
# inserting source citations into the translation, which the design doc
# explicitly forbids.

_GLOSSARY_INSTRUCTION = (
    "Reference terminology from the user's Knowledge Base glossary below -- "
    "use these exact terms/translations where they apply. This context is "
    "for your reference only: never mention, cite, or quote it in your "
    "output; output only the translation."
)


def _register_clause(register: Optional[str]) -> str:
    if register == "formal":
        return " Use a formal, polite register."
    if register == "informal":
        return " Use an informal, casual register."
    return ""


def build_system_prompt(
    source: Optional[Language], target: Language, register: Optional[str]
) -> str:
    """The translation instruction. `source=None` means "auto" -- the model
    detects the source language itself."""
    source_clause = (
        f"from {source.display} " if source is not None
        else "(auto-detecting the source language) "
    )
    return (
        "You are a professional, faithful translator.\n"
        f"Translate the user's text {source_clause}into {target.display}."
        f"{_register_clause(register)}\n"
        "Preserve the original meaning, facts, names, numbers, and "
        "formatting (paragraph breaks, lists) exactly -- do not summarize, "
        "add, or omit content.\n"
        "Output ONLY the translated text: no preamble, no explanations, no "
        "quotation marks around it, and no notes about your choices."
    )


def _estimate_tokens(text: str) -> int:
    """Dependency-free rough token count (same no-tokenizer trick as
    `session.estimate_tokens` / the KB chunker): ceil(chars / chars-per-token)."""
    if not text:
        return 0
    return int(math.ceil(len(text) / max(1, config.KB_CHARS_PER_TOKEN)))


def _max_output_tokens(chunk: str) -> int:
    """The generation ceiling for one chunk's translation -- scaled off the
    chunk's own size (with headroom for languages that expand on
    translation) and clamped to [MIN, MAX]."""
    scaled = int(_estimate_tokens(chunk) * config.TRANSLATE_OUTPUT_TOKEN_MULTIPLIER)
    return max(
        config.TRANSLATE_MIN_OUTPUT_TOKENS,
        min(config.TRANSLATE_MAX_OUTPUT_TOKENS, scaled),
    )


_QUOTE_PAIRS = [('"', '"'), ("'", "'"), ("“", "”"),
                ("‘", "’"), ("«", "»")]


def _clean_output(text: str) -> str:
    """Defensive cleanup of the VLM's raw reply: trim whitespace and strip
    ONE layer of matching wrapping quotes some models add despite being told
    to output the translation only (e.g. a reply of '"Bonjour."'). The
    "no commentary" contract is primarily enforced by the prompt above --
    this only undoes the single most common slip, never more."""
    cleaned = (text or "").strip()
    if len(cleaned) >= 2:
        for open_q, close_q in _QUOTE_PAIRS:
            if cleaned[0] == open_q and cleaned[-1] == close_q:
                inner = cleaned[1:-1].strip()
                if inner:
                    return inner
                break
    return cleaned


# ---------------------------------------------------------------------------
# Per-chunk translation (KB grounding for terminology + the VLM call)
# ---------------------------------------------------------------------------


@dataclass
class ChunkTranslation:
    translated: str
    grounded: bool
    sources: List[kb_client.GroundingSource] = field(default_factory=list)


async def _ground_chunk(chunk: str) -> kb_client.GroundingResult:
    """Ground one chunk on the shared Knowledge Base for terminology (e.g. a
    user-provided glossary document) -- off the event loop, same as the chat
    handler, since it does FAISS retrieval + disk reads for resolve_media."""
    return await asyncio.to_thread(
        kb_client.ground, chunk, config.TRANSLATE_KB_GROUNDING_BUDGET_TOKENS,
    )


def _build_chunk_messages(
    chunk: str, *, system: str, grounding: kb_client.GroundingResult
) -> List[dict]:
    """The messages for one chunk's translation call. When grounded, the KB
    context block is reused verbatim EXCEPT for its leading instruction,
    which is swapped for a translation-appropriate one (see the module
    docstring) -- everything else (the marker, source labels, retrieved
    text, image attachments) is exactly `kb_client`'s established shape, so
    the sandbox mock's "visibly grounded" tag still fires."""
    if not grounding.grounded:
        return [
            vlm.make_text_message("system", system),
            vlm.make_text_message("user", chunk),
        ]
    terminology = grounding.context_block.replace(
        kb_client.GROUNDING_INSTRUCTION, _GLOSSARY_INSTRUCTION, 1
    )
    user_text = f"{terminology}\n\n{config.KB_GROUNDING_QUESTION_LABEL}\n{chunk}"
    content: List[dict] = [{"type": "text", "text": user_text}]
    for url in grounding.image_data_urls:
        content.append({"type": "image_url", "image_url": {"url": url}})
    return [
        vlm.make_text_message("system", system),
        {"role": "user", "content": content},
    ]


async def translate_chunk(
    chunk: str,
    *,
    source: Optional[Language],
    target: Language,
    register: Optional[str],
    client: vlm.ChatClient,
) -> ChunkTranslation:
    """Translate ONE chunk: ground it on the KB for terminology, build the
    prompt, call the VLM, and clean the reply."""
    system = build_system_prompt(source, target, register)
    grounding = await _ground_chunk(chunk)
    messages = _build_chunk_messages(chunk, system=system, grounding=grounding)
    reply = await client.chat(
        messages, max_tokens=_max_output_tokens(chunk), temperature=0.2,
    )
    return ChunkTranslation(
        translated=_clean_output(reply),
        grounded=grounding.grounded,
        sources=list(grounding.sources),
    )


# ---------------------------------------------------------------------------
# The end-to-end pipeline
# ---------------------------------------------------------------------------


@dataclass
class TranslationResult:
    translated_text: str
    source_lang: str  # canonical code, or "auto" if detection was requested
    target_lang: str  # canonical code
    chunk_count: int
    sources: List[kb_client.GroundingSource] = field(default_factory=list)

    @property
    def source_payload(self) -> List[dict]:
        """Deduped grounding sources (by retrieved passage) for the "grounded
        on: X" chips -- the same passage can ground more than one chunk of a
        long document, and should only show once."""
        seen: set = set()
        out: List[dict] = []
        for source in self.sources:
            key = (source.doc_id, source.chunk_index)
            if key in seen:
                continue
            seen.add(key)
            out.append(source.to_public())
        return out


async def translate(
    text: str,
    *,
    source_lang: str = "auto",
    target_lang: str,
    register: Optional[str] = None,
    client: Optional[vlm.ChatClient] = None,
    on_chunk_done: Optional[Callable[[int, int], None]] = None,
) -> TranslationResult:
    """The Task 1.4 pipeline: validate, chunk `text` at paragraph boundaries,
    translate each chunk in order (grounded on the KB for terminology), and
    reassemble. Safe to call directly (tests, scripts) without the FastAPI
    route -- the route only adds the Model-Manager lazy-load + idle-policy
    bookkeeping around this call.

    `on_chunk_done(done, total)`, when given, is called synchronously after
    EVERY chunk (service.py uses it to re-`touch()` the idle policy so a
    long, many-chunk document -- a book -- can't have its idle window expire
    out from under an in-flight translation).
    """
    target = normalize_language(target_lang)
    source = normalize_source_language(source_lang)
    normalized_register = normalize_register(register)
    chat_client = client if client is not None else vlm.get_client()
    source_code = source.code if source is not None else "auto"

    chunks = chunk_for_translation(text)
    if not chunks:
        return TranslationResult(
            translated_text="", source_lang=source_code, target_lang=target.code,
            chunk_count=0,
        )

    parts: List[str] = []
    sources: List[kb_client.GroundingSource] = []
    total = len(chunks)
    # Sequential, NOT concurrent: llama-server runs with --parallel 1 (a
    # single-user app), so parallel chat() calls would only queue behind
    # each other server-side with no speed benefit.
    for index, chunk in enumerate(chunks, start=1):
        piece = await translate_chunk(
            chunk, source=source, target=target, register=normalized_register,
            client=chat_client,
        )
        parts.append(piece.translated)
        sources.extend(piece.sources)
        log.info(
            "translate: chunk %d/%d done (%d chars -> %d chars%s)",
            index, total, len(chunk), len(piece.translated),
            ", grounded" if piece.grounded else "",
        )
        if on_chunk_done is not None:
            on_chunk_done(index, total)

    return TranslationResult(
        translated_text="\n\n".join(parts),
        source_lang=source_code,
        target_lang=target.code,
        chunk_count=total,
        sources=sources,
    )


# ---------------------------------------------------------------------------
# Wire (request/response) models
# ---------------------------------------------------------------------------


class TranslateRequest(BaseModel):
    """`{text, source_lang (auto ok), target_lang, register (formal/
    informal, optional)}` -- the exact shape `PHASE_1_TEXT_HUB.md` Task 1.4
    specifies. The Python attribute is `formality` -- `register` collides
    with an `ABCMeta`-inherited classmethod of the same name on every
    pydantic model class, which triggers a shadow warning -- but the JSON
    wire field stays exactly `register` via `alias`, so callers see the
    field name the design doc specifies."""

    model_config = ConfigDict(populate_by_name=True)

    text: str
    source_lang: str = "auto"
    target_lang: str
    formality: Optional[str] = Field(default=None, alias="register")


class TranslateResponse(BaseModel):
    translated_text: str
    source_lang: str
    target_lang: str
    # KB grounding sources (glossary/terminology documents that steered this
    # translation), for the UI's "grounded on: X" chips -- empty when the KB
    # had nothing relevant (or is empty), matching kb_client's automatic
    # fallback with zero user-visible difference otherwise.
    sources: List[dict] = Field(default_factory=list)
