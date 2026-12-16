"""translate.py -- service-style Translation (Task 1.4).

`01_PROJECT_DESIGN.md` §3.2 "Service-style" and §7.2 (the seven languages:
English, Spanish, French, German, Russian, Chinese, Japanese). This module
is the translation ENGINE `backend/products/text_hub/service.py`'s
`POST /api/text_hub/translate` route calls into -- it owns everything
translation-specific (the language registry, paragraph chunking, prompt
construction, and the reassembly), mirroring how `personas.py` and
`kb_client.py` are the logic modules the chat route calls into. The route
itself only adds the Model-Manager lazy-load and idle-policy bookkeeping
(service policy: load on submit, unload on leaving the product / ~5-min idle),
exactly like every other feature handler in this product.

Pipeline, per `translate()` call:

1. **Validate** `target_lang` (one of the seven), `source_lang` ("auto" or
   one of the seven), and `register` ("formal"/"informal"/absent).
2. **Chunk** the input at paragraph boundaries (`chunk_for_translation`) so
   book-length text is never sent to the VLM in one prompt -- a single
   oversized paragraph falls back to sentence-level, then hard-char
   splitting, so the pipeline always makes progress.
3. **Settle the names** (`_settle_names`, one model call, only for a text of
   several chunks): the names that come back through the text get one
   translation, which every chunk is told, so the White Rabbit doesn't turn
   into a hare halfway (KI-185).
4. **Translate each chunk, IN ORDER** (never concurrently -- llama-server is
   started with `--parallel 1`, so concurrent requests would only queue
   behind each other with no benefit): build a translation-only prompt,
   call the VLM, clean the reply, and **check it** (`what_is_wrong`): its
   language, its length, whether it got stuck or was cut off. A bad one is
   asked for again in firmer words, then in smaller pieces; what is still
   wrong after that is told to the user (`TranslationResult.notes`).
5. **Reassemble** the translated chunks with the same blank-line paragraph
   separator they were split on.

Translation does NOT use the Knowledge Base (owner decision, 2026-12-08: only
the Chatbot and the Essay Writer may ground on it, behind a toggle). It used to
ground each chunk on the KB for glossary terminology; that was removed.

Sandbox note (`dev_phases/01_SANDBOX_WORKFLOW.md` §2): every step above is
pure Python / calls the established `vlm.ChatClient` interface, so it runs FOR
REAL here against the sandbox `MockVLMClient` -- chunking, reassembly,
language/register validation, the Model-Manager lazy-load, and the idle policy
are all genuinely exercised. Only the *quality* of the generated translation
(real Qwen2.5-VL) is deferred to Phase 8 (`docs/DEFERRED_VERIFICATION.md`).
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from backend import config, vlm
from backend.products.text_hub import text_checks

log = logging.getLogger("offline_ai.text_hub.translate")


# ---------------------------------------------------------------------------
# The seven supported languages (01_PROJECT_DESIGN.md §7.2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Language:
    """One supported language: `code` is the canonical wire id (also what
    the frontend's `<select>` already sends, e.g. "german"); `display` and
    `native` (its own name for itself) are used in the VLM prompt; `aliases`
    are additional accepted spellings/ISO codes normalized to `code`."""

    code: str
    display: str
    native: str
    aliases: FrozenSet[str] = field(default_factory=frozenset)


_LANGUAGES: List[Language] = [
    Language("english", "English", "English", frozenset({"en", "eng"})),
    Language("spanish", "Spanish", "español", frozenset({"es", "spa", "castilian"})),
    Language("french", "French", "français", frozenset({"fr", "fra", "fre"})),
    Language("german", "German", "Deutsch", frozenset({"de", "ger", "deu"})),
    Language("russian", "Russian", "русский", frozenset({"ru", "rus"})),
    Language("chinese", "Chinese", "中文", frozenset({"zh", "chi", "zho", "mandarin"})),
    Language("japanese", "Japanese", "日本語", frozenset({"ja", "jpn"})),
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
# Where an oversized paragraph may be split: after a sentence, or at a line
# break. An ASCII stop ends a sentence only when a space follows, so `3.14`,
# `1,234.56` and `example.com` stay whole (KI-013); the full-width stops
# (。！？) need none, so an unbroken Chinese or Japanese paragraph still splits.
_SENTENCE_END_RE = re.compile(
    r"[.!?]+[\"'”’»)\]]*(?=\s)"
    r"|[。！？]+[\"'”’」』）】]*"
    r"|(?=\s*\n)"
)
_GAP_RE = re.compile(r"\s*")
_LIST_NUMBER_RE = re.compile(r"(?:^|\n)\s*\d+$")  # "1." opening a list item ends nothing
_NUMBER_TAIL_RE = re.compile(r"\d(?:[\d.,:/]*)$")

# Written without spaces between sentences.
_UNSPACED = frozenset({"chinese", "japanese"})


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
    return [chunk for chunk, _gap in chunks_with_gaps(text, max_chars=max_chars)]


def chunks_with_gaps(
    text: str, *, max_chars: Optional[int] = None
) -> List[Tuple[str, str]]:
    """`chunk_for_translation`'s chunks, each with what stood between it and the
    chunk before: a paragraph break, or, inside a split paragraph, the spaces or
    the line break of the source ("" where it had none)."""
    if max_chars is None:
        # Chinese and Japanese take about a token for each character, not for each
        # four: sized like English, a part's translation ran into its length limit.
        chars_per_token = len(text) / max(1, _estimate_tokens(text))
        max_chars = config.TRANSLATE_CHUNK_MAX_TOKENS * chars_per_token
    max_chars = max(1, int(max_chars))

    chunks: List[Tuple[str, str]] = []
    whole = False
    for para in split_paragraphs(text):
        if len(para) > max_chars:
            pieces = _split_oversized_paragraph(para, max_chars)
            chunks.append((pieces[0][0], PARAGRAPH_BREAK))
            chunks.extend(pieces[1:])
            whole = False
            continue
        if chunks and whole and len(chunks[-1][0]) + len(PARAGRAPH_BREAK) + len(para) <= max_chars:
            chunks[-1] = (f"{chunks[-1][0]}{PARAGRAPH_BREAK}{para}", chunks[-1][1])
        else:
            chunks.append((para, PARAGRAPH_BREAK))
        whole = True  # the last chunk holds whole paragraphs, so another may join it
    return chunks


PARAGRAPH_BREAK = "\n\n"


def _sentences(paragraph: str) -> List[Tuple[str, str]]:
    """`paragraph` cut after each sentence and at each line break, as (text, the
    whitespace after it). Joined up again they are the paragraph."""
    out: List[Tuple[str, str]] = []
    start = 0
    for match in _SENTENCE_END_RE.finditer(paragraph):
        end = match.end()
        if end <= start:
            continue
        if match.group().startswith(".") and _LIST_NUMBER_RE.search(paragraph[start:match.start()]):
            continue
        gap = _GAP_RE.match(paragraph, end).group()
        out.append((paragraph[start:end], gap))
        start = end + len(gap)
    if start < len(paragraph):
        out.append((paragraph[start:], ""))
    return out


def _wrap(sentence: str, max_chars: int) -> List[Tuple[str, str]]:
    """Last resort for one sentence over the budget: cut it at a space where there
    is one, and never inside a number that fits. Same shape as `_sentences`."""
    out: List[Tuple[str, str]] = []
    rest = sentence
    while len(rest) > max_chars:
        window = rest[:max_chars]
        cut = max_chars
        if not rest[cut].isspace():
            space = max(window.rfind(" "), window.rfind("\t"))
            number = _NUMBER_TAIL_RE.search(window) if rest[cut] in "0123456789.,:/" else None
            if space > 0:
                cut = space
            elif number is not None and number.start() > 0:
                cut = number.start()
        piece = rest[:cut].rstrip()
        after = rest[len(piece):]
        gap = _GAP_RE.match(after).group()
        out.append((piece, gap))
        rest = after[len(gap):]
    if rest:
        out.append((rest, ""))
    return out


def _split_oversized_paragraph(paragraph: str, max_chars: int) -> List[Tuple[str, str]]:
    """A single paragraph longer than the budget: pack whole sentences up to
    the limit, keeping what stood between them (single line breaks included,
    KI-013). A single sentence still over budget is wrapped (`_wrap`). Returns
    (piece, the gap before it)."""
    parts: List[Tuple[str, str]] = []
    for sentence, gap in _sentences(paragraph.strip()):
        wrapped = _wrap(sentence, max_chars) if len(sentence) > max_chars else [(sentence, "")]
        parts.extend(wrapped[:-1])
        parts.append((wrapped[-1][0], gap))

    pieces: List[Tuple[str, str]] = []
    gap_before = ""
    for part, gap_after in parts:
        if pieces and len(pieces[-1][0]) + len(gap_before) + len(part) <= max_chars:
            pieces[-1] = (f"{pieces[-1][0]}{gap_before}{part}", pieces[-1][1])
        else:
            pieces.append((part, gap_before))
        gap_before = gap_after
    return pieces


def _joint(before: str, gap: str, after: str, target: Language) -> str:
    """What goes between the translations of two chunks: the source's own line or
    paragraph break, else a space, or nothing in a language that writes none.
    `before` and `after` are the source chunks: a word cut in two (a very long
    URL) is put back together."""
    if "\n" in gap:
        return gap
    if not gap and before[-1:].isascii() and after[:1].isascii() \
            and before[-1:].isalnum() and after[:1].isalnum():
        return ""
    return "" if target.code in _UNSPACED else " "


# ---------------------------------------------------------------------------
# Prompting -- written to be correct for the REAL VLM, not just the mock
# ---------------------------------------------------------------------------
# "translation only in the output -- no commentary" is a hard requirement
# (PHASE_1_TEXT_HUB.md Task 1.4), so the system prompt is entirely about the
# translation task.


def _register_clause(register: Optional[str]) -> str:
    if register == "formal":
        return " Use a formal, polite register."
    if register == "informal":
        return " Use an informal, casual register."
    return ""


def _in_words(language: Language) -> str:
    """"Japanese (日本語)": its own name too, so that it isn't taken for a neighbour."""
    return language.display if language.native == language.display else f"{language.display} ({language.native})"


def build_system_prompt(
    source: Optional[Language], target: Language, register: Optional[str],
    names: Optional[Dict[str, str]] = None,
) -> str:
    """The translation instruction. `source=None` means "auto" -- the model
    detects the source language itself. `names`: how to translate the names in
    this part."""
    source_clause = (
        f"from {source.display} " if source is not None
        else "(auto-detecting the source language) "
    )
    return (
        "You are a professional, faithful translator.\n"
        f"Translate the user's text {source_clause}into {_in_words(target)}."
        f"{_register_clause(register)}\n"
        "Preserve the original meaning, facts, names, numbers, and "
        "formatting (paragraph breaks, lists) exactly -- do not summarize, "
        "add, or omit content.\n"
        "Output ONLY the translated text: no preamble, no explanations, no "
        "quotation marks around it, and no notes about your choices."
        + _names_clause(names)
    )


def _names_clause(names: Optional[Dict[str, str]]) -> str:
    if not names:
        return ""
    listed = "\n".join(f"{name} = {translated}" for name, translated in names.items())
    return ("\nAlways translate these names like this, with the endings the grammar needs:\n" + listed)


# What the model is told, before the text, when its first try was no good. Asked the
# same way again it makes the same mistake (KI-185: Chinese for Japanese, 4 of 4).
def _firm_request(chunk: str, target: Language) -> str:
    script = {"japanese": " Use hiragana and katakana as Japanese does.",
              "russian": " Use Cyrillic letters."}.get(target.code, "")
    return (f"Translate the whole text below into {_in_words(target)}, to its last sentence. "
            f"Write only in {target.display}.{script}\n\n{chunk}")


_CJK_RE = re.compile("[\u3000-\u30ff\u3400-\u9fff\uff00-\uffef]")


def _estimate_tokens(text: str) -> int:
    """Dependency-free rough token count: ceil(chars / chars-per-token), as
    `session.estimate_tokens` does, with a token for each Chinese or Japanese
    character."""
    cjk = len(_CJK_RE.findall(text))
    return int(math.ceil(cjk + (len(text) - cjk) / max(1, config.KB_CHARS_PER_TOKEN)))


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
# Per-chunk translation (the VLM call)
# ---------------------------------------------------------------------------


@dataclass
class ChunkTranslation:
    translated: str
    problem: str = ""  # what is still wrong with it, in words for the user


def _build_chunk_messages(chunk: str, *, system: str) -> List[dict]:
    """The messages for one chunk's translation call: the translation-only
    system prompt and the chunk itself (no Knowledge Base context)."""
    return [
        vlm.make_text_message("system", system),
        vlm.make_text_message("user", chunk),
    ]


# A part is in the wrong language when at least this share of it is. A verse or a
# motto that stays in the original is less than that, and no reason to translate the
# part again or to warn anybody (KI-238); a paragraph that was forgotten is more.
_WRONG_LANGUAGE_SHARE = 0.10


def what_is_wrong(chunk: str, translated: str, *, source: Optional[Language], target: Language,
                  cut_off: bool = False) -> str:
    """What can be seen to be wrong with a translation, in words that go on from "this
    part ..."; "" when nothing is (KI-185)."""
    if not translated.strip():
        return "came back empty"
    if text_checks.is_stuck(translated) and not text_checks.is_stuck(chunk):
        return "repeats a phrase over and over"
    came_from = source.code if source is not None else text_checks.language_of(chunk)
    other: Counter = Counter()  # how much of it is in which other language
    for passage in split_paragraphs(translated):
        language = text_checks.language_of(passage)
        if passage in chunk and language != came_from:
            continue  # a quotation in a third language, left as it is
        if language not in (None, target.code):
            other[language] += text_checks.size(passage)
    whole = text_checks.language_of(translated)
    if not other and whole not in (None, target.code) and (whole == came_from or translated.strip() not in chunk):
        other[whole] = text_checks.size(translated)  # many short paragraphs, none of which tells
    for language, size in other.most_common(1):
        if size >= _WRONG_LANGUAGE_SHARE * text_checks.size(translated):
            how = "was left in" if language == came_from else "came back in"
            return f"{how} {LANGUAGES[language].display}"
    if cut_off:
        return "stops before its end"
    said = text_checks.size(chunk)
    if said >= 150 and text_checks.size(translated) < 0.45 * said:
        return "is much shorter than the original"
    return ""


async def translate_chunk(
    chunk: str,
    *,
    source: Optional[Language],
    target: Language,
    register: Optional[str],
    client: vlm.ChatClient,
    names: Optional[Dict[str, str]] = None,
    may_split: bool = True,
) -> ChunkTranslation:
    """Translate ONE chunk and check it. One call when the first try is good. Otherwise
    a second, firmer one, and then, for a chunk with more than one sentence, the same in
    pieces of about a third: up to about ten calls for a chunk that stays bad."""
    present = {name: translated for name, translated in (names or {}).items() if name in chunk}
    system = build_system_prompt(source, target, register, present)
    room = _max_output_tokens(chunk)

    async def attempt(request: str, **settings) -> ChunkTranslation:
        reply = await client.chat(_build_chunk_messages(request, system=system), **settings)
        translated = _clean_output(reply)
        problem = "" if vlm.is_canned(client) else what_is_wrong(
            chunk, translated, source=source, target=target, cut_off=vlm.ran_out_of_room(reply))
        if problem:
            log.info("translate: a part of %d characters %s", len(chunk), problem)
        return ChunkTranslation(translated, problem)

    first = await attempt(chunk, max_tokens=room, temperature=0.2)
    if not first.problem:
        return first
    stuck = text_checks.is_stuck(first.translated)
    second = await attempt(
        _firm_request(chunk, target), temperature=0.4,
        max_tokens=room if stuck else min(2 * room, config.TRANSLATE_MAX_OUTPUT_TOKENS),
        **({"repeat_penalty": 1.15} if stuck else {}),
    )
    if not second.problem:
        return second
    pieces = chunks_with_gaps(chunk, max_chars=max(200, len(chunk) // 3)) if may_split else []
    if len(pieces) > 1:
        parts = [await translate_chunk(piece, source=source, target=target, register=register, client=client,
                                       names=names, may_split=False) for piece, _gap in pieces]
        return ChunkTranslation(
            _join(pieces, [part.translated for part in parts], target),
            next((part.problem for part in parts if part.problem), ""),
        )
    kept = second if second.translated.strip() else first
    return ChunkTranslation(text_checks.unstick(kept.translated), kept.problem)


def _join(pieces: List[Tuple[str, str]], translations: List[str], target: Language) -> str:
    """The translations of `pieces` (from `chunks_with_gaps`), put together again."""
    joined = translations[0]
    for i in range(1, len(pieces)):
        joined += _joint(pieces[i - 1][0], pieces[i][1], pieces[i][0], target) + translations[i]
    return joined


# ---------------------------------------------------------------------------
# The same name all through the text
# ---------------------------------------------------------------------------

# One or more words with a capital, after a word without one or a comma: not the first
# of a sentence, which has a capital anyway.
_NAME_RE = re.compile(r"(?<=[^\W\d_A-ZÀ-ÞА-Я][ ,])[ ]?((?:[A-ZÀ-ÞА-Я][^\W\d_]+(?:['’-][^\W\d_]+)*)"
                      r"(?: [A-ZÀ-ÞА-Я][^\W\d_]+(?:['’-][^\W\d_]+)*)*)")
_MOST_NAMES = 40


def find_names(chunks: List[str], source_code: Optional[str]) -> List[str]:
    """The names that come back in more than one of `chunks`, the commonest first. They
    are told by their capitals, so there are none to find in Chinese and Japanese, and
    in German, where every noun has one, only names of two words and more."""
    if source_code in _UNSPACED:
        return []
    words = Counter(re.findall(r"[^\W\d_]+", " ".join(chunks)))
    found = {re.sub("['’]s$", "", name) for chunk in chunks for name in _NAME_RE.findall(chunk)}

    def is_name(name: str) -> bool:
        if " " in name:
            return True
        # "The" after an opening quote, or a SHOUTED word, is no name.
        return source_code != "german" and not name.isupper() and words[name] > words[name.lower()]

    counts = {name: sum(name in chunk for chunk in chunks) for name in found if is_name(name)}
    repeated = [name for name, parts in counts.items() if parts > 1]
    return sorted(repeated, key=lambda name: (-counts[name], name))[:_MOST_NAMES]


async def _settle_names(
    chunks: List[str], *, source: Optional[Language], target: Language, client: vlm.ChatClient,
) -> Dict[str, str]:
    """One translation for each name that comes back through the text: one model call.
    {} when there are none, or when the answer is no use."""
    if vlm.is_canned(client) or len(chunks) < 2:
        return {}
    code = source.code if source is not None else text_checks.language_of(chunks[0])
    names = find_names(chunks, code)
    if not names:
        return {}
    reply = await client.chat([
        vlm.make_text_message("system", (
            f"You prepare a translation into {_in_words(target)}. For each name in the list, say how it "
            "is written in the translation: translate it if it is a speaking name or has a usual "
            f"{target.display} form, else keep it or spell it as {target.display} does. Answer with one "
            "line for each name, as: name = translation. Nothing else.")),
        vlm.make_text_message("user", "\n".join(names)),
    ], max_tokens=min(1024, 60 + 25 * len(names)), temperature=0.1)
    settled: Dict[str, str] = {}
    for line in reply.splitlines():
        name, equals, translated = line.partition("=")
        name, translated = name.strip(" -*•\t"), translated.strip()
        if equals and name in names and 0 < len(translated) <= 80:
            settled.setdefault(name, translated)
    log.info("translate: %d of %d names settled", len(settled), len(names))
    return settled


# ---------------------------------------------------------------------------
# The end-to-end pipeline
# ---------------------------------------------------------------------------


@dataclass
class TranslationResult:
    translated_text: str
    source_lang: str  # canonical code, or "auto" if detection was requested
    target_lang: str  # canonical code
    chunk_count: int
    notes: List[str] = field(default_factory=list)  # parts that may be wrong, for the user


def _note(index: int, total: int, chunk: str, problem: str) -> str:
    begins = " ".join(chunk.split())
    begins = begins if len(begins) <= 60 else begins[:60].rstrip() + "…"
    if total == 1:
        return f"This translation {problem}, also when the AI was asked again. Please check it."
    return (f"Part {index} of {total} {problem}, also when the AI was asked again. Please check it. "
            f"It begins: “{begins}”")


async def translate(
    text: str,
    *,
    source_lang: str = "auto",
    target_lang: str,
    register: Optional[str] = None,
    client: Optional[vlm.ChatClient] = None,
    on_chunk_done: Optional[Callable[[int, int], None]] = None,
    on_progress: Optional[Callable[["TranslationResult", int, int], None]] = None,
) -> TranslationResult:
    """The Task 1.4 pipeline: validate, chunk `text` at paragraph boundaries,
    translate each chunk in order, and reassemble. Safe to call directly (tests, scripts) without the FastAPI
    route -- the route only adds the Model-Manager lazy-load + idle-policy
    bookkeeping around this call.

    `on_chunk_done(done, total)`, when given, is called synchronously after
    EVERY chunk (service.py uses it to re-`touch()` the idle policy so a
    long, many-chunk document -- a book -- can't have its idle window expire
    out from under an in-flight translation). `on_progress(so_far, done,
    total)` is called before the first chunk and after every one, with the
    translation as far as it goes.
    """
    target = normalize_language(target_lang)
    source = normalize_source_language(source_lang)
    normalized_register = normalize_register(register)
    chat_client = client if client is not None else vlm.get_client()
    source_code = source.code if source is not None else "auto"

    with_gaps = chunks_with_gaps(text)
    chunks = [chunk for chunk, _gap in with_gaps]
    if not chunks:
        return TranslationResult(
            translated_text="", source_lang=source_code, target_lang=target.code,
            chunk_count=0,
        )

    parts: List[str] = []
    notes: List[str] = []
    total = len(chunks)

    def so_far() -> TranslationResult:
        return TranslationResult(
            translated_text=_join(with_gaps[:len(parts)], parts, target) if parts else "",
            source_lang=source_code, target_lang=target.code, chunk_count=total, notes=list(notes),
        )

    if on_progress is not None:
        on_progress(so_far(), 0, total)
    names = await _settle_names(chunks, source=source, target=target, client=chat_client)
    # Sequential, NOT concurrent: llama-server runs with --parallel 1 (a
    # single-user app), so parallel chat() calls would only queue behind
    # each other server-side with no speed benefit.
    for index, chunk in enumerate(chunks, start=1):
        piece = await translate_chunk(
            chunk, source=source, target=target, register=normalized_register,
            client=chat_client, names=names,
        )
        parts.append(piece.translated)
        if piece.problem:
            notes.append(_note(index, total, chunk, piece.problem))
        log.info(
            "translate: chunk %d/%d done (%d chars -> %d chars)%s",
            index, total, len(chunk), len(piece.translated), f": {piece.problem}" if piece.problem else "",
        )
        if on_chunk_done is not None:
            on_chunk_done(index, total)
        if on_progress is not None:
            on_progress(so_far(), index, total)
    return so_far()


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
    """`notes`: what the user should check, e.g. a part that came back in the
    wrong language also when the model was asked again (KI-185)."""

    translated_text: str
    source_lang: str
    target_lang: str
    notes: List[str] = Field(default_factory=list)
