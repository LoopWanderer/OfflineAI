"""speaking.py -- speaking practice: word-level pronunciation feedback (Task 6.2).

`01_PROJECT_DESIGN.md` §7.2 item 1: "speaking practice via faster-whisper with
word-level feedback. Honest note: offline pronunciation scoring is approximate."
The flow the module supports:

    show the target sentence  ->  the user records (shared recorder)  ->
    faster-whisper transcribes (LANGUAGE-PINNED)  ->  align the transcript to
    the target WORD-BY-WORD (simple normalized-token alignment)  ->  render
    per-word ✓/✗ feedback, with the exact honest note.

This module owns the alignment + feedback (pure Python -- it runs FOR REAL in
the sandbox and is the "sensible word-level feedback" the Done-when asks for);
the transcription itself is `audio_studio/stt.transcribe(..., language=...)`,
driven by the service through the Model Manager. The honesty is not decorative:
we do a normalized *token* alignment, never a phoneme model, so the verbatim
note (`config.LANGUAGE_TEACHER_PRONUNCIATION_NOTE`) is returned with every
result and shown in the UI.

Alignment: normalize both sides (NFC + casefold + strip punctuation), tokenize
(whitespace for Latin/Cyrillic scripts; per-character for the space-less CJK
scripts, since offline word segmentation would need another model), then diff
the two token sequences with `difflib.SequenceMatcher`. A target token inside
an "equal" block is a hit (✓); everything else is a miss (✗). The score is the
hit fraction. This is intentionally simple and transparent -- consistent with
the honest framing that it is approximate.

The same sounds can be written in more than one way, and whisper picks one
(KI-067). Chinese: characters that are read the same count as the same, so
simplified and traditional writing match (国/國), and so do words that only
differ on paper (他/她); a wrong tone is still a miss. That needs `pypinyin`,
which the voice engine brings along; without it only equal characters match.
Japanese: katakana and hiragana match. A word in kanji against the same word in
kana doesn't: that takes a dictionary of readings, which the app doesn't have.
"""

from __future__ import annotations

import difflib
import functools
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional

from backend import config

log = logging.getLogger("offline_ai.atelier.language_teacher.speaking")

# The verbatim honest-limit note (pinned wording, §7.2 / Task-6.2 prompt).
PRONUNCIATION_NOTE = config.LANGUAGE_TEACHER_PRONUNCIATION_NOTE

# Languages whose script has no spaces between words -> tokenize per character.
_CJK_LANGUAGES = frozenset({"zh", "ja"})

# A run of characters that count as one Latin/Cyrillic "word" token.
_WORD_RE = re.compile(r"\w+", re.UNICODE)


class SpeakingError(RuntimeError):
    """Base class for everything this module raises."""


# ---------------------------------------------------------------------------
# Normalization + tokenization
# ---------------------------------------------------------------------------


def _strip_diacritics(text: str) -> str:
    """Drop combining marks (accents) so 'cómo' == 'como' -- whisper transcripts
    are inconsistent about accents, and this is WORD-level, approximate feedback
    (the honest note says so). NOT applied to CJK, where combining marks
    (Japanese dakuten: か vs が) are phonemic and distinguish real words."""
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def normalize_text(text: str, language: str = "") -> str:
    """NFC + casefold; for non-CJK also fold diacritics, so accents/case never
    cause a spurious miss in the (approximate) word-level alignment. For CJK,
    full-width and half-width forms become the ordinary ones (NFKC), and for
    Japanese katakana becomes hiragana (the same sounds)."""
    if language not in _CJK_LANGUAGES:
        norm = unicodedata.normalize("NFC", text or "").casefold()
        return unicodedata.normalize("NFC", _strip_diacritics(norm))
    norm = unicodedata.normalize("NFKC", text or "").casefold()
    if language == "ja":
        norm = norm.translate(_KATAKANA_TO_HIRAGANA)
    return norm


# U+30A1..U+30F6 and the two repeat marks have a hiragana twin 0x60 lower; the
# long-vowel mark (ー) has none and stays.
_KATAKANA_TO_HIRAGANA = {code: code - 0x60 for code in (*range(0x30A1, 0x30F7), 0x30FD, 0x30FE)}


def tokenize(text: str, language: str) -> List[str]:
    """Split `text` into comparison tokens. For CJK (zh/ja) each non-space
    character is a token (no offline word segmenter); otherwise words are runs
    of word-characters (accents folded), so punctuation and spacing never
    create phantom tokens."""
    norm = normalize_text(text, language)
    if language in _CJK_LANGUAGES:
        # Keep CJK ideographs / kana; drop whitespace + punctuation.
        return [ch for ch in norm if not ch.isspace() and _is_word_char(ch)]
    return _WORD_RE.findall(norm)


def _is_word_char(ch: str) -> bool:
    if ch.isalnum():
        return True
    # Treat CJK/kana blocks as word characters (isalnum already covers most,
    # but be explicit for safety across Python builds).
    category = unicodedata.category(ch)
    return category.startswith("L") or category.startswith("N")


# ---------------------------------------------------------------------------
# Chinese: which characters sound the same (KI-067)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _pypinyin():
    """The `pypinyin` module, or None where it isn't installed."""
    try:
        import pypinyin
    except ImportError:
        log.info("speaking: pypinyin is not installed -- Chinese is compared character by character")
        return None
    return pypinyin


@functools.lru_cache(maxsize=4096)
def _all_readings(char: str) -> FrozenSet[str]:
    """Every way `char` can be read ("chang2", "zhang3"); empty if it isn't Chinese."""
    lib = _pypinyin()
    found = lib.pinyin(char, style=lib.Style.TONE3, heteronym=True, errors="ignore") if lib else []
    return frozenset(found[0]) if found else frozenset()


def _readings_here(tokens: List[str]) -> List[str]:
    """How each character is read in this sentence ("" if it isn't Chinese)."""
    lib = _pypinyin()
    if lib is None:
        return [""] * len(tokens)
    readings = lib.lazy_pinyin("".join(tokens), style=lib.Style.TONE3, errors=lambda other: [""] * len(other))
    return readings if len(readings) == len(tokens) else [""] * len(tokens)


def _can_be_read(reading: str, readings: FrozenSet[str]) -> bool:
    """Is `reading` one of `readings`? A light syllable ("fa" in 头发) has no tone
    of its own, so it agrees with every tone."""
    if not reading:
        return False
    return reading in readings or any(
        reading.rstrip("1234") == other.rstrip("1234") and not (reading[-1].isdigit() and other[-1].isdigit())
        for other in readings
    )


def _chinese_hits(target: List[str], transcript: List[str]) -> List[bool]:
    """Which target characters were said: the longest run of matches in order, where
    two characters match if they are equal, or if each can be read the way the other
    is read in its sentence."""
    read_target, read_transcript = _readings_here(target), _readings_here(transcript)

    def same(i: int, j: int) -> bool:
        return target[i] == transcript[j] or (
            _can_be_read(read_target[i], _all_readings(transcript[j]))
            and _can_be_read(read_transcript[j], _all_readings(target[i]))
        )

    rows, columns = len(target), len(transcript)
    matches = [[same(i, j) for j in range(columns)] for i in range(rows)]
    longest = [[0] * (columns + 1) for _ in range(rows + 1)]  # from (i, j) to the end
    for i in range(rows - 1, -1, -1):
        for j in range(columns - 1, -1, -1):
            longest[i][j] = (longest[i + 1][j + 1] + 1 if matches[i][j]
                             else max(longest[i + 1][j], longest[i][j + 1]))
    hits = [False] * rows
    i = j = 0
    while i < rows and j < columns:
        if matches[i][j]:
            hits[i] = True
            i, j = i + 1, j + 1
        elif longest[i + 1][j] >= longest[i][j + 1]:
            i += 1
        else:
            j += 1
    return hits


# ---------------------------------------------------------------------------
# Word-level alignment
# ---------------------------------------------------------------------------


@dataclass
class WordFeedback:
    """Per-target-word verdict. `ok` is the ✓/✗; `word` is the ORIGINAL target
    word (not the normalized token) so the UI shows what the learner should
    say."""

    index: int
    word: str
    ok: bool

    def to_public(self) -> Dict[str, Any]:
        return {"index": self.index, "word": self.word, "ok": self.ok}


@dataclass
class SpeakingFeedback:
    """The full result of one speaking attempt."""

    target: str
    transcript: str
    language: str
    words: List[WordFeedback]
    score: float  # 0..100, hit fraction of target words
    matched: int
    total: int
    note: str = PRONUNCIATION_NOTE
    backend: str = "mock"  # which whisper ran (mock | real)

    def to_public(self) -> Dict[str, Any]:
        return {
            "target": self.target,
            "transcript": self.transcript,
            "language": self.language,
            "words": [w.to_public() for w in self.words],
            "score": round(self.score, 1),
            "matched": self.matched,
            "total": self.total,
            "note": self.note,
            "backend": self.backend,
        }


def _original_target_words(target: str, language: str) -> List[str]:
    """The target words to display, in order -- the SAME segmentation as
    `tokenize` but preserving the original (un-normalized) surface form."""
    if language in _CJK_LANGUAGES:
        return [ch for ch in (target or "") if not ch.isspace() and _is_word_char(ch)]
    return _WORD_RE.findall(target or "")


def align(target: str, transcript: str, language: str) -> List[WordFeedback]:
    """Word-by-word alignment of `transcript` onto `target`. Returns one
    `WordFeedback` per target word (in order), ✓ when that target token is part
    of an 'equal' block against the transcript tokens, ✗ otherwise."""
    display_words = _original_target_words(target, language)
    target_tokens = tokenize(target, language)
    transcript_tokens = tokenize(transcript, language)

    # Guard: display + normalized token counts can only diverge if a surface
    # word normalized to empty (e.g. stray punctuation). Re-derive display from
    # the token count so indices always line up.
    if len(display_words) != len(target_tokens):
        display_words = target_tokens

    if language == "zh":
        hits = _chinese_hits(target_tokens, transcript_tokens)
    else:
        hits = [False] * len(target_tokens)
        matcher = difflib.SequenceMatcher(a=target_tokens, b=transcript_tokens, autojunk=False)
        for tag, i1, i2, _j1, _j2 in matcher.get_opcodes():
            if tag == "equal":
                for i in range(i1, i2):
                    hits[i] = True

    return [
        WordFeedback(index=i, word=display_words[i] if i < len(display_words) else target_tokens[i], ok=hit)
        for i, hit in enumerate(hits)
    ]


def evaluate(
    target: str,
    transcript: str,
    language: str,
    *,
    backend: str = "mock",
) -> SpeakingFeedback:
    """Produce the full `SpeakingFeedback` for one attempt. Pure + deterministic
    -- this is what the tests drive with a known good match and a known off
    match, and what the service returns after transcription."""
    if language not in config.LANGUAGE_TEACHER_LANGUAGES:
        raise SpeakingError(
            f"unsupported language '{language}' -- must be one of "
            f"{sorted(config.LANGUAGE_TEACHER_LANGUAGES)}"
        )
    if not (target or "").strip():
        raise SpeakingError("target sentence must not be empty")
    words = align(target, transcript, language)
    total = len(words)
    matched = sum(1 for w in words if w.ok)
    score = (100.0 * matched / total) if total else 0.0
    log.info(
        "speaking: %s attempt -- %d/%d word(s) matched (%.0f%%, backend=%s)",
        language, matched, total, score, backend,
    )
    return SpeakingFeedback(
        target=target,
        transcript=transcript,
        language=language,
        words=words,
        score=score,
        matched=matched,
        total=total,
        backend=backend,
    )
