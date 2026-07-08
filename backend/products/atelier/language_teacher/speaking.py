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
"""

from __future__ import annotations

import difflib
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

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
    cause a spurious miss in the (approximate) word-level alignment."""
    norm = unicodedata.normalize("NFC", text or "").casefold()
    if language not in _CJK_LANGUAGES:
        norm = unicodedata.normalize("NFC", _strip_diacritics(norm))
    return norm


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
