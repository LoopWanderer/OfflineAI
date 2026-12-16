"""text_checks.py -- what can be seen about a model's text without a model.

The language model sometimes answers in the wrong language, gets stuck on a phrase or
stops halfway (KI-185, KI-186). Nothing in its reply says so. These checks find the
plain cases, so that the caller can ask again, or tell the user. They lean towards
saying nothing: a doubtful text passes.
"""

from __future__ import annotations

import re
from typing import Dict, FrozenSet, Optional

# The commonest small words of each language: a text of some length is full of them.
_SMALL_WORDS: Dict[str, FrozenSet[str]] = {
    "english": frozenset("the of and to in is was that it he she with for as on his her at by this had not are "
                         "be from but they you have were which so its their an or if".split()),
    "spanish": frozenset("el la de que y en los las un una por con no su para es del al se lo como más pero sus "
                         "le ya o fue este ha sí porque esta entre cuando muy sin sobre era".split()),
    "french": frozenset("le la les de des et en un une du que qui dans est il elle pas pour sur au ce se ne avec "
                        "plus par sont cette mais ses sa son était vous nous je ou aux".split()),
    "german": frozenset("der die das und in den von zu mit sich ist des im nicht ein eine als auch es an dem war "
                        "er sie auf für wird sind so dass hat aus bei einen einer nach wie noch um ich".split()),
}

_KANA_RE = re.compile("[ぁ-ゖァ-ヺ]")
_HAN_RE = re.compile("[㐀-䶿一-鿿]")
_CYRILLIC_RE = re.compile("[Ѐ-ӿ]")
_WORD_RE = re.compile(r"[^\W\d_]+")


def _only_chinese(char: str) -> bool:
    """A character that Japanese doesn't use, such as 们 or 这."""
    try:
        char.encode("shift_jis")
        return False
    except UnicodeEncodeError:
        return True


def language_of(text: str) -> Optional[str]:
    """Which of the app's seven languages `text` is written in, by its script and its
    small words; None when it's too short or too mixed to tell."""
    kana, han = len(_KANA_RE.findall(text)), _HAN_RE.findall(text)
    cjk = kana + len(han)
    cyrillic = len(_CYRILLIC_RE.findall(text))
    words = _WORD_RE.findall(text.lower())
    latin = sum(len(w) for w in words if w[0] < "ɐ")
    # One Chinese character says about as much as three Latin letters.
    if cjk * 3 > latin + cyrillic:
        if kana > cjk * 0.1:
            return "japanese"
        if cjk >= 15 or (cjk >= 4 and not kana and any(map(_only_chinese, han))):
            return "chinese"
        return None
    if cyrillic > latin:
        return "russian" if cyrillic >= 12 else None
    if len(words) < 8:
        return None
    score = {code: sum(w in small for w in words) / len(words) for code, small in _SMALL_WORDS.items()}
    best, second = sorted(score, key=score.get, reverse=True)[:2]
    return best if score[best] >= 0.15 and score[best] > 1.3 * score[second] else None


# The same phrase at least eight times in a row, or the same passage at least four times.
_STUCK_RES = (re.compile(r"(.{1,80}?)\1{7,}", re.DOTALL), re.compile(r"(.{60,400}?)\1{3,}", re.DOTALL))


def _stuck(text: str) -> Optional[re.Match]:
    for pattern in _STUCK_RES:
        for match in pattern.finditer(text):
            if len(match.group()) >= 24 and any(c.isalnum() for c in match.group(1)):
                return match  # not a ruled line or a row of dots
    return None


def is_stuck(text: str) -> bool:
    """Whether `text` says the same thing over and over, word for word."""
    return _stuck(text) is not None


def unstick(text: str) -> str:
    """`text` with each phrase that is said over and over said once."""
    while (match := _stuck(text)) is not None:
        text = text[:match.start()] + match.group(1) + text[match.end():]
    return text


def size(text: str) -> float:
    """How much `text` says, comparable between languages: letters, with a Chinese or
    Japanese character counted as two and a half."""
    cjk = len(_KANA_RE.findall(text)) + len(_HAN_RE.findall(text))
    return sum(c.isalnum() for c in text) + 1.5 * cjk
