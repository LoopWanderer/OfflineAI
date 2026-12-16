"""text_checks.py -- what can be seen about a model's text without a model.

The language model sometimes answers in the wrong language, gets stuck on a phrase,
stops halfway or writes what it has written before (KI-185, KI-186, KI-187). Nothing in
its reply says so. These checks find the plain cases, so that the caller can ask again,
or tell the user. They lean towards saying nothing: a doubtful text passes.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Dict, FrozenSet, Iterable, List, Optional, Set

# The commonest small words of each language: a text of some length is full of them.
_SMALL_WORDS: Dict[str, FrozenSet[str]] = {
    "english": frozenset("the of and to in is was that it he she with for as on his her at by this had not are "
                         "be from but they you have were which so its their an or if".split()),
    "spanish": frozenset("el la de que y en los las un una por con no su para es del al se lo como más pero sus "
                         "le ya o fue este ha sí porque esta entre cuando muy sin sobre era".split()),
    "french": frozenset("le la les de des et en un une du que qui dans est il elle pas pour sur au ce se ne avec "
                        "plus par sont cette mais ses sa son était vous nous je ou aux".split()),
    "german": frozenset("der die das und in den von zu mit sich ist des im nicht ein eine als auch es an dem war "
                        "er sie auf für wird sind so dass hat aus bei einen einer nach wie noch um ich "
                        # Without these "Dann solltest du sagen, was du meinst" was French (KI-238).
                        "du dir dich mir mich ihr wir".split()),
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


# ---------------------------------------------------------------------------
# Sentences
# ---------------------------------------------------------------------------

_ABBREVIATIONS = frozenset({"dr", "mr", "mrs", "ms", "st", "prof", "sgt", "capt", "lt"})
# A stop, with the quotation mark or bracket that closes after it. The full-width ones
# need no space behind them.
_STOP_RE = re.compile(r"[.!?…]+[\"'”’»)\]*_]*(?=\s|$)|[。！？]+[”’」』）]*")


def sentence_ends(text: str) -> Iterable[int]:
    """Where the sentences of `text` end. The stop in "Dr. Vale" ends none."""
    for match in _STOP_RE.finditer(text):
        words = text[:match.start()].split()[-1:]
        if match.group() != "." or not words or (
                len(words[0]) > 1 and words[0].strip("\"'“‘(").lower() not in _ABBREVIATIONS):
            yield match.end()


def to_last_sentence(text: str) -> str:
    """`text` up to the end of its last whole sentence; all of it when it has none."""
    ends = list(sentence_ends(text))
    return text[:ends[-1]] if ends else text


def _sentences(text: str) -> List[str]:
    found, start = [], 0
    for paragraph in re.split(r"\n\s*\n", text):
        start = 0
        for end in [*sentence_ends(paragraph), len(paragraph)]:
            if paragraph[start:end].strip():
                found.append(paragraph[start:end].strip())
            start = end
    return found


def _bare(sentence: str) -> str:
    """A sentence without its punctuation and capitals; "" for a short one, which may
    well come back ("She nodded.")."""
    words = re.sub(r"[\W_]+", " ", re.sub("['’]", "", sentence.lower())).split()
    long_enough = len(words) >= 6 or len(_HAN_RE.findall(sentence)) + len(_KANA_RE.findall(sentence)) >= 12
    return " ".join(words) if long_enough else ""


def known_sentences(text: str) -> Set[str]:
    """The sentences of `text` in the form `repeats` compares them in."""
    return {bare for sentence in _sentences(text) if (bare := _bare(sentence))}


class Repeats:
    """The sentences of a text that were used before, word for word."""

    def __init__(self, text: str, earlier: Set[str]) -> None:
        self.sentences: List[str] = []
        seen, used, total = set(earlier), 0.0, 0.0
        for sentence in _sentences(text):
            bare, length = _bare(sentence), size(sentence)
            total += length
            if bare and bare in seen:
                used += length
                self.sentences.append(sentence)
            elif bare:
                seen.add(bare)
        self.share = used / total if total else 0.0


def drop_repeated_paragraphs(text: str, earlier: Set[str]) -> str:
    """`text` without the paragraphs that were all used before, word for word."""
    seen, kept = set(earlier), []
    for paragraph in re.split(r"\n\s*\n", text):
        sentences = _sentences(paragraph)
        bare = [_bare(sentence) for sentence in sentences]
        known = sum(size(s) for s, b in zip(sentences, bare) if b and b in seen)
        if known >= 60 and known >= 0.9 * size(paragraph):
            continue
        kept.append(paragraph)
        seen.update(b for b in bare if b)
    return "\n\n".join(kept)


# ---------------------------------------------------------------------------
# What a sentence is about (KI-239, KI-237)
# ---------------------------------------------------------------------------

_LITTLE_WORDS = frozenset().union(*_SMALL_WORDS.values()) | frozenset(
    "who what when where why how which whose whom does did do done has been being into out up over after before about "
    "than then there them him me my your our i if can could will would must shall may one two more no any some all "
    "each other only just also while until through within between against during both again now still here".split())
_ENDINGS = ("ings", "ing", "edly", "ed", "ies", "es", "ly", "s", "e")


def _stem(word: str) -> str:
    """`word` without its commonest English ending, so that "opens" is "opened"."""
    word = re.sub("['’]s$", "", word)
    for ending in _ENDINGS:
        if word.endswith(ending) and len(word) - len(ending) >= 4:
            return word[:-len(ending)]
    return word


@lru_cache(maxsize=4096)
def content_words(text: str) -> FrozenSet[str]:
    """The words of `text` that say what it is about. Chinese and Japanese, which put no
    spaces between words, come as pairs of characters."""
    words = {_stem(word) for word in re.findall(r"[^\W\d_]+(?:['’]s)?|\d+", text.lower())
             if word not in _LITTLE_WORDS and (len(word) > 2 or word.isdigit())
             and not _HAN_RE.search(word) and not _KANA_RE.search(word)}
    for run in re.findall("[ぁ-ゖァ-ヺー㐀-䶿一-鿿]+", text):
        words |= {run[i:i + 2] for i in range(len(run) - 1)}
    return frozenset(words)


def told_before(event: str, earlier: Iterable[str], names: str = "") -> Optional[str]:
    """Which of `earlier` tells the same event as `event` in much the same words, if any.
    `names`: words that stand in every event of the story, such as its characters'."""
    common = content_words(names)
    words = content_words(event) - common
    for other in earlier:
        others = content_words(other) - common
        both = words & others
        if len(both) >= 4 and len(both) >= 0.6 * min(len(words), len(others)):
            return other
    return None


def sentences(text: str) -> List[str]:
    """The sentences of `text`, in order."""
    return _sentences(text)


def _loose(text: str) -> str:
    """`text` without its capitals, punctuation and spaces: what a quotation must share
    with the sentence it was copied from."""
    return re.sub(r"[\W_]+", "", text.lower())


def find_quote(quote: str, text: str) -> Optional[int]:
    """Which sentence of `text` (an index into `sentences(text)`) `quote` was copied from,
    or None when no such sentence stands there. Punctuation, quotation marks and one small
    slip of the pen are forgiven; a sentence put in other words is not."""
    wanted = _loose(quote)
    if len(wanted) < (6 if _HAN_RE.search(quote) or _KANA_RE.search(quote) else 15):
        return None
    found = _sentences(text)
    loose = [_loose(sentence) for sentence in found]
    for i, sentence in enumerate(loose):
        # The whole sentence, a good part of it, or it and the next ones.
        if sentence and (wanted in sentence or (sentence in wanted and wanted in "".join(loose[i:i + 4]))):
            return i
    best = max(range(len(found)), key=lambda i: SequenceMatcher(None, wanted, loose[i], autojunk=False).ratio(),
               default=None)
    if best is not None and SequenceMatcher(None, wanted, loose[best], autojunk=False).ratio() >= 0.93:
        return best
    return None


_ASKS_FOR_CHINESE_RE = re.compile(
    r"\b(?:chinese|mandarin|cantonese|japanese|chinesisch|japanisch|chinois|japonais|chino|japon[eé]s|китайск|японск)",
    re.IGNORECASE,
)


def _few_of(count: int, text: str) -> bool:
    return 5 * count < sum(c.isalpha() for c in text)


def stray_characters(text: str, allowed: str = "", book: str = "") -> str:
    """Chinese or Japanese characters in a book that is written in Latin or Cyrillic
    letters: a slip of the model (KI-210). Those in `allowed` are meant.

    `book`, what the user wrote about it, tells the language: none is a slip in a book
    that was asked for in Chinese or Japanese. In any other all of them are, also when a
    scene goes over to Chinese and stays there. Only where those languages are named in
    words ("write it in Chinese", "a Chinese merchant") the text itself has to tell: there
    a few characters among other letters are a slip, and a whole text of them isn't."""
    def cjk(c: str) -> bool:
        return bool(_HAN_RE.match(c) or _KANA_RE.match(c))

    if not _few_of(sum(map(cjk, book)), book) and any(map(cjk, book)):
        return ""
    strays = [c for c in text if cjk(c) and c not in allowed]
    if _ASKS_FOR_CHINESE_RE.search(book) and not _few_of(len(strays), text):
        return ""
    return "".join(strays)
