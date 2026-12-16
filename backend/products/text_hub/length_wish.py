"""length_wish.py -- "make it twice as long" as a number (KI-240).

A language model doesn't know how long a text is, so "make it twice as long" turned 434
words into 457 and "shorten it to about half" 487 into 533. It does keep roughly to a
number that it is given. `wished_length` finds such a wish in what the user wrote and
says how many words that makes. It leans towards finding nothing: a wish that isn't there
would change a text that nobody wanted longer or shorter.
"""

from __future__ import annotations

import re
from typing import Callable, List, Optional, Tuple

_CJK_RE = re.compile("[ぁ-ゖァ-ヺ㐀-䶿一-鿿]")

# The result may be this far from the wish before it is asked for once more.
_LEAST, _MOST = 0.8, 1.25
# One reply of the model holds about this much; and no section gets shorter than that.
_LONGEST, _SHORTEST = 2000, 40


def length_of(text: str) -> Tuple[int, str]:
    """How long a text is, and in what: words, or characters where words aren't apart."""
    characters, words = len(_CJK_RE.findall(text or "")), len((text or "").split())
    return (characters, "characters") if characters > 2 * words else (words, "words")


def is_far_off(length: int, wished: int) -> bool:
    return not _LEAST * wished <= length <= _MOST * wished


# --- the parts of a wish --------------------------------------------------------------------

_ABOUT = r"(?:about |around |roughly |approximately |some )?"
_NUMBER = r"(\d{1,3}(?:[,.]\d{3})|\d+)"
_WORDS = r"(?:words?|wörtern?|mots|palabras|слов\w?|字|文字)"
_IT = r"(?:it|this|(?:the|this) (?:whole |entire )?(?:section|text|part|piece|passage|chapter))"
_SHORTEN = r"(?:shorten|condense|tighten|trim|cut|reduce|compress|bring|get)"
_LENGTHEN = r"(?:lengthen|expand|extend|increase|bring|get)"
_PART = r"(?:an? |one )?(half|third|quarter|fifth)"
_PERCENT = r"(\d{1,3}) ?(?:%|percent|per cent)"
# What follows when a verb is about the whole section: "cut it", "cut down to", but not
# "cut the second example".
_ALL_OF_IT = rf"(?= {_IT}\b| down\b| slightly\b| a (?:bit|little|lot)\b|[.,;!]|$| and\b)"
_ENDS = r"(?= and\b| but\b| please\b| with\b| than\b|[.,;!)]|$)"
_NOT_RE = re.compile(r"(?:\bnot|n['’]t|\bwithout|\bnever|\bno)\b(?:\W+\w+){0,3}\W*$", re.IGNORECASE)

_PARTS = {"half": 1 / 2, "third": 1 / 3, "quarter": 1 / 4, "fifth": 1 / 5}
_TIMES = {"twice": 2.0, "double": 2.0, "two times": 2.0, "three times": 3.0, "triple": 3.0, "four times": 4.0,
          "one and a half times": 1.5}


def _part(match: re.Match) -> float:
    said = match[1].lower()
    return _PARTS[said] if said in _PARTS else int(said) / 100


# What each wish makes of the present length, the plainest wishes first.
_WISHES: List[Tuple[str, Callable[[re.Match], float]]] = [
    (r"\bhalf (?:as long again|again as long)\b", lambda m: 1.5),
    (rf"\b({'|'.join(_TIMES)}) (?:as long|as many words|longer|(?:the|its)(?: present| current)? (?:length|size))\b",
     lambda m: _TIMES[m[1].lower()]),
    (rf"\b(double|triple) {_IT}{_ENDS}", lambda m: _TIMES[m[1].lower()]),
    (r"\b(\d(?:[.,]\d)?) ?(?:x|×|times) (?:as long|longer|(?:the|its) (?:length|size))", lambda m: float(m[1].replace(",", "."))),
    (rf"\bhalf (?:as long|as many words|(?:the|its)(?: present| current)? (?:length|size))\b|\bhalve {_IT}\b|\bcut {_IT} in (?:half|two)\b", lambda m: 0.5),
    (rf"\b(?:{_PART}|{_PERCENT}) longer\b", lambda m: 1 + (_PARTS[m[1].lower()] if m[1] else int(m[2]) / 100)),
    (rf"\b(?:{_PART}|{_PERCENT}) shorter\b", lambda m: 1 - (_PARTS[m[1].lower()] if m[1] else int(m[2]) / 100)),
    *((rf"\b{verbs}\b.{{0,40}}? {word} {_ABOUT}{amount}(?! ?(?:words|example|sentence|paragraph))", made)
      for amount in (_PART, _PERCENT) for verbs, word, made in (
          (_SHORTEN, "by", lambda m: 1 - _part(m)), (_LENGTHEN, "by", lambda m: 1 + _part(m)),
          (rf"(?:{_SHORTEN}|{_LENGTHEN})", "to", _part))),
    # Only a direction: the number is ours, enough to be seen.
    (rf"\b(?:slightly|somewhat|a (?:little|bit|little bit|touch)) longer\b|\b{_LENGTHEN} {_IT} (?:slightly|a (?:little|bit))", lambda m: 1.25),
    (rf"\b(?:slightly|somewhat|a (?:little|bit|little bit|touch)) shorter\b|\b{_SHORTEN} {_IT} (?:slightly|a (?:little|bit))", lambda m: 0.8),
    (rf"\b(?:much|a lot|far|considerably|significantly) longer{_ENDS}", lambda m: 2.0),
    (rf"\b(?:much|a lot|far|considerably|significantly) shorter{_ENDS}", lambda m: 0.5),
    (rf"(?:^\W*|\b(?:make|write|rewrite) {_IT} (?:\w+ (?:and|but) )?|\band )longer{_ENDS}", lambda m: 1.5),
    (rf"(?:^\W*|\b(?:make|write|rewrite|keep) {_IT} (?:\w+ (?:and|but) )?|\band )shorter{_ENDS}", lambda m: 0.67),
    (rf"\b(?:lengthen|expand|extend){_ALL_OF_IT}", lambda m: 1.5),
    (rf"\b(?:shorten|condense|tighten|trim|cut|compress){_ALL_OF_IT}", lambda m: 0.67),
    # The plain ones in the other languages of the app.
    (r"\bdoppelt so lang|\bdeux fois plus long|\bel doble de larg|\bв два раза длиннее|\bвдвое длиннее|两倍长|长一倍|倍の長さ", lambda m: 2.0),
    (r"\bhalb so lang|\bauf die hälfte|\bdeux fois plus court|\bde moitié|\ba la mitad|\bв два раза короче|\bвдвое короче|\bнаполовину|一半|半分", lambda m: 0.5),
    (r"\blänger\b|\bplus longue?\b|\bmás larg[oa]\b|\bдлиннее\b|更长|长一点|長く", lambda m: 1.5),
    (r"\bkürzer\b|\bkürze\b|\bplus courte?\b|\bmás cort[oa]\b|\bкороче\b|\bсократи|更短|短一点|缩短|短く", lambda m: 0.67),
]
_COMPILED = [(re.compile(pattern, re.IGNORECASE), made) for pattern, made in _WISHES]

_MORE_WORDS_RE = re.compile(rf"\badd (?:about |another )?{_NUMBER} (?:more )?{_WORDS}|{_NUMBER} (?:more {_WORDS}|{_WORDS} (?:more|longer))", re.I)
_FEWER_WORDS_RE = re.compile(rf"\b(?:cut|remove|drop) (?:about )?{_NUMBER} {_WORDS}|{_NUMBER} (?:fewer {_WORDS}|{_WORDS} (?:less|fewer|shorter))", re.I)
_SO_MANY_WORDS_RE = re.compile(
    rf"(?:\b(?:to|in|at|about|around|roughly|approximately|exactly|under|below|within|than|most|least|maximum|max|auf|etwa|höchstens|"
    rf"en|environ|unas|до|около|примерно)|大约|约|約) ?{_NUMBER}[ -]?{_WORDS}|{_NUMBER}[ -]?{_WORDS} (?:long|in (?:all|total))\b"
    rf"|^\W*{_NUMBER} ?{_WORDS}\W*$|\ban? {_NUMBER}[ -]?word (?:version|section|text)\b", re.I)
_AT_MOST_RE = re.compile(r"^(?:under|below|within|than|most|maximum|max|höchstens)\b", re.I)


def _said(match: re.Match) -> int:
    return int(re.sub(r"\D", "", next(group for group in match.groups() if group)))


def wished_length(instruction: str, now: int) -> Optional[int]:
    """How long the text should get, in the unit of `now` (`length_of`); None when
    `instruction` says nothing about it, or only that it shouldn't get longer."""
    instruction = " ".join((instruction or "").split())

    def found(pattern: re.Pattern) -> Optional[re.Match]:
        return next((m for m in pattern.finditer(instruction) if not _NOT_RE.search(instruction[:m.start()])), None)

    def sensible(length: float) -> int:
        return int(min(_LONGEST, max(_SHORTEST, round(length))))

    if now <= 0:
        return None
    for pattern, sign in ((_MORE_WORDS_RE, 1), (_FEWER_WORDS_RE, -1)):
        match = found(pattern)
        if match:
            return sensible(now + sign * _said(match))
    for match in _SO_MANY_WORDS_RE.finditer(instruction):
        # Not "a quotation in about 20 words", which is no length for a section.
        said = _said(match)
        if said >= max(_SHORTEST, 0.15 * now):
            kept = now <= said if _AT_MOST_RE.match(match[0]) else now >= said if match[0].lower().startswith("least") else False
            return None if kept else sensible(said)
    for pattern, made in _COMPILED:
        match = found(pattern)
        if match and made(match) > 0:
            return sensible(now * made(match))
    return None
