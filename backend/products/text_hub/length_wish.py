"""length_wish.py -- "make it twice as long" as a number (KI-240).

A language model doesn't know how long a text is, so "make it twice as long" turned 434
words into 457 and "shorten it to about half" 487 into 533. It does keep roughly to a
number that it is given. `wished_length` finds such a wish in what the user wrote and
says how many words that makes.

It leans towards finding nothing, because a wish that isn't there would cut a section to
which somebody only wanted to add a fact ("Add that the city cut its emissions by half").
So the instruction is taken apart into clauses, and a clause counts only when ALL of it is
a wish, and about the section: "shorten it", "cut by a third", "twice as long", but not
"cut the second example" or "twice as long as the old bridge". A clause that doesn't name
the section ("shorter") counts only where it can't belong to what is to be written.
"""

from __future__ import annotations

import re
from typing import Dict, List, NamedTuple, Optional, Tuple

_CJK_RE = re.compile("[ぁ-ゖァ-ヺ㐀-䶿一-鿿]")

# The result may be this far from the wish before it is asked for once more.
_LEAST, _MOST = 0.8, 1.25
# One reply of the model holds about this much; and no section gets shorter than that.
_LONGEST, _SHORTEST = 2000, 40
# A wish that only gives a direction: the number is ours, enough to be seen.
_LONGER = {"small": 1.25, "": 1.5, "big": 2.0}
_SHORTER = {"small": 0.8, "": 0.67, "big": 0.5}


def length_of(text: str) -> Tuple[int, str]:
    """How long a text is, and in what: words, or characters where words aren't apart."""
    characters, words = len(_CJK_RE.findall(text or "")), len((text or "").split())
    return (characters, "characters") if characters > 2 * words else (words, "words")


def is_far_off(length: int, wished: int) -> bool:
    return not _LEAST * wished <= length <= _MOST * wished


# ---------------------------------------------------------------------------
# Lengths: "twice as long", "a bit shorter", "about 300 words"
# ---------------------------------------------------------------------------


class _Wish(NamedTuple):
    times: float = 1.0   # of the present length
    plus: int = 0        # and so many words more or fewer
    words: int = 0       # or just this many
    at: str = ""         # "most" / "least": nothing to do when it is so already

    def of(self, now: int) -> Optional[int]:
        if self.words:
            if self.words < max(_SHORTEST, 0.15 * now):  # no length for a section
                return None
            if (self.at == "most" and now <= self.words) or (self.at == "least" and now >= self.words):
                return None
        length = self.words or now * self.times + self.plus
        return int(min(_LONGEST, max(_SHORTEST, round(length)))) if length > 0 else None


_PARTS = {"half": 1 / 2, "third": 1 / 3, "quarter": 1 / 4, "fifth": 1 / 5}
_TIMES = {"twice": 2.0, "double": 2.0, "two times": 2.0, "triple": 3.0, "three times": 3.0, "four times": 4.0}

_SMALL = (r"(?:slightly|somewhat|a (?:little(?: bit)?|bit|touch)|etwas|ein (?:bisschen|wenig)|un peu|un poco|"
          r"немного|чуть)")
_BIG = r"(?:much|a lot|far|considerably|significantly|viel|deutlich|beaucoup|bien|mucho|намного|гораздо|значительно)"
_LONG = r"(?:longer|länger|plus longs?|plus longues?|más larg[oa]s?|длиннее|подлиннее)"
_SHORT = r"(?:shorter|kürzer|plus courte?s?|más cort[oa]s?|короче|покороче)"
_ABOUT = (r"(?:(?:about|around|roughly|approximately|some|exactly|only|just|etwa|ungefähr|rund|environ|unas|unos|около|"
          r"примерно|大约|约|約) ?)?")
_NUMBER = r"(?P<number>\d{1,3}(?:[,.]\d{3})|\d+)"
_WORDS = r"(?:words?|wörtern?|mots|palabras|слов\w?|字|文字)"
_PART = r"(?:(?:an? |one )?(?P<part>half|third|quarter|fifth)|(?P<percent>\d{1,3}) ?(?:%|percent|per cent|prozent))"
_OF_IT = r"(?: (?:of )?(?:(?:its|the|that) (?:(?:present|current|original) )?(?:length|size)|the original|what it is|it))?"
_LENGTH = r"(?:the|its) (?:(?:present|current|original) )?(?:length|size)"

_LENGTHS: List[Tuple[str, str]] = [
    # what it says, and how it is read (`_read`)
    (rf"(?:(?P<small>{_SMALL}) |(?P<big>{_BIG}) )?(?:(?P<long>{_LONG})|(?P<short>{_SHORT}))", "direction"),
    (r"half (?:as long again|again as long)", "1.5"),
    (rf"(?P<times>{'|'.join(_TIMES)}|\d(?:[.,]\d)?(?: ?x| ?×| times)) (?:as long|as many words|longer|{_LENGTH})", "times"),
    (rf"half (?:as long|as many words|{_LENGTH})", "0.5"),
    (rf"{_PART} (?:(?P<long>longer)|(?P<short>shorter))", "part"),
    (r"doppelt so lang|deux fois plus long(?:ue)?|(?:el doble|dos veces más) de larg[oa]|вдвое длиннее|в два раза длиннее", "2"),
    (r"halb so lang|deux fois plus courte?|moitié moins long(?:ue)?|la mitad de larg[oa]|вдвое короче|в два раза короче", "0.5"),
    (rf"{_NUMBER} (?:more {_WORDS}|{_WORDS} (?:more|longer|länger))", "more"),
    (rf"{_NUMBER} (?:fewer {_WORDS}|{_WORDS} (?:fewer|less|shorter|kürzer))", "fewer"),
    (rf"(?:(?:to|in|with|at|auf|en|à|a|до|в) )?(?:(?P<most>at most|most|no more than|not more than|no longer than|not longer than|"
     rf"less than|up to|under|below|within|max(?:imum|\.)?|höchstens|maximal|au plus|como máximo|не более)|(?P<least>at least|"
     rf"more than|over|mindestens|au moins|al menos|не менее))? ?{_ABOUT}{_NUMBER} ?{_WORDS}(?: (?:long|lang|de long|de largo|"
     rf"in (?:all|total)))?", "words"),
    (rf"an? {_ABOUT}{_NUMBER}[ -]word (?:version|section|text)", "words"),
]


def _read(match: re.Match, how: str) -> _Wish:
    said = {name: value.lower() for name, value in match.groupdict().items() if value}
    number = int(re.sub(r"\D", "", said.get("number", "0")))
    if how == "direction":
        size = "small" if "small" in said else "big" if "big" in said else ""
        return _Wish((_LONGER if "long" in said else _SHORTER)[size])
    if how == "times":
        times = said["times"]
        return _Wish(_TIMES[times] if times in _TIMES else float(re.sub(r"[^\d.]", "", times.replace(",", "."))))
    if how == "part":
        part = _part(said)
        return _Wish(1 + part if "long" in said else 1 - part)
    if how in ("more", "fewer"):
        return _Wish(plus=number if how == "more" else -number)
    if how == "words":
        return _Wish(words=number, at="most" if "most" in said else "least" if "least" in said else "")
    return _Wish(float(how))


def _part(said: Dict[str, str]) -> float:
    return _PARTS[said["part"]] if "part" in said else int(said["percent"]) / 100


_LENGTHS_RE = [(re.compile(pattern, re.IGNORECASE), how) for pattern, how in _LENGTHS]


def _as_length(text: str) -> Optional[_Wish]:
    for pattern, how in _LENGTHS_RE:
        match = pattern.fullmatch(text)
        if match:
            return _read(match, how)
    return None


# ---------------------------------------------------------------------------
# One clause: "make it …", "shorten it by …", "cut to …", or only a length
# ---------------------------------------------------------------------------

_IT = (r"(?:(?:the|this) (?:whole |entire )?(?:section|text|part|piece|passage|chapter)(?: of the essay)?|it|this|"
       r"(?:den|diesen) (?:ganzen )?(?:abschnitt|text)|es|ihn|das|[cl]e texte|cette (?:section|partie)|la section|"
       r"(?:el|este) texto|(?:la|esta) (?:sección|parte)|-?l[eao]|(?:этот )?(?:раздел|текст)|его|её|это)")
_MAKE = (rf"(?:(?:make|write|rewrite|redo|keep|turn|get) {_IT}(?: to be| into)?|"
         rf"{_IT} (?:should|must|has to|needs to|can|could|may) (?:be|have|get|become)|i(?:['’]d like| would like| want| need) {_IT}(?: to be)?|"
         rf"(?:mach\w?|machen sie|schreibe?|schreiben sie) {_IT}|(?:rends|rendez|fais|écris|réécris)[ -]?{_IT}|"
         rf"(?:haz|hazl[oa]|escríbel[oa]|reescríbel[oa])(?: {_IT})?|(?:сделай|сделайте|напиши|напишите|перепиши)(?: {_IT})?)")
_SHORTEN = (r"(?:shorten|condense|tighten|trim|reduce|compress|cut|bring|get|kürzen?(?: sie)?|raccourcis(?:sez)?|acorta|acórta|"
            r"сократи(?:те)?|укороти(?:те)?)")
_LENGTHEN = (r"(?:lengthen|expand|extend|increase|verlängern?(?: sie)?|verlängere|erweitern?(?: sie)?|erweitere|allongez?|développez?|"
             r"alarga|alárga|amplía|удлини(?:те)?|расширь(?:те)?)")
_CHANGE_RE = re.compile(
    rf"(?:(?P<shorten>{_SHORTEN})|(?P<lengthen>{_LENGTHEN}))(?:[ -]?(?P<it>{_IT}|{_LENGTH}(?: of {_IT})?))?(?: down)?(?: (?P<how>.+))?", re.I)
_AMOUNT_RE = re.compile(rf"(?P<way>by|to|um|auf) {_ABOUT}(?:{_PART}{_OF_IT}|die (?P<half>hälfte))", re.IGNORECASE)
_BY_WORDS_RE = re.compile(rf"(?:by|um|de) {_ABOUT}{_NUMBER} {_WORDS}", re.IGNORECASE)
_IN_HALF_RE = re.compile(r"in (?:half|two)|de moitié|à la moitié|a la mitad|вдвое|наполовину", re.IGNORECASE)
_DOUBLE_RE = re.compile(rf"(?P<verb>double|triple|halve|verdopple|halbiere) (?:{_IT}|{_LENGTH}(?: of {_IT})?)", re.IGNORECASE)
_TOO_RE = re.compile(rf"{_IT}(?:['’]s| is| ist| est| es)? (?:(?P<small>{_SMALL}) |(?P<big>{_BIG}) )?(?:too|zu|trop|demasiado|слишком) "
                     r"(?:(?P<long>long|lang|longue|larg[oa]|длинный)|(?P<short>short|kurz|courte?|cort[oa]|короткий))", re.IGNORECASE)
_ADD_RE = re.compile(rf"(?P<verb>add|cut|remove|drop) {_ABOUT}(?:another )?{_NUMBER} (?:more )?{_WORDS}(?: (?:about|on|to|from|of) .+)?", re.I)
_WRITE_RE = re.compile(r"(?:(?:re)?write|summari[sz]e|keep|use|aim for|write it|sum it up) (?P<length>.+)", re.IGNORECASE)
_MAKE_RE = re.compile(rf"{_MAKE} (?P<length>.+)", re.IGNORECASE)

# How much a clause says by itself: it names the section, or it is an order with an amount,
# or it could as well be about something else.
_NAMES_IT, _AN_ORDER, _BARE = 3, 2, 1


def _clause(text: str) -> Optional[Tuple[_Wish, int]]:
    """The wish that `text` is, all of it, and how plainly; None when it isn't one."""
    if match := _MAKE_RE.fullmatch(text):
        wish = _as_length(match["length"])
        return (wish, _NAMES_IT) if wish else None
    if match := _TOO_RE.fullmatch(text):
        size = "small" if match["small"] else "big" if match["big"] else ""
        return _Wish((_SHORTER if match["long"] else _LONGER)[size]), _NAMES_IT
    if match := _DOUBLE_RE.fullmatch(text):
        return _Wish({"double": 2.0, "verdopple": 2.0, "triple": 3.0}.get(match["verb"].lower(), 0.5)), _NAMES_IT
    if match := _ADD_RE.fullmatch(text):
        number = int(re.sub(r"\D", "", match["number"]))
        return _Wish(plus=number if match["verb"].lower() == "add" else -number), _AN_ORDER
    if match := _CHANGE_RE.fullmatch(text):
        return _change(match)
    if match := _WRITE_RE.fullmatch(text):
        wish = _as_length(match["length"])
        return (wish, _AN_ORDER) if wish and wish.words else None
    wish = _as_length(text)
    return (wish, _BARE) if wish else None


def _change(match: re.Match) -> Optional[Tuple[_Wish, int]]:
    shorter, how = bool(match["shorten"]), match["how"]
    verb = (match["shorten"] or match["lengthen"]).lower()
    # "cut", "bring" and "get" are often something else: "bring it up", "prices cut by half".
    plain = verb in ("cut", "bring", "get")
    order = _NAMES_IT if match["it"] and not plain else _AN_ORDER
    if how is None:
        if verb in ("bring", "get", "reduce", "increase") or (plain and not match["it"]):
            return None
        return _Wish((_SHORTER if shorter else _LONGER)[""]), order if match["it"] else _BARE
    if re.fullmatch(_SMALL, how, re.IGNORECASE) or re.fullmatch(_BIG, how, re.IGNORECASE):
        size = "small" if re.fullmatch(_SMALL, how, re.IGNORECASE) else "big"
        return _Wish((_SHORTER if shorter else _LONGER)[size]), order if match["it"] else _BARE
    if _IN_HALF_RE.fullmatch(how):
        return (_Wish(0.5 if shorter else 2.0), order) if match["it"] or not plain else None
    if amount := _AMOUNT_RE.fullmatch(how):
        part = 0.5 if amount["half"] else _part({k: v.lower() for k, v in amount.groupdict().items() if v})
        if amount["way"].lower() in ("to", "auf"):
            return _Wish(part), order
        return _Wish(1 - part if shorter else 1 + part), order
    if words := _BY_WORDS_RE.fullmatch(how):
        number = int(re.sub(r"\D", "", words["number"]))
        return _Wish(plus=-number if shorter else number), order
    wish = _as_length(how)
    return (wish, order) if wish and wish.words else None


# Chinese and Japanese, where the same is said in one piece.
_CJK_WISHES: List[Tuple[re.Pattern, float]] = [(re.compile(
    rf"(?:请|請)?(?:(?:把|将)?(?:它|这一?[段节]|这部分|本节|これ|この(?:節|部分|文章))?[をは]?)(?:{what})(?:吧|一些|して|してください|に(?:して|してください))?"), times)
    for what, times in (
        (r"(?:写|改|扩写?|加)?(?:长|多)一倍|(?:写成?)?两倍长|扩写一倍|(?:2|２|二)倍の長さ", 2.0),
        (r"缩短(?:到)?一半|(?:写|改)?短一半|(?:精简|压缩)(?:到|成)?一半|半分(?:の長さ)?(?:に(?:短く|縮めて))?", 0.5),
        (r"(?:写|改)?(?:得)?长一[点些]|写(?:得)?更长|更长|扩写|加长|(?:もっと|もう少し|少し)?長く(?:書いて)?", 1.5),
        (r"(?:写|改)?(?:得)?短一[点些]|写(?:得)?更短|更短|缩短|精简|(?:もっと|もう少し|少し)?短く(?:書いて)?", 0.67),
    )]

# ---------------------------------------------------------------------------
# The whole instruction
# ---------------------------------------------------------------------------

_QUOTED_RE = re.compile(r"\"[^\"]*\"|“[^”]*”|„[^“”]*[“”]|«[^»]*»|「[^」]*」|(?<!\w)'[^']+'(?!\w)|(?<!\w)‘[^’]+’(?!\w)")
_SENTENCE_RE = re.compile(r"[.!?](?=\s|$)|[;\n。！？；]")
_JOINT_RE = re.compile(
    r"\s*(?:,(?!\d)|[:，：、]|\s[–—-]\s)\s*(?:(?:and|but|then|also|und|aber|et|mais|y|pero|и|но)\s+)*"
    r"|\s+(?:and|but|then|und|aber|et|mais|y|pero|и|но)\s+(?:(?:then|also)\s+)?", re.IGNORECASE)
_BEFORE_RE = re.compile(
    r"^(?:please|also|just|now|then|simply|(?:can|could|would) you(?: please)?|i(?:['’]d| would) like you to|i want you to|try to|"
    r"bitte|merci de|por favor|пожалуйста|,)\s+", re.IGNORECASE)
_AFTER_RE = re.compile(
    r"\s+(?:please|overall|instead|(?<!long )again|now|if (?:you can|possible)|bitte|por favor|пожалуйста|"
    r"(?:than|as) (?:it is|it was|now|before)\b.*|with .+|by (?!half\b)\w+ing\b.*|so (?:that|it|we|you|the) .+|for .+)$", re.IGNORECASE)
# Words that open what is to be written: what comes after them is content.
_CONTENT_RE = re.compile(
    r"\b(?:that|how|why|what|when|where|who|which|whether|if|because|dass|wie|warum|weil|ob|que|qu['’]|comment|pourquoi|cómo|"
    r"porque|что|как|почему)\b", re.IGNORECASE)
_MAKE_IT_RE = re.compile(rf"{_MAKE}\b", re.IGNORECASE)
_ONE_QUALITY_RE = re.compile(r"(?:(?:more|much|a bit|less) )?\w+", re.IGNORECASE)  # "clearer", "more concise"


def _counts(plainly: int, before: str, joint: str) -> bool:
    """Whether a wish may stand where it stands: `before` is what the sentence says up to
    it. "Describe how companies grow and expand" orders nothing about the section."""
    if not before:
        return True
    in_content = bool(_CONTENT_RE.search(before)) or ":" in joint or "：" in joint
    if plainly == _NAMES_IT:
        return not in_content or "," in joint
    if plainly == _AN_ORDER:
        return not in_content
    return bool(_MAKE_IT_RE.match(before) or _ONE_QUALITY_RE.fullmatch(before)) and not in_content


def wished_length(instruction: str, now: int) -> Optional[int]:
    """How long the text should get, in the unit of `now` (`length_of`); None when
    `instruction` says nothing about it, or only that it shouldn't get longer."""
    if now <= 0:
        return None
    text = _QUOTED_RE.sub(" … ", instruction or "")
    text = re.sub(r"\bone and a half times\b", "1.5 times", text, flags=re.IGNORECASE)
    for sentence in _SENTENCE_RE.split(text):
        sentence = " ".join(sentence.split())
        joints = list(_JOINT_RE.finditer(sentence))
        starts = [0, *(j.end() for j in joints)]
        ends = [*(j.start() for j in joints), len(sentence)]
        for i, (start, end) in enumerate(zip(starts, ends)):
            clause, before = sentence[start:end].strip(" ,"), sentence[: ends[i - 1]] if i else ""
            joint = joints[i - 1].group() if i else ""
            while (shorter := _AFTER_RE.sub("", _BEFORE_RE.sub("", clause)).strip()) != clause:
                clause = shorter
            found = _clause(clause) if clause else None
            if found and _counts(found[1], before, joint):
                length = found[0].of(now)
                if length is not None:
                    return length
            if not before:
                for pattern, times in _CJK_WISHES:
                    if pattern.fullmatch(clause):
                        return _Wish(times).of(now)
    return None
