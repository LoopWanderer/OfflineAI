"""wording.py -- which language a text is in, and what a flashcard may show.

The chat model sometimes answers in the wrong language: titles and picture
descriptions in the language being taught, or a Russian "translation" in the
English course (KI-199, KI-220). FLUX draws what an English description says and
little else, so a wrong one gives a wrong picture.

No language-detection package is installed, and on texts of two to ten words one
would guess anyway. Two plain signs are used instead:

  * the script: Cyrillic, Chinese and Japanese letters can't be mistaken;
  * for languages in Latin letters, the small words nearly every phrase has ("the",
    "with" / "ein", "mit" / "una", "con") and letters English doesn't use (ß, ñ).

A picture description has to show that it is English (`is_surely_english`): one
without a single English word is refused, whatever language it is in. Everywhere else
only a text that shows it is NOT English is refused: "Market Basics" has no small words.
"""

from __future__ import annotations

import re
from typing import NamedTuple, Optional

# The small words of a sentence and the ones that explain grammar. "in", "on" and "a"
# exist in other languages too; a sentence of those has more of its own words.
_ENGLISH = frozenset("""
a an the and or of to with without in on at by for from into onto over under near
behind between beside next inside outside above below through across around up down
is are was were be been being has have had do does did can could will would should must
may might it its this that these those there here he she they we you i him her them us
his their your my our who whose which what when where how why not no one two three four
five some many several each every other another both more most very as if than then so
because while before after about like
use used uses using say says said mean means meaning word words verb verbs noun nouns
adjective adjectives article articles preposition prepositions pronoun pronouns definite
indefinite masculine feminine neuter singular plural tense sentence sentences form forms add show shows describe describes
something someone people person learn learners
""".split())

# English words that Spanish, French and German don't have: the sign that an example
# sentence was written in English by mistake.
_ONLY_ENGLISH = frozenset("""
the of and with is are you your this that these those my to for from it its her his they
would like have we what where when there been were should
""".split())

# The small words of the three languages taught in Latin letters. Words that are also
# English ("man", "hat", "was", "son", "pour", "plus") are left out on purpose.
_FOREIGN = frozenset("""
der die das den dem des ein eine einen einem einer eines und oder mit auf von vom zu zum
zur im ist sind nicht wird werden wir ich sie auch bei nach unter durch aus dass wenn
vor diese dieser dieses diesem diesen kein keine haben sich wie
el la los las un una unos unas y de del que con por para en es se su sus al lo como muy
este esta estos estas cuando donde sobre entre hay
le les une du et ou est sont dans avec sur ce cette ces qui au aux il elle nous vous je
tu pas sans chez
""".split())

# Accented words that are English too.
_LOANWORDS = frozenset("""
café cafés résumé cliché clichés crème brûlée purée jalapeño jalapeños fiancé fiancée
naïve piñata façade soufflé entrée à décor sautéed sauté crêpe crêpes
""".split())

_WORD = re.compile(r"[^\W\d_]+")
# French shortens these before a vowel: l'eau, d'un, s'il, qu'il.
_ELISION = re.compile(r"(?<![^\W\d_])(?:l|d|j|c|n|s|m|t|qu)['’](?=[^\W\d_]{2})", re.I)
# What stands in quotes is quoted: a word of the language taught, inside an English sentence.
_QUOTED = re.compile(
    r"(?<!\w)'[^'\n]+'(?!\w)|\"[^\"\n]+\"|“[^”\n]+”|„[^“”\n]+[“”]|‘[^’\n]+’(?!\w)|«[^»\n]+»|「[^」\n]+」"
)


# A list of such words is what an English grammar note is about: "Articles: der, die, das".
_LISTED = re.compile(
    r"(?<![^\W\d_])(?:{0})(?:\s*(?:[,/&]\s*(?:and\s|or\s)?|and\s|or\s)\s*(?:{0}))+(?![^\W\d_])".format(
        "|".join(sorted(_FOREIGN, key=len, reverse=True))), re.I)


def without_quotes(text: str) -> str:
    """The text without the words it only mentions, in quotes or as a list."""
    return _LISTED.sub(" ", _QUOTED.sub(" ", text or ""))


class Letters(NamedTuple):
    """How many letters of each script a text has."""

    latin: int
    cyrillic: int
    han: int
    kana: int
    other: int

    @property
    def foreign(self) -> int:
        return self.cyrillic + self.han + self.kana + self.other


def letters(text: str) -> Letters:
    latin = cyrillic = han = kana = other = 0
    for ch in text or "":
        code = ord(ch)
        if not ch.isalpha():
            continue
        if code < 0x250 or 0x1E00 <= code <= 0x1EFF or 0xFF21 <= code <= 0xFF5A:
            latin += 1
        elif 0x400 <= code <= 0x52F:
            cyrillic += 1
        elif 0x3040 <= code <= 0x30FF or 0xFF66 <= code <= 0xFF9D:
            kana += 1
        elif 0x3400 <= code <= 0x9FFF or 0xF900 <= code <= 0xFAFF or 0x20000 <= code <= 0x3FFFF:
            han += 1
        else:
            other += 1
    return Letters(latin, cyrillic, han, kana, other)


def _signs(text: str) -> tuple:
    """(words that are English, words that are German, French or Spanish)"""
    words = _WORD.findall((text or "").lower())
    english = sum(w in _ENGLISH for w in words)
    foreign = sum(w in _FOREIGN or (not w.isascii() and w not in _LOANWORDS) for w in words)
    foreign += len(_ELISION.findall(text or "")) + sum(ch in "¿¡" for ch in text or "")
    return english, foreign


def is_surely_english(text: str) -> bool:
    """True when the text has English words, more of them than of other languages, and
    no letter of another script. For picture descriptions."""
    if letters(text).foreign:
        return False
    english, foreign = _signs(text)
    return english > foreign


def is_not_english(text: str, *, quotes_allowed: bool = True) -> bool:
    """True when the text shows that it is in another language. Words quoted in an
    English sentence don't count, nor does a short text that shows nothing either way."""
    if quotes_allowed:
        text = without_quotes(text)
    count = letters(text)
    if count.foreign and (not quotes_allowed or count.foreign >= count.latin):
        return True
    english, foreign = _signs(text)
    # "Use der, die or das before a noun" is English: the rule's own words outnumber them.
    return foreign > 0 and foreign >= 2 * english


def is_not_in(text: str, language: str, *, sentence: bool = False) -> bool:
    """True when the text shows that it is not in `language`, one of the seven taught.
    Single words in Latin letters show nothing, so only a `sentence` is tested for English."""
    count = letters(text)
    if language == "ru":
        return count.cyrillic <= count.latin or bool(count.han or count.kana or count.other)
    if language == "zh":
        return count.han <= count.latin or bool(count.kana or count.cyrillic or count.other)
    if language == "ja":
        return count.han + count.kana <= count.latin or bool(count.cyrillic or count.other)
    if not count.latin or count.foreign:
        return True
    if language == "en":
        return is_not_english(text, quotes_allowed=False)
    if not sentence:
        return False
    only_english = sum(w in _ONLY_ENGLISH for w in _WORD.findall(text.lower()))
    return only_english > _signs(text)[1]


# ===========================================================================
# What a flashcard may show
# ===========================================================================

_NEGATED = re.compile(
    r"[,;.]?\s*\b(?:no|without(?:\s+any)?|free of)\s+(?:visible\s+)?"
    r"(?:text|words?|letters?|signs?|writing|labels?|captions?)"
    r"(?:\s*(?:,|or|and)\s*(?:no\s+)?(?:text|words?|letters?|signs?|writing|labels?|captions?))*"
    r"(?:\s+(?:in|on)\s+(?:the|it)(?:\s+(?:image|picture))?)?", re.I)
_LETTERING = re.compile(
    r"\b(?:signs?|signpost|text|words?|lettering|written|label(?:s|led|ed)?|caption(?:s|ed)?|"
    r"inscription|saying|says|titled|speech bubbles?|alphabet|(?:that|which|it) reads|"
    # A postman has letters and a child is writing; only lettering is ruled out.
    r"(?:the|big|large|bold|block|colou?rful) letters|writing on)\b", re.I)
_BEINGS = re.compile(
    r"\b(?:people|persons?|man|men|woman|women|boys?|girls?|child|children|kids?|baby|friends?|"
    r"family|families|couple|mother|father|parents?|grand\w+|brothers?|sisters?|teacher|students?|"
    r"waiter|waitress|travell?ers?|tourists?|neighbou?rs?|colleagues?|guests?|hands?|someone)\b", re.I)
_ABSTRACT = re.compile(
    r"\b(?:greetings?|farewell|goodbye|hello|politeness|gratitude|concept|idea|notion|"
    r"expression|phrase|feeling|meaning|symbol(?:i[sz]ing)?)\b", re.I)

# A greeting can't be drawn, people who greet each other can. The first pattern that
# fits the English meaning wins, so the longer ones come first.
_SCENES = (
    (r"good night", "a parent waving good night from the door to a child lying in bed, a moon in the window"),
    (r"good evening", "two people waving at each other under a street lamp at dusk"),
    (r"good morning", "two neighbours waving at each other in front of their houses at sunrise"),
    (r"good (?:day|afternoon)", "two people waving at each other on a sunny street"),
    (r"good ?bye|bye|see you|farewell|until (?:later|tomorrow|next time)",
     "a person waving from a train window to a friend on the platform"),
    (r"hello|hi|hey|greetings?|welcome", "two smiling people waving at each other"),
    (r"thank(?:s| you)(?: very much| a lot)?|many thanks",
     "a smiling person receiving a gift from a friend with both hands"),
    (r"(?:i'?m |i am )?sorry|excuse me|pardon(?: me)?",
     "a person with a hand on the heart apologising to another person after spilling a drink"),
    (r"please", "a child politely holding out both hands to a person with a plate of cookies"),
    (r"you'?re welcome|you are welcome|my pleasure",
     "a person smiling kindly while handing a bag to a thankful neighbour"),
    (r"yes", "a smiling person nodding with a thumb up"),
    (r"no", "a person shaking the head with crossed arms"),
    (r"how are you(?: doing| today)?|nice to meet you|pleased to meet you",
     "two smiling people shaking hands"),
)
_SCENES = tuple((re.compile(rf"\W*(?:{pattern})\W*(?:\(.*\))?\W*", re.I), scene) for pattern, scene in _SCENES)


def _scene_for(meaning: str) -> Optional[str]:
    """The scene for a greeting; "good morning / hello" counts as its first part."""
    first = re.split(r"[/;,]| or ", meaning or "")[0]
    return next((scene for pattern, scene in _SCENES if pattern.fullmatch(first)), None)


def picture_problem(prompt: str, meaning: str = "") -> Optional[str]:
    """What is wrong with a flashcard's picture description, in words for the chat
    model, or None. A lesson on the word "sign" may show one, hence `meaning`."""
    if not is_surely_english(prompt):
        return "must be one sentence in English, starting with 'A', 'An' or 'Two'"
    asked = _NEGATED.sub("", prompt)
    meant = {w.lower().rstrip("s") for w in _WORD.findall(meaning or "")}
    lettering = [w for w in _LETTERING.findall(asked) if w.lower().split()[-1].rstrip("s") not in meant]
    if lettering or _QUOTED.search(asked):
        return "must not ask for a sign, letters or words in the picture"
    if _ABSTRACT.search(asked) and not _BEINGS.search(asked):
        return "must be something that can be drawn, for a greeting two people waving"
    return None


def picture_prompt(prompt: str, meaning: str) -> str:
    """The description to draw: the model's own where it is usable, else one made from
    the word's English meaning. A greeting without people in it gets its scene."""
    prompt, meaning = " ".join((prompt or "").split()), " ".join((meaning or "").split())
    usable = picture_problem(prompt, meaning) is None
    scene = _scene_for(meaning)
    if scene and not (usable and _BEINGS.search(prompt)):
        return scene
    if usable:
        return prompt
    meaning = re.sub(r"\s*\(.*?\)", "", re.split(r"[/;]", meaning)[0]).strip(" .,!?\"'")
    if not meaning or letters(meaning).foreign:
        return prompt  # nothing better to go by
    if meaning.lower().startswith("to "):
        return f"a person starting {meaning[0].lower()}{meaning[1:]}"
    return f"a simple, clear picture of {meaning}"
