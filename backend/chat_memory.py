"""chat_memory.py -- what the user said, kept in their own words (KI-182).

When a chat gets long, `backend/session.py` folds its oldest turns into a
summary that the chat model writes. The model's summary keeps the assistant's
long answers and drops the user's short facts (a name, a date, a booking
number), and since each summary replaces the one before it, a fact left out
once is gone for good. The assistant then answers wrongly, with no doubt shown.

So the user's own statements are not left to the model. Before a turn goes into
the summary, the sentences in which the user says something are copied here word
for word, and sent with every later message, above the model's summary of the
rest. Pure text work, no model:

* A question or an order ("What should I wear?", "Name one dish.") says nothing
  about the user and isn't kept, unless it contains a fact ("Is 1,850 euros
  enough for my trip?").
* A short answer is kept with the question it answers, or "the second one"
  would mean nothing later.
* The whole list has a token budget (`config.SESSION_USER_FACTS_MAX_TOKENS`).
  When it is full, the sentences that say least about the user go first (no
  name, no number, no "I" or "my"), the oldest of them before the newer ones;
  they are handed to the model for its summary. A long pasted text gets only a
  share of the budget, so it can't push the user's own facts out.

Telling a statement from a question is done with simple signs (punctuation,
numbers, capitals, words for "I" and "my" in the app's languages), so it is
rough. It errs towards keeping.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from backend import config

HEADING = (
    "What the user told you earlier in this conversation, in their own words "
    "(\"I\" is the user). Rely on it. Where two lines disagree, the later one is right."
)

# A message this long is more likely pasted than typed: it gets a share of the budget.
_LONG_MESSAGE_CHARS = 600
_LONG_MESSAGE_SHARE = 3  # a third
_LONGEST_ENTRY_CHARS = 400
# An answer this short needs its question to make sense.
_SHORT_ANSWER_CHARS = 60
_QUESTION_CHARS = 200

_WIDE = "ᄀ-ᇿ⺀-꓏가-힯豈-﫿＀-￯"
_WIDE_RE = re.compile(f"[{_WIDE}]")
_SENTENCE_END_RE = re.compile(r"(?<=[.!?…])[\"'”’)\]]*\s+|(?<=[。！？])|\n+")
_QUESTION_RE = re.compile(r"[?？;؟][\"'”’)\]]*$|[吗呢か]。?$")
_NUMBER_RE = re.compile(r"\d[\d.,:/-]*")
# A capital that doesn't start the sentence; "I" is not a name.
_NAME_RE = re.compile(r"(?<=[^\s.!?]\s)(?!I\b)[^\W\d_a-zß-öø-ÿа-я][\w'’-]*")

_SELF_WORDS = (
    "i i'm i've i'd i'll me my mine myself we we're we've our ours us "  # English
    "ich mein meine meinen meinem meiner meines mir mich wir unser unsere unseren uns "  # German
    "je moi mon ma mes nous notre nos "  # French
    "yo mi mis me soy estoy tengo vivo quiero necesito prefiero somos nuestro nuestra "  # Spanish
    "io mio mia miei mie sono ho vivo voglio noi nostro nostra "  # Italian
    "eu meu minha meus minhas sou tenho moro quero nós nosso nossa "  # Portuguese
    "ik mijn wij ons onze "  # Dutch
    "я мой моя моё мои мне меня мной мы наш наша нас нам"  # Russian
).split()
_SELF_RE = re.compile(
    r"(?<!\w)(?:" + "|".join(sorted(map(re.escape, set(_SELF_WORDS)), key=len, reverse=True)) + r")(?!\w)"
    r"|(?<!\w)j['’](?=\w)"
    r"|我|咱|私|僕|俺|わたし|ぼく"
    r"|(?<!\w)(?:저|제|나|내|우리)(?:는|가|의|를|도|에게)?(?!\w)",
    re.IGNORECASE,
)
# An order to the assistant, not a statement.
_ORDER_RE = re.compile(
    r"^(?:please\s+|now\s+|then\s+|also\s+|and\s+|ok(?:ay)?,?\s+)*"
    r"(?:answer|compare|continue|describe|draft|explain|find|fix|give|help|keep|list|make|name|reply|"
    r"rewrite|say|shorten|show|suggest|summari[sz]e|tell|translate|try|use|write)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class UserFact:
    """One sentence the user said. Sentences of one message share its `message`
    number and are shown on one line."""

    message: int
    text: str
    weight: int
    asked: str = ""  # the assistant's question it answers


def _tokens(text: str) -> int:
    """About how many tokens `text` takes. Chinese, Japanese and Korean take
    about one a character, which `session.estimate_tokens` doesn't count."""
    wide = len(_WIDE_RE.findall(text))
    return wide + int(math.ceil((len(text) - wide) / max(1, config.SESSION_CHARS_PER_TOKEN)))


def _cost(fact: UserFact) -> int:
    return _tokens(fact.text) + _tokens(fact.asked) + 2  # the list mark and the break


def clip(text: str, limit: int) -> str:
    """`text` cut at a word to `limit` characters, with a mark when cut."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    return (cut.rsplit(None, 1)[0] if " " in cut[limit // 2:] else cut).rstrip() + " …"


def sentences(text: str) -> List[str]:
    return [part.strip() for part in _SENTENCE_END_RE.split(text or "") if part and part.strip()]


def _weight(sentence: str) -> int:
    """How much `sentence` says about the user: 0 or less isn't worth keeping."""
    about_user = bool(_SELF_RE.search(sentence))
    facts = min(3, len(_NUMBER_RE.findall(sentence))) + min(3, len(_NAME_RE.findall(sentence)))
    weight = 1 + 2 * about_user + facts
    if _QUESTION_RE.search(sentence):
        return facts if about_user else 0  # "What should I wear?" tells nothing
    if _ORDER_RE.match(sentence):
        return facts if about_user else 0
    if not about_user and not facts and len(sentence.split()) < 3 and not _WIDE_RE.search(sentence):
        return 0  # "Hi.", "Thank you."
    return weight


def _question_before(previous: str) -> str:
    """The question that ends the assistant's message, or ""."""
    last = (sentences(previous) or [""])[-1]
    return clip(last, _QUESTION_CHARS) if _QUESTION_RE.search(last) else ""


def facts_in(message: str, number: int, *, previous: str = "") -> List[UserFact]:
    """The sentences of one user message worth keeping, in order. `previous` is
    the assistant's message before it."""
    message = (message or "").strip()
    asked = _question_before(previous)
    if asked and 0 < len(message) <= _SHORT_ANSWER_CHARS and not (
        _QUESTION_RE.search(message) or _ORDER_RE.match(message)
    ):
        return [UserFact(number, message, max(3, _weight(message)), asked)]
    found = [
        UserFact(number, clip(sentence, _LONGEST_ENTRY_CHARS), weight)
        for sentence in sentences(message)
        if (weight := _weight(sentence)) > 0
    ]
    if len(message) > _LONG_MESSAGE_CHARS:
        found, _ = _fit(found, config.SESSION_USER_FACTS_MAX_TOKENS // _LONG_MESSAGE_SHARE)
    return found


def _fit(facts: Sequence[UserFact], budget: int) -> Tuple[List[UserFact], List[UserFact]]:
    """`facts` split into what fits `budget` tokens and what doesn't, both in
    their order. The lightest go first, the oldest of equals before the newer."""
    total = sum(map(_cost, facts))
    dropped = set()
    for index in sorted(range(len(facts)), key=lambda i: (facts[i].weight, i)):
        if total <= budget:
            break
        dropped.add(index)
        total -= _cost(facts[index])
    return (
        [fact for i, fact in enumerate(facts) if i not in dropped],
        [fact for i, fact in enumerate(facts) if i in dropped],
    )


def remember(
    known: Sequence[UserFact], turns: Sequence[object], *, budget: Optional[int] = None
) -> Tuple[List[UserFact], List[UserFact]]:
    """Add what the user says in `turns` (`session.ChatTurn`s, oldest first) to
    `known`. Returns the list that fits the budget, and what had to leave it.
    A sentence said before moves to its newest place, as the later line counts."""
    budget = config.SESSION_USER_FACTS_MAX_TOKENS if budget is None else int(budget)
    facts = list(known)
    number = facts[-1].message if facts else 0
    previous = ""
    for turn in turns:
        if turn.role == "user":
            number += 1
            new = facts_in(turn.content, number, previous=previous)
            said = {(fact.text.casefold(), fact.asked) for fact in new}
            facts = [fact for fact in facts if (fact.text.casefold(), fact.asked) not in said] + new
        previous = turn.content if turn.role == "assistant" else ""
    return _fit(facts, budget)


def lines(facts: Sequence[UserFact]) -> List[str]:
    """One line per message, oldest first."""
    result: List[str] = []
    last = None
    for fact in facts:
        if fact.asked:
            result.append(f"- (Asked: {fact.asked}) {fact.text}")
        elif fact.message == last:
            glue = "" if _WIDE_RE.match(result[-1][-1]) else " "
            result[-1] += glue + fact.text
        else:
            result.append(f"- {fact.text}")
        last = None if fact.asked else fact.message
    return result


def render(facts: Sequence[UserFact]) -> str:
    """The block that goes above the model's summary, or ""."""
    return "\n".join([HEADING, *lines(facts)]) if facts else ""
