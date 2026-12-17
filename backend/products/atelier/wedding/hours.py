"""hours.py -- the hours a note names, beside the hours a budget line counts (KI-213).

The language model writes both: "At least four waiters for 4 hours each" into the note, and
1 as the hours of the sum. Nobody can say from here which of them is right, so the line is
only marked (`choices.mark_hours`) and the couple looks at it; no number changes.

`differ(item)` says whether the note names another number of hours. Most of it is about what
is NOT meant: "4 waiters", "from 4 pm", "à 16 h", "34 euros an hour", "2 hours before the
ceremony". Where it isn't clear, nothing is marked. Seven languages, pure Python.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, NamedTuple, Optional

from backend.products.atelier.wedding import budget

_WORDS: Dict[str, int] = {}
for _row in (
    "one two three four five six seven eight nine ten eleven twelve",
    "eine zwei drei vier fünf sechs sieben acht neun zehn elf zwölf",
    "une deux trois quatre cinq six sept huit neuf dix onze douze",
    "una dos tres cuatro cinco seis siete ocho nueve diez once doce",
    "один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать",
    "одного двух трёх четырёх пяти шести семи восьми девяти десяти одиннадцати двенадцати",
    "одного двух трех четырех пяти шести семи восьми девяти десяти одиннадцати двенадцати",
    "一 二 三 四 五 六 七 八 九 十 十一 十二",
    "一 两 三 四 五 六 七 八 九 十 十一 十二",
    "一 兩 三 四 五 六 七 八 九 十 十一 十二",
):
    _WORDS.update((_word, _n) for _n, _word in enumerate(_row.split(), start=1))
_ASIAN = "一二两兩三四五六七八九十百"


def _any(*patterns: str) -> str:
    return "(?:" + "|".join(patterns) + ")"


# Not the 00 of "16:00 hours", nor the 4 of "1.4" or the 2 of "4 1/2".
NUMBER = _any(
    r"(?<!\d)(?<!\d[.,:/])\d{1,3}(?:[.,]\d{1,2})?",
    rf"(?<![{_ASIAN}\d])" + _any(*sorted((w for w in _WORDS if w[0] in _ASIAN), key=len, reverse=True)),
    r"\b" + _any(*sorted((w for w in _WORDS if w[0] not in _ASIAN), key=len, reverse=True)) + r"\b",
)
# "4 hours", "4-hour", "4h", "4 Std.", "4-stündig", "4-часовая"; 時間, but not 時 (o'clock).
_HOURS = _any(
    r"\s*[-‑]?\s*" + _any(r"hours?", r"hrs?", "h", r"stunden?", "std", r"stündig\w*", r"heures?", r"horas?",
                          r"час(?:а|ы|ов(?!н)\w*)?") + r"\b\.?",
    r"\s*[个個]?\s*(?:小时|小時|钟头|鐘頭|時間)")
_TO = _any("[-‑–—~〜～至到或]", "から", r"\b(?:to|or|and|bis|oder|und|à|ou|et|a|o|y|до|или|и)\b")
_NAMED = re.compile(rf"(?P<low>{NUMBER})(?:(?:{_HOURS})?\s*{_TO}\s*(?P<high>{NUMBER}))?(?P<plus>\s*\+)?{_HOURS}", re.IGNORECASE)

# What stands right before the number or right behind the hours.
_AT_MOST = re.compile(_any(
    r"\b(?:up\s+to|at\s+most|(?:no|not)\s+more\s+than|max(?:imum|imal|\.)?(?:\s+(?:of|de))?|bis\s+zu|höchstens|au\s+plus|máximo(?:\s+de)?|"
    r"как\s+максимум|максимум|не\s+(?:более|больше))", "最多", "最大", "最長") + r"\s*$", re.IGNORECASE)
_AT_LEAST = re.compile(_any(
    r"\b(?:at\s+least|min(?:imum|\.)?(?:\s+(?:of|de))?|more\s+than|over|mindestens|wenigstens|mehr\s+als|über|au\s+moins|plus\s+de|"
    r"al\s+menos|mínimo(?:\s+de)?|más\s+de|не\s+(?:менее|меньше)|минимум|более|больше)",
    "至少", "最少", "最低", "超过", "少なくとも") + r"\s*$", re.IGNORECASE)
_OR_MORE = re.compile(r"\s*\(?" + _any(r"(?:or\s+more|minimum|min|at\s+least|oder\s+mehr|mindestens|ou\s+plus|o\s+más|como\s+mínimo|mínimo|"
                                       r"или\s+больше|минимум)\b", "以上"), re.IGNORECASE)
_OR_LESS = re.compile(r"\s*\(?" + _any(r"(?:or\s+less|maximum|max|at\s+most|höchstens|maximal|au\s+plus|como\s+máximo|máximo|максимум)\b",
                                       "以内", "以下"), re.IGNORECASE)
# A time of day ("à 16 h", "в 4 часа"), or something that is only so many hours away.
_NOT_BEFORE = re.compile(_any(
    r"\b(?:at|from|until|till|by|since|after|within|every|per|um|ab|gegen|bis|nach|binnen|alle|pro|à|vers|dès|après|par|toutes\s+les|"
    r"jusqu['’]à|partir\s+de|a\s+las?|las|desde|hasta|después\s+de|tras|cada|в|с|к|до|после|через|каждые)",
    "提前", "每", "毎") + r"\s*$", re.IGNORECASE)
_NOT_AFTER = re.compile(r"['’]?\s*" + _any(
    r"(?:before|prior|after|ahead|in\s+advance|earlier|later|notice|(?:\w+\s+)?breaks?|from\s+(?:here|the)|away|drive|vor(?!\s+ort)|nach|vorher|"
    r"im\s+voraus|später|pause|avant|après|à\s+l['’]avance|plus\s+t[ôa]rd|de\s+(?:pause|route|préavis)|antes|después|de\s+(?:antelación|pausa|"
    r"descanso)|до|после|перед|заранее|перерыв\w*)\b", "之前", "之后", "[前后後]"), re.IGNORECASE)
_IN_TOTAL = re.compile(_any(r"\b(?:total\w*|altogether|overall|combined|in\s+all|insgesamt|gesamt\w*|zusammen|en\s+tout|всего|итого|в\s+сумме|общ\w+)\b",
                            "[总總共]", "合計", "全部で"), re.IGNORECASE)
_CLAUSE = re.compile(r"[.;](?=\s|$)|[,\n()，、。；（）]")
# Nobody serves longer than this at one wedding: "24 hours' notice", "16 h" on a clock.
_LONGEST = 16


class Named(NamedTuple):
    low: float
    high: float
    total: bool  # "16 hours in total", of everybody together


def value_of(text: str) -> float:
    word = _WORDS.get(text.lower())
    return float(word if word is not None else text.replace(",", "."))


def named_in(note: str, price: Optional[float] = None) -> List[Named]:
    """The numbers of hours that `note` gives for the work. `price` is the line's own: "34
    euros for 1 hour" is a price, not how long somebody works."""
    note = " ".join((note or "").split())
    a_price = price is not None and any(value_of(n) == price for n in re.findall(r"\d+(?:[.,]\d{1,2})?", note))
    found = []
    for hours in _NAMED.finditer(note):
        before, after = note[:hours.start()], note[hours.end():]
        start = max((m.end() for m in _CLAUSE.finditer(before)), default=0)
        end = _CLAUSE.search(after)
        clause = before[start:] + " | " + (after[:end.start()] if end else after)
        total = before.endswith(("=", "= ")) or bool(_IN_TOTAL.search(clause))
        low = high = value_of(hours["low"])
        if hours["high"]:
            high = value_of(hours["high"])
        elif _AT_MOST.search(before) or _OR_LESS.match(after):
            low = 0
        elif hours["plus"] or _AT_LEAST.search(before) or _OR_MORE.match(after):
            high = float("inf")
        elif _NOT_BEFORE.search(before):
            continue
        if _NOT_AFTER.match(after) or (max(low, 0 if high == float("inf") else high) > _LONGEST and not total):
            continue
        if low == high == 1 and a_price:
            continue
        found.append(Named(min(low, high), max(low, high), total))
    return found


def differ(item: Dict[str, Any]) -> bool:
    """Whether the note of a line that is paid by the hour names other hours than its sum."""
    if item.get("unit") != budget.UNIT_HOUR:
        return False
    number, hours = item.get("quantity", 1), item.get("hours")
    named = named_in(str(item.get("notes") or ""), item.get("price"))
    if not named or not budget.is_number(number) or not (hours is None or budget.is_number(hours)):
        return False

    def fits(one: Named) -> bool:
        if hours is None:  # "34 x 16 hours": of one person, or of four for four hours each
            return one.low <= number <= one.high or bool(one.low) and number % one.low == 0
        return one.low <= hours <= one.high or (one.total and one.low <= number * hours <= one.high)

    together = sum(one.low for one in named if one.low == one.high)  # "1 hour to set up, 4 hours of service"
    return not any(fits(one) for one in named) and together != (number if hours is None else hours)
