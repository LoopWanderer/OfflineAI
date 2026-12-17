"""budget.py -- the sums in a wedding budget (KI-241).

An offer says "58 euros per guest", "28 euros each", "34 euros an hour". The
language model used to write the 58 down as the price of the whole dinner, and
took over every line of a price list as well. So the model now says only what a
line costs per unit and how many are needed; the multiplying happens here:

  * `work_out(plan, ...)`  -- estimate = price x quantity (x hours), per line.
  * `doubts(plan, ...)`    -- what looks wrong in a finished plan, as sentences
    for the model, which is asked about them ONE more time (`planner.py`): a
    price per guest counted once, two kinds of the same thing, every menu
    counted for every guest.
  * `keep_usable(item)`    -- a saved or imported line without a price or number
    that can't be one.

How many take the main menu, and two offers for the same thing: `choices.py`. What a line
is when it only has the supplier's name: `names.py`. What stands on a table: `tables.py`.

A line's `estimate` stays what the total, the table and an exported plan use, so
plans without a price per unit work as before. Nothing here changes a finished
plan's estimate: on the page the user edits price and number, and the page works
out the estimate unless the user typed one of their own (the owner's answer BA;
`frontend/js/atelier_wedding.js`, `budgetRow`). Pure Python.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Sequence

from backend import config

UNIT_GUEST = "guest"
UNIT_TABLE = "table"
UNIT_HOUR = "hour"
UNIT_PIECE = "piece"
UNIT_TOTAL = "total"
UNITS = (UNIT_GUEST, UNIT_TABLE, UNIT_HOUR, UNIT_PIECE, UNIT_TOTAL)

# What the model may write instead. Anything else is kept as it is ("bottle").
_UNIT_WORDS = {
    "guests": UNIT_GUEST, "person": UNIT_GUEST, "persons": UNIT_GUEST, "people": UNIT_GUEST,
    "head": UNIT_GUEST, "pax": UNIT_GUEST, "tables": UNIT_TABLE,
    "hours": UNIT_HOUR, "hr": UNIT_HOUR, "h": UNIT_HOUR,
    "each": UNIT_PIECE, "item": UNIT_PIECE, "unit": UNIT_PIECE, "pieces": UNIT_PIECE, "pcs": UNIT_PIECE,
    "": UNIT_TOTAL, "fixed": UNIT_TOTAL, "flat": UNIT_TOTAL, "lump sum": UNIT_TOTAL,
    "package": UNIT_TOTAL, "once": UNIT_TOTAL, "all": UNIT_TOTAL,
}
# The fields of a line that belong to its sum.
SUM_FIELDS = ("price", "unit", "quantity", "hours")


# ---------------------------------------------------------------------------
# Guests and tables
# ---------------------------------------------------------------------------

_GUESTS_SAID_RE = re.compile(
    r"(?<![\d.,])(\d{1,4})\s*(?:(?:wedding|adult|invited|geladene|erwachsene)\s+)?"
    r"(?:guests?\b|people\b|persons?\b|g[äa]ste\w*|personen\b|leute\b|invit[ée]s?\b|personnes\b|"
    r"invitad[oa]s\b|personas\b|гост\w*|человек\w*|персон\w*|位|名|人|个?客人)",
    re.IGNORECASE,
)


def guests_of(guest_count: Optional[int], notes: str = "") -> Optional[int]:
    """How many guests come: the number in the form, or else the first one the
    couple names in their own words ("a small wedding in May, 40 guests")."""
    if guest_count:
        return int(guest_count)
    said = _GUESTS_SAID_RE.search(notes or "")
    return int(said.group(1)) or None if said else None


def without_guests(text: str) -> str:
    """`text` without its "40 guests"."""
    return _GUESTS_SAID_RE.sub(" ", text)


def tables_for(guests: int) -> int:
    return max(1, math.ceil(guests / config.WEDDING_GUESTS_PER_TABLE))


# ---------------------------------------------------------------------------
# Prices in an offer
# ---------------------------------------------------------------------------

_NUMBER_RE = re.compile(r"\d{1,3}(?:[.,' \u00a0\u202f]\d{3})+(?:[.,]\d{1,2})?(?!\d)|\d+(?:[.,]\d{1,2})?(?!\d)")
# A sentence or line of an offer ends here; not at the point inside "58.50", nor at the one of
# "58 руб. с человека" and "Getränke p.P. 18 Euro".
_OFFER_END_RE = re.compile(r"(?<!руб)(?<!\bp\.[Pp])[.;](?=\s|$)|(?<=руб)\.(?=\s+[^а-яё\s]|\s*$)|(?<=\bp\.[Pp])\.(?=\s*$)|[\n。；|]")
# "per guest", "a head", "each", "an hour" in the seven languages of the app.
_PER_UNIT_RE = re.compile(
    r"\b(?:per|a|an|each|every)\s+(?:guest|person|head|adult|child|table|hour|piece|item|chair|setting)\b"
    r"|\beach\b|\bapiece\b|\bp\.?\s?p\.|/\s?(?:guest|person|pax|table|hour|h|hr|pc|piece)\b"
    r"|\b(?:pro|je)\s+(?:gast|person|kopf|kind|tisch|stunde|st[üu]ck)\b|/\s?(?:gast|tisch|std|stunde|stück)\b"
    r"|\b(?:par|la|le|l['’])\s*(?:personne|invité|convive|tête|table|heure|pièce)\b|\bchacune?\b"
    r"|\b(?:por|la|cada)\s+(?:persona|invitado|comensal|mesa|hora|unidad|pieza)\b|\bcada un[oa]\b"
    r"|\b(?:за|с|на)\s+(?:человек\w*|гост\w*|персон\w*|стол\w*|час\w*|штук\w*)\b|\bв\s+час\b|/\s?(?:чел|час|шт)"
    r"|(?:每|一)(?:人|位|桌|小时|小時|束|个|個)|/\s?(?:人|位|桌|小时|个)"
    r"|(?:お?一人様?|お?ひとり様?|1\s?(?:人|名|卓|時間|個|本))(?:あたり|につき)?",
    re.IGNORECASE,
)


class OfferPrice(NamedTuple):
    value: float
    per_unit: str  # the offer's own words from the price on, "" for a price for everything


def _number(text: str) -> float:
    """ "2,320" / "2.320,50" / "58,50" / "58.5" as a number."""
    text = re.sub(r"[' \u00a0\u202f]", "", text)
    whole, part = text, ""
    tail = re.search(r"[.,](\d{1,2})$", text)
    if tail:
        whole, part = text[: tail.start()], tail.group(1)
    return float(re.sub(r"[.,]", "", whole) + ("." + part if part else ""))


def sentences(text: str) -> Iterator[str]:
    """The sentences and lines of an offer."""
    start = 0
    for end in [m.start() for m in _OFFER_END_RE.finditer(text or "")] + [len(text or "")]:
        yield text[start:end] if text else ""
        start = end + 1


def numbers_of(sentence: str) -> List["re.Match[str]"]:
    """The numbers in it. Not the 1 of "1人につき", which belongs to the words."""
    return [n for n in _NUMBER_RE.finditer(sentence) if not _PER_UNIT_RE.match(sentence, n.start())]


def value_of(number: "re.Match[str]") -> float:
    return _number(number.group(0))


# Between a price and the words for its unit: here the next thing begins.
_NEXT = r"(?:[,，、;；]\s*|\s(?:and|und|et|y|и)\s+)"
_NEXT_THING_RE = re.compile(rf"{_NEXT}[^\W\d_]", re.IGNORECASE)
_NEXT_PRICE_RE = re.compile(r"[\s:：€$£¥]*(?:(?:eur|usd|gbp|chf)\s*)?", re.IGNORECASE)


def per_unit_after(text: str) -> str:
    """The words that say what a price is for, up to the next number: "euros per guest". Not
    the ones of the next price: "58 euros, drinks per guest 17 euros", "58 euros, per child 21"."""
    following = _NUMBER_RE.search(text)
    per = _PER_UNIT_RE.search(text)
    if not per or (following and following.start() < per.start()) or _NEXT_THING_RE.search(text[: per.start()]):
        return ""
    if following and re.search(rf"{_NEXT}$", text[: per.start()], re.IGNORECASE) and _NEXT_PRICE_RE.fullmatch(text[per.end(): following.start()]):
        return ""
    return text[: per.end()].strip()


def prices_in(text: str) -> List[OfferPrice]:
    """The numbers of an offer, each with whether its sentence says that it is
    meant per guest, piece, table or hour."""
    found: List[OfferPrice] = []
    for sentence in sentences(text):
        numbers = numbers_of(sentence)
        for i, number in enumerate(numbers):
            after = sentence[number.end(): numbers[i + 1].start() if i + 1 < len(numbers) else len(sentence)]
            before = sentence[: number.start()] if i == 0 else ""
            per = _PER_UNIT_RE.search(after)
            said = ""
            if per:
                said = sentence[number.start(): number.end() + per.end()]
            elif _PER_UNIT_RE.search(before):
                said = sentence[: number.end()]
            found.append(OfferPrice(value_of(number), " ".join(said.split())))
    return found


# ---------------------------------------------------------------------------
# The sums
# ---------------------------------------------------------------------------


def _as_number(value: Any) -> Any:
    """A number the model wrote in quotes ("58", "58 euros") as a number."""
    if isinstance(value, str):
        only = _NUMBER_RE.findall(value)
        if len(only) == 1 and not value.strip().startswith("-"):
            return _number(only[0])
    return value


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0


def _tidy(value: float) -> float:
    value = round(float(value), 2)
    return int(value) if value == int(value) else value


def lines_of(plan: Any) -> Iterator[Dict[str, Any]]:
    sections = plan.get("sections") if isinstance(plan, dict) else None
    for section in sections if isinstance(sections, list) else []:
        items = section.get("items") if isinstance(section, dict) else None
        yield from (i for i in (items if isinstance(items, list) else []) if isinstance(i, dict))


def product(item: Dict[str, Any]) -> float:
    return _tidy(item["price"] * item.get("quantity", 1) * item.get("hours", 1))


def work_out(plan: Dict[str, Any], *, guests: Optional[int] = None, offers: str = "") -> Dict[str, Any]:
    """Give every line with a `price` its `estimate`, in place. What can't be
    used (a price that is no number) is left for `validate_plan` to report."""
    offered = {p.value for p in prices_in(offers)}
    for item in lines_of(plan):
        for field in ("price", "quantity", "hours", "estimate", "actual"):
            if field in item:
                item[field] = _as_number(item[field])
        item.setdefault("actual", 0)
        if not is_number(item.get("price")):
            if item.get("price") is None:
                for field in SUM_FIELDS:
                    item.pop(field, None)
            continue
        unit = " ".join(str(item.get("unit") or "").lower().split())
        unit = _UNIT_WORDS.get(re.sub(r"^(?:per|an?|each) ", "", unit), unit)
        quantity, hours = item.get("quantity"), item.get("hours")
        if unit == UNIT_TOTAL:
            quantity = 1
        elif not is_number(quantity):  # a 0 stays: nobody takes this menu
            quantity = {UNIT_GUEST: guests, UNIT_TABLE: tables_for(guests) if guests else None}.get(unit) or 1
        # The model multiplied by itself: 2,320 "per guest" where the offer says 58.
        if quantity > 1 and item["price"] not in offered and item["price"] / quantity in offered:
            item["price"] = item["price"] / quantity
        item.update(price=_tidy(item["price"]), unit=unit, quantity=_tidy(quantity))
        if unit == UNIT_HOUR and is_number(hours) and hours:
            item["hours"] = _tidy(hours)
        else:
            item.pop("hours", None)
        item["estimate"] = product(item)
    return plan


def keep_usable(item: Dict[str, Any]) -> None:
    """Take the parts of a line's sum out, in place, that can't be used: the page has a
    field for each. Its estimate stays, also where it isn't price x number."""
    for field in ("price", "quantity", "hours"):
        if field in item and not is_number(item[field]):
            item.pop(field)
    if "price" not in item and "quantity" not in item:
        for field in SUM_FIELDS:
            item.pop(field, None)
    elif "unit" in item and not isinstance(item["unit"], str):
        item.pop("unit")


# ---------------------------------------------------------------------------
# What looks wrong in a finished plan
# ---------------------------------------------------------------------------

# "Bridal bouquet WITH peonies": what stands before such a word is the thing,
# what comes after it only says which kind. Not "of": chairs and tables to hire
# are "hire of chairs" and "hire of tables", and both are needed.
KIND_WORDS = frozenset("with mit avec con с со".split())


def _thing(category: str) -> str:
    words = re.findall(r"\w+", (category or "").lower())
    for i, word in enumerate(words):
        if i and word in KIND_WORDS:
            return " ".join(words[:i])
    return ""


def _listed(names: Sequence[str]) -> str:
    return ", ".join(f'"{n}"' for n in names)


def doubts(plan: Dict[str, Any], *, guests: Optional[int] = None, offers: str = "") -> List[str]:
    """Sentences for the model about lines that are probably counted wrong.
    Only a reason to ask once: a plan may be right all the same."""
    prices = prices_in(offers)
    per_unit = {p.value: p.per_unit for p in prices if p.per_unit}
    offered = {p.value for p in prices}
    found: List[str] = []

    for item in lines_of(plan):
        price = item.get("price", item.get("estimate"))
        if price in per_unit and item.get("estimate") == price:
            found.append(
                f'"{item.get("category")}": the offer says "{per_unit[price]}", and this line counts it only '
                f"once. Give the right unit and how many are needed."
            )
        elif item.get("unit") == UNIT_HOUR and "hours" not in item:
            found.append(
                f'"{item.get("category")}" is paid by the hour. Give how many people as "quantity" and the '
                f'hours each of them works as "hours".'
            )
        elif guests and item.get("unit") == UNIT_GUEST and item.get("quantity", 0) > guests:
            found.append(
                f'"{item.get("category")}" is counted for {item["quantity"]} guests, but only {guests} come.'
            )

    for section in plan.get("sections") or []:
        items = [i for i in section.get("items") or [] if i.get("price", i.get("estimate")) in offered]
        kinds: Dict[str, List[str]] = {}
        for item in items:
            kinds.setdefault(_thing(item.get("category")), []).append(str(item.get("category")))
        for thing, names in kinds.items():
            if thing and len(names) > 1:
                found.append(
                    f"{_listed(names)} are different kinds of the same thing. Keep the one that suits the "
                    f"couple and name the other in its notes, unless they asked for both."
                )
        everyone = [
            str(i.get("category")) for i in items
            if guests and guests > 1 and i.get("unit") == UNIT_GUEST and i.get("quantity") == guests
        ]
        if len(everyone) > 1:
            found.append(
                f"{_listed(everyone)} are each counted for all {guests} guests. If they are menus to choose "
                f"from, a guest eats only one of them: the numbers on the menus together must be {guests}. "
                f"Leave out a menu nobody asked for."
            )
    return found
