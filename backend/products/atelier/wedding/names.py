"""names.py -- what a budget line is when its name doesn't say it (KI-260).

Where the brief and the price list both name the caterer, the language model calls every line
by that name: five times "Dorfküche Lindenau", and what each one is stands only in the notes.
Everything else here reads the names: which menus there are, and what is offered twice. So a
new plan's lines are named first:

  * Several lines that carry a supplier's name (or their section's) get the name of the thing:
    what the offer calls it at that price, or else what the line's note says. The supplier goes
    into the note. So do names that are as general: "Catering" four times, with "Three-course
    menu", "Vegetarian", "Drinks" and "Service" in the notes. "Dinner" twice, with "beef" and
    "fish", stays two offers for one thing.
  * Where a price of the offer says more than the line's name, the offer's words are added in
    brackets: a second "Dinner Menu" at 54 is "Dinner Menu (Vegetarisches Menü)".

"Dinner: per person 58 euros" is the dinner: what a price is for, before it or after it, is no
part of the name. A price says what a line is only when the offers have it once. A line nobody can tell anything
about keeps its name. Only for a plan that is being made; what is saved stays. Pure Python.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Set, Tuple

from backend.products.atelier.wedding import budget, choices

log = logging.getLogger("offline_ai.atelier.wedding.names")

_LONGEST = 60  # of a name that is taken over from an offer or a note
_MONEY = r"(?:€|\$|£|¥|￥|₽|\b(?:eur|euros?|usd|dollars?|gbp|pounds?|chf|fr|francs?|franken|руб\w*)\b\.?|евро|元|円|块|歐元|欧元|ユーロ)"
_MONEY_BEFORE = re.compile(rf"{_MONEY}\s*$", re.IGNORECASE)
_MONEY_AFTER = re.compile(rf"\s*{_MONEY}", re.IGNORECASE)
_BRACKETS = re.compile(r"[(（\[][^)）\]]*[)）\]]")
# "X: Y", "X - Y", "X (Y)": X and Y are two pieces of a name.
_PIECES = re.compile(r"\s*[(（\[)）\]:：|–—;；]\s*|\s+-\s+")
# "The dinner costs 58 euros": what it costs is no part of the name, and a sentence about
# somebody ("We charge") is no name at all.
_COSTS = re.compile(
    r"(?:\s+(?:costs?|is|are|at|for|from|price[ds]?|kostet|kosten|beträgt|ab|zu|für|coûte(?:nt)?|est|à|pour|cuestan?|es|son|a|por|стоит|стоят|по|за|от)"
    r"|[是为為はが])\s*$", re.IGNORECASE)
# "Dinner: per person 58 euros": what the price is for is no part of the name either.
_UNIT = re.compile(
    r"(?:\b(?:per|pro)\s+\w+|\b(?:each|every)(?:\s+(?:guest|person|head|adult|child|table|hour|piece|item|chair|setting))?|\bapiece|\bp\.?\s?p\.?"
    r"|\b(?:je|jede[rnms]?)\s+(?:gast|person|kopf|kind|erwachsene[rnm]?|tisch|stunde|st[üu]ck|flasche|portion)|\bjeweils"
    r"|\b(?:par|chaque)\s+(?:personne|invité|convive|tête|adulte|enfant|table|heure|pièce|unité|bouteille|portion)|\bchacune?"
    r"|\b(?:por|cada)\s+(?:persona|invitad[oa]|comensal|cabeza|adult[oa]|niñ[oa]|mesa|hora|unidad|pieza|botella|porción)|\bcada\s+un[oa]"
    r"|\b(?:за|с|на|кажд\w+)\s+(?:человек\w*|гост\w*|персон\w*|взросл\w*|реб[её]н\w*|час\w*|штук\w*|порци\w*|бутылк\w*)|\bза\s+стол|\bв\s+час"
    r"|[每一](?:人|位|名|桌|小时|小時|束|个|個|份|瓶|张|張|件|套)(?:客人|宾客|賓客|来宾|嘉宾)?|各"
    r"|(?:お?一人|お?ひとり|[1１]\s?(?:人|名|卓|台|席|時間|個|本|枚|つ))様?(?:あたり|当たり|につき)?)$", re.IGNORECASE)
# These are often part of the name ("flowers for a table", "fleurs de la table", "композиция на
# стол"), so they count only behind a sign: "Centre de table : la pièce 26 euros".
_UNIT_BY_ITSELF = re.compile(
    r"(?:^|[:：,，;；(（–—-])\s*(?:an?\s+(?:guest|person|head|adult|child|table|hour|piece|item)|(?:la|le|l['’])\s*(?:personne|invité|convive|tête|"
    r"table|heure|pièce|unité|bouteille)|на\s+стол\w*)$", re.IGNORECASE)
_FOR_WHOM = re.compile(r"\b(?:for|to|on|of|für|auf|an|pour|sur|de|para|en|для)\s*$", re.IGNORECASE)  # "a gift for each guest"
_UNIT_FIRST = re.compile(r"^(?:(?:per|pro|je|par|por)\s+\w+\s+|每(?:人|位|桌|个|個)(?:客人|宾客)?)(?=\w)", re.IGNORECASE)  # "每桌鲜花"
_SIGNS = " ,，、:：;；-–—=*•\t)）"
_ARTICLE = re.compile(r"^(?:(?:and|und|et|y|и|plus|sowie)\s+)?(?:(?:the|an?|der|die|das|ein|eine|les?|la|une?|el|los|las|una?)\s+)?", re.IGNORECASE)
_NO_NAME = re.compile(
    r"\b(?:we|i|you|it|that|this|our|your|wir|ich|sie|es|unser\w*|nous|vous|notre|votre|nosotros|nuestr\w*|мы|вы|наш\w*|price|total|preis|summe|prix|"
    r"precio|цена|итого|всего)\b|我们|您|弊社|当社|价格|總|总|合計|料金|^(?:and|or|plus|und|oder|et|ou|y|o|и|или)$", re.IGNORECASE)
# Offers have these in kinds: "Bridal bouquet: peonies 145, wildflowers 85". No supplier is
# called so, and two lines with such a name can well be two offers for one thing.
_IN_KINDS = re.compile(
    r"bouquets?\b|\bposy\b|strau(?:ß|ss)\b|sträuße?\b|\bramos?\b|букет|捧花|花束|ブーケ|cakes?\b|torten?\b|kuchen\b|g[âa]teaux?\b|\btartas?\b|\bторт|蛋糕|ケーキ|"
    r"\bdress(?:es)?\b|\bgowns?\b|kleid(?:er)?\b|\brobes?\b|\bvestidos?\b|плать|婚纱|ドレス|\brings?\b|(?:ehe|trau|verlobungs)ringe?\b|\balliances?\b|\banillos?\b|кольц|戒指|指輪|"
    r"\binvitations?\b|einladung(?:en)?\b|\binvitaci[óo]n(?:es)?\b|приглаш|请柬|招待状", re.IGNORECASE)

# Somebody who serves, as a line of its own.
_SERVICE = re.compile(r"\bservices?\b|\bservicekr[äa]ft\w*|\bbedienung\b|\bservicio\b|\bобслуживан\w*|服务|サービス", re.IGNORECASE)
# "Three-course menu, vegetarian options available": who wants can have it, the line isn't it.
_ON_REQUEST = re.compile(
    r"\b(?:options?|available|on\s+request|possible|optional\w*|möglich|verfügbar|auf\s+wunsch|disponibles?|sur\s+demande|opci[óo]n|opciones|"
    r"bajo\s+petici[óo]n|по\s+запросу|по\s+желанию|возможн\w*|доступн\w*)\b|可选|可提供|対応|ご希望", re.IGNORECASE)


class Label(NamedTuple):
    """What an offer says about a price."""
    name: str      # "Vegetarisches Menü"
    per_unit: str  # the offer's words for it when it is a price per guest, piece ..., or ""
    before: str    # everything in that sentence before the price
    price: str     # "54 Euro pro Person"


def plain(text: Any) -> str:
    return " ".join(re.findall(r"\w+", str(text or "").lower()))


def _tidy(text: str) -> str:
    """The name of a thing from the words before its price, "" when they are none."""
    text = _BRACKETS.sub(" ", text)
    text = [piece for piece in _PIECES.split(text) if re.search(r"\w", piece)][-1:]
    text = re.split(r"[,，、;；]\s*", text[0].strip(" ,，、-–—=*•\t"))[-1] if text else ""
    text = _UNIT_FIRST.sub("", text)
    text = _MONEY_BEFORE.sub("", text).strip()
    text = _ARTICLE.sub("", _COSTS.sub("", text)).strip(" .*•-–—\t\"“”„'")
    return text if re.search(r"[^\W\d_]", text) and len(text) <= _LONGEST and not _NO_NAME.search(text) else ""


def _without_unit(before: str) -> Tuple[str, str]:
    """The words before a price without the ones that say what it is for, and those:
    ("Dinner", "per person")."""
    text = _COSTS.sub("", _MONEY_BEFORE.sub("", before.rstrip(_SIGNS)).rstrip(_SIGNS)).rstrip(_SIGNS)
    unit = _UNIT.search(text) or _UNIT_BY_ITSELF.search(text)
    if not unit or _FOR_WHOM.search(text[:unit.start()]):
        return before, ""
    return text[:unit.start()], unit.group(0).strip(f"{_SIGNS}(（")


def prices(offers: str) -> Iterator[Tuple[float, Label]]:
    """Every price in the offers, with what it is for; the name is "" where they don't say it.
    A number without a currency and without "per guest" is no price: 40 guests, 4 March."""
    for sentence in budget.sentences(offers):
        start = 0
        for number in budget.numbers_of(sentence):
            after = sentence[number.end():]
            name, unit = _without_unit(" ".join(sentence[start:number.start()].split()))
            money, per_unit = _MONEY_AFTER.match(after), "" if unit else budget.per_unit_after(after)
            sign = _MONEY_BEFORE.search(sentence[:number.start()])
            if not (money or per_unit or sign):
                continue
            before = " ".join(sentence[start:number.start()].split())
            start = number.end() + (after.index(per_unit) + len(per_unit) if per_unit else money.end() if money else 0)
            price = f"{sentence[sign.start() if sign else number.start():start]} {unit}"
            yield budget.value_of(number), Label(_tidy(name), per_unit or unit, before, " ".join(price.split()))


def labels(offers: str) -> Dict[float, Label]:
    """What the offers call the thing at a price, for every price that stands for only one."""
    found: Dict[float, Optional[Label]] = {}
    for value, label in prices(offers):
        known = found.get(value)
        if value not in found:
            found[value] = label if label.name else None
        elif known and not plain(known.name).endswith(plain(label.name)):  # a document's parts overlap
            longer = plain(label.name).endswith(plain(known.name))
            found[value] = label if longer else None  # or two things cost the same
    return {value: label for value, label in found.items() if label}


def counts_in(text: str) -> Set[float]:
    """The numbers of a text that are no prices."""
    return {budget.value_of(n) for n in budget.numbers_of(text)
            if not _MONEY_AFTER.match(text[n.end():]) and not _MONEY_BEFORE.search(text[:n.start()])}


def _suppliers(lines: List[Dict[str, Any]], headings: Dict[int, str], known: Dict[float, Label], texts: str) -> Set[str]:
    """The pieces of names that several lines share and that say who brings a thing, not what
    it is: they stand in the brief or an offer, and not in the name of a thing there. A name
    that is only the section's heading says as little. What else is known about these lines
    has to name things, or else a likeness is all there is: "Hair and makeup (bride)"."""
    users: Dict[str, List[Dict[str, Any]]] = {}
    for item in lines:
        for piece in {plain(p) for p in _PIECES.split(str(item.get("category") or ""))} - {""}:
            users.setdefault(piece, []).append(item)
    said = f" {plain(texts)} "
    things = [f" {plain(label.name)} " for label in known.values()]
    leads = [f" {plain(label.before)} " for label in known.values()]
    found = set()
    for piece, items in users.items():
        if len(items) < 2 or _IN_KINDS.search(piece):
            continue
        inside = f" {piece} "
        named = (inside in said and not choices.only_says_what(piece) and not any(inside in thing for thing in things)
                 and sum(inside in lead for lead in leads) < 2)
        heading = all(headings[id(item)] == piece for item in items) and not choices.reads_as(piece)[0]
        if (named or heading) and sum(_known(_thing(item, {piece}, known)) for item in items) > 1:
            found.add(piece)
    return found


def _general(lines: List[Dict[str, Any]], known: Dict[float, Label]) -> Set[str]:
    """Names that several lines share in full, where their prices or notes name things of
    different kinds: the menu, the vegetarian one, drinks, the cake, the service. Not where the
    offer's words in brackets are enough: "Dinner Menu" and "Dinner Menu (Vegetarisches Menü)"."""
    users: Dict[str, List[Dict[str, Any]]] = {}
    for item in lines:
        users.setdefault(plain(item.get("category")), []).append(item)
    found = set()
    for name, items in users.items():
        if not name or len(items) < 2 or _IN_KINDS.search(name):
            continue
        kinds = [(_kind(_thing(item, {name}, known)), item) for item in items]
        different = {kind for kind, _ in kinds} - {""}
        in_brackets = different <= {choices.MAIN, choices.SPECIAL} and choices.reads_as(name)[0] == choices.MAIN and all(
            item.get("price") in known for kind, item in kinds if kind == choices.SPECIAL)
        if len(different) > 1 and not in_brackets:
            found.add(name)
    return found


def _kind(thing: str) -> str:
    if choices.starts_with_extra(thing):
        return ""
    kind = choices.kind_of(thing)
    if kind in ("", "other") and _IN_KINDS.search(thing):
        return "choice"  # "Flowers" twice: the bridal bouquet, and what stands on the tables
    return kind or ("other" if _SERVICE.search(thing) else "")


def _known(thing: str) -> bool:
    return choices.known_thing(thing) or bool(_IN_KINDS.search(thing) or _SERVICE.search(thing))


def _thing(item: Dict[str, Any], suppliers: Set[str], known: Dict[float, Label]) -> str:
    """What a line is, without the supplier: the rest of its name, what the offer calls it, or
    the beginning of its note."""
    pieces = [p for p in _PIECES.split(str(item.get("category") or "")) if plain(p) and plain(p) not in suppliers]
    label = known.get(item.get("price"))
    return " ".join(" ".join(pieces).split()) or (label.name if label else "") or _first(str(item.get("notes") or ""))


def _first(note: str) -> str:
    """The beginning of a note, as a name."""
    first, *more = re.split(r"[,，;；]\s*|\.\s", " ".join(note.split()))
    note = first if any(_ON_REQUEST.search(part) for part in more) else " ".join(note.split())
    if len(note) <= _LONGEST:
        return note.rstrip(" .")
    return _tidy(re.split(r"[.;:,](?=\s)|[。；，：]", _BRACKETS.sub(" ", note), maxsplit=1)[0])


def name_the_lines(plan: Dict[str, Any], *, brief: str = "", offers: str = "") -> None:
    """Give the lines of a new budget names that say what they are, in place."""
    sections = [s for s in plan.get("sections") or [] if isinstance(s, dict)]
    headings = {id(item): plain(s.get("title")) for s in sections for item in budget.lines_of({"sections": [s]})}
    lines = [item for s in sections for item in budget.lines_of({"sections": [s]})]
    known = labels(offers)
    suppliers = _suppliers(lines, headings, known, f"{brief}\n{offers}")
    names = [plain(item.get("category")) for item in lines]
    general = _general(lines, known)
    for item, plain_name in zip(lines, names):
        name, note = (" ".join(str(item.get(field) or "").split()) for field in ("category", "notes"))
        supplier = name if plain_name in general else next((p for p in _PIECES.split(name) if plain(p) in suppliers), "")
        label = known.get(item.get("price"))
        if supplier:
            thing = _thing(item, {plain_name} if plain_name in general else suppliers, known)
            thing = thing[:1].upper() + thing[1:]
            # "Saltmarsh Catering" is at least known as a meal; "Beef and fish" isn't.
            if thing and (_known(thing) or choices.reads_as(name)[0] != choices.MAIN):
                log.info("wedding budget: a line called %r is %r", name, thing)
                item["category"] = thing
                item["notes"] = supplier if not note or plain(note) == plain(thing) else f"{supplier}: {note}"
        elif label and _for_guests(item) and choices.says_more(label.name, name, alone=names.count(plain_name) < 2):
            log.info("wedding budget: %r is %r by its price", name, label.name)
            item["category"] = f"{name} ({label.name})"


def price_of_another(plan: Dict[str, Any], *, offers: str = "") -> None:
    """Mark the lines whose price the offers give for one thing while their name or note names
    another thing the offers price differently, in place (KI-271): "Flowers", 80 euros, with
    the note "Tischgesteck", where 80 is the bridal bouquet's price and a Tischgesteck costs 26.
    The page asks about it; nothing is changed."""
    known = labels(offers)
    for item in budget.lines_of(plan):
        label = known.get(item.get("price"))
        if not label:
            continue
        said = f" {plain(item.get('category'))} {plain(item.get('notes'))} "
        own = plain(label.name)
        if f" {own} " in said:
            continue
        others = [other for value, other in known.items() if value != item["price"]
                  and f" {plain(other.name)} " in said
                  and plain(other.name) not in own and own not in plain(other.name)]
        if len(others) == 1:
            other = others[0]
            log.info("wedding budget: %r costs what the offers ask for %r, but names %r",
                     item.get("category"), label.name, other.name)
            item["price_of"] = {"thing": label.name, "named": other.name, "its_price": other.price}


def _for_guests(item: Dict[str, Any]) -> bool:
    """Priced per guest, or so many pieces: as every menu is."""
    return item.get("unit") == budget.UNIT_GUEST or item.get("unit") == budget.UNIT_PIECE and item.get("quantity", 1) > 1
