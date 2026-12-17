"""tables.py -- things that stand on a table are counted once per table (KI-261).

"Table arrangement: 26 euros each" became 40 pieces for 40 guests, 1,040 euros, where one for
each of five tables is meant, 130 euros. So a new plan's line gets one per table (the owner's
answer BH), and the page says so on the line, where the number can be changed. Only when

  * the line is a thing for the table, by its name or by what the offer calls it at that price;
    place cards, napkins, menu cards, favours and the like are for each guest and stay,
  * it comes exactly as often as there are guests, and
  * neither the brief nor the offer asks for that many, or has a price per guest for it.

Nobody said how many guests come: nothing changes. How many tables there are: what the couple
says, or else `config.WEDDING_GUESTS_PER_TABLE` guests at each. Seven languages, pure Python.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Any, Dict, Optional

from backend.products.atelier.wedding import budget, choices, hours, names

log = logging.getLogger("offline_ai.atelier.wedding.tables")


def _words(*patterns: str) -> "re.Pattern[str]":
    return re.compile("|".join(patterns), re.IGNORECASE)


_DECOR = r"(?:arrangements?|flowers?|florals?|decor\w*|cent(?:re|er)pieces?|runners?|cloths?|linens?|numbers?|bouquets?|garlands?)"
_FOR_A_TABLE = _words(
    rf"\btables?\s+(?:\w+\s+)?{_DECOR}\b", r"\bcent(?:re|er)[-\s]?pieces?\b", r"\btablecloths?\b",
    rf"\b{_DECOR}\s+(?:for|on)\s+(?:(?:the|each|every|all)\s+)?(?:\w+\s+)?tables?\b",
    r"\btisch(?:gesteck|deko|blume|schmuck|läufer|decke|tuch|tücher|nummer|strau[ßs]|sträu[ßs]|arrangement|bouquet|aufsteller|gebinde)\w*",
    r"\btafelaufs[aä]tz\w*", r"\b(?:blumen\w*|gestecke?|deko\w*|schmuck)\s+(?:für|auf)\s+(?:(?:die|den|jeden|alle)\s+)?tische?n?\b",
    r"\bcentres?\s+de\s+tables?\b", r"\bchemins?\s+de\s+tables?\b", r"\bnappes?\b",
    r"\b(?:d[ée]corations?|fleurs|num[ée]ros?|compositions?|bouquets?|arrangements?)\s+(?:florales?\s+|floraux\s+)?(?:de|pour)\s+(?:(?:la|les|chaque)\s+)?tables?\b",
    r"\bcentros?\s+(?:de\s+mesas?|florales?)\b", r"\bcaminos?\s+de\s+mesas?\b", r"\bmanteles?\b",
    r"\b(?:decoraci[óo]n|decoraciones|flores|n[úu]meros?|arreglos?|ramos?)\s+(?:florales?\s+)?(?:de|para)\s+(?:(?:las?|cada)\s+)?mesas?\b",
    r"\bскатерт\w*", r"\b(?:композици|букет|цвет|украшени|декор)\w*\s+(?:на|для|из\s+\w+\s+на)\s+(?:\w+\s+)?стол\w*",
    r"\bнастольн\w+\s+(?:композици|цвет|букет|украшени|номер)\w*", r"\bномер\w*\s+стол\w*", r"\bдорожк\w*\s+на\s+стол\w*",
    "桌花", "桌布", "台布", "桌旗", "桌号", "桌號", "[餐桌]桌?(?:花艺|装饰|布置|摆花|鲜花|插花)",
    "(?:テーブル|卓上?)(?:の|用)?(?:装花|フラワー|花|クロス|ランナー|装飾|ナンバー|デコ|コーディネート)", "センターピース")
# Everybody has one of these, also when "table" is in the name.
_FOR_A_GUEST = _words(
    r"\b(?:place|seat(?:ing)?|name|menu|escort)\s*cards?\b", r"\bcards?\b", r"\bnapkins?\b", r"\bserviettes?\b", r"\bfavou?rs?\b", r"\bgifts?\b",
    r"\bsettings?\b", r"\bplace\s*mats?\b", r"\btableware\b", r"\bcutlery\b", r"\bplates?\b", r"\bglass\w*\b", r"\bchairs?\b", r"\bindividual\b",
    r"karten?\b", "serviette", "geschenk", "gedeck", "geschirr", "besteck", "gläs", "teller", "stuhl", "stühl", "platzset", "mitgebsel",
    r"\bcartes?\b", "marque-?place", "cadeau", "couverts?", r"\bassiettes?\b", r"\bverres?\b", r"\bchaises?\b",
    r"\btarjetas?\b", "servilleta", r"\bregalos?\b", r"\bdetalles?\b", "cubierto", r"\bplatos?\b", r"\bcopas?\b", r"\bsillas?\b", "individuales",
    "карточ", "салфет", "подар", "прибор", "тарел", "бокал", "стуль",
    "卡", "餐巾", "礼", "餐具", "盘", "杯", "椅", "カード", "札", "ナプキン", "ギフト", "引き?出物", "食器", "皿", "グラス", "椅子", "ランチョンマット")
_EACH_GUEST = _words(
    r"\b(?:per|for|to|a|each|every|all)\s+(?:(?:each|every|of|the|all)\s+)*(?:guests?|persons?|people|heads?|place|seat)\b", r"\beveryone\b", r"\beverybody\b",
    r"\b(?:pro|je|für|jede[rnm]?)\s+(?:(?:jede[rnm]?|alle)\s+)?(?:gast|gäste|person|kopf|platz)\b", r"\bjede[rnm]?\s+(?:bekommt|hat)\b",
    r"\b(?:par|pour|chaque)\s+(?:chaque\s+)?(?:invité|personne|convive|couvert)\w*", r"\b(?:por|para|cada)\s+(?:cada\s+)?(?:invitad[oa]|persona|comensal)\w*",
    r"\b(?:на|за|с|для|каждому|каждый)\s+(?:кажд\w+\s+)?(?:гост|человек|персон)\w*", r"\bкаждому\b", "每[个個]?(?:人|位|宾客|客人)", "/[人位]", "[一1]人", "ゲスト全員")
# "40 table arrangements as gifts", "the favours are table arrangements": gifts, and still these.
_GIFT = (r"(?:(?:\w+\s+)?(?:gifts?|favou?rs?|presents?)\b|\w*geschenke?\b|\w*mitgebsel\b|cadeaux?(?:\s+(?:d['’]\s?)?invités?)?\b|regalos?\b|"
         r"detalles?\b|recuerdos?\b|подар\w*)")
_AS_A_GIFT = _words(
    rf"\b(?:as|als|comme|en|como|de|в\s+качестве|в)\s+(?:(?:an?|the|our|ein|kleine[sn]?|un|el|los|nuestro)\s+)?{_GIFT}",
    rf"\b{_GIFT}\s+(?:is|are|will\s+be|ist|sind|est|sont|es|son|será\w*)\b", r"(?:作为|当作?|做)\s*(?:礼物|礼品|伴手礼|回礼)",
    r"(?:ギフト|プレゼント|引き?出物|贈り物)(?:として|に|は)")
_ONE_OF_THEM = re.compile(r"\s*(?:one|1|a|eins?|eine[rns]?|je|jeweils|une?|uno|una|по\s+одно\w*|одн\w*)\b", re.IGNORECASE)
_CLAUSE = re.compile(r"[,，、!?！？]\s*")
_N = hours.NUMBER
_TABLES = _words(
    rf"(?P<en>{_N})\s+(?:(?:big|small|large|long|round|dinner|guest)\s+)*tables\b", rf"(?P<de>{_N})\s+(?:\w+e[n]?\s+)?tische?n?\b",
    rf"(?P<fr>{_N})\s+(?:grandes?\s+|petites?\s+)?tables\b", rf"(?P<es>{_N})\s+mesas\b", rf"(?P<ru>{_N})\s+(?:\w+\s+)?стол(?:а|ов|ах|ами)\b",
    rf"(?P<zh>{_N})\s*[张張]?(?:圆|圓|长|長)?桌", rf"(?P<ja>{_N})\s*(?:卓|つのテーブル|台のテーブル)")
_SEATS = _words(
    rf"\btables\s+of\s+(?P<en>{_N})", rf"\btische?n?\s+(?:à|zu|für|mit)\s+(?P<de>{_N})\s*(?!tische)", r"\b(?P<er>\d{1,2})er[-\s]?tische?n?\b",
    rf"\btables\s+de\s+(?P<fr>{_N})", rf"\bmesas\s+de\s+(?P<es>{_N})", rf"\bстол\w*\s+(?:по|на)\s+(?P<ru>{_N})", rf"每桌\s*(?P<zh>{_N})", rf"1卓\s*(?P<ja>{_N})")


def tables_of(guests: int, brief: str = "") -> int:
    """How many tables there are: as the couple says ("five tables", "tables of ten"), or else
    worked out."""
    for said, counts in ((_TABLES, lambda n: n), (_SEATS, lambda n: math.ceil(guests / n))):
        found = said.search(brief or "")
        if found:
            number = hours.value_of(next(text for text in found.groups() if text))
            if 1 <= number <= guests:
                return int(counts(number))
    return budget.tables_for(guests)


def _for_a_table(name: str) -> bool:
    return bool(_FOR_A_TABLE.search(name)) and not _FOR_A_GUEST.search(name)


def _asked_for(text: str, number: int) -> bool:
    """Whether a text wants so many of them: "40 table arrangements", "a posy on the table
    for every guest", also as a gift. The 40 of "40 guests" and of "40 euros" isn't meant."""
    for sentence in budget.sentences(text):
        clauses = _CLAUSE.split(budget.without_guests(sentence))
        for clause, after in zip(clauses, clauses[1:] + [""]):
            if not _for_a_table(_AS_A_GIFT.sub(" ", clause)):
                continue
            about = f"{clause} {after}" if _ONE_OF_THEM.match(after) else clause
            if _EACH_GUEST.search(about) or number in names.counts_in(about):
                return True
    return False


def one_each(plan: Dict[str, Any], *, guests: Optional[int] = None, brief: str = "", offers: str = "") -> None:
    """Count what stands on a table once per table, in place, and mark the line."""
    if not guests:
        return
    tables = tables_of(guests, brief)
    labels = names.labels(offers)
    for item in budget.lines_of(plan):
        unit, label = item.get("unit"), labels.get(item.get("price"))
        if item.get("quantity") != guests or tables >= guests or unit in (budget.UNIT_HOUR, budget.UNIT_TOTAL) or "price" not in item:
            continue
        name = str(item.get("category") or "")
        by_price = bool(label) and not _FOR_A_GUEST.search(name) and not _for_a_table(name) and _for_a_table(label.name)
        if not (by_price or _for_a_table(name)) or _asked_for(f"{brief}\n{offers}", guests):
            continue
        # A price per guest is meant as one: in the offer, or the model's own.
        if (label and _EACH_GUEST.search(label.per_unit)) or (unit == budget.UNIT_GUEST and not (label and label.per_unit)):
            continue
        log.info("wedding budget: %r stands on a table: %d for %d guests", label.name if by_price else name, tables, guests)
        item.update(quantity=tables, ask=choices.ASK_TABLES)
        if unit == budget.UNIT_GUEST:
            item["unit"] = budget.UNIT_TABLE
        if by_price:  # "Bouquet of peonies", at the price of the table arrangement
            item["category"] = f"{name} ({label.name})"
        item["estimate"] = budget.product(item)
