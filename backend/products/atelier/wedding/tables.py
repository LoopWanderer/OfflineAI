"""tables.py -- what isn't needed once per guest: things on a table, and single things.

"Table arrangement: 26 euros each" became 40 pieces for 40 guests, 1,040 euros, where one for
each of five tables is meant, 130 euros (KI-261). So a new plan's line gets one per table (the
owner's answer BH), and the page says so on the line, where the number can be changed. Only when

  * the line is a thing for the table, by its name or by what the offer calls it at that price;
    place cards, napkins, menu cards, favours and the like are for each guest and stay,
  * it comes exactly as often as there are guests, and
  * neither the brief nor the offer asks for that many, or has a price per guest for it.

A bridal bouquet, a flower arch, a cake stand and the like there is only one of. One that is
counted per guest ("Flowers", 40 x 80 euros, at the offer's price for the bridal bouquet) is
counted once, under the same conditions (KI-267). Not the bridesmaids' bouquets, buttonholes
or gifts: of those there are several, and nobody here knows how many.

Nobody said how many guests come: nothing changes, but a bridal bouquet "per guest" is one all
the same. How many tables there are: what the couple says, or else `config.WEDDING_GUESTS_PER_TABLE` guests at each. Seven languages, pure Python.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Any, Callable, Dict, Optional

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
# There is only one of these at a wedding.
_ONLY_ONE = _words(
    r"\b(?:bridal|bride(?:['’]?s)?|wedding)\s+(?:\w+\s+)?(?:bouquet|posy)\b", r"\b(?:bouquet|posy)\s+(?:for|of)\s+the\s+bride\b",
    r"\b(?:flower|floral|wedding|ceremony|balloon|rose|garden|greenery)\s+arch(?:way)?\b", r"\barch(?:way)?\s+(?:of|with)\s+(?:\w+\s+)?(?:flowers|roses|balloons)\b",
    r"\bcake[-\s]+(?:stand|topper|knife)\b", r"\b(?:wedding|bridal)\s+(?:dress|gown)\b", r"\bguest\s*book\b", r"\bring\s+(?:cushion|pillow|box)\b",
    r"\bbraut(?:strau(?:ß|ss)|bouquet|kleid)\b", r"\b(?:blumen|hochzeits|trau|rosen|ballon)bogen\b", r"\btorten(?:ständer|platte|topper|figur|messer)\b",
    r"\bgästebuch\b", r"\bringkissen\b",
    r"\bbouquet\s+(?:de\s+(?:la\s+)?mari[ée]e|nuptial)\b", r"\barche\s+(?:(?:de\s+)?(?:fleurs|ballons|mariage|c[ée]r[ée]monie)|florale|fleurie|nuptiale)\b",
    r"\b(?:pr[ée]sentoir|support|pied)\s+(?:à|a|de|pour)\s+(?:le\s+)?g[âa]teau\b", r"\brobe\s+de\s+mari[ée]e\b", r"\blivre\s+d['’]\s?or\b",
    r"\bporte[-\s]alliances?\b", r"\bcoussin\s+(?:d['’]|pour\s+les\s+)alliances\b",
    r"\bram[oó]n?\s+(?:de\s+(?:la\s+)?novia|nupcial)\b", r"\barco\s+(?:floral|nupcial|de\s+(?:las\s+)?(?:flores|rosas|globos|boda|ceremonia))\b",
    r"\b(?:soporte|base|pie|expositor)\s+(?:para|de)\s+(?:la\s+)?tarta\b", r"\bvestido\s+de\s+(?:la\s+)?novia\b", r"\blibro\s+de\s+(?:firmas|invitados)\b",
    r"\b(?:coj[ií]n|almohadilla|portaalianzas)\b(?:\s+(?:de|para)\s+(?:los\s+|las\s+)?(?:anillos|alianzas))?",
    r"\bбукет\s+(?:для\s+)?невест\w+", r"\bсвадебный\s+букет\b", r"\b(?:цветочн|свадебн)\w+\s+арк[аи]\b", r"\bарк[аи]\s+(?:из|с)\s+(?:\w+\s+)?(?:цвет|роз|шар)\w+",
    r"\bподставк[аи]\s+(?:для|под)\s+торт\w*", r"\bсвадебное\s+платье\b", r"\bплатье\s+(?:для\s+)?невест\w+", r"\bкниг[аи]\s+(?:для\s+)?(?:пожеланий|гостей)\b",
    r"\bподушечк[аи]\s+для\s+колец\b",
    "捧花", "新娘花束", "拱门", "花门", "蛋糕架", "婚纱(?!照|摄|攝)", "签到[簿本册]", "戒枕",
    "(?:ブライダル|ウェディング|花嫁の?)ブーケ", "(?:フラワー|ウェディング|バルーン|花の)アーチ", "ケーキスタンド", "ウェディングドレス", "芳名帳", "リングピロー")
# Of these there are several, also when a word above is in the name.
_SEVERAL = _words(
    r"\bbrides?maids?\b", r"\bmaids?\s+of\b", r"\bflower\s+girls?\b", r"\bmothers?\b", r"\bbutton\s?holes?\b", r"\bboutonni[eè]res?\b", r"\bcorsages?\b",
    "brautjungfer", "trauzeug", "blumenmädchen", r"\bansteck\w*", "demoiselle", r"\bt[ée]moins?\b", r"\bdamas?\b", "madrina", "prendid", r"\bojal",
    "подруж", "свидетел", "бутоньерк", "伴娘", "姐妹团", "胸花", "襟花", "ブライズメイド", "付添", "ブートニア", "コサージュ")
# The same things where the couple writes about them, however many: "40 bridal bouquets".
_ONE_SAID = _words(
    r"\bbouquets?\b", r"\bpos(?:y|ies)\b", r"\w*str(?:au|äu)(?:ß|ss)e?n?\b", r"\bram[oó]n?s?\b", r"\bбукет\w*", "花束", "捧花", "ブーケ", r"\barch(?:es|way|ways)?\b",
    r"\w*b[oö]gen\b", r"\barcos?\b", r"\bарк\w*", "拱门", "花门", "アーチ", r"\bstands?\b", r"\w*(?:ständer|platten?)n?\b", r"\bpr[ée]sentoirs?\b",
    r"\bsoportes?\b", r"\bподставк\w*", "架", "スタンド", r"\bdress(?:es)?\b", r"\bgowns?\b", r"\w*kleid(?:er)?\b", r"\brobes?\b", r"\bvestidos?\b", r"\bплать\w*",
    "婚纱", "ドレス", _ONLY_ONE.pattern)
_ONE_OF_THEM = re.compile(r"\s*(?:one|1|a|eins?|eine[rns]?|je|jeweils|une?|uno|una|по\s+одно\w*|одн\w*)\b", re.IGNORECASE)
_CLAUSE = re.compile(r"[,，、!?！？]\s*")
# "40 buttonholes and a bridal bouquet": the 40 isn't for the bouquet.
_PART = re.compile(rf"{_CLAUSE.pattern}|\s+(?:and|und|et|y|e|и)\s+|[和及与]|と(?=\S)", re.IGNORECASE)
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


def _only_one(name: str) -> bool:
    return bool(_ONLY_ONE.search(name)) and not _SEVERAL.search(name) and not _FOR_A_GUEST.search(name)


def _asked_for(text: str, number: float, is_meant: Callable[[str], Any] = _for_a_table, parts: "re.Pattern[str]" = _CLAUSE) -> bool:
    """Whether a text wants so many of them: "40 table arrangements", "a posy on the table
    for every guest", also as a gift. The 40 of "40 guests" and of "40 euros" isn't meant."""
    for sentence in budget.sentences(text):
        clauses = parts.split(budget.without_guests(sentence))
        for clause, after in zip(clauses, clauses[1:] + [""]):
            if not is_meant(_AS_A_GIFT.sub(" ", clause)):
                continue
            about = f"{clause} {after}" if _ONE_OF_THEM.match(after) else clause
            if _EACH_GUEST.search(about) or number in names.counts_in(about):
                return True
    return False


def one_only(plan: Dict[str, Any], *, guests: Optional[int] = None, brief: str = "", offers: str = "") -> None:
    """Count a thing there is only one of once, in place, where the plan has it once per
    guest, and mark the line."""
    labels = names.labels(offers)
    for item in budget.lines_of(plan):
        unit, label, quantity = item.get("unit"), labels.get(item.get("price")), item.get("quantity")
        if "price" not in item or not quantity or quantity <= 1 or unit in (budget.UNIT_HOUR, budget.UNIT_TOTAL):
            continue
        if quantity != guests and unit != budget.UNIT_GUEST:
            continue
        name = str(item.get("category") or "")
        # Told by the price only where the name isn't one for something else, as "Flowers".
        by_price = (bool(label) and _only_one(label.name) and not _only_one(name)
                    and not any(words.search(name) for words in (_SEVERAL, _FOR_A_GUEST, _FOR_A_TABLE))
                    and choices.kind_of(name) in ("", "other"))
        if not (by_price or _only_one(name)) or _asked_for(f"{brief}\n{offers}", quantity, _ONE_SAID.search, _PART):
            continue
        if label and _EACH_GUEST.search(label.per_unit):
            continue
        log.info("wedding budget: there is only one %r, not %g", label.name if by_price else name, quantity)
        item.update(quantity=1, unit=budget.UNIT_PIECE, ask=choices.ASK_ONE)
        if by_price:
            item["category"] = f"{name} ({label.name})"
        item["estimate"] = budget.product(item)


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
