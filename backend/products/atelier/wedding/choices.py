"""choices.py -- what there is to choose from in a wedding budget (KI-241).

The language model takes over a price list line by line: a dinner for all 40 guests,
six vegetarian menus and three for children on top, and both bridal bouquets. Two things
are done about it when a plan is made (the owner's answer BC), and never afterwards. A third
one is about people paid by the hour (KI-213):

  * The app works out how many take the main menu: every guest eats one menu, so the special
    ones (vegetarian, children ...) are taken off it, 40 - 6 - 3 = 31. A special menu for
    everybody that nobody asked for is counted for nobody.
  * Two lines for the same thing are marked. The couple chooses on the page; the app doesn't.
  * A line whose note names other hours than its sum uses is marked (`hours.py`).

Where it isn't clear what a line is, or which line the special menus belong to, the numbers
stay as they are and the line is marked instead. All of it reads the lines' names; where a
name doesn't say what the line is, `names.py` has given it another one before. What is written into the plan:

    plan["guest_count"]   how many guests come
    item["menu"]          "main" | "special": all of these together are the guests' menus
    item["ask"]           "number" (nobody said how many) | "guests" (nobody said how many
                          guests come) | "twice" (the app can't tell what these come off)
                          | "hours" (the note names other hours) | "tables" (the app counts one
                          per table, `tables.py`) | "one" (there is only one of it, `tables.py`)
                          | "headcount" (nobody said how many guests come, and the line is
                          counted per guest or per table, or is more than one piece: KI-271)
    item["price_of"]      {"thing", "named", "its_price"}: the offers give this line's price
                          for another thing than its name or note says (KI-271, `names.py`)
    item["double"]        1, 2 ...: the lines with the same number are the same thing
    item["left_out"]      True: the couple chose another one (set by the page)

The sentences are the page's (`frontend/js/atelier_wedding.js`, `showChoices`), which keeps
them true while somebody types. A plan saved earlier has none of these and opens as it was.
Pure Python.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

from backend.products.atelier.wedding import budget, hours

log = logging.getLogger("offline_ai.atelier.wedding.choices")

MAIN, SPECIAL = "main", "special"
ASK_NUMBER, ASK_GUESTS, ASK_TWICE, ASK_HOURS = "number", "guests", "twice", "hours"
ASK_TABLES, ASK_ONE, ASK_HEADCOUNT = "tables", "one", "headcount"
ASKS = (ASK_NUMBER, ASK_GUESTS, ASK_TWICE, ASK_HOURS, ASK_TABLES, ASK_ONE, ASK_HEADCOUNT)
# The fields of a line that this module (and `names.price_of_another`) writes.
CHOICE_FIELDS = ("menu", "ask", "double", "left_out", "price_of")
PRICE_OF_FIELDS = ("thing", "named", "its_price")


def look_over(plan: Dict[str, Any], *, guests: Optional[int] = None, brief: str = "", offers: str = "") -> None:
    """Work out the menus of a new plan and mark its double offers and doubtful hours, in
    place. `brief` is what the couple wrote, `offers` that and the documents the prices come from."""
    for item in budget.lines_of(plan):
        for field in CHOICE_FIELDS:
            item.pop(field, None)
    share_menus(plan, guests=guests, brief=brief)
    mark_doubles(plan, guests=guests, offers=offers)
    mark_hours(plan)


def mark_hours(plan: Dict[str, Any]) -> None:
    """Mark the lines whose note names another number of hours than their sum uses, in place."""
    for item in budget.lines_of(plan):
        if "ask" not in item and hours.differ(item):
            item["ask"] = ASK_HOURS


def mark_headcount(plan: Dict[str, Any], *, guests: Optional[int] = None) -> None:
    """Nobody said how many guests come: mark every line that has no other question and whose
    number may follow from it, in place (KI-271). The model assumed a number for all of them.
    That is every line counted per guest or per table, and every other line of more than one,
    but for people paid by the hour and a price for the whole: on the card (DV-432) the model
    wrote table pieces as 100 or 10 "pieces". The page's sentence for those doesn't say guests
    or tables: they may be two photographers."""
    if guests:
        return
    for item in budget.lines_of(plan):
        if "ask" in item or "price" not in item:
            continue
        unit = item.get("unit")
        per_head = unit in (budget.UNIT_GUEST, budget.UNIT_TABLE)
        several = (unit not in (budget.UNIT_HOUR, budget.UNIT_TOTAL)
                   and budget.is_number(item.get("quantity")) and item["quantity"] > 1)
        if per_head or several:
            item["ask"] = ASK_HEADCOUNT


def keep_usable(item: Dict[str, Any]) -> None:
    """Take out, in place, what a saved or imported line can't mean."""
    double, price_of = item.get("double"), item.get("price_of")
    for field, usable in (
        ("menu", item.get("menu") in (MAIN, SPECIAL)),
        ("ask", item.get("ask") in ASKS),
        ("double", isinstance(double, int) and not isinstance(double, bool) and double > 0),
        ("left_out", item.get("left_out") is True),
        ("price_of", isinstance(price_of, dict) and set(price_of) == set(PRICE_OF_FIELDS)
         and all(isinstance(v, str) and v for v in price_of.values())),
    ):
        if not usable:
            item.pop(field, None)


# ---------------------------------------------------------------------------
# What a line is, in the seven languages of the app
# ---------------------------------------------------------------------------


def _words(*patterns: str) -> "re.Pattern[str]":
    return re.compile("|".join(patterns), re.IGNORECASE)


_COUNTS = (r"(?:\d+|two|three|four|five|six|seven|zwei|drei|vier|fünf|sechs|sieben|deux|trois|quatre|cinq|six|sept|"
           r"dos|tres|cuatro|cinco|seis|siete)")
# Not every guest eats this: by kind, so that the couple's own words can be searched for it.
_SPECIAL = {
    "vegan": _words(r"\bvegan\w*", r"\bv[ée]g[ée]talien\w*", r"\bвеган\w*", "纯素", "純素", "ヴィーガン", "ビーガン"),
    "vegetarian": _words(r"\bvegetar\w*", r"\bv[ée]g[ée]tari\w*", r"\bveggies?\b", r"\bвегетариан\w*", "素食", "素菜", "素餐",
                         "ベジタリアン", "菜食"),
    "children": _words(
        r"\bchild(?:ren)?(?:['’]?s)?\b", r"\bkids?(?:['’]s)?\b", r"\btoddlers?\b", r"\binfants?\b",
        r"\bkinder(?=men[uü]|teller|essen|gericht|portion|\b)", r"\benfants?\b", r"\bniñ[oa]s?\b", r"\binfantil(?:es)?\b",
        r"\bдетск(?:ое|ие|ий|ая|их|ого|ую)\b", r"\bдет(?:и|ей|ям)\b", r"\bреб[её]н(?:ок|ка)\b",
        "儿童", "兒童", "小孩", "孩子", "子供", "子ども", "こども", "お子様", "キッズ"),
    "diet": _words(r"\bgluten\w*", r"\b(?:без)?глютен\w*", "无麸质", "グルテン", r"\bhalal\b", r"\bхаляль\w*", "清真", "ハラー?ル",
                   r"\b(?:ko|ka)s[c]?her\w*", r"\bcas?cher\b", r"\bкошер\w*", r"\bla[ck]tos\w*", r"\bdairy\b", r"\ballerg\w*",
                   r"\bаллерг\w*", "过敏", "アレルギー", r"\bdiet(?:ary)?\b", r"\bpes[ck][ae]tari\w*"),
}
# The same in running text: "mit drei Kindern", "двое детей", "our baby".
_SPECIAL_SAID = {**_SPECIAL, "children": _words(
    _SPECIAL["children"].pattern, r"\bchild\w*", r"\bbab(?:y|ies)\b", r"\bkind(?:er\w*|es)?\b", r"\bb[ée]b[ée]s?\b", r"\bhij[oa]s?\b",
    r"\bдет(?:ьми|ях|к\w*|ск\w*)", r"\bреб[её]н\w*", r"\bмалыш\w*", "宝宝", "赤ちゃん")}
# A meal for a guest.
_FOOD = _words(
    r"\b(?:\w*-)?menus?\b", r"\w*men[üú]s?\b", r"\bdinners?\b", r"\blunch(?:es|eon)?\b", r"\bbrunch\b", r"\bsuppers?\b",
    r"\bmeals?\b", r"\w*buff?ets?\b", r"\bbanquets?\b", r"\bcatering\b", r"\bbarbecue\b", r"\bbbq\b", r"\bwedding\s+breakfast\b",
    r"\bfood\b", r"\bhog\s+roast\b", r"\bpaella\b", r"\w*(?:abend|mittag|hochzeits|fest|kinder)essen\b", r"\bessen\b", r"\bspeisen\b", r"\bverpflegung\b",
    r"\bd[iî]ners?\b", r"\bd[ée]jeuners?\b", r"\brepas\b", r"\btraiteur\b", r"\bcenas?\b", r"\bcomidas?\b", r"\balmuerzos?\b",
    r"\bbanquetes?\b", r"\bужин\w*", r"\bобед\w*", r"\bбанкет\w*", r"\bменю\b", r"\bкейтеринг\w*", r"\bфуршет\w*", r"\bпитани[ея]\b",
    r"\bшведск\w+\s+стол\b", "晚宴", "婚宴", "喜宴", "宴席", "酒席", "套餐", "菜单(?!卡)", "菜單", "自助餐", "晚餐", "午餐", "餐饮",
    "ディナー", "ランチ", "お?食事", "料理", "コース", "ビュッフェ", "ブッフェ", "メニュー(?!表)")
_WHOLE_MENU = re.compile(rf"\b{_COUNTS}[-\s]*(?:courses?|g[aä]ng\w*|plats?|services?|platos?|блюд\w*)\b", re.IGNORECASE)
# One course of it. All of them are eaten, so they are no menus to choose from.
_COURSE = _words(
    r"\b(?:main|first|second|third|fish|meat|cheese|last|sweet)\s+(?:course|dish)(?:es|s)?\b", r"\bmains\b", r"\bstarters?\b",
    r"\bappeti[sz]ers?\b", r"\bentr[ée]es?\b", r"\bsoups?\b", r"\bsalads?\b", r"\bdesserts?\b", r"\bcanap[ée]s?\b", r"\bside\s+dish",
    r"vorspeisen?\b", r"nachspeisen?\b", r"\bnachtisch\w*", r"\bhauptg[aä]ng\w*", r"\bhauptspeisen?\b", r"\bhauptgericht\w*", r"\w*suppen?\b",
    r"\bplats?\b", r"\bfromages?\b", r"\bentrantes?\b", r"\b(?:primer|segundo)\s+plato\b", r"\bplato\s+principal\b", r"\bpostres?\b",
    r"\bзакуск\w*", r"\bгоряч\w*", r"\bдесерт\w*", r"\bсуп\w*", r"\bсалат\w*", r"\bосновн\w+\s+блюд\w*",
    "前菜", "主菜", "头盘", "甜点", "甜品", "汤", "デザート", "スープ", "メインディッシュ")
# Priced per guest too, and no menu.
_NOT_A_MENU = _words(
    r"\bdrinks?\b", r"\bbeverages?\b", r"\bwines?\b", r"\bbeers?\b", r"\bbar\b", r"\bchampagne\b", r"\bprosecco\b", r"\bcocktails?\b",
    r"\bcoffee\b", r"\btea\b", r"\bjuices?\b", r"\bcakes?\b", r"\bchairs?\b", r"\btables?\b", r"\btableware\b", r"\blinens?\b", r"\bnapkins?\b",
    r"\bcutlery\b", r"\bcrockery\b", r"\bglass(?:es|ware)?\b", r"\bplates\b", r"\bcards?\b", r"\bfavou?rs?\b", r"\bgifts?\b", r"\bmusic\b",
    r"\bband\b", r"\bdj\b", r"\bstaff\b", r"\bcrew\b", r"\bvendors?\b", r"\bsuppliers?\b", r"\bphotograph\w*", r"\bwaiters?\b", r"\bservers?\b",
    r"\btastings?\b", r"\bfees?\b", r"\bcharges?\b", r"\btips?\b", r"\bgratuity\b", r"\bhire\b", r"\brentals?\b", r"\bdecor\w*", r"\bflowers?\b",
    r"\bbags?\b", r"\bentertain\w*", r"\bactivit\w*", r"\bbabysit\w*", r"\bcare\b", r"\brooms?\b", r"\bseats?\b", r"\bcorner\b",
    r"\binvitations?\b", r"\binvitaci[óo]n", r"\bdesign\b", r"\bprint", r"\bstyl", r"\btents?\b", r"\bmarquees?\b", r"\bjackets?\b", r"\bsuits?\b", r"\bdress(?:es)?\b", r"\bgowns?\b",
    "einladung", "druck", "zelt", r"\btentes?\b", r"\bcarpas?\b", "приглаш", "шат[её]р", "帐篷", "请柬", "请帖", "招待状", "テント",
    "getränk", r"\w*wein\b", r"\w*bier\b", r"\bsekt\b", "kaffee", r"torten?\b", "kuchen", "stuhl", "stühl", "tisch", "geschirr", "besteck", "serviett",
    r"karten?\b", "geschenk", "musik", "personal", "kellner", "betreuung", "blumen", "probeessen", "dienstleister", "animation", r"\w*ecke\b",
    r"\bboissons?\b", r"\bvins?\b", r"\bbi[èe]res?\b", r"\bcaf[ée]\b", r"\bthé\b", r"\bg[âa]teaux?\b", r"\bpi[èe]ces?\s+mont", r"\bchaises?\b",
    "vaisselle", r"\bnapp", r"\bcartes?\b", "cadeau", "musique", r"\bserveu", r"\blocation\b", r"\bfleurs?\b", "prestataire", "d[ée]gustation", r"\bgarde\b",
    r"\bbebidas?\b", r"\bvinos?\b", r"\bcervezas?\b", r"\bcava\b", r"\btartas?\b", r"\bpastel", r"\bsillas?\b", r"\bmesas?\b", "vajilla", "mantel",
    r"\bcubiertos\b", "servilleta", r"\btarjetas?\b", r"\bregalos?\b", r"\bm[úu]sica\b", r"\bcamarer", r"\balquiler\b", r"\bflores\b", r"\bbarra\b",
    "animaci[óo]n", "proveedor", r"\bprueba\b", "напит", r"\bвин[оа]\b", "алкогол", "шампанск", r"\bкофе\b", r"\bча[йя]\b", r"\bторт", r"\bстуль",
    r"\bстол(?:ы|ов|ик\w*)\b", "посуд", "салфет", "карточк", "подар", "музык", "персонал", "официант", "аренд", "аниматор", r"\bнян",
    "дегустаци", "цвет", "饮料", "飲料", "酒水", "白酒", "红酒", "啤酒", "香槟", "茶水", "咖啡", "蛋糕", "椅", "桌布", "餐桌", "餐具", "餐巾", "卡片",
    "菜单卡", "礼品", "礼物", "伴手礼", "回礼", "音乐", "服务员", "人员", "工作餐", "租", "鲜花", "花艺", "试菜", "试吃", "ドリンク", "飲み物", "ワイン",
    "ビール", "シャンパン", "コーヒー", "ケーキ", "椅子", "いす", "テーブル", "食器", "ナプキン", "カード", "メニュー表", "席札", "ギフト", "引き?出物",
    "音楽", "スタッフ", "レンタル", "装花", "試食", "シッター")
# What may stand beside "vegetarian" or "children" when the line doesn't say "menu":
# "Children under ten", "Vegetarian option", "Дети до 10 лет", "10歳未満のお子様".
_NEUTRAL = re.compile(
    r"\d+|\b(?:for|the|an?|of|to|from|up|under|over|below|above|until|age[sd]?|years?|old|yrs?|guests?|persons?|people|per|head|each|"
    r"options?|alternatives?|specials?|free|plate|portions?|dish|young(?:er)?|than|one|two|three|four|five|six|seven|eight|nine|ten|eleven|"
    r"twelve|thirteen|fourteen|für|der|die|das|unter|über|bis|ab|jahren?|gästen?|person(?:en)?|pro|teller|gericht\w*|kleine|drei|vier|"
    r"fünf|sechs|sieben|acht|neun|zehn|elf|zwölf|pour|les?|la|l|d|de|des|du|moins|plus|ans|à|jusqu|jusquà|invit[ée]s?|personnes?|par|"
    r"assiettes?|sans|para|los?|las|del|menores|hasta|años|invitad[oa]s?|personas?|por|plato|opci[óo]n|opciones|sin|diez|doce|dix|douze|"
    r"для|до|от|лет|год\w*|гост\w*|человек\w*|на|порци\w*|вариант\w*|без|блюд\w*|младше|старше|десяти|двенадцати)\b"
    r"|[岁歲以下名位人份的の用未満才歳までからお様内選项项方フリー対応]", re.IGNORECASE)
_WEDDING = _words(r"^(?:wedding|bridal|hochzeits?|braut|mariage|nupcial|bodas?|свадебн\w*|婚礼|ウェディング)$", r"^(?:and|und|et|y|и)$")
# "Adults: 58 euros. Children under ten: 21 euros."
_ADULTS = _words(r"\badults?\b", r"\bgrown-?ups?\b", r"\berwachsene\b", r"\badultes?\b", r"\badult[oa]s?\b", r"\bвзросл(?:ые|ый|ых)\b", "成人", "大人")
# The thing a line is about ends here: "Dinner WITH wine", "Menü (INKL. Getränke)".
_WITH = re.compile(
    r"[\s(（\[,，/、・]+(?:with|w/|incl\w*|inkl\w*|einschl\w*|mit|samt|avec|y\s+compris|con|incluid[oa]s?|с|со|включая|вкл\w*)"
    r"(?:\.|(?=[\s)）])|$)|(?<=.)(?:含|付き|込み)", re.IGNORECASE)
_AND = re.compile(r"\s(?:and|plus|und|et|y|и)\s|\s?[&+]\s?", re.IGNORECASE)
# What comes after such a sign is something more about a meal ("Dinner, table service",
# "Dinner at the hotel") ...
_MORE = re.compile(r"\s*[,，、;；/・]\s*|\s(?:served|at|in|on|im|am|auf|à|au|aux|dans|en|в|на|за)\s", re.IGNORECASE)
# ... and after one of these it can also be what the line really is: "Catering: drinks".
_NAMELY = re.compile(r"\s*[(（\[:：–—]\s*|\s-\s")
_INCLUDED = _words(r"\bincl", r"\binkl", r"\beinschl", r"\bcompris", r"\bincluid", r"\bвкл", "含", "付", "込", r"\bexcl", r"\bexkl", r"\bextra\b",
                   "另计", "另算", "別")
_DRINKS = _words(r"\bdrinks?\b", r"\bbeverages?\b", r"\bwines?\b", "getränk", r"\bwein\b", r"\bboissons?\b", r"\bvins?\b", r"\bbebidas?\b",
                 r"\bvinos?\b", r"\bнапит", r"\bвин[оа]\b", "酒水", "饮料", "ドリンク", "飲み物", "ワイン")
_CAKE = _words(r"\bcakes?\b", r"torten?\b", "kuchen", r"\bg[âa]teaux?\b", r"\bpi[èe]ces?\s+mont", r"\btartas?\b", r"\bpastel", r"\bторт",
               "蛋糕", "ケーキ")
# "Dinner (children under five free)" is no children's menu.
_FOR_LESS = _words(r"\bfree\b", r"\bhalf\b", r"\bkostenlos", r"\bfrei\b", r"\bgratuit", r"\bgratis\b", r"\bбесплатн", "免费", "無料")
# Two of these are two meals, not two menus for one.
_MEALS = {
    "extra": _words(r"\bmidnight\b", r"\blate[-\s]night\b", "mitternacht", r"\bminuit\b", r"\bmedianoche\b", r"\brecena\b", r"\bполноч\w*", "夜宵",
                    "宵夜", "夜食", r"\brehearsal\b", r"\bprobe", r"\br[ée]p[ée]tition\b", r"\bensayo\b", r"\bрепетици\w*", "彩排"),
    "breakfast": _words(r"\bbrunch\b", r"(?<!wedding )\bbreakfast\b", "frühstück", r"\bpetit[-\s]d[ée]jeuner\b", r"\bdesayuno\b", r"\bзавтрак\w*",
                        "早餐", "朝食"),
    "lunch": _words(r"\blunch", "mittagessen", r"\bd[ée]jeuner\b", r"\balmuerzo\b", r"\bобед\w*", "午餐", "ランチ"),
    "dinner": _words(r"\bdinner\b", r"\bsupper\b", "abendessen", r"\bd[iî]ner\b", r"\bcena\b", r"\bужин\w*", "晚餐", "晚宴", "ディナー"),
}


class _Line(NamedTuple):
    item: Dict[str, Any]
    what: str            # MAIN, SPECIAL, "course", "unsure" (a special something), "price" (one price for a meal)
    kinds: Sequence[str]  # of a special menu
    meal: str
    section: int


def _what(name: str) -> Tuple[str, List[str]]:
    """What a line of this name is, and which special kinds it names. ("", []) for
    anything that isn't eaten as a menu."""
    cut = _WITH.search(name)
    first, *others = _AND.split(name[:cut.start()] if cut and cut.start() > 0 else name)
    included = bool(_INCLUDED.search(name))
    found = _what_part(first, included)
    if not found[0] and any(_what_part(other, included)[0] == MAIN for other in others):
        return MAIN, []  # "Cocktails and dinner"
    return found


def reads_as(name: str) -> Tuple[str, List[str]]:
    """`_what`, for the module that names the lines (`names.py`)."""
    return _what(name)


def kind_of(name: str) -> str:
    """Which sort of thing a name is: "main", "special", "drinks", "cake", "other"; "" when the
    word lists here don't know it. A course of a meal is the meal."""
    what = _what(name)[0]
    if what:
        return SPECIAL if what in (SPECIAL, "unsure") else MAIN
    return next((kind for kind, words in (("drinks", _DRINKS), ("cake", _CAKE), ("other", _NOT_A_MENU)) if words.search(name)), "")


def starts_with_extra(note: str) -> bool:
    """"Including drinks", "with wine": something that comes with the thing, not the thing."""
    return bool(_WITH.match(f" {note}") or _INCLUDED.match(note.strip()))


def known_thing(name: str) -> bool:
    """Whether this is the name of a thing that the word lists here know."""
    return bool(_what(name)[0] or _NOT_A_MENU.search(name))


def only_says_what(name: str) -> bool:
    """Whether every word is one for a thing: "Wedding dinner", but not "Saltmarsh Catering"."""
    words = re.findall(r"\w+", name)
    return all(_FOOD.search(w) or _COURSE.search(w) or _NOT_A_MENU.search(w) or _WEDDING.search(w)
               or not re.search(r"\w", _NEUTRAL.sub(" ", w)) for w in words)


def says_more(label: str, name: str, *, alone: bool) -> bool:
    """Whether the offer's words for a price say what a line's own name hides: that "Main
    course" is the whole dinner, or a second "Dinner" the vegetarian menu. `alone`: no other
    line has this name."""
    ours, theirs = _what(name)[0], _what(label)[0]
    if ours == SPECIAL or (not ours and _NOT_A_MENU.search(name)):
        return False
    if theirs:
        return theirs == SPECIAL or (theirs == MAIN and ours in ("course", ""))
    return not alone and ours == MAIN and bool(_NOT_A_MENU.search(label))


def _what_part(name: str, included: bool) -> Tuple[str, List[str]]:
    """`_what` for a name without "with ..." and "and ...". When what stands before the first
    comma, bracket or "at" is a meal by itself, the line is that meal, whatever comes after
    it, and what comes after it can still say for whom: "Menu (vegetarian)"."""
    more, namely = _MORE.search(name), _NAMELY.search(name)
    sign = min((m for m in (more, namely) if m and m.start() > 0), key=lambda m: m.start(), default=None)
    if sign is not None:
        before, after = name[:sign.start()], name[sign.end():]
        what, kinds = _what_alone(before)
        other = (_NOT_A_MENU.search(after) or len(_COURSE.findall(after)) == 1) and not _FOOD.search(after)
        if what in (MAIN, SPECIAL) and (included or not other or (sign is more and _FOOD.search(before))):
            for piece in re.split(f"{_MORE.pattern}|{_NAMELY.pattern}", after, flags=re.IGNORECASE):
                if not _NOT_A_MENU.search(piece):
                    kinds += [kind for kind, words in _SPECIAL.items() if kind not in kinds and words.search(piece)
                              and not (kind == "children" and _FOR_LESS.search(piece))]
            return (SPECIAL if kinds else MAIN), kinds
    elif included:  # "Menu boissons comprises"
        food, drinks = _FOOD.search(name), _DRINKS.search(name)
        if food and drinks and food.end() <= drinks.start():
            name = name[:drinks.start()]
    return _what_alone(name)


def _what_alone(name: str) -> Tuple[str, List[str]]:
    kinds = [kind for kind, words in _SPECIAL.items() if words.search(name)]
    rest = name
    for kind in kinds:
        rest = _SPECIAL[kind].sub(" ", rest)
    food = _FOOD.search(rest)
    rest = _FOOD.sub(" ", rest)
    whole = _WHOLE_MENU.search(rest) or len(_COURSE.findall(rest)) > 1
    if _NOT_A_MENU.search(_WHOLE_MENU.sub(" ", rest)):
        return "", []
    if _COURSE.search(_WHOLE_MENU.sub(" ", rest)) and not whole:
        return ("unsure" if kinds else "course"), kinds
    if not kinds:
        adults = _ADULTS.search(rest) and not re.search(r"\w", _NEUTRAL.sub(" ", _ADULTS.sub(" ", rest)))
        return (MAIN if food or whole or adults else ""), []
    if food or whole or not re.search(r"\w", _NEUTRAL.sub(" ", rest)):
        return SPECIAL, kinds
    return "unsure", kinds


def _lines(plan: Dict[str, Any]) -> List[_Line]:
    found = []
    for number, section in enumerate(plan.get("sections") or []):
        for item in budget.lines_of({"sections": [section]}):
            name = " ".join(str(item.get("category") or "").split())
            what, kinds = _what(name)
            if not what or not budget.is_number(item.get("price")) or not budget.is_number(item.get("quantity")):
                continue
            # A menu is priced per guest, or per piece ("3 children's menus").
            if item.get("unit") not in (budget.UNIT_GUEST, budget.UNIT_PIECE) or (
                    what in (MAIN, "course") and item["unit"] == budget.UNIT_PIECE and item["quantity"] <= 1):
                what = "price" if what in (MAIN, "course") else ""
            if what:
                meal = next((meal for meal, words in _MEALS.items() if words.search(name)), "")
                found.append(_Line(item, what, kinds, meal, number))
    return found


# ---------------------------------------------------------------------------
# The number of menus
# ---------------------------------------------------------------------------


def _count(item: Dict[str, Any], quantity: float) -> None:
    item["quantity"] = quantity
    item["estimate"] = budget.product(item)


def share_menus(plan: Dict[str, Any], *, guests: Optional[int] = None, brief: str = "") -> None:
    """Every guest eats one menu: take the special ones off the main one, in place."""
    lines = _lines(plan)
    specials = [line for line in lines if line.what == SPECIAL]
    mains = [line for line in lines if line.what == MAIN]
    if any(line.meal != "extra" for line in mains):  # the midnight buffet is eaten on top
        mains = [line for line in mains if line.meal != "extra"]
    for_all = [line for line in lines if line.what in ("course", "price")]  # "Catering, 5,600 in total"
    asked_for = {kind for kind, words in _SPECIAL_SAID.items() if words.search(brief or "")}
    everyone = guests or max((line.item["quantity"] for line in mains), default=0)

    def nobody_said(line: _Line) -> bool:
        return not asked_for.intersection(line.kinds)

    for line in specials:
        if nobody_said(line):
            line.item["ask"] = ASK_NUMBER
            if (mains or for_all) and everyone and line.item["quantity"] >= everyone:
                log.info("wedding budget: nobody asked for %r: counted for nobody", line.item["category"])
                _count(line.item, 0)
    counted = [line for line in specials if line.item["quantity"] > 0]

    meals = [line.meal for line in mains]
    if len(mains) > 1 and all(meals) and len(set(meals)) == len(meals):
        for_all, mains = for_all + mains, []  # lunch and dinner: which of them do the six vegetarians eat?
    if not mains:
        # Also when no line looks like a main menu: it may have a name that isn't known here.
        if for_all or sum(line.item["quantity"] for line in counted) != guests:
            for line in counted:
                line.item["ask"] = ASK_TWICE
    elif not guests:
        if counted:
            mains[0].item["ask"] = ASK_GUESTS
    elif specials or sum(line.item["quantity"] for line in mains) > guests and len(mains) > 1:
        main, rest = mains[0].item, guests - sum(line.item["quantity"] for line in counted)
        # "40 guests, dinner for 30": that 30 is the couple's own number.
        own = main["quantity"] != guests and re.search(rf"(?<!\d){main['quantity']:g}(?!\d)", brief or "")
        if (len(mains) == 1 and counted and rest >= 0 and rest != main["quantity"] and not own
                and all(line.item["quantity"] < guests for line in counted)):
            log.info("wedding budget: %r is for %g of %d guests: the others have a menu of their own",
                     main["category"], rest, guests)
            _count(main, rest)
        for line in mains + specials:
            line.item["menu"] = line.what
        plan["guest_count"] = guests
    # "Vegetarian starter", or something of the children's beside a dinner for everybody.
    for line in lines:
        if line.what == "unsure" and any(
                other.what != "unsure" and other.what != SPECIAL and other.section == line.section for other in lines):
            line.item["ask"] = ASK_TWICE


# ---------------------------------------------------------------------------
# Two lines for the same thing
# ---------------------------------------------------------------------------

# What comes after such a word only says which kind: "Bridal bouquet WITH peonies".
_KIND_WORDS = budget.KIND_WORDS | frozenset("aus из aux".split())
_CJK = r"぀-ヿ㐀-鿿"
# "Bridal bouquet (peonies)", "Bridal bouquet: peonies", "Bridal bouquet - peonies"
_ASIDE = re.compile(r"\s*[(（\[:：–—,，、]\s*|\s+-\s+")
# With one of these in what differs, both are needed: the ceremony's flowers and the
# reception's, the way there and the way back, the chairs and the hire of them.
_BOTH_NEEDED = _words(
    r"\b(?:brides?|grooms?|bridesmaids?|groomsm[ae]n|girls?|boys?|mothers?|fathers?|parents?|guests?|child(?:ren)?|kids?|adults?|couple|family|staff|"
    r"ceremony|reception|church|chapel|registry|party|dinner|lunch|brunch|drinks?|cocktails?|first|second|third|morning|afternoon|evening|night|"
    r"days?|arrival|departure|return|outdoor|indoor|entrance|aisle|altar|tables?|chairs?|cars?|bar|hall|house|hotel|hire|rental|delivery|"
    r"set-?up|clean\w*|collection|deposit|balance|final|extra|additional|spare|before|after|envelopes?|hours?)\b",
    r"\b(?:braut|bräutigam\w*|brautjungfern?|trauzeug\w*|blumenmädchen|eltern|mutter|vater|gäste|kinder|erwachsene|trauung|standesamt|kirche|"
    r"empfang|feier|party|abend\w*|mittag\w*|morgen|nacht|hinfahrt|rückfahrt|stühle|tische|auto|miete|lieferung|aufbau|abbau|reinigung|"
    r"anzahlung|rest\w*|zusätzlich\w*|umschläge)\b",
    r"\b(?:mari[ée]e?s?|t[ée]moins?|demoiselles?|m[èe]res?|p[èe]res?|parents?|invit[ée]s?|enfants?|adultes?|c[ée]r[ée]monie|r[ée]ception|[ée]glise|"
    r"mairie|soir(?:[ée]e)?|d[iî]ner|d[ée]jeuner|aller|retour|chaises?|tables?|voitures?|location|livraison|installation|nettoyage|acompte|solde|"
    r"suppl[ée]mentaires?|enveloppes?)\b",
    r"\b(?:novi[oa]s?|damas?|padrin\w*|madrin\w*|madres?|padres?|testigos?|invitad\w*|niñ\w*|adult\w*|ceremonia|recepci[óo]n|iglesia|fiesta|cena|"
    r"comida|noche|tarde|mañana|ida|vuelta|sillas?|mesas?|coches?|alquiler|entrega|montaje|limpieza|señal|resto|extra|adicional(?:es)?|sobres)\b",
    r"\b(?:невест\w*|жених\w*|подруж\w*|свидетел\w*|родител\w*|мам\w*|гост\w*|дет\w*|взросл\w*|церемони\w*|регистраци\w*|при[её]м\w*|церк\w*|"
    r"загс\w*|вечер\w*|ужин\w*|обед\w*|туда|обратно|стуль\w*|стол\w*|машин\w*|аренд\w*|доставк\w*|монтаж\w*|уборк\w*|аванс\w*|остаток|"
    r"дополнительн\w*|конверт\w*)\b",
    "新郎", "新娘", "伴娘", "伴郎", "父母", "宾客", "儿童", "成人", "仪式", "教堂", "迎宾", "晚宴", "婚宴", "上午", "下午", "晚上", "去程", "回程", "椅", "桌",
    "车", "租", "送货", "安装", "搭建", "清洁", "定金", "尾款", "额外", "信封", "新婦", "花嫁", "親族", "両親", "ゲスト", "子供", "大人", "挙式", "披露宴", "教会",
    "二次会", "受付", "行き", "帰り", "テーブル", "車", "レンタル", "配送", "設営", "撤去", "清掃", "残金", "追加", "封筒")


def _plain(name: str) -> str:
    return " ".join(re.findall(r"[^\W_]+(?:['’]\w+)?", name.lower()))


def _before(name: str) -> str:
    """ "Bridal bouquet with peonies" -> "bridal bouquet"; "" when there is no such word."""
    words = _plain(name).split()
    at = next((i for i, word in enumerate(words) if i and word in _KIND_WORDS), 0)
    return " ".join(words[:at])


def _says_enough(words: Sequence[str]) -> bool:
    """Whether a name is more than "flowers" or "music": two words, a German one such as
    "Brautstrauß", or three characters of Chinese or Japanese."""
    text = "".join(words)
    return (len(words) > 1 or bool(re.match(r"(?:braut|hochzeit|tisch|trau|blumen)\w{4}", text))
            or len(re.findall(f"[{_CJK}]", text)) >= 3)


def _split(a: str, b: str) -> Optional[Tuple[List[str], str, str]]:
    """What two names share, and what is left of each: at their end ("peony | bridal
    bouquet"), at their beginning when that is long ("ramo de novia de | peonías"), or
    before a bracket or colon. None when they share nothing that tells what they are."""
    head_a, head_b = (_ASIDE.split(name, maxsplit=1) for name in (a, b))
    if _plain(head_a[0]) == _plain(head_b[0]) and len(head_a) + len(head_b) > 2:
        return _plain(head_a[0]).split(), " ".join(head_a[1:]), " ".join(head_b[1:])
    # Chinese and Japanese don't put spaces between words: there a character counts as one.
    one, two = (re.findall(f"[{_CJK}]|[^\\W{_CJK}_]+", _plain(name)) for name in (a, b))
    asian = bool(one and two and re.match(f"[{_CJK}]", one[-1]))
    space = "" if asian else " "
    for turn, least in ((-1, 3 if asian else 2), (1, 3)):
        x, y = one[::turn], two[::turn]
        same = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
        if same >= least and len(x) > same and len(y) > same:
            return x[:same][::turn], space.join(x[same:][::turn]), space.join(y[same:][::turn])
    return None


def same_thing(a: str, b: str) -> bool:
    """Whether two things with a price in the offers are two kinds of one."""
    return _same_thing(a, b, together=True, offered=True)


def _same_thing(a: str, b: str, *, together: bool, offered: bool) -> bool:
    """Whether the lines `a` and `b` are two offers for one thing. `together`: they stand in
    the same section. `offered`: both prices are in the couple's own documents; only then is a
    likeness enough. A list of the model's own has no two offers for one thing."""
    name_a, name_b = _plain(a), _plain(b)
    if not name_a or not name_b:
        return False
    if name_a == name_b:
        return together or (offered and _says_enough(name_a.split()))
    thing_a, thing_b = _before(a), _before(b)
    if (thing_a or thing_b) and (thing_a or name_a) == (thing_b or name_b):
        return together or (offered and _says_enough((thing_a or name_a).split()))
    parts = _split(a, b) if offered else None
    if parts is None:
        return False
    shared, rest_a, rest_b = parts
    return _says_enough(shared) and not _BOTH_NEEDED.search(f"{rest_a} | {rest_b}")


def mark_doubles(plan: Dict[str, Any], *, guests: Optional[int] = None, offers: str = "") -> None:
    """Give the lines for one and the same thing the same number, in place."""
    prices: Set[float] = {p.value for p in budget.prices_in(offers)}
    groups: List[List[Tuple[int, Dict[str, Any]]]] = []
    for number, section in enumerate(plan.get("sections") or []):
        for item in budget.lines_of({"sections": [section]}):
            # A special menu is one of the menus, and what nobody takes costs nothing.
            if item.get("menu") == SPECIAL or item.get("quantity") == 0 or not item.get("estimate"):
                continue
            name, price = str(item.get("category") or ""), item.get("price", item["estimate"])
            for group in groups:
                if any(_same_thing(name, str(other.get("category") or ""), together=number == where,
                                   offered=price in prices and other.get("price", other["estimate"]) in prices)
                       for where, other in group):
                    group.append((number, item))
                    break
            else:
                groups.append([(number, item)])
    doubles = [
        items for items in ([item for _, item in group] for group in groups)
        # 20 with beef and 20 with fish for 40 guests: they share it, both are needed.
        if len(items) > 1 and not (guests and all(i.get("unit") == budget.UNIT_GUEST for i in items)
                                   and sum(i["quantity"] for i in items) <= guests)
    ]
    for mark, items in enumerate(doubles, start=1):
        log.info("wedding budget: %d offers for the same thing: %s", len(items), [i["category"] for i in items])
        for item in items:
            item["double"] = mark
