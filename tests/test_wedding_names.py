"""A budget whose lines are called by the supplier's name (KI-260), and things for the table that
come once per guest (KI-261). The plans and price lists are the ones of DV-398."""

from __future__ import annotations

import asyncio
import json
import re

import pytest

from backend.products.atelier.wedding import budget, choices, names, planner, tables
from backend.products.atelier.wedding import presets as pr

LIST = (
    "Angebot der Dorfküche Lindenau, 4. März 2027. Drei-Gänge-Menü: 62 Euro pro Person. Vegetarisches Menü: 54 Euro pro Person. "
    "Kindermenü: 24 Euro pro Kind. Getränkepauschale: 18 Euro pro Gast. Hochzeitstorte: 6 Euro pro Gast. Servicekräfte: 32 Euro "
    "pro Stunde, mindestens drei.\n\nBlumen Rosengarten: Brautstrauß mit Pfingstrosen 140 Euro. Brautstrauß mit Wiesenblumen 80 "
    "Euro. Tischgesteck 26 Euro pro Stück.\n"
)
BRIEF = ("40 Gäste im Mai, Abendessen von der Dorfküche Lindenau, Blumen von Blumen Rosengarten; sechs Gäste essen vegetarisch, "
         "drei Kinder kommen mit. Bitte auf Deutsch.")
ENGLISH = ("Three-course dinner: 58 euros per guest. Vegetarian menu: 52 euros per guest. Children under ten: 21 euros. Waiters: 34 "
           "euros an hour each, at least four.\nPrice list, Petal and Stem. Bridal bouquet with peonies: 145 euros. Bridal bouquet "
           "with wildflowers: 85 euros. Table arrangement: 28 euros each. Flower arch: 390 euros.")
NAMED = "40 guests in May, dinner by Saltmarsh Catering, flowers by Petal and Stem; six are vegetarians, and three children come"


def line(category, price, quantity=1, unit="guest", notes="", **more):
    return {"category": category, "price": price, "unit": unit, "quantity": quantity, "notes": notes, **more}


# de_0 as the model wrote it; de_1 is the same with fewer lines.
COOK, FLORIST = "Dorfküche Lindenau", "Blumen Rosengarten"
DE_0 = [("Food", [line(COOK, 62, 40, notes="Three-course menu for adults"), line(COOK, 54, 6, notes="Vegetarian menu for vegetarians"),
                  line(COOK, 24, 3, notes="Children's menu for three children"), line(COOK, 18, 40, notes="Drink package for adults"),
                  line(COOK, 6, 40, notes="Hochzeitstorte (wedding cake) for adults")]),
        ("Flowers", [line(FLORIST, 140, 1, "piece", "Brautstrauß mit Pfingstrosen (bridal bouquet with peonies)"),
                     line(FLORIST, 80, 1, "piece", "Brautstrauß mit Wiesenblumen (bridal bouquet with meadow flowers)"),
                     line(FLORIST, 26, 40, "piece", "Tischgesteck (table decoration) for each guest")]),
        ("Service", [line("Servicekräfte", 32, 3, "hour", "Minimum three service staff for three hours each", hours=3)])]


class _Client:
    def __init__(self, plan):
        self.plan, self.asked = plan, []

    async def chat(self, messages, **settings):
        self.asked.append(messages[-1]["content"])
        return json.dumps(self.plan)


def planned(*sections, brief=BRIEF, offers=LIST, guests=40):
    """The lines of a plan the model answers with, after everything the app does to it."""
    sections = [(s if isinstance(s, tuple) else ("All", s)) for s in sections]
    written = {"kind": "budget", "title": "b", "sections": [{"title": t, "items": i} for t, i in sections]}
    spec = pr.PlanSpec(kind="budget", guest_count=guests, notes=brief)
    plan = asyncio.run(planner.VLMPlanAuthor(_Client(written)).author(spec, grounding_context=offers))
    return plan, list(budget.lines_of(plan))


def called(items):
    return [i["category"] for i in items]


# --- KI-260: the name of a line ---------------------------------------------------


def test_lines_with_the_suppliers_name_say_what_they_are():
    plan, items = planned(*DE_0)
    assert called(items) == ["Drei-Gänge-Menü", "Vegetarisches Menü", "Kindermenü", "Getränkepauschale", "Hochzeitstorte",
                             "Brautstrauß mit Pfingstrosen", "Brautstrauß mit Wiesenblumen", "Tischgesteck", "Servicekräfte"]
    assert items[0]["notes"] == "Dorfküche Lindenau: Three-course menu for adults"
    assert [i["quantity"] for i in items[:5]] == [31, 6, 3, 40, 40] and plan["guest_count"] == 40
    assert [i.get("double") for i in items] == [None] * 5 + [1, 1, None, None]  # only the two bouquets
    assert (items[7]["quantity"], items[7]["estimate"], items[7]["ask"]) == (5, 130, "tables")
    assert plan["summary"]["total_estimate"] == 5384 - 9 * 62 - 35 * 26


def test_the_notes_say_it_where_no_price_does():
    """The same plan without the price list, or with one that has two things at one price."""
    for offers in ("", LIST.replace("54 Euro", "62 Euro").replace("24 Euro", "62 Euro")):
        _, items = planned(*DE_0, offers=offers)
        assert called(items)[:3] == ["Three-course menu for adults", "Vegetarian menu for vegetarians", "Children's menu for three children"]
        assert items[0]["notes"] == COOK and [i["quantity"] for i in items[:3]] == [31, 6, 3]
        assert [i.get("double") for i in items[:5]] == [None] * 5 and items[7].get("double") is None


@pytest.mark.parametrize("name, brief", [
    ("Saltmarsh Catering", NAMED), ("Saltmarsh Catering: {}", NAMED), ("{} (Saltmarsh Catering)", NAMED), ("Cocina La Ribera", "cena de Cocina La Ribera"),
    ("Traiteur Dubois", "dîner par Traiteur Dubois"), ("Кухня Лавр", "ужин от «Кухня Лавр»"), ("海风餐厅", "婚宴由 海风餐厅 负责")])
def test_suppliers_are_known_from_the_brief(name, brief):
    things = ("Three-course dinner", "Vegetarian menu", "Wedding cake")
    items = [line(name.format(thing), price, count, notes="" if "{}" in name else thing)
             for thing, price, count in zip(things, (58, 52, 7), (40, 6, 40))]
    _, items = planned(items, brief=f"40 guests, six vegetarians; {brief}", offers="")
    assert called(items) == list(things) and [i["quantity"] for i in items] == [34, 6, 40] and not any("double" in i for i in items)
    assert all(i["notes"] == name.replace(": {}", "").replace("{} (", "").strip(")") for i in items)


def test_a_section_heading_says_as_little():
    _, items = planned(("Flowers", [line("Flowers", 120, 1, "piece", "Bridal bouquet (estimate)"), line("Flowers", 300, 1, "total", "Flower arch")]),
                       offers="", brief="40 guests")
    assert called(items) == ["Bridal bouquet (estimate)", "Flower arch"] and not any("double" in i for i in items)


def test_a_price_says_what_a_name_hides():
    # veg_0: "Main course" is one course of a dinner, until the price says that it is the dinner.
    _, items = planned([line("Main course", 58, 40, notes="Three-course dinner for 40 guests"), line("Vegetarian menu", 52, 6),
                        line("Children under 10", 21, 3)], offers=ENGLISH, brief=NAMED)
    assert items[0]["category"] == "Main course (Three-course dinner)" and [i["quantity"] for i in items] == [31, 6, 3]
    assert not any("ask" in i for i in items)
    # de_c1: the second "Dinner Menu" costs as much as the vegetarian one.
    _, items = planned([line("Dinner Menu", 62, 34), line("Dinner Menu", 54, 6), line("Children's Menu", 24, 3)])
    assert called(items) == ["Dinner Menu", "Dinner Menu (Vegetarisches Menü)", "Children's Menu"]
    assert [(i["quantity"], i["menu"]) for i in items] == [(31, "main"), (6, "special"), (3, "special")]
    assert not any("double" in i for i in items)


@pytest.mark.parametrize("items", [
    [line("Bridal bouquet", 145, 1, "piece"), line("Bridal bouquet", 85, 1, "piece", "Alternative bouquet for the bride")],
    [line("Bouquet", 145, 1, "piece", "with peonies"), line("Bouquet", 85, 1, "piece", "with wildflowers")],
    [line("Hair and makeup (bride)", 200, 1, "total"), line("Hair and makeup (mothers)", 150, 1, "total")],
    [line("Three-course dinner", 58, 40), line("Waiters", 34, 4, "hour", hours=4), line("Flower arch", 390, 1, "total", "Petal and Stem")],
    [line("Main course", 30, 40), line("Dessert", 12, 40)],       # no price of the offer
    [line("Table hire", 58, 5, "table")],                          # the dinner's price by chance
    [line("Vegetarian menu", 58, 6)],                              # the name says more than the price
])
def test_names_that_say_what_the_line_is_stay(items):
    brief = NAMED + "; hair and makeup by Anna, one bridal bouquet"
    before = [(i["category"], i["notes"]) for i in items]
    names.name_the_lines({"sections": [{"title": "All", "items": items}]}, brief=brief, offers=ENGLISH)
    assert [(i["category"], i["notes"]) for i in items] == before


@pytest.mark.parametrize("name,brief,notes,menus", [
    ("Catering", "40 Gäste, sechs essen vegetarisch", ("Drei-Gänge-Menü", "Vegetarisch", "Getränke", "Service"), (34, 6)),
    ("海边餐饮", "40位客人，六位素食", ("三道菜晚宴", "素食菜单", "酒水", "服务"), (34, 6)),
    ("Saltmarsh", "40 guests, six vegetarians", ("three-course dinner", "vegetarian", "drinks", "service"), (34, 6)),
], ids=["general", "chinese", "unknown"])
def test_one_general_name_for_different_things(name, brief, notes, menus):
    # Nothing in the offers says it: only the notes do.
    items = [line(name, price, count, notes=note) for price, count, note in zip((58, 54, 22, 8), (40, 6, 40, 40), notes)]
    _, lines = planned(items, brief=brief, offers="")
    assert [item["category"] for item in lines] == [note[:1].upper() + note[1:] for note in notes]
    assert {item["notes"] for item in lines} == {name}
    assert tuple(item["quantity"] for item in lines[:2]) == menus
    assert not any("double" in item for item in lines)


@pytest.mark.parametrize("notes", [
    ("beef", "fish"), ("Beef with potatoes", "Fish with drinks included"), ("Including drinks", "Three-course meal"),
    ("Three-course menu, vegetarian options available", "Buffet"), ("inkl. Getränke", "Drei-Gänge-Menü")])
def test_two_dinners_stay_two_offers(notes):
    _, lines = planned([line("Dinner", 58, 40, notes=notes[0]), line("Dinner", 54, 40, notes=notes[1])], brief="40 guests", offers="")
    assert [(item["category"], item["notes"], item.get("double")) for item in lines] == [("Dinner", note, 1) for note in notes]


def test_flowers_twice_are_the_bouquet_and_the_tables():
    _, lines = planned([line("Flowers", 145, 1, "piece", "Bridal bouquet"), line("Flowers", 26, 40, "piece", "Table arrangement")],
                       brief="40 guests", offers="")
    assert [(item["category"], item["quantity"], item.get("double")) for item in lines] == [
        ("Bridal bouquet", 1, None), ("Table arrangement", 5, None)]


def test_a_line_nobody_can_tell_anything_about_stays():
    items = [line(COOK, 10, 40), line(COOK, 11, 40, notes="estimate")]
    names.name_the_lines({"sections": [{"title": "Food", "items": items}]}, brief=BRIEF, offers="")
    assert called(items) == [COOK, COOK]


def test_what_an_offer_says_about_its_prices():
    found = {price: label.name for price, label in names.labels(LIST).items()}
    assert found == {62: "Drei-Gänge-Menü", 54: "Vegetarisches Menü", 24: "Kindermenü", 18: "Getränkepauschale", 6: "Hochzeitstorte",
                     32: "Servicekräfte", 140: "Brautstrauß mit Pfingstrosen", 80: "Brautstrauß mit Wiesenblumen", 26: "Tischgesteck"}
    # A part of a document that begins in the middle of a name, and the same part twice.
    assert names.labels(LIST + "risches Menü: 54 Euro pro Person.\n" + LIST)[54].name == "Vegetarisches Menü"
    for text, name in (("Adults 58 euros per guest, children 21 euros", "children"), ("Menu (3 courses): $21", "Menu"),
                       ("The dinner costs 21 euros a head.", "dinner"), ("晚宴：21元/人", "晚宴"), ("Ужин — 21 руб. с человека", "Ужин")):
        assert names.labels(text)[21].name == name, text
    for text in ("21 guests come on 21 May", "We charge 21 euros", "Dinner: 21 euros. Lunch: 21 euros", "Price per person: 21 euros", "21 euros"):
        assert 21 not in names.labels(text), text


# One list in the seven languages of the app, with what the price is for before it and after it.
PER = {
    "english": ("Three-course dinner: {}. Vegetarian menu: {}. Table arrangement: {}.", "per person", "each", "{} euros"),
    "german": ("Drei-Gänge-Menü: {}. Vegetarisches Menü: {}. Tischgesteck: {}.", "pro Person", "pro Stück", "{} Euro"),
    "french": ("Menu trois plats : {}. Menu végétarien : {}. Centre de table : {}.", "par personne", "la pièce", "{} euros"),
    "spanish": ("Cena de tres platos: {}. Menú vegetariano: {}. Centro de mesa: {}.", "por persona", "cada uno", "{} euros"),
    "russian": ("Ужин: {}. Вегетарианское меню: {}. Композиция на стол: {}.", "с человека", "за штуку", "{} руб."),
    "chinese": ("三道菜晚宴：{}。素食菜单：{}。桌花：{}。", "每人", "每个", "{}元"),
    "japanese": ("ディナーコース：{}。ベジタリアンメニュー：{}。装花：{}。", "お一人様", "1個", "{}円"),
}


@pytest.mark.parametrize("first", [True, False], ids=["before", "after"])
@pytest.mark.parametrize("language", PER)
def test_what_a_price_is_for_is_no_name(language, first):
    text, guest, piece, money = PER[language]
    gap = "" if language in ("chinese", "japanese") else " "
    said = [f"{unit}{gap}{money.format(n)}" if first else f"{money.format(n)}{gap}{unit}"
            for n, unit in ((58, guest), (52, guest), (26, piece))]
    things = [part.split("：")[0].split(":")[0].strip() for part in re.split(r"[.。]", text) if part.strip()]
    found = names.labels(text.format(*said))
    assert {price: label.name for price, label in found.items()} == dict(zip((58, 52, 26), things))
    assert all(label.per_unit for label in found.values())


@pytest.mark.parametrize("text, expected", [
    ("三道菜晚宴 每位400元，素食菜单 每位350元，酒水每位120元", {400: "三道菜晚宴", 350: "素食菜单", 120: "酒水"}),
    ("Getränke pro Kopf 18 Euro, Kindermenü pro Kind 24 Euro", {18: "Getränke", 24: "Kindermenü"}),
    ("Dinner (per person): 58 euros, drinks, per head: 17 euros", {58: "Dinner", 17: "drinks"}),
    ("Dinner per person costs 58 euros", {58: "Dinner"}), ("Table flowers per table 26 euros", {26: "Table flowers"}),
    ("晚宴每位客人400元，每桌鲜花180元", {400: "晚宴", 180: "鲜花"}),
    ("Getränke p.P. 18 Euro. Menü 58 Euro p.P. Torte 6 Euro p.P.", {18: "Getränke", 58: "Menü", 6: "Torte"}),
    ("Ужин 58 руб. с человека. Торт 6 руб. Вино 7 руб.", {58: "Ужин", 6: "Торт", 7: "Вино"}),
    ("Bartender per hour: $45 and servers per hour: $30", {45: "Bartender", 30: "servers"}),
    # Nothing is left, so the note has to say it.
    ("Per person: 58 euros. 每人：400元", {}), ("Dinner: 58 euros, per child 21 euros", {58: "Dinner"}),
    # Part of the name, not what the price is for.
    ("Flowers: a bouquet 85 euros", {85: "bouquet"}), ("Flowers for each table 26 euros", {26: "Flowers for each table"}),
    ("Fleurs de la table 26 euros", {26: "Fleurs de la table"}), ("Композиция на стол 900 руб.", {900: "Композиция на стол"})])
def test_the_name_stands_before_what_the_price_is_for(text, expected):
    assert {price: label.name for price, label in names.labels(text).items()} == expected


@pytest.mark.parametrize("offers", ["三道菜晚宴：每位400元。素食菜单：每位350元。酒水：每位120元。", "每位400元。每位350元。每位120元。"], ids=["list", "prices only"])
def test_a_chinese_supplier_with_a_list(offers):
    items = [line("海边餐饮", price, count, notes=note) for price, count, note in ((400, 40, "三道菜晚宴"), (350, 6, "素食菜单"), (120, 40, "酒水"))]
    _, lines = planned(items, brief="40位客人，六位素食，海边餐饮负责晚宴", offers=offers)
    assert [(item["category"], item["quantity"], item["notes"], item.get("double")) for item in lines] == [
        ("三道菜晚宴", 34, "海边餐饮", None), ("素食菜单", 6, "海边餐饮", None), ("酒水", 40, "海边餐饮", None)]


def test_a_table_piece_priced_per_guest_before_its_price_stays():
    assert counted("Table arrangement", offers="Table arrangement: per guest 26 euros") == 40
    assert counted("Table arrangement", offers="Table arrangement: per piece 26 euros") == "5 tables"


def test_the_model_is_told_where_the_suppliers_name_goes():
    spec = pr.PlanSpec(kind="budget", guest_count=40, notes="x").normalized()
    assert "name of a supplier goes into the notes" in planner.build_authoring_messages(spec)[1]["content"]


def test_a_saved_plan_keeps_its_names_and_numbers():
    written = {"kind": "budget", "title": "Ours", "sections": [{"title": t, "items": [{**i, "estimate": 1, "actual": 0} for i in items]}
                                                               for t, items in DE_0]}
    again = pr.plan_from_json(json.dumps(written))
    assert [(i["category"], i["quantity"], i.get("ask")) for i in budget.lines_of(again)] == [
        (i["category"], i["quantity"], None) for _, items in DE_0 for i in items]


# --- KI-261: one for each table -----------------------------------------------------


def counted(name, quantity=40, unit="piece", price=26, *, guests=40, brief="40 guests in May", offers=""):
    plan = {"sections": [{"title": "All", "items": [line(name, price, quantity, unit)]}]}
    budget.work_out(plan, guests=guests, offers=offers)
    tables.one_each(plan, guests=guests, brief=brief, offers=offers)
    item = plan["sections"][0]["items"][0]
    assert item["estimate"] == item["price"] * item["quantity"]
    return item["quantity"] if item.get("ask") != choices.ASK_TABLES else f"{item['quantity']} tables"


@pytest.mark.parametrize("name", [
    "Table arrangement", "Table Centerpiece", "Centrepieces", "Table flowers", "Flowers for the tables", "Tablecloths", "Table runner", "Table decorations",
    "Tischgesteck", "Tischblumen", "Tischdekoration", "Tischdecken", "Blumen für die Tische", "Centre de table", "Fleurs pour les tables", "Nappes",
    "Centro de mesa", "Flores para las mesas", "Manteles", "Композиции на столы", "Скатерти", "Цветы на столах", "桌花", "桌布", "テーブル装花", "卓上花"])
def test_what_stands_on_a_table_is_counted_once_per_table(name):
    assert counted(name) == "5 tables" and counted(name, guests=None) == 40
    assert counted(name, 8) == 8 and counted(name, 40, "total") == 1


@pytest.mark.parametrize("name", [
    "Place cards", "Table cards", "Napkins", "Menu cards", "Wedding favours", "Table settings", "Table gifts", "Chairs", "Tableware", "Table wine",
    "Tischkarten", "Platzkarten", "Servietten", "Menükarten", "Gastgeschenke", "Tischgedeck", "Tischgeschenke", "Stuhlhussen", "Getränke am Tisch",
    "Marque-places", "Serviettes de table", "Cadeaux d'invités", "Tarjetas de mesa", "Servilletas", "Recuerdos", "Карточки на столы", "Салфетки",
    "餐巾", "席位卡", "伴手礼", "席札", "ナプキン", "引き出物", "Dinner", "Bridal bouquet", "Boutonnieres"])
def test_what_everybody_gets_stays(name):
    assert counted(name) == 40


@pytest.mark.parametrize("brief, offers", [
    ("40 guests, 40 table arrangements", ""), ("40 guests; table arrangements for every guest", ""), ("40 Gäste; Tischgestecke, eins für jeden Gast", ""),
    ("40 guests", "Table arrangement: 26 euros each, centrepieces from 40 pieces"), ("40 guests", "Table arrangement: 26 euros per guest"),
    ("40 guests", "Table arrangement (40 pieces): 26 euros each"),
    ("We are 40. We want 40 table arrangements as gifts.", ""), ("40 Gäste. Ein Tischgesteck pro Gast als Geschenk.", ""),
    ("40 invitados. Cada invitado recibe un centro de mesa de regalo.", ""), ("40 invités. Chaque invité reçoit un centre de table en cadeau.", ""),
    ("40 guests. The favours are table arrangements, one for each guest.", ""), ("40 гостей. Каждому гостю настольная композиция в подарок.", ""),
    ("40位客人。每位客人一份桌花作为伴手礼。", "")])
def test_so_many_are_wanted(brief, offers):
    assert counted("Table arrangement", brief=brief, offers=offers) == 40


@pytest.mark.parametrize("brief, offers", [
    ("40 guests, dinner and table arrangements", ""), ("40 guests, table arrangements, 40 place cards", ""), ("dinner for 40 guests with table flowers", ""),
    ("40 guests, 40 favours and table flowers", ""), ("40 gifts for the guests, flowers on the tables", ""),
    ("Place cards as a gift for 40 guests and table flowers", ""), ("Table flowers in white. Gifts for all 40 guests.", ""),
    ("40 guests", "Table arrangement: 26 euros each"), ("40 guests", "Place cards: 2 euros per guest. Table arrangement: 26 euros each"),
    ("40 Gäste, sechs davon essen vegetarisch. Abendessen, Getränke, Torte, Brautstrauß und Tischgestecke", LIST)])
def test_so_many_are_not_wanted(brief, offers):
    assert counted("Table arrangement", brief=brief, offers=offers) == "5 tables"


def test_the_price_of_the_arrangements_is_forty():
    assert counted("Table arrangement", price=40, offers="Table arrangement: 40 euros each") == "5 tables"


def test_the_offer_knows_it_better_than_the_name():
    """A later German plan calls the table flowers "Bouquet of peonies"."""
    _, items = planned([line("Bouquet of peonies", 26, 40, "piece", "Bouquet of wildflowers: 26 Euro per piece")])
    assert (items[0]["category"], items[0]["quantity"], items[0]["estimate"]) == ("Bouquet of peonies (Tischgesteck)", 5, 130)
    assert counted("Napkins", offers="Table arrangement: 26 euros each") == 40


def test_a_price_per_guest_is_meant_as_one():
    assert counted("Table decoration", unit="guest", price=4) == 40  # the model's own estimate
    plan = {"sections": [{"title": "All", "items": [line("Tischgesteck", 26, 40, "guest")]}]}
    budget.work_out(plan, guests=40, offers=LIST)
    tables.one_each(plan, guests=40, offers=LIST)
    assert plan["sections"][0]["items"][0]["unit"] == "table" and plan["sections"][0]["items"][0]["estimate"] == 130


@pytest.mark.parametrize("brief, expected", [
    ("", 5), ("40 guests at four tables", 4), ("6 round tables", 6), ("tables of ten", 4), ("10er-Tische", 4), ("an fünf Tischen", 5), ("7 große Tische", 7),
    ("Tische zu zehn", 4), ("huit tables", 8), ("mesas de 10", 4), ("seis mesas", 6), ("столы по 10", 4), ("6 столов", 6), ("6张圆桌", 6), ("每桌10人", 4),
    ("6卓", 6), ("40 tables", 40), ("5 table arrangements", 5), ("3 Tischgestecke", 5)])
def test_how_many_tables_there_are(brief, expected):
    assert tables.tables_of(40, brief) == expected


# ---- things there is only one of (KI-267) ----

def counted_once(name, quantity=40, unit="piece", price=80, *, guests=40, brief="40 guests in May", offers=""):
    plan = {"sections": [{"title": "All", "items": [line(name, price, quantity, unit)]}]}
    budget.work_out(plan, guests=guests, offers=offers)
    before = dict(plan["sections"][0]["items"][0])
    tables.one_only(plan, guests=guests, brief=brief, offers=offers)
    item = plan["sections"][0]["items"][0]
    if item.get("ask") != choices.ASK_ONE:
        assert item == before
        return False
    assert (item["quantity"], item["unit"], item["estimate"]) == (1, "piece", price)
    return True


@pytest.mark.parametrize("name", [
    "Bridal bouquet", "Bride's bouquet", "Bridal bouquet with peonies", "Bouquet for the bride", "Wedding arch", "Flower arch", "Arch of white roses",
    "Cake stand", "Cake topper", "Guest book", "Wedding dress", "Ring cushion", "Brautstrauß", "Brautstrauss", "Blumenbogen", "Traubogen",
    "Tortenständer", "Gästebuch", "Bouquet de la mariée", "Bouquet de mariée", "Arche de fleurs", "Arche florale", "Présentoir à gâteau", "Livre d'or",
    "Ramo de novia", "Arco de flores", "Arco floral", "Soporte para la tarta", "Libro de firmas", "Букет невесты", "Свадебный букет", "Цветочная арка",
    "Арка из цветов", "Подставка для торта", "新娘捧花", "鲜花拱门", "蛋糕架", "ブライダルブーケ", "ウェディングブーケ", "フラワーアーチ", "ケーキスタンド"])
def test_what_there_is_only_one_of_is_counted_once(name):
    assert counted_once(name) and counted_once(name, unit="guest")
    assert not counted_once(name, 2) and not counted_once(name, 1) and not counted_once(name, 40, "hour")


@pytest.mark.parametrize("name", [
    "Bridesmaids' bouquets", "Bouquets for the bridesmaids", "Bridal party and bridesmaid bouquet", "Boutonnieres", "Buttonholes", "Corsages",
    "Wedding favours", "Wedding bouquets", "Bouquet", "Flowers", "Wedding cake", "Cake", "DJ", "Wedding rings", "Chairs", "Dinner", "Table arrangement",
    "Brautjungfernsträuße", "Brautstrauß für die Brautjungfern", "Anstecker", "Gastgeschenke", "Hochzeitstorte", "Torte", "Stühle",
    "Bouquets des demoiselles d'honneur", "Boutonnières", "Cadeaux d'invités", "Gâteau de mariage", "Ramos de las damas de honor", "Prendidos", "Tarta de boda",
    "Букеты подружек невесты", "Бутоньерки", "Свадебный торт", "伴娘捧花", "胸花", "婚礼蛋糕", "婚纱照", "ブライズメイドブーケ", "ブートニア", "ウェディングケーキ"])
def test_what_there_are_several_of_stays(name):
    assert not counted_once(name) and not counted_once(name, unit="guest")


def test_the_offer_says_that_the_flowers_are_the_bridal_bouquet():
    """"Flowers", 40 x 80 euros, in the fifth German budget of DV-417: 3,200 for one bouquet."""
    _, items = planned([line("Flowers", 80, 40, "piece", "Brautstrauß mit Wiesenblumen von Blumen Rosengarten")])
    assert (items[0]["category"], items[0]["quantity"], items[0]["estimate"], items[0]["ask"]) == (
        "Flowers (Brautstrauß mit Wiesenblumen)", 1, 80, "one")
    for name in ("Bridesmaids' bouquets", "Boutonnieres", "Dinner", "Table flowers", "Favours"):  # another thing at that price
        assert not counted_once(name, offers=LIST)


@pytest.mark.parametrize("brief, offers", [
    ("40 guests, and 40 bouquets", ""), ("40 guests; a bridal bouquet for every guest, as a gift", ""), ("Jeder Gast bekommt einen Brautstrauß", ""),
    ("40 guests", "Bridal bouquet: 80 euros per guest"), ("40 Gäste, 40 Brautsträuße", "")])
def test_so_many_bouquets_are_wanted(brief, offers):
    assert not counted_once("Bridal bouquet", brief=brief, offers=offers)


@pytest.mark.parametrize("brief, offers", [
    ("40 guests, a bridal bouquet and a flower arch", ""), ("dinner for 40 guests with a bridal bouquet", ""), (BRIEF, LIST),
    ("40 guests, 40 buttonholes and a bridal bouquet", ""), ("40 guests", "Dinner: 58 euros per guest. Bridal bouquet: 80 euros")])
def test_so_many_bouquets_are_not_wanted(brief, offers):
    assert counted_once("Bridal bouquet", brief=brief, offers=offers)


def test_one_per_guest_is_one_also_without_a_number_of_guests():
    plan = {"sections": [{"title": "All", "items": [line("Flower arch", 390, 40, "guest"), line("Flower arch", 390, 40, "piece")]}]}
    tables.one_only(plan)
    assert [i["quantity"] for i in budget.lines_of(plan)] == [1, 40]


# ---- what the offers price and no line is (KI-265) ----

def left(*items, offers=ENGLISH, brief=NAMED):
    plan, _ = planned(list(items), brief=brief, offers=offers)
    things = plan.get("left_over", [])
    return [t["name"] for t in things if not t.get("choice")], [t["name"] for t in things if t.get("choice")]


FULL = [line("Three-course dinner", 58, 31), line("Vegetarian menu", 52, 6), line("Children under ten", 21, 3), line("Waiters", 34, 4, "hour", hours=5),
        line("Bridal bouquet with peonies", 145, 1, "piece"), line("Table arrangement", 28, 5, "piece"), line("Flower arch", 390, 1, "piece")]


def test_what_is_priced_and_not_in_the_budget_is_named():
    assert left(*FULL) == ([], ["Bridal bouquet with wildflowers"])
    assert left(*[i for i in FULL if i["category"] not in ("Waiters", "Flower arch", "Vegetarian menu")]) == (
        ["Waiters", "Flower arch"], ["Vegetarian menu", "Bridal bouquet with wildflowers"])
    plan, _ = planned(FULL[:3], brief=NAMED, offers=ENGLISH)
    assert plan["left_over"][0] == {"name": "Waiters", "price": 34, "says": "34 euros an hour"}
    assert plan["summary"]["item_count"] == 3


def test_the_budget_itself_stays_as_it_is():
    plan, items = planned(FULL[:3], brief=NAMED, offers=ENGLISH)
    _, alone = planned(FULL[:3], brief=NAMED, offers="")
    assert [(i["category"], i["quantity"], i["estimate"]) for i in items] == [(i["category"], i["quantity"], i["estimate"]) for i in alone]


def test_nothing_is_said_where_nobody_can_tell():
    two = "Sound system: 200 euros. Photo booth: 200 euros. Dinner: 58 euros per guest."
    assert left(line("Dinner", 58, 40), line("Music", 200, 1, "total"), offers=two) == ([], [])          # one of the two, whichever
    assert left(line("Dinner", 58, 40), line("Photo booth", 200, 1, "total"), offers=two) == (["Sound system"], [])
    assert left(line("Dinner", 58, 40), offers=two) == (["Sound system", "Photo booth"], [])
    assert left(line("Dinner", 58, 40), line("Sound system", 180, 1, "total"), line("Photo booth", 0, 1, "total"), offers=two) == ([], [])
    assert left(line("Dinner", 2320, 1, "total"), offers="Dinner: 58 euros per guest.") == ([], [])      # by its name
    assert left(line("Dinner", 58, 40), offers="") == ([], []) == left(line("Dinner", 58, 40), offers="The hall holds 40 guests. 4 March 2027.")


@pytest.mark.parametrize("offers, missing", [
    ("Dinner: 58 euros per guest. Wedding cake: 350 euros. Subtotal: 2,670 euros. VAT 19 %: 507.30 euros. Total: 3,177.30 euros. Deposit: 500 euros.", ["Wedding cake"]),
    ("Dinner: 58 euros per guest, for 40 guests 2,320 euros. Minimum spend: 2,000 euros. Cancellation fee: 300 euros.", []),
    ("Dinner: 58 Euro pro Person. Gesamtsumme: 2.480 Euro. MwSt. 7 %: 173,60 Euro. Anzahlung 500 Euro. Anfahrt: 45 Euro. Stornogebühr: 300 Euro.", ["Anfahrt"]),
    ("Dîner : 58 euros par personne. Acompte : 400 euros. TVA : 240 euros. Location de salle : 900 euros.", ["Location de salle"]),
    ("Cena: 58 euros por persona. Señal: 300 euros. IVA: 115 euros. DJ: 400 euros.", ["DJ"]),
    ("Ужин: 58 евро с человека. Итого: 2320 евро. Аванс: 500 евро. Ведущий: 250 евро.", ["Ведущий"]),
    ("晚宴：每位58元。总计：2320元。定金：500元。司仪：250元。", ["司仪"]), ("ディナー：1名様58円。合計：2320円。内金：500円。司会：250円。", ["司会"])])
def test_sums_taxes_and_deposits_are_no_things(offers, missing):
    assert left(line("Dinner", 58, 40), offers=offers) == (missing, [])


def test_the_brief_is_no_offer():
    assert left(line("Dinner", 58, 40), offers="Dinner: 58 euros per guest", brief="40 guests. Budget: 12,000 euros. Band: 900 euros") == ([], [])


def test_another_caterers_dinner_is_another_choice():
    both = ENGLISH + "\nHarbour Kitchen. Buffet dinner: 49 euros per guest. Dance floor: 600 euros."
    missing, choice = left(*FULL, offers=both)
    assert missing == ["Dance floor"] and "Buffet dinner" in choice


def test_a_document_in_two_overlapping_parts_names_a_thing_once():
    assert left(*FULL[:3], offers=ENGLISH + "\nal bouquet with peonies: 145 euros. Flower arch: 390 euros.")[0] == [
        "Waiters", "Bridal bouquet with peonies", "Bridal bouquet with wildflowers", "Table arrangement", "Flower arch"]


def test_the_list_is_kept_with_a_saved_plan_and_checked():
    plan, _ = planned(FULL[:3], brief=NAMED, offers=ENGLISH)
    again = pr.normalize_plan(json.loads(json.dumps(plan)))
    assert again["left_over"] == plan["left_over"]
    for bad in ("Waiters", 5, [5, {"name": 3, "price": 2}, {"name": "x", "price": "much"}, {"price": 4}], [{"name": " ", "price": 1}]):
        assert "left_over" not in pr.normalize_plan({**plan, "left_over": bad})
    assert "left_over" not in pr.normalize_plan({k: v for k, v in plan.items() if k != "left_over"})


# ---- KI-271: what the page asks about a line (the owner's answer CH) ----

def test_every_line_counted_per_guest_asks_when_nobody_said_how_many_come():
    """noguests_0 of DV-414: the model assumed 100 guests; only the dinner asked."""
    _, items = planned([line("Three-course dinner", 58, 100), line("Vegetarian menu", 52, 100, notes="some are vegetarians"),
                        line("Waiters", 34, 4, "hour", hours=5), line("Bridal bouquet", 145, 1, "piece"),
                        line("Table arrangement", 28, 100, "table"), line("Flower arch", 390, 1, "total")],
                       brief="A wedding in May. Some guests are vegetarians.", offers=ENGLISH, guests=None)
    asked = {i["category"]: i.get("ask") for i in items}
    # The dinner asked before (the special menus weren't taken off it); now the others ask too.
    assert asked["Three-course dinner"] == "guests"
    assert asked["Vegetarian menu"] == asked["Table arrangement"] == "headcount"
    assert asked["Waiters"] is asked["Bridal bouquet"] is asked["Flower arch"] is None


def test_pieces_of_more_than_one_ask_too_when_nobody_said_how_many_come():
    """DV-432 on the card: the model wrote the table pieces as 100 and 10 "pieces"; no question."""
    _, items = planned([line("Three-course dinner", 58, 100), line("Table arrangement", 28, 100, "piece"),
                        line("Table arrangement", 28, 10, "piece"), line("Bridal bouquet", 145, 1, "piece"),
                        line("Waiters", 34, 4, "hour", hours=5), line("Flower arch", 390, 1, "total"),
                        line("Photographers", 900, 2, "total")],
                       brief="A wedding in May.", offers=ENGLISH, guests=None)
    assert [i.get("ask") for i in items] == ["headcount", "headcount", "headcount", None, None, None, None]
    # With a number of guests the pieces stay as they are.
    _, items = planned([line("Table arrangement", 28, 10, "piece")], brief=NAMED, offers=ENGLISH, guests=40)
    assert items[0].get("ask") is None


def test_with_a_number_of_guests_nothing_asks_about_it():
    _, items = planned([line("Three-course dinner", 58, 40), line("Table arrangement", 28, 5, "table")],
                       brief=NAMED, offers=ENGLISH, guests=40)
    assert [i.get("ask") for i in items] == [None, None]


def test_a_line_priced_as_another_thing_asks():
    """de_4 of DV-414: "Flowers" at the bridal bouquet's 80 euros, with the note "Tischgesteck" (26)."""
    _, items = planned([line("Dinner", 62, 31, notes="Dorfküche Lindenau, 3-Gänge-Menü"),
                        line("Drinks", 18, 40, notes="Getränkepauschale"),
                        line("Flowers", 80, 5, "table", "Tischgesteck, Blumen Rosengarten")])
    flowers = next(i for i in items if i["category"] == "Flowers")
    assert flowers["price_of"] == {"thing": "Brautstrauß mit Wiesenblumen", "named": "Tischgesteck",
                                   "its_price": "26 Euro pro Stück"}
    assert [i.get("price_of") for i in items if i is not flowers] == [None, None]


@pytest.mark.parametrize("category, notes", [
    ("Bridal bouquet", "Brautstrauß mit Wiesenblumen"),          # the price's own thing
    ("Table pieces", "Tischgesteck"),                              # its price is the Tischgesteck's (at 26)
    ("Flowers", "Brautstrauß mit Pfingstrosen oder Tischgesteck"),  # two other things: nobody can tell
])
def test_a_line_that_fits_its_price_or_names_two_things_does_not_ask(category, notes):
    price = 26 if category == "Table pieces" else 80
    plan = {"sections": [{"title": "All", "items": [line(category, price, 1, "piece", notes)]}]}
    names.price_of_another(plan, offers=LIST)
    assert "price_of" not in plan["sections"][0]["items"][0]


def test_a_saved_question_about_the_price_is_kept_and_checked():
    good = {"thing": "Brautstrauß mit Wiesenblumen", "named": "Tischgesteck", "its_price": "26 Euro pro Stück"}
    item = {**line("Flowers", 80, 5, "table"), "estimate": 400, "price_of": good, "ask": "headcount"}
    plan = pr.normalize_plan({"kind": "budget", "title": "b", "sections": [{"title": "All", "items": [item]}]})
    kept = plan["sections"][0]["items"][0]
    assert kept["price_of"] == good and kept["ask"] == "headcount"
    for bad in ("Tischgesteck", {"thing": "x"}, {**good, "its_price": 26}, {**good, "named": ""}):
        plan = pr.normalize_plan({"kind": "budget", "title": "b", "sections": [{"title": "All", "items": [
            {**item, "price_of": bad}]}]})
        assert "price_of" not in plan["sections"][0]["items"][0]
