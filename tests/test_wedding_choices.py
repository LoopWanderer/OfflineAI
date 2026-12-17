"""What there is to choose from in a wedding budget (KI-241, the owner's answer BC): how many
take the main menu, and two offers for the same thing. The plans are the ones of DV-381."""

from __future__ import annotations

import asyncio
import json

import pytest

from backend.products.atelier.wedding import choices, planner
from backend.products.atelier.wedding import presets as pr

OFFERS = (
    "Three-course dinner: 58 euros per guest. Vegetarian menu: 52 euros per guest. Children under ten: 21 euros. "
    "Waiters: 34 euros an hour each.\nBridal bouquet with peonies: 145 euros. Bridal bouquet with wildflowers: "
    "85 euros. Table arrangement: 28 euros each. Flower arch: 390 euros."
)
NAMED = "40 guests in May, dinner by Saltmarsh Catering; six of the guests are vegetarians, and three children come"
SILENT = "a small wedding in May, 40 guests"


def line(category, price, quantity=1, unit="guest", **more):
    return {"category": category, "price": price, "unit": unit, "quantity": quantity,
            "estimate": price * quantity * more.get("hours", 1), **more}


def looked_over(*sections, guests=40, brief=NAMED, offers=OFFERS):
    plan = {"kind": "budget", "title": "b", "sections": [
        {"title": f"s{n}", "items": [dict(i) for i in items]} for n, items in enumerate(sections)]}
    choices.look_over(plan, guests=guests, brief=brief, offers=offers)
    return plan, [i for s in plan["sections"] for i in s["items"]]


def numbers(items):
    return [i["quantity"] for i in items]


def asks(items):
    return [i.get("ask") for i in items]


DINNER, VEG, KIDS = line("Three-course dinner", 58, 40), line("Vegetarian menu", 52, 6), line("Children under ten", 21, 3)


# --- the number of menus ------------------------------------------------------


def test_the_special_menus_are_taken_off_the_main_one():
    """veg_0 and veg_1: 40 + 6 + 3 = 49 menus for 40 guests."""
    plan, items = looked_over([DINNER, VEG, KIDS, line("Waiters", 34, 4, "hour", hours=4)])
    assert numbers(items) == [31, 6, 3, 4] and items[0]["estimate"] == 31 * 58
    assert [i.get("menu") for i in items] == ["main", "special", "special", None]
    assert plan["guest_count"] == 40 and asks(items) == [None] * 4
    # The model took off only one of them; or it did so itself, and right.
    assert numbers(looked_over([line("Dinner", 58, 34), VEG, KIDS])[1]) == [31, 6, 3]
    assert numbers(looked_over([line("Dinner", 58, 31), VEG, KIDS])[1]) == [31, 6, 3]


def test_a_menu_for_everybody_that_nobody_asked_for_is_not_counted():
    """short_0 and named_1: a vegetarian menu for all 40 on top."""
    plan, items = looked_over([DINNER, line("Vegetarian menu", 52, 40)], brief=SILENT)
    assert numbers(items) == [40, 0] and items[1]["estimate"] == 0 and items[1]["price"] == 52
    assert asks(items) == [None, "number"]
    # Some of them do eat it, nobody says how many: the app doesn't guess.
    plan, items = looked_over([DINNER, line("Vegetarian menu", 52, 40)], brief="40 guests, some of them vegetarians")
    assert numbers(items) == [40, 40] and items[0]["menu"] == "main" and plan["guest_count"] == 40
    # The model's own guess is taken off, and the page asks about it.
    _, items = looked_over([DINNER, line("Vegetarian menu", 52, 8)], brief=SILENT)
    assert numbers(items) == [32, 8] and asks(items) == [None, "number"]
    # It is the only menu there is.
    assert numbers(looked_over([line("Vegetarian menu", 52, 40)], brief=SILENT)[1]) == [40]


@pytest.mark.parametrize("menus, brief, guests", [
    ([line("Dinner", 58, 40), line("Vegetarian menu", 52, 30), line("Children", 21, 15)], NAMED, 40),  # more than the guests
    ([line("Dinner", 58, 30), VEG], "40 guests, 30 of them stay for dinner, six vegetarians", 40),    # the couple's own number
    ([line("Menu with beef", 58, 20), line("Menu with fish", 55, 20), VEG], NAMED, 40),               # which of the two?
])
def test_what_is_not_clear_stays_and_can_be_seen(menus, brief, guests):
    """The page says then: "All menus together are 85, but 40 guests come"."""
    plan, items = looked_over(menus, brief=brief, guests=guests)
    assert numbers(items) == numbers(menus) and [i["estimate"] for i in items] == [m["estimate"] for m in menus]
    assert all(i.get("menu") for i in items) and plan["guest_count"] == guests


@pytest.mark.parametrize("adults, children", [
    ("Adults", "Children under ten"), ("Erwachsene", "Kinder bis 10 Jahre"), ("Adultes", "Enfants"), ("Adultos", "Niños"),
    ("Взрослые", "Дети"), ("成人", "儿童"), ("大人", "子供")])
def test_a_price_list_for_adults_and_children(adults, children):
    assert numbers(looked_over([line(adults, 58, 40), line(children, 21, 3)], brief="drei Kinder, 3 children, trois enfants, "
                                "tres niños, трое детей, 三个儿童, 子供3名")[1]) == [37, 3]
    assert numbers(looked_over([line("Adults' dance lesson", 9, 40), KIDS])[1]) == [40, 3]


def test_as_many_special_menus_as_guests():
    _, items = looked_over([DINNER, line("Vegetarian menu", 52, 37), KIDS])
    assert numbers(items) == [0, 37, 3] and items[0]["estimate"] == 0


def test_nobody_said_how_many_guests_come():
    plan, items = looked_over([line("Dinner", 58, 80), VEG], guests=None, brief="six vegetarians")
    assert numbers(items) == [80, 6] and asks(items) == ["guests", None] and "guest_count" not in plan
    # What is for everybody can be told all the same.
    _, items = looked_over([line("Dinner", 58, 80), line("Vegan menu", 52, 80)], guests=None, brief="in May")
    assert numbers(items) == [80, 0] and asks(items) == [None, "number"]


def test_other_things_for_every_guest_are_no_menus():
    others = [line(name, 9, 40) for name in (
        "Drinks package", "Wedding cake", "Chair hire", "Dinner drinks", "Menu cards", "Dinner plates", "Party favours")]
    plan, items = looked_over([DINNER, *others])
    assert numbers(items) == [40] * 8 and "guest_count" not in plan and not any(
        field in i for i in items for field in choices.CHOICE_FIELDS)
    plan, items = looked_over([DINNER, *others, line("Children's entertainment", 15, 3), line("Vendor meals", 20, 5), VEG])
    assert numbers(items) == [34] + [40] * 7 + [3, 5, 6]


@pytest.mark.parametrize("names", [
    ("Dinner incl. drinks", "Dinner, incl. drinks", "Dinner (incl. drinks)", "Dinner (drinks included)", "Dinner, drinks included",
     "Dinner with drinks", "Dinner & drinks", "Dinner/drinks", "Dinner and drinks", "Dinner w/ wine", "Three-course dinner (wine included)",
     "Catering - food, drinks and service", "Catering: three-course dinner, drinks", "Catering (food and drinks)", "Dinner, table service",
     "Dinner at the hotel", "Dinner in the main hall", "Dinner served at the table", "Dinner (tables and chairs included)", "Menu with wine pairing",
     "Dinner (children under five free)", "Menu (starter, main, dessert)", "Hog roast", "Paella", "Finger food"),
    ("Menü inkl. Getränke", "Menü (inkl. Getränke)", "Drei-Gang-Menü inkl. Getränken", "Buffet inkl. Getränkepauschale",
     "Hochzeitsmenü, Getränke inklusive", "Essen und Getränke"),
    ("Menu boissons comprises", "Repas (boissons comprises)", "Menu, vin compris", "Menu avec vin", "Dîner et boissons", "Menu invités"),
    ("Menú (bebidas incluidas)", "Cena, bebidas incluidas", "Menú con bebidas", "Cóctel y cena", "Menú para invitados"),
    ("Ужин (напитки включены)", "Банкет, вкл. напитки", "Ужин с напитками"),
    ("婚宴套餐（酒水另计）", "晚宴（含酒水）", "晚宴含酒水"), ("ディナー（ドリンク付き）", "ディナー・ドリンク込み", "コース料理（飲み放題付き）"),
])
def test_a_menu_that_says_more_after_its_name_is_still_a_menu(names):
    """"Dinner incl. drinks" was no menu, and the special ones came on top: 49 for 40 guests."""
    for name in names:
        assert numbers(looked_over([line(name, 70, 40), VEG, KIDS])[1]) == [31, 6, 3], name


def test_what_only_goes_with_a_meal_is_no_menu():
    for name in ("Drinks package", "Drinks with dinner", "Wine for dinner", "Dinner drinks", "Dinner wine", "Menu cards", "Dinner plates",
                 "Dinner music", "Music (dinner)", "Music, dinner", "Chairs (dinner)", "Cake (with dinner)", "Service staff for dinner",
                 "Getränke zum Essen", "Musik zum Abendessen", "Catering: drinks", "Catering - wine", "Dinner invitations", "Menu design",
                 "Catering tent", "Dinner jacket", "Dress for the rehearsal dinner", "Table menus printed", "Food styling"):
        plan, items = looked_over([line(name, 9, 40), DINNER, VEG])
        assert numbers(items) == [40, 34, 6] and "menu" not in items[0], name


@pytest.mark.parametrize("name, quantity", [
    ("Menu (vegetarian)", 6), ("Dinner: vegetarian", 6), ("Vegetarian menu incl. drinks", 6), ("Menu (vegetarian, drinks included)", 6),
    ("Kindermenü inkl. Getränke", 3), ("Children's menu (drinks included)", 3), ("Menu enfant, boissons comprises", 3)])
def test_a_special_menu_that_says_more_after_its_name(name, quantity):
    assert numbers(looked_over([DINNER, line(name, 30, quantity)])[1]) == [40 - quantity, quantity]


@pytest.mark.parametrize("name", ["Saltmarsh signature evening", "Asado", "Sonstiges"])
def test_special_menus_beside_a_main_one_nobody_recognises_are_never_silent(name):
    _, items = looked_over([line(name, 58, 40), VEG, KIDS])
    assert numbers(items) == [40, 6, 3] and asks(items) == [None, "twice", "twice"]
    # All in all as many as the guests: nothing to ask.
    assert asks(looked_over([line("Vegetarian menu", 52, 37), KIDS])[1]) == [None, None]


def test_the_courses_of_one_dinner_are_no_alternatives():
    courses = [line("Starter", 12, 40), line("Main course", 30, 40), line("Dessert", 9, 40)]
    _, items = looked_over(courses)
    assert numbers(items) == [40] * 3 and asks(items) == [None] * 3
    # The six are in all three, and which lines they come off is a guess.
    _, items = looked_over([*courses, VEG])
    assert numbers(items) == [40, 40, 40, 6] and asks(items) == [None, None, None, "twice"]
    _, items = looked_over([DINNER, line("Vegetarian starter", 10, 6)])
    assert numbers(items) == [40, 6] and asks(items) == [None, "twice"]


def test_two_meals_are_no_alternatives():
    meals = [line("Lunch", 30, 40), line("Dinner", 58, 40)]
    plan, items = looked_over(meals)
    assert numbers(items) == [40, 40] and "guest_count" not in plan
    assert asks(looked_over([*meals, VEG])[1]) == [None, None, "twice"]
    # The midnight buffet comes on top: the vegetarians are taken off the dinner.
    assert numbers(looked_over([line("Midnight buffet", 12, 40), DINNER, VEG])[1]) == [40, 34, 6]
    # Two dinners for everybody: that is asked about.
    plan, items = looked_over([DINNER, line("Barbecue dinner", 45, 40)])
    assert numbers(items) == [40, 40] and plan["guest_count"] == 40


def test_one_price_for_everybody():
    _, items = looked_over([line("Catering", 5600, 1, "total"), KIDS])
    assert numbers(items) == [1, 3] and items[0]["estimate"] == 5600 and asks(items) == [None, "twice"]
    assert asks(looked_over([line("婚宴", 3888, 5, "table"), line("儿童套餐", 80, 3)], brief="三个孩子")[1]) == [None, "twice"]


@pytest.mark.parametrize("main, vegetarian, children, others, brief", [
    ("Wedding breakfast", "Vegan option", "Kids' meals", ("Coffee and cake", "Chairs"), "6 vegans and 3 kids"),
    ("Drei-Gang-Menü", "Vegetarisches Menü", "Kinder unter zehn Jahren", ("Getränkepauschale", "Hochzeitstorte", "Stuhlhussen", "Menükarten"),
     "sechs Gäste essen vegetarisch, und es kommen drei Kinder"),
    ("Menu trois plats", "Menu végétarien", "Menu enfant", ("Forfait boissons", "Gâteau de mariage", "Location de chaises"),
     "six végétariens et trois enfants"),
    ("Menú de tres platos", "Menú vegetariano", "Niños menores de diez años", ("Barra libre", "Tarta nupcial", "Alquiler de sillas"),
     "seis vegetarianos y tres niños"),
    ("Ужин из трёх блюд", "Вегетарианское меню", "Дети до 10 лет", ("Напитки", "Свадебный торт", "Аренда стульев"),
     "шесть вегетарианцев и трое детей"),
    ("三道菜晚宴", "素食套餐", "10岁以下儿童", ("酒水", "婚礼蛋糕", "椅子租赁"), "六位素食者，三个孩子"),
    ("コース料理", "ベジタリアンメニュー", "10歳未満のお子様", ("ドリンク", "ウェディングケーキ", "椅子レンタル"), "ベジタリアンが6名、子供が3名"),
])
def test_menus_in_the_seven_languages(main, vegetarian, children, others, brief):
    menus = [line(main, 58, 40), line(vegetarian, 52, 6), line(children, 21, 3)]
    _, items = looked_over([*menus, *(line(name, 9, 40) for name in others)], brief=brief)
    assert numbers(items) == [31, 6, 3] + [40] * len(others) and not any(asks(items))
    _, items = looked_over([line(main, 58, 40), line(vegetarian, 52, 40)], brief=SILENT)
    assert numbers(items) == [40, 0] and asks(items) == [None, "number"]


# --- two offers for the same thing --------------------------------------------


def doubles(*names, unit="piece", offered=True, apart=False, quantity=1):
    """Which of these lines are marked as one thing, with prices from the offers or not."""
    lines = [line(name, 50 + n, quantity, unit) for n, name in enumerate(names)]
    offers = " ".join(f"{i['category']}: {i['price']} euros." for i in lines) if offered else ""
    _, items = looked_over(*([[i] for i in lines] if apart else [lines]), offers=offers, brief="")
    return [i.get("double") for i in items]


def test_two_bouquets_are_marked_and_both_stay():
    """veg_1, short_0 and named_0; in named_1 both lines have the same name."""
    flowers = [line("Table arrangement", 28, 5, "piece"), line("Flower arch", 390, 1, "total")]
    for names in (("Bridal bouquet with peonies", "Bridal bouquet with wildflowers"), ("Bridal bouquet", "Bridal bouquet")):
        _, items = looked_over([line(names[0], 145, 1, "piece"), line(names[1], 85, 1, "piece"), *flowers])
        assert [i.get("double") for i in items] == [1, 1, None, None]
        assert [i["estimate"] for i in items] == [145, 85, 140, 390] and not any("left_out" in i for i in items)


@pytest.mark.parametrize("names", [
    ("Bridal bouquet", "Bridal bouquet with peonies"), ("Bridal bouquet (peonies)", "Bridal bouquet (wildflowers)"),
    ("Bridal bouquet: peonies", "Bridal bouquet: wildflowers"), ("Peony bridal bouquet", "Wildflower bridal bouquet"),
    ("Three-tier wedding cake", "Two-tier wedding cake"), ("Bridal bouquet with roses", "Bridal bouquet", "Bridal Bouquet - tulips"),
    ("Brautstrauß mit Pfingstrosen", "Brautstrauß mit Wildblumen"), ("Brautstrauß (Rosen)", "Brautstrauß (Tulpen)"),
    ("Bouquet de mariée avec pivoines", "Bouquet de mariée avec fleurs sauvages"), ("Bouquet de mariée aux roses", "Bouquet de mariée aux lys"),
    ("Ramo de novia con peonías", "Ramo de novia con flores silvestres"), ("Ramo de novia de rosas", "Ramo de novia de lirios"),
    ("Букет невесты с пионами", "Букет невесты с полевыми цветами"), ("Букет невесты из роз", "Букет невесты из лилий"),
    ("牡丹新娘捧花", "野花新娘捧花"), ("新娘捧花（牡丹）", "新娘捧花（野花）"), ("牡丹のウェディングブーケ", "野の花のウェディングブーケ"),
])
def test_two_offers_for_one_thing_in_the_seven_languages(names):
    assert doubles(*names) == [1] * len(names)


@pytest.mark.parametrize("names", [
    ("Bride's bouquet", "Bridesmaids' bouquet"), ("Ceremony table flowers", "Reception table flowers"), ("Table hire", "Chair hire"),
    ("Wedding cake", "Wedding car"), ("Music (ceremony)", "Music (reception)"), ("Wedding transport: guests", "Wedding transport: couple"),
    ("Hire of chairs", "Hire of tables"), ("Flower arch", "Flower arrangement"), ("Bridal hair", "Bridal makeup"),
    ("Wedding car hire", "Wedding car decoration"), ("Photographer", "Videographer"), ("Wedding dress", "Wedding suit"),
    ("Blumen Kirche", "Blumen Saal"), ("Brautstrauß", "Brautkleid"), ("Fleurs de la cérémonie", "Fleurs de la réception"),
    ("Flores para la ceremonia", "Flores para el banquete"), ("Аренда стульев", "Аренда столов"), ("新娘化妆", "新郎西装"), ("椅子租赁", "桌子租赁"),
    ("花嫁の衣装", "新郎の衣装"),
])
def test_what_is_needed_side_by_side_is_not_marked(names):
    assert doubles(*names) == [None] * len(names)


def test_where_a_likeness_is_not_enough():
    # The model's own estimates: the same name in one section, yes; a likeness, no.
    assert doubles("Bridal bouquet", "Bridal bouquet", offered=False) == [1, 1]
    assert doubles("Peony bridal bouquet", "Wildflower bridal bouquet", offered=False) == [None, None]
    # In two sections only what the documents offer twice, and never just "Flowers".
    assert doubles("Bridal bouquet with roses", "Bridal bouquet with lilies", apart=True) == [1, 1]
    assert doubles("Flowers", "Flowers", apart=True) == [None, None]
    assert doubles("Bridal bouquet", "Bridal bouquet", apart=True, offered=False) == [None, None]
    # 20 and 20 for 40 guests is shared out, not double; 40 and 40 is.
    assert doubles("Menu with beef", "Menu with fish", unit="guest", quantity=20) == [None, None]
    assert doubles("Menu with beef", "Menu with fish", unit="guest", quantity=40) == [1, 1]


# --- when it happens ------------------------------------------------------------


class _Client:
    def __init__(self, plan):
        self.plan = plan

    async def chat(self, messages, **settings):
        return json.dumps(self.plan)


def test_it_happens_when_the_plan_is_made_and_never_again():
    written = {"kind": "budget", "title": "b", "sections": [{"title": "All", "items": [
        {"category": "Three-course dinner", "price": 58, "unit": "guest", "quantity": 40},
        {"category": "Vegetarian menu", "price": 52, "unit": "guest", "quantity": 6, "left_out": True, "double": 7},
        {"category": "Bridal bouquet with peonies", "price": 145, "unit": "piece", "quantity": 1},
        {"category": "Bridal bouquet with wildflowers", "price": 85, "unit": "piece", "quantity": 1},
    ]}]}
    spec = pr.PlanSpec(kind="budget", guest_count=40, notes="six vegetarians")
    plan = asyncio.run(planner.VLMPlanAuthor(_Client(written)).author(spec, grounding_context=OFFERS))
    items = plan["sections"][0]["items"]
    assert numbers(items) == [34, 6, 1, 1] and [i.get("double") for i in items] == [None, None, 1, 1]
    assert plan["summary"]["total_estimate"] == 34 * 58 + 6 * 52 + 145 + 85
    # 45 dinners typed by hand, one bouquet left out, and saved: both stay as they are.
    items[0].update(quantity=45, estimate=2610)
    items[2].update(left_out=True, actual=20)
    again = pr.normalize_plan(plan)
    assert again["sections"][0]["items"] == items
    assert (again["summary"]["total_estimate"], again["summary"]["total_actual"]) == (2610 + 312 + 85, 20)


def test_a_plan_saved_before_opens_as_it_was():
    items = [{**DINNER}, {**VEG}, {**line("Bridal bouquet", 145)}, {**line("Bridal bouquet", 85)}]
    old = {"kind": "budget", "title": "Ours", "sections": [{"title": "All", "items": items}]}
    plan = pr.plan_from_json(json.dumps(old))
    assert [{k: v for k, v in i.items() if k != "index"} for i in plan["sections"][0]["items"]] == items
    # And nothing that a line can't mean gets onto the page.
    odd = {**VEG, "menu": "Tuesday", "ask": 3, "double": True, "left_out": "no"}
    choices.keep_usable(odd)
    assert odd == VEG
