"""The Wedding planner's budget in a real browser: price and number fields, and the estimate
the app works out from them (KI-241, the owner's answer BA)."""

from __future__ import annotations

import pytest

SERVER = """
const line = (category, estimate, more) => ({ category, estimate, actual: 0, notes: '', ...more });
let plan = { id: 'p1', kind: 'budget', title: 'Budget', summary: { item_count: 4, total_estimate: 3530, total_actual: 0 },
  sections: [{ title: 'All', items: [
    line('Dinner', 2320, { price: 58, unit: 'guest', quantity: 40 }),
    line('Waiters', 680, { price: 34, unit: 'hour', quantity: 4, hours: 5 }),
    line('Table arrangement', 140, { price: 28, unit: 'table', quantity: 5 }),
    line('Flower arch', 390, { price: 390, unit: 'total', quantity: 1 }),
    line('Band', 0, {}),
  ] }] };
const saved = [];
const answer = async (method, path, body) => {
  if (path.endsWith('/wedding/config')) return {
    plan_kinds: [{ id: 'budget', label: 'Budget' }], default_plan_kind: 'budget',
    invite_styles: [], photo_presets: [], music_presets: [] };
  if (path.endsWith('/plans')) return { plans: [{ id: 'p1', kind: 'budget', title: 'Budget', summary: plan.summary }] };
  if (path.endsWith('/plan/p1') && method === 'PUT') { saved.push(body.plan); plan = body.plan; return { plan }; }
  if (path.endsWith('/plan/p1')) return plan;
  return {};
};
"""


OPEN = """
document.querySelector('.hub-card[data-module=wedding]').click();
(await until(() => document.querySelector('#wed-plan-list .lt-course-open'), 'the plan')).click();
await until(() => document.querySelector('#wed-plan-table tr[data-item]'), 'its table');
const row = (n) => document.querySelectorAll('#wed-plan-table tr[data-item]')[n];
const field = (n, name) => row(n).querySelector(`input[data-field=${name}]`);
const type = (n, name, value) => {
  field(n, name).value = value;
  for (const kind of ['input', 'change']) field(n, name).dispatchEvent(new Event(kind, { bubbles: true }));
};
const beside = (n) => row(n).querySelector('.wed-sum-cell').textContent.trim();
const hint = (n) => row(n).querySelector('.wed-worked-out').textContent;
const line4 = (n) => ['price', 'quantity', 'hours', 'estimate'].map((name) => field(n, name) && field(n, name).value);
const save = async () => {
  byId('wed-plan-save').click();
  await until(() => saved.length, 'the saved plan');
  return saved[0].sections[0].items;
};
"""


@pytest.fixture()
def budget_page(open_page):
    return lambda script: open_page("pages/atelier.html", OPEN + script, answers=SERVER)


def test_each_line_has_a_price_and_a_number(budget_page):
    seen = budget_page("return { lines: [0, 1, 2, 3, 4].map(line4), beside: [0, 1, 2, 3, 4].map(beside) };")
    assert seen["lines"] == [["58", "40", None, "2320"], ["34", "4", "5", "680"], ["28", "5", None, "140"],
                             ["390", "1", None, "390"], ["", "", None, "0"]]
    assert seen["beside"] == ["guests =", "×  hours =", "tables =", "=", ""]


def test_the_app_works_out_the_estimate(budget_page):
    """44 guests come instead of 40 (question BA)."""
    seen = budget_page("""
        type(0, 'quantity', '44'); type(1, 'hours', '6'); type(2, 'price', '28.5'); type(3, 'quantity', '1');
        type(4, 'price', '900'); const half = line4(4)[3]; type(4, 'quantity', '1');
        return { lines: [0, 1, 2, 3, 4].map(line4), half, total: byId('wed-plan-meta').textContent, items: await save() };
    """)
    assert seen["total"] == "Estimated total 4,800.5 · actual 0"  # at once, not only once it is saved
    assert [line[3] for line in seen["lines"]] == ["2552", "816", "142.5", "390", "900"]
    assert seen["half"] == "0"  # without a number there is nothing to work out
    assert [i["estimate"] for i in seen["items"]] == [2552, 816, 142.5, 390, 900]
    assert seen["items"][0]["quantity"] == 44 and seen["items"][1]["hours"] == 6
    assert (seen["items"][4]["price"], seen["items"][4]["quantity"]) == (900, 1)


def test_an_estimate_the_user_typed_is_not_overwritten(budget_page):
    seen = budget_page("""
        type(0, 'estimate', '2000');
        const typed = [line4(0)[3], beside(0), hint(0)];
        type(0, 'quantity', '44');
        const after = [line4(0)[3], hint(0)];
        type(3, 'estimate', '0'); type(3, 'price', '400');  // a friend brings the arch: 0 is theirs too
        const free = line4(3)[3];
        const items = await save();
        await later(100);
        type(0, 'price', '60');                             // saved and shown again: still theirs
        const saved2 = [line4(0)[3], hint(0)];
        type(0, 'estimate', '');                            // emptied: worked out again
        return { typed, after, free, items, saved2, emptied: [line4(0)[3], hint(0), beside(0)] };
    """)
    assert seen["typed"] == ["2000", "guests", "worked out: 2,320"]
    assert seen["after"] == ["2000", "worked out: 2,552"] and seen["free"] == "0"
    assert seen["items"][0]["estimate"] == 2000 and seen["items"][0]["quantity"] == 44
    assert seen["saved2"] == ["2000", "worked out: 2,640"]
    assert seen["emptied"] == ["2640", "", "guests ="]


def test_a_budget_saved_before_there_were_prices_keeps_its_estimates(budget_page):
    seen = budget_page("""
        plan = { ...plan, sections: [{ title: 'All', items: [line('Dinner', 813, {}), line('Band', 0, {})] }] };
        byId('wed-plan-back').click();
        document.querySelector('#wed-plan-list .lt-course-open').click(); await later(200);
        const opened = [0, 1].map(line4);
        type(0, 'price', '58'); type(0, 'quantity', '40');
        const kept = [line4(0)[3], hint(0)];
        type(0, 'price', ''); type(0, 'quantity', '');
        return { opened, kept, items: await save() };
    """)
    assert seen["opened"] == [["", "", None, "813"], ["", "", None, "0"]]
    assert seen["kept"] == ["813", "worked out: 2,320"]  # it may be theirs
    assert seen["items"][0]["estimate"] == 813 and not {"price", "quantity"} & set(seen["items"][0])


CHOICES = """
  plan = { ...plan, guest_count: 40, sections: [
    { title: 'Dinner', items: [
      line('Three-course dinner', 1798, { price: 58, unit: 'guest', quantity: 31, menu: 'main' }),
      line('Vegetarian menu', 312, { price: 52, unit: 'guest', quantity: 6, menu: 'special' }),
      line('Children under ten', 63, { price: 21, unit: 'guest', quantity: 3, menu: 'special' }),
      line('Vegan menu', 0, { price: 55, unit: 'guest', quantity: 0, menu: 'special', ask: 'number' }) ] },
    { title: 'Flowers', items: [
      line('Bridal bouquet', 145, { price: 145, unit: 'piece', quantity: 1, double: 1 }),
      line('Bridal bouquet', 85, { price: 85, unit: 'piece', quantity: 1, double: 1 }),
      line('Flower arch', 390, { price: 390, unit: 'total', quantity: 1 }) ] }] };
  byId('wed-plan-back').click();
  document.querySelector('#wed-plan-list .lt-course-open').click(); await later(200);
  const note = (n) => { const next = row(n).nextElementSibling;
    return next && next.classList.contains('wed-choice-row') && !next.hidden ? next.querySelector('.wed-choice-text').textContent : null; };
  const button = (n) => row(n).nextElementSibling.querySelector('.wed-choice-btn');
  const total = () => byId('wed-plan-meta').textContent;
"""


def test_a_line_says_how_its_number_of_menus_came_about(budget_page):
    """KI-241, the owner's answer BC. What it says follows the fields; no number is changed."""
    seen = budget_page(CHOICES + """
        const first = [0, 1, 2, 3].map(note);
        type(3, 'quantity', '2');
        const more = [note(0), note(3), line4(0)];
        type(0, 'quantity', '29');
        const right = note(0);
        byId('wed-plan-save').click(); await until(() => saved.length, 'the saved plan');
        return { first, more, right, items: saved[0].sections[0].items };
    """)
    assert seen["first"][:3] == ["40 guests, less 6 (Vegetarian menu) and 3 (Children under ten).", None, None]
    assert seen["first"][3].startswith("Nobody said how many guests need this menu, so it isn't in the total.")
    assert seen["more"] == ["All menus together are 42, but 40 guests come. Please check the numbers.", None,
                            ["58", "31", None, "1798"]]
    assert seen["right"] == "40 guests, less 6 (Vegetarian menu), 3 (Children under ten) and 2 (Vegan menu)."
    assert [i["quantity"] for i in seen["items"]] == [29, 6, 3, 2] and "ask" not in seen["items"][3]
    assert seen["items"][0]["menu"] == "main"


def test_one_of_two_offers_is_kept_with_one_click(budget_page):
    seen = budget_page(CHOICES + """
        const before = [note(4), note(5), button(4).textContent, total()];
        button(5).click();
        const kept = [note(4), note(5), button(4).textContent, total(), line4(4)[3]];
        byId('wed-plan-save').click(); await until(() => saved.length, 'the saved plan'); await later(200);
        const opened = [note(4), note(5), total()];
        button(4).click();
        return { before, kept, opened, back: [note(4), total()], items: saved[0].sections[1].items, plain: note(6) };
    """)
    assert seen["before"] == ["Is this the same thing as “Bridal bouquet” (85)? Both are in the total.",
                              "Is this the same thing as “Bridal bouquet” (145)? Both are in the total.", "Keep only this one",
                              "Estimated total 3,530 · actual 0"]  # the saved summary, as for every plan
    assert seen["kept"] == ["Left out of the total.", None, "Count it too", "Estimated total 2,648 · actual 0", "145"]
    assert seen["opened"][:2] == ["Left out of the total.", None]
    assert seen["back"] == ["Is this the same thing as “Bridal bouquet” (85)? Both are in the total.", "Estimated total 2,793 · actual 0"]
    assert [i.get("left_out") for i in seen["items"]] == [True, None, None]
    assert [i["estimate"] for i in seen["items"]] == [145, 85, 390] and seen["plain"] is None


def test_a_line_says_that_its_note_names_other_hours(budget_page):
    """KI-213: gone once somebody changes the hours (or the note), and no number changes by itself."""
    seen = budget_page("""
        const waiters = (more) => line('Waiters', 136, { price: 34, unit: 'hour', quantity: 4, hours: 1,
          notes: 'At least four waiters for 4 hours each', ...more });
        plan = { ...plan, sections: [{ title: 'All', items: [waiters({ ask: 'hours' }), waiters({ ask: 'hours' }), waiters({}),
          line('DJ', 100, { price: 100, unit: 'hour', quantity: 1, notes: '5 hours', ask: 'hours' })] }] };
        byId('wed-plan-back').click();
        document.querySelector('#wed-plan-list .lt-course-open').click(); await later(200);
        const note = (n) => { const next = row(n).nextElementSibling;
          return next && next.classList.contains('wed-choice-row') && !next.hidden ? next.querySelector('.wed-choice-text').textContent : null; };
        const first = [0, 1, 2, 3].map(note), numbers = [0, 3].map(line4);
        type(0, 'quantity', '5'); const people = note(0);
        type(0, 'quantity', '4'); type(0, 'hours', '4'); type(1, 'notes', 'one hour each'); type(3, 'quantity', '5');
        return { first, numbers, people, after: [0, 1, 2, 3].map(note), items: await save() };
    """)
    said = "The note names a different number of hours than this sum uses. Please check which is right."
    assert seen["first"] == [said, said, None, said]
    assert seen["numbers"] == [["34", "4", "1", "136"], ["100", "1", None, "100"]]
    assert seen["people"] == said  # how many waiters is another question
    assert seen["after"] == [None] * 4
    assert [i["estimate"] for i in seen["items"]] == [544, 136, 136, 500]
    assert not any("ask" in i for i in seen["items"])


def test_a_line_says_that_it_is_counted_once_per_table(budget_page):
    """KI-261: the app's number, said on the line; gone once somebody puts in their own."""
    seen = budget_page("""
        const flowers = (more) => line('Tischgesteck', 130, { price: 26, unit: 'piece', quantity: 5, ask: 'tables', ...more });
        plan = { ...plan, sections: [{ title: 'All', items: [flowers(), flowers({ quantity: 1, estimate: 26 }), flowers({ ask: undefined })] }] };
        byId('wed-plan-back').click();
        document.querySelector('#wed-plan-list .lt-course-open').click(); await later(200);
        const note = (n) => { const next = row(n).nextElementSibling;
          return next && next.classList.contains('wed-choice-row') && !next.hidden ? next.querySelector('.wed-choice-text').textContent : null; };
        const first = [0, 1, 2].map(note);
        type(0, 'notes', 'with peonies'); const still = note(0);
        type(0, 'quantity', '40');
        return { first, still, after: note(0), counted: line4(0), items: await save() };
    """)
    said = "This stands on the tables, so the app counts one for each: 5 tables. If you need more, change the number."
    assert seen["first"] == [said, said.replace("5 tables", "1 table"), None] and seen["still"] == said
    assert seen["after"] is None and seen["counted"] == ["26", "40", None, "1040"]
    assert [i.get("ask") for i in seen["items"]] == [None, "tables", None]


def test_there_is_no_currency_sign(budget_page):
    """KI-211: "$3,615" for offers in euros."""
    seen = budget_page("return [byId('wed-plan-meta').textContent, byId('wed-plan-list').textContent];")
    assert seen[0] == "Estimated total 3,530 · actual 0"
    assert "est 3,530" in seen[1] and "$" not in "".join(seen)


def test_a_line_says_that_there_is_only_one_of_it(budget_page):
    """KI-267: gone once somebody puts in their own number."""
    seen = budget_page("""
        plan = { ...plan, sections: [{ title: 'All', items: [
          line('Flowers (Bridal bouquet)', 80, { price: 80, unit: 'piece', quantity: 1, ask: 'one' })] }] };
        byId('wed-plan-back').click();
        document.querySelector('#wed-plan-list .lt-course-open').click(); await later(200);
        const note = () => { const next = row(0).nextElementSibling;
          return next && !next.hidden ? next.querySelector('.wed-choice-text').textContent : null; };
        const first = note();
        type(0, 'notes', 'with peonies'); const still = note();
        type(0, 'quantity', '2');
        return { first, still, after: note(), counted: line4(0), items: await save() };
    """)
    assert seen["first"] == seen["still"] == (
        "There is only one of these at a wedding, so the app counts it once. If you need more, change the number.")
    assert seen["after"] is None and seen["counted"] == ["80", "2", None, "160"] and "ask" not in seen["items"][0]


def test_what_the_offers_price_and_no_line_is_stands_above_the_table(budget_page):
    """KI-265: it goes once somebody has made a line of it, and doesn't come back."""
    seen = budget_page("""
        const note = () => { const p = document.querySelector('#wed-plan-table .wed-left-over'); return p.hidden ? null : p.textContent; };
        const none = note();
        plan = { ...plan, left_over: [
          { name: 'Photo booth', price: 200, says: '200 euros' }, { name: 'Singer', price: 450, says: '450 euros' },
          { name: 'Vegetarian menu', price: 52, says: '52 euros per guest', choice: true }] };
        byId('wed-plan-back').click();
        document.querySelector('#wed-plan-list .lt-course-open').click(); await later(200);
        const first = note(), numbers = total();
        type(1, 'price', '200'); const price = note();   // the waiters' new price is no photo booth
        type(4, 'category', 'Singer, two hours'); const singer = note();
        type(4, 'category', 'Band'); const back = note();
        type(4, 'category', 'Music'); type(4, 'price', '450'); const byPrice = note();
        await save(); await later(200);
        const opened = note();
        type(0, 'category', 'vegetarian menu'); type(2, 'category', 'Photo booth');
        return { none, first, numbers, price, singer, back, byPrice, opened, left: saved[0].left_over.length, last: note() };
        function total() { return byId('wed-plan-meta').textContent; }
    """)
    menu = "Other choices in your offers: Vegetarian menu (52 euros per guest)."
    booth = "Priced in your offers, but not in this budget: Photo booth (200 euros). " + menu
    assert seen["none"] is None and seen["numbers"] == "Estimated total 3,530 · actual 0"
    assert seen["first"] == seen["price"] == seen["back"] == booth.replace("(200 euros)", "(200 euros), Singer (450 euros)")
    assert seen["singer"] == seen["byPrice"] == seen["opened"] == booth and seen["left"] == 2
    assert seen["last"] is None


def test_a_line_can_be_added_and_counts_like_any_other(budget_page):
    """KI-219, the owner's answer BO: an empty line at the end of the table."""
    seen = budget_page("""
        const before = document.querySelectorAll('#wed-plan-table tr[data-item]').length;
        const button = document.querySelector('#wed-plan-table .wed-add-line');
        button.click();
        const focused = document.activeElement === field(5, 'category');
        type(5, 'category', 'Waiters for the drinks'); type(5, 'price', '30'); type(5, 'quantity', '4');
        const total = byId('wed-plan-meta').textContent, estimate = field(5, 'estimate').value;
        button.click();   // a second line, left empty: not saved
        return { label: button.textContent, before, focused, total, estimate, items: await save() };
    """)
    assert seen["label"] == "Add a line" and seen["before"] == 5 and seen["focused"]
    assert seen["estimate"] == "120" and seen["total"] == "Estimated total 3,650 · actual 0"
    items = seen["items"]
    assert len(items) == 6 and [i["category"] for i in items[:5]] == ["Dinner", "Waiters", "Table arrangement",
                                                                    "Flower arch", "Band"]
    assert items[5] == {"category": "Waiters for the drinks", "price": 30, "quantity": 4, "estimate": 120,
                        "actual": 0, "notes": ""}


def test_an_added_line_needs_a_name(budget_page):
    seen = budget_page("""
        document.querySelector('#wed-plan-table .wed-add-line').click();
        type(5, 'price', '30');
        byId('wed-plan-save').click(); await later(300);
        return { saved: saved.length, error: byId('wed-plan-error').textContent,
                 focused: document.activeElement === field(5, 'category') };
    """)
    assert seen["saved"] == 0 and seen["focused"]
    assert seen["error"] == "save failed: a new line needs a name"


def test_an_added_line_takes_its_thing_out_of_the_left_over_sentence(budget_page):
    seen = budget_page("""
        const note = () => { const p = document.querySelector('#wed-plan-table .wed-left-over'); return p.hidden ? null : p.textContent; };
        plan = { ...plan, left_over: [{ name: 'Photo booth', price: 200, says: '200 euros' }] };
        byId('wed-plan-back').click();
        document.querySelector('#wed-plan-list .lt-course-open').click(); await later(200);
        const first = note();
        document.querySelector('#wed-plan-table .wed-add-line').click();
        const empty = note();
        type(5, 'category', 'Photo booth'); type(5, 'price', '200'); type(5, 'quantity', '1');
        return { first, empty, last: note(), total: byId('wed-plan-meta').textContent };
    """)
    assert seen["first"] == seen["empty"] == "Priced in your offers, but not in this budget: Photo booth (200 euros)."
    assert seen["last"] is None and seen["total"] == "Estimated total 3,730 · actual 0"


def test_a_line_asks_how_many_guests_come(budget_page):
    """KI-271: nobody said how many guests come; gone once somebody puts in their own number."""
    seen = budget_page("""
        plan = { ...plan, sections: [{ title: 'All', items: [
          line('Vegetarian menu', 5200, { price: 52, unit: 'guest', quantity: 100, ask: 'headcount' }),
          line('Table arrangement', 2800, { price: 28, unit: 'table', quantity: 100, ask: 'headcount' }),
          line('Table arrangement', 280, { price: 28, unit: 'piece', quantity: 10, ask: 'headcount' })] }] };
        byId('wed-plan-back').click();
        document.querySelector('#wed-plan-list .lt-course-open').click(); await later(200);
        const note = (n) => { const next = row(n).nextElementSibling;
          return next && next.classList.contains('wed-choice-row') && !next.hidden ? next.querySelector('.wed-choice-text').textContent : null; };
        const first = [0, 1, 2].map(note);
        type(1, 'quantity', '5');
        return { first, after: [0, 1, 2].map(note), items: await save() };
    """)
    said = "Nobody said how many guests come, so this is counted for 100 guests. Please check the number."
    pieces = "Nobody said how many guests come, and this number may depend on it. Please check it."
    assert seen["first"] == [said, said.replace("guests.", "tables."), pieces]
    assert seen["after"] == [said, None, pieces]
    assert [i.get("ask") for i in seen["items"]] == ["headcount", None, "headcount"]


def test_a_line_asks_when_its_price_is_another_things(budget_page):
    """KI-271: gone once somebody changes the price."""
    seen = budget_page("""
        const price_of = { thing: 'Brautstrauß mit Wiesenblumen', named: 'Tischgesteck', its_price: '26 Euro pro Stück' };
        plan = { ...plan, sections: [{ title: 'All', items: [
          line('Flowers', 400, { price: 80, unit: 'table', quantity: 5, notes: 'Tischgesteck', price_of }),
          line('Flowers', 400, { price: 80, unit: 'table', quantity: 5, notes: 'Tischgesteck', price_of, ask: 'tables' })] }] };
        byId('wed-plan-back').click();
        document.querySelector('#wed-plan-list .lt-course-open').click(); await later(200);
        const note = (n) => { const next = row(n).nextElementSibling;
          return next && next.classList.contains('wed-choice-row') && !next.hidden ? next.querySelector('.wed-choice-text').textContent : null; };
        const first = [0, 1].map(note);
        type(0, 'notes', 'Tischgesteck, Rosengarten'); const still = note(0);
        type(0, 'price', '26');
        return { first, still, after: note(0), items: await save() };
    """)
    said = ("Your offers give this price for “Brautstrauß mit Wiesenblumen”, but this line says “Tischgesteck”, "
            "which costs 26 Euro pro Stück. Please check the price.")
    tables = "This stands on the tables, so the app counts one for each: 5 tables. If you need more, change the number."
    assert seen["first"] == [said, f"{tables} {said}"] and seen["still"] == said and seen["after"] is None
    assert "price_of" not in seen["items"][0] and seen["items"][1]["price_of"]["named"] == "Tischgesteck"
