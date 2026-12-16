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


def test_there_is_no_currency_sign(budget_page):
    """KI-211: "$3,615" for offers in euros."""
    seen = budget_page("return [byId('wed-plan-meta').textContent, byId('wed-plan-list').textContent];")
    assert seen[0] == "Estimated total 3,530 · actual 0"
    assert "est 3,530" in seen[1] and "$" not in "".join(seen)
