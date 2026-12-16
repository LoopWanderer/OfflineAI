"""The Wedding planner's budget in a real browser: the sum beside each amount (KI-241)."""

from __future__ import annotations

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


def test_each_line_shows_its_sum_and_a_changed_amount_is_saved(open_page):
    seen = open_page("pages/atelier.html", """
    document.querySelector('.hub-card[data-module=wedding]').click();
    (await until(() => document.querySelector('#wed-plan-list .lt-course-open'), 'the plan')).click();
    await until(() => document.querySelector('.wed-sum-cell'), 'its table');
    const sums = [...document.querySelectorAll('.wed-sum-cell')].map((cell) => cell.textContent);
    const amount = document.querySelector('#wed-plan-table input[data-field=estimate]');
    const before = amount.value;
    amount.value = '2000';
    byId('wed-plan-save').click();
    await until(() => saved.length, 'the saved plan');
    return { sums, before, items: saved[0].sections[0].items };
    """, answers=SERVER)
    assert seen["sums"] == ["58 × 40 guests =", "34 × 4 × 5 hours =", "28 × 5 tables =", "", ""]
    assert seen["before"] == "2320"
    assert seen["items"][0]["estimate"] == 2000 and seen["items"][1]["hours"] == 5
