"""left_over.py -- what the couple's offers have a price for and the budget has no line for (KI-265).

The language model leaves things out: three of eight budgets had no line for the waiters, though
the brief asked for them, and nothing on the page said so. The app can't know what is wanted, so
it adds nothing and changes no number. It only names these things above the table, when the plan
is made:

    plan["left_over"]   [{"name": "Waiters", "price": 34, "says": "34 euros an hour", "choice": True}, ...]

`choice`: the plan already has a line of that kind, another bridal bouquet or another menu.
These are named last. A thing counts as being in the plan when a line has its price or its name.
Where two things cost the same and one line has that price, nobody can tell which one it is, and
nothing is said. Sums, taxes, deposits and fees for cancelling are no things. The offers of
all suppliers are read, so a second caterer's dinner comes up too, as another choice.

On the page a thing goes as soon as somebody has made a line of it (`frontend/js/
atelier_wedding.js`, `showLeftOver`). A plan saved earlier has no such list. Pure Python.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

from backend.products.atelier.wedding import budget, choices, names

_MOST = 12  # things named for one plan
_LONGEST = 80
# An amount an offer names that isn't for a thing.
_NO_THING = re.compile("|".join((
    r"\b(?:sub|grand\s+)?total\w*\b", r"\bsum\b", r"\bbalance\b", r"\bdeposit\b", r"\bdown\s?payment\b", r"\bprepayment\b", r"\binstal+ments?\b", r"\bvat\b", r"\btax(?:es)?\b",
    r"\bdiscount\b", r"\bcancel\w*", r"\bminimum\s+(?:spend|order|charge)\b", r"\bbudget\b", r"\bnet\b", r"\bgross\b",
    r"\w*summe\b", r"\w*betrag\b", r"\bgesamt\w*", r"\banzahlung\b", r"\brestzahlung\b", r"\bkaution\b", r"\bmwst\b", r"\w*steuer\b", r"\brabatt\b", r"\bstorn\w+", r"\bmindest(?:umsatz|bestell\w*)\b",
    r"\bnetto\b", r"\bbrutto\b", r"\bsous-total\b", r"\bmontant\b", r"\bacompte\b", r"\barrhes\b", r"\bsolde\b", r"\bcaution\b", r"\btva\b", r"\btaxes?\b", r"\bremise\b", r"\bannulation\b",
    r"\bimporte\b", r"\bseñal\b", r"\bdep[oó]sito\b", r"\banticipo\b", r"\bfianza\b", r"\biva\b", r"\bdescuento\b", r"\bcancelaci[oó]n\b", r"\bпредоплат\w+", r"\bаванс\w*", r"\bзадат\w+", r"\bзалог\w*",
    r"\bитог\w*", r"\bсумм\w+", r"\bвсего\b", r"\bостат\w+", r"\bндс\b", r"\bскидк\w+", r"\bотмен\w+", "总计|合计|小计|总价|总额|订金|定金|押金|尾款|税|折扣|取消", "合計|小計|総額|内金|手付|前金|残金|保証金|割引|キャンセル")),
    re.IGNORECASE)


def note(plan: Dict[str, Any], *, offers: str = "") -> None:
    """Write down in the new plan what its offers price and no line of it is."""
    plan.pop("left_over", None)
    found = _left_over(plan, offers)
    if found:
        plan["left_over"] = found[:_MOST]


def _left_over(plan: Dict[str, Any], offers: str) -> List[Dict[str, Any]]:
    things: Dict[float, List[names.Label]] = {}
    for value, label in names.prices(offers):
        same = things.setdefault(value, [])
        if not label.name or _NO_THING.search(label.name) or any(names.plain(t.name).endswith(names.plain(label.name)) for t in same):
            continue  # a document's parts overlap, and the second one can begin within a name
        same[:] = [t for t in same if not names.plain(label.name).endswith(names.plain(t.name))] + [label]

    lines = list(budget.lines_of(plan))
    called = {names.plain(item.get("category")) for item in lines}
    known = names.labels(offers)
    # What the lines are called, here and in the offer: "Bouquet" at 140 is the bridal bouquet.
    ours = [str(item.get("category") or "") for item in lines]
    ours += [known[item["price"]].name for item in lines if item.get("price") in known]
    missing: List[Dict[str, Any]] = []
    for value, same in things.items():
        here = {names.plain(item.get("category")) for item in lines if value in (item.get("price"), item.get("estimate"))}
        if value > 0 and here <= {names.plain(t.name) for t in same}:
            missing += [{"name": t.name, "price": value, "says": t.price[:_LONGEST],
                         **({"choice": True} if _another_choice(t.name, ours) else {})}
                        for t in same if names.plain(t.name) not in called]
    return sorted(missing, key=lambda thing: "choice" in thing)


def _another_choice(name: str, ours: List[str]) -> bool:
    """Whether the plan has another one of these: a menu where there is one, the second bouquet."""
    if choices.kind_of(name) in (choices.MAIN, choices.SPECIAL):
        return any(choices.kind_of(line) == choices.MAIN for line in ours)
    return any(choices.same_thing(name, line) for line in ours)


def keep_usable(plan: Dict[str, Any]) -> None:
    """Take out, in place, what a saved or imported list can't mean."""
    listed = plan.get("left_over")
    usable = [
        {"name": thing["name"][:_LONGEST], "price": thing["price"],
         "says": str(thing.get("says") or thing["price"])[:_LONGEST],
         **({"choice": True} if thing.get("choice") is True else {})}
        for thing in (listed if isinstance(listed, list) else [])
        if isinstance(thing, dict) and isinstance(thing.get("name"), str) and thing["name"].strip()
        and budget.is_number(thing.get("price"))
    ]
    plan.pop("left_over", None)
    if usable:
        plan["left_over"] = usable[:_MOST]
