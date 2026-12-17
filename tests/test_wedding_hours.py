"""The hours in a budget line's note, beside the hours of its sum (KI-213). The waiters are
the ones of DV-381: named_1 counts them with one hour, and its note says four."""

from __future__ import annotations

import pytest

from backend.products.atelier.wedding import choices, hours
from backend.products.atelier.wedding import presets as pr


def waiters(note, hours=1, quantity=4, **more):
    line = {"category": "Waiters", "price": 34, "unit": "hour", "quantity": quantity, "notes": note,
            "estimate": 34 * quantity * (hours or 1), "actual": 0, **more}
    return line if hours is None else {**line, "hours": hours}


@pytest.mark.parametrize("note", [
    "At least four waiters for 4 hours each", "4 waiters for 4 hours", "Waiters for four hours", "a 4-hour shift", "4 h each",
    "From 4 pm, 5 hours", "at least 4 hours", "between 4 and 6 hours", "4+ hours", "34 euros an hour for 4 hours",
    "4 hours at 34 = 136 each",
    "Mindestens vier Kellner für je 4 Stunden", "4 Kellner, 4 Std. vor Ort", "Vier Kellner, vier Stunden", "4-stündiger Einsatz",
    "Quatre serveurs pendant 4 heures chacun", "4 serveurs, 4 h chacun", "service de quatre heures",
    "Al menos cuatro camareros durante 4 horas", "cuatro horas cada uno", "por 4 horas",
    "Не менее четырёх официантов по 4 часа", "четыре официанта на четыре часа", "по 5 часов каждый", "4-часовая смена",
    "至少四名服务员，每人4小时", "四名服务员，每人四个小时", "每人4個小時",
    "ウェイター4名、各4時間", "4時間勤務",
])
def test_the_note_names_other_hours(note):
    assert hours.differ(waiters(note)), hours.named_in(note)
    assert not hours.differ({**waiters(note), "unit": "total"})  # no hours in this sum


@pytest.mark.parametrize("note", [
    "", "At least four waiters for 40 guests.", "from 4 pm", "4 waiters from 4 pm to 10 pm", "34 euros per hour", "34 euros an hour",
    "34 euros for 1 hour", "34/hour", "Arrive 2 hours before the ceremony", "24-hour cancellation", "48 hours' notice",
    "overtime after 6 hours", "until 22:00 hours", "2 hour lunch break", "4 1/2 hours",
    "vier Kellner ab 16 Uhr", "34 Euro pro Stunde", "2 Stunden vor der Trauung", "34 € die Stunde",
    "à 16 h", "de 16 h à 22 h", "de 16 à 22 heures", "à partir de 16 heures", "34 euros de l'heure", "4 serveurs dès 16h30",
    "a las 4 horas", "desde las 16 horas", "34 euros por hora", "2 horas antes",
    "в 4 часа", "с 16 часов", "с 16 до 22 часов", "34 евро в час", "за 2 часа до церемонии", "четыре официанта",
    "下午4点开始", "每小时34欧元", "一小时34欧元", "提前2小时到", "四名服务员",
    "16時から", "1時間34ユーロ", "1時間あたり34ユーロ", "開始2時間前", "スタッフ4名",
])
def test_a_number_that_is_not_the_hours(note):
    assert not hours.differ(waiters(note)), hours.named_in(note, 34)


@pytest.mark.parametrize("note, counted, people", [
    ("At least four waiters for 4 hours each", 4, 4), ("16 hours in total", 4, 4), ("insgesamt 16 Stunden", 4, 4),
    ("共16小时", 4, 4), ("4 waiters x 4 hours = 16 hours", 4, 4), ("4-6 hours", 5, 4), ("at least 4 hours", 6, 4),
    ("up to 8 hours", 6, 4), ("1 hour to set up, 4 hours of service", 5, 4), ("1 hour to set up, 4 hours of service", 4, 4),
    ("4,5 Stunden", 4.5, 4), ("5 hours", None, 5), ("4 hours each", None, 16),
])
def test_the_note_agrees_with_the_sum(note, counted, people):
    assert not hours.differ(waiters(note, counted, people)), hours.named_in(note)


def test_other_hours_than_counted():
    assert hours.differ(waiters("Waiters work for 6 hours each", 5))
    assert hours.differ(waiters("16 hours in total", 3)) and hours.differ(waiters("up to 8 hours", 9))
    assert hours.differ(waiters("5 hours", None, 1))  # "34 an hour", once: nobody said how long


def test_only_a_new_plan_is_marked_and_no_number_changes():
    note = "At least four waiters for 4 hours each"

    def plan():
        return {"kind": "budget", "title": "b", "sections": [{"title": "s", "items": [
            waiters(note), waiters(note, 4, category="Barkeepers"),
            waiters("Assuming 6 hours of service", 6, category="Cooks"),
            {"category": "Photographer", "estimate": 900, "actual": 0, "notes": "8 hours"}]}]}

    made = plan()
    choices.look_over(made, guests=40, brief="40 guests", offers="Waiters: 34 euros an hour each.")
    items = made["sections"][0]["items"]
    assert [i.get("ask") for i in items] == ["hours", None, None, None]
    assert [{k: v for k, v in i.items() if k != "ask"} for i in items] == plan()["sections"][0]["items"]
    # It is kept with the plan, and one saved before opens as it was.
    assert pr.validate_plan(made) == []
    assert pr.normalize_plan(made)["sections"][0]["items"][0]["ask"] == "hours"
    assert not any("ask" in i for i in pr.normalize_plan(plan())["sections"][0]["items"])
