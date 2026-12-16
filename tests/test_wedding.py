"""Tests for Atelier -> Wedding (Task 6.5).

Sandbox tier (`dev_phases/01_SANDBOX_WORKFLOW.md`): everything here runs against
the behavior mocks (`component_mode == "mock"`). It exercises for real:

  * presets.py -- the plan schema + validation, normalize/summary/budget totals,
    export/import round-trip, the guest-list CSV in/out (tolerant headers,
    stats, cap), and the deterministic mock plan builder.
  * planner.py -- the mock author (each kind), the REAL parse/validate/auto-retry
    loop with a stub client (malformed-then-valid), and the VLM sibling swap.
  * invitations.py -- a real Pillow overlay over a mock-Flux background (a valid
    PNG at the configured size), the font fallback, unknown-style/missing-names
    errors.
  * photo_tools.py -- the reuse of Image Studio's Edit recipes (each preset, the
    two-pass restore with a within-tab engine swap), base-independent flags.
  * service.py -- every tab end to end (plan/chat/guests, invitation, photo,
    music), the session-scoped library, and the clean engine hand-offs (never
    two engines co-resident; VRAM back to baseline). The Keepsakes tab (MuseTalk
    talking photo) was removed on 2026-12-08; one test pins that it is gone.

Real Flux/Qwen/ACE-Step QUALITY + VRAM are Phase-8 ledger rows
(docs/DEFERRED_VERIFICATION.md, DV-233..DV-238).
"""

from __future__ import annotations

import asyncio
import base64
import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import config, idle_policy, model_manager, resource_monitor, session
from backend.main import app
from backend.products.atelier.wedding import (
    invitations as inv,
    jobs,
    photo_tools as pt,
    budget,
    planner,
    presets as pr,
)
from backend.products.audio_studio import music as music_engine

client = TestClient(app)

BASE = "/api/atelier/wedding"
WED_PRODUCT = config.WEDDING_PRODUCT_ID


@pytest.fixture()
def wed_env(monkeypatch):
    """Fresh app-wide Model Manager / idle policy / session store per test, and a
    clean mock-engine singleton set."""
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    manager = model_manager.get_manager()
    policy = idle_policy.get_policy()
    store = session.get_store()
    manager.release_all()
    policy.clear()
    store.wipe_all()
    music_engine.reset_generator()
    yield
    manager.release_all()
    policy.clear()
    store.wipe_all()
    music_engine.reset_generator()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _png_data_url(w=256, h=256, color=(180, 150, 120)) -> str:
    im = Image.new("RGB", (w, h), color)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _wait(job_id, timeout=30):
    assert jobs.join(job_id, timeout), f"job {job_id} did not finish in time"
    return client.get(f"{BASE}/job/{job_id}").json()


class StubClient:
    """A `vlm.ChatClient`-shaped stub returning a scripted sequence of replies,
    so `VLMPlanAuthor`'s real loop runs for real in the sandbox."""

    def __init__(self, replies):
        self._replies = list(replies)
        self.calls = []

    async def chat(self, messages, *, max_tokens=1024, temperature=0.7, max_images=None):
        self.calls.append(messages)
        return self._replies.pop(0) if self._replies else "not json"

    async def chat_stream(self, messages, **kwargs):  # pragma: no cover - unused
        yield await self.chat(messages, **kwargs)


# ===========================================================================
# presets.py -- plan schema + validation
# ===========================================================================


def test_mock_plan_builder_is_schema_valid_for_every_kind():
    for kind in pr.PLAN_KINDS:
        spec = pr.PlanSpec(kind=kind, couple="Alex & Sam", notes="outdoor, 120 guests")
        plan = pr.build_mock_plan(spec.normalized())
        assert pr.validate_plan(plan) == [], f"{kind} plan should be valid"


def test_normalize_plan_bakes_ids_and_budget_totals():
    spec = pr.PlanSpec(kind="budget", couple="A & B").normalized()
    plan = pr.normalize_plan(pr.build_mock_plan(spec), spec)
    assert plan["id"].startswith("wplan-")
    assert plan["summary"]["total_estimate"] > 0
    # Section/item indexes are stable for the frontend.
    assert plan["sections"][0]["index"] == 0
    assert plan["sections"][0]["items"][0]["index"] == 0


def test_checklist_summary_counts_done():
    spec = pr.PlanSpec(kind="checklist").normalized()
    plan = pr.normalize_plan(pr.build_mock_plan(spec), spec)
    plan["sections"][0]["items"][0]["done"] = True
    stats = pr.plan_summary_stats(plan)
    assert stats["done"] == 1
    assert stats["item_count"] >= 1


def test_validate_plan_flags_problems():
    bad = {"kind": "checklist", "title": "", "sections": [{"title": "x", "items": [{"due": "soon"}]}]}
    errors = pr.validate_plan(bad)
    assert any("title" in e for e in errors)
    assert any("task" in e for e in errors)


def test_validate_plan_rejects_unknown_kind_and_negative_budget():
    assert any("kind" in e for e in pr.validate_plan({"kind": "nope", "title": "t", "sections": []}))
    budget = {"kind": "budget", "title": "b",
              "sections": [{"title": "s", "items": [{"category": "c", "estimate": -5}]}]}
    assert any("estimate" in e for e in pr.validate_plan(budget))


def test_plan_export_import_round_trips():
    spec = pr.PlanSpec(kind="timeline", couple="A & B").normalized()
    plan = pr.normalize_plan(pr.build_mock_plan(spec), spec)
    text = pr.plan_to_json(plan)
    reloaded = pr.plan_from_json(text)
    assert reloaded["kind"] == "timeline"
    assert reloaded["id"] != plan["id"]  # re-keyed on import
    assert pr.validate_plan(reloaded) == []


def test_parse_plan_json_tolerates_fenced_and_chatty_replies():
    obj = pr.parse_plan_json('Here you go:\n```json\n{"kind": "checklist"}\n```\nEnjoy!')
    assert obj["kind"] == "checklist"
    with pytest.raises(pr.PlanParseError):
        pr.parse_plan_json("no json at all")


# ===========================================================================
# presets.py -- guest-list CSV
# ===========================================================================


def test_guests_from_csv_is_tolerant_and_normalizes():
    csv = "Full Name,Email,Party Size,RSVP\nAlex Kim,alex@x.com,2,attending\nSam Lee,,1,declined\n"
    guests = pr.guests_from_csv(csv)
    assert [g["name"] for g in guests] == ["Alex Kim", "Sam Lee"]
    assert guests[0]["party_size"] == 2 and guests[0]["rsvp"] == "yes"
    assert guests[1]["rsvp"] == "no"


def test_guests_csv_round_trips():
    guests = pr.guests_from_csv("name,party_size,rsvp\nAlex,3,yes\n")
    text = pr.guests_to_csv(guests)
    assert pr.guests_from_csv(text) == guests
    assert text.splitlines()[0] == ",".join(pr.GUEST_COLUMNS)


def test_guest_list_stats_counts_heads_and_rsvp():
    guests = pr.guests_from_csv("name,party_size,rsvp\nA,2,yes\nB,1,no\nC,4,pending\n")
    stats = pr.guest_list_stats(guests)
    assert stats["rows"] == 3 and stats["heads"] == 7
    assert stats["rsvp"]["yes"] == 1 and stats["rsvp"]["no"] == 1 and stats["rsvp"]["pending"] == 1


def test_guests_from_csv_requires_a_name_column():
    with pytest.raises(pr.GuestListError):
        pr.guests_from_csv("email,rsvp\nx@y.com,yes\n")


def test_guests_from_csv_caps_row_count(monkeypatch):
    monkeypatch.setattr(config, "WEDDING_MAX_GUESTS", 2)
    rows = "name\n" + "\n".join(f"G{i}" for i in range(5)) + "\n"
    with pytest.raises(pr.GuestListError):
        pr.guests_from_csv(rows)


# ===========================================================================
# planner.py -- authoring (mock + real stub retry) + swap
# ===========================================================================


def test_mock_author_builds_valid_plan():
    author = planner.MockPlanAuthor()
    plan = asyncio.run(author.author(pr.PlanSpec(kind="checklist", couple="A & B").normalized()))
    assert author.backend == "mock"
    assert pr.validate_plan(plan) == []


def test_vlm_author_parses_and_validates_a_real_reply():
    spec = pr.PlanSpec(kind="budget", couple="A & B").normalized()
    good = pr.plan_to_json(pr.build_mock_plan(spec))
    author = planner.VLMPlanAuthor(StubClient([good]))
    plan = asyncio.run(author.author(spec))
    assert plan["kind"] == "budget" and pr.validate_plan(plan) == []


def test_vlm_author_auto_retries_with_the_error_in_the_reprompt():
    spec = pr.PlanSpec(kind="checklist", couple="A & B").normalized()
    malformed = '{"kind": "checklist", "title": "x"}'  # no sections -> invalid
    valid = pr.plan_to_json(pr.build_mock_plan(spec))
    stub = StubClient([malformed, valid])
    author = planner.VLMPlanAuthor(stub, max_retries=2)
    plan = asyncio.run(author.author(spec))
    assert pr.validate_plan(plan) == []
    assert len(stub.calls) == 2  # first failed, retry succeeded
    # The retry reprompt carried the previous errors.
    retry_text = stub.calls[1][-1]["content"]
    assert "did NOT satisfy the schema" in retry_text


def test_vlm_author_gives_up_after_max_retries():
    spec = pr.PlanSpec(kind="timeline").normalized()
    author = planner.VLMPlanAuthor(StubClient(["nope", "still nope", "nope again"]), max_retries=2)
    with pytest.raises(planner.PlannerError):
        asyncio.run(author.author(spec))


# --- budgets: price x quantity (KI-241). The two offers are the ones of DV-328. ---

OFFERS = (
    "Offer from Saltmarsh Catering, 4 March 2027. Three-course dinner: 58 euros per guest. Vegetarian menu: "
    "52 euros per guest. Children under ten: 21 euros. Waiters: 34 euros an hour each, at least four. The offer "
    "is valid until 30 April.\n\nPrice list, Petal and Stem. Bridal bouquet with peonies: 145 euros. Bridal "
    "bouquet with wildflowers: 85 euros. Table arrangement: 28 euros each. Flower arch: 390 euros."
)


def _budget(*sections):
    return {"kind": "budget", "title": "b", "sections": [
        {"title": f"s{n}", "items": list(items)} for n, items in enumerate(sections)
    ]}


def _line(category, price, unit="total", quantity=1, **more):
    return {"category": category, "price": price, "unit": unit, "quantity": quantity, **more}


# What the model wrote on the card (DV-328): every price counted once, every line taken.
AS_ON_THE_CARD = _budget(
    [_line("Three-course dinner", 58), _line("Vegetarian menu", 52), _line("Children under ten", 21),
     _line("Waiters", 34)],
    [_line("Bridal bouquet with peonies", 145), _line("Bridal bouquet with wildflowers", 85),
     _line("Table arrangement", 28), _line("Flower arch", 390)],
)
WORKED_OUT = _budget(
    [_line("Three-course dinner", 58, "guest", 40), _line("Waiters", 34, "hour", 4, hours=5)],
    [_line("Bridal bouquet with wildflowers", 85, notes="with peonies: 145"),
     _line("Table arrangement", 28, "table", 5), _line("Flower arch", 390)],
)


def _authored(replies, **spec):
    spec = pr.PlanSpec(**{"kind": "budget", "guest_count": 40, "notes": "40 guests in May", **spec})
    stub = StubClient([json.dumps(r) if isinstance(r, dict) else r for r in replies])
    return asyncio.run(planner.VLMPlanAuthor(stub).author(spec, grounding_context=OFFERS)), stub


def test_a_budget_multiplies_price_and_quantity():
    plan, stub = _authored([WORKED_OUT])
    assert [i["estimate"] for s in plan["sections"] for i in s["items"]] == [2320, 680, 85, 140, 390]
    assert plan["summary"]["total_estimate"] == 3615
    assert len(stub.calls) == 1  # nothing to ask about
    asked = stub.calls[0][-1]["content"]
    # The number of guests stands again behind the offers, with the tables.
    assert asked.index("40 guests come. That is about 5 table(s) of 8") > asked.index("Flower arch")


def test_a_budget_that_counts_unit_prices_once_is_asked_about_once():
    plan, stub = _authored([AS_ON_THE_CARD, WORKED_OUT])
    assert plan["summary"]["total_estimate"] == 3615 and len(stub.calls) == 2
    again = stub.calls[1][-1]["content"]
    for said in ('the offer says "58 euros per guest"', 'the offer says "34 euros an hour"',
                 'the offer says "28 euros each"',
                 '"Bridal bouquet with peonies", "Bridal bouquet with wildflowers" are different kinds'):
        assert said in again
    assert '"Children under ten"' not in again.split("Look at these lines again")[1]
    # Asked once, not until it is right; and a reply that can't be used changes nothing.
    for second in (AS_ON_THE_CARD, "no plan", {"kind": "budget", "title": "b", "sections": []}):
        plan, stub = _authored([AS_ON_THE_CARD, second])
        assert plan["summary"]["total_estimate"] == 813 and len(stub.calls) == 2


def test_every_menu_for_every_guest_is_asked_about():
    menus = _budget([_line("Three-course dinner", 58, "guest", 40), _line("Vegetarian menu", 52, "guest", 40)])
    shared = _budget([_line("Three-course dinner", 58, "guest", 36), _line("Vegetarian menu", 52, "guest", 4)])
    plan, stub = _authored([menus, shared])
    assert plan["summary"]["total_estimate"] == 36 * 58 + 4 * 52
    assert "the numbers on the menus together must be 40" in stub.calls[1][-1]["content"]


def test_a_quote_with_totals_is_taken_as_it_is():
    # DV-238: nothing to multiply, nothing to ask.
    quote = "Quote: venue hire 4,200 pounds. Catering for 80 guests, in total 5,600 pounds. Band 1,100 pounds."
    plan = _budget([_line("Venue hire", 4200), _line("Catering", 5600), _line("Band", 1100)])
    stub = StubClient([json.dumps(plan)])
    spec = pr.PlanSpec(kind="budget", guest_count=80)
    plan = asyncio.run(planner.VLMPlanAuthor(stub).author(spec, grounding_context=quote))
    assert plan["summary"]["total_estimate"] == 10900 and len(stub.calls) == 1


def test_what_the_model_leaves_out_or_works_out_itself():
    plan = budget.work_out(_budget([
        {"category": "Dinner", "price": "58 euros", "unit": "per person"},       # no quantity: all guests
        {"category": "Linen", "price": 12, "unit": "table"},                     # the tables of 40 guests
        _line("Dinner, worked out", 2320, "guest", 40),                          # multiplied already
        _line("Arrangements, worked out", 140, "piece", 5),
        _line("Children's menu", 21, "guest", 0),                                # nobody takes it
        _line("Hall", 900, "total", 40),                                         # one hall, whatever it says
        {"category": "Band", "estimate": 1100},                                  # only an amount, as before
    ]), guests=40, offers=OFFERS)
    items = plan["sections"][0]["items"]
    assert [i["estimate"] for i in items] == [2320, 60, 2320, 140, 0, 900, 1100]
    assert items[2]["price"] == 58 and items[3]["price"] == 28 and "unit" not in items[6]
    assert pr.validate_plan(plan) == []


def test_a_budget_line_without_a_price_is_asked_for_again():
    broken = _budget([{"category": "Dinner", "price": "to be agreed", "unit": "guest", "quantity": 40}])
    plan, stub = _authored([broken, WORKED_OUT])
    assert plan["summary"]["total_estimate"] == 3615
    again = stub.calls[1][-1]["content"]
    assert "sections[0].items[0].price: must be a number" in again and ".estimate:" not in again


@pytest.mark.parametrize("offer, value, per_unit", [
    ("Dinner: 58.50 pounds a head", 58.5, True),
    ("Per guest: 58 euros", 58, True),
    ("Hall: 2,320 euros for the evening", 2320, False),
    ("Menü 1.058,50 Euro pro Person", 1058.5, True),
    ("Menu : 58 € par personne", 58, True),
    ("Menú: 45 € por persona", 45, True),
    ("Банкет: 3 500 ₽ за человека", 3500, True),
    ("婚宴每位 388 元", 388, True),
    ("披露宴は1人につき8,500円です。", 8500, True),
])
def test_prices_of_an_offer(offer, value, per_unit):
    price, = budget.prices_in(offer)
    assert price.value == value and bool(price.per_unit) is per_unit


def test_how_many_guests_come():
    assert budget.guests_of(40, "for 60 people") == 40
    for notes in ("a small wedding in May, 60 guests", "60 Gäste im Juni", "60 invités", "60 personas",
                  "на 60 человек", "大约60人", "60名"):
        assert budget.guests_of(None, notes) == 60
    assert budget.guests_of(None, "a tight budget of 8000") is None


def test_an_amount_written_by_hand_counts(wed_env):
    plan = pr.normalize_plan(budget.work_out(json.loads(json.dumps(WORKED_OUT))))
    assert client.post(f"{BASE}/plan/import", json={"plan": plan}).status_code == 200
    plan = client.get(f"{BASE}/plans").json()["plans"][-1]
    plan = client.get(f"{BASE}/plan/{plan['id']}").json()
    dinner, waiters = plan["sections"][0]["items"]
    assert dinner["quantity"] == 40 and waiters["hours"] == 5  # an exported plan brings its sums along
    dinner["estimate"] = 2000
    plan = client.put(f"{BASE}/plan/{plan['id']}", json={"plan": plan}).json()["plan"]
    dinner, waiters = plan["sections"][0]["items"]
    # Theirs counts, and price and number stay beside it: the page has a field for each (BA).
    assert dinner["estimate"] == 2000 and (dinner["price"], dinner["quantity"]) == (58, 40)
    assert waiters["quantity"] == 4 and plan["summary"]["total_estimate"] == 3295
    assert client.get(f"{BASE}/plan/{plan['id']}/export").json()["filename"].endswith(".oaiwedding.json")


@pytest.mark.parametrize("line, kept", [
    ({"estimate": 813}, {}),  # saved before there were prices
    ({"estimate": 813, "actual": "", "notes": None}, {}),
    ({"estimate": 2320, "price": 58, "unit": "guest", "quantity": 40}, {"price": 58, "unit": "guest", "quantity": 40}),
    ({"estimate": 58, "price": 58}, {"price": 58}),
    ({"estimate": 5, "price": None, "unit": "guest", "quantity": "many", "hours": 2}, {}),
    ({"estimate": 0, "quantity": 44}, {"quantity": 44}),  # the number is known, the price not yet
    ({"estimate": 9, "price": 3, "quantity": 3, "unit": 7}, {"price": 3, "quantity": 3}),
])
def test_saved_budgets_still_open(wed_env, line, kept):
    plan = {"kind": "budget", "title": "Ours", "sections": [{"title": "All", "items": [{"category": "Dinner", **line}]}]}
    done = client.post(f"{BASE}/plan/import", json={"plan": plan})
    assert done.status_code == 200, done.text
    item = client.get(f"{BASE}/plan/{done.json()['summary']['id']}").json()["sections"][0]["items"][0]
    assert item["estimate"] == line["estimate"]
    assert {k: item[k] for k in budget.SUM_FIELDS if k in item} == kept


def test_the_mock_budget_counts_the_guests():
    plan = pr.build_mock_plan(pr.PlanSpec(kind="budget", guest_count=40))
    catering = plan["sections"][0]["items"][1]
    assert catering["estimate"] == 40 * catering["price"] and pr.validate_plan(plan) == []


def test_acquire_vlm_swaps_out_a_resident_sibling(wed_env):
    manager = model_manager.get_manager()
    # A different Wedding engine is resident (as if from the Music tab).
    manager.acquire(WED_PRODUCT, [config.WEDDING_MUSIC_KEY])
    planner.acquire_vlm(manager=manager)
    loaded = manager.status()["loaded_models"]
    assert loaded == [config.WEDDING_VLM_KEY]  # the sibling was swapped out


# ===========================================================================
# invitations.py
# ===========================================================================


def test_render_invitation_produces_a_valid_png_with_overlay(wed_env):
    fields = inv.InvitationFields(couple_names="Alex & Sam", date="June 6, 2026", venue="The Garden")
    result = inv.render_invitation(fields, style_id="floral", save_dir=session.get_store().temp_dir(WED_PRODUCT))
    assert result.style_id == "floral"
    with Image.open(io.BytesIO(result.png_bytes)) as img:
        assert img.size == (config.WEDDING_INVITE_WIDTH, config.WEDDING_INVITE_HEIGHT)
        assert img.mode == "RGB"
    # Flux is released after the background render.
    assert model_manager.get_manager().estimated_vram_gb() == 0.0


def test_invitation_unknown_style_and_missing_names_error(wed_env):
    with pytest.raises(inv.UnknownStyleError):
        inv.resolve_style("nope")
    with pytest.raises(inv.InvitationError):
        inv.InvitationFields(couple_names="   ").normalized()


LONG_CJK = "我們誠摯地邀請您參加我們的婚禮，並與我們一同分享這份喜悅。" * 4
LONG_ADDRESS = "https://wedding.example/" + "our-very-long-answer-page/" * 6


@pytest.mark.parametrize("text", [LONG_CJK, LONG_ADDRESS, "Ann " + LONG_ADDRESS + " Bo", "A" * 300, "結婚式へようこそ"],
                         ids=["chinese", "address", "address_in_a_sentence", "one_word", "short_japanese"])
def test_invitation_lines_never_get_wider_than_the_card(text):
    """KI-064: only spaces could break a line."""
    font = inv._lettering("body", 30, "zh-hant")
    lines = inv._wrap(text, font, 600)
    assert max(font.width(line) for line in lines) <= 600
    assert "".join(lines).replace(" ", "") == text.replace(" ", "")  # nothing lost
    if text != "結婚式へようこそ":
        assert len(lines) > 1


def test_invitation_words_still_break_at_the_spaces():
    font = inv._lettering("body", 30, "zh-hant")
    lines = inv._wrap("request the pleasure of your company at the old mill by the river", font, 300)
    assert len(lines) > 1
    assert " ".join(lines) == "request the pleasure of your company at the old mill by the river"
    assert inv._wrap("  ", font, 300) == []


def test_a_chinese_line_does_not_start_with_a_full_stop():
    font = inv._lettering("body", 30, "zh-hant")
    for width in range(60, 400, 7):
        assert not [line for line in inv._wrap("我們結婚了。請來，好嗎？" * 3, font, width) if line[0] in "。，？"]


def _ink_rows(fields):
    """The rows and columns of the finished card that the wording is drawn on."""
    import numpy as np

    size = (config.WEDDING_INVITE_WIDTH, config.WEDDING_INVITE_HEIGHT)
    blank = io.BytesIO()
    Image.new("RGB", size, "white").save(blank, format="PNG")
    style = {"id": "test", "overlay": {"text": "#000000", "accent": "#000000", "panel": "#ffffff"}}
    png = inv.compose_overlay(blank.getvalue(), fields, style)
    with Image.open(io.BytesIO(png)) as img:
        dark = np.asarray(img.convert("L")) < 60
    inside = dark[:, 60:-60]  # without the panel's border at the sides
    rows = np.flatnonzero(inside.any(axis=1) & (inside.mean(axis=1) < 0.9))  # nor at top and bottom
    return rows.min(), rows.max(), size[1]


def test_long_invitation_wording_shrinks_until_it_fits_the_card():
    short = inv.InvitationFields(couple_names="Alex & Sam", venue="The Garden")
    long = inv.InvitationFields(
        couple_names="Alexandra Montgomery-Fitzgerald & Sebastian von Hohenzollern",
        message="request the pleasure of your company at the celebration of their marriage, followed by "
                "dinner, speeches and dancing until late; " * 6,
        venue="The Old Mill House, 12 Riverside Lane, Little Wittering, near the stone bridge " * 3,
        rsvp="Please answer before the first of May " * 3)
    width, height = config.WEDDING_INVITE_WIDTH, config.WEDDING_INVITE_HEIGHT
    normal, small = inv.lay_out_wording(short, width, height), inv.lay_out_wording(long, width, height)
    assert normal.blocks[1]["font"].size == int(width * 0.11)  # ordinary wording keeps its size
    assert small.blocks[1]["font"].size < int(width * 0.11)
    top, bottom, card = _ink_rows(long)
    assert top > card * 0.03 and bottom < card * 0.97


def test_invitation_wording_that_cannot_fit_is_refused_before_anything_is_drawn(wed_env):
    for message in ("a really long message " * 180, "x" * 100_000):
        refused = client.post(f"{BASE}/invitation", json={"couple_names": "A & B", "message": message})
        assert refused.status_code == 422
        assert "too long for the card" in refused.json()["detail"]
    assert model_manager.get_manager().status()["loaded_models"] == []


# ===========================================================================
# photo_tools.py -- reuse of Image Studio recipes
# ===========================================================================


def test_photo_presets_point_at_existing_image_studio_recipes():
    for pid, preset in config.WEDDING_PHOTO_PRESETS.items():
        recipe = preset["recipe"]
        if recipe == "restore":
            files = ["facerestore.json", "upscale.json"]
        else:
            files = [f"{recipe}.json"]
        for f in files:
            assert (pt._IMAGE_STUDIO_WORKFLOWS / f).is_file(), f"{pid} -> {f} must reuse an existing recipe"


@pytest.mark.parametrize("preset", ["retouch", "enhance", "removebg"])
def test_single_pass_photo_presets_run(wed_env, preset):
    result = pt.run_photo_tool(preset, _png_data_url(), save_dir=session.get_store().temp_dir(WED_PRODUCT))
    assert result.preset_id == preset
    assert len(result.passes) == 1
    assert result.base_independent is True
    assert model_manager.get_manager().estimated_vram_gb() == 0.0  # released


def test_restore_chains_two_passes_with_a_within_tab_swap(wed_env):
    result = pt.run_photo_tool("restore", _png_data_url(), save_dir=session.get_store().temp_dir(WED_PRODUCT))
    assert result.passes == ["facerestore", "upscale"]  # GFPGAN then Real-ESRGAN
    assert model_manager.get_manager().estimated_vram_gb() == 0.0


def test_replacebg_requires_a_prompt(wed_env):
    with pytest.raises(pt.PhotoToolError):
        pt.run_photo_tool("replacebg", _png_data_url(), save_dir=session.get_store().temp_dir(WED_PRODUCT))
    result = pt.run_photo_tool(
        "replacebg", _png_data_url(), save_dir=session.get_store().temp_dir(WED_PRODUCT),
        prompt="a sunlit garden",
    )
    assert result.preset_id == "replacebg" and result.base_independent is False


def test_an_upright_phone_photo_is_not_squeezed(wed_env):
    """KI-207: the size was read before the turn that ComfyUI then makes."""
    import base64
    import io

    from PIL import Image

    photo = Image.new("RGB", (640, 480), "teal")  # stored on its side
    exif = photo.getexif()
    exif[0x0112] = 6
    buffer = io.BytesIO()
    photo.save(buffer, format="JPEG", exif=exif.tobytes())
    url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    assert pt.decode_image(url)[2] == (480, 640)
    result = pt.run_photo_tool("enhance", url, save_dir=session.get_store().temp_dir(WED_PRODUCT))
    with Image.open(io.BytesIO(result.image.data)) as img:
        assert img.size == (960, 1280)


@pytest.mark.parametrize("preset, first, last", [
    ("restore", "Repairing faces…", "Enlarging… step"),
    ("replacebg", "Painting the new background…", "Painting the new background… step"),
])
def test_a_photo_edit_has_one_bar_with_plain_names(wed_env, preset, first, last):
    """KI-228: the bar started again for the second pass, and said "replacebg… step 5/25"."""
    trail = []
    pt.run_photo_tool(preset, _png_data_url(), save_dir=session.get_store().temp_dir(WED_PRODUCT),
                      prompt="a sunlit garden", on_progress=lambda *step: trail.append(step))
    bars, phases = zip(*trail)
    assert list(bars) == sorted(bars) and bars[-1] == 1.0
    assert phases[0] == first and phases[-1] == "Photo ready" and phases[-2].startswith(last)
    assert not any(name in phase for phase in phases for name in ("facerestore", "upscale", "replacebg"))


def test_wedding_replacebg_softens_the_mask_like_image_studio():
    # Question AB: Wedding runs Image Studio's replacebg.json, so it passes the same
    # grow + feather as Image Studio's replace-background.
    from pathlib import Path

    from backend.products.image_studio import service as image_studio_service

    params = pt._replacebg_pass(Path("input.png"), "a sunlit garden", (800, 600)).params  # noqa: SLF001
    assert params["title:Soften Background Mask"] == \
        image_studio_service.replacebg_mask_params()["title:Soften Background Mask"] == \
        {"expand": 8, "blur_radius": 8.0}


# ===========================================================================
# service.py -- the tabs end to end
# ===========================================================================


def test_config_lists_every_tab_catalog(wed_env):
    cfg = client.get(f"{BASE}/config").json()
    assert [k["id"] for k in cfg["plan_kinds"]] == list(config.WEDDING_PLAN_KINDS)
    assert {s["id"] for s in cfg["invite_styles"]} == set(config.WEDDING_INVITE_STYLES)
    assert {p["id"] for p in cfg["photo_presets"]} == set(config.WEDDING_PHOTO_PRESETS)
    assert {m["id"] for m in cfg["music_presets"]} == set(config.WEDDING_MUSIC_PRESETS)
    # The Keepsakes tab (MuseTalk talking photo) was removed on 2026-12-08.
    assert "talking_photo" not in cfg


def test_plan_tab_authors_stores_edits_and_exports(wed_env):
    # Author a checklist (the manual test's "one checklist").
    job = client.post(f"{BASE}/plan", json={"kind": "checklist", "couple": "Alex & Sam",
                                            "notes": "outdoor, ~120 guests"}).json()
    done = _wait(job["id"])
    assert done["status"] == "complete"
    plan = done["result"]["plan"]
    assert plan["kind"] == "checklist" and pr.validate_plan(plan) == []
    assert done["meta"]["backend"] == "mock"

    # It shows up in the library.
    plans = client.get(f"{BASE}/plans").json()["plans"]
    assert any(p["id"] == plan["id"] for p in plans)

    # Edit it (tick an item) and persist.
    plan["sections"][0]["items"][0]["done"] = True
    res = client.put(f"{BASE}/plan/{plan['id']}", json={"plan": plan}).json()
    assert res["summary"]["summary"]["done"] >= 1 or res["plan"]["summary"]["done"] >= 1

    # Export + delete.
    exp = client.get(f"{BASE}/plan/{plan['id']}/export").json()
    assert exp["filename"].endswith(".oaiwedding.json")
    assert client.delete(f"{BASE}/plan/{plan['id']}").json()["deleted"] == plan["id"]


def test_a_full_plan_library_is_noticed_before_the_writing(wed_env, monkeypatch):
    """KI-244: the plan was written and then refused."""
    monkeypatch.setattr(config, "WEDDING_MAX_PLANS", 2)
    plans = [_wait(client.post(f"{BASE}/plan", json={"kind": "checklist"}).json()["id"])["result"]["plan"]
             for _ in range(2)]
    monkeypatch.setattr(planner, "get_author", lambda *a, **k: pytest.fail("the writing started"))
    refused = client.post(f"{BASE}/plan", json={"kind": "budget"})
    assert refused.status_code == 422
    assert refused.json()["detail"] == (
        "Your plan library is full (2 plans). Delete a plan you no longer need, then try again.")
    assert client.post(f"{BASE}/plan/import", json={"plan": plans[0]}).status_code == 422
    # A plan that is there already can still be saved.
    assert client.put(f"{BASE}/plan/{plans[0]['id']}", json={"plan": plans[0]}).status_code == 200


def test_plan_import_endpoint(wed_env):
    spec = pr.PlanSpec(kind="budget", couple="A & B").normalized()
    plan = pr.normalize_plan(pr.build_mock_plan(spec), spec)
    res = client.post(f"{BASE}/plan/import", json={"plan": plan}).json()
    assert res["summary"]["kind"] == "budget"


def test_planner_chat_streams_a_reply(wed_env):
    import json
    import re

    resp = client.post(f"{BASE}/chat", json={"message": "What should we do 3 months out?"})
    assert resp.status_code == 200
    body = resp.text
    assert "[DONE]" in body
    # Reassemble the streamed tokens into the full reply.
    tokens = [json.loads(m)["token"] for m in re.findall(r"data: (\{.*?\})", body) if '"token"' in m]
    reply = "".join(tokens)
    assert "[mock vlm]" in reply  # a real (mock) planner reply streamed token by token


def test_guest_list_import_export_and_edit(wed_env):
    csv = "name,email,party size,rsvp\nAlex Kim,alex@x.com,2,yes\nSam Lee,sam@x.com,1,no\n"
    res = client.post(f"{BASE}/guests/import", json={"csv": csv}).json()
    assert res["stats"]["rows"] == 2 and res["stats"]["heads"] == 3

    # Edit via PUT (add a guest).
    guests = res["guests"] + [{"name": "Jordan", "party_size": 3, "rsvp": "pending"}]
    res2 = client.put(f"{BASE}/guests", json={"guests": guests}).json()
    assert res2["stats"]["rows"] == 3 and res2["stats"]["heads"] == 6

    # Export as CSV.
    exp = client.get(f"{BASE}/guests/export").json()
    assert exp["rows"] == 3 and exp["data_url"].startswith("data:text/csv;base64,")


def test_invitation_tab_renders(wed_env):
    # The manual test's "one invitation".
    job = client.post(f"{BASE}/invitation", json={
        "couple_names": "Alex & Sam", "date": "June 6, 2026", "venue": "The Garden", "style": "classic",
    }).json()
    done = _wait(job["id"])
    assert done["status"] == "complete"
    payload = done["result"]["invitation"]
    assert payload["data_url"].startswith("data:image/png;base64,")
    assert done["result"]["style"] == "classic"
    assert model_manager.get_manager().estimated_vram_gb() == 0.0


def test_photo_tab_retouches(wed_env):
    # The manual test's "one retouched photo".
    job = client.post(f"{BASE}/photo", json={"preset": "restore", "image": _png_data_url()}).json()
    done = _wait(job["id"])
    assert done["status"] == "complete"
    assert done["result"]["passes"] == ["facerestore", "upscale"]
    assert done["result"]["photo"]["data_url"].startswith("data:image/")
    assert model_manager.get_manager().estimated_vram_gb() == 0.0


def test_music_tab_composes_a_60s_song(wed_env):
    # The manual test's "one 60s song".
    job = client.post(f"{BASE}/music", json={"preset": "first_dance", "duration_s": 60}).json()
    done = _wait(job["id"])
    assert done["status"] == "complete"
    assert 55 <= done["result"]["duration_s"] <= 65
    assert done["result"]["song"]["data_url"].startswith("data:audio/wav;base64,")
    assert done["result"]["backend"] == "mock"
    # Music is service-style (kept warm for a re-take, like Audio Studio): only
    # ACE-Step is resident, and only it -- never co-resident with another engine.
    assert model_manager.get_manager().status()["loaded_models"] == [config.WEDDING_MUSIC_KEY]


def test_music_after_a_plan_unloads_the_vlm_first(wed_env, monkeypatch):
    # KI-135: the planner's VLM stayed resident beside ACE-Step (~9.6 GB
    # together), because music.acquire swaps only Audio Studio's engines.
    manager = model_manager.get_manager()
    seen = []
    real_generate = music_engine.generate

    def spy(*args, **kwargs):
        seen.append(list(manager.status()["loaded_models"]))
        return real_generate(*args, **kwargs)

    p = _wait(client.post(f"{BASE}/plan", json={"kind": "checklist", "couple": "A & B"}).json()["id"])
    assert p["status"] == "complete"
    assert config.WEDDING_VLM_KEY in manager.status()["loaded_models"]
    monkeypatch.setattr(music_engine, "generate", spy)
    m = _wait(client.post(f"{BASE}/music", json={"preset": "first_dance", "duration_s": 30}).json()["id"])
    assert m["status"] == "complete"
    assert seen == [[]]  # nothing resident when ACE-Step is asked for
    assert manager.status()["loaded_models"] == [config.WEDDING_MUSIC_KEY]


def test_keepsake_routes_are_gone(wed_env):
    assert client.get(f"{BASE}/keepsake/capability").status_code in (404, 405)
    resp = client.post(f"{BASE}/keepsake", json={"portrait": _png_data_url(), "text": "hi"})
    assert resp.status_code in (404, 405)


def test_full_manual_test_scenario_leaves_vram_at_baseline(wed_env):
    """One checklist, one invitation, one retouched photo, one 60s song -- the
    task's manual test -- all through existing engines, VRAM back to 0 after."""
    manager = model_manager.get_manager()
    p = _wait(client.post(f"{BASE}/plan", json={"kind": "checklist", "couple": "A & B"}).json()["id"])
    i = _wait(client.post(f"{BASE}/invitation", json={"couple_names": "A & B", "style": "rustic"}).json()["id"])
    ph = _wait(client.post(f"{BASE}/photo", json={"preset": "retouch", "image": _png_data_url()}).json()["id"])
    m = _wait(client.post(f"{BASE}/music", json={"preset": "first_dance", "duration_s": 60}).json()["id"])
    assert all(j["status"] == "complete" for j in (p, i, ph, m))
    # Leaving the sub-module (the picker switch hook) unloads + wipes it.
    client.post("/api/atelier/switch", json={"from_module": "wedding", "to_module": None})
    assert manager.estimated_vram_gb() == 0.0
