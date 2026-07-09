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
  * talking_photo.py -- the MuseTalk capability gate, the mock talking animation
    (frames follow the voice line), Model-Manager registration + the exclusive
    XTTS->MuseTalk load-swap, and the real-path weights gate.
  * service.py -- every tab end to end (plan/chat/guests, invitation, photo,
    music, keepsake), the session-scoped library, and the clean engine hand-offs
    (never two engines co-resident; VRAM back to baseline).

Real Flux/Qwen/XTTS/ACE-Step/MuseTalk QUALITY + the MuseTalk pack + VRAM are
Phase-8 ledger rows (docs/DEFERRED_VERIFICATION.md, DV-233..DV-238).
"""

from __future__ import annotations

import asyncio
import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import config, idle_policy, model_manager, resource_monitor, session
from backend.main import app
from backend.products.atelier.wedding import (
    invitations as inv,
    jobs,
    photo_tools as pt,
    planner,
    presets as pr,
    talking_photo as tp,
)
from backend.products.audio_studio import music as music_engine
from backend.products.audio_studio import tts as tts_engine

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
    tp.reset_engine()
    tts_engine.reset_synthesizers()
    music_engine.reset_generator()
    yield
    manager.release_all()
    policy.clear()
    store.wipe_all()
    tp.reset_engine()
    tts_engine.reset_synthesizers()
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


def test_invitation_font_loads_a_fallback_when_unbundled():
    # No TTFs are bundled in the sandbox -> Pillow's default font (never raises).
    font = inv._load_font(config.WEDDING_INVITE_TITLE_FONT, 40)
    assert font is not None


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


# ===========================================================================
# talking_photo.py -- MuseTalk (the one new integration)
# ===========================================================================


def test_musetalk_capability_gate(monkeypatch, wed_env):
    # Enabled + mock mode -> available (demonstrable in the sandbox).
    assert tp.musetalk_available() is True
    cap = tp.talking_photo_capability()
    assert cap["available"] is True and cap["mode"] == "mock"

    # Disabled -> unavailable.
    monkeypatch.setattr(config, "WEDDING_TALKING_PHOTO_ENABLED", False)
    assert tp.musetalk_available() is False
    assert tp.talking_photo_capability()["available"] is False


def test_musetalk_real_mode_gates_on_weights(monkeypatch, wed_env):
    monkeypatch.setitem(config.COMPONENT_MODE, "lip_sync", "real")
    tp.reset_engine()
    # No weights present in the sandbox -> unavailable in real mode.
    assert tp.musetalk_weights_present() is False
    assert tp.musetalk_available() is False


def test_musetalk_registers_with_the_model_manager(wed_env):
    manager = model_manager.get_manager()
    tp.register_with_manager(manager)
    tp.acquire(manager=manager)
    assert manager.status()["loaded_models"] == [config.WEDDING_LIPSYNC_KEY]


def test_mock_talking_photo_animation_follows_the_voice_line(wed_env, tmp_path):
    # Build a portrait + a short WAV (via the mock TTS), then animate.
    portrait = tmp_path / "portrait.png"
    Image.new("RGB", (240, 320), (200, 180, 160)).save(portrait)
    wav = tmp_path / "voice.wav"
    tts_engine.synthesize("Hello there, we are so glad you came today.", "en",
                          out_path=wav, product_id=WED_PRODUCT)
    seconds = tp.probe_audio_seconds(wav)

    result = tp.create_talking_photo(portrait, wav, voice_source="tts", save_dir=tmp_path)
    assert result.backend == "mock"
    assert result.mime in ("image/webp", "image/gif")
    # Frames track the voice-line length at the configured fps.
    assert result.frames == max(2, round(seconds * config.WEDDING_TALKING_PHOTO_FPS))
    assert model_manager.get_manager().estimated_vram_gb() == 0.0  # released


def test_talking_photo_acquire_swaps_out_xtts_exclusively(wed_env):
    manager = model_manager.get_manager()
    # XTTS is resident (as if it just spoke the line).
    tts_engine.acquire_engine(manager, tts_engine.ENGINE_XTTS, product_id=WED_PRODUCT)
    assert config.WEDDING_TTS_KEY in manager.status()["loaded_models"]
    tp.acquire(manager=manager)
    # MuseTalk is now the ONLY resident engine (load-swapped exclusively).
    assert manager.status()["loaded_models"] == [config.WEDDING_LIPSYNC_KEY]


def test_real_musetalk_render_raises_without_the_pack(wed_env):
    engine = tp.RealMuseTalk()
    with pytest.raises(tp.MuseTalkModelMissingError):
        engine._render_clip(__file__, __file__, seconds=1.0, fps=12,
                            out_path=session.get_store().temp_dir(WED_PRODUCT) / "x.mp4")


# ===========================================================================
# service.py -- the tabs end to end
# ===========================================================================


def test_config_lists_every_tab_catalog(wed_env):
    cfg = client.get(f"{BASE}/config").json()
    assert [k["id"] for k in cfg["plan_kinds"]] == list(config.WEDDING_PLAN_KINDS)
    assert {s["id"] for s in cfg["invite_styles"]} == set(config.WEDDING_INVITE_STYLES)
    assert {p["id"] for p in cfg["photo_presets"]} == set(config.WEDDING_PHOTO_PRESETS)
    assert {m["id"] for m in cfg["music_presets"]} == set(config.WEDDING_MUSIC_PRESETS)
    assert cfg["talking_photo"]["available"] is True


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


def test_keepsake_capability_endpoint(wed_env):
    cap = client.get(f"{BASE}/keepsake/capability").json()
    assert cap["available"] is True


def test_keepsake_tab_animates_a_portrait_via_tts_then_musetalk(wed_env):
    job = client.post(f"{BASE}/keepsake", json={
        "portrait": _png_data_url(300, 400), "text": "We are so happy you are here!", "language": "en",
    }).json()
    done = _wait(job["id"])
    assert done["status"] == "complete"
    assert done["result"]["backend"] == "mock"
    assert done["result"]["voice_source"] == "tts"
    assert done["result"]["keepsake"]["data_url"].startswith("data:image/")
    # The XTTS -> MuseTalk hand-off left nothing resident.
    assert model_manager.get_manager().estimated_vram_gb() == 0.0


def test_keepsake_gated_off_returns_409(monkeypatch, wed_env):
    monkeypatch.setattr(config, "WEDDING_TALKING_PHOTO_ENABLED", False)
    resp = client.post(f"{BASE}/keepsake", json={"portrait": _png_data_url(), "text": "hi"})
    assert resp.status_code == 409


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
