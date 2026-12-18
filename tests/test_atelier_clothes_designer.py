"""Tests for Atelier -> Clothes Designer (owner request, 2026-12-08).

Runs against the sandbox mocks. Real for real: the piece/option catalog and
its validation, the garment and try-on prompts, the stylist's
parse/validate/retry loop (stub client) and its filtering of unknown choices,
the outline mask geometry, and the service end to end: design per piece,
the try-on chain order (lower body first, outerwear last), the mask modes
with the outline fallback, and one engine at a time. Real VLM analysis,
real garment designs and real try-on quality are
docs/DEFERRED_VERIFICATION.md rows (DV-287..DV-289).
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import comfy_driver, config, idle_policy, model_manager, resource_monitor, session
from backend.main import app
from backend.products.atelier import design_jobs
from backend.products.atelier.clothes_designer import catalog, stylist, tryon
from backend.products.image_studio import service as image_service
from backend.products.image_studio import tryon_prep

client = TestClient(app)
BASE = "/api/atelier/clothes_designer"


@pytest.fixture()
def env(monkeypatch):
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    manager = model_manager.get_manager()
    manager.release_all()
    idle_policy.get_policy().clear()
    session.get_store().wipe_all()
    yield manager
    manager.release_all()
    idle_policy.get_policy().clear()
    session.get_store().wipe_all()


def _photo(w=240, h=480, colour=(150, 110, 90)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), colour).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _garment() -> str:
    return _photo(192, 256, (40, 60, 160))


def _wait(job_id, timeout=30):
    assert design_jobs.join(job_id, timeout), f"job {job_id} did not finish"
    return client.get(f"{BASE}/job/{job_id}").json()


class StubClient:
    def __init__(self, replies):
        self._replies = list(replies)
        self.calls = []

    async def chat(self, messages, *, max_tokens=1024, temperature=0.7, max_images=None):
        self.calls.append(messages)
        return self._replies.pop(0) if self._replies else "not json"


# ===========================================================================
# Catalog
# ===========================================================================


def test_every_piece_has_defaults_from_its_own_choices():
    for piece_id, spec in config.CLOTHES_PIECES.items():
        assert spec["category"] in config.IMAGE_STUDIO_TRYON_CATEGORIES
        assert set(spec["defaults"]) == set(spec["options"]), piece_id
        for key, value in spec["defaults"].items():
            assert value in spec["options"][key], (piece_id, key)


def test_piece_options_match_case_insensitively_and_fill_defaults():
    piece = catalog.PieceSpec("top", {"neckline": "v-NECK", "sleeve": ""}, "#2C5BE8").normalized()
    assert piece.options["neckline"] == "V-neck"
    assert piece.options["sleeve"] == config.CLOTHES_PIECES["top"]["defaults"]["sleeve"]
    assert piece.colour == "blue"


@pytest.mark.parametrize("bad", [
    dict(pieces=[catalog.PieceSpec("cape")]),
    dict(pieces=[catalog.PieceSpec("top", {"sleeve": "tentacles"})]),
    dict(pieces=[catalog.PieceSpec("top", {"pocket": "yes"})]),
    dict(pieces=[catalog.PieceSpec("dress"), catalog.PieceSpec("bottom")]),
    dict(pieces=[catalog.PieceSpec("top"), catalog.PieceSpec("top")]),
    dict(pieces=[]),
    dict(pieces=[catalog.PieceSpec("top")], cut="alien"),
])
def test_outfit_validation(bad):
    with pytest.raises(catalog.ClothesError):
        catalog.OutfitSpec(**bad).normalized()


def test_garment_prompt_carries_every_choice_and_the_isolation_suffix():
    outfit = catalog.OutfitSpec(
        pieces=[catalog.PieceSpec("dress", {"neckline": "off-shoulder", "silhouette": "wrap", "length": "maxi"},
                                  "emerald", "tiny pleats")],
        cut="women's", occasion="wedding guest", style="romantic",
    ).normalized()
    prompt = catalog.garment_prompt(outfit.pieces[0], outfit)
    for needle in ("women's", "emerald", "wrap dress", "an off-shoulder neckline", "maxi", "wedding guest",
                   "romantic", "tiny pleats"):
        assert needle in prompt
    assert prompt.endswith(config.IMAGE_STUDIO_TRYON_GARMENT_PROMPT_SUFFIX)


def test_tryon_order_puts_outerwear_last():
    assert catalog.tryon_order(["outerwear", "top", "bottom"]) == ["bottom", "top", "outerwear"]
    assert catalog.tryon_order(["outerwear", "dress"]) == ["dress", "outerwear"]


# ===========================================================================
# Stylist
# ===========================================================================


def test_mock_stylist_suggests_known_choices():
    analysis = asyncio.run(stylist.MockStylist().analyze(_photo()))
    assert analysis["full_body"] is True
    for piece, options in analysis["suggestions"].items():
        for key, value in options.items():
            assert value in config.CLOTHES_PIECES[piece]["options"][key]
    assert analysis["summary"] and analysis["colours"]


def test_mock_stylist_flags_a_head_and_shoulders_photo():
    assert asyncio.run(stylist.MockStylist().analyze(_photo(400, 300)))["full_body"] is False


def test_vlm_stylist_drops_unknown_choices_and_sends_the_photo():
    reply = json.dumps({
        "full_body": True, "summary": "Long legs; cool undertone.", "colours": ["navy", "silver"],
        "outfit": "separates", "occasion": "Work", "style": "minimal",
        "suggestions": {"top": {"neckline": "boat neck", "sleeve": "laser sleeves"},
                        "cape": {"length": "long"}, "bottom": {"cut": "WIDE-LEG"}},
        "tips": ["Try a boat neck."],
    })
    stub = StubClient([reply])
    analysis = asyncio.run(stylist.VLMStylist(stub).analyze(_photo()))
    assert analysis["suggestions"] == {"top": {"neckline": "boat neck"}, "bottom": {"cut": "wide-leg"}}
    assert analysis["occasion"] == "work"
    user = stub.calls[0][-1]["content"]
    assert any(part.get("type") == "image_url" for part in user)
    assert "Never comment on weight" in user[0]["text"]


def test_vlm_stylist_retries_then_gives_up():
    stub = StubClient(["nope", json.dumps({"summary": ""}), "still nope"])
    with pytest.raises(stylist.StylistError):
        asyncio.run(stylist.VLMStylist(stub, max_retries=2).analyze(_photo()))
    assert len(stub.calls) == 3


BROKEN = json.loads((Path(__file__).parent / "data" / "broken_model_answers.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name, suggestions", [
    ("photo_example_copied", {"top": {"neckline": "V-neck", "sleeve": "short sleeves"}}),
    ("photo_bracket_missing_p1", {"top": {"neckline": "crew neck", "sleeve": "short sleeves"},
                                  "bottom": {"cut": "straight", "length": "ankle length"}}),
    ("photo_bracket_missing_p2", {"top": {"neckline": "collared", "sleeve": "long sleeves"},
                                  "bottom": {"rise": "mid-rise", "cut": "slim", "length": "ankle length"}}),
])
def test_the_small_slips_of_the_real_model_end_no_analysis(name, suggestions):
    """KI-245: for someone in a dress the model copied `"bottom": {...}` from the app's own
    example (17 of 27 answers); others left out the last bracket."""
    stub = StubClient([BROKEN[name], WHOLE])
    analysis = asyncio.run(stylist.VLMStylist(stub).analyze(_photo()))
    assert len(stub.calls) == 2  # one answer, and the question about the feet
    assert analysis["suggestions"] == suggestions
    assert analysis["full_body"] and analysis["summary"].startswith("The person is wearing")


def test_the_example_shows_every_piece_written_out():
    text = stylist.build_analysis_messages(_photo())[1]["content"][0]["text"]
    assert "{...}" not in text and '"bottom": {"type": "..."' in text


def test_the_last_analysis_is_a_fresh_one():
    stub = StubClient(["nope"] * 3)
    with pytest.raises(stylist.StylistError):
        asyncio.run(stylist.VLMStylist(stub, max_retries=2).analyze(_photo()))
    said = [call[1]["content"][0]["text"] for call in stub.calls]
    assert "these problems" in said[1] and said[2] == said[0]


# What the real model wrote about six photos in the hardware checks of 2026-12-16.
REAL_ANALYSES = json.loads((Path(__file__).parent / "data" / "atelier_real_answers.json").read_text(
    encoding="utf-8"))["photo_analyses"]
WHOLE = '{"lowest_part": "feet", "feet_visible": "yes", "head_visible": "yes"}'


def _analyze(*replies):
    stub = StubClient([r if isinstance(r, str) else json.dumps(r) for r in replies])
    return asyncio.run(stylist.VLMStylist(stub).analyze(_photo())), stub


def test_the_stylist_asks_about_clothes_and_not_about_the_body():
    """KI-222: the prompt itself gave "long legs" and "broad shoulders" as examples."""
    _, stub = _analyze(REAL_ANALYSES["p3"], WHOLE)
    text = stub.calls[0][-1]["content"][0]["text"]
    assert "Describe ONLY the clothes" in text and "Say nothing about the body" in text
    assert "legs" not in text and "shoulders" not in text.replace("off-shoulder", "") and "proportion" not in text


@pytest.mark.parametrize("photo, summary, tips", [
    ("half", "The person is wearing a red checkered shirt.", 2),  # "has a slim build and is wearing"
    ("p1", REAL_ANALYSES["p1"]["summary"], 1),  # "a belt for a more defined waistline"
    ("p2", "They are currently wearing a white dress shirt and dark trousers.", 2),
    ("p3", REAL_ANALYSES["p3"]["summary"], 1),  # "a belt to define the waistline"
    ("p4", "The person is wearing a green dress with a V-neck and short sleeves.", 1),
    ("p5", REAL_ANALYSES["p5"]["summary"], 2),
])
def test_comments_on_the_body_are_taken_out(photo, summary, tips):
    analysis, stub = _analyze(REAL_ANALYSES[photo], WHOLE)
    assert analysis["summary"] == summary and len(analysis["tips"]) == tips
    assert not any(map(stylist.about_the_body, [analysis["summary"], *analysis["tips"]]))
    assert len(stub.calls) == 2  # no second try: something about the clothes was left


def test_a_summary_is_never_empty():
    body = {**REAL_ANALYSES["p2"], "summary": "A well-proportioned frame with long legs."}
    analysis, stub = _analyze(body, REAL_ANALYSES["p5"], WHOLE)
    assert analysis["summary"] == REAL_ANALYSES["p5"]["summary"]
    assert "say nothing about the body" in stub.calls[1][-1]["content"][0]["text"]
    analysis, _ = _analyze(body, body, body, WHOLE)
    assert analysis["summary"] == stylist.NO_SUMMARY and analysis["suggestions"]


def test_words_for_clothes_are_not_taken_for_the_body():
    for piece, spec in config.CLOTHES_PIECES.items():
        for values in spec["options"].values():
            for value in values:
                assert not stylist.about_the_body(f"Try a {piece}, {value}, with it."), value
    for text in ("High-waisted trousers with a short top.", "Slim fit trousers and tall boots.",
                 "A jacket that ends at the waist.", "A bag with a wide shoulder strap.", "The skirt is short.",
                 "A full-body photo in good light.", "Brown hair and a warm undertone go with olive."):
        assert not stylist.about_the_body(text), text


@pytest.mark.parametrize("seen, whole", [
    (WHOLE, True),
    ('{"lowest_part": "shoes", "feet_visible": true, "head_visible": true}', True),
    ('{"lowest_part": "waist", "feet_visible": "yes", "head_visible": "yes"}', False),  # contradicts itself
    ('{"lowest_part": "waist", "feet_visible": "no", "head_visible": "yes"}', False),
    ('{"lowest_part": "feet", "feet_visible": "yes", "head_visible": "not sure"}', False),
    ('{"head_visible": "yes"}', False),  # no answer is "not sure"
    ("I can't tell.", False),
])
def test_only_a_clear_yes_makes_a_full_body_photo(seen, whole):
    """KI-222: the half-body photo was called full-body, and a missing answer counted as yes."""
    assert _analyze(REAL_ANALYSES["half"], seen)[0]["full_body"] is whole
    assert stylist.normalize_analysis({"summary": "A red shirt."})["full_body"] is False


def test_a_failed_analysis_is_explained_in_plain_words():
    with pytest.raises(stylist.StylistError) as failed:
        _analyze("no", {"summary": ""}, "no")
    assert str(failed.value) == stylist.NO_ANALYSIS


# ===========================================================================
# Outline mask
# ===========================================================================


def _person_silhouette(h=400, w=200):
    """A standing figure: head rows 20-70, body 70-399, centred."""
    person = np.zeros((h, w), dtype=bool)
    person[20:70, 80:120] = True     # head
    person[70:399, 50:150] = True    # body and legs
    return person


def test_outline_mask_keeps_the_face_clear_and_covers_the_band():
    person = _person_silhouette()
    height = 399 - 20 + 1
    upper = np.asarray(tryon.outline_mask(person, "upper")) > 0
    y0 = 20 + round(config.CLOTHES_OUTLINE_BANDS["upper"]["band"][0] * height)
    assert not upper[:y0].any()                 # never into the face
    assert upper[y0 + 5, 100] and upper[150, 60]
    assert upper[150, 45]                       # widened beyond the body edge
    assert not upper[150, 5]                    # but not across the whole frame
    lower = np.asarray(tryon.outline_mask(person, "lower")) > 0
    assert lower[395, 100] and not lower[100, 100]
    # KI-248: up over the waistband, which sits at 41 to 45 % of a person's height. A
    # strip of the old jeans above the mask brought them back, whatever the text said.
    assert lower[20 + round(0.40 * height), 50:150].all()
    assert not lower[20 + round(0.36 * height)].any()  # but not the whole top
    overall = np.asarray(tryon.outline_mask(person, "overall")) > 0
    assert overall[100, 100] and overall[395, 100] and not overall[30, 100]


GREY = (200, 200, 205)


def _dressed(trousers, shoes, hem=0.94, *, turn_up=None, ground=500, size=(240, 520)):
    """(photo, cut-out) of a person of 480 px, in trousers that end at `hem` of their
    height, and the rows of that hem and of the soles."""
    from PIL import ImageDraw

    photo = Image.new("RGB", size, (235, 235, 230))
    draw, top = ImageDraw.Draw(photo), ground - 480
    at = top + round(hem * 480)
    draw.ellipse([95, top, 145, top + 60], fill=(190, 140, 110))           # head
    draw.rectangle([70, top + 60, 170, top + 210], fill=GREY)               # top
    for x in (75, 125):
        draw.rectangle([x, top + 211, x + 40, at - 1], fill=trousers)
        if turn_up:
            draw.rectangle([x - 2, at - 14, x + 42, at - 1], fill=turn_up)
        draw.rectangle([x - 4, at, x + 44, ground - 1], fill=shoes)
    person = np.asarray(photo).astype(int)
    return photo, np.abs(person - (235, 235, 230)).sum(axis=2) > 12, at, ground


@pytest.mark.parametrize("trousers, shoes, hem, turn_up", [
    ((60, 90, 140), (245, 250, 255), 0.92, (150, 175, 205)),  # jeans with a pale turn-up over white sneakers
    ((25, 25, 28), (130, 75, 40), 0.96, None),                # black trousers over brown shoes
    ((215, 195, 170), (140, 130, 125), 0.94, None),           # beige over grey loafers
    ((60, 90, 140), (30, 30, 30), 0.94, None),
])
def test_the_outline_for_trousers_ends_at_the_shoes(trousers, shoes, hem, turn_up):
    """KI-257: white sneakers became sandals in two of four tries. One height for all
    won't do: the hems of the three people of the check are at 92, 94 and 96.5 %."""
    photo, person, at, ground = _dressed(trousers, shoes, hem, turn_up=turn_up)
    mask = np.asarray(tryon.outline_mask(person, "lower", photo)) > 0
    margin = round(config.CLOTHES_SHOE_TOP_MARGIN * 480)
    assert mask[at - 1, 75:115].all() and mask[at - 1, 125:165].all()  # the old hem is covered (KI-248)
    last = int(np.where(mask.any(axis=1))[0].max())
    assert at <= last <= at + margin + 2, (last, at)                   # and the widening stops there too
    assert last < ground - 8


def test_where_the_shoes_cannot_be_told_the_old_hem_is_covered():
    # Shoes in the trousers' colour: a fixed height, below the hems of all three people.
    photo, person, _, _ = _dressed((25, 25, 28), (28, 27, 30))
    assert tryon.shoe_top(photo, person) is None
    last = int(np.where(np.asarray(tryon.outline_mask(person, "lower", photo)).any(axis=1))[0].max())
    assert last == 20 + round(config.CLOTHES_SHOE_TOP_DEFAULT * 480)
    # A photo that ends at the knees: the trousers go to its edge, and so does the area.
    photo, person, _, _ = _dressed((60, 90, 140), (60, 90, 140))
    photo, person = photo.crop((0, 0, 240, 380)), person[:380]
    assert tryon.shoe_top(photo, person) is None
    mask = np.asarray(tryon.outline_mask(person, "lower", photo)) > 0
    assert mask[-1, 80:110].all()


def _dress_mask(person, photo, length):
    dress = tryon.Garment("dress", b"", length=length)
    return np.asarray(tryon.outline_mask(person, dress.category, photo, dress.outline_end, dress.keeps_shoes)) > 0


def test_a_dress_up_to_midi_leaves_the_shoes():
    """The rest of KI-257: shoes were drawn anew under every dress. A maxi may cover them."""
    photo, person, at, ground = _dressed((60, 90, 140), (245, 250, 255), 0.94)
    to_the_ground = np.asarray(tryon.outline_mask(person, "overall", photo)) > 0
    assert to_the_ground[ground - 2, 80]
    for length in ("maxi", ""):  # "" comes from a request that doesn't name it
        assert (_dress_mask(person, photo, length) == to_the_ground).all(), length
    margin = round(config.CLOTHES_SHOE_TOP_MARGIN * 480)
    for length in ("mini", "knee length", "midi"):
        mask = _dress_mask(person, photo, length)
        last = int(np.where(mask.any(axis=1))[0].max())
        assert at <= last <= at + margin + 2, (length, last, at)
        assert mask[at - 1, 75:115].all()                                      # the old trousers are covered
        assert (mask[:last + 1] == to_the_ground[:last + 1]).all(), length  # and above it nothing changes


def test_a_gown_that_hides_the_shoes_is_covered_to_its_hem():
    from PIL import ImageDraw

    photo = Image.new("RGB", (300, 520), (235, 235, 230))
    draw = ImageDraw.Draw(photo)
    draw.ellipse([125, 20, 175, 80], fill=(190, 140, 110))
    draw.polygon([(110, 80), (190, 80), (230, 499), (70, 499)], fill=(120, 20, 60))
    person = np.abs(np.asarray(photo).astype(int) - (235, 235, 230)).sum(axis=2) > 12
    assert tryon.shoe_top(photo, person) is None
    assert _dress_mask(person, photo, "knee length")[498, 80:220].all()
    # Trousers keep their rule: what is at the ground there may be dark shoes.
    last = int(np.where(np.asarray(tryon.outline_mask(person, "lower", photo)).any(axis=1))[0].max())
    assert last == 20 + round(config.CLOTHES_SHOE_TOP_DEFAULT * 480)


def test_a_dress_over_bare_feet_ends_above_the_toes():
    photo, person, _, _ = _dressed((190, 140, 110), (192, 143, 112))
    last = int(np.where(_dress_mask(person, photo, "midi").any(axis=1))[0].max())
    assert last == 20 + round(config.CLOTHES_SHOE_TOP_DEFAULT * 480)


def test_only_the_lower_body_ends_at_the_shoes():
    photo, person, at, ground = _dressed((60, 90, 140), (245, 250, 255))
    for category in ("upper", "overall"):
        with_photo = np.asarray(tryon.outline_mask(person, category, photo))
        assert (with_photo == np.asarray(tryon.outline_mask(person, category))).all()
    assert np.asarray(tryon.outline_mask(person, "overall", photo))[ground - 2, 80] > 0


def _standing(gap=60):
    """A person of 400 px with the legs apart, and the row of a height in fractions."""
    person = np.zeros((440, 260), dtype=bool)
    person[20:70, 110:150] = True                     # head
    person[70:230, 80:180] = True                     # body
    person[230:420, 80:130 - gap // 2] = True         # legs
    person[230:420, 130 + gap // 2:180] = True
    return person, lambda fraction: 20 + round(fraction * 400)


@pytest.mark.parametrize("piece, length, end", [
    ("outerwear", "thigh length", 0.64), ("outerwear", "knee length", 0.73), ("top", "tunic length", 0.64)])
def test_a_long_pieces_outline_follows_its_length(piece, length, end):
    """KI-214: the outline always ended at 0.58, so a knee-length coat came out as a
    jacket. A coat or a tunic hangs across the gap between the legs."""
    person, row = _standing()
    coat = tryon.Garment(piece, b"", length=length)
    mask = np.asarray(tryon.outline_mask(person, "upper", None, coat.outline_end)) > 0
    grow = round(config.CLOTHES_OUTLINE_BANDS["upper"]["grow"] * 400)
    assert mask[row(0.60):row(end) + 1, 80:180].all()           # no hole between the legs
    last = int(np.where(mask.any(axis=1))[0].max())
    assert last == row(end) + grow
    assert mask[last - 3, 100:160].all()                        # a straight hem, not two
    # Down to the hips it is the jacket's outline.
    jacket = np.asarray(tryon.outline_mask(person, "upper")) > 0
    assert (mask[:row(config.CLOTHES_OUTLINE_HIPS) - grow] == jacket[:row(config.CLOTHES_OUTLINE_HIPS) - grow]).all()


def test_every_other_length_keeps_its_outline():
    assert {p: set(lengths) for p, lengths in config.CLOTHES_OUTLINE_LENGTHS.items()} == {
        "outerwear": {"thigh length", "knee length"}, "top": {"tunic length"}}
    for piece, spec in config.CLOTHES_PIECES.items():
        for length in ("", *spec["options"]["length"]):
            if length not in config.CLOTHES_OUTLINE_LENGTHS.get(piece, {}):
                assert tryon.Garment(piece, b"", length=length).outline_end is None, (piece, length)
            assert tryon.Garment(piece, b"", length=length).keeps_shoes is (
                piece == "bottom" or (piece, length) in {("dress", "mini"), ("dress", "knee length"), ("dress", "midi")})


def test_the_note_says_that_shoes_may_change():
    assert "hands, hair or shoes" in config.CLOTHES_HONEST_NOTE


def test_silhouette_without_transparency_is_the_whole_frame():
    assert tryon.silhouette_from_cutout(Image.new("RGB", (10, 10))).all()
    rgba = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    rgba.putpixel((5, 5), (1, 1, 1, 255))
    assert tryon.silhouette_from_cutout(rgba).sum() == 1


def test_outline_mask_errors_on_an_empty_cutout():
    with pytest.raises(tryon.TryOnError):
        tryon.outline_mask(np.zeros((10, 10), dtype=bool), "upper")


# ===========================================================================
# Service
# ===========================================================================


def test_config_lists_pieces_and_options(env):
    body = client.get(f"{BASE}/config").json()
    assert [p["id"] for p in body["pieces"]] == list(config.CLOTHES_PIECES)
    top = next(p for p in body["pieces"] if p["id"] == "top")
    assert "neckline" in top["options"] and "sleeve" in top["options"]
    assert "approximate" in body["note"]


def test_analyze_job_loads_the_vlm(env):
    r = client.post(f"{BASE}/analyze", json={"photo": _photo()})
    assert r.status_code == 200, r.text
    done = _wait(r.json()["id"])
    assert done["status"] == "complete", done
    assert done["result"]["analysis"]["suggestions"]
    assert env.status()["loaded_models"] == [config.CLOTHES_VLM_KEY]


def test_analyze_rejects_a_broken_photo(env):
    assert client.post(f"{BASE}/analyze", json={"photo": "data:image/png;base64,AAAA"}).status_code == 422


def test_design_job_draws_each_piece_with_variants(env, monkeypatch):
    calls = []
    real = comfy_driver.run_workflow

    def spy(path, params, **kwargs):
        calls.append(params)
        return real(path, params, **kwargs)

    monkeypatch.setattr(comfy_driver, "run_workflow", spy)
    r = client.post(f"{BASE}/design", json={
        "pieces": [{"piece": "top", "options": {"neckline": "square neck"}, "colour": "sage green"},
                   {"piece": "bottom", "options": {"type": "skirt", "cut": "pleated"}}],
        "cut": "women's", "occasion": "date night", "style": "romantic", "variants": 2, "seed": 5,
    })
    assert r.status_code == 200, r.text
    done = _wait(r.json()["id"])
    assert done["status"] == "complete", done
    pieces = done["result"]["pieces"]
    assert [p["piece"] for p in pieces] == ["top", "bottom"]
    assert all(len(p["variants"]) == 2 for p in pieces)
    assert "square neck" in pieces[0]["prompt"] and "pleated skirt" in pieces[1]["prompt"]
    assert [c["title:Sampler"]["seed"] for c in calls] == [5, 6]
    assert calls[0]["title:Empty Latent"]["height"] == config.CLOTHES_GARMENT_HEIGHT
    assert env.status()["loaded_models"] == [config.CLOTHES_DESIGN_KEY]


def test_design_rejects_bad_outfits(env):
    assert client.post(f"{BASE}/design", json={"pieces": []}).status_code == 422
    assert client.post(f"{BASE}/design", json={"pieces": [{"piece": "dress"}, {"piece": "top"}]}).status_code == 422
    r = client.post(f"{BASE}/design", json={"pieces": [{"piece": "top", "options": {"sleeve": "wings"}}]})
    assert r.status_code == 422 and "sleeve" in r.json()["detail"]


def _spy_tryon(monkeypatch):
    passes = []
    real = image_service.run_tryon_pass

    def spy(person, garment, mask, **kwargs):
        passes.append({"category": kwargs["category"], "prompt": kwargs["prompt"],
                       "mask": np.asarray(Image.open(mask).convert("L")) > 0})
        return real(person, garment, mask, **kwargs)

    monkeypatch.setattr(image_service, "run_tryon_pass", spy)
    return passes


def test_tryon_chain_order_masks_and_models(env, monkeypatch):
    passes = _spy_tryon(monkeypatch)
    loaded = []
    real_acquire = design_jobs.acquire_only

    def spy_acquire(manager, product_id, keys, engine_keys):
        loaded.append(list(keys))
        status = real_acquire(manager, product_id, keys, engine_keys)
        assert manager.status()["loaded_models"] == list(keys)  # one engine at a time
        return status

    monkeypatch.setattr(design_jobs, "acquire_only", spy_acquire)
    r = client.post(f"{BASE}/tryon", json={
        "photo": _photo(),
        "garments": [{"piece": "outerwear", "image": _garment(), "description": "camel wool trench coat"},
                     {"piece": "top", "image": _garment()},
                     {"piece": "bottom", "image": _garment(), "description": "navy wide-leg trousers"}],
        "upscale": True,
    })
    assert r.status_code == 200, r.text
    done = _wait(r.json()["id"])
    assert done["status"] == "complete", done
    assert [p["category"] for p in passes] == ["lower", "upper", "upper"]
    assert "navy wide-leg trousers" in passes[0]["prompt"]
    assert "camel wool trench coat" in passes[2]["prompt"]
    assert loaded == [[config.CLOTHES_OUTLINE_KEY], [config.CLOTHES_TRYON_KEY], [config.CLOTHES_UPSCALE_KEY]]
    assert done["meta"]["model_order"] == [config.CLOTHES_OUTLINE_KEY, config.CLOTHES_TRYON_KEY,
                                           config.CLOTHES_UPSCALE_KEY]
    steps = done["result"]["steps"]
    assert [s["piece"] for s in steps] == ["bottom", "top", "outerwear"]
    # The sandbox cut-out has no transparency, so the outline is a full-width band;
    # the upper band starts below the head.
    assert not passes[1]["mask"][:5].any() and passes[1]["mask"].any()
    last = Image.open(io.BytesIO(base64.b64decode(steps[-1]["image"]["data_url"].split(",", 1)[1])))
    assert (done["result"]["width"], done["result"]["height"]) == (last.width * 2, last.height * 2)


def test_tryon_takes_the_length_of_the_design(env, monkeypatch):
    passes = _spy_tryon(monkeypatch)

    def last_row(**garment):
        r = client.post(f"{BASE}/tryon", json={
            "photo": _photo(), "upscale": False,
            "garments": [{"piece": "outerwear", "image": _garment(), **garment}]})
        assert r.status_code == 200, r.text
        assert _wait(r.json()["id"])["status"] == "complete"
        return int(np.where(passes[-1]["mask"].any(axis=1))[0].max())

    jacket = last_row()
    assert last_row(length="cropped") == last_row(length="hip length") == jacket
    assert jacket < last_row(length="thigh length") < last_row(length="Knee length")
    r = client.post(f"{BASE}/tryon", json={
        "photo": _photo(), "garments": [{"piece": "outerwear", "image": _garment(), "length": "to the moon"}]})
    assert r.status_code == 422 and "length" in r.json()["detail"]


def test_the_page_sends_the_length_of_the_design(env, open_page):
    """Of the design that is tried on, not of what the form says by then."""
    answers = """
    const cfg = %s;
    const picture = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';
    const sent = []; let pieces = [];
    const answer = (method, path, body) => {
      if (path.endsWith('/clothes_designer/config')) return cfg;
      if (path.endsWith('/design')) { pieces = body.pieces; return { id: 'd1' }; }
      if (path.endsWith('/tryon')) { sent.push(body.garments.map((g) => [g.piece, g.length])); return { id: 't1' }; }
      if (path.endsWith('/d1')) return { status: 'complete', result: { pieces: pieces.map((p) => ({
        ...p, name: p.piece, description: 'a ' + p.piece, variants: [{ data_url: picture, filename: 'a.png' }] })) } };
      if (path.endsWith('/t1')) return { status: 'error', error: 'enough' };
      return {};
    };
    """ % json.dumps(client.get(f"{BASE}/config").json())
    assert open_page("pages/atelier.html", """
        document.querySelector('.hub-card[data-module=clothes_designer]').click();
        await until(() => document.querySelector('#cd-piece-top'), 'the pieces');
        const changed = (el) => el.dispatchEvent(new Event('change', { bubbles: true }));
        const choose = (el, value) => { el.value = value; changed(el); };
        const length = () => document.querySelector('#cd-piece-outerwear [data-option=length]');
        byId('cd-outerwear').checked = true; changed(byId('cd-outerwear'));
        const files = new DataTransfer();
        files.items.add(new File(['x'], 'me.png', { type: 'image/png' }));
        byId('cd-photo').files = files.files; changed(byId('cd-photo'));
        choose(length(), 'knee length');
        byId('cd-design-btn').click();
        await until(() => shown(byId('cd-tryon-btn')), 'the designs');
        choose(length(), 'cropped');
        byId('cd-tryon-btn').click();
        await until(() => sent.length, 'the try-on');
        return sent[0];
    """, answers=answers) == [["top", "hip length"], ["bottom", "full length"], ["outerwear", "knee length"]]


def test_tryon_keeps_each_garments_shape(env, monkeypatch):
    """KI-208, through the recipe that Image Studio's Try-On uses too."""
    garments = []
    real = comfy_driver.run_workflow

    def spy(workflow, params=None, **kwargs):
        if kwargs.get("workflow_name") == "clothes_tryon":
            with Image.open(kwargs["input_images"]["title:Garment Image"]) as image:
                garments.append(np.asarray(image.convert("RGB")).astype(int))
        return real(workflow, params, **kwargs)

    monkeypatch.setattr(comfy_driver, "run_workflow", spy)
    done = _wait(client.post(f"{BASE}/tryon", json={
        "photo": _photo(240, 480), "upscale": False,
        "garments": [{"piece": "top", "image": _photo(300, 300, (200, 200, 200))},
                     {"piece": "bottom", "image": _photo(200, 400, (200, 200, 200))}],
    }).json()["id"])
    assert done["status"] == "complete", done
    bottom, top = garments
    assert (bottom == 200).all()  # the person's shape already: no white
    rows = (top[:, 0] == 255).all(1)
    assert rows[:120].all() and rows[-120:].all() and not rows[121:-121].any()


def _phone_photo(w, h) -> str:
    """Shown `w` x `h` with a red upper half; stored on its side with a note to turn it."""
    image = Image.new("RGB", (h, w), "blue")
    image.paste("red", (0, 0, h // 2, w))
    exif = image.getexif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    image.save(buf, "JPEG", exif=exif.tobytes())
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def test_a_phone_photo_taken_upright_is_tried_on_upright(env, monkeypatch):
    """KI-209: the person went into the recipe lying on their side."""
    people = []
    real = image_service.run_tryon_pass

    def spy(person, garment, mask, **kwargs):
        with Image.open(person) as image:
            people.append(image.convert("RGB"))
        return real(person, garment, mask, **kwargs)

    monkeypatch.setattr(image_service, "run_tryon_pass", spy)
    done = _wait(client.post(f"{BASE}/tryon", json={
        "photo": _phone_photo(240, 480), "garments": [{"piece": "top", "image": _garment()}],
        "upscale": False,
    }).json()["id"])
    assert done["status"] == "complete", done
    assert people[0].size == (240, 480)
    assert people[0].getpixel((120, 60))[0] > 200 and people[0].getpixel((120, 420))[2] > 200
    assert (done["result"]["width"], done["result"]["height"]) == (240, 480)


def test_an_upload_that_needs_no_turn_is_not_encoded_again():
    data, size = design_jobs.decode_image(_photo(30, 60))
    assert size == (30, 60) and data == base64.b64decode(_photo(30, 60).split(",", 1)[1])


@pytest.mark.parametrize("body", [
    {"garments": []},
    {"garments": [{"piece": "cape", "image": "x"}]},
    {"garments": [{"piece": "dress", "image": "x"}, {"piece": "top", "image": "x"}]},
    {"garments": [{"piece": "top", "image": "x"}, {"piece": "top", "image": "x"}]},
    {"garments": [{"piece": "top", "image": "data:image/png;base64,AAAA"}]},
])
def test_tryon_rejects_bad_requests(env, body):
    payload = {"photo": _photo(), **body}
    assert client.post(f"{BASE}/tryon", json=payload).status_code == 422


def test_tryon_failure_is_readable(env, monkeypatch):
    def boom(*args, **kwargs):
        raise comfy_driver.ComfyExecutionError("out of memory")

    monkeypatch.setattr(image_service, "run_tryon_pass", boom)
    done = _wait(client.post(f"{BASE}/tryon", json={
        "photo": _photo(), "garments": [{"piece": "top", "image": _garment()}], "upscale": False,
    }).json()["id"])
    assert done["status"] == "error"
    assert "out of memory" in done["error"]


def test_the_page_says_that_a_dress_length_is_approximate(env, open_page):
    """KI-275 (the owner's answer CH): one sentence at the try-on, only when a dress is designed."""
    answers = """
    const cfg = %s;
    const picture = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';
    let pieces = [];
    const answer = (method, path, body) => {
      if (path.endsWith('/clothes_designer/config')) return cfg;
      if (path.endsWith('/design')) { pieces = body.pieces; return { id: 'd1' }; }
      if (path.endsWith('/d1')) return { status: 'complete', result: { pieces: pieces.map((p) => ({
        ...p, name: p.piece, description: 'a ' + p.piece, variants: [{ data_url: picture, filename: 'a.png' }] })) } };
      return {};
    };
    """ % json.dumps(client.get(f"{BASE}/config").json())
    seen = open_page("pages/atelier.html", """
        document.querySelector('.hub-card[data-module=clothes_designer]').click();
        await until(() => document.querySelector('#cd-piece-top'), 'the pieces');
        const changed = (el) => el.dispatchEvent(new Event('change', { bubbles: true }));
        const files = new DataTransfer();
        files.items.add(new File(['x'], 'me.png', { type: 'image/png' }));
        byId('cd-photo').files = files.files; changed(byId('cd-photo'));
        const design = async (outfit) => {
          byId('cd-outfit').value = outfit; changed(byId('cd-outfit'));
          byId('cd-design-btn').click();
          await until(() => shown(byId('cd-tryon-btn')) && document.querySelector(`#cd-designs`).textContent.includes(outfit === 'dress' ? 'a dress' : 'a top'), 'the designs');
          return shown(byId('cd-length-note'));
        };
        const separates = await design('separates');
        const dress = await design('dress');
        return { separates, dress, text: byId('cd-length-note').textContent.replace(/\\s+/g, ' ') };
    """, answers=answers)
    assert seen["separates"] is False and seen["dress"] is True
    assert "length on the photo is approximate" in seen["text"] and "“maxi”" in seen["text"]


def test_page_has_the_clothes_designer_view():
    root = Path(__file__).resolve().parent.parent / "frontend"
    page = (root / "pages" / "atelier.html").read_text(encoding="utf-8")
    for needle in ('data-module="clothes_designer"', 'id="view-clothes_designer"', 'id="cd-photo"',
                   'id="cd-analyze-btn"', 'id="cd-design-btn"', 'id="cd-tryon-btn"',
                   "/js/atelier_clothes_designer.js"):
        assert needle in page
    js = (root / "js" / "atelier_clothes_designer.js").read_text(encoding="utf-8")
    assert "/api/atelier/clothes_designer" in js
