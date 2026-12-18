"""Tests for Atelier -> Brand Designer (owner request, 2026-12-08).

Runs against the sandbox mocks. Real for real: the brief and concept
validation, the parse/validate/retry loop of the VLM author (with a stub
client), the logo prompt (colour names, no-text rule, monogram letter), the
whole Pillow kit (cut-out, lockups, icon, palette, card, mockup, sheet, zip,
font lookup), and the service: one engine at a time, session-scoped jobs.
Real VLM concept quality, real Flux marks and fonts on Windows are
docs/DEFERRED_VERIFICATION.md rows (DV-284..DV-286).
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend import comfy_driver, config, idle_policy, model_manager, resource_monitor, session
from backend.main import app
from backend.products.atelier import design_jobs
from backend.products.atelier.brand_designer import concept, fonts, kit, logos

client = TestClient(app)
BASE = "/api/atelier/brand_designer"
PALETTE = ["#2C5BE8", "#7FA7FF", "#FF6B4A", "#111827", "#F5F7FB"]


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


def _logo_png(bg=(255, 255, 255)) -> bytes:
    img = Image.new("RGB", (400, 400), bg)
    draw = ImageDraw.Draw(img)
    draw.ellipse([100, 100, 300, 300], fill=(44, 91, 232))
    draw.polygon([(200, 60), (290, 220), (110, 220)], fill=(255, 107, 74))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _data_url(data: bytes, mime="image/png") -> str:
    return f"data:{mime};base64," + base64.b64encode(data).decode()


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


def _good_concept(**overrides):
    body = {
        "name": "Brewly", "name_ideas": ["Brewly", "Dawnbean"],
        "taglines": ["Coffee for early birds"],
        "palette": [{"hex": h, "name": "x"} for h in PALETTE],
        "font": "classic_serif",
        "logo_ideas": [{"title": "Sunrise cup", "description": "A cup with a rising sun.",
                        "prompt": "a coffee cup with a rising sun inside"}],
        "voice": "Warm and plain.",
    }
    body.update(overrides)
    return body


# ===========================================================================
# Brief + concept
# ===========================================================================


def test_brief_requires_a_product_and_validates_style_and_moods():
    with pytest.raises(concept.BrandError):
        concept.BrandBrief(product="  ").normalized()
    with pytest.raises(concept.BrandError):
        concept.BrandBrief(product="coffee", style="hologram").normalized()
    with pytest.raises(concept.BrandError):
        concept.BrandBrief(product="coffee", moods=["sleepy"]).normalized()
    brief = concept.BrandBrief(product="coffee", moods=["Bold", "bold", "calm", "modern", "natural"]).normalized()
    assert brief.moods == ["bold", "calm", "modern"]


def test_mock_concept_is_valid_and_keeps_the_given_name():
    result = asyncio.run(concept.MockConceptAuthor().author(
        concept.BrandBrief(product="small-batch cold brew coffee", name="Brewly", moods=["premium"])))
    assert result["name"] == "Brewly"
    assert len(result["palette"]) == 5
    assert [c["role"] for c in result["palette"]] == list(config.BRAND_PALETTE_ROLES)
    assert result["font"] == "classic_serif"
    assert result["logo_ideas"] and all(i["prompt"] for i in result["logo_ideas"])


def test_mock_concept_suggests_names_when_none_given():
    result = asyncio.run(concept.MockConceptAuthor().author(concept.BrandBrief(product="dog shampoo")))
    assert result["name"] and len(result["name_ideas"]) == 3


def test_vlm_author_parses_a_fenced_reply_and_pins_the_name():
    reply = "Here you go:\n```json\n" + json.dumps(_good_concept(name="Other")) + "\n```"
    result = asyncio.run(concept.VLMConceptAuthor(StubClient([reply])).author(
        concept.BrandBrief(product="coffee", name="Brewly")))
    assert result["name"] == "Brewly"
    assert result["palette"][0]["hex"] == "#2C5BE8"
    assert result["font"] == "classic_serif"


def test_vlm_author_retries_with_the_errors_then_succeeds():
    bad = json.dumps(_good_concept(palette=[{"hex": "blue"}] + [{"hex": h} for h in PALETTE[1:]]))
    stub = StubClient([bad, "no json here", json.dumps(_good_concept())])
    result = asyncio.run(concept.VLMConceptAuthor(stub, max_retries=2).author(concept.BrandBrief(product="coffee")))
    assert result["name"] == "Brewly"
    assert len(stub.calls) == 3
    assert "palette[0]" in stub.calls[1][-1]["content"]


def test_the_last_attempt_is_a_fresh_one():
    """KI-245: shown its own reply, the model sent the same text three times."""
    bad = json.dumps(_good_concept(taglines=[]))
    stub = StubClient([bad, bad, json.dumps(_good_concept())])
    asyncio.run(concept.VLMConceptAuthor(stub, max_retries=2).author(concept.BrandBrief(product="coffee")))
    assert [len(call) for call in stub.calls] == [2, 4, 2]
    assert stub.calls[2] == stub.calls[0]


@pytest.mark.parametrize("written, colour", [
    ("#333", "#333333"), ("#1f6f5c", "#1F6F5C"), (" #ABC ", "#AABBCC"), ("1F6F5C", "#1F6F5C"),
    ("#1F6F5CFF", "#1F6F5C"), ("#12345", ""), ("charcoal", ""), ("", ""), (None, ""), (333, ""),
])
def test_a_colour_is_read_in_its_short_form_too(written, colour):
    assert concept.clean_hex(written) == colour


@pytest.mark.parametrize("name", ["brand_missing_comma", "brand_short_colour"])
def test_the_small_slips_of_the_real_model_end_no_concept(name):
    """KI-245: these two answers failed, three times each, in the hardware checks."""
    stub = StubClient([BROKEN[name]])
    result = asyncio.run(concept.VLMConceptAuthor(stub).author(concept.BrandBrief(product="data checks", name="Plumbline")))
    assert len(stub.calls) == 1
    assert len(result["palette"]) == 5 and all(re.fullmatch("#[0-9A-F]{6}", c["hex"]) for c in result["palette"])
    assert len(result["logo_ideas"]) == 3 and all(i["prompt"] for i in result["logo_ideas"])
    if name == "brand_short_colour":
        assert result["palette"][3]["hex"] == "#333333"


def test_vlm_author_gives_up():
    with pytest.raises(concept.ConceptError):
        asyncio.run(concept.VLMConceptAuthor(StubClient(["x", "y"]), max_retries=1).author(
            concept.BrandBrief(product="coffee")))


BROKEN = json.loads((Path(__file__).parent / "data" / "broken_model_answers.json").read_text(encoding="utf-8"))


def _real_concept():
    """A concept of the real model, from the hardware checks of 2026-12-16."""
    data = json.loads((Path(__file__).parent / "data" / "atelier_real_answers.json").read_text(encoding="utf-8"))
    return data["brand_concept"]


def test_a_logo_idea_without_a_prompt_is_drawn_from_its_description():
    """KI-221: 6 of 26 concepts failed because the model left the prompt out three times."""
    real = _real_concept()
    for idea in real["logo_ideas"]:
        del idea["prompt"]
    stub = StubClient([json.dumps(real)])
    result = asyncio.run(concept.VLMConceptAuthor(stub).author(concept.BrandBrief(product="cold brew coffee")))
    assert len(stub.calls) == 1
    assert [i["prompt"] for i in result["logo_ideas"]] == [
        "A crescent moon with a star above it", "A cup with a shadow of a leaf", "A coffee bean with a dew drop"]
    # The same for an idea that is only a sentence; one that says nothing is still refused.
    raw = _good_concept(logo_ideas=["A cup with a rising sun.", {"title": "Sun", "prompt": " ", "description": None}])
    concept.fill_logo_prompts(raw)
    assert raw["logo_ideas"][0]["prompt"] == "A cup with a rising sun"
    assert len(concept.validate_concept(raw)) == 1


def test_a_retry_shows_the_model_its_own_last_reply():
    bad = json.dumps(_good_concept(taglines=[]))
    stub = StubClient([bad, json.dumps(_good_concept())])
    asyncio.run(concept.VLMConceptAuthor(stub).author(concept.BrandBrief(product="coffee")))
    assert [m["role"] for m in stub.calls[1]] == ["system", "user", "assistant", "user"]
    assert stub.calls[1][2]["content"] == bad
    assert "taglines" in stub.calls[1][3]["content"]


def test_a_failed_concept_is_explained_in_plain_words():
    bad = json.dumps(_good_concept(logo_ideas=[{"title": "Sun"}]))
    with pytest.raises(concept.ConceptError) as failed:
        asyncio.run(concept.VLMConceptAuthor(StubClient([bad] * 3)).author(concept.BrandBrief(product="coffee")))
    assert str(failed.value) == concept.NO_CONCEPT
    assert not set("[]{}_'\"") & set(str(failed.value))


def test_unknown_font_falls_back_to_the_default():
    result = concept.normalize_concept(_good_concept(font="comic"), concept.BrandBrief(product="c").normalized())
    assert result["font"] == config.BRAND_DEFAULT_FONT


# ===========================================================================
# Logo prompt
# ===========================================================================


def test_logo_prompt_names_colours_and_forbids_text():
    prompt = logos.build_logo_prompt("a coffee cup with a rising sun", style="symbol",
                                     moods=["premium", "calm"], palette=PALETTE)
    assert "#" not in prompt
    assert "blue" in prompt and "coral" in prompt
    assert config.BRAND_LOGO_NO_TEXT in prompt
    assert "premium and calm" in prompt


def test_logo_prompt_asks_for_a_light_grey_background_not_white():
    # KI-102 (2026-12-10): on a plain white background FLUX softens some marks
    # (8-13 px edges on a pastel brief); the same brief and seed on light grey
    # came out crisp (~2.4 px) with a clean kit cut-out.
    prompt = logos.build_logo_prompt("a leaf and a sun", style="symbol", moods=["calm"], palette=PALETTE)
    assert "solid flat light grey background" in prompt
    # KI-253: in the request itself, since the negative one has no effect at CFG 1.0.
    assert "no glow, no shadow, no gradient background" in prompt
    assert "no light rays" not in prompt  # a sun and a lighthouse live from theirs
    assert "white background" not in prompt


@pytest.mark.parametrize("idea, drawn", [
    # DV-377: the glow became a frayed disc on a dark ground, the shadow a hard plate.
    ("three balanced smooth stones with a small glowing lamp on top, a soft shadow on the ground beneath",
     "three balanced smooth stones with a small lamp on top"),
    ("a dark, rounded shape with a small, illuminated dot inside", "a dark, rounded shape with a small dot inside"),
    ("a star above a glowing, warm window", "a star above a warm window"), ("a glowing orb", "an orb"),
    ("A lantern with a soft golden glow around the flame and a red ribbon", "A lantern and a red ribbon"),
    ("the warm glow of a lantern", "a lantern"), ("a firefly that glows softly in the dark", "a firefly"),
    ("a glowing lighthouse casting a beam of light over the sea", "a lighthouse casting a beam of light over the sea"),
    ("a sun with golden light rays and a soft glow", "a sun with golden light rays"), ("a lamp glowing softly", "a lamp"),
    ("a lamp glowing like a moon", "a lamp like a moon"),
    ("a glow-worm on a glowing leaf", "a glow-worm on a leaf"),
    ("a lighthouse shining its light over waves, with a soft shadow", "a lighthouse shining its light over waves"),
    ("a candle on a gradient background", "a candle"), ("a cup with a drop shadow", "a cup"),
])
def test_a_mark_is_drawn_without_light_effects(idea, drawn):
    """KI-253: what fades out into the background can't be cut out of it."""
    assert logos.without_light_effects(idea) == drawn
    prompt = logos.build_logo_prompt(idea, style="symbol", moods=[], palette=[])
    assert f"representing {drawn}, clean feel" in prompt


@pytest.mark.parametrize("idea", [
    "a glow-worm on a leaf", "a glow worm", "two glowworms", "a lighthouse casting a beam of light over the sea",
    "a lighthouse shining its light over waves", "a lighthouse shining light from a tower", "a star shining the way",
    "a beam of golden light from a lighthouse", "a sun with golden light rays and a wheat ear", "a sunbeam", "a shadow puppet of a fox", "the shadow of a bird on a wall", "a light bulb with a leaf inside",
    "a bottle of sparkling water", "a rising sun with rays", "a flame in a soft gradient", "a glow", "a mountain, a lake",
    "Northern lights over a pine", "a balance beam", "ein leuchtender Stern",
])
def test_an_idea_without_such_an_effect_stays_as_it_is(idea):
    assert logos.without_light_effects(idea) == idea


def test_monogram_prompt_uses_the_initial_and_allows_a_letter():
    prompt = logos.build_logo_prompt("coffee", style="monogram", moods=[], palette=[], name="brewly")
    assert "letter B" in prompt
    assert config.BRAND_LOGO_NO_TEXT not in prompt


def test_logo_prompt_rejects_an_empty_idea_and_an_unknown_style():
    with pytest.raises(concept.BrandError):
        logos.build_logo_prompt("  ", style="symbol", moods=[], palette=[])
    with pytest.raises(concept.BrandError):
        logos.build_logo_prompt("cup", style="neon", moods=[], palette=[])


def test_logo_params_batch_and_size():
    params = logos.logo_params("p", seed=7, count=3)
    assert params["title:Empty Latent"] == {"width": config.BRAND_LOGO_SIZE, "height": config.BRAND_LOGO_SIZE,
                                            "batch_size": 3}
    assert logos.clamp_count(9) == config.BRAND_LOGO_MAX_CANDIDATES
    assert logos.T2I_WORKFLOW.is_file()


# ===========================================================================
# Kit (Pillow, real)
# ===========================================================================


def test_extract_mark_removes_a_plain_background_and_trims():
    with Image.open(io.BytesIO(_logo_png())) as img:
        mark = kit.extract_mark(img)
    alpha = np.asarray(mark)[..., 3]
    assert mark.mode == "RGBA"
    assert alpha[0, 0] == 0 and alpha.max() == 255
    assert mark.width < 400 and mark.height < 400


def test_extract_mark_on_a_coloured_background():
    with Image.open(io.BytesIO(_logo_png(bg=(240, 230, 200)))) as img:
        mark = kit.extract_mark(img)
    assert np.asarray(mark)[..., 3][0, 0] == 0


def test_extract_mark_ignores_a_faint_background_gradient():
    # KI-102: FLUX sometimes paints a tinted background with a faint gradient
    # (~20 levels at one edge on a real grey mark). Trimming at any visible alpha
    # stretched the box to the whole frame and left the mark tiny in the kit;
    # the trim now keeps only clearly opaque pixels (+ a small margin).
    size, bg = 512, np.array([235, 231, 216], dtype=np.float32)
    arr = np.tile(bg, (size, size, 1))
    ramp = np.clip(1.0 - np.arange(size) / 60.0, 0.0, 1.0) * 21.0   # left edge, fading over 60 px
    arr -= ramp[None, :, None]
    img = Image.fromarray(arr.clip(0, 255).astype(np.uint8), "RGB")
    ImageDraw.Draw(img).ellipse((206, 206, 306, 306), fill=(90, 120, 70))   # a 100 px disc
    mark = kit.extract_mark(img)
    pad = max(2, int(0.04 * 105))
    assert mark.width <= 100 + 2 * config.BRAND_MARK_TRIM_MARGIN_PX + 2 * pad + 2
    assert mark.height <= 100 + 2 * config.BRAND_MARK_TRIM_MARGIN_PX + 2 * pad + 2
    alpha = np.asarray(mark)[..., 3]
    assert alpha.max() == 255 and alpha[0, 0] == 0


def test_extract_mark_keeps_a_soft_edge_inside_the_trim_margin():
    # The trim threshold is above the faintest edge pixels, so the margin must
    # keep an anti-aliased edge whole: nothing at the trimmed edge is cut off.
    img = Image.new("RGB", (256, 256), (255, 255, 255))
    ImageDraw.Draw(img).ellipse((78, 78, 178, 178), fill=(40, 60, 120))
    from PIL import ImageFilter
    img = img.filter(ImageFilter.GaussianBlur(1.5))
    mark = kit.extract_mark(img)
    alpha = np.asarray(mark)[..., 3]
    pad = max(2, int(0.04 * max(mark.size)))
    # the padding ring and the margin's outer pixel are fully transparent...
    assert alpha[:pad + 1].max() <= 8 and alpha[-pad - 1:].max() <= 8
    assert alpha[:, :pad + 1].max() <= 8 and alpha[:, -pad - 1:].max() <= 8
    # ...and the soft edge itself (partly transparent pixels) survived the trim
    assert ((alpha > 8) & (alpha < 247)).sum() > 100


_GREY = (232, 232, 232)  # about what the logo prompt's light grey comes out as


def _made_up_mark(draw, *, bg=_GREY, blur=0.8, noise=0.7, size=256):
    """A mark drawn at 4x and scaled down, then blurred and roughened a little, as
    FLUX draws one. `draw(d, s)` draws on a 256 px canvas scaled by `s`."""
    from PIL import ImageFilter

    img = Image.new("RGB", (size * 4, size * 4), bg)
    draw(ImageDraw.Draw(img), 4 * size / 256)
    img = img.resize((size, size), Image.LANCZOS).filter(ImageFilter.GaussianBlur(blur))
    arr = np.asarray(img, np.float32)
    arr = arr + np.random.default_rng(1).normal(0, noise, arr.shape)
    return Image.fromarray(arr.clip(0, 255).round().astype(np.uint8), "RGB")


def _box(s, *values):
    return [v * s for v in values]


def _cut(draw, **kwargs):
    """The mark cut out, back at its place on the canvas: (alpha, rgb)."""
    img = _made_up_mark(draw, **kwargs)
    return kit._cut_out(np.asarray(img, np.float32))


_PALE_FILLS = {
    "cream on grey": (250, 240, 214),
    "mint on grey": (215, 240, 215),
    "almost the background": (245, 238, 225),
    "white on grey": (252, 252, 252),
}


@pytest.mark.parametrize("fill", _PALE_FILLS.values(), ids=_PALE_FILLS)
def test_a_pale_fill_stays_solid(fill):
    # KI-097: pixels were keyed on their colour alone, so a fill near the
    # background's colour turned part transparent and dark showed through it.
    def draw(d, s):
        d.ellipse(_box(s, 40, 40, 216, 216), fill=fill)
        d.rectangle(_box(s, 110, 110, 146, 146), fill=(30, 90, 60))

    alpha, rgb = _cut(draw)
    ys, xs = np.mgrid[0:256, 0:256]
    radius = np.hypot(xs - 128, ys - 128)
    assert alpha[radius < 84].min() == 1.0
    assert alpha[radius > 92].max() < 0.1
    on_dark = rgb * alpha[..., None] + 20 * (1 - alpha[..., None])
    assert np.abs(on_dark[(radius < 84) & (ys < 100)] - np.array(fill)).max() < 6


def test_a_pale_fill_inside_a_thin_outline_stays_solid():
    def draw(d, s):
        d.ellipse(_box(s, 40, 40, 216, 216), fill=(245, 238, 225), outline=(30, 30, 40), width=int(2 * s))

    alpha, _ = _cut(draw, blur=0.5)
    ys, xs = np.mgrid[0:256, 0:256]
    assert alpha[np.hypot(xs - 128, ys - 128) < 85].min() == 1.0


def test_a_strong_marks_edge_is_soft_and_has_no_light_halo():
    def draw(d, s):
        d.ellipse(_box(s, 40, 40, 216, 216), fill=(40, 60, 120))

    alpha, rgb = _cut(draw)
    edge = (alpha > 0.1) & (alpha < 0.9)
    assert edge.sum() > 300
    # On black the edge only ever gets darker than the mark, never lighter.
    on_black = rgb * alpha[..., None]
    assert on_black[..., 0].max() < 40 + 20 and on_black[..., 1].max() < 60 + 20
    # About the right amount of it: the disc's own area.
    assert alpha.sum() == pytest.approx(np.pi * 88 ** 2, rel=0.01)


def test_only_background_that_reaches_the_border_is_removed():
    # The owner's rule for KI-097: what the mark encloses stays as it was drawn.
    def draw(d, s):
        d.ellipse(_box(s, 40, 40, 216, 216), outline=(200, 60, 60), width=int(20 * s))

    alpha, rgb = _cut(draw)
    assert alpha[128, 128] == 1.0 and np.abs(rgb[128, 128] - 232).max() < 6
    assert alpha[5, 5] == 0.0


def test_a_tinted_border_gradient_goes_but_a_separate_pale_dot_stays():
    def draw(d, s):
        d.rectangle(_box(s, 100, 60, 180, 200), fill=(90, 120, 70))
        d.ellipse(_box(s, 196, 100, 226, 130), fill=(250, 240, 214))

    img = np.asarray(_made_up_mark(draw), np.float32).copy()
    img -= (np.clip(1.0 - np.arange(256) / 60.0, 0.0, 1.0) * 21.0)[None, :, None]
    alpha, _ = kit._cut_out(img)
    assert alpha[:, :90].max() < 0.1
    assert alpha[115, 211] == 1.0 and alpha[130, 140] == 1.0


# KI-233: an image model leaves a light rim around a strong shape, and specks in it.


def _on_dark(alpha, rgb, dark=20.0):
    return rgb * alpha[..., None] + dark * (1 - alpha[..., None])


def _with_rim(draw, *, rim=20.0, start=3.0, stop=7.0, broken=True, size=512):
    """A mark with a light rim between `start` and `stop` pixels from its edge, torn
    here and there, as on the real marks."""
    import cv2

    arr = np.asarray(_made_up_mark(draw, size=size, blur=0.8), np.float32).copy()
    strong = np.abs(arr - 232).max(axis=2) > 40
    away = cv2.distanceTransform((~strong).astype(np.uint8), cv2.DIST_L2, 5)
    ring = (away > start) & (away < stop)
    if broken:
        ring &= cv2.resize(np.random.default_rng(3).random((size // 8, size // 8)).astype(np.float32),
                           (size, size)) > 0.45
    arr[ring] += rim
    return arr.clip(0, 255), away


@pytest.mark.parametrize("colour", [(40, 60, 120), (240, 180, 60), (200, 60, 60)],
                         ids=["navy", "yellow", "red"])
@pytest.mark.parametrize("broken", [True, False], ids=["torn", "whole"])
def test_the_light_rim_around_a_strong_shape_goes(colour, broken):
    def draw(d, s):
        d.ellipse(_box(s, 50, 50, 206, 206), fill=colour)

    arr, away = _with_rim(draw, broken=broken)
    alpha, rgb = kit._cut_out(arr)
    on_dark = _on_dark(alpha, rgb)
    assert alpha[away > 2.5].max() < 0.1
    # Nothing on the dark ground is lighter than the mark itself.
    assert (on_dark - np.maximum(np.array(colour), 20)).max() < 20
    assert alpha[256, 256] == 1.0


def test_a_rim_does_not_take_a_pale_fill_beside_a_strong_one_with_it():
    # The mushroom mark: a white half beside a red one, both on the background.
    def draw(d, s):
        d.rectangle(_box(s, 60, 90, 128, 170), fill=(228, 60, 48))
        d.rectangle(_box(s, 128, 90, 196, 170), fill=(252, 252, 248))

    arr, _ = _with_rim(draw)
    alpha, rgb = kit._cut_out(arr)
    assert alpha[190:330, 130:382].min() == 1.0
    assert np.abs(rgb[200:320, 280:380] - np.array((252, 252, 248))).max() < 6


def test_loose_specks_go_but_a_small_strong_dot_stays():
    def draw(d, s):
        d.rectangle(_box(s, 60, 60, 160, 200), fill=(30, 90, 60))
        d.ellipse(_box(s, 190, 100, 200, 110), fill=(220, 40, 30))

    arr = np.asarray(_made_up_mark(draw, size=512), np.float32).copy()
    arr[60:66, 400:408] = 252        # a light speck away from everything
    arr[300:303, 420:423] = (150, 150, 150)
    alpha, _ = kit._cut_out(arr)
    assert alpha[50:80, 390:420].max() == 0.0 and alpha[290:310, 410:430].max() == 0.0
    assert alpha[210, 390] == 1.0


def test_an_edge_pixel_has_the_marks_own_colour():
    # The old soft edge kept a bit of the background in it: a thin light line on dark.
    def draw(d, s):
        d.ellipse(_box(s, 40, 40, 216, 216), fill=(40, 60, 120))

    alpha, rgb = _cut(draw, size=512)
    soft = (alpha > 0.05) & (alpha < 0.95)
    assert soft.sum() > 600
    assert np.abs(rgb[soft] - np.array((40, 60, 120))).max() < 12


def test_a_soft_shadow_stays_a_soft_shadow():
    def draw(d, s):
        d.ellipse(_box(s, 70, 40, 186, 156), fill=(250, 180, 50))

    arr = np.asarray(_made_up_mark(draw, size=512), np.float32).copy()
    ys, xs = np.mgrid[0:512, 0:512]
    arr -= (60 * np.exp(-((xs - 256) / 90) ** 2 - ((ys - 350) / 14) ** 2))[..., None]
    alpha, rgb = kit._cut_out(arr.clip(0, 255))
    shadow = (slice(335, 366), slice(180, 332))
    assert 0.1 < alpha[350, 256] < 0.4
    assert (_on_dark(alpha, rgb)[shadow] <= 24).all()                 # no light patch on dark
    assert np.abs(_on_dark(alpha, rgb, 232.0)[shadow] - arr[shadow]).max() < 12  # as drawn on light
    assert alpha[100:280, 256].min() == 1.0


def test_a_pale_fill_with_a_gradient_is_not_taken_for_a_shadow():
    def draw(d, s):
        d.rounded_rectangle(_box(s, 50, 50, 206, 206), radius=20 * s, fill=(250, 240, 214))

    arr = np.asarray(_made_up_mark(draw, size=512), np.float32).copy()
    ys, _ = np.mgrid[0:512, 0:512]
    inside = np.abs(arr - 232).max(axis=2) > 9
    arr[inside] -= ((ys[inside] - 100) * np.float32(0.12))[:, None] * np.array((0.1, 0.4, 1.0), np.float32)
    alpha, _ = kit._cut_out(arr.clip(0, 255))
    assert alpha[110:402, 130:382].min() == 1.0


# -- a light tile for a mark with a glow (KI-253) -----------------------------


def _lamp(glow=0.0, shadow=0.0, size=512):
    """A dark lamp with a flame: `glow` levels of yellow light around the flame and a
    `shadow` below it, both fading out with no edge."""
    def draw(d, s):
        d.rounded_rectangle(_box(s, 92, 120, 164, 190), radius=12 * s, fill=(60, 66, 50))
        d.ellipse(_box(s, 112, 78, 144, 122), fill=(245, 170, 40))

    arr = np.asarray(_made_up_mark(draw, size=size), np.float32).copy()
    ys, xs = np.mgrid[0:size, 0:size] * (256 / size)
    plain = np.abs(arr - 232).max(axis=2) < 6
    light = glow * np.exp(-(((xs - 128) ** 2 + (ys - 100) ** 2) / 45 ** 2))
    dark = shadow * np.exp(-((xs - 128) / 70) ** 2 - ((ys - 194) / 11) ** 2)
    arr += np.where(plain, light - dark, 0.0)[..., None] * np.array((0.3, 0.2, -1.0) if glow else (1, 1, 1), np.float32)
    return Image.fromarray(arr.clip(0, 255).round().astype(np.uint8), "RGB")


def _kit_files(logo, photo=None, **spec):
    buf = io.BytesIO()
    logo.save(buf, "PNG")
    fields = {"name": "Brewly", "palette": [{"hex": h} for h in ("#1F3A34", "#8A6F45", "#F2C14E", "#1B1F2A", "#F7F4EC")]}
    result = kit.build_kit(buf.getvalue(), kit.KitSpec(**{**fields, **spec}), photo)
    return {f.name: Image.open(io.BytesIO(f.data)) for f in result.files if not f.name.endswith("json")}, result


def test_a_mark_with_a_glow_gets_a_tile_and_the_same_mark_without_does_not():
    assert kit.take_mark(_lamp(glow=40)).drawing is not None
    assert kit.take_mark(_lamp()).drawing is None


@pytest.mark.parametrize("fill", _PALE_FILLS.values(), ids=_PALE_FILLS)
def test_a_pale_fill_gets_no_tile(fill):
    def draw(d, s):
        d.ellipse(_box(s, 40, 40, 216, 216), fill=fill)
        d.ellipse(_box(s, 100, 100, 156, 156), fill=(40, 60, 120))

    assert kit.take_mark(_made_up_mark(draw, size=512)).drawing is None


def test_a_shadow_that_is_cut_out_well_gets_no_tile():
    # What `_shadows` makes see-through leaves nothing light on dark.
    def draw(d, s):
        d.ellipse(_box(s, 70, 40, 186, 156), fill=(250, 180, 50))

    arr = np.asarray(_made_up_mark(draw, size=512), np.float32).copy()
    ys, xs = np.mgrid[0:512, 0:512]
    arr -= (60 * np.exp(-((xs - 256) / 90) ** 2 - ((ys - 350) / 14) ** 2))[..., None]
    assert kit.take_mark(Image.fromarray(arr.clip(0, 255).astype(np.uint8), "RGB")).drawing is None


def test_an_upload_with_its_own_transparency_gets_no_tile():
    logo = _lamp(glow=40).convert("RGBA")
    logo.putalpha(Image.radial_gradient("L").resize(logo.size).point(lambda v: 255 - v))
    assert kit.take_mark(logo).drawing is None


def test_on_dark_the_glowing_mark_stands_on_a_light_tile_with_a_clean_edge():
    files, result = _kit_files(_lamp(glow=40))
    light = np.array((232, 232, 232))

    icon = np.asarray(files["app_icon.png"].convert("RGBA"), np.float32)
    assert np.abs(icon[60:100, 300:700, :3] - light).max() < 12                 # the drawing's own background
    assert icon[0, 0, 3] == 0 and icon[512, 4, 3] == 255                         # round corners, up to the edge
    assert np.abs(np.diff(icon[512, 20:, :3], axis=0)[:250]).max() < 12          # the glow fades, no ragged step
    avatar = np.asarray(files["social_avatar.png"].convert("RGBA"), np.float32)
    assert avatar[5, 5, 3] == 0 and np.abs(avatar[60:90, 380:420, :3] - light).max() < 12

    # One light tile on the dark lockup: whatever row it is cut at, light begins and ends once.
    dark = np.asarray(files["logo_horizontal_dark.png"].convert("L"), np.float32)
    height = dark.shape[0]
    pad = int(dark.shape[1] / 1.36 * 0.18)
    for row in (height // 2 - 100, height // 2, height // 2 + 100):
        line = dark[row, pad - 20:pad + 60] > 120
        assert np.count_nonzero(np.diff(line.astype(int))) == 1
    assert any("light tile" in note for note in result.notes)


def test_only_the_transparent_files_are_without_the_tile(monkeypatch):
    with_tile, result = _kit_files(_lamp(glow=40), _photo((226, 222, 214)))
    assert any("transparent files" in note and "ragged" in note for note in result.notes)
    monkeypatch.setattr(kit, "_frays", lambda rgb, alpha: False)
    without, result = _kit_files(_lamp(glow=40), _photo((226, 222, 214)))
    changed = {name for name in without if with_tile[name].tobytes() != without[name].tobytes()}
    assert changed == {"logo_horizontal_dark.png", "logo_horizontal_light.png", "app_icon.png", "social_avatar.png",
                       "business_card.png", "brand_sheet.png", "product_mockup.jpg"}
    assert not any("tile" in note for note in result.notes)


def test_on_light_colours_the_glow_fades_into_its_tile():
    """DV-409: on light colours the glow was a grey disc with a frayed edge."""
    palette = [{"hex": h} for h in ("#F4E7C5", "#33475B", "#D1495B", "#14213D", "#FAFAF5")]
    files, _ = _kit_files(_lamp(glow=40), palette=palette)
    for name in ("app_icon.png", "social_avatar.png"):
        icon = np.asarray(files[name].convert("RGBA"), np.float32)
        assert np.abs(icon[icon.shape[0] // 12, icon.shape[1] // 2, :3] - 232).max() < 12, name
    card = np.asarray(files["business_card.png"].convert("RGB"), np.float32)
    left = card[282, 60:120]  # into the tile, at the height of the mark: one step, to the drawing's background
    assert np.abs(left[0] - (0xFA, 0xFA, 0xF5)).max() < 2 and np.abs(left[-1] - 232).max() < 12
    light = np.asarray(files["logo_horizontal_light.png"].convert("RGB"), np.float32)
    pad = int(light.shape[1] / 1.36 * 0.18)
    assert np.abs(light[light.shape[0] // 2, pad + 12] - 232).max() < 12


def _photo(ground, size=(1200, 900)):
    buf = io.BytesIO()
    Image.new("RGB", size, ground).save(buf, "PNG")
    return buf.getvalue()


@pytest.mark.parametrize("ground", [(40, 44, 52), (226, 222, 214)], ids=["dark", "light"])
def test_on_a_product_the_glowing_mark_stands_on_its_tile(ground):
    mock = np.asarray(_kit_files(_lamp(glow=40), _photo(ground), placement="top-left", logo_scale=0.6)[0]
                      ["product_mockup.jpg"].convert("RGB"), np.float32)
    corner = mock[900 // 20 + 40, 1200 // 20 + 6]  # on the tile's left edge, beside the mark
    assert np.abs(corner - 232).max() < 14


# -- the letters on a product photo (KI-215) ----------------------------------


@pytest.mark.parametrize("placement", ["center", "bottom-right"])
@pytest.mark.parametrize("ground,light", [((20, 22, 26), True), ((70, 60, 55), True), ((150, 140, 120), False),
                                          ((245, 245, 240), False)], ids=["black", "brown", "stone", "white"])
def test_the_name_on_a_product_can_be_read(ground, light, placement):
    mock = np.asarray(_kit_files(_lamp(), _photo(ground), placement=placement, logo_scale=0.6)[0]
                      ["product_mockup.jpg"].convert("RGB"), np.float32)
    # The name stands below the mark in the middle, and beside it in a corner.
    name = mock[560:, :] if placement == "center" else mock[:, 800:]
    ink = name.reshape(-1, 3)[np.argmax(np.abs(name - ground).max(axis=2))]
    assert kit.contrast(ink, ground) >= 3.0
    assert (kit.luminance(ink) > kit.luminance(ground)) == light


def test_the_photo_under_the_letters_decides_not_the_rest():
    half = Image.new("RGB", (1200, 900), (240, 240, 238))
    half.paste((24, 26, 30), (0, 560, 1200, 900))  # dark only where the name goes
    buf = io.BytesIO()
    half.save(buf, "PNG")
    mock = np.asarray(_kit_files(_lamp(), buf.getvalue(), logo_scale=0.6)[0]
                      ["product_mockup.jpg"].convert("RGB"), np.float32)
    assert mock[600:860, 300:900].max() > 220


def test_where_neither_ink_is_good_everywhere_the_better_one_is_taken():
    inks = [((20, 20, 20), (20, 20, 20)), ((250, 250, 250), (250, 250, 250))]
    under = Image.new("RGB", (100, 10), (235, 235, 235))
    under.paste((30, 30, 30), (0, 0, 60, 10))
    assert kit._share_readable(under, inks[0][0]) == pytest.approx(0.4)
    assert kit._share_readable(under, inks[1][0]) == pytest.approx(0.6)


def test_extract_mark_rejects_an_empty_image():
    with pytest.raises(concept.BrandError):
        kit.extract_mark(Image.new("RGB", (64, 64), (255, 255, 255)))


def test_build_kit_makes_every_file_and_a_zip():
    photo = io.BytesIO()
    Image.new("RGB", (800, 600), (150, 140, 120)).save(photo, "JPEG")
    spec = kit.KitSpec(name="Brewly", tagline="Coffee for early birds",
                       palette=[{"hex": h} for h in PALETTE], font="clean_sans", voice="Warm.",
                       placement="bottom-right")
    result = kit.build_kit(_logo_png(), spec, photo.getvalue())
    names = [f.name for f in result.files]
    for expected in ("logo_mark.png", "logo_horizontal.png", "logo_horizontal_light.png",
                     "logo_horizontal_dark.png", "logo_stacked.png", "app_icon.png", "social_avatar.png",
                     "palette.png", "business_card.png", "product_mockup.jpg", "brand_sheet.png", "brand.json"):
        assert expected in names
    with zipfile.ZipFile(io.BytesIO(result.zip_bytes)) as zf:
        assert sorted(zf.namelist()) == sorted(names)
        brand = json.loads(zf.read("brand.json"))
    assert brand["name"] == "Brewly" and brand["palette"][0]["role"] == "primary"
    card = Image.open(io.BytesIO(next(f.data for f in result.files if f.name == "business_card.png")))
    assert card.size == (1050, 600)
    assert result.zip_name == "brand_kit_Brewly.zip"


def test_kit_without_a_photo_has_no_mockup():
    spec = kit.KitSpec(name="Brewly", palette=[{"hex": h} for h in PALETTE[:3]])
    result = kit.build_kit(_logo_png(), spec)
    assert "product_mockup.jpg" not in [f.name for f in result.files]


def test_kit_spec_validation():
    with pytest.raises(concept.BrandError):
        kit.KitSpec(name="", palette=[{"hex": "#000000"}, {"hex": "#FFFFFF"}]).normalized()
    with pytest.raises(concept.BrandError):
        kit.KitSpec(name="X", palette=[{"hex": "red"}, {"hex": "#FFFFFF"}]).normalized()
    with pytest.raises(concept.BrandError):
        kit.KitSpec(name="X", palette=[{"hex": "#000000"}]).normalized()
    with pytest.raises(concept.BrandError):
        kit.KitSpec(name="X", palette=[{"hex": "#000000"}, {"hex": "#FFFFFF"}], placement="sideways").normalized()


def test_dark_mark_gets_a_light_tile_on_dark():
    dark_mark = Image.new("RGBA", (50, 50), (20, 20, 20, 255))
    tiled = kit.chip_if_needed(dark_mark, (17, 24, 39), (245, 245, 245))
    assert tiled.size != dark_mark.size
    light_mark = Image.new("RGBA", (50, 50), (250, 200, 50, 255))
    assert kit.chip_if_needed(light_mark, (17, 24, 39), (245, 245, 245)) is light_mark


def test_fonts_fall_back_to_the_built_in_font(monkeypatch, tmp_path):
    monkeypatch.setattr(fonts, "search_dirs", lambda: [tmp_path])
    fonts.clear_cache()
    try:
        font, source = fonts.load("clean_sans", "title", 40)
        assert source == fonts.BUILT_IN
        assert font.getbbox("Hello")[2] > 40  # a scalable font, not the tiny bitmap one
        result = kit.build_kit(_logo_png(), kit.KitSpec(name="Brewly", palette=[{"hex": h} for h in PALETTE]))
        assert any("built-in font" in n for n in result.notes)
    finally:
        fonts.clear_cache()


def test_a_bundled_font_wins(monkeypatch, tmp_path):
    system = next((p for p in fonts._index().values()), None)
    if system is None:
        pytest.skip("no font files on this machine")
    bundled = tmp_path / config.BRAND_FONTS["technical"]["title"][0]
    bundled.write_bytes(system.read_bytes())
    monkeypatch.setattr(fonts, "search_dirs", lambda: [tmp_path])
    fonts.clear_cache()
    try:
        assert fonts.report("technical")["title"] == bundled.name
    finally:
        fonts.clear_cache()


# ===========================================================================
# Service
# ===========================================================================


def test_config_lists_styles_moods_fonts_and_the_note(env):
    body = client.get(f"{BASE}/config").json()
    assert [s["id"] for s in body["logo_styles"]] == list(config.BRAND_LOGO_STYLES)
    assert body["moods"] == list(config.BRAND_MOODS)
    assert {f["id"] for f in body["fonts"]} == set(config.BRAND_FONTS)
    assert "can't spell" in body["note"]


def test_concept_job_loads_only_the_vlm(env):
    r = client.post(f"{BASE}/concept", json={"product": "cold brew coffee", "moods": ["premium"]})
    assert r.status_code == 200, r.text
    done = _wait(r.json()["id"])
    assert done["status"] == "complete", done
    assert done["result"]["concept"]["palette"]
    assert env.status()["loaded_models"] == [config.BRAND_VLM_KEY]
    assert env.status()["active_product"] == config.BRAND_PRODUCT_ID


def test_concept_rejects_a_bad_brief(env):
    assert client.post(f"{BASE}/concept", json={"product": ""}).status_code == 422
    assert client.post(f"{BASE}/concept", json={"product": "x", "moods": ["sleepy"]}).status_code == 422


def test_logos_job_swaps_the_vlm_for_flux_and_returns_candidates(env, monkeypatch):
    seen = {}
    real = comfy_driver.run_workflow

    def spy(path, params, **kwargs):
        seen["path"], seen["params"] = Path(path), params
        return real(path, params, **kwargs)

    monkeypatch.setattr(comfy_driver, "run_workflow", spy)
    first = _wait(client.post(f"{BASE}/concept", json={"product": "coffee"}).json()["id"])
    assert env.status()["loaded_models"] == [config.BRAND_VLM_KEY]  # the VLM is resident
    assert first["status"] == "complete"
    r = client.post(f"{BASE}/logos", json={"idea": "a cup with a rising sun", "palette": PALETTE[:3],
                                           "count": 3, "seed": 11})
    assert r.status_code == 200, r.text
    done = _wait(r.json()["id"])
    assert done["status"] == "complete", done
    assert len(done["result"]["candidates"]) == 3
    assert done["result"]["seed"] == 11
    assert seen["path"].name == "generate_t2i.json"
    assert seen["params"]["title:Empty Latent"]["batch_size"] == 3
    assert env.status()["loaded_models"] == [config.BRAND_IMAGE_KEY]


def test_logos_rejects_bad_input(env):
    assert client.post(f"{BASE}/logos", json={"idea": ""}).status_code == 422
    assert client.post(f"{BASE}/logos", json={"idea": "cup", "palette": ["blue"]}).status_code == 422
    assert client.post(f"{BASE}/logos", json={"idea": "cup", "style": "neon"}).status_code == 422


def test_kit_endpoint_returns_files_and_zip_without_loading_a_model(env):
    r = client.post(f"{BASE}/kit", json={
        "logo": _data_url(_logo_png()), "name": "Brewly", "tagline": "Coffee for early birds",
        "palette": [{"hex": h} for h in PALETTE], "font": "geometric",
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["zip"]["filename"] == "brand_kit_Brewly.zip"
    assert body["zip"]["data_url"].startswith("data:application/zip;base64,")
    assert {f["filename"] for f in body["files"]} >= {"logo_mark.png", "brand_sheet.png", "brand.json"}
    assert all(f["label"] for f in body["files"])
    assert env.status()["loaded_models"] == []


def test_the_product_photo_of_a_phone_held_upright_stays_upright(env):
    """KI-209: the mockup showed the product lying on its side."""
    stored = Image.new("RGB", (800, 400), "blue")  # shown 400x800
    exif = stored.getexif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    stored.save(buf, "JPEG", exif=exif.tobytes())
    r = client.post(f"{BASE}/kit", json={
        "logo": _data_url(_logo_png()), "name": "Brewly", "palette": [{"hex": h} for h in PALETTE],
        "product_photo": _data_url(buf.getvalue(), "image/jpeg"),
    })
    assert r.status_code == 200, r.text
    mockup = next(f for f in r.json()["files"] if f["filename"] == "product_mockup.jpg")
    with Image.open(io.BytesIO(base64.b64decode(mockup["data_url"].split(",", 1)[1]))) as image:
        assert image.height == 2 * image.width


def test_kit_endpoint_rejects_bad_input(env):
    good = {"logo": _data_url(_logo_png()), "name": "Brewly", "palette": [{"hex": h} for h in PALETTE]}
    assert client.post(f"{BASE}/kit", json={**good, "logo": "data:image/png;base64,AAAA"}).status_code == 422
    assert client.post(f"{BASE}/kit", json={**good, "name": " "}).status_code == 422
    assert client.post(f"{BASE}/kit", json={**good, "palette": [{"hex": "#12"}]}).status_code == 422


def test_unknown_job_is_404(env):
    assert client.get(f"{BASE}/job/brand-nope").status_code == 404


def test_leaving_the_module_unloads_and_wipes(env):
    done = _wait(client.post(f"{BASE}/concept", json={"product": "coffee"}).json()["id"])
    assert done["status"] == "complete"
    assert env.status()["loaded_models"] == [config.BRAND_VLM_KEY]
    r = client.post("/api/atelier/switch", json={"from_module": "brand_designer", "to_module": "wedding"})
    assert r.status_code == 200
    assert env.status()["loaded_models"] == []  # the idle policy's product_left unloads it
    assert client.get(f"{BASE}/job/{done['id']}").status_code == 404


def test_page_has_the_brand_designer_view():
    root = Path(__file__).resolve().parent.parent / "frontend"
    page = (root / "pages" / "atelier.html").read_text(encoding="utf-8")
    for needle in ('data-module="brand_designer"', 'id="view-brand_designer"', 'id="bd-concept-form"',
                   'id="bd-logos-btn"', 'id="bd-kit-btn"', "/js/atelier_brand_designer.js"):
        assert needle in page
    js = (root / "js" / "atelier_brand_designer.js").read_text(encoding="utf-8")
    assert "/api/atelier/brand_designer" in js


def test_a_tile_only_where_it_shows_the_mark_better():
    """KI-272 (DV-413, kit_shadow_4242_2): a pale grey mark on the cream card got a white tile."""
    pale = Image.new("RGBA", (50, 50), (189, 183, 162, 255))
    cream = (242, 239, 233)
    assert kit.chip_if_needed(pale, cream, (255, 255, 255)) is pale
    # A dark tile behind the same pale mark does show it better.
    assert kit.chip_if_needed(pale, cream, (24, 24, 28)).size != pale.size


def test_the_business_card_prints_at_its_size():
    """KI-273: 1050 x 600 px with 300 dpi in the file is 3.5 x 2 inches."""
    result = kit.build_kit(_logo_png(), kit.KitSpec(name="Brewly", tagline="Coffee for early birds",
                                                    palette=[{"hex": h} for h in PALETTE]))
    card = Image.open(io.BytesIO(next(f.data for f in result.files if f.name == "business_card.png")))
    assert card.size == (1050, 600) and tuple(round(v) for v in card.info["dpi"]) == (300, 300)
    assert not any("tagline" in note for note in result.notes)


def test_a_tagline_too_small_for_the_card_is_said():
    """KI-273: with the longest tagline the page takes (80 letters) it was about 3 pt high."""
    long = ("Hand-roasted single-origin coffee for early birds, night owls and everyone between")[:80]
    result = kit.build_kit(_logo_png(), kit.KitSpec(name="Brewly", tagline=long, palette=[{"hex": h} for h in PALETTE]))
    said = [note for note in result.notes if "tagline" in note]
    assert len(said) == 1 and "business card" in said[0] and "pt high" in said[0]
    size = float(said[0].split("only ")[1].split(" pt")[0])
    assert size < kit.CARD_MIN_TAGLINE_PT


def test_inter_from_google_fonts_is_found(monkeypatch, tmp_path):
    """KI-274: Google's download calls Inter's files Inter_18pt-Bold.ttf and Inter_18pt-Regular.ttf."""
    system = next((p for p in fonts._index().values()), None)
    if system is None:
        pytest.skip("no font files on this machine")
    for name in ("Inter_18pt-Bold.ttf", "Inter_18pt-Regular.ttf"):
        (tmp_path / "static").mkdir(exist_ok=True)
        (tmp_path / "static" / name).write_bytes(system.read_bytes())
    monkeypatch.setattr(fonts, "search_dirs", lambda: [tmp_path])
    fonts.clear_cache()
    try:
        report = fonts.report("clean_sans")
        assert (report["title"], report["body"]) == ("Inter_18pt-Bold.ttf", "Inter_18pt-Regular.ttf")
    finally:
        fonts.clear_cache()


def test_the_fonts_readme_says_they_are_read_at_start():
    readme = (fonts.FONTS_DIR / "README.md").read_text(encoding="utf-8")
    assert "Inter_18pt-Bold.ttf" in readme and "restart the app" in readme


LONG_TAGLINE = "Hand-roasted single-origin coffee for early birds, night owls and everyone between"[:80]


def _ink_rows(image, rgb):
    """The rows of `image` that hold the colour `rgb` (its first and last), for the name's height."""
    arr = np.asarray(image.convert("RGBA"), np.int16)
    rows = np.where((np.abs(arr[..., :3] - np.array(rgb)).sum(axis=2) < 30).any(axis=1) & (arr[..., 3] > 200).any(axis=1))[0]
    return int(rows.min()), int(rows.max())


def test_a_long_tagline_goes_on_two_lines_in_the_horizontal_logo():
    """KI-400, the owner's answer CK: 80 letters made the logo about three times as wide as the name."""
    mark = kit.take_mark(Image.open(io.BytesIO(_logo_png()))).art
    fu = kit.FontUse("clean_sans")
    name_ink, tag_ink = (20, 20, 20), (90, 90, 96)

    def lockup(tagline):
        spec = kit.KitSpec(name="Brewly", tagline=tagline, palette=[{"hex": h} for h in PALETTE]).normalized()
        return kit.lockup_horizontal(mark, spec, fu, name_ink, tag_ink)

    short, long = lockup("Coffee for early birds"), lockup(LONG_TAGLINE)
    assert short.info["tagline_lines"] == 1 and long.info["tagline_lines"] == 2
    assert short.size[1] == long.size[1] == 360
    assert long.width < 1.7 * short.width            # it was 2.7 times as wide
    # The name keeps its size: the same height of dark ink beside the mark.
    beside = kit.scale_to(mark, height=360).width + int(360 * 0.16)
    top_short, top_long = (_ink_rows(img.crop((beside, 0, img.width, img.height)), name_ink) for img in (short, long))
    assert top_short[1] - top_short[0] == top_long[1] - top_long[0]
    # A tagline as wide as the name stays on one line.
    assert lockup("Coffee for early birds and owls").info["tagline_lines"] == 1


def test_two_lines_split_where_the_longer_line_is_shortest():
    font = kit.FontUse("clean_sans").get("body", 64)
    first, second = kit.two_lines(font, LONG_TAGLINE)
    assert f"{first} {second}" == LONG_TAGLINE
    widths = [kit.text_size(font, line)[0] for line in (first, second)]
    assert max(widths) < 0.6 * kit.text_size(font, LONG_TAGLINE)[0]
    assert kit.two_lines(font, "Supercalifragilistic") == ["Supercalifragilistic"]


def test_the_kit_with_a_long_tagline_keeps_its_logos_narrow_and_its_card():
    """KI-400: the light and dark logos follow; the business card is set as before (KI-273's note)."""
    result = kit.build_kit(_logo_png(), kit.KitSpec(name="Brewly", tagline=LONG_TAGLINE, palette=[{"hex": h} for h in PALETTE]))
    files = {f.name: Image.open(io.BytesIO(f.data)) for f in result.files if f.name.endswith(".png")}
    short = kit.build_kit(_logo_png(), kit.KitSpec(name="Brewly", tagline="Coffee for early birds",
                                                   palette=[{"hex": h} for h in PALETTE]))
    short_files = {f.name: Image.open(io.BytesIO(f.data)) for f in short.files if f.name.endswith(".png")}
    for name in ("logo_horizontal.png", "logo_horizontal_light.png", "logo_horizontal_dark.png"):
        assert files[name].width < 1.7 * short_files[name].width, name
    assert files["business_card.png"].size == (1050, 600)
    assert any("On the business card the tagline" in note for note in result.notes)
    # The brand sheet's own line under the name was cut off at the sheet's edge.
    sheet = files["brand_sheet.png"].convert("RGB")
    head = np.asarray(sheet.crop((0, 0, sheet.width, 300)).convert("L")) < 200
    assert np.where(head.any(axis=0))[0].max() < sheet.width - 90
