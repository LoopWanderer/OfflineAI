"""Every letter of an invitation's wording prints (KI-203, owner question R)."""

import io
import unicodedata

import pytest
from PIL import Image

from backend import config, model_manager
from backend.products.atelier.brand_designer import fonts as system_fonts
from backend.products.atelier.wedding import invitations as inv
from backend.products.atelier.wedding import lettering


def _card(**wording) -> bytes:
    """The finished card, on a plain background."""
    blank = io.BytesIO()
    Image.new("RGB", (config.WEDDING_INVITE_WIDTH, config.WEDDING_INVITE_HEIGHT), "white").save(blank, format="PNG")
    fields = inv.InvitationFields(**{"couple_names": "Ann & Bo", "headline": "", "message": "", **wording})
    png = inv.compose_overlay(blank.getvalue(), fields.normalized(), inv.resolve_style("classic"))
    with Image.open(io.BytesIO(png)) as card:
        return card.convert("RGB").tobytes()


@pytest.fixture()
def only_our_fonts(monkeypatch):
    """A computer without any font of its own."""
    monkeypatch.setattr(system_fonts, "find_file", lambda name: None, raising=False)


@pytest.mark.parametrize("field", ["couple_names", "venue"])
@pytest.mark.parametrize("one, other", [("é", "ñ"), ("ü", "ß"), ("–", "—"), ("ж", "ю"), ("γ", "δ"), ("ł", "ő")])
def test_letters_outside_plain_english_are_printed_not_boxed(only_our_fonts, field, one, other):
    """A letter the font lacks prints as a box, so two of them looked the same."""
    assert _card(**{field: f"A{one}"}) != _card(**{field: f"A{other}"})


@pytest.mark.parametrize("one, other", [("我們", "結婚"), ("さく", "らん"), ("민준", "서연")])
def test_chinese_japanese_and_korean_are_printed(one, other):
    if inv._lettering("body", 30, "ja").missing(one + other):
        pytest.skip("no Chinese, Japanese and Korean font on this computer (see wedding/fonts/README.md)")
    assert _card(couple_names=one) != _card(couple_names=other)


def test_the_two_small_fonts_come_with_the_app_and_their_licences():
    for name in (config.WEDDING_INVITE_TITLE_FONT, config.WEDDING_INVITE_BODY_FONT):
        assert (lettering.FONTS_DIR / name).is_file()
        licence = lettering.FONTS_DIR / (name.split("-")[0] + "-OFL.txt")
        assert "SIL Open Font License" in licence.read_text(encoding="utf-8")


def test_names_are_set_in_the_script_and_the_rest_in_the_serif(only_our_fonts):
    def files(role, text):
        return [face.path.name for _part, face in inv._lettering(role, 30, "zh-hans").runs(text)]

    assert files("title", "José & Zoë") == ["GreatVibes-Regular.ttf"]
    assert files("body", "Peñón Café, Straße 12 – Köln") == ["EBGaramond-Regular.ttf"]
    # A Greek word stays in one font, though the script has a few of its letters.
    runs = inv._lettering("title", 30, "zh-hans").runs("Παππάς & Ann")
    assert [(part.strip(), face.path.name) for part, face in runs] == [
        ("Παππάς", "EBGaramond-Regular.ttf"), ("& Ann", "GreatVibes-Regular.ttf")]


def test_an_accent_sent_apart_from_its_letter_is_printed_on_it(only_our_fonts):
    apart = unicodedata.normalize("NFD", "José & Zoë")
    assert apart != "José & Zoë"
    assert _card(couple_names=apart) == _card(couple_names="José & Zoë")
    assert lettering.tidy("\ufa19") == "\ufa19"  # a name's own form of a character stays


def test_a_letter_no_font_has_is_refused_before_the_picture_is_made(only_our_fonts):
    with pytest.raises(inv.InvitationError) as refused:
        inv.render_invitation(inv.InvitationFields("Ann 💍 Bo", venue="Le Café 🎉"), save_dir="/never/")
    assert "💍 🎉" in str(refused.value) and "leave them out" in str(refused.value)
    assert "é" not in str(refused.value)
    assert model_manager.get_manager().status()["loaded_models"] == []


def test_without_a_font_for_chinese_the_message_says_where_to_get_one(only_our_fonts, monkeypatch):
    monkeypatch.setattr(config, "WEDDING_INVITE_FALLBACK_FONTS", ())
    with pytest.raises(inv.InvitationError, match="Chinese, Japanese and Korean.*README"):
        _card(couple_names="美玲 & Bo")


def test_the_systems_fonts_step_in_when_ours_are_missing_or_broken(monkeypatch, tmp_path):
    ours = lettering.FONTS_DIR
    (tmp_path / config.WEDDING_INVITE_TITLE_FONT).write_bytes(b"not a font")
    monkeypatch.setattr(lettering, "FONTS_DIR", tmp_path)
    monkeypatch.setattr(system_fonts, "find_file",
                        lambda name: ours / "EBGaramond-Regular.ttf" if name == "DejaVuSerif.ttf" else None)
    faces = inv._lettering("title", 30, "zh-hans").faces
    assert [face.path for face in faces] == [ours / "EBGaramond-Regular.ttf", None]
    assert _card(couple_names="é") != _card(couple_names="ñ")


@pytest.mark.parametrize("text, language", [
    ("結婚式のご招待", "ja"), ("저희 결혼합니다", "ko"), ("我們結婚了", "zh-hant"), ("我们结婚了", "zh-hans"), ("Ann & Bo", "zh-hans"),
])
def test_shared_characters_are_printed_in_the_countrys_own_form(monkeypatch, tmp_path, text, language):
    assert lettering.writing(text) == language
    monkeypatch.setattr(lettering, "_sample", lambda face: True)
    monkeypatch.setattr(lettering, "_find", lambda name: tmp_path / name)
    noto, zenhei = lettering.faces(["NotoSerifCJK-Regular.ttc", "wqy-zenhei.ttc"], language)[:2]
    assert (noto.index, zenhei.index) == (["ja", "ko", "zh-hans", "zh-hant"].index(language), 0)


def test_a_chinese_name_is_not_cut_in_the_middle():
    names = "歐陽大文 & 司徒美玲"
    font = inv._lettering("title", 84, "zh-hant")
    assert font.width(names) > 614
    assert inv._wrap(names, font, 614, keep_words=True) == ["歐陽大文 &", "司徒美玲"]
    assert len(inv._wrap("歐陽" * 10, font, 614, keep_words=True)) > 1  # too wide for a line of its own


def test_the_space_next_to_a_stand_in_font_is_as_wide_as_that_fonts(only_our_fonts):
    """The script's space is narrow: "Δήμητρα &Ελένη"."""
    runs = inv._lettering("title", 84, "zh-hans").runs("Δήμητρα & Ελένη")
    assert [part for part, _face in runs] == ["Δήμητρα ", "&", " Ελένη"]
