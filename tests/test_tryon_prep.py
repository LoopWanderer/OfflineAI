"""Tests for the Try-On mask/densepose prep helper (Task 2.6).

`backend/products/image_studio/tryon_prep.py` -- the CatVTON-Flux agnostic-mask
builder. The MOCK path (a deterministic geometric clothing mask) runs for real
in the sandbox and is the try-on flow's mask source here; the REAL path (the
SCHP+DensePose `tryon_mask.json` recipe via the ComfyUI driver) is dispatched to
only when `component_mode("tryon_mask") == "real"` -- exercised here by
monkeypatching the driver so the dispatch, injection, and save logic are covered
without a GPU (the real recipe first runs in Phase 8).
"""

from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from backend import comfy_driver, config
from backend.products.image_studio import tryon_prep


def _write_person(path: Path, width: int = 100, height: int = 200) -> Path:
    Image.new("RGB", (width, height), "grey").save(path, format="PNG")
    return path


def _mask_size_and_white(path: Path):
    with Image.open(path) as img:
        grey = img.convert("L")
        size = grey.size
        pixels = list(grey.tobytes())
    white = sum(1 for px in pixels if px > 200)
    return size, white, len(pixels)


# ---------------------------------------------------------------------------
# Category / prompt helpers
# ---------------------------------------------------------------------------


def test_resolve_category_defaults_and_normalises():
    assert tryon_prep.resolve_category(None) == config.IMAGE_STUDIO_TRYON_DEFAULT_CATEGORY
    assert tryon_prep.resolve_category("") == config.IMAGE_STUDIO_TRYON_DEFAULT_CATEGORY
    assert tryon_prep.resolve_category("UPPER") == "upper"
    assert tryon_prep.resolve_category(" lower ") == "lower"


def test_resolve_category_rejects_unknown():
    with pytest.raises(tryon_prep.TryOnCategoryError):
        tryon_prep.resolve_category("hat")


def test_categories_are_the_configured_set():
    assert set(tryon_prep.categories()) == set(config.IMAGE_STUDIO_TRYON_CATEGORIES)


def test_garment_prompt_and_cloth_type_track_the_category():
    assert "upper-body garment" in tryon_prep.garment_prompt("upper")
    assert "outfit" in tryon_prep.garment_prompt("overall")
    assert tryon_prep.cloth_type("lower") == "lower"


@pytest.mark.parametrize("description, garment", [
    ("the red cotton shirt with a V-neck, long sleeves", "the red cotton shirt with a V-neck, long sleeves"),
    ("  A red and white\nstriped T-shirt. ", "the red and white striped T-shirt"),
    ("“navy jumper”", "the navy jumper"),
    ("wool coat {with} braces", "the wool coat {with} braces"),
    ("", "the upper-body garment"), (None, "the upper-body garment"), (" . ", "the upper-body garment"),
])
def test_the_description_is_what_the_person_wears(description, garment):
    """KI-248: the model was always told "the upper-body garment"."""
    assert tryon_prep.garment_prompt("upper", description) == config.IMAGE_STUDIO_TRYON_PROMPT_TEMPLATE.replace(
        "the {garment}", garment)


def test_a_long_description_ends_at_a_word():
    text = tryon_prep.garment_prompt("upper", "red " + "striped " * 80)
    assert len(text) < 400 and "stripe," not in text and "striped, natural fit" in text


# ---------------------------------------------------------------------------
# The MOCK geometric agnostic mask (the sandbox path)
# ---------------------------------------------------------------------------


def test_geometric_mask_matches_person_size_and_is_binary(tmp_path):
    person = _write_person(tmp_path / "person.png", 100, 200)
    mask = tryon_prep.build_agnostic_mask(person, category="upper", out_dir=tmp_path / "out")
    (size, white, total) = _mask_size_and_white(mask)
    assert size == (100, 200)  # lines up 1:1 with the person photo
    assert 0 < white < total   # a real clothing region, neither empty nor full
    # Binary: every pixel is (near) black or white, nothing in between.
    with Image.open(mask) as img:
        vals = set(img.convert("L").tobytes())
    assert all(v <= 8 or v >= 247 for v in vals), sorted(vals)[:8]


def test_geometric_mask_band_moves_down_for_lower_body(tmp_path):
    person = _write_person(tmp_path / "person.png", 80, 240)

    def centroid_row(category):
        mask = tryon_prep.build_agnostic_mask(
            person, category=category, out_dir=tmp_path / category
        )
        with Image.open(mask) as img:
            pixels = list(img.convert("L").tobytes())
        rows = [y for y in range(240) for x in range(80) if pixels[y * 80 + x] > 200]
        return sum(rows) / len(rows)

    assert centroid_row("upper") < centroid_row("overall") <= centroid_row("lower")


def test_build_agnostic_mask_creates_the_out_dir(tmp_path):
    person = _write_person(tmp_path / "person.png")
    out = tmp_path / "nested" / "mask_dir"
    mask = tryon_prep.build_agnostic_mask(person, category="upper", out_dir=out)
    assert mask.is_file()
    assert mask.parent == out


# ---------------------------------------------------------------------------
# The REAL dispatch (SCHP+DensePose recipe via the driver) -- monkeypatched
# ---------------------------------------------------------------------------


def test_real_path_runs_the_mask_recipe_with_the_cloth_type(tmp_path, monkeypatch):
    monkeypatch.setitem(config.COMPONENT_MODE, "tryon_mask", "real")
    person = _write_person(tmp_path / "person.png")

    captured = {}
    buf = io.BytesIO()
    Image.new("L", (100, 200), 255).save(buf, format="PNG")
    fake_png = buf.getvalue()

    def fake_run_workflow(workflow, params=None, *, input_images=None, **kwargs):
        captured["workflow"] = workflow
        captured["params"] = params
        captured["input_images"] = input_images
        return [comfy_driver.ComfyImage(filename="auto_mask.png", data=fake_png)]

    monkeypatch.setattr(tryon_prep.comfy_driver, "run_workflow", fake_run_workflow)
    mask = tryon_prep.build_agnostic_mask(person, category="lower", out_dir=tmp_path / "out")

    assert mask.is_file()
    assert mask.read_bytes() == fake_png
    # It ran the tryon_mask recipe, injected the cloth_type, and uploaded the person.
    assert Path(captured["workflow"]).name == "tryon_mask.json"
    assert captured["params"]["title:Cloth Type"]["cloth_type"] == "lower"
    assert "title:Person Image" in captured["input_images"]


def test_real_path_raises_when_the_recipe_returns_no_mask(tmp_path, monkeypatch):
    monkeypatch.setitem(config.COMPONENT_MODE, "tryon_mask", "real")
    person = _write_person(tmp_path / "person.png")
    monkeypatch.setattr(tryon_prep.comfy_driver, "run_workflow", lambda *a, **k: [])
    with pytest.raises(comfy_driver.ComfyError):
        tryon_prep.build_agnostic_mask(person, category="upper", out_dir=tmp_path / "out")


# ---------------------------------------------------------------------------
# The wording every designed garment is drawn with
# ---------------------------------------------------------------------------


def test_garments_are_drawn_on_light_grey_and_the_page_uses_the_same_words():
    """KI-223: on white many come out soft (KI-102). The Try-On page has its own copy of
    the wording, because it can't read the Python settings."""
    suffix = config.IMAGE_STUDIO_TRYON_GARMENT_PROMPT_SUFFIX
    assert "solid flat light grey background" in suffix and "white" not in suffix
    assert "no person" in suffix and "unworn garment alone" in suffix

    js = (Path(__file__).resolve().parents[1] / "frontend" / "js" / "image_studio.js").read_text(encoding="utf-8")
    copy = re.search(r"const GARMENT_PROMPT_SUFFIX =\s*((?:\"[^\"]*\"\s*\+?\s*)+);", js)
    assert "".join(re.findall(r'"([^"]*)"', copy.group(1))) == suffix
    assert "prompt: prompt + GARMENT_PROMPT_SUFFIX," in js
    assert "white background" not in js


# ---------------------------------------------------------------------------
# The garment's half of the picture (KI-208)
# ---------------------------------------------------------------------------


def _garment_file(folder, size, name="garment.png", mode="RGB", **save):
    """A dark green picture with a red disc as wide as a third of its short side."""
    image = Image.new(mode, size, (10, 60, 40) if mode == "RGB" else (0, 0, 0, 0))
    r = min(size) // 6
    cx, cy = size[0] // 2, size[1] // 2
    ImageDraw.Draw(image).ellipse([cx - r, cy - r, cx + r, cy + r], fill=(220, 20, 20))
    path = folder / name
    image.save(path, **save)
    return path


def _extent(mask):
    """(left, top, width, height) of the True part."""
    ys, xs = np.where(mask)
    return int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1


@pytest.mark.parametrize("size, inner", [
    ((900, 900), (512, 512)),    # square: white above and below
    ((1600, 800), (512, 256)),   # wide: more of it
    ((400, 1600), (192, 768)),   # tall: white at the sides
    ((90, 90), (512, 512)),      # small: it still fills the width
])
def test_a_garment_keeps_its_shape_on_white(tmp_path, size, inner):
    fitted = tryon_prep.fit_garment(_garment_file(tmp_path, size), (512, 768))
    with Image.open(fitted) as image:
        assert image.size == (512, 768) and image.mode == "RGB"
        pixels = np.asarray(image).astype(int)
    left, top, width, height = _extent(np.abs(pixels - 255).max(2) > 60)
    assert (width, height) == inner
    assert abs(left - (512 - width) / 2) <= 1 and abs(top - (768 - height) / 2) <= 1  # in the middle
    outside = np.ones(pixels.shape[:2], bool)
    outside[top:top + height, left:left + width] = False
    assert (pixels[outside] == 255).all()
    _, _, disc_w, disc_h = _extent((pixels[..., 0] > 150) & (pixels[..., 1] < 100))
    assert abs(disc_w - disc_h) <= max(2, 0.03 * disc_w)  # what was round is round


@pytest.mark.parametrize("size", [(1024, 1536), (832, 1216)])
def test_a_garment_that_has_the_shape_already_is_left_alone(tmp_path, size):
    path = _garment_file(tmp_path, size)
    before = path.read_bytes()
    assert tryon_prep.fit_garment(path, (512, 768)) == path
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("size", [(600, 600), (512, 768)])  # with and without white around it
def test_a_see_through_garment_sits_on_white(tmp_path, size):
    path = _garment_file(tmp_path, size, mode="RGBA")  # black where it is see-through
    with Image.open(tryon_prep.fit_garment(path, (512, 768))) as image:
        pixels = np.asarray(image.convert("RGB")).astype(int)
    assert (pixels[0, 0] == 255).all()
    assert pixels.max(2).min() > 150  # no black, also not at the garment's edge


def test_a_garment_photo_taken_upright_stays_upright(tmp_path):
    stored = Image.new("RGB", (1200, 600), "blue")
    stored.paste("red", (0, 0, 600, 600))  # shown: 600x1200, red at the top
    exif = stored.getexif()
    exif[0x0112] = 6
    path = tmp_path / "phone.jpg"
    stored.save(path, exif=exif.tobytes())
    with Image.open(tryon_prep.fit_garment(path, (768, 768))) as image:
        assert image.size == (768, 768) and not image.getexif().get(0x0112)
        pixels = np.asarray(image.convert("RGB")).astype(int)
    assert _extent(pixels.min(2) < 120) == (192, 0, 384, 768)
    assert pixels[100, 384, 0] > 200 and pixels[700, 384, 2] > 200


def test_two_garments_of_the_same_name_do_not_overwrite_each_other(tmp_path):
    first = tryon_prep.fit_garment(_garment_file(tmp_path, (300, 300), "garment.png"), (512, 768))
    second = tryon_prep.fit_garment(_garment_file(tmp_path, (300, 300), "garment.jpg"), (512, 768))
    assert first != second
