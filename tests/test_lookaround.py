"""Tests for Virtual Staging's look-around tour (2026-12-08).

The projection maths (photo / phone panorama / 360 image onto the 2:1 canvas,
masks, seam roll, paste-back) runs for real. The model steps (Fill, staging,
Real-ESRGAN) run against the mock ComfyUI, so the job tests pin the chain:
which model loads when, the output size, and that the real pixels end up back
in the result.
"""

from __future__ import annotations

import base64
import io
import json
import math
import re

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import config, idle_policy, model_manager, resource_monitor, session
from backend.main import app
from backend.products.image_studio import jobs
from backend.products.image_studio.virtual_staging import describe, lookaround, room_colours

client = TestClient(app)

FILL = config.IMAGE_STUDIO_LOOKAROUND_FILL_KEY
UPSCALE = config.IMAGE_STUDIO_EDIT_UPSCALE_KEY
STRUCTURE = config.IMAGE_STUDIO_STRUCTURE_KEY
PLACE = config.IMAGE_STUDIO_PLACE_KEY  # the Fill base furnish/restyle render on
VLM = config.KB_VLM_KEY


def _split_photo(width: int = 400, height: int = 300) -> Image.Image:
    """Left half red, right half blue, a green bar along the top."""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, : width // 2] = (220, 30, 30)
    arr[:, width // 2:] = (30, 30, 220)
    arr[: height // 10] = (30, 200, 30)
    return Image.fromarray(arr, "RGB")


def _data_url(image: Image.Image, fmt: str = "PNG", **save) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, **save)
    mime = "image/png" if fmt == "PNG" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _decode(data_url: str) -> Image.Image:
    with Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[1]))) as img:
        img.load()
        return img.convert("RGB")


# ---------------------------------------------------------------------------
# What the upload is
# ---------------------------------------------------------------------------


def test_detect_kind_from_the_aspect_ratio():
    assert lookaround.detect_kind((4000, 3000)) == "photo"
    assert lookaround.detect_kind((3000, 4000)) == "photo"
    assert lookaround.detect_kind((9000, 2000)) == "panorama"
    assert lookaround.detect_kind((4096, 2048)) == "equirect"
    assert lookaround.detect_kind((4096, 2048), "photo") == "photo"
    assert lookaround.detect_kind((1600, 1200), "panorama") == "panorama"
    with pytest.raises(lookaround.LookAroundError):
        lookaround.detect_kind((100, 100), "sphere")


def test_guess_coverage_from_a_phone_strip():
    # aspect 4 with a 65-degree upright phone: 4 * 2 tan(32.5) rad ~ 292 deg.
    assert lookaround.guess_coverage((8000, 2000)) == 290.0
    assert lookaround.guess_coverage((20000, 2000)) == 360.0
    assert lookaround.guess_coverage((2800, 2000)) == 100.0  # 1.4 x 1.274 rad = 102 deg


def test_photo_field_of_view_from_a_35mm_equivalent_lens():
    landscape = lookaround.photo_hfov((4000, 3000), 26)
    portrait = lookaround.photo_hfov((3000, 4000), 26)
    assert landscape == pytest.approx(67.3, abs=0.3)
    assert portrait == pytest.approx(53.0, abs=0.3)
    assert lookaround.photo_hfov((4000, 3000), 13) > 100  # the 0.5x ultra-wide
    with pytest.raises(lookaround.LookAroundError):
        lookaround.photo_hfov((4000, 3000), 2)


def test_exif_lens_is_read_when_the_camera_wrote_it():
    photo = Image.new("RGB", (64, 48), "white")
    exif = Image.Exif()
    exif[0x8769] = {0xA405: 13}
    buffer = io.BytesIO()
    photo.save(buffer, format="JPEG", exif=exif.tobytes())
    with Image.open(io.BytesIO(buffer.getvalue())) as reopened:
        assert lookaround.exif_lens_mm(reopened) == 13.0
    assert lookaround.exif_lens_mm(photo) is None


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------


def test_a_photo_lands_in_front_unmirrored_and_covers_its_field_of_view():
    size = (720, 360)
    canvas, known = lookaround.project_photo(_split_photo(), size, 90)
    arr = np.asarray(canvas)
    mid_row = size[1] // 2
    # Straight ahead is the photo's centre: red just left of it, blue just right.
    assert tuple(arr[mid_row, 350]) == pytest.approx((220, 30, 30), abs=3)
    assert tuple(arr[mid_row, 370]) == pytest.approx((30, 30, 220), abs=3)
    # 90 degrees of 360 at the horizon -> a quarter of the width is known.
    assert known[mid_row].sum() == pytest.approx(size[0] / 4, abs=4)
    # Behind the viewer nothing is known; the green bar is ABOVE the horizon.
    assert not known[mid_row, 0] and not known[mid_row, -1]
    top_known_rows = np.where(known[:, 360])[0]
    assert tuple(arr[top_known_rows[0] + 1, 360]) == pytest.approx((30, 200, 30), abs=3)
    assert lookaround.unknown_fraction(known) > 0.8


def test_a_full_phone_panorama_wraps_all_the_way_round():
    pano = Image.new("RGB", (3600, 700), (90, 120, 150))
    canvas, known = lookaround.project_panorama(pano, (720, 360), 360)
    assert known[180].all()          # the whole horizon
    assert not known[0].any() and not known[-1].any()  # ceiling and floor missing
    half, _ = lookaround.project_panorama(pano.crop((0, 0, 1800, 700)), (720, 360), 180)
    assert known.sum() > 0
    row = lookaround.project_panorama(pano.crop((0, 0, 1800, 700)), (720, 360), 180)[1][180]
    assert row[180:540].all() and not row[:170].any() and not row[550:].any()


def test_a_360_image_is_used_as_it_is():
    canvas, known = lookaround.project_equirect(Image.new("RGB", (1000, 500), "white"), (720, 360))
    assert canvas.size == (720, 360) and known.all()


def test_masks_roll_and_paste_back():
    known = np.zeros((100, 200), dtype=bool)
    known[:, 50:150] = True
    mask = np.asarray(lookaround.fill_mask(known))
    assert mask[50, 10] == 255 and mask[50, 100] == 0
    assert mask[50, 50] == 255  # grown a little into the known area
    image = _split_photo(200, 100)
    assert np.array_equal(np.asarray(lookaround.roll_half(lookaround.roll_half(image))), np.asarray(image))
    # KI-229: white at the seam, no edge where the band ends.
    seam = np.asarray(lookaround.seam_mask((1536, 768))).astype(int)
    assert (seam[:, 768] == 255).all() and not seam[:, :500].any() and (seam == seam[0]).all()
    assert np.abs(np.diff(seam[0])).max() < 10 and (seam[0] > 0).sum() > 250
    base = Image.new("RGB", (200, 100), (0, 0, 0))
    real = Image.new("RGB", (200, 100), (255, 255, 255))
    out = np.asarray(lookaround.paste_back(base, real, known))
    assert out[50, 100].tolist() == [255, 255, 255]
    assert out[50, 10].tolist() == [0, 0, 0]


def test_build_plan_validates_and_explains_what_is_invented():
    plan = lookaround.build_plan(size=(4000, 3000))
    assert plan.kind == "photo" and plan.lens_mm == config.IMAGE_STUDIO_LOOKAROUND_DEFAULT_LENS_MM
    assert plan.work_size[0] == 2 * plan.work_size[1]
    assert any("invented" in n for n in plan.notes)
    assert plan.prompt.endswith(config.IMAGE_STUDIO_LOOKAROUND_PROMPT_SUFFIX)
    assert lookaround.build_plan(size=(4000, 3000), exif_lens=13).lens_mm == 13
    assert lookaround.build_plan(size=(4000, 3000), lens_mm=52, exif_lens=13).lens_mm == 52
    pano = lookaround.build_plan(size=(8000, 2000), description="a sunny loft")
    assert pano.kind == "panorama" and pano.coverage == 290.0
    assert pano.prompt.startswith("a sunny loft")
    assert not lookaround.build_plan(size=(4096, 2048)).needs_seam_pass
    assert plan.needs_seam_pass and pano.needs_seam_pass
    assert not lookaround.build_plan(size=(8000, 2000), coverage=360).needs_seam_pass
    with pytest.raises(lookaround.LookAroundError):
        lookaround.build_plan(size=(100, 80))
    with pytest.raises(lookaround.LookAroundError):
        lookaround.build_plan(size=(4000, 3000), stage="demolish")
    with pytest.raises(lookaround.LookAroundError):
        lookaround.build_plan(size=(8000, 2000), coverage=10)


# ---------------------------------------------------------------------------
# The endpoint + job
# ---------------------------------------------------------------------------


@pytest.fixture()
def tour_env(monkeypatch, tmp_path):
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    monkeypatch.setattr(config, "IMAGE_STUDIO_LOOKAROUND_WORK_WIDTH", 256)
    monkeypatch.setattr(config, "IMAGE_STUDIO_LOOKAROUND_OUTPUT_WIDTH", 512)
    store = session.get_store()
    monkeypatch.setattr(store, "tmp_root", tmp_path / "session_tmp")
    manager = model_manager.get_manager()
    policy = idle_policy.get_policy()
    manager.release_all()
    policy.clear()
    store.wipe_all()
    describe.clear_cache()
    yield
    describe.clear_cache()
    manager.release_all()
    policy.clear()
    store.wipe_all()


def _run(payload: dict) -> dict:
    response = client.post("/api/image_studio/staging/lookaround", json=payload)
    assert response.status_code == 200, response.text
    job_id = response.json()["id"]
    assert jobs.join(job_id, timeout=30), "look-around job did not finish"
    return client.get(f"/api/image_studio/job/{job_id}").json()


def _loaded() -> list:
    return client.get("/api/models/status").json()["loaded_models"]


def test_one_photo_becomes_a_360_view_with_the_real_photo_in_front(tour_env):
    job = _run({"image": _data_url(_split_photo()), "lens_mm": 18})
    assert job["status"] == "complete", job["error"]
    meta = job["meta"]
    assert meta["kind"] == "photo" and meta["invented_walls"] is True
    assert meta["models_used"] == [VLM, FILL, FILL, UPSCALE]  # its colours, fill, seam, upscale
    assert _loaded() == [UPSCALE]                        # never stacked
    assert meta["pasted_back"] is True and meta["seam_pass"] is True
    assert meta["invented_fraction"] > 0.7
    out = _decode(job["images"][0]["data_url"])
    assert job["images"][0]["mime"] == "image/jpeg"
    assert out.size == (512, 256)
    # The real photo is back in front: red left of centre, blue right of it.
    assert np.asarray(out)[128, 240].tolist() == pytest.approx([220, 30, 30], abs=25)
    assert np.asarray(out)[128, 272].tolist() == pytest.approx([30, 30, 220], abs=25)


def test_a_360_image_needs_no_fill_and_no_seam(tour_env):
    job = _run({"image": _data_url(Image.new("RGB", (512, 256), (40, 160, 90)))})
    assert job["status"] == "complete", job["error"]
    assert job["meta"]["kind"] == "equirect"
    assert job["meta"]["models_used"] == [] and _loaded() == []
    assert _decode(job["images"][0]["data_url"]).size == (512, 256)


def _strip(width: int, meets: bool = True) -> Image.Image:
    """A drawn strip, 300 px high, whose ends show the same wall or two different ones."""
    arr = np.zeros((300, width, 3), dtype=np.uint8)
    arr[:] = (150, 140, 120)
    arr[:, width // 3: width // 2] = (60, 90, 160)
    if not meets:
        arr[:, -width // 8:] = (230, 225, 215)
    return Image.fromarray(arr, "RGB")


# 350 degrees by its shape, like group 6's full circle; 350 whose ends differ; 250.
@pytest.mark.parametrize("width, meets, body, coverage, seam", [
    (1451, True, {}, 360.0, False),
    (1451, False, {}, 350.0, True),
    (1028, True, {}, 250.0, True),
    (1451, False, {"coverage": 360}, 360.0, False),
])
def test_a_panorama_that_goes_all_the_way_round_has_no_seam_pass(tour_env, width, meets, body, coverage, seam):
    """KI-229: the seam pass painted a dark doorway where the two real ends met."""
    job = _run({"image": _data_url(_strip(width, meets)), **body})
    assert job["status"] == "complete", job["error"]
    meta = job["meta"]
    assert (meta["coverage"], meta["seam_pass"]) == (coverage, seam)
    assert meta["models_used"] == ([VLM, FILL, FILL, UPSCALE] if seam else [VLM, FILL, UPSCALE])
    assert any("does not cover" in note for note in meta["notes"]) is (coverage < 360)


def test_the_seam_pass_keeps_part_of_what_is_there(tour_env, monkeypatch):
    from backend import comfy_driver

    strengths, real_run = [], comfy_driver.run_workflow

    def spy(path, params, **kwargs):
        if kwargs.get("workflow_name") == "lookaround_fill":
            strengths.append(params["title:Sampler"]["denoise"])
        return real_run(path, params, **kwargs)

    monkeypatch.setattr(comfy_driver, "run_workflow", spy)
    assert _run({"image": _data_url(_split_photo())})["status"] == "complete"
    assert strengths == [1.0, config.IMAGE_STUDIO_LOOKAROUND_SEAM_STRENGTH]
    assert 0 < config.IMAGE_STUDIO_LOOKAROUND_SEAM_STRENGTH < 1


@pytest.mark.parametrize("size, kind", [((1400, 300), "auto"), ((512, 256), "auto"), ((400, 300), "panorama")])
@pytest.mark.parametrize("stage", ["furnish", "restyle"])
def test_a_panorama_cant_be_staged(tour_env, size, kind, stage):
    """KI-230: on a 360 view the furniture never came, and the room fell apart."""
    response = client.post("/api/image_studio/staging/lookaround", json={
        "image": _data_url(Image.new("RGB", size, (150, 140, 120))), "kind": kind, "stage": stage})
    assert response.status_code == 422
    assert response.json()["detail"] == (
        "A panorama can't be staged. Stage a normal photo of the room first, then make the tour from it.")
    assert _loaded() == []


def test_a_photo_is_staged_before_it_is_expanded(tour_env):
    job = _run({"image": _data_url(_split_photo()), "stage": "restyle"})
    assert job["status"] == "complete", job["error"]
    assert job["meta"]["models_used"] == [STRUCTURE, VLM, PLACE, VLM, FILL, FILL, UPSCALE]
    assert job["meta"]["pasted_back"] is True


def test_the_stage_step_builds_its_prompt_like_the_staging_endpoints(tour_env, monkeypatch):
    # KI-134: step 1 used to skip the VLM's floor phrase that /staging/furnish
    # and /restyle add, and recorded the control base on the meter.
    from backend.products.image_studio.virtual_staging import staging

    seen = []
    real_run = staging.run_staging

    def spy(*, options, **kwargs):
        seen.append((options, model_manager.get_manager().status()["loaded_models"]))
        return real_run(options=options, **kwargs)

    monkeypatch.setattr(staging, "run_staging", spy)
    job = _run({"image": _data_url(_split_photo()), "stage": "furnish"})
    assert job["status"] == "complete", job["error"]
    options, resident = seen[0]
    assert resident == [PLACE]
    assert options.floor and options.floor in options.prompt
    assert job["meta"]["describe"]["floor"]

    # The floor is cached per photo, and so are the room's colours: a second tour of the same photo skips the VLM.
    again = _run({"image": _data_url(_split_photo()), "stage": "furnish"})
    # (the structure maps are cached per upload too, so it goes straight to the base)
    assert again["meta"]["models_used"] == [PLACE, FILL, FILL, UPSCALE]


def test_the_staged_style_feeds_the_invented_walls(tour_env):
    job = _run({"image": _data_url(_split_photo()), "from_staged": True, "style": "scandinavian"})
    assert job["status"] == "complete", job["error"]
    assert "scandinavian" in job["meta"]["prompt"].lower() or "nordic" in job["meta"]["prompt"].lower()
    described = _run({"image": _data_url(_split_photo()), "description": "a red brick attic"})
    assert described["meta"]["prompt"].startswith("a red brick attic")


# ---------------------------------------------------------------------------
# The colours of the invented walls (KI-229, the owner's answer X)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("reply, words", [
    ('{"walls": "Warm yellow", "floor": "beige carpet", "ceiling": "white"}',
     "with warm yellow walls, a beige carpet floor and a white ceiling"),
    ('```json\n{"walls": "white walls.", "floor": "light oak boards", "ceiling": "the off-white ceiling"}\n```',
     "with white walls, a light oak board floor and an off-white ceiling"),
    # What it can't see or isn't sure about is left out.
    ('{"walls": "pale green", "floor": "unknown", "ceiling": "not visible"}', "with pale green walls"),
    ('{"walls": "unknown", "floor": "grey tiles", "ceiling": "white"}', "with a grey tile floor and a white ceiling"),
    ('{"walls": "white with a large painting", "floor": "wooden floor", "ceiling": ""}', "with a wooden floor"),
    ('{"walls": "unknown", "floor": "unknown", "ceiling": "unknown"}', ""),
    ('{"walls": ["white", "blue"], "floor": null}', ""),
    ('{"walls": "dark blue,", "floor": "black and white tiles", "ceiling": "pale grey."}',
     "with dark blue walls, a black and white tile floor and a pale grey ceiling"),
    # Two answers in one field: the reader hasn't decided, or has copied the question's
    # examples, which it had once. "Warm yellow" for blue walls is worse than nothing.
    ('{"walls": "warm yellow, white tiled", "floor": "beige carpet, light oak boards", "ceiling": "white"}',
     "with a white ceiling"),
    ('{"walls": "green or blue", "floor": "oak/walnut boards", "ceiling": "white; beige"}', ""),
    ('{"walls": "the shade and the colour", "floor": "the colour, then the material"}', ""),
    ('{"walls": "<their colour and finish>", "floor": "floor", "ceiling": "ceiling"}', ""),
    ("The walls are white and the floor is oak.", ""),
    ("", ""),
])
def test_the_colours_in_the_readers_answer(reply, words):
    assert room_colours.phrase(room_colours.from_answer(reply)) == words


def test_the_question_about_the_colours_names_none():
    """The photo reader copies examples into its answer (KI-245)."""
    asked = config.IMAGE_STUDIO_LOOKAROUND_COLOURS_PROMPT.lower()
    words = set(re.findall(r"[a-z]+", asked))
    assert "e.g" not in asked and "for example" not in asked
    assert not words & {"white", "black", "grey", "gray", "beige", "cream", "brown", "yellow", "red", "blue",
                        "green", "warm", "cool", "light", "dark", "oak", "wood", "wooden", "carpet", "tiles",
                        "tiled", "boards", "concrete", "painted"}
    # Nor does a copy of the whole form count as an answer, with or without its < >.
    form = re.search(r"\{.*\}", config.IMAGE_STUDIO_LOOKAROUND_COLOURS_PROMPT).group(0)
    for copied in (form, re.sub(r"[<>]", "", form), re.sub(r"<[^:]*: |>", "", form)):
        assert room_colours.from_answer(copied) == {}, copied


def _painted(monkeypatch) -> list:
    """The text of every fill pass."""
    from backend import comfy_driver

    texts, real_run = [], comfy_driver.run_workflow

    def spy(path, params, **kwargs):
        if kwargs.get("workflow_name") == "lookaround_fill":
            texts.append(params["title:Positive Prompt"]["text"])
        return real_run(path, params, **kwargs)

    monkeypatch.setattr(comfy_driver, "run_workflow", spy)
    return texts


def test_the_invented_walls_get_the_photos_colours(tour_env, monkeypatch):
    texts, asked = _painted(monkeypatch), []
    monkeypatch.setattr(room_colours.describe, "_ask", lambda prompt, image: asked.append(prompt) or "")
    monkeypatch.setattr(room_colours, "_by_pixels", lambda _: {"walls": "warm yellow", "floor": "beige carpet"})
    job = _run({"image": _data_url(_split_photo())})
    words = "with warm yellow walls and a beige carpet floor"
    assert job["status"] == "complete" and job["meta"]["room_colours"] == words
    # Both passes, and what the job says it drew with.
    assert texts == [f"{config.IMAGE_STUDIO_LOOKAROUND_DEFAULT_PROMPT}, {words}, "
                     f"{config.IMAGE_STUDIO_LOOKAROUND_PROMPT_SUFFIX}"] * 2 == [job["meta"]["prompt"]] * 2
    assert asked == [config.IMAGE_STUDIO_LOOKAROUND_COLOURS_PROMPT]
    # The same photo again: the answer is kept, so the reader isn't loaded.
    again = _run({"image": _data_url(_split_photo())})
    assert again["meta"]["models_used"] == [FILL, FILL, UPSCALE] and again["meta"]["room_colours"] == words
    assert len(asked) == 1


def test_the_users_description_comes_first(tour_env, monkeypatch):
    texts = _painted(monkeypatch)
    monkeypatch.setattr(room_colours, "read", lambda _: pytest.fail("the photo was read"))
    job = _run({"image": _data_url(_split_photo()), "description": "a red brick attic"})
    assert job["status"] == "complete" and VLM not in job["meta"]["models_used"]
    assert texts == [f"a red brick attic, {config.IMAGE_STUDIO_LOOKAROUND_PROMPT_SUFFIX}"] * 2


@pytest.mark.parametrize("goes_wrong", ["unsure", "no_answer", "does_not_load"])
def test_without_the_colours_the_tour_runs_as_before(tour_env, monkeypatch, goes_wrong):
    from backend.products.image_studio.virtual_staging import service

    texts, load = _painted(monkeypatch), service._acquire_edit_models

    def acquire(manager, keys, *args, **kwargs):
        if goes_wrong == "does_not_load" and VLM in keys:
            raise RuntimeError("the model file is missing")
        return load(manager, keys, *args, **kwargs)

    def ask(prompt, image):
        if goes_wrong == "no_answer":
            raise TimeoutError("no answer")
        return '{"walls": "unknown", "floor": "unknown", "ceiling": "unknown"}'

    monkeypatch.setattr(service, "_acquire_edit_models", acquire)
    monkeypatch.setattr(room_colours.describe, "_ask", ask)
    monkeypatch.setattr(room_colours, "_by_pixels", lambda _: {})
    job = _run({"image": _data_url(_split_photo())})
    assert job["status"] == "complete", job["error"]
    assert texts == [f"{config.IMAGE_STUDIO_LOOKAROUND_DEFAULT_PROMPT}, "
                     f"{config.IMAGE_STUDIO_LOOKAROUND_PROMPT_SUFFIX}"] * 2
    assert job["meta"]["room_colours"] is None and "missing" not in json.dumps(job["meta"])


def test_the_colours_come_from_the_staged_room(tour_env, monkeypatch):
    """Restyling may change them, and the invented walls go on from the staged picture."""
    seen = []
    monkeypatch.setattr(room_colours, "read", lambda photo: seen.append(photo.size) or "with white walls")
    job = _run({"image": _data_url(_split_photo(800, 600)), "stage": "restyle", "style": "modern"})
    assert job["status"] == "complete", job["error"]
    assert len(seen) == 1 and "with white walls" in job["meta"]["prompt"]
    assert job["meta"]["prompt"].index("modern") < job["meta"]["prompt"].index("with white walls")


def test_a_second_engine_is_not_fed_made_up_colours(monkeypatch):
    """The stand-in reader with the real picture engine: no colours, not invented ones."""
    monkeypatch.setitem(config.COMPONENT_MODE, "comfy", "real")
    monkeypatch.setitem(config.COMPONENT_MODE, "vlm", "mock")
    assert room_colours.read(_split_photo()) == ""


def test_bad_requests_are_rejected(tour_env):
    url = _data_url(_split_photo())
    tiny = _data_url(Image.new("RGB", (100, 80), "white"))
    post = lambda body: client.post("/api/image_studio/staging/lookaround", json=body)  # noqa: E731
    assert post({"image": tiny}).status_code == 422
    assert post({"image": url, "lens_mm": 500}).status_code == 422
    assert post({"image": url, "stage": "demolish"}).status_code == 422
    assert post({"image": url, "stage": "furnish", "style": "no-such-style"}).status_code == 422
    assert post({"image": url, "kind": "panorama", "coverage": 5}).status_code == 422


def test_a_fill_failure_fails_the_job_readably(tour_env, monkeypatch):
    from backend import comfy_driver

    def boom(*_args, **_kwargs):
        raise comfy_driver.ComfyError("ComfyUI is not running")

    monkeypatch.setattr(comfy_driver, "run_workflow", boom)
    job = _run({"image": _data_url(_split_photo())})
    assert job["status"] == "error" and "ComfyUI is not running" in job["error"]


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------


def test_the_page_offers_the_tour_and_the_viewer_is_bundled():
    html = client.get("/pages/image_studio.html").text
    for needle in (
        'id="staging-tour"', 'id="tour-form"', 'data-upload-slot="tour-image"',
        'id="tour-use-staged"', 'id="tour-kind"', 'id="tour-lens"', 'id="tour-coverage"',
        'id="tour-stage"', 'id="tour-viewer"', 'id="tour-add-link"', 'id="tour-export"',
        "/js/lookaround_viewer.js",
    ):
        assert needle in html, needle
    assert "cdn." not in html.lower()
    viewer = client.get("/js/lookaround_viewer.js")
    assert viewer.status_code == 200 and "mountTour" in viewer.text
    js = client.get("/js/image_studio.js").text
    assert "/api/image_studio/staging/lookaround" in js and "wireTour()" in js
    assert math.isfinite(config.IMAGE_STUDIO_LOOKAROUND_MAX_ROOMS)


@pytest.mark.parametrize("width", [320, 1200], ids=["phone", "desktop"])
def test_an_exported_tour_says_what_ai_invented(in_browser, width):
    """Whoever gets the exported file never sees the app's page, which says it too."""
    viewer = json.dumps(client.get("/js/lookaround_viewer.js").text)
    seen = in_browser("""
        const pixel = 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7';
        const html = OfflineAI.LookAround.buildExportHtml(
          { title: 'Home', start: 'a', rooms: [{ id: 'a', name: 'Kitchen', image: pixel, links: [] }] }, '', %s);
        const frame = document.createElement('iframe');
        frame.style.cssText = 'width:%dpx;height:600px;border:0';
        frame.srcdoc = html;
        const loaded = new Promise((resolve) => { frame.onload = resolve; });
        document.body.appendChild(frame);
        await loaded;
        const doc = frame.contentDocument;
        const box = (el) => { const r = el.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom]; };
        const notice = doc.getElementById('ai-notice');
        const middle = doc.elementFromPoint((box(notice)[0] + box(notice)[2]) / 2, (box(notice)[1] + box(notice)[3]) / 2);
        return { text: notice.textContent, onTop: middle === notice, notice: box(notice),
                 tour: box(doc.getElementById('tour')), rooms: doc.querySelectorAll('#tour nav button').length };
    """ % (viewer, width), files=["lookaround_viewer.js"])
    assert seen["text"] == (
        "Made from photos. AI invented the parts the photos didn't show, such as walls, ceilings and floors.")
    assert seen["onTop"] and seen["rooms"] == 1
    assert seen["notice"][1] == 0 and seen["notice"][3] > 20
    assert seen["tour"][1] == seen["notice"][3] and seen["tour"][3] == 600  # it covers no part of the view


VIEWER_HELPERS = """
    const pixel = 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7';
    const tour = { title: 'Home', start: 'a', rooms: [{ id: 'a', name: 'Kitchen', image: pixel, links: [] }] };
    const look = (win) => {
      const host = win.document.createElement('div'); win.document.body.appendChild(host);
      const viewer = win.OfflineAI.LookAround.createViewer(host, {}), seen = [];
      viewer.setTour(tour); viewer.showRoom('a');
      const press = (key) => { for (let i = 0; i < 30; i++) host.dispatchEvent(new win.KeyboardEvent('keydown', { key })); };
      const drag = (dy) => {
        const at = (type, y) => host.dispatchEvent(new win.PointerEvent(type, { pointerId: 1, clientX: 50, clientY: y }));
        at('pointerdown', 0); at('pointermove', dy); at('pointerup', dy);
      };
      press('ArrowUp'); seen.push(viewer.getView().pitch);
      press('ArrowDown'); seen.push(viewer.getView().pitch);
      drag(5000); seen.push(viewer.getView().pitch);
      drag(-5000); seen.push(viewer.getView().pitch);
      viewer.setView(0, 85); seen.push(viewer.getView().pitch);
      viewer.setView(0, 20); seen.push(viewer.getView().pitch);
      return seen;
    };
"""


def test_the_view_stops_at_52_degrees_up_and_down_also_in_an_exported_tour(in_browser):
    """KI-229: straight up and down the invented picture is twisted; at 60 its tip showed (answer W)."""
    viewer = json.dumps(client.get("/js/lookaround_viewer.js").text)
    seen = in_browser(VIEWER_HELPERS + """
        const frame = document.createElement('iframe');
        frame.srcdoc = OfflineAI.LookAround.buildExportHtml(tour, '', %s);
        const loaded = new Promise((resolve) => { frame.onload = resolve; });
        document.body.appendChild(frame);
        await loaded;
        return [look(window), look(frame.contentWindow)];
    """ % viewer, files=["lookaround_viewer.js"])
    assert seen == [[52, -52, 52, -52, 52, 20]] * 2
