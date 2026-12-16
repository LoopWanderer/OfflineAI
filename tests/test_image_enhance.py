"""Tests for Image Studio's Enhance mode (owner request, 2026-12-08).

The CPU steps (exposure/colour, denoise, sharpen) run for real here; the
model steps (AI detail on Flux fp8, GFPGAN, Real-ESRGAN) run against the mock
ComfyUI, which returns labelled placeholder PNGs sized from the injected
resize nodes -- so these tests pin the plumbing (which model loads when, the
final size, the meta) and the real CPU maths, not the look of a model step.
"""

from __future__ import annotations

import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageFilter

from backend import config, idle_policy, model_manager, resource_monitor, session
from backend.main import app
from backend.products.image_studio import enhance, jobs

client = TestClient(app)


def _data_url(image: Image.Image, fmt: str = "PNG") -> str:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    mime = "image/png" if fmt == "PNG" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _decode(data_url: str) -> Image.Image:
    with Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[1]))) as img:
        img.load()
        return img.copy()


def _dark_photo(width: int = 96, height: int = 64) -> Image.Image:
    """An under-exposed, blue-tinted gradient with some noise."""
    rng = np.random.default_rng(7)
    x = np.linspace(0.05, 0.35, width, dtype=np.float32)
    base = np.tile(x, (height, 1))
    arr = np.stack([base * 0.8, base * 0.9, base * 1.2], axis=-1)
    arr = np.clip(arr + rng.normal(0, 0.02, arr.shape), 0, 1)
    return Image.fromarray((arr * 255).astype(np.uint8), "RGB")


def _luma(image: Image.Image) -> float:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return float((arr @ np.array([0.299, 0.587, 0.114], dtype=np.float32)).mean())


@pytest.fixture()
def studio_env(monkeypatch, tmp_path):
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    store = session.get_store()
    monkeypatch.setattr(store, "tmp_root", tmp_path / "session_tmp")
    manager = model_manager.get_manager()
    policy = idle_policy.get_policy()
    manager.release_all()
    policy.clear()
    store.wipe_all()
    yield
    manager.release_all()
    policy.clear()
    store.wipe_all()


def _run(payload: dict, timeout: float = 20.0) -> dict:
    response = client.post("/api/image_studio/enhance", json=payload)
    assert response.status_code == 200, response.text
    job_id = response.json()["id"]
    assert jobs.join(job_id, timeout=timeout), "enhance job did not finish"
    return client.get(f"/api/image_studio/job/{job_id}").json()


def _loaded_models() -> list:
    return client.get("/api/models/status").json()["loaded_models"]


# ---------------------------------------------------------------------------
# The CPU steps (real maths)
# ---------------------------------------------------------------------------


def test_auto_fix_brightens_a_dark_photo_and_neutralises_a_tint():
    photo = _dark_photo()
    fixed, stats = enhance.auto_fix(photo)
    assert _luma(fixed) > _luma(photo) + 0.1
    before = np.asarray(photo, dtype=np.float32).reshape(-1, 3).mean(axis=0)
    after = np.asarray(fixed, dtype=np.float32).reshape(-1, 3).mean(axis=0)
    # The blue cast is reduced: blue leads red by less, measured against the brightness.
    assert after[2] / after[0] < 0.9 * before[2] / before[0]
    assert stats["gamma"] < 1.0 and len(stats["wb_gains"]) == 3


def test_auto_fix_barely_changes_a_well_exposed_photo():
    rng = np.random.default_rng(1)
    arr = rng.uniform(0.0, 1.0, (64, 64, 3)).astype(np.float32)
    photo = Image.fromarray((arr * 255).astype(np.uint8), "RGB")
    fixed, stats = enhance.auto_fix(photo)
    diff = np.abs(np.asarray(fixed, dtype=np.float32) - np.asarray(photo, dtype=np.float32))
    assert diff.mean() < 12  # on a 0..255 scale
    assert stats["gamma"] == pytest.approx(1.0, abs=0.15)


def test_auto_fix_keeps_transparency():
    photo = _dark_photo().convert("RGBA")
    alpha = Image.new("L", photo.size, 0)
    alpha.paste(255, (10, 10, 50, 50))
    photo.putalpha(alpha)
    fixed, _ = enhance.auto_fix(photo)
    assert fixed.mode == "RGBA"
    assert np.array_equal(np.asarray(fixed.getchannel("A")), np.asarray(alpha))


def test_denoise_reduces_noise_and_sharpen_increases_edge_contrast():
    rng = np.random.default_rng(3)
    flat = np.full((64, 64, 3), 128, dtype=np.float32) + rng.normal(0, 12, (64, 64, 3))
    noisy = Image.fromarray(np.clip(flat, 0, 255).astype(np.uint8), "RGB")
    cleaned = enhance.denoise(noisy, "strong")
    assert np.asarray(cleaned, dtype=np.float32).std() < np.asarray(noisy, dtype=np.float32).std() * 0.6
    assert enhance.denoise(noisy, "off") is noisy

    edge = Image.new("RGB", (64, 64), (90, 90, 90))
    edge.paste((160, 160, 160), (32, 0, 64, 64))
    sharp = np.asarray(enhance.sharpen(edge, 1.0), dtype=np.int16)
    assert sharp[:, 31].mean() < 90 and sharp[:, 32].mean() > 160  # overshoot at the edge


def test_run_local_steps_shrinks_huge_inputs(monkeypatch):
    monkeypatch.setattr(config, "IMAGE_STUDIO_ENHANCE_MAX_INPUT_EDGE", 100)
    options = enhance.EnhanceOptions.build(denoise="off", sharpen=0)
    result = enhance.run_local_steps(Image.new("RGB", (300, 150), "grey"), options)
    assert result.image.size == (100, 50)
    assert result.applied[0].startswith("shrunk to 100x50")


def test_options_validate_and_clamp():
    options = enhance.EnhanceOptions.build(
        sharpen=3, face_strength=-1, detail_strength=0.9, ai_detail=True, scale=4
    )
    assert options.sharpen == 1.0 and options.face_strength == 0.0
    assert options.detail_strength == config.IMAGE_STUDIO_ENHANCE_DETAIL_MAX
    assert enhance.EnhanceOptions.build(detail_strength=0.0).detail_strength == (
        config.IMAGE_STUDIO_ENHANCE_DETAIL_MIN
    )
    with pytest.raises(ValueError):
        enhance.EnhanceOptions.build(denoise="medium")
    with pytest.raises(ValueError):
        enhance.EnhanceOptions.build(scale=3)


def test_upscale_target_and_model_choice():
    assert enhance.upscale_target((500, 400), 2) == (1000, 800)
    # Capped at the Real-ESRGAN max edge...
    cap = config.IMAGE_STUDIO_EDIT_UPSCALE_MAX_EDGE
    assert max(enhance.upscale_target((3000, 2000), 4)) == cap
    # ...but never below the size the CPU steps worked at.
    assert enhance.upscale_target((5000, 2500), 2) == (5000, 2500)
    assert enhance.esrgan_factor((500, 400), (1000, 800)) == 2
    assert enhance.esrgan_factor((500, 400), (2000, 1600)) == 4
    assert enhance.esrgan_factor((1024, 800), (1000, 800)) == 0


def test_load_upright_applies_the_exif_rotation():
    photo = Image.new("RGB", (80, 40), "white")
    exif = photo.getexif()
    exif[0x0112] = 6  # "rotate 90 CW to view"
    buffer = io.BytesIO()
    photo.save(buffer, format="JPEG", exif=exif.tobytes())
    buffer.seek(0)
    assert enhance.load_upright(buffer).size == (40, 80)


# ---------------------------------------------------------------------------
# The endpoint + job
# ---------------------------------------------------------------------------


def test_cpu_only_enhance_loads_no_model_and_keeps_the_size(studio_env):
    photo = _dark_photo()
    job = _run({"image": _data_url(photo), "scale": 1})
    assert job["status"] == "complete", job["error"]
    assert _loaded_models() == []
    meta = job["meta"]
    assert meta["models_used"] == [] and meta["base_independent"] is True
    assert meta["applied"] == ["exposure and colour", "denoise (light)", "sharpen"]
    out = _decode(job["images"][0]["data_url"])
    assert out.size == photo.size
    assert _luma(out) > _luma(photo) + 0.1  # really brighter: the CPU steps ran


def test_default_enhance_upscales_2x_with_only_real_esrgan(studio_env):
    job = _run({"image": _data_url(_dark_photo(60, 40))})
    assert job["status"] == "complete", job["error"]
    assert job["meta"]["scale"] == config.IMAGE_STUDIO_ENHANCE_DEFAULT_SCALE == 2
    assert job["meta"]["models_used"] == [config.IMAGE_STUDIO_EDIT_UPSCALE_KEY]
    assert _loaded_models() == [config.IMAGE_STUDIO_EDIT_UPSCALE_KEY]
    assert _decode(job["images"][0]["data_url"]).size == (120, 80)
    assert job["meta"]["target_size"] == [120, 80]


def test_full_chain_loads_one_model_at_a_time(studio_env, monkeypatch):
    # Real GFPGAN keeps the input size; the mock returns a fixed-size
    # placeholder for a recipe with no resize node, so pin it to the input.
    monkeypatch.setattr(config, "COMFY_MOCK_IMAGE_SIZE", 64)
    job = _run({
        "image": _data_url(_dark_photo(64, 48)), "scale": 4,
        "ai_detail": True, "detail_strength": 0.3, "face_restore": True,
        "face_strength": 0.5, "detail_prompt": "a cat on a sofa",
    })
    assert job["status"] == "complete", job["error"]
    meta = job["meta"]
    assert meta["models_used"] == [
        config.IMAGE_STUDIO_GEN_PRIMARY_KEY,
        config.IMAGE_STUDIO_EDIT_FACERESTORE_KEY,
        config.IMAGE_STUDIO_EDIT_UPSCALE_KEY,
    ]
    # Only the last step's small tool is still resident: never stacked.
    assert _loaded_models() == [config.IMAGE_STUDIO_EDIT_UPSCALE_KEY]
    assert meta["base_independent"] is False
    assert meta["detail_strength"] == 0.3 and meta["face_strength"] == 0.5
    assert "AI detail (0.30)" in meta["applied"] and "face restore" in meta["applied"]
    assert _decode(job["images"][0]["data_url"]).size == (256, 192)


def test_ai_detail_does_not_crop_the_photo(studio_env, monkeypatch):
    """Its size is rounded for Flux and brought back at the end, so a crop would cut the
    edges off and stretch the rest."""
    from backend import comfy_driver

    seen = []
    real = comfy_driver.run_workflow
    monkeypatch.setattr(comfy_driver, "run_workflow", lambda path, params, **kw: (
        seen.append((path.name, params)), real(path, params, **kw))[1])
    job = _run({"image": _data_url(_dark_photo(90, 60)), "ai_detail": True, "scale": 1})
    assert job["status"] == "complete", job["error"]
    params = dict(seen)["generate_i2i.json"]
    assert params["title:Resize Input"] == {"width": 80, "height": 48, "crop": "disabled"}


def test_enhance_rejects_bad_requests(studio_env):
    url = _data_url(_dark_photo())
    off = {"image": url, "auto_fix": False, "denoise": "off", "sharpen": 0, "scale": 1}
    assert client.post("/api/image_studio/enhance", json=off).status_code == 422
    assert client.post("/api/image_studio/enhance", json={"image": url, "scale": 3}).status_code == 422
    bad_denoise = {"image": url, "denoise": "medium"}
    assert client.post("/api/image_studio/enhance", json=bad_denoise).status_code == 422
    assert client.post("/api/image_studio/enhance", json={"image": "not an image"}).status_code in (400, 422)


def test_a_model_load_failure_fails_the_job_readably(studio_env, monkeypatch):
    from backend import comfy_driver

    def boom(*_args, **_kwargs):
        raise comfy_driver.ComfyError("ComfyUI is not installed")

    monkeypatch.setattr(comfy_driver, "run_workflow", boom)
    job = _run({"image": _data_url(_dark_photo()), "scale": 2})
    assert job["status"] == "error"
    assert "ComfyUI is not installed" in job["error"]


def test_page_and_js_offer_the_enhance_mode():
    html = client.get("/pages/image_studio.html").text
    for needle in (
        'data-mode="enhance"', 'id="view-enhance"', 'id="enhance-form"',
        'data-upload-slot="enhance-image"', 'id="enhance-detail"', 'id="enhance-face"',
        'id="enhance-scale"', 'id="enhance-beforeafter"',
    ):
        assert needle in html, needle
    js = client.get("/js/image_studio.js").text
    assert "/api/image_studio/enhance" in js and "wireEnhance()" in js


def test_auto_fix_leaves_a_flat_frame_its_brightness_and_hue():
    """A flat or near-flat frame has nothing to stretch: the levels step must
    not collapse it toward black (found driving the Video Upscale pane with a
    solid test clip, 2026-12-08)."""
    flat = Image.new("RGB", (64, 48), (32, 40, 56))
    fixed, _ = enhance.auto_fix(flat)
    r, g, b = np.asarray(fixed, dtype=np.float32).reshape(-1, 3).mean(axis=0)
    assert (r + g + b) / 3 >= (32 + 40 + 56) / 3  # not darker
    assert b > r  # still bluish (white balance is limited to +/-25%)


# KI-193: "Fix exposure and colour" spoiled pictures that were right.


def _room(wall, *, dark=0.02, light=1.0, size=(120, 90)):
    """A wall in `wall`, a red and a green thing, something dark and something light."""
    arr = np.empty((size[1], size[0], 3), np.float32)
    arr[:] = wall
    arr[50:80, 10:30] = (0.75, 0.25, 0.18)
    arr[50:80, 40:60] = (0.12, 0.30, 0.20)
    arr[10:20, 10:30] = dark
    arr[10:20, 70:90] = light
    return Image.fromarray((arr * 255 + 0.5).astype(np.uint8))


def _at(image, x, y):
    return np.asarray(image, dtype=np.float32)[y, x]


@pytest.mark.parametrize("wall", [(0.60, 0.60, 0.58), (0.80, 0.79, 0.77), (0.88, 0.88, 0.88)])
@pytest.mark.parametrize("light", [1.0, 0.85])
def test_a_grey_wall_stays_grey_and_bright(wall, light):
    """Without pure white in the picture, a grey wall turned light blue; a bright room was
    darkened toward the same middle brightness as any other picture."""
    photo = _room(wall, light=(light, light * 0.9, light * 0.88))
    fixed, stats = enhance.auto_fix(photo)
    before, after = _at(photo, 100, 60), _at(fixed, 100, 60)
    assert after.max() - after.min() <= before.max() - before.min() + 3
    assert after.mean() >= before.mean() - 6
    assert 0.9 < stats["gamma"] <= 1.2
    for x in (20, 50):  # the red and the green thing
        assert np.abs(_at(fixed, x, 60) - _at(photo, x, 60)).max() < 35


def test_the_colours_of_the_things_are_not_taken_for_the_light():
    """Grass and wood tinted everything else in the opposite colour."""
    photo = np.asarray(_room((0.45, 0.62, 0.25))).copy()
    photo[:, 90:] = (200, 200, 200)  # a grey path beside the grass
    fixed, _ = enhance.auto_fix(Image.fromarray(photo))
    path = _at(fixed, 110, 60)
    assert path.max() - path.min() <= 4


def test_a_dim_clips_white_wall_comes_out_white_and_brighter():
    """(136, 133, 123) came out as (170, 195, 203)."""
    photo = Image.fromarray((np.asarray(_room((1.0, 0.978, 0.904)), np.float32) * 0.533).astype(np.uint8))
    fixed, stats = enhance.auto_fix(photo)
    before, after = _at(photo, 100, 60), _at(fixed, 100, 60)
    assert after.mean() > before.mean() + 40
    assert after[2] <= after[0] + 1  # not blue
    assert stats["gamma"] <= 1.0


@pytest.mark.parametrize("fault", [lambda a: a * 0.4, lambda a: a * 0.5 + 0.3, lambda a: a * np.array([0.85, 1.0, 1.15])],
                         ids=["dark", "faded", "blue_light"])
def test_pictures_that_are_wrong_still_come_closer_to_right(fault):
    right = _room((0.70, 0.69, 0.66))
    wrong = Image.fromarray((np.clip(fault(np.asarray(right, np.float32) / 255), 0, 1) * 255 + 0.5).astype(np.uint8))
    fixed, _ = enhance.auto_fix(wrong)

    def distance(image):
        return float(np.abs(np.asarray(image, np.float32) - np.asarray(right, np.float32)).mean())

    assert distance(fixed) < 0.75 * distance(wrong)


def test_a_clip_is_fixed_like_a_photo():
    frames = [_room((0.60, 0.60, 0.58), light=(0.96, 0.82, 0.82)) for _ in range(3)]
    fixed, _, _ = enhance.enhance_frames(frames, enhance.FrameOptions.build(auto_fix=True, denoise="off", sharpen=0))
    wall = _at(fixed[1], 100, 60)
    assert wall.max() - wall.min() <= 8 and abs(wall.mean() - 151) < 12


# KI-227: the noise step ran on every picture and took the fine texture of clean ones.


def _garden(*, noise=0.0, blur=0.0, light=1.0):
    """A clean wall above grass: fine texture in three quarters of the picture, none above."""
    rng = np.random.default_rng(5)
    arr = np.full((240, 320, 3), (0.80, 0.79, 0.77), np.float32)
    arr[60:] = (0.35, 0.42, 0.22)
    arr[60:] += rng.normal(0, 0.015, (180, 320, 1))
    arr[20:120, 150:190] = (0.15, 0.12, 0.10)
    arr[5:15, 5:60], arr[5:15, 260:310] = 0.02, 0.98
    arr = arr * light + rng.normal(0, noise, arr.shape)
    photo = Image.fromarray((np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8))
    return photo.filter(ImageFilter.GaussianBlur(blur)) if blur else photo


def _jpeg(photo, quality):
    buffer = io.BytesIO()
    photo.save(buffer, format="JPEG", quality=quality)
    return Image.open(buffer).convert("RGB")


def _texture(image):
    grass = np.asarray(image, np.float32)[130:, :, 1]
    return float(np.abs(np.diff(grass, axis=1)).mean())


def _as_before(photo, level="light", amount=0.35):
    return enhance.sharpen(enhance.denoise(enhance.auto_fix(photo)[0], level), amount)


def test_a_good_photo_keeps_its_texture_and_is_hardly_sharpened():
    photo = _garden()
    result = enhance.run_local_steps(photo, enhance.EnhanceOptions.build())
    assert result.applied == ["exposure and colour", "noise reduction left out (hardly any noise)",
                              "sharpen a little (it is sharp already)"]
    fixed, _ = enhance.auto_fix(photo)
    assert 1.0 <= _texture(result.image) / _texture(fixed) < 1.4
    assert _texture(_as_before(photo)) / _texture(fixed) < 0.75  # what it did
    changed = [np.abs(np.asarray(i, np.float32) - np.asarray(fixed, np.float32)).mean()
               for i in (result.image, _as_before(photo))]
    assert changed[0] < 0.35 * changed[1]


@pytest.mark.parametrize("photo", [
    _garden(noise=0.03), _garden(noise=0.03, light=0.4), _garden(noise=0.02, blur=0.6),
    _jpeg(_garden(noise=0.03), 85), _jpeg(_garden(noise=0.03), 70),
], ids=["noisy", "dim_and_noisy", "old_and_soft", "noisy_jpeg", "noisy_small_jpeg"])
def test_a_noisy_photo_comes_out_as_before(photo):
    result = enhance.run_local_steps(photo, enhance.EnhanceOptions.build())
    assert result.applied == ["exposure and colour", "denoise (light)", "sharpen"]
    assert np.array_equal(np.asarray(result.image), np.asarray(_as_before(photo)))


def test_a_soft_photo_without_noise_is_sharpened_in_full():
    result = enhance.run_local_steps(_garden(blur=2), enhance.EnhanceOptions.build())
    assert result.applied[-1] == "sharpen"
    fixed, _ = enhance.auto_fix(_garden(blur=2))
    assert np.array_equal(np.asarray(result.image), np.asarray(enhance.sharpen(fixed, 0.35)))


def test_strong_noise_reduction_runs_when_it_is_chosen():
    result = enhance.run_local_steps(_garden(), enhance.EnhanceOptions.build(denoise="strong"))
    assert "denoise (strong)" in result.applied
    assert np.array_equal(np.asarray(result.image), np.asarray(_as_before(_garden(), "strong")))


def test_a_good_clip_keeps_its_texture_too():
    """Video Studio's Enhance runs the same steps. What a clip needs is decided once: a
    frame on the line would otherwise look different from the next."""
    options = enhance.FrameOptions.build(auto_fix=False)
    clean, applied, stats = enhance.enhance_frames([_garden()] * 3, options)
    assert applied == ["noise reduction left out (hardly any noise)", "sharpen a little (it is sharp already)"]
    assert 1.0 <= _texture(clean[1]) / _texture(_garden()) < 1.4
    assert stats["noise"] < config.VIDEO_STUDIO_ENHANCE_NOISE_MIN
    _, applied, _ = enhance.enhance_frames([_garden(noise=0.03)] * 2 + [_garden()], options)
    assert applied == ["denoise (light, using neighbouring frames)", "sharpen"]
