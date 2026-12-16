"""Tests for Image Studio (Task 2.2 shell -> Tasks 2.3-2.9 real recipes).

`01_PROJECT_DESIGN.md` §4.2 "Modes / Features" and §4.4 "UX / User Journey".
The Task-2.2 shell opened every mode as a placeholder stub; Tasks 2.3-2.9
then wired each mode to a REAL ComfyUI-driven recipe through the Model
Manager (the last stub -- Face Swap -- went real in Task 2.9),
without changing the request/response shapes these tests pin.

Covers: the page renders all modes -- every one live (Virtual Staging in
Phase 3), so no "coming soon" badge remains; the rPPG mode was removed on
2026-12-08, and the child-face novelty and Image-to-3D on 2026-12-12 -- and
no CDN/external links; opening the product and listing LoRAs loads nothing;
every mode endpoint (generate/inpaint/removebg/upscale/facerestore/sketch/
style/tryon/subject-train/subject-infer/faceswap) round-trips
through the shared `GET /api/image_studio/job/{id}` poll to a `complete`
status with a decodable PNG (training instead reports an epoch/loss summary
with zero images); each mode lazy-loads EXACTLY its own model set through the
Model Manager on submit and unloads on leaving the product / Release VRAM
(the base-independent tools -- upscale/restore/removebg/**face swap** -- load
NO Flux base); input validation (empty prompt, missing images, out-of-range
sliders clamp rather than error); the documented OOM fallbacks (fp8->Q5_K_S,
Q5_K_S->Q4_K_M) are exercised; and a session wipe drops a job (the exit-wipe
hook `01_PROJECT_DESIGN.md` §4.4 "Live inputs/outputs are wiped on exit").
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image
from starlette.datastructures import UploadFile as StarletteUploadFile

from backend import comfy_driver, config, idle_policy, model_manager, resource_monitor, session
from backend.main import PRODUCTS, app
from backend.products.image_studio import jobs, service, subject_train

client = TestClient(app)

IMAGE_STUDIO_PRODUCT = next(p for p in PRODUCTS if p.id == "image_studio")


# ---------------------------------------------------------------------------
# Helpers + fixtures
# ---------------------------------------------------------------------------


def _png_data_url(width: int = 48, height: int = 48, colour: str = "red") -> str:
    image = Image.new("RGB", (width, height), colour)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _decode_png_size(data_url: str) -> tuple[int, int]:
    data = base64.b64decode(data_url.split(",", 1)[1])
    with Image.open(io.BytesIO(data)) as img:
        assert img.format == "PNG"
        return img.size


@pytest.fixture()
def studio_env(monkeypatch, tmp_path):
    """Fresh Model Manager / idle policy / session / no-GPU VRAM fallback for
    every test, cleaned up after (mirrors tests/test_text_hub.py's chat_env).
    The idle policy is cleared too now that Generate (Task 2.3) registers a
    service-style feature and drives real acquire()/product_left() through it.
    Task 2.7 additions: the shared LoRA store + training-runs dir point at
    tmp, and the trainer's wipe-surviving run registry is emptied."""
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    monkeypatch.setattr(config, "IMAGE_STUDIO_LORAS_DIR", tmp_path / "loras")
    monkeypatch.setattr(config, "IMAGE_STUDIO_TRAIN_RUNS_DIR", tmp_path / "training_runs")
    store = session.get_store()
    monkeypatch.setattr(store, "tmp_root", tmp_path / "session_tmp")
    manager = model_manager.get_manager()
    policy = idle_policy.get_policy()
    manager.release_all()
    policy.clear()
    store.wipe_all()
    with subject_train._runs_lock:
        subject_train._runs.clear()
    yield
    subject_train.cancel_training(reason="test teardown")
    manager.release_all()
    policy.clear()
    store.wipe_all()
    with subject_train._runs_lock:
        subject_train._runs.clear()


def _poll_to_terminal(job_id: str, timeout: float = 5.0) -> dict:
    """Wait for the job's worker thread, then read its final poll payload."""
    assert jobs.join(job_id, timeout=timeout), f"job {job_id} did not finish in {timeout}s"
    response = client.get(f"/api/image_studio/job/{job_id}")
    assert response.status_code == 200
    return response.json()


def _assert_nothing_loaded() -> None:
    status = client.get("/api/models/status").json()
    assert status == {"active_product": None, "loaded_models": [], "estimated_vram_gb": 0.0}
    assert client.get("/api/resources").json()["vram"]["used_gb"] == 0.0


# ---------------------------------------------------------------------------
# Page content -- all modes live (no "coming soon" badge), no CDN/network
# ---------------------------------------------------------------------------


def test_image_studio_page_lists_all_modes():
    response = client.get("/pages/image_studio.html")
    assert response.status_code == 200
    text = response.text
    for name in (
        "Generate", "Edit", "Try-On", "Custom Subject", "Face Swap",
        "Virtual Staging", "Enhance",
    ):
        assert name in text, name
    # The rPPG heart-rate mode was removed on 2026-12-08.
    assert 'data-mode="rppg"' not in text
    assert "/api/image_studio/rppg" not in client.get("/js/image_studio.js").text
    # Every mode is live, so no mode carries the "coming soon" badge any more.
    assert text.count("studio-mode-badge") == 0
    assert "cdn." not in text.lower()
    assert "http://" not in text and "https://" not in text


def test_dashboard_tile_still_links_to_image_studio():
    response = client.get(f"/pages/{IMAGE_STUDIO_PRODUCT.id}.html")
    assert response.status_code == 200
    assert IMAGE_STUDIO_PRODUCT.name in response.text


def test_image_studio_js_served_locally():
    js = client.get("/js/image_studio.js")
    assert js.status_code == 200
    assert "text/javascript" in js.headers["content-type"] or "javascript" in js.headers["content-type"]


def test_generate_pane_wires_control_denoise_and_aspect_presets():
    """Task 2.3 Generate pane additions: the reference structure-control
    selector (depth/canny/pose), the img2img denoise slider, and all five
    aspect-ratio presets from config are offered."""
    text = client.get("/pages/image_studio.html").text
    assert 'id="generate-control"' in text
    for mode in ("depth", "canny", "pose"):
        assert f'value="{mode}"' in text
    assert 'id="generate-denoise"' in text
    for _label, width, height in config.IMAGE_STUDIO_GEN_ASPECT_PRESETS:
        assert f'value="{width}x{height}"' in text


def test_edit_pane_has_mask_brush_and_outpaint_controls():
    """Task 2.4 Edit pane: the inpaint mask-brush canvas (stage + brush-size
    slider + clear), the outpaint toggle + direction picker, and the upscale
    2x/4x factor selector are all present -- no external links."""
    text = client.get("/pages/image_studio.html").text
    for needle in (
        'id="edit-mask-stage"', 'id="edit-brush-size"', 'id="edit-mask-clear"',
        'id="edit-inpaint-paint"', 'id="edit-outpaint-toggle"', 'id="edit-direction"',
        'src="/js/mask_brush.js"',
    ):
        assert needle in text, needle
    # upscale factor options
    assert 'id="edit-upscale-factor"' in text
    assert "cdn." not in text.lower()
    assert "http://" not in text and "https://" not in text


def test_mask_brush_js_served_locally():
    js = client.get("/js/mask_brush.js")
    assert js.status_code == 200
    assert "javascript" in js.headers["content-type"]
    assert "createMaskBrush" in js.text


# ---------------------------------------------------------------------------
# Opening the product / listing LoRAs loads no model (the lazy-load rule)
# ---------------------------------------------------------------------------


def test_opening_the_product_and_listing_loras_loads_nothing(studio_env):
    activate = client.post("/api/products/image_studio/activate")
    assert activate.status_code == 200
    loras = client.get("/api/image_studio/subject/loras")
    assert loras.status_code == 200
    assert loras.json() == {"loras": []}
    _assert_nothing_loaded()


# ---------------------------------------------------------------------------
# Generate (Task 2.3 wires the real fp8/GGUF Flux recipes)
# ---------------------------------------------------------------------------


def test_generate_t2i_round_trips_to_a_decodable_png(studio_env, either_order):
    either_order(jobs)  # KI-158
    response = client.post(
        "/api/image_studio/generate", json={"prompt": "a red fox in a snowy forest"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "generate"
    assert body["status"] in ("pending", "running", "complete")  # KI-158
    job = _poll_to_terminal(body["id"])
    assert job["status"] == "complete"
    assert len(job["images"]) == 1
    img = job["images"][0]
    assert img["mime"] == "image/png"
    assert _decode_png_size(img["data_url"]) == (1024, 1024)
    # Task 2.3: Generate now really loads the fp8 Flux base through the Model
    # Manager and runs the generate_t2i recipe via the driver. At 1024px there
    # is no OOM, so it completes on the fp8 primary.
    assert job["meta"]["variant"] == "primary"
    assert job["meta"]["base"] == "fp8"
    status = client.get("/api/models/status").json()
    assert status["active_product"] == "image_studio"
    assert status["loaded_models"] == ["image_primary"]
    assert 0 < status["estimated_vram_gb"] < 16


def test_generate_rejects_empty_prompt(studio_env):
    response = client.post("/api/image_studio/generate", json={"prompt": "   "})
    assert response.status_code == 422


def test_generate_i2i_requires_an_input_image(studio_env):
    response = client.post(
        "/api/image_studio/generate", json={"mode": "i2i", "prompt": "make it wintery"}
    )
    assert response.status_code == 422


def test_generate_reference_mode_accepts_reference_images(studio_env):
    response = client.post(
        "/api/image_studio/generate",
        json={"mode": "reference", "prompt": "in this style", "images": [_png_data_url()]},
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["meta"]["num_input_images"] == 1


def test_generate_batch_is_clamped_to_the_configured_max(studio_env):
    response = client.post(
        "/api/image_studio/generate", json={"prompt": "clamp test", "batch": 999}
    )
    job = _poll_to_terminal(response.json()["id"])
    assert len(job["images"]) == config.IMAGE_STUDIO_MAX_BATCH


def test_generate_rejects_too_many_images(studio_env):
    too_many = [_png_data_url()] * (config.IMAGE_STUDIO_MAX_IMAGES_PER_REQUEST + 1)
    response = client.post(
        "/api/image_studio/generate",
        json={"mode": "reference", "prompt": "x", "images": too_many},
    )
    assert response.status_code == 422


def test_generate_rejects_undecodable_image(studio_env):
    response = client.post(
        "/api/image_studio/generate",
        json={"mode": "i2i", "prompt": "x", "images": ["data:image/png;base64,not-valid!!"]},
    )
    assert response.status_code == 422


def test_generate_loads_fp8_base_through_the_model_manager(studio_env):
    # The lazy-load rule in its real form: nothing is resident until Submit,
    # then Generate loads the fp8 base (image_primary) and it STAYS resident
    # (service-style: iterative generation keeps it warm) -- VRAM rises on submit.
    _assert_nothing_loaded()
    response = client.post("/api/image_studio/generate", json={"prompt": "a lighthouse"})
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    status = client.get("/api/models/status").json()
    assert status["active_product"] == "image_studio"
    assert status["loaded_models"] == ["image_primary"]
    assert 0 < status["estimated_vram_gb"] < 16
    assert job["meta"]["est_vram_gb"] < 16  # per-sub-mode peak logged on the job


def test_generate_i2i_uses_the_input_image_and_denoise(studio_env):
    response = client.post(
        "/api/image_studio/generate",
        json={
            "mode": "i2i", "prompt": "make it wintery",
            "images": [_png_data_url()], "denoise": 0.4,
        },
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["meta"]["sub_mode"] == "i2i"
    assert job["meta"]["denoise"] == 0.4
    assert job["meta"]["num_input_images"] == 1
    assert job["meta"]["base"] == "fp8"


def test_generate_reference_with_control_mode_round_trips(studio_env):
    response = client.post(
        "/api/image_studio/generate",
        json={
            "mode": "reference", "prompt": "in this style",
            "images": [_png_data_url(), _png_data_url(colour="blue")], "control": "canny",
        },
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["meta"]["control"] == "canny"
    assert job["meta"]["num_input_images"] == 2
    assert job["meta"]["variant"] == "primary"  # 1024px stays on fp8 in mock


def test_generate_reference_oom_falls_back_to_q5ks(studio_env):
    # The documented fp8-edge fallback (design doc §4.3): raising the resolution
    # above the fp8 OOM edge forces the mock to OOM on the fp8 primary, and the
    # driver retries once on the GGUF Q5_K_S variant of the same recipe.
    response = client.post(
        "/api/image_studio/generate",
        json={
            "mode": "reference", "prompt": "in this style", "images": [_png_data_url()],
            "width": 1536, "height": 1536, "control": "depth",
        },
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["meta"]["variant"] == "fallback"
    assert job["meta"]["base"] == "Q5_K_S"
    assert job["meta"]["downgraded"] is True
    # After the downgrade the Model Manager holds ONLY the Q5_K_S base (the fp8
    # was freed first), so peak VRAM never stacked the two bases -- <16GB.
    status = client.get("/api/models/status").json()
    assert status["loaded_models"] == ["image_control"]
    assert status["estimated_vram_gb"] < 16


def test_generate_leaving_the_product_unloads_the_base(studio_env):
    # Generate is service-style: leaving Image Studio (the exit-wipe beacon)
    # unloads its models immediately (backend/idle_policy.py product_left).
    response = client.post("/api/image_studio/generate", json={"prompt": "a sailboat"})
    _poll_to_terminal(response.json()["id"])
    assert client.get("/api/models/status").json()["loaded_models"] == ["image_primary"]
    wipe = client.post("/api/session/wipe", json={"product_id": "image_studio"})
    assert wipe.status_code == 200
    _assert_nothing_loaded()


def test_release_vram_frees_the_generate_base(studio_env):
    client.post("/api/image_studio/generate", json={"prompt": "a canyon"})
    # (poll not required -- acquire already happened in the request handler)
    assert client.get("/api/models/status").json()["loaded_models"] == ["image_primary"]
    assert client.post("/api/vram/release").status_code == 200
    _assert_nothing_loaded()


def test_generate_returns_503_when_the_base_fails_to_load(studio_env, monkeypatch):
    # The documented error contract: a real load failure (missing weights /
    # ComfyUI portable) surfaces as a clean 503 before the job starts. Force it
    # by making the Model Manager's acquire raise a ComfyError.
    from backend import comfy_driver as cd

    manager = model_manager.get_manager()

    def boom(*_args, **_kwargs):
        raise cd.ComfyFilesMissingError("ComfyUI portable missing")

    monkeypatch.setattr(manager, "acquire", boom)
    response = client.post("/api/image_studio/generate", json={"prompt": "x"})
    assert response.status_code == 503
    assert "ComfyUI portable missing" in response.json()["detail"]
    _assert_nothing_loaded()


@pytest.mark.parametrize("photo, expected", [
    ((1216, 832), (1216, 832)),    # fits: as it is
    ((1200, 800), (1200, 800)),
    ((4032, 3024), (1168, 880)),   # a phone photo: the same shape, about a megapixel
    ((3024, 4032), (880, 1168)),
    ((640, 480), (640, 480)),      # not enlarged
    ((200, 150), (336, 256)),      # except to the mode's smallest edge
    ((6000, 900), (2048, 304)),    # nor beyond its longest one
    ((6000, 300), (2048, 256)),    # both: what is too much is cropped
])
def test_i2i_takes_its_size_from_the_photo(studio_env, photo, expected):
    """KI-226: the photo was squeezed into a square."""
    response = client.post("/api/image_studio/generate", json={
        "mode": "i2i", "prompt": "x", "images": [_png_data_url(*photo)]})
    job = _poll_to_terminal(response.json()["id"])
    assert (job["meta"]["width"], job["meta"]["height"]) == expected
    assert _decode_png_size(job["images"][0]["data_url"]) == expected


def test_i2i_crops_to_a_size_the_user_picks(studio_env):
    response = client.post("/api/image_studio/generate", json={
        "mode": "i2i", "prompt": "x", "images": [_png_data_url(900, 600)], "width": 832, "height": 1216})
    job = _poll_to_terminal(response.json()["id"])
    assert (job["meta"]["width"], job["meta"]["height"]) == (832, 1216)
    for base in ("fp8", "q5ks"):
        resize = [n for n in service._load_generate_workflow(_make_spec("i2i"), base).values()
                  if n["class_type"] == "ImageScale"]
        assert [n["inputs"]["crop"] for n in resize] == ["center"], base


def test_without_a_photo_to_go_by_the_default_size_stays(studio_env):
    for payload in ({"prompt": "x"}, {"prompt": "x", "mode": "reference", "images": [_png_data_url(900, 600)]}):
        job = _poll_to_terminal(client.post("/api/image_studio/generate", json=payload).json()["id"])
        assert (job["meta"]["width"], job["meta"]["height"]) == (1024, 1024)


def _phone_photo_data_url(width: int, height: int) -> str:
    """Shown `width` x `height`, stored lying on its side with a note to turn it."""
    image = Image.new("RGB", (height, width), "teal")
    exif = image.getexif()
    exif[0x0112] = 6
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif.tobytes())
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


@pytest.mark.parametrize("path, payload, expected", [
    ("generate", {"mode": "i2i", "prompt": "x"}, (480, 640)),
    ("inpaint", {"mask": _png_data_url(480, 640), "prompt": "x"}, (480, 640)),
    ("removebg", {"replace": True, "prompt": "a beach"}, (480, 640)),
    ("upscale", {"scale": 2}, (960, 1280)),
])
def test_a_phone_photo_taken_upright_stays_upright(studio_env, path, payload, expected):
    """KI-207: the size was read before the turn that ComfyUI then makes, so an upright
    photo was squeezed into a lying one."""
    photo = _phone_photo_data_url(480, 640)
    payload = {**payload, "images": [photo]} if path == "generate" else {**payload, "image": photo}
    response = client.post(f"/api/image_studio/{path}", json=payload)
    assert response.status_code == 200, response.text
    job = _poll_to_terminal(response.json()["id"])
    assert _decode_png_size(job["images"][0]["data_url"]) == expected


def test_a_try_on_photo_taken_upright_stays_upright(studio_env):
    _, _, size = service._decode_uploaded_image(_phone_photo_data_url(480, 640))
    assert service._tryon_working_size(size) == (480, 640)


def test_generate_i2i_denoise_zero_is_preserved_not_defaulted(studio_env):
    # denoise=0.0 is a valid identity request; it must NOT be treated as
    # "missing" and replaced with the default (the `is not None` contract).
    response = client.post(
        "/api/image_studio/generate",
        json={"mode": "i2i", "prompt": "x", "images": [_png_data_url()], "denoise": 0.0},
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["meta"]["denoise"] == 0.0


def test_generate_reference_rejects_more_than_two_images(studio_env):
    three = [_png_data_url()] * 3
    response = client.post(
        "/api/image_studio/generate",
        json={"mode": "reference", "prompt": "x", "images": three},
    )
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# Edit -- inpaint/outpaint, background removal/replace, upscale, face restore
# (Task 2.4 wires the real FLUX.1-Fill / BiRefNet / Real-ESRGAN / GFPGAN recipes)
# ---------------------------------------------------------------------------


def _loaded_models() -> list[str]:
    return client.get("/api/models/status").json()["loaded_models"]


def _est_vram() -> float:
    return client.get("/api/models/status").json()["estimated_vram_gb"]


# -- inpaint / outpaint (FLUX.1-Fill-dev fp8) -------------------------------


def test_inpaint_round_trips_and_loads_the_fill_base(studio_env):
    response = client.post(
        "/api/image_studio/inpaint",
        json={"image": _png_data_url(128, 128), "mask": _png_data_url(128, 128, "white"),
              "prompt": "add a hat"},
    )
    assert response.status_code == 200
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["mode"] == "inpaint"
    assert len(job["images"]) == 1
    # Inpaint runs on the FLUX.1-Fill-dev fp8 base (NOT base-independent).
    assert job["meta"]["base_independent"] is False
    assert _loaded_models() == ["image_inpaint"]
    assert 0 < _est_vram() < 16


def test_inpaint_requires_a_painted_mask(studio_env):
    # The whole point of inpaint is it respects the painted region precisely --
    # a missing mask is a 422, not a silent full-image edit (use outpaint to
    # extend the canvas instead).
    response = client.post(
        "/api/image_studio/inpaint", json={"image": _png_data_url(), "prompt": "x"}
    )
    assert response.status_code == 422
    _assert_nothing_loaded()


def test_outpaint_extends_the_canvas_in_the_chosen_direction(studio_env):
    response = client.post(
        "/api/image_studio/inpaint",
        json={"image": _png_data_url(128, 128), "outpaint": True, "direction": "left"},
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["mode"] == "outpaint"
    assert job["meta"]["direction"] == "left"
    width, height = _decode_png_size(job["images"][0]["data_url"])
    assert width > height  # widened left/right from a square input
    assert _loaded_models() == ["image_inpaint"]  # Fill base, no fallback


def test_outpaint_needs_no_mask(studio_env):
    # Outpaint generates its own mask from the padding, so it works without a
    # painted mask (unlike inpaint).
    response = client.post(
        "/api/image_studio/inpaint",
        json={"image": _png_data_url(64, 96), "outpaint": True, "direction": "all"},
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["mode"] == "outpaint"


def test_inpaint_rejects_undecodable_image(studio_env):
    response = client.post(
        "/api/image_studio/inpaint", json={"image": "data:image/png;base64,####"}
    )
    assert response.status_code == 422


# -- background removal / replacement ---------------------------------------


def test_removebg_requires_a_prompt_when_replacing(studio_env):
    response = client.post(
        "/api/image_studio/removebg", json={"image": _png_data_url(), "replace": True}
    )
    assert response.status_code == 422


def test_removebg_runs_base_independent_with_the_flux_base_unloaded(studio_env):
    # The Task-2.4 "Done when": bg removal (BiRefNet) runs with NO Flux base --
    # the meter shows only the small BiRefNet tool, never the 11GB Fill/Flux base.
    response = client.post("/api/image_studio/removebg", json={"image": _png_data_url()})
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["mode"] == "removebg"
    assert job["meta"]["base_independent"] is True
    assert _loaded_models() == ["image_removebg"]
    assert _est_vram() < 2  # ~1GB BiRefNet, nowhere near the 11GB Fill base


def test_replacebg_chains_birefnet_and_the_fill_base(studio_env):
    response = client.post(
        "/api/image_studio/removebg",
        json={"image": _png_data_url(), "replace": True, "prompt": "a beach at sunset"},
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["mode"] == "replacebg"
    assert job["meta"]["base_independent"] is False
    # Removal (BiRefNet) + Fill re-composition are both resident, and still <16GB.
    assert set(_loaded_models()) == {"image_removebg", "image_inpaint"}
    assert _est_vram() < 16


# -- upscale (Real-ESRGAN, base-independent) --------------------------------


def test_upscale_scales_the_output_dimensions(studio_env):
    response = client.post(
        "/api/image_studio/upscale", json={"image": _png_data_url(50, 50), "scale": 4}
    )
    job = _poll_to_terminal(response.json()["id"])
    assert _decode_png_size(job["images"][0]["data_url"]) == (200, 200)


def test_upscale_runs_base_independent_never_pulling_the_flux_base(studio_env):
    # "plain upscale never pulls 11GB of fp8 into VRAM" (Task 2.4 "Done when"):
    # upscale loads ONLY the small Real-ESRGAN tool.
    response = client.post(
        "/api/image_studio/upscale", json={"image": _png_data_url(64, 64), "scale": 2}
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["meta"]["base_independent"] is True
    assert _loaded_models() == ["image_upscale"]
    assert _est_vram() < 2  # ~0.5GB Real-ESRGAN, never the 11GB base


def test_upscale_rejects_an_unsupported_factor(studio_env):
    response = client.post(
        "/api/image_studio/upscale", json={"image": _png_data_url(), "scale": 3}
    )
    assert response.status_code == 422


# -- face restore (GFPGAN, base-independent) --------------------------------


def test_facerestore_clamps_strength_into_range(studio_env):
    response = client.post(
        "/api/image_studio/facerestore", json={"image": _png_data_url(), "strength": 5.0}
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["meta"]["strength"] == 1.0


def test_facerestore_runs_base_independent_with_the_flux_base_unloaded(studio_env):
    response = client.post(
        "/api/image_studio/facerestore", json={"image": _png_data_url(), "strength": 0.6}
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["meta"]["base_independent"] is True
    assert _loaded_models() == ["image_facerestore"]
    assert _est_vram() < 2  # ~1GB GFPGAN, never the 11GB base


@pytest.mark.parametrize("path, payload", [
    ("generate", {"prompt": "a red barn", "seed": 4242, "aspect": "square"}),
    ("upscale", {"scale": 2}),
    ("removebg", {}),
    ("facerestore", {"strength": 0.6}),
])
def test_the_same_picture_can_be_asked_for_twice_in_a_row(studio_env, path, payload):
    """KI-243 (machine 3, 2026-12-16): the second of two identical requests failed
    with "404 Not Found", because ComfyUI named a file the app had deleted."""
    if path != "generate":
        payload = {**payload, "image": _png_data_url(64, 64)}
    for _ in range(3):
        response = client.post(f"/api/image_studio/{path}", json=payload)
        assert response.status_code == 200, response.text
        job = _poll_to_terminal(response.json()["id"])
        assert job["status"] == "complete", job["error"]
        assert len(job["images"]) == 1


# -- cross-sub-mode model management -----------------------------------------


def test_switching_to_a_base_independent_tool_unloads_the_fill_base(studio_env):
    # The critical guarantee: after an inpaint (11GB Fill base resident),
    # switching to a base-independent tool UNLOADS the Fill base first, so the
    # meter never shows a stale 11GB footprint next to the 0.5GB upscaler.
    inpaint = client.post(
        "/api/image_studio/inpaint",
        json={"image": _png_data_url(96, 96), "mask": _png_data_url(96, 96, "white")},
    )
    _poll_to_terminal(inpaint.json()["id"])
    assert _loaded_models() == ["image_inpaint"]

    upscale = client.post("/api/image_studio/upscale", json={"image": _png_data_url(64, 64)})
    _poll_to_terminal(upscale.json()["id"])
    assert _loaded_models() == ["image_upscale"]  # Fill base gone
    assert _est_vram() < 2


def test_switching_from_generate_to_an_edit_tool_swaps_the_base(studio_env):
    # Generate leaves the fp8 base warm; a base-independent Edit submit must
    # unload it (the meter drops from ~14.5GB to ~0.5GB), not stack it.
    gen = client.post("/api/image_studio/generate", json={"prompt": "a lighthouse"})
    _poll_to_terminal(gen.json()["id"])
    assert _loaded_models() == ["image_primary"]

    upscale = client.post("/api/image_studio/upscale", json={"image": _png_data_url()})
    _poll_to_terminal(upscale.json()["id"])
    assert _loaded_models() == ["image_upscale"]
    assert _est_vram() < 2


def test_leaving_the_product_unloads_edit_models(studio_env):
    response = client.post("/api/image_studio/upscale", json={"image": _png_data_url()})
    _poll_to_terminal(response.json()["id"])
    assert _loaded_models() == ["image_upscale"]
    wipe = client.post("/api/session/wipe", json={"product_id": "image_studio"})
    assert wipe.status_code == 200
    _assert_nothing_loaded()


def test_release_vram_frees_edit_models(studio_env):
    client.post("/api/image_studio/inpaint",
                json={"image": _png_data_url(96, 96), "mask": _png_data_url(96, 96, "white")})
    assert _loaded_models() == ["image_inpaint"]
    assert client.post("/api/vram/release").status_code == 200
    _assert_nothing_loaded()


def test_edit_returns_503_when_models_fail_to_load(studio_env, monkeypatch):
    # A real load failure (missing weights / ComfyUI portable) surfaces as a
    # clean 503 before the job starts (mirrors Generate's contract).
    from backend import comfy_driver as cd

    manager = model_manager.get_manager()

    def boom(*_args, **_kwargs):
        raise cd.ComfyFilesMissingError("ComfyUI portable missing")

    monkeypatch.setattr(manager, "acquire", boom)
    response = client.post("/api/image_studio/upscale", json={"image": _png_data_url()})
    assert response.status_code == 503
    assert "ComfyUI portable missing" in response.json()["detail"]


# -- recipe structure (pure-Python; no round-trip, no Model Manager) ---------


def test_every_edit_recipe_parses_validates_and_is_injectable():
    from pathlib import Path

    from backend import comfy_driver as cd

    fake = Path("input.png")
    plans = [
        service._build_inpaint_plan(fake, fake, "a hat", (800, 600)),
        service._build_outpaint_plan(fake, "extend the scene", "left", (800, 600)),
        service._build_removebg_plan(fake),
        service._build_replacebg_plan(fake, "a beach", (800, 600)),
        service._build_upscale_plan(fake, 4, (50, 50)),
        service._build_facerestore_plan(fake, 0.7),
    ]
    for plan in plans:
        workflow = cd.load_workflow(plan.workflow_path)
        injected = cd.inject_params(workflow, plan.params)
        # Every input-image selector must resolve to a real node...
        for selector in plan.input_images:
            cd.resolve_node(injected, selector)
        # ...and every referenced model file must be in the offline manifest.
        cd.validate_workflow(injected, strict_models=True)


def test_replacebg_grows_and_feathers_the_background_mask():
    # KI-121, the owner's pick from the 2026-12-12 sheet: KJNodes' GrowMaskWithBlur
    # between the inverted BiRefNet mask and the Fill conditioning, grown 32 px in
    # towards the person and feathered 16 (working-size pixels).
    from pathlib import Path

    from backend import comfy_driver as cd

    assert config.IMAGE_STUDIO_EDIT_REPLACEBG_MASK_GROW_PX == 32
    assert config.IMAGE_STUDIO_EDIT_REPLACEBG_MASK_FEATHER_PX == 16.0
    workflow = cd.load_workflow(service.WORKFLOWS_DIR / "replacebg.json")
    soften = cd.resolve_node(workflow, "title:Soften Background Mask")
    region = cd.resolve_node(workflow, "title:Background Region")
    fill = cd.resolve_node(workflow, "title:Fill Inpaint Conditioning")
    assert workflow[soften]["class_type"] == "GrowMaskWithBlur"
    assert workflow[region]["class_type"] == "InvertMask"
    assert workflow[soften]["inputs"]["mask"] == [region, 0]
    assert workflow[fill]["inputs"]["mask"] == [soften, 0]
    assert (workflow[soften]["inputs"]["expand"], workflow[soften]["inputs"]["blur_radius"]) == (32, 16.0)
    # The plan injects the config values, so the env overrides reach the recipe.
    plan = service._build_replacebg_plan(Path("input.png"), "a beach", (800, 600))
    injected = cd.inject_params(workflow, plan.params)
    assert (injected[soften]["inputs"]["expand"], injected[soften]["inputs"]["blur_radius"]) == (32, 16.0)


def test_replacebg_puts_the_clean_cut_out_back_over_the_new_scene():
    """KI-232: Fill repaints the person's edge too, and left white haze and ragged jeans.
    Wedding's replace-background runs the same file."""
    from backend import comfy_driver as cd
    from backend.products.atelier.wedding import photo_tools

    path = service.WORKFLOWS_DIR / "replacebg.json"
    workflow = cd.load_workflow(path)
    node = lambda title: cd.resolve_node(workflow, f"title:{title}")  # noqa: E731
    paste = workflow[node("Put The Subject Back")]
    assert paste["class_type"] == "ImageCompositeMasked"
    cut_out = node("Remove Background")
    # The cut-out and its own mask, not the one grown and softened for Fill.
    assert paste["inputs"] == {"destination": [node("VAE Decode"), 0], "source": [cut_out, 0],
                               "mask": [cut_out, 1], "x": 0, "y": 0, "resize_source": False}
    assert workflow[node("Save")]["inputs"]["images"] == [node("Put The Subject Back"), 0]
    assert photo_tools._replacebg_pass(path, "a beach", (800, 600)).workflow == path  # noqa: SLF001


def test_replacebg_mask_softening_follows_config(monkeypatch):
    from pathlib import Path

    monkeypatch.setattr(config, "IMAGE_STUDIO_EDIT_REPLACEBG_MASK_GROW_PX", 0)
    monkeypatch.setattr(config, "IMAGE_STUDIO_EDIT_REPLACEBG_MASK_FEATHER_PX", 0.0)
    plan = service._build_replacebg_plan(Path("input.png"), "a beach", (800, 600))
    assert plan.params["title:Soften Background Mask"] == {"expand": 0, "blur_radius": 0.0}


def test_base_independent_edit_recipes_load_no_flux_checkpoint():
    # The design's hard rule (§4.2b): BiRefNet / Real-ESRGAN / GFPGAN are
    # base-independent -- their recipes must NOT reference any Flux base file.
    from backend import comfy_driver as cd

    for name in ("removebg", "upscale", "facerestore"):
        workflow = cd.load_workflow(service.WORKFLOWS_DIR / f"{name}.json")
        files = {r.filename for r in cd.collect_model_references(workflow)}
        assert not any("flux1-dev" in f or "flux1-fill" in f for f in files), (name, files)


def test_fill_edit_recipes_use_the_fill_base():
    from backend import comfy_driver as cd

    for name in ("inpaint", "outpaint", "replacebg"):
        workflow = cd.load_workflow(service.WORKFLOWS_DIR / f"{name}.json")
        files = {r.filename for r in cd.collect_model_references(workflow)}
        assert "flux1-fill-dev-fp8.safetensors" in files, (name, files)
        # It must NOT accidentally pull the plain Flux.1-dev base.
        assert "flux1-dev-fp8.safetensors" not in files, (name, files)


def test_upscale_plan_picks_the_scale_matched_realesrgan_model():
    from pathlib import Path

    fake = Path("input.png")
    plan2 = service._build_upscale_plan(fake, 2, (100, 100))
    plan4 = service._build_upscale_plan(fake, 4, (100, 100))
    assert plan2.params["title:Load Upscaler"]["model_name"] == "RealESRGAN_x2plus.pth"
    assert plan4.params["title:Load Upscaler"]["model_name"] == "RealESRGAN_x4plus.pth"
    assert plan2.params["title:Resize To Target"] == {"width": 200, "height": 200}


def test_edit_working_size_rounds_to_multiple_of_16_within_the_max_edge():
    # A big input is clamped to the Fill max edge, each edge floored to /16.
    width, height = service._edit_working_size((4000, 3000))
    assert max(width, height) <= config.IMAGE_STUDIO_EDIT_FILL_MAX_EDGE
    assert width % 16 == 0 and height % 16 == 0
    assert abs((width / height) - (4000 / 3000)) < 0.05


def test_outpaint_pads_grow_the_requested_side():
    left, top, right, bottom = service._outpaint_pads(512, 512, "left")
    assert left > 0 and top == 0 and right == 0 and bottom == 0
    # "all" grows every side.
    pads = service._outpaint_pads(512, 512, "all")
    assert all(p > 0 for p in pads)


# ---------------------------------------------------------------------------
# Try-On (Task 2.6 wires CatVTON-Flux on FLUX.1-Fill-dev)
# ---------------------------------------------------------------------------


def test_tryon_round_trips_and_loads_the_fill_base(studio_env):
    # Try-On runs on the FLUX.1-Fill-dev fp8 base (image_inpaint, shared with
    # Edit) + the CatVTON LoRA (attached inside the workflow, not its own MM row);
    # the meter shows only the Fill footprint -- <16GB (Task-2.6 "Done when").
    response = client.post(
        "/api/image_studio/tryon",
        json={"person_image": _png_data_url(64, 96), "garment_image": _png_data_url(48, 48)},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "tryon"
    job = _poll_to_terminal(body["id"])
    assert job["status"] == "complete"
    assert len(job["images"]) == 1
    assert job["images"][0]["mime"] == "image/png"
    assert job["meta"]["category"] == "upper"  # the default
    assert job["meta"]["mask_source"] == "auto"  # no manual mask -> auto-detect
    assert job["meta"]["base"] == "FLUX.1-Fill-dev fp8 + CatVTON LoRA"
    assert _loaded_models() == ["image_inpaint"]
    assert 0 < _est_vram() < 16
    assert job["meta"]["est_vram_gb"] < 16


@pytest.mark.parametrize("garment, kept", [((600, 600), False), ((480, 720), True)])
def test_tryon_gives_the_recipe_the_garment_in_its_own_shape(studio_env, monkeypatch, garment, kept):
    """KI-208: the recipe stretches the garment's picture to the person's size, so it
    must have that shape before. Nothing else changes."""
    seen = {}
    real = comfy_driver.run_workflow

    def spy(workflow, params=None, **kwargs):
        if Path(workflow).name == "tryon.json":
            seen.update(params=params, images={
                title: np.asarray(Image.open(path).convert("RGB")).astype(int)
                for title, path in kwargs["input_images"].items()})
        return real(workflow, params, **kwargs)

    monkeypatch.setattr(comfy_driver, "run_workflow", spy)
    response = client.post("/api/image_studio/tryon", json={
        "person_image": _png_data_url(480, 720), "garment_image": _png_data_url(*garment),
        "mask": _png_data_url(480, 720, "white"),
    })
    assert _poll_to_terminal(response.json()["id"])["status"] == "complete"
    picture = seen["images"]["title:Garment Image"]
    assert picture.shape[:2] == (720, 480)
    white = (picture == 255).all(2)
    if kept:
        assert not white.any()
    else:  # 480x480 in the middle of 480x720
        assert white[:120].all() and white[600:].all() and not white[120:600].any()
    assert seen["images"]["title:Person Image"].shape[:2] == (720, 480)
    assert seen["images"]["title:Mask Image"].shape[:2] == (720, 480)
    for title in ("Resize Person", "Resize Garment", "Resize Mask", "Crop Person"):
        assert seen["params"][f"title:{title}"] == {"width": 480, "height": 720}
    assert seen["params"]["title:Combined Zero Mask"] == {"width": 960, "height": 720}


def _watch_tryon(monkeypatch):
    """The text of every try-on, and the models in the order they were loaded."""
    texts, loaded = [], []
    real_run, real_acquire = comfy_driver.run_workflow, service._acquire_edit_models

    def run(workflow, params=None, **kwargs):
        if kwargs.get("workflow_name") == "tryon":
            texts.append(params["title:Positive Prompt"]["text"])
        return real_run(workflow, params, **kwargs)

    def acquire(manager, keys):
        loaded.extend(keys)
        return real_acquire(manager, keys)

    monkeypatch.setattr(comfy_driver, "run_workflow", run)
    monkeypatch.setattr(service, "_acquire_edit_models", acquire)
    return texts, loaded


def _tryon(**extra):
    response = client.post("/api/image_studio/tryon", json={
        "person_image": _png_data_url(64, 96), "garment_image": _png_data_url(48, 48, "red"), **extra})
    assert response.status_code == 200, response.text
    return _poll_to_terminal(response.json()["id"])


def test_the_try_on_says_what_the_user_wrote_about_the_garment(studio_env, monkeypatch):
    """KI-248: the page always sent "the upper-body garment", also for a garment designed
    there from the user's own words; a red striped top came out as a white T-shirt."""
    texts, loaded = _watch_tryon(monkeypatch)
    job = _tryon(description=" A red striped cotton top, long sleeves. ")
    assert job["status"] == "complete"
    assert texts == ["a photo of a person wearing the red striped cotton top, long sleeves, natural fit, photorealistic"]
    assert loaded == ["image_inpaint"]  # nothing to read
    assert job["meta"]["described_by"] == "the user"


def test_without_words_the_photo_reader_describes_the_garment(studio_env, monkeypatch):
    texts, loaded = _watch_tryon(monkeypatch)
    job = _tryon()
    assert job["status"] == "complete"
    assert loaded == ["vlm", "vlm", "image_inpaint"]  # loaded before the job, asked in it, then swapped
    assert job["meta"]["described_by"] == "photo reader"
    assert job["meta"]["garment_description"] == "red upper-body garment"  # the stand-in's
    assert "wearing the red upper-body garment," in texts[0] and job["meta"]["prompt"] == texts[0]
    assert _loaded_models() == ["image_inpaint"]
    # The same garment again: the answer is there already, and the model stays loaded.
    del loaded[:]
    assert _tryon()["status"] == "complete"
    assert "vlm" not in loaded and texts[1] == texts[0]


@pytest.mark.parametrize("broken", ["load", "ask", "answer"])
def test_the_try_on_runs_without_the_photo_reader(studio_env, monkeypatch, broken):
    from backend.products.image_studio.virtual_staging import describe

    if broken == "load":
        real = model_manager.ModelManager.acquire

        def acquire(self, product_id, keys, **kwargs):
            if "vlm" in keys:
                raise RuntimeError("the reader does not start")
            return real(self, product_id, keys, **kwargs)

        monkeypatch.setattr(model_manager.ModelManager, "acquire", acquire)
    else:
        def ask(prompt, image):
            if broken == "ask":
                raise RuntimeError("the reader went away")
            return "I'm sorry, I can't help with that."

        monkeypatch.setattr(describe, "_ask", ask)
        monkeypatch.setattr(service.garment_words, "_by_colour", lambda *_a: "")
    texts, _loaded = _watch_tryon(monkeypatch)
    job = _tryon(category="lower")
    assert job["status"] == "complete", job["error"]
    assert "wearing the lower-body garment," in texts[0]
    assert job["meta"]["described_by"] == "nobody"
    assert _loaded_models() == ["image_inpaint"]


def test_a_whole_text_of_its_own_still_wins(studio_env, monkeypatch):
    texts, loaded = _watch_tryon(monkeypatch)
    assert _tryon(prompt="a person in a blue coat", description="red top")["status"] == "complete"
    assert texts == ["a person in a blue coat"] and loaded == ["image_inpaint"]


def test_tryon_requires_both_images(studio_env):
    response = client.post(
        "/api/image_studio/tryon", json={"person_image": _png_data_url()}
    )
    assert response.status_code == 422


def test_tryon_rejects_an_undecodable_garment(studio_env):
    response = client.post(
        "/api/image_studio/tryon",
        json={"person_image": _png_data_url(), "garment_image": "data:image/png;base64,##"},
    )
    assert response.status_code == 422
    _assert_nothing_loaded()


def test_tryon_honours_the_garment_category(studio_env):
    response = client.post(
        "/api/image_studio/tryon",
        json={
            "person_image": _png_data_url(64, 96), "garment_image": _png_data_url(),
            "category": "lower",
        },
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["meta"]["category"] == "lower"


def test_tryon_rejects_an_unknown_category(studio_env):
    response = client.post(
        "/api/image_studio/tryon",
        json={
            "person_image": _png_data_url(), "garment_image": _png_data_url(),
            "category": "hat",
        },
    )
    assert response.status_code == 422
    _assert_nothing_loaded()


def test_tryon_uses_a_supplied_manual_mask(studio_env):
    # The manual fallback: a painted mask (from the Task 2.4 canvas) is used
    # directly instead of auto-detecting the clothing region.
    response = client.post(
        "/api/image_studio/tryon",
        json={
            "person_image": _png_data_url(64, 96), "garment_image": _png_data_url(),
            "mask": _png_data_url(64, 96, "white"),
        },
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["meta"]["mask_source"] == "manual"
    assert _loaded_models() == ["image_inpaint"]


def test_tryon_reuses_the_fill_base_shared_with_edit(studio_env):
    # Try-on and inpaint share the FLUX.1-Fill-dev base (image_inpaint): an
    # inpaint then a try-on keep exactly that one base resident, never stacking.
    inpaint = client.post(
        "/api/image_studio/inpaint",
        json={"image": _png_data_url(96, 96), "mask": _png_data_url(96, 96, "white")},
    )
    _poll_to_terminal(inpaint.json()["id"])
    assert _loaded_models() == ["image_inpaint"]
    tryon = client.post(
        "/api/image_studio/tryon",
        json={"person_image": _png_data_url(64, 96), "garment_image": _png_data_url()},
    )
    _poll_to_terminal(tryon.json()["id"])
    assert _loaded_models() == ["image_inpaint"]
    assert _est_vram() < 16


def test_switching_from_generate_to_tryon_swaps_the_base(studio_env):
    # Generate leaves the fp8 base (image_primary) warm; a try-on submit must
    # UNLOAD it and load the Fill base (image_inpaint) -- never stack the two.
    gen = client.post("/api/image_studio/generate", json={"prompt": "a lighthouse"})
    _poll_to_terminal(gen.json()["id"])
    assert _loaded_models() == ["image_primary"]
    tryon = client.post(
        "/api/image_studio/tryon",
        json={"person_image": _png_data_url(64, 96), "garment_image": _png_data_url()},
    )
    _poll_to_terminal(tryon.json()["id"])
    assert _loaded_models() == ["image_inpaint"]  # fp8 gone, Fill resident
    assert _est_vram() < 16


def test_leaving_the_product_unloads_the_tryon_base(studio_env):
    response = client.post(
        "/api/image_studio/tryon",
        json={"person_image": _png_data_url(64, 96), "garment_image": _png_data_url()},
    )
    _poll_to_terminal(response.json()["id"])
    assert _loaded_models() == ["image_inpaint"]
    wipe = client.post("/api/session/wipe", json={"product_id": "image_studio"})
    assert wipe.status_code == 200
    _assert_nothing_loaded()


def test_release_vram_frees_the_tryon_base(studio_env):
    client.post(
        "/api/image_studio/tryon",
        json={"person_image": _png_data_url(64, 96), "garment_image": _png_data_url(),
              "description": "red shirt"},
    )
    assert _loaded_models() == ["image_inpaint"]
    assert client.post("/api/vram/release").status_code == 200
    _assert_nothing_loaded()


def test_tryon_returns_503_when_the_base_fails_to_load(studio_env, monkeypatch):
    from backend import comfy_driver as cd

    manager = model_manager.get_manager()

    def boom(*_args, **_kwargs):
        raise cd.ComfyFilesMissingError("ComfyUI portable missing")

    monkeypatch.setattr(manager, "acquire", boom)
    response = client.post(
        "/api/image_studio/tryon",
        json={"person_image": _png_data_url(), "garment_image": _png_data_url()},
    )
    assert response.status_code == 503
    assert "ComfyUI portable missing" in response.json()["detail"]
    _assert_nothing_loaded()


# -- the automatic mask preview (POST /tryon/mask) --------------------------


def test_tryon_mask_preview_returns_a_binary_mask_and_loads_nothing(studio_env):
    # The auto mask preview (design: "automatic first"): returns the agnostic
    # mask so the UI can show it -- and, crucially, loads NO Fill base (previewing
    # a mask never pulls the 11GB base; in mock it is a pure-Pillow geometric mask).
    response = client.post(
        "/api/image_studio/tryon/mask",
        json={"person_image": _png_data_url(80, 120), "category": "upper"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["category"] == "upper"
    assert (body["width"], body["height"]) == (80, 120)
    assert _decode_png_size(body["mask"]) == (80, 120)  # mask lines up with the person
    # The mask is a real black/white agnostic mask: some clothing pixels white.
    data = base64.b64decode(body["mask"].split(",", 1)[1])
    with Image.open(io.BytesIO(data)) as img:
        greyscale = img.convert("L")
        white = sum(1 for px in greyscale.tobytes() if px > 200)
    total = 80 * 120
    assert 0 < white < total  # neither empty nor the whole image
    _assert_nothing_loaded()


def test_tryon_mask_preview_rejects_an_unknown_category(studio_env):
    response = client.post(
        "/api/image_studio/tryon/mask",
        json={"person_image": _png_data_url(), "category": "shoes"},
    )
    assert response.status_code == 422


def test_tryon_mask_bands_differ_by_category(studio_env):
    # upper vs lower cover different vertical regions of the person -> different masks.
    def white_rows(category):
        body = client.post(
            "/api/image_studio/tryon/mask",
            json={"person_image": _png_data_url(60, 200), "category": category},
        ).json()
        data = base64.b64decode(body["mask"].split(",", 1)[1])
        with Image.open(io.BytesIO(data)) as img:
            grey = img.convert("L")
            pixels = list(grey.tobytes())
        rows = [y for y in range(200) if any(pixels[y * 60 + x] > 200 for x in range(60))]
        return rows

    upper = white_rows("upper")
    lower = white_rows("lower")
    assert upper and lower
    # the upper band sits higher on the body than the lower band
    assert (sum(upper) / len(upper)) < (sum(lower) / len(lower))


# -- recipe structure (pure-Python; no round-trip, no Model Manager) ---------


def test_tryon_recipe_uses_the_fill_base_and_the_catvton_lora():
    from backend import comfy_driver as cd

    workflow = cd.load_workflow(service.WORKFLOWS_DIR / "tryon.json")
    cd.validate_workflow(workflow, strict_models=True)
    files = {r.filename for r in cd.collect_model_references(workflow)}
    assert "flux1-fill-dev-fp8.safetensors" in files
    assert "catvton-flux-lora.safetensors" in files
    # It must NOT pull the plain Flux.1-dev base (try-on is a Fill task).
    assert "flux1-dev-fp8.safetensors" not in files
    # The CatVTON LoRA is applied via a LoraLoaderModelOnly node.
    assert any(n.get("class_type") == "LoraLoaderModelOnly" for n in workflow.values())


def test_tryon_mask_recipe_parses_validates_and_loads_no_flux_base():
    from backend import comfy_driver as cd

    workflow = cd.load_workflow(service.WORKFLOWS_DIR / "tryon_mask.json")
    cd.validate_workflow(workflow, strict_models=True)
    files = {r.filename for r in cd.collect_model_references(workflow)}
    # The automasker is base-independent: SCHP + DensePose, never a Flux base.
    assert not any("flux1-" in f for f in files), files
    cd.resolve_node(workflow, "title:Cloth Type")
    cd.resolve_node(workflow, "title:Person Image")


def test_tryon_plan_injects_into_real_nodes(tmp_path):
    from backend import comfy_driver as cd

    garment = tmp_path / "garment.png"
    Image.new("RGB", (64, 64), "teal").save(garment)
    plan = service._build_tryon_plan(
        Path("person.png"), garment, None, "upper", "a person wearing it", (600, 900))
    workflow = cd.load_workflow(service.WORKFLOWS_DIR / "tryon.json")
    injected = cd.inject_params(workflow, plan.params)
    for selector in ("title:Person Image", "title:Garment Image", "title:Mask Image"):
        cd.resolve_node(injected, selector)
    cd.validate_workflow(injected, strict_models=True)
    # The combined zero-mask canvas is twice the person working width (the concat).
    assert injected[cd.resolve_node(injected, "title:Combined Zero Mask")]["inputs"]["width"] == plan.width * 2


def test_tryon_working_size_rounds_to_16_within_the_max_edge():
    width, height = service._tryon_working_size((4000, 6000))
    assert max(width, height) <= config.IMAGE_STUDIO_TRYON_MAX_EDGE
    assert width % 16 == 0 and height % 16 == 0
    assert abs((width / height) - (4000 / 6000)) < 0.05


# -- pane + JS ---------------------------------------------------------------


def test_edit_pane_hints_for_inpaint_and_replace_background():
    """KI-121 (owner's decision 2026-12-11): Fill follows the photo over a short
    prompt, so the Edit pane asks for a full description next to both prompts."""
    text = client.get("/pages/image_studio.html").text
    inpaint = text.index('id="edit-inpaint-prompt-hint"')
    assert 'aria-describedby="edit-inpaint-prompt-hint"' in text
    assert "full sentence" in text[inpaint:inpaint + 400]
    bg = text.index('id="edit-bg-prompt-hint"')
    assert 'aria-describedby="edit-bg-prompt-hint"' in text
    assert "Describe the whole new scene, including the person" in text[bg:bg + 400]
    # The replace-background hint sits inside the field that the toggle reveals.
    field = text.index('id="edit-bg-prompt-field"')
    assert field < bg < text.index('data-show-for="upscale"')


def test_tryon_pane_has_designer_category_painted_mask_and_beforeafter():
    text = client.get("/pages/image_studio.html").text
    for needle in (
        'id="tryon-designer"', 'id="tryon-design-prompt"', 'id="tryon-design-submit"',
        'id="tryon-category"', 'id="tryon-mask-field"', 'id="tryon-mask-stage"',
        'id="tryon-beforeafter"', 'id="tryon-ba-slider"',
    ):
        assert needle in text, needle
    # KI-049 (won't fix, 2026-12-15): no Automatic mask choice and no preview of
    # a detected mask; the painted mask is the only one.
    for gone in ('id="tryon-mask-mode"', 'id="tryon-mask-preview-btn"', "Preview detected mask"):
        assert gone not in text, gone
    # The category selector offers all three garment types.
    for cat in config.IMAGE_STUDIO_TRYON_CATEGORIES:
        assert f'value="{cat}"' in text, cat
    # Try-On is ACTIVE; every mode is live now, so no "coming soon" badge
    # remains.
    assert text.count("studio-mode-badge") == 0
    assert "cdn." not in text.lower()
    assert "http://" not in text and "https://" not in text


def test_tryon_js_wires_the_designer_painted_mask_and_beforeafter():
    js = client.get("/js/image_studio.js").text
    for needle in (
        "function wireTryOn", "function wireTryOnDesigner", "function showBeforeAfter",
        "mask: paintedMask",
    ):
        assert needle in js, needle
    # KI-049 (won't fix): the page never asks the server to detect a mask, and
    # never submits a try-on without the painted one.
    assert "/api/image_studio/tryon/mask" not in js


# ---------------------------------------------------------------------------
# Custom Subject -- train (Task 2.7, FluxGym + VLM captioning) [REAL]
#                 + infer (Task 2.8, Flux fp8)
# The deep trainer coverage (dataset build, kohya parsing, exclusive lock,
# cancellation, the LoRA store) lives in tests/test_subject_train.py; these
# are the endpoint-contract checks in the full-app context.
# ---------------------------------------------------------------------------


def test_trainer_pane_has_caption_review_notice_losscurve_and_download():
    """Task 2.7 pane requirements (§4.4 + the task's 'Done when'): the
    caption-review table, the 'takes hours -- overnight' notice, the loss
    curve, cancel, and the download link -- all served locally."""
    text = client.get("/pages/image_studio.html").text
    for needle in (
        'id="subject-caption-submit"', 'id="subject-caption-table"',
        'id="subject-train-notice"', "overnight",
        'id="subject-loss-curve"',
        'id="subject-lora-download"',
    ):
        assert needle in text, needle
    js = client.get("/js/image_studio.js").text
    for needle in (
        "/api/image_studio/subject/caption",
        "/api/image_studio/subject/train/status",
        "Cancel training",  # the button of job_cancel.js
        "renderTrainMeta", "loss_history",
    ):
        assert needle in js, needle


def _caption_then_train(images):
    """Drive the mandatory §4.4 flow: caption -> (captions reviewed as-is) ->
    train. Returns the terminal training job payload."""
    cap = client.post(
        "/api/image_studio/subject/caption",
        json={"kind": "person", "name": "Marco", "images": images},
    )
    assert cap.status_code == 200, cap.text
    cap_job = _poll_to_terminal(cap.json()["id"])
    assert cap_job["status"] == "complete"
    trigger = cap_job["meta"]["trigger_word"]
    captions = cap_job["meta"]["captions"]
    train = client.post(
        "/api/image_studio/subject/train",
        json={"kind": "person", "name": "Marco", "trigger_word": trigger,
              "images": images, "captions": captions},
    )
    assert train.status_code == 200, train.text
    return _poll_to_terminal(train.json()["id"], timeout=30.0)


def test_subject_train_requires_the_configured_minimum_images(studio_env):
    response = client.post(
        "/api/image_studio/subject/train",
        json={"name": "Marco", "trigger_word": "mrc0", "images": [_png_data_url()],
              "captions": ["mrc0 a photo"]},
    )
    assert response.status_code == 422


def test_subject_caption_then_train_round_trips_to_a_downloadable_lora(studio_env):
    images = [_png_data_url(colour=c) for c in ("red", "green", "blue")]
    job = _caption_then_train(images)
    assert job["status"] == "complete"
    assert job["images"] == []  # training produces a file, not render results
    meta = job["meta"]
    assert meta["step"] == meta["total_steps"]
    assert len(meta["loss_history"]) > 1
    assert meta["lora_id"]
    assert meta["download_url"].endswith(f"/subject/lora/{meta['lora_id']}/download")
    # The .safetensors is in the shared store, listed, and downloadable.
    loras = client.get("/api/image_studio/subject/loras").json()["loras"]
    assert [l["id"] for l in loras] == [meta["lora_id"]]
    assert loras[0]["trigger_word"] == meta["trigger_word"]
    download = client.get(meta["download_url"])
    assert download.status_code == 200
    assert download.content[:1]  # non-empty binary
    # The exclusive lock is released once the run completes.
    _assert_nothing_loaded()
    assert model_manager.get_manager().exclusive_product() is None


def test_subject_train_rejects_blank_name_or_trigger(studio_env):
    images = [_png_data_url()] * config.IMAGE_STUDIO_MIN_SUBJECT_IMAGES
    response = client.post(
        "/api/image_studio/subject/train",
        json={"name": "  ", "trigger_word": "mrc0", "images": images,
              "captions": ["mrc0 x"] * len(images)},
    )
    assert response.status_code == 422


def test_subject_train_demands_reviewed_captions(studio_env):
    """The mandatory review step is enforced by the wire shape: no captions /
    mismatched counts / a caption that lost the trigger word all 422."""
    images = [_png_data_url()] * config.IMAGE_STUDIO_MIN_SUBJECT_IMAGES
    base = {"kind": "person", "name": "Marco", "trigger_word": "mrc0_ab12", "images": images}
    no_captions = client.post("/api/image_studio/subject/train", json=base)
    assert no_captions.status_code == 422
    assert "review" in no_captions.json()["detail"].lower()
    mismatched = client.post(
        "/api/image_studio/subject/train",
        json={**base, "captions": ["mrc0_ab12 a photo"]},
    )
    assert mismatched.status_code == 422
    lost_trigger = client.post(
        "/api/image_studio/subject/train",
        json={**base, "captions": ["mrc0_ab12 ok"] * (len(images) - 1) + ["a photo, no trigger"]},
    )
    assert lost_trigger.status_code == 422
    assert "trigger" in lost_trigger.json()["detail"].lower()


def test_subject_caption_loads_the_vlm_and_prefixes_the_trigger(studio_env):
    images = [_png_data_url()] * config.IMAGE_STUDIO_MIN_SUBJECT_IMAGES
    response = client.post(
        "/api/image_studio/subject/caption",
        json={"kind": "person", "name": "Marco", "images": images},
    )
    assert response.status_code == 200
    # Captioning is a real VLM feature: the submit lazy-loaded the VLM.
    status = client.get("/api/models/status").json()
    assert status["active_product"] == "image_studio"
    assert status["loaded_models"] == ["vlm"]
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    trigger = job["meta"]["trigger_word"]
    assert trigger.startswith("marco_")
    captions = job["meta"]["captions"]
    assert len(captions) == len(images)
    assert all(c.startswith(f"{trigger} ") for c in captions)


def test_training_holds_the_exclusive_gpu_lock_against_other_products(studio_env, monkeypatch):
    """While the (mock) trainer subprocess runs, any other product's acquire
    is refused with a readable 503 -- and after completion it loads fine."""
    monkeypatch.setattr(config, "FLUXGYM_MOCK_STEP_DELAY_S", 0.2)
    # 2 epochs x 6 mock steps x 0.2s ≈ 2.4s of live training -- long enough to
    # assert the lock while it runs, short enough for the suite.
    monkeypatch.setitem(
        config.IMAGE_STUDIO_TRAIN_PRESETS, "person",
        {**config.IMAGE_STUDIO_TRAIN_PRESETS["person"], "max_train_epochs": 2},
    )
    images = [_png_data_url()] * config.IMAGE_STUDIO_MIN_SUBJECT_IMAGES
    trigger = "marco_ab12"
    captions = [f"{trigger} a photo"] * len(images)
    train = client.post(
        "/api/image_studio/subject/train",
        json={"kind": "person", "name": "Marco", "trigger_word": trigger,
              "images": images, "captions": captions},
    )
    assert train.status_code == 200, train.text
    job_id = train.json()["id"]
    try:
        # Second training run -> 409 (one at a time).
        again = client.post(
            "/api/image_studio/subject/train",
            json={"kind": "person", "name": "Other", "trigger_word": trigger,
                  "images": images, "captions": captions},
        )
        assert again.status_code == 409
        # Any OTHER product's submit that acquires models -> 503 via the
        # app-wide ExclusiveGpuLockError handler (here: a Generate submit).
        blocked = client.post("/api/image_studio/generate", json={"prompt": "x"})
        assert blocked.status_code == 503
        # B8 (the owner, 2026-12-15): the refusal names the job in plain words.
        assert blocked.json()["detail"] == (
            "Busy: the Custom Subject training is using the whole GPU. "
            "Try again when it finishes, or cancel it.")
        assert model_manager.get_manager().exclusive_product() == \
            config.IMAGE_STUDIO_TRAIN_PRODUCT_ID
    finally:
        job = _poll_to_terminal(job_id, timeout=60.0)
    assert job["status"] == "complete"
    assert model_manager.get_manager().exclusive_product() is None
    unblocked = client.post("/api/image_studio/generate", json={"prompt": "x"})
    assert unblocked.status_code == 200
    _poll_to_terminal(unblocked.json()["id"])


def test_training_job_survives_a_session_wipe_and_reattaches(studio_env):
    """Leaving the page (session wipe) must never orphan an overnight run:
    the shared poll falls back to the trainer registry, and
    GET /subject/train/status re-attaches the pane."""
    images = [_png_data_url()] * config.IMAGE_STUDIO_MIN_SUBJECT_IMAGES
    trigger = "marco_cd34"
    train = client.post(
        "/api/image_studio/subject/train",
        json={"kind": "object", "name": "Mug", "trigger_word": trigger,
              "images": images, "captions": [f"{trigger} a mug"] * len(images)},
    )
    assert train.status_code == 200
    job_id = train.json()["id"]
    job = _poll_to_terminal(job_id, timeout=30.0)
    assert job["status"] == "complete"

    wipe = client.post("/api/session/wipe", json={"product_id": "image_studio"})
    assert wipe.status_code == 200
    # Still pollable (registry fallback) and re-attachable (status endpoint).
    assert client.get(f"/api/image_studio/job/{job_id}").status_code == 200
    status = client.get("/api/image_studio/subject/train/status").json()
    assert status["active"] is False
    assert status["job"]["id"] == job_id
    # ...and the trained LoRA survived the wipe too (a durable artifact).
    loras = client.get("/api/image_studio/subject/loras").json()["loras"]
    assert len(loras) == 1


def test_subject_train_cancel_endpoint_404s_when_idle(studio_env):
    response = client.post("/api/image_studio/subject/train/cancel", json={})
    assert response.status_code == 404


def _seed_store_lora(lora_id="marco-ab12", *, trigger="mrc0person", label="Marco", kind="person"):
    """Write a store LoRA directly (mirrors a Task-2.7 trained/published one)
    without running a full train job -- `studio_env` already points
    `IMAGE_STUDIO_LORAS_DIR` at the test's tmp dir."""
    import json as _json

    from scripts.mock_fluxgym import write_minimal_safetensors

    store = config.IMAGE_STUDIO_LORAS_DIR
    store.mkdir(parents=True, exist_ok=True)
    write_minimal_safetensors(store / f"{lora_id}.safetensors", lora_id, 16)
    (store / f"{lora_id}.json").write_text(
        _json.dumps({"label": label, "trigger_word": trigger, "kind": kind}), encoding="utf-8"
    )
    return lora_id


def test_subject_infer_requires_a_prompt(studio_env):
    response = client.post("/api/image_studio/subject/infer", json={"prompt": "   "})
    assert response.status_code == 422


def test_subject_infer_unknown_lora_returns_404(studio_env):
    response = client.post(
        "/api/image_studio/subject/infer",
        json={"prompt": "mrc0person in a garden", "lora_id": "does-not-exist"},
    )
    assert response.status_code == 404


def test_subject_infer_round_trips_with_no_lora(studio_env):
    # No lora_id -> a plain T2I render, identical in shape to Generate's t2i.
    response = client.post(
        "/api/image_studio/subject/infer",
        json={"prompt": "a lighthouse at dusk"},
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert len(job["images"]) == 1
    assert job["meta"]["lora_id"] is None
    assert job["meta"]["trigger_word"] is None
    assert job["meta"]["strength"] is None
    assert job["meta"]["base"] == "fp8"


def test_subject_infer_round_trips_with_a_stored_lora(studio_env):
    _seed_store_lora("marco-ab12", trigger="mrc0person")
    response = client.post(
        "/api/image_studio/subject/infer",
        json={"prompt": "mrc0person in a garden", "lora_id": "marco-ab12", "strength": 0.65},
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert len(job["images"]) == 1
    assert job["meta"]["lora_id"] == "marco-ab12"
    assert job["meta"]["trigger_word"] == "mrc0person"
    assert job["meta"]["strength"] == 0.65


def test_subject_infer_strength_is_clamped_into_range(studio_env):
    _seed_store_lora("marco-ab12")
    response = client.post(
        "/api/image_studio/subject/infer",
        json={"prompt": "mrc0person portrait", "lora_id": "marco-ab12", "strength": 99.0},
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["meta"]["strength"] == config.IMAGE_STUDIO_SUBJECT_INFER_MAX_STRENGTH


def test_subject_infer_different_strengths_are_both_honored(studio_env):
    # The "strength slider visibly changes influence" bar, at the job-meta
    # level: two otherwise-identical requests differing only in strength each
    # report back their OWN requested value, not a shared/cached one.
    _seed_store_lora("marco-ab12")
    low = client.post(
        "/api/image_studio/subject/infer",
        json={"prompt": "mrc0person portrait", "lora_id": "marco-ab12", "strength": 0.1},
    )
    low_job = _poll_to_terminal(low.json()["id"])
    high = client.post(
        "/api/image_studio/subject/infer",
        json={"prompt": "mrc0person portrait", "lora_id": "marco-ab12", "strength": 1.4},
    )
    high_job = _poll_to_terminal(high.json()["id"])
    assert low_job["meta"]["strength"] == 0.1
    assert high_job["meta"]["strength"] == 1.4


def test_subject_infer_honors_the_requested_size_like_generate_does(studio_env):
    # No input image drives this render (unlike edit/tryon/faceswap), so the
    # requested canvas size must come through exactly -- it must NOT be run
    # through the upload-echo _clamp_size helper (regression: it used to be,
    # producing a silently-shrunk 768x768 image for the 1024x1024 default).
    response = client.post(
        "/api/image_studio/subject/infer",
        json={"prompt": "mrc0person in a garden", "width": 1024, "height": 1024},
    )
    job = _poll_to_terminal(response.json()["id"])
    assert _decode_png_size(job["images"][0]["data_url"]) == (1024, 1024)


def test_subject_infer_loads_the_fp8_base_through_the_model_manager(studio_env):
    # No separate Model-Manager row for the LoRA (config.py §15g) -- it rides
    # inside the SAME fp8 base Generate uses, so the meter shows only that.
    _assert_nothing_loaded()
    _seed_store_lora("marco-ab12")
    response = client.post(
        "/api/image_studio/subject/infer",
        json={"prompt": "mrc0person portrait", "lora_id": "marco-ab12"},
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    status = client.get("/api/models/status").json()
    assert status["active_product"] == "image_studio"
    assert status["loaded_models"] == ["image_primary"]
    assert 0 < status["estimated_vram_gb"] < 16
    assert job["meta"]["est_vram_gb"] < 16


def test_subject_infer_swaps_out_a_warm_vlm_from_captioning(studio_env):
    # The §4.4 journey puts captioning (VLM) and infer (fp8 base) in the SAME
    # pane -- infer must swap the base, never stack the VLM on top of fp8.
    images = [_png_data_url()] * config.IMAGE_STUDIO_MIN_SUBJECT_IMAGES
    client.post(
        "/api/image_studio/subject/caption",
        json={"kind": "person", "name": "Marco", "images": images},
    )
    assert _loaded_models() == ["vlm"]

    response = client.post(
        "/api/image_studio/subject/infer", json={"prompt": "a plain render"}
    )
    _poll_to_terminal(response.json()["id"])
    assert _loaded_models() == ["image_primary"]
    assert _est_vram() < 16


def test_leaving_the_product_unloads_the_subject_infer_base(studio_env):
    response = client.post("/api/image_studio/subject/infer", json={"prompt": "a plain render"})
    _poll_to_terminal(response.json()["id"])
    assert _loaded_models() == ["image_primary"]
    wipe = client.post("/api/session/wipe", json={"product_id": "image_studio"})
    assert wipe.status_code == 200
    _assert_nothing_loaded()


def test_release_vram_frees_the_subject_infer_base(studio_env):
    client.post("/api/image_studio/subject/infer", json={"prompt": "a plain render"})
    assert _loaded_models() == ["image_primary"]
    assert client.post("/api/vram/release").status_code == 200
    _assert_nothing_loaded()


def test_subject_infer_returns_503_when_the_base_fails_to_load(studio_env, monkeypatch):
    from backend import comfy_driver as cd

    manager = model_manager.get_manager()

    def boom(*_args, **_kwargs):
        raise cd.ComfyFilesMissingError("ComfyUI portable missing")

    monkeypatch.setattr(manager, "acquire", boom)
    response = client.post("/api/image_studio/subject/infer", json={"prompt": "x"})
    assert response.status_code == 503
    assert "ComfyUI portable missing" in response.json()["detail"]
    _assert_nothing_loaded()


def test_subject_loras_starts_empty(studio_env):
    response = client.get("/api/image_studio/subject/loras")
    assert response.status_code == 200
    assert response.json() == {"loras": []}


# ---------------------------------------------------------------------------
# The LoRA upload slot (Task 2.8, §4.4 "...or upload a LoRA and generate")
# ---------------------------------------------------------------------------


def _safetensors_upload_bytes(name="upload", dim=16) -> bytes:
    import tempfile as _tempfile
    from pathlib import Path as _Path

    from scripts.mock_fluxgym import write_minimal_safetensors

    with _tempfile.TemporaryDirectory() as d:
        p = _Path(d) / "x.safetensors"
        write_minimal_safetensors(p, name, dim)
        return p.read_bytes()


def test_upload_lora_stores_and_lists_it(studio_env):
    data = _safetensors_upload_bytes()
    response = client.post(
        "/api/image_studio/subject/lora/upload",
        files={"file": ("my_subject.safetensors", data, "application/octet-stream")},
        data={"label": "My Subject", "trigger_word": "mysubj01"},
    )
    assert response.status_code == 200
    entry = response.json()
    assert entry["label"] == "My Subject"
    assert entry["trigger_word"] == "mysubj01"
    assert entry["size_bytes"] == len(data)

    listed = client.get("/api/image_studio/subject/loras").json()["loras"]
    assert any(item["id"] == entry["id"] for item in listed)


def test_upload_lora_then_infer_generates_with_it(studio_env):
    data = _safetensors_upload_bytes()
    uploaded = client.post(
        "/api/image_studio/subject/lora/upload",
        files={"file": ("subject.safetensors", data, "application/octet-stream")},
        data={"label": "Uploaded Subject", "trigger_word": "up5ubj"},
    ).json()

    response = client.post(
        "/api/image_studio/subject/infer",
        json={"prompt": "up5ubj at the beach", "lora_id": uploaded["id"], "strength": 1.1},
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["meta"]["lora_id"] == uploaded["id"]
    assert job["meta"]["trigger_word"] == "up5ubj"
    assert job["meta"]["strength"] == 1.1


def test_upload_lora_rejects_a_non_safetensors_extension(studio_env):
    response = client.post(
        "/api/image_studio/subject/lora/upload",
        files={"file": ("model.ckpt", b"whatever", "application/octet-stream")},
    )
    assert response.status_code == 422


def test_upload_lora_rejects_invalid_content(studio_env):
    response = client.post(
        "/api/image_studio/subject/lora/upload",
        files={"file": ("fake.safetensors", b"not a real safetensors file", "application/octet-stream")},
    )
    assert response.status_code == 422


def test_upload_lora_rejects_oversize(studio_env, monkeypatch):
    monkeypatch.setattr(config, "IMAGE_STUDIO_SUBJECT_INFER_MAX_UPLOAD_MB", 0)
    data = _safetensors_upload_bytes()
    response = client.post(
        "/api/image_studio/subject/lora/upload",
        files={"file": ("big.safetensors", data, "application/octet-stream")},
    )
    assert response.status_code == 413


def test_an_uploaded_lora_is_never_read_whole_into_memory(studio_env, monkeypatch):
    # KI-048: the route read all of it before it looked at the cap.
    async def no_reading(self, size=-1):
        raise AssertionError("the upload was read into memory")

    monkeypatch.setattr(StarletteUploadFile, "read", no_reading)
    data = _safetensors_upload_bytes()
    response = client.post(
        "/api/image_studio/subject/lora/upload",
        files={"file": ("subject.safetensors", data, "application/octet-stream")},
    )
    assert response.status_code == 200
    assert response.json()["size_bytes"] == len(data)


def test_an_oversize_lora_is_refused_before_it_is_received(studio_env, monkeypatch):
    # By the size the browser declares: the endpoint is never reached.
    monkeypatch.setattr(config, "IMAGE_STUDIO_SUBJECT_INFER_MAX_UPLOAD_MB", 1)
    monkeypatch.setattr(
        service.subject_infer, "publish_uploaded_lora",
        lambda *a, **k: pytest.fail("an oversize upload reached the store"),
    )
    response = client.post(
        "/api/image_studio/subject/lora/upload",
        files={"file": ("big.safetensors", b"x" * (3 * 1024 * 1024), "application/octet-stream")},
    )
    assert response.status_code == 413
    assert "too large: the limit is 1 MB" in response.json()["detail"]


def test_upload_lora_does_not_touch_the_model_manager(studio_env):
    # The upload is a plain validated file write -- no Model Manager / ComfyUI
    # touchpoint, unlike every generate-a-job endpoint.
    _assert_nothing_loaded()
    data = _safetensors_upload_bytes()
    response = client.post(
        "/api/image_studio/subject/lora/upload",
        files={"file": ("subject.safetensors", data, "application/octet-stream")},
    )
    assert response.status_code == 200
    _assert_nothing_loaded()


# ---------------------------------------------------------------------------
# Face swap (Task 2.9 wires ReActor, base-independent)
# ---------------------------------------------------------------------------


# -- Face swap (ReActor, base-independent) ----------------------------------


def test_faceswap_round_trips_base_independent(studio_env):
    # Face swap runs on ReActor + InsightFace (image_faceswap) -- a small
    # base-independent tool that loads NO Flux checkpoint (Task-2.9 "Done when":
    # "face swap runs without the Flux base loaded"). The meter shows only the
    # tool footprint; < 16GB.
    response = client.post(
        "/api/image_studio/faceswap",
        json={"source_image": _png_data_url(), "target_image": _png_data_url(80, 80)},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "faceswap"
    job = _poll_to_terminal(body["id"])
    assert job["status"] == "complete"
    assert len(job["images"]) == 1
    assert job["images"][0]["mime"] == "image/png"
    assert job["meta"]["base"] == "ReActor (base-independent)"
    assert job["meta"]["base_independent"] is True
    assert _loaded_models() == ["image_faceswap"]
    assert 0 < _est_vram() < 16


def test_faceswap_requires_both_images(studio_env):
    response = client.post(
        "/api/image_studio/faceswap", json={"source_image": _png_data_url()}
    )
    assert response.status_code == 422


def test_faceswap_rejects_an_undecodable_target(studio_env):
    response = client.post(
        "/api/image_studio/faceswap",
        json={"source_image": _png_data_url(), "target_image": "data:image/png;base64,not-an-image"},
    )
    assert response.status_code == 422


def test_faceswap_restore_toggle_controls_the_gfpgan_visibility():
    # The optional GFPGAN restore pass (§4.2): restore=True applies GFPGAN at the
    # configured strength; restore=False nulls it with visibility 0.0 (the node
    # stays in the static graph, inert -- mirrors Generate's strength-0 ControlNet).
    on = service._faceswap_params(True)["title:Restore Face (GFPGAN)"]
    off = service._faceswap_params(False)["title:Restore Face (GFPGAN)"]
    assert on["visibility"] == config.IMAGE_STUDIO_FACESWAP_RESTORE_VISIBILITY
    assert off["visibility"] == 0.0


def test_faceswap_runs_with_the_flux_base_unloaded(studio_env):
    # THE Task-2.9 "Done when": start on Generate (loads the ~11GB fp8 base),
    # then a face swap must UNLOAD it and leave ONLY the small ReActor tool
    # resident -- no Flux base under a face swap. The Generate finishes first:
    # while it runs, its model is leased and the swap is refused (KI-001).
    generate = client.post("/api/image_studio/generate", json={"prompt": "hello"})
    assert _loaded_models() == ["image_primary"]
    _poll_to_terminal(generate.json()["id"])
    response = client.post(
        "/api/image_studio/faceswap",
        json={"source_image": _png_data_url(), "target_image": _png_data_url()},
    )
    _poll_to_terminal(response.json()["id"])
    assert _loaded_models() == ["image_faceswap"]  # fp8 gone; only the ReActor tool


def test_leaving_the_product_unloads_the_faceswap_tool(studio_env):
    client.post(
        "/api/image_studio/faceswap",
        json={"source_image": _png_data_url(), "target_image": _png_data_url()},
    )
    assert _loaded_models() == ["image_faceswap"]
    client.post("/api/session/wipe", json={"product_id": "image_studio"})
    _assert_nothing_loaded()


def test_release_vram_frees_the_faceswap_tool(studio_env):
    client.post(
        "/api/image_studio/faceswap",
        json={"source_image": _png_data_url(), "target_image": _png_data_url()},
    )
    assert _loaded_models() == ["image_faceswap"]
    client.post("/api/vram/release")
    _assert_nothing_loaded()


def test_faceswap_returns_503_when_the_tool_fails_to_load(studio_env, monkeypatch):
    from backend import comfy_driver as cd

    manager = model_manager.get_manager()

    def boom(*_args, **_kwargs):
        raise cd.ComfyFilesMissingError("ComfyUI portable missing")

    monkeypatch.setattr(manager, "acquire", boom)
    response = client.post(
        "/api/image_studio/faceswap",
        json={"source_image": _png_data_url(), "target_image": _png_data_url()},
    )
    assert response.status_code == 503
    assert "ComfyUI portable missing" in response.json()["detail"]
    _assert_nothing_loaded()


def test_faceswap_recipe_loads_no_flux_checkpoint():
    # The base-independent guarantee at the recipe level: faceswap.json references
    # only ReActor's InSwapper + the shared GFPGAN, never a Flux base file.
    from backend import comfy_driver as cd

    workflow = cd.load_workflow(service.WORKFLOWS_DIR / "faceswap.json")
    files = {r.filename for r in cd.collect_model_references(workflow)}
    assert "inswapper_128.onnx" in files
    assert not any("flux1-dev" in f or "flux1-fill" in f for f in files), files


def test_faceswap_recipe_parses_validates_and_injects():
    # The recipe parses, validates strictly against the offline-bundle manifest
    # (no unknown model file), and every param the service injects resolves.
    from backend import comfy_driver as cd

    fs = cd.load_workflow(service.WORKFLOWS_DIR / "faceswap.json")
    cd.validate_workflow(fs, strict_models=True)
    cd.inject_params(fs, service._faceswap_params(True))


def test_faceswap_pane_has_the_two_uploads():
    html = (config.FRONTEND_PAGES_DIR / "image_studio.html").read_text(encoding="utf-8")
    assert 'id="view-faceswap"' in html
    assert 'id="faceswap-swap-form"' in html
    assert 'data-upload-slot="faceswap-source"' in html
    assert 'data-upload-slot="faceswap-target"' in html


def test_child_face_was_removed(studio_env):
    # The owner removed the child-face novelty on 2026-12-12: no endpoint, no
    # pane controls, no recipe, no PuLID model in the offline-bundle manifest.
    response = client.post(
        "/api/image_studio/childface",
        json={"parent_a_image": _png_data_url(), "parent_b_image": _png_data_url(), "age": 6},
    )
    assert response.status_code in (404, 405)
    html = (config.FRONTEND_PAGES_DIR / "image_studio.html").read_text(encoding="utf-8")
    js = (config.FRONTEND_DIR / "js" / "image_studio.js").read_text(encoding="utf-8")
    for text in (html, js):
        assert "childface" not in text.lower()
        assert "child-face" not in text.lower()
    assert not (service.WORKFLOWS_DIR / "childface.json").exists()
    assert not hasattr(service, "childface")
    assert not any(name.startswith("IMAGE_STUDIO_CHILDFACE") for name in dir(config))
    assert "pulid_flux_v0.9.1.safetensors" not in config.COMFY_AUX_MODEL_FILES


def test_image_to_3d_was_removed(studio_env):
    # The owner removed Image-to-3D (TripoSR) on 2026-12-12: no endpoint, no
    # mode button or pane, no viewer, no settings, no model row, no engine switch.
    response = client.post(
        "/api/image_studio/image_3d/reconstruct", json={"image": _png_data_url()},
    )
    assert response.status_code in (404, 405)
    html = (config.FRONTEND_PAGES_DIR / "image_studio.html").read_text(encoding="utf-8")
    js = (config.FRONTEND_DIR / "js" / "image_studio.js").read_text(encoding="utf-8")
    assert 'data-mode="image3d"' not in html
    assert 'id="view-image3d"' not in html
    assert "image3d_viewer.js" not in html
    assert "image_3d" not in js and "image3d" not in js
    assert not (config.FRONTEND_DIR / "js" / "image3d_viewer.js").exists()
    assert not (config.PRODUCTS_DIR / "image_studio" / "image_3d").exists()
    assert not any(name.startswith("IMAGE_STUDIO_3D") for name in dir(config))
    assert "image_to_3d" not in config.MODEL_TABLE
    assert "triposr" not in config.COMPONENT_MODE
    # The look-around tour still needs the bundled three.js core; only the
    # turntable's addons went.
    three = config.FRONTEND_DIR / "js" / "vendor" / "three"
    assert (three / "three.min.js").is_file()
    assert "/js/vendor/three/three.min.js" in html
    assert not (three / "GLTFLoader.js").exists()
    assert not (three / "OrbitControls.js").exists()


# ---------------------------------------------------------------------------
# The shared job poll + session wipe (the exit-wipe hook)
# ---------------------------------------------------------------------------


def test_unknown_job_id_returns_404(studio_env):
    response = client.get("/api/image_studio/job/does-not-exist")
    assert response.status_code == 404


def test_session_wipe_drops_a_completed_job(studio_env):
    response = client.post("/api/image_studio/generate", json={"prompt": "wipe me"})
    job_id = response.json()["id"]
    _poll_to_terminal(job_id)
    assert client.get(f"/api/image_studio/job/{job_id}").status_code == 200

    wipe = client.post("/api/session/wipe", json={"product_id": "image_studio"})
    assert wipe.status_code == 200
    assert client.get(f"/api/image_studio/job/{job_id}").status_code == 404


# ---------------------------------------------------------------------------
# Pure-Python helpers (no FastAPI round-trip needed)
# ---------------------------------------------------------------------------


def test_decode_uploaded_image_rejects_garbage_base64():
    with pytest.raises(HTTPException) as exc_info:
        service._decode_uploaded_image("data:image/png;base64,not-base64!!")
    assert exc_info.value.status_code == 422


def test_decode_uploaded_image_rejects_a_non_data_url():
    with pytest.raises(HTTPException) as exc_info:
        service._decode_uploaded_image("https://example.com/cat.png")
    assert exc_info.value.status_code == 422


# ---------------------------------------------------------------------------
# Generate recipes: every workflow parses, validates against the offline-bundle
# manifest, and every param the service injects resolves to a real node/input
# (a pure-Python structural check -- no round-trip, no Model Manager).
# ---------------------------------------------------------------------------


def _make_spec(sub_mode: str, **overrides):
    from backend.products.image_studio.service import _GenerateSpec

    base = dict(
        sub_mode=sub_mode, prompt="a test prompt", width=1024, height=1024,
        steps=25, guidance=3.5, seed=1234, batch=1 if sub_mode == "i2i" else 2,
        denoise=0.6, control="depth" if sub_mode == "reference" else "none",
        ip_weight=0.85, control_strength=0.55,
        input_image_path=None, control_image_path=None, num_input_images=0,
    )
    base.update(overrides)
    return _GenerateSpec(**base)


def test_every_generate_recipe_parses_validates_and_is_injectable():
    from backend import comfy_driver as cd

    for sub_mode in ("t2i", "i2i", "reference"):
        spec = _make_spec(sub_mode)
        for base in ("fp8", "q5ks"):
            workflow = service._load_generate_workflow(spec, base)
            injected = cd.inject_params(workflow, service._generate_params(spec))
            # strict: every referenced model file must be in the manifest.
            cd.validate_workflow(injected, strict_models=True)


def test_generate_recipe_uses_the_expected_base_per_variant():
    from backend import comfy_driver as cd

    spec = _make_spec("t2i")
    fp8_files = {r.filename for r in cd.collect_model_references(service._load_generate_workflow(spec, "fp8"))}
    q5_files = {r.filename for r in cd.collect_model_references(service._load_generate_workflow(spec, "q5ks"))}
    assert "flux1-dev-fp8.safetensors" in fp8_files
    assert "flux1-dev-Q5_K_S.gguf" in q5_files
    # T5 is always the GGUF encoder offloaded to RAM (both variants).
    assert "t5-v1_1-xxl-encoder-Q5_K_M.gguf" in fp8_files & q5_files


def test_reference_recipe_carries_ip_adapter_and_controlnet_models():
    from backend import comfy_driver as cd

    files = {r.filename for r in cd.collect_model_references(
        service._load_generate_workflow(_make_spec("reference"), "fp8")
    )}
    assert "flux-ip-adapter-v2.safetensors" in files  # KI-089: v2 since 2026-12-09
    assert "clip_vision_l.safetensors" in files
    assert "FLUX.1-dev-ControlNet-Union-Pro-2.0-fp8.safetensors" in files


@pytest.mark.parametrize(
    "control, union_type, preprocessor",
    [
        ("depth", "depth", "DepthAnythingV2Preprocessor"),
        ("canny", "canny/lineart/anime_lineart/mlsd", "CannyEdgePreprocessor"),
        ("pose", "openpose", "OpenposePreprocessor"),  # label != union type
    ],
)
def test_generate_params_all_control_modes_map_union_and_preprocessor(
    control, union_type, preprocessor
):
    params = service._generate_params(_make_spec("reference", control=control))
    assert params["title:Union Type"]["type"] == union_type
    assert params["title:Structure Preprocessor"]["preprocessor"] == preprocessor
    assert params["title:Apply ControlNet"]["strength"] == 0.55
    assert params["title:IP-Adapter Apply"]["ip_scale"] == 0.85


def test_generate_params_reference_none_control_disables_controlnet():
    params = service._generate_params(_make_spec("reference", control="none"))
    assert params["title:Apply ControlNet"]["strength"] == 0.0
    assert "title:Union Type" not in params


def test_generate_ip_weight_default_is_the_tuned_value_and_read_per_request(monkeypatch):
    # KI-089: with the XLabs v2 adapter, 0.7 balances the reference against the
    # prompt (real-hardware sweeps, 2026-12-09; v1's tuned value was 0.65).
    import os

    if "OFFLINE_AI_IMAGE_STUDIO_GEN_DEFAULT_IP_WEIGHT" not in os.environ:
        assert config.IMAGE_STUDIO_GEN_DEFAULT_IP_WEIGHT == 0.7
    # Read at request time, not import time (scripts/test_generate.py
    # --ip-weight relies on this).
    monkeypatch.setattr(config, "IMAGE_STUDIO_GEN_DEFAULT_IP_WEIGHT", 0.42)
    payload = service.GenerateRequest(mode="reference", prompt="x")
    spec = service._build_generate_spec(payload, [])
    assert spec.ip_weight == 0.42
    assert service._generate_params(spec)["title:IP-Adapter Apply"]["ip_scale"] == 0.42


def test_generate_ip_adapter_file_is_injected_per_request(monkeypatch):
    # KI-089: the Generate reference recipes load the adapter named by
    # config.IMAGE_STUDIO_GEN_IP_ADAPTER (v2 by default; v1 is the same nodes).
    import json
    import os
    from pathlib import Path

    if "OFFLINE_AI_IMAGE_STUDIO_GEN_IP_ADAPTER" not in os.environ:
        assert config.IMAGE_STUDIO_GEN_IP_ADAPTER == "flux-ip-adapter-v2.safetensors"
    assert {"flux-ip-adapter.safetensors", "flux-ip-adapter-v2.safetensors"} <= set(
        config.COMFY_AUX_MODEL_FILES)
    monkeypatch.setattr(config, "IMAGE_STUDIO_GEN_IP_ADAPTER", "flux-ip-adapter.safetensors")
    ref = service._build_generate_spec(service.GenerateRequest(mode="reference", prompt="x"), [])
    params = service._generate_params(ref)
    assert params["title:Load IP-Adapter"] == {"ipadatper": "flux-ip-adapter.safetensors"}
    t2i = service._build_generate_spec(service.GenerateRequest(mode="t2i", prompt="x"), [])
    assert "title:Load IP-Adapter" not in service._generate_params(t2i)
    # Both variants carry the injection target with that input.
    wf_dir = Path(service.__file__).parent / "workflows"
    for name in ("generate_ref.json", "generate_ref_q5ks.json"):
        nodes = json.loads((wf_dir / name).read_text(encoding="utf-8")).values()
        loaders = [n for n in nodes if isinstance(n, dict)
                   and n.get("_meta", {}).get("title") == "Load IP-Adapter"]
        assert len(loaders) == 1, name
        assert loaders[0]["inputs"]["ipadatper"] == "flux-ip-adapter-v2.safetensors", name


def test_load_generate_workflow_injects_oom_sentinel_only_above_the_fp8_edge():
    # Below the edge: plain fp8 recipe. At/above the edge (mock mode): the OOM
    # sentinel is appended so the fallback path is exercised. The Q5_K_S variant
    # never gets the sentinel (it is the recovery workflow).
    low = service._load_generate_workflow(_make_spec("reference", width=1024, height=1024), "fp8")
    high = service._load_generate_workflow(_make_spec("reference", width=1536, height=1536), "fp8")
    high_q5 = service._load_generate_workflow(_make_spec("reference", width=1536, height=1536), "q5ks")
    assert service._MOCK_OOM_NODE_ID not in low
    assert service._MOCK_OOM_NODE_ID in high
    assert service._MOCK_OOM_NODE_ID not in high_q5


def test_generate_aspect_presets_are_within_the_edge_clamps():
    for label, width, height in config.IMAGE_STUDIO_GEN_ASPECT_PRESETS:
        assert config.IMAGE_STUDIO_GEN_MIN_EDGE <= width <= config.IMAGE_STUDIO_GEN_MAX_EDGE
        assert config.IMAGE_STUDIO_GEN_MIN_EDGE <= height <= config.IMAGE_STUDIO_GEN_MAX_EDGE
        assert width % 16 == 0 and height % 16 == 0


def test_fp8_and_q5ks_recipe_pairs_differ_only_in_loader_and_save_prefix():
    """Guard the pair-equivalence invariant: the fp8 and Q5_K_S variants must
    stay byte-identical except the diffusion-loader node (id "10") and the
    SaveImage `filename_prefix` -- otherwise a value/graph edit to one (e.g. a
    changed cfg/sampler, a rewired link) would silently break the rarely-hit
    OOM-fallback path, since ONE param set is injected into both."""
    import json

    for base in ("t2i", "i2i", "ref"):
        fp8 = json.loads((service.WORKFLOWS_DIR / f"generate_{base}.json").read_text())
        q5 = json.loads((service.WORKFLOWS_DIR / f"generate_{base}_q5ks.json").read_text())
        assert set(fp8) == set(q5), (base, "node ids differ")
        for node_id in fp8:
            if node_id == "10":
                continue  # the diffusion loader is the intended difference
            a, b = fp8[node_id], q5[node_id]
            if node_id == "9":  # SaveImage: only the filename_prefix may differ
                a_inputs = {k: v for k, v in a.get("inputs", {}).items() if k != "filename_prefix"}
                b_inputs = {k: v for k, v in b.get("inputs", {}).items() if k != "filename_prefix"}
                assert a_inputs == b_inputs and a.get("_meta") == b.get("_meta"), (base, node_id)
            else:
                assert a == b, (base, node_id)


# ===========================================================================
# Control-heavy tasks on GGUF Q5_K_S -- sketch-to-image + style transfer
# (Task 2.5: Flux.1-dev GGUF Q5_K_S + ControlNet [+ IP-Adapter, sequential])
# ===========================================================================
# `01_PROJECT_DESIGN.md` §4.2b rows "Sketch-to-image" / "Style transfer
# (ControlNet)" and §4.3's VRAM math. These are the first two tasks the format
# rule forces onto the Q5_K_S control base rather than fp8.

# The Q5_K_S OOM edge is 1536 (config), so a 1536px request forces the mock
# ComfyUI to OOM on Q5_K_S and exercises the Q5_K_S->Q4_K_M fallback for real.
_CN_OOM_EDGE = config.IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX


# -- page + JS ---------------------------------------------------------------


def test_image_studio_page_lists_the_control_modes():
    text = client.get("/pages/image_studio.html").text
    for needle in (
        'data-mode="sketch"', 'data-mode="style"',
        'id="sketch-form"', 'id="style-form"',
        'id="sketch-control"', 'id="sketch-preprocessor"',
        'id="style-structure"', 'data-upload-slot="style-ref"',
    ):
        assert needle in text, needle
    # These modes are ACTIVE; every mode is live now, so no "coming soon"
    # badge remains.
    assert text.count("studio-mode-badge") == 0
    assert "cdn." not in text.lower()
    assert "http://" not in text and "https://" not in text


def test_image_studio_js_wires_the_control_modes():
    js = client.get("/js/image_studio.js").text
    for needle in ("function wireSketch", "function wireStyle",
                   "/api/image_studio/sketch", "/api/image_studio/style"):
        assert needle in js, needle


# -- sketch-to-image ---------------------------------------------------------


def test_sketch_round_trips_and_loads_the_q5ks_control_base(studio_env):
    response = client.post(
        "/api/image_studio/sketch",
        json={"image": _png_data_url(128, 128), "prompt": "a sunlit living room"},
    )
    assert response.status_code == 200
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["mode"] == "sketch"
    assert len(job["images"]) == 1
    assert job["images"][0]["mime"] == "image/png"
    # Runs on the GGUF Q5_K_S control base (image_control), never fp8; single pass.
    assert job["meta"]["base"] == "Q5_K_S"
    assert job["meta"]["control"] == "mistoline"  # architecture default
    assert job["meta"]["sequential_passes"] is False
    assert job["meta"]["downgraded"] is False
    assert _loaded_models() == ["image_control"]
    # Peak (estimate) is base + one ControlNet, well under the 16GB ceiling.
    assert 0 < job["meta"]["est_peak_vram_gb"] < 16
    assert 0 < _est_vram() < 16


def test_sketch_honours_the_union_control_and_lineart_preprocessor(studio_env):
    response = client.post(
        "/api/image_studio/sketch",
        json={"image": _png_data_url(), "prompt": "a modern kitchen",
              "control": "union", "preprocessor": "lineart"},
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["meta"]["control"] == "union"
    assert job["meta"]["preprocessor"] == "lineart"
    assert _loaded_models() == ["image_control"]


def test_sketch_rejects_empty_prompt(studio_env):
    response = client.post(
        "/api/image_studio/sketch", json={"image": _png_data_url(), "prompt": "   "}
    )
    assert response.status_code == 422
    _assert_nothing_loaded()


def test_sketch_rejects_undecodable_image(studio_env):
    response = client.post(
        "/api/image_studio/sketch",
        json={"image": "data:image/png;base64,not-valid!!", "prompt": "a room"},
    )
    assert response.status_code == 422


def test_sketch_oom_falls_back_to_q4km(studio_env):
    # The documented OOM fallback (§4.3): raising the resolution to/above the
    # Q5_K_S OOM edge forces the mock to OOM on Q5_K_S; the SAME recipe is retried
    # with the loader's unet_name swapped to the lighter Q4_K_M quant.
    response = client.post(
        "/api/image_studio/sketch",
        json={"image": _png_data_url(), "prompt": "a room",
              "width": _CN_OOM_EDGE, "height": _CN_OOM_EDGE},
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["meta"]["base"] == "Q4_K_M"
    assert job["meta"]["downgraded"] is True
    # The lighter quant is even further under budget.
    assert job["meta"]["est_peak_vram_gb"] < 16
    assert _loaded_models() == ["image_control"]


# -- style transfer ----------------------------------------------------------


def _record_control_workflows(monkeypatch) -> list:
    """Wrap service._run_control_workflow so a test can see which recipes ran."""
    ran = []
    real = service._run_control_workflow

    def spy(job, *, workflow_name, **kwargs):
        ran.append(workflow_name)
        return real(job, workflow_name=workflow_name, **kwargs)

    monkeypatch.setattr(service, "_run_control_workflow", spy)
    return ran


def test_style_single_pass_without_a_reference(studio_env, monkeypatch):
    # No style reference => a single Union-ControlNet pass (structure from the
    # content image + the style prompt); no IP-Adapter in the recipe.
    ran = _record_control_workflows(monkeypatch)
    response = client.post(
        "/api/image_studio/style",
        json={"image": _png_data_url(128, 128), "prompt": "impressionist oil painting",
              "structure": "softedge"},
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["mode"] == "style"
    assert job["meta"]["base"] == "Q5_K_S"
    assert job["meta"]["sequential_passes"] is False
    assert job["meta"]["stacked"] is False
    assert job["meta"]["structure"] == "softedge"
    assert len(job["images"]) == 1
    assert _loaded_models() == ["image_control"]
    assert 0 < job["meta"]["est_peak_vram_gb"] < 16
    assert ran == ["style_cn"]


def test_style_with_reference_stacks_controlnet_and_ip_adapter_in_one_pass(studio_env, monkeypatch):
    # KI-105 (2026-12-10): a style reference runs ONE pass with the ControlNet
    # and the IP-Adapter together (style_stacked), not the old sequential split
    # whose ControlNet-free second pass lost the photo. No /free between passes,
    # one recipe, and the stacked estimate (base + both control models) stays
    # under 16GB -- measured 13.8GB at 1024² against the 14.6GB estimate.
    ran = _record_control_workflows(monkeypatch)
    response = client.post(
        "/api/image_studio/style",
        json={"image": _png_data_url(128, 128), "prompt": "watercolour",
              "structure": "depth", "style_reference": _png_data_url(colour="blue"),
              "width": 1024, "height": 1024},
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    meta = job["meta"]
    assert ran == ["style_stacked"]
    assert meta["sequential_passes"] is False
    assert meta["stacked"] is True
    assert meta["structure"] == "depth"
    for gone in ("passes", "stacked_at_1024", "freed_between_passes", "est_stacked_vram_gb"):
        assert gone not in meta, gone
    stacked = service._cn_vram_estimate("Q5_K_S", controlnet=True, ipadapter=True)
    assert meta["est_peak_vram_gb"] == stacked
    assert 13 <= stacked <= 15 < 16
    assert "ControlNet + IP-Adapter" in job["phase"]
    assert len(job["images"]) == 1
    assert _loaded_models() == ["image_control"]


def test_style_stacked_pass_loads_the_configured_adapter_and_a_given_seed(monkeypatch):
    # KI-089: the style-reference recipe loads config.IMAGE_STUDIO_STYLE_IP_ADAPTER
    # (v2 by default since 2026-12-10, read per job); an explicit seed drives
    # the one stacked pass, and its ControlNet settings match the plain one.
    import os
    from pathlib import Path

    if "OFFLINE_AI_IMAGE_STUDIO_STYLE_IP_ADAPTER" not in os.environ:
        assert config.IMAGE_STUDIO_STYLE_IP_ADAPTER == "flux-ip-adapter-v2.safetensors"
    assert config.IMAGE_STUDIO_STYLE_IP_ADAPTER in config.COMFY_AUX_MODEL_FILES
    # A non-default value reaches the node too (the env var / a sweep script).
    monkeypatch.setattr(config, "IMAGE_STUDIO_STYLE_IP_ADAPTER", "flux-ip-adapter.safetensors")
    monkeypatch.setattr(config, "IMAGE_STUDIO_STYLE_IP_WEIGHT", 0.42)
    fake = Path("x.png")
    plan = service._build_style_plan(fake, "oil", "softedge", fake, (1024, 1024), seed=1234)
    assert plan.stacked_params["title:Load IP-Adapter"] == {"ipadatper": "flux-ip-adapter.safetensors"}
    assert plan.stacked_params["title:IP-Adapter Apply"] == {"ip_scale": 0.42}
    assert plan.cn_params["title:Sampler"]["seed"] == plan.stacked_params["title:Sampler"]["seed"] == 1234
    # The stacked pass is the ControlNet pass plus the IP-Adapter: every
    # ControlNet-side setting is shared, so the two paths cannot drift apart.
    for key, value in plan.cn_params.items():
        assert plan.stacked_params[key] == value, key
    assert not any("IP-Adapter" in key for key in plan.cn_params)
    random_plan = service._build_style_plan(fake, "oil", "softedge", fake, (1024, 1024))
    assert random_plan.cn_params["title:Sampler"]["seed"] == random_plan.stacked_params["title:Sampler"]["seed"]


def test_style_request_seed_is_echoed_in_meta(studio_env):
    response = client.post(
        "/api/image_studio/style",
        json={"image": _png_data_url(128, 128), "prompt": "watercolour", "seed": 77},
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["meta"]["seed"] == 77
    bad = client.post("/api/image_studio/style",
                      json={"image": _png_data_url(128, 128), "prompt": "x", "seed": -1})
    assert bad.status_code == 422


def test_style_stacked_oom_falls_back_to_q4km(studio_env, monkeypatch):
    # At/above the OOM edge the Q5_K_S stacked pass OOMs and retries the same
    # recipe on Q4_K_M (DV-094); the estimate drops with the lighter base.
    ran = _record_control_workflows(monkeypatch)
    response = client.post(
        "/api/image_studio/style",
        json={"image": _png_data_url(), "prompt": "watercolour",
              "style_reference": _png_data_url(colour="blue"),
              "width": _CN_OOM_EDGE, "height": _CN_OOM_EDGE},
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    meta = job["meta"]
    assert ran == ["style_stacked"]
    assert meta["stacked"] is True
    assert meta["base"] == "Q4_K_M"
    assert meta["downgraded"] is True
    assert meta["est_peak_vram_gb"] == service._cn_vram_estimate("Q4_K_M", controlnet=True, ipadapter=True)
    assert meta["est_peak_vram_gb"] < service._cn_vram_estimate("Q5_K_S", controlnet=True, ipadapter=True)
    assert "Q4_K_M fallback" in job["phase"]


def test_style_rejects_empty_prompt(studio_env):
    response = client.post(
        "/api/image_studio/style", json={"image": _png_data_url(), "prompt": ""}
    )
    assert response.status_code == 422
    _assert_nothing_loaded()


def test_style_rejects_undecodable_style_reference(studio_env):
    response = client.post(
        "/api/image_studio/style",
        json={"image": _png_data_url(), "prompt": "watercolour",
              "style_reference": "data:image/png;base64,####"},
    )
    assert response.status_code == 422


# -- model management (Q5_K_S control base, cross-mode swaps, release) --------


def test_switching_from_generate_to_a_control_mode_swaps_to_q5ks(studio_env):
    # Generate leaves the fp8 base (image_primary) warm; a sketch/style submit
    # must UNLOAD it and load the Q5_K_S control base -- never stack the two.
    gen = client.post("/api/image_studio/generate", json={"prompt": "a lighthouse"})
    _poll_to_terminal(gen.json()["id"])
    assert _loaded_models() == ["image_primary"]

    sketch = client.post(
        "/api/image_studio/sketch", json={"image": _png_data_url(), "prompt": "a room"}
    )
    _poll_to_terminal(sketch.json()["id"])
    assert _loaded_models() == ["image_control"]  # fp8 gone, Q5_K_S resident
    assert _est_vram() < 16


def test_leaving_the_product_unloads_the_control_base(studio_env):
    response = client.post(
        "/api/image_studio/sketch", json={"image": _png_data_url(), "prompt": "a room"}
    )
    _poll_to_terminal(response.json()["id"])
    assert _loaded_models() == ["image_control"]
    wipe = client.post("/api/session/wipe", json={"product_id": "image_studio"})
    assert wipe.status_code == 200
    _assert_nothing_loaded()


def test_release_vram_frees_the_control_base(studio_env):
    client.post("/api/image_studio/style", json={"image": _png_data_url(), "prompt": "watercolour"})
    assert _loaded_models() == ["image_control"]
    assert client.post("/api/vram/release").status_code == 200
    _assert_nothing_loaded()


def test_control_returns_503_when_the_base_fails_to_load(studio_env, monkeypatch):
    from backend import comfy_driver as cd

    manager = model_manager.get_manager()

    def boom(*_args, **_kwargs):
        raise cd.ComfyFilesMissingError("ComfyUI portable missing")

    monkeypatch.setattr(manager, "acquire", boom)
    response = client.post(
        "/api/image_studio/sketch", json={"image": _png_data_url(), "prompt": "a room"}
    )
    assert response.status_code == 503
    assert "ComfyUI portable missing" in response.json()["detail"]
    _assert_nothing_loaded()


# -- recipe structure (pure-Python; no round-trip, no Model Manager) ---------


def test_every_control_recipe_parses_validates_and_uses_q5ks_not_fp8():
    from backend import comfy_driver as cd

    for name in ("sketch", "sketch_union", "style_cn", "style_stacked"):
        workflow = cd.load_workflow(service.WORKFLOWS_DIR / f"{name}.json")
        cd.validate_workflow(workflow, strict_models=True)
        files = {r.filename for r in cd.collect_model_references(workflow)}
        # The format rule: control-heavy tasks run on GGUF Q5_K_S, never fp8.
        assert "flux1-dev-Q5_K_S.gguf" in files, (name, files)
        assert "flux1-dev-fp8.safetensors" not in files, (name, files)
        # T5 is the GGUF encoder offloaded to RAM (the DualCLIPLoaderGGUFMultiGPU).
        assert "t5-v1_1-xxl-encoder-Q5_K_M.gguf" in files, (name, files)


def test_sketch_recipes_carry_the_expected_controlnet_and_no_ip_adapter():
    from backend import comfy_driver as cd

    misto = {r.filename for r in cd.collect_model_references(
        cd.load_workflow(service.WORKFLOWS_DIR / "sketch.json"))}
    union = {r.filename for r in cd.collect_model_references(
        cd.load_workflow(service.WORKFLOWS_DIR / "sketch_union.json"))}
    # MistoLine (architecture) vs Union Pro 2.0 (general) -- one each.
    assert "mistoline_flux.dev_v1.safetensors" in misto
    assert "FLUX.1-dev-ControlNet-Union-Pro-2.0-fp8.safetensors" in union
    # Sketch is ControlNet-only: no IP-Adapter in either.
    for files in (misto, union):
        assert not {"flux-ip-adapter.safetensors", "flux-ip-adapter-v2.safetensors"} & files


def test_sketch_mistoline_recipe_has_no_union_type_node():
    # MistoLine is a dedicated lineart ControlNet with no SetUnionControlNetType;
    # the Union recipe DOES carry one (the service injects the union type only there).
    from backend import comfy_driver as cd

    misto = cd.load_workflow(service.WORKFLOWS_DIR / "sketch.json")
    union = cd.load_workflow(service.WORKFLOWS_DIR / "sketch_union.json")
    misto_types = {n.get("class_type") for n in misto.values()}
    union_types = {n.get("class_type") for n in union.values()}
    assert "SetUnionControlNetType" not in misto_types
    assert "SetUnionControlNetType" in union_types


def test_style_cn_is_controlnet_only_and_style_stacked_adds_the_ip_adapter():
    # KI-105: style_cn (no reference) is ControlNet-only; style_stacked (with a
    # reference) carries the SAME ControlNet plus the IP-Adapter in one graph.
    from backend import comfy_driver as cd

    cn_wf = cd.load_workflow(service.WORKFLOWS_DIR / "style_cn.json")
    st_wf = cd.load_workflow(service.WORKFLOWS_DIR / "style_stacked.json")
    cn = {r.filename for r in cd.collect_model_references(cn_wf)}
    st = {r.filename for r in cd.collect_model_references(st_wf)}
    assert "FLUX.1-dev-ControlNet-Union-Pro-2.0-fp8.safetensors" in cn
    assert not {"flux-ip-adapter.safetensors", "flux-ip-adapter-v2.safetensors"} & cn
    assert "FLUX.1-dev-ControlNet-Union-Pro-2.0-fp8.safetensors" in st
    assert "flux-ip-adapter-v2.safetensors" in st  # the default since 2026-12-10 (KI-089)
    assert "clip_vision_l.safetensors" in st
    # Every style_cn node is in style_stacked unchanged, except the sampler,
    # which takes its model from the IP-Adapter, and the output prefix.
    for node_id, node in cn_wf.items():
        if node.get("class_type") in ("KSampler", "SaveImage"):
            continue
        assert st_wf[node_id] == node, node_id
    sampler = cd.resolve_node(st_wf, "title:Sampler")
    ip_apply = cd.resolve_node(st_wf, "title:IP-Adapter Apply")
    assert st_wf[sampler]["inputs"]["model"] == [ip_apply, 0]
    assert st_wf[sampler]["inputs"]["denoise"] == 1.0
    # The sampler starts from the empty latent, not an encoded photo: the
    # ControlNet alone carries the content image's structure.
    latent = st_wf[sampler]["inputs"]["latent_image"][0]
    assert st_wf[latent]["class_type"].startswith("Empty")
    assert not any(n.get("class_type") == "VAEEncode" for n in st_wf.values())
    assert (service.WORKFLOWS_DIR / "style_cn_ip.json").exists() is False


def test_sketch_union_recipe_and_plan_use_the_tuned_strength():
    # KI-107 (2026-12-10): at MistoLine's 0.85 / end 1.0 the Union ControlNet
    # redraws the sketch's lines as wires; the Union sketch job runs at the
    # configured (lower) strength and end_percent, injected per job, and the
    # recipe's own literals agree. MistoLine keeps 0.85 / 1.0.
    import os
    from pathlib import Path

    from backend import comfy_driver as cd

    if "OFFLINE_AI_IMAGE_STUDIO_SKETCH_UNION_STRENGTH" not in os.environ:
        assert config.IMAGE_STUDIO_SKETCH_UNION_STRENGTH == 0.5
        assert config.IMAGE_STUDIO_SKETCH_UNION_END_PERCENT == 0.6
    fake = Path("x.png")
    union = service._build_sketch_plan(fake, "a room", "union", "lineart", (1024, 1024))
    misto = service._build_sketch_plan(fake, "a room", "mistoline", "mlsd", (1024, 1024))
    assert union.params["title:Apply ControlNet"] == {
        "strength": config.IMAGE_STUDIO_SKETCH_UNION_STRENGTH,
        "end_percent": config.IMAGE_STUDIO_SKETCH_UNION_END_PERCENT}
    assert misto.params["title:Apply ControlNet"] == {
        "strength": config.IMAGE_STUDIO_SKETCH_CONTROL_STRENGTH, "end_percent": 1.0}
    union_wf = cd.load_workflow(service.WORKFLOWS_DIR / "sketch_union.json")
    apply_id = cd.resolve_node(union_wf, "title:Apply ControlNet")
    assert union_wf[apply_id]["inputs"]["strength"] == 0.5
    assert union_wf[apply_id]["inputs"]["end_percent"] == 0.6


def test_q4km_variant_swaps_only_the_diffusion_loader_unet():
    # The OOM fallback is a `unet_name` injection on the SAME recipe (not a second
    # file, unlike Generate's loader-node swap): only the UnetLoaderGGUF widget
    # changes Q5_K_S -> Q4_K_M; every other node is untouched.
    from backend import comfy_driver as cd

    q5 = cd.load_workflow(service.WORKFLOWS_DIR / "sketch.json")
    q4 = service._q4km_variant(q5)
    assert set(q5) == set(q4)
    for node_id in q5:
        if node_id == "10":  # the UnetLoaderGGUF diffusion loader
            assert q5[node_id]["inputs"]["unet_name"] == config.IMAGE_STUDIO_CN_Q5KS_UNET
            assert q4[node_id]["inputs"]["unet_name"] == config.IMAGE_STUDIO_CN_Q4KM_UNET
        else:
            assert q5[node_id] == q4[node_id], node_id


def test_every_control_plan_injects_into_real_nodes():
    from pathlib import Path

    from backend import comfy_driver as cd

    fake = Path("input.png")
    sketch_plans = [
        service._build_sketch_plan(fake, "a room", "mistoline", "mlsd", (1024, 1024)),
        service._build_sketch_plan(fake, "a room", "union", "lineart", (1024, 1024)),
    ]
    for plan in sketch_plans:
        wf = cd.load_workflow(plan.workflow_path)
        injected = cd.inject_params(wf, plan.params)
        cd.resolve_node(injected, "title:Sketch Image")
        cd.validate_workflow(injected, strict_models=True)

    style_plan = service._build_style_plan(fake, "oil painting", "softedge", fake, (1024, 1024))
    cn = cd.inject_params(cd.load_workflow(service._control_workflow_path("style_cn")), style_plan.cn_params)
    cd.resolve_node(cn, "title:Content Image")
    cd.validate_workflow(cn, strict_models=True)
    stacked = cd.inject_params(cd.load_workflow(service._control_workflow_path("style_stacked")),
                               style_plan.stacked_params)
    for selector in ("title:Content Image", "title:Style Reference"):
        cd.resolve_node(stacked, selector)
    cd.validate_workflow(stacked, strict_models=True)


def test_cn_vram_estimate_matches_the_design_split():
    # base + one control model (sketch / style without a reference) < base + both
    # (style with a reference), and the stacked estimate lands in the design's
    # stated ~13-15GB band (measured 13.8GB at 1024², 2026-12-10).
    seq_cn = service._cn_vram_estimate("Q5_K_S", controlnet=True, ipadapter=False)
    seq_ip = service._cn_vram_estimate("Q5_K_S", controlnet=False, ipadapter=True)
    stacked = service._cn_vram_estimate("Q5_K_S", controlnet=True, ipadapter=True)
    q4 = service._cn_vram_estimate("Q4_K_M", controlnet=True, ipadapter=False)
    assert max(seq_cn, seq_ip) < stacked < 16
    assert 13 <= stacked <= 15
    assert q4 < seq_cn  # the Q4_K_M fallback is lighter than Q5_K_S


def test_cn_working_size_clamps_and_rounds_to_multiple_of_16():
    # Below the min, above the max, and a non-/16 value all normalise into range.
    small = service._cn_working_size(64, 64)
    big = service._cn_working_size(4000, 4000)
    odd = service._cn_working_size(1000, 1000)
    for w, h in (small, big, odd):
        assert config.IMAGE_STUDIO_CN_MIN_EDGE <= w <= config.IMAGE_STUDIO_CN_MAX_EDGE
        assert config.IMAGE_STUDIO_CN_MIN_EDGE <= h <= config.IMAGE_STUDIO_CN_MAX_EDGE
        assert w % 16 == 0 and h % 16 == 0


# ---------------------------------------------------------------------------
# The progress bar (KI-228)
# ---------------------------------------------------------------------------


@pytest.fixture()
def trail(studio_env, monkeypatch):
    """Every (progress, phase) a job goes through, with ComfyUI sending what it really
    sent on the card: a bar of its own for each thing it prepares, then the sampler's."""
    from backend import comfy_driver as cd

    seen = []
    real_update, real_start = jobs.ImageJob.update, jobs.ImageJob.mark_running
    real_run = cd.MockComfyClient.execute_workflow

    def update(self, **values):
        real_update(self, **values)
        seen.append((self.progress, self.phase))

    def mark_running(self, **values):
        real_start(self, **values)
        seen.append((self.progress, self.phase))

    def execute(self, workflow, *, on_event=None, **kwargs):
        kinds = {"AIO_Preprocessor": (1,), "LoadFluxIPAdapter": (6, 34), "LoadImage": (1,)}
        started = [False]

        def relay(event):
            on_event(event)
            if event.type == "start" and not started[0]:
                started[0] = True
                for node_id, node in workflow.items():
                    for steps in kinds.get(node["class_type"], ()):
                        for value in range(1, steps + 1):
                            on_event(cd.ProgressEvent(type="progress", node=node_id, value=value, max=steps,
                                                      fraction=value / steps))

        return real_run(self, workflow, on_event=relay, **kwargs)

    monkeypatch.setattr(jobs.ImageJob, "update", update)
    monkeypatch.setattr(jobs.ImageJob, "mark_running", mark_running)
    monkeypatch.setattr(cd.MockComfyClient, "execute_workflow", execute)
    return seen


@pytest.mark.parametrize("path, body, doing", [
    ("generate", '{"mode": "reference", "prompt": "x", "images": ["PHOTO"]}', "Sampling"),
    ("generate", '{"mode": "i2i", "prompt": "x", "images": ["PHOTO"]}', "Sampling"),
    ("sketch", '{"image": "PHOTO", "prompt": "x"}', "Sampling"),
    ("style", '{"image": "PHOTO", "prompt": "x", "style_reference": "PHOTO"}', "Sampling"),
    ("tryon", '{"person_image": "PHOTO", "garment_image": "PHOTO"}', "Sampling"),
    ("removebg", '{"image": "PHOTO", "replace": true, "prompt": "a beach"}', "Sampling"),
    ("upscale", '{"image": "PHOTO", "scale": 2}', "Upscaling"),
    ("facerestore", '{"image": "PHOTO"}', None),
])
def test_the_bar_counts_only_the_steps_that_draw(trail, path, body, doing):
    """It ran to 100 % and started again for everything that is prepared first."""
    response = client.post(f"/api/image_studio/{path}", content=body.replace("PHOTO", _png_data_url(256, 256)),
                           headers={"content-type": "application/json"})
    assert response.status_code == 200, response.text
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete", job["error"]
    bars, phases = zip(*trail)
    assert list(bars) == sorted(bars), list(zip(bars, phases))
    assert "Preparing…" in phases
    assert {p.split("…")[0] for p in phases if " step " in p} == ({doing} if doing else set())
    assert all(p.endswith(f"/{config.COMFY_MOCK_STEPS}") for p in phases if " step " in p)
