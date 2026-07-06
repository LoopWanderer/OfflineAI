"""Tests for Image Studio (Task 2.2 -- mode-switcher shell).

`01_PROJECT_DESIGN.md` §4.2 "Modes / Features" and §4.4 "UX / User Journey".
Every mode endpoint here is a STUB (mirrors the Task 1.1 Text Hub
routing-shell precedent): it validates input and renders a placeholder
image via a background job, with NO Model Manager / ComfyUI involvement.
Tasks 2.3-2.9 replace each stub's job runner with a real ComfyUI-driven
render without changing these request/response shapes.

Covers: the page renders all eight modes with the three "coming soon"
badges and no CDN/external links; opening the product and listing LoRAs
loads nothing; every mode endpoint (generate/inpaint/removebg/upscale/
facerestore/tryon/subject-train/subject-infer/faceswap/childface) round-
trips through the shared `GET /api/image_studio/job/{id}` poll to a
`complete` status with a decodable PNG (training instead reports an
epoch/loss summary with zero images); input validation (empty prompt,
missing images, out-of-range sliders clamp rather than error); the Model
Manager / VRAM meter stay at baseline through every single one of those
round-trips (the lazy-load rule, sandbox-tier: "VRAM flat until submit" --
and here it stays flat even *through* submit, since no later task has wired
a real acquire() call yet); and a session wipe drops a job (the exit-wipe
hook `01_PROJECT_DESIGN.md` §4.4 "Live inputs/outputs are wiped on exit").
"""

from __future__ import annotations

import base64
import io

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from backend import config, idle_policy, model_manager, resource_monitor, session
from backend.main import PRODUCTS, app
from backend.products.image_studio import jobs, service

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
    service-style feature and drives real acquire()/product_left() through it."""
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
# Page content -- all eight modes, three "coming soon" badges, no CDN/network
# ---------------------------------------------------------------------------


def test_image_studio_page_lists_all_eight_modes():
    response = client.get("/pages/image_studio.html")
    assert response.status_code == 200
    text = response.text
    for name in (
        "Generate", "Edit", "Try-On", "Custom Subject", "Face Swap",
        "Virtual Staging", "Image-to-3D", "rPPG",
    ):
        assert name in text, name
    # Exactly the three deferred modes carry the "coming soon" badge.
    assert text.count("studio-mode-badge") == 3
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


def test_generate_t2i_round_trips_to_a_decodable_png(studio_env):
    response = client.post(
        "/api/image_studio/generate", json={"prompt": "a red fox in a snowy forest"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "generate"
    assert body["status"] in ("pending", "running")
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
# ---------------------------------------------------------------------------


def test_inpaint_round_trips(studio_env):
    response = client.post(
        "/api/image_studio/inpaint", json={"image": _png_data_url(), "prompt": "add a hat"}
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["mode"] == "inpaint"
    assert len(job["images"]) == 1
    _assert_nothing_loaded()


def test_outpaint_widens_the_canvas_in_the_chosen_direction(studio_env):
    response = client.post(
        "/api/image_studio/inpaint",
        json={"image": _png_data_url(100, 100), "outpaint": True, "direction": "left"},
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["mode"] == "outpaint"
    width, height = _decode_png_size(job["images"][0]["data_url"])
    assert width > height  # widened left/right from a square input


def test_inpaint_rejects_undecodable_image(studio_env):
    response = client.post(
        "/api/image_studio/inpaint", json={"image": "data:image/png;base64,####"}
    )
    assert response.status_code == 422


def test_removebg_requires_a_prompt_when_replacing(studio_env):
    response = client.post(
        "/api/image_studio/removebg", json={"image": _png_data_url(), "replace": True}
    )
    assert response.status_code == 422


def test_removebg_and_replacebg_are_distinct_modes(studio_env):
    removal = client.post("/api/image_studio/removebg", json={"image": _png_data_url()})
    job = _poll_to_terminal(removal.json()["id"])
    assert job["mode"] == "removebg"

    replace = client.post(
        "/api/image_studio/removebg",
        json={"image": _png_data_url(), "replace": True, "prompt": "a beach at sunset"},
    )
    job = _poll_to_terminal(replace.json()["id"])
    assert job["mode"] == "replacebg"


def test_upscale_scales_the_output_dimensions(studio_env):
    response = client.post(
        "/api/image_studio/upscale", json={"image": _png_data_url(50, 50), "scale": 4}
    )
    job = _poll_to_terminal(response.json()["id"])
    assert _decode_png_size(job["images"][0]["data_url"]) == (200, 200)


def test_upscale_rejects_an_unsupported_factor(studio_env):
    response = client.post(
        "/api/image_studio/upscale", json={"image": _png_data_url(), "scale": 3}
    )
    assert response.status_code == 422


def test_facerestore_clamps_strength_into_range(studio_env):
    response = client.post(
        "/api/image_studio/facerestore", json={"image": _png_data_url(), "strength": 5.0}
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["meta"]["strength"] == 1.0


# ---------------------------------------------------------------------------
# Try-On (Task 2.6 wires CatVTON-Flux)
# ---------------------------------------------------------------------------


def test_tryon_round_trips(studio_env):
    response = client.post(
        "/api/image_studio/tryon",
        json={"person_image": _png_data_url(), "garment_image": _png_data_url()},
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["mode"] == "tryon"
    _assert_nothing_loaded()


def test_tryon_requires_both_images(studio_env):
    response = client.post(
        "/api/image_studio/tryon", json={"person_image": _png_data_url()}
    )
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# Custom Subject -- train (Task 2.7, FluxGym) + infer (Task 2.8, Flux fp8)
# ---------------------------------------------------------------------------


def test_subject_train_requires_the_configured_minimum_images(studio_env):
    response = client.post(
        "/api/image_studio/subject/train",
        json={"name": "Marco", "trigger_word": "mrc0", "images": [_png_data_url()]},
    )
    assert response.status_code == 422


def test_subject_train_round_trips_with_no_images_but_a_loss_summary(studio_env):
    images = [_png_data_url(colour=c) for c in ("red", "green", "blue")]
    response = client.post(
        "/api/image_studio/subject/train",
        json={"kind": "person", "name": "Marco", "trigger_word": "mrc0person", "images": images},
    )
    assert response.status_code == 200
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["images"] == []
    assert job["meta"]["epoch"] == config.IMAGE_STUDIO_STUB_TRAIN_EPOCHS
    assert "loss" in job["meta"]
    assert "Training complete" in job["phase"]
    _assert_nothing_loaded()


def test_subject_train_rejects_blank_name_or_trigger(studio_env):
    images = [_png_data_url()] * config.IMAGE_STUDIO_MIN_SUBJECT_IMAGES
    response = client.post(
        "/api/image_studio/subject/train",
        json={"name": "  ", "trigger_word": "mrc0", "images": images},
    )
    assert response.status_code == 422


def test_subject_infer_requires_a_prompt(studio_env):
    response = client.post("/api/image_studio/subject/infer", json={"prompt": "   "})
    assert response.status_code == 422


def test_subject_infer_round_trips(studio_env):
    response = client.post(
        "/api/image_studio/subject/infer",
        json={"prompt": "mrc0person in a garden", "lora_id": "abc"},
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert len(job["images"]) == 1
    assert job["meta"]["lora_id"] == "abc"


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


def test_subject_loras_starts_empty(studio_env):
    response = client.get("/api/image_studio/subject/loras")
    assert response.status_code == 200
    assert response.json() == {"loras": []}


# ---------------------------------------------------------------------------
# Face swap (Task 2.9, ReActor) + child-face novelty (Task 2.9, PuLID-Flux)
# ---------------------------------------------------------------------------


def test_faceswap_round_trips(studio_env):
    response = client.post(
        "/api/image_studio/faceswap",
        json={"source_image": _png_data_url(), "target_image": _png_data_url()},
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["mode"] == "faceswap"


def test_childface_clamps_age_and_flags_the_novelty(studio_env):
    response = client.post(
        "/api/image_studio/childface",
        json={"parent_a_image": _png_data_url(), "parent_b_image": _png_data_url(), "age": 99},
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["mode"] == "childface"
    assert job["meta"]["age"] == 17
    assert job["meta"]["novelty"] is True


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
# Sweep: every STILL-STUB mode endpoint leaves the Model Manager / VRAM meter
# untouched (Generate is real as of Task 2.3 and loads the fp8 base -- covered
# by its own tests above; Tasks 2.4-2.9 move each remaining mode off this list
# as they wire real recipes).
# ---------------------------------------------------------------------------


def test_every_stub_mode_endpoint_leaves_vram_and_model_manager_at_baseline(studio_env):
    calls = [
        ("/api/image_studio/inpaint", {"image": _png_data_url(), "prompt": "x"}),
        ("/api/image_studio/removebg", {"image": _png_data_url()}),
        ("/api/image_studio/upscale", {"image": _png_data_url()}),
        ("/api/image_studio/facerestore", {"image": _png_data_url()}),
        (
            "/api/image_studio/tryon",
            {"person_image": _png_data_url(), "garment_image": _png_data_url()},
        ),
        ("/api/image_studio/subject/infer", {"prompt": "x"}),
        (
            "/api/image_studio/faceswap",
            {"source_image": _png_data_url(), "target_image": _png_data_url()},
        ),
        (
            "/api/image_studio/childface",
            {"parent_a_image": _png_data_url(), "parent_b_image": _png_data_url()},
        ),
    ]
    for path, payload in calls:
        response = client.post(path, json=payload)
        assert response.status_code == 200, (path, response.text)
        job = _poll_to_terminal(response.json()["id"])
        assert job["status"] == "complete", (path, job)
    _assert_nothing_loaded()


# ---------------------------------------------------------------------------
# Pure-Python helpers (no FastAPI round-trip needed)
# ---------------------------------------------------------------------------


def test_clamp_size_preserves_aspect_ratio_and_caps_the_long_edge():
    width, height = service._clamp_size((1600, 800))
    assert max(width, height) <= config.IMAGE_STUDIO_STUB_MAX_PLACEHOLDER_EDGE
    assert abs((width / height) - 2.0) < 0.05


def test_clamp_size_never_upscales_an_already_small_image():
    assert service._clamp_size((100, 90)) == (100, 90)


def test_clamp_size_floors_a_tiny_dimension_to_a_usable_minimum():
    # A very thin/degenerate input still renders a legible placeholder --
    # the 64px floor kicks in on the short edge (a minor floor, not a
    # meaningful "upscale").
    width, height = service._clamp_size((80, 10))
    assert width == 80
    assert height == 64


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
    assert "flux-ip-adapter.safetensors" in files
    assert "clip_vision_l.safetensors" in files
    assert "FLUX.1-dev-ControlNet-Union-Pro-2.0-fp8.safetensors" in files


@pytest.mark.parametrize(
    "control, union_type, preprocessor",
    [
        ("depth", "depth", "DepthAnythingV2Preprocessor"),
        ("canny", "canny", "CannyEdgePreprocessor"),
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
    assert params["title:IP-Adapter Apply"]["weight"] == 0.85


def test_generate_params_reference_none_control_disables_controlnet():
    params = service._generate_params(_make_spec("reference", control="none"))
    assert params["title:Apply ControlNet"]["strength"] == 0.0
    assert "title:Union Type" not in params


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
