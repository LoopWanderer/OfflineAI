"""test_video_studio.py -- Video Studio generation (Task 7.1: Wan2.2 T2V/I2V/V2V).

Everything that runs FOR REAL in the sandbox (01_SANDBOX_WORKFLOW.md): the three
recipes validate, the hard caps clamp, the pollable job renders a watchable clip
per sub-mode with step-progress + ETA, Wan acquires the GPU EXCLUSIVELY (unloads
everything else first + blocks other products), the clip player data-URL + the
guarded mp4/webp download work, and the recipes are importable by the staging
sweep / Storyforge modules. The real Wan render + VRAM/quality checks are
docs/DEFERRED_VERIFICATION.md rows (DV-251..).
"""

from __future__ import annotations

import base64
import io
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import comfy_driver, config, model_manager, session
from backend.products.video_studio import recipes, render, service


# ---------------------------------------------------------------------------
# fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture()
def client():
    import backend.main as m

    with TestClient(m.app) as c:
        yield c
    # Reset the shared Model Manager + session between tests (exclusive lock!).
    model_manager.get_manager().release_all()
    session.get_store().wipe_all()


def _img_data_url(w: int = 640, h: int = 480) -> str:
    im = Image.new("RGB", (w, h), (0, 0, 0))
    for x in range(w):
        for y in range(0, h, 30):
            im.putpixel((x, y), (x % 255, 120, 200))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _clip_data_url(frames: int = 6) -> str:
    imgs = [Image.new("RGB", (320, 240), (i * 30 % 255, 60, 180)) for i in range(frames)]
    buf = io.BytesIO()
    imgs[0].save(buf, "WEBP", save_all=True, append_images=imgs[1:], duration=100, loop=0)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


def _wait(client, job_id, *, timeout=15.0):
    deadline = time.time() + timeout
    body = client.get(f"/api/video_studio/job/{job_id}").json()
    while body["status"] not in ("complete", "error", "cancelled") and time.time() < deadline:
        time.sleep(0.02)
        body = client.get(f"/api/video_studio/job/{job_id}").json()
    return body


# ---------------------------------------------------------------------------
# 1. Recipes -- parse, validate strict, injection targets resolve, importable
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["t2v", "i2v", "v2v"])
def test_recipe_validates_strict(mode):
    """Every recipe parses, is API-format, and its model files are all in the
    offline-bundle manifest (the sandbox's job: catch a broken recipe pre-GPU)."""
    wf = comfy_driver.load_workflow(recipes.workflow_path(mode))
    report = comfy_driver.validate_workflow(wf, strict_models=True)
    assert report.unknown_models == []
    assert report.node_count >= 6


def test_recipe_model_files_are_wan_and_manifested():
    """The recipes load the Wan Q8 diffusion GGUF + the umt5 encoder + Wan VAE --
    the three files that make up the Wan pack (all in the manifest)."""
    files = set()
    for mode in ("t2v", "i2v", "v2v"):
        wf = comfy_driver.load_workflow(recipes.workflow_path(mode))
        files.update(r.filename for r in comfy_driver.collect_model_references(wf))
    assert "wan2.2-ti2v-5b-Q8_0.gguf" in files
    assert "umt5-xxl-encoder-Q8_0.gguf" in files
    assert "wan2.2_vae.safetensors" in files
    known = comfy_driver.known_model_files()
    assert files <= known


def test_i2v_recipe_importable_titles_match_sweep_and_storyforge():
    """wan_i2v is the canonical Wan image-to-video the staging sweep + Storyforge
    clip can import: the shared node titles they inject by must resolve."""
    wf = comfy_driver.load_workflow(recipes.WAN_I2V_WORKFLOW)
    for title in ("Positive Prompt", "Negative Prompt", "Source Image",
                  "Resize Input", "Wan Image To Video", "Sampler", "Video Combine"):
        comfy_driver.resolve_node(wf, f"title:{title}")


def test_param_builders_inject_resolvably():
    """The recipe param builders address nodes that exist (inject_params raises
    if a title/widget is missing) -- so a caller never sends a broken injection."""
    for mode, params in [
        ("t2v", recipes.t2v_params(positive="p", negative="n", width=704, height=704,
                                   length=97, steps=30, seed=1)),
        ("i2v", recipes.i2v_params(positive="p", negative="n", width=704, height=704,
                                   length=97, steps=30, seed=1)),
        ("v2v", recipes.v2v_params(positive="p", negative="n", width=704, height=704,
                                   length=97, steps=30, seed=1, denoise=0.5)),
    ]:
        wf = comfy_driver.load_workflow(recipes.workflow_path(mode))
        comfy_driver.inject_params(wf, params)  # raises on any unresolved target


# ---------------------------------------------------------------------------
# 2. Caps -- hard limits + the honest expectation copy
# ---------------------------------------------------------------------------


def test_caps_endpoint_exposes_hard_caps_and_expectation(client):
    body = client.get("/api/video_studio/caps").json()
    caps = body["caps"]
    assert caps["max_seconds"] == config.VIDEO_STUDIO_MAX_SECONDS
    assert caps["max_edge"] == config.VIDEO_STUDIO_MAX_EDGE
    assert caps["fps"] == config.VIDEO_STUDIO_FPS
    assert caps["expectation"] == config.VIDEO_STUDIO_EXPECTATION
    assert "several minutes" in caps["expectation"]
    # <=720p and the 16GB margin are surfaced for the UI.
    assert caps["max_edge"] <= 720
    assert caps["est_peak_vram_gb"] <= 16.0
    assert caps["vram_margin_gb"] == round(16.0 - caps["est_peak_vram_gb"], 2)
    assert body["capability"]["available"] is True  # mock mode


def test_caps_helpers_clamp():
    assert config.video_studio_seconds(999) == config.VIDEO_STUDIO_MAX_SECONDS
    assert config.video_studio_working_edge(4000) == 720
    assert config.video_studio_working_edge(100) == config.VIDEO_STUDIO_MIN_EDGE
    assert config.video_studio_working_edge(707) % 16 == 0
    # Wan length is 4n+1.
    assert (config.video_studio_frame_count(5.0) - 1) % 4 == 0
    assert config.video_studio_v2v_denoise(0.99) == config.VIDEO_STUDIO_V2V_DENOISE_MAX
    assert config.video_studio_v2v_denoise(0.01) == config.VIDEO_STUDIO_V2V_DENOISE_MIN


# ---------------------------------------------------------------------------
# 3. Generation -- one watchable clip per sub-mode (mock), with step + ETA
# ---------------------------------------------------------------------------


def test_t2v_renders_clip(client):
    r = client.post("/api/video_studio/generate",
                    json={"mode": "t2v", "prompt": "a red balloon over a city", "steps": 8})
    assert r.status_code == 200
    done = _wait(client, r.json()["id"])
    assert done["status"] == "complete", done
    clip = done["clips"][0]
    assert clip["mime"].startswith(("video/", "image/"))
    assert clip["frames"] >= 2 and clip["seconds"] > 0
    assert done["total_steps"] == 8
    assert done["progress"] == 1.0


def test_i2v_renders_clip_from_image(client):
    r = client.post("/api/video_studio/generate",
                    json={"mode": "i2v", "prompt": "bring it to life", "image": _img_data_url()})
    assert r.status_code == 200
    done = _wait(client, r.json()["id"])
    assert done["status"] == "complete", done
    assert done["clips"][0]["data_url"].startswith("data:")


def test_v2v_renders_clip_from_clip(client):
    r = client.post("/api/video_studio/generate",
                    json={"mode": "v2v", "prompt": "watercolor", "clip": _clip_data_url(),
                          "denoise": 0.5})
    assert r.status_code == 200
    done = _wait(client, r.json()["id"])
    assert done["status"] == "complete", done
    assert done["clips"][0]["frames"] >= 2


def test_step_progress_and_eta_flow(client, monkeypatch):
    """A render reports step progress AND an ETA (Task 7.1 item 3) -- the mock
    emits synthetic per-step events with a small delay so the pipeline is
    exercised for real."""
    monkeypatch.setattr(config, "VIDEO_STUDIO_MOCK_STEP_DELAY_S", 0.03)
    r = client.post("/api/video_studio/generate",
                    json={"mode": "t2v", "prompt": "cadence test", "steps": 6})
    jid = r.json()["id"]
    saw_eta = False
    saw_partial = False
    for _ in range(800):
        b = client.get(f"/api/video_studio/job/{jid}").json()
        if 0 < b["progress"] < 1.0:
            saw_partial = True
        if b["eta_seconds"] is not None and b["eta_seconds"] > 0:
            saw_eta = True
        if b["status"] == "complete":
            break
        time.sleep(0.005)
    assert saw_partial, "never observed a partial step-progress snapshot"
    assert saw_eta, "never observed a positive ETA"
    assert b["elapsed_seconds"] is not None


# ---------------------------------------------------------------------------
# 4. HARD-cap clamping over the wire
# ---------------------------------------------------------------------------


def test_request_over_caps_is_clamped(client):
    r = client.post("/api/video_studio/generate",
                    json={"mode": "t2v", "prompt": "x", "seconds": 60, "edge": 1600, "steps": 500})
    done = _wait(client, r.json()["id"])
    meta = done["meta"]
    assert meta["seconds"] <= config.VIDEO_STUDIO_MAX_SECONDS
    assert meta["edge"] <= config.VIDEO_STUDIO_MAX_EDGE
    assert meta["steps"] <= config.VIDEO_STUDIO_MAX_STEPS


# ---------------------------------------------------------------------------
# 5. Exclusivity -- Wan unloads EVERYTHING else first + blocks other products
# ---------------------------------------------------------------------------


def test_wan_unloads_everything_else_first(client):
    """Acquiring Wan first unloads a resident OTHER product (§6.1 'Wan runs
    alone'). Load Image Studio's fp8 base, then a Video Studio render must unload
    it before Wan becomes resident."""
    mgr = model_manager.get_manager()
    mgr.acquire("image_studio", ["image_primary"])
    assert "image_primary" in mgr.status()["loaded_models"]

    r = client.post("/api/video_studio/generate", json={"mode": "t2v", "prompt": "x", "steps": 4})
    done = _wait(client, r.json()["id"])
    assert done["status"] == "complete", done
    swap = done["meta"]["model_swap"]
    assert "image_primary" in swap["unloaded_others"]
    assert swap["loaded"] == config.VIDEO_STUDIO_MODEL_KEY
    assert mgr.status()["loaded_models"] == [config.VIDEO_STUDIO_MODEL_KEY]


def test_wan_holds_gpu_exclusively(client):
    """While Wan is resident it is EXCLUSIVE: another product's acquire is
    refused with ExclusiveGpuLockError until release."""
    mgr = model_manager.get_manager()
    r = client.post("/api/video_studio/generate", json={"mode": "t2v", "prompt": "x", "steps": 4})
    done = _wait(client, r.json()["id"])
    assert done["status"] == "complete"
    assert mgr.exclusive_product() == config.VIDEO_STUDIO_PRODUCT_ID
    assert done["meta"]["exclusive"] is True
    assert done["meta"]["exclusive_holder"] == config.VIDEO_STUDIO_PRODUCT_ID
    with pytest.raises(model_manager.ExclusiveGpuLockError):
        mgr.acquire("image_studio", ["image_primary"])
    # The panic button clears it.
    mgr.release_all()
    assert mgr.exclusive_product() is None


def test_exclusive_lock_maps_to_503_for_other_products(client):
    """A blocked other-product submit surfaces as a readable 503, not a 500
    (backend/main.py's ExclusiveGpuLockError handler)."""
    r = client.post("/api/video_studio/generate", json={"mode": "t2v", "prompt": "x", "steps": 4})
    _wait(client, r.json()["id"])
    # An Image Studio generate now hits the exclusive lock at acquire time.
    r2 = client.post("/api/image_studio/generate", json={"mode": "t2i", "prompt": "hello"})
    assert r2.status_code == 503
    assert "exclusiv" in r2.json()["detail"].lower() or "training" in r2.json()["detail"].lower() \
        or "video" in r2.json()["detail"].lower() or "gpu" in r2.json()["detail"].lower()


# ---------------------------------------------------------------------------
# 6. Result player + download
# ---------------------------------------------------------------------------


def test_result_download_serves_the_clip(client):
    r = client.post("/api/video_studio/generate", json={"mode": "t2v", "prompt": "x", "steps": 4})
    done = _wait(client, r.json()["id"])
    clip = done["clips"][0]
    dl = client.get(clip["download_url"])
    assert dl.status_code == 200
    assert len(dl.content) > 0
    assert dl.headers["content-type"] == clip["mime"]


def test_download_path_traversal_guard(client):
    r = client.post("/api/video_studio/generate", json={"mode": "t2v", "prompt": "x", "steps": 4})
    jid = _wait(client, r.json()["id"])["id"]
    bad = client.get(f"/api/video_studio/result/{jid}/..%2f..%2fsecret.txt")
    assert bad.status_code in (400, 404)


# ---------------------------------------------------------------------------
# 7. Validation / gating
# ---------------------------------------------------------------------------


def test_i2v_requires_image(client):
    r = client.post("/api/video_studio/generate", json={"mode": "i2v", "prompt": "hi"})
    assert r.status_code == 422


def test_v2v_requires_clip(client):
    r = client.post("/api/video_studio/generate", json={"mode": "v2v", "prompt": "hi"})
    assert r.status_code == 422


def test_t2v_requires_prompt(client):
    r = client.post("/api/video_studio/generate", json={"mode": "t2v", "prompt": "   "})
    assert r.status_code == 422


def test_unknown_job_404(client):
    assert client.get("/api/video_studio/job/vid-does-not-exist").status_code == 404


def test_capability_endpoint(client):
    cap = client.get("/api/video_studio/capability").json()
    assert cap["available"] is True
    assert cap["mode"] == "mock"


# ---------------------------------------------------------------------------
# 8. render module units (working size, ffmpeg gate)
# ---------------------------------------------------------------------------


def test_working_size_fits_aspect_multiple_of_16():
    w, h = render.working_size(704, (1920, 1080))
    assert w == 704 and h % 16 == 0 and h < w
    w2, h2 = render.working_size(704, None)  # t2v square
    assert w2 == h2 == 704


def test_assemble_frames_requires_ffmpeg_when_absent(tmp_path, monkeypatch):
    monkeypatch.setattr(render.shutil, "which", lambda name: None)
    f = tmp_path / "f0.png"
    Image.new("RGB", (16, 16)).save(f)
    with pytest.raises(render.FfmpegMissingError):
        render.assemble_frames_to_mp4([f], fps=24, out_path=tmp_path / "out.mp4")
