"""test_video_studio.py -- Video Studio's shared Wan2.2 render path (Task 7.1).

The user-facing Generate mode (T2V / I2V / V2V) was removed on 2026-12-08; its
render path stays because Style (Task 7.4) runs through the V2V recipe and the
staging sweep mirrors the I2V recipe. Everything that runs FOR REAL in the
sandbox (01_SANDBOX_WORKFLOW.md): the three recipes validate, the hard caps
clamp, the pollable job renders a watchable clip with step-progress + ETA, Wan
acquires the GPU EXCLUSIVELY (unloads everything else first + blocks other
products), and the clip player data-URL + the guarded mp4/webp download work. The real Wan render + VRAM/quality checks are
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
from backend.products.video_studio import recipes, render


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


def test_i2v_recipe_importable_titles_match_the_sweep():
    """wan_i2v is the canonical Wan image-to-video the staging sweep can
    import: the shared node titles it injects by must resolve."""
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
# 3. The shared Wan render path -- driven through Style (the only Wan mode left)
# ---------------------------------------------------------------------------
# The user-facing Generate mode (T2V / I2V / V2V) was removed on 2026-12-08.
# Its render path stays: Style is a thin preset layer over the V2V recipe, so
# the step/ETA pipeline, the caps clamping, the exclusivity and the download
# route are all exercised through POST /style below.


def _style(client, **extra):
    body = {"clip": _clip_data_url(), "preset": "watercolor", "steps": 4}
    body.update(extra)
    return client.post("/api/video_studio/style", json=body)


def test_generate_route_is_gone(client):
    r = client.post("/api/video_studio/generate", json={"mode": "t2v", "prompt": "x"})
    assert r.status_code in (404, 405)


def test_style_renders_clip_through_the_v2v_path(client):
    r = _style(client, steps=8)
    assert r.status_code == 200
    done = _wait(client, r.json()["id"])
    assert done["status"] == "complete", done
    clip = done["clips"][0]
    assert clip["mime"].startswith(("video/", "image/"))
    assert clip["frames"] >= 2 and clip["seconds"] > 0
    assert done["total_steps"] == 8
    assert done["progress"] == 1.0


def test_step_progress_and_eta_flow(client, monkeypatch):
    """A render reports step progress AND an ETA (Task 7.1 item 3) -- the mock
    emits synthetic per-step events with a small delay so the pipeline is
    exercised for real."""
    monkeypatch.setattr(config, "VIDEO_STUDIO_MOCK_STEP_DELAY_S", 0.03)
    jid = _style(client, steps=6).json()["id"]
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
    done = _wait(client, _style(client, seconds=60, edge=1600, steps=500).json()["id"])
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

    done = _wait(client, _style(client).json()["id"])
    assert done["status"] == "complete", done
    swap = done["meta"]["model_swap"]
    assert "image_primary" in swap["unloaded_others"]
    assert swap["loaded"] == config.VIDEO_STUDIO_MODEL_KEY
    assert mgr.status()["loaded_models"] == [config.VIDEO_STUDIO_MODEL_KEY]


def test_wan_holds_gpu_exclusively(client):
    """While Wan is resident it is EXCLUSIVE: another product's acquire is
    refused with ExclusiveGpuLockError until release."""
    mgr = model_manager.get_manager()
    done = _wait(client, _style(client).json()["id"])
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
    _wait(client, _style(client).json()["id"])
    # An Image Studio generate now hits the exclusive lock at acquire time.
    r2 = client.post("/api/image_studio/generate", json={"mode": "t2i", "prompt": "hello"})
    assert r2.status_code == 503
    # KI-133: the 503 names Video Studio's video model, not a training run; and
    # B8 (the owner, 2026-12-15): in plain words, no internal names.
    detail = r2.json()["detail"]
    assert detail.startswith("Busy: Video Studio's video model is using the whole GPU")
    assert "training" not in detail.lower() and "video_studio" not in detail


# ---------------------------------------------------------------------------
# 6. Result player + download
# ---------------------------------------------------------------------------


def test_result_download_serves_the_clip(client):
    done = _wait(client, _style(client).json()["id"])
    clip = done["clips"][0]
    dl = client.get(clip["download_url"])
    assert dl.status_code == 200
    assert len(dl.content) > 0
    assert dl.headers["content-type"] == clip["mime"]


def test_download_path_traversal_guard(client):
    jid = _wait(client, _style(client).json()["id"])["id"]
    bad = client.get(f"/api/video_studio/result/{jid}/..%2f..%2fsecret.txt")
    assert bad.status_code in (400, 404)


# ---------------------------------------------------------------------------
# 7. Validation / gating
# ---------------------------------------------------------------------------


def test_unknown_job_404(client):
    assert client.get("/api/video_studio/job/vid-does-not-exist").status_code == 404


def test_capability_endpoint(client):
    cap = client.get("/api/video_studio/capability").json()
    assert cap["available"] is True
    assert cap["mode"] == "mock"


def test_page_has_no_generate_mode(client):
    page = client.get("/pages/video_studio.html").text
    for gone in ('data-mode="t2v"', 'data-mode="i2v"', 'data-mode="v2v"', "vs-generate-panel"):
        assert gone not in page, gone
    for kept in ('data-mode="faceswap"', 'data-mode="upscale"', 'data-mode="style"'):
        assert kept in page, kept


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

def _real_render_size(monkeypatch, clip, tmp_path):
    """The (width, height) `render.render()` hands the real v2v recipe for `clip`."""
    seen = {}

    def capture(**kwargs):
        seen["size"] = (kwargs["width"], kwargs["height"])
        raise RuntimeError("stop before ComfyUI")

    monkeypatch.setattr(render.config, "component_mode", lambda name: "real")
    monkeypatch.setattr(render, "_real_render", capture)
    with pytest.raises(RuntimeError, match="stop before ComfyUI"):
        render.render(mode="v2v", prompt="p", negative="n", seconds=1.0, edge=704, steps=4,
                      seed=1, denoise=0.5, fps=24, input_clip_path=clip,
                      save_dir=tmp_path / "out")
    return seen["size"]


def test_a_real_v2v_clip_keeps_its_aspect(tmp_path, monkeypatch):
    # KI-162: Pillow can't open an mp4, so the size probe fell back to t2v's
    # square and a 16:9 clip was styled at 704x704, cropped (machine 3, P7-04).
    import shutil
    import subprocess

    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("needs ffmpeg and ffprobe")
    clip = tmp_path / "wide.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=640x368:rate=24",
                    "-t", "0.5", "-pix_fmt", "yuv420p", str(clip)], check=True)
    assert _real_render_size(monkeypatch, clip, tmp_path) == (704, 400)


def test_a_v2v_clip_ffprobe_cannot_read_falls_back_to_the_square(tmp_path, monkeypatch):
    clip = tmp_path / "input.mp4"
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42not-a-real-clip")
    assert render._probe_video_size(clip) is None
    monkeypatch.setattr(render.shutil, "which", lambda name: None)  # no ffprobe at all
    assert render._probe_video_size(clip) is None
    assert _real_render_size(monkeypatch, clip, tmp_path) == (704, 704)


def test_the_v2v_render_lets_go_of_its_clip_upload_even_when_the_run_fails(tmp_path, monkeypatch):
    # KI-003: the v2v path uploads the clip itself (VHS reads ComfyUI's input/),
    # so it must release it; a failed run must not leave the clip behind.
    monkeypatch.setattr(config, "SESSION_TMP_DIR", tmp_path / "session_tmp")
    monkeypatch.setattr(comfy_driver, "_app_files", comfy_driver._AppFiles())
    clip = tmp_path / "input.mp4"
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42not-a-real-clip")

    def failing_run(*args, **kwargs):
        raise comfy_driver.ComfyExecutionError("simulated failure")

    monkeypatch.setattr(comfy_driver, "run_workflow", failing_run)
    with pytest.raises(comfy_driver.ComfyExecutionError):
        render._real_render(
            mode="v2v", positive="p", negative="n", width=320, height=240, length=24,
            steps=4, seed=1, denoise=0.6, fps=24, input_image_path=None,
            input_clip_path=clip, save_dir=tmp_path / "out", on_progress=None,
        )
    stand_in_input = comfy_driver.comfy_file_dirs()["input"]
    assert [p.name for p in stand_in_input.iterdir()] == []
