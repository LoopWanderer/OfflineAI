"""test_video_studio.py -- Video Studio's Wan2.2 recipes and shared frame helpers.

The user-facing Generate mode was removed on 2026-12-08, and Style stopped using
Wan2.2 on 2026-12-15 (test_video_style.py).
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import comfy_driver, config
from backend.products.video_studio import recipes, render


# ---------------------------------------------------------------------------
# fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture()
def client():
    import backend.main as m

    with TestClient(m.app) as c:
        yield c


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


def test_generate_route_is_gone(client):
    r = client.post("/api/video_studio/generate", json={"mode": "t2v", "prompt": "x"})
    assert r.status_code in (404, 405)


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
