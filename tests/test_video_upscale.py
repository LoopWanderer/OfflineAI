"""test_video_upscale.py -- Video Studio per-frame Real-ESRGAN upscale (Task 7.3).

Everything that runs FOR REAL in the sandbox (01_SANDBOX_WORKFLOW.md): the
Real-ESRGAN recipe (reused verbatim from Task 2.4 / Image Studio) validates,
the hard caps clamp input length/resolution, the pollable job upscales every
frame of a short clip with PER-FRAME progress + ETA, every frame is GENUINELY
resized larger (not a labelled placeholder), the job is BASE-INDEPENDENT (only
the small `image_upscale` tool resident -- NO Flux base, even when one was
warm), the audio-preservation plumbing + the ffmpeg-absent
guards behave, the before/after clip pair + guarded download work, and the
scale factor (2x/4x) clamps. The real per-frame Real-ESRGAN pass + real ffmpeg
extraction/mux + VRAM/quality are docs/DEFERRED_VERIFICATION.md rows (DV-264..).
"""

from __future__ import annotations

import base64
import io
import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import clip_io, comfy_driver, config, model_manager, session
from backend.products.video_studio import render, upscale


# ---------------------------------------------------------------------------
# fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture()
def client():
    import backend.main as m

    with TestClient(m.app) as c:
        yield c
    # Reset the shared Model Manager + session between tests.
    model_manager.get_manager().release_all()
    session.get_store().wipe_all()


def _clip_data_url(frames: int = 6, w: int = 80, h: int = 60, duration: int = 100) -> str:
    """A short clip as an animated WebP (distinct per-frame colours so a
    genuine per-frame resize is easy to verify)."""
    imgs = [Image.new("RGB", (w, h), (i * 37 % 255, 60, 180)) for i in range(frames)]
    buf = io.BytesIO()
    imgs[0].save(buf, "WEBP", save_all=True, append_images=imgs[1:], duration=duration, loop=0)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


def _wait(client, job_id, *, timeout=15.0):
    deadline = time.time() + timeout
    body = client.get(f"/api/video_studio/upscale/job/{job_id}").json()
    while body["status"] not in ("complete", "error", "cancelled") and time.time() < deadline:
        time.sleep(0.02)
        body = client.get(f"/api/video_studio/upscale/job/{job_id}").json()
    return body


def _start(client, **overrides):
    payload = {"clip": _clip_data_url()}
    payload.update(overrides)
    return client.post("/api/video_studio/upscale", json=payload)


def _decode_size(data_url: str):
    raw = base64.b64decode(data_url.split(",", 1)[1])
    with Image.open(io.BytesIO(raw)) as im:
        return im.size


# ---------------------------------------------------------------------------
# 1. Recipe -- Task 2.4's reused workflow parses, validates strict
# ---------------------------------------------------------------------------


def test_reused_recipe_is_image_studios_task_2_4_upscale_json():
    """`upscale.UPSCALE_WORKFLOW` points at the SAME file Image Studio's Edit
    "Upscale" endpoint drives -- literally reused, not re-authored."""
    assert upscale.UPSCALE_WORKFLOW.parent.name == "workflows"
    assert upscale.UPSCALE_WORKFLOW.parent.parent.name == "image_studio"
    assert upscale.UPSCALE_WORKFLOW.name == "upscale.json"
    assert upscale.UPSCALE_WORKFLOW.is_file()


def test_recipe_validates_strict():
    wf = comfy_driver.load_workflow(upscale.UPSCALE_WORKFLOW)
    report = comfy_driver.validate_workflow(wf, strict_models=True)
    assert report.unknown_models == []
    assert report.node_count >= 4


def test_recipe_model_files_are_realesrgan_and_manifested():
    wf = comfy_driver.load_workflow(upscale.UPSCALE_WORKFLOW)
    files = {r.filename for r in comfy_driver.collect_model_references(wf)}
    assert "RealESRGAN_x2plus.pth" in config.IMAGE_STUDIO_EDIT_UPSCALE_MODELS.values()
    assert files <= comfy_driver.known_model_files()
    assert not any("flux" in f.lower() for f in files)


def test_recipe_injection_targets_resolve():
    wf = comfy_driver.load_workflow(upscale.UPSCALE_WORKFLOW)
    for title in ("Input Image", "Load Upscaler", "Resize To Target"):
        comfy_driver.resolve_node(wf, f"title:{title}")


# ---------------------------------------------------------------------------
# 2. Caps + capability -- hard limits + the honest expectation copy
# ---------------------------------------------------------------------------


def test_caps_endpoint_exposes_hard_caps_and_expectation(client):
    body = client.get("/api/video_studio/upscale/caps").json()
    caps = body["caps"]
    assert caps["max_seconds"] == config.VIDEO_STUDIO_UPSCALE_MAX_SECONDS
    assert caps["max_frames"] == config.VIDEO_STUDIO_UPSCALE_MAX_FRAMES
    assert caps["max_edge"] == config.VIDEO_STUDIO_UPSCALE_MAX_EDGE
    assert caps["expectation"] == config.VIDEO_STUDIO_UPSCALE_EXPECTATION
    assert "slow" in caps["expectation"].lower()
    assert caps["base_independent"] is True
    assert caps["audio_preserved"] is True
    assert caps["scales"] == [2, 4]
    # 4.9GB at 4x (DV-267), base-independent -> a big margin under 16GB.
    assert caps["est_peak_vram_gb"] == 4.9
    assert caps["vram_margin_gb"] == round(16.0 - caps["est_peak_vram_gb"], 2)
    assert body["capability"]["available"] is True  # mock mode


def test_capability_endpoint(client):
    cap = client.get("/api/video_studio/upscale/capability").json()
    assert cap["available"] is True
    assert cap["mode"] == "mock"


def test_caps_helpers_clamp():
    assert config.video_studio_upscale_working_edge(9000) == config.VIDEO_STUDIO_UPSCALE_MAX_EDGE
    assert config.video_studio_upscale_working_edge(64) == 64
    assert config.video_studio_upscale_frame_cap(1) == int(round(config.VIDEO_STUDIO_UPSCALE_MAX_SECONDS))
    assert config.video_studio_upscale_frame_cap(10_000) == config.VIDEO_STUDIO_UPSCALE_MAX_FRAMES


def test_scale_helper_clamps_to_supported_factors():
    assert config.video_studio_upscale_scale(None) == config.VIDEO_STUDIO_UPSCALE_SCALE_DEFAULT
    assert config.video_studio_upscale_scale(2) == 2
    assert config.video_studio_upscale_scale(4) == 4
    assert config.video_studio_upscale_scale(3) == config.VIDEO_STUDIO_UPSCALE_SCALE_DEFAULT


def test_output_size_helper_scales_and_clamps(monkeypatch):
    assert config.video_studio_upscale_output_size(100, 50, 2) == (200, 100)
    monkeypatch.setattr(config, "VIDEO_STUDIO_UPSCALE_MAX_OUTPUT_EDGE", 300)
    w, h = config.video_studio_upscale_output_size(1000, 500, 4)
    assert max(w, h) <= 300
    assert round(w / h, 2) == round(1000 / 500, 2)  # aspect preserved


# ---------------------------------------------------------------------------
# 3. The upscale -- one clip, per-frame progress + ETA, GENUINE resize
# ---------------------------------------------------------------------------


def test_upscale_renders_before_and_after_clips(client):
    r = _start(client, scale=2)
    assert r.status_code == 200, r.text
    done = _wait(client, r.json()["id"])
    assert done["status"] == "complete", done
    assert len(done["clips"]) == 2
    before, after = done["clips"]
    assert before["mime"].startswith(("video/", "image/"))
    assert after["mime"].startswith(("video/", "image/"))
    assert after["frames"] >= 2 and after["seconds"] > 0
    assert before["data_url"].startswith("data:")
    assert after["data_url"].startswith("data:")
    assert done["progress"] == 1.0
    assert done["total_steps"] == done["meta"]["processed_frames"] >= 2


def test_after_clip_is_genuinely_scale_x_the_before_clip(client):
    """The mock does a REAL Pillow resize -- not a labelled placeholder -- so
    the after clip's decoded pixel size is exactly `scale`x the before clip's."""
    done = _wait(client, _start(client, scale=2).json()["id"])
    before_w, before_h = _decode_size(done["clips"][0]["data_url"])
    after_w, after_h = _decode_size(done["clips"][1]["data_url"])
    assert (after_w, after_h) == (before_w * 2, before_h * 2)


def test_scale_4x_produces_a_4x_after_clip(client):
    done = _wait(client, _start(client, scale=4).json()["id"])
    before_w, before_h = _decode_size(done["clips"][0]["data_url"])
    after_w, after_h = _decode_size(done["clips"][1]["data_url"])
    assert (after_w, after_h) == (before_w * 4, before_h * 4)
    assert done["meta"]["scale"] == 4


def test_unsupported_scale_falls_back_to_default(client):
    done = _wait(client, _start(client, scale=3).json()["id"])
    assert done["status"] == "complete"
    assert done["meta"]["scale"] == config.VIDEO_STUDIO_UPSCALE_SCALE_DEFAULT


def test_per_frame_progress_and_eta_flow(client, monkeypatch):
    """An upscale reports PER-FRAME progress AND an ETA -- the mock emits
    synthetic per-frame events with a small delay so the pipeline is exercised
    for real."""
    monkeypatch.setattr(config, "VIDEO_STUDIO_UPSCALE_MOCK_STEP_DELAY_S", 0.03)
    r = _start(client, clip=_clip_data_url(frames=8))
    jid = r.json()["id"]
    saw_partial = saw_eta = False
    b = None
    for _ in range(800):
        b = client.get(f"/api/video_studio/upscale/job/{jid}").json()
        if 0 < b["progress"] < 1.0:
            saw_partial = True
        if b["eta_seconds"] is not None and b["eta_seconds"] > 0:
            saw_eta = True
        if b["status"] == "complete":
            break
        time.sleep(0.005)
    assert saw_partial, "never observed a partial per-frame progress snapshot"
    assert saw_eta, "never observed a positive ETA"
    assert b["elapsed_seconds"] is not None


def test_audio_flags_honest_in_mock(client):
    """The sandbox webp carries no audio; the meta says so honestly, and
    records that the real path preserves the source track."""
    done = _wait(client, _start(client).json()["id"])
    meta = done["meta"]
    assert meta["source_has_audio"] is False
    assert meta["audio_preserved"] is False
    assert "audio" in meta["audio_note"].lower()


# ---------------------------------------------------------------------------
# 4. Base-independence -- NO Flux base loaded (the Task-7.3 headline)
# ---------------------------------------------------------------------------


def test_upscale_is_base_independent_only_realesrgan_resident(client):
    """After an upscale, ONLY the small (SHARED) `image_upscale` tool is
    resident -- no Flux. Loading a Flux base first must be unloaded
    before the upscale."""
    mgr = model_manager.get_manager()
    mgr.acquire("image_studio", ["image_primary"])  # a warm ~11GB Flux base
    assert "image_primary" in mgr.status()["loaded_models"]

    done = _wait(client, _start(client).json()["id"])
    assert done["status"] == "complete", done
    swap = done["meta"]["model_swap"]
    assert "image_primary" in swap["unloaded_others"]
    assert swap["loaded"] == config.VIDEO_STUDIO_UPSCALE_KEY
    loaded = mgr.status()["loaded_models"]
    assert loaded == [config.VIDEO_STUDIO_UPSCALE_KEY]
    assert "image_primary" not in loaded  # no Flux
    assert done["meta"]["base_independent"] is True
    assert done["meta"]["est_peak_vram_gb"] == 4.9


def test_upscale_unloads_video_studios_own_warm_tool(client):
    """A same-product acquire adds to what is loaded, so the face-swap tool an
    earlier job left warm has to be freed first: the upscale runs alone."""
    mgr = model_manager.get_manager()
    mgr.acquire("video_studio", [config.VIDEO_STUDIO_FACESWAP_KEY])
    done = _wait(client, _start(client).json()["id"])
    assert done["status"] == "complete", done
    assert config.VIDEO_STUDIO_FACESWAP_KEY in done["meta"]["model_swap"]["unloaded_others"]
    assert mgr.status()["loaded_models"] == [config.VIDEO_STUDIO_UPSCALE_KEY]


def test_upscale_shares_the_key_with_image_studio_edit_upscale():
    """Task 7.3 says "reuse the Phase-2 integration" -- confirm it is literally
    the SAME MODEL_TABLE row Image Studio's Edit "Upscale" acquires, not a
    parallel one."""
    assert config.VIDEO_STUDIO_UPSCALE_KEY == config.IMAGE_STUDIO_EDIT_UPSCALE_KEY


# ---------------------------------------------------------------------------
# 5. Input caps -- truncation (length) + downscale (resolution)
# ---------------------------------------------------------------------------


def test_long_clip_is_capped_to_frame_limit(client, monkeypatch):
    monkeypatch.setattr(config, "VIDEO_STUDIO_UPSCALE_MAX_FRAMES", 4)
    done = _wait(client, _start(client, clip=_clip_data_url(frames=10)).json()["id"])
    assert done["status"] == "complete", done
    meta = done["meta"]
    assert meta["processed_frames"] <= 4
    assert meta["source_frames"] == 10
    assert meta["truncated"] is True
    assert "only the first" in meta["truncate_note"].lower()


def test_high_res_clip_is_downscaled_before_scaling(client, monkeypatch):
    monkeypatch.setattr(config, "VIDEO_STUDIO_UPSCALE_MAX_EDGE", 96)
    done = _wait(client, _start(
        client, clip=_clip_data_url(frames=4, w=320, h=240), scale=2,
    ).json()["id"])
    assert done["status"] == "complete", done
    clip_meta = done["meta"]["clip"]
    # capped source long edge (96) * scale (2) == 192
    assert max(clip_meta["width"], clip_meta["height"]) == 192


# ---------------------------------------------------------------------------
# 6. Result download + path-traversal guard
# ---------------------------------------------------------------------------


def test_result_download_serves_both_clips(client):
    done = _wait(client, _start(client).json()["id"])
    for clip in done["clips"]:
        dl = client.get(clip["download_url"])
        assert dl.status_code == 200
        assert len(dl.content) > 0
        assert dl.headers["content-type"] == clip["mime"]


def test_download_path_traversal_guard(client):
    jid = _wait(client, _start(client).json()["id"])["id"]
    bad = client.get(f"/api/video_studio/upscale/result/{jid}/..%2f..%2fsecret.txt")
    assert bad.status_code in (400, 404)


# ---------------------------------------------------------------------------
# 7. Validation / gating
# ---------------------------------------------------------------------------


def test_missing_clip_is_422(client):
    r = client.post("/api/video_studio/upscale", json={})
    assert r.status_code == 422


def test_unsupported_clip_type_is_422(client):
    r = _start(client, clip="data:application/zip;base64,AAAA")
    assert r.status_code == 422
    assert "unsupported" in r.json()["detail"].lower()


def test_oversize_upload_is_422(client, monkeypatch):
    monkeypatch.setattr(config, "VIDEO_STUDIO_UPSCALE_MAX_UPLOAD_MB", 0)
    r = _start(client)
    assert r.status_code == 422
    assert "cap" in r.json()["detail"].lower()


def test_unknown_job_404(client):
    assert client.get("/api/video_studio/upscale/job/vid-nope").status_code == 404


# ---------------------------------------------------------------------------
# 8. Unit: probe, capped source size, and the ffmpeg-absent guards
# ---------------------------------------------------------------------------


def test_probe_clip_reads_frames_and_fps(tmp_path):
    p = tmp_path / "c.webp"
    imgs = [Image.new("RGB", (200, 100), (i * 20, 40, 60)) for i in range(5)]
    imgs[0].save(p, "WEBP", save_all=True, append_images=imgs[1:], duration=50, loop=0)
    info = upscale.probe_clip(p)
    assert info.frames == 5
    assert info.width == 200 and info.height == 100
    assert info.fps > 0
    assert info.has_audio is False
    assert info.source == "pillow"


def _save_animation(path, fmt, n=5, size=(200, 100)):
    imgs = [Image.new("RGB", size, (i * 40, 40, 200 - i * 40)) for i in range(n)]
    imgs[0].save(path, fmt, save_all=True, append_images=imgs[1:], duration=50, loop=0)
    return path


@pytest.mark.parametrize("fmt", ["WEBP", "GIF", "PNG"])
def test_probe_clip_never_ffprobes_animated_images(tmp_path, monkeypatch, fmt):
    """KI-020: ffprobe reads animated WebP (and APNG) as 1 frame, so animated
    image formats are detected by magic bytes -- here behind a misleading
    `.mp4` name -- and probed with Pillow. The stub mimics ffprobe's misread."""
    monkeypatch.setattr(
        upscale, "_ffprobe_clip",
        lambda path: upscale.ClipInfo(200, 100, 25.0, 1, False, 0.04, "ffprobe"),
    )
    p = _save_animation(tmp_path / "clip.mp4", fmt)
    info = upscale.probe_clip(p)
    assert info.frames == 5
    assert info.source == "pillow"


def test_probe_clip_still_ffprobes_real_video_containers(tmp_path, monkeypatch):
    sentinel = upscale.ClipInfo(640, 360, 30.0, 90, True, 3.0, "ffprobe")
    monkeypatch.setattr(upscale, "_ffprobe_clip", lambda path: sentinel)
    p = tmp_path / "clip.mp4"
    p.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)
    assert upscale.probe_clip(p) is sentinel


@pytest.mark.parametrize("fmt", ["WEBP", "GIF", "PNG"])
def test_extract_frames_decodes_animated_images_without_ffmpeg(tmp_path, monkeypatch, fmt):
    """KI-020: the real upscale path's frame extraction used ffmpeg, which
    can't decode animated WebP. Animated images are now decoded with Pillow
    (frame cap and scale_to applied), so ffmpeg isn't needed for them."""
    monkeypatch.setattr(clip_io.shutil, "which", lambda name: None)
    p = _save_animation(tmp_path / "clip.bin", fmt)
    frames = render.extract_frames(p, tmp_path / "frames", max_frames=3, scale_to=(40, 20))
    assert [f.name for f in frames] == [f"frame_{i:06d}.png" for i in (1, 2, 3)]
    firsts = []
    for f in frames:
        with Image.open(f) as im:
            assert im.size == (40, 20)
            firsts.append(im.convert("RGB").getpixel((20, 10)))
    assert firsts[0] != firsts[2]  # genuinely different frames, not one repeated


def test_capped_source_size(monkeypatch):
    monkeypatch.setattr(config, "VIDEO_STUDIO_UPSCALE_MAX_EDGE", 100)
    info = upscale.ClipInfo(400, 200, 24.0, 10, False, 0.4, "test")
    assert upscale._capped_source_size(info) == (100, 50)
    small = upscale.ClipInfo(80, 60, 24.0, 10, False, 0.4, "test")
    assert upscale._capped_source_size(small) == (80, 60)  # within the cap -> native


def test_extract_frames_requires_ffmpeg_when_absent(tmp_path, monkeypatch):
    monkeypatch.setattr(clip_io.shutil, "which", lambda name: None)
    v = tmp_path / "v.mp4"
    v.write_bytes(b"x")
    with pytest.raises(render.FfmpegMissingError):
        render.extract_frames(v, tmp_path / "frames", max_frames=8)


def test_mux_audio_requires_ffmpeg_when_absent(tmp_path, monkeypatch):
    monkeypatch.setattr(clip_io.shutil, "which", lambda name: None)
    v = tmp_path / "v.mp4"
    v.write_bytes(b"x")
    with pytest.raises(render.FfmpegMissingError):
        render.mux_audio(v, v, out_path=tmp_path / "out.mp4")


def test_realesrgan_present_checks_the_upscale_models_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "COMFY_UPSCALE_MODELS_DIR", tmp_path)
    assert upscale.realesrgan_present() is False
    (tmp_path / "RealESRGAN_x2plus.pth").write_bytes(b"x")
    assert upscale.realesrgan_present() is True


# ---------------------------------------------------------------------------
# 8. The "Enhance" option (2026-12-08): clean each frame up before the upscale
# ---------------------------------------------------------------------------

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from backend.products.image_studio import enhance as image_enhance  # noqa: E402


def _dark_noisy_frames(count: int = 6, w: int = 64, h: int = 48, seed: int = 3):
    """A dim, blue-tinted, noisy clip: one scene with a small per-frame drift,
    the kind of phone clip the Enhance option is for."""
    rng = np.random.default_rng(seed)
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[..., 0] = np.linspace(20, 70, w)[None, :]
    base[..., 1] = np.linspace(25, 80, h)[:, None]
    base[..., 2] = 90.0
    frames = []
    for i in range(count):
        noisy = base + i * 1.5 + rng.normal(0, 12, base.shape)
        frames.append(Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8), "RGB"))
    return frames


def _clip_from(frames, duration: int = 100) -> str:
    buf = io.BytesIO()
    frames[0].save(buf, "WEBP", save_all=True, append_images=frames[1:], duration=duration,
                   loop=0, lossless=True)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


def test_enhance_frames_uses_one_correction_for_the_whole_clip():
    """Two identical frames come out identical (the correction is measured
    once, not per frame), and the dim clip gets brighter."""
    frames = _dark_noisy_frames(4)
    frames = [frames[0], frames[0].copy(), frames[2], frames[3]]
    opts = image_enhance.FrameOptions.build(auto_fix=True, denoise="off", sharpen=0)
    out, applied, stats = image_enhance.enhance_frames(frames, opts)
    assert len(out) == 4 and all(f.size == frames[0].size for f in out)
    assert np.array_equal(np.asarray(out[0]), np.asarray(out[1]))
    assert applied == ["exposure and colour (one correction for the whole clip)"]
    assert {"wb_gains", "gamma", "mean_luma_before"} <= set(stats)
    assert np.asarray(out[2]).mean() > np.asarray(frames[2]).mean() + 5


def test_per_frame_fixes_would_differ_but_the_clip_fix_does_not():
    """The reason for one correction: frames that differ slightly get slightly
    different per-frame fixes (flicker), while the clip correction applies the
    same curve to every frame."""
    frames = _dark_noisy_frames(6)
    one = image_enhance.measure_fix(frames)
    per = [image_enhance.measure_fix([f]) for f in frames]
    assert len({round(p.gamma, 4) for p in per}) > 1
    a = np.asarray(image_enhance.apply_fix(frames[0], one), dtype=np.int16)
    b = np.asarray(image_enhance.apply_fix(frames[0].copy(), one), dtype=np.int16)
    assert np.array_equal(a, b)


def test_temporal_denoise_reduces_noise_and_keeps_frame_count(monkeypatch):
    frames = _dark_noisy_frames(5)
    seen = []
    opts = image_enhance.FrameOptions.build(auto_fix=False, denoise="strong", sharpen=0)
    out, applied, _ = image_enhance.enhance_frames(frames, opts, on_frame=lambda i, n: seen.append((i, n)))
    assert len(out) == 5
    assert seen[-1] == (5, 5)
    assert applied == ["denoise (strong, using neighbouring frames)"]

    def roughness(img):
        a = np.asarray(img, dtype=np.float32)
        return float(np.abs(np.diff(a, axis=1)).mean())

    assert roughness(out[2]) < roughness(frames[2]) * 0.7


def test_temporal_denoise_falls_back_per_frame_for_very_short_clips():
    frames = _dark_noisy_frames(2)
    opts = image_enhance.FrameOptions.build(auto_fix=False, denoise="light", sharpen=0)
    out, applied, _ = image_enhance.enhance_frames(frames, opts)
    assert len(out) == 2 and applied


def test_frame_options_validate_and_clamp():
    assert image_enhance.FrameOptions.build(sharpen=5).sharpen == 1.0
    assert image_enhance.FrameOptions.build(auto_fix=False, denoise="off", sharpen=0).active is False
    with pytest.raises(ValueError):
        image_enhance.FrameOptions.build(denoise="max")


def test_enhance_settings_with_everything_off_is_no_enhance():
    settings = upscale.EnhanceSettings(auto_fix=False, denoise="off", sharpen=0, face_restore=False)
    assert upscale.VideoEnhance.from_settings(settings) is None
    assert upscale.VideoEnhance.from_settings(None) is None
    face_only = upscale.EnhanceSettings(auto_fix=False, denoise="off", sharpen=0, face_restore=True)
    assert upscale.VideoEnhance.from_settings(face_only).face_restore is True


def test_upscale_with_enhance_records_the_steps_and_brightens(client):
    frames = _dark_noisy_frames(6)
    plain = _wait(client, _start(client, clip=_clip_from(frames)).json()["id"])
    enhanced = _wait(client, _start(
        client, clip=_clip_from(frames),
        enhance={"auto_fix": True, "denoise": "light", "sharpen": 0.3},
    ).json()["id"])
    assert enhanced["status"] == "complete", enhanced
    meta = enhanced["meta"]
    assert meta["enhance"]["denoise"] == "light"
    assert meta["enhance_applied"] == [
        "exposure and colour (one correction for the whole clip)",
        "denoise (light, using neighbouring frames)",
        "sharpen",
    ]
    assert meta["enhance_stats"]["gamma"] > 0
    assert enhanced["phase"].startswith("Enhanced and upscaled")
    # Same output geometry as a plain upscale.
    assert _decode_size(enhanced["clips"][1]["data_url"]) == _decode_size(plain["clips"][1]["data_url"])

    def mean_of(clip):
        raw = base64.b64decode(clip["data_url"].split(",", 1)[1])
        with Image.open(io.BytesIO(raw)) as im:
            return float(np.asarray(im.convert("RGB")).mean())

    assert mean_of(enhanced["clips"][1]) > mean_of(plain["clips"][1]) + 5
    # The before clip is the untouched original.
    assert mean_of(enhanced["clips"][0]) == pytest.approx(mean_of(plain["clips"][0]), abs=1)


def test_upscale_without_enhance_is_unchanged(client):
    done = _wait(client, _start(client).json()["id"])
    assert done["status"] == "complete"
    assert done["meta"]["enhance"] is None
    assert done["meta"]["enhance_applied"] == []
    assert done["meta"]["model_keys"] == [config.VIDEO_STUDIO_UPSCALE_KEY]
    assert done["phase"].startswith("Upscaled")


def test_face_restore_loads_gfpgan_beside_realesrgan_and_still_no_base(client):
    mgr = model_manager.get_manager()
    mgr.acquire("image_studio", ["image_primary"])
    done = _wait(client, _start(
        client, enhance={"auto_fix": False, "denoise": "off", "sharpen": 0, "face_restore": True},
    ).json()["id"])
    assert done["status"] == "complete", done
    keys = [config.VIDEO_STUDIO_UPSCALE_KEY, config.VIDEO_STUDIO_ENHANCE_FACERESTORE_KEY]
    assert done["meta"]["model_keys"] == keys
    assert sorted(mgr.status()["loaded_models"]) == sorted(keys)
    assert "image_primary" in done["meta"]["model_swap"]["unloaded_others"]
    assert "GFPGAN" in done["meta"]["base"]
    # The sandbox says honestly that the per-frame GFPGAN pass needs the engine.
    assert any("skipped in the sandbox" in s for s in done["meta"]["enhance_applied"])


def test_enhance_rejects_an_unknown_denoise_level(client):
    r = _start(client, enhance={"denoise": "ultra"})
    assert r.status_code == 422


def test_facerestore_recipe_is_image_studios():
    assert upscale.FACERESTORE_WORKFLOW.is_file()
    assert upscale.FACERESTORE_WORKFLOW.parent == upscale.UPSCALE_WORKFLOW.parent
    assert config.VIDEO_STUDIO_ENHANCE_FACERESTORE_KEY == config.IMAGE_STUDIO_EDIT_FACERESTORE_KEY


def test_page_has_the_enhance_controls():
    page = (Path(__file__).resolve().parent.parent / "frontend" / "pages" / "video_studio.html").read_text()
    for el in ('id="up-enhance"', 'id="up-enhance-options"', 'id="up-enhance-autofix"',
               'id="up-enhance-denoise"', 'id="up-enhance-sharpen"', 'id="up-enhance-face"'):
        assert el in page
    js = (Path(__file__).resolve().parent.parent / "frontend" / "js" / "video_upscale.js").read_text()
    assert "payload.enhance" in js and "enhance_applied" in js


# ---- exact frame rates, even sizes, uneven clips (KI-021, KI-022) -----------

needs_ffmpeg = pytest.mark.skipif(
    clip_io.ffmpeg_path() is None, reason="no ffmpeg on this machine")


@pytest.mark.parametrize("size", [(950, 535), (101, 67), (1279, 719), (33, 1921)])
@pytest.mark.parametrize("scale", [2, 4])
def test_the_upscaled_size_is_even_both_ways(size, scale):
    # KI-022: 950x535 at 4x asked for 2560x1441, which an mp4 can't have.
    width, height = config.video_studio_upscale_output_size(*size, scale)
    assert width % 2 == 0 and height % 2 == 0
    ratio = size[1] / size[0]
    assert abs(height - width * ratio) <= 2 + 2 * ratio  # the shape, to a pixel or two


def _pngs(folder, count, size):
    folder.mkdir()
    paths = []
    for i in range(count):
        paths.append(folder / f"f{i}.png")
        Image.new("RGB", size, (i * 3 % 255, 80, 120)).save(paths[-1])
    return paths


@needs_ffmpeg
def test_frames_go_back_together_at_the_exact_rate(tmp_path):
    # KI-021: 29.97 became 30, and the sound drifted away from the picture.
    out = render.assemble_frames_to_mp4(
        _pngs(tmp_path / "f", 60, (100, 60)), fps=30000 / 1001, out_path=tmp_path / "out.mp4")
    info = clip_io.probe_video(out)
    assert info.frames == 60 and info.fps == pytest.approx(30000 / 1001, abs=0.001)
    assert info.seconds == pytest.approx(60 * 1001 / 30000, abs=0.01)


@needs_ffmpeg
def test_odd_sized_frames_still_make_an_mp4(tmp_path):
    out = render.assemble_frames_to_mp4(
        _pngs(tmp_path / "f", 4, (101, 67)), fps=24, out_path=tmp_path / "out.mp4")
    info = clip_io.probe_video(out)
    assert (info.width, info.height, info.frames) == (100, 66, 4)


@needs_ffmpeg
def test_an_uneven_phone_clip_keeps_its_timing_through_the_real_upscale(tmp_path, monkeypatch):
    from tests.test_clip_io import uneven_clip

    clip = uneven_clip(tmp_path / "phone.mp4", sound=True)
    info = upscale.probe_clip(clip)

    def same_frame(workflow, params, *, input_images, **kwargs):
        data = input_images["title:Input Image"].read_bytes()
        return [SimpleNamespace(data=data)]

    monkeypatch.setattr(comfy_driver, "run_workflow", same_frame)
    result = upscale._real_upscale(
        clip_path=clip, info=info, frame_cap=300, scale=2, save_dir=tmp_path / "out",
        on_progress=None, on_phase=None)
    with clip_io.ClipReader(result.path, (160, 96), max_frames=300) as reader:
        brightness = [float(frame.mean()) for frame in reader]
    # At 1 s the clip shows its 20th frame (brightness 120), at 2 s its 30th (170).
    for seconds, level in ((1.0, 120), (2.0, 170)):
        assert brightness[int(seconds * info.fps) + 1] == pytest.approx(level, abs=10)


def test_a_stuck_ffmpeg_fails_the_upscale_with_a_plain_message(tmp_path, monkeypatch):
    # KI-006: it held the job forever.
    exe = tmp_path / "ffmpeg"
    exe.write_text("#!/bin/sh\nexec sleep 60\n")
    exe.chmod(0o755)
    monkeypatch.setattr(clip_io.shutil, "which", lambda name: str(exe))
    monkeypatch.setattr(config, "FFMPEG_TIMEOUT_S", 0.3)
    for step in (
        lambda: render.extract_frames(tmp_path / "v.mp4", tmp_path / "frames", max_frames=8),
        lambda: render.assemble_frames_to_mp4([tmp_path / "f.png"], fps=24, out_path=tmp_path / "o.mp4"),
        lambda: render.mux_audio(tmp_path / "v.mp4", tmp_path / "v.mp4", out_path=tmp_path / "o.mp4"),
    ):
        with pytest.raises(render.RenderError, match="took longer than 0.3 seconds"):
            step()


@needs_ffmpeg
def test_a_broken_clip_fails_with_a_message_not_a_raw_exception(tmp_path):
    broken = tmp_path / "v.mp4"
    broken.write_bytes(b"not a video")
    with pytest.raises(render.RenderError, match="Reading the clip failed"):
        render.extract_frames(broken, tmp_path / "frames", max_frames=8)


@pytest.mark.parametrize("size, scale, made, says", [
    ((540, 960), 4, "1440×2560", "4x would be 2160×3840, but the result stops at 2560 px on the long side: "
     "this clip is 1440×2560, 2.7x its size."),
    ((1920, 1080), 2, "1920×1080", "2x would be 3840×2160, but frames over 960 px are made smaller first: "
     "this clip is 1920×1080, 1.0x its size."),
    ((540, 960), 2, "1080×1920", ""),
    ((640, 360), 4, "2560×1440", ""),
])
def test_the_real_size_is_shown_and_the_limit_named(size, scale, made, says):
    """KI-194: a clip that came back at 2.7x said "90 frame(s) at 4x"."""
    info = upscale.ClipInfo(*size, 24.0, 90, False, 3.75, "ffprobe")
    assert upscale._size_note(info, scale) == says
    phases = []
    with pytest.raises(upscale.UpscaleError):
        upscale.upscale_clip(clip_path=Path("no-such-clip.mp4"), info=info, frame_cap=90, scale=scale,
                             save_dir=Path("unused"), on_progress=None, on_phase=phases.append)
    assert made in phases[0]


def test_the_job_and_the_page_tell_the_size(client, monkeypatch, open_page):
    monkeypatch.setattr(config, "VIDEO_STUDIO_UPSCALE_MAX_OUTPUT_EDGE", 200)
    done = _wait(client, _start(client, scale=4).json()["id"])
    width, height = _decode_size(done["clips"][1]["data_url"])
    assert max(width, height) == 200
    assert f"{width}×{height}" in done["phase"] and "4x" not in done["phase"]
    assert "the result stops at 200 px" in done["meta"]["size_note"]
    # The page's result line and notes.
    assert open_page("pages/video_studio.html", """
        const input = byId('up-clip-input');
        const files = new DataTransfer();
        files.items.add(new File(['x'], 'clip.webp', { type: 'image/webp' }));
        input.files = files.files;
        input.dispatchEvent(new Event('change'));
        await later(500);
        byId('up-upscale').click();
        await later(2500);
        return [byId('up-result-meta').textContent.split(' · ').slice(0, 2), byId('up-notes').textContent.includes(size_note)];
    """, answers=f"""
        window.FileReader = class {{ readAsDataURL() {{ setTimeout(() => {{ this.result = 'data:image/webp;base64,eA=='; this.onload(); }}, 5); }} }};
        const size_note = {json.dumps(done["meta"]["size_note"])};
        const job = {json.dumps({**done, "clips": [{**clip, "data_url": "data:image/webp;base64,eA=="} for clip in done["clips"]]})};
        const answer = (method, path) => /\\/upscale($|\\/job)/.test(path) ? job : {{}};
    """) == [[f"{done['meta']['processed_frames']} frame(s)", f"{width}×{height}"], True]


@needs_ffmpeg
@pytest.mark.parametrize("sound_seconds, expected", [(3.75, 3.75), (6, 3.75), (2, 2)], ids=["same", "longer", "shorter"])
def test_the_sound_lasts_as_long_as_the_picture(tmp_path, sound_seconds, expected):
    """KI-194: `-shortest` ended it at 3.648 of 3.750 s."""
    picture, source, out = (tmp_path / name for name in ("picture.mp4", "source.mp4", "out.mp4"))
    clip_io.run_ffmpeg(["-y", "-f", "lavfi", "-i", "testsrc=s=64x48:r=24:d=3.75", "-pix_fmt", "yuv420p", str(picture)],
                       what="A test clip")
    clip_io.run_ffmpeg(["-y", "-f", "lavfi", "-i", "testsrc=s=64x48:r=24:d=6", "-f", "lavfi", "-i",
                        f"sine=440:d={sound_seconds}", "-pix_fmt", "yuv420p", str(source)], what="A test clip")
    render.mux_audio(picture, source, out_path=out)
    streams = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(out)], check=True, capture_output=True).stdout)["streams"]
    lengths = {s["codec_type"]: float(s["duration"]) for s in streams}
    assert lengths["video"] == pytest.approx(3.75, abs=0.001)
    assert lengths["audio"] == pytest.approx(expected, abs=0.03)
