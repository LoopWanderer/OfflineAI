"""test_video_faceswap.py -- Video face swap (Task 7.2: per-frame ReActor).

Everything that runs FOR REAL in the sandbox (01_SANDBOX_WORKFLOW.md): the
ReActor per-frame recipe validates, the hard caps clamp input length/resolution,
the pollable job swaps every frame of a short clip with PER-FRAME progress + ETA,
the swap HOLDS across frames without flicker, the job is BASE-INDEPENDENT (only
the ~2GB `video_faceswap` tool resident -- NO Flux base, even when one was
warm), the optional GFPGAN restore pass toggles, the audio-
preservation plumbing + the ffmpeg-absent guard behave, and the clip player
data-URL + guarded download work. The real ReActor swap + real audio remux +
VRAM/quality are docs/DEFERRED_VERIFICATION.md rows (DV-259..).
"""

from __future__ import annotations

import base64
import io
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import clip_io, comfy_driver, config, model_manager, session
from backend.products.video_studio import faceswap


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


def _face_data_url(w: int = 256, h: int = 256) -> str:
    """A source face image (a simple synthetic 'face' so the mock has something
    recognisable to composite)."""
    im = Image.new("RGB", (w, h), (210, 180, 150))
    for x in range(w):
        for y in range(h):
            if (x - w // 2) ** 2 + (y - h // 2) ** 2 < (w // 3) ** 2:
                im.putpixel((x, y), (240, 200, 170))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _clip_data_url(frames: int = 6, w: int = 320, h: int = 240, duration: int = 100) -> str:
    """A short target clip as an animated WebP (distinct per-frame colours so the
    background clearly moves while the swapped face stays put)."""
    imgs = [Image.new("RGB", (w, h), (i * 37 % 255, 60, 180)) for i in range(frames)]
    buf = io.BytesIO()
    imgs[0].save(buf, "WEBP", save_all=True, append_images=imgs[1:], duration=duration, loop=0)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


def _wait(client, job_id, *, timeout=15.0):
    deadline = time.time() + timeout
    body = client.get(f"/api/video_studio/faceswap/job/{job_id}").json()
    while body["status"] not in ("complete", "error", "cancelled") and time.time() < deadline:
        time.sleep(0.02)
        body = client.get(f"/api/video_studio/faceswap/job/{job_id}").json()
    return body


def _start(client, **overrides):
    payload = {"source_image": _face_data_url(), "clip": _clip_data_url()}
    payload.update(overrides)
    return client.post("/api/video_studio/faceswap", json=payload)


# ---------------------------------------------------------------------------
# 1. Recipe -- parse, validate strict, injection targets resolve
# ---------------------------------------------------------------------------


def test_recipe_validates_strict():
    """The ReActor video recipe parses, is API-format, and its model files
    (InSwapper ONNX + GFPGAN) are all in the offline-bundle manifest."""
    wf = comfy_driver.load_workflow(faceswap.FACESWAP_WORKFLOW)
    report = comfy_driver.validate_workflow(wf, strict_models=True)
    assert report.unknown_models == []
    assert report.node_count >= 5


def test_recipe_model_files_are_reactor_and_manifested():
    """The recipe loads the InSwapper ONNX + GFPGAN -- the base-independent
    ReActor stack (both in the manifest, NO Flux base file)."""
    wf = comfy_driver.load_workflow(faceswap.FACESWAP_WORKFLOW)
    files = {r.filename for r in comfy_driver.collect_model_references(wf)}
    assert "inswapper_128.onnx" in files
    assert "GFPGANv1.4.pth" in files
    assert files <= comfy_driver.known_model_files()
    # No diffusion base sneaks in.
    assert not any("flux" in f.lower() for f in files)


def test_recipe_injection_targets_resolve():
    """The titles the service injects by must resolve (a caller never sends a
    broken injection)."""
    wf = comfy_driver.load_workflow(faceswap.FACESWAP_WORKFLOW)
    for title in ("Source Face", "Load Target Video", "Face Swap",
                  "Restore Face (GFPGAN)", "Video Combine"):
        comfy_driver.resolve_node(wf, f"title:{title}")


def test_restore_off_leaves_the_restore_node_out_of_the_graph():
    """KI-164: nulled with visibility 0.0, ReActor still ran GFPGAN on every frame
    (~45 s of 165 frames on the card) and blended none of it in."""
    full = comfy_driver.load_workflow(faceswap.FACESWAP_WORKFLOW)
    assert faceswap.faceswap_recipe(True) == full
    off = faceswap.faceswap_recipe(False)
    assert not [n for n in off.values() if n["class_type"] == "ReActorRestoreFace"]
    swap_id = comfy_driver.resolve_node(off, "title:Face Swap")
    combine = off[comfy_driver.resolve_node(off, "title:Video Combine")]
    assert combine["inputs"]["images"] == [swap_id, 0]  # the clip is built from the swap
    assert set(off) == set(full) - {comfy_driver.resolve_node(full, "title:Restore Face (GFPGAN)")}


@pytest.mark.parametrize("restore", [True, False])
def test_the_real_swap_sends_the_graph_for_its_restore_choice(monkeypatch, tmp_path, restore):
    sent = {}

    def run_workflow(workflow, params, **kwargs):
        sent.update(workflow=workflow, params=params)
        return [comfy_driver.ComfyImage(filename="offline_ai_video_faceswap_00001-audio.mp4", data=b"mp4")]

    monkeypatch.setattr(faceswap.comfy_driver, "run_workflow", run_workflow)
    info = faceswap.ClipInfo(width=640, height=368, fps=30.0, frames=165, has_audio=True,
                             seconds=5.5, source="ffprobe")
    result = faceswap._real_swap_uploaded(
        comfy_driver.UploadedImage(name="offline_ai_in_clip.mp4"), source_face_path=tmp_path / "face.png",
        target_clip_path=tmp_path / "clip.mp4", info=info, frame_cap=180, restore=restore,
        save_dir=tmp_path, on_progress=None)
    types = {n["class_type"] for n in sent["workflow"].values()}
    assert ("ReActorRestoreFace" in types) is restore
    assert ("title:Restore Face (GFPGAN)" in sent["params"]) is restore
    if restore:
        assert sent["params"]["title:Restore Face (GFPGAN)"]["visibility"] == config.VIDEO_STUDIO_FACESWAP_RESTORE_VISIBILITY
    assert result.restored is restore


# ---------------------------------------------------------------------------
# 2. Caps + capability -- hard limits + the honest expectation copy
# ---------------------------------------------------------------------------


def test_caps_endpoint_exposes_hard_caps_and_expectation(client):
    body = client.get("/api/video_studio/faceswap/caps").json()
    caps = body["caps"]
    assert caps["max_seconds"] == config.VIDEO_STUDIO_FACESWAP_MAX_SECONDS
    assert caps["max_frames"] == config.VIDEO_STUDIO_FACESWAP_MAX_FRAMES
    assert caps["max_edge"] == config.VIDEO_STUDIO_FACESWAP_MAX_EDGE
    assert caps["expectation"] == config.VIDEO_STUDIO_FACESWAP_EXPECTATION
    assert "every frame" in caps["expectation"]
    assert caps["base_independent"] is True
    assert caps["audio_preserved"] is True
    # ~2GB, base-independent -> a big margin under 16GB.
    assert caps["est_peak_vram_gb"] <= 4.0
    assert caps["vram_margin_gb"] == round(16.0 - caps["est_peak_vram_gb"], 2)
    assert body["capability"]["available"] is True  # mock mode


def test_capability_endpoint(client):
    cap = client.get("/api/video_studio/faceswap/capability").json()
    assert cap["available"] is True
    assert cap["mode"] == "mock"


def test_caps_helpers_clamp():
    assert config.video_studio_faceswap_working_edge(9000) == config.VIDEO_STUDIO_FACESWAP_MAX_EDGE
    assert config.video_studio_faceswap_working_edge(64) == 64
    # frame cap = min(max_seconds*fps, max_frames)
    assert config.video_studio_faceswap_frame_cap(1) == int(round(config.VIDEO_STUDIO_FACESWAP_MAX_SECONDS))
    assert config.video_studio_faceswap_frame_cap(10_000) == config.VIDEO_STUDIO_FACESWAP_MAX_FRAMES


# ---------------------------------------------------------------------------
# 3. The swap -- one clip, per-frame progress + ETA, audio flags
# ---------------------------------------------------------------------------


def test_faceswap_renders_swapped_clip(client):
    r = _start(client)
    assert r.status_code == 200, r.text
    done = _wait(client, r.json()["id"])
    assert done["status"] == "complete", done
    clip = done["clips"][0]
    assert clip["mime"].startswith(("video/", "image/"))
    assert clip["frames"] >= 2 and clip["seconds"] > 0
    assert clip["data_url"].startswith("data:")
    assert done["progress"] == 1.0
    # per-frame: total_steps == processed frames
    assert done["total_steps"] == done["meta"]["processed_frames"] >= 2


def test_per_frame_progress_and_eta_flow(client, monkeypatch):
    """A swap reports PER-FRAME progress AND an ETA -- the mock emits synthetic
    per-frame events with a small delay so the pipeline is exercised for real."""
    monkeypatch.setattr(config, "VIDEO_STUDIO_FACESWAP_MOCK_STEP_DELAY_S", 0.03)
    r = _start(client, clip=_clip_data_url(frames=8))
    jid = r.json()["id"]
    saw_partial = saw_eta = False
    b = None
    for _ in range(800):
        b = client.get(f"/api/video_studio/faceswap/job/{jid}").json()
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
    """The sandbox webp carries no audio; the meta says so honestly, and records
    that the real path preserves the source track."""
    done = _wait(client, _start(client).json()["id"])
    meta = done["meta"]
    assert meta["source_has_audio"] is False
    assert meta["audio_preserved"] is False
    assert "audio" in meta["audio_note"].lower()


# ---------------------------------------------------------------------------
# 4. Base-independence -- NO Flux base loaded (the Task-7.2 headline)
# ---------------------------------------------------------------------------


def test_faceswap_is_base_independent_only_reactor_resident(client):
    """After a swap, ONLY the small `video_faceswap` tool is resident -- no
    Flux. Loading a Flux base first must be unloaded before the swap."""
    mgr = model_manager.get_manager()
    mgr.acquire("image_studio", ["image_primary"])  # a warm ~11GB Flux base
    assert "image_primary" in mgr.status()["loaded_models"]

    done = _wait(client, _start(client).json()["id"])
    assert done["status"] == "complete", done
    swap = done["meta"]["model_swap"]
    assert "image_primary" in swap["unloaded_others"]
    assert swap["loaded"] == config.VIDEO_STUDIO_FACESWAP_KEY
    loaded = mgr.status()["loaded_models"]
    assert loaded == [config.VIDEO_STUDIO_FACESWAP_KEY]
    assert "image_primary" not in loaded  # no Flux
    assert done["meta"]["base_independent"] is True
    assert done["meta"]["est_peak_vram_gb"] <= 4.0


def test_faceswap_unloads_video_studios_own_warm_tool(client):
    """A same-product acquire adds to what is loaded, so the upscaler an earlier
    job left warm has to be freed first: the swap runs alone."""
    mgr = model_manager.get_manager()
    mgr.acquire("video_studio", [config.VIDEO_STUDIO_UPSCALE_KEY])
    done = _wait(client, _start(client).json()["id"])
    assert done["status"] == "complete", done
    assert config.VIDEO_STUDIO_UPSCALE_KEY in done["meta"]["model_swap"]["unloaded_others"]
    assert mgr.status()["loaded_models"] == [config.VIDEO_STUDIO_FACESWAP_KEY]


# ---------------------------------------------------------------------------
# 5. The swap HOLDS across frames without flicker (the Task-7.2 "Done when")
# ---------------------------------------------------------------------------


def test_swap_holds_across_frames_without_flicker():
    """`_composite_swap` places the SAME source-face inset at the SAME tracked
    position on every frame -- so the swapped region is byte-identical across
    frames (no flicker) even as the background moves."""
    src = Image.new("RGB", (128, 128), (240, 200, 170))
    face = faceswap._circular_face(src, 80)
    centre = (160, 120)
    frame_a = Image.new("RGB", (320, 240), (10, 20, 30))
    frame_b = Image.new("RGB", (320, 240), (200, 40, 60))  # very different background
    out_a = faceswap._composite_swap(frame_a, face, centre, restore=False)
    out_b = faceswap._composite_swap(frame_b, face, centre, restore=False)
    # The opaque centre of the swapped face is identical in both frames.
    assert out_a.getpixel(centre) == out_b.getpixel(centre)
    # Sample a small patch around the centre: no per-frame drift in the face.
    for dx in (-10, 0, 10):
        for dy in (-10, 0, 10):
            p = (centre[0] + dx, centre[1] + dy)
            assert out_a.getpixel(p) == out_b.getpixel(p)
    # ...while the periphery (background) genuinely differs between frames.
    assert out_a.getpixel((5, 5)) != out_b.getpixel((5, 5))


def test_mock_output_frames_show_stable_face_region(client):
    """End-to-end: decode the swapped output clip and confirm the tracked face
    region is far more stable frame-to-frame than the moving background."""
    from PIL import ImageSequence

    done = _wait(client, _start(client, clip=_clip_data_url(frames=6)).json()["id"])
    clip = done["clips"][0]
    raw = base64.b64decode(clip["data_url"].split(",", 1)[1])
    frames = [f.convert("RGB") for f in ImageSequence.Iterator(Image.open(io.BytesIO(raw)))]
    assert len(frames) >= 2
    w, h = frames[0].size
    cx = int(w * config.VIDEO_STUDIO_FACESWAP_MOCK_FACE_CX)
    cy = int(h * config.VIDEO_STUDIO_FACESWAP_MOCK_FACE_CY)

    def mad(p):  # mean abs diff of a pixel across consecutive frames
        vals = [f.getpixel(p) for f in frames]
        return sum(abs(a - b) for x, y in zip(vals[:-1], vals[1:]) for a, b in zip(x, y)) / max(1, len(vals) - 1)

    face_drift = mad((cx, cy))
    bg_drift = mad((3, 3))
    assert face_drift < bg_drift  # the face holds; the background moves


# ---------------------------------------------------------------------------
# 6. Optional GFPGAN restore pass
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("restore", [True, False])
def test_restore_toggle_reflected_in_meta(client, restore):
    done = _wait(client, _start(client, restore=restore).json()["id"])
    assert done["status"] == "complete", done
    assert done["meta"]["restored"] is restore


# ---------------------------------------------------------------------------
# 7. Input caps -- truncation (length) + downscale (resolution)
# ---------------------------------------------------------------------------


def test_long_clip_is_capped_to_frame_limit(client, monkeypatch):
    monkeypatch.setattr(config, "VIDEO_STUDIO_FACESWAP_MAX_FRAMES", 4)
    done = _wait(client, _start(client, clip=_clip_data_url(frames=10)).json()["id"])
    assert done["status"] == "complete", done
    meta = done["meta"]
    assert meta["processed_frames"] <= 4
    assert meta["source_frames"] == 10
    assert meta["truncated"] is True
    assert "only the first" in meta["truncate_note"].lower()


def test_high_res_clip_is_downscaled_to_edge_cap(client, monkeypatch):
    monkeypatch.setattr(config, "VIDEO_STUDIO_FACESWAP_MAX_EDGE", 96)
    done = _wait(client, _start(client, clip=_clip_data_url(frames=4, w=320, h=240)).json()["id"])
    assert done["status"] == "complete", done
    clip_meta = done["meta"]["clip"]
    assert max(clip_meta["width"], clip_meta["height"]) <= 96


# ---------------------------------------------------------------------------
# 8. Result player + download
# ---------------------------------------------------------------------------


def test_result_download_serves_the_clip(client):
    done = _wait(client, _start(client).json()["id"])
    clip = done["clips"][0]
    dl = client.get(clip["download_url"])
    assert dl.status_code == 200
    assert len(dl.content) > 0
    assert dl.headers["content-type"] == clip["mime"]


def test_download_path_traversal_guard(client):
    jid = _wait(client, _start(client).json()["id"])["id"]
    bad = client.get(f"/api/video_studio/faceswap/result/{jid}/..%2f..%2fsecret.txt")
    assert bad.status_code in (400, 404)


# ---------------------------------------------------------------------------
# 9. Validation / gating
# ---------------------------------------------------------------------------


def test_missing_face_is_422(client):
    r = client.post("/api/video_studio/faceswap", json={"clip": _clip_data_url()})
    assert r.status_code == 422


def test_missing_clip_is_422(client):
    r = client.post("/api/video_studio/faceswap", json={"source_image": _face_data_url()})
    assert r.status_code == 422


def test_unsupported_clip_type_is_422(client):
    r = _start(client, clip="data:application/zip;base64,AAAA")
    assert r.status_code == 422
    assert "unsupported" in r.json()["detail"].lower()


def test_oversize_upload_is_422(client, monkeypatch):
    monkeypatch.setattr(config, "VIDEO_STUDIO_FACESWAP_MAX_UPLOAD_MB", 0)
    r = _start(client)
    assert r.status_code == 422
    assert "cap" in r.json()["detail"].lower()


def test_unknown_job_404(client):
    assert client.get("/api/video_studio/faceswap/job/vid-nope").status_code == 404


# ---------------------------------------------------------------------------
# 10. Unit: probe, working-size, and the clip handed to ComfyUI
# ---------------------------------------------------------------------------


def test_probe_clip_reads_frames_and_fps(tmp_path):
    p = tmp_path / "c.webp"
    imgs = [Image.new("RGB", (200, 100), (i * 20, 40, 60)) for i in range(5)]
    imgs[0].save(p, "WEBP", save_all=True, append_images=imgs[1:], duration=50, loop=0)
    info = faceswap.probe_clip(p)
    assert info.frames == 5
    assert info.width == 200 and info.height == 100
    # fps is derived from the animation's per-frame duration when Pillow exposes
    # it, else the mock default -- either way a positive, sane rate.
    assert info.fps > 0
    assert info.has_audio is False
    assert info.source == "pillow"


@pytest.mark.parametrize("fmt", ["WEBP", "GIF", "PNG"])
def test_probe_clip_never_ffprobes_animated_images(tmp_path, monkeypatch, fmt):
    """KI-020: ffprobe reads animated WebP (and APNG) as 1 frame, so animated
    image formats are detected by magic bytes -- here behind a misleading
    `.mp4` name -- and probed with Pillow. The stub mimics ffprobe's misread."""
    monkeypatch.setattr(
        faceswap, "_ffprobe_clip",
        lambda path: faceswap.ClipInfo(200, 100, 25.0, 1, False, 0.04, "ffprobe"),
    )
    p = tmp_path / "clip.mp4"
    imgs = [Image.new("RGB", (200, 100), (i * 40, 40, 60)) for i in range(5)]
    imgs[0].save(p, fmt, save_all=True, append_images=imgs[1:], duration=50, loop=0)
    info = faceswap.probe_clip(p)
    assert info.frames == 5
    assert info.source == "pillow"


def test_probe_clip_still_ffprobes_real_video_containers(tmp_path, monkeypatch):
    sentinel = faceswap.ClipInfo(640, 360, 30.0, 90, True, 3.0, "ffprobe")
    monkeypatch.setattr(faceswap, "_ffprobe_clip", lambda path: sentinel)
    p = tmp_path / "clip.mp4"
    p.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)
    assert faceswap.probe_clip(p) is sentinel


def test_capped_working_size(monkeypatch):
    monkeypatch.setattr(config, "VIDEO_STUDIO_FACESWAP_MAX_EDGE", 100)
    info = faceswap.ClipInfo(400, 200, 24.0, 10, False, 0.4, "test")
    assert faceswap._capped_working_size(info) == (100, 50)
    small = faceswap.ClipInfo(80, 60, 24.0, 10, False, 0.4, "test")
    assert faceswap._capped_working_size(small) is None  # within the cap -> native


def test_the_video_swap_lets_go_of_its_clip_upload_even_when_the_run_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SESSION_TMP_DIR", tmp_path / "session_tmp")
    monkeypatch.setattr(comfy_driver, "_app_files", comfy_driver._AppFiles())
    clip = tmp_path / "target.mp4"
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42not-a-real-clip")
    face = tmp_path / "face.png"
    Image.new("RGB", (32, 32), "red").save(face)

    def failing_run(*args, **kwargs):
        raise comfy_driver.ComfyExecutionError("simulated failure")

    monkeypatch.setattr(comfy_driver, "run_workflow", failing_run)
    info = faceswap.ClipInfo(width=320, height=240, fps=24.0, frames=24, has_audio=False,
                             seconds=1.0, source="ffprobe")
    with pytest.raises(comfy_driver.ComfyExecutionError):
        faceswap._real_swap(
            source_face_path=face, target_clip_path=clip, info=info, frame_cap=24,
            restore=True, save_dir=tmp_path / "out", on_progress=None,
        )
    stand_in_input = comfy_driver.comfy_file_dirs()["input"]
    assert [p.name for p in stand_in_input.iterdir()] == []


# ---------------------------------------------------------------------------
# 11. What ComfyUI gets: a file it can open, at the clip's true frame rate
# ---------------------------------------------------------------------------

needs_ffmpeg = pytest.mark.skipif(
    clip_io.ffmpeg_path() is None, reason="no ffmpeg on this machine")
# VideoHelperSuite's `video_extensions` (load_video_nodes.py).
_VHS_OPENS = {".webm", ".mp4", ".mkv", ".gif", ".mov"}


def _animation(path, fmt, *, durations, size=(101, 67)):
    frames = [Image.new("RGB", size, (20 + i * 15, 90, 200 - i * 15))
              for i in range(len(durations))]
    frames[0].save(path, fmt, save_all=True, append_images=frames[1:], duration=durations, loop=0,
                   **({"lossless": True} if fmt == "WEBP" else {}))
    return path


@pytest.fixture
def real_swap(tmp_path, monkeypatch):
    """Runs the real path up to ComfyUI; returns what ComfyUI was sent."""
    face = tmp_path / "face.png"
    Image.new("RGB", (32, 32), "red").save(face)
    sent = {}

    def upload(path, **kwargs):
        sent["path"] = path
        sent["info"] = clip_io.probe_video(path)
        return SimpleNamespace(name=path.name)

    def run(workflow, params, **kwargs):
        sent.update(params=params, workflow=workflow)
        return [comfy_driver.ComfyImage(filename="out.mp4", subfolder="", type="output",
                                        data=b"mp4", path=None)]

    monkeypatch.setattr(comfy_driver, "upload_image", upload)
    monkeypatch.setattr(comfy_driver, "release_upload", lambda uploaded: None)
    monkeypatch.setattr(comfy_driver, "run_workflow", run)

    def swap(clip, *, frame_cap=100):
        sent["result"] = faceswap._real_swap(
            source_face_path=face, target_clip_path=clip, info=faceswap.probe_clip(clip),
            frame_cap=frame_cap, restore=False, save_dir=tmp_path / "out", on_progress=None)
        return sent

    return swap


@needs_ffmpeg
@pytest.mark.parametrize("fmt, suffix", [("WEBP", ".webp"), ("PNG", ".png")])
def test_an_animated_webp_or_apng_reaches_comfyui_as_an_mp4(real_swap, tmp_path, fmt, suffix):
    # KI-093: ComfyUI's video loader refuses both.
    clip = _animation(tmp_path / f"clip{suffix}", fmt, durations=[100] * 10)
    sent = real_swap(clip)
    assert sent["path"].suffix in _VHS_OPENS
    info = sent["info"]
    assert (info.width, info.height, info.frames) == (100, 66, 10)  # an mp4 has even sides
    assert info.fps == pytest.approx(10.0) and info.seconds == pytest.approx(1.0, abs=0.05)
    assert sent["params"]["title:Video Combine"]["frame_rate"] == pytest.approx(10.0)
    assert (sent["result"].width, sent["result"].height) == (100, 66)
    with clip_io.ClipReader(sent["path"], (100, 66), max_frames=20) as reader:
        reds = [float(frame[:, :, 2].mean()) for frame in reader]
    assert reds == pytest.approx([20 + i * 15 for i in range(10)], abs=4)  # every frame, in order


@needs_ffmpeg
def test_a_single_picture_and_a_long_animation_convert_too(real_swap, tmp_path):
    still = tmp_path / "still.png"
    Image.new("RGB", (64, 64), "green").save(still)
    assert real_swap(still)["info"].frames == 1
    long_clip = _animation(tmp_path / "long.webp", "WEBP", durations=[40] * 12)
    assert real_swap(long_clip, frame_cap=5)["info"].frames == 5


def test_a_gif_and_a_plain_video_go_as_they_are(real_swap, tmp_path, monkeypatch):
    gif = _animation(tmp_path / "clip.gif", "GIF", durations=[100] * 4)
    assert real_swap(gif)["path"] == gif
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)
    monkeypatch.setattr(faceswap, "_ffprobe_clip", lambda path: faceswap.ClipInfo(
        640, 360, 30000 / 1001, 90, True, 3.0, "ffprobe"))
    sent = real_swap(video)
    assert sent["path"] == video
    # KI-021: 29.97 was sent as 30, so the sound drifted away from the picture.
    assert sent["params"]["title:Video Combine"]["frame_rate"] == pytest.approx(29.97003, abs=1e-5)


@needs_ffmpeg
def test_a_phone_clip_with_uneven_frame_times_is_evened_out_first(real_swap, tmp_path):
    from tests.test_clip_io import uneven_clip

    clip = uneven_clip(tmp_path / "phone.mp4", sound=True)
    sent = real_swap(clip)
    assert sent["path"] != clip and sent["info"].has_audio
    assert not clip_io.is_uneven(sent["path"], sent["info"].fps, max_frames=300)


def test_without_ffmpeg_the_swap_says_what_is_missing(real_swap, tmp_path, monkeypatch):
    monkeypatch.setattr(clip_io.shutil, "which", lambda name: None)
    clip = _animation(tmp_path / "clip.webp", "WEBP", durations=[100] * 3)
    with pytest.raises(faceswap.render.FfmpegMissingError, match="ffmpeg is needed"):
        real_swap(clip)


@pytest.mark.parametrize("fmt", ["WEBP", "GIF", "PNG"])
def test_an_animations_frame_rate_is_its_average(tmp_path, fmt):
    # It was the first frame's (and for WebP always the 12 fps default).
    clip = _animation(tmp_path / "clip.bin", fmt, durations=[50, 50, 200, 200, 500])
    info = faceswap.probe_clip(clip)
    assert info.frames == 5 and info.fps == pytest.approx(5.0)
    assert info.seconds == pytest.approx(1.0)


@needs_ffmpeg
@pytest.mark.parametrize("sound", [True, False], ids=["with_sound", "without_sound"])
def test_a_clip_without_sound_is_not_asked_for_its_sound(real_swap, tmp_path, sound):
    """KI-192: VideoHelperSuite stopped with "VHS failed to extract audio from …"."""
    clip = tmp_path / "clip.mp4"
    clip_io.run_ffmpeg([
        "-y", "-f", "lavfi", "-i", "testsrc=s=64x48:r=10:d=1",
        *(["-f", "lavfi", "-i", "sine=440:d=1"] if sound else []), "-pix_fmt", "yuv420p", str(clip)], what="A test clip")
    sent = real_swap(clip)
    writer = sent["workflow"][comfy_driver.resolve_node(sent["workflow"], "title:Video Combine")]["inputs"]
    loader = comfy_driver.resolve_node(sent["workflow"], "title:Load Target Video")
    assert writer.get("audio") == ([loader, 2] if sound else None)
    assert sent["result"].audio_preserved is sent["result"].source_has_audio is sound
    assert writer["images"] and not [
        n for n in sent["workflow"].values() for v in n["inputs"].values()
        if isinstance(v, list) and v[0] not in sent["workflow"]]
