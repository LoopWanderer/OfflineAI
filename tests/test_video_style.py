"""Video Studio's Style mode (backend/products/video_studio/service.py): six looks
made with image filters on the CPU, no model (the owner's decision N, 2026-12-15).
The looks themselves are tested in test_style_filters.py."""

from __future__ import annotations

import base64
import io
import subprocess
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import clip_io, comfy_driver, config, job_context, model_manager, session
from backend.main import app
from backend.products.video_studio import jobs, service

client = TestClient(app)
BASE = "/api/video_studio"
needs_ffmpeg = pytest.mark.skipif(clip_io.ffmpeg_path() is None, reason="no ffmpeg on this machine")


def _frame(i: int, width: int = 160, height: int = 96) -> np.ndarray:
    frame = np.full((height, width, 3), 190, np.uint8)
    frame[20:70, 10 + 4 * i:50 + 4 * i] = (60, 80, 200)  # something that moves
    frame[:, -12:] = (40, 35, 30)
    return frame


def _mp4(path, count=12, fps=24.0, size=(160, 96), sound=False):
    with clip_io.Mp4Writer(path, size, fps) as out:
        for i in range(count):
            out.write(_frame(i % 20, *size))
    if sound:
        loud = path.with_name("sound_" + path.name)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-f", "lavfi", "-i",
             f"sine=frequency=440:duration={count / fps}", "-c:v", "copy", "-c:a", "aac",
             str(loud)], check=True)
        return loud
    return path


def _webp(count=6) -> bytes:
    images = [Image.fromarray(_frame(i)[:, :, ::-1]) for i in range(count)]
    buf = io.BytesIO()
    images[0].save(buf, "WEBP", save_all=True, append_images=images[1:], duration=100, loop=0)
    return buf.getvalue()


def _url(data: bytes, mime="video/mp4") -> str:
    return f"data:{mime};base64," + base64.b64encode(data).decode()


@pytest.fixture
def studio(monkeypatch, tmp_path):
    monkeypatch.setattr(session, "_store", session.SessionStore(tmp_root=tmp_path / "sessions"))
    manager = model_manager.get_manager()
    manager.release_all()
    yield manager
    client.post("/api/session/wipe", json={"product_id": "video_studio"})
    manager.release_all()


def _start(data: bytes, mime="video/mp4", **extra) -> str:
    started = client.post(f"{BASE}/style", json={"clip": _url(data, mime), **extra})
    assert started.status_code == 200, started.text
    return started.json()["id"]


def _finish(job_id: str) -> dict:
    assert jobs.join(job_id, timeout=60)
    return client.get(f"{BASE}/job/{job_id}").json()


def _result(job: dict, tmp_path):
    """The finished clip, written out and probed."""
    path = tmp_path / "result.mp4"
    path.write_bytes(base64.b64decode(job["clips"][0]["data_url"].split(",", 1)[1]))
    return path, clip_io.probe_video(path)


# -- what comes out ----------------------------------------------------------


@needs_ffmpeg
@pytest.mark.parametrize("look", list(config.VIDEO_STUDIO_STYLE_PRESETS))
def test_every_look_keeps_the_clips_size_length_rate_and_sound(studio, tmp_path, look):
    clip = _mp4(tmp_path / "in.mp4", fps=30000 / 1001, sound=True)
    job = _finish(_start(clip.read_bytes(), preset=look))
    assert job["status"] == "complete", job["error"]
    path, info = _result(job, tmp_path)
    assert (info.width, info.height, info.frames, info.has_audio) == (160, 96, 12, True)
    assert info.fps == pytest.approx(29.97, abs=0.01)
    meta = job["meta"]
    assert meta["style"] == {"preset": look, "label": config.VIDEO_STUDIO_STYLE_PRESETS[look]["label"],
                             "strength": 0.5, "letterbox": False}
    assert meta["audio_note"] == "original audio kept" and not meta["truncated"]
    assert job["clips"][0]["download_name"] == f"video_style_{look}.mp4"
    with clip_io.ClipReader(path, (160, 96), max_frames=99) as reader:
        styled = list(reader)
    assert np.abs(styled[5].astype(float) - _frame(5)).mean() > 2.0


@needs_ffmpeg
def test_a_phone_clip_with_uneven_frame_times_stays_in_step_with_its_sound(studio, tmp_path, monkeypatch):
    # KI-021, in Style too: every frame was played at the average rate.
    from tests.test_clip_io import uneven_clip

    monkeypatch.setattr(service, "_filtered", lambda job, source, *args: source.read())
    clip = uneven_clip(tmp_path / "phone.mp4", sound=True)
    path, info = _result(_finish(_start(clip.read_bytes())), tmp_path)
    with clip_io.ClipReader(path, (160, 96), max_frames=99) as reader:
        brightness = [float(frame.mean()) for frame in reader]
    # One second in, the clip shows its 20th frame (brightness 120).
    assert brightness[int(1.0 * info.fps) + 1] == pytest.approx(120, abs=10)


@needs_ffmpeg
def test_the_same_request_gives_the_same_clip(studio, tmp_path):
    data = _mp4(tmp_path / "in.mp4").read_bytes()
    first, second = (_finish(_start(data, preset="vector"))["clips"][0] for _ in range(2))
    assert first["data_url"] == second["data_url"]


@needs_ffmpeg
def test_strength_and_the_cinema_bars_reach_the_filter(studio, tmp_path):
    data = _mp4(tmp_path / "in.mp4").read_bytes()

    def middle(**extra):
        path, _ = _result(_finish(_start(data, **extra)), tmp_path)
        with clip_io.ClipReader(path, (160, 96), max_frames=99) as reader:
            return list(reader)[6].astype(float)

    subtle, strong = middle(strength=0.0), middle(strength=1.0)
    assert np.abs(subtle - _frame(6)).mean() < np.abs(strong - _frame(6)).mean()
    barred = middle(letterbox=True)
    assert barred[:10].mean() < 3 and strong[:10].mean() > 100
    # The bars are the cinematic look's: the other looks ignore the box.
    job = _finish(_start(data, preset="cartoon", letterbox=True))
    assert job["meta"]["style"]["letterbox"] is False


@needs_ffmpeg
def test_a_long_or_large_clip_is_capped_and_the_page_is_told(studio, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "VIDEO_STUDIO_STYLE_MAX_SECONDS", 0.5)
    monkeypatch.setattr(config, "VIDEO_STUDIO_STYLE_MAX_EDGE", 80)
    clip = _mp4(tmp_path / "in.mp4", count=24, sound=True)
    job = _finish(_start(clip.read_bytes()))
    path, info = _result(job, tmp_path)
    assert (info.width, info.height, info.frames, info.has_audio) == (80, 48, 12, True)
    assert "Only the first 12 of 24 frames" in job["meta"]["truncate_note"]
    sound = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=duration",
         "-of", "default=nw=1:nk=1", str(path)], capture_output=True, text=True, check=True).stdout
    assert float(sound) == pytest.approx(0.5, abs=0.05)  # cut with the pictures


@needs_ffmpeg
def test_a_phone_clip_filmed_upright_stays_upright(studio, tmp_path):
    """A phone stores a portrait clip sideways with a rotation beside it."""
    flat = _mp4(tmp_path / "flat.mp4")
    turned = tmp_path / "turned.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(flat), "-c", "copy",
                    "-metadata:s:v:0", "rotate=90", str(turned)], check=True)
    job = _finish(_start(turned.read_bytes()))
    _, info = _result(job, tmp_path)
    assert (info.width, info.height) == (96, 160)


@needs_ffmpeg
def test_an_animated_webp_becomes_an_mp4_at_its_own_speed(studio, tmp_path):
    job = _finish(_start(_webp(), "image/webp", preset="watercolor"))
    assert job["status"] == "complete", job["error"]
    _, info = _result(job, tmp_path)
    assert (info.frames, info.fps, info.has_audio) == (6, 10.0, False)
    assert job["meta"]["audio_note"] == "this clip has no audio track"


def test_without_ffmpeg_an_animation_comes_back_as_webp_and_says_so(studio, monkeypatch):
    monkeypatch.setattr(clip_io, "ffmpeg_path", lambda: None)
    job = _finish(_start(_webp(), "image/webp"))
    assert job["status"] == "complete", job["error"]
    clip = job["clips"][0]
    assert clip["mime"] == "image/webp" and clip["filename"].endswith(".webp")
    assert "ffmpeg is not installed" in job["meta"]["note"]


def test_without_ffmpeg_a_video_fails_with_a_plain_reason(studio, monkeypatch):
    monkeypatch.setattr(clip_io, "ffmpeg_path", lambda: None)
    job = _finish(_start(b"\x00\x00\x00\x18ftypmp42"))
    assert job["status"] == "error" and "ffmpeg is needed" in job["error"]


@needs_ffmpeg
def test_a_file_that_is_no_video_fails_with_a_plain_reason(studio):
    job = _finish(_start(b"\x00\x00\x00\x18ftypmp42not-a-real-clip"))
    assert job["status"] == "error" and "could not be read" in job["error"]


# -- no model, no lease ------------------------------------------------------


@needs_ffmpeg
@pytest.mark.parametrize("mode", ["mock", "real"])
def test_style_touches_no_model_and_leaves_the_loaded_ones(studio, monkeypatch, tmp_path, mode):
    studio.acquire("video_studio", [config.VIDEO_STUDIO_FACESWAP_KEY])
    data = _mp4(tmp_path / "in.mp4").read_bytes()

    def refuse(*_args, **_kwargs):
        raise AssertionError("Style must not touch a model")

    with monkeypatch.context() as m:
        for name in ("acquire", "release_all", "unload_product"):
            m.setattr(studio, name, refuse)
        m.setattr(comfy_driver, "run_workflow", refuse)
        m.setattr(config, "COMPONENT_MODE", {**config.COMPONENT_MODE, "comfy": mode})
        job = _finish(_start(data))
    assert job["status"] == "complete", job["error"]
    assert job["meta"]["model_keys"] == [] and not any("vram" in key for key in job["meta"])
    assert studio.status()["loaded_models"] == [config.VIDEO_STUDIO_FACESWAP_KEY]
    assert studio.exclusive_product() is None


@pytest.fixture
def slow_filter(monkeypatch):
    """A filter that takes a while, so a test can act while the job runs."""
    from backend.products.video_studio import filters

    class Slow:
        def __init__(self, *_args, **_kwargs):
            pass

        def __call__(self, frame):
            time.sleep(0.05)
            return frame

    monkeypatch.setattr(filters, "StyleFilter", Slow)


def _wait_for_progress(job_id: str):
    job = session.get_store().get_result("video_studio", f"video_studio_job:{job_id}")
    deadline = time.monotonic() + 20
    while job.step < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert job.step >= 2
    return job


@needs_ffmpeg
def test_another_product_can_load_while_a_clip_is_styled(studio, slow_filter, tmp_path):
    job_id = _start(_mp4(tmp_path / "in.mp4", count=100).read_bytes())
    _wait_for_progress(job_id)
    assert "the Video Studio style filter" in job_context.running_job_names()
    studio.acquire("text_hub", ["vlm"])  # KI-001's lease would refuse this
    assert studio.status()["loaded_models"] == ["vlm"]


@needs_ffmpeg
def test_leaving_the_page_stops_the_job_and_leaves_no_file(studio, slow_filter, tmp_path):
    job_id = _start(_mp4(tmp_path / "in.mp4", count=140).read_bytes())
    job = _wait_for_progress(job_id)
    client.post("/api/session/wipe", json={"product_id": "video_studio"})
    assert jobs.join(job_id, timeout=20)
    assert job.status == "cancelled" and job.clips == []
    assert client.get(f"{BASE}/job/{job_id}").status_code == 404
    assert [p for p in (tmp_path / "sessions").rglob("*") if p.is_file()] == []


@needs_ffmpeg
def test_each_pass_has_its_own_named_bar(studio, monkeypatch, tmp_path):
    seen = []
    original = jobs.VideoJob.step_progress

    def spy(self, step, total, *, phase=""):
        seen.append(phase)
        original(self, step, total, phase=phase)

    monkeypatch.setattr(jobs.VideoJob, "step_progress", spy)
    data = _mp4(tmp_path / "in.mp4", count=10).read_bytes()
    _finish(_start(data, preset="comic_ink"))
    assert seen == [f"Choosing the colours {i}/10" for i in range(1, 11)] + [
        f"Applying the look {i}/10" for i in range(1, 11)]
    seen.clear()
    _finish(_start(data, preset="cartoon"))  # no palette to choose: one pass
    assert seen == [f"Applying the look {i}/10" for i in range(1, 11)]


# -- the routes and the page -------------------------------------------------


def test_the_presets_route_names_the_looks_and_the_caps():
    body = client.get(f"{BASE}/style/presets").json()
    caps = body["caps"]
    assert [p["id"] for p in caps["presets"] if not p["redrawn"]] == [
        "cinematic", "watercolor", "oil_painting", "comic_ink", "vector", "cartoon"]
    assert all(p["label"] and p["description"] for p in caps["presets"])
    assert caps["default_preset"] == "cinematic" and caps["strength"]["default"] == 0.5
    assert (caps["max_seconds"], caps["max_frames"], caps["max_edge"]) == (6.0, 180, 1280)
    assert "nothing is invented" in caps["expectation"]
    assert body["capability"]["available"] is True
    assert client.get(f"{BASE}/style/caps").json() == body


def test_style_works_without_comfyui(monkeypatch):
    monkeypatch.setattr(config, "COMPONENT_MODE", {**config.COMPONENT_MODE, "comfy": "real"})
    assert service.style_capability()["available"] is True


def test_style_can_be_switched_off(studio, monkeypatch):
    monkeypatch.setattr(config, "VIDEO_STUDIO_ENABLED", False)
    refused = client.post(f"{BASE}/style", json={"clip": _url(_webp(), "image/webp")})
    assert refused.status_code == 409 and "disabled" in refused.json()["detail"]


def test_strength_is_kept_between_0_and_1():
    assert [config.video_studio_style_strength(v) for v in (None, -1, 0.3, 9, float("nan"))] == [
        0.5, 0.0, 0.3, 1.0, 0.5]


@pytest.mark.parametrize("payload, why", [
    ({"clip": "data:image/webp;base64,AAAA", "preset": "claymation"}, "unknown style"),
    ({"clip": ""}, "needs an input clip"),
    ({"clip": "not a data url"}, "base64"),
    ({"clip": "data:text/plain;base64,AAAA"}, "unsupported clip type"),
])
def test_a_bad_request_says_why(studio, payload, why):
    refused = client.post(f"{BASE}/style", json=payload)
    assert refused.status_code == 422 and why in refused.json()["detail"]


def test_an_upload_over_the_limit_is_refused(studio, monkeypatch):
    monkeypatch.setattr(config, "VIDEO_STUDIO_MAX_UPLOAD_MB", 0)
    refused = client.post(f"{BASE}/style", json={"clip": _url(b"1234")})
    assert refused.status_code == 422 and "limit" in refused.json()["detail"]


@needs_ffmpeg
def test_the_download_serves_the_clip_and_nothing_else(studio, tmp_path):
    job = _finish(_start(_mp4(tmp_path / "in.mp4").read_bytes()))
    clip = job["clips"][0]
    got = client.get(clip["download_url"])
    assert got.status_code == 200 and got.headers["content-type"] == "video/mp4"
    assert got.content == base64.b64decode(clip["data_url"].split(",", 1)[1])
    assert "video_style_cinematic.mp4" in got.headers["content-disposition"]
    assert client.get(f"{BASE}/result/{job['id']}/other.mp4").status_code == 404
    assert client.get(f"{BASE}/result/{job['id']}/..%2F..%2Fstyle_input.mp4").status_code in (400, 404)
    assert client.get(f"{BASE}/result/vid-nope/x.mp4").status_code == 404
    assert client.get(f"{BASE}/job/vid-nope").status_code == 404


def test_the_page_has_the_looks_controls_and_no_leftovers():
    html = (config.FRONTEND_DIR / "pages" / "video_studio.html").read_text(encoding="utf-8")
    script = (config.FRONTEND_DIR / "js" / "video_style.js").read_text(encoding="utf-8")
    for kept in ("st-presets", "st-strength", "st-letterbox", "st-style", "st-player"):
        assert f'id="{kept}"' in html and f'"{kept}"' in script, kept
    for gone in ("st-seed", "st-seconds", "st-edge", "st-prompt", "st-vram"):
        assert gone not in html and gone not in script, gone


def test_the_look_cards_can_be_read_on_the_dark_page():
    """KI-172: the cards are buttons, and a browser writes a button's text in black
    unless told otherwise."""
    html = (config.FRONTEND_DIR / "pages" / "video_studio.html").read_text(encoding="utf-8")
    rule = html[html.index(".vs-preset {"):]
    assert "color: inherit" in rule[:rule.index("}")]
