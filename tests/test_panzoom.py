"""The pan-and-zoom clip of a staged photo (the owner's decision M, 2026-12-15).

No model: every frame is a window onto the photo, moved and scaled in code, the
same in mock and real mode."""

from __future__ import annotations

import base64
import io
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import clip_io, comfy_driver, config, job_context, main, model_manager, session
from backend.products.image_studio import jobs
from backend.products.image_studio.virtual_staging import panzoom

client = TestClient(main.app)
needs_ffmpeg = pytest.mark.skipif(clip_io.ffmpeg_path() is None, reason="no ffmpeg on this machine")
URL = "/api/image_studio/staging/sweep"


def _photo(width: int = 320, height: int = 240) -> np.ndarray:
    """A photo whose colour says where in it you are: red runs left to right,
    green runs top to bottom, and blue is 200 everywhere, so a border (black, or
    anything that isn't the photo) shows."""
    out = np.empty((height, width, 3), np.uint8)
    out[:, :, 2] = np.linspace(20, 240, width)[None, :]
    out[:, :, 1] = np.linspace(20, 240, height)[:, None]
    out[:, :, 0] = 200
    return out


def _png(photo: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(photo[:, :, ::-1]).save(buffer, format="PNG")
    return buffer.getvalue()


def _data_url(photo: np.ndarray) -> str:
    return "data:image/png;base64," + base64.b64encode(_png(photo)).decode()


def _place(frame: np.ndarray):
    """(left, right, top, bottom) of the photo that `frame` shows, 0..1."""
    red, green = frame[:, :, 2].astype(float).mean(0), frame[:, :, 1].astype(float).mean(1)
    return tuple((v - 20) / 220 for v in (red[0], red[-1], green[0], green[-1]))


# -- the move itself ---------------------------------------------------------


def test_the_ease_starts_and_ends_still_and_never_turns_back():
    values = [panzoom.ease(i / 100) for i in range(101)]
    steps = np.diff(values)
    assert values[0] == 0.0 and values[-1] == 1.0
    assert (steps > 0).all()
    assert steps[0] < steps[50] / 10 and steps[-1] < steps[50] / 10  # slow at both ends
    assert np.argmax(steps) in (49, 50)


@pytest.mark.parametrize("preset", list(panzoom.PRESETS))
def test_the_window_never_leaves_the_photo(preset):
    for i in range(101):
        left, top, size = panzoom.view_window(preset, i / 100)
        assert -1e-9 <= left and left + size <= 1 + 1e-9
        assert -1e-9 <= top and top + size <= 1 + 1e-9


def test_push_in_goes_from_the_whole_photo_to_the_maximum_zoom():
    sizes = [panzoom.view_window("push_in", i / 50)[2] for i in range(51)]
    assert sizes[0] == 1.0
    assert 1 / sizes[-1] == pytest.approx(config.IMAGE_STUDIO_PANZOOM_MAX_ZOOM) == pytest.approx(1.12)
    assert (np.diff(sizes) < 0).all()


@pytest.mark.parametrize("preset, sign", [("pan_right", 1), ("pan_left", -1)])
def test_a_pan_crosses_the_photo_one_way_at_one_zoom(preset, sign):
    windows = [panzoom.view_window(preset, i / 50) for i in range(51)]
    assert {round(1 / size, 6) for _l, _t, size in windows} == {1.08}
    lefts = [left for left, _t, _s in windows]
    assert (np.diff(lefts) * sign > 0).all()
    assert sorted((lefts[0], lefts[-1])) == pytest.approx([0.0, 1 - 1 / 1.08])  # edge to edge


def test_a_pan_is_never_closer_than_the_maximum_zoom(monkeypatch):
    monkeypatch.setattr(config, "IMAGE_STUDIO_PANZOOM_MAX_ZOOM", 1.05)
    assert 1 / panzoom.view_window("pan_right", 0.5)[2] == pytest.approx(1.05)


# -- the frames --------------------------------------------------------------


@pytest.mark.parametrize("preset", list(panzoom.PRESETS))
def test_every_frame_is_the_photo_with_no_border(preset):
    photo = _photo()
    frames = list(panzoom.render_frames(photo, preset, (320, 240), 30))
    assert len(frames) == 30
    for i, frame in enumerate(frames):
        assert frame.shape == (240, 320, 3)
        assert (frame[:, :, 0] == 200).all()  # a border would break this
        left, top, size = panzoom.view_window(preset, i / 29)
        assert _place(frame) == pytest.approx((left, left + size, top, top + size), abs=0.01)


def test_the_first_push_in_frame_is_the_photo_itself():
    photo = np.random.default_rng(1).integers(0, 255, (120, 160, 3), np.uint8)
    first = next(panzoom.render_frames(photo, "push_in", (160, 120), 10))
    assert np.array_equal(first, photo)


def test_the_move_is_sub_pixel():
    # At its slowest the window moves a few hundredths of a pixel a frame; with
    # whole-pixel crops those frames would repeat, then jump.
    photo = np.empty((8, 1200, 3), np.float32)
    photo[:] = np.linspace(0, 1000, 1200, dtype=np.float32)[None, :, None]
    frames = list(panzoom.render_frames(photo, "pan_right", (1200, 8), 150))
    seen = np.array([frame[4, 600, 0] for frame in frames]) * 1199 / 1000  # photo px
    wanted = np.array([panzoom.view_window("pan_right", i / 149)[0] for i in range(150)]) * 1200
    assert np.abs((seen - seen[0]) - (wanted - wanted[0])).max() < 0.1


def test_the_clip_is_the_photos_size_capped_and_even():
    assert panzoom.clip_size(1024, 768, max_edge=1920) == (1024, 768)
    assert panzoom.clip_size(4096, 3072, max_edge=1920) == (1920, 1440)
    assert panzoom.clip_size(767, 1023, max_edge=1920) == (766, 1022)


def test_a_photo_taken_sideways_is_shown_upright():
    image, exif = Image.new("RGB", (64, 32), "white"), Image.Exif()
    exif[0x0112] = 6  # the camera was turned
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    assert panzoom.read_photo(buffer.getvalue()).shape == (64, 32, 3)


# -- the file ----------------------------------------------------------------


@needs_ffmpeg
def test_the_clip_is_a_five_second_mp4_at_30_fps(tmp_path):
    seen = []
    clip = panzoom.make_clip(_png(_photo()), "push_in", tmp_path, on_frame=lambda i, n: seen.append((i, n)))
    info = clip_io.probe_video(clip.path)
    assert clip.mime == "video/mp4" and clip.note == ""
    assert (info.width, info.height, info.frames, info.fps) == (320, 240, 150, 30.0)
    assert info.seconds == pytest.approx(5.0)
    assert seen == [(i, 150) for i in range(1, 151)]


def test_without_ffmpeg_it_is_an_animated_webp_and_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(clip_io, "ffmpeg_path", lambda: None)
    photo = np.random.default_rng(1).integers(0, 255, (200, 300, 3), np.uint8)
    photo = np.asarray(Image.fromarray(photo).resize((1200, 800)))
    clip = panzoom.make_clip(_png(photo), "pan_left", tmp_path)
    assert clip.mime == "image/webp" and "ffmpeg" in clip.note
    with Image.open(clip.path) as im:
        assert im.size == (960, 640)
        assert 70 <= im.n_frames <= 75  # 5 s at 15 fps; WebP merges the near-still ends of the move
    assert (clip.seconds, clip.fps, clip.frames) == (5.0, 15.0, 75)


def test_an_unknown_move_and_an_unreadable_photo_are_plain_errors(tmp_path):
    with pytest.raises(panzoom.PanZoomError, match="unknown camera move"):
        panzoom.resolve_preset("orbit")
    with pytest.raises(panzoom.PanZoomError, match="could not read"):
        panzoom.make_clip(b"nope", "push_in", tmp_path)


# -- the job -----------------------------------------------------------------


@pytest.fixture
def studio(monkeypatch, tmp_path):
    """The app in mock mode with short clips and a clean session."""
    monkeypatch.setattr(config, "IMAGE_STUDIO_PANZOOM_SECONDS", 0.5)
    monkeypatch.setattr(session, "_store", session.SessionStore(tmp_root=tmp_path / "sessions"))
    manager = model_manager.get_manager()
    manager.release_all()
    yield manager
    client.post("/api/session/wipe", json={"product_id": "image_studio"})
    manager.release_all()


def _finish(job_id: str) -> dict:
    assert jobs.join(job_id, timeout=60)
    return client.get(f"/api/image_studio/job/{job_id}").json()


def _no_engine(monkeypatch, manager):
    """Fail the test on any Model Manager load or ComfyUI run."""
    def refuse(*_args, **_kwargs):
        raise AssertionError("the pan-and-zoom clip must not touch a model")

    monkeypatch.setattr(manager, "acquire", refuse)
    monkeypatch.setattr(manager, "release_all", refuse)
    monkeypatch.setattr(manager, "unload_product", refuse)
    monkeypatch.setattr(comfy_driver, "run_workflow", refuse)


@needs_ffmpeg
@pytest.mark.parametrize("mode", ["mock", "real"])
def test_the_job_makes_the_clip_and_leaves_the_loaded_flux_base_alone(studio, monkeypatch, mode):
    studio.acquire("image_studio", ["image_place"])
    with monkeypatch.context() as m:
        _no_engine(m, studio)
        m.setattr(config, "COMPONENT_MODE", {**config.COMPONENT_MODE, "comfy": mode})
        started = client.post(URL, json={"image": _data_url(_photo()), "preset": "pan_left"})
        assert started.status_code == 200, started.text
        job = _finish(started.json()["id"])
    assert job["status"] == "complete", job["error"]
    assert job["mode"] == "staging_sweep" and job["progress"] == 1.0
    clip = job["images"][0]
    assert clip["mime"] == "video/mp4" and clip["data_url"].startswith("data:video/mp4;base64,")
    meta = job["meta"]
    assert meta["pan_zoom"]["preset"] == "pan_left" and meta["pan_zoom"]["frames"] == 15
    assert meta["model_keys"] == [] and not any("vram" in key for key in meta)
    assert "nothing is invented" in meta["honest_limit"]
    assert studio.status()["loaded_models"] == ["image_place"]


def test_push_in_is_the_default_and_an_unknown_move_is_refused(studio):
    started = client.post(URL, json={"image": _data_url(_photo())}).json()
    assert started["meta"]["preset"] == "push_in"
    assert _finish(started["id"])["status"] == "complete"
    refused = client.post(URL, json={"image": _data_url(_photo()), "preset": "orbit"})
    assert refused.status_code == 422 and "unknown camera move" in refused.json()["detail"]


def test_the_job_says_when_the_machine_has_no_ffmpeg(studio, monkeypatch):
    monkeypatch.setattr(clip_io, "ffmpeg_path", lambda: None)
    job = _finish(client.post(URL, json={"image": _data_url(_photo())}).json()["id"])
    assert job["images"][0]["mime"] == "image/webp"
    assert "ffmpeg isn't installed" in job["meta"]["note"]


def test_another_product_can_load_while_the_clip_renders(studio, monkeypatch):
    # KI-001's lease is for jobs that use models: this one uses none.
    studio.acquire("image_studio", ["image_place"])
    monkeypatch.setattr(config, "IMAGE_STUDIO_PANZOOM_SECONDS", 60.0)
    job_id = client.post(URL, json={"image": _data_url(_photo())}).json()["id"]
    assert "the Staging pan-and-zoom clip" in job_context.running_job_names()
    studio.acquire("text_hub", ["vlm"])
    assert studio.status()["loaded_models"] == ["vlm"]
    client.post("/api/session/wipe", json={"product_id": "image_studio"})
    assert jobs.join(job_id, timeout=30)


def test_leaving_the_page_stops_the_clip_and_leaves_no_file(studio, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "IMAGE_STUDIO_PANZOOM_SECONDS", 600.0)  # far longer than the test
    job_id = client.post(URL, json={"image": _data_url(_photo())}).json()["id"]
    job = session.get_store().get_result("image_studio", f"image_studio_job:{job_id}")
    deadline = time.monotonic() + 20
    while job.progress == 0.0 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert job.progress > 0.0
    client.post("/api/session/wipe", json={"product_id": "image_studio"})
    assert jobs.join(job_id, timeout=20)
    assert job.status == "cancelled" and job.images == []
    assert client.get(f"/api/image_studio/job/{job_id}").status_code == 404
    assert [p for p in (tmp_path / "sessions").rglob("*") if p.is_file()] == []


def test_the_presets_route_offers_the_moves_and_the_honest_note():
    body = client.get("/api/image_studio/staging/presets").json()["pan_zoom"]
    assert body["presets"] == [
        {"id": "push_in", "label": "Push in"},
        {"id": "pan_right", "label": "Pan left to right"},
        {"id": "pan_left", "label": "Pan right to left"},
    ]
    assert body["default_preset"] == "push_in"
    assert "every frame is your photo" in body["honest_limit"]
    assert "not a 3D walkthrough" in body["honest_limit"]


def test_the_page_offers_the_same_moves():
    html = (config.FRONTEND_DIR / "pages" / "image_studio.html").read_text(encoding="utf-8")
    for preset, label in panzoom.PRESETS.items():
        assert f'<option value="{preset}">{label}</option>' in html
    assert "Pan-and-zoom clip" in html and "Generate sweep" not in html
