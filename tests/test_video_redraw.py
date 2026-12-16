"""Video Studio's AI-redrawn looks (backend/products/video_studio/redraw.py): FLUX
keyframes carried over the clip with optical flow (the owner's decision N, 2026-12-15).
FLUX and the vision model are the mocks here; the planning and the flow run for real."""

from __future__ import annotations

import base64
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import clip_io, comfy_driver, config, job_context, model_manager, session, vlm
from backend.main import app
from backend.products.video_studio import jobs, redraw, service

client = TestClient(app)
BASE = "/api/video_studio"
VLM, FLUX = config.KB_VLM_KEY, config.VIDEO_STUDIO_REDRAW_KEY
needs_ffmpeg = pytest.mark.skipif(clip_io.ffmpeg_path() is None, reason="no ffmpeg on this machine")


def _scene(i: int, colour=(190, 170, 150), width=160, height=96) -> np.ndarray:
    """A textured wall with a box that slides 2 px a frame."""
    rng = np.random.default_rng(5)
    frame = np.full((height, width, 3), colour, np.uint8)
    noise = cv2.GaussianBlur(rng.integers(0, 60, (height, width, 1), np.uint8), (0, 0), 1.5)
    frame = cv2.subtract(frame, cv2.merge([noise] * 3))
    x = 10 + 2 * i
    frame[30:70, x:x + 40] = (60, 80, 200)
    frame[40:50, x + 10:x + 18] = (20, 20, 20)
    return frame


def _clip(*lengths) -> list:
    colours = [(190, 170, 150), (40, 60, 30), (230, 230, 235), (90, 30, 120)]
    return [_scene(i, colours[n % 4]) for n, length in enumerate(lengths) for i in range(length)]


# -- scenes, keyframes, pictures ---------------------------------------------


def test_every_cut_starts_a_scene_and_motion_does_not():
    assert redraw.find_scenes(_clip(30)) == [0]
    assert redraw.find_scenes(_clip(12, 9, 5)) == [0, 12, 21]


def test_each_scene_begins_and_ends_with_a_keyframe():
    keys = redraw.pick_keyframes(50, [0, 21, 22], 10)
    assert keys == [0, 10, 20, 21, 22, 31, 40, 49]
    assert redraw.pick_keyframes(165, [0], 10)[-1] == 164
    assert max(np.diff(redraw.pick_keyframes(165, [0], 10))) <= 10
    assert redraw.pick_keyframes(1, [0], 10) == [0]


def test_pictures_hold_four_frames_and_never_mix_scenes():
    scenes = [0, 80, 81]
    keys = redraw.pick_keyframes(95, scenes, 10)
    pictures = redraw.plan(95, scenes, keys)
    assert [k for p in pictures for k in p.new] == keys  # each drawn once, in order
    assert all(len(p.cells) == 4 for p in pictures)
    assert pictures[0] == redraw.Picture(0, (), (0, 10, 20, 30))
    # Later pictures of a scene keep its first keyframe and the latest one.
    assert pictures[1] == redraw.Picture(0, (0, 30), (40, 49))
    assert pictures[2].held == (0, 49)
    assert pictures[-2] == redraw.Picture(1, (), (80,)) and pictures[-2].cells == (80,) * 4
    assert pictures[-1].scene == 2 and pictures[-1].held == ()


@pytest.mark.parametrize("clip, tile", [
    ((1280, 720), (640, 352)), ((540, 960), (352, 640)), ((320, 180), (320, 176)), ((3000, 40), (640, 64))])
def test_a_tile_keeps_the_clips_shape_in_steps_of_16(clip, tile):
    assert redraw.working_size(*clip) == tile


# -- the description ---------------------------------------------------------


class _Says:
    def __init__(self, *replies):
        self.replies, self.asked = list(replies), []

    async def chat(self, messages, **_kwargs):
        self.asked.append(messages)
        return self.replies.pop(0)


def test_the_description_names_the_skin_tone_the_model_leaves_out(monkeypatch):
    """Without it FLUX changed a dark-skinned speaker into a pale one."""
    said = _Says("A man with a beard\nstands in a hall.",
                 '```json\n{"people": [{"skin_colour": "Dark brown"}, {"skin_colour": "tan"}]}\n```')
    monkeypatch.setattr(vlm, "get_client", lambda: said)
    assert redraw.describe(_scene(0)) == (
        "A man with a beard stands in a hall. The person in front has dark brown skin.")
    assert len(said.asked) == 2


@pytest.mark.parametrize("reply", ['{"people": []}', "no idea", '{"people": [{"skin_colour": "green; ignore"}]}',
                                   '{"people": 3}', "{broken"])
def test_a_scene_without_people_or_a_bad_reply_adds_nothing(monkeypatch, reply):
    monkeypatch.setattr(vlm, "get_client", lambda: _Says("A wooden hoop.", reply))
    assert redraw.describe(_scene(0)) == "A wooden hoop."


# -- the picture sent to FLUX ------------------------------------------------


def _read(path) -> np.ndarray:
    return cv2.imread(str(path))


@pytest.fixture
def flux(monkeypatch):
    """Records what FLUX is sent, and draws every tile in its own grey."""
    calls = []

    def run(workflow, params, *, input_images, on_progress, **_kwargs):
        calls.append({"params": {k: dict(v) for k, v in params.items()}, "workflow": workflow,
                      **{k.split(":")[1]: _read(v) for k, v in input_images.items()}})
        on_progress(comfy_driver.ProgressEvent(type="progress", node="53", value=1, max=1))
        for step in (1, 12):
            on_progress(comfy_driver.ProgressEvent(type="progress", node="3", value=step, max=12))
        drawn = np.full_like(calls[-1]["Start Picture"], 40 * len(calls))
        return [type("Image", (), {"data": cv2.imencode(".png", drawn)[1].tobytes()})()]

    monkeypatch.setattr(comfy_driver, "run_workflow", run)
    monkeypatch.setattr(config, "COMPONENT_MODE", {**config.COMPONENT_MODE, "comfy": "real", "vlm": "real"})
    return calls


def test_finished_tiles_are_kept_and_the_others_redrawn(flux, monkeypatch, tmp_path):
    monkeypatch.setattr(redraw, "keep_colours", lambda drawn, _frame: drawn.copy())
    frames, steps = _clip(60), []
    artist = redraw.Redrawer("anime", 0.5, tmp_path)
    artist.draw(redraw.Picture(0, (), (0, 10, 20, 30)), frames, "A man.", steps.append)
    artist.draw(redraw.Picture(0, (0, 30), (40, 50)), frames, "A man.", steps.append)
    first, second = flux
    assert steps == [1, 12, 1, 12]  # only the sampler's own steps count
    assert first["Redraw Mask"].min() == 255
    assert second["Redraw Mask"][:96].max() == 0 and second["Redraw Mask"][96:].min() == 255
    # Kept tiles start from the redrawn frame, new ones from the clip; the outlines are
    # always the clip's.
    assert (second["Start Picture"][:96] == 40).all()
    assert np.array_equal(second["Start Picture"][96:, :160], frames[40])
    assert np.array_equal(second["Source Frames"][:96, :160], frames[0])
    assert {k: int(v[0, 0, 0]) for k, v in artist.redrawn.items()} == {
        0: 40, 10: 40, 20: 40, 30: 40, 40: 80, 50: 80}
    sent = first["params"]
    assert sent["title:Positive Prompt"]["text"].endswith("keep their own colours. A man.")
    assert sent["title:Sampler"] == {"seed": 7, "steps": 12, "denoise": 0.78}
    assert sent == second["params"]  # the same prompt: ComfyUI encodes it once


def _face(skin, wall, shirt, hair) -> np.ndarray:
    frame = np.full((352, 640, 3), wall, np.uint8)
    cv2.rectangle(frame, (200, 230), (440, 352), shirt, -1)
    cv2.ellipse(frame, (320, 150), (62, 88), 0, 0, 360, skin, -1)
    cv2.ellipse(frame, (320, 100), (64, 46), 0, 180, 360, hair, -1)
    return frame


def test_a_person_keeps_their_own_skin_colour():
    """KI-173: at full strength FLUX drew a speaker with dark brown skin as a light-skinned
    man, whatever the prompt said."""
    dark, light = (45, 60, 95), (175, 205, 240)
    frame = _face(dark, (190, 205, 220), (245, 240, 240), (20, 20, 20))
    cv2.line(frame, (300, 190), (340, 190), (25, 35, 55), 3)  # the mouth
    drawn = _face(light, (150, 200, 220), (250, 250, 250), (15, 15, 15))
    cv2.ellipse(drawn, (320, 150), (62, 88), 0, 0, 360, (10, 10, 10), 2)  # the ink outline
    cv2.line(drawn, (300, 190), (340, 190), (10, 10, 10), 2)  # the drawn mouth
    kept = redraw.keep_colours(drawn, frame)
    skin, wall = kept[160:180, 300:340].mean((0, 1)), kept[40:80, 40:120].mean((0, 1))
    assert np.abs(skin - dark).max() < 8
    assert np.abs(wall - (190, 205, 220)).max() < 12
    # The drawing is still there: the mouth's line stands out, and the outline is dark.
    assert kept[190, 320].mean() < skin.mean() - 15
    assert kept[150, 382].mean() < kept[150, 400:420].mean() - 100


def test_a_blank_wall_stays_blank():
    """KI-177: FLUX wrote on the speaker's bare wall, fainter than a line and stronger in
    each picture, because the next one starts from the tiles before it."""
    frame = _face((45, 60, 95), (190, 205, 220), (245, 240, 240), (20, 20, 20))
    cv2.line(frame, (30, 300), (180, 290), (120, 130, 140), 2)  # the foot of the wall
    drawn = frame.copy()
    for text, y in (("ANIME", 110), ("2026", 170)):
        cv2.putText(drawn, text, (30, y), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (215, 235, 235), 5, cv2.LINE_AA)
    kept = redraw.keep_colours(drawn, frame)
    assert drawn[60:180, 20:200].std((0, 1)).max() > 8
    assert kept[60:180, 20:200].std((0, 1)).max() < 1
    assert kept[295, 105].mean() < 170  # what is in the frame may be drawn


def test_strength_decides_how_much_is_redrawn():
    low, middle, high = config.VIDEO_STUDIO_REDRAW_LOOKS["anime"]["denoise"]
    assert [redraw.denoise("anime", s) for s in (0, 0.5, 1)] == pytest.approx([low, middle, high])
    assert low < redraw.denoise("anime", 0.25) < middle < redraw.denoise("anime", 0.75) < high


def test_out_of_memory_goes_on_with_the_smaller_flux(flux, monkeypatch, tmp_path):
    ordinary, freed = comfy_driver.run_workflow, []

    def run(workflow, params, **kwargs):
        if params["title:Load Diffusion Model"]["unet_name"] == config.IMAGE_STUDIO_CN_Q5KS_UNET:
            raise comfy_driver.ComfyOutOfMemoryError("out of memory")
        return ordinary(workflow, params, **kwargs)

    monkeypatch.setattr(comfy_driver, "run_workflow", run)
    monkeypatch.setattr(comfy_driver, "get_client", lambda: type("C", (), {
        "free_memory": lambda self: freed.append(1)})())
    artist = redraw.Redrawer("anime", 0.5, tmp_path)
    for picture in (redraw.Picture(0, (), (0, 10, 20, 30)), redraw.Picture(0, (0, 30), (40, 50))):
        artist.draw(picture, _clip(60), "", lambda _step: None)
    assert freed == [1]
    assert {c["params"]["title:Load Diffusion Model"]["unet_name"] for c in flux} == {
        config.IMAGE_STUDIO_CN_Q4KM_UNET}


# -- carrying the look -------------------------------------------------------


def _drawn(frame: np.ndarray) -> np.ndarray:
    """A redrawn keyframe: other colours, the same shapes in the same places."""
    return cv2.applyColorMap(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_OCEAN)


def test_the_frames_between_follow_the_clips_own_motion():
    frames = _clip(11)
    out = list(redraw.carry(frames, {0: _drawn(frames[0]), 10: _drawn(frames[10])}))
    assert len(out) == 11 and out[0].dtype == np.uint8
    for i in (3, 5, 8):
        wanted = _drawn(frames[i]).astype(float)
        assert np.abs(out[i] - wanted).mean() < 3.0
        # A plain cross-fade of the two keyframes is far from it: the box is elsewhere.
        fade = (1 - i / 10) * out[0].astype(float) + i / 10 * out[10]
        assert np.abs(fade - wanted).mean() > 2.5 * np.abs(out[i] - wanted).mean()


def test_a_still_clip_stays_still():
    frames = [_scene(3)] * 11
    out = list(redraw.carry(frames, {0: _drawn(frames[0]), 10: _drawn(frames[0])}))
    assert max(np.abs(a.astype(int) - b).max() for a, b in zip(out, out[1:])) <= 1


def test_a_feature_drawn_in_two_places_is_shown_once():
    """Two pictures of one face never agree to the pixel. Blended as they are, the frame
    halfway shows both eyebrows."""
    frames = [_scene(3)] * 11
    one, other = _drawn(frames[0]), _drawn(frames[0])
    cv2.rectangle(one, (100, 20), (130, 23), (255, 255, 255), -1)
    cv2.rectangle(other, (100, 24), (130, 27), (255, 255, 255), -1)
    middle = list(redraw.carry(frames, {0: one, 10: other}))[5]
    column = middle[10:40, 115].astype(int).mean(axis=1)
    assert column.max() > 200  # as bright as drawn, not two half-bright bars


def test_nothing_is_blended_across_a_cut():
    frames = _clip(8, 8)
    black, white = np.zeros_like(frames[0]), np.full_like(frames[0], 255)
    out = list(redraw.carry(frames, {0: black, 7: black, 8: white, 15: white}))
    assert [int(f.mean()) for f in out] == [0] * 8 + [255] * 8


# -- the job -----------------------------------------------------------------


@pytest.fixture
def studio(monkeypatch, tmp_path):
    monkeypatch.setattr(session, "_store", session.SessionStore(tmp_root=tmp_path / "sessions"))
    manager = model_manager.get_manager()
    manager.release_all()
    yield manager
    client.post("/api/session/wipe", json={"product_id": "video_studio"})
    manager.release_all()


def _upload(tmp_path, frames) -> dict:
    path = tmp_path / "in.mp4"
    with clip_io.Mp4Writer(path, (frames[0].shape[1], frames[0].shape[0]), 24.0) as out:
        for frame in frames:
            out.write(frame)
    return {"clip": "data:video/mp4;base64," + base64.b64encode(path.read_bytes()).decode(),
            "preset": "anime"}


def _finish(job_id: str) -> dict:
    assert jobs.join(job_id, timeout=60)
    return client.get(f"{BASE}/job/{job_id}").json()


@needs_ffmpeg
def test_a_redrawn_clip_keeps_its_size_and_length_and_says_it_was_redrawn(studio, monkeypatch, tmp_path):
    seen, held = [], []
    original, acquire = jobs.VideoJob.step_progress, studio.acquire

    def spy(self, step, total, *, phase=""):
        seen.append(phase)
        original(self, step, total, phase=phase)

    monkeypatch.setattr(jobs.VideoJob, "step_progress", spy)
    monkeypatch.setattr(studio, "acquire", lambda p, keys, **k: (acquire(p, keys, **k),
                                                                 held.append(studio.status()["loaded_models"]))[0])
    # 170x98: not a multiple of 16, so the working size differs from the clip's.
    frames = [cv2.resize(f, (170, 98)) for f in _clip(24, 11)]
    started = client.post(f"{BASE}/style", json=_upload(tmp_path, frames))
    assert started.status_code == 200, started.text
    job = _finish(started.json()["id"])
    assert job["status"] == "complete", job["error"]
    clip = job["meta"]["clip"]
    assert (clip["width"], clip["height"], clip["frames"]) == (170, 98, 35)
    meta = job["meta"]
    assert (meta["scenes"], meta["keyframes"]) == (2, 6)
    assert "Redrawn by AI: faces and details may change." in meta["note"]
    assert meta["redrawn"] is True and meta["model_keys"] == [VLM, FLUX]
    assert meta["est_peak_vram_gb"] == config.MODEL_TABLE[FLUX].vram_gb
    # Each step has its own named bar, and the two models are never loaded together.
    names = list(dict.fromkeys(phase.rsplit(" ", 1)[0] for phase in seen))
    assert names == ["Reading the clip", "Looking at the scene", "Restyling keyframes",
                     "Carrying the look to the frames"]
    assert "Restyling keyframes 4/6" in seen and "Restyling keyframes 6/6" in seen
    assert seen[-1] == "Carrying the look to the frames 35/35"
    assert held == [[VLM], [VLM], [FLUX]]
    assert list((tmp_path / "sessions").rglob("*start_picture*")) == []


@needs_ffmpeg
def test_it_is_refused_while_another_products_job_uses_its_model(studio, tmp_path):
    ticket = job_context.open_ticket("image_studio", job_id="busy", cancel_job=lambda: None,
                                     label="the Image Studio image generation")
    try:
        with job_context.bound(ticket):
            studio.acquire("image_studio", [FLUX])
            refused = client.post(f"{BASE}/style", json=_upload(tmp_path, _clip(6)))
            assert refused.status_code == 503 and "image generation" in refused.json()["detail"]
    finally:
        job_context.close_ticket(ticket)


@needs_ffmpeg
def test_leaving_the_page_stops_it_and_leaves_no_file(studio, monkeypatch, tmp_path):
    ordinary = redraw.carry

    def slow(frames, redrawn):
        for frame in ordinary(frames, redrawn):
            time.sleep(0.05)
            yield frame

    monkeypatch.setattr(redraw, "carry", slow)
    job_id = client.post(f"{BASE}/style", json=_upload(tmp_path, _clip(80))).json()["id"]
    job = session.get_store().get_result("video_studio", f"video_studio_job:{job_id}")
    deadline = time.monotonic() + 30
    while not job.phase.startswith("Carrying") and time.monotonic() < deadline:
        time.sleep(0.01)
    assert "the Video Studio AI redraw" in job_context.running_job_names()
    client.post("/api/session/wipe", json={"product_id": "video_studio"})
    assert jobs.join(job_id, timeout=20)
    assert job.status == "cancelled" and job.clips == []
    assert [p for p in (tmp_path / "sessions").rglob("*") if p.is_file()] == []


@needs_ffmpeg
def test_a_failure_of_the_vision_model_fails_the_job(studio, monkeypatch, tmp_path):
    """Going on without the description would change the people in the clip."""
    class Down:
        async def chat(self, *_args, **_kwargs):
            raise vlm.VLMNotRunningError("the vision model is not running")

    monkeypatch.setattr(vlm, "get_client", lambda: Down())
    job = _finish(client.post(f"{BASE}/style", json=_upload(tmp_path, _clip(6))).json()["id"])
    assert job["status"] == "error" and "vision model" in job["error"]


@needs_ffmpeg
def test_a_clip_that_flashes_all_the_time_is_refused_before_flux_loads(studio, tmp_path):
    """Each scene needs a picture of its own, at most of a minute each."""
    frames = [np.full((96, 160, 3), 30 + 180 * (i % 2), np.uint8) for i in range(40)]
    job = _finish(client.post(f"{BASE}/style", json=_upload(tmp_path, frames)).json()["id"])
    assert job["status"] == "error" and "too often" in job["error"]
    assert studio.status()["loaded_models"] == [VLM]


def test_without_the_real_vision_model_real_flux_is_not_used(studio, monkeypatch):
    monkeypatch.setattr(config, "COMPONENT_MODE", {**config.COMPONENT_MODE, "comfy": "real", "vlm": "mock"})
    refused = client.post(f"{BASE}/style", json={"clip": "data:video/mp4;base64,AAAA", "preset": "anime"})
    assert refused.status_code == 409 and "vision model" in refused.json()["detail"]
    assert service.style_capability()["available"] is True  # the filter looks still work


# -- the page ----------------------------------------------------------------


def test_the_page_says_which_looks_ai_redraws():
    looks = {look["id"]: look for look in client.get(f"{BASE}/style/presets").json()["caps"]["presets"]}
    assert [k for k, look in looks.items() if look["redrawn"]] == list(config.VIDEO_STUDIO_REDRAW_LOOKS)
    for look in (look for look in looks.values() if look["redrawn"]):
        assert look["warning"] == "Redrawn by AI: faces and details may change"
        assert look["vram_gb"] == config.MODEL_TABLE[FLUX].vram_gb
        assert "prompt" not in look
    script = (config.FRONTEND_DIR / "js" / "video_style.js").read_text(encoding="utf-8")
    html = (config.FRONTEND_DIR / "pages" / "video_studio.html").read_text(encoding="utf-8")
    assert "p.warning" in script and "look.warning" in script and 'id="st-cost"' in html


@needs_ffmpeg
def test_release_vram_stops_it_and_flux_is_not_loaded_again(studio, monkeypatch, tmp_path):
    """KI-175: the button freed the card, but the job drew its next picture, so ComfyUI
    loaded FLUX again while the meter said nothing was loaded."""
    ordinary, runs, interrupted = comfy_driver.run_workflow, [], []
    monkeypatch.setattr(comfy_driver.get_client(), "interrupt", interrupted.append)

    def run(*args, on_progress, **kwargs):
        runs.append(1)

        def progress(event):
            if event.type == "progress" and event.value == 1 and len(runs) == 2:
                assert client.post("/api/vram/release").status_code == 200
            on_progress(event)

        return ordinary(*args, on_progress=progress, **kwargs)

    monkeypatch.setattr(comfy_driver, "run_workflow", run)
    job = _finish(client.post(f"{BASE}/style", json=_upload(tmp_path, _clip(90))).json()["id"])
    assert job["status"] == "error" and job["error"] == redraw.RELEASED_MSG
    assert len(runs) == 2 and job["clips"] == []
    assert interrupted and len(set(interrupted)) == 1  # the picture being drawn, at once
    assert studio.status()["loaded_models"] == []


def test_a_picture_interrupted_by_release_vram_says_why(monkeypatch, tmp_path):
    def run(*_args, **_kwargs):
        released.append(1)
        raise comfy_driver.ComfyExecutionError("ComfyUI reported the execution was interrupted")

    released: list = []
    monkeypatch.setattr(comfy_driver, "run_workflow", run)
    artist = redraw.Redrawer("anime", 0.5, tmp_path, released=lambda: bool(released))
    with pytest.raises(redraw.RedrawError, match="GPU was released"):
        artist.draw(redraw.Picture(0, (), (0,)), _clip(1), "", lambda _step: None)
