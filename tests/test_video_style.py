"""test_video_style.py -- Video Studio style transfer (Task 7.4: preset restyle over V2V).

Everything that runs FOR REAL in the sandbox (01_SANDBOX_WORKFLOW.md): the style
presets resolve, the strength slider maps onto a BOUNDED motion-preserving denoise,
the composed prompt carries the preset's fragment, the pollable job restyles a
watchable clip (the input clip's own frames re-timed + tinted -- motion preserved,
content recognizable), Style acquires the SAME exclusive Wan base generation uses
(unloads everything else first + blocks other products), and the shared clip player
+ download work. The real Wan V2V restyle quality is docs/DEFERRED_VERIFICATION.md
rows (DV-270..).
"""

from __future__ import annotations

import base64
import io
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageSequence

from backend import config, model_manager, session
from backend.products.video_studio import service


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


def _clip_data_url(frames: int = 8) -> str:
    """A tiny animated WebP with a moving bright pixel so the v2v mock has real
    MOTION (distinct frames) to preserve."""
    imgs = []
    for i in range(frames):
        im = Image.new("RGB", (320, 240), (20, 24, 40))
        for x in range(320):
            im.putpixel((x, (i * 24 + x) % 240), (240, 120, 60))
        imgs.append(im)
    buf = io.BytesIO()
    imgs[0].save(buf, "WEBP", save_all=True, append_images=imgs[1:], duration=100, loop=0)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


def _wait(client, job_id, *, timeout=20.0):
    deadline = time.time() + timeout
    body = client.get(f"/api/video_studio/job/{job_id}").json()
    while body["status"] not in ("complete", "error", "cancelled") and time.time() < deadline:
        time.sleep(0.02)
        body = client.get(f"/api/video_studio/job/{job_id}").json()
    return body


def _decode_frames(data_url: str):
    """Decode the returned clip data-URL back into its RGB frames."""
    b64 = data_url.split(",", 1)[1]
    data = base64.b64decode(b64)
    with Image.open(io.BytesIO(data)) as opened:
        return [f.convert("RGB") for f in ImageSequence.Iterator(opened)]


# ---------------------------------------------------------------------------
# 1. Config: presets + the strength -> bounded denoise mapping
# ---------------------------------------------------------------------------


def test_presets_are_nonempty_and_well_shaped():
    presets = config.VIDEO_STUDIO_STYLE_PRESETS
    assert len(presets) >= 4  # anime, watercolor, cinematic, claymation, ...
    for pid, preset in presets.items():
        assert preset["label"] and preset["prompt"]
        lo = preset["denoise_lo"]
        hi = preset["denoise_hi"]
        assert 0.0 < lo <= hi
    # The design-doc / task presets are present.
    for expected in ("anime", "watercolor", "cinematic", "claymation"):
        assert expected in presets


def test_default_preset_is_a_real_preset():
    assert config.VIDEO_STUDIO_STYLE_DEFAULT_PRESET in config.VIDEO_STUDIO_STYLE_PRESETS


def test_strength_clamps_to_unit_interval():
    assert config.video_studio_style_strength(9.0) == 1.0
    assert config.video_studio_style_strength(-3.0) == 0.0
    assert config.video_studio_style_strength(None) == config.VIDEO_STUDIO_STYLE_STRENGTH_DEFAULT
    assert config.video_studio_style_strength(float("nan")) == config.VIDEO_STUDIO_STYLE_STRENGTH_DEFAULT


def test_style_denoise_is_bounded_to_the_v2v_window_for_every_preset():
    """The tuned per-preset windows never escape the GLOBAL bounded V2V window,
    so the input clip's motion/composition ALWAYS survive (the honest promise)."""
    lo_bound = config.VIDEO_STUDIO_V2V_DENOISE_MIN
    hi_bound = config.VIDEO_STUDIO_V2V_DENOISE_MAX
    for pid in config.VIDEO_STUDIO_STYLE_PRESETS:
        for strength in (0.0, 0.25, 0.5, 0.75, 1.0):
            d = config.video_studio_style_denoise(pid, strength)
            assert lo_bound <= d <= hi_bound, (pid, strength, d)


def test_style_denoise_increases_with_strength():
    """Subtle -> strong monotonically raises the denoise within the window."""
    for pid in config.VIDEO_STUDIO_STYLE_PRESETS:
        subtle = config.video_studio_style_denoise(pid, 0.0)
        mid = config.video_studio_style_denoise(pid, 0.5)
        strong = config.video_studio_style_denoise(pid, 1.0)
        assert subtle <= mid <= strong
        assert strong > subtle  # the slider actually does something


def test_unknown_preset_denoise_falls_back_to_global_window():
    assert config.video_studio_style_denoise("does-not-exist", 0.0) == config.VIDEO_STUDIO_V2V_DENOISE_MIN
    assert config.video_studio_style_denoise("does-not-exist", 1.0) == config.VIDEO_STUDIO_V2V_DENOISE_MAX


# ---------------------------------------------------------------------------
# 2. Presets endpoint -- picker data + caps + expectation
# ---------------------------------------------------------------------------


def test_style_presets_endpoint_exposes_presets_caps_and_expectation(client):
    body = client.get("/api/video_studio/style/presets").json()
    caps = body["caps"]
    ids = [p["id"] for p in caps["presets"]]
    assert set(ids) == set(config.VIDEO_STUDIO_STYLE_PRESETS)
    assert caps["default_preset"] == config.VIDEO_STUDIO_STYLE_DEFAULT_PRESET
    # Same hard caps + honest expectation copy as every Video Studio mode.
    assert caps["max_seconds"] == config.VIDEO_STUDIO_MAX_SECONDS
    assert caps["max_edge"] == config.VIDEO_STUDIO_MAX_EDGE
    assert "several minutes" in caps["expectation"]
    assert caps["strength"]["min"] == 0.0 and caps["strength"]["max"] == 1.0
    # Each preset advertises its true (bounded) denoise window for the slider.
    for p in caps["presets"]:
        assert config.VIDEO_STUDIO_V2V_DENOISE_MIN <= p["denoise_lo"] <= p["denoise_hi"] <= config.VIDEO_STUDIO_V2V_DENOISE_MAX
    assert body["capability"]["available"] is True  # mock mode


def test_style_caps_alias_matches_presets(client):
    a = client.get("/api/video_studio/style/presets").json()
    b = client.get("/api/video_studio/style/caps").json()
    assert a["caps"]["presets"] == b["caps"]["presets"]


# ---------------------------------------------------------------------------
# 3. Restyle -- two presets restyle the test clip (the Task-7.4 "Done when")
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", ["anime", "watercolor"])
def test_two_presets_restyle_the_clip_with_motion(client, preset):
    """The headline: a preset restyles the clip and the OUTPUT keeps recognizable
    motion (multiple distinct frames -- the mock preserves the input's frames)."""
    r = client.post("/api/video_studio/style",
                    json={"clip": _clip_data_url(), "preset": preset, "strength": 0.6, "steps": 6})
    assert r.status_code == 200, r.text
    assert r.json()["mode"] == "style"
    done = _wait(client, r.json()["id"])
    assert done["status"] == "complete", done
    clip = done["clips"][0]
    assert clip["mime"].startswith(("video/", "image/"))
    assert clip["frames"] >= 2 and clip["seconds"] > 0
    # Motion preserved: the decoded frames are not all identical.
    frames = _decode_frames(clip["data_url"])
    assert len(frames) >= 2
    assert any(frames[i].tobytes() != frames[0].tobytes() for i in range(1, len(frames)))
    # It ran through the V2V recipe (thin layer), tagged as a style job.
    assert done["meta"]["style"]["preset"] == preset
    assert done["meta"]["clip"]["mode"] == "v2v"
    assert clip["download_name"] == "video_style_clip.webp"


def test_style_meta_records_the_preset_strength_and_composed_prompt(client):
    r = client.post("/api/video_studio/style",
                    json={"clip": _clip_data_url(), "preset": "claymation",
                          "strength": 0.7, "prompt": "a spinning top", "steps": 4})
    done = _wait(client, r.json()["id"])
    st = done["meta"]["style"]
    assert st["preset"] == "claymation"
    assert st["label"] == config.VIDEO_STUDIO_STYLE_PRESETS["claymation"]["label"]
    assert st["strength"] == 0.7
    assert config.VIDEO_STUDIO_V2V_DENOISE_MIN <= st["denoise"] <= config.VIDEO_STUDIO_V2V_DENOISE_MAX
    # The composed prompt folds in the preset fragment AND the user's extra detail.
    assert "claymation" in st["composed_prompt"].lower()
    assert "spinning top" in st["composed_prompt"]
    assert "motion" in st["composed_prompt"].lower()  # the preserve-motion clause


# ---------------------------------------------------------------------------
# 4. Strength slider + preset actually change the denoise
# ---------------------------------------------------------------------------


def test_strength_slider_maps_to_a_bounded_denoise_over_the_wire(client):
    """Low vs high strength on the SAME preset yields subtler vs stronger denoise,
    both inside the bounded window (a client cannot escape it)."""
    def run(strength):
        r = client.post("/api/video_studio/style",
                        json={"clip": _clip_data_url(), "preset": "anime",
                              "strength": strength, "steps": 4})
        return _wait(client, r.json()["id"])["meta"]["style"]["denoise"]

    subtle = run(0.0)
    strong = run(1.0)
    assert subtle < strong
    assert config.VIDEO_STUDIO_V2V_DENOISE_MIN <= subtle
    assert strong <= config.VIDEO_STUDIO_V2V_DENOISE_MAX


def test_out_of_range_strength_is_clamped_over_the_wire(client):
    r = client.post("/api/video_studio/style",
                    json={"clip": _clip_data_url(), "preset": "anime", "strength": 9.0, "steps": 4})
    done = _wait(client, r.json()["id"])
    assert done["meta"]["style"]["strength"] == 1.0


def test_request_over_caps_is_clamped(client):
    r = client.post("/api/video_studio/style",
                    json={"clip": _clip_data_url(), "preset": "anime",
                          "seconds": 60, "edge": 1600, "steps": 500})
    meta = _wait(client, r.json()["id"])["meta"]
    assert meta["seconds"] <= config.VIDEO_STUDIO_MAX_SECONDS
    assert meta["edge"] <= config.VIDEO_STUDIO_MAX_EDGE
    assert meta["steps"] <= config.VIDEO_STUDIO_MAX_STEPS


# ---------------------------------------------------------------------------
# 5. Exclusivity -- Style is the SAME exclusive Wan base as generation
# ---------------------------------------------------------------------------


def test_style_unloads_everything_else_and_holds_wan_exclusively(client):
    """A resident OTHER product is unloaded before Wan becomes resident, and while
    Wan is resident it is EXCLUSIVE (another product's acquire is refused)."""
    mgr = model_manager.get_manager()
    mgr.acquire("image_studio", ["image_primary"])
    assert "image_primary" in mgr.status()["loaded_models"]

    r = client.post("/api/video_studio/style",
                    json={"clip": _clip_data_url(), "preset": "anime", "steps": 4})
    done = _wait(client, r.json()["id"])
    assert done["status"] == "complete", done
    swap = done["meta"]["model_swap"]
    assert "image_primary" in swap["unloaded_others"]
    assert swap["loaded"] == config.VIDEO_STUDIO_MODEL_KEY
    assert mgr.status()["loaded_models"] == [config.VIDEO_STUDIO_MODEL_KEY]
    assert done["meta"]["exclusive"] is True
    assert mgr.exclusive_product() == config.VIDEO_STUDIO_PRODUCT_ID
    with pytest.raises(model_manager.ExclusiveGpuLockError):
        mgr.acquire("image_studio", ["image_primary"])


# ---------------------------------------------------------------------------
# 6. Result player + download (shared routes)
# ---------------------------------------------------------------------------


def test_result_download_serves_the_restyled_clip(client):
    r = client.post("/api/video_studio/style",
                    json={"clip": _clip_data_url(), "preset": "cinematic", "steps": 4})
    done = _wait(client, r.json()["id"])
    clip = done["clips"][0]
    dl = client.get(clip["download_url"])
    assert dl.status_code == 200
    assert len(dl.content) > 0
    assert dl.headers["content-type"] == clip["mime"]


# ---------------------------------------------------------------------------
# 7. Validation / gating
# ---------------------------------------------------------------------------


def test_unknown_preset_is_422(client):
    r = client.post("/api/video_studio/style",
                    json={"clip": _clip_data_url(), "preset": "not-a-style"})
    assert r.status_code == 422
    assert "unknown style preset" in r.json()["detail"]


def test_missing_clip_is_422(client):
    r = client.post("/api/video_studio/style", json={"preset": "anime"})
    assert r.status_code == 422


def test_unsupported_clip_type_is_422(client):
    r = client.post("/api/video_studio/style",
                    json={"clip": "data:application/zip;base64,AAAA", "preset": "anime"})
    assert r.status_code == 422


def test_default_preset_used_when_omitted(client):
    r = client.post("/api/video_studio/style", json={"clip": _clip_data_url(), "steps": 4})
    assert r.status_code == 200
    done = _wait(client, r.json()["id"])
    assert done["meta"]["style"]["preset"] == config.VIDEO_STUDIO_STYLE_DEFAULT_PRESET


# ---------------------------------------------------------------------------
# 8. Prompt composition units
# ---------------------------------------------------------------------------


def test_compose_style_prompt_and_negative():
    preset = config.VIDEO_STUDIO_STYLE_PRESETS["anime"]
    positive = service._compose_style_prompt(preset, "a cat on a wall")
    assert preset["prompt"] in positive
    assert "a cat on a wall" in positive
    assert "motion" in positive.lower()
    negative = service._compose_style_negative(preset, "")
    assert config.VIDEO_STUDIO_NEGATIVE_PROMPT.split(",")[0] in negative
    assert preset["negative"].split(",")[0] in negative
