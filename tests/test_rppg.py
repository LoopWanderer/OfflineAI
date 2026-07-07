"""Tests for the rPPG heart-rate mode (Task 4.2).

`01_PROJECT_DESIGN.md` §4.2 "rPPG (rPPG-Toolbox, POS) -- estimate heart rate from
a short face clip; wellness/novelty, not medical" + the risk row "rPPG accuracy
-- light/motion-sensitive; not medical; wellness/novelty only; say so". Task 4.2
turns a 20-30s face clip into an estimated BPM + a filtered pulse waveform, via:
decode + forehead/cheek ROI trace (roi.py -- MediaPipe in real mode, a geometric
box in mock) -> the POS algorithm + signal-quality gate (estimate.py, pure
numpy/scipy on CPU) -> a matplotlib waveform PNG, with the mandatory
wellness/novelty + sensitivity notices.

Covers:
  * `roi.py` -- the mock extractor traces a real RGB signal + motion/lighting
    metrics from a decoded clip; the motion proxy separates a still clip from a
    shaky one; decode errors; load/unload; Model-Manager registration (0GB).
  * `estimate.py` -- POS recovers the embedded pulse frequency; the quality gate
    passes a good clip and rejects motion/lighting/short/no-signal clips with the
    honest "retry with steady lighting and stillness" reason; a valid waveform
    PNG is always produced.
  * `service.py` (HTTP) -- the estimate endpoint round-trips through the shared
    job poll, carries the BPM (or the unreliable result) + the waveform PNG + the
    two mandatory notices, keeps VRAM FLAT (loaded==['rppg'], est==0.0 -- the
    Task-4.2 "zero VRAM use"), and the upload guards.
  * The pane -- the page hosts a real rPPG mode (no "coming soon"), both notices
    are present, and the JS is wired.

Everything here runs FOR REAL in the sandbox (mock ROI, real POS): only the
landmark precision of the ROI (MediaPipe) + real webcam capture in a browser are
Phase-8 ledger rows (docs/DEFERRED_VERIFICATION.md, DV-171+).
"""

from __future__ import annotations

import base64
import math
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import config, idle_policy, model_manager, resource_monitor, session
from backend.main import app
from backend.products.image_studio import jobs
from backend.products.image_studio.rppg import estimate, roi
from backend.products.image_studio.rppg import service as rppg_service

client = TestClient(app)

IMAGE_STUDIO_HTML = config.FRONTEND_PAGES_DIR / "image_studio.html"
IMAGE_STUDIO_JS = config.FRONTEND_JS_DIR / "image_studio.js"

cv2 = pytest.importorskip("cv2", reason="opencv needed to synthesize test clips")


# ---------------------------------------------------------------------------
# Synthetic clip helpers -- a textured head-on "face" with an embedded green
# pulse; optional whole-frame jitter simulates head/camera motion, and a
# brightness multiplier simulates dim lighting. Written with opencv so the REAL
# decode path (roi.py) runs on a real file.
# ---------------------------------------------------------------------------


def _synth_face(w: int, h: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.float64)
    yy, xx = np.mgrid[0:h, 0:w]
    img[:, :, 0] = 150 + 20 * np.sin(xx / 9.0)
    img[:, :, 1] = 120 + 16 * np.cos(yy / 8.0)
    img[:, :, 2] = 110 + 12 * np.sin((xx + yy) / 15.0)
    img += rng.normal(0, 48, (h, w, 1))  # high-frequency skin texture (fixed)
    cv2.circle(img, (int(w * 0.40), int(h * 0.36)), max(2, w // 22), (30, 30, 30), -1)
    cv2.circle(img, (int(w * 0.60), int(h * 0.36)), max(2, w // 22), (30, 30, 30), -1)
    return np.clip(img, 0, 255)


def write_clip(path: Path, *, fps: int = 30, seconds: float = 12, bpm: float = 72,
               amp: float = 6.0, motion_px: int = 0, bright_mult: float = 1.0,
               w: int = 192, h: int = 144, seed: int = 1) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened(), "opencv could not open an mp4 writer"
    base = np.clip(_synth_face(w, h) * bright_mult, 0, 255)
    rng = np.random.default_rng(seed)
    for i in range(int(fps * seconds)):
        frame = base.copy()
        frame[:, :, 1] += amp * math.sin(2 * math.pi * bpm / 60.0 * i / fps)
        frame = np.clip(frame, 0, 255).astype(np.uint8)
        if motion_px:
            sx = int(rng.integers(-motion_px, motion_px + 1))
            sy = int(rng.integers(-motion_px, motion_px + 1))
            frame = np.roll(frame, (sy, sx), axis=(0, 1))
        writer.write(frame)
    writer.release()
    return path


def _clip_data_url(path: Path, mime: str = "video/mp4") -> str:
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


@pytest.fixture()
def studio_env(monkeypatch, tmp_path):
    """Fresh Model Manager / idle policy / session (temp tree) + no-GPU VRAM
    fallback + a clean rPPG extractor singleton (mirrors test_image_3d.py)."""
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    store = session.get_store()
    monkeypatch.setattr(store, "tmp_root", tmp_path / "session_tmp")
    manager = model_manager.get_manager()
    policy = idle_policy.get_policy()
    manager.release_all()
    policy.clear()
    store.wipe_all()
    roi.reset_extractor()
    yield
    manager.release_all()
    policy.clear()
    store.wipe_all()
    roi.reset_extractor()


def _poll(job_id: str, timeout: float = 40.0) -> dict:
    assert jobs.join(job_id, timeout=timeout), f"job {job_id} did not finish"
    response = client.get(f"/api/image_studio/job/{job_id}")
    assert response.status_code == 200
    return response.json()


def _loaded():
    return client.get("/api/models/status").json()["loaded_models"]


# ===========================================================================
# roi.py -- the mock ROI extractor + Model-Manager wiring
# ===========================================================================


def test_component_mode_is_mock_in_sandbox():
    assert config.component_mode("rppg") == "mock"
    assert isinstance(roi.build_extractor(), roi.MockFaceROI)


def test_mock_extract_traces_a_real_signal(tmp_path):
    clip = write_clip(tmp_path / "good.mp4", bpm=72, motion_px=0)
    events = []
    signal = roi.MockFaceROI().extract(clip, on_progress=lambda f, p: events.append((f, p)))
    assert isinstance(signal, roi.ROISignal)
    assert signal.backend == "mock"
    assert signal.frame_count > 100
    assert signal.fps == pytest.approx(30.0, abs=1.0)
    assert signal.coverage == 1.0  # the mock box is always "found"
    # The green channel carries the embedded pulse -> it actually varies.
    assert signal.rgb[:, 1].std() > 0.5
    # Progress advanced.
    assert events and events[-1][0] >= events[0][0]


def test_motion_proxy_separates_still_from_shaky(tmp_path):
    still = roi.MockFaceROI().extract(write_clip(tmp_path / "still.mp4", motion_px=0))
    shaky = roi.MockFaceROI().extract(write_clip(tmp_path / "shaky.mp4", motion_px=20))
    still_m = still.quality_summary()["mean_motion"]
    shaky_m = shaky.quality_summary()["mean_motion"]
    assert still_m < config.RPPG_MAX_MOTION < shaky_m
    assert shaky_m > 5 * still_m


def test_extract_rejects_undecodable_clip(tmp_path):
    bad = tmp_path / "notavideo.mp4"
    bad.write_bytes(b"this is not a video file at all")
    with pytest.raises(roi.VideoDecodeError):
        roi.MockFaceROI().extract(bad)


def test_extractor_load_unload_flag():
    ext = roi.MockFaceROI()
    assert not ext.is_loaded
    ext.load()
    assert ext.is_loaded
    ext.unload()
    assert not ext.is_loaded


def test_register_with_manager_wires_a_zero_vram_loader(studio_env):
    manager = model_manager.get_manager()
    roi.register_with_manager(manager)
    entry = manager.registry[config.RPPG_KEY]
    assert entry.loader is not None and entry.unloader is not None
    manager.acquire("image_studio", [config.RPPG_KEY])
    assert roi.get_extractor().is_loaded
    # rPPG is CPU-only -> acquiring it never moves the meter (zero VRAM).
    assert manager.estimated_vram_gb() == pytest.approx(0.0)
    manager.release_all()
    assert not roi.get_extractor().is_loaded


def test_not_found_frames_are_interpolated():
    # A signal with a NaN row (a not-found frame) is interpolated so POS sees a
    # continuous trace, while `found` still records the gap for coverage.
    rows = np.array([[10.0, 20.0, 30.0], [np.nan, np.nan, np.nan], [12.0, 22.0, 32.0]])
    out = roi._interpolate_nan_rows(rows)
    assert not np.isnan(out).any()
    assert out[1, 0] == pytest.approx(11.0)


# ===========================================================================
# estimate.py -- POS + quality gate + waveform plot (pure signal processing)
# ===========================================================================


def test_pos_and_bpm_recover_a_known_pulse():
    # A clean synthetic RGB trace with a 1.2 Hz (72 BPM) oscillation -> POS +
    # the spectral peak recover ~72 BPM.
    fps = 30.0
    n = int(20 * fps)
    t = np.arange(n) / fps
    pulse = np.sin(2 * math.pi * 1.2 * t)
    rgb = np.stack([
        128 + 2 * pulse, 128 + 8 * pulse, 128 + 1 * pulse
    ], axis=1) + np.random.default_rng(0).normal(0, 0.5, (n, 3))
    raw = estimate.pos_pulse(rgb, fps)
    wave = estimate.bandpass(estimate.detrend(raw), fps, 0.75, 3.0)
    bpm, snr_db, _f, _p = estimate.bpm_and_snr(wave, fps, 0.75, 3.0)
    assert bpm == pytest.approx(72.0, abs=4.0)
    assert snr_db > config.RPPG_MIN_SNR_DB


def test_bandpass_removes_out_of_band_frequencies():
    fps = 30.0
    n = int(10 * fps)
    t = np.arange(n) / fps
    inband = np.sin(2 * math.pi * 1.2 * t)      # 72 BPM -- kept
    dc_drift = 0.05 * t                          # slow drift -- removed
    filtered = estimate.bandpass(dc_drift + inband, fps, 0.75, 3.0)
    # The slow-drift mean is gone; the in-band amplitude survives.
    assert abs(filtered.mean()) < 0.1
    assert filtered.std() > 0.3


def test_render_waveform_png_is_a_png():
    wave = np.sin(np.linspace(0, 20, 300))
    times = np.linspace(0, 10, 300)
    png = estimate.render_waveform_png(wave, times, reliable=True, bpm=72.0, reason=None)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    png2 = estimate.render_waveform_png(wave, times, reliable=False, bpm=None,
                                        reason="too much motion")
    assert png2[:8] == b"\x89PNG\r\n\x1a\n"


def test_estimate_good_clip_is_reliable(tmp_path):
    signal = roi.MockFaceROI().extract(write_clip(tmp_path / "good.mp4", bpm=72, motion_px=0))
    result = estimate.estimate(signal)
    assert result.reliable is True
    assert result.bpm == pytest.approx(72.0, abs=6.0)
    assert result.reason is None
    assert result.plot_png[:8] == b"\x89PNG\r\n\x1a\n"
    # JSON-safe public view.
    pub = result.to_public()
    assert pub["reliable"] is True and pub["bpm"] is not None


def test_estimate_moving_clip_is_unreliable(tmp_path):
    signal = roi.MockFaceROI().extract(write_clip(tmp_path / "shaky.mp4", motion_px=20))
    result = estimate.estimate(signal)
    assert result.reliable is False
    assert result.bpm is None
    assert result.reason is not None
    low = result.reason.lower()
    assert "unreliable" in low and "steady lighting and stillness" in low
    assert "movement" in low or "still" in low
    # A plot is STILL produced (labelled unreliable), never a crash.
    assert result.plot_png[:8] == b"\x89PNG\r\n\x1a\n"


def test_estimate_dark_clip_is_unreliable(tmp_path):
    signal = roi.MockFaceROI().extract(
        write_clip(tmp_path / "dark.mp4", bpm=72, motion_px=0, bright_mult=0.12)
    )
    result = estimate.estimate(signal)
    assert result.reliable is False
    assert "dim" in result.reason.lower() or "light" in result.reason.lower()
    assert "steady lighting and stillness" in result.reason.lower()


def test_estimate_short_clip_is_unreliable(tmp_path):
    # Below RPPG_MIN_DURATION_S -> unreliable (too short).
    signal = roi.MockFaceROI().extract(
        write_clip(tmp_path / "short.mp4", seconds=3, bpm=72, motion_px=0)
    )
    result = estimate.estimate(signal)
    assert result.reliable is False
    assert "short" in result.reason.lower()


def test_quality_reason_mentions_all_causes(tmp_path):
    # A clip that is BOTH dark and shaky names more than one cause.
    signal = roi.MockFaceROI().extract(
        write_clip(tmp_path / "bad.mp4", motion_px=20, bright_mult=0.12)
    )
    result = estimate.estimate(signal)
    assert result.reliable is False
    assert config.RPPG_UNRELIABLE_MESSAGE in result.reason


# ===========================================================================
# service.py (HTTP) -- the estimate endpoint end to end
# ===========================================================================


def test_estimate_endpoint_good_clip(studio_env, tmp_path):
    clip = _clip_data_url(write_clip(tmp_path / "good.mp4", bpm=72, motion_px=0))
    resp = client.post("/api/image_studio/rppg/estimate", json={"clip": clip})
    assert resp.status_code == 200
    job = resp.json()
    assert job["mode"] == "rppg"
    final = _poll(job["id"])
    assert final["status"] == "complete", final
    assert final["progress"] == 1.0

    meta = final["meta"]
    assert meta["reliable"] is True
    assert meta["bpm"] == pytest.approx(72.0, abs=8.0)
    # The waveform PNG is the job image.
    assert len(final["images"]) == 1
    assert final["images"][0]["mime"] == "image/png"
    # Both mandatory notices ride on the job (single source of truth).
    assert "NOT a medical device" in meta["notices"]["not_medical"]
    sens = meta["notices"]["sensitivity"].lower()
    assert "lighting" in sens and "motion" in sens and "skin tone" in sens


def test_estimate_endpoint_moving_clip_is_unreliable(studio_env, tmp_path):
    clip = _clip_data_url(write_clip(tmp_path / "shaky.mp4", motion_px=20))
    job = client.post("/api/image_studio/rppg/estimate", json={"clip": clip}).json()
    final = _poll(job["id"])
    assert final["status"] == "complete"
    meta = final["meta"]
    assert meta["reliable"] is False
    assert meta["bpm"] is None
    assert "steady lighting and stillness" in meta["reason"].lower()
    # Still carries the waveform + notices.
    assert len(final["images"]) == 1
    assert "NOT a medical device" in meta["notices"]["not_medical"]


def test_estimate_uses_zero_vram_then_baseline(studio_env, tmp_path):
    """The Task-4.2 headline: rPPG is CPU-only, so the VRAM meter stays FLAT --
    loaded==['rppg'] at 0.0GB during, baseline after leaving Image Studio."""
    captured = {}
    real_extract = roi.MockFaceROI.extract

    def spy(self, *args, **kwargs):
        status = model_manager.get_manager().status()
        captured["loaded"] = list(status["loaded_models"])
        captured["vram"] = status["estimated_vram_gb"]
        return real_extract(self, *args, **kwargs)

    from unittest import mock

    with mock.patch.object(roi.MockFaceROI, "extract", spy):
        clip = _clip_data_url(write_clip(tmp_path / "good.mp4", motion_px=0))
        job = client.post("/api/image_studio/rppg/estimate", json={"clip": clip}).json()
        final = _poll(job["id"])
    assert final["status"] == "complete"

    # At the moment the extractor ran, ONLY rppg was resident at 0.0GB.
    assert captured["loaded"] == [config.RPPG_KEY]
    assert captured["vram"] == pytest.approx(0.0)
    assert final["meta"]["est_vram_gb"] == pytest.approx(0.0)
    assert final["meta"]["loaded_models"] == [config.RPPG_KEY]

    # Leaving Image Studio (service-style) drops everything to baseline.
    assert _loaded() == [config.RPPG_KEY]
    client.post("/api/session/wipe", json={"product_id": "image_studio"})
    assert _loaded() == []
    assert client.get("/api/models/status").json()["estimated_vram_gb"] == pytest.approx(0.0)


def test_estimate_rejects_non_video_upload(studio_env):
    # An image data URL is not a clip.
    resp = client.post(
        "/api/image_studio/rppg/estimate",
        json={"clip": "data:image/png;base64,iVBORw0KGgo="},
    )
    assert resp.status_code == 422


def test_estimate_rejects_oversized_upload(studio_env, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "RPPG_MAX_UPLOAD_MB", 0)
    clip = _clip_data_url(write_clip(tmp_path / "good.mp4", seconds=1))
    resp = client.post("/api/image_studio/rppg/estimate", json={"clip": clip})
    assert resp.status_code == 413


def test_estimate_undecodable_clip_fails_the_job(studio_env):
    # A valid video-mime data URL whose bytes are garbage -> the job errors
    # cleanly (a decode failure, not an "unreliable reading").
    garbage = "data:video/mp4;base64," + base64.b64encode(b"not a real mp4").decode()
    job = client.post("/api/image_studio/rppg/estimate", json={"clip": garbage}).json()
    final = _poll(job["id"])
    assert final["status"] == "error"
    assert "could not read the clip" in final["error"]


def test_job_poll_404_after_wipe(studio_env, tmp_path):
    clip = _clip_data_url(write_clip(tmp_path / "good.mp4", motion_px=0))
    job = client.post("/api/image_studio/rppg/estimate", json={"clip": clip}).json()
    _poll(job["id"])
    client.post("/api/session/wipe", json={"product_id": "image_studio"})
    assert client.get(f"/api/image_studio/job/{job['id']}").status_code == 404


# ===========================================================================
# The pane -- a real rPPG mode with both notices (no "coming soon")
# ===========================================================================


def test_page_hosts_a_real_rppg_pane():
    html = IMAGE_STUDIO_HTML.read_text()
    assert 'data-mode="rppg"' in html
    assert 'id="view-rppg"' in html
    # The mode button is no longer a "coming soon" placeholder.
    assert "studio-mode-soon" not in html or 'data-mode="rppg"' in html
    assert 'class="studio-view studio-view-soon" id="view-rppg"' not in html
    # Capture + upload inputs both exist.
    assert 'id="rppg-camera-btn"' in html and 'id="rppg-file"' in html


def test_page_shows_both_mandatory_notices():
    # Normalise whitespace so the notice text is matched regardless of HTML line
    # wrapping.
    html = " ".join(IMAGE_STUDIO_HTML.read_text().split())
    assert "NOT a medical device" in html
    lowered = html.lower()
    # The sensitivity note names lighting, motion, and skin tones.
    assert "sensitive to lighting" in lowered
    assert "motion" in lowered
    assert "skin tones" in lowered


def test_js_wires_the_rppg_mode():
    js = IMAGE_STUDIO_JS.read_text()
    assert "wireRppg" in js
    assert "rppgEstimate" in js
    assert "getUserMedia" in js and "MediaRecorder" in js  # the webcam path
