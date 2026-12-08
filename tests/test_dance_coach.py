"""Tests for Atelier -> Dance Coach (Task 6.6).

Sandbox tier (`dev_phases/01_SANDBOX_WORKFLOW.md`): everything here runs against
the behavior mock (`component_mode("dance_pose") == "mock"`) with the DTW/pose
math running FOR REAL (§3: "DTW + pose math ... usually real"). It exercises:

  * pose.py -- torso normalization (translation/scale invariance), the mock
    marker-recovery estimator, sequence extraction, and the honest "untrackable"
    error for a clip with no markers.
  * reference_gen.py -- the simple-movement library, the marker-clip synthesizer
    (round-trips through the extractor), the planted-limb perturbation, and the
    MimicMotion mock + capability gate.
  * compare.py -- DTW alignment, the 0-100 score mapping, and score_match: the
    MATCHING attempt scores clearly higher than the OFF attempt, and the OFF
    per-limb feedback names the planted limb; the overlay is a valid GIF.
  * service.py -- config (honest note present), reference (demo/upload/mimic),
    attempt scoring (matching > off), practice music, instruction chat (SSE), the
    reference library, and the clean one-engine-at-a-time hand-offs.

Real MediaPipe tracking of a recorded/uploaded human video + real MimicMotion +
VRAM are Phase-8 ledger rows (docs/DEFERRED_VERIFICATION.md, DV-239..DV-243).
"""

from __future__ import annotations

import base64
import io
import tempfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageSequence

from backend import config, idle_policy, model_manager, resource_monitor, session
from backend.main import app
from backend.products.atelier.dance_coach import (
    compare as cmp,
    jobs,
    pose as pose_mod,
    reference_gen as refgen,
)
from backend.products.audio_studio import music as music_engine

client = TestClient(app)

BASE = "/api/atelier/dance_coach"
DANCE_PRODUCT = config.DANCE_PRODUCT_ID


@pytest.fixture()
def dance_env(monkeypatch):
    """Fresh app-wide Model Manager / idle policy / session store per test, and a
    clean mock-engine singleton set."""
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    manager = model_manager.get_manager()
    policy = idle_policy.get_policy()
    store = session.get_store()
    manager.release_all()
    policy.clear()
    store.wipe_all()
    pose_mod.reset_estimator()
    refgen.reset_mimic_engine()
    music_engine.reset_generator()
    yield
    manager.release_all()
    policy.clear()
    store.wipe_all()
    pose_mod.reset_estimator()
    refgen.reset_mimic_engine()
    music_engine.reset_generator()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _tmpdir() -> Path:
    return Path(tempfile.mkdtemp())


def _gif_data_url(path: Path) -> str:
    return "data:image/gif;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def _wait(job_id: str, timeout: float = 30.0) -> dict:
    assert jobs.join(job_id, timeout=timeout), "job did not finish in time"
    return client.get(f"{BASE}/job/{job_id}").json()


def _gif_frame_count(data: bytes) -> int:
    with Image.open(io.BytesIO(data)) as img:
        return sum(1 for _ in ImageSequence.Iterator(img))


# ===========================================================================
# pose.py
# ===========================================================================


def test_normalize_is_translation_and_scale_invariant():
    """The torso normalization removes translation and scale -- two framings of
    the same pose map to the same normalized skeleton."""
    pts = refgen.movement_points("arm_raise", n_frames=6)[0]
    vis = np.ones(pose_mod.K)
    a = pose_mod.normalize_skeleton(pts, vis)
    # Same pose shifted right/down and scaled up 2x.
    shifted = pts * 2.0 + np.array([0.13, -0.05])
    b = pose_mod.normalize_skeleton(shifted, vis)
    assert np.allclose(a, b, atol=1e-5)


def test_normalize_sequence_is_robust_to_a_dropped_anchor(dance_env):
    """A transient dropped torso anchor must not blow up the whole frame's
    normalization (the per-clip scale + filled centre handle it)."""
    seq_pts = refgen.movement_points("arm_raise", n_frames=10)
    raw = seq_pts.astype(np.float32)
    vis = np.ones((raw.shape[0], pose_mod.K), dtype=np.float32)
    good = pose_mod.normalize_sequence(raw, vis)
    # Drop the left hip in frame 5 only.
    vis2 = vis.copy()
    vis2[5, pose_mod.KP_INDEX["left_hip"]] = 0.0
    dropped = pose_mod.normalize_sequence(raw, vis2)
    # The still-visible right wrist in frame 5 stays BOUNDED (no scale blow-up:
    # the per-clip median scale + girdle-midpoint centre absorb the dropped
    # anchor). Compare against the earlier per-frame behaviour where a dropped
    # anchor could send the scale to a degenerate value.
    rw = pose_mod.KP_INDEX["right_wrist"]
    assert np.linalg.norm(good[5, rw] - dropped[5, rw]) < 0.12
    # And the OTHER frames are untouched.
    other = [t for t in range(raw.shape[0]) if t != 5]
    assert np.allclose(good[other], dropped[other])


def test_mock_pose_recovers_the_planted_markers(dance_env):
    """The mock estimator recovers the skeleton from the synthetic markers -- real
    pixel reading of a known movement."""
    clip = refgen.make_reference_clip("arm_raise", _tmpdir() / "r.gif", n_frames=20, fps=12)
    seq = pose_mod.extract_pose_sequence(clip)
    assert seq.backend == "mock"
    assert seq.n_frames == 20
    assert seq.meta["tracked_fraction"] >= 0.95
    # The left wrist genuinely rises and falls (the arm raise) -- real motion.
    lw = pose_mod.KP_INDEX["left_wrist"]
    y = seq.raw[:, lw, 1]
    assert float(y.max() - y.min()) > 0.15


def test_extract_raises_on_untrackable_clip(dance_env):
    """A clip with no markers (e.g. a real webcam clip in mock mode) fails with a
    clear, honest error rather than silently returning garbage."""
    frames = [Image.new("RGB", (64, 64), (0, 0, 0)) for _ in range(8)]
    # Give each frame a unique pixel so the encoder keeps all frames.
    for i, f in enumerate(frames):
        f.putpixel((i, 40), (5, 5, 5))
    path = _tmpdir() / "black.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=80, loop=0)
    with pytest.raises(pose_mod.PoseExtractionError):
        pose_mod.extract_pose_sequence(path)


# ===========================================================================
# reference_gen.py
# ===========================================================================


def test_synthesized_clip_preserves_all_frames(dance_env):
    """The timecode stamp keeps every frame unique so Pillow never collapses a
    held pose -- frame count is preserved through the encoder."""
    clip = refgen.make_reference_clip("squat", _tmpdir() / "s.gif", n_frames=24, fps=12)
    assert _gif_frame_count(clip.read_bytes()) == 24


@pytest.mark.parametrize("movement", list(config.DANCE_DEMO_MOVEMENTS))
def test_every_demo_movement_extracts(dance_env, movement):
    clip = refgen.make_reference_clip(movement, _tmpdir() / f"{movement}.gif", n_frames=20, fps=12)
    seq = refgen.build_reference(clip)
    assert seq.n_frames == 20 and seq.meta["tracked_fraction"] >= 0.9


def test_perturb_offsets_only_the_target_limb():
    pts = refgen.movement_points("arm_raise", n_frames=16)
    off = refgen.perturb_points(pts, limb="left_arm", lag_frames=3, offset=(-0.1, 0.08), jitter=0.0)
    lw = pose_mod.KP_INDEX["left_wrist"]
    rw = pose_mod.KP_INDEX["right_wrist"]
    assert np.linalg.norm(off[:, lw] - pts[:, lw], axis=1).mean() > 0.08
    assert np.linalg.norm(off[:, rw] - pts[:, rw], axis=1).mean() < 1e-6


def test_mimicmotion_capability_and_mock_generation(dance_env):
    cap = refgen.mimicmotion_capability()
    assert cap["available"] is True and cap["mode"] == "mock"
    result = refgen.generate_reference_clip("side_step", _tmpdir() / "m.gif", n_frames=18, fps=12)
    assert result.backend == "mock" and result.frames == 18
    assert result.clip_bytes[:6] in (b"GIF87a", b"GIF89a")


# ===========================================================================
# compare.py
# ===========================================================================


def test_score_from_distance_is_monotonic():
    assert cmp.score_from_distance(0.0) == 100.0
    assert cmp.score_from_distance(0.05) > cmp.score_from_distance(0.5)
    assert 0.0 <= cmp.score_from_distance(5.0) <= 100.0


def _build_seqs(movement="arm_raise", quality="off", limb=None):
    d = _tmpdir()
    ref_clip = refgen.make_reference_clip(movement, d / "ref.gif", n_frames=28, fps=12)
    kw = {"limb": limb} if limb else {}
    att = refgen.make_attempt_clip(movement, d / "att.gif", quality=quality, n_frames=28, fps=12, **kw)
    ref_seq = refgen.build_reference(ref_clip)
    att_seq = pose_mod.extract_pose_sequence(att["path"], keep_frames=True)
    return ref_seq, att_seq, att["planted"]


def test_matching_attempt_scores_higher_than_off(dance_env):
    """THE core acceptance check: the matching clip scores clearly higher than the
    deliberately-off clip."""
    ref_seq, good_seq, _ = _build_seqs(quality="good")
    _, off_seq, _ = _build_seqs(quality="off")
    good = cmp.score_match(good_seq, ref_seq)
    off = cmp.score_match(off_seq, ref_seq)
    assert good.score > 80.0
    assert good.score - off.score > 20.0


@pytest.mark.parametrize("movement,limb", [("arm_raise", "left_arm"), ("side_step", "right_leg")])
def test_off_feedback_points_at_the_planted_limb(dance_env, movement, limb):
    """The per-limb breakdown ranks the planted limb worst and names it."""
    ref_seq, off_seq, planted = _build_seqs(movement=movement, quality="off", limb=limb)
    report = cmp.score_match(off_seq, ref_seq)
    assert planted["limb"] == limb
    top = report.limbs[0]
    assert top.limb == limb and top.flagged
    assert config.DANCE_LIMB_LABELS[limb].lower() in report.guidance[0].lower()
    # Clean attribution: the planted limb is the ONLY one flagged (the torso
    # anchors are preserved, so the error doesn't smear across the skeleton).
    flagged = [lf.limb for lf in report.limbs if lf.flagged]
    assert flagged == [limb]


def test_good_attempt_has_no_false_limb_flags(dance_env):
    ref_seq, good_seq, _ = _build_seqs(quality="good")
    report = cmp.score_match(good_seq, ref_seq)
    assert all(not lf.flagged for lf in report.limbs)
    assert report.honest_note == config.DANCE_HONEST_NOTE


def test_overlay_is_a_valid_animated_gif(dance_env):
    ref_seq, off_seq, _ = _build_seqs(quality="off")
    out = cmp.render_overlay(off_seq, ref_seq, cmp.dtw(off_seq, ref_seq), _tmpdir() / "ov.gif")
    data = out.read_bytes()
    assert data[:6] in (b"GIF87a", b"GIF89a")
    assert _gif_frame_count(data) == off_seq.n_frames


def _wrist_seq(
    duration_s: float, fps: float, delay_s: float = 0.0, *,
    period_s: float = 0.0, noise: float = 0.0, rng=None,
) -> "pose_mod.PoseSequence":
    """A synthetic sequence where only the left wrist moves, starting `delay_s`
    late (a negative delay starts mid-motion). The path is smooth and
    non-periodic, or a move repeating every `period_s` seconds. `noise` adds
    Gaussian pose jitter from `rng`."""
    n = int(round(duration_s * fps))
    t = np.clip(np.arange(n) / fps - delay_s, 0.0, None)
    k = len(config.DANCE_KEYPOINTS)
    norm = np.zeros((n, k, 2), dtype=np.float32)
    wrist = cmp.KP[config.DANCE_LIMB_END_EFFECTOR["left_arm"]]
    if period_s:
        w = 2 * np.pi / period_s
        norm[:, wrist, 0] = np.sin(w * t) + 0.3 * np.sin(2 * w * t + 0.7)
        norm[:, wrist, 1] = 0.8 * np.cos(w * t)
    else:
        norm[:, wrist, 0] = np.sin(2.1 * t) * np.exp(-0.15 * t) + 0.3 * np.sin(5.3 * t)
        norm[:, wrist, 1] = 0.8 * np.cos(1.3 * t) + 0.2 * np.sin(3.7 * t)
    if noise:
        norm = norm + rng.normal(0.0, noise, norm.shape).astype(np.float32)
    return pose_mod.PoseSequence(
        norm=norm, vis=np.ones((n, k), dtype=np.float32),
        raw=np.clip(0.5 + 0.1 * norm, 0.0, 1.0), fps=fps, backend="mock",
    )


@pytest.mark.parametrize("user_fps,ref_fps", [(12.0, 24.0), (24.0, 12.0), (24.0, 24.0)])
def test_limb_lag_is_in_seconds_when_frame_counts_differ(user_fps, ref_fps):
    """KI-060: both clips are 4 s long but at different fps, so their frame
    counts differ. The user's wrist starts 0.5 s late, and the reported lag must
    be ~0.5 s whichever clip has more frames (it used to read ~1.0 s when the
    reference had twice the user's frames)."""
    user = _wrist_seq(4.0, user_fps, delay_s=0.5)
    ref = _wrist_seq(4.0, ref_fps)
    report = cmp.score_match(user, ref)
    left_arm = next(lf for lf in report.limbs if lf.limb == "left_arm")
    assert left_arm.lag_s == pytest.approx(0.5, abs=0.1)


@pytest.mark.parametrize("user_s,user_fps,ref_s,ref_fps,delay_s", [
    (4.5, 12.0, 4.0, 12.0, 0.5),    # attempt longer, user late
    (3.0, 12.0, 4.0, 12.0, 0.5),    # attempt shorter, user late
    (3.5, 12.0, 4.0, 12.0, -0.5),   # attempt shorter, user early
    (4.5, 24.0, 4.0, 12.0, 0.5),    # durations AND fps differ
    (3.0, 12.0, 4.0, 12.0, 0.0),    # in time, attempt shorter: no phantom lag
])
def test_limb_lag_is_an_absolute_offset_when_durations_differ(user_s, user_fps, ref_s, ref_fps, delay_s):
    """KI-060: the lag is measured on a common seconds grid, so it is the
    absolute offset of the user's motion from each clip's start. A 0.5 s late
    (or early) start reads ~0.5 s whatever the clips' lengths. Against a 4 s
    reference it used to read 0.17 s for a 4.5 s attempt, 0.68 s for a 3 s
    one and -0.15 s for an early 3.5 s one, and a dancer in time with a 3 s
    clip got a phantom 0.37 s lag, because both clips were stretched to a
    common length first."""
    user = _wrist_seq(user_s, user_fps, delay_s=delay_s)
    ref = _wrist_seq(ref_s, ref_fps)
    report = cmp.score_match(user, ref)
    left_arm = next(lf for lf in report.limbs if lf.limb == "left_arm")
    assert left_arm.lag_s == pytest.approx(delay_s, abs=0.1)


def _left_arm_lag(user, ref) -> float:
    report = cmp.score_match(user, ref)
    return next(lf for lf in report.limbs if lf.limb == "left_arm").lag_s


@pytest.mark.parametrize("user_s,user_fps,delay_s", [
    (3.0, 12.0, 0.5),
    (3.0, 12.0, 1.0),
    (2.0, 12.0, 0.5),
    (3.0, 30.0, 0.5),
])
def test_shorter_attempt_that_starts_late_reads_its_full_lag(user_s, user_fps, delay_s):
    """KI-094: against a 4 s reference, an attempt shorter than the reference
    that starts late reads its whole lag. Each candidate lag is scored by the
    Pearson correlation over the stretch both clips cover; a plain sum over
    that stretch read 0.42 s, 0.75 s, 0.33 s and 0.40 s here, because the
    stretch shrinks as the lag grows."""
    user = _wrist_seq(user_s, user_fps, delay_s=delay_s)
    ref = _wrist_seq(4.0, 12.0)
    assert _left_arm_lag(user, ref) == pytest.approx(delay_s, abs=0.05)


@pytest.mark.parametrize("user_s,delay_s", [(3.0, 0.0), (3.0, 0.25), (4.5, 0.25), (4.0, -0.25)])
def test_repeating_move_reads_the_smallest_matching_shift(user_s, delay_s):
    """KI-094: a move repeating every second matches almost as well one repeat
    away, so of the correlation peaks within `DANCE_LAG_PEAK_MARGIN` of the
    best, the smallest shift wins. A 3 s attempt in time against a 4 s
    reference used to read -1.0 s, and 0.25 s late read -0.75 s."""
    user = _wrist_seq(user_s, 12.0, delay_s=delay_s, period_s=1.0)
    ref = _wrist_seq(4.0, 12.0, period_s=1.0)
    assert _left_arm_lag(user, ref) == pytest.approx(delay_s, abs=0.05)


def test_short_noisy_clips_ignore_lags_with_a_tiny_overlap():
    """KI-094: Pearson over a few samples can match perfectly by chance, so a
    lag whose overlap is under `DANCE_LAG_MIN_OVERLAP` of the shorter clip is
    never picked. Without that floor these 1.6 s noisy clips read -1.42 s
    (an edge lag with two overlapping samples) instead of ~0.3 s; the old
    plain-sum score read 0.08 s."""
    rng = np.random.default_rng(2)
    user = _wrist_seq(1.6, 12.0, delay_s=0.3, noise=0.1, rng=rng)
    ref = _wrist_seq(1.6, 12.0, noise=0.1, rng=rng)
    assert _left_arm_lag(user, ref) == pytest.approx(0.3, abs=0.1)


def test_dtw_aligns_a_time_shifted_copy(dance_env):
    """DTW warps timing: a sped-up copy of the reference still aligns tightly."""
    ref_seq, _, _ = _build_seqs(quality="good")
    # A resampled (faster) copy: take every other frame.
    fast = pose_mod.PoseSequence(
        norm=ref_seq.norm[::2].copy(), vis=ref_seq.vis[::2].copy(),
        raw=ref_seq.raw[::2].copy(), fps=ref_seq.fps / 2, backend="mock",
        width=ref_seq.width, height=ref_seq.height,
    )
    result = cmp.dtw(fast, ref_seq)
    assert result.mean_distance < 0.15


# ===========================================================================
# service.py -- config + honest note
# ===========================================================================


def test_config_exposes_the_honest_note(dance_env):
    cfg = client.get(f"{BASE}/config").json()
    assert cfg["honest_note"] == config.DANCE_HONEST_NOTE
    assert "does not judge artistry" in cfg["honest_note"]
    assert cfg["default_demo_movement"] in [m["id"] for m in cfg["demo_movements"]]
    assert cfg["mimicmotion"]["available"] is True  # mock


# ===========================================================================
# service.py -- the whole loop end to end
# ===========================================================================


def _make_demo_reference(movement="arm_raise") -> str:
    job = client.post(f"{BASE}/reference/demo", json={"movement": movement}).json()
    done = _wait(job["id"])
    assert done["status"] == "complete", done
    return done["result"]["reference"]["id"]


def test_demo_reference_then_matching_and_off_attempts(dance_env):
    """The service-level acceptance: matching attempt scores clearly higher than
    the off attempt, the off feedback names the planted limb, and the overlay is
    returned for playback."""
    ref_id = _make_demo_reference("arm_raise")

    good = _wait(client.post(f"{BASE}/attempt", json={"reference_id": ref_id, "demo": {"quality": "good"}}).json()["id"])
    off = _wait(client.post(f"{BASE}/attempt", json={"reference_id": ref_id, "demo": {"quality": "off"}}).json()["id"])
    assert good["status"] == "complete" and off["status"] == "complete"

    good_score = good["result"]["report"]["score"]
    off_score = off["result"]["report"]["score"]
    assert good_score > 80.0
    assert good_score - off_score > 20.0

    # Per-limb feedback points at the planted limb.
    off_report = off["result"]["report"]
    assert off_report["limbs"][0]["limb"] == off["result"]["planted"]["limb"]
    assert off_report["honest_note"] == config.DANCE_HONEST_NOTE

    # Overlay playback: a valid animated GIF data URL.
    overlay = off["result"]["overlay"]
    assert overlay["data_url"].startswith("data:image/gif;base64,")
    raw = base64.b64decode(overlay["data_url"].split(",", 1)[1])
    assert raw[:6] in (b"GIF87a", b"GIF89a")


def test_upload_reference_and_score_a_marker_clip(dance_env):
    clip = refgen.make_reference_clip("squat", _tmpdir() / "u.gif", n_frames=22, fps=12)
    ref_job = client.post(f"{BASE}/reference/upload", json={"clip": _gif_data_url(clip), "name": "Uploaded"}).json()
    ref_done = _wait(ref_job["id"])
    assert ref_done["status"] == "complete"
    ref_id = ref_done["result"]["reference"]["id"]

    # Score an uploaded attempt clip (a faithful copy scores high).
    att_clip = refgen.make_attempt_clip("squat", _tmpdir() / "ua.gif", quality="good", n_frames=22, fps=12)
    att = _wait(client.post(f"{BASE}/attempt", json={"reference_id": ref_id, "clip": _gif_data_url(att_clip["path"])}).json()["id"])
    assert att["status"] == "complete"
    assert att["result"]["report"]["score"] > 75.0


def test_demo_attempt_requires_a_demo_reference(dance_env):
    """An uploaded reference has no known movement, so a demo attempt is rejected
    with a clear message (not a crash)."""
    clip = refgen.make_reference_clip("arm_raise", _tmpdir() / "u.gif", n_frames=18, fps=12)
    ref_id = _wait(client.post(f"{BASE}/reference/upload", json={"clip": _gif_data_url(clip)}).json()["id"])["result"]["reference"]["id"]
    done = _wait(client.post(f"{BASE}/attempt", json={"reference_id": ref_id, "demo": {"quality": "off"}}).json()["id"])
    assert done["status"] == "error"
    assert "demo" in done["error"].lower()


def test_mimicmotion_reference_endpoint(dance_env):
    job = client.post(f"{BASE}/reference/mimicmotion", json={"movement": "side_step"}).json()
    done = _wait(job["id"])
    assert done["status"] == "complete"
    assert done["result"]["backend"] == "mock"
    assert done["result"]["reference"]["source"] == "mimicmotion"


def test_reference_library_crud(dance_env):
    ref_id = _make_demo_reference("arm_raise")
    listed = client.get(f"{BASE}/references").json()["references"]
    assert any(r["id"] == ref_id for r in listed)
    got = client.get(f"{BASE}/reference/{ref_id}").json()
    assert got["clip"]["data_url"].startswith("data:image/gif")
    deleted = client.delete(f"{BASE}/reference/{ref_id}").json()
    assert deleted["deleted"] == ref_id
    assert client.get(f"{BASE}/reference/{ref_id}").status_code == 404


def test_practice_music_generates_a_wav(dance_env):
    job = client.post(f"{BASE}/music", json={"preset": "practice_120", "duration_s": 8}).json()
    done = _wait(job["id"])
    assert done["status"] == "complete"
    song = done["result"]["song"]
    assert song["data_url"].startswith("data:audio/wav;base64,")
    assert song["bytes"] > 1000


def test_instruction_chat_streams(dance_env):
    with client.stream("POST", f"{BASE}/chat", json={"message": "teach me the basic step of salsa"}) as resp:
        assert resp.status_code == 200
        body = "".join(chunk for chunk in resp.iter_text())
    assert "data:" in body


def test_unknown_job_is_404(dance_env):
    assert client.get(f"{BASE}/job/nope").status_code == 404


def test_engines_load_one_at_a_time_and_wipe_on_switch(dance_env):
    """Pose tracking, then practice music: never two Dance engines co-resident,
    and leaving the sub-module unloads + wipes it (the Task 6.1 switch hook)."""
    manager = model_manager.get_manager()
    ref_id = _make_demo_reference("arm_raise")
    _wait(client.post(f"{BASE}/attempt", json={"reference_id": ref_id, "demo": {"quality": "good"}}).json()["id"])
    # After scoring, only the pose engine (or nothing) is resident under Dance.
    loaded = set(manager.status()["loaded_models"])
    assert loaded <= {config.DANCE_POSE_KEY}

    # Practice music swaps engines cleanly -- pose unloaded before music loads.
    _wait(client.post(f"{BASE}/music", json={"preset": "warmup_100", "duration_s": 6}).json()["id"])
    loaded = set(manager.status()["loaded_models"])
    assert config.DANCE_POSE_KEY not in loaded  # swapped out for music

    # Leaving Dance Coach unloads + wipes it.
    sw = client.post("/api/atelier/switch", json={"from_module": "dance_coach", "to_module": None}).json()
    assert sw["status"] == "ok"
    assert manager.status()["active_product"] != DANCE_PRODUCT
    assert not client.get(f"{BASE}/references").json()["references"]
