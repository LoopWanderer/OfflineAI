"""Tests for the RVC voice/singing conversion + train-a-voice engine (Task 5.4).

`01_PROJECT_DESIGN.md` §5.2/§5.3/§5.4 (RVC; Speech/Singing toggle;
use-pretrained or train-a-voice) + the risk row "singing pitch (RMVPE + tuned
index)", via `backend/products/audio_studio/voice_convert.py`. Everything here
runs in mock mode per `dev_phases/01_SANDBOX_WORKFLOW.md` §2/§5: conversion is
the mock converter (a valid WAV keyed on source/model/profile/transpose) and
training's touchpoint is `scripts/mock_rvc_train.py` -- a REAL subprocess
emitting RVC-shaped log lines and writing a valid minimal `.pth` + `.index` --
so the profile selection, the model-resolution + library plumbing, the
multi-step subprocess launch + parsing, cancellation, the exclusive-GPU lock,
and the store are all the true code paths.

Covers: the Speech/Singing profile (RMVPE both; singing's tuned higher index;
transpose clamp; index-rate override); the mock conversion (valid WAV;
source/model/profile/transpose each change the output; the Model-Manager
~4GB load); the voice-model library (traversal guard, sidecar listing,
manual-drop tolerance, has_index, import validation); the RVC training command
shapes (real 4-step pipeline + pretrained paths; mock 2-step); the RVC stdout
regexes; the bounded loss history; a full mock run end to end (valid .pth +
.index published, dataset wiped -- privacy, lock released, loss trends down);
the failure path; cancellation mid-run; Release VRAM aborting a live run; one
run at a time; and the service endpoints (import/download/status/cancel + the
exclusive lock blocking a convert during training).
"""

from __future__ import annotations

import base64
import io
import struct
import time
import wave
import zipfile

import pytest
from fastapi.testclient import TestClient

from backend import config, model_manager, resource_monitor, session
from backend.main import app
from backend.products.audio_studio import audio_io, jobs, service
from backend.products.audio_studio import voice_convert as vc

client = TestClient(app)


# ---------------------------------------------------------------------------
# Helpers + fixtures
# ---------------------------------------------------------------------------


def _wav_bytes(seconds: float = 1.0, *, sample_rate: int = 8000) -> bytes:
    return audio_io.write_tone_wav_bytes(seconds, sample_rate=sample_rate)


def _pth_bytes() -> bytes:
    """A minimal but structurally valid torch `.pth` (a ZIP archive)."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("model/data.pkl", b"\x80\x04}\x94.")
        zf.writestr("model/version", "3\n")
    return buffer.getvalue()


def _data_url(data: bytes, mime: str = "application/octet-stream") -> str:
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


@pytest.fixture()
def vc_env(monkeypatch, tmp_path):
    """Isolated voice-model library + training-runs dir, a clean run registry,
    a reset converter, and a released manager (mirrors test_subject_train's
    train_env)."""
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    monkeypatch.setattr(config, "AUDIO_STUDIO_VOICE_MODELS_DIR", tmp_path / "voice_models")
    monkeypatch.setattr(config, "AUDIO_STUDIO_TRAIN_RUNS_DIR", tmp_path / "runs")
    store = session.get_store()
    monkeypatch.setattr(store, "tmp_root", tmp_path / "session_tmp")
    manager = model_manager.get_manager()
    manager.release_all()
    store.wipe_all()
    vc.reset_converter()
    with vc._runs_lock:
        vc._runs.clear()
    yield tmp_path
    vc.cancel_training(reason="test teardown")
    manager.release_all()
    store.wipe_all()
    vc.reset_converter()
    with vc._runs_lock:
        vc._runs.clear()


def _seed_model(model_id: str = "target-voice", *, mode: str = "speech", index: bool = True) -> str:
    """Write a placeholder voice model straight into the (isolated) library."""
    entry = vc.publish_uploaded_voice_model(
        _pth_bytes(),
        name=model_id,
        index_bytes=b"IVFlmock-index" if index else None,
        mode=mode,
        max_bytes=config.AUDIO_STUDIO_VOICE_MODEL_MAX_UPLOAD_MB * 1024 * 1024,
    )
    return entry["id"]


def _make_run(name="My Voice", mode="singing", count=3):
    clips = [(_wav_bytes(0.3), "audio/wav") for _ in range(count)]
    job = jobs.new_job("convert_train", meta={"loss_history": []})
    return vc.create_run(job, name=name, mode=mode, clips=clips)


def _acquire_lock_and_run(run):
    manager = model_manager.get_manager()
    vc.register_train_with_manager(manager)
    manager.acquire(
        config.AUDIO_STUDIO_TRAIN_PRODUCT_ID, [config.AUDIO_STUDIO_TRAIN_KEY], exclusive=True
    )
    vc.run_training(run)


def _tone_freq(wav_bytes: bytes) -> float:
    """Estimate a mono-PCM16 sine tone's frequency by counting zero crossings
    -- enough to tell two mock conversions apart by pitch."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        rate = w.getframerate()
        frames = w.readframes(w.getnframes())
    samples = struct.unpack("<%dh" % (len(frames) // 2), frames)
    crossings = sum(
        1 for i in range(1, len(samples)) if samples[i - 1] < 0 <= samples[i]
    )
    seconds = len(samples) / rate
    return crossings / seconds if seconds else 0.0


# ---------------------------------------------------------------------------
# The Speech/Singing profile (the toggle)
# ---------------------------------------------------------------------------


def test_singing_profile_uses_rmvpe_and_a_tuned_higher_index_than_speech():
    speech = vc.resolve_profile("speech")
    singing = vc.resolve_profile("singing")
    assert speech.f0_method == "rmvpe"      # RMVPE is the accurate default for both
    assert singing.f0_method == "rmvpe"     # singing REQUIRES it (the risk row)
    assert singing.index_rate > speech.index_rate  # "RMVPE + tuned index"


def test_profile_clamps_transpose_and_overrides_index_rate():
    p = vc.resolve_profile("speech", transpose=999, index_rate=0.42)
    assert p.transpose == config.AUDIO_STUDIO_CONVERT_MAX_TRANSPOSE
    assert p.index_rate == 0.42
    assert vc.resolve_profile("speech", transpose=-999).transpose == config.AUDIO_STUDIO_CONVERT_MIN_TRANSPOSE
    assert vc.resolve_profile("speech", index_rate=42).index_rate == 1.0  # clamped 0..1


def test_unknown_mode_falls_back_to_speech():
    assert vc.resolve_profile("whistling").mode == "speech"


# ---------------------------------------------------------------------------
# Mock conversion -- valid WAV, and every input changes the output
# ---------------------------------------------------------------------------


def _convert(vc_env, *, mode="speech", model_id, transpose=0, source=None):
    manager = model_manager.get_manager()
    vc.acquire_conversion(manager)
    src = vc_env / f"src-{time.monotonic_ns()}.wav"
    src.write_bytes(source if source is not None else _wav_bytes(1.0))
    out = vc_env / f"out-{time.monotonic_ns()}.wav"
    return vc.convert(src, mode=mode, model_id=model_id, transpose=transpose, out_path=out)


def test_conversion_produces_a_valid_wav_and_loads_the_rvc_engine(vc_env):
    model_id = _seed_model()
    manager = model_manager.get_manager()
    result = _convert(vc_env, model_id=model_id)
    assert result.backend == "mock"
    assert result.voice_model_id == model_id
    with wave.open(str(result.wav_path), "rb") as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2
        assert w.getnframes() > 0
    # The ~4GB conversion engine is resident (the service-policy load).
    assert config.AUDIO_STUDIO_CONVERT_KEY in manager.status()["loaded_models"]
    assert manager.estimated_vram_gb() == pytest.approx(4.0)


def test_speech_and_singing_produce_different_output(vc_env):
    model_id = _seed_model()
    speech = _convert(vc_env, mode="speech", model_id=model_id)
    singing = _convert(vc_env, mode="singing", model_id=model_id)
    assert speech.profile.index_rate != singing.profile.index_rate
    assert _tone_freq(speech.wav_path.read_bytes()) != _tone_freq(singing.wav_path.read_bytes())


def test_transpose_shifts_the_pitch_up(vc_env):
    model_id = _seed_model()
    low = _convert(vc_env, model_id=model_id, transpose=0)
    high = _convert(vc_env, model_id=model_id, transpose=12)  # +1 octave
    assert _tone_freq(high.wav_path.read_bytes()) > _tone_freq(low.wav_path.read_bytes())


def test_different_models_and_source_clips_change_the_output(vc_env):
    alpha = _seed_model("alpha-voice")
    omega = _seed_model("omega-voice")
    out_a = _convert(vc_env, model_id=alpha)
    out_b = _convert(vc_env, model_id=omega)
    # A different target model produces a different converted tone.
    assert out_a.wav_path.read_bytes() != out_b.wav_path.read_bytes()
    # A different SOURCE clip through the same model changes the output too
    # (a different-length clip changes both the pitch key and the duration).
    out_a2 = _convert(vc_env, model_id=alpha, source=_wav_bytes(1.6))
    assert out_a.wav_path.read_bytes() != out_a2.wav_path.read_bytes()


def test_convert_with_an_empty_library_raises(vc_env):
    with pytest.raises(vc.NoVoiceModelError):
        vc.resolve_voice_model(None)


def test_resolve_voice_model_defaults_to_the_newest(vc_env):
    _seed_model("old")
    time.sleep(0.01)
    newest = _seed_model("new")
    assert vc.resolve_voice_model(None) == newest
    assert vc.resolve_voice_model(newest) == newest


# ---------------------------------------------------------------------------
# The voice-model library (guard, listing, import validation)
# ---------------------------------------------------------------------------


def test_voice_model_path_guards_against_traversal_and_unknown_ids(vc_env):
    store = vc.voice_models_dir()
    store.mkdir(parents=True)
    (store / "good-1.pth").write_bytes(b"x")
    assert vc.voice_model_path("good-1").name == "good-1.pth"
    for bad in ("../evil", "a/b", "..", "", ".hidden", "good-1.pth/../x"):
        with pytest.raises(vc.UnknownVoiceModelError):
            vc.voice_model_path(bad)
    with pytest.raises(vc.UnknownVoiceModelError):
        vc.voice_model_path("missing")


def test_list_voice_models_reads_sidecars_tolerates_manual_drops_and_detects_index(vc_env):
    store = vc.voice_models_dir()
    store.mkdir(parents=True)
    trained_id = _seed_model("trained-x", mode="singing", index=True)
    time.sleep(0.01)
    (store / "manual.pth").write_bytes(b"y" * 20)  # a dropped-in .pth, no sidecar, no index
    entries = vc.list_voice_models()
    assert [e["id"] for e in entries] == ["manual", trained_id]  # newest first
    manual, trained = entries
    assert manual["label"] == "manual" and manual["has_index"] is False
    assert trained["mode"] == "singing" and trained["has_index"] is True
    assert trained["source"] == "imported"


def test_import_rejects_an_empty_or_non_torch_pth(vc_env):
    with pytest.raises(vc.InvalidVoiceModelFileError):
        vc.publish_uploaded_voice_model(b"", name="x", max_bytes=10 * 1024 * 1024)
    with pytest.raises(vc.InvalidVoiceModelFileError):
        vc.publish_uploaded_voice_model(b"not a torch checkpoint at all", name="x", max_bytes=10 * 1024 * 1024)


def test_import_rejects_an_oversized_file(vc_env):
    with pytest.raises(vc.VoiceModelTooLargeError):
        vc.publish_uploaded_voice_model(_pth_bytes(), name="x", max_bytes=4)


def test_looks_like_torch_pth_accepts_zip_and_pickle():
    assert vc._looks_like_torch_pth(_pth_bytes()) is True          # zip (torch>=1.6)
    assert vc._looks_like_torch_pth(b"\x80\x02" + b"\x00" * 10) is True  # legacy pickle
    assert vc._looks_like_torch_pth(b"nope") is False


# ---------------------------------------------------------------------------
# Training command shapes (the real RVC pipeline vs the mock)
# ---------------------------------------------------------------------------


def test_real_commands_are_the_rvc_training_pipeline(vc_env):
    preset = vc.resolve_preset()
    steps = vc.build_real_commands(vc_env / "run", preset, "my-voice-abc")
    labels = [s.label for s in steps]
    assert labels == ["preprocess", "extract_f0", "extract_feature", "train"]
    train = next(s for s in steps if s.label == "train").command
    joined = " ".join(train)
    # The pretrained f0 base (the fine-tune-from files) + the preset flags.
    assert "f0G40k.pth" in joined and "f0D40k.pth" in joined
    assert train[0] == str(config.AUDIO_STUDIO_RVC_PYTHON_EXE)
    assert "train.py" in joined
    assert ["-e", "my-voice-abc"] == train[train.index("-e"):][:2]
    assert ["-te", str(preset["total_epochs"])] == train[train.index("-te"):][:2]
    assert ["-bs", str(preset["batch_size"])] == train[train.index("-bs"):][:2]
    assert "rmvpe" in " ".join(
        next(s for s in steps if s.label == "extract_f0").command
    ).lower()


def test_mock_commands_target_the_mock_script_in_two_steps(vc_env):
    steps = vc.build_mock_commands(vc_env / "run", vc.resolve_preset(), "voice-x")
    assert [s.label for s in steps] == ["preprocess_extract", "train_index"]
    for s in steps:
        assert str(config.AUDIO_STUDIO_RVC_MOCK_SCRIPT) in s.command
    train_index = steps[1].command
    assert "voice-x.pth" in " ".join(train_index)
    assert "voice-x.index" in " ".join(train_index)


def test_build_commands_dispatches_on_component_mode(vc_env, monkeypatch):
    monkeypatch.setattr(config, "COMPONENT_MODE", {**config.COMPONENT_MODE, "rvc": "real"})
    assert vc.build_commands(vc_env / "r", vc.resolve_preset(), "v")[0].label == "preprocess"
    monkeypatch.setattr(config, "COMPONENT_MODE", {**config.COMPONENT_MODE, "rvc": "mock"})
    assert vc.build_commands(vc_env / "r", vc.resolve_preset(), "v")[0].label == "preprocess_extract"


# ---------------------------------------------------------------------------
# RVC stdout parsing + loss history
# ---------------------------------------------------------------------------


def test_parse_progress_line_reads_epoch_loss_progress_phase_and_noise():
    assert vc.parse_progress_line("INFO:exp:====> Epoch: 12") == {"epoch": 12}
    assert vc.parse_progress_line("INFO:exp:====> Epoch: 5, loss_gen=0.421") == {"epoch": 5, "loss": 0.421}
    assert vc.parse_progress_line("INFO:mock-rvc:preprocess progress 3/8 (slicing)") == {
        "step": 3, "total_steps": 8
    }
    assert vc.parse_progress_line("INFO:mock-rvc:training is started") == {"phase": "Training…"}
    assert vc.parse_progress_line("INFO: extract f0 feature using rmvpe") == {"phase": "Extracting pitch (RMVPE)…"}
    assert vc.parse_progress_line("random chatter") == {}


def test_append_loss_thins_past_the_cap(monkeypatch):
    monkeypatch.setattr(config, "AUDIO_STUDIO_TRAIN_LOSS_POINTS", 16)
    history = []
    for step in range(1, 101):
        vc.append_loss(history, step, 3.0 - step * 0.01)
    assert len(history) <= 17
    assert history[-1][0] == 100.0


# ---------------------------------------------------------------------------
# The full mock run (launch -> parse -> publish), failure, cancel, Release VRAM
# ---------------------------------------------------------------------------


def test_full_mock_run_publishes_a_valid_model_and_wipes_the_dataset(vc_env):
    run = _make_run(name="My Voice", mode="singing")
    _acquire_lock_and_run(run)
    job = run.job.to_public()
    assert job["status"] == "complete", job["error"]

    meta = job["meta"]
    assert meta["epochs"] == config.AUDIO_STUDIO_TRAIN_PRESET["total_epochs"]
    assert meta["epoch"] == meta["epochs"]
    assert len(meta["loss_history"]) > 1
    losses = [p[1] for p in meta["loss_history"]]
    assert losses[-1] < losses[0]  # the curve trends down
    assert meta["has_index"] is True
    assert meta["download_url"].endswith(f"/voice_model/{meta['voice_model_id']}/download")

    # The published files are a valid .pth (ZIP) + an .index, with a sidecar.
    pth = vc.voice_model_path(meta["voice_model_id"])
    assert zipfile.is_zipfile(pth)
    assert vc.voice_model_index_path(meta["voice_model_id"]) is not None
    sidecar = vc.voice_model_sidecar(meta["voice_model_id"])
    assert sidecar["mode"] == "singing" and sidecar["source"] == "trained"
    assert sidecar["clip_count"] == 3

    # The trained model converts (Task-5.4 "its model converts" Done-when).
    result = _convert(vc_env, mode="singing", model_id=meta["voice_model_id"])
    assert result.wav_path.exists()

    # Privacy: the audio is gone; the config + log remain for Phase 8.
    assert not (run.run_dir / "dataset").exists()
    assert (run.run_dir / "train_command.txt").exists()
    assert "Epoch" in (run.run_dir / "train.log").read_text(encoding="utf-8")

    # The exclusive lock was released on the way out.
    manager = model_manager.get_manager()
    assert manager.exclusive_product() is None


def test_trainer_failure_surfaces_the_log_tail(vc_env, monkeypatch):
    real_build = vc.build_mock_commands

    def _failing(run_dir, preset, output_name):
        steps = real_build(run_dir, preset, output_name)
        steps[-1].command.append("--fail")  # the train_index step fails mid-run
        return steps

    monkeypatch.setattr(vc, "build_commands", _failing)
    run = _make_run(name="Broken")
    _acquire_lock_and_run(run)
    job = run.job.to_public()
    assert job["status"] == "error"
    assert "exited with code 1" in job["error"]
    assert "mock RVC training failure" in job["error"]  # the tail excerpt
    assert model_manager.get_manager().exclusive_product() is None
    assert not (run.run_dir / "dataset").exists()  # audio wiped on failure too
    assert vc.list_voice_models() == []  # nothing published


def test_cancel_training_terminates_the_subprocess_mid_run(vc_env, monkeypatch):
    monkeypatch.setattr(config, "AUDIO_STUDIO_RVC_MOCK_STEP_DELAY_S", 0.2)
    run = _make_run(name="Slow")
    manager = model_manager.get_manager()
    vc.register_train_with_manager(manager)
    manager.acquire(
        config.AUDIO_STUDIO_TRAIN_PRODUCT_ID, [config.AUDIO_STUDIO_TRAIN_KEY], exclusive=True
    )
    jobs.run_in_thread(run.job, lambda: vc.run_training(run))
    deadline = time.monotonic() + 10
    while run.proc is None and time.monotonic() < deadline:
        time.sleep(0.02)
    assert run.proc is not None, "trainer subprocess never launched"
    assert vc.is_training_active()

    assert vc.cancel_training(run.job.id) is True
    assert jobs.join(run.job.id, timeout=15)
    assert run.job.to_public()["status"] == "cancelled"
    assert manager.exclusive_product() is None
    assert vc.list_voice_models() == []


def test_release_all_aborts_a_live_training_run(vc_env, monkeypatch):
    """Release VRAM: `release_all` drives the registered `voice_train`
    unloader, which kills the subprocess; the worker marks the job cancelled
    and the lock is gone."""
    monkeypatch.setattr(config, "AUDIO_STUDIO_RVC_MOCK_STEP_DELAY_S", 0.2)
    run = _make_run(name="Overnight")
    manager = model_manager.get_manager()
    vc.register_train_with_manager(manager)
    manager.acquire(
        config.AUDIO_STUDIO_TRAIN_PRODUCT_ID, [config.AUDIO_STUDIO_TRAIN_KEY], exclusive=True
    )
    jobs.run_in_thread(run.job, lambda: vc.run_training(run))
    deadline = time.monotonic() + 10
    while run.proc is None and time.monotonic() < deadline:
        time.sleep(0.02)
    assert run.proc is not None

    manager.release_all()

    assert jobs.join(run.job.id, timeout=15)
    assert run.job.to_public()["status"] == "cancelled"
    assert manager.exclusive_product() is None
    assert manager.status() == {"active_product": None, "loaded_models": [], "estimated_vram_gb": 0.0}


def test_second_run_is_refused_while_one_is_live(vc_env, monkeypatch):
    monkeypatch.setattr(config, "AUDIO_STUDIO_RVC_MOCK_STEP_DELAY_S", 0.2)
    run = _make_run(name="First")
    manager = model_manager.get_manager()
    vc.register_train_with_manager(manager)
    manager.acquire(
        config.AUDIO_STUDIO_TRAIN_PRODUCT_ID, [config.AUDIO_STUDIO_TRAIN_KEY], exclusive=True
    )
    jobs.run_in_thread(run.job, lambda: vc.run_training(run))
    try:
        with pytest.raises(vc.TrainingBusyError):
            _make_run(name="Second")
    finally:
        vc.cancel_training(run.job.id)
        jobs.join(run.job.id, timeout=15)


def test_registry_survives_and_reports_status(vc_env):
    run = _make_run(name="Status")
    assert vc.get_training_job(run.job.id) is run.job
    assert vc.current_run() is run
    assert vc.is_training_active() is True  # pending counts as live
    _acquire_lock_and_run(run)
    assert vc.is_training_active() is False
    assert vc.current_run() is run  # the most recent terminal run


# ---------------------------------------------------------------------------
# Service endpoints (import / download / status / cancel + the exclusive lock)
# ---------------------------------------------------------------------------


def _wav_data_url() -> str:
    return audio_io.audio_bytes_to_data_url(_wav_bytes(0.5), "audio/wav")


def test_import_and_download_endpoints_round_trip(vc_env):
    resp = client.post(
        "/api/audio_studio/voice_models/import",
        json={"name": "Imported", "pth": _data_url(_pth_bytes()),
              "index": _data_url(b"IVFlidx"), "mode": "singing"},
    )
    assert resp.status_code == 200, resp.text
    entry = resp.json()
    assert entry["has_index"] is True and entry["source"] == "imported"
    model_id = entry["id"]

    listing = client.get("/api/audio_studio/voice_models").json()["voice_models"]
    assert any(m["id"] == model_id for m in listing)

    pth = client.get(f"/api/audio_studio/voice_model/{model_id}/download")
    assert pth.status_code == 200 and zipfile.is_zipfile(io.BytesIO(pth.content))
    idx = client.get(f"/api/audio_studio/voice_model/{model_id}/index/download")
    assert idx.status_code == 200 and idx.content.startswith(b"IVFl")


def test_import_endpoint_rejects_a_non_torch_pth(vc_env):
    resp = client.post(
        "/api/audio_studio/voice_models/import",
        json={"name": "Bad", "pth": _data_url(b"not a checkpoint")},
    )
    assert resp.status_code == 422


def test_download_unknown_model_and_missing_index_404(vc_env):
    assert client.get("/api/audio_studio/voice_model/nope/download").status_code == 404
    model_id = _seed_model("no-index-model", index=False)
    assert client.get(f"/api/audio_studio/voice_model/{model_id}/index/download").status_code == 404


def test_train_status_and_cancel_endpoints(vc_env, monkeypatch):
    monkeypatch.setattr(config, "AUDIO_STUDIO_RVC_MOCK_STEPS_PER_EPOCH", 1)
    monkeypatch.setattr(config, "AUDIO_STUDIO_RVC_MOCK_STEP_DELAY_S", 0.1)
    # A target voice exists (so the blocked convert gets past model resolution).
    model_id = _seed_model("some-voice")
    assert client.get("/api/audio_studio/convert/train/status").json()["active"] is False
    start = client.post(
        "/api/audio_studio/convert/train",
        json={"name": "Live", "dataset": [_wav_data_url()], "mode": "speech"},
    )
    assert start.status_code == 200
    job_id = start.json()["id"]
    status = client.get("/api/audio_studio/convert/train/status").json()
    assert status["active"] is True and status["job"]["id"] == job_id
    # The exclusive lock held by the run blocks a conversion mid-training (503).
    blocked = client.post(
        "/api/audio_studio/convert",
        json={"mode": "speech", "audio": _wav_data_url(), "voice_model_id": model_id},
    )
    assert blocked.status_code == 503
    cancel = client.post("/api/audio_studio/convert/train/cancel", json={})
    assert cancel.status_code == 200
    assert jobs.join(job_id, timeout=15)
    # After cancel + drain, nothing is running.
    assert client.get("/api/audio_studio/convert/train/status").json()["active"] is False


def test_train_job_stays_pollable_after_a_session_wipe(vc_env):
    """A long run lives in the registry, so leaving the page (session wipe)
    doesn't 404 its poll -- the run is never killed by leaving."""
    start = client.post(
        "/api/audio_studio/convert/train",
        json={"name": "Detached", "dataset": [_wav_data_url()]},
    )
    job_id = start.json()["id"]
    assert jobs.join(job_id, timeout=20)
    client.post("/api/session/wipe", json={"product_id": "audio_studio"})
    # The session dropped it, but the registry fallback keeps it pollable.
    poll = client.get(f"/api/audio_studio/job/{job_id}")
    assert poll.status_code == 200
    assert poll.json()["status"] == "complete"
