"""Tests for the Custom-Subject trainer (Task 2.7 -- FluxGym + VLM captioning).

`01_PROJECT_DESIGN.md` §4.2 "Custom Subject" / §4.2b "Custom Subject --
training" / §4.4's journey, via `backend/products/image_studio/caption.py` and
`subject_train.py`. Everything here runs in mock mode per
`dev_phases/01_SANDBOX_WORKFLOW.md` §5 "Training tasks": the trainer
touchpoint is `scripts/mock_fluxgym.py` -- a REAL subprocess emitting
FluxGym/kohya-shaped log lines and writing a valid minimal .safetensors -- so
the subprocess launch, line parsing, cancellation, failure surfacing, the
exclusive-GPU lock, and the LoRA-store plumbing are the true code paths.

Covers: trigger-token minting + caption composition (FluxGym one-liner,
trigger first); the VLM captioning path through the real memory guard; the
kohya stdout regexes (steps/epoch/avr_loss/caching markers) pinned against
realistic sample lines; the bounded loss history; the dataset builder
(images + reviewed .txt captions, dataset.toml with keep_tokens=1/shuffle
off); the REAL 16GB-profile command shape (fp8 base, adafactor, fp8_base,
gradient checkpointing, preset dim/lr/epochs); the store (list/path-guard/
sidecar, manual-import listing); a full mock run end to end (valid
safetensors header, dataset deleted afterwards -- privacy, config + log
kept); the failure path (non-zero exit -> tail excerpt on the job);
cancellation mid-run; and Release VRAM aborting a live run via the
registered `lora_train` unloader.
"""

from __future__ import annotations

import base64
import io
import json
import struct
import time

import pytest
from PIL import Image

from backend import config, model_manager
from backend.products.image_studio import caption, jobs, subject_train


# ---------------------------------------------------------------------------
# Helpers + fixtures
# ---------------------------------------------------------------------------


def _png_data_url(colour: str = "red", size: int = 48) -> str:
    image = Image.new("RGB", (size, size), colour)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _png_bytes(colour: str = "red", size: int = 48) -> bytes:
    image = Image.new("RGB", (size, size), colour)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture()
def train_env(monkeypatch, tmp_path):
    """Isolated store + runs dir, a clean run registry, and a released
    manager (the module tests drive the real singleton like the service
    does)."""
    monkeypatch.setattr(config, "IMAGE_STUDIO_LORAS_DIR", tmp_path / "loras")
    monkeypatch.setattr(config, "IMAGE_STUDIO_TRAIN_RUNS_DIR", tmp_path / "training_runs")
    manager = model_manager.get_manager()
    manager.release_all()
    with subject_train._runs_lock:
        subject_train._runs.clear()
    yield tmp_path
    subject_train.cancel_training(reason="test teardown")
    manager.release_all()
    with subject_train._runs_lock:
        subject_train._runs.clear()


def _make_run(name="Marco", kind="person", trigger="marco_ab12", count=3, **overrides):
    images = [(_png_bytes(c), "image/png") for c in ("red", "green", "blue")][:count]
    captions = [f"{trigger} a photo variant {i}" for i in range(len(images))]
    job = jobs.new_job("subject_train", meta={"loss_history": []})
    return subject_train.create_run(
        job, kind=kind, name=name, trigger_word=trigger,
        images=images, captions=captions, **overrides,
    )


def _acquire_lock_and_run(run):
    """What the service endpoint does: register, acquire exclusively, run the
    worker synchronously (the tests call it inline unless cancellation needs
    a live thread)."""
    manager = model_manager.get_manager()
    subject_train.register_with_manager(manager)
    manager.acquire(
        config.IMAGE_STUDIO_TRAIN_PRODUCT_ID,
        [config.IMAGE_STUDIO_TRAIN_KEY],
        exclusive=True,
    )
    subject_train.run_training(run)


def _read_safetensors_header(path) -> dict:
    raw = path.read_bytes()
    (header_len,) = struct.unpack("<Q", raw[:8])
    return json.loads(raw[8:8 + header_len])


# ---------------------------------------------------------------------------
# caption.py -- trigger token, caption composition, the guarded VLM path
# ---------------------------------------------------------------------------


def test_trigger_token_is_sanitized_unique_and_rare():
    token_a = caption.make_trigger_token("Marco Egger!")
    token_b = caption.make_trigger_token("Marco Egger!")
    stem_a, suffix_a = token_a.rsplit("_", 1)
    assert stem_a == "marco_egger"
    assert len(suffix_a) == 4
    assert token_a != token_b  # unique per run
    # Degenerate names still yield a usable token.
    assert caption.make_trigger_token("!!!").startswith("subject_")
    # Long names are bounded.
    assert len(caption.make_trigger_token("x" * 100)) <= 12 + 1 + 4


def test_compose_caption_folds_to_one_trigger_first_line():
    composed = caption.compose_caption("mrc0_ab12", '  "a man\n standing,\n  smiling"  ')
    assert composed == "mrc0_ab12 a man standing, smiling"
    assert caption.compose_caption("mrc0_ab12", "") == "mrc0_ab12 a photo"


def test_caption_prompts_differ_per_kind():
    assert caption.caption_prompt("person") != caption.caption_prompt("object")
    assert "person" in caption.caption_prompt("person")
    assert "object" in caption.caption_prompt("object")


def test_caption_images_runs_the_real_memory_guard_and_reports_progress():
    """The mock VLM applies the true guard (one image per prompt, downscale)
    and its deterministic caption lands trigger-first; on_progress ticks per
    image."""
    urls = [_png_data_url("red"), _png_data_url("blue")]
    ticks = []
    captions = caption.caption_images(
        urls, kind="person", trigger_word="mrc0_ab12",
        on_progress=lambda done, total: ticks.append((done, total)),
    )
    assert ticks == [(1, 2), (2, 2)]
    assert len(captions) == 2
    for text in captions:
        assert text.startswith("mrc0_ab12 ")
        assert "\n" not in text
        assert "48x48px" in text  # the mock caption proves the pixels flowed through


# ---------------------------------------------------------------------------
# kohya stdout parsing (the regexes real output must satisfy) + loss history
# ---------------------------------------------------------------------------


def test_parse_progress_line_reads_the_kohya_tqdm_steps_bar():
    facts = subject_train.parse_progress_line(
        "steps:  12%|#2        | 60/512 [01:23<10:32,  1.40s/it, avr_loss=0.312]"
    )
    assert facts == {"step": 60, "total_steps": 512, "loss": 0.312}


def test_parse_progress_line_reads_a_steps_bar_without_loss():
    facts = subject_train.parse_progress_line(
        "steps:   0%|          | 1/512 [00:01<12:00,  1.41s/it]"
    )
    assert facts == {"step": 1, "total_steps": 512}


def test_parse_progress_line_reads_epoch_and_phase_markers_and_noise():
    assert subject_train.parse_progress_line("epoch 3/16") == {"epoch": 3, "epochs": 16}
    assert subject_train.parse_progress_line("INFO     caching latents...") == {
        "phase": "Caching latents…"
    }
    assert subject_train.parse_progress_line("INFO     cache Text Encoder outputs to disk...") == {
        "phase": "Caching text-encoder outputs…"
    }
    assert subject_train.parse_progress_line("some unrelated log chatter") == {}


def test_append_loss_thins_past_the_configured_cap(monkeypatch):
    monkeypatch.setattr(config, "IMAGE_STUDIO_TRAIN_LOSS_POINTS", 16)
    history = []
    for step in range(1, 101):
        subject_train.append_loss(history, step, 0.5 - step * 0.001)
    assert len(history) <= 17  # bounded (cap + the freshly appended point)
    # The curve keeps its endpoints' neighbourhood: latest sample survives.
    assert history[-1][0] == 100.0


# ---------------------------------------------------------------------------
# Dataset build + dataset.toml + the training command
# ---------------------------------------------------------------------------


def test_build_dataset_writes_paired_images_and_reviewed_captions(tmp_path):
    images = [(_png_bytes("red"), "image/png"), (_png_bytes("blue"), "image/jpeg")]
    captions = ["mrc0 first", "mrc0 second"]
    count = subject_train.build_dataset(tmp_path / "ds", images, captions)
    assert count == 2
    assert (tmp_path / "ds" / "img_000.png").exists()
    assert (tmp_path / "ds" / "img_001.jpg").exists()
    assert (tmp_path / "ds" / "img_000.txt").read_text(encoding="utf-8") == "mrc0 first\n"
    assert (tmp_path / "ds" / "img_001.txt").read_text(encoding="utf-8") == "mrc0 second\n"


def test_build_dataset_rejects_mismatched_pairs(tmp_path):
    with pytest.raises(subject_train.TrainingError):
        subject_train.build_dataset(tmp_path / "ds", [(_png_bytes(), "image/png")], [])


def test_dataset_toml_protects_the_trigger_token(tmp_path):
    preset = subject_train.resolve_preset("person")
    path = subject_train.write_dataset_toml(tmp_path, tmp_path / "ds", preset, "mrc0_ab12")
    text = path.read_text(encoding="utf-8")
    assert "shuffle_caption = false" in text
    assert "keep_tokens = 1" in text
    assert f"resolution = {preset['resolution']}" in text
    assert f"num_repeats = {preset['num_repeats']}" in text
    assert 'class_tokens = "mrc0_ab12"' in text
    assert "\\" not in text  # forward slashes only -- Windows-safe TOML


def test_real_train_command_is_the_fluxgym_16gb_profile(tmp_path):
    preset = subject_train.resolve_preset("person")
    command = subject_train.build_train_command(tmp_path, preset, "marco-abc123")
    joined = " ".join(command)
    # The fp8 base (GGUF cannot train) + the 16GB enablers.
    assert str(config.FLUXGYM_BASE_MODEL) in joined
    assert "--fp8_base" in command
    assert "--gradient_checkpointing" in command
    assert ["--optimizer_type", "adafactor"] == command[command.index("--optimizer_type"):][:2]
    assert "relative_step=False" in command
    assert "--cache_text_encoder_outputs_to_disk" in command  # T5 leaves VRAM after caching
    # The documented preset choices flow through.
    assert ["--network_dim", str(preset["network_dim"])] == command[command.index("--network_dim"):][:2]
    assert ["--learning_rate", str(preset["learning_rate"])] == command[command.index("--learning_rate"):][:2]
    assert ["--max_train_epochs", str(preset["max_train_epochs"])] == command[command.index("--max_train_epochs"):][:2]
    # Save-final-only default: save_every_n_epochs == epochs when config is 0.
    assert ["--save_every_n_epochs", str(preset["max_train_epochs"])] == command[command.index("--save_every_n_epochs"):][:2]
    assert str(tmp_path / "dataset.toml") in command
    assert "marco-abc123" in command
    # Flux-dev flow-matching block (FluxGym defaults).
    for flag in ("--timestep_sampling", "--discrete_flow_shift", "--model_prediction_type"):
        assert flag in command
    # Runs via FluxGym's own venv + accelerate.
    assert command[0] == str(config.FLUXGYM_PYTHON_EXE)
    assert "accelerate.commands.launch" in command
    assert str(config.FLUXGYM_SDSCRIPTS_DIR / "flux_train_network.py") in command


def test_mock_command_targets_the_mock_script(tmp_path):
    command = subject_train.build_mock_command(
        tmp_path, subject_train.resolve_preset("object"), "mug-x"
    )
    assert command[1] == str(config.FLUXGYM_MOCK_SCRIPT)
    assert str(tmp_path / "outputs" / "mug-x.safetensors") in command


def test_object_preset_is_lighter_than_person():
    person = subject_train.resolve_preset("person")
    obj = subject_train.resolve_preset("object")
    assert obj["network_dim"] < person["network_dim"]
    assert obj["max_train_epochs"] < person["max_train_epochs"]
    assert obj["num_repeats"] < person["num_repeats"]


# ---------------------------------------------------------------------------
# The LoRA store
# ---------------------------------------------------------------------------


def test_lora_path_guards_against_traversal_and_unknown_ids(train_env):
    store = subject_train.loras_dir()
    store.mkdir(parents=True)
    (store / "good-1.safetensors").write_bytes(b"x")
    assert subject_train.lora_path("good-1").name == "good-1.safetensors"
    for bad in ("../evil", "a/b", "..", "", ".hidden", "good-1.safetensors/../x"):
        with pytest.raises(subject_train.UnknownLoraError):
            subject_train.lora_path(bad)
    with pytest.raises(subject_train.UnknownLoraError):
        subject_train.lora_path("missing")


def test_store_accepts_symlinked_loras_and_skips_dangling_ones(train_env, tmp_path):
    # scripts/model_store.py can keep a downloaded LoRA on another disk with a
    # symlink in the store: it must resolve, list, and -- once its disk is wiped
    # -- drop out of the list instead of breaking it.
    store = subject_train.loras_dir()
    store.mkdir(parents=True)
    elsewhere = tmp_path / "other-disk" / "linked.safetensors"
    elsewhere.parent.mkdir()
    elsewhere.write_bytes(b"x" * 10)
    (store / "linked.safetensors").symlink_to(elsewhere)
    (store / "gone.safetensors").symlink_to(tmp_path / "other-disk" / "missing.safetensors")
    assert subject_train.lora_path("linked").is_file()
    with pytest.raises(subject_train.UnknownLoraError):
        subject_train.lora_path("gone")
    listed = {e["id"]: e for e in subject_train.list_loras()}
    assert set(listed) == {"linked"} and listed["linked"]["size_bytes"] == 10


def test_list_loras_reads_sidecars_and_tolerates_manual_imports(train_env):
    store = subject_train.loras_dir()
    store.mkdir(parents=True)
    (store / "marco-abc123.safetensors").write_bytes(b"x" * 10)
    (store / "marco-abc123.json").write_text(
        json.dumps({"label": "Marco", "trigger_word": "marco_ab12", "kind": "person"})
    )
    time.sleep(0.01)  # distinct mtimes -> deterministic newest-first order
    (store / "imported.safetensors").write_bytes(b"y" * 20)  # the dev-machine path
    entries = subject_train.list_loras()
    assert [e["id"] for e in entries] == ["imported", "marco-abc123"]
    imported, trained = entries
    assert imported["trigger_word"] is None and imported["label"] == "imported"
    assert trained["trigger_word"] == "marco_ab12" and trained["label"] == "Marco"
    assert trained["size_bytes"] == 10


# ---------------------------------------------------------------------------
# The full mock run (launch -> parse -> publish), failure, cancel, Release VRAM
# ---------------------------------------------------------------------------


def test_full_mock_run_publishes_a_valid_lora_and_wipes_the_dataset(train_env):
    run = _make_run()
    _acquire_lock_and_run(run)
    job = run.job.to_public()
    assert job["status"] == "complete", job["error"]

    # Progress facts parsed from the subprocess's kohya-shaped stdout.
    meta = job["meta"]
    preset = subject_train.resolve_preset("person")
    expected_steps = preset["max_train_epochs"] * config.FLUXGYM_MOCK_STEPS_PER_EPOCH
    assert meta["total_steps"] == expected_steps
    assert meta["step"] == expected_steps
    assert meta["epochs"] == preset["max_train_epochs"]
    assert len(meta["loss_history"]) > 1
    losses = [p[1] for p in meta["loss_history"]]
    assert losses[-1] < losses[0]  # the curve trends down

    # The published file is a structurally valid safetensors with a sidecar.
    stored = subject_train.lora_path(meta["lora_id"])
    header = _read_safetensors_header(stored)
    assert "__metadata__" in header
    sidecar = subject_train.lora_sidecar(meta["lora_id"])
    assert sidecar["trigger_word"] == "marco_ab12"
    assert sidecar["kind"] == "person"
    assert sidecar["image_count"] == 3

    # Privacy: the photos are gone; the config + full log remain for Phase 8.
    assert not (run.run_dir / "dataset").exists()
    assert (run.run_dir / "dataset.toml").exists()
    assert (run.run_dir / "train_command.txt").exists()
    assert "avr_loss" in (run.run_dir / "train.log").read_text(encoding="utf-8")

    # The exclusive lock was released on the way out.
    manager = model_manager.get_manager()
    assert manager.exclusive_product() is None
    assert manager.status()["loaded_models"] == []


def test_trainer_failure_surfaces_the_log_tail(train_env, monkeypatch):
    real_build = subject_train.build_mock_command
    monkeypatch.setattr(
        subject_train, "build_command",
        lambda run_dir, preset, name: real_build(run_dir, preset, name) + ["--fail"],
    )
    run = _make_run(name="Broken")
    _acquire_lock_and_run(run)
    job = run.job.to_public()
    assert job["status"] == "error"
    assert "exited with code 1" in job["error"]
    assert "mock training failure" in job["error"]  # the tail excerpt
    assert model_manager.get_manager().exclusive_product() is None
    assert not (run.run_dir / "dataset").exists()  # photos wiped on failure too
    assert subject_train.list_loras() == []  # nothing published


def test_cancel_training_terminates_the_subprocess_mid_run(train_env, monkeypatch):
    monkeypatch.setattr(config, "FLUXGYM_MOCK_STEP_DELAY_S", 0.2)
    run = _make_run(name="Slow")
    manager = model_manager.get_manager()
    subject_train.register_with_manager(manager)
    manager.acquire(
        config.IMAGE_STUDIO_TRAIN_PRODUCT_ID,
        [config.IMAGE_STUDIO_TRAIN_KEY],
        exclusive=True,
    )
    jobs.run_in_thread(run.job, lambda: subject_train.run_training(run))
    deadline = time.monotonic() + 10
    while run.proc is None and time.monotonic() < deadline:
        time.sleep(0.02)
    assert run.proc is not None, "trainer subprocess never launched"
    assert subject_train.is_training_active()

    assert subject_train.cancel_training(run.job.id) is True
    assert jobs.join(run.job.id, timeout=15)
    job = run.job.to_public()
    assert job["status"] == "cancelled"
    assert manager.exclusive_product() is None
    assert subject_train.list_loras() == []
    assert not (run.run_dir / "dataset").exists()


def test_release_all_aborts_a_live_training_run(train_env, monkeypatch):
    """The dashboard's Release VRAM button: `release_all` drives the
    registered `lora_train` unloader, which kills the subprocess; the worker
    then marks the job cancelled and the lock is gone."""
    monkeypatch.setattr(config, "FLUXGYM_MOCK_STEP_DELAY_S", 0.2)
    run = _make_run(name="Overnight")
    manager = model_manager.get_manager()
    subject_train.register_with_manager(manager)
    manager.acquire(
        config.IMAGE_STUDIO_TRAIN_PRODUCT_ID,
        [config.IMAGE_STUDIO_TRAIN_KEY],
        exclusive=True,
    )
    jobs.run_in_thread(run.job, lambda: subject_train.run_training(run))
    deadline = time.monotonic() + 10
    while run.proc is None and time.monotonic() < deadline:
        time.sleep(0.02)
    assert run.proc is not None

    manager.release_all()

    assert jobs.join(run.job.id, timeout=15)
    assert run.job.to_public()["status"] == "cancelled"
    assert manager.exclusive_product() is None
    assert manager.status() == {
        "active_product": None, "loaded_models": [], "estimated_vram_gb": 0.0,
    }


def test_second_run_is_refused_while_one_is_live(train_env, monkeypatch):
    monkeypatch.setattr(config, "FLUXGYM_MOCK_STEP_DELAY_S", 0.2)
    run = _make_run(name="First")
    manager = model_manager.get_manager()
    subject_train.register_with_manager(manager)
    manager.acquire(
        config.IMAGE_STUDIO_TRAIN_PRODUCT_ID,
        [config.IMAGE_STUDIO_TRAIN_KEY],
        exclusive=True,
    )
    jobs.run_in_thread(run.job, lambda: subject_train.run_training(run))
    try:
        with pytest.raises(subject_train.TrainingBusyError):
            _make_run(name="Second")
    finally:
        subject_train.cancel_training(run.job.id)
        jobs.join(run.job.id, timeout=15)


def test_registry_survives_and_reports_status(train_env):
    run = _make_run(name="Status")
    assert subject_train.get_training_job(run.job.id) is run.job
    assert subject_train.current_run() is run
    assert subject_train.is_training_active() is True  # pending counts as live
    _acquire_lock_and_run(run)
    assert subject_train.is_training_active() is False
    assert subject_train.current_run() is run  # the most recent terminal run


# ---------------------------------------------------------------------------
# KI-042: the trainer's whole process tree stops; app stop and start clean up
# ---------------------------------------------------------------------------

# `accelerate launch` starts the real trainer as a child that holds the GPU and
# the stdout pipe. This stand-in does the same: the launcher waits on a child
# that keeps printing (for at most ~20 s, so a failing run can't leak it).
_LAUNCHER = (
    "import subprocess, sys\n"
    "child = subprocess.Popen([sys.executable, '-c', "
    "\"import os, time\\nprint('child pid', os.getpid(), flush=True)\\n"
    "for _ in range(200):\\n    print('working', flush=True)\\n    time.sleep(0.1)\\n\"])\n"
    "child.wait()\n"
)


def _gone(pid: int) -> bool:
    import os

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    try:  # a zombie waiting for init to reap it is gone too
        with open(f"/proc/{pid}/stat", encoding="ascii") as handle:
            return handle.read().rsplit(")", 1)[1].split()[0] == "Z"
    except OSError:
        return True


def _start_launcher_run(monkeypatch):
    import sys

    monkeypatch.setattr(subject_train, "build_command",
                        lambda run_dir, preset, lora_id: [sys.executable, "-c", _LAUNCHER])
    run = _make_run(name="Tree")
    manager = model_manager.get_manager()
    subject_train.register_with_manager(manager)
    manager.acquire(config.IMAGE_STUDIO_TRAIN_PRODUCT_ID, [config.IMAGE_STUDIO_TRAIN_KEY],
                    exclusive=True)
    jobs.run_in_thread(run.job, lambda: subject_train.run_training(run))
    deadline = time.monotonic() + 10
    child_pid = None
    while child_pid is None and time.monotonic() < deadline:
        for line in list(run.log_tail):
            if line.startswith("child pid "):
                child_pid = int(line.split()[-1])
        time.sleep(0.02)
    assert child_pid is not None, "the stand-in trainer never started its child"
    return run, child_pid


@pytest.mark.skipif(__import__("os").name == "nt", reason="POSIX process groups")
def test_cancel_stops_the_trainer_and_the_child_it_started(train_env, monkeypatch):
    run, child_pid = _start_launcher_run(monkeypatch)
    assert subject_train.cancel_training(run.job.id) is True
    assert jobs.join(run.job.id, timeout=8), "the job hung on the child's open pipe"
    assert run.job.to_public()["status"] == "cancelled"
    deadline = time.monotonic() + 5
    while not _gone(child_pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert _gone(child_pid), "the trainer's child kept running (and the GPU)"
    assert not (run.run_dir / "dataset").exists()


@pytest.mark.skipif(__import__("os").name == "nt", reason="POSIX process groups")
def test_stopping_the_app_stops_a_running_training_and_deletes_its_photos(train_env, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.main import app

    with TestClient(app):
        run, child_pid = _start_launcher_run(monkeypatch)
        assert (run.run_dir / "dataset").is_dir()
    # The lifespan's stop ran: the run is over and its photos are gone.
    assert run.job.to_public()["status"] == "cancelled"
    assert not (run.run_dir / "dataset").exists()
    deadline = time.monotonic() + 5
    while not _gone(child_pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert _gone(child_pid)


def test_the_trainer_starts_in_a_process_group_of_its_own(monkeypatch):
    monkeypatch.setattr(subject_train, "_IS_WINDOWS", False)
    assert subject_train._popen_group_kwargs() == {"start_new_session": True}
    monkeypatch.setattr(subject_train, "_IS_WINDOWS", True)
    assert subject_train._popen_group_kwargs() == {"creationflags": 0x00000200}


def test_on_windows_the_whole_tree_is_killed_with_taskkill(monkeypatch):
    calls = []

    class FakeProc:
        pid = 4321

        def wait(self, timeout=None):
            calls.append(("wait", timeout))
            return 1

        def kill(self):
            calls.append(("kill",))

    monkeypatch.setattr(subject_train, "_IS_WINDOWS", True)
    monkeypatch.setattr(subject_train.subprocess, "run",
                        lambda args, **kwargs: calls.append(("run", args)))
    subject_train.stop_trainer_tree(FakeProc(), job_id="img-x", reason="test")
    assert calls[0] == ("run", ["taskkill", "/PID", "4321", "/T", "/F"])
    assert calls[1][0] == "wait"


def test_app_start_deletes_photos_a_crashed_run_left_behind(train_env):
    runs_dir = config.IMAGE_STUDIO_TRAIN_RUNS_DIR
    crashed = runs_dir / "img-crashed"
    (crashed / "dataset").mkdir(parents=True)
    (crashed / "dataset" / "1.png").write_bytes(_png_bytes())
    (crashed / "train.log").write_text("log\n", encoding="utf-8")
    (runs_dir / "img-done").mkdir()
    assert subject_train.sweep_leftover_datasets() == 1
    assert not (crashed / "dataset").exists()
    assert (crashed / "train.log").is_file()  # the config and log stay for debugging
    assert subject_train.sweep_leftover_datasets() == 0


# A stand-in for `accelerate launch`'s trainer: kohya announces each epoch with
# accelerate's print() (stdout, block-buffered when stdout is a pipe) and its
# steps bar with tqdm (stderr, unbuffered).
_EPOCH_THEN_STEPS = (
    "import sys, time\n"
    "print('epoch 1/2')\n"
    "sys.stderr.write('steps:  50%|#####     | 1/2 [00:01<00:01,  1.00s/it, avr_loss=0.5]\\n')\n"
    "sys.stderr.flush()\n"
    "time.sleep(30)\n"
)


def test_the_epoch_shows_while_the_trainer_still_runs(train_env, monkeypatch):
    """KI-167: the trainer's stdout is a pipe, so without PYTHONUNBUFFERED its
    `epoch N/M` lines sat in an 8 KB buffer while the steps (stderr) arrived:
    the page said "epoch 1/4" for most of a four-epoch run. train.log also lagged
    up to 8 KB behind the trainer."""
    import sys

    monkeypatch.delenv("PYTHONUNBUFFERED", raising=False)
    monkeypatch.setattr(subject_train, "build_command",
                        lambda run_dir, preset, lora_id: [sys.executable, "-c", _EPOCH_THEN_STEPS])
    run = _make_run(name="Epochs")
    manager = model_manager.get_manager()
    subject_train.register_with_manager(manager)
    manager.acquire(config.IMAGE_STUDIO_TRAIN_PRODUCT_ID, [config.IMAGE_STUDIO_TRAIN_KEY], exclusive=True)
    jobs.run_in_thread(run.job, lambda: subject_train.run_training(run))
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not (
            run.job.to_public()["meta"].get("step") and run.job.to_public()["meta"].get("epoch")
        ):
            time.sleep(0.05)
        meta = run.job.to_public()["meta"]
        assert meta.get("step") == 1, "the stand-in's steps line never arrived"
        assert (meta.get("epoch"), meta.get("epochs")) == (1, 2), "the epoch line is stuck in the trainer's buffer"
        assert "1/2 [00:01" in (run.run_dir / "train.log").read_text(encoding="utf-8")
    finally:
        assert subject_train.cancel_training(run.job.id) is True
        assert jobs.join(run.job.id, timeout=8)


@pytest.mark.parametrize("word", [
    'my "best" chair', "back\\slash", "two\nlines", "tab\there", "stuhl-größe 椅子", "del\x7f", "", "'''",
])
def test_any_trigger_word_survives_the_dataset_toml(tmp_path, word):
    """KI-046: a quote, a backslash or a line break broke the file kohya reads."""
    import tomllib

    preset = {"resolution": 512, "num_repeats": 10}
    dataset = tmp_path / 'a "quoted" folder'
    path = subject_train.write_dataset_toml(tmp_path, dataset, preset, word)
    subset = tomllib.loads(path.read_text(encoding="utf-8"))["datasets"][0]["subsets"][0]
    assert subset["class_tokens"] == word
    assert subset["image_dir"] == dataset.resolve().as_posix()
    assert subset["num_repeats"] == 10
