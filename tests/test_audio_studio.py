"""Tests for Audio Studio (Task 5.1 -- tab shell).

`01_PROJECT_DESIGN.md` §5.2 "Features" and §5.4 "UX / User Journey".
Every tab endpoint here is a STUB (mirrors the Task 1.1 Text Hub / Task 2.2
Image Studio routing-shell precedent): it validates input and renders a
placeholder WAV (via `audio_io.write_tone_wav_bytes`), a placeholder
transcript, or a simulated epoch/loss training run, with NO Model Manager
involvement. Tasks 5.2-5.5 replace each stub's job runner with the real
engine without changing these request/response shapes.

Covers: the page renders all five tabs with no CDN/external links; the
session-scoped voice library (clone/list/delete, builtin always present,
the max-saved-voices cap); every job endpoint (tts/transcribe/convert/
convert-train/music) round-trips through the shared
`GET /api/audio_studio/job/{id}` poll to a `complete` status with the
expected payload shape; input validation (empty text/name/prompt, bad
base64 audio, out-of-range sliders clamp rather than error, an oversized
upload is rejected); the Model Manager / VRAM meter stay at baseline
through the STILL-STUB tab round-trips (Convert / Make Music / Clone -- the
lazy-load rule). Text->Speech (Task 5.2) and Transcribe (Task 5.3) are no
longer stubs: submitting either loads its engine (XTTS-v2 / whisper)
through the Model Manager and the result is a real (mock) synthesis /
transcription -- those paths are covered here and in `tests/test_tts.py` /
`tests/test_stt.py`. A session wipe drops a job, the saved-voice library,
AND any resident TTS/STT engine (the exit-wipe hook, `01_PROJECT_DESIGN.md`
§5.4 "Wiped on exit").
"""

from __future__ import annotations

import base64
import io
import wave

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend import config, model_manager, resource_monitor, session
from backend.main import PRODUCTS, app
from backend.products.audio_studio import audio_io, jobs, service
from backend.products.audio_studio import music as music_engine
from backend.products.audio_studio import voice_convert as vc_engine

client = TestClient(app)

AUDIO_STUDIO_PRODUCT = next(p for p in PRODUCTS if p.id == "audio_studio")


# ---------------------------------------------------------------------------
# Helpers + fixtures
# ---------------------------------------------------------------------------


def _wav_data_url(seconds: float = 1.0, *, sample_rate: int = 8000) -> str:
    data = audio_io.write_tone_wav_bytes(seconds, sample_rate=sample_rate)
    return audio_io.audio_bytes_to_data_url(data, "audio/wav")


def _decode_wav(data_url: str) -> wave.Wave_read:
    raw = base64.b64decode(data_url.split(",", 1)[1])
    return wave.open(io.BytesIO(raw), "rb")


@pytest.fixture()
def studio_env(monkeypatch, tmp_path):
    """Fresh Model Manager / session / no-GPU VRAM fallback for every test,
    cleaned up after (mirrors tests/test_image_studio.py's studio_env). The
    RVC voice-model library + training-runs dirs are isolated to `tmp_path`
    (they survive session wipes by design, so an un-isolated store would leak
    between tests) and the cached converter + training registry are reset."""
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    monkeypatch.setattr(config, "AUDIO_STUDIO_VOICE_MODELS_DIR", tmp_path / "voice_models")
    monkeypatch.setattr(config, "AUDIO_STUDIO_TRAIN_RUNS_DIR", tmp_path / "runs")
    store = session.get_store()
    monkeypatch.setattr(store, "tmp_root", tmp_path / "session_tmp")
    manager = model_manager.get_manager()
    manager.release_all()
    store.wipe_all()
    vc_engine.reset_converter()
    music_engine.reset_generator()
    with vc_engine._runs_lock:
        vc_engine._runs.clear()
    yield
    vc_engine.cancel_training(reason="test teardown")
    manager.release_all()
    store.wipe_all()
    vc_engine.reset_converter()
    music_engine.reset_generator()
    with vc_engine._runs_lock:
        vc_engine._runs.clear()


def _pth_data_url() -> str:
    """A minimal but structurally valid torch `.pth` (a ZIP archive) as a
    base64 data URL -- what the voice-model import endpoint validates + stores.
    Mirrors what scripts/mock_rvc_train.py writes."""
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("model/data.pkl", b"\x80\x04}\x94.")  # a tiny pickle stream
        zf.writestr("model/version", "3\n")
    return "data:application/octet-stream;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _seed_voice_model(name: str = "Target Voice", mode: str = "speech") -> str:
    """Import a placeholder voice model into the (isolated) library and return
    its id -- so a convert test has a target voice to pick."""
    response = client.post(
        "/api/audio_studio/voice_models/import",
        json={"name": name, "pth": _pth_data_url(), "mode": mode},
    )
    assert response.status_code == 200, response.text
    return response.json()["id"]


def _poll_to_terminal(job_id: str, timeout: float = 5.0) -> dict:
    """Wait for the job's worker thread, then read its final poll payload."""
    assert jobs.join(job_id, timeout=timeout), f"job {job_id} did not finish in {timeout}s"
    response = client.get(f"/api/audio_studio/job/{job_id}")
    assert response.status_code == 200
    return response.json()


def _assert_nothing_loaded() -> None:
    status = client.get("/api/models/status").json()
    assert status == {"active_product": None, "loaded_models": [], "estimated_vram_gb": 0.0}
    assert client.get("/api/resources").json()["vram"]["used_gb"] == 0.0


# ---------------------------------------------------------------------------
# Page content -- all five tabs, no CDN/network
# ---------------------------------------------------------------------------


def test_audio_studio_page_lists_all_five_tabs():
    response = client.get("/pages/audio_studio.html")
    assert response.status_code == 200
    text = response.text
    for name in ("Text", "Speech", "Transcribe", "Clone Voice", "Convert Voice", "Make Music"):
        assert name in text, name
    assert "cdn." not in text.lower()
    assert "http://" not in text and "https://" not in text


def test_dashboard_tile_still_links_to_audio_studio():
    response = client.get(f"/pages/{AUDIO_STUDIO_PRODUCT.id}.html")
    assert response.status_code == 200
    assert AUDIO_STUDIO_PRODUCT.name in response.text


def test_audio_studio_js_and_recorder_js_served_locally():
    for path in ("/js/audio_studio.js", "/js/recorder.js"):
        js = client.get(path)
        assert js.status_code == 200
        assert "javascript" in js.headers["content-type"]


# ---------------------------------------------------------------------------
# Opening the product / listing voices+voice_models loads no model
# ---------------------------------------------------------------------------


def test_opening_the_product_and_listing_pickers_loads_nothing(studio_env):
    activate = client.post("/api/products/audio_studio/activate")
    assert activate.status_code == 200
    voices = client.get("/api/audio_studio/voices")
    assert voices.status_code == 200
    assert [v["id"] for v in voices.json()["voices"]] == ["default"]
    voice_models = client.get("/api/audio_studio/voice_models")
    assert voice_models.status_code == 200
    assert voice_models.json() == {"voice_models": []}
    _assert_nothing_loaded()


# ---------------------------------------------------------------------------
# Voices -- Clone Voice's session-scoped library
# ---------------------------------------------------------------------------


def test_clone_voice_round_trips_and_probes_real_wav_duration(studio_env):
    clip = _wav_data_url(2.0)
    response = client.post("/api/audio_studio/clone", json={"name": "My Voice", "audio": clip})
    assert response.status_code == 200
    body = response.json()
    assert body["kind"] == "cloned"
    assert body["name"] == "My Voice"
    assert body["duration_s"] == pytest.approx(2.0, abs=0.05)
    assert body["preview_data_url"].startswith("data:audio/wav;base64,")

    voices = client.get("/api/audio_studio/voices").json()["voices"]
    ids = {v["id"] for v in voices}
    assert "default" in ids
    assert body["id"] in ids
    assert len(voices) == 2
    _assert_nothing_loaded()


def test_clone_voice_rejects_blank_name(studio_env):
    response = client.post(
        "/api/audio_studio/clone", json={"name": "   ", "audio": _wav_data_url()}
    )
    assert response.status_code == 422


def test_clone_voice_rejects_malformed_audio(studio_env):
    response = client.post(
        "/api/audio_studio/clone", json={"name": "x", "audio": "not-a-data-url"}
    )
    assert response.status_code == 422


def test_clone_voice_rejects_non_audio_data_url(studio_env):
    response = client.post(
        "/api/audio_studio/clone",
        json={"name": "x", "audio": "data:image/png;base64,aGVsbG8="},
    )
    assert response.status_code == 422


def test_clone_voice_rejects_empty_audio_payload(studio_env):
    response = client.post(
        "/api/audio_studio/clone", json={"name": "x", "audio": "data:audio/wav;base64,"}
    )
    assert response.status_code == 422


def test_clone_voice_enforces_the_max_saved_voices_cap(studio_env, monkeypatch):
    monkeypatch.setattr(config, "AUDIO_STUDIO_MAX_SAVED_VOICES", 2)
    for i in range(2):
        response = client.post(
            "/api/audio_studio/clone", json={"name": f"voice-{i}", "audio": _wav_data_url()}
        )
        assert response.status_code == 200
    response = client.post(
        "/api/audio_studio/clone", json={"name": "one-too-many", "audio": _wav_data_url()}
    )
    assert response.status_code == 422


def test_delete_voice_removes_it_and_404s_on_repeat(studio_env):
    cloned = client.post(
        "/api/audio_studio/clone", json={"name": "temp", "audio": _wav_data_url()}
    ).json()
    delete = client.delete(f"/api/audio_studio/voices/{cloned['id']}")
    assert delete.status_code == 200
    assert delete.json() == {"status": "ok"}
    voices = client.get("/api/audio_studio/voices").json()["voices"]
    assert [v["id"] for v in voices] == ["default"]

    again = client.delete(f"/api/audio_studio/voices/{cloned['id']}")
    assert again.status_code == 404


def test_delete_unknown_voice_404s(studio_env):
    response = client.delete("/api/audio_studio/voices/does-not-exist")
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# Text -> Speech (Task 5.2 wires the real XTTS-v2 synthesize())
# ---------------------------------------------------------------------------


def test_tts_round_trips_to_a_decodable_wav(studio_env):
    response = client.post(
        "/api/audio_studio/tts", json={"text": "Hello, this is a test.", "language": "en"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "tts"
    assert body["status"] in ("pending", "running")
    job = _poll_to_terminal(body["id"])
    assert job["status"] == "complete"
    assert job["audio"]["mime"] == "audio/wav"
    with _decode_wav(job["audio"]["data_url"]) as wav_file:
        assert wav_file.getnchannels() == 1
        # Task 5.2: XTTS-v2 output rate (24kHz), not the Task-5.1 stub tone rate.
        assert wav_file.getframerate() == config.AUDIO_STUDIO_TTS_SAMPLE_RATE
    assert job["meta"]["engine"] == "xtts"
    assert job["meta"]["backend"] == "mock"  # sandbox: EXECUTION_MODE=mock
    assert job["meta"]["n_chunks"] >= 1
    # Task 5.2: submitting NOW loads XTTS-v2 through the Model Manager (the
    # lazy-load-on-submit rule) -- it stays resident (service policy) until the
    # user leaves Audio Studio / Release VRAM.
    status = client.get("/api/models/status").json()
    assert status["loaded_models"] == ["tts"]
    assert status["estimated_vram_gb"] == config.MODEL_TABLE["tts"].vram_gb
    # ...and Release VRAM returns the meter to baseline.
    client.post("/api/vram/release")
    _assert_nothing_loaded()


@pytest.mark.parametrize("language", sorted(config.AUDIO_STUDIO_LANGUAGES))
def test_tts_accepts_every_supported_language(studio_env, language):
    response = client.post(
        "/api/audio_studio/tts", json={"text": "text", "language": language}
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["meta"]["language"] == language


def test_tts_rejects_empty_text(studio_env):
    response = client.post("/api/audio_studio/tts", json={"text": "   "})
    assert response.status_code == 422


def test_tts_rejects_unknown_language(studio_env):
    response = client.post(
        "/api/audio_studio/tts", json={"text": "hi", "language": "xx"}
    )
    assert response.status_code == 422


def test_tts_rejects_text_over_the_configured_limit(studio_env, monkeypatch):
    monkeypatch.setattr(config, "AUDIO_STUDIO_TTS_MAX_CHARS", 10)
    response = client.post("/api/audio_studio/tts", json={"text": "x" * 11})
    assert response.status_code == 422


def test_tts_long_text_is_chunked_and_concatenated(studio_env, monkeypatch):
    # Task 5.2 "Done when": long text works via chunking. A small chunk budget
    # forces multiple sentence-chunks out of a multi-sentence script; the
    # engine concatenates them into one longer clip (multi-page narration).
    monkeypatch.setattr(config, "AUDIO_STUDIO_TTS_CHUNK_MAX_CHARS", 40)
    short = _poll_to_terminal(
        client.post("/api/audio_studio/tts", json={"text": "Hello there."}).json()["id"]
    )
    long_text = " ".join(f"This is sentence number {i}." for i in range(12))
    long = _poll_to_terminal(
        client.post("/api/audio_studio/tts", json={"text": long_text}).json()["id"]
    )
    assert short["meta"]["n_chunks"] == 1
    assert long["meta"]["n_chunks"] > 1
    # More chunks -> a longer concatenated clip, and it's still one valid WAV.
    assert long["audio"]["duration_s"] > short["audio"]["duration_s"]
    with _decode_wav(long["audio"]["data_url"]) as wav_file:
        assert wav_file.getnchannels() == 1
        assert wav_file.getnframes() > 0


def test_tts_defaults_speaker_to_default_and_accepts_a_cloned_voice_id(studio_env):
    cloned = client.post(
        "/api/audio_studio/clone", json={"name": "x", "audio": _wav_data_url()}
    ).json()
    no_speaker = _poll_to_terminal(
        client.post("/api/audio_studio/tts", json={"text": "hi"}).json()["id"]
    )
    assert no_speaker["meta"]["speaker"] == "default"

    with_speaker = _poll_to_terminal(
        client.post(
            "/api/audio_studio/tts", json={"text": "hi", "speaker": cloned["id"]}
        ).json()["id"]
    )
    assert with_speaker["meta"]["speaker"] == cloned["id"]


# ---------------------------------------------------------------------------
# Transcribe (Task 5.3 wires real faster-whisper large-v3)
# ---------------------------------------------------------------------------


def test_transcribe_round_trips_with_a_segment_and_exports(studio_env):
    response = client.post(
        "/api/audio_studio/transcribe", json={"audio": _wav_data_url(3.0)}
    )
    assert response.status_code == 200
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["audio"] is None
    transcript = job["transcript"]
    assert transcript["text"]
    assert transcript["txt"] == transcript["text"]
    assert len(transcript["segments"]) == 1
    assert transcript["segments"][0]["end"] > 0
    assert "-->" in transcript["srt"]
    # Task 5.3: submitting NOW loads whisper through the Model Manager (the
    # lazy-load-on-submit rule), reusing the Phase-0 KB 'stt' key -- it stays
    # resident (service policy) until the user leaves Audio Studio / Release
    # VRAM, exactly like Text->Speech's XTTS-v2 (Task 5.2).
    assert job["meta"]["backend"] == "mock"  # sandbox: component_mode('whisper')=mock
    status = client.get("/api/models/status").json()
    assert status["loaded_models"] == ["stt"]
    assert status["estimated_vram_gb"] == config.MODEL_TABLE["stt"].vram_gb
    client.post("/api/vram/release")
    _assert_nothing_loaded()


def test_transcribe_honors_the_language_hint(studio_env):
    response = client.post(
        "/api/audio_studio/transcribe", json={"audio": _wav_data_url(), "language_hint": "es"}
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["transcript"]["language"] == "es"
    assert job["meta"]["language_probability"] == 1.0  # a hint pins it -- nothing to detect


def test_transcribe_rejects_an_unknown_language_hint(studio_env):
    response = client.post(
        "/api/audio_studio/transcribe",
        json={"audio": _wav_data_url(), "language_hint": "xx"},
    )
    assert response.status_code == 422


def test_transcribe_auto_detects_a_language_without_a_hint(studio_env):
    # No hint -> the mock genuinely "auto-detects" (deterministically, keyed
    # on the clip's content) rather than defaulting to a fixed language.
    first = _poll_to_terminal(
        client.post("/api/audio_studio/transcribe", json={"audio": _wav_data_url()}).json()["id"]
    )
    assert first["transcript"]["language"]
    assert first["meta"]["language_probability"] < 1.0  # genuinely detected, not pinned
    second = _poll_to_terminal(
        client.post("/api/audio_studio/transcribe", json={"audio": _wav_data_url()}).json()["id"]
    )
    assert second["transcript"]["language"] == first["transcript"]["language"]


def test_transcribe_rejects_malformed_audio(studio_env):
    response = client.post("/api/audio_studio/transcribe", json={"audio": "garbage"})
    assert response.status_code == 422


def test_transcribe_accepts_a_video_upload(studio_env):
    # §5.2 "video -- extract audio track": a video/mp4 data URL is accepted
    # (its audio track would be transcribed directly by real faster-whisper);
    # in the sandbox, probe_duration's ffprobe/OpenCV-less fallback still
    # yields a plausible duration so the segment/timestamp plumbing runs.
    fake_mp4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 128
    video_clip = "data:video/mp4;base64," + base64.b64encode(fake_mp4).decode("ascii")
    response = client.post("/api/audio_studio/transcribe", json={"audio": video_clip})
    assert response.status_code == 200
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["transcript"]["segments"]
    client.post("/api/vram/release")


# ---------------------------------------------------------------------------
# Convert Voice -- conversion (Task 5.4 wires real RVC)
# ---------------------------------------------------------------------------


def test_convert_speech_round_trips(studio_env):
    """Real RVC (mock backend): the engine loads on submit and the result is a
    real (mock) conversion to the picked target voice."""
    model_id = _seed_voice_model("Alice", mode="speech")
    response = client.post(
        "/api/audio_studio/convert",
        json={"mode": "speech", "audio": _wav_data_url(), "voice_model_id": model_id, "transpose": 3},
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete", job["error"]
    assert job["mode"] == "convert"
    assert job["meta"]["sub_mode"] == "speech"
    assert job["meta"]["transpose"] == 3
    assert job["meta"]["f0_method"] == "rmvpe"
    assert job["meta"]["voice_model_id"] == model_id
    assert job["meta"]["backend"] == "mock"
    assert job["audio"]["mime"] == "audio/wav"
    # The RVC conversion engine unloads when the product is left (exit-wipe).
    client.post("/api/session/wipe", json={"product_id": "audio_studio"})
    _assert_nothing_loaded()


def test_convert_singing_uses_a_tuned_higher_index_rate(studio_env):
    """The Speech/Singing toggle switches the pitch-extraction profile: singing
    uses RMVPE with a tuned, HIGHER index rate than speech (the risk row)."""
    model_id = _seed_voice_model("Singer", mode="singing")
    singing = _poll_to_terminal(
        client.post(
            "/api/audio_studio/convert",
            json={"mode": "singing", "audio": _wav_data_url(), "voice_model_id": model_id},
        ).json()["id"]
    )
    speech = _poll_to_terminal(
        client.post(
            "/api/audio_studio/convert",
            json={"mode": "speech", "audio": _wav_data_url(), "voice_model_id": model_id},
        ).json()["id"]
    )
    assert singing["meta"]["sub_mode"] == "singing"
    assert singing["meta"]["f0_method"] == "rmvpe"
    assert singing["meta"]["index_rate"] > speech["meta"]["index_rate"]


def test_convert_requires_a_target_voice_model(studio_env):
    """An empty library -> a clean 422 (import or train a voice first), not a
    broken conversion."""
    response = client.post(
        "/api/audio_studio/convert", json={"mode": "speech", "audio": _wav_data_url()}
    )
    assert response.status_code == 422
    assert "import" in response.json()["detail"].lower() or "train" in response.json()["detail"].lower()


def test_convert_clamps_transpose_and_index_rate(studio_env):
    model_id = _seed_voice_model()
    response = client.post(
        "/api/audio_studio/convert",
        json={"mode": "speech", "audio": _wav_data_url(), "voice_model_id": model_id,
              "transpose": 999, "index_rate": 42},
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["meta"]["transpose"] == config.AUDIO_STUDIO_CONVERT_MAX_TRANSPOSE
    assert job["meta"]["index_rate"] == 1.0


def test_convert_rejects_malformed_audio(studio_env):
    _seed_voice_model()
    response = client.post(
        "/api/audio_studio/convert", json={"mode": "speech", "audio": "garbage"}
    )
    assert response.status_code == 422


def test_voice_models_starts_empty(studio_env):
    response = client.get("/api/audio_studio/voice_models")
    assert response.status_code == 200
    assert response.json() == {"voice_models": []}


# ---------------------------------------------------------------------------
# Convert Voice -- train-a-voice (Task 5.4)
# ---------------------------------------------------------------------------


def test_convert_train_round_trips_and_produces_a_downloadable_model(studio_env):
    """Real RVC training (mock subprocess): the run completes, publishes a
    downloadable `.pth` + `.index` to the library, and releases the exclusive
    GPU lock -- the Task-5.4 "a training run completes and its model converts"
    Done-when (the convert half is exercised in test_voice_convert.py)."""
    dataset = [_wav_data_url(0.2), _wav_data_url(0.2), _wav_data_url(0.2)]
    response = client.post(
        "/api/audio_studio/convert/train", json={"name": "My Model", "dataset": dataset, "mode": "singing"}
    )
    assert response.status_code == 200
    job = _poll_to_terminal(response.json()["id"], timeout=20)
    assert job["status"] == "complete", job["error"]
    assert job["audio"] is None
    assert job["meta"]["epochs"] == config.AUDIO_STUDIO_TRAIN_PRESET["total_epochs"]
    assert job["meta"]["voice_model_id"]
    assert job["meta"]["has_index"] is True
    assert "Training complete" in job["phase"]
    # The trained model is downloadable and listed in the library.
    model_id = job["meta"]["voice_model_id"]
    listing = client.get("/api/audio_studio/voice_models").json()["voice_models"]
    assert any(m["id"] == model_id and m["source"] == "trained" for m in listing)
    dl = client.get(f"/api/audio_studio/voice_model/{model_id}/download")
    assert dl.status_code == 200 and len(dl.content) > 0
    # The exclusive GPU lock is gone after the run.
    _assert_nothing_loaded()


def test_convert_train_rejects_blank_name(studio_env):
    response = client.post(
        "/api/audio_studio/convert/train",
        json={"name": "  ", "dataset": [_wav_data_url()]},
    )
    assert response.status_code == 422


def test_convert_train_requires_the_configured_minimum_files(studio_env):
    response = client.post(
        "/api/audio_studio/convert/train", json={"name": "x", "dataset": []}
    )
    assert response.status_code == 422


def test_convert_train_rejects_too_many_files(studio_env, monkeypatch):
    monkeypatch.setattr(config, "AUDIO_STUDIO_TRAIN_MAX_FILES", 2)
    response = client.post(
        "/api/audio_studio/convert/train",
        json={"name": "x", "dataset": [_wav_data_url()] * 3},
    )
    assert response.status_code == 422


def test_convert_train_rejects_a_malformed_dataset_item(studio_env):
    response = client.post(
        "/api/audio_studio/convert/train",
        json={"name": "x", "dataset": [_wav_data_url(), "garbage"]},
    )
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# Make Music (Task 5.5 wires real ACE-Step). Endpoint-level coverage here; the
# engine contract, the mix DSP, and the iterative-op audio manipulation are in
# tests/test_music.py. Unlike the Task-5.1 stub, submitting Make Music now
# loads ACE-Step through the Model Manager (service policy).
# ---------------------------------------------------------------------------


def _generate_music(prompt: str = "a tune", **kwargs) -> dict:
    """Submit a generate + poll it to completion (helper for the op tests)."""
    payload = {"prompt": prompt}
    payload.update(kwargs)
    response = client.post("/api/audio_studio/music", json=payload)
    assert response.status_code == 200, response.text
    return _poll_to_terminal(response.json()["id"])


def test_music_instrumental_round_trips_and_loads_the_engine(studio_env):
    response = client.post(
        "/api/audio_studio/music", json={"prompt": "upbeat folk", "duration": 8}
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["status"] == "complete"
    assert job["audio"]["duration_s"] == 8.0
    assert "instrumental" in job["phase"]
    assert job["meta"]["backend"] == "mock"
    assert job["meta"]["op"] == "generate"
    assert job["meta"]["result_id"] == job["id"]
    # Service policy: ACE-Step is resident after a submit (the Task-5.1 stub
    # loaded nothing; Task 5.5 loads the <4GB music engine).
    status = client.get("/api/models/status").json()
    assert status["loaded_models"] == ["music"]
    assert status["estimated_vram_gb"] == config.MODEL_TABLE["music"].vram_gb


def test_music_with_lyrics_is_reported_as_sung(studio_env):
    response = client.post(
        "/api/audio_studio/music",
        json={"prompt": "ballad", "lyrics": "[verse]\nhello\n[chorus]\nla la", "duration": 6},
    )
    job = _poll_to_terminal(response.json()["id"])
    assert job["meta"]["has_lyrics"] is True
    assert job["meta"]["structure_tags"] == ["[verse]", "[chorus]"]
    assert "sung" in job["phase"]


def test_music_instrumental_flag_forces_no_vocals(studio_env):
    job = _generate_music("pop", lyrics="[verse]\nhi", instrumental=True)
    assert job["meta"]["instrumental"] is True
    assert job["meta"]["has_lyrics"] is False
    assert "instrumental" in job["phase"]


def test_music_reference_audio_is_recorded_on_the_result(studio_env):
    job = _generate_music("cinematic", reference_audio=_wav_data_url(1.0))
    assert job["status"] == "complete"
    assert job["meta"]["reference"] is True


def test_music_duration_clamps_to_the_configured_range(studio_env):
    too_short = _poll_to_terminal(
        client.post("/api/audio_studio/music", json={"prompt": "x", "duration": 0}).json()["id"]
    )
    assert too_short["audio"]["duration_s"] == config.AUDIO_STUDIO_MUSIC_MIN_DURATION_S

    too_long = _poll_to_terminal(
        client.post(
            "/api/audio_studio/music", json={"prompt": "x", "duration": 99999}
        ).json()["id"]
    )
    assert too_long["audio"]["duration_s"] == config.AUDIO_STUDIO_MUSIC_MAX_DURATION_S


def test_music_rejects_empty_prompt(studio_env):
    response = client.post("/api/audio_studio/music", json={"prompt": "  "})
    assert response.status_code == 422


def test_music_rejects_lyrics_over_the_configured_limit(studio_env, monkeypatch):
    monkeypatch.setattr(config, "AUDIO_STUDIO_MUSIC_MAX_LYRICS_CHARS", 5)
    response = client.post(
        "/api/audio_studio/music", json={"prompt": "x", "lyrics": "x" * 6}
    )
    assert response.status_code == 422


def test_music_tags_endpoint_lists_structure_tags(studio_env):
    tags = client.get("/api/audio_studio/music/tags").json()["tags"]
    assert "[verse]" in tags and "[chorus]" in tags


# -- iterative ops on a prior result ----------------------------------------


def test_music_retake_uses_a_fresh_seed_and_new_result_id(studio_env):
    base = _generate_music("song", seed=7)
    rid, seed = base["meta"]["result_id"], base["meta"]["seed"]
    retake = _poll_to_terminal(
        client.post("/api/audio_studio/music/retake", json={"result_id": rid}).json()["id"]
    )
    assert retake["status"] == "complete"
    assert retake["meta"]["op"] == "retake"
    assert retake["meta"]["seed"] != seed          # a different take
    assert retake["meta"]["result_id"] != rid      # chains further ops


def test_music_retake_honours_an_explicit_seed(studio_env):
    base = _generate_music("song")
    retake = _poll_to_terminal(
        client.post(
            "/api/audio_studio/music/retake",
            json={"result_id": base["meta"]["result_id"], "seed": 999},
        ).json()["id"]
    )
    assert retake["meta"]["seed"] == 999


def test_music_repaint_preserves_duration_and_changes_the_audio(studio_env):
    base = _generate_music("song", duration=10)
    repaint = _poll_to_terminal(
        client.post(
            "/api/audio_studio/music/repaint",
            json={"result_id": base["meta"]["result_id"], "start_s": 3, "end_s": 6},
        ).json()["id"]
    )
    assert repaint["status"] == "complete"
    assert repaint["meta"]["op"] == "repaint"
    assert repaint["audio"]["duration_s"] == 10.0                 # duration preserved
    assert repaint["audio"]["data_url"] != base["audio"]["data_url"]  # the range changed


def test_music_repaint_rejects_an_empty_range(studio_env):
    base = _generate_music("song", duration=8)
    response = client.post(
        "/api/audio_studio/music/repaint",
        json={"result_id": base["meta"]["result_id"], "start_s": 4, "end_s": 4},
    )
    assert response.status_code == 422


def test_music_extend_lengthens_the_track(studio_env):
    base = _generate_music("song", duration=8)
    extend = _poll_to_terminal(
        client.post(
            "/api/audio_studio/music/extend",
            json={"result_id": base["meta"]["result_id"], "extend_s": 6},
        ).json()["id"]
    )
    assert extend["status"] == "complete"
    assert extend["meta"]["op"] == "extend"
    assert extend["audio"]["duration_s"] == pytest.approx(14.0, abs=0.05)


def test_music_iterative_ops_404_on_unknown_result(studio_env):
    for path in ("retake", "extend"):
        response = client.post(f"/api/audio_studio/music/{path}", json={"result_id": "nope"})
        assert response.status_code == 404, path
    response = client.post(
        "/api/audio_studio/music/repaint", json={"result_id": "nope", "start_s": 0, "end_s": 1}
    )
    assert response.status_code == 404


# -- the "add my vocal" mix flow --------------------------------------------


def test_music_mix_over_existing_track_is_pure_dsp(studio_env):
    base = _generate_music("backing", instrumental=True, duration=6)
    rid = base["meta"]["result_id"]
    # Release the engine that generate loaded -- a mix over an existing track is
    # pure DSP and must NOT reload a model.
    client.post("/api/vram/release")
    mix = _poll_to_terminal(
        client.post(
            "/api/audio_studio/music/mix",
            json={"result_id": rid, "vocal": _wav_data_url(3.0), "offset_s": 1.0},
        ).json()["id"]
    )
    assert mix["status"] == "complete"
    assert mix["meta"]["op"] == "mix"
    assert mix["meta"]["bed_source"] == "existing"
    assert mix["meta"]["offset_s"] == 1.0
    assert mix["audio"]["duration_s"] >= 6.0
    assert client.get("/api/models/status").json()["loaded_models"] == []


def test_music_mix_generates_a_backing_from_a_prompt(studio_env):
    mix = _poll_to_terminal(
        client.post(
            "/api/audio_studio/music/mix",
            json={"prompt": "lofi beat", "duration": 6, "vocal": _wav_data_url(4.0)},
        ).json()["id"]
    )
    assert mix["status"] == "complete"
    assert mix["meta"]["bed_source"] == "generated"
    # generating a backing loads the music engine (service policy)
    assert client.get("/api/models/status").json()["loaded_models"] == ["music"]


def test_music_mix_requires_a_result_or_prompt(studio_env):
    response = client.post("/api/audio_studio/music/mix", json={"vocal": _wav_data_url(1.0)})
    assert response.status_code == 422


def test_music_mix_rejects_a_malformed_vocal(studio_env):
    response = client.post(
        "/api/audio_studio/music/mix", json={"result_id": "x", "vocal": "not-a-data-url"}
    )
    assert response.status_code == 422


def test_music_result_and_engine_are_wiped_on_leaving_the_product(studio_env):
    base = _generate_music("song")
    rid = base["meta"]["result_id"]
    assert client.get("/api/models/status").json()["loaded_models"] == ["music"]
    wipe = client.post("/api/session/wipe", json={"product_id": "audio_studio"})
    assert wipe.status_code == 200
    # the engine unloaded (service-style) and the result is gone
    assert client.get("/api/models/status").json()["loaded_models"] == []
    assert client.post("/api/audio_studio/music/retake", json={"result_id": rid}).status_code == 404


# ---------------------------------------------------------------------------
# Upload-size guard (shared by every endpoint that decodes audio)
# ---------------------------------------------------------------------------


def test_oversized_upload_is_rejected(studio_env, monkeypatch):
    monkeypatch.setattr(config, "AUDIO_STUDIO_MAX_UPLOAD_MB", 0)
    response = client.post(
        "/api/audio_studio/transcribe", json={"audio": _wav_data_url(0.1)}
    )
    assert response.status_code == 422
    assert "MB upload limit" in response.json()["detail"]


# ---------------------------------------------------------------------------
# The shared job poll + session wipe (the exit-wipe hook)
# ---------------------------------------------------------------------------


def test_unknown_job_id_returns_404(studio_env):
    response = client.get("/api/audio_studio/job/does-not-exist")
    assert response.status_code == 404


def test_session_wipe_drops_a_completed_job_and_the_voice_library(studio_env):
    job_response = client.post("/api/audio_studio/tts", json={"text": "wipe me"})
    job_id = job_response.json()["id"]
    _poll_to_terminal(job_id)
    assert client.get(f"/api/audio_studio/job/{job_id}").status_code == 200

    client.post("/api/audio_studio/clone", json={"name": "temp", "audio": _wav_data_url()})
    voices_before = client.get("/api/audio_studio/voices").json()["voices"]
    assert any(v["kind"] == "cloned" for v in voices_before)

    wipe = client.post("/api/session/wipe", json={"product_id": "audio_studio"})
    assert wipe.status_code == 200

    assert client.get(f"/api/audio_studio/job/{job_id}").status_code == 404
    voices_after = client.get("/api/audio_studio/voices").json()["voices"]
    assert [v["id"] for v in voices_after] == ["default"]


# ---------------------------------------------------------------------------
# Sweep: the endpoints that still load NO model leave the Model Manager / VRAM
# meter untouched. Text->Speech (5.2), Transcribe (5.3), Convert Voice (5.4),
# and Make Music (5.5) now load real engines -- see their own tests. What stays
# at baseline: Clone Voice, a pure save action. The lazy-load rule: opening a
# tab / a save action loads nothing.
# ---------------------------------------------------------------------------


def test_no_model_endpoints_leave_vram_and_model_manager_at_baseline(studio_env):
    clip = _wav_data_url()
    calls = [
        ("/api/audio_studio/clone", {"name": "sweep-voice", "audio": clip}),
    ]
    for path, payload in calls:
        response = client.post(path, json=payload)
        assert response.status_code == 200, (path, response.text)
    _assert_nothing_loaded()
    _assert_nothing_loaded()


# ---------------------------------------------------------------------------
# Pure-Python helpers (no FastAPI round-trip needed)
# ---------------------------------------------------------------------------


def test_write_tone_wav_bytes_produces_a_decodable_wav_of_the_right_length():
    data = audio_io.write_tone_wav_bytes(1.0, sample_rate=8000)
    with wave.open(io.BytesIO(data), "rb") as wav_file:
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2
        assert wav_file.getframerate() == 8000
        assert wav_file.getnframes() == 8000


def test_write_tone_wav_bytes_silent_is_all_zero_samples():
    data = audio_io.write_tone_wav_bytes(0.1, sample_rate=8000, silent=True)
    with wave.open(io.BytesIO(data), "rb") as wav_file:
        frames = wav_file.readframes(wav_file.getnframes())
    assert frames == b"\x00\x00" * int(0.1 * 8000)


def test_audio_data_url_round_trip():
    original = b"\x01\x02\x03\x04"
    url = audio_io.audio_bytes_to_data_url(original, "audio/wav")
    assert url.startswith("data:audio/wav;base64,")
    decoded, mime = audio_io.data_url_to_audio_bytes(url)
    assert decoded == original
    assert mime == "audio/wav"


def test_data_url_to_audio_bytes_accepts_a_mediarecorder_style_codecs_param():
    # Real browsers' MediaRecorder reports a mimeType like
    # "audio/webm;codecs=opus", and FileReader.readAsDataURL() carries that
    # exact type straight into the data: URL -- caught by a live headless-
    # Chromium Playwright pass (a real recorded clip 422'd here before this
    # regex learned to tolerate the extra ";codecs=..." parameter).
    original = b"\x01\x02\x03"
    url = "data:audio/webm;codecs=opus;base64," + base64.b64encode(original).decode()
    decoded, mime = audio_io.data_url_to_audio_bytes(url)
    assert decoded == original
    assert mime == "audio/webm;codecs=opus"


def test_clone_voice_accepts_a_mediarecorder_style_webm_clip(studio_env):
    payload_bytes = audio_io.write_tone_wav_bytes(1.0, sample_rate=8000)
    clip = "data:audio/webm;codecs=opus;base64," + base64.b64encode(payload_bytes).decode()
    response = client.post(
        "/api/audio_studio/clone", json={"name": "webm voice", "audio": clip}
    )
    assert response.status_code == 200


def test_data_url_to_audio_bytes_rejects_a_non_audio_mime():
    with pytest.raises(audio_io.AudioDataError):
        audio_io.data_url_to_audio_bytes("data:image/png;base64,aGVsbG8=")


def test_data_url_to_audio_bytes_rejects_invalid_base64():
    with pytest.raises(audio_io.AudioDataError):
        audio_io.data_url_to_audio_bytes("data:audio/wav;base64,not-valid-base64!!")


def test_probe_wav_duration_returns_zero_for_unparseable_bytes():
    assert audio_io.probe_wav_duration_s(b"not a wav file") == 0.0


def test_probe_wav_duration_matches_a_real_wav():
    data = audio_io.write_tone_wav_bytes(2.5, sample_rate=8000)
    assert audio_io.probe_wav_duration_s(data) == pytest.approx(2.5, abs=1e-6)


def test_decode_audio_rejects_a_non_data_url():
    with pytest.raises(HTTPException) as exc_info:
        service._decode_audio("https://example.com/clip.wav")
    assert exc_info.value.status_code == 422
