"""Tests for Audio Studio (Task 5.1 -- tab shell).

`01_PROJECT_DESIGN.md` §5.2 "Features" and §5.4 "UX / User Journey".
Every tab endpoint here is a STUB (mirrors the Task 1.1 Text Hub / Task 2.2
Image Studio routing-shell precedent): it validates input and renders a
placeholder WAV (via `audio_io.write_tone_wav_bytes`) or a placeholder
transcript, with NO Model Manager involvement. Tasks 5.2-5.5 replace each stub's job runner with the real
engine without changing these request/response shapes.

Covers: the page renders all four tabs with no CDN/external links (the
Convert Voice tab, RVC, was removed on 2026-12-12); the session-scoped voice
library (clone/list/delete, builtin always present, the max-saved-voices
cap); every job endpoint (tts/transcribe/music) round-trips through the shared
`GET /api/audio_studio/job/{id}` poll to a `complete` status with the
expected payload shape; input validation (empty text/name/prompt, bad
base64 audio, out-of-range sliders clamp rather than error, an oversized
upload is rejected); the Model Manager / VRAM meter stay at baseline
through Clone Voice, a pure save action (the lazy-load rule). Text->Speech (Task 5.2) and Transcribe (Task 5.3) are no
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
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend import clip_io, config, model_manager, resource_monitor, session
from backend.main import PRODUCTS, app
from backend.products.audio_studio import audio_io, jobs, service
from backend.products.audio_studio import music as music_engine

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
    cleaned up after (mirrors tests/test_image_studio.py's studio_env)."""
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    store = session.get_store()
    monkeypatch.setattr(store, "tmp_root", tmp_path / "session_tmp")
    manager = model_manager.get_manager()
    manager.release_all()
    store.wipe_all()
    music_engine.reset_generator()
    yield
    manager.release_all()
    store.wipe_all()
    music_engine.reset_generator()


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
# Page content -- all four tabs, no CDN/network
# ---------------------------------------------------------------------------


def test_audio_studio_page_lists_all_four_tabs():
    response = client.get("/pages/audio_studio.html")
    assert response.status_code == 200
    text = response.text
    for name in ("Text", "Speech", "Transcribe", "Clone Voice", "Make Music"):
        assert name in text, name
    for mode in ("tts", "transcribe", "clone", "music"):
        assert f'data-mode="{mode}"' in text, mode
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
# Opening the product / listing voices loads no model
# ---------------------------------------------------------------------------


def test_opening_the_product_and_listing_pickers_loads_nothing(studio_env):
    activate = client.post("/api/products/audio_studio/activate")
    assert activate.status_code == 200
    voices = client.get("/api/audio_studio/voices")
    assert voices.status_code == 200
    assert [v["id"] for v in voices.json()["voices"]] == ["default"]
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


def test_tts_round_trips_to_a_decodable_wav(studio_env, either_order):
    either_order(jobs)  # KI-158
    response = client.post(
        "/api/audio_studio/tts", json={"text": "Hello, this is a test.", "language": "en"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "tts"
    assert body["status"] in ("pending", "running", "complete")  # KI-158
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
# Convert Voice (RVC) was removed on 2026-12-12 at the owner's request
# ---------------------------------------------------------------------------


def test_convert_voice_was_removed(studio_env):
    clip = _wav_data_url()
    for method, path, payload in (
        ("get", "/api/audio_studio/voice_models", None),
        ("post", "/api/audio_studio/voice_models/import", {"name": "x", "pth": clip}),
        ("post", "/api/audio_studio/convert", {"mode": "speech", "audio": clip}),
        ("post", "/api/audio_studio/convert/train", {"name": "x", "dataset": [clip]}),
        ("get", "/api/audio_studio/convert/train/status", None),
        ("post", "/api/audio_studio/convert/train/cancel", {}),
    ):
        call = getattr(client, method)
        response = call(path) if payload is None else call(path, json=payload)
        assert response.status_code in (404, 405), (path, response.status_code)
    page = client.get("/pages/audio_studio.html").text
    js = client.get("/js/audio_studio.js").text
    assert 'data-mode="convert"' not in page and 'id="view-convert"' not in page
    assert "/api/audio_studio/convert" not in js and "voice_models" not in js
    assert "rvc" not in config.COMPONENT_MODE
    assert not {"voice_conversion", "voice_train"} & set(config.MODEL_TABLE)
    assert not any(name.startswith(("AUDIO_STUDIO_CONVERT", "AUDIO_STUDIO_RVC",
                                    "AUDIO_STUDIO_VOICE_MODEL", "AUDIO_STUDIO_TRAIN"))
                   for name in dir(config))
    _assert_nothing_loaded()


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


def test_vocal_start_slider_is_capped_at_the_servers_mix_limit(studio_env, monkeypatch):
    # KI-139: the slider went up to the track length while /music/mix clamps
    # the offset to AUDIO_STUDIO_MUSIC_MIX_MAX_OFFSET_S, so a later start was
    # silently mixed in at the cap. The tab now reads the cap from /music/tags.
    monkeypatch.setattr(config, "AUDIO_STUDIO_MUSIC_MIX_MAX_OFFSET_S", 45.0)
    data = client.get("/api/audio_studio/music/tags").json()
    assert data["mix_max_offset_s"] == 45.0
    js = client.get("/js/audio_studio.js").text
    assert "Math.max(max, 60)" not in js
    assert "data.mix_max_offset_s" in js and "offsetInput.max = String(mixMaxOffset)" in js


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


class FakeAceStep:
    """`ACEStepPipeline` as far as the app uses it: what it refuses, and how long its song
    gets (a little shorter than asked for, or as long as the reference clip)."""

    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        assert kwargs.get("src_audio_path") is None or kwargs["task"] in (
            "repaint", "edit", "extend"), "src_audio_path is required for retake/repaint/extend task"
        seconds = kwargs["audio_duration"] - 0.05
        if kwargs.get("ref_audio_input"):
            data = Path(kwargs["ref_audio_input"]).read_bytes()
            kwargs["reference"] = data
            seconds = audio_io.probe_wav_duration_s(data)
        Path(kwargs["save_path"]).write_bytes(
            audio_io.write_tone_wav_bytes(seconds, freq_hz=220, sample_rate=8000))
        return [kwargs["save_path"]]


@pytest.fixture()
def ace(studio_env, monkeypatch):
    engine = music_engine.RealACEStep()
    engine._pipeline, engine._loaded = FakeAceStep(), True
    monkeypatch.setattr(music_engine, "_generator", engine)
    return engine._pipeline


def _music_op(op, **payload):
    return _poll_to_terminal(client.post(f"/api/audio_studio/music/{op}", json=payload).json()["id"])


def test_a_retake_is_the_first_song_with_a_new_seed_mixed_in(ace):
    """KI-196: every retake failed, because it passed the finished song along."""
    song = _generate_music("a tune", duration=30, seed=100)
    take = _music_op("retake", result_id=song["id"], seed=200)
    assert take["status"] == "complete", take["error"]
    call = ace.calls[-1]
    assert (call["task"], call["manual_seeds"], call["retake_seeds"]) == ("retake", [100], [200])
    assert call["audio_duration"] == 30  # not the 29.95 s of the file: that would be another song
    assert take["meta"]["seed"] == 200


@pytest.mark.parametrize("between", [
    ("retake", {"seed": 7}), ("repaint", {"start_s": 5, "end_s": 9, "seed": 7})])
def test_a_retake_goes_back_to_the_first_song_whatever_came_between(ace, between):
    song = _generate_music("a tune", duration=30, seed=100)
    op, payload = between
    changed = _music_op(op, result_id=song["id"], **payload)
    _music_op("retake", result_id=changed["id"], seed=200)
    call = ace.calls[-1]
    assert (call["manual_seeds"], call["retake_seeds"], call["audio_duration"]) == ([100], [200], 30)


def test_a_retake_of_a_longer_song_keeps_its_length(ace):
    song = _generate_music("a tune", duration=30, seed=100)
    longer = _music_op("extend", result_id=song["id"], extend_s=10)
    take = _music_op("retake", result_id=longer["id"])
    assert take["status"] == "complete", take["error"]
    assert ace.calls[-1]["audio_duration"] == pytest.approx(39.95)


@pytest.mark.skipif(clip_io.ffmpeg_path() is None, reason="no ffmpeg on this machine")
@pytest.mark.parametrize("reference_s", [3.0, 45.0])
def test_a_reference_clip_does_not_decide_how_long_the_song_gets(ace, reference_s):
    """KI-196: a 45 s clip made a 45 s song, whatever was asked for."""
    clip = audio_io.write_tone_wav_bytes(reference_s, freq_hz=440, sample_rate=16000)
    song = _generate_music("a tune", duration=20,
                           reference_audio=audio_io.audio_bytes_to_data_url(clip, "audio/wav"))
    assert song["status"] == "complete", song["error"]
    assert song["audio"]["duration_s"] == pytest.approx(20, abs=0.1)
    call = ace.calls[-1]
    frames, rate = audio_io.read_wav_mono_pcm16(call["reference"])
    assert len(frames) // 2 == int(20 * 44100 / 512 / 8) * 4096  # ACE-Step's own steps
    loudness = [audio_io.pcm16_rms_dbfs(frames[i:i + rate]) for i in range(0, len(frames) - rate, rate)]
    assert max(loudness) - min(loudness) < 4  # repeated without a gap
    assert not Path(call["ref_audio_input"]).exists()  # nothing of it is left behind


@pytest.mark.skipif(clip_io.ffmpeg_path() is None, reason="no ffmpeg on this machine")
def test_a_reference_clip_that_cannot_be_read_says_so(ace):
    song = _generate_music("a tune", duration=20, reference_audio=audio_io.audio_bytes_to_data_url(
        b"not a sound file", "audio/wav"))
    assert song["status"] == "error"
    assert "The reference clip couldn't be used" in song["error"]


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


def _job_that_fails_once_released(error: Exception):
    """Start an Audio Studio job whose runner waits for a signal and then
    raises `error`, as a song render does when it writes its track into the
    session folder the leave has just deleted."""
    import threading

    go = threading.Event()

    def runner(job):
        assert go.wait(5.0)
        raise error

    job = service._start_job("music", {}, runner=runner)
    return job, go


def test_a_job_that_fails_because_the_page_was_left_reads_cancelled(studio_env, caplog):
    """KI-169: leaving Audio Studio mid-song wipes the session folder; the
    render then fails writing track.wav into it. That is the cancel, not a
    failure: no ERROR traceback in the log."""
    job, go = _job_that_fails_once_released(
        FileNotFoundError("session_tmp/audio_studio/music/aud-x/track.wav"))
    assert client.post("/api/session/wipe", json={"product_id": "audio_studio"}).status_code == 200
    with caplog.at_level("INFO", logger="offline_ai"):
        go.set()
        assert jobs.join(job.id, timeout=5.0)
    assert job.status == jobs.STATUS_CANCELLED
    assert not [r for r in caplog.records if r.levelname == "ERROR"]
    assert any("cancelled" in r.getMessage() and job.id in r.getMessage() for r in caplog.records)


def test_a_job_failure_with_the_page_still_open_stays_a_failure(studio_env, caplog):
    job, go = _job_that_fails_once_released(RuntimeError("the render broke"))
    with caplog.at_level("INFO", logger="offline_ai"):
        go.set()
        assert jobs.join(job.id, timeout=5.0)
    assert job.status == jobs.STATUS_ERROR
    assert job.error == "the render broke"
    assert [r for r in caplog.records if r.levelname == "ERROR" and job.id in r.getMessage()]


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
# meter untouched. Text->Speech (5.2), Transcribe (5.3), and Make Music (5.5)
# now load real engines -- see their own tests. What stays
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


# ---------------------------------------------------------------------------
# The voice library under two requests at once (KI-055)
# ---------------------------------------------------------------------------


def _meet_in_the_middle(monkeypatch):
    """Makes two requests read the library before either writes it, unless a lock keeps
    them apart (then the first one waits half a second and goes on alone)."""
    import threading

    both_read = threading.Barrier(2)
    read = service._get_saved_voices

    def slow_read(store):
        voices = read(store)
        try:
            both_read.wait(0.5)
        except threading.BrokenBarrierError:
            pass
        return voices

    monkeypatch.setattr(service, "_get_saved_voices", slow_read)


def _at_once(*calls):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(len(calls)) as pool:
        return [f.result(30) for f in [pool.submit(call) for call in calls]]


def test_two_voices_cloned_at_once_are_both_kept(studio_env, monkeypatch):
    store, wav = session.get_store(), audio_io.write_tone_wav_bytes(1.0, sample_rate=8000)
    with monkeypatch.context() as patch:
        _meet_in_the_middle(patch)
        _at_once(*(lambda n=n: service._store_cloned_voice(store, n, wav, "audio/wav") for n in ("Ann", "Bo")))
    assert sorted(v["name"] for v in service._get_saved_voices(store)) == ["Ann", "Bo"]


def test_a_voice_cloned_during_a_delete_is_kept_and_the_deleted_one_stays_gone(studio_env, monkeypatch):
    store, wav = session.get_store(), audio_io.write_tone_wav_bytes(1.0, sample_rate=8000)
    old = service._store_cloned_voice(store, "Old", wav, "audio/wav")
    with monkeypatch.context() as patch:
        _meet_in_the_middle(patch)
        _at_once(lambda: service.delete_voice(old.id),
                 lambda: service._store_cloned_voice(store, "New", wav, "audio/wav"))
    assert [v["name"] for v in service._get_saved_voices(store)] == ["New"]
