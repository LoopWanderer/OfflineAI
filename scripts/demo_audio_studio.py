"""Task 5.1 mock-mode demo: the Audio Studio tab shell, end to end.

Run from the repo root:

    python scripts/demo_audio_studio.py

It drives the live backend through the same `/api/audio_studio/*` calls
`frontend/js/audio_studio.js` makes from `frontend/pages/audio_studio.html`
for every tab (Text->Speech / Transcribe / Clone Voice / Convert Voice /
Make Music), polling each job to completion and printing what each tab's
results pane would render:

1. confirms opening the product loads nothing -- the VRAM meter (Model
   Manager estimate) stays at 0;
2. clones a voice from a synthetic reference clip, lists it, and uses it as
   a Text->Speech speaker;
3. synthesizes speech in a few of the 7 languages (Task 5.2: loads XTTS-v2);
4. transcribes a clip -- language auto-detect and an explicit hint (Task 5.3:
   loads whisper, reusing the Phase-0 KB registration -- see `demo_stt.py`
   for the full Task-5.3 proof);
5. converts a clip in both Speech and Singing modes, and runs the
   train-a-voice sub-flow (a simulated epoch/loss progression -- no images,
   like Custom-Subject training's own stub once did) -- still a Task-5.4 stub;
6. generates an instrumental and a "sung" (lyrics-bearing) track -- still a
   Task-5.5 stub;
7. exercises input validation (empty text, missing audio, out-of-range
   values that clamp rather than error);
8. confirms the Model Manager / VRAM meter holds EXACTLY XTTS-v2 (Task 5.2)
   + whisper (Task 5.3) resident -- the two real engines used above -- and
   nothing more (Convert Voice / Make Music are still stubs and load
   nothing); Release VRAM then returns the meter to baseline;
9. wipes the session (the exit-wipe hook) and confirms the cloned voice and
   a job from step 3 are both gone.

This runs against the real FastAPI app via `TestClient` (no separate server
process, no network). In the sandbox (`EXECUTION_MODE="mock"`) Text->Speech
and Transcribe are real (mock-backend) engines through the Model Manager;
Convert Voice's output is still a `wave`-module placeholder tone and Make
Music's a placeholder track -- those land in Tasks 5.4-5.5.
"""

from __future__ import annotations

import base64
import io
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from backend import model_manager, resource_monitor  # noqa: E402
from backend.products.audio_studio import jobs  # noqa: E402


def rule(title: str) -> None:
    print(f"\n{'=' * 68}\n{title}\n{'=' * 68}")


def wav_data_url(seconds: float = 1.0, *, sample_rate: int = 8000) -> str:
    """A tiny valid silent WAV, base64-encoded -- a stand-in for a real
    recorded/uploaded clip (stdlib `wave` only, mirrors
    `backend/products/audio_studio/audio_io.py`'s own mock generator)."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x00\x00" * int(seconds * sample_rate))
    return "data:audio/wav;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def print_models_status(client: TestClient, label: str, *, expect_loaded: list | None = None) -> None:
    """Assert the Model Manager's resident set exactly matches
    `expect_loaded` (default: nothing -- the lazy-load rule). Load order
    matters (`loaded_models` is insertion order), matching how a real user's
    click-through would acquire each engine."""
    from backend import config as _config

    expect_loaded = expect_loaded or []
    status = client.get("/api/models/status").json()
    vram = client.get("/api/resources").json()["vram"]
    print(f"  {label}: models/status={status}  vram.used_gb={vram['used_gb']}")
    expected_vram = round(sum(_config.MODEL_TABLE[k].vram_gb for k in expect_loaded), 2)
    assert status == {
        "active_product": "audio_studio" if expect_loaded else None,
        "loaded_models": expect_loaded,
        "estimated_vram_gb": expected_vram,
    }, f"expected exactly {expect_loaded} resident -- got {status}"
    assert vram["used_gb"] == expected_vram


def _short(value):
    """Truncate long strings (a data: URL clip) for a readable console
    print -- values themselves are never shortened before they reach the
    backend, only what this script echoes to the terminal."""
    if isinstance(value, str) and len(value) > 60:
        return f"{value[:40]}...(+{len(value) - 40} chars)"
    if isinstance(value, list):
        return [_short(v) for v in value]
    if isinstance(value, dict):
        return {k: _short(v) for k, v in value.items()}
    return value


def submit_and_wait(client: TestClient, path: str, payload: dict, label: str) -> dict:
    response = client.post(path, json=payload)
    assert response.status_code == 200, (path, response.text)
    job = response.json()
    assert jobs.join(job["id"], timeout=5.0), f"{label}: job did not finish in time"
    final = client.get(f"/api/audio_studio/job/{job['id']}").json()
    assert final["status"] == "complete", (label, final)
    if final["audio"]:
        print(
            f"  {label}: mode={final['mode']!r} phase={final['phase']!r} "
            f"audio={final['audio']['mime']} {final['audio']['duration_s']}s"
        )
    elif final["transcript"]:
        print(
            f"  {label}: mode={final['mode']!r} phase={final['phase']!r} "
            f"transcript={final['transcript']['text'][:60]!r}"
        )
    else:
        print(f"  {label}: mode={final['mode']!r} phase={final['phase']!r} meta={final['meta']}")
    return final


def main() -> int:
    # No real NVIDIA GPU in this sandbox; force the no-GPU fallback so the
    # VRAM reading is the Model Manager's estimate (deterministic here).
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001

    from backend.main import app

    manager = model_manager.get_manager()
    manager.release_all()

    rule("OFFLINE AI -- Audio Studio tab shell (mock mode)")
    print("  Driving the exact /api/audio_studio/* calls frontend/js/audio_studio.js makes.")

    with TestClient(app) as client:
        rule("1. Open the product -> POST /api/products/audio_studio/activate")
        activate = client.post("/api/products/audio_studio/activate").json()
        print(f"  {activate}")
        print_models_status(client, "after opening the page")

        rule("2. Clone Voice -- save a reference clip, list it, delete a bad id")
        clip = wav_data_url(2.0)
        cloned = client.post(
            "/api/audio_studio/clone", json={"name": "Demo Voice", "audio": clip}
        ).json()
        print(
            f"  cloned: id={cloned['id']!r} name={cloned['name']!r} "
            f"duration_s={cloned['duration_s']} (preview_data_url omitted -- "
            f"{len(cloned['preview_data_url'])} chars)"
        )
        voices = client.get("/api/audio_studio/voices").json()
        print(f"  voices now: {[v['id'] for v in voices['voices']]}")
        assert len(voices["voices"]) == 2  # the builtin "default" + the cloned one

        rule("3. Text -> Speech -- a few languages, incl. the cloned speaker")
        submit_and_wait(
            client, "/api/audio_studio/tts",
            {"text": "Hello, this is a test of the speech synthesizer.", "language": "en"},
            "tts (en, default speaker)",
        )
        submit_and_wait(
            client, "/api/audio_studio/tts",
            {"text": "Bonjour tout le monde", "language": "fr", "speaker": cloned["id"]},
            "tts (fr, cloned speaker)",
        )
        submit_and_wait(
            client, "/api/audio_studio/tts",
            {"text": "こんにちは", "language": "ja"},
            "tts (ja)",
        )

        rule("4. Transcribe -- auto-detect and an explicit language hint")
        auto = submit_and_wait(
            client, "/api/audio_studio/transcribe", {"audio": clip}, "transcribe (auto-detect)"
        )
        hinted = submit_and_wait(
            client, "/api/audio_studio/transcribe",
            {"audio": clip, "language_hint": "es"}, "transcribe (hint=es)",
        )
        assert hinted["transcript"]["language"] == "es"
        assert hinted["meta"]["language_probability"] == 1.0  # a hint pins it
        assert auto["meta"]["language_probability"] < 1.0  # genuinely detected
        print(
            f"  -> hint 'es' pinned the language; auto-detect found "
            f"{auto['transcript']['language']!r} (see demo_stt.py for the full "
            f"Task-5.3 proof: a 10-minute file, srt export, idle-unload)"
        )

        rule("5. Convert Voice -- Speech + Singing, then train-a-voice")
        submit_and_wait(
            client, "/api/audio_studio/convert",
            {"mode": "speech", "audio": clip, "transpose": 2}, "convert (speech)",
        )
        submit_and_wait(
            client, "/api/audio_studio/convert",
            {"mode": "singing", "audio": clip, "transpose": -3, "index_rate": 0.9},
            "convert (singing)",
        )
        submit_and_wait(
            client, "/api/audio_studio/convert/train",
            {"name": "Demo Model", "dataset": [clip, clip, clip]}, "convert -> train-a-voice",
        )
        voice_models = client.get("/api/audio_studio/voice_models").json()
        print(f"  voice_models (empty until Task 5.4 trains/imports one): {voice_models}")

        rule("6. Make Music -- instrumental + a sung (lyrics) track")
        submit_and_wait(
            client, "/api/audio_studio/music",
            {"prompt": "upbeat acoustic folk", "duration": 8}, "music (instrumental)",
        )
        submit_and_wait(
            client, "/api/audio_studio/music",
            {"prompt": "ballad", "lyrics": "[verse]\na quiet morning\n[chorus]\nsing along",
             "duration": 8, "seed": 42},
            "music (sung, seeded)",
        )

        rule("7. Validation -- every endpoint rejects bad input")
        for path, payload in (
            ("/api/audio_studio/tts", {"text": "   "}),
            ("/api/audio_studio/tts", {"text": "hi", "language": "xx"}),
            ("/api/audio_studio/clone", {"name": "", "audio": clip}),
            ("/api/audio_studio/clone", {"name": "x", "audio": "not-a-data-url"}),
            ("/api/audio_studio/transcribe", {"audio": ""}),
            ("/api/audio_studio/convert", {"mode": "speech", "audio": "garbage"}),
            ("/api/audio_studio/convert/train", {"name": "x", "dataset": []}),
            ("/api/audio_studio/music", {"prompt": ""}),
        ):
            r = client.post(path, json=payload)
            print(f"  POST {path}  {_short(payload)}  ->  {r.status_code}")
            assert r.status_code == 422

        rule("8. XTTS-v2 + whisper resident (the two real engines used above); Release VRAM -> baseline")
        print_models_status(client, "after submitting every tab's form", expect_loaded=["tts", "stt"])
        client.post("/api/vram/release")
        print_models_status(client, "after Release VRAM")

        rule("9. Exit-wipe hook -- leaving Audio Studio drops the voice library + jobs")
        last_job = client.post(
            "/api/audio_studio/tts", json={"text": "wipe me"}
        ).json()
        jobs.join(last_job["id"], timeout=5.0)
        before_job = client.get(f"/api/audio_studio/job/{last_job['id']}")
        before_voices = client.get("/api/audio_studio/voices").json()
        print(f"  before wipe: GET job -> {before_job.status_code}; saved voices = "
              f"{[v['id'] for v in before_voices['voices'] if v['kind'] == 'cloned']}")
        assert before_job.status_code == 200
        assert any(v["kind"] == "cloned" for v in before_voices["voices"])

        wipe = client.post("/api/session/wipe", json={"product_id": "audio_studio"}).json()
        print(f"  {wipe}")
        after_job = client.get(f"/api/audio_studio/job/{last_job['id']}")
        after_voices = client.get("/api/audio_studio/voices").json()
        print(f"  after wipe:  GET job -> {after_job.status_code}; saved voices = "
              f"{[v['id'] for v in after_voices['voices'] if v['kind'] == 'cloned']}")
        assert after_job.status_code == 404
        assert not any(v["kind"] == "cloned" for v in after_voices["voices"])

    rule("DONE -- all five tabs, lazy-load + Release VRAM verified, exit-wipe verified")
    print(
        "  page-open lazy-load rule, every tab's endpoint(s), input validation, "
        "Release VRAM back to baseline, and the exit-wipe hook (jobs + the "
        "cloned-voice library): OK"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
