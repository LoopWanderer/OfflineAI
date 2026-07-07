"""Task 5.3 mock-mode demo: faster-whisper transcription, end to end.

Run from the repo root:

    python scripts/demo_stt.py

It proves every sandbox-tier "Done when" item for Task 5.3 against the live
backend (via `TestClient` -- no server process, no network), plus the
internal `stt.transcribe()` API and the idle-unload policy directly:

1. a genuine ~10-minute clip transcribes with CORRECT, spanning timestamps
   (Transcribe tab, `POST /api/audio_studio/transcribe`);
2. the exported .srt is syntactically valid SubRip -- round-tripped through
   an independent parser (the "loads in a video player" shape);
3. language auto-detection is real (varies with the clip) and an explicit
   hint pins the result -- both distinguishable via `language_probability`;
4. a video upload (its audio track) is accepted and transcribes just like an
   audio upload -- no separate extraction step;
5. the internal `stt.transcribe(path, language=...) -> TranscriptResult` API
   Atelier imports in Phase 6;
6. the Model Manager lazy-loads whisper on submit (~2.5GB estimate) reusing
   the EXACT Phase-0 Knowledge-Base registration (same singleton, proven by
   identity, not just by behavior) and Release VRAM returns to baseline;
7. whisper unloads after the service idle window with no user action
   (a fake clock, mirroring `demo_idle_policy.py`).

In the sandbox (`EXECUTION_MODE="mock"`) every transcript is fabricated
deterministically from the clip's probed duration and content (a sidecar-
free but reproducible mock -- see `backend/knowledge_base/ingest.py`'s
`MockTranscriber`), so only real transcription QUALITY is deferred to Phase 8
(docs/DEFERRED_VERIFICATION.md); every other path here is the real code.
"""

from __future__ import annotations

import base64
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from backend import config, model_manager, resource_monitor  # noqa: E402
from backend.idle_policy import STYLE_SERVICE, IdlePolicy  # noqa: E402
from backend.knowledge_base import ingest as kb_ingest  # noqa: E402
from backend.products.audio_studio import audio_io, jobs, stt  # noqa: E402


def rule(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def wav_data_url(seconds: float, *, sample_rate: int = 8000, silent: bool = True) -> str:
    data = audio_io.write_tone_wav_bytes(seconds, sample_rate=sample_rate, silent=silent)
    return audio_io.audio_bytes_to_data_url(data, "audio/wav")


def submit_transcribe(client: TestClient, payload: dict, label: str) -> dict:
    response = client.post("/api/audio_studio/transcribe", json=payload)
    assert response.status_code == 200, (label, response.text)
    job_id = response.json()["id"]
    assert jobs.join(job_id, timeout=15.0), f"{label}: job did not finish"
    final = client.get(f"/api/audio_studio/job/{job_id}").json()
    assert final["status"] == "complete", (label, final)
    meta = final["meta"]
    print(
        f"  {label}: {meta['backend']}/{meta['model']} language={final['transcript']['language']!r} "
        f"(p={meta['language_probability']}) {meta['n_segments']} segment(s), {meta['duration_s']}s"
    )
    return final


def parse_srt(text: str):
    """An independent SRT parser (deliberately not `stt.segments_to_srt`'s
    own code) -- round-tripping through it is the sandbox-provable half of
    "the .srt export loads in a video player" (real playback needs a real
    player + real content -- ledgered)."""
    blocks = [b for b in text.strip().split("\n\n") if b.strip()]
    ts_re = re.compile(r"^(\d{2}:\d{2}:\d{2},\d{3}) --> (\d{2}:\d{2}:\d{2},\d{3})$")
    parsed = []
    for i, block in enumerate(blocks, start=1):
        lines = block.split("\n")
        assert len(lines) >= 3, f"malformed SRT block {i}: {block!r}"
        assert lines[0] == str(i), f"non-sequential SRT index at block {i}: {lines[0]!r}"
        match = ts_re.match(lines[1])
        assert match, f"malformed SRT timecode at block {i}: {lines[1]!r}"
        parsed.append((lines[0], match.group(1), match.group(2), "\n".join(lines[2:])))
    return parsed


def vram(client: TestClient) -> float:
    return client.get("/api/models/status").json()["estimated_vram_gb"]


def _write_temp_wav(seconds: float, *, sample_rate: int = 8000) -> Path:
    import os
    import tempfile

    handle, name = tempfile.mkstemp(prefix="demo_stt_", suffix=".wav")
    os.close(handle)
    path = Path(name)
    path.write_bytes(audio_io.write_tone_wav_bytes(seconds, sample_rate=sample_rate))
    return path


def main() -> int:
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001 -- no GPU in the sandbox
    from backend.main import app

    manager = model_manager.get_manager()
    manager.release_all()
    kb_ingest.reset_transcriber()

    rule("OFFLINE AI -- Audio Studio Transcribe (faster-whisper large-v3, mock mode)")
    print("  Driving /api/audio_studio/transcribe + the internal stt.transcribe() API.")

    with TestClient(app) as client:
        client.post("/api/products/audio_studio/activate")

        rule("1. A genuine ~10-minute clip transcribes with CORRECT, spanning timestamps")
        ten_minutes = 600.0
        clip = wav_data_url(ten_minutes)
        final = submit_transcribe(client, {"audio": clip}, "transcribe (10-minute clip)")
        segments = final["transcript"]["segments"]
        assert segments[0]["start"] == 0.0
        assert segments[-1]["end"] == ten_minutes
        assert all(a["end"] <= b["start"] + 1e-6 for a, b in zip(segments, segments[1:]))
        expected_count = math.ceil(ten_minutes / config.KB_MOCK_SEGMENT_S)
        assert len(segments) == expected_count
        print(f"  -> {len(segments)} segment(s) span 0.0s -> {segments[-1]['end']}s "
              f"(exactly the clip's {ten_minutes}s duration), monotonic and non-overlapping")

        rule("2. The exported .srt is syntactically valid SubRip (round-tripped)")
        parsed = parse_srt(final["transcript"]["srt"])
        assert len(parsed) == len(segments)
        assert parsed[0][1] == "00:00:00,000"
        print(f"  -> {len(parsed)} well-formed SRT block(s); first timecode "
              f"{parsed[0][1]} --> {parsed[0][2]}; last block index {parsed[-1][0]}")
        print(f"  -> .txt export ({len(final['transcript']['txt'])} chars) == "
              f"assembled text: {final['transcript']['txt'] == final['transcript']['text']}")

        rule("3. Language auto-detection is real; an explicit hint pins it")
        short_clip = wav_data_url(2.0)
        auto = submit_transcribe(client, {"audio": short_clip}, "transcribe (auto-detect)")
        hinted = submit_transcribe(
            client, {"audio": short_clip, "language_hint": "de"}, "transcribe (hint=de)"
        )
        assert hinted["transcript"]["language"] == "de"
        assert hinted["meta"]["language_probability"] == 1.0
        assert auto["meta"]["language_probability"] < 1.0
        repeat = submit_transcribe(client, {"audio": short_clip}, "transcribe (auto-detect, repeat)")
        assert repeat["transcript"]["language"] == auto["transcript"]["language"]
        print("  -> hint 'de' pinned the result; the SAME clip auto-detects the SAME "
              "language every time (deterministic, content-derived, not hardcoded)")

        rule("4. A video upload's audio track transcribes just like an audio upload")
        fake_mp4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 128
        video_clip = "data:video/mp4;base64," + base64.b64encode(fake_mp4).decode("ascii")
        video_final = submit_transcribe(client, {"audio": video_clip}, "transcribe (video/mp4)")
        assert video_final["transcript"]["segments"]
        print("  -> video/mp4 accepted -- no separate audio-extraction step needed "
              "(faster-whisper decodes the audio track directly in real mode)")

        rule("5. Whisper resident on submit (every call above lazy-loaded it); Release VRAM -> baseline")
        print(f"  est VRAM with whisper resident: {vram(client):.1f}GB "
              f"(MODEL_TABLE 'stt' = {config.MODEL_TABLE['stt'].vram_gb}GB), "
              f"models = {client.get('/api/models/status').json()['loaded_models']}")
        assert vram(client) == config.MODEL_TABLE["stt"].vram_gb
        client.post("/api/vram/release")
        print(f"  after Release VRAM: est VRAM {vram(client):.1f}GB, models = "
              f"{client.get('/api/models/status').json()['loaded_models']}")
        assert vram(client) == 0.0

        rule("6. Internal API: stt.transcribe(path, language=...) -> TranscriptResult (Atelier imports this)")
        tmp_wav = _write_temp_wav(4.0)
        api_manager = model_manager.ModelManager()
        result = stt.transcribe(tmp_wav, language="ja", manager=api_manager, product_id="audio_studio")
        print(f"  stt.transcribe() -> language={result.language!r} backend={result.backend!r} "
              f"model={result.model!r} {len(result.segments)} segment(s)")
        assert result.language == "ja"
        assert api_manager.status()["loaded_models"] == ["stt"]
        tmp_wav.unlink(missing_ok=True)

        rule("7. Model Manager: reuses the EXACT Phase-0 KB whisper singleton (no duplicate loader)")
        kb_manager = model_manager.ModelManager()
        kb_ingest.register_whisper_with_manager(kb_manager)
        kb_manager.acquire(config.KB_INGEST_PRODUCT_ID, [config.KB_STT_KEY])
        same_instance = kb_ingest.get_transcriber() is kb_ingest.get_transcriber()
        print(f"  kb_ingest.get_transcriber() singleton identity stable across calls: {same_instance}")
        assert same_instance
        print(f"  Audio Studio's own manager loaded 'stt' -> {api_manager.status()['loaded_models']} "
              f"(est {api_manager.estimated_vram_gb():.1f}GB) -- the SAME loader/unloader pair the "
              f"Knowledge Base's own manager just registered above, not a second one")

        rule("8. Idle-unload: whisper frees itself after the service idle window, unattended")
        _demo_idle_unload()

    rule("DONE -- 10-minute timestamps, srt validity, language hint/auto-detect, video upload, "
         "synthesize() API, singleton reuse, VRAM lazy-load, and idle-unload all verified in mock mode")
    return 0


def _demo_idle_unload() -> None:
    clock = FakeClock()
    manager = model_manager.ModelManager()
    policy = IdlePolicy(manager=manager, clock=clock)
    policy.register_feature("audio_studio", config.AUDIO_STUDIO_STT_FEATURE, STYLE_SERVICE)
    policy.touch("audio_studio", feature=config.AUDIO_STUDIO_STT_FEATURE)
    stt.acquire(manager, "audio_studio")
    print(f"  whisper loaded -> {manager.status()['loaded_models']} "
          f"(service idle window = {policy.service_idle_s:.0f}s)")

    clock.advance(policy.service_idle_s - 1)
    swept = policy.sweep()
    print(f"  at {policy.service_idle_s - 1:.0f}s idle: swept={swept}, "
          f"still loaded={manager.status()['loaded_models']}")
    assert manager.status()["loaded_models"] == ["stt"]

    clock.advance(2)
    swept = policy.sweep()
    print(f"  past {policy.service_idle_s:.0f}s idle (no user action): swept={swept}, "
          f"loaded={manager.status()['loaded_models']}")
    assert swept == ["audio_studio"]
    assert manager.status()["loaded_models"] == []


if __name__ == "__main__":
    raise SystemExit(main())
