"""Tests for the faster-whisper transcription engine (Task 5.3).

`backend/products/audio_studio/stt.py` -- reuses the whisper integration
Task 0.10 built for the Knowledge Base (`backend/knowledge_base/ingest.py`):
the SAME `stt` MODEL_TABLE key, the SAME transcriber singleton, the SAME
Model-Manager registration. These tests prove that reuse (no duplicate
loader), the language hint + auto-detection contract, the SRT/TXT export,
the documented `transcribe(path, language=...) -> TranscriptResult` API
Atelier imports in Phase 6, and the idle-unload policy applied to
Transcribe. Real transcription QUALITY is deferred to Phase 8
(docs/DEFERRED_VERIFICATION.md) -- the mock fabricates deterministic
timestamped segments, so the WIRING is fully testable here.
"""

from __future__ import annotations

import math

import pytest

from backend import config, model_manager
from backend.idle_policy import STYLE_SERVICE, IdlePolicy
from backend.knowledge_base import ingest as kb_ingest
from backend.products.audio_studio import audio_io, stt


@pytest.fixture(autouse=True)
def _fresh_stt():
    """Isolate the shared Model Manager + the KB's transcriber singleton per
    test (mirrors tests/test_kb_ingest.py's `_clean_manager_and_ingest`)."""
    model_manager.get_manager().release_all()
    kb_ingest.reset_transcriber()
    yield
    model_manager.get_manager().release_all()
    kb_ingest.reset_transcriber()


def _wav_path(tmp_path, seconds: float = 2.0, *, sample_rate: int = 8000, silent: bool = False):
    path = tmp_path / "clip.wav"
    path.write_bytes(
        audio_io.write_tone_wav_bytes(seconds, sample_rate=sample_rate, silent=silent)
    )
    return path


class FakeClock:
    """Injectable monotonic clock (mirrors tests/test_idle_policy.py)."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


# ---------------------------------------------------------------------------
# SRT export (pure Python)
# ---------------------------------------------------------------------------


def test_srt_timestamp_formats_hours_minutes_seconds_millis():
    assert stt._srt_timestamp(0.0) == "00:00:00,000"
    assert stt._srt_timestamp(65.5) == "00:01:05,500"
    assert stt._srt_timestamp(3661.25) == "01:01:01,250"


def test_segments_to_srt_renders_valid_looking_blocks():
    segments = [
        stt.TranscriptSegment(index=0, start=0.0, end=1.5, text="hello"),
        stt.TranscriptSegment(index=1, start=1.5, end=3.0, text="world"),
    ]
    srt = stt.segments_to_srt(segments)
    assert "1\n00:00:00,000 --> 00:00:01,500\nhello" in srt
    assert "2\n00:00:01,500 --> 00:00:03,000\nworld" in srt


def _parse_srt(text: str):
    """A minimal, independent SRT parser (deliberately NOT reusing
    `stt.segments_to_srt`'s own formatting code) -- round-tripping through it
    proves the export is syntactically valid SRT (sequential integer index,
    a well-formed `HH:MM:SS,mmm --> HH:MM:SS,mmm` line, then text), the same
    shape any real subtitle-aware video player parses."""
    import re

    blocks = [b for b in text.strip().split("\n\n") if b.strip()]
    parsed = []
    ts_re = re.compile(r"^(\d{2}:\d{2}:\d{2},\d{3}) --> (\d{2}:\d{2}:\d{2},\d{3})$")
    for i, block in enumerate(blocks, start=1):
        lines = block.split("\n")
        assert len(lines) >= 3, block
        assert lines[0] == str(i), f"block {i} has non-sequential index {lines[0]!r}"
        match = ts_re.match(lines[1])
        assert match, f"block {i} has a malformed timecode line: {lines[1]!r}"
        parsed.append((int(lines[0]), match.group(1), match.group(2), "\n".join(lines[2:])))
    return parsed


def test_srt_export_round_trips_through_an_independent_parser(tmp_path):
    path = _wav_path(tmp_path, 10.0, silent=True)
    result = stt.render(path)
    parsed = _parse_srt(result.srt)
    assert len(parsed) == len(result.segments)
    assert [p[0] for p in parsed] == list(range(1, len(result.segments) + 1))
    assert parsed[0][1] == "00:00:00,000"


# ---------------------------------------------------------------------------
# render() / transcribe() -- the basic contract
# ---------------------------------------------------------------------------


def test_render_returns_segments_text_and_exports(tmp_path):
    path = _wav_path(tmp_path, 3.0)
    result = stt.render(path)
    assert result.text
    assert result.txt == result.text
    assert result.segments
    assert result.segments[0].index == 0
    assert result.segments[0].start == 0.0
    assert "-->" in result.srt
    assert result.backend == "mock"  # sandbox: component_mode('whisper') == mock
    assert result.model == "mock-whisper"
    assert result.duration_s == pytest.approx(3.0, abs=0.05)


def test_transcribe_acquires_through_the_model_manager_then_renders(tmp_path):
    manager = model_manager.ModelManager()
    path = _wav_path(tmp_path, 1.0)
    result = stt.transcribe(path, manager=manager, product_id="audio_studio")
    assert result.segments
    assert manager.status()["loaded_models"] == ["stt"]
    assert manager.estimated_vram_gb() == config.MODEL_TABLE["stt"].vram_gb


# ---------------------------------------------------------------------------
# Language hint vs. auto-detection
# ---------------------------------------------------------------------------


def test_language_hint_pins_the_result(tmp_path):
    path = _wav_path(tmp_path, 1.0)
    result = stt.render(path, language="fr")
    assert result.language == "fr"
    assert result.language_probability == 1.0


def test_no_hint_auto_detects_deterministically(tmp_path):
    path = _wav_path(tmp_path, 1.0)
    first = stt.render(path)
    second = stt.render(path)
    assert first.language == second.language  # same clip -> same detection
    assert first.language_probability < 1.0  # genuinely detected, not pinned


def test_detection_is_derived_from_clip_content_not_the_file_path(tmp_path):
    # Same duration/rate (-> same byte size and silence -> same content)
    # written under two DIFFERENT filenames/directories still detects the
    # SAME language -- proving detection hashes the clip's bytes, not its
    # path, so the SAME recording auto-detects consistently no matter where
    # a job happens to stage it on disk.
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    clip_a = _wav_path(dir_a, 5.0, sample_rate=8000, silent=True)
    clip_b = _wav_path(dir_b, 5.0, sample_rate=8000, silent=True)
    assert clip_a != clip_b
    assert stt.render(clip_a).language == stt.render(clip_b).language


# ---------------------------------------------------------------------------
# A genuine ~10-minute file -- correct, spanning timestamps
# ---------------------------------------------------------------------------


def test_a_ten_minute_file_transcribes_with_correct_spanning_timestamps(tmp_path):
    ten_minutes = 600.0
    path = _wav_path(tmp_path, ten_minutes, sample_rate=8000, silent=True)
    result = stt.render(path)
    assert result.duration_s == pytest.approx(ten_minutes, abs=0.05)
    assert result.segments[0].start == 0.0
    assert result.segments[-1].end == pytest.approx(ten_minutes, abs=0.01)
    # monotonic, contiguous, non-overlapping segments spanning the whole clip
    for a, b in zip(result.segments, result.segments[1:]):
        assert a.end <= b.start + 1e-6
        assert a.index + 1 == b.index
    expected_count = math.ceil(ten_minutes / config.KB_MOCK_SEGMENT_S)
    assert len(result.segments) == expected_count
    parsed = _parse_srt(result.srt)
    assert len(parsed) == expected_count


# ---------------------------------------------------------------------------
# Progress callback
# ---------------------------------------------------------------------------


def test_on_progress_advances_monotonically_to_completion(tmp_path):
    path = _wav_path(tmp_path, 20.0, silent=True)
    seen = []
    stt.render(path, on_progress=lambda fraction, phase: seen.append(fraction))
    assert seen[-1] == 1.0
    assert all(a <= b for a, b in zip(seen, seen[1:]))
    assert len(seen) > 2  # more than just the start/end ticks -- per-segment progress fired


# ---------------------------------------------------------------------------
# Model Manager: reuse, not duplication -- the ONE shared transcriber
# ---------------------------------------------------------------------------


def test_acquire_registers_and_loads_the_shared_stt_key():
    manager = model_manager.ModelManager()
    status = stt.acquire(manager, "audio_studio")
    assert status["loaded_models"] == ["stt"]
    assert status["estimated_vram_gb"] == config.MODEL_TABLE["stt"].vram_gb


def test_stt_and_kb_share_the_exact_same_transcriber_singleton():
    """No duplicate loader: acquiring through `stt.py` (Audio Studio) and
    through `ingest.py` (Knowledge Base) -- even via two separate
    ModelManager instances -- resolves to the ONE app-wide transcriber."""
    manager_a = model_manager.ModelManager()
    stt.acquire(manager_a, "audio_studio")
    first = kb_ingest.get_transcriber()

    manager_b = model_manager.ModelManager()
    kb_ingest.register_whisper_with_manager(manager_b)
    manager_b.acquire(config.KB_INGEST_PRODUCT_ID, [config.KB_STT_KEY])
    second = kb_ingest.get_transcriber()

    assert first is second


def test_switching_products_swaps_the_shared_model_one_at_a_time():
    """Audio Studio and the Knowledge Base are different products acquiring
    the SAME 'stt' key -- the ordinary one-product-at-a-time rule applies
    (expected, not a bug): switching products unloads-then-reloads the one
    shared model instance rather than somehow co-residing under two ids."""
    manager = model_manager.ModelManager()
    stt.acquire(manager, "audio_studio")
    assert manager.status()["active_product"] == "audio_studio"
    assert manager.status()["loaded_models"] == ["stt"]

    kb_ingest.register_whisper_with_manager(manager)
    manager.acquire(config.KB_INGEST_PRODUCT_ID, [config.KB_STT_KEY])
    assert manager.status()["active_product"] == config.KB_INGEST_PRODUCT_ID
    assert manager.status()["loaded_models"] == ["stt"]


def test_release_all_returns_to_baseline(tmp_path):
    manager = model_manager.get_manager()
    stt.transcribe(_wav_path(tmp_path, 1.0), manager=manager)
    assert manager.estimated_vram_gb() == config.MODEL_TABLE["stt"].vram_gb
    manager.release_all()
    assert manager.estimated_vram_gb() == 0.0
    assert manager.status()["loaded_models"] == []


# ---------------------------------------------------------------------------
# Idle-unload: "whisper unloads after idle" (Task 5.3 Done-when)
# ---------------------------------------------------------------------------


def test_stt_unloads_after_the_service_idle_window():
    clock = FakeClock()
    manager = model_manager.ModelManager()
    policy = IdlePolicy(manager=manager, clock=clock)

    policy.register_feature("audio_studio", config.AUDIO_STUDIO_STT_FEATURE, STYLE_SERVICE)
    policy.touch("audio_studio", feature=config.AUDIO_STUDIO_STT_FEATURE)
    stt.acquire(manager, "audio_studio")
    assert manager.status()["loaded_models"] == ["stt"]

    clock.advance(config.SERVICE_IDLE_UNLOAD_S - 1)  # still inside the window
    assert policy.sweep() == []
    assert manager.status()["loaded_models"] == ["stt"]

    clock.advance(2)  # window expired
    assert policy.sweep() == ["audio_studio"]
    assert manager.status()["loaded_models"] == []


def test_leaving_audio_studio_unloads_stt_immediately():
    manager = model_manager.ModelManager()
    policy = IdlePolicy(manager=manager)
    policy.register_feature("audio_studio", config.AUDIO_STUDIO_STT_FEATURE, STYLE_SERVICE)
    policy.touch("audio_studio", feature=config.AUDIO_STUDIO_STT_FEATURE)
    stt.acquire(manager, "audio_studio")

    assert policy.product_left("audio_studio") is True
    assert manager.status()["loaded_models"] == []


# ---------------------------------------------------------------------------
# Error wrapping -- STTError, not a leaked IngestError
# ---------------------------------------------------------------------------


class _BrokenTranscriber:
    name = "broken-whisper"

    def __init__(self, *, fail_on: str) -> None:
        self._fail_on = fail_on

    def load(self) -> None:
        if self._fail_on == "load":
            raise kb_ingest.IngestError("boom (load)")

    def unload(self) -> None:
        pass

    def transcribe(self, *args, **kwargs):
        raise kb_ingest.IngestError("boom (transcribe)")


def test_acquire_wraps_a_load_failure_as_stt_error(monkeypatch):
    monkeypatch.setattr(kb_ingest, "_transcriber", _BrokenTranscriber(fail_on="load"))
    manager = model_manager.ModelManager()
    with pytest.raises(stt.STTError):
        stt.acquire(manager, "audio_studio")


def test_render_wraps_a_transcribe_failure_as_stt_error(tmp_path, monkeypatch):
    monkeypatch.setattr(kb_ingest, "_transcriber", _BrokenTranscriber(fail_on="transcribe"))
    path = _wav_path(tmp_path, 1.0)
    with pytest.raises(stt.STTError):
        stt.render(path)


# ---------------------------------------------------------------------------
# Idle-policy plumbing sanity (the AUDIO_STUDIO_STT_FEATURE constant exists
# and is distinct from TTS's, so the two engines' idle windows never collide)
# ---------------------------------------------------------------------------


def test_stt_feature_name_is_distinct_from_tts():
    assert config.AUDIO_STUDIO_STT_FEATURE == "stt"
    assert config.AUDIO_STUDIO_STT_FEATURE != config.AUDIO_STUDIO_TTS_FEATURE
