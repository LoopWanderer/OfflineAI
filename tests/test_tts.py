"""Tests for the XTTS-v2 TTS + voice-cloning engine (Task 5.2).

`backend/products/audio_studio/tts.py` -- the single voice engine and the
`synthesize(text, lang, voice) -> Path` internal API Atelier imports in Phase
6. Exercised in the sandbox (`EXECUTION_MODE="mock"`), so these prove the
CONTRACT + plumbing end to end: sentence chunking + concatenation, all 7
languages, built-in vs cloned voices (the reference clip flowing through), the
Model-Manager lazy-load + the one-at-a-time XTTS<->Higgs swap, and the
documented `synthesize()` API. Real XTTS/Higgs audio QUALITY is deferred to
Phase 8 (docs/DEFERRED_VERIFICATION.md) -- the mock writes a valid WAV whose
pitch is keyed on language/voice/engine so the wiring is fully testable here.
"""

from __future__ import annotations

import io
import json
import wave
from pathlib import Path

import pytest

from backend import config, model_manager
from backend.products.audio_studio import audio_io, tts


@pytest.fixture(autouse=True)
def _fresh_tts(monkeypatch):
    """Drop the cached synthesizer singletons before/after each test and keep
    Higgs OFF by default so a test opts in explicitly."""
    monkeypatch.setattr(config, "AUDIO_STUDIO_HIGGS_ENABLED", False)
    tts.reset_synthesizers()
    yield
    tts.reset_synthesizers()


def _wav_info(path: Path):
    with wave.open(str(path), "rb") as w:
        return w.getnchannels(), w.getframerate(), w.getnframes(), w.readframes(min(80, w.getnframes()))


def _ref_clip(tmp_path: Path, *, freq: float = 123.0) -> Path:
    ref = tmp_path / "ref.wav"
    ref.write_bytes(audio_io.write_tone_wav_bytes(6.0, freq_hz=freq, sample_rate=8000))
    return ref


# ---------------------------------------------------------------------------
# Sentence chunking (pure Python -- runs for real in the sandbox)
# ---------------------------------------------------------------------------


def test_split_sentences_latin_and_newlines():
    text = "First sentence. Second one! Third?\nA new paragraph line."
    assert tts.split_sentences(text) == [
        "First sentence.",
        "Second one!",
        "Third?",
        "A new paragraph line.",
    ]


def test_split_sentences_cjk_punctuation():
    assert tts.split_sentences("こんにちは。世界です！元気ですか？") == [
        "こんにちは。",
        "世界です！",
        "元気ですか？",
    ]


def test_chunk_text_groups_sentences_within_budget():
    text = "One two three. Four five six. Seven eight nine."
    chunks = tts.chunk_text(text, max_chars=20)
    assert len(chunks) == 3
    assert all(len(c) <= 20 for c in chunks)


def test_chunk_text_hard_wraps_an_over_long_sentence():
    # No sentence punctuation and longer than the budget -> hard-wrapped.
    chunks = tts.chunk_text("alpha beta gamma delta epsilon zeta", max_chars=12)
    assert len(chunks) > 1
    assert all(len(c) <= 12 for c in chunks)


def test_chunk_text_hard_slices_a_spaceless_run():
    # A single token (e.g. CJK with no spaces) longer than the budget is sliced.
    chunks = tts.chunk_text("あ" * 25, max_chars=6)
    assert len(chunks) == 5
    assert all(len(c) <= 6 for c in chunks)


def test_chunk_text_empty_is_empty():
    assert tts.chunk_text("   \n  ") == []


# ---------------------------------------------------------------------------
# Mock synthesis -- all 7 languages, valid WAV at the XTTS rate
# ---------------------------------------------------------------------------


def test_all_seven_languages_synthesize_to_distinct_wavs(tmp_path):
    firsts = {}
    for lang in config.AUDIO_STUDIO_LANGUAGES:
        result = tts.render("xtts", "hello world", lang, out_path=tmp_path / f"{lang}.wav")
        assert result.wav_path.exists()
        assert result.language == lang
        assert result.engine == "xtts" and result.backend == "mock"
        channels, rate, frames, head = _wav_info(result.wav_path)
        assert channels == 1
        assert rate == config.AUDIO_STUDIO_TTS_SAMPLE_RATE
        assert frames > 0
        firsts[lang] = head
    # Each language is voiced at a distinct pitch -> distinct audio.
    assert len(set(firsts.values())) == len(config.AUDIO_STUDIO_LANGUAGES)


def test_unsupported_language_rejected(tmp_path):
    with pytest.raises(tts.UnsupportedLanguageError):
        tts.render("xtts", "hi", "xx", out_path=tmp_path / "x.wav")


def test_unknown_engine_rejected(tmp_path):
    with pytest.raises(tts.UnknownEngineError):
        tts.render("banjo", "hi", "en", out_path=tmp_path / "x.wav")


def test_sidecar_records_language_and_voice(tmp_path):
    result = tts.render("xtts", "hello", "de", out_path=tmp_path / "s.wav")
    sidecar = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))
    assert sidecar["language"] == "de"
    assert sidecar["engine"] == "xtts"
    assert sidecar["backend"] == "mock"
    assert sidecar["n_chunks"] == result.n_chunks


# ---------------------------------------------------------------------------
# Cloning -- the reference clip flows through and changes the output
# ---------------------------------------------------------------------------


def test_cloned_voice_differs_from_builtin(tmp_path):
    ref = _ref_clip(tmp_path)
    builtin = tts.render("xtts", "same words", "en", out_path=tmp_path / "b.wav")
    cloned = tts.render(
        "xtts", "same words", "en",
        speaker_wav=ref, speaker_label="Ref", cloned=True, out_path=tmp_path / "c.wav",
    )
    assert cloned.cloned is True and builtin.cloned is False
    assert cloned.speaker_label == "Ref"
    assert _wav_info(builtin.wav_path)[3] != _wav_info(cloned.wav_path)[3]


def test_different_references_produce_different_voices(tmp_path):
    # two distinct reference clips -> two distinct voice signatures
    ref1 = tmp_path / "r1.wav"; ref1.write_bytes(audio_io.write_tone_wav_bytes(6.0, freq_hz=110, sample_rate=8000))
    ref2 = tmp_path / "r2.wav"; ref2.write_bytes(audio_io.write_tone_wav_bytes(6.0, freq_hz=220, sample_rate=8000))
    o1 = tts.render("xtts", "hi", "en", speaker_wav=ref1, cloned=True, out_path=tmp_path / "o1.wav")
    o2 = tts.render("xtts", "hi", "en", speaker_wav=ref2, cloned=True, out_path=tmp_path / "o2.wav")
    assert _wav_info(o1.wav_path)[3] != _wav_info(o2.wav_path)[3]


# ---------------------------------------------------------------------------
# Chunking + concatenation produce one longer clip
# ---------------------------------------------------------------------------


def test_long_text_produces_more_chunks_and_a_longer_clip(tmp_path):
    short = tts.render("xtts", "Hello there.", "en", out_path=tmp_path / "s.wav")
    # Well over the default chunk budget so it splits at sentence boundaries.
    long_text = " ".join(f"This is sentence number {i}." for i in range(30))
    long = tts.render("xtts", long_text, "en", out_path=tmp_path / "l.wav")
    assert short.n_chunks == 1
    assert long.n_chunks > 1
    assert long.duration_s > short.duration_s
    # The concatenation is one valid WAV.
    assert _wav_info(long.wav_path)[0] == 1


# ---------------------------------------------------------------------------
# Model Manager registration + the one-at-a-time engine swap
# ---------------------------------------------------------------------------


def test_register_and_acquire_loads_xtts():
    manager = model_manager.ModelManager()
    tts.register_with_manager(manager)
    status = tts.acquire_engine(manager, "xtts", "audio_studio")
    assert status["loaded_models"] == ["tts"]
    assert status["estimated_vram_gb"] == config.MODEL_TABLE["tts"].vram_gb


def test_higgs_unavailable_when_flag_off():
    assert tts.higgs_available() is False
    manager = model_manager.ModelManager()
    with pytest.raises(tts.HiggsUnavailableError):
        tts.acquire_engine(manager, "higgs", "audio_studio")


def test_engine_swap_unloads_xtts_before_loading_higgs(monkeypatch):
    monkeypatch.setattr(config, "AUDIO_STUDIO_HIGGS_ENABLED", True)
    assert tts.higgs_available() is True  # mock mode: flag on => available
    manager = model_manager.ModelManager()

    tts.acquire_engine(manager, "xtts", "audio_studio")
    assert manager.status()["loaded_models"] == ["tts"]

    # Switching to Higgs must SWAP -- XTTS unloaded first (never co-resident).
    tts.acquire_engine(manager, "higgs", "audio_studio")
    assert manager.status()["loaded_models"] == ["tts_emotional"]
    assert manager.estimated_vram_gb() == config.MODEL_TABLE["tts_emotional"].vram_gb

    # ...and back the other way.
    tts.acquire_engine(manager, "xtts", "audio_studio")
    assert manager.status()["loaded_models"] == ["tts"]


def test_higgs_engine_synthesizes_with_a_distinct_voice(tmp_path):
    x = tts.render("xtts", "hello", "en", out_path=tmp_path / "x.wav")
    h = tts.render("higgs", "hello", "en", out_path=tmp_path / "h.wav")
    assert h.engine == "higgs" and h.backend == "mock"
    # The two engines voice the same text differently in the mock.
    assert _wav_info(x.wav_path)[3] != _wav_info(h.wav_path)[3]


# ---------------------------------------------------------------------------
# The documented internal API: synthesize(text, lang, voice) -> Path
# ---------------------------------------------------------------------------


def test_synthesize_returns_a_path_to_a_decodable_wav(tmp_path):
    manager = model_manager.ModelManager()
    out = tmp_path / "api.wav"
    path = tts.synthesize("A quick test.", "en", out_path=out, manager=manager)
    assert Path(path) == out and out.exists()
    channels, rate, frames, _ = _wav_info(out)
    assert channels == 1 and rate == config.AUDIO_STUDIO_TTS_SAMPLE_RATE and frames > 0
    # It acquired XTTS through the Model Manager.
    assert manager.status()["loaded_models"] == ["tts"]


def test_synthesize_with_a_reference_path_is_a_cloned_voice(tmp_path):
    manager = model_manager.ModelManager()
    ref = _ref_clip(tmp_path)
    default_out = tts.synthesize("hi", "en", None, out_path=tmp_path / "d.wav", manager=manager)
    cloned_out = tts.synthesize("hi", "en", ref, out_path=tmp_path / "c.wav", manager=manager)
    assert _wav_info(Path(default_out))[3] != _wav_info(Path(cloned_out))[3]


def test_synthesize_creates_a_temp_file_when_no_out_path(tmp_path):
    manager = model_manager.ModelManager()
    path = tts.synthesize("hello", "es", manager=manager)
    try:
        assert Path(path).exists()
        assert _wav_info(Path(path))[2] > 0
    finally:
        Path(path).unlink(missing_ok=True)


def test_synthesize_rejects_unsupported_language():
    manager = model_manager.ModelManager()
    with pytest.raises(tts.UnsupportedLanguageError):
        tts.synthesize("hi", "xx", manager=manager)
