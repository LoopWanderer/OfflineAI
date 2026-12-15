"""Tests for the ACE-Step music engine (Task 5.5).

`backend/products/audio_studio/music.py` -- the ACE-Step wrapper behind Make
Music and the `music.generate()` internal API Atelier imports in Phase 6, plus
the pure-stdlib mix DSP in `audio_io.py`. Exercised in the sandbox
(`EXECUTION_MODE="mock"`), so these prove the CONTRACT + plumbing end to end:
the three headline flows (instrumental, sung-with-lyrics, the vocal mix), the
iterative ops (retake = a fresh seed; repaint changes ONLY its range; extend
lengthens), the Model-Manager lazy-load, and the documented `generate()` API.
Real ACE-Step audio QUALITY (and decoding a compressed recorded vocal) is
deferred to Phase 8 (docs/DEFERRED_VERIFICATION.md) -- the mock writes a valid
WAV whose pitch is keyed on prompt/lyrics/seed/op so the wiring is testable
here.
"""

from __future__ import annotations

import struct
import sys
import wave
from pathlib import Path

import pytest

from backend import config, model_manager
from backend.products.audio_studio import audio_io, music


@pytest.fixture(autouse=True)
def _fresh_music():
    """Drop the cached generator singleton + release the Model Manager
    before/after each test so mode flips + acquisitions don't leak."""
    manager = model_manager.get_manager()
    manager.release_all()
    music.reset_generator()
    yield
    music.reset_generator()
    manager.release_all()


def _wav_bytes(seconds: float, *, freq: float = 220.0, sample_rate: int = 8000) -> bytes:
    return audio_io.write_tone_wav_bytes(seconds, freq_hz=freq, sample_rate=sample_rate)


def _wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()


def _tone_hz(path: Path) -> float:
    """Zero-crossing pitch estimate of a mono WAV (the mock's tone frequency)."""
    with wave.open(str(path), "rb") as w:
        rate = w.getframerate()
        frames = w.readframes(w.getnframes())
    samples = struct.unpack("<%dh" % (len(frames) // 2), frames)
    crossings = sum(1 for i in range(1, len(samples)) if samples[i - 1] < 0 <= samples[i])
    seconds = len(samples) / rate
    return crossings / seconds if seconds else 0.0


# ---------------------------------------------------------------------------
# Lyrics + duration + seed helpers (pure Python -- run for real in the sandbox)
# ---------------------------------------------------------------------------


def test_has_lyrics():
    assert music.has_lyrics("[verse]\nhello") is True
    assert music.has_lyrics("   ") is False
    assert music.has_lyrics(None) is False


def test_structure_tags_extracts_distinct_ordered_tags():
    lyrics = "[Intro]\n[verse]\nhi\n[chorus]\nla\n[verse]\nagain"
    assert music.structure_tags(lyrics) == ["[intro]", "[verse]", "[chorus]"]
    assert music.structure_tags("no tags here") == []


def test_clamp_duration():
    assert music.clamp_duration(0) == config.AUDIO_STUDIO_MUSIC_MIN_DURATION_S
    assert music.clamp_duration(1e9) == config.AUDIO_STUDIO_MUSIC_MAX_DURATION_S
    assert music.clamp_duration(30) == 30


def test_resolve_seed():
    assert music.resolve_seed(42) == 42
    a, b = music.resolve_seed(None), music.resolve_seed(None)
    assert isinstance(a, int) and isinstance(b, int)
    # a random seed is (almost surely) not the same twice -- and always in range
    assert 0 <= a <= 2_147_483_647


# ---------------------------------------------------------------------------
# The mix DSP (audio_io -- pure stdlib, runs REAL in the sandbox)
# ---------------------------------------------------------------------------


def test_mix_wav_over_bed_resamples_and_keeps_bed_rate():
    bed = audio_io.pcm16_to_wav_bytes(audio_io.tone_pcm16(2.0, freq_hz=200, sample_rate=22050), 22050)
    vocal = _wav_bytes(1.0, freq=440, sample_rate=8000)  # a different rate
    mixed, rate, duration = audio_io.mix_wav_over_bed(bed, vocal, offset_s=0.5, target_dbfs=-18)
    assert rate == 22050                       # keeps the bed's rate
    assert duration == pytest.approx(2.0, abs=0.02)


def test_mix_lengthens_when_the_vocal_runs_past_the_bed():
    bed = audio_io.pcm16_to_wav_bytes(audio_io.tone_pcm16(2.0, sample_rate=8000), 8000)
    vocal = _wav_bytes(2.0, sample_rate=8000)
    _mixed, _rate, duration = audio_io.mix_wav_over_bed(bed, vocal, offset_s=1.5)
    assert duration == pytest.approx(3.5, abs=0.02)  # 1.5 offset + 2.0 vocal


def test_pcm16_normalize_leaves_silence_untouched():
    silence = b"\x00\x00" * 1000
    out, gain = audio_io.pcm16_normalize(silence, -18.0)
    assert out == silence and gain == 0.0


def test_splice_pcm16_replaces_only_the_range():
    frames = audio_io.tone_pcm16(1.0, freq_hz=200, sample_rate=8000)
    patch = b"\x00\x00" * 2000  # 0.25s of silence
    out = audio_io.splice_pcm16(frames, 8000, start_s=0.25, end_s=0.5, insert=patch)
    assert len(out) == len(frames)                         # duration preserved
    assert out[: 2000 * 2] == frames[: 2000 * 2]           # before unchanged
    assert out[4000 * 2 :] == frames[4000 * 2 :]           # after unchanged
    assert out[2000 * 2 : 4000 * 2] == patch               # range replaced


# ---------------------------------------------------------------------------
# The generator contract (mock backend)
# ---------------------------------------------------------------------------


def test_generate_instrumental(tmp_path):
    request = music.MusicRequest(op="generate", prompt="upbeat folk", duration_s=6, seed=1)
    result = music.render(request, out_path=tmp_path / "inst.wav")
    assert result.backend == "mock"
    assert result.has_lyrics is False and result.instrumental is True
    assert result.structure_tags == []
    assert _wav_duration(result.wav_path) == pytest.approx(6.0, abs=0.01)


def test_generate_sung_differs_from_instrumental(tmp_path):
    inst = music.render(
        music.MusicRequest(op="generate", prompt="ballad", duration_s=6, seed=1),
        out_path=tmp_path / "i.wav",
    )
    sung = music.render(
        music.MusicRequest(op="generate", prompt="ballad", lyrics="[verse]\nhi\n[chorus]\nla", duration_s=6, seed=1),
        out_path=tmp_path / "s.wav",
    )
    assert sung.has_lyrics is True
    assert sung.structure_tags == ["[verse]", "[chorus]"]
    # a sung track sits at a different pitch than its instrumental (audible)
    assert round(_tone_hz(sung.wav_path)) != round(_tone_hz(inst.wav_path))


def test_generation_is_deterministic_for_the_same_seed(tmp_path):
    kw = dict(op="generate", prompt="song", duration_s=5, seed=123)
    a = music.render(music.MusicRequest(**kw), out_path=tmp_path / "a.wav")
    b = music.render(music.MusicRequest(**kw), out_path=tmp_path / "b.wav")
    assert a.wav_path.read_bytes() == b.wav_path.read_bytes()


def test_retake_with_a_new_seed_changes_the_audio(tmp_path):
    a = music.render(
        music.MusicRequest(op="generate", prompt="song", duration_s=5, seed=100), out_path=tmp_path / "a.wav"
    )
    b = music.render(
        music.MusicRequest(op="retake", prompt="song", duration_s=5, seed=200), out_path=tmp_path / "b.wav"
    )
    assert a.wav_path.read_bytes() != b.wav_path.read_bytes()


def test_repaint_changes_only_the_range(tmp_path):
    base = music.render(
        music.MusicRequest(op="generate", prompt="song", duration_s=6, seed=5), out_path=tmp_path / "base.wav"
    )
    repaint = music.render(
        music.MusicRequest(
            op="repaint", prompt="song", duration_s=6, seed=5,
            src_wav_path=base.wav_path, src_duration_s=6, repaint_start_s=2, repaint_end_s=4,
        ),
        out_path=tmp_path / "rep.wav",
    )
    sr = music.get_generator().sample_rate
    base_pcm, _ = audio_io.read_wav_mono_pcm16(base.wav_path.read_bytes())
    rep_pcm, _ = audio_io.read_wav_mono_pcm16(repaint.wav_path.read_bytes())
    assert len(base_pcm) == len(rep_pcm)                          # duration preserved
    assert base_pcm[: 2 * sr * 2] == rep_pcm[: 2 * sr * 2]        # before the range
    assert base_pcm[4 * sr * 2 :] == rep_pcm[4 * sr * 2 :]        # after the range
    assert base_pcm[2 * sr * 2 : 4 * sr * 2] != rep_pcm[2 * sr * 2 : 4 * sr * 2]  # the range


def test_extend_lengthens_the_track(tmp_path):
    base = music.render(
        music.MusicRequest(op="generate", prompt="song", duration_s=6, seed=5), out_path=tmp_path / "base.wav"
    )
    extended = music.render(
        music.MusicRequest(op="extend", prompt="song", seed=5, src_wav_path=base.wav_path, src_duration_s=6, extend_s=4),
        out_path=tmp_path / "ext.wav",
    )
    assert _wav_duration(extended.wav_path) == pytest.approx(10.0, abs=0.05)
    # the original head is preserved; the tail is new
    sr = music.get_generator().sample_rate
    base_pcm, _ = audio_io.read_wav_mono_pcm16(base.wav_path.read_bytes())
    ext_pcm, _ = audio_io.read_wav_mono_pcm16(extended.wav_path.read_bytes())
    assert ext_pcm[: len(base_pcm)] == base_pcm


def test_reference_audio_flows_through_and_is_flagged(tmp_path):
    ref = tmp_path / "ref.wav"
    ref.write_bytes(_wav_bytes(1.0, freq=333))
    no_ref = music.render(
        music.MusicRequest(op="generate", prompt="x", duration_s=4, seed=1), out_path=tmp_path / "n.wav"
    )
    with_ref = music.render(
        music.MusicRequest(op="generate", prompt="x", duration_s=4, seed=1, reference_audio_path=ref),
        out_path=tmp_path / "r.wav",
    )
    assert with_ref.reference is True and no_ref.reference is False
    # the reference nudges the mock's pitch (proves the clip flowed through)
    assert round(_tone_hz(with_ref.wav_path)) != round(_tone_hz(no_ref.wav_path))


def test_repaint_without_a_source_raises(tmp_path):
    with pytest.raises(music.MusicSourceError):
        music.render(
            music.MusicRequest(op="repaint", prompt="x", repaint_start_s=0, repaint_end_s=1),
            out_path=tmp_path / "x.wav",
        )


def test_unknown_op_raises(tmp_path):
    with pytest.raises(music.UnknownMusicOpError):
        music.render(music.MusicRequest(op="frobnicate", prompt="x"), out_path=tmp_path / "x.wav")


def test_sidecar_records_the_request(tmp_path):
    import json

    result = music.render(
        music.MusicRequest(op="generate", prompt="jazz", lyrics="[verse]\nhi", duration_s=5, seed=9),
        out_path=tmp_path / "t.wav",
    )
    sidecar = json.loads(result.wav_path.with_suffix(".json").read_text())
    assert sidecar["op"] == "generate" and sidecar["has_lyrics"] is True
    assert sidecar["seed"] == 9 and sidecar["structure_tags"] == ["[verse]"]


# ---------------------------------------------------------------------------
# The vocal mix orchestration (music.mix)
# ---------------------------------------------------------------------------


def test_mix_over_a_wav_bed_and_vocal(tmp_path):
    bed = audio_io.pcm16_to_wav_bytes(audio_io.tone_pcm16(6.0, sample_rate=22050), 22050)
    vocal = _wav_bytes(3.0, sample_rate=8000)
    result = music.mix(bed, vocal, "audio/wav", out_path=tmp_path / "mix.wav", offset_s=1.0)
    assert result.bed_source == "generated"
    assert result.offset_s == 1.0
    assert _wav_duration(result.wav_path) >= 6.0


def test_mix_rejects_a_compressed_vocal_without_ffmpeg(tmp_path):
    bed = audio_io.pcm16_to_wav_bytes(audio_io.tone_pcm16(4.0, sample_rate=22050), 22050)
    with pytest.raises(music.MusicVocalDecodeError):
        music.mix(bed, b"\x1a\x45\xdf\xa3fake-webm", "audio/webm", out_path=tmp_path / "x.wav")


def test_mix_accepts_a_wav_even_with_a_compressed_mime(tmp_path):
    # A real WAV is recognized by its RIFF header regardless of the mime label.
    bed = audio_io.pcm16_to_wav_bytes(audio_io.tone_pcm16(4.0, sample_rate=22050), 22050)
    vocal = _wav_bytes(2.0, sample_rate=8000)
    result = music.mix(bed, vocal, "application/octet-stream", out_path=tmp_path / "mix.wav")
    assert _wav_duration(result.wav_path) >= 4.0


def _float32_wav(seconds: float, sample_rate: int = 16000) -> bytes:
    """A 32-bit float WAV (format 3), which the stdlib `wave` reader refuses."""
    import math

    n = int(seconds * sample_rate)
    data = struct.pack("<%df" % n, *(0.5 * math.sin(2 * math.pi * 220 * i / sample_rate) for i in range(n)))
    fmt = struct.pack("<HHIIHH", 3, 1, sample_rate, sample_rate * 4, 4, 32)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


def test_a_float_or_24_bit_wav_vocal_goes_through_the_decoder(monkeypatch):
    # KI-053: such a WAV was passed through as is, and the stdlib mix rejected it.
    decoded = []
    monkeypatch.setattr(music, "_decode_compressed_to_wav", lambda data, mime: decoded.append(mime) or b"pcm16")
    pcm16 = _wav_bytes(1.0)
    assert music._decode_vocal_to_wav_bytes(pcm16, "audio/wav") is pcm16  # 16-bit PCM: untouched
    assert music._decode_vocal_to_wav_bytes(_float32_wav(1.0), "audio/wav") == b"pcm16"
    buf = __import__("io").BytesIO()
    with wave.open(buf, "wb") as w:  # 24-bit PCM
        w.setnchannels(1), w.setsampwidth(3), w.setframerate(8000), w.writeframes(b"\x00\x00\x10" * 8000)
    assert music._decode_vocal_to_wav_bytes(buf.getvalue(), "") == b"pcm16"
    assert decoded == ["audio/wav", "audio/wav"]


def test_a_float_wav_vocal_mixes_over_a_bed(tmp_path):
    pytest.importorskip("pydub")
    import shutil

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed here")
    bed = audio_io.pcm16_to_wav_bytes(audio_io.tone_pcm16(3.0, sample_rate=22050), 22050)
    result = music.mix(bed, _float32_wav(2.0), "audio/wav", out_path=tmp_path / "mix.wav", offset_s=0.5)
    assert _wav_duration(result.wav_path) >= 3.0


def test_a_generated_song_reaches_the_app_as_16_bit_pcm():
    """KI-053 at the source: whatever WAV ACE-Step writes, the app keeps 16-bit PCM,
    the format its stdlib mix and MP3 export read; channels and rate are kept."""
    pytest.importorskip("soundfile")
    pcm16 = _wav_bytes(0.5)
    assert music.as_pcm16_wav(pcm16) is pcm16
    stereo_float = _float32_wav(0.5, sample_rate=48000).replace(  # make it 2 channels, 8-byte frames
        struct.pack("<HHIIHH", 3, 1, 48000, 48000 * 4, 4, 32), struct.pack("<HHIIHH", 3, 2, 48000, 48000 * 8, 8, 32))
    out = music.as_pcm16_wav(stereo_float)
    with wave.open(__import__("io").BytesIO(out), "rb") as w:
        assert (w.getsampwidth(), w.getnchannels(), w.getframerate()) == (2, 2, 48000)
    frames, rate = audio_io.read_wav_mono_pcm16(out)
    assert rate == 48000 and len(frames) > 0


# ---------------------------------------------------------------------------
# The internal generate() API + Model-Manager integration
# ---------------------------------------------------------------------------


def test_generate_api_acquires_the_engine_and_returns_a_result(tmp_path):
    manager = model_manager.get_manager()
    result = music.generate("gentle acoustic ballad", duration=8, seed=3, out_path=tmp_path / "g.wav")
    assert result.wav_path.is_file()
    assert result.seed == 3 and result.has_lyrics is False
    # generate() loaded ACE-Step through the Model Manager (service policy)
    assert manager.status()["loaded_models"] == ["music"]


def test_generate_api_instrumental_flag(tmp_path):
    result = music.generate("beat", lyrics="[verse]\nhi", instrumental=True, out_path=tmp_path / "g.wav")
    assert result.instrumental is True and result.has_lyrics is False


def test_generate_api_requires_prompt_or_lyrics(tmp_path):
    with pytest.raises(music.MusicError):
        music.generate("   ", out_path=tmp_path / "g.wav")


def test_acquire_and_release_round_trip():
    manager = model_manager.get_manager()
    music.acquire(manager)
    assert config.AUDIO_STUDIO_MUSIC_KEY in manager.status()["loaded_models"]
    assert manager.estimated_vram_gb() == config.MODEL_TABLE[config.AUDIO_STUDIO_MUSIC_KEY].vram_gb
    manager.release_all()
    assert manager.status()["loaded_models"] == []


# ---------------------------------------------------------------------------
# Mode flip: the real path is import-lazy and fails cleanly without weights
# ---------------------------------------------------------------------------


def test_build_generator_selects_backend_by_mode(monkeypatch):
    monkeypatch.setitem(config.COMPONENT_MODE, "music", "mock")
    assert isinstance(music.build_generator(), music.MockACEStep)
    monkeypatch.setitem(config.COMPONENT_MODE, "music", "real")
    assert isinstance(music.build_generator(), music.RealACEStep)


def test_real_generator_load_raises_without_acestep(monkeypatch):
    """The real path is import-lazy: without the acestep package, loading
    raises a clear ACEStepModelMissingError. The package is hidden here, since
    a machine with ACE-Step installed would otherwise load the real model."""
    monkeypatch.setitem(sys.modules, "acestep", None)
    monkeypatch.setitem(sys.modules, "acestep.pipeline_ace_step", None)
    monkeypatch.setitem(config.COMPONENT_MODE, "music", "real")
    generator = music.build_generator()
    with pytest.raises(music.ACEStepModelMissingError):
        generator.load()
