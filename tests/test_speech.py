"""Chinese and Japanese can be spoken (KI-197), and a sentence that XTTS lengthens with
words of its own is spoken again (KI-198). XTTS itself is replaced by a stand-in."""

from __future__ import annotations

import io
import wave
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import config, job_context
from backend.main import app
from backend.products.atelier.language_teacher import lesson_render
from backend.products.audio_studio import tts

RATE = 24000


def _sound(seconds, pad=0.42):
    """A tone, then the silence XTTS ends every sentence with."""
    tone = 0.3 * np.sin(np.arange(int(RATE * seconds)) * 0.06)
    return np.concatenate([tone, np.zeros(int(RATE * pad))])


class FakeXTTS:
    """`TTS.api.TTS` as far as the app uses it. `lengths`: what each call gives, in seconds."""

    LANGUAGES = ("en", "es", "fr", "de", "ru", "zh-cn", "ja")

    def __init__(self, lengths=None):
        self.said, self.lengths = [], list(lengths or [])
        self.synthesizer = SimpleNamespace(split_into_sentences=self._split, save_wav=self._save)

    def _split(self, text, language):
        {code: None for code in self.LANGUAGES}[language]  # XTTS's own KeyError
        return tts.split_sentences(text)

    def tts(self, text, language, split_sentences=True, **voice):
        assert split_sentences is False
        self.said.append((text, language, voice))
        return list(_sound(self.lengths.pop(0) if self.lengths
                           else 0.8 * tts.expected_speech_s(text, language)))

    def tts_to_file(self, text, language, file_path, **voice):  # what the old code called
        parts = [self.tts(s, language, split_sentences=False, **voice)
                 for s in self._split(text, language)]
        self._save(np.concatenate(parts), file_path)

    @staticmethod
    def _save(wav, path):
        with wave.open(path, "wb") as out:
            out.setnchannels(1), out.setsampwidth(2), out.setframerate(RATE)
            out.writeframes((np.asarray(wav) * 32767).astype("<i2").tobytes())


def _xtts(lengths=None):
    engine = tts.RealXTTS()
    engine._tts, engine._loaded = FakeXTTS(lengths), True
    return engine


def _say(engine, text, language="en"):
    blob = engine._render_chunk_wav(text, language, speaker_wav=None, builtin_speaker=None)
    with wave.open(io.BytesIO(blob)) as clip:
        return clip.getnframes() / clip.getframerate()


# -- languages (KI-197) ----------------------------------------------------------------


@pytest.mark.parametrize("language, code", [("zh", "zh-cn"), ("ja", "ja"), ("de", "de")])
def test_every_language_reaches_xtts_under_its_own_code(language, code):
    engine = _xtts()
    assert _say(engine, "早上好。", language) > 0
    assert [call[1] for call in engine._tts.said] == [code]


def test_an_error_inside_xtts_becomes_a_message_that_says_something():
    engine = _xtts()
    engine._tts.synthesizer.split_into_sentences = lambda *_: {}["zh"]
    with pytest.raises(tts.TTSError, match="couldn't speak this text"):
        _say(engine, "Hello.")


def test_a_cancel_during_speech_stays_a_cancel():
    engine = _xtts()
    ticket = job_context.open_ticket("audio_studio", job_id="x")
    with job_context.bound(ticket):
        ticket.cancelled.set()
        with pytest.raises(job_context.JobCancelledError):
            _say(engine, "Hello.")


@pytest.mark.parametrize("language, most", [("zh", 82), ("ja", 71), ("ru", 182), ("en", 250)])
def test_no_part_is_longer_than_xtts_can_say(monkeypatch, tmp_path, language, most):
    sentence = {"zh": "渡轮七点半出发，最后一批船票在港口办公室出售，", "ja": "フェリーは七時半に出発します、最後の切符は港の事務所で、",
                "ru": "Паром отходит в половине восьмого, последние билеты ", "en": "The ferry leaves, the last tickets "}
    engine = tts.build_synthesizer("xtts")
    seen = []
    monkeypatch.setattr(engine, "_render_chunk_wav",
                        lambda text, *_, **__: seen.append(text) or tts._mock_tone_wav(0.1, 200, RATE))
    engine.synthesize(sentence[language] * 12, language, out_path=tmp_path / "x.wav")
    assert max(map(len, seen)) <= most
    if language in ("zh", "ja"):  # cut after a comma, not in the middle of a word
        assert all(part[-1] in "，、" for part in seen)


@pytest.fixture()
def without_cutlet(monkeypatch):
    monkeypatch.setitem(config.COMPONENT_MODE, "tts", "real")
    find = tts.importlib.util.find_spec
    monkeypatch.setattr(tts.importlib.util, "find_spec",
                        lambda name, *rest: None if name == "cutlet" else find(name, *rest))


def test_japanese_without_its_package_is_refused_before_anything_loads(without_cutlet, monkeypatch):
    monkeypatch.setattr(tts, "acquire_engine", lambda *_: pytest.fail("no model may load"))
    with TestClient(app) as client:
        answer = client.post("/api/audio_studio/tts", json={"text": "おはよう。", "language": "ja"})
        assert answer.status_code == 422
        assert "Japanese speech isn't installed on this computer" in answer.json()["detail"]
        assert "ja" in client.get("/api/audio_studio/tts_engines").json()["missing_languages"]


def test_a_japanese_lesson_without_its_package_has_cards_and_says_so(without_cutlet, monkeypatch, tmp_path):
    """It was refused before its pictures. They are of use without the sound (KI-224)."""
    monkeypatch.setattr(lesson_render, "render_flashcards", lambda *_, **__: ["card"])
    monkeypatch.setattr(lesson_render, "narrate_strings", lambda *_, **__: pytest.fail("no voice may load"))
    monkeypatch.setattr(lesson_render, "get_lesson", lambda *_: {"items": [{"type": "vocab", "term": "猫"}]})
    media = lesson_render.render_lesson_media({"language": "ja"}, 0, 0, save_dir=tmp_path)
    assert media["flashcards"] == ["card"] and media["audio"] == []
    assert media["sound_missing"].startswith("This lesson has no sound. Japanese speech isn't installed")


def test_mock_mode_needs_no_package(monkeypatch):
    monkeypatch.setattr(tts.importlib.util, "find_spec", lambda *_: None)
    tts.check_language("ja")
    with TestClient(app) as client:
        assert client.get("/api/audio_studio/tts_engines").json()["missing_languages"] == []


def test_the_page_marks_the_language_that_is_not_installed(open_page):
    seen = open_page("pages/audio_studio.html", """
        await later(300);
        const option = (code) => document.querySelector(`#tts-language option[value="${code}"]`);
        return ["ja", "zh"].map((code) => [option(code).textContent, option(code).disabled]);
    """, answers="""const answer = (method, path) => path.endsWith("/tts_engines")
        ? {engines: [{id: "xtts", label: "XTTS-v2", available: true, default: true}],
           missing_languages: ["ja"]} : {};""")
    assert seen == [["Japanese (not installed)", True], ["Chinese", False]]


# -- words nobody wrote (KI-198) -------------------------------------------------------

# Seconds of speech measured in clips from machine 3 (2026-12-16) and whether whisper heard
# words that weren't asked for.
MEASURED = [
    ("fr", "Bonjour.", 0.52, False), ("fr", "Bonjour.", 10.88, True), ("fr", "Bonjour.", 1.34, True),
    ("de", "Guten Morgen.", 0.94, False), ("de", "Guten Morgen.", 3.92, True),
    ("de", "Wo ist der Bahnhof?", 2.08, False),
    ("de", "Bitte schließ das Fenster, bevor du ins Bett gehst.", 3.68, False),
    ("de", "Bitte schließ das Fenster, bevor du ins Bett gehst.", 8.68, True),
    ("de", "Ich habe drei Äpfel, zwei Birnen und ein Brot gekauft.", 4.10, False),
    ("de", "Ich habe drei Äpfel, zwei Birnen und ein Brot gekauft.", 9.28, True),
    ("en", "Please close the window before you go to bed.", 3.28, False),
    ("ru", "Доброе утро.", 1.28, False),
    ("ru", "Я купил три яблока, две груши и буханку хлеба.", 4.88, False),
    ("zh", "渡轮七点半出发，最后一批船票在港口办公室出售。", 4.66, False),
]


@pytest.mark.parametrize("language, text, seconds, made_up", MEASURED)
def test_the_length_tells_made_up_words_from_slow_speech(language, text, seconds, made_up):
    assert (seconds > tts._TOO_LONG * tts.expected_speech_s(text, language)) is made_up


def test_numbers_count_as_the_words_they_are_spoken_as():
    plain = tts.expected_speech_s("Im Jahr war das Haus neu.", "de")
    assert tts.expected_speech_s("Im Jahr 1999 war das Haus neu.", "de") > plain + 1.5
    assert tts.expected_speech_s("Das kostet 20 %.", "de") > tts.expected_speech_s("Das kostet.", "de") + 1.2


def test_the_silence_at_the_end_is_not_speech():
    assert tts.speech_length_s(_sound(1.0, pad=1.7), RATE) == pytest.approx(1.0, abs=0.04)
    assert tts.speech_length_s(np.zeros(RATE), RATE) == 0.0
    assert tts.speech_length_s(np.zeros(0), RATE) == 0.0


def test_a_sentence_with_made_up_words_is_spoken_again():
    engine = _xtts([10.9, 0.6])
    assert _say(engine, "Bonjour.", "fr") == pytest.approx(0.6 + 0.42, abs=0.05)
    assert len(engine._tts.said) == 2


def test_only_the_bad_sentence_is_spoken_again():
    engine = _xtts([1.0, 9.0, 1.2, 1.1])
    _say(engine, "Guten Morgen. Wie geht es dir? Mir geht es gut.", "de")
    assert [call[0] for call in engine._tts.said] == [
        "Guten Morgen.", "Wie geht es dir?", "Wie geht es dir?", "Mir geht es gut."]


def test_when_no_take_is_right_the_shortest_is_kept():
    engine = _xtts([9.0, 4.0, 6.5, 0.5])
    assert _say(engine, "Bonjour.", "fr") == pytest.approx(4.0 + 0.42, abs=0.05)
    assert len(engine._tts.said) == 3


def test_a_slow_voice_is_noticed_and_not_asked_again():
    engine = _xtts([3.0, 3.1, 2.9, 3.2])
    _say(engine, "Guten Morgen.", "de")
    _say(engine, "Guten Morgen.", "de")
    assert len(engine._tts.said) == 4
    engine._tts.lengths = [9.5, 3.0]  # but made-up words are still noticed
    _say(engine, "Guten Morgen.", "de")
    assert len(engine._tts.said) == 6


def test_the_second_take_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(config, "AUDIO_STUDIO_XTTS_EXTRA_TAKES", 0)
    engine = _xtts([9.0])
    _say(engine, "Bonjour.", "fr")
    assert len(engine._tts.said) == 1
