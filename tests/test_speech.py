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
    monkeypatch.setattr(lesson_render, "narrate_strings", lambda *_, **__: pytest.fail("no voice may load"))
    monkeypatch.setattr(lesson_render, "get_lesson", lambda *_: {"items": [
        {"type": "vocab", "term": "猫", "translation": "cat", "flashcard_prompt": "A cat on a chair"}]})
    media = lesson_render.render_lesson_media({"language": "ja"}, 0, 0, save_dir=tmp_path)
    assert [card["term"] for card in media["flashcards"]] == ["猫"] and media["audio"] == []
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
        "Guten Morgen", "Wie geht es dir?", "Wie geht es dir?", "Mir geht es gut"]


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


def test_a_russian_sentence_goes_to_the_voice_without_its_full_stop():
    """Measured on the card: with it 6 of 15 ended in a word nobody wrote, without it none."""
    engine = _xtts()
    _say(engine, "Доброе утро. Как дела? Всё хорошо! Он ушёл…", "ru")
    assert [call[0] for call in engine._tts.said] == ["Доброе утро", "Как дела?", "Всё хорошо!", "Он ушёл…"]
    engine = _xtts()
    _say(engine, "Good morning.", "en")
    assert engine._tts.said[0][0] == "Good morning."


# -- German: words nobody wrote (KI-352) ----------------------------------------------------


def test_a_german_sentence_goes_to_the_voice_without_its_full_stop():
    """All 10 German clips with made-up words in four runs on the card ended in a full stop."""
    engine = _xtts()
    _say(engine, "Guten Morgen. Wo ist der Bahnhof? Hör auf! Und dann…", "de")
    assert [call[0] for call in engine._tts.said] == ["Guten Morgen", "Wo ist der Bahnhof?", "Hör auf!", "Und dann…"]
    engine = _xtts()
    _say(engine, "Wir kommen am 3.", "de")  # an ordinal keeps its point
    assert engine._tts.said[-1][0] == "Wir kommen am 3."
    for language, text in (("fr", "Bonjour."), ("es", "Buenos días."), ("en", "Good morning.")):
        engine = _xtts()
        _say(engine, text, language)
        assert engine._tts.said[0][0] == text


def test_a_german_sentence_far_too_long_every_time_gets_two_more_takes():
    """DV-362's first "Guten Morgen.": 5.4, 5.9 and 7.6 s for about 1.2 s, all kept from the shortest."""
    engine = _xtts([5.4, 5.9, 7.6, 1.0])
    assert _say(engine, "Guten Morgen.", "de") == pytest.approx(1.0 + 0.42, abs=0.05)
    assert len(engine._tts.said) == 4
    engine = _xtts([5.4, 5.9, 7.6, 6.0, 6.5, 1.0])
    assert _say(engine, "Guten Morgen.", "de") == pytest.approx(5.4 + 0.42, abs=0.05)
    assert len(engine._tts.said) == 5  # two more, not more than that


def test_more_takes_only_when_every_take_is_far_too_long_and_only_in_german(monkeypatch):
    engine = _xtts([5.8, 2.6, 2.4, 1.0])  # 2.6 s is too long, but not three times too long
    _say(engine, "Guten Morgen.", "de")
    assert len(engine._tts.said) == 3
    engine = _xtts([10.9, 9.0, 8.0, 0.6])
    _say(engine, "Bonjour.", "fr")
    assert len(engine._tts.said) == 3
    monkeypatch.setattr(config, "AUDIO_STUDIO_XTTS_EXTRA_TAKES", 0)  # switched off stays off
    engine = _xtts([5.4, 1.0])
    _say(engine, "Guten Morgen.", "de")
    assert len(engine._tts.said) == 1


def test_german_takes_far_too_long_are_not_taken_for_a_slow_voice():
    """5.8, 5.8 and 6.0 s look like a voice five times as slow; learning that would let every
    later German sentence of the session through without a second take."""
    engine = _xtts([5.8, 5.8, 6.0, 5.9, 6.1])
    _say(engine, "Guten Morgen.", "de")
    assert len(engine._tts.said) == 5
    engine._tts.lengths = [5.0, 1.0]
    _say(engine, "Guten Morgen.", "de")
    assert len(engine._tts.said) == 7


# -- Japanese numbers (KI-234) ------------------------------------------------------------


@pytest.mark.parametrize("text, said", [
    ("2026年12月16日に、Annaさんは3500円で切符を三枚買いました。", "二千二十六年十二月十六日に、Annaさんは三千五百円で切符を三枚買いました。"),
    ("3,500円", "三千五百円"), ("¥12,800", "一万二千八百円"), ("１２３４５円", "一万二千三百四十五円"), ("$20", "二十ドル"),
    ("1億2000万人", "一億二千万人"), ("10000人", "一万人"), ("10000000円", "一千万円"), ("1000", "千"), ("0円", "ゼロ円"),
    ("4月1日", "しがつついたち"), ("1月20日", "一月ハツカ"), ("1日に3回", "一日に三回"), ("2026/12/16", "二千二十六年十二月十六日"),
    ("午後7時30分", "午後しちじ三じゅっぷん"), ("9:05の電車", "くじ五分の電車"), ("19:00", "十くじ"), ("0時", "零時"),
    ("3本と6匹", "さんぼんとろっぴき"), ("20歳", "はたち"), ("21歳", "二十いっさい"), ("4人", "よにん"), ("8つ", "やっつ"), ("6か月", "ろっかげつ"),
    ("50%", "五十パーセント"), ("-5℃", "マイナス五度"), ("3.14", "三点一四"), ("0.5秒", "零点五秒"), ("4分の1", "四分の一"),
    ("10〜15分", "十から十五分"), ("2〜3回", "二、三回"), ("1990-2000年", "千九百九十から二千年"),
    ("090-1234-5678", "ゼロ九ゼロの一二三四の五六七八"), ("A4", "A四"), ("12345678901234567890", "一二三四五六七八九ゼロ" * 2),
    ("七時半に三枚買いました。", "七時半に三枚買いました。"), ("今日は良い天気です。", "今日は良い天気です。"), ("", ""),
])
def test_japanese_numbers_are_written_as_words(text, said):
    assert tts.for_xtts(text, "ja") == said


def test_no_digit_is_left_in_a_japanese_text():
    from backend.products.audio_studio.numbers_ja import _COUNTERS, say_numbers

    for after in ("", "日", "月", "番", "枚", "%", ".5", "の", "人目", *_COUNTERS):
        for number in (*range(0, 32), 99, 100, 101, 110, 300, 1001, 10400, 123456):
            said = say_numbers(f"約{number}{after}です。")
            assert not any(c.isdigit() and c.isascii() for c in said), said
            assert said.startswith("約") and said.endswith("です。")


@pytest.mark.parametrize("text, romaji", [
    ("2026年12月16日", "nisen nijuu roku nen juu ni gatsu juu roku nichi"), ("3500円", "sanzen gohyaku en"), ("600円", "roppyaku en"),
    ("4月4日", "shigatsu yokka"), ("9月20日", "kugatsu hatsuka"), ("7時46分です", "shichiji yonjuu roppun desu"), ("10分です", "juppun desu"),
    ("3本", "sanbon"), ("8個", "hakko"), ("14人", "juu yonin"), ("3階", "sangai"), ("2024年", "nisen nijuu yonen"),
])
def test_the_voices_own_reading_step_reads_them_right(text, romaji):
    """With the package that XTTS itself uses for Japanese."""
    cutlet = pytest.importorskip("cutlet")
    pytest.importorskip("unidic_lite")
    read = cutlet.Cutlet().romaji(tts.for_xtts(text, "ja")).lower()
    assert read.replace(" ", "") == romaji.replace(" ", "")


@pytest.mark.parametrize("language", ["zh", "en", "de", "ru"])
def test_other_languages_keep_their_digits(language):
    assert tts.for_xtts("3500", language) == "3500"


def test_the_numbers_are_written_out_before_the_text_is_cut(monkeypatch, tmp_path):
    """Words are longer than digits, and XTTS cuts off what is over its limit."""
    engine, seen = tts.build_synthesizer("xtts"), []
    monkeypatch.setattr(engine, "_render_chunk_wav",
                        lambda text, *_, **__: seen.append(text) or tts._mock_tone_wav(0.1, 200, RATE))
    engine.synthesize("切符は98765円で、" * 12, "ja", out_path=tmp_path / "x.wav")
    assert max(map(len, seen)) <= 71 and "九万八千七百六十五円" in seen[0] and not any("9" in part for part in seen)
