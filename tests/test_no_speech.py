"""Transcribing sound without speech (KI-183) and video without sound (KI-204).

The real model isn't loaded: a stand-in records what faster-whisper is asked for and
answers as it did on the card (docs/KNOWN_ISSUES.md KI-183)."""

from __future__ import annotations

import base64
import importlib
from types import SimpleNamespace

import pytest

from backend import config, model_manager
from backend.knowledge_base import ingest
from tests.test_kb_ingest import make_kb, make_wav


class Whisper:
    """faster-whisper's `WhisperModel`, as measured: without the voice filter silence
    becomes "Thank you."; with it there is no text, and a language of no meaning."""

    def __init__(self):
        self.asked = []

    def transcribe(self, path, **options):
        self.asked.append(options)
        said = [] if options.get("vad_filter") else [SimpleNamespace(start=0, end=29.98, text=" Thank you.")]
        return iter(said), SimpleNamespace(language="nn", language_probability=0.61)


@pytest.fixture()
def whisper(monkeypatch):
    """The app's own transcriber with the stand-in for a model; it never loads a real one."""
    monkeypatch.setattr(ingest.WhisperTranscriber, "load", lambda self: None)
    monkeypatch.setattr(ingest.WhisperTranscriber, "unload", lambda self: None)
    model_manager.get_manager().release_all()
    real = ingest.WhisperTranscriber()
    real._model = Whisper()
    monkeypatch.setattr(ingest, "build_transcriber", lambda: real)
    ingest.reset_transcriber()
    yield real._model
    model_manager.get_manager().release_all()
    ingest.reset_transcriber()


@pytest.fixture()
def mute_video(tmp_path):
    """Two frames of video and no sound track."""
    av = pytest.importorskip("av")
    import numpy

    path = tmp_path / "mute.mp4"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for shade in (0, 200):
            frame = av.VideoFrame.from_ndarray(numpy.full((48, 64, 3), shade, "uint8"), format="rgb24")
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return path


def wav(tmp_path):
    path = tmp_path / "quiet.wav"
    path.write_bytes(make_wav(seconds=2.0))
    return path


def test_whisper_skips_silence_and_carries_no_text_over(whisper, tmp_path):
    result = ingest.get_transcriber().transcribe(wav(tmp_path))
    assert result.segments == [] and result.language == ""
    asked = whisper.asked[0]
    assert asked["vad_filter"] is True and asked["condition_on_previous_text"] is False


def test_both_settings_can_be_switched_back(whisper, tmp_path):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("OFFLINE_AI_KB_WHISPER_SKIP_SILENCE", "0")
        patch.setenv("OFFLINE_AI_KB_WHISPER_CARRY_TEXT", "1")
        importlib.reload(config)
        result = ingest.get_transcriber().transcribe(wav(tmp_path))
    importlib.reload(config)
    assert [s.text for s in result.segments] == ["Thank you."] and result.language == "nn"
    assert whisper.asked[0]["vad_filter"] is False
    assert whisper.asked[0]["condition_on_previous_text"] is True


def words(text, *, start=0.0, each=0.5, pause_after=()):
    """faster-whisper's words for `text`, half a second each, with its leading spaces."""
    out, now = [], start
    for i, word in enumerate(text.split(" ")):
        out.append(SimpleNamespace(start=now, end=now + each, word=(" " if i else "") + word))
        now += each + (2.0 if i in pause_after else 0.0)
    return out


def part(text, **kw):
    said = kw.pop("words", None) or words(text, **kw)
    return SimpleNamespace(start=said[0].start, end=said[-1].end, text=" " + text, words=said)


class Speaker(Whisper):
    """Answers with the given parts, in the given language. `heard`: what it hears when it
    reads the last part once more."""

    def __init__(self, language, *parts, duration=600.0, heard=""):
        super().__init__()
        self.parts, self.language, self.duration, self.heard = parts, language, duration, heard

    def transcribe(self, path, **options):
        self.asked.append(options)
        parts = [part(self.heard)] * bool(self.heard) if "clip_timestamps" in options else self.parts
        return iter(parts), SimpleNamespace(
            language=options.get("language") or self.language, language_probability=0.98,
            duration=self.duration)


@pytest.fixture()
def says(whisper, tmp_path):
    def transcribe(language, *parts, hint=None, **kw):
        transcriber = ingest.get_transcriber()
        transcriber._model = Speaker(language, *parts, **kw)
        return transcriber.transcribe(wav(tmp_path), language=hint), transcriber._model.asked
    return transcribe


@pytest.mark.parametrize("language", ["en", "es", "fr", "de", "ru", "ja"])
def test_whisper_sees_good_punctuation_before_every_30_seconds(says, language):
    """KI-183: longer recordings came without capitals and full stops. `initial_prompt`
    only reaches the first 30 seconds; `hotwords` reaches all of them."""
    found, asked = says(language, part("Hello."))
    assert found.language == language and found.language_probability == 0.98
    assert asked[0].get("hotwords") is None  # only to find the language
    shown = asked[-1]["hotwords"]
    assert len(asked) == 2 and asked[-1]["language"] == language
    assert all(any(mark in shown for mark in marks) for marks in (",，、", ".。", "?？"))
    pinned, asked = says("xx", part("Hello."), hint=language)
    assert asked[-1]["hotwords"] == shown and asked[-1]["language"] == language
    assert pinned.language == language and pinned.language_probability == 1.0


@pytest.mark.parametrize("language, text", [("pt", "Bom dia."), ("zh", "今天的天气非常好。")])
def test_another_language_is_transcribed_without_an_example(says, language, text):
    """Chinese got worse with one (KI-236)."""
    found, asked = says(language, part(text))
    assert [s.text for s in found.segments] == [text] and len(asked) == 1
    assert asked[0].get("hotwords") is None


def letters(text, each=0.2):
    return [SimpleNamespace(start=i * each, end=(i + 1) * each, word=c) for i, c in enumerate(text)]


@pytest.mark.parametrize("language, before, said, made_up", [
    ("ja", "なんという寂しい景色だろうと人魚は思いました。", "自分たちが", "窓を開けました。"),  # from the card
    ("ja", "人魚は思いました。", "", "アンナが窓を開けました。"),
    ("es", "Viendo el pastor lo que sucedía, cogió al cuero y se fue.", "", "¿Llovía?"),  # from the card
    ("es", "", "Viendo el pastor lo que sucedía, cogió al cuero y se fue.", "¿Llovía?"),
    ("en", "The mouse was coming back.", "And then she", "opened the window."),
    ("en", "", "She went to the far end of the long and quiet room and she had", "opened the window."),
    ("de", "Es war aber gut und fromm.", "", "Anna öffnete das Fenster. Regnete es?"),
    ("fr", "", "Tenait en son bec un fromage.", "Est-ce qu’il pleuvait ?"),
    ("ru", "Ворон сел на дерево.", "", "Шёл ли дождь?"),
])
def test_an_ending_made_from_the_example_is_left_out(says, language, before, said, made_up):
    """KI-236: where a recording stops in mid-sentence, the model went on with the sentence it
    was shown, or with a variation of it. What was said before that stays."""
    gap = "" if language == "ja" or not said else " "
    last = said + gap + made_up
    parts = [part(text, words=letters(text) if language == "ja" else None) for text in (before, last) if text]
    found, asked = says(language, *parts, heard=said)
    assert found.text == " ".join(text for text in (before, said) if text)
    joined = ("" if language == "ja" else " ").join(s.text for s in found.segments)
    assert joined == ("" if language == "ja" else " ").join(text for text in (before, said) if text)
    assert len(asked) == 3 and "hotwords" not in asked[-1]  # the last part, read once more without it


@pytest.mark.parametrize("language, text, heard", [
    ("en", "At last she got up and opened the window.", "at last she got up and opened the window"),
    ("es", "¿Llovía?", "llovía"),
    ("ja", "アンナは窓を開けました。", "アンナは窓を開けました"),
])
def test_what_the_speaker_really_said_is_never_dropped(says, language, text, heard):
    found, asked = says(language, part("One."), part(text), heard=heard)
    assert found.segments[-1].text == text and len(asked) == 3


@pytest.mark.parametrize("language, text", [
    ("en", "Alice kept her eyes anxiously fixed on the window."), ("en", "No."), ("en", "The sun was out, they said, and it was Monday."),
    ("de", "Es war aber gut und fromm."), ("es", "Hacía frío."), ("ja", "人魚は思いました。"), ("ja", "岩の上で休んでいました。"),
])
def test_an_ordinary_ending_is_not_even_suspected(says, language, text):
    found, asked = says(language, part("One."), part(text))
    assert found.segments[-1].text == text and len(asked) == 2


def test_the_live_text_has_no_made_up_ending_either(whisper, tmp_path):
    """Whoever watches the text come in mustn't see it and lose it again."""
    transcriber, seen = ingest.get_transcriber(), []
    transcriber._model = Speaker("es", part("Se fue."), part("¿Llovía?", start=9.0), heard="")
    transcriber.transcribe(wav(tmp_path), on_segment=lambda s: seen.append(s.text))
    assert seen == ["Se fue."]
    assert transcriber._model.asked[-1]["clip_timestamps"] == [9.0]


def test_the_example_sentence_never_ends_up_in_the_transcript(says):
    shown = ingest._STYLE["en"]
    half = shown[:len(shown) // 2]
    found, _ = says("en", part(shown), part(half.lower()), part("The window was open."),
                    part(f"{shown} And then the dog came in, wet from nose to tail, and barked."))
    assert [s.text for s in found.segments][0] == "The window was open."
    assert "dog came in" in found.text and found.text.startswith("The window was open. On Monday")


REALLY_SAID = [("en", "No, the street was dry, and the sun was out."), ("ja", "いいえ、道は乾いていて、日が出ていました。")]  # from the card


@pytest.mark.parametrize("language, text", REALLY_SAID)
@pytest.mark.parametrize("last", [True, False])
def test_a_sentence_like_the_example_is_kept_when_it_was_said(says, language, text, last):
    """KI-252: every part made of the example's words was thrown away without asking."""
    parts = [part("One."), part(text, start=10.0), *([] if last else [part("Two.", start=20.0)])]
    heard = text.lower().replace(",", "")  # it hears the words, not always the same marks
    found, asked = says(language, *parts, heard=heard)
    assert [s.text for s in found.segments] == ["One.", text, *([] if last else ["Two."])]
    again = asked[2:]
    assert len(again) == 1 and "hotwords" not in again[0] and again[0]["language"] == language
    start, end = again[0]["clip_timestamps"]
    assert start == 9.7 and end > 10.0  # only that part, and a little around it


@pytest.mark.parametrize("language, text", REALLY_SAID)
@pytest.mark.parametrize("heard", ["", "Thank you.", "And then the dog came in and barked."])
def test_a_sentence_like_the_example_goes_when_nobody_said_it(says, language, text, heard):
    """KI-236 stays fixed: silence, or other words where the model put its example."""
    found, asked = says(language, part("One."), part(text, start=10.0), heard=heard)
    assert found.text == "One." and len(asked) == 3


def test_nothing_is_read_again_after_the_end_of_the_recording(says):
    found, asked = says("en", part("One."), part(ingest._STYLE["en"], start=29.95), duration=30.0)
    assert found.text == "One." and len(asked) == 2


def test_nothing_is_kept_from_after_the_end_of_the_recording(says):
    """Seen on the card: a 30 s clip ended in "Sous-titrage ST' 501" from 29.99 to 59.97 s."""
    found, _ = says("fr", part("Bonjour.", start=1.0), part("Sous-titrage ST' 501", start=29.99),
                    duration=30.0)
    assert [s.text for s in found.segments] == ["Bonjour."] and found.text == "Bonjour."


def test_a_long_part_becomes_subtitles_of_at_most_seven_seconds(says):
    text = ("They were indeed a queer looking party that assembled on the bank. The birds with "
            "draggled feathers, the animals with their fur clinging close to them, and all "
            "dripping wet, cross and uncomfortable")
    found, asked = says("en", part(text))
    parts = found.segments
    assert asked[-1]["word_timestamps"] is True
    assert parts[0].text == "They were indeed a queer looking party that assembled on the bank."
    assert all(0 < p.end - p.start <= 7.0 for p in parts) and len(parts) >= 3
    assert all(a.end <= b.start for a, b in zip(parts, parts[1:]))
    assert " ".join(p.text for p in parts) == found.text == text


def test_without_punctuation_a_long_part_is_cut_where_the_speaker_pauses(says):
    found, _ = says("en", part("one two three four five six seven eight nine ten eleven twelve",
                               each=0.6, pause_after=(4,)))
    assert [s.text for s in found.segments] == [
        "one two three four five", "six seven eight nine ten eleven twelve"]


def test_chinese_gets_no_spaces_where_it_is_cut(says):
    text = "今天的天气非常好，我们一起去公园散步吧。"
    chars = [SimpleNamespace(start=i * 0.5, end=i * 0.5 + 0.5, word=c) for i, c in enumerate(text)]
    found, _ = says("zh", part(text, words=chars))
    assert [s.text for s in found.segments] == ["今天的天气非常好，", "我们一起去公园散步吧。"]
    assert found.text == text
    from backend.products.audio_studio import stt

    assert stt.render(__file__, language="zh").text == text


def test_the_new_settings_can_be_switched_off(says, monkeypatch):
    monkeypatch.setattr(config, "KB_WHISPER_PUNCTUATION", False)
    monkeypatch.setattr(config, "KB_WHISPER_MAX_PART_S", 0.0)
    text = " ".join(["word"] * 40)
    found, asked = says("en", part(text))
    assert len(asked) == 1 and not asked[0].get("hotwords") and asked[0]["word_timestamps"] is False
    assert [(s.text, s.start, s.end) for s in found.segments] == [(text, 0.0, 20.0)]


def test_a_video_without_sound_is_not_handed_to_whisper(whisper, mute_video, tmp_path):
    """KI-204: its decoder fails on one ("tuple index out of range"), and the upload with it."""
    assert ingest.has_sound(wav(tmp_path)) and not ingest.has_sound(mute_video)
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    assert ingest.has_sound(broken)  # whisper says what is wrong with it
    assert ingest.get_transcriber().transcribe(mute_video).segments == []
    assert whisper.asked == []


@pytest.mark.parametrize("name", ["quiet.wav", "mute.mp4"])
def test_the_knowledge_base_says_that_nothing_was_said(whisper, mute_video, tmp_path, name):
    kb = make_kb(tmp_path)
    data = wav(tmp_path).read_bytes() if name.endswith("wav") else mute_video.read_bytes()
    record = kb.add(filename=name, content_type="application/octet-stream", data=data)
    assert record.status == "complete"
    said = [h for h in kb.query("thank you", k=50) if h["media_type"] == "audio_segment"]
    assert said == []
    assert "No speech was found" in kb.list_docs()[0].note


def test_the_knowledge_base_has_no_such_note_when_something_was_said(tmp_path):
    kb = make_kb(tmp_path)
    assert kb.add(filename="talk.wav", content_type="audio/wav", data=make_wav(seconds=5.0)).note == ""


def test_the_knowledge_base_page_shows_the_note(open_page):
    seen = open_page("pages/knowledge_base.html", """
        await later(300);
        const note = document.querySelector('.kb-note');
        return [shown(note) && note.textContent, document.querySelectorAll('.kb-item').length];
    """, answers="""
        const doc = (id, note) => ({ doc_id: id, original_filename: id + '.wav', media_type: 'audio', size_bytes: 9,
          num_chunks: 0, status: 'complete', note, url: '/x', openable_in_tab: true });
        const answer = (method, path) => path === '/api/kb/list'
          ? { documents: [doc('a', 'No speech was found.'), doc('b', '')], stats: {}, max_upload_bytes: 1e9 } : {};
    """)
    assert seen == ["No speech was found.", 2]


def test_transcribe_gives_an_empty_result_not_a_made_up_one(whisper, tmp_path, monkeypatch):
    from backend.products.audio_studio import jobs, service

    monkeypatch.setattr(service, "_touch_stt_idle", lambda: None)
    job = jobs.new_job("transcribe")
    service._run_transcribe_job(job, data=wav(tmp_path).read_bytes(), mime="audio/wav", language_hint=None)
    assert job.status == "complete" and job.transcript.text == "" and job.transcript.srt == ""
    assert job.phase == "Done — no speech found"


@pytest.mark.parametrize("text, expected", [
    ("", ["No speech was found in this clip.", "", False]),
    ("Hello.", ["Hello.", "Language: English (en)", True]),
])
def test_the_transcribe_page_says_that_nothing_was_said(open_page, text, expected):
    import json

    assert open_page("pages/audio_studio.html", """
        document.querySelector('[data-mode="transcribe"]').click();
        await later(200);
        document.querySelector('#transcribe-source-tabs [data-value="upload"]').click();
        const input = document.querySelector('#view-transcribe input[type=file]');
        const files = new DataTransfer();
        files.items.add(new File(['x'], 'clip.wav', { type: 'audio/wav' }));
        input.files = files.files;
        input.dispatchEvent(new Event('change'));
        await later(500);
        byId('transcribe-form').requestSubmit();
        await later(4000);
        return [byId('transcribe-text').textContent, byId('transcribe-language').textContent,
                shown(byId('transcribe-download-txt'))];
    """, answers="""
        window.FileReader = class { readAsDataURL() { setTimeout(() => { this.result = 'data:audio/wav;base64,eA=='; this.onload(); }, 5); } };
        const text = %s;
        const answer = (method, path) => path.includes('/transcribe') || path.includes('/job/')
          ? { id: 'j', status: 'complete', progress: 1, phase: 'Done', meta: {},
              transcript: { text, txt: text, srt: text, language: 'en', segments: [] } } : {};
    """ % json.dumps(text)) == expected


def test_speaking_practice_asks_for_a_new_recording(whisper, tmp_path):
    """It used to mark every word wrong, or compare with "Thank you."."""
    from fastapi import HTTPException

    from backend.products.atelier.language_teacher import service

    audio = "data:audio/wav;base64," + base64.b64encode(wav(tmp_path).read_bytes()).decode()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(service.lesson_render, "acquire_engine", lambda *a, **k: None)
        with pytest.raises(HTTPException) as caught:
            service.speaking_check(service.SpeakingRequest(target="Buenos días", language="es", audio=audio))
    assert caught.value.status_code == 422
    assert "No speech was heard" in caught.value.detail
