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
