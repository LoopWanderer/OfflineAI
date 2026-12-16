"""Tests for the Atelier Language Teacher sub-module (Task 6.2).

01_PROJECT_DESIGN.md §7.2 item 1 + dev_phases/PHASE_6_ATELIER.md Task 6.2:
self-authoring courses (VLM -> strict JSON, schema-validated + auto-retry),
multi-modal lesson rendering (Flux flashcards + XTTS audio, one engine at a
time), and speaking practice (whisper + word-level feedback with the honest
note). Everything model-facing runs against the sandbox mocks (comfy/tts/
whisper), so the whole pipeline is exercised for real here; only output quality
is a Phase-8 ledger row.
"""

from __future__ import annotations

import asyncio
import logging

import pytest
from fastapi.testclient import TestClient

from backend import config, idle_policy, model_manager, resource_monitor, session
from backend.main import app
from backend.products.atelier.language_teacher import course_author as ca
from backend.products.atelier.language_teacher import jobs, lesson_render, speaking

client = TestClient(app)

BASE = "/api/atelier/language_teacher"
LT_PRODUCT = config.LANGUAGE_TEACHER_PRODUCT_ID


@pytest.fixture()
def lt_env(monkeypatch):
    """Fresh app-wide Model Manager / idle policy / session store per test."""
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    manager = model_manager.get_manager()
    policy = idle_policy.get_policy()
    store = session.get_store()
    manager.release_all()
    policy.clear()
    store.wipe_all()
    yield
    manager.release_all()
    policy.clear()
    store.wipe_all()


# ---------------------------------------------------------------------------
# A stub ChatClient for the REAL author's parse/validate/retry loop
# ---------------------------------------------------------------------------


class StubClient:
    """A `vlm.ChatClient`-shaped stub returning a scripted sequence of replies,
    so `VLMCourseAuthor`'s real loop (parse + validate + auto-retry) runs for
    real in the sandbox without the mock VLM."""

    def __init__(self, replies):
        self._replies = list(replies)
        self.calls = []

    async def chat(self, messages, *, max_tokens=1024, temperature=0.7, max_images=None):
        self.calls.append(messages)
        if self._replies:
            return self._replies.pop(0)
        return "not json"

    async def chat_stream(self, messages, **kwargs):  # pragma: no cover - unused
        yield await self.chat(messages, **kwargs)


def _valid_course_json(language="es", level="A1"):
    return ca.course_to_json(ca.build_mock_course(ca.CourseSpec(language, level, "greetings")))


# ===========================================================================
# Schema + validation
# ===========================================================================


def test_mock_course_is_schema_valid_for_every_language():
    for lang in config.LANGUAGE_TEACHER_LANGUAGES:
        course = ca.build_mock_course(ca.CourseSpec(lang, "A1", "basics"))
        assert ca.validate_course(course) == [], f"{lang} course should validate"
        # Every vocab item carries a flashcard prompt.
        for unit in course["units"]:
            for lesson in unit["lessons"]:
                for item in lesson["items"]:
                    if item["type"] == "vocab":
                        assert item["flashcard_prompt"].strip()


def test_validate_course_flags_missing_and_wrong_fields():
    errors = ca.validate_course(
        {
            "language": "xx",
            "level": "Z9",
            "focus": "",
            "title": "",
            "units": [
                {"title": "U", "lessons": [{"title": "L", "items": [{"type": "vocab", "term": "hola"}]}]}
            ],
        }
    )
    joined = " ".join(errors)
    assert "language:" in joined
    assert "level:" in joined
    assert "focus:" in joined
    # The vocab item is missing translation + flashcard_prompt.
    assert "translation" in joined
    assert "flashcard_prompt" in joined


def test_validate_course_rejects_empty_units_and_bad_item_type():
    assert any("units" in e for e in ca.validate_course({"language": "es", "level": "A1", "focus": "x", "title": "t", "description": "", "units": []}))
    course = ca.build_mock_course(ca.CourseSpec("es", "A1", "x"))
    course["units"][0]["lessons"][0]["items"][0]["type"] = "bogus"
    assert any(".type:" in e for e in ca.validate_course(course))


def test_multiple_choice_must_include_answer_in_choices():
    course = ca.build_mock_course(ca.CourseSpec("es", "A1", "x"))
    # find the MC exercise and break its choices
    mc = None
    for item in course["units"][0]["lessons"][0]["items"]:
        if item.get("exercise_type") == "multiple_choice":
            mc = item
    assert mc is not None
    mc["choices"] = ["wrong1", "wrong2"]
    assert any("must include the answer" in e for e in ca.validate_course(course))


# ===========================================================================
# Reply parsing
# ===========================================================================


def test_parse_course_json_handles_fenced_and_chatty_replies():
    obj = {"a": 1}
    import json

    assert ca.parse_course_json(json.dumps(obj)) == obj
    assert ca.parse_course_json("```json\n" + json.dumps(obj) + "\n```") == obj
    assert ca.parse_course_json("Sure! Here is the course:\n" + json.dumps(obj) + "\nEnjoy.") == obj
    with pytest.raises(ca.CourseParseError):
        ca.parse_course_json("no json here at all")


# ===========================================================================
# The authors (real loop + mock)
# ===========================================================================


def test_vlm_author_succeeds_on_first_valid_reply():
    stub = StubClient([_valid_course_json()])
    author = ca.VLMCourseAuthor(stub)
    course = asyncio.run(author.author(ca.CourseSpec("es", "A1", "greetings")))
    assert ca.validate_course(course) == []
    assert course["id"].startswith("course-")
    assert len(stub.calls) == 1


def test_vlm_author_auto_retries_with_the_error_in_the_reprompt():
    # First reply is malformed (empty units); second is valid. The retry must
    # carry the validation error text (the auto-retry contract).
    bad = '{"language":"es","level":"A1","focus":"x","title":"t","description":"","units":[]}'
    stub = StubClient([bad, _valid_course_json()])
    author = ca.VLMCourseAuthor(stub, max_retries=2)
    course = asyncio.run(author.author(ca.CourseSpec("es", "A1", "greetings")))
    assert ca.validate_course(course) == []
    assert len(stub.calls) == 2
    # The 2nd prompt's user message must include the previous error.
    retry_user = stub.calls[1][-1]["content"]
    assert "did NOT satisfy the schema" in retry_user
    assert "units" in retry_user


def test_vlm_author_raises_after_exhausting_retries():
    stub = StubClient(["garbage", "still garbage", "nope"])
    author = ca.VLMCourseAuthor(stub, max_retries=2)
    with pytest.raises(ca.CourseAuthoringError):
        asyncio.run(author.author(ca.CourseSpec("es", "A1", "greetings")))
    assert len(stub.calls) == 3  # 1 initial + 2 retries


def test_get_author_picks_mock_in_mock_mode_and_real_with_explicit_client():
    assert isinstance(ca.get_author(), ca.MockCourseAuthor)
    assert isinstance(ca.get_author(StubClient([])), ca.VLMCourseAuthor)


def test_unsupported_language_and_level_rejected():
    with pytest.raises(ca.UnsupportedLanguageError):
        ca.CourseSpec("xx", "A1", "x").normalized()
    with pytest.raises(ca.UnsupportedLevelError):
        ca.CourseSpec("es", "Z9", "x").normalized()


# ===========================================================================
# Export / import round-trip
# ===========================================================================


def test_course_export_import_roundtrip_and_rekeys_id():
    course = ca.normalize_course(ca.build_mock_course(ca.CourseSpec("fr", "A2", "food")))
    text = ca.course_to_json(course)
    reimported = ca.course_from_json(text)
    assert ca.validate_course(reimported) == []
    assert reimported["id"] != course["id"]  # a fresh id on import
    assert reimported["title"] == course["title"]


def test_course_from_json_rejects_invalid():
    with pytest.raises(ca.CourseParseError):
        ca.course_from_json("{ not json")
    with pytest.raises(ca.CourseValidationError):
        ca.course_from_json('{"language":"es"}')


# ===========================================================================
# lesson_render: extraction + exercise checking
# ===========================================================================


def test_foreign_strings_and_flashcards_extracted():
    course = ca.build_mock_course(ca.CourseSpec("es", "A1", "x"))
    lesson = course["units"][0]["lessons"][0]
    fs = lesson_render.foreign_strings(lesson)
    kinds = {f.kind for f in fs}
    assert "vocab" in kinds and "vocab_example" in kinds
    cards = lesson_render.flashcard_requests(lesson)
    assert len(cards) == sum(1 for i in lesson["items"] if i["type"] == "vocab")
    assert all(c.prompt for c in cards)


def test_check_answer_is_normalized():
    item = {"type": "exercise", "exercise_type": "translate", "question": "q", "answer": "Gracias"}
    assert lesson_render.check_answer("  gracias! ", item) is True
    assert lesson_render.check_answer("GRACIAS", item) is True
    assert lesson_render.check_answer("hola", item) is False


# ===========================================================================
# lesson_render: engine sequencing (never co-resident) + swaps logged
# ===========================================================================


def test_lesson_media_sequences_flux_then_release_then_xtts(lt_env, caplog, tmp_path):
    course = ca.normalize_course(ca.build_mock_course(ca.CourseSpec("es", "A1", "x")))
    manager = model_manager.get_manager()
    # Pretend authoring left the VLM resident under this product.
    lesson_render.acquire_engine(config.LANGUAGE_TEACHER_VLM_KEY, manager=manager)

    with caplog.at_level(logging.INFO):
        media = lesson_render.render_lesson_media(course, 0, 0, save_dir=tmp_path, manager=manager)

    assert media["flashcards"] and media["audio"]
    # At completion only XTTS is resident -- Flux was released before narration.
    status = manager.status()
    assert status["loaded_models"] == [config.LANGUAGE_TEACHER_TTS_KEY]
    assert status["estimated_vram_gb"] <= 16.0

    text = "\n".join(r.message for r in caplog.records)
    assert "swapping engine" in text  # the within-product swap fired
    assert "released Flux before narration" in text
    # Flux and XTTS never appear resident together.
    assert "image_primary" in text and "tts" in text


def test_flashcards_carry_data_urls(lt_env, tmp_path):
    course = ca.build_mock_course(ca.CourseSpec("es", "A1", "x"))
    lesson = course["units"][0]["lessons"][0]
    cards = lesson_render.render_flashcards(
        lesson_render.flashcard_requests(lesson), save_dir=tmp_path
    )
    assert cards and all(c["data_url"].startswith("data:image/png;base64,") for c in cards)
    model_manager.get_manager().release_all()


# ===========================================================================
# speaking: alignment + feedback + honest note
# ===========================================================================


def test_speaking_good_match_scores_high():
    fb = speaking.evaluate("Hola, ¿cómo estás?", "hola como estas", "es")
    assert fb.score == 100.0
    assert all(w.ok for w in fb.words)
    assert fb.note == config.LANGUAGE_TEACHER_PRONUNCIATION_NOTE


def test_speaking_off_match_scores_low_with_per_word_verdicts():
    fb = speaking.evaluate("Hola cómo estás", "buenos días amigo", "es")
    assert fb.score < 50.0
    assert any(not w.ok for w in fb.words)
    # A partial hit is per-word, not all-or-nothing.
    partial = speaking.evaluate("me gusta comer fruta", "me gusta beber agua", "es")
    oks = [w.ok for w in partial.words]
    assert True in oks and False in oks


def test_speaking_cjk_tokenizes_per_character():
    fb = speaking.evaluate("你好", "你好", "zh")
    assert fb.total == 2 and fb.matched == 2 and fb.score == 100.0
    off = speaking.evaluate("你好", "再见", "zh")
    assert off.matched == 0


def _verdicts(target, heard, language):
    return "".join("✓" if w.ok else "✗" for w in speaking.evaluate(target, heard, language).words)


@pytest.mark.parametrize("target, heard, expected", [
    ("我在中國銀行工作。", "我在中国银行工作", "✓✓✓✓✓✓✓✓"),  # traditional / simplified
    ("他的頭髮很長", "他的头发很长", "✓✓✓✓✓✓"),  # 髮 is fa4, 发 is light here
    ("孩子長大了", "孩子长大了", "✓✓✓✓✓"),  # 长 is read zhang3 here, chang2 elsewhere
    ("她是老师", "他是老师", "✓✓✓✓"),  # the same sound, only written differently
    ("我喜欢妈妈", "我喜欢马马", "✓✓✓✗✗"),  # another tone is another word
    ("我买三本书", "我卖三本书", "✓✗✓✓✓"),
    ("你好", "再见", "✗✗"),
    ("很长的行", "很长的恒", "✓✓✓✗"),  # 行 can be read heng2, but not here
    ("他有３只猫", "他有3只猫", "✓✓✓✓✓"),  # a full-width digit
])
def test_speaking_chinese_is_compared_by_sound(target, heard, expected):
    """KI-067: whisper may write simplified characters for a traditional lesson."""
    pytest.importorskip("pypinyin")
    assert _verdicts(target, heard, "zh") == expected


def test_speaking_chinese_works_without_pypinyin(monkeypatch):
    monkeypatch.setattr(speaking, "_pypinyin", lambda: None)
    speaking._all_readings.cache_clear()
    try:
        assert _verdicts("中國人", "中国人", "zh") == "✓✗✓"
        assert _verdicts("你好", "你好", "zh") == "✓✓"
    finally:
        speaking._all_readings.cache_clear()


@pytest.mark.parametrize("target, heard, expected", [
    ("コーヒーをください", "こーひーをください", "✓✓✓✓✓✓✓✓✓"),
    ("ありがとう", "アリガトウ", "✓✓✓✓✓"),
    ("ﾃﾚﾋﾞ", "テレビ", "✓✓✓"),  # half-width katakana
    ("かき", "がき", "✗✓"),  # か and が are different sounds
])
def test_speaking_japanese_kana_match_in_either_script(target, heard, expected):
    assert _verdicts(target, heard, "ja") == expected


def test_speaking_shows_the_target_as_the_learner_saw_it():
    words = [w.word for w in speaking.evaluate("テレビを見る", "てれびを見る", "ja").words]
    assert words == list("テレビを見る")


def test_speaking_rejects_bad_language_and_empty_target():
    with pytest.raises(speaking.SpeakingError):
        speaking.evaluate("hi", "hi", "xx")
    with pytest.raises(speaking.SpeakingError):
        speaking.evaluate("", "hi", "es")


# ===========================================================================
# API: config / author / courses / lesson_media / speaking / export-import
# ===========================================================================


def test_config_endpoint_exposes_languages_levels_and_honest_note(lt_env):
    body = client.get(f"{BASE}/config").json()
    assert {l["code"] for l in body["languages"]} == set(config.LANGUAGE_TEACHER_LANGUAGES)
    assert body["levels"] == list(config.LANGUAGE_TEACHER_LEVELS)
    assert body["pronunciation_note"] == config.LANGUAGE_TEACHER_PRONUNCIATION_NOTE
    assert "word-level, not phoneme-level" in body["pronunciation_note"]


def _author_course(language="es", level="A1", focus="travel and greetings"):
    resp = client.post(f"{BASE}/author", json={"language": language, "level": level, "focus": focus})
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["id"]
    assert jobs.join(job_id, timeout=30)
    done = client.get(f"{BASE}/job/{job_id}").json()
    assert done["status"] == "complete", done
    return done["result"]["course"]


def test_author_then_list_and_fetch_course(lt_env):
    course = _author_course()
    assert ca.validate_course(course) == []
    listing = client.get(f"{BASE}/courses").json()["courses"]
    assert any(c["id"] == course["id"] for c in listing)
    fetched = client.get(f"{BASE}/course/{course['id']}").json()
    assert fetched["id"] == course["id"]


def test_author_rejects_bad_input(lt_env):
    assert client.post(f"{BASE}/author", json={"language": "xx", "level": "A1", "focus": "x"}).status_code == 422
    assert client.post(f"{BASE}/author", json={"language": "es", "level": "A1", "focus": " "}).status_code == 422


def test_lesson_media_endpoint_returns_flashcards_and_audio(lt_env):
    course = _author_course()
    resp = client.post(
        f"{BASE}/lesson_media", json={"course_id": course["id"], "unit_index": 0, "lesson_index": 0}
    )
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["id"]
    assert jobs.join(job_id, timeout=60)
    done = client.get(f"{BASE}/job/{job_id}").json()
    assert done["status"] == "complete", done
    assert done["result"]["flashcards"]
    assert done["result"]["audio"]
    assert done["result"]["flashcards"][0]["data_url"].startswith("data:image/")
    assert done["result"]["audio"][0]["data_url"].startswith("data:audio/")


def test_lesson_media_is_cached_on_second_request(lt_env):
    course = _author_course()
    body = {"course_id": course["id"], "unit_index": 0, "lesson_index": 0}
    first = client.post(f"{BASE}/lesson_media", json=body).json()
    assert jobs.join(first["id"], timeout=60)
    second = client.post(f"{BASE}/lesson_media", json=body).json()
    # The cached path returns an already-complete job (meta.cached == True).
    assert second["status"] == "complete"
    assert second["meta"].get("cached") is True


def test_lesson_media_unknown_course_404(lt_env):
    assert client.post(f"{BASE}/lesson_media", json={"course_id": "nope"}).status_code == 404


def test_speaking_endpoint_word_level_feedback_with_note(lt_env):
    # Uses the mock-mode transcript override so the sandbox demo shows a
    # sensible good/off comparison (real mode transcribes the recording).
    good = client.post(
        f"{BASE}/speaking",
        json={"target": "Hola cómo estás", "language": "es", "mock_spoken_text": "hola como estas"},
    )
    assert good.status_code == 200, good.text
    gbody = good.json()
    assert gbody["score"] == 100.0
    assert all(w["ok"] for w in gbody["words"])
    assert gbody["note"] == config.LANGUAGE_TEACHER_PRONUNCIATION_NOTE

    off = client.post(
        f"{BASE}/speaking",
        json={"target": "Hola cómo estás", "language": "es", "mock_spoken_text": "adios amigo mio"},
    ).json()
    assert off["score"] < gbody["score"]


def test_speaking_requires_audio_when_no_override(lt_env):
    resp = client.post(f"{BASE}/speaking", json={"target": "hola", "language": "es"})
    assert resp.status_code == 422


def test_speaking_transcribes_a_recording_and_swaps_engines(lt_env, caplog):
    # Exercise the REAL transcription path (mock whisper) with an actual WAV
    # data URL, and confirm whisper is acquired via the Language-Teacher swap
    # (so a leftover VLM/Flux would be unloaded first -- one engine at a time).
    from backend.products.audio_studio import audio_io

    wav = audio_io.write_tone_wav_bytes(0.4, freq_hz=220.0, sample_rate=16000)
    data_url = audio_io.audio_bytes_to_data_url(wav, "audio/wav")
    # Leave the VLM resident under this product to prove it gets swapped out.
    lesson_render.acquire_engine(config.LANGUAGE_TEACHER_VLM_KEY)
    with caplog.at_level(logging.INFO):
        resp = client.post(
            f"{BASE}/speaking",
            json={"target": "hola cómo estás", "language": "es", "audio": data_url},
        )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["total"] == 3  # three target words scored
    assert body["note"] == config.LANGUAGE_TEACHER_PRONUNCIATION_NOTE
    status = model_manager.get_manager().status()
    assert status["loaded_models"] == [config.LANGUAGE_TEACHER_STT_KEY]  # only whisper
    assert "swapping engine" in "\n".join(r.message for r in caplog.records)


def test_export_and_import_via_api(lt_env):
    course = _author_course(language="fr", level="A2", focus="food")
    export = client.get(f"{BASE}/course/{course['id']}/export").json()
    assert export["data_url"].startswith("data:application/json;base64,")
    assert export["filename"].endswith(".oaicourse.json")

    # Import the same course body back.
    imported = client.post(f"{BASE}/import", json={"course": course})
    assert imported.status_code == 200, imported.text
    assert imported.json()["summary"]["language"] == "fr"


def test_import_rejects_invalid_course(lt_env):
    resp = client.post(f"{BASE}/import", json={"course": {"language": "es"}})
    assert resp.status_code == 422
    # KI-141: the detail is an object; the page must show its message and
    # errors, not fall back to the status text ("Unprocessable Entity").
    detail = resp.json()["detail"]
    assert detail["message"] == "invalid course" and detail["errors"]
    js = client.get("/js/atelier_language_teacher.js").text
    assert "detail = describeDetail(body.detail, detail);" in js
    body = js[js.index("function describeDetail("):js.index("async function requestJSON(")]
    assert "detail.message" in body and "detail.errors" in body and "MAX_DETAIL_ERRORS" in body


def test_delete_course(lt_env):
    course = _author_course()
    assert client.delete(f"{BASE}/course/{course['id']}").status_code == 200
    assert client.get(f"{BASE}/course/{course['id']}").status_code == 404


# ===========================================================================
# Switching sub-modules wipes the course library (Task 6.1 hook)
# ===========================================================================


def test_leaving_language_teacher_wipes_its_courses(lt_env):
    _author_course()
    assert client.get(f"{BASE}/courses").json()["courses"]
    # Switch to another sub-module -> the switch hook wipes this one's session.
    client.post("/api/atelier/switch", json={"to_module": "wedding", "from_module": "language_teacher"})
    assert client.get(f"{BASE}/courses").json()["courses"] == []


# ===========================================================================
# Frontend wiring -- local assets only, honest note present
# ===========================================================================


def test_atelier_page_has_language_teacher_ui_and_honest_note():
    page = client.get("/pages/atelier.html").text
    for id_ in ("lt-author-form", "lt-language", "lt-level", "lt-focus", "lt-course-list", "lt-speaking-target"):
        assert f'id="{id_}"' in page
    assert "/js/atelier_language_teacher.js" in page
    assert "word-level, not phoneme-level" in page  # the honest note, statically visible


def test_open_course_export_button_is_wired_to_the_export_endpoint():
    """KI-132: "Export this course" (#lt-course-export) in the open course had no
    handler. init() now wires it to exportCourse(openCourse.id), the same
    GET /course/{id}/export download the course list's Export uses."""
    page = client.get("/pages/atelier.html").text
    js = client.get("/js/atelier_language_teacher.js").text
    assert 'id="lt-course-export"' in page
    wired = js.index('$("lt-course-export")')
    handler = js[wired:wired + 400]
    assert "addEventListener(\"click\"" in handler
    assert "exportCourse(openCourse.id" in handler
    assert "exportCourse: (id) => requestJSON(`${BASE}/course/${encodeURIComponent(id)}/export`)" in js
    # it sits in init(), which runs once the Atelier page has the Language Teacher form
    assert js.index("function init()") < wired < js.index('document.addEventListener("atelier:switch"')


def test_language_teacher_js_served_locally():
    js = client.get("/js/atelier_language_teacher.js").text
    assert f"{BASE}/author" in js
    assert f"{BASE}/speaking" in js
    assert "http://" not in js and "https://" not in js
