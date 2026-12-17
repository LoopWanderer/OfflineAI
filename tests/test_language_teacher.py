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
import copy
import json
import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import comfy_driver, config, idle_policy, job_context, model_manager, resource_monitor, session
from backend.main import app
from backend.products.atelier.language_teacher import course_author as ca
from backend.products.atelier.language_teacher import exercises, jobs, lesson_render, speaking, wording
from backend.products.audio_studio import tts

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


# The right answers to the Spanish mock course's three exercises.
SOLVED_ES = '{"1": ["hola"], "2": ["agua"], "3": ["libro"]}'

# The English title, description and headings of the mock course, asked for at the end (KI-246).
HEADINGS_ES = {"title": "First Steps in Spanish", "description": "You learn to say hello.", "units": [
    {"title": "Saying Hello", "lessons": ["Greetings and Thanks"]},
    {"title": "Things Around You", "lessons": ["Food and Books"]}]}

# What the real model wrote in the hardware checks of 2026-12-16, shortened.
REAL = json.loads((Path(__file__).parent / "data" / "atelier_real_answers.json").read_text(encoding="utf-8"))
REAL_COURSES = REAL["courses"]


def _write_course(replies, language="es", level="A1", **options):
    """(the finished course, the stub) for a model that gives these replies."""
    stub = StubClient([r if isinstance(r, str) else json.dumps(r, ensure_ascii=False) for r in replies])
    author = ca.VLMCourseAuthor(stub, **options)
    return asyncio.run(author.author(ca.CourseSpec(language, level, "greetings"))), stub


def _asked(stub):
    """What each request of the author's was about."""
    kinds = {"Write a course": "course", "These parts of": "fields", "Solve these": "solve", "A course teaches": "headings"}
    return ["units" if "missing unit(s)" in m[-1]["content"] else next(
        (kind for start, kind in kinds.items() if m[-1]["content"].startswith(start)), "course again")
        for m in stub.calls]


def _all_items(course, kind):
    return [i for u in course["units"] for l in u["lessons"] for i in l["items"] if i["type"] == kind]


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
    course, stub = _write_course([_valid_course_json(), SOLVED_ES, HEADINGS_ES])
    assert ca.validate_course(course) == []
    assert course["id"].startswith("course-")
    assert _asked(stub) == ["course", "solve", "headings"]


def test_vlm_author_auto_retries_with_the_error_in_the_reprompt():
    # First reply is malformed (empty units); second is valid. The retry must
    # carry the validation error text (the auto-retry contract).
    bad = '{"language":"es","level":"A1","focus":"x","title":"t","description":"","units":[]}'
    course, stub = _write_course([bad, _valid_course_json(), SOLVED_ES, HEADINGS_ES], max_retries=2)
    assert ca.validate_course(course) == []
    assert _asked(stub) == ["course", "course again", "solve", "headings"]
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
# KI-199: flashcards are drawn from English descriptions
# ===========================================================================


@pytest.mark.parametrize("key", [k for k in REAL_COURSES if k != "en_A1"])
def test_picture_descriptions_in_other_languages_are_caught(key):
    """KI-199: FLUX understands English only, and the model wrote these in the language taught."""
    prompts = [i["flashcard_prompt"] for i in _all_items(REAL_COURSES[key], "vocab")]
    assert prompts and all(wording.picture_problem(p) for p in prompts), prompts


@pytest.mark.parametrize("prompt", [
    "Ein Abschiedsgruß", "Rotes Auto", "Grand chien", "Perro marrón", "Koffer", "青空を飛ぶ飛行機",
    "Un hombre saluda a su amigo en la estación", "L'homme boit de l'eau", "Мужчина, который у вас есть.",
])
def test_a_picture_description_must_show_that_it_is_english(prompt):
    assert "English" in wording.picture_problem(prompt)


@pytest.mark.parametrize("prompt", [
    "A red fruit with a green stem.", "A bird with white meat and yellow skin.",
    "Two people waving at each other on a street", "A cup of café au lait on a table",
    "A man reads a newspaper at a table", "A child writing with a red pencil", "A postman delivering letters",
    "An open suitcase full of clothes, no text in the image", "A glass of water, without any words or letters.",
])
def test_good_picture_descriptions_are_left_alone(prompt):
    assert wording.picture_problem(prompt) is None
    assert wording.picture_prompt(prompt, "thing") == prompt


@pytest.mark.parametrize("prompt", [
    "A sign at a bus stop saying 'Promotion'", "A poster with the word hello", "A shop with a sign",
    "A notebook with the letters A, B and C", "A poster that reads Welcome", "A wall with writing on it", 'A card with "welcome" on it',
])
def test_a_picture_description_must_not_ask_for_lettering(prompt):
    assert "sign, letters or words" in wording.picture_problem(prompt)


def test_a_lesson_about_signs_may_show_one():
    assert wording.picture_problem("A round traffic sign beside a road", "sign") is None


def test_greetings_are_drawn_as_a_scene():
    """KI-199: "Guten Tag" became a puppy. A greeting on its own can't be drawn."""
    assert "drawn" in wording.picture_problem("A friendly greeting for the morning")
    for meaning in ("Hello", "good morning", "Good evening", "goodbye", "Thank you!", "see you (informal)"):
        scene = wording.picture_prompt("A bright sun in the sky", meaning)
        assert wording.picture_problem(scene, meaning) is None, scene
        assert wording._BEINGS.search(scene), scene
    # A scene of the model's own is kept, and a thing isn't made into a greeting.
    assert wording.picture_prompt("Two friends hugging in a park", "hello") == "Two friends hugging in a park"
    assert "waving" not in wording.picture_prompt("", "highway")


def test_flashcards_are_drawn_on_light_grey():
    """KI-223: on a plain white background many come out soft, as the logo marks did (KI-102)."""
    prompt = lesson_render._flashcard_params("An open book")["title:Positive Prompt"]["text"]
    assert prompt.startswith("An open book. ") and "solid flat light grey background" in prompt
    assert "white" not in prompt and "no letters" in prompt


def test_a_lesson_of_an_older_course_gets_english_pictures():
    """Exported courses keep their descriptions; the cards are drawn from new ones."""
    course = ca.course_from_json(json.dumps(REAL_COURSES["ru_A1"]))
    cards = lesson_render.flashcard_requests(course["units"][0]["lessons"][0], "ru")
    assert [c.prompt for c in cards] == [
        f"a simple, clear picture of {w}" for w in ("parents", "children", "brother", "sister")]
    assert [c.term for c in cards] == ["родители", "дети", "брат", "сестра"]


# ===========================================================================
# KI-220: every field in its language
# ===========================================================================


@pytest.mark.parametrize("key", list(REAL_COURSES))
def test_the_real_courses_have_language_faults(key):
    """KI-220: all of them passed the check and none explained itself in English
    (the English one had Russian in it)."""
    course = REAL_COURSES[key]
    assert ca.validate_course(course) == []
    faults = " ".join(ca.language_faults(course))
    expected = ("items[0].translation", "items[1].text", "items[3].exercise") if key == "en_A1" else (
        "title: must be in English", "description: must be in English", ".flashcard_prompt")
    assert all(e in faults for e in expected), faults


@pytest.mark.parametrize("key", list(REAL_COURSES))
def test_courses_exported_earlier_still_import(key):
    course = ca.course_from_json(json.dumps(REAL_COURSES[key], ensure_ascii=False))
    assert course["title"] == REAL_COURSES[key]["title"]
    assert _all_items(course, "exercise") == [
        {**i, "index": n} for n, i in (
            (n, i) for u in REAL_COURSES[key]["units"] for l in u["lessons"]
            for n, i in enumerate(l["items"])) if i["type"] == "exercise"]


@pytest.mark.parametrize("language", list(config.LANGUAGE_TEACHER_LANGUAGES))
def test_a_course_in_the_right_languages_has_no_faults(language):
    assert ca.language_faults(ca.build_mock_course(ca.CourseSpec(language, "A1", "food"))) == []


@pytest.mark.parametrize("text", [
    "Market Basics", "Fruits and Vegetables", "At the café", "Use der, die or das before a noun.",
    "The verb 'быть' is usually left out: 'Я студент'.", "The て-form connects two verbs.",
    "Nouns have one of three genders: 'der', 'die' or 'das'.", "climate protection", "Hotel",
    # A list of the words it is about doesn't make a note Spanish or German.
    "Definite Articles (el, la, los, las)", "Articles: der, die, das", "Definite articles der, die, das",
    "Masculine: el, un. Feminine: la, una.", "Articles el and la", "Definite article: el",
])
def test_english_texts_are_not_mistaken(text):
    assert not wording.is_not_english(text)


@pytest.mark.parametrize("text, language, wrong", [
    ("Ich packe meinen Koffer.", "de", False), ("I am packing my suitcase.", "de", True),
    ("¡Voy a visitar la ciudad!", "es", False), ("Je veux un café.", "fr", False),
    ("Я хочу купить яблоко.", "en", True), ("I want to buy an apple.", "en", False),
    ("Мой брат живет здесь.", "ru", False), ("My brother lives here.", "ru", True),
    ("我喜欢吃苹果。", "zh", False), ("りんごが好きです。", "zh", True),
    ("りんごが好きです。", "ja", False), ("Hola", "ja", True),
])
def test_the_language_of_a_sentence(text, language, wrong):
    assert wording.is_not_in(text, language, sentence=True) is wrong


def test_the_prompt_names_the_language_of_every_field():
    german = ca.build_authoring_messages(ca.CourseSpec("de", "A1", "travel"))[-1]["content"]
    for field in ("'title'", "'explanation'", "'translation'", "'hint'", "'flashcard_prompt'"):
        assert field in german[german.index("- In English:"):german.index("- In German:")]
    for field in ("'term'", "'example'", "'text'", "'sentence'", "'answer'"):
        assert field in german[german.index("- In German:"):german.index("PICTURES:")]
    assert "Two people waving" in german and "Never ask for a sign" in german
    # The owner's answer V: the English course is in simple English only.
    english = ca.build_authoring_messages(ca.CourseSpec("en", "A1", "travel"))[-1]["content"]
    assert "Never write a word of another language" in english
    assert "explained in short, simple English" in english
    assert "its meaning in English" not in english and '"translate"' not in english


def _spanish_where_english_belongs():
    """The mock course with what the real model gets wrong in every first answer (KI-246)."""
    course = ca.build_mock_course(ca.CourseSpec("es", "A1", "greetings"))
    course.update(title="Primeros pasos en español", description="Este curso te ayudará a saludar.")
    course["units"][0].update(title="Saludos y despedidas")
    course["units"][0]["lessons"][0].update(title="¡Hola! ¿Cómo estás?")
    return course


def test_the_headings_are_asked_for_on_their_own():
    """KI-246: the course was written two or three times over for its headings, and kept
    "Unit 1" when they came back in Spanish once more."""
    course, stub = _write_course([_spanish_where_english_belongs(), SOLVED_ES, HEADINGS_ES])
    assert _asked(stub) == ["course", "solve", "headings"]
    assert (course["title"], course["description"]) == ("First Steps in Spanish", "You learn to say hello.")
    assert [(u["title"], [l["title"] for l in u["lessons"]]) for u in course["units"]] == [
        ("Saying Hello", ["Greetings and Thanks"]), ("Things Around You", ["Food and Books"])]
    # The request tells what the lessons teach by its meaning: no Spanish to carry on in.
    request = stub.calls[2][-1]["content"]
    assert "hello; thank you; water" in request and "hola" not in request.lower()
    assert "Saludos" not in request and "in ENGLISH" in request


def test_headings_that_stay_wrong_are_replaced_by_plain_ones():
    spanish = {"title": "Primeros pasos en español", "description": "You learn to say hello.", "units": [
        {"title": "Saludos y despedidas", "lessons": ["Greetings and Thanks"]}, {"title": "Unit 2: Around You"}]}
    course, stub = _write_course([_spanish_where_english_belongs(), SOLVED_ES, spanish, "no"])
    assert _asked(stub) == ["course", "solve", "headings", "headings"]  # once more, not for ever
    assert course["title"] == "Spanish A1: greetings"
    assert course["description"] == "You learn to say hello."  # what was right is kept
    assert [u["title"] for u in course["units"]] == ["Unit 1", "Around You"]
    assert course["units"][0]["lessons"][0]["title"] == "Greetings and Thanks"
    assert ca.validate_course(course) == []


def test_a_correction_asks_only_for_the_wrong_fields():
    """KI-246: one wrong word cost a whole new course, 12 to 40 s."""
    wrong = _spanish_where_english_belongs()
    items = wrong["units"][0]["lessons"][0]["items"]
    word = items[0]
    grammar = next(i for i in items if i["type"] == "grammar")
    right = word["translation"]
    word["translation"] = "un saludo para los amigos y la familia"
    grammar["explanation"] = "Los sustantivos en español tienen género y número."
    course, stub = _write_course([
        wrong, {"1": right, "2": "Los sustantivos tienen género."},  # the second is still Spanish
        {"1": "Spanish nouns are masculine or feminine."}, SOLVED_ES, HEADINGS_ES])
    assert _asked(stub) == ["course", "fields", "fields", "solve", "headings"]
    first, second = (stub.calls[n][-1]["content"] for n in (1, 2))
    assert "un saludo para los amigos" in first and "Los sustantivos en español" in first
    assert "gracias" not in first and len(first) < 1500  # the rest of the course isn't sent
    assert len(stub.calls[1]) == 2
    assert "un saludo" not in second and "Los sustantivos" in second  # only what is still wrong
    assert _all_items(course, "vocab")[0]["translation"] == right
    assert _all_items(course, "grammar")[0]["explanation"] == "Spanish nouns are masculine or feminine."


def test_a_wrong_exercise_is_written_again_alone():
    wrong = ca.build_mock_course(ca.CourseSpec("es", "A1", "greetings"))
    item = next(i for i in wrong["units"][0]["lessons"][0]["items"] if i.get("exercise_type") == "multiple_choice")
    item.pop("answer")
    number = [i for i in _all_items(wrong, "exercise")].index(item)
    again = {"exercise_type": "multiple_choice", "question": "Which word means 'water'?",
             "choices": ["agua", "libro", "hola"], "answer": "A"}
    course, stub = _write_course([wrong, {"1": again}, SOLVED_ES, HEADINGS_ES])
    assert _asked(stub) == ["course", "fields", "solve", "headings"]
    assert "'answer' must be a string" in stub.calls[1][-1]["content"]
    assert _all_items(course, "exercise")[number]["answer"] == "agua"


def test_an_incomplete_item_does_not_cost_the_course():
    """A word without its meaning is asked for, and left out when that doesn't help."""
    wrong = ca.build_mock_course(ca.CourseSpec("es", "A1", "greetings"))
    items = wrong["units"][0]["lessons"][0]["items"]
    items[1].pop("translation")
    items[2].pop("flashcard_prompt")
    items.append("a note")
    course, stub = _write_course([wrong, "no", "no", SOLVED_ES, HEADINGS_ES])
    assert _asked(stub)[:3] == ["course", "fields", "fields"]
    assert [i["term"] for i in course["units"][0]["lessons"][0]["items"] if i["type"] == "vocab"] == ["hola", "agua"]
    assert _all_items(course, "vocab")[1]["flashcard_prompt"] == "a simple, clear picture of water"
    assert ca.validate_course(course) == []


def _with_empty_lessons(course, count=4, items=()):
    """The same course, each unit with `count` more lessons that hold nothing."""
    course = copy.deepcopy(course)
    for unit in course["units"]:
        unit["lessons"] += [{"title": f"Lección {n}", "items": list(items)} for n in range(count)]
    return course


def test_empty_lessons_do_not_cost_the_course():
    """KI-254: two good lessons and four with `"items": []`, three times the same, and
    the page said that the course could not be written. Each reply comes once here: a
    second request for the whole course would find none."""
    whole = ca.build_mock_course(ca.CourseSpec("es", "A1", "greetings"))
    lessons = [len(unit["lessons"]) for unit in whole["units"]]
    for empty in (_with_empty_lessons(whole), _with_empty_lessons(whole, 1, ["a note"]),
                  _with_empty_lessons(whole, 2, [{"type": "song", "text": "La la"}])):
        course, stub = _write_course([empty, SOLVED_ES, HEADINGS_ES])
        assert _asked(stub) == ["course", "solve", "headings"]
        assert [len(unit["lessons"]) for unit in course["units"]] == lessons
        assert ca.validate_course(course) == []

    # As on the card: one unit only. What is missing is asked for, and nothing else.
    half = _with_empty_lessons({**whole, "units": whole["units"][:1]})
    course, stub = _write_course([half, _with_empty_lessons({"units": whole["units"][1:]}), SOLVED_ES, HEADINGS_ES])
    assert _asked(stub) == ["course", "units", "solve", "headings"]
    assert [len(unit["lessons"]) for unit in course["units"]] == lessons
    assert "gracias" in stub.calls[1][-1]["content"]  # the good lessons were kept

    # A unit that holds nothing goes with its lessons, and is asked for too.
    gone = copy.deepcopy(whole)
    gone["units"][1]["lessons"] = [{"title": "x", "items": []}, {"title": "y"}]
    course, stub = _write_course([gone, {"units": whole["units"][1:]}, SOLVED_ES, HEADINGS_ES])
    assert _asked(stub) == ["course", "units", "solve", "headings"] and len(course["units"]) == 2


def test_a_course_of_empty_lessons_only_is_asked_for_again():
    whole = ca.build_mock_course(ca.CourseSpec("es", "A1", "greetings"))
    hollow = copy.deepcopy(whole)
    for unit in hollow["units"]:
        unit["lessons"] = [{"title": "Lesson 1", "items": []}]
    course, stub = _write_course([hollow, whole, SOLVED_ES, HEADINGS_ES])
    assert _asked(stub) == ["course", "course again", "solve", "headings"] and len(course["units"]) == 2
    assert "items list is empty" in str(stub.calls[1])  # it is told what was wrong
    with pytest.raises(ca.CourseAuthoringError):
        _write_course([hollow, hollow, hollow])


def test_an_english_course_keeps_its_own_headings():
    """They are in the right language from the start, so nothing is asked for."""
    _, stub = _write_course([_valid_course_json("en"), "no", "no"], language="en")
    assert _asked(stub) == ["course", "solve", "solve"]


def _ja_exercises():
    """Two exercises a Japanese course was asked to write again (the card, DV-389)."""
    return [{"type": "exercise", "exercise_type": "translate", "question": "行きましょう。", "answer": "Let's go."},
            {"type": "exercise", "exercise_type": "translate", "question": "飛行機", "answer": "plane"}]


def _put_right(reply, items, key="exercise", problem="must be in English", language="ja"):
    """How many of the items' fields the reply put right."""
    wrong = [ca.corrections.WrongField(item, key, problem) for item in items]

    def is_right(item, key):
        if key == "exercise":
            exercises.settle(item)
        return key not in dict(ca._item_faults(item, language))

    return ca.corrections.apply_fields(reply, wrong, is_right, config.LANGUAGE_TEACHER_LANGUAGES[language])


NUMBERED_LINES = """1. {"exercise_type": "translate", "question": "Let's go.", "answer": "お行きましょう。", "hint": "The sentence means 'Let's go.'"}
2. {"exercise_type": "translate", "question": "plane", "answer": "飛行機", "hint": "The word means 'plane.'"}"""


def test_answers_in_numbered_lines_are_read_by_their_numbers():
    """KI-255: only the first object was read, it has no number, and both were lost."""
    for reply in (NUMBERED_LINES, f"```json\n{NUMBERED_LINES}\n```",
                  NUMBERED_LINES.replace("1. {", "1) an exercise: {\n  ").replace("\n2.", "\n\n 2:")):
        items = _ja_exercises()
        assert _put_right(reply, items) == 2, reply
        assert [i["answer"] for i in items] == ["お行きましょう。", "飛行機"]
    # Each goes where its number says, and one that can't be read takes no other along.
    first, second = NUMBERED_LINES.splitlines()
    items = _ja_exercises()
    assert _put_right(second, items) == 1 and [i["answer"] for i in items] == ["Let's go.", "飛行機"]
    items = _ja_exercises()
    assert _put_right(first.replace('"question": ', '"question" ') + "\n" + second, items) == 1
    assert items[1]["answer"] == "飛行機"
    words = [{"type": "vocab", "term": "海", "translation": "海"}, {"type": "vocab", "term": "空", "translation": "空"}]
    assert _put_right('1. "sea"\n2. "sky"', words, "translation") == 2
    assert [w["translation"] for w in words] == ["sea", "sky"]
    # The shape that was asked for, over several lines, as before.
    items = _ja_exercises()
    one, two = (line.split(". ", 1)[1] for line in (first, second))
    assert _put_right(f'{{\n  "1": {one},\n  "2": {two}\n}}', items) == 2


def test_numbered_lines_without_quotes_are_read_when_they_are_just_the_answers():
    def put(reply):
        words = [{"type": "vocab", "term": "海", "translation": "海"}, {"type": "vocab", "term": "空", "translation": "空"}]
        return _put_right(reply, words, "translation"), [w["translation"] for w in words]

    for reply in ("1. sea\n2. sky", "```\n2) sky\n\n1) sea\n```", '1. "sea"\n2. sky',
                  '1. {"translation": "sea"}\n2. {"translation": "sky"}', '{"1": {"translation": "sea"}, "2": "sky"}'):
        assert put(reply) == (2, ["sea", "sky"]), reply
    for reply in ("Here they are:\n1. sea\n2. sky", "1. sea\n2. sky\n3. cloud", "1. sea", "1. sea\n1. sky",
                  "1. sea\n2. sky\nBoth are in English now.", '1. {"example": "sea"}\n2. {"translation": "sky", "note": "x"}'):
        assert put(reply) == (0, ["海", "空"]), reply


def test_an_answer_without_a_number_is_not_guessed_into_a_field():
    alone = NUMBERED_LINES.splitlines()[1].split(". ", 1)[1]
    items = _ja_exercises()
    assert _put_right(alone, items) == 0 and items == _ja_exercises()
    assert _put_right(alone, items[1:]) == 1 and items[1]["answer"] == "飛行機"  # only one was asked for


def test_the_apps_own_question_is_not_an_answer():
    """KI-255: "the meaning of 'café au lait', in English. It must be in English." became
    the translation, because it is English."""
    def answer(text, term="café au lait", key="translation", **more):
        item = {"type": "vocab", "term": term, "translation": "café avec du lait", **more}
        fixed = _put_right(json.dumps({"1": text}), [item], key, language="fr")
        assert fixed == (item.get(key) == text)
        return fixed

    for echo in ("the meaning of 'café au lait', in English. It must be in English.",
                 "The meaning of “café au lait” in English", "the meaning of café au lait",
                 "It must be in English.", "must be in English"):
        assert answer(echo) == 0, echo
    for good in ("coffee with milk", "milk coffee", "a coffee with milk in it"):
        assert answer(good) == 1, good
    # Words of the question can be the right answer to it.
    assert answer("restaurant", term="restaurant") == 1
    assert answer("in English", term="en anglais") == 1
    assert answer("the meaning", term="la signification") == 1
    assert answer("English", term="anglais") == 1
    note = {"type": "grammar", "title": "Adjectives", "explanation": "Les adjectifs suivent le nom."}
    echo = "The explanation of the grammar note 'Adjectives', in English."
    assert _put_right(json.dumps({"1": echo}), [note], "explanation", language="fr") == 0
    assert _put_right(json.dumps({"1": "Adjectives follow the noun."}), [note], "explanation", language="fr") == 1


def test_a_correction_that_helps_nothing_leaves_its_answer_in_the_log(caplog):
    """Eight of 24 did in DV-389, and nobody knows what most of them looked like."""
    wrong = ca.build_mock_course(ca.CourseSpec("es", "A1", "greetings"))
    wrong["units"][0]["lessons"][0]["items"][1]["translation"] = "una fórmula de cortesía para saludar"
    with caplog.at_level(logging.INFO):
        _write_course([wrong, "Sorry,\nI can't." + "!" * 3000, '{"1": "a greeting"}', SOLVED_ES, HEADINGS_ES])
    said = [r.getMessage() for r in caplog.records if "the reply was" in r.getMessage()]
    assert len(said) == 1 and r"Sorry,\nI can't.!!" in said[0] and len(said[0]) < 1700


def test_a_question_sent_back_is_asked_again_and_then_left_out():
    """The word goes in the end, rather than with the app's own words as its meaning."""
    wrong = ca.build_mock_course(ca.CourseSpec("es", "A1", "greetings"))
    wrong["units"][0]["lessons"][0]["items"][1]["translation"] = "una fórmula de cortesía para saludar"
    echo = '{"1": "the meaning of \'hola\', in English. It must be in English."}'
    term = wrong["units"][0]["lessons"][0]["items"][1]["term"]
    course, stub = _write_course([wrong, echo.replace("hola", term), echo.replace("hola", term), SOLVED_ES, HEADINGS_ES])
    assert _asked(stub)[:3] == ["course", "fields", "fields"]
    assert "must be in English" not in json.dumps(course)
    assert term not in [i["term"] for i in _all_items(course, "vocab")]
    course, stub = _write_course([wrong, echo.replace("hola", term), '{"1": "a greeting"}', SOLVED_ES, HEADINGS_ES])
    assert "a greeting" in [i["translation"] for i in _all_items(course, "vocab")]


def test_a_wrong_picture_description_alone_costs_no_second_try():
    """It is made from the word's meaning; writing the course again takes up to a minute."""
    wrong = ca.build_mock_course(ca.CourseSpec("es", "A1", "greetings"))
    wrong["units"][0]["lessons"][0]["items"][2]["flashcard_prompt"] = "Un vaso de agua"
    course, stub = _write_course([wrong, SOLVED_ES, HEADINGS_ES])
    assert _asked(stub) == ["course", "solve", "headings"]
    assert _all_items(course, "vocab")[2]["flashcard_prompt"] == "a simple, clear picture of water"


def test_a_unit_that_lost_everything_is_asked_for_again():
    """It counted as present, and the course ended up with one unit."""
    whole = ca.build_mock_course(ca.CourseSpec("es", "A1", "greetings"))
    broken = copy.deepcopy(whole)
    broken["units"][1]["lessons"][0]["items"] = [{"type": "example", "text": "I am here.", "translation": "Я здесь"}]
    course, stub = _write_course([broken, "no", "no", {"units": whole["units"][1:]}, SOLVED_ES, HEADINGS_ES])
    assert len(course["units"]) == 2
    assert _asked(stub) == ["course", "fields", "fields", "units", "solve", "headings"]


def test_what_stays_in_the_wrong_language_is_taken_out():
    """The model keeps at it: the course still comes out, without the wrong parts."""
    course, _ = _write_course([REAL_COURSES["de_C1"]], language="de", level="C1")
    assert course["title"] == "German C1: greetings"
    assert [u["title"] for u in course["units"]] == ["Unit 1", "Unit 2"]  # "Verkehrsentwicklung" too
    assert [i["term"] for i in _all_items(course, "vocab")] == ["Klimaschutz", "Förderung"]
    assert all(wording.picture_problem(i["flashcard_prompt"]) is None for i in _all_items(course, "vocab"))
    assert ca.language_faults(course) == []


@pytest.mark.parametrize("replies, language", [
    (["no", '{"units": []}', "no"], "es"),
    ([REAL_COURSES["en_A1"]], "en"),  # Russian to the end: no words left
])
def test_a_failed_course_is_explained_in_plain_words(replies, language):
    with pytest.raises(ca.CourseAuthoringError) as failed:
        _write_course(replies, language=language)
    assert str(failed.value) == ca.NO_COURSE
    assert not set("[]{}_'") & set(str(failed.value))


def test_the_missing_unit_is_asked_for():
    """KI-220: the prompt asks for two or three units, and most courses had one."""
    whole = ca.build_mock_course(ca.CourseSpec("es", "A1", "greetings"))
    half = {**whole, "units": whole["units"][:1]}
    course, stub = _write_course([half, whole, SOLVED_ES])  # it sent the first unit along again
    assert [u["title"] for u in course["units"]] == ["Unit 1 — First words", "Unit 2 — Everyday things"]
    assert "Now write the 1 missing unit(s)" in stub.calls[1][-1]["content"]
    assert "gracias" in stub.calls[1][-1]["content"]  # what was taught already

    # It sends the first unit along emptied (3 of the 9 such requests on the card).
    shell = {**whole["units"][0], "lessons": [{"title": "Lesson 1", "items": []}]}
    course, stub = _write_course([half, {"units": [shell, whole["units"][1]]}, SOLVED_ES, HEADINGS_ES])
    assert _asked(stub) == ["course", "units", "solve", "headings"] and len(course["units"]) == 2

    # Two units that both lost their titles are still two units.
    first, second = REAL_COURSES["de_C1"]["units"]
    plain = {**REAL_COURSES["de_C1"], "units": [first]}
    course, _ = _write_course([plain, "no", "no", {"units": [second]}], language="de", level="C1")
    assert [u["title"] for u in course["units"]] == ["Unit 1", "Unit 2"]

    # Without an answer to that, the short course is still a course.
    course, _ = _write_course([half, "no", "no", '{"1": ["hola"], "2": ["agua"]}'])
    assert len(course["units"]) == 1 and len(_all_items(course, "exercise")) == 2


def test_the_page_is_told_what_the_author_is_doing():
    phases = []
    stub = StubClient(["no", _valid_course_json(), SOLVED_ES, json.dumps(HEADINGS_ES)])
    asyncio.run(ca.VLMCourseAuthor(stub).author(ca.CourseSpec("es", "A1", "x"), on_phase=phases.append))
    assert phases == ["Correcting the course…", "Checking the exercises…", "Writing the headings…"]


# ===========================================================================
# KI-220: exercises with one right answer
# ===========================================================================


def _tidy(language="de", **item):
    name = config.LANGUAGE_TEACHER_LANGUAGES[language]
    return exercises.tidy({"type": "exercise", **item}, language, name)


def test_the_gap_is_where_the_answer_goes():
    made = _tidy(exercise_type="fill_blank", sentence="Ich packe meinen Koffer.", answer="koffer",
                 hint="I am packing my suitcase.")
    assert made["question"] == "Ich packe meinen ___."
    assert (made["instruction"], made["hint"]) == ("Fill in the gap.", "I am packing my suitcase.")
    for sentence, answer in (
        ("Ich packe meinen Koffer.", "Hotel"),  # not in the sentence
        ("Der Koffer ist mein Koffer.", "Koffer"),  # there twice
        ("Ich bin ___.", "bin müde"),  # written twice once filled in
        ("Ich ___ nach ___.", "fahre"),  # two gaps
        ("Koffer", "Koffer"),  # nothing left to go by
    ):
        assert _tidy(exercise_type="fill_blank", sentence=sentence, answer=answer) is None, sentence


def test_faulty_exercises_of_the_real_courses_are_dropped():
    def tidied(key):
        language = key[:2]
        return [exercises.tidy(i, language, config.LANGUAGE_TEACHER_LANGUAGES[language])
                for i in _all_items(REAL_COURSES[key], "exercise")]
    assert tidied("ru_A1") == [None]  # "Моя сестра ___ студентка.", answer "сестра"
    assert tidied("ja_A1") == [None]  # the answer stands in the question
    assert tidied("en_A1") == [None, None]  # Russian
    translate, choice = tidied("de_C1")
    assert translate is None  # a whole sentence, which can be put in many ways
    assert choice["question"] == "Die Stadt ___ den Einsatz von Öffentlichen Verkehrsmitteln."
    assert choice["choices"] == ["fördert", "unterstützt", "verbietet"]
    # A gap with choices is multiple choice; the page showed a text box and no choices.
    assert tidied("zh_A1")[0]["exercise_type"] == "multiple_choice"


def test_multiple_choice_has_one_right_option():
    question = {"exercise_type": "multiple_choice", "question": "Which word means 'suitcase'?"}
    assert _tidy(**question, choices=["Koffer", "Hotel"], answer="koffer")["answer"] == "Koffer"
    assert _tidy(**question, choices=["Koffer", "Hotel"], answer="B")["answer"] == "Hotel"
    assert _tidy(**question, choices=["Koffer", "koffer!", "Hotel"], answer="Koffer") is None
    assert _tidy(**question, choices=["Koffer", "Hotel"], answer="Flughafen") is None
    assert _tidy(**question, choices=["Koffer"], answer="Koffer") is None


def test_an_english_course_has_nothing_to_translate():
    assert _tidy("en", exercise_type="translate", question="яблоко", answer="apple") is None
    made = _tidy("en", exercise_type="fill_blank", sentence="I buy an apple.", answer="apple",
                 hint="An apple is a red fruit.")
    assert "hint" not in made  # it gives the answer away


def test_the_model_solves_the_exercises_without_the_answers():
    asked = [
        _tidy(exercise_type="fill_blank", sentence="Ich packe meinen Koffer.", answer="Koffer"),
        _tidy(exercise_type="multiple_choice", question="Which word means 'suitcase'?",
              choices=["Koffer", "Hotel", "Ticket"], answer="Koffer"),
    ]
    prompt = exercises.solving_prompt(asked, "German", "A1")
    assert "1. Fill in the gap. Ich packe meinen ___." in prompt
    assert "packe meinen Koffer" not in prompt and '"answer"' not in prompt
    options = {chr(65 + i): c for i, c in enumerate(exercises._shuffled(
        asked[1]["choices"], asked[1]["question"]))}
    right = next(letter for letter, c in options.items() if c == "Koffer")
    other = next(letter for letter, c in options.items() if c == "Hotel")
    for given, kept in (
        ({1: ["Koffer"], 2: [right]}, [True, True]),
        ({1: ["Ich packe meinen koffer."], 2: [f"{right}) Koffer"]}, [True, True]),
        ({1: ["Koffer", "Rucksack"], 2: [right, other]}, [False, False]),  # a second right answer
        ({1: ["Rucksack"], 2: [other]}, [False, False]),  # another answer
        ({1: ["Koffer"]}, [True, False]),  # no answer
        (None, [False, False]),
    ):
        assert exercises.keep_solved(asked, given) == kept, given
    assert exercises.parse_solutions('Sure: {"1": ["Koffer"], "2": "B"}') == {1: ["Koffer"], 2: ["B"]}
    assert exercises.parse_solutions("no") is None


def test_a_lesson_never_ends_up_without_an_exercise():
    """Dropped ones are replaced by one made from the lesson's own words."""
    course, _ = _write_course([_valid_course_json(), '{"1": ["hola", "buenas"], "2": ["pan"], "3": []}'])
    made = _all_items(course, "exercise")
    assert len(made) == 2  # one per lesson
    for item in made:
        meaning = item["question"].split("“")[1].split("”")[0]
        by_meaning = {i["translation"]: i["term"] for i in _all_items(course, "vocab")}
        assert by_meaning[meaning] == item["answer"]
        assert item["choices"].count(item["answer"]) == 1 and len(item["choices"]) == 3
    assert all(l["items"] for u in course["units"] for l in u["lessons"])
    # Words whose meanings overlap don't stand against each other.
    assert exercises.from_vocabulary([{"term": "a", "translation": "good"}, {"term": "b", "translation": "good day"}], []) is None


def test_the_page_shows_the_instruction_and_the_hint():
    js = client.get("/js/atelier_language_teacher.js").text
    body = js[js.index("function renderExercise("):js.index("function prepareMedia(")]
    assert "item.instruction" in body and "item.hint" in body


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


def test_two_words_with_the_same_description_both_get_their_picture(lt_env, tmp_path):
    """KI-243: "hello" and "goodbye" were both "Two people waving at each other on a
    street", and the second card failed."""
    same = "Two people waving at each other on a street"
    requests = [lesson_render.FlashcardRequest(id=f"v{i}", item_index=i, term=t, prompt=same)
                for i, t in enumerate(("Hola", "Adiós", "Chao"))]
    cards = lesson_render.render_flashcards(requests, save_dir=tmp_path)
    assert [c["term"] for c in cards] == ["Hola", "Adiós", "Chao"]
    assert all(c["data_url"].startswith("data:image/png;base64,") for c in cards)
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


def test_a_full_library_is_noticed_before_the_writing(lt_env, monkeypatch):
    """KI-244: the course was written, for up to a minute and a half, and then refused."""
    monkeypatch.setattr(config, "LANGUAGE_TEACHER_MAX_COURSES", 1)
    course = _author_course()
    monkeypatch.setattr(ca, "get_author", lambda *a, **k: pytest.fail("the writing started"))
    refused = client.post(f"{BASE}/author", json={"language": "de", "level": "A1", "focus": "food"})
    assert refused.status_code == 422
    assert refused.json()["detail"] == (
        "Your course library is full (1 courses). Delete a course you no longer need, then try again.")
    # The one that filled up meanwhile is still refused at the end, and so is an import.
    assert client.post(f"{BASE}/import", json={"course": course}).status_code == 422
    client.delete(f"{BASE}/course/{course['id']}")
    monkeypatch.undo()
    _author_course()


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


# KI-224: the voice fails, the lesson and its cards stay


@pytest.fixture()
def voice(monkeypatch):
    """`voice.fail(text)` says whether the voice breaks on a text; counts what is made."""
    class Voice:
        spoken, drawn = [], 0
        fail = staticmethod(lambda text: False)

    state, speak, draw = Voice(), tts.render, lesson_render.comfy_driver.run_workflow

    def render(engine, text, *args, **kwargs):
        if state.fail(text):
            raise tts.TTSError("The voice engine couldn't speak this text (KeyError: 'zh').")
        state.spoken.append(text)
        return speak(engine, text, *args, **kwargs)

    def run_workflow(*args, **kwargs):
        state.drawn += 1
        return draw(*args, **kwargs)

    monkeypatch.setattr(tts, "render", render)
    monkeypatch.setattr(lesson_render.comfy_driver, "run_workflow", run_workflow)
    return state


def _lesson_media(course, **more):
    sent = client.post(f"{BASE}/lesson_media", json={"course_id": course["id"], **more}).json()
    assert jobs.join(sent["id"], timeout=60)
    return client.get(f"{BASE}/job/{sent['id']}").json()


def test_a_failed_voice_leaves_the_lesson_and_its_cards(lt_env, voice):
    course = _author_course("zh")
    voice.fail = lambda text: True
    done = _lesson_media(course)
    assert done["status"] == "complete", done
    assert done["result"]["flashcards"] and done["result"]["audio"] == []
    said = done["result"]["sound_missing"]
    assert said.startswith("This lesson has no sound. The voice failed.") and "KeyError" not in said


def test_a_voice_that_does_not_start_leaves_the_lesson_and_its_cards(lt_env, voice, monkeypatch):
    course, acquire = _author_course(), lesson_render.acquire_engine

    def broken(key, **kwargs):
        if key == config.LANGUAGE_TEACHER_TTS_KEY:
            raise RuntimeError("CUDA error: device-side assert triggered")
        return acquire(key, **kwargs)

    monkeypatch.setattr(lesson_render, "acquire_engine", broken)
    done = _lesson_media(course)
    assert done["status"] == "complete" and done["result"]["flashcards"]
    assert "no sound" in done["result"]["sound_missing"] and "CUDA" not in done["result"]["sound_missing"]


def test_only_the_missing_sound_is_made_again(lt_env, voice):
    course = _author_course()
    strings = lesson_render.foreign_strings(course["units"][0]["lessons"][0])
    voice.fail = lambda text: text == strings[0].text
    first = _lesson_media(course)["result"]
    assert len(first["audio"]) == len(strings) - 1
    assert f"missing for 1 of the {len(strings)} words and sentences" in first["sound_missing"]

    drawn, voice.spoken[:], voice.fail = voice.drawn, [], lambda text: False
    second = _lesson_media(course)["result"]
    assert (voice.drawn, voice.spoken) == (drawn, [strings[0].text])
    assert second["flashcards"] == first["flashcards"] and second["sound_missing"] == ""
    assert [clip["id"] for clip in second["audio"]] == [fs.id for fs in strings]
    # Now it is whole, so it comes from the session, and "Regenerate" makes it all again.
    assert _lesson_media(course)["meta"].get("cached") is True
    _lesson_media(course, force=True)
    assert voice.drawn == 2 * drawn


@pytest.mark.parametrize("broken", [False, True], ids=["voice_works", "voice_taken_away"])
def test_cancel_still_cancels_a_lesson_while_it_is_spoken(lt_env, voice, broken):
    """A cancelled job's voice engine goes away under it. That is a cancel, not a lesson
    without sound."""
    course = _author_course()

    def cancel(text):
        for ticket in job_context.open_tickets(LT_PRODUCT):
            job_context.cancel_job(ticket.job_id)
        return broken

    voice.fail = cancel
    done = _lesson_media(course)
    assert done["status"] == "error" and done["error"].startswith("Stopped"), done
    assert len(voice.spoken) <= 1
    # KI-249: the cards were finished, so they stay, and the next try makes the sound only.
    assert done["result"]["flashcards"] and done["result"]["unfinished"]
    assert done["result"]["sound_missing"] == ""  # the voice didn't fail
    drawn, voice.fail = voice.drawn, lambda text: False
    again = _lesson_media(course)
    assert again["meta"].get("cached") is None and voice.drawn == drawn
    assert again["result"]["flashcards"] == done["result"]["flashcards"] and again["result"]["audio"]
    assert not again["result"]["unfinished"]


@pytest.mark.parametrize("ends", ["cancelled", "failed"])
def test_the_cards_finished_before_a_cancel_stay(lt_env, voice, monkeypatch, ends):
    """KI-249: two of three pictures were drawn, and the page showed none of them."""
    course, draw = _author_course(), lesson_render.comfy_driver.run_workflow

    def stops_at_the_third(*args, **kwargs):
        if voice.drawn == 2:
            if ends == "failed":
                raise comfy_driver.ComfyError("the picture engine stopped")
            for ticket in job_context.open_tickets(LT_PRODUCT):
                job_context.cancel_job(ticket.job_id)
            job_context.check_cancelled()
        return draw(*args, **kwargs)

    monkeypatch.setattr(lesson_render.comfy_driver, "run_workflow", stops_at_the_third)
    done = _lesson_media(course)
    assert done["status"] == "error" and (done["error"] == job_context.CANCELLED) is (ends == "cancelled")
    kept = done["result"]["flashcards"]
    assert len(kept) == 2 and done["result"]["audio"] == [] and done["result"]["unfinished"]
    monkeypatch.setattr(lesson_render.comfy_driver, "run_workflow", draw)
    rest = _lesson_media(course)["result"]
    assert voice.drawn == 3 and rest["flashcards"][:2] == kept and len(rest["flashcards"]) == 3
    assert _lesson_media(course)["meta"].get("cached") is True

    # "Regenerate" that is cancelled at once leaves the lesson as it was.
    voice.drawn = 2
    monkeypatch.setattr(lesson_render.comfy_driver, "run_workflow", stops_at_the_third)
    assert _lesson_media(course, force=True)["result"] is None
    assert _lesson_media(course)["result"] == rest


def test_a_running_lesson_does_not_send_its_pictures_with_every_question():
    job = jobs.new_job("lesson_media")
    job.mark_running()
    assert job.keep({"flashcards": [1]}) and job.to_public()["result"] is None
    job.stop(job_context.CANCELLED)
    assert not job.keep({"flashcards": [1, 2]})  # too late
    assert job.to_public()["result"] == {"flashcards": [1]}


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
