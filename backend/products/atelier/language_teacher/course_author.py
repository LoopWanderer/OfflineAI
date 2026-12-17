"""course_author.py -- the VLM authors a language course as STRICT JSON (Task 6.2).

`01_PROJECT_DESIGN.md` §7.2 item 1: "VLM writes a course (JSON)". This module
owns the *authoring* half of Language Teacher:

  1. **The course schema** -- a documented, validated structure
     ``units -> lessons -> items``, where an item is one of a vocab entry (with
     a flashcard-image prompt), an example sentence, a grammar note, or an
     exercise with an answer. `validate_course()` returns a list of
     human-readable, path-qualified errors (empty == valid) -- the same list is
     both the test oracle and the text fed back into the VLM on a retry.

     `language_faults()` adds what only a course the model wrote is held to: a
     course explains itself in English, teaches in the language taught, and
     describes its flashcards in English (KI-199, KI-220; `wording.py`).

  2. **The authoring prompt + parse** -- `build_authoring_messages(spec)` writes
     the system+user messages instructing the model to emit STRICT JSON only;
     `parse_course_json(text)` tolerantly extracts the JSON object from a reply
     that may be fenced or chatty.

  3. **The author, behind the mock/real split** (`dev_phases/01_SANDBOX_WORKFLOW.md`
     §2), exactly mirroring `tts.py`/`comfy_driver.py`'s pattern:

       * ``VLMCourseAuthor`` (the REAL path, also runnable against the sandbox
         VLM in tests): calls the shared VLM ChatClient, parses, validates, and
         **auto-retries** when there are no units, lessons and items to work with,
         with its last reply and the errors in the reprompt -- up to
         `config.LANGUAGE_TEACHER_AUTHOR_MAX_RETRIES` times. Single fields that are
         missing or in the wrong language are asked for on their own, as often
         (`corrections.py`, KI-246), and what is still wrong then is taken out. It
         asks for a missing unit, has the model solve the exercises
         (`exercises.py`), gets the English title, description and headings with
         one short request, and raises a plain `CourseAuthoringError` if there is
         no course after all. This whole loop is pure Python + the frozen
         ChatClient interface, so it runs FOR REAL under pytest with a stub client.

       * ``MockCourseAuthor`` (the sandbox default, `component_mode("vlm")=="mock"`):
         deterministically builds a coherent, schema-valid course from the spec
         (a real Spanish/other-language starter set), so the WHOLE downstream
         pipeline -- flashcards, audio, speaking practice -- runs end to end in
         the sandbox without the real VLM. Only authoring *quality* is a Phase-8
         ledger row (`docs/DEFERRED_VERIFICATION.md`).

  4. **Export / import** -- `course_to_json()` / `course_from_json()` round-trip
     a course through a JSON string (re-validated on import) so a user can keep
     a course across restarts even though the app itself stays ephemeral
     (§7.2 "courses persist in the session ... export/import-as-JSON").

All Python is OS-agnostic; no model file is ever downloaded here.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from backend import config, model_json, vlm
from backend.products.atelier.language_teacher import corrections, exercises, wording
from backend.products.atelier.language_teacher.exercises import (
    EX_FILL_BLANK,
    EX_MULTIPLE_CHOICE,
    EX_TRANSLATE,
    EXERCISE_TYPES,
    ITEM_EXERCISE,
)

log = logging.getLogger("offline_ai.atelier.language_teacher.author")

# The one schema version this module writes + accepts. Bumping it is how a
# future breaking change to the course shape stays import-compatible.
SCHEMA_VERSION = 1

# The four item kinds a lesson can hold (§7.2 "vocab entries, example
# sentences, grammar notes, exercises with answers, and flashcard-image
# prompts" -- the flashcard prompt is a field on a vocab item).
ITEM_VOCAB = "vocab"
ITEM_EXAMPLE = "example"
ITEM_GRAMMAR = "grammar"
ITEM_TYPES = (ITEM_VOCAB, ITEM_EXAMPLE, ITEM_GRAMMAR, ITEM_EXERCISE)
# The exercise kinds are in `exercises.py`. `multiple_choice` additionally carries
# `choices`; `instruction` and `hint` (both English) are optional, and courses exported
# before 2026-12-16 don't have them.

# What the user reads when no course came out. The details are in the log.
NO_COURSE = ("The course could not be written this time. Please try again, "
             "perhaps with a shorter or simpler focus.")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class CourseAuthoringError(RuntimeError):
    """Base class for everything this module raises."""


class CourseParseError(CourseAuthoringError, ValueError):
    """The VLM reply could not be parsed into a JSON object."""


class CourseValidationError(CourseAuthoringError, ValueError):
    """A course dict violates the schema. `errors` lists every problem."""

    def __init__(self, errors: Sequence[str]) -> None:
        self.errors = list(errors)
        super().__init__("; ".join(self.errors) or "invalid course")


class UnsupportedLanguageError(CourseAuthoringError, ValueError):
    """A language outside `config.LANGUAGE_TEACHER_LANGUAGES`."""


class UnsupportedLevelError(CourseAuthoringError, ValueError):
    """A level outside `config.LANGUAGE_TEACHER_LEVELS`."""


# ---------------------------------------------------------------------------
# The authoring request
# ---------------------------------------------------------------------------


@dataclass
class CourseSpec:
    """The `{language, level, focus}` a course is authored from (§7.2)."""

    language: str
    level: str
    focus: str

    def normalized(self) -> "CourseSpec":
        lang = (self.language or "").strip().lower()
        level = (self.level or "").strip().upper()
        focus = (self.focus or "").strip()
        if lang not in config.LANGUAGE_TEACHER_LANGUAGES:
            raise UnsupportedLanguageError(
                f"unsupported language '{self.language}' -- must be one of "
                f"{sorted(config.LANGUAGE_TEACHER_LANGUAGES)}"
            )
        if level not in config.LANGUAGE_TEACHER_LEVELS:
            raise UnsupportedLevelError(
                f"unsupported level '{self.level}' -- must be one of "
                f"{list(config.LANGUAGE_TEACHER_LEVELS)}"
            )
        if not focus:
            raise CourseAuthoringError("focus must not be empty")
        return CourseSpec(language=lang, level=level, focus=focus)

    @property
    def language_name(self) -> str:
        return config.LANGUAGE_TEACHER_LANGUAGES.get(self.language, self.language)


# ===========================================================================
# The schema + validation
# ===========================================================================
# `validate_course()` walks the structure collecting PATH-QUALIFIED error
# strings ("units[0].lessons[1].items[2].flashcard_prompt: ...") rather than
# raising on the first problem, because the whole list is what gets fed back to
# the VLM on a retry -- one round-trip fixes everything, not one error at a time.


def _need_str(value: Any, path: str, errors: List[str], *, allow_empty: bool = False) -> None:
    if not isinstance(value, str):
        errors.append(f"{path}: must be a string (got {type(value).__name__})")
    elif not allow_empty and not value.strip():
        errors.append(f"{path}: must not be empty")


def _validate_item(item: Any, path: str, errors: List[str]) -> None:
    if not isinstance(item, dict):
        errors.append(f"{path}: each item must be an object (got {type(item).__name__})")
        return
    itype = item.get("type")
    if itype not in ITEM_TYPES:
        errors.append(
            f"{path}.type: must be one of {list(ITEM_TYPES)} (got {itype!r})"
        )
        return
    if itype == ITEM_VOCAB:
        _need_str(item.get("term"), f"{path}.term", errors)
        _need_str(item.get("translation"), f"{path}.translation", errors)
        _need_str(item.get("flashcard_prompt"), f"{path}.flashcard_prompt", errors)
        if "example" in item and item["example"] is not None:
            _need_str(item.get("example"), f"{path}.example", errors, allow_empty=True)
    elif itype == ITEM_EXAMPLE:
        _need_str(item.get("text"), f"{path}.text", errors)
        _need_str(item.get("translation"), f"{path}.translation", errors)
    elif itype == ITEM_GRAMMAR:
        _need_str(item.get("title"), f"{path}.title", errors)
        _need_str(item.get("explanation"), f"{path}.explanation", errors)
    elif itype == ITEM_EXERCISE:
        ex_type = item.get("exercise_type")
        if ex_type not in EXERCISE_TYPES:
            errors.append(
                f"{path}.exercise_type: must be one of {list(EXERCISE_TYPES)} "
                f"(got {ex_type!r})"
            )
        _need_str(item.get("question"), f"{path}.question", errors)
        _need_str(item.get("answer"), f"{path}.answer", errors)
        if ex_type == EX_MULTIPLE_CHOICE:
            choices = item.get("choices")
            if not isinstance(choices, list) or len(choices) < 2:
                errors.append(
                    f"{path}.choices: a multiple_choice exercise needs a list of "
                    f"at least 2 choices"
                )
            elif not all(isinstance(c, str) and c.strip() for c in choices):
                errors.append(f"{path}.choices: every choice must be a non-empty string")
            elif isinstance(item.get("answer"), str) and item["answer"] not in choices:
                errors.append(
                    f"{path}.choices: must include the answer {item['answer']!r}"
                )


def validate_course(course: Any) -> List[str]:
    """Return a list of human-readable schema errors for `course` (empty ==
    valid). Used both as the test oracle and as the retry reprompt text."""
    errors: List[str] = []
    if not isinstance(course, dict):
        return [f"course: must be a JSON object (got {type(course).__name__})"]

    version = course.get("schema_version", SCHEMA_VERSION)
    if version != SCHEMA_VERSION:
        errors.append(
            f"schema_version: must be {SCHEMA_VERSION} (got {version!r})"
        )

    lang = course.get("language")
    if lang not in config.LANGUAGE_TEACHER_LANGUAGES:
        errors.append(
            f"language: must be one of {sorted(config.LANGUAGE_TEACHER_LANGUAGES)} "
            f"(got {lang!r})"
        )
    level = course.get("level")
    if level not in config.LANGUAGE_TEACHER_LEVELS:
        errors.append(
            f"level: must be one of {list(config.LANGUAGE_TEACHER_LEVELS)} "
            f"(got {level!r})"
        )
    _need_str(course.get("focus"), "focus", errors)
    _need_str(course.get("title"), "title", errors)
    _need_str(course.get("description"), "description", errors, allow_empty=True)

    units = course.get("units")
    if not isinstance(units, list) or not units:
        errors.append("units: must be a non-empty list")
        return errors
    if len(units) > config.LANGUAGE_TEACHER_MAX_UNITS:
        errors.append(
            f"units: at most {config.LANGUAGE_TEACHER_MAX_UNITS} units "
            f"(got {len(units)})"
        )
    for ui, unit in enumerate(units):
        upath = f"units[{ui}]"
        if not isinstance(unit, dict):
            errors.append(f"{upath}: must be an object")
            continue
        _need_str(unit.get("title"), f"{upath}.title", errors)
        lessons = unit.get("lessons")
        if not isinstance(lessons, list) or not lessons:
            errors.append(f"{upath}.lessons: must be a non-empty list")
            continue
        if len(lessons) > config.LANGUAGE_TEACHER_MAX_LESSONS_PER_UNIT:
            errors.append(
                f"{upath}.lessons: at most "
                f"{config.LANGUAGE_TEACHER_MAX_LESSONS_PER_UNIT} lessons "
                f"(got {len(lessons)})"
            )
        for li, lesson in enumerate(lessons):
            lpath = f"{upath}.lessons[{li}]"
            if not isinstance(lesson, dict):
                errors.append(f"{lpath}: must be an object")
                continue
            _need_str(lesson.get("title"), f"{lpath}.title", errors)
            items = lesson.get("items")
            if not isinstance(items, list) or not items:
                errors.append(f"{lpath}.items: must be a non-empty list")
                continue
            if len(items) > config.LANGUAGE_TEACHER_MAX_ITEMS_PER_LESSON:
                errors.append(
                    f"{lpath}.items: at most "
                    f"{config.LANGUAGE_TEACHER_MAX_ITEMS_PER_LESSON} items "
                    f"(got {len(items)})"
                )
            for ii, item in enumerate(items):
                _validate_item(item, f"{lpath}.items[{ii}]", errors)
    return errors


# ===========================================================================
# Which language each field is in (KI-199, KI-220)
# ===========================================================================
# Only courses the model writes are checked: an imported one is the user's own, and
# those exported before this check must still open. A course explains itself in
# English; the words and sentences being learned are in the language taught. The
# English course is in simple English throughout.


def _english(text: Any, language: str) -> bool:
    """False when the text shows that it isn't English. In the English course not even
    a quoted word may be in another language."""
    return not wording.is_not_english(str(text or ""), quotes_allowed=language != "en")


def _picture_meaning(item: Dict[str, Any], language: str) -> str:
    """What a word's flashcard shows, in English."""
    if language == "en":
        return item.get("term") or ""  # its "translation" is an explanation
    meaning = item.get("translation") or ""
    is_verb = str(item.get("part_of_speech") or "").lower().startswith("verb")
    return f"to {meaning}" if is_verb and not meaning.lower().startswith("to ") else meaning


def flashcard_prompt(item: Dict[str, Any], language: str) -> str:
    """The English description a word's flashcard is drawn from. Courses exported
    before 2026-12-16 have descriptions in the language taught, which FLUX doesn't
    understand; those are made anew from the word's meaning."""
    return wording.picture_prompt(str(item.get("flashcard_prompt") or ""), _picture_meaning(item, language))


def _item_faults(item: Dict[str, Any], language: str) -> List[Tuple[str, str]]:
    """(field, what is wrong with it) for one item of the model's: what is missing or
    misshapen, or else what is in the wrong language."""
    misfits: List[str] = []
    _validate_item({**item, "flashcard_prompt": "x"}, "", misfits)  # that one is looked at below
    if misfits:
        found = [line.lstrip(".").partition(": ") for line in misfits]
        if item["type"] == ITEM_EXERCISE:
            return [("exercise", "; ".join(f"'{key}' {problem}" for key, _, problem in found))]
        return [(key, problem) for key, _, problem in found]
    name = config.LANGUAGE_TEACHER_LANGUAGES.get(language, language)
    taught, english = f"must be in {name}", "must be in English"
    faults: List[Tuple[str, str]] = []
    if item["type"] == ITEM_VOCAB:
        if wording.is_not_in(item["term"], language):
            faults.append(("term", taught))
        if not _english(item["translation"], language):
            faults.append(("translation", english))
        elif language == "en" and exercises.normalize_answer(
                item["translation"]) == exercises.normalize_answer(item["term"]):
            faults.append(("translation", "must explain the word in other, simple English words"))
        if (item.get("example") or "").strip() and wording.is_not_in(
                item["example"], language, sentence=True):
            faults.append(("example", taught))
        problem = wording.picture_problem(str(item.get("flashcard_prompt") or ""), _picture_meaning(item, language))
        if problem:
            faults.append(("flashcard_prompt", problem))
    elif item["type"] == ITEM_EXAMPLE:
        if wording.is_not_in(item["text"], language, sentence=True):
            faults.append(("text", taught))
        if not _english(item["translation"], language):
            faults.append(("translation", english))
    elif item["type"] == ITEM_GRAMMAR:
        faults += [(key, english) for key in ("title", "explanation") if not _english(item[key], language)]
    else:
        fault = exercises.language_fault(item, language, name)
        if fault:
            faults.append(("exercise", fault))
    return faults


def _titles(course: Dict[str, Any]):
    """(path, the dict that holds it, what to call it instead) for every title."""
    for ui, unit in enumerate(course["units"]):
        yield f"units[{ui}].title", unit, f"Unit {ui + 1}"
        for li, lesson in enumerate(unit["lessons"]):
            yield f"units[{ui}].lessons[{li}].title", lesson, f"Lesson {li + 1}"


def _plain_title(spec_or_course: Any) -> str:
    """"German A1: travel and greetings", for a course without a usable title."""
    get = spec_or_course.get if isinstance(spec_or_course, dict) else lambda k: getattr(spec_or_course, k)
    name = config.LANGUAGE_TEACHER_LANGUAGES.get(get("language"), get("language"))
    return f"{name} {get('level')}: {get('focus')}"


def _wrong_titles(course: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any], str]]:
    """The unit and lesson titles that aren't English. One German word can't be told from
    an English one ("Verkehrspolitik"), so it counts as wrong where another title is."""
    language, titles = course["language"], list(_titles(course))
    wrong = [t for t in titles if not _english(t[1]["title"], language)]
    if wrong or not _english(course["title"], language):
        wrong = [t for t in titles if t in wrong or not wording.is_surely_english(t[1]["title"])]
    return wrong


def _plain_description(course: Dict[str, Any]) -> str:
    name = config.LANGUAGE_TEACHER_LANGUAGES.get(course["language"], course["language"])
    return f"A {name} course at level {course['level']}. Topic: {course['focus']}."


def _has_plain_headings(course: Dict[str, Any]) -> bool:
    """Whether a title, the description or a heading is one the app put in ("Unit 1")."""
    return (course["title"] == _plain_title(course)
            or (course.get("description") or "") in ("", _plain_description(course))
            or any(holder["title"] == plain for _, holder, plain in _titles(course)))


def _wrong_fields(course: Dict[str, Any]) -> List[corrections.WrongField]:
    """The fields the model has to write again, of the items only: the headings are asked
    for on their own."""
    return [corrections.WrongField(item, key, problem)
            for unit in course["units"] for lesson in unit["lessons"] for item in lesson["items"]
            for key, problem in _item_faults(item, course["language"])]


def _only_pictures(wrong: List[corrections.WrongField]) -> bool:
    """A picture description alone isn't worth a request: `repair_course` makes one from
    the word's meaning."""
    return all(field.key == "flashcard_prompt" for field in wrong)


def language_faults(course: Dict[str, Any]) -> List[str]:
    """Every field of a course that is in the wrong language or incomplete, as
    path-qualified lines for the log (empty == none found)."""
    language = course["language"]

    def line(path: str, problem: str, text: Any) -> str:
        return f"{path}: {problem} (got {str(text)[:60]!r})"

    faults = [line(key, "must be in English", course[key])
              for key in ("title", "description") if not _english(course.get(key), language)]
    faults += [line(path, "must be in English", holder["title"]) for path, holder, _ in _wrong_titles(course)]
    for ui, unit in enumerate(course["units"]):
        for li, lesson in enumerate(unit["lessons"]):
            for ii, item in enumerate(lesson["items"]):
                faults += [
                    line(f"units[{ui}].lessons[{li}].items[{ii}].{key}", problem, item.get(key, item.get("question")))
                    for key, problem in _item_faults(item, language)
                ]
    return faults


def repair_course(course: Dict[str, Any]) -> None:
    """Take out of a course what is still missing or in the wrong language: a title gets
    a plain English one, a picture description is made from the word's meaning, and an
    item that teaches something wrong goes. May leave lessons without items."""
    language = course["language"]
    for _, holder, plain in _wrong_titles(course):
        holder["title"] = plain
    if not _english(course["title"], language):
        course["title"] = _plain_title(course)
    if not _english(course.get("description"), language):
        course["description"] = _plain_description(course)
    for unit in course["units"]:
        for lesson in unit["lessons"]:
            kept = []
            for item in lesson["items"]:
                wrong = {key for key, _ in _item_faults(item, language)}
                if item["type"] == ITEM_VOCAB:
                    item["flashcard_prompt"] = flashcard_prompt(item, language)
                    if item["flashcard_prompt"]:
                        wrong.discard("flashcard_prompt")
                    if "example" in wrong:
                        item.pop("example")
                        wrong.discard("example")
                    if wording.is_not_english(str(item.get("part_of_speech") or "")):
                        item.pop("part_of_speech")
                elif wrong == {"title"}:  # a grammar note
                    item["title"] = "Grammar"
                    wrong = set()
                if not wrong:
                    kept.append(item)
            lesson["items"] = kept


# ---------------------------------------------------------------------------
# Normalization + ids (so the frontend can address any node stably)
# ---------------------------------------------------------------------------


def normalize_course(course: Dict[str, Any], spec: Optional[CourseSpec] = None) -> Dict[str, Any]:
    """Return a copy of `course` with a `schema_version`, a course `id`, and
    stable per-unit / per-lesson / per-item indices baked in, so the render +
    speaking layers and the frontend can address any node by (unit, lesson,
    item) index. Assumes `course` already validated."""
    out = json.loads(json.dumps(course))  # deep copy, plain JSON only
    out.setdefault("schema_version", SCHEMA_VERSION)
    out["id"] = out.get("id") or f"course-{uuid.uuid4().hex[:12]}"
    if spec is not None:
        out.setdefault("language", spec.language)
        out.setdefault("level", spec.level)
        out.setdefault("focus", spec.focus)
    for ui, unit in enumerate(out.get("units", [])):
        unit["index"] = ui
        for li, lesson in enumerate(unit.get("lessons", [])):
            lesson["index"] = li
            for ii, item in enumerate(lesson.get("items", [])):
                item["index"] = ii
    return out


def course_summary(course: Dict[str, Any]) -> Dict[str, Any]:
    """A compact card for the course-list UI (no lesson bodies)."""
    units = course.get("units", [])
    lesson_count = sum(len(u.get("lessons", [])) for u in units)
    return {
        "id": course.get("id"),
        "title": course.get("title"),
        "language": course.get("language"),
        "language_name": config.LANGUAGE_TEACHER_LANGUAGES.get(
            course.get("language"), course.get("language")
        ),
        "level": course.get("level"),
        "focus": course.get("focus"),
        "description": course.get("description", ""),
        "unit_count": len(units),
        "lesson_count": lesson_count,
    }


# ---------------------------------------------------------------------------
# Export / import (keep a course across restarts -- the app stays ephemeral)
# ---------------------------------------------------------------------------


def course_to_json(course: Dict[str, Any]) -> str:
    """Serialize a course to a pretty JSON string for download."""
    return json.dumps(course, indent=2, ensure_ascii=False)


def course_from_json(text: str) -> Dict[str, Any]:
    """Parse + VALIDATE an imported course JSON string, returning a normalized
    course (fresh id). Raises `CourseParseError` / `CourseValidationError`."""
    try:
        raw = json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        raise CourseParseError(f"not valid JSON: {exc}") from exc
    errors = validate_course(raw)
    if errors:
        raise CourseValidationError(errors)
    # Re-key the id on import so two imports of the same file don't collide.
    raw.pop("id", None)
    return normalize_course(raw)


# ===========================================================================
# The authoring prompt + reply parsing
# ===========================================================================

# The most problems listed in one correction; a longer list only repeats itself.
_MAX_ERRORS_SHOWN = 25

_SYSTEM_PROMPT = (
    "You are an expert language-course author. You write structured, "
    "pedagogically-sound courses and you output ONLY strict, valid JSON -- no "
    "markdown, no code fences, no commentary before or after the JSON object."
)


def _schema_hint(spec: CourseSpec) -> str:
    """The JSON the model must return, with the language of every field."""
    taught = spec.language_name
    if spec.language == "en":
        meaning = "<what the word means, explained in short, simple English>"
        example_meaning = "<the same said in other, simpler English words>"
        hint = "<a clue in simple English, without the answer in it>"
        translate = ""
        about = '  "title": "<course title in English>",\n  "description": "<one paragraph in English>",\n'
        title = " in English"
        languages = (
            "LANGUAGE: everything is in English, in words a learner at this level knows. Never write a "
            "word of another language anywhere: the learner can come from any country. 'translation' is "
            "a short explanation in simple English, for example \"a place where people buy fresh food\".\n"
        )
    else:
        meaning = "<its meaning in English>"
        example_meaning = "<the same sentence in English>"
        hint = "<what the whole sentence means, in English>"
        translate = (
            '        {"type":"exercise","exercise_type":"translate","question":"<a word of this lesson, '
            f'in English>","answer":"<the same word in {taught}>"}},\n'
        )
        # The course's title and description, and good English headings, are asked for at the
        # end (KI-246). Units and lessons keep a title here: it gives each a subject.
        about, title = "", ""
        languages = (
            f"LANGUAGE: the learner reads English and is only beginning to learn {taught}.\n"
            "- In English: 'explanation', 'translation', 'part_of_speech', 'hint', 'flashcard_prompt' "
            "and every 'title'.\n"
            f"- In {taught}: 'term', 'example', 'text', 'sentence', 'choices', and the 'answer'.\n"
        )
    row = _STARTER_VOCAB[spec.language][3]
    sample = json.dumps(
        {"type": ITEM_VOCAB, "term": row[0], "translation": row[1], "part_of_speech": row[2],
         "example": row[3], "flashcard_prompt": row[4][0].upper() + row[4][1:]}, ensure_ascii=False)
    return (
        "Return a single JSON object with this exact shape:\n"
        "{\n"
        f'  "schema_version": {SCHEMA_VERSION}, "language": "{spec.language}", "level": "{spec.level}",\n'
        f'  "focus": {json.dumps(spec.focus, ensure_ascii=False)},\n'
        + about +
        '  "units": [\n'
        f'    {{ "title": "<unit title{title}>", "lessons": [\n'
        f'      {{ "title": "<lesson title{title}>", "items": [\n'
        f'        {{"type":"vocab","term":"<word or phrase in {taught}>","translation":"{meaning}",'
        f'"part_of_speech":"<optional>","example":"<a sentence in {taught} with this word>",'
        '"flashcard_prompt":"<English description of a picture, see PICTURES>"},\n'
        f'        {{"type":"example","text":"<a sentence in {taught}>","translation":"{example_meaning}"}},\n'
        '        {"type":"grammar","title":"<point, in English>","explanation":"<a real rule, '
        'explained in English>"},\n'
        f'        {{"type":"exercise","exercise_type":"fill_blank","sentence":"<a complete sentence in '
        f'{taught}, without a gap>","answer":"<the one word of that sentence to leave out>","hint":"{hint}"}},\n'
        + translate +
        '        {"type":"exercise","exercise_type":"multiple_choice","question":"<a sentence in '
        f'{taught} with ___ where the answer goes>","choices":["<3 options in {taught}>"],'
        f'"answer":"<the only right option>","hint":"{hint}"}}\n'
        "      ] }\n"
        "    ] }\n"
        "  ]\n"
        "}\n"
        f"One vocab item as an example of the languages; don't reuse it: {sample}\n\n"
        + languages +
        "PICTURES: every 'vocab' item MUST carry a 'flashcard_prompt': one sentence in English that "
        "tells an illustrator what to draw, starting with 'A', 'An' or 'Two'. It describes a thing or a "
        "scene one can see. Never ask for a sign, letters or words in the picture. A greeting or another "
        "word that isn't a thing needs a scene with people, for example 'Two people waving at each "
        "other on a street'.\n"
        "EXERCISES: each has exactly ONE right answer. With the hint only that answer fits, and the "
        "other choices are wrong. Use words taught in the same lesson."
    )


def build_authoring_messages(
    spec: CourseSpec, *, previous_errors: Optional[Sequence[str]] = None,
    previous_reply: str = "",
) -> List[dict]:
    """The chat messages that ask the VLM to author the course. On a retry the
    model gets its own last reply back, with `previous_errors`, so that it
    corrects exactly what failed."""
    user = (
        f"Write a course that teaches {spec.language_name} at "
        f"CEFR level {spec.level}, focused on: {spec.focus}.\n\n"
        f"Write 2-3 units, each with 1-2 lessons. Each lesson has at least "
        f"three vocab entries (each with a flashcard prompt), one or two "
        f"example sentences, a short grammar note, and two or three exercises "
        f"of different types. Keep it appropriate for the {spec.level} "
        f"level.\n\n" + _schema_hint(spec)
    )
    messages = [
        vlm.make_text_message("system", _SYSTEM_PROMPT),
        vlm.make_text_message("user", user),
    ]
    if previous_errors:
        shown = list(previous_errors[:_MAX_ERRORS_SHOWN])
        if len(previous_errors) > len(shown):
            shown.append(f"and {len(previous_errors) - len(shown)} more of the same kinds")
        correction = (
            "Your previous reply did NOT satisfy the schema and the language rules. Fix every one "
            "of these problems, keep what was right, and return the complete corrected STRICT "
            "JSON only:\n" + "\n".join(f"- {e}" for e in shown)
        )
        if previous_reply:
            messages.append(vlm.make_text_message("assistant", previous_reply))
        messages.append(vlm.make_text_message("user", correction))
    return messages


def build_more_units_messages(spec: CourseSpec, course: Dict[str, Any], missing: int) -> List[dict]:
    """Ask for the units a course is short of. What is there already is told in a sentence:
    shown as JSON, the model copied it, with empty lessons (DV-365)."""
    taught = ", ".join(i["term"] for i in _items(course, ITEM_VOCAB)) or "nothing yet"
    system, user = build_authoring_messages(spec)
    return [system, vlm.make_text_message("user", (
        f"{user['content']}\n\nThe first part is written. It has only {len(course['units'])} unit(s) "
        f"and teaches: {taught}."
        f"\n\nNow write the {missing} missing unit(s): the next step for the same learner, with new "
        'words and other titles. Return one JSON object {"units": [...]} with ONLY the new unit(s), '
        "in the shape and the languages described above."
    ))]


def parse_course_json(text: str) -> Dict[str, Any]:
    """The JSON object in a (possibly fenced or chatty) VLM reply, small slips mended
    (`model_json.py`). Raises `CourseParseError`."""
    try:
        return model_json.read_object(text)
    except model_json.NoJsonError as exc:
        raise CourseParseError(
            f"could not find a JSON object in the model reply ({exc}; the model must "
            "return strict JSON, not prose)"
        ) from exc


# ===========================================================================
# The authors (mock / real split, chosen by component_mode("vlm"))
# ===========================================================================


# Told in plain words what the author is doing, since a course takes a minute or so.
PhaseCb = Callable[[str], None]


def _no_phase(_phase: str) -> None:
    pass


def _key(text: str) -> str:
    return exercises.normalize_answer(text)


def _items(course: Dict[str, Any], kind: str) -> List[Dict[str, Any]]:
    return [item for unit in course["units"] for lesson in unit["lessons"]
            for item in lesson["items"] if item["type"] == kind]


def _drop_empty(course: Dict[str, Any]) -> None:
    for unit in course["units"]:
        unit["lessons"] = [lesson for lesson in unit["lessons"] if lesson["items"]]
    course["units"] = [unit for unit in course["units"] if unit["lessons"]]


def _adopt(raw: Dict[str, Any], spec: CourseSpec) -> Dict[str, Any]:
    """The model's course with what the user chose put in, so that it is judged only on
    what it had to write, and its exercises in the fields the schema asks for."""
    raw.update(schema_version=SCHEMA_VERSION, language=spec.language, level=spec.level, focus=spec.focus)

    def titled(holder: Dict[str, Any], plain: str) -> None:
        if not isinstance(holder.get("title"), str) or not holder["title"].strip():
            holder["title"] = plain  # a better one is asked for at the end

    titled(raw, _plain_title(spec))
    if not isinstance(raw.get("description"), str):
        raw["description"] = ""
    units = raw.get("units")
    for ui, unit in enumerate(units if isinstance(units, list) else []):
        lessons = unit.get("lessons") if isinstance(unit, dict) else None
        if isinstance(unit, dict):
            titled(unit, f"Unit {ui + 1}")
        for li, lesson in enumerate(lessons if isinstance(lessons, list) else []):
            if isinstance(lesson, dict):
                titled(lesson, f"Lesson {li + 1}")
            items = lesson.get("items") if isinstance(lesson, dict) else None
            if isinstance(items, list):
                lesson["items"] = [i for i in items if isinstance(i, dict) and i.get("type") in ITEM_TYPES]
                for item in lesson["items"]:
                    if item["type"] == ITEM_EXERCISE:
                        exercises.settle(item)
    return raw


NO_CONTENT = "every lesson's items list is empty: write fewer lessons, each with its items"


def _without_shells(raw: Dict[str, Any]) -> Dict[str, Any]:
    """The reply without units and lessons that hold nothing. Asked for the missing units,
    the model sends the first one along, emptied; and after two good lessons it wrote
    four more with `"items": []`, the same each time it was asked again (KI-254)."""
    units = raw.get("units")
    for unit in _dicts(units):
        unit["lessons"] = [x for x in _dicts(unit.get("lessons")) if isinstance(x.get("items"), list) and x["items"]]
    if isinstance(units, list):
        raw["units"] = [u for u in _dicts(units) if u["lessons"]]
    return raw


def _usable(reply: str, spec: CourseSpec) -> Tuple[Dict[str, Any], List[str]]:
    """What the model's reply holds of a course, and what is wrong with its frame: only
    when nothing at all is left is the rest not enough to go on with."""
    raw = parse_course_json(reply)
    written = sum(len(_dicts(u.get("lessons"))) for u in _dicts(raw.get("units")))
    raw = _without_shells(_adopt(_without_shells(raw), spec))  # an item of no known kind is none
    kept = sum(len(u["lessons"]) for u in _dicts(raw.get("units")))
    if written > kept:
        log.info("course reply: %d of %d lesson(s) hold nothing and are left out", written - kept, written)
    return raw, [NO_CONTENT] if written and not kept else _misshapen(raw)


def _dicts(values: Any) -> List[Dict[str, Any]]:
    return [v for v in values if isinstance(v, dict)] if isinstance(values, list) else []


def _misshapen(course: Dict[str, Any]) -> List[str]:
    """What is wrong with the course's frame. An incomplete item isn't: its fields are
    asked for on their own, like those in the wrong language."""
    return [problem for problem in validate_course(course) if ".items[" not in problem]


def _take_headings(new: Dict[str, Any], course: Dict[str, Any]) -> bool:
    """Put the new headings that are there and in English into the course. True when all
    of them were."""
    language = course["language"]
    wrong = {id(holder) for _, holder, _ in _wrong_titles(new)}
    pairs = [(new["units"][u], unit) for u, unit in enumerate(course["units"])]
    pairs += [(new["units"][u]["lessons"][n], lesson) for u, unit in enumerate(course["units"])
              for n, lesson in enumerate(unit["lessons"])]
    good = True
    for written, holder in pairs:
        if written["title"] and id(written) not in wrong:
            holder["title"] = written["title"]
        else:
            good = False
    for key in ("title", "description"):
        if new[key] and _english(new[key], language):
            course[key] = new[key]
        else:
            good = False
    return good


class VLMCourseAuthor:
    """The REAL author: prompt the VLM, parse, validate, auto-retry on a schema
    violation with the error in the reprompt, then normalize. Written now, run
    against the real Qwen-VL in Phase 8 -- but the whole loop is pure Python
    over the frozen `vlm.ChatClient`, so pytest exercises it in the sandbox with
    a stub client (including the malformed-then-valid retry path)."""

    backend = "real"

    def __init__(
        self,
        client: Optional["vlm.ChatClient"] = None,
        *,
        max_retries: Optional[int] = None,
    ) -> None:
        self._client = client
        self._max_retries = (
            config.LANGUAGE_TEACHER_AUTHOR_MAX_RETRIES
            if max_retries is None
            else int(max_retries)
        )

    def _resolve_client(self) -> "vlm.ChatClient":
        return self._client if self._client is not None else vlm.get_client()

    async def author(self, spec: CourseSpec, on_phase: PhaseCb = _no_phase) -> Dict[str, Any]:
        spec = spec.normalized()
        client = self._resolve_client()
        course = await self._write(client, spec, on_phase)
        await self._correct_fields(client, spec, course, on_phase)
        repair_course(course)
        _drop_empty(course)  # before counting: a unit that lost everything isn't there
        missing = config.LANGUAGE_TEACHER_MIN_UNITS - len(course["units"])
        if missing > 0:
            on_phase("Writing the missing part of the course…")
            course["units"] += await self._more_units(client, spec, course, missing)
        on_phase("Checking the exercises…")
        await self._check_exercises(client, spec, course)
        _drop_empty(course)
        if not _items(course, ITEM_VOCAB):
            log.warning("course for %s/%s: no words were left after the checks", spec.language, spec.level)
            raise CourseAuthoringError(NO_COURSE)
        if spec.language != "en" or _has_plain_headings(course):
            on_phase("Writing the headings…")
            await self._write_headings(client, spec, course)
        return normalize_course(course, spec)

    async def _write(
        self, client: "vlm.ChatClient", spec: CourseSpec, on_phase: PhaseCb
    ) -> Dict[str, Any]:
        """The course as the model writes it: the first attempt with at least one lesson
        that has items, of one and up to `_max_retries` more. Wrong fields are asked for on their
        own afterwards, and the headings at the very end (KI-246)."""
        problems: List[str] = []
        last_reply = ""
        for attempt in range(self._max_retries + 1):
            if attempt:
                on_phase("Correcting the course…")
            reply = await client.chat(
                build_authoring_messages(
                    spec, previous_errors=problems if attempt else None, previous_reply=last_reply),
                max_tokens=4096, temperature=0.4,
            )
            last_reply = str(reply)
            try:
                raw, problems = _usable(reply, spec)
            except CourseParseError as exc:
                problems = [str(exc)]
                if vlm.ran_out_of_room(reply):
                    problems = ["the reply was too long and was cut off: write 2 units with 1 lesson each"]
                    last_reply = ""
                log.warning("course authoring attempt %d: unparseable reply (%s)", attempt + 1, problems[0])
                continue
            if problems:
                log.warning("course authoring attempt %d: %d schema error(s): %s",
                            attempt + 1, len(problems), problems[:5])
                continue
            faults = language_faults(raw)
            log.info("course authored for %s/%s '%s' on attempt %d; %d field(s) to put right: %s",
                     spec.language, spec.level, spec.focus, attempt + 1, len(faults), faults[:5])
            return raw
        log.warning("course for %s/%s '%s' given up after %d attempt(s): %s",
                    spec.language, spec.level, spec.focus, self._max_retries + 1, problems[:5])
        raise CourseAuthoringError(NO_COURSE)

    async def _correct_fields(
        self, client: "vlm.ChatClient", spec: CourseSpec, course: Dict[str, Any], on_phase: PhaseCb
    ) -> None:
        """Ask for the wrong fields, and only for them, until they are right or
        `_max_retries` requests are used up. `repair_course` deals with the rest."""

        def is_right(item: Dict[str, Any], key: str) -> bool:
            if key == corrections.EXERCISE:
                exercises.settle(item)
            return key not in dict(_item_faults(item, spec.language))

        for attempt in range(self._max_retries):
            wrong = _wrong_fields(course)
            if _only_pictures(wrong):
                return
            on_phase("Correcting the course…")
            wrong = wrong[:_MAX_ERRORS_SHOWN]
            reply = await client.chat(
                [vlm.make_text_message("system", _SYSTEM_PROMPT),
                 vlm.make_text_message("user", corrections.fields_prompt(wrong, spec.language_name, spec.level))],
                max_tokens=min(3000, 200 + 150 * len(wrong)), temperature=0.2 + 0.3 * attempt,
            )
            fixed = corrections.apply_fields(reply, wrong, is_right, spec.language_name)
            log.info("course correction %d: %d of %d field(s) put right: %s", attempt + 1, fixed,
                     len(wrong), [f"{field.key} {field.problem}" for field in wrong[:5]])
            if fixed < len(wrong):  # what the model sent instead is the only way to learn why
                log.info("course correction %d: the reply was %r", attempt + 1, str(reply)[:1500])

    async def _write_headings(
        self, client: "vlm.ChatClient", spec: CourseSpec, course: Dict[str, Any]
    ) -> None:
        """English title, description and headings for the finished course. One that isn't
        English is asked for once more; then the plain one ("Unit 2") stays."""
        messages = [
            vlm.make_text_message("system", (
                "You write short, clear English headings for language courses. You output only JSON.")),
            vlm.make_text_message("user", corrections.headings_prompt(course, spec.language_name)),
        ]
        for attempt in range(2):
            reply = await client.chat(messages, max_tokens=700, temperature=0.3 + 0.3 * attempt)
            new = corrections.read_headings(reply, course)
            if new is None:
                log.warning("course headings, attempt %d: unreadable reply", attempt + 1)
                continue
            good = _take_headings(new, course)
            log.info("course headings, attempt %d: %s", attempt + 1, "all taken" if good else "some not in English")
            if good:
                return

    async def _more_units(
        self, client: "vlm.ChatClient", spec: CourseSpec, course: Dict[str, Any], missing: int
    ) -> List[Dict[str, Any]]:
        """The units the course is short of, or none: a short course is still a course."""
        taught = {_key(i["term"]) for i in _items(course, ITEM_VOCAB)}
        for attempt in range(2):
            reply = await client.chat(
                build_more_units_messages(spec, course, missing), max_tokens=3000, temperature=0.4)
            try:
                raw, problems = _usable(reply, spec)
            except CourseParseError as exc:
                log.warning("missing unit(s), attempt %d: %s", attempt + 1, exc)
                continue
            added = {**course, "units": raw.get("units")}
            if problems:
                log.warning("missing unit(s), attempt %d: %s", attempt + 1, problems[:5])
                continue
            await self._correct_fields(client, spec, added, _no_phase)
            repair_course(added)
            _drop_empty(added)
            # The model may send the first unit along again: only one with new words is new.
            new = [u for u in added["units"] if any(
                _key(i["term"]) not in taught for i in _items({"units": [u]}, ITEM_VOCAB))][:missing]
            if new:
                for number, unit in enumerate(new, len(course["units"]) + 1):
                    unit["title"] = re.sub(r"^Unit 1\b", f"Unit {number}", unit["title"])
                return new
            log.warning("missing unit(s), attempt %d: nothing new in the reply", attempt + 1)
        return []

    async def _check_exercises(
        self, client: "vlm.ChatClient", spec: CourseSpec, course: Dict[str, Any]
    ) -> None:
        """Keep the exercises with one right answer (`exercises.py`). A lesson that had
        or has none gets one made from its own words."""
        lessons = [lesson for unit in course["units"] for lesson in unit["lessons"]]
        written = len(_items(course, ITEM_EXERCISE))
        for lesson in lessons:
            tidied = [item if item["type"] != ITEM_EXERCISE
                      else exercises.tidy(item, spec.language, spec.language_name)
                      for item in lesson["items"]]
            lesson["items"] = [item for item in tidied if item]
        asked = _items(course, ITEM_EXERCISE)
        kept = exercises.keep_solved(asked, await self._solve(client, spec, asked) if asked else None)
        dropped = {id(item) for item, keep in zip(asked, kept) if not keep}
        made, words = 0, _items(course, ITEM_VOCAB)
        for lesson in lessons:
            lesson["items"] = [item for item in lesson["items"] if id(item) not in dropped]
            if not any(item["type"] == ITEM_EXERCISE for item in lesson["items"]):
                own = exercises.from_vocabulary(
                    [item for item in lesson["items"] if item["type"] == ITEM_VOCAB], words)
                if own:
                    lesson["items"].append(own)
                    made += 1
        log.info("exercises: %d written, %d left after the check in code, %d after the model solved "
                 "them, %d made from the words", written, len(asked), sum(kept), made)

    async def _solve(
        self, client: "vlm.ChatClient", spec: CourseSpec, asked: List[Dict[str, Any]]
    ) -> Optional[Dict[int, List[str]]]:
        messages = [
            vlm.make_text_message("system", (
                f"You are a careful {spec.language_name} teacher who checks exercises before "
                "learners see them. You output only JSON.")),
            vlm.make_text_message("user", exercises.solving_prompt(asked, spec.language_name, spec.level)),
        ]
        for temperature in (0.0, 0.3):
            reply = await client.chat(messages, max_tokens=200 + 60 * len(asked), temperature=temperature)
            solutions = exercises.parse_solutions(reply)
            if solutions is not None:
                return solutions
        log.warning("exercises: the model's answers could not be read")
        return None


class MockCourseAuthor:
    """The sandbox author (`component_mode('vlm')=='mock'`): deterministically
    build a coherent, schema-valid starter course from the spec, with NO VLM
    call, so the whole Language Teacher pipeline runs end to end in the sandbox.
    Authoring *quality* is a Phase-8 ledger row."""

    backend = "mock"

    async def author(self, spec: CourseSpec, on_phase: PhaseCb = _no_phase) -> Dict[str, Any]:
        spec = spec.normalized()
        course = build_mock_course(spec)
        errors = validate_course(course)
        if errors:  # pragma: no cover -- guards the builder against itself
            raise CourseAuthoringError(
                f"mock course builder produced an invalid course: {errors[:3]}"
            )
        log.info(
            "[mock author] built a deterministic %s/%s course for '%s' "
            "(real VLM authoring is a Phase-8 ledger row)",
            spec.language, spec.level, spec.focus,
        )
        return normalize_course(course, spec)


def get_author(
    client: Optional["vlm.ChatClient"] = None,
    *,
    max_retries: Optional[int] = None,
) -> Any:
    """The author for the current `component_mode('vlm')` -- real or mock.
    Passing an explicit `client` forces the real author (tests use this to
    drive the parse/validate/retry loop with a stub client)."""
    if client is not None or config.component_mode("vlm") == "real":
        return VLMCourseAuthor(client, max_retries=max_retries)
    return MockCourseAuthor()


# ===========================================================================
# The deterministic mock course (sandbox demo content)
# ===========================================================================
# A tiny, human-written starter vocabulary per language so the mock course is
# actually in the target language (the Task-6.2 manual test authors a Spanish
# A1 course, so Spanish is fully fleshed out). Languages without a table fall
# back to a clearly-labelled placeholder set -- still schema-valid, so the
# pipeline runs; the honest note is that real content needs the real VLM.

# term, English, part-of-speech, example (target language), flashcard subject. The English
# course explains its words in simple English (the owner's answer V, 2026-12-16).
_STARTER_VOCAB: Dict[str, List[tuple]] = {
    "es": [
        ("hola", "hello", "interjection", "¡Hola! ¿Cómo estás?", "a friendly person waving hello"),
        ("gracias", "thank you", "interjection", "Muchas gracias por tu ayuda.", "a person bowing in thanks with a gift"),
        ("agua", "water", "noun", "Quiero un vaso de agua, por favor.", "a clear glass of water"),
        ("libro", "book", "noun", "Este libro es muy interesante.", "an open book on a wooden table"),
        ("casa", "house", "noun", "Mi casa está cerca del parque.", "a small cozy house with a red roof"),
        ("comer", "to eat", "verb", "Me gusta comer fruta por la mañana.", "a plate of colorful fresh fruit"),
    ],
    "en": [
        ("hello", "what you say when you meet someone", "interjection", "Hello! How are you today?", "a friendly person waving hello"),
        ("thank you", "what you say when someone helps you", "phrase", "Thank you for your help.", "a person bowing in thanks with a gift"),
        ("water", "a clear drink that also falls as rain", "noun", "I would like a glass of water, please.", "a clear glass of water"),
        ("book", "pages with a story to read", "noun", "This book is very interesting.", "an open book on a wooden table"),
        ("house", "a building where a family lives", "noun", "My house is near the park.", "a small cozy house with a red roof"),
        ("to eat", "to put food in your mouth and swallow it", "verb", "I like to eat fruit in the morning.", "a plate of colorful fresh fruit"),
    ],
    "fr": [
        ("bonjour", "hello", "interjection", "Bonjour ! Comment ça va ?", "a friendly person waving hello"),
        ("merci", "thank you", "interjection", "Merci beaucoup pour ton aide.", "a person bowing in thanks with a gift"),
        ("eau", "water", "noun", "Je voudrais un verre d'eau, s'il vous plaît.", "a clear glass of water"),
        ("livre", "book", "noun", "Ce livre est très intéressant.", "an open book on a wooden table"),
        ("maison", "house", "noun", "Ma maison est près du parc.", "a small cozy house with a red roof"),
        ("manger", "to eat", "verb", "J'aime manger des fruits le matin.", "a plate of colorful fresh fruit"),
    ],
    "de": [
        ("hallo", "hello", "interjection", "Hallo! Wie geht es dir?", "a friendly person waving hello"),
        ("danke", "thank you", "interjection", "Danke für deine Hilfe.", "a person bowing in thanks with a gift"),
        ("Wasser", "water", "noun", "Ich möchte ein Glas Wasser, bitte.", "a clear glass of water"),
        ("Buch", "book", "noun", "Dieses Buch ist sehr interessant.", "an open book on a wooden table"),
        ("Haus", "house", "noun", "Mein Haus ist in der Nähe des Parks.", "a small cozy house with a red roof"),
        ("essen", "to eat", "verb", "Ich esse morgens gern Obst.", "a plate of colorful fresh fruit"),
    ],
    "ru": [
        ("привет", "hello", "interjection", "Привет! Как дела?", "a friendly person waving hello"),
        ("спасибо", "thank you", "interjection", "Спасибо за помощь.", "a person bowing in thanks with a gift"),
        ("вода", "water", "noun", "Я хочу стакан воды, пожалуйста.", "a clear glass of water"),
        ("книга", "book", "noun", "Эта книга очень интересная.", "an open book on a wooden table"),
        ("дом", "house", "noun", "Мой дом рядом с парком.", "a small cozy house with a red roof"),
        ("есть", "to eat", "verb", "Я люблю есть фрукты утром.", "a plate of colorful fresh fruit"),
    ],
    "zh": [
        ("你好", "hello", "phrase", "你好！你好吗？", "a friendly person waving hello"),
        ("谢谢", "thank you", "phrase", "谢谢你的帮助。", "a person bowing in thanks with a gift"),
        ("水", "water", "noun", "请给我一杯水。", "a clear glass of water"),
        ("书", "book", "noun", "这本书很有意思。", "an open book on a wooden table"),
        ("家", "home", "noun", "我的家在公园附近。", "a small cozy house with a red roof"),
        ("吃", "to eat", "verb", "我早上喜欢吃水果。", "a plate of colorful fresh fruit"),
    ],
    "ja": [
        ("こんにちは", "hello", "phrase", "こんにちは！元気ですか？", "a friendly person waving hello"),
        ("ありがとう", "thank you", "phrase", "手伝ってくれてありがとう。", "a person bowing in thanks with a gift"),
        ("みず", "water", "noun", "水を一杯ください。", "a clear glass of water"),
        ("ほん", "book", "noun", "この本はとても面白いです。", "an open book on a wooden table"),
        ("いえ", "house", "noun", "私の家は公園の近くです。", "a small cozy house with a red roof"),
        ("たべる", "to eat", "verb", "朝は果物を食べるのが好きです。", "a plate of colorful fresh fruit"),
    ],
}


def build_mock_course(spec: CourseSpec) -> Dict[str, Any]:
    """Deterministically build a coherent, schema-valid course for `spec`
    (sandbox content). Two units: Unit 1 = core vocab + example + grammar +
    exercises; Unit 2 = a short review lesson reusing the same vocabulary."""
    spec = spec.normalized()
    vocab_rows = _STARTER_VOCAB.get(spec.language)
    placeholder = vocab_rows is None
    if placeholder:
        # No handcrafted set for this language -> a labelled placeholder set,
        # still schema-valid so the whole pipeline runs.
        vocab_rows = [
            (f"[{spec.language}] word {i + 1}", f"placeholder word {i + 1}", "noun",
             f"[{spec.language}] example sentence {i + 1}.",
             f"a simple illustration for concept {i + 1}")
            for i in range(6)
        ]

    def vocab_item(row: tuple) -> Dict[str, Any]:
        term, english, pos, example, subject = row
        return {
            "type": ITEM_VOCAB,
            "term": term,
            "translation": english,
            "part_of_speech": pos,
            "example": example,
            "flashcard_prompt": subject,
        }

    lesson1_items: List[Dict[str, Any]] = [vocab_item(r) for r in vocab_rows[:3]]
    lesson1_items.append(
        {
            "type": ITEM_EXAMPLE,
            "text": vocab_rows[0][3],
            "translation": f"Example using '{vocab_rows[0][1]}'.",
        }
    )
    lesson1_items.append(
        {
            "type": ITEM_GRAMMAR,
            "title": "Greetings and basic nouns",
            "explanation": (
                f"At {spec.level}, focus on recognizing and pronouncing common "
                f"{spec.language_name} words for everyday things. Nouns are "
                f"introduced with their article where relevant."
            ),
        }
    )
    words = [vocab_item(r) for r in vocab_rows]
    if spec.language != "en":  # an English course has no other language to translate from
        lesson1_items.append(
            {
                "type": ITEM_EXERCISE,
                "exercise_type": EX_TRANSLATE,
                "instruction": f"Translate into {spec.language_name}.",
                "question": vocab_rows[0][1],
                "answer": vocab_rows[0][0],
            }
        )
    lesson1_items.append(exercises.from_vocabulary([words[2]], words))

    lesson2_items: List[Dict[str, Any]] = [vocab_item(r) for r in vocab_rows[3:6]]
    lesson2_items.append(
        {
            "type": ITEM_EXAMPLE,
            "text": vocab_rows[3][3],
            "translation": f"Example using '{vocab_rows[3][1]}'.",
        }
    )
    gaps = (exercises.tidy(
        {"exercise_type": EX_FILL_BLANK, "sentence": word["example"], "answer": word["term"],
         "hint": f"The missing word means: {word['translation']}"}, spec.language, spec.language_name,
    ) for word in words[3:6])
    lesson2_items.append(next(filter(None, gaps), None) or exercises.from_vocabulary(words[3:6], words))

    note = " (placeholder content -- run with a real VLM for authored material)" if placeholder else ""
    return {
        "schema_version": SCHEMA_VERSION,
        "language": spec.language,
        "level": spec.level,
        "focus": spec.focus,
        "title": f"{spec.language_name} {spec.level}: {spec.focus.title()}",
        "description": (
            f"A {spec.level} starter course in {spec.language_name} focused on "
            f"{spec.focus}." + note
        ),
        "units": [
            {
                "title": "Unit 1 — First words",
                "lessons": [
                    {"title": "Lesson 1 — Greetings & essentials", "items": lesson1_items},
                ],
            },
            {
                "title": "Unit 2 — Everyday things",
                "lessons": [
                    {"title": "Lesson 2 — Around the home", "items": lesson2_items},
                ],
            },
        ],
    }
