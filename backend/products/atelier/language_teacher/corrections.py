"""corrections.py -- two short requests that put a course right (KI-246).

The chat model writes a course's title, description and headings in the language it
teaches, whatever the prompt says: in all 22 courses of the hardware checks. Sending the
whole course back cost 13 to 40 s each time, and often the same text came again. So the
author now asks for small pieces on their own:

  * **the headings** (`headings_prompt`): from a list of what each lesson teaches, given
    by its English meanings, so that the request itself has hardly a foreign word in it;
  * **the wrong fields** (`fields_prompt`): each with what it is, what it says now and what
    is wrong with it. Nothing else is written again.

This module makes the requests and reads the answers; `course_author.py` decides what is
wrong and whether an answer may go into the course.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

from backend import model_json

EXERCISE = "exercise"  # the `key` of a wrong field that is a whole exercise
_EXERCISE_FIELDS = ("exercise_type", "sentence", "question", "choices", "answer", "hint")
_SHOWN = {"explanation": 700}  # how much of a wrong text the model gets to see
_NUMBERED = re.compile(r"^(?:unit|lesson|course)\s*\d*\s*(?:[:.)–—-]\s*|$)", re.I)
MAX_HEADING, MAX_DESCRIPTION = 100, 500


@dataclass
class WrongField:
    """One field of a course item (or the item itself, for an exercise) to write again."""

    item: Dict[str, Any]
    key: str
    problem: str


def _line(value: Any, limit: int = 200) -> str:
    return " ".join(str(value or "").split())[:limit]


def _what(field: WrongField, name: str) -> str:
    """What the field is, in words that tell the model what belongs there."""
    item, key = field.item, field.key
    term, meaning = _line(item.get("term")), _line(item.get("translation"))
    if key == "term":
        return f'the {name} word or phrase that means "{meaning}"'
    if key == "translation":
        how = ", explained in short, simple English" if name == "English" else ", in English"
        return f'the meaning of "{term or _line(item.get("text"))}"{how}'
    if key == "example":
        return f'a {name} sentence with the word "{term}"'
    if key == "text":
        return f'the {name} sentence that means "{meaning}"'
    if key == "flashcard_prompt":
        return f'the description of a picture for "{meaning or term}"'
    if key == "title":
        return "the heading of a grammar note, in English"
    return f'the explanation of the grammar note "{_line(item.get("title"))}", in English'


def _question(field: WrongField, name: str) -> str:
    """What is sent about one field that isn't an exercise."""
    return (f"{_what(field, name)}. It {field.problem}.\n"
            f"   Now it says: {_line(field.item.get(field.key), _SHOWN.get(field.key, 200))}")


def fields_prompt(wrong: Sequence[WrongField], name: str, level: str) -> str:
    lines = []
    for number, field in enumerate(wrong, 1):
        if field.key == EXERCISE:
            shown = {k: field.item[k] for k in _EXERCISE_FIELDS if field.item.get(k)}
            lines.append(f"{number}. an exercise: {json.dumps(shown, ensure_ascii=False)}\n"
                         f"   Wrong: {field.problem}.")
        else:
            lines.append(f"{number}. {_question(field, name)}")
    text = (f"These parts of a course that teaches {name} at level {level} are wrong. Write each of them again, "
            "correctly, and nothing else of the course.\n\n" + "\n".join(lines)
            + "\n\nReply with ONE JSON object and nothing else. Its keys are the numbers above, as "
              "texts; each value is the new text alone.")
    if any(field.key == EXERCISE for field in wrong):
        text += " For an exercise the value is an object with the same fields as the one shown."
    return text


def _clean(value: Any, limit: int) -> str:
    """A usable text, or "": something with letters in it, and not a copied placeholder."""
    text = " ".join(value.split()).strip("\"“”") if isinstance(value, str) else ""
    return text if any(ch.isalpha() for ch in text) and "<" not in text and len(text) <= limit else ""


_LINE_NUMBER = re.compile(r"^[ \t]*(\d{1,3})[ \t]*[.):][ \t]*(?:an exercise:[ \t]*)?(?=[{\"])", re.M)
_ENOUGH_WORDS = 3  # of the app's own, in a row: then an answer is its question


def _plain_lines(text: str, count: int) -> Dict[int, Any]:
    """`1. hello`, `2. goodbye`: texts without quotes. Only when every line has a number and
    the numbers are just the ones asked for; otherwise a line may be anything."""
    lines = [line for line in text.splitlines() if line.strip() and not line.strip().startswith("```")]
    found = [re.match(r"\s*(\d{1,3})\s*[.):]\s*(\S.*)", line) for line in lines]
    if "{" in text or not all(found) or sorted(int(m[1]) for m in found) != list(range(1, count + 1)):
        return {}
    return {int(m[1]): m[2].strip() for m in found}


def _read_answers(reply: str, wrong: Sequence[WrongField]) -> Dict[int, Any]:
    """The answers by their numbers: one object with the numbers as keys, as asked for, or
    one line for each, `1. {...}`, in the shape of the question (KI-255). An object
    without any number is an answer only if there was one exercise to write: with more
    it isn't clear which one it is."""
    text = str(reply or "")
    marks = list(_LINE_NUMBER.finditer(text))
    if marks and "{" not in text[:marks[0].start()]:
        answers = {}
        for mark, after in zip(marks, marks[1:] + [None]):
            piece = text[mark.end():after.start() if after else len(text)].strip().strip("`").strip().rstrip(",")
            try:
                answers.setdefault(int(mark.group(1)), json.loads(piece, strict=False)
                                   if piece.startswith('"') else model_json.read_object(piece))
            except ValueError:  # NoJsonError is one too: this line can't be read, the others can
                continue
        return {**_plain_lines(text, len(wrong)), **answers}
    try:
        data = model_json.read_object(reply)
    except model_json.NoJsonError:
        return _plain_lines(text, len(wrong))
    answers = {int(number.group()): value for key, value in data.items()
               if (number := re.search(r"\d+", str(key)))}
    if not answers and len(wrong) == 1 and wrong[0].key == EXERCISE:
        return {1: data}
    return answers


def _words(text: Any) -> List[str]:
    return re.findall(r"\w+", str(text or "").casefold())


def _is_the_question(answer: str, field: WrongField, name: str) -> bool:
    """Whether the answer is a piece of what the app sent about the field, such as 'the
    meaning of "café au lait", in English. It must be in English.' (KI-255). The words of
    the course in it don't count as the app's: "restaurant" can be the right answer."""
    said, asked = _words(answer), _words(_question(field, name))
    own = [True] * len(asked)
    for value in (field.item.get(k) for k in ("term", "translation", "text", "title", field.key)):
        words = _words(_line(value, _SHOWN.get(field.key, 200)))
        for at in range(len(asked) - len(words) + 1 if words else 0):
            if asked[at:at + len(words)] == words:
                own[at:at + len(words)] = [False] * len(words)
    return any(asked[at:at + len(said)] == said and sum(own[at:at + len(said)]) >= _ENOUGH_WORDS
               for at in range(len(asked) - len(said) + 1 if said else 0))


def apply_fields(reply: str, wrong: Sequence[WrongField],
                 is_right: Callable[[Dict[str, Any], str], bool], name: str) -> int:
    """Put the answers that are right into their items, and say how many were. `is_right`
    gets a copy of the item with the new text in it, and the field. `name`: the language
    taught, as in the request."""
    answers = _read_answers(reply, wrong)
    fixed = 0
    for number, field in enumerate(wrong, 1):
        value = answers.get(number)
        if field.key == EXERCISE:
            if not isinstance(value, dict):
                continue
            trial = {"type": field.item["type"], "exercise_type": field.item.get("exercise_type"),
                     **{k: value[k] for k in _EXERCISE_FIELDS if value.get(k)}}
        else:
            if isinstance(value, dict) and set(value) == {field.key}:  # {"translation": "hello"}
                value = value[field.key]
            text = _clean(value, 1500)
            if not text or _is_the_question(text, field, name):
                continue
            trial = {**field.item, field.key: text}
        if is_right(trial, field.key):
            field.item.clear()
            field.item.update(trial)
            fixed += 1
    return fixed


# ===========================================================================
# The headings
# ===========================================================================


def headings_prompt(course: Dict[str, Any], name: str) -> str:
    """Ask for the title, the description and a heading for every unit and lesson, from
    what the lessons teach. The shape is written out for this very course."""
    english = course["language"] == "en"
    plan: List[str] = []
    for u, unit in enumerate(course["units"], 1):
        plan.append(f"Unit {u}")
        for n, lesson in enumerate(unit["lessons"], 1):
            taught = [_line(i["term" if english else "translation"], 60).rstrip(".")
                      for i in lesson["items"] if i["type"] == "vocab"]
            said = [_line(i["text" if english else "translation"], 100)
                    for i in lesson["items"] if i["type"] == "example"]
            notes = [_line(i["title"], 60) for i in lesson["items"] if i["type"] == "grammar"]
            line = f"- Lesson {n}: " + ("; ".join(taught[:10]) or "; ".join(said[:3]) or "practice")
            plan.append(line + (f". Grammar: {', '.join(notes[:3])}" if notes else ""))
    shape = {
        "title": "<title of the course>",
        "description": "<two or three sentences: what the learner will be able to say>",
        "units": [{"title": f"<what unit {u} is about>",
                   "lessons": [f"<what unit {u}, lesson {n} is about>" for n, _ in enumerate(unit["lessons"], 1)]}
                  for u, unit in enumerate(course["units"], 1)],
    }
    return (
        f"A course teaches {name} at level {course['level']}. Its topic: {_line(course['focus'], 300)}. "
        "This is what its lessons teach:\n" + "\n".join(plan) + "\n\n"
        "Write the title, the description and the headings. Everything in ENGLISH, "
        + ("in simple words.\n" if english else f"without a word of {name}: the learner reads English.\n")
        + "A heading has two to seven words, says what is taught, and has no number in front. No two "
          "are the same.\nReply with ONE JSON object and nothing else, in exactly this shape:\n"
        + json.dumps(shape, ensure_ascii=False)
    )


def read_headings(reply: str, course: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The headings as a course without items, "" where one is missing; None when the
    answer can't be read."""
    try:
        data = model_json.read_object(reply)
    except model_json.NoJsonError:
        return None

    def heading(value: Any) -> str:
        if isinstance(value, dict):
            value = value.get("title")
        return _NUMBERED.sub("", _clean(value, MAX_HEADING)).strip().rstrip(".")

    def at(values: Any, index: int) -> Any:
        return values[index] if isinstance(values, list) and index < len(values) else None

    units = []
    for u, unit in enumerate(course["units"]):
        given = at(data.get("units"), u)
        lessons = given.get("lessons") if isinstance(given, dict) else None
        units.append({"title": heading(given),
                      "lessons": [{"title": heading(at(lessons, n))} for n in range(len(unit["lessons"]))]})
    return {"language": course["language"], "title": heading(data.get("title")),
            "description": _clean(data.get("description"), MAX_DESCRIPTION), "units": units}
