"""exercises.py -- exercises with one right answer (KI-220).

The chat model writes exercises with two right answers ("Je veux ___, s'il vous plaît."),
with the gap in the wrong place, or with the answer already in the question. Three steps
keep those out of a lesson:

  1. `tidy` -- what code can settle. The model gives a whole sentence and the word to
     leave out, so the gap is where the answer goes; a gap it made itself is checked.
     Multiple choice has one right option among different ones. The instruction is a
     fixed English sentence, not the model's.
  2. `solving_messages` / `keep_solved` -- the model solves its own exercises without
     seeing the answers. One with another answer, or a second one, is dropped.
  3. `from_vocabulary` -- a lesson left without an exercise gets one made from its own
     words, which has one right answer by construction.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence

from backend.products.atelier.language_teacher import wording

ITEM_EXERCISE = "exercise"
EX_FILL_BLANK = "fill_blank"
EX_TRANSLATE = "translate"
EX_MULTIPLE_CHOICE = "multiple_choice"
EXERCISE_TYPES = (EX_FILL_BLANK, EX_TRANSLATE, EX_MULTIPLE_CHOICE)

GAP = "___"
MAX_CHOICES = 5
# A longer translation can nearly always be put another way, which the page would mark wrong.
MAX_TRANSLATED_WORDS = 4
MAX_TRANSLATED_CHARACTERS = 10  # Chinese and Japanese, which have no spaces

_GAP = re.compile(r"_+(?:\s*_+)*|\[\s*\]|\(\s*\)")
_LETTER = re.compile(r"\(?([A-Za-z])(?:[).:]\s*(.*))?", re.S)
# "Translate into German: 'the suitcase'": the instruction, then what it is about.
_INSTRUCTED = re.compile(r"[^:\n]{3,80}:\s*(['\"„“«「])((?:(?!\1).)+)['\"“”»」][.?!]?\s*", re.S)


def normalize_answer(text: str) -> str:
    """Normalize an exercise answer for comparison: NFC, casefold, collapse
    whitespace, strip surrounding punctuation. Deliberately simple + identical
    to the client-side JS in atelier_language_teacher.js so a check made in the
    browser and one made here agree."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFC", text).strip().casefold()
    norm = " ".join(norm.split())
    # strip a leading/trailing run of common punctuation
    return norm.strip(" \t\r\n.,!?;:¿¡\"'()[]{}«»。！？、")


def _text(value: Any) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


def _spaced(language: str) -> bool:
    return language not in ("zh", "ja")


def _places(phrase: str, text: str, language: str) -> List[re.Match]:
    """Where `phrase` stands in `text`, as whole words in languages that have spaces."""
    if not phrase:
        return []
    edge = r"(?<!\w){}(?!\w)" if _spaced(language) else "{}"
    return list(re.finditer(edge.format(re.escape(phrase)), text, re.I))


def _length(text: str, language: str) -> int:
    return len(text.split()) if _spaced(language) else sum(ch.isalpha() for ch in text)


def _with_gap(sentence: str, answer: str, language: str) -> Optional[str]:
    """The sentence with a gap for `answer`, or None when that can't be right."""
    gaps = _GAP.findall(sentence)
    if not gaps:
        places = _places(answer, sentence, language)
        if len(places) != 1:
            return None  # not in the sentence, or there twice: no telling which
        start, end = places[0].span()
        question = sentence[:start] + GAP + sentence[end:]
    elif len(gaps) == 1:
        # Its own gap: the answer must not stand beside it as well ("My sister ___ is").
        if _places(answer, sentence, language):
            return None
        question = _GAP.sub(GAP, sentence)
        before, after = (side.split() for side in question.split(GAP))
        words = answer.split()
        if _spaced(language) and words and (
            (before and normalize_answer(before[-1]) == normalize_answer(words[0]))
            or (after and normalize_answer(after[0]) == normalize_answer(words[-1]))
        ):
            return None  # "Ich bin ___." with the answer "bin müde"
    else:
        return None
    return question if _length(question.replace(GAP, " "), language) >= 2 else None


def _choices(item: Dict[str, Any], answer: str) -> Optional[tuple]:
    """(the options, the right one), or None unless one option is the answer."""
    raw = item.get("choices")
    options = [_text(c) for c in raw] if isinstance(raw, list) else []
    seen = [normalize_answer(o) for o in options]
    if not 2 <= len(options) <= MAX_CHOICES or not all(seen) or len(set(seen)) != len(seen):
        return None
    if normalize_answer(answer) in seen:
        return options, options[seen.index(normalize_answer(answer))]
    letter = _LETTER.fullmatch(answer)
    index = ord(letter.group(1).upper()) - ord("A") if letter and not letter.group(2) else -1
    return (options, options[index]) if 0 <= index < len(options) else None


def _practised(item: Dict[str, Any]) -> str:
    """The text an exercise is about, without an instruction the model put before it."""
    text = _text(item.get("sentence")) or _text(item.get("question"))
    instructed = _INSTRUCTED.fullmatch(text)
    return instructed.group(2).strip() if instructed else text


def settle(item: Dict[str, Any]) -> None:
    """Give an exercise of the model's the fields the course schema asks for: a whole
    `sentence` is the question, and an answer like "B" the option it stands for."""
    if not _text(item.get("question")) and _text(item.get("sentence")):
        item["question"] = item["sentence"]
    options = _choices(item, _text(item.get("answer")))
    if options and item.get("exercise_type") == EX_MULTIPLE_CHOICE:
        item["choices"], item["answer"] = options


def language_fault(item: Dict[str, Any], language: str, language_name: str) -> Optional[str]:
    """What an exercise has in the wrong language, in words for the model, or None."""
    question, answer = _practised(item), _text(item.get("answer"))
    kind = item.get("exercise_type")
    quotes = language != "en"
    if kind == EX_TRANSLATE:
        if language == "en":
            return "an English course has no 'translate' exercises; use 'fill_blank' or 'multiple_choice'"
        if wording.is_not_english(question):
            return "'question' must be the English text to translate"
        if wording.is_not_in(answer, language):
            return f"'answer' must be in {language_name}"
    elif kind == EX_FILL_BLANK or _GAP.search(question):
        if wording.is_not_in(_GAP.sub(" ", question), language, sentence=True):
            return f"the sentence must be in {language_name}"
    elif wording.is_not_english(question, quotes_allowed=quotes) and wording.is_not_in(
            question, language, sentence=True):
        return f"'question' must be in English or {language_name}"
    written = " ".join([answer, *(c for c in item.get("choices") or [] if isinstance(c, str))])
    if language in ("en", "es", "fr", "de") and wording.letters(written).foreign:
        return f"the answer and the choices must be in {language_name}"
    return None


def tidy(item: Dict[str, Any], language: str, language_name: str) -> Optional[Dict[str, Any]]:
    """The exercise as the page shows it, or None when code can tell that it is no good."""
    kind, question, answer = item.get("exercise_type"), _practised(item), _text(item.get("answer"))
    if not answer or not question or language_fault(item, language, language_name):
        return None
    options = _choices(item, answer)
    if kind == EX_TRANSLATE:
        longest = MAX_TRANSLATED_WORDS if _spaced(language) else MAX_TRANSLATED_CHARACTERS
        if _length(answer, language) > longest:
            return None
        options, instruction = None, f"Translate into {language_name}."
    elif kind == EX_MULTIPLE_CHOICE and not options:
        return None
    elif kind == EX_FILL_BLANK or _GAP.search(question):
        question = _with_gap(question, options[1] if options else answer, language)
        if not question:
            return None
        # With options to choose from it is multiple choice, whatever the model called it.
        kind = EX_MULTIPLE_CHOICE if options else EX_FILL_BLANK
        instruction = "Choose what belongs in the gap." if options else "Fill in the gap."
    else:
        instruction = "Choose the right answer."

    out = {"type": ITEM_EXERCISE, "exercise_type": kind, "instruction": instruction,
           "question": question, "answer": options[1] if options else answer}
    if options:
        out["choices"] = options[0]
    hint = _text(item.get("hint"))
    tells = language == "en" and _places(out["answer"], hint, language)
    if hint and GAP in question and not tells \
            and not wording.is_not_english(hint, quotes_allowed=language != "en"):
        out["hint"] = hint
    return out


# ===========================================================================
# The model solves its own exercises
# ===========================================================================


def _stable(text: str) -> int:
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest(), 16)


def _shuffled(choices: Sequence[str], seed: str) -> List[str]:
    """Always the same order for the same exercise, but not the model's, which likes to
    put the right answer first."""
    return sorted(choices, key=lambda choice: _stable(f"{seed}|{choice}"))


def solving_prompt(exercises: Sequence[Dict[str, Any]], language_name: str, level: str) -> str:
    """The exercises without their answers."""
    lines = []
    for number, ex in enumerate(exercises, 1):
        line = f"{number}. {ex['instruction']} {ex['question']}"
        if ex.get("hint"):
            line += f" (Meaning: {ex['hint']})"
        if ex.get("choices"):
            line += " Options: " + " ".join(
                f"{chr(65 + i)}) {c}" for i, c in enumerate(_shuffled(ex["choices"], ex["question"])))
        lines.append(line)
    return (
        f"Solve these {language_name} exercises for learners at level {level}.\n"
        "Give EVERY answer that would be right. If two or more are right, list them all.\n"
        f"Where there are options, give the letters of all options that are right. Where "
        f"there is a gap, give only the {language_name} word or words that go into it.\n\n"
        + "\n".join(lines)
        + '\n\nReply with one JSON object and nothing else: the number of each exercise and '
          'the list of its right answers, like {"1": ["B"], "2": ["word", "other word"]}'
    )


def parse_solutions(reply: str) -> Optional[Dict[int, List[str]]]:
    start, end = (reply or "").find("{"), (reply or "").rfind("}")
    try:
        data = json.loads(reply[start:end + 1]) if 0 <= start < end else None
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    out: Dict[int, List[str]] = {}
    for key, value in data.items():
        number = re.search(r"\d+", str(key))
        values = value if isinstance(value, list) else [value]
        if number:
            out[int(number.group())] = [_text(v) for v in values if _text(v)]
    return out


def _solved(ex: Dict[str, Any], given: Sequence[str]) -> bool:
    """Whether the model found the exercise's answer and no other."""
    right = normalize_answer(ex["answer"])
    found = set()
    for text in given:
        if ex.get("choices"):
            shuffled = _shuffled(ex["choices"], ex["question"])
            letter = _LETTER.fullmatch(text)
            index = ord(letter.group(1).upper()) - ord("A") if letter else -1
            if normalize_answer(text) not in {normalize_answer(c) for c in shuffled} \
                    and 0 <= index < len(shuffled):
                text = shuffled[index]
        elif normalize_answer(text) == normalize_answer(ex["question"].replace(GAP, ex["answer"])):
            text = ex["answer"]  # the whole sentence, filled in right
        found.add(normalize_answer(text))
    return found == {right}


def keep_solved(exercises: Sequence[Dict[str, Any]],
                solutions: Optional[Dict[int, List[str]]]) -> List[bool]:
    """For each exercise whether it may stay. One the model gave no answer to may not."""
    return [bool(solutions) and _solved(ex, solutions.get(number, []))
            for number, ex in enumerate(exercises, 1)]


# ===========================================================================
# An exercise made from the lesson's own words
# ===========================================================================


def from_vocabulary(lesson_words: Sequence[Dict[str, Any]],
                    course_words: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """"Which word means 'suitcase'?" with one of the lesson's words as the answer, or None
    when the course has no second word with another meaning."""
    def meaning(word):
        return normalize_answer(word.get("translation", ""))

    def apart(a, b):
        """Neither the words nor their meanings contain one another."""
        pairs = ((normalize_answer(a["term"]), normalize_answer(b["term"])), (meaning(a), meaning(b)))
        return all(x and y and x not in y and y not in x for x, y in pairs)

    # "Which word means 'Hotel'?" asks nothing, so a word like that comes last.
    for word in sorted(lesson_words, key=lambda w: normalize_answer(w["term"]) == meaning(w)):
        others: List[Dict[str, Any]] = []
        for other in (*lesson_words, *course_words):
            if len(others) < 2 and apart(word, other) and all(apart(other, o) for o in others):
                others.append(other)
        if others:
            question = f"Which word means “{_text(word['translation']).rstrip('.')}”?"
            return {
                "type": ITEM_EXERCISE, "exercise_type": EX_MULTIPLE_CHOICE,
                "instruction": "Choose the right answer.", "question": question,
                "answer": word["term"],
                "choices": _shuffled([w["term"] for w in (word, *others)], question),
            }
    return None
