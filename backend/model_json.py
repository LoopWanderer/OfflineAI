"""model_json.py -- read the JSON object in a model's reply, small slips included (KI-245).

A small model gets nearly all of a JSON answer right and then leaves out one comma or
the last bracket, or copies a `{...}` from the app's own example. Asking again costs
seconds and often brings the same text back, letter for letter. So `read_object` first
reads the reply as it is and, when that fails, once more with such slips mended:

  * a missing comma between two values or before the next key,
  * a comma too many ("[1, 2,]"),
  * brackets left open at the end, or closed in the wrong order,
  * `{...}`, `[...]` and `...` from an example: empty, or nothing.

It never guesses at words: a text that isn't closed, an unquoted word or a key without a
value stays an error. A reply that was cut off because it got too long isn't mended
either: closing its brackets would pass half an answer off as a whole one.

One more slip is read only for a caller that asks for it (`names_in_lists`), since it is
a question of what the list is for: `["Ella": "in the hut"]`, a list written like an
object, is `[{"Ella": "in the hut"}]` (KI-250).
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from backend import vlm

_ELLIPSIS = re.compile(r"\.{3}|…")
_EMPTY = re.compile(r"[{\[]\s*(?:\.{3}|…)\s*[}\]]")
_PLAIN = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|\b(?:true|false|null|True|False|None)\b")
_PYTHON_WORDS = {"True": "true", "False": "false", "None": "null"}
# "(" stands for the object put around one `"name": value` in a list.
_CLOSES = {"{": "}", "[": "]", "(": "}"}


class NoJsonError(ValueError):
    """The reply holds no JSON object that can be read. `near`: the piece of it around
    the place where it goes wrong, if there is one."""

    def __init__(self, message: str, near: str = "") -> None:
        super().__init__(message)
        self.near = near


def read_object(reply: str, *, names_in_lists: bool = False) -> Dict[str, Any]:
    """The JSON object in `reply` (a code fence or sentences around it don't matter).
    Raises `NoJsonError`, whose text can be sent back to the model."""
    text = str(reply or "")
    start = text.find("{")
    if start < 0:
        raise NoJsonError("the reply holds no JSON object")
    try:
        data = json.loads(text[start:text.rfind("}") + 1], strict=False)
    except json.JSONDecodeError as exc:
        if vlm.ran_out_of_room(reply):
            raise NoJsonError("the JSON stops before its end: make it shorter") from exc
        mended = _mend(text[start:], names_in_lists)
        try:
            data = json.loads(mended, strict=False) if mended else None
        except json.JSONDecodeError:
            data = None
        if data is None:
            raise NoJsonError(f"the JSON does not parse: {exc.msg} at char {exc.pos}",
                              exc.doc[max(0, exc.pos - 60):exc.pos + 30].strip()) from exc
    if not isinstance(data, dict):
        raise NoJsonError("the JSON is not an object")
    return data


def _end_of_text(text: str, start: int) -> int:
    """The place after the quote that ends the text begun at `start`, or -1."""
    i = start + 1
    while i < len(text):
        if text[i] == "\\":
            i += 1
        elif text[i] == '"':
            return i + 1
        i += 1
    return -1


def _mend(text: str, names_in_lists: bool = False) -> Optional[str]:
    """`text`, from its first "{" to the end of that object, with the slips above mended;
    None when something else is wrong with it."""
    out: List[str] = []
    open_brackets: List[str] = []
    after_value = False  # a value just ended: the next one needs a comma before it

    def drop_last_comma() -> None:
        for at in range(len(out) - 1, -1, -1):
            if out[at].strip():
                if out[at] == ",":
                    del out[at]
                return

    def close() -> None:
        drop_last_comma()
        out.append(_CLOSES[open_brackets.pop()])

    def name_to_object() -> bool:
        """Put an object around the text that ended last, the name in `["name": value]`."""
        last = next((at for at in range(len(out) - 1, -1, -1) if out[at].strip()), -1)
        if open_brackets[-1:] != ["["] or not after_value or not out[last].startswith('"'):
            return False
        out.insert(last, "{")
        open_brackets.append("(")
        return True

    i = 0
    while i < len(text):
        char = text[i]
        if char.isspace():
            out.append(char)
            i += 1
            continue
        if after_value and open_brackets[-1:] == ["("]:
            close()  # `name: value` is complete
        if char == ":" and names_in_lists:
            name_to_object()
        if char == ",":
            if after_value:
                out.append(",")
            after_value = False
            i += 1
            continue
        if char == ":":
            out.append(":")
            after_value = False
            i += 1
            continue
        if char in "}]":
            if char in (_CLOSES[b] for b in open_brackets):
                while _CLOSES[open_brackets[-1]] != char:
                    close()
                close()
                if not open_brackets:
                    return "".join(out)
                after_value = True
            i += 1  # one that closes nothing is left out
            continue
        ellipsis = _ELLIPSIS.match(text, i)
        if ellipsis:
            i = ellipsis.end()
            continue
        if after_value:
            out.append(",")
        empty = _EMPTY.match(text, i)
        plain = _PLAIN.match(text, i)
        if empty:
            out.append(char + _CLOSES[char])
            i, after_value = empty.end(), True
        elif char in "{[":
            open_brackets.append(char)
            out.append(char)
            i, after_value = i + 1, False
        elif char == '"':
            end = _end_of_text(text, i)
            if end < 0:
                return None
            out.append(text[i:end])
            i, after_value = end, True
        elif plain:
            out.append(_PYTHON_WORDS.get(plain.group(0), plain.group(0)))
            i, after_value = plain.end(), True
        elif not open_brackets or text.startswith("```", i):
            break  # what comes after the object
        else:
            return None
    while open_brackets:
        close()
    return "".join(out)
