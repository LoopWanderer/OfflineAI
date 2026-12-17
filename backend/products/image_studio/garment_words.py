"""garment_words.py -- what a garment looks like, in words for the try-on (KI-248).

The try-on model sees the garment's picture beside the person, but that is often not
enough: told only "the upper-body garment", it put a red striped top on as a white
T-shirt in two of three tries. With a short description ("the red cotton shirt with a
V-neck, long sleeves") the same tries came out right. So the text always says what the
garment is, in this order:

  1. the user's own words: typed on the page, or the ones the garment was designed from;
  2. what the photo reader (the VLM) says about the garment's picture, `read()`;
  3. the category's general words ("upper-body garment"), when the reader fails or
     can't tell. The try-on never fails for want of a description.

Like the room's floor (`virtual_staging/describe.py`, whose cache this shares), an answer
is kept for the session, so that a second try with the same picture doesn't ask again.
"""

from __future__ import annotations

import io
import logging
import re
from pathlib import Path
from typing import List, Optional

from backend import config
from backend.products.image_studio.virtual_staging import describe

log = logging.getLogger("offline_ai.image_studio.garment_words")

MAX_CHARS = 300

_ARTICLE = re.compile(r"^(?:an?|the|my|this|one)\s+", re.I)
# How an answer may begin that should have been the garment alone.
_LEAD_IN = re.compile(
    r"^(?:(?:the|this) (?:image|picture|photo|garment) (?:shows|is|features|depicts)|(?:this|it) is|"
    r"(?:an?|the) (?:image|picture|photo) of|garment\s*:)\s+", re.I)
_MISSING = re.compile(r"(?:and |with )?(?:no|without)\b", re.I)
_NO_ANSWER = re.compile(
    r"\b(?:none|unknown|unclear|unsure|not (?:visible|sure|clear)|no (?:garment|clothing|clothes)|"
    r"can(?:not|'t|’t)|unable|sorry)\b", re.I)


def tidy(text: object, *, limit: int = MAX_CHARS) -> str:
    """One line that fits after "wearing the": without quotes around it, a first "a" or
    "the" or a last full stop, and cut between two words when it is too long."""
    line = " ".join(str(text or "").split()).strip("\"'“”„ ")
    line = _ARTICLE.sub("", line)
    if len(line) > limit:
        line = line[:limit + 1].rsplit(" ", 1)[0]
    return line.rstrip(".,;: ")


# The choice itself, when the reader doesn't choose: it says nothing about this garment.
_NOT_CHOSEN = re.compile(
    r"(?:\s*\b(?:and|with|has|in))?\s*\b(?:any\s+|an?\s+|some\s+)?(?:stripes,\s*)?(?:an?\s+)?"
    r"(?:pattern\s+(?:or|and)\s+(?:an?\s+)?print|print\s+(?:or|and)\s+(?:an?\s+)?pattern)\b", re.I)
_BARE = re.compile(r"(?:any |an? |some )?(?:pattern|print)s?", re.I)


def _words(text: str) -> List[str]:
    return re.findall(r"\w+", text.casefold())


def _is_copied(part: str) -> bool:
    """Whether a piece of the answer is a piece of the app's own question: "the sleeves",
    "where it is" (KI-256). The names of the garment don't count, they can be right."""
    said = _words(part)
    for asked in map(_words, config.IMAGE_STUDIO_TRYON_DESCRIBE_PROMPT.split("{part}")):
        if any(asked[at:at + len(said)] == said for at in range(len(asked) - len(said) + 1)):
            return True
    return False


def _of_the_garment(text: str) -> List[str]:
    """The pieces of the answer that tell something about this garment."""
    parts = [part.strip().rstrip(".") for part in _NOT_CHOSEN.sub("", text).split(",")]
    # "no sleeves" in a picture's text draws sleeves: what isn't there is left out.
    return [part for part in parts
            if part and not _MISSING.match(part) and not _BARE.fullmatch(part) and not _is_copied(part)]


def from_answer(reply: str) -> str:
    """The garment in the photo reader's answer, or "" when it names none."""
    data = describe.parse_json(reply)
    if data is not None:
        text = data.get("garment")
        text = text if isinstance(text, str) else ""
    else:
        text = reply or ""
        if "{" in text or "<" in text or len(text) > 2 * MAX_CHARS:
            return ""  # broken JSON or an essay, not a description
    text = _LEAD_IN.sub("", " ".join(text.split()).strip("\"'“” "))
    words = tidy(", ".join(_of_the_garment(text)))
    if len(words.split()) < 2 or "<" in words or _NO_ANSWER.search(words):
        return ""
    return words


def _question(category: str) -> str:
    part = config.IMAGE_STUDIO_TRYON_CATEGORIES[category]["reader_noun"]
    return config.IMAGE_STUDIO_TRYON_DESCRIBE_PROMPT.replace("{part}", part)


def _key(picture: bytes, category: str) -> str:
    return describe._cache_key("garment", picture, _question(category))  # noqa: SLF001


def known(path: Path, category: str) -> Optional[str]:
    """What was read from this picture before, or None."""
    found = describe._cache_get(_key(describe.as_png(path.read_bytes()), category))  # noqa: SLF001
    return None if found is None else str(found)


def read(path: Path, category: str) -> str:
    """The garment in this picture, or "" when the answer can't be used. The caller has
    made the photo reader resident (unless `known` has the answer already)."""
    picture = describe.as_png(path.read_bytes())
    key = _key(picture, category)
    found = describe._cache_get(key)  # noqa: SLF001
    if found is not None:
        return str(found)
    reply = describe._ask(_question(category), picture)  # noqa: SLF001
    words = from_answer(reply)
    if config.component_mode("vlm") != "real":
        # The stand-in's sentence says nothing about the picture. With the real picture
        # engine no words are better than made-up ones.
        words = _by_colour(picture, category) if config.component_mode("comfy") != "real" else ""
    if words:
        describe._cache_put(key, words)  # noqa: SLF001
        log.info("try-on: the garment in the picture: %s", words)
    else:
        log.warning("try-on: the photo reader gave no description of the garment: %r", (reply or "")[:200])
    return words


def _by_colour(picture: bytes, category: str) -> str:
    """Mock mode only: the colour in the middle of the picture."""
    from PIL import Image, ImageStat

    with Image.open(io.BytesIO(picture)) as opened:
        rgb = opened.convert("RGB")
    w, h = rgb.size
    middle = rgb.crop((w // 3, h // 3, max(w // 3 + 1, 2 * w // 3), max(h // 3 + 1, 2 * h // 3)))
    colour = describe.colour_name(tuple(ImageStat.Stat(middle).mean[:3]))
    return f"{colour} {config.IMAGE_STUDIO_TRYON_CATEGORIES[category]['prompt_noun']}"
