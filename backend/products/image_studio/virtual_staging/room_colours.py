"""room_colours.py -- the colours of a room's walls, floor and ceiling, read from its
photo for the parts of the look-around tour that AI invents (KI-229, the owner's answer X).

Told only to go on with "one continuous room", FLUX.1-Fill paints the walls it invents
greyer than the photo's. With the colours named in the text they keep the photo's warmth
(DV-373). So the photo reader (the VLM) names them, and `phrase` puts them into the text:
"with warm yellow walls, a beige carpet floor and a white ceiling".

The user's own description of the room comes first: with one, the photo isn't read. A
surface the reader can't see or isn't sure about is left out, and so is one with two
answers ("warm yellow, white tiled"); without any the text is the one there was before.
The tour never fails for want of the colours.

Answers are kept for the session in the cache of `describe.py`, which is wiped with it.
"""

from __future__ import annotations

import io
import logging
import re
from typing import Dict, Optional

from PIL import Image, ImageStat

from backend import config
from backend.products.image_studio.virtual_staging import describe

log = logging.getLogger("offline_ai.image_studio.virtual_staging.room_colours")

SURFACES = ("walls", "floor", "ceiling")
_READ_EDGE = 1024  # what the reader gets to see; its own limit is about the same
_NOT_SURE = frozenset({"none", "unknown", "n/a", "visible", "unclear", "cannot", "can't", "unsure",
                       "not", "no", "maybe", "various", "different"})
# "beige carpet" is a floor, though "carpet" must never come out of a style reference.
_OBJECTS = describe._FURNITURE_WORDS - {"carpet"}  # noqa: SLF001
# Two answers in one field: the reader hasn't decided, or has copied the question.
_TWO_ANSWERS = re.compile(r"[,;/|]|\bor\b")
# The question's own words, sent back without its < >.
_ECHO = frozenset("one two three four five to words the shade and colour color then finish material".split())
_OWN_NAME = re.compile(r"\s+(?:(?:painted\s+)?walls?|floor(?:ing)?|floors|ceilings?)$")
_ARTICLE = re.compile(r"^(?:an?|the)\s+")


def _surface(name: str, value: object) -> str:
    """"warm yellow" for the answer "Warm yellow walls.", "" for one that says nothing."""
    if not isinstance(value, str) or _TWO_ANSWERS.search(value.lower().strip(" .,;:")):
        return ""
    if name == "floor":
        text = describe.clean_floor(value)
    else:
        text = _ARTICLE.sub("", " ".join(value.lower().split()).strip(" .,;:"))
        text = _OWN_NAME.sub("", text)
    words = re.findall(r"[a-z/']+", text)
    if not words or len(words) > 6 or "<" in text or set(words) & (_NOT_SURE | _OBJECTS) \
            or set(words) <= _ECHO or text in (*SURFACES, "wall"):
        return ""
    return text


def from_answer(reply: str) -> Dict[str, str]:
    """The surfaces the reader named, without those it isn't sure about."""
    data = describe.parse_json(reply) or {}
    found = {name: _surface(name, data.get(name)) for name in SURFACES}
    return {name: text for name, text in found.items() if text}


def phrase(colours: Dict[str, str]) -> str:
    """"with warm yellow walls, a beige carpet floor and a white ceiling", or ""."""
    parts = []
    for name in SURFACES:
        text = colours.get(name)
        if text:
            article = "" if name == "walls" else ("an " if text[0] in "aeiou" else "a ")
            parts.append(f"{article}{text} {name}")
    if not parts:
        return ""
    return "with " + (parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1])


def _small(photo: Image.Image) -> bytes:
    small = photo.convert("RGB")
    small.thumbnail((_READ_EDGE, _READ_EDGE), Image.LANCZOS)
    buffer = io.BytesIO()
    small.save(buffer, format="PNG")
    return buffer.getvalue()


def _key(picture: bytes) -> str:
    return describe._cache_key("room_colours", picture, config.IMAGE_STUDIO_LOOKAROUND_COLOURS_PROMPT)  # noqa: SLF001


def known(photo: Image.Image) -> Optional[str]:
    """The phrase read from this photo before, or None."""
    found = describe._cache_get(_key(_small(photo)))  # noqa: SLF001
    return None if found is None else str(found)


def read(photo: Image.Image) -> str:
    """The phrase for this photo, or "". The caller has made the photo reader resident."""
    picture = _small(photo)
    reply = describe._ask(config.IMAGE_STUDIO_LOOKAROUND_COLOURS_PROMPT, picture)  # noqa: SLF001
    colours = from_answer(reply)
    if config.component_mode("vlm") != "real":
        # The stand-in's sentence says nothing about the photo. With the real picture
        # engine no colours are better than made-up ones.
        colours = _by_pixels(picture) if config.component_mode("comfy") != "real" else {}
    words = phrase(colours)
    if words:
        describe._cache_put(_key(picture), words)  # noqa: SLF001
        log.info("look-around: the room in the photo: %s (the reader said %r)", words, (reply or "")[:200])
    else:
        log.warning("look-around: the photo reader named no colours: %r", (reply or "")[:200])
    return words


def _by_pixels(picture: bytes) -> Dict[str, str]:
    """Mock mode only: the colours of the photo's middle, bottom and top."""
    with Image.open(io.BytesIO(picture)) as opened:
        rgb = opened.convert("RGB")
    w, h = rgb.size
    bands = {"walls": (0.35, 0.6), "floor": (0.85, 1.0), "ceiling": (0.0, 0.08)}
    return {name: describe.colour_name(tuple(ImageStat.Stat(
        rgb.crop((0, int(h * top), w, max(int(h * top) + 1, int(h * low))))).mean[:3]))
        for name, (top, low) in bands.items()}
