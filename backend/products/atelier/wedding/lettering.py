"""lettering.py -- the invitation's fonts, and which one prints which letters (KI-203).

No font has every letter. The script font for the couple's names has no Greek, and
neither it nor the serif has Chinese, Japanese or Korean. A letter that a font lacks
prints as an empty box. So each word goes to the first font that has all its letters:

  1. the font the setting names (`config.WEDDING_INVITE_TITLE_FONT` / `_BODY_FONT`),
  2. for the names: the body font,
  3. `config.WEDDING_INVITE_FALLBACK_FONTS`, in order, from `fonts/` or the system,
  4. Pillow's built-in font, which has plain English only.

A letter that none of them has is reported by `missing()`, and the invitation is
refused with a plain message instead of being printed with a box in it.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from backend import config
from backend.products.atelier.brand_designer import fonts as system_fonts

log = logging.getLogger("offline_ai.atelier.wedding.lettering")

FONTS_DIR = Path(__file__).resolve().parent / "fonts"

# Chinese, Japanese and Korean characters, with their punctuation.
_CJK = "ᄀ-ᇿ⺀-〿぀-ㇿ㈀-鿿ꥠ-꥿가-퟿豈-﫿︰-﹏＀-￯\U00020000-\U0003ffff"
_SEGMENT_RE = re.compile(f"[{_CJK}]+|[^{_CJK} ]+| +")

# The faces inside Noto's CJK collections, which hold one file's letters in the form
# each country writes them. Other collections: their first face.
_CJK_FACES = {"ja": 0, "ko": 1, "zh-hans": 2, "zh-hant": 3}

# A code point that will never be a letter: what a font prints for it is its "missing" box.
_NEVER_A_LETTER = "\U0010ffff"


@dataclass(frozen=True)
class Face:
    """A font file, or Pillow's built-in font (`path` None)."""

    path: Optional[Path]
    index: int = 0

    def load(self, size: int, **kwargs):
        from PIL import ImageFont

        if self.path is None:
            return ImageFont.load_default(size=size)
        return ImageFont.truetype(str(self.path), size, index=self.index, **kwargs)


BUILT_IN = Face(None)


def tidy(text: str) -> str:
    """`text` with every accent joined to its letter ("e" + accent -> "é", as a Mac may
    send it) and without control characters. A name's own form of a Chinese character is
    kept: the general rule would swap it for the common one."""
    text = re.sub(r"[^豈-﫿\U0002f800-\U0002fa1f]+",
                  lambda part: unicodedata.normalize("NFC", part.group()), text or "")
    return "".join(c for c in text if c.isspace() or unicodedata.category(c) != "Cc")


def writing(text: str) -> str:
    """Whose form of the shared Chinese characters `text` needs: "ja", "ko", "zh-hant"
    (traditional) or "zh-hans" (simplified)."""
    if re.search("[ぁ-ヿ]", text):
        return "ja"
    if re.search("[ᄀ-ᇿ가-힣]", text):
        return "ko"

    def has(char: str, charset: str) -> bool:
        try:
            return bool(char.encode(charset))
        except UnicodeEncodeError:
            return False

    han = re.findall("[一-鿿]", text)
    traditional = any(has(c, "big5") and not has(c, "gb2312") for c in han)
    return "zh-hant" if traditional else "zh-hans"


def has_cjk(text: str) -> bool:
    return bool(re.search(f"[{_CJK}]", text))


def _find(name: str) -> Optional[Path]:
    """The font file `name`: in `fonts/`, else among the system's fonts."""
    bundled = FONTS_DIR / name
    return bundled if bundled.is_file() else system_fonts.find_file(name)


def faces(names: Sequence[str], language: str = "zh-hans") -> List[Face]:
    """The installed fonts among `names`, in order, then the built-in one."""
    found: List[Face] = []
    for name in names:
        path = _find(name)
        if path is None:
            continue
        in_collection = path.suffix.lower() == ".ttc" and "cjk" in path.name.lower()
        face = Face(path, _CJK_FACES[language] if in_collection else 0)
        if face not in found and _sample(face) is not None:
            found.append(face)
    return found + [BUILT_IN]


@lru_cache(maxsize=64)
def _sample(face: Face):
    """The font at a size for looking at letters, and what it prints for a letter it
    lacks. None for a file that isn't a font."""
    from PIL import ImageFont

    try:
        font = face.load(32, **({} if face.path is None else {"layout_engine": ImageFont.Layout.BASIC}))
    except OSError:
        log.warning("wedding: font file '%s' can't be read; using the next one", face.path)
        return None
    return font, _picture(font, _NEVER_A_LETTER)


def _picture(font, char: str) -> Tuple[tuple, bytes]:
    mask = font.getmask(char, mode="1")
    return mask.size, bytes(mask)


@lru_cache(maxsize=8192)
def has_letter(face: Face, char: str) -> bool:
    """Whether `face` can print `char`. Spaces and invisible joiners print nothing."""
    if char.isspace() or unicodedata.category(char) == "Cf" or "︀" <= char <= "️":
        return True
    font, box = _sample(face)
    return _picture(font, char) != box


def _letters(text: str) -> List[str]:
    """`text` letter by letter, each with the marks that belong to it."""
    letters: List[str] = []
    for char in text:
        joins = unicodedata.category(char) in ("Mn", "Mc", "Me", "Cf")
        if joins and letters:
            letters[-1] += char
        else:
            letters.append(char)
    return letters


class Lettering:
    """One size of type, with the fonts that step in for the letters it lacks."""

    def __init__(self, names: Sequence[str], size: int, language: str = "zh-hans"):
        self.size = size
        self.faces = faces(names, language)
        self._fonts: Dict[Face, object] = {}

    def _font(self, face: Face):
        if face not in self._fonts:
            self._fonts[face] = face.load(self.size)
        return self._fonts[face]

    def _face_for(self, text: str) -> Optional[Face]:
        return next((face for face in self.faces if all(has_letter(face, c) for c in text)), None)

    def missing(self, text: str) -> str:
        """The letters of `text` that no font has, each once."""
        lost = (letter for letter in _letters(tidy(text)) if self._face_for(letter) is None)
        return "".join(dict.fromkeys(lost))

    def runs(self, text: str) -> List[Tuple[str, Face]]:
        """`text` in stretches that one font prints: whole words where a font has all
        their letters, else letter by letter."""
        parts: List[Tuple[str, Optional[Face]]] = []  # None: a space
        for segment in _SEGMENT_RE.findall(text):
            whole = self._face_for(segment)
            if segment.isspace():
                parts.append((segment, None))
            elif whole:
                parts.append((segment, whole))
            else:
                parts += [(letter, self._face_for(letter) or self.faces[0]) for letter in _letters(segment)]
        runs: List[Tuple[str, Face]] = []
        for n, (part, face) in enumerate(parts):
            if face is None:
                # Between two fonts the space is the stand-in's: a script's is narrow.
                before = runs[-1][1] if runs else self.faces[0]
                after = parts[n + 1][1] if n + 1 < len(parts) else before
                face = after if before == self.faces[0] else before
            if runs and runs[-1][1] == face:
                part = runs.pop()[0] + part
            runs.append((part, face))
        return runs

    def width(self, text: str) -> float:
        return sum(self._font(face).getlength(part) for part, face in self.runs(text))

    def extent(self, text: str) -> Tuple[int, int]:
        """How far `text` reaches above and below the line it stands on."""
        metrics = [self._font(face).getmetrics() for _part, face in self.runs(text)]
        return max((m[0] for m in metrics), default=0), max((m[1] for m in metrics), default=0)

    def draw(self, draw, x: float, baseline: float, text: str, fill) -> None:
        for part, face in self.runs(text):
            font = self._font(face)
            draw.text((x, baseline), part, font=font, fill=fill, anchor="ls")
            x += font.getlength(part)
