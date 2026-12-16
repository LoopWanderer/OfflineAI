"""fonts.py -- find a real font for the Brand Designer's wordmark and kit.

Each font id in `config.BRAND_FONTS` lists candidate file names for a title
and a body weight. They are looked up in this package's `fonts/` folder (the
owner can drop licensed fonts there), then in the usual system font folders
on Windows, Linux and macOS. The first match wins. With none found, Pillow's
built-in scalable font is used and `source` says "built-in", so the kit can
tell the owner.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from backend import config

log = logging.getLogger("offline_ai.atelier.brand_designer.fonts")

FONTS_DIR = Path(__file__).resolve().parent / "fonts"
_SUFFIXES = {".ttf", ".otf", ".ttc"}
BUILT_IN = "built-in"


def search_dirs() -> List[Path]:
    """Folders searched, in priority order (bundled first)."""
    home = Path.home()
    dirs = [FONTS_DIR]
    windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot")
    if windir:
        dirs.append(Path(windir) / "Fonts")
    local = os.environ.get("LOCALAPPDATA")
    if local:
        dirs.append(Path(local) / "Microsoft" / "Windows" / "Fonts")
    dirs += [
        Path("/usr/share/fonts"), Path("/usr/local/share/fonts"),
        home / ".fonts", home / ".local" / "share" / "fonts",
        Path("/Library/Fonts"), Path("/System/Library/Fonts"), home / "Library" / "Fonts",
    ]
    return dirs


@lru_cache(maxsize=1)
def _index() -> Dict[str, Path]:
    """lower-case file name -> path, first folder wins."""
    found: Dict[str, Path] = {}
    for folder in search_dirs():
        if not folder.is_dir():
            continue
        try:
            for path in folder.rglob("*"):
                if path.suffix.lower() in _SUFFIXES and path.is_file():
                    found.setdefault(path.name.lower(), path)
        except OSError:  # pragma: no cover - an unreadable system folder
            log.debug("font scan skipped %s", folder, exc_info=True)
    return found


def clear_cache() -> None:
    _index.cache_clear()


def resolve_font_id(font_id: Optional[str]) -> str:
    font_id = (font_id or "").strip() or config.BRAND_DEFAULT_FONT
    return font_id if font_id in config.BRAND_FONTS else config.BRAND_DEFAULT_FONT


def find_file(name: str) -> Optional[Path]:
    """The installed font file called `name`, or None."""
    return _index().get(name.lower())


def find(font_id: str, weight: str) -> Optional[Path]:
    """The first installed candidate file for `font_id`'s `weight`
    ("title" or "body"), or None."""
    spec = config.BRAND_FONTS[resolve_font_id(font_id)]
    return next((path for name in spec.get(weight, ()) if (path := find_file(name))), None)


def load(font_id: str, weight: str, size: int) -> Tuple[object, str]:
    """(Pillow font, source name). Falls back to the built-in font."""
    from PIL import ImageFont

    path = find(font_id, weight)
    if path is not None:
        try:
            return ImageFont.truetype(str(path), size), path.name
        except OSError:
            log.warning("brand designer: font '%s' unreadable -- built-in font", path)
    return ImageFont.load_default(size=size), BUILT_IN


def report(font_id: str) -> Dict[str, str]:
    """Which files a kit in `font_id` would use (for the UI and brand.json)."""
    font_id = resolve_font_id(font_id)
    out = {"id": font_id, "name": config.BRAND_FONTS[font_id]["name"]}
    for weight in ("title", "body"):
        path = find(font_id, weight)
        out[weight] = path.name if path is not None else BUILT_IN
    return out


def catalog() -> List[Dict[str, str]]:
    return [report(font_id) for font_id in config.BRAND_FONTS]
