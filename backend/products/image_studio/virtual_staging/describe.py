"""describe.py -- what the VLM reads from the staging photos, as prompt text.

Two short Qwen2.5-VL calls (`backend.vlm`, the app's one VLM) that run before
FLUX loads; the service makes the `vlm` model resident for them and swaps it
out before the render (16 GB cannot hold both):

  * **the floor** (furnish + restyle; KI-109). Fill re-draws the whole band over
    the floor, floor included, and with no floor in the prompt it changed a
    polished concrete floor to hardwood on both seeds. A generic "keep the
    existing floor" did nothing; naming it ("on the existing polished grey
    concrete floor") kept it on both. So the VLM names the floor and
    `floor_phrase` builds that phrase.
  * **a style reference** (any mode; KI-111). The IP-Adapter never carried the
    reference's look; a text description did. The VLM answers JSON fields
    (style, colours, materials, light) and `reference_phrase` builds the phrase
    in code, so no piece of furniture from the reference reaches the prompt (a
    free-text caption named the reference's sofa, and Fill drew a sofa in a
    bedroom).

A reply that does not parse gives no phrase (a warning is logged and the job
runs on the presets alone). Results are cached per image + prompt until the
session is wiped (KI-137), so a re-roll of the same photo does not start the VLM again.

Mock mode (`config.component_mode("vlm") == "mock"`): the mock client is still
called (the memory guard and the call path run), but its canned reply is not
JSON, so the description is made from the pixels instead: the colour of the
bottom of the photo for the floor, the main colours of the reference for its
palette. The flow and the prompt plumbing therefore run end to end in the
sandbox; what the real VLM says is a ledger row.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from backend import config, vlm
from backend.products.image_studio import caption

log = logging.getLogger("offline_ai.image_studio.virtual_staging.describe")

# Nouns that must never reach the prompt from a reference description: Fill
# draws whatever piece is named (KI-111 round 12: "a curved sofa" -> a sofa in
# a bedroom). A field item containing one is dropped.
_FURNITURE_WORDS = frozenset({
    "sofa", "sofas", "couch", "couches", "sectional", "chair", "chairs", "armchair",
    "armchairs", "stool", "stools", "bench", "benches", "ottoman", "pouf", "table",
    "tables", "desk", "desks", "bed", "beds", "headboard", "nightstand", "nightstands",
    "dresser", "wardrobe", "cabinet", "cabinets", "sideboard", "shelf", "shelves",
    "bookcase", "lamp", "lamps", "chandelier", "pendant", "sconce", "rug", "rugs",
    "carpet", "curtain", "curtains", "cushion", "cushions", "pillow", "pillows",
    "mirror", "mirrors", "vase", "vases", "plant", "plants", "painting", "artwork",
    "tv", "television", "fireplace", "kitchen", "bedroom", "bathroom", "room",
})
# A floor "description" with one of these words is an answer that there is no
# floor to describe ("not visible", "unknown"), not a floor: no phrase.
_NOT_A_FLOOR = frozenset({"none", "unknown", "n/a", "visible", "unclear", "cannot",
                          "can't", "unsure", "no"})
_CACHE_MAX = 64


@dataclass
class Descriptions:
    """What the VLM said, as the job meta records it."""

    floor: str = ""  # the floor in a few words ("polished grey concrete"), or ""
    floor_phrase: str = ""  # "on the existing polished grey concrete floor", or ""
    reference_fields: Dict[str, object] = field(default_factory=dict)
    reference_phrase: str = ""  # "in the style of the reference: ...", or ""
    source: str = ""  # "vlm" | "pixels" (mock) | "cache" | "" (nothing asked)
    seconds: float = 0.0
    warnings: List[str] = field(default_factory=list)

    def to_public(self) -> Dict[str, object]:
        return {
            "floor": self.floor or None,
            "floor_phrase": self.floor_phrase or None,
            "reference_fields": self.reference_fields or None,
            "reference_phrase": self.reference_phrase or None,
            "source": self.source or None,
            "seconds": round(self.seconds, 2),
            "warnings": list(self.warnings),
        }


# ---------------------------------------------------------------------------
# Which calls a job needs, and the per-process cache
# ---------------------------------------------------------------------------


def wants_floor(mode: str) -> bool:
    return mode in config.IMAGE_STUDIO_STAGING_FLOOR_MODES


def reference_prompt(mode: str) -> str:
    if mode == "exterior":
        return config.IMAGE_STUDIO_STAGING_REFERENCE_PROMPT_EXTERIOR
    return config.IMAGE_STUDIO_STAGING_REFERENCE_PROMPT


_cache: "OrderedDict[str, object]" = OrderedDict()
_cache_lock = threading.Lock()


def _cache_key(kind: str, data: bytes, prompt: str) -> str:
    h = hashlib.sha256()
    for part in (kind.encode(), b"\0", prompt.encode(), b"\0", data):
        h.update(part)
    return h.hexdigest()


def _cache_get(key: str):
    with _cache_lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    return None


def _cache_put(key: str, value) -> None:
    with _cache_lock:
        _cache[key] = value
        _cache.move_to_end(key)
        while len(_cache) > _CACHE_MAX:
            _cache.popitem(last=False)


def clear_cache() -> int:
    """Drop every cached description; returns how many there were. Called by
    Image Studio's session-wipe hook (KI-137): they are text about the
    user's photos."""
    with _cache_lock:
        dropped = len(_cache)
        _cache.clear()
    return dropped


def _floor_key(image: bytes) -> str:
    return _cache_key("floor", image, config.IMAGE_STUDIO_STAGING_FLOOR_PROMPT)


def _reference_key(mode: str, reference: bytes) -> str:
    return _cache_key("reference", reference, reference_prompt(mode))


def needs_vlm(mode: str, *, image: Optional[bytes], reference: Optional[bytes]) -> bool:
    """True when the job has a VLM call to make that the cache cannot answer:
    the service then makes the VLM resident before the render. `image` is the
    working-size photo, `reference` the uploaded reference (any format)."""
    if (wants_floor(mode) and image is not None
            and _cache_get(_floor_key(as_png(image))) is None):
        return True
    if reference is not None and _cache_get(_reference_key(mode, as_png(reference))) is None:
        return True
    return False


def wants_vlm(mode: str, *, has_reference: bool) -> bool:
    """True when the job asks the VLM anything at all (cached or not)."""
    return wants_floor(mode) or has_reference


# ---------------------------------------------------------------------------
# Parsing the replies into phrases
# ---------------------------------------------------------------------------


def _clean(text: object) -> str:
    """One line in lower case; "" for a piece of the question's own form ("<the style>")."""
    line = " ".join(str(text or "").split()).strip().strip(".,;:").strip().lower()
    return "" if line.startswith("<") else line


def parse_json(reply: str) -> Optional[dict]:
    """The first {...} object in `reply`, or None."""
    m = re.search(r"\{.*\}", reply or "", re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except (ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None


# The VLM often names the floor by its pieces ("light oak boards"); the phrase
# adds "floor", and English compounds take the singular ("board floor").
_PLURAL_SURFACES = {"boards": "board", "planks": "plank", "tiles": "tile",
                    "slabs": "slab", "pavers": "paver", "flagstones": "flagstone"}


def clean_floor(text: object) -> str:
    """The floor description as it goes into the phrase: lower case, one line,
    without a trailing "floor"/"flooring" (the phrase adds "floor"), a trailing
    plural made singular ("light oak boards" -> "light oak board", so the phrase
    reads "... board floor"), at most six words. "" when nothing usable is left."""
    words = _clean(text).split()
    while words and words[-1] in ("floor", "floors", "flooring", "floorboards"):
        words.pop()
    if words and words[-1] in _PLURAL_SURFACES:
        words[-1] = _PLURAL_SURFACES[words[-1]]
    if words and words[0] in ("a", "an", "the"):
        words = words[1:]
    desc = " ".join(words[:6])
    if not desc or any(w in _NOT_A_FLOOR for w in re.findall(r"[a-z/']+", desc)):
        return ""
    return desc


def floor_phrase(description: str) -> str:
    """`config.IMAGE_STUDIO_STAGING_FLOOR_PHRASE` with the description in it,
    or "" for an empty description."""
    desc = clean_floor(description)
    return config.IMAGE_STUDIO_STAGING_FLOOR_PHRASE.format(floor=desc) if desc else ""


def _no_furniture(items: List[str]) -> List[str]:
    return [i for i in items if not (set(re.findall(r"[a-z]+", i)) & _FURNITURE_WORDS)]


def _list_field(value: object, limit: int) -> List[str]:
    if isinstance(value, str):
        value = value.split(",")
    if not isinstance(value, (list, tuple)):
        return []
    items = [" ".join(_clean(v).split()[:4]) for v in value]
    return _no_furniture([i for i in items if i])[:limit]


def reference_fields(data: dict) -> Dict[str, object]:
    """The usable fields of a reference reply: style and light as short text,
    colours (up to 6) and materials (up to 5) as lists; any item that names a
    piece of furniture or a room is dropped."""
    style = " ".join(_clean(data.get("style")).split()[:5])
    light = " ".join(_clean(data.get("light")).split()[:5])
    return {
        "style": "" if _no_furniture([style]) == [] else style,
        "colours": _list_field(data.get("colours", data.get("colors")), 6),
        "materials": _list_field(data.get("materials"), 5),
        "light": "" if _no_furniture([light]) == [] else light,
    }


def reference_phrase(fields: Dict[str, object]) -> str:
    """Build "in the style of the reference: <style>, a palette of a, b and c,
    m1, m2 finishes, <light>" from `reference_fields` output; "" if every field
    is empty."""
    parts: List[str] = []
    if fields.get("style"):
        parts.append(str(fields["style"]))
    colours = list(fields.get("colours") or [])
    if colours:
        joined = colours[0] if len(colours) == 1 else (
            ", ".join(colours[:-1]) + " and " + colours[-1])
        parts.append("a palette of " + joined)
    materials = list(fields.get("materials") or [])
    if materials:
        parts.append(", ".join(materials) + " finishes")
    if fields.get("light"):
        parts.append(str(fields["light"]))
    if not parts:
        return ""
    return config.IMAGE_STUDIO_STAGING_REFERENCE_PHRASE.format(fields=", ".join(parts))


# ---------------------------------------------------------------------------
# Pixel stand-ins (mock mode only)
# ---------------------------------------------------------------------------

_COLOUR_NAMES: Tuple[Tuple[str, Tuple[int, int, int]], ...] = (
    ("white", (240, 240, 238)), ("cream", (240, 230, 205)), ("beige", (215, 195, 160)),
    ("light grey", (190, 190, 190)), ("grey", (128, 128, 128)),
    ("dark grey", (70, 70, 72)), ("black", (25, 25, 25)), ("tan", (195, 155, 105)),
    ("honey brown", (175, 120, 60)), ("brown", (115, 75, 45)),
    ("dark brown", (65, 42, 28)), ("terracotta", (190, 95, 65)), ("red", (175, 40, 40)),
    ("orange", (230, 140, 45)), ("ochre", (200, 150, 50)), ("yellow", (230, 210, 70)),
    ("olive", (120, 120, 55)), ("sage", (150, 170, 135)), ("green", (60, 135, 70)),
    ("emerald", (20, 110, 80)), ("teal", (40, 125, 125)), ("pale blue", (170, 200, 225)),
    ("blue", (50, 90, 175)), ("navy", (30, 40, 85)), ("blush pink", (230, 180, 180)),
    ("pink", (220, 120, 160)), ("purple", (115, 60, 140)), ("gold", (200, 165, 70)),
)


def colour_name(rgb: Tuple[float, float, float]) -> str:
    """The nearest of a small table of colour names."""
    r, g, b = rgb
    return min(_COLOUR_NAMES,
               key=lambda item: (item[1][0] - r) ** 2 + (item[1][1] - g) ** 2
               + (item[1][2] - b) ** 2)[0]


def _pixel_floor(image: bytes) -> str:
    """Mock stand-in: the colour of the bottom 15 % of the photo."""
    from PIL import Image, ImageStat

    with Image.open(io.BytesIO(image)) as opened:
        rgb = opened.convert("RGB")
    strip = rgb.crop((0, int(rgb.height * 0.85), rgb.width, rgb.height))
    return colour_name(tuple(ImageStat.Stat(strip).mean[:3]))


def _pixel_reference(reference: bytes) -> Dict[str, object]:
    """Mock stand-in: the reference's main colours (up to four), no style,
    materials or light."""
    from PIL import Image

    with Image.open(io.BytesIO(reference)) as opened:
        small = opened.convert("RGB").resize((64, 64))
    quant = small.quantize(colors=6)
    palette = quant.getpalette() or []
    names: List[str] = []
    for _count, index in sorted(quant.getcolors() or [], reverse=True):
        name = colour_name(tuple(palette[index * 3:index * 3 + 3]))
        if name not in names:
            names.append(name)
    return {"style": "", "colours": names[:4], "materials": [], "light": ""}


# ---------------------------------------------------------------------------
# The VLM calls
# ---------------------------------------------------------------------------


def _ask(prompt: str, image: bytes) -> str:
    message = vlm.make_image_message(prompt, vlm.image_bytes_to_data_url(image, "image/png"))
    reply = caption._run_async(  # noqa: SLF001 -- the product's sync-from-thread helper
        vlm.get_client().chat(
            [message],
            max_tokens=config.IMAGE_STUDIO_STAGING_DESCRIBE_MAX_TOKENS,
            temperature=config.IMAGE_STUDIO_STAGING_DESCRIBE_TEMPERATURE,
            max_images=1,
        )
    )
    return " ".join((reply or "").split())


def as_png(data: bytes) -> bytes:
    """The image as PNG bytes (the data URL says image/png, and the cache keys
    on these bytes): PNG input unchanged, anything else re-encoded."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return data
    from PIL import Image

    buffer = io.BytesIO()
    with Image.open(io.BytesIO(data)) as opened:
        opened.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def _png_bytes(path: Path) -> bytes:
    return as_png(path.read_bytes())


def describe(
    mode: str,
    *,
    image_path: Optional[Path],
    reference_path: Optional[Path] = None,
) -> Descriptions:
    """Ask the VLM for the floor of `image_path` (furnish/restyle) and the look
    of `reference_path` (if given). The caller makes the `vlm` model resident
    first when `needs_vlm` says so. Never raises for a bad reply: a reply that
    does not parse leaves that phrase empty and adds a warning."""
    out = Descriptions()
    t0 = time.time()
    mock = config.component_mode("vlm") != "real"
    sources: List[str] = []

    if wants_floor(mode) and image_path is not None:
        image = _png_bytes(image_path)
        key = _floor_key(image)
        cached = _cache_get(key)
        if cached is not None:
            out.floor = str(cached)
            sources.append("cache")
        else:
            reply = _ask(config.IMAGE_STUDIO_STAGING_FLOOR_PROMPT, image)
            data = parse_json(reply)
            desc = clean_floor(data.get("floor")) if data else ""
            if desc:
                sources.append("vlm")
            elif mock:
                desc = _pixel_floor(image)
                sources.append("pixels")
            else:
                out.warnings.append(f"floor: the VLM reply did not parse ({reply[:120]!r})")
                log.warning("staging describe: no floor phrase -- the VLM reply did not "
                            "parse: %r", reply[:200])
            if desc:
                _cache_put(key, desc)
            out.floor = desc
        out.floor_phrase = floor_phrase(out.floor)

    if reference_path is not None:
        reference = _png_bytes(reference_path)
        key = _reference_key(mode, reference)
        cached = _cache_get(key)
        if cached is not None:
            out.reference_fields = dict(cached)  # type: ignore[arg-type]
            sources.append("cache")
        else:
            reply = _ask(reference_prompt(mode), reference)
            data = parse_json(reply)
            fields = reference_fields(data) if data else {}
            if fields and reference_phrase(fields):
                sources.append("vlm")
            elif mock:
                fields = _pixel_reference(reference)
                sources.append("pixels")
            else:
                fields = {}
                out.warnings.append(f"reference: the VLM reply did not parse ({reply[:120]!r})")
                log.warning("staging describe: no reference phrase -- the VLM reply did "
                            "not parse: %r", reply[:200])
            if fields and reference_phrase(fields):
                _cache_put(key, dict(fields))
            out.reference_fields = fields
        out.reference_phrase = reference_phrase(out.reference_fields) if out.reference_fields else ""

    out.source = "+".join(dict.fromkeys(sources))
    out.seconds = time.time() - t0
    log.info("staging describe %s: floor=%r reference=%r (%s, %.1fs)", mode,
             out.floor_phrase or None, out.reference_phrase or None, out.source or "-",
             out.seconds)
    return out
