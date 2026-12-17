"""catalog.py -- garment pieces, their options, and the prompts built from them.

The pieces and choices live in `config.CLOTHES_PIECES` (top, bottom, dress,
outerwear; neckline, sleeve, fit, length, fabric, pattern, ...). An outfit is
either separates (top and/or bottom) or a dress, each optionally with
outerwear. Every piece becomes:

  * a Flux prompt for the garment alone on a plain background (Image
    Studio's garment convention, `IMAGE_STUDIO_TRYON_GARMENT_PROMPT_SUFFIX`),
  * a try-on prompt for the CatVTON pass that puts it on the person.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, List

from backend import config
from backend.products.atelier.design_jobs import colour_name
from backend.products.image_studio import tryon_prep


class ClothesError(ValueError):
    """A bad piece/option/outfit (the service turns it into a 422)."""


def _match(value: str, choices) -> str:
    """Case-insensitive match onto a canonical choice ('' if none)."""
    value = " ".join((value or "").split()).lower()
    for choice in choices:
        if choice.lower() == value:
            return choice
    return ""


def clean_colour(value: str) -> str:
    value = " ".join((value or "").split())[:40]
    if value.startswith("#") and len(value) == 7:
        return colour_name(value) or ""
    return value


def clean_length(piece: str, value: str) -> str:
    """The length of `piece` as its option names it ("" stays "")."""
    if not (value or "").strip():
        return ""
    spec = config.CLOTHES_PIECES[piece]
    choice = _match(value, spec["options"]["length"])
    if not choice:
        raise ClothesError(
            f"{spec['name']}: '{value}' is not a length choice -- choose from {list(spec['options']['length'])}"
        )
    return choice


@dataclass
class PieceSpec:
    piece: str
    options: Dict[str, str] = field(default_factory=dict)
    colour: str = ""
    details: str = ""

    def normalized(self) -> "PieceSpec":
        piece = (self.piece or "").strip().lower()
        spec = config.CLOTHES_PIECES.get(piece)
        if spec is None:
            raise ClothesError(f"unknown piece '{self.piece}' -- must be one of {list(config.CLOTHES_PIECES)}")
        options = dict(spec["defaults"])
        for key, value in (self.options or {}).items():
            if key not in spec["options"]:
                raise ClothesError(f"{spec['name']}: unknown option '{key}' -- options are {list(spec['options'])}")
            if value in (None, ""):
                continue
            choice = _match(str(value), spec["options"][key])
            if not choice:
                raise ClothesError(
                    f"{spec['name']}: '{value}' is not a {key} choice -- choose from {list(spec['options'][key])}"
                )
            options[key] = choice
        return replace(self, piece=piece, options=options, colour=clean_colour(self.colour),
                       details=" ".join((self.details or "").split())[:160])

    @property
    def category(self) -> str:
        return config.CLOTHES_PIECES[self.piece]["category"]

    @property
    def name(self) -> str:
        return config.CLOTHES_PIECES[self.piece]["name"]


@dataclass
class OutfitSpec:
    pieces: List[PieceSpec]
    cut: str = "unisex"
    occasion: str = "everyday"
    style: str = "classic"

    def normalized(self) -> "OutfitSpec":
        pieces = [p.normalized() for p in (self.pieces or [])]
        if not pieces:
            raise ClothesError("choose at least one piece to design")
        ids = [p.piece for p in pieces]
        if len(set(ids)) != len(ids):
            raise ClothesError("each piece can appear only once")
        if "dress" in ids and ({"top", "bottom"} & set(ids)):
            raise ClothesError("a dress replaces the top and bottom -- choose a dress OR a top/bottom")
        cut = _match(self.cut, config.CLOTHES_CUTS)
        occasion = _match(self.occasion, config.CLOTHES_OCCASIONS)
        style = _match(self.style, config.CLOTHES_STYLES)
        if not cut:
            raise ClothesError(f"cut must be one of {list(config.CLOTHES_CUTS)}")
        if not occasion:
            raise ClothesError(f"occasion must be one of {list(config.CLOTHES_OCCASIONS)}")
        if not style:
            raise ClothesError(f"style must be one of {list(config.CLOTHES_STYLES)}")
        return replace(self, pieces=pieces, cut=cut, occasion=occasion, style=style)


_NECKLINE_PHRASES = {
    "collared": "a collar", "mandarin collar": "a mandarin collar", "turtleneck": "a turtleneck",
    "off-shoulder": "an off-shoulder neckline", "halter": "a halter neckline",
}


def _neckline(value: str) -> str:
    return _NECKLINE_PHRASES.get(value, f"a {value}")


def describe(piece: PieceSpec) -> str:
    """A plain description of the garment from its options."""
    o = piece.options
    colour = piece.colour or "neutral"
    pattern = "" if o.get("pattern", "solid") == "solid" else f"{o['pattern']} "
    if piece.piece == "top":
        text = (f"{colour} {pattern}{o['fabric']} {o['type']} with {_neckline(o['neckline'])}, "
                f"{o['sleeve']}, {o['fit']} fit, {o['length']}")
    elif piece.piece == "bottom":
        text = f"{colour} {pattern}{o['fabric']} {o['cut']} {o['type']}, {o['rise']}, {o['length']}"
    elif piece.piece == "dress":
        text = (f"{colour} {pattern}{o['fabric']} {o['silhouette']} dress with {_neckline(o['neckline'])}, "
                f"{o['sleeve']}, {o['waist']}, {o['length']}")
    else:  # outerwear
        text = f"{colour} {pattern}{o['fabric']} {o['type']}, {o['fit']} fit, {o['length']}"
    return " ".join(text.split())


def garment_prompt(piece: PieceSpec, outfit: OutfitSpec) -> str:
    return config.CLOTHES_GARMENT_PROMPT_TEMPLATE.format(
        cut=outfit.cut, description=describe(piece), occasion=outfit.occasion, style=outfit.style,
        details=f", {piece.details}" if piece.details else "",
    ) + config.IMAGE_STUDIO_TRYON_GARMENT_PROMPT_SUFFIX


def tryon_prompt(description: str, category: str) -> str:
    return tryon_prep.garment_prompt(category, description)


def tryon_order(piece_ids: List[str]) -> List[str]:
    """Lower body (or dress) first, then the top, outerwear last."""
    return sorted(piece_ids, key=lambda p: (config.CLOTHES_PIECES[p]["order"], p))


def catalog_payload() -> Dict[str, Any]:
    return {
        "pieces": [
            {
                "id": piece_id, "name": spec["name"], "category": spec["category"],
                "options": {k: list(v) for k, v in spec["options"].items()},
                "defaults": dict(spec["defaults"]),
            }
            for piece_id, spec in config.CLOTHES_PIECES.items()
        ],
        "cuts": list(config.CLOTHES_CUTS),
        "occasions": list(config.CLOTHES_OCCASIONS),
        "styles": list(config.CLOTHES_STYLES),
    }
