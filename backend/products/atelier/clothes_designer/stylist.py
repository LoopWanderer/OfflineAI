"""stylist.py -- the VLM reads the full-body photo and suggests options.

The analysis is styling-only: proportions in neutral words, skin undertone,
hair colour, the current outfit, and whether the photo shows the whole body
(the try-on needs it). It never comments on weight, attractiveness, age,
ethnicity or gender; the cut (women's / men's / unisex) is the owner's choice.

    {"full_body": bool, "summary": str, "colours": [str], "outfit": "separates"|"dress",
     "suggestions": {piece: {option: choice}}, "occasion": str, "style": str, "tips": [str]}

Unknown pieces, options and choices are dropped, so a suggestion can always
be applied to the form as it is. The MOCK author derives a deterministic
answer from the photo's shape and colours; the REAL one asks the VLM with the
photo attached and re-asks on a bad reply.
"""

from __future__ import annotations

import io
import json
import logging
from typing import Any, Dict, List, Optional

from backend import config, model_manager, vlm
from backend.products.atelier import design_jobs
from backend.products.atelier.clothes_designer.catalog import _match

log = logging.getLogger("offline_ai.atelier.clothes_designer.stylist")

PRODUCT_ID = config.CLOTHES_PRODUCT_ID


class StylistError(RuntimeError):
    """The VLM did not produce a usable analysis."""


def parse_analysis_json(reply: str) -> Dict[str, Any]:
    text = (reply or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise StylistError("the reply holds no JSON object")
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError as exc:
        raise StylistError(f"the JSON does not parse: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise StylistError("the JSON is not an object")
    return data


def _strings(values: Any, limit: int, length: int) -> List[str]:
    out: List[str] = []
    for value in values if isinstance(values, list) else []:
        if isinstance(value, str):
            value = " ".join(value.split())[:length]
            if value and value not in out:
                out.append(value)
    return out[:limit]


def normalize_analysis(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only what the form can use."""
    suggestions: Dict[str, Dict[str, str]] = {}
    raw_suggestions = raw.get("suggestions") if isinstance(raw.get("suggestions"), dict) else {}
    for piece_id, options in raw_suggestions.items():
        spec = config.CLOTHES_PIECES.get(str(piece_id).lower())
        if spec is None or not isinstance(options, dict):
            continue
        kept = {}
        for key, value in options.items():
            if key in spec["options"] and isinstance(value, str):
                choice = _match(value, spec["options"][key])
                if choice:
                    kept[key] = choice
        if kept:
            suggestions[str(piece_id).lower()] = kept
    outfit = str(raw.get("outfit") or "").lower()
    if outfit not in ("separates", "dress"):
        outfit = "dress" if "dress" in suggestions and not ({"top", "bottom"} & set(suggestions)) else "separates"
    return {
        "full_body": bool(raw.get("full_body", True)),
        "summary": " ".join(str(raw.get("summary") or "").split())[:600],
        "colours": _strings(raw.get("colours"), 6, 30),
        "outfit": outfit,
        "suggestions": suggestions,
        "occasion": _match(str(raw.get("occasion") or ""), config.CLOTHES_OCCASIONS),
        "style": _match(str(raw.get("style") or ""), config.CLOTHES_STYLES),
        "tips": _strings(raw.get("tips"), 3, 200),
    }


def validate_analysis(raw: Dict[str, Any]) -> List[str]:
    errors = []
    if not isinstance(raw.get("summary"), str) or not raw["summary"].strip():
        errors.append("'summary' must be a non-empty string")
    if not isinstance(raw.get("suggestions"), dict):
        errors.append("'suggestions' must be an object of piece -> {option: choice}")
    if not isinstance(raw.get("colours"), list):
        errors.append("'colours' must be a list of colour names")
    return errors


def _options_hint() -> str:
    lines = []
    for piece_id, spec in config.CLOTHES_PIECES.items():
        opts = "; ".join(f"{k}: {', '.join(v)}" for k, v in spec["options"].items())
        lines.append(f"- {piece_id}: {opts}")
    return "\n".join(lines)


def build_analysis_messages(photo_data_url: str, previous_errors: Optional[List[str]] = None) -> List[dict]:
    text = (
        "Look at this photo of a person and suggest clothes that would suit them.\n"
        "Describe ONLY what matters for choosing clothes: proportions in neutral words "
        "(for example 'long legs', 'broad shoulders'), skin undertone, hair colour, and what they "
        "wear now. Never comment on weight, attractiveness, age, ethnicity or gender.\n"
        "Choose option values ONLY from these lists:\n" + _options_hint() + "\n"
        f"occasion: {', '.join(config.CLOTHES_OCCASIONS)}\nstyle: {', '.join(config.CLOTHES_STYLES)}\n\n"
        "Reply with ONE JSON object and nothing else:\n"
        '{"full_body": true if head to feet are visible, "summary": "2-3 sentences", '
        '"colours": ["4-6 colour names that would suit"], "outfit": "separates" or "dress", '
        '"suggestions": {"top": {"neckline": "...", "sleeve": "..."}, "bottom": {...}} '
        '(pieces for the outfit; a dress excludes top and bottom), '
        '"occasion": "...", "style": "...", "tips": ["2-3 short styling tips"]}'
    )
    if previous_errors:
        text += "\n\nYour last reply had these problems; fix them:\n- " + "\n- ".join(previous_errors[:6])
    return [
        vlm.make_text_message("system", "You are a kind, practical personal stylist."),
        vlm.make_image_message(text, photo_data_url),
    ]


class VLMStylist:
    backend = "real"

    def __init__(self, client: Optional["vlm.ChatClient"] = None, *, max_retries: Optional[int] = None):
        self._client = client
        self._max_retries = config.CLOTHES_ANALYSIS_MAX_RETRIES if max_retries is None else int(max_retries)

    async def analyze(self, photo_data_url: str) -> Dict[str, Any]:
        client = self._client if self._client is not None else vlm.get_client()
        errors: List[str] = []
        for attempt in range(self._max_retries + 1):
            reply = await client.chat(build_analysis_messages(photo_data_url, errors if attempt else None),
                                      max_tokens=1200, temperature=0.4)
            try:
                raw = parse_analysis_json(reply)
            except StylistError as exc:
                errors = [str(exc)]
                log.warning("clothes analysis attempt %d: %s -- retrying", attempt + 1, exc)
                continue
            errors = validate_analysis(raw)
            if not errors:
                return normalize_analysis(raw)
            log.warning("clothes analysis attempt %d: %d problem(s) -- retrying", attempt + 1, len(errors))
        raise StylistError(
            f"the VLM did not produce a usable analysis after {self._max_retries + 1} attempt(s): {errors[:3]}"
        )


class MockStylist:
    """Deterministic, from the photo's shape and average colour."""

    backend = "mock"

    async def analyze(self, photo_data_url: str) -> Dict[str, Any]:
        import numpy as np
        from PIL import Image

        data, _ = vlm.data_url_to_image_bytes(photo_data_url)
        with Image.open(io.BytesIO(data)) as img:
            w, h = img.size
            small = img.convert("RGB").resize((32, 32))
            r, g, b = np.asarray(small, dtype=np.float64).reshape(-1, 3).mean(axis=0)
        warm = r >= b
        colours = (["camel", "olive", "rust", "cream", "chocolate brown"] if warm
                   else ["navy", "emerald", "soft grey", "burgundy", "icy blue"])
        raw = {
            "full_body": h >= 1.25 * w,
            "summary": (
                "[sandbox stylist] A clear photo to work from. Balanced proportions; "
                f"{'warm' if warm else 'cool'} tones in the photo suggest "
                f"{'earthy' if warm else 'jewel'} colours."
            ),
            "colours": colours,
            "outfit": "separates",
            "suggestions": {
                "top": {"neckline": "V-neck", "sleeve": "three-quarter sleeves", "fit": "regular",
                        "fabric": "cotton"},
                "bottom": {"type": "trousers", "rise": "high-rise", "cut": "wide-leg",
                           "length": "full length"},
                "outerwear": {"type": "blazer", "length": "hip length"},
            },
            "occasion": "work",
            "style": "classic",
            "tips": [
                "A V-neck lengthens the neckline.",
                "High-rise trousers balance a hip-length top.",
            ],
        }
        return normalize_analysis(raw)


def get_stylist(client: Optional["vlm.ChatClient"] = None, *, max_retries: Optional[int] = None):
    if client is not None or config.component_mode("vlm") == "real":
        return VLMStylist(client, max_retries=max_retries)
    return MockStylist()


def acquire_vlm(manager: Optional[model_manager.ModelManager] = None) -> dict:
    manager = manager or model_manager.get_manager()
    return design_jobs.acquire_only(manager, PRODUCT_ID, [config.CLOTHES_VLM_KEY], config.CLOTHES_ENGINE_KEYS)
