"""stylist.py -- the VLM reads the full-body photo and suggests options.

The analysis is about clothes and colours: what the person wears now, what goes with
it, and, only to choose colours, the hair colour and the skin undertone. It never comments
on the body, looks, age, ethnicity or gender (KI-222): the prompt doesn't ask, and a
sentence that does so anyway is taken out. The cut (women's / men's / unisex) is the
owner's choice.

    {"full_body": bool, "summary": str, "colours": [str], "outfit": "separates"|"dress",
     "suggestions": {piece: {option: choice}}, "occasion": str, "style": str, "tips": [str]}

`full_body` is true only when the model says that it sees the head and the feet, which
it is asked on its own; the try-on needs both, and the page warns otherwise.

Unknown pieces, options and choices are dropped, so a suggestion can always
be applied to the form as it is. The MOCK author derives a deterministic
answer from the photo's shape and colours; the REAL one asks the VLM with the
photo attached and re-asks on a bad reply; small slips in its JSON are mended
(`model_json.py`), and the last attempt starts afresh (KI-245).
"""

from __future__ import annotations

import io
import logging
import re
from typing import Any, Dict, List, Optional

from backend import config, model_json, model_manager, vlm
from backend.products.atelier import design_jobs
from backend.products.atelier.clothes_designer.catalog import _match

log = logging.getLogger("offline_ai.atelier.clothes_designer.stylist")

PRODUCT_ID = config.CLOTHES_PRODUCT_ID


class StylistError(RuntimeError):
    """The VLM did not produce a usable analysis."""


# What the user reads then, and when a summary had nothing but the body in it.
NO_ANALYSIS = "The photo could not be read this time. Please try again."
NO_SUMMARY = "Here are suggestions that go with the clothes and colours in your photo."


# ===========================================================================
# Nothing about the body
# ===========================================================================
# Clothes have waists, hips and slim cuts too ("high-waisted", "hip length", "slim fit
# trousers"), so most words count only next to one that makes them about the person.

_WHOSE = r"(?:your|their|his|her|the person'?s|the wearer'?s)"
_ABOUT_THE_BODY = re.compile("|".join((
    r"(?<!full-)(?<!full )\bbod(?:y|ies)\b|\b(?:physique|figure|torso|posture|stature|height|waistline|hips|"
    r"thighs|belly|tummy|stomach|curves|curvy|petite|slender|stocky|lanky|chubby|plump|muscular|heavyset|"
    r"overweight|underweight|slimming)\b",
    r"(?<![-\w])weight\b(?! (?:fabric|wool|cotton|linen|knit|jersey|denim))",
    r"\bproportion\w*",
    r"\b(?:slim|lean|athletic|average|medium|sturdy|tall|large|small|solid|strong|light|heavy|healthy|"
    r"balanced|" + _WHOSE + r") build\b|\b(?:slim|lean|athletic|sturdy|tall|" + _WHOSE + r") frame\b",
    r"\b(?:broad(?:er)?|wide(?:r)?|narrow(?:er)?|strong|square|sloping|" + _WHOSE + r") shoulders?\b(?! (?:strap|pad|bag|seam)s?\b)",
    r"\b(?:long(?:er)?|short(?:er)?|slim|lean|" + _WHOSE + r") legs?\b(?! (?:trousers|pants|jeans))",
    r"\b(?:" + _WHOSE + r"|narrow(?:er)?|small(?:er)?|slim(?:mer)?|defined) (?:natural )?waist\b",
    r"\b(?:defin|accentuat|emphasi[sz]|highlight|cinch|flatter|show)\w*(?: off)? (?:\w+ ){0,3}waist\b",
    r"\b(?:elongat|lengthen|slim)\w* (?:the |" + _WHOSE + r" )?(?:legs?|neck|frame|silhouette|appearance|look|line)\b",
    _WHOSE + r" (?:silhouette|chest|bust|arms|neck)\b|\b(?:full(?:er)?|large|small|flat) (?:chest|bust)\b",
    r"\b(?:person|they|he|she|you) (?:is|are|appears?|looks?) (?:\w+ )?(?:slim|thin|lean|tall|short|fit)\b",
    r"\btall(?:er)? (?:person|man|woman|and)\b",
    r"\b(?:young|younger|elderly|middle-aged|youthful|attractive|handsome|good-looking)\b",
)), re.I)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_WEARING = re.compile(r"\b(?:wearing|dressed in)\s+(.+)", re.I | re.S)


def about_the_body(text: str) -> bool:
    return bool(_ABOUT_THE_BODY.search(text or ""))


def only_clothes(text: str) -> str:
    """The text without its sentences about the body. One that also says what the person
    wears keeps that part: "has a slim build and is wearing a red shirt"."""
    kept = []
    for sentence in _SENTENCE_END.split(" ".join((text or "").split())):
        if about_the_body(sentence):
            worn = _WEARING.search(sentence)
            if not worn or about_the_body(worn.group(1)):
                continue
            sentence = f"The person is wearing {worn.group(1)}"
        kept.append(sentence)
    return " ".join(kept).strip()


def parse_analysis_json(reply: str) -> Dict[str, Any]:
    try:
        return model_json.read_object(reply)
    except model_json.NoJsonError as exc:
        raise StylistError(str(exc)) from exc


def _strings(values: Any, limit: int, length: int) -> List[str]:
    out: List[str] = []
    for value in values if isinstance(values, list) else []:
        if isinstance(value, str):
            value = " ".join(value.split())[:length]
            if value and value not in out:
                out.append(value)
    return out[:limit]


def whole_person(seen: Dict[str, Any]) -> bool:
    """Whether the photo shows the person from head to feet. Only a clear yes to both
    questions counts: no answer, "not sure" and a photo that ends higher up don't."""
    def yes(key: str) -> bool:
        value = seen.get(key)
        return value is True or (isinstance(value, str) and value.strip().lower().rstrip(".") in ("yes", "true"))

    lowest = str(seen.get("lowest_part") or "feet").strip().lower()
    return yes("head_visible") and yes("feet_visible") and lowest.startswith(("feet", "foot", "shoe"))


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
        "full_body": whole_person(raw),
        "summary": only_clothes(str(raw.get("summary") or ""))[:600] or NO_SUMMARY,
        "colours": _strings(raw.get("colours"), 6, 30),
        "outfit": outfit,
        "suggestions": suggestions,
        "occasion": _match(str(raw.get("occasion") or ""), config.CLOTHES_OCCASIONS),
        "style": _match(str(raw.get("style") or ""), config.CLOTHES_STYLES),
        "tips": [tip for tip in _strings(raw.get("tips"), 3, 200) if not about_the_body(tip)],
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
        "Look at the clothes the person in this photo wears and suggest clothes and colours that go "
        "with them.\n"
        "Describe ONLY the clothes they wear now and their colours. You may use hair colour and skin "
        "undertone to choose the colours. Say nothing about the body, its shape or size, and give no tip "
        "on how to make it look different. Never comment on weight, attractiveness, age, ethnicity or "
        "gender.\n"
        "Choose option values ONLY from these lists:\n" + _options_hint() + "\n"
        f"occasion: {', '.join(config.CLOTHES_OCCASIONS)}\nstyle: {', '.join(config.CLOTHES_STYLES)}\n\n"
        "Reply with ONE JSON object and nothing else:\n"
        '{"summary": "2-3 sentences about the clothes in the photo", '
        '"colours": ["4-6 colour names that would go with them"], "outfit": "separates" or "dress", '
        # Every piece written out: the model copied a "{...}" into its answer (KI-245).
        '"suggestions": {"top": {"neckline": "...", "sleeve": "..."}, '
        '"bottom": {"type": "...", "cut": "...", "length": "..."}} '
        '(pieces for the outfit; a dress excludes top and bottom), '
        '"occasion": "...", "style": "...", "tips": ["2-3 short tips on combining clothes and colours"]}'
    )
    if previous_errors:
        text += "\n\nYour last reply had these problems; fix them:\n- " + "\n- ".join(previous_errors[:6])
    return [
        vlm.make_text_message("system", (
            "You are a kind, practical personal stylist. You talk about clothes and colours, never about "
            "the body.")),
        vlm.make_image_message(text, photo_data_url),
    ]


def build_visibility_messages(photo_data_url: str) -> List[dict]:
    """Asked on its own: as one field among ten, "full_body" was true for every photo,
    one that ends at the waist too (KI-222). The lowest part makes the model look."""
    text = (
        "Look at the top and the bottom edge of this photo and check how much of the person is in it.\n"
        "1. What is the lowest part of the person you can see at the bottom: feet, ankles, knees, thighs, "
        "waist or chest?\n"
        "2. Are both feet or shoes in the photo? Answer \"no\" if the photo ends above them or something "
        "hides them.\n"
        "3. Is the whole head in the photo?\n"
        "Answer \"not sure\" where you can't tell. Reply with ONE JSON object and nothing else:\n"
        '{"lowest_part": "...", "feet_visible": "yes", "no" or "not sure", '
        '"head_visible": "yes", "no" or "not sure"}'
    )
    return [
        vlm.make_text_message("system", "You check photos. You report only what can be seen."),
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
        raw: Optional[Dict[str, Any]] = None
        for attempt in range(self._max_retries + 1):
            if attempt == self._max_retries:
                errors = []  # the last attempt: a fresh one
            reply = await client.chat(build_analysis_messages(photo_data_url, errors),
                                      max_tokens=1200, temperature=0.4)
            try:
                answer = parse_analysis_json(reply)
            except StylistError as exc:
                errors = [str(exc)]
                log.warning("clothes analysis attempt %d: %s", attempt + 1, exc)
                continue
            errors = validate_analysis(answer)
            if not errors:
                raw = answer
                if only_clothes(raw["summary"]):
                    break
                errors = ["'summary' must describe the clothes in the photo and say nothing about the body"]
            log.warning("clothes analysis attempt %d: %d problem(s): %s", attempt + 1, len(errors), errors[:3])
        if raw is None:
            raise StylistError(NO_ANALYSIS)
        return normalize_analysis({**raw, **await self._visible(client, photo_data_url)})

    async def _visible(self, client: "vlm.ChatClient", photo_data_url: str) -> Dict[str, Any]:
        """What the model sees of the person. An answer that can't be read is none."""
        reply = await client.chat(build_visibility_messages(photo_data_url), max_tokens=100, temperature=0.0)
        try:
            seen = parse_analysis_json(reply)
        except StylistError:
            seen = {}
        log.info("clothes analysis: of the person the photo shows %s", seen or "(no answer)")
        return {key: seen.get(key) for key in ("head_visible", "feet_visible", "lowest_part")}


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
            "head_visible": "yes", "feet_visible": "yes" if h >= 1.25 * w else "not sure",
            "summary": (
                "[sandbox stylist] A clear photo to work from; "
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
                "A V-neck top goes well with a scarf in one of these colours.",
                "Wear high-rise trousers with a hip-length top.",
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
