"""concept.py -- the brand concept: what the VLM writes from the owner's brief.

A concept is the raw material for the logo and the kit:

    {"name": str, "name_ideas": [str], "taglines": [str],
     "palette": [{"role", "hex", "name"}], "font": <BRAND_FONTS id>,
     "logo_ideas": [{"title", "description", "prompt"}], "voice": str}

The REAL author prompts the VLM, parses the JSON (small slips mended, `model_json.py`),
validates it, and re-asks with the errors (up to `BRAND_CONCEPT_MAX_RETRIES`), like
Wedding's planner. The last attempt starts afresh: shown its own reply, the model tends to
send it again letter for letter (KI-245).
The MOCK author (`component_mode("vlm") == "mock"`) builds a coherent concept
deterministically from the brief, so the whole flow runs in the sandbox.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional

from backend import config, model_json, model_manager, vlm
from backend.products.atelier import design_jobs
from backend.products.atelier.design_jobs import colour_name

log = logging.getLogger("offline_ai.atelier.brand_designer.concept")

PRODUCT_ID = config.BRAND_PRODUCT_ID
_HEX = re.compile(r"^#?([0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")


class BrandError(ValueError):
    """A bad brief or option (the service turns it into a 422)."""


class ConceptError(RuntimeError):
    """The VLM did not produce a usable concept."""


# What the user reads then. The details are in the log.
NO_CONCEPT = ("The brand concept could not be written this time. Please try again, "
              "perhaps with a shorter product description.")


# ===========================================================================
# The brief
# ===========================================================================


@dataclass
class BrandBrief:
    product: str
    name: str = ""
    audience: str = ""
    moods: List[str] = field(default_factory=list)
    colours: str = ""
    style: str = config.BRAND_DEFAULT_LOGO_STYLE
    tagline: str = ""

    def normalized(self) -> "BrandBrief":
        product = " ".join((self.product or "").split())[:300]
        if not product:
            raise BrandError("describe the product first (what it is)")
        style = (self.style or "").strip() or config.BRAND_DEFAULT_LOGO_STYLE
        if style not in config.BRAND_LOGO_STYLES:
            raise BrandError(
                f"unknown logo style '{style}' -- must be one of {list(config.BRAND_LOGO_STYLES)}"
            )
        moods = []
        for mood in self.moods or []:
            mood = (mood or "").strip().lower()
            if mood not in config.BRAND_MOODS:
                raise BrandError(f"unknown mood '{mood}' -- must be among {list(config.BRAND_MOODS)}")
            if mood not in moods:
                moods.append(mood)
        return replace(
            self,
            product=product,
            name=" ".join((self.name or "").split())[:40],
            audience=" ".join((self.audience or "").split())[:200],
            moods=moods[:3],
            colours=" ".join((self.colours or "").split())[:120],
            style=style,
            tagline=" ".join((self.tagline or "").split())[:80],
        )


# ===========================================================================
# Parse / validate / normalize
# ===========================================================================


def parse_concept_json(reply: str) -> Dict[str, Any]:
    """The JSON object in the reply (code fences, prose and small slips tolerated)."""
    try:
        return model_json.read_object(reply)
    except model_json.NoJsonError as exc:
        raise ConceptError(str(exc)) from exc


def clean_hex(value: Any) -> str:
    """A colour as "#1F6F5C": also from "#333", "1F6F5C" and one with a transparency at
    its end. "" for anything else (KI-245: "#333" failed three attempts in a row)."""
    match = _HEX.match(value.strip()) if isinstance(value, str) else None
    if not match:
        return ""
    digits = match.group(1).upper()
    return "#" + (digits[:6] if len(digits) > 3 else "".join(d * 2 for d in digits))


def fill_logo_prompts(raw: Dict[str, Any]) -> None:
    """The model often describes a logo idea and leaves out its "prompt", three times in
    a row (KI-221). The description says what the mark looks like, so that is drawn."""
    ideas = raw.get("logo_ideas")
    if not isinstance(ideas, list):
        return
    for i, idea in enumerate(ideas):
        if isinstance(idea, str):
            idea = ideas[i] = {"description": idea}
        if not isinstance(idea, dict):
            continue
        prompt, description = (idea.get(key) for key in ("prompt", "description"))
        if not (isinstance(prompt, str) and prompt.strip()) and isinstance(description, str):
            idea["prompt"] = description.strip().rstrip(".")


def validate_concept(raw: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    if not isinstance(raw.get("name"), str) or not raw["name"].strip():
        errors.append("'name' must be a non-empty string")
    taglines = raw.get("taglines")
    if not isinstance(taglines, list) or not [t for t in taglines if isinstance(t, str) and t.strip()]:
        errors.append("'taglines' must be a list of 1-5 strings")
    palette = raw.get("palette")
    if not isinstance(palette, list) or not 3 <= len(palette) <= 6:
        errors.append("'palette' must be a list of 3-6 colours")
    else:
        for i, colour in enumerate(palette):
            hex_value = colour.get("hex") if isinstance(colour, dict) else colour
            if not clean_hex(hex_value):
                errors.append(f"palette[{i}] needs a 'hex' like '#1F6F5C'")
    ideas = raw.get("logo_ideas")
    if not isinstance(ideas, list) or not ideas:
        errors.append("'logo_ideas' must be a list of 1-4 ideas")
    else:
        for i, idea in enumerate(ideas[:4]):
            if not isinstance(idea, dict) or not str(idea.get("prompt", "")).strip():
                errors.append(f"logo_ideas[{i}] needs a 'prompt' (a visual description, no text)")
    return errors


def _clean_list(values: Any, limit: int, length: int) -> List[str]:
    out: List[str] = []
    for value in values if isinstance(values, list) else []:
        if isinstance(value, str):
            value = " ".join(value.split())[:length]
            if value and value not in out:
                out.append(value)
    return out[:limit]


def normalize_concept(raw: Dict[str, Any], brief: BrandBrief) -> Dict[str, Any]:
    palette = []
    for i, colour in enumerate(raw.get("palette", [])[:6]):
        if isinstance(colour, str):
            colour = {"hex": colour}
        hex_value = clean_hex(colour.get("hex"))
        role = config.BRAND_PALETTE_ROLES[i] if i < len(config.BRAND_PALETTE_ROLES) else f"extra {i - 4}"
        palette.append({
            "role": role,
            "hex": hex_value,
            "name": " ".join(str(colour.get("name") or colour_name(hex_value)).split())[:30],
        })
    ideas = []
    for idea in raw.get("logo_ideas", [])[:4]:
        ideas.append({
            "title": " ".join(str(idea.get("title") or "Logo idea").split())[:60],
            "description": " ".join(str(idea.get("description") or "").split())[:240],
            "prompt": " ".join(str(idea.get("prompt")).split())[:400],
        })
    font = str(raw.get("font") or "").strip()
    taglines = _clean_list(raw.get("taglines"), 5, 80)
    if brief.tagline and brief.tagline not in taglines:
        taglines.insert(0, brief.tagline)
    return {
        "name": brief.name or " ".join(str(raw["name"]).split())[:40],
        "name_ideas": _clean_list(raw.get("name_ideas"), 5, 40),
        "taglines": taglines[:5],
        "palette": palette,
        "font": font if font in config.BRAND_FONTS else config.BRAND_DEFAULT_FONT,
        "logo_ideas": ideas,
        "voice": " ".join(str(raw.get("voice") or "").split())[:400],
        "style": brief.style,
        "moods": list(brief.moods),
    }


# ===========================================================================
# Authors
# ===========================================================================

_MOCK_PALETTES = {
    "modern": ["#2C5BE8", "#7FA7FF", "#FF6B4A", "#111827", "#F5F7FB"],
    "playful": ["#FF5A5F", "#FFB400", "#00A699", "#2B2D42", "#FFF8F0"],
    "premium": ["#1D1D1F", "#B08D57", "#E6D3A3", "#0B0B0C", "#F7F4EE"],
    "natural": ["#3E7C59", "#A3B18A", "#DDA15E", "#283618", "#FEFAE0"],
    "bold": ["#E63946", "#1D3557", "#F1C40F", "#0D1321", "#F1FAEE"],
    "friendly": ["#3BA99C", "#F6BD60", "#F28482", "#2F3E46", "#FFF9F2"],
    "calm": ["#6C9BCF", "#A8DADC", "#E9D8C4", "#22333B", "#F8FAFC"],
    "technical": ["#0F766E", "#38BDF8", "#A3E635", "#0B1220", "#EEF2F7"],
    "handmade": ["#B5651D", "#E9C46A", "#8AB17D", "#3D2C2E", "#FBF6EE"],
    "vintage": ["#9C2C2C", "#D9A441", "#5F7161", "#2E2A24", "#F3EBDD"],
}
_MOCK_FONTS = {
    "premium": "classic_serif", "vintage": "classic_serif", "handmade": "classic_serif",
    "technical": "technical", "modern": "geometric", "bold": "geometric",
}


def _subject(product: str) -> str:
    return product.split(",")[0].split(".")[0].strip()[:80] or product[:80]


def build_mock_concept(brief: BrandBrief) -> Dict[str, Any]:
    brief = brief.normalized()
    mood = brief.moods[0] if brief.moods else "modern"
    words = [w for w in re.findall(r"[A-Za-z]+", brief.product) if len(w) > 2]
    base = max(words, key=len)[:8].title() if words else "Nova"
    digest = int(hashlib.sha1(brief.product.encode("utf-8")).hexdigest(), 16)
    ideas = [f"{base}ly", f"{base[:5]}ora", f"True {base}", f"{base[:4]}io"]
    ideas = ideas[digest % 2:] + ideas[:digest % 2]
    name = brief.name or ideas[0]
    subject = _subject(brief.product)
    audience = brief.audience or "everyday life"
    return {
        "name": name,
        "name_ideas": [] if brief.name else ideas[:3],
        "taglines": [
            f"Made for {audience}",
            f"{mood.title()} by design",
            f"Simply {name}",
        ],
        "palette": [{"hex": h} for h in _MOCK_PALETTES[mood]],
        "font": _MOCK_FONTS.get(mood, config.BRAND_DEFAULT_FONT),
        "logo_ideas": [
            {"title": "One bold shape",
             "description": f"The idea of {subject} reduced to one confident shape.",
             "prompt": f"{subject} reduced to one bold simple shape"},
            {"title": "Hidden detail",
             "description": "A simple outline with a small clever detail inside it.",
             "prompt": f"a simple outline of {subject} with a small clever negative-space detail"},
            {"title": "Badge",
             "description": "A round badge that works small, on packaging and as an icon.",
             "prompt": f"a round badge containing a simple icon of {subject}"},
        ],
        "voice": (
            f"{name} speaks in a {mood}, clear voice: short sentences, concrete benefits, "
            f"no jargon. It talks to {audience} like a helpful friend."
        ),
    }


def _schema_hint(brief: BrandBrief) -> str:
    fonts = ", ".join(f'"{k}" ({v["name"]})' for k, v in config.BRAND_FONTS.items())
    letter_rule = (
        "The logo style is a monogram, so each logo prompt may use ONE capital letter."
        if brief.style == "monogram" else
        "Logo prompts describe a visual mark ONLY: no text, no letters, no words."
    )
    return (
        "Reply with ONE JSON object and nothing else, exactly these keys:\n"
        '{"name": "the brand name", "name_ideas": ["3 short name ideas"], '
        '"taglines": ["3 taglines, max 8 words each"], '
        '"palette": [{"hex": "#RRGGBB", "name": "colour name"}] (5 colours in this order: '
        'primary, secondary, accent, a dark neutral, a light neutral), '
        f'"font": one of {fonts}, '
        '"logo_ideas": [{"title": "...", "description": "one sentence", '
        '"prompt": "a visual description of the logo mark for an image model"}] (3 ideas), '
        '"voice": "two sentences on how the brand speaks"}\n'
        f"{letter_rule} Keep the marks simple enough to work at small sizes."
    )


def build_concept_messages(brief: BrandBrief, previous_errors: Optional[List[str]] = None,
                           previous_reply: str = "") -> List[dict]:
    """On a retry the model gets its own last reply back, with what was wrong in it."""
    brief = brief.normalized()
    style = config.BRAND_LOGO_STYLES[brief.style]["name"]
    lines = [
        f"Product: {brief.product}",
        f"Brand name: {brief.name or '(none yet -- suggest one and put it in name)'}",
        f"Audience: {brief.audience or '(not given)'}",
        f"Personality: {', '.join(brief.moods) or '(not given)'}",
        f"Colours they like: {brief.colours or '(no preference)'}",
        f"Logo style: {style}",
    ]
    if brief.tagline:
        lines.append(f"Their tagline idea: {brief.tagline}")
    user = "Design a brand concept for this product.\n" + "\n".join(lines) + "\n\n" + _schema_hint(brief)
    messages = [
        vlm.make_text_message(
            "system",
            "You are a senior brand designer. You write short, concrete, original brand "
            "concepts and you never copy existing brands or trademarks.",
        ),
        vlm.make_text_message("user", user),
    ]
    if previous_errors:
        if previous_reply:
            messages.append(vlm.make_text_message("assistant", previous_reply))
        messages.append(vlm.make_text_message("user", (
            "Your last reply had these problems:\n- " + "\n- ".join(previous_errors[:8])
            + "\nFix them, keep the rest, and send the complete corrected JSON object again."
        )))
    return messages


class VLMConceptAuthor:
    backend = "real"

    def __init__(self, client: Optional["vlm.ChatClient"] = None, *, max_retries: Optional[int] = None):
        self._client = client
        self._max_retries = config.BRAND_CONCEPT_MAX_RETRIES if max_retries is None else int(max_retries)

    async def author(self, brief: BrandBrief) -> Dict[str, Any]:
        brief = brief.normalized()
        client = self._client if self._client is not None else vlm.get_client()
        errors: List[str] = []
        reply = ""
        for attempt in range(self._max_retries + 1):
            if 0 < attempt == self._max_retries:
                errors, reply = [], ""  # the last attempt: a fresh one
            reply = await client.chat(build_concept_messages(brief, errors, reply),
                                      max_tokens=1500, temperature=0.7)
            try:
                raw = parse_concept_json(reply)
            except ConceptError as exc:
                errors = [str(exc)]
                log.warning("brand concept attempt %d: %s", attempt + 1, exc)
                continue
            if brief.name:
                raw["name"] = brief.name
            fill_logo_prompts(raw)
            errors = validate_concept(raw)
            if not errors:
                return normalize_concept(raw, brief)
            log.warning("brand concept attempt %d: %d problem(s): %s", attempt + 1, len(errors), errors[:4])
        raise ConceptError(NO_CONCEPT)


class MockConceptAuthor:
    backend = "mock"

    async def author(self, brief: BrandBrief) -> Dict[str, Any]:
        brief = brief.normalized()
        raw = build_mock_concept(brief)
        errors = validate_concept(raw)
        if errors:  # pragma: no cover - guards the builder against itself
            raise ConceptError(f"mock concept invalid: {errors}")
        return normalize_concept(raw, brief)


def get_author(client: Optional["vlm.ChatClient"] = None, *, max_retries: Optional[int] = None):
    if client is not None or config.component_mode("vlm") == "real":
        return VLMConceptAuthor(client, max_retries=max_retries)
    return MockConceptAuthor()


def acquire_vlm(manager: Optional[model_manager.ModelManager] = None) -> dict:
    manager = manager or model_manager.get_manager()
    return design_jobs.acquire_only(manager, PRODUCT_ID, [config.BRAND_VLM_KEY], config.BRAND_ENGINE_KEYS)
