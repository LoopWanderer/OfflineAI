"""outline.py -- the VLM authors a slide deck as STRICT JSON (Task 6.3).

`01_PROJECT_DESIGN.md` §7.2 item 5 + `dev_phases/PHASE_6_ATELIER.md` Task 6.3:
"VLM -> schema-enforced slide JSON". This module owns the *authoring* half of
PPT Maker -- the same shape the Language Teacher's `course_author.py` uses, so
the two read alike:

  1. **The deck schema** -- a documented, validated structure. A deck is an
     ORDERED slide list whose first slide is a `title`, whose second is an
     `agenda`, whose last is a `closing`, with one or more `content` slides
     (title + bullets + speaker-notes + optional image-prompt) in between.
     `validate_deck()` returns a list of human-readable, path-qualified errors
     (empty == valid) -- the same list is both the test oracle and the text fed
     back into the VLM on a retry.

  2. **The authoring prompt + parse** -- `build_authoring_messages(spec, ...)`
     writes the system+user messages instructing the model to emit STRICT JSON
     only; `parse_deck_json(text)` tolerantly extracts the JSON object from a
     reply that may be fenced or chatty.

  3. **KB grounding of the optional source notes** (§7.2 "source notes
     (optional, grounded via the shared KB)") -- when the user supplies source
     notes, `ground_source_notes()` reuses Text Hub's `kb_client.ground()` to
     pull relevant chunks from the shared Knowledge Base and folds them into the
     authoring prompt, so the deck is grounded on the user's own documents. An
     empty/irrelevant KB is a transparent no-op (the outline is authored from
     the topic alone).

  4. **The author, behind the mock/real split** (`dev_phases/01_SANDBOX_WORKFLOW.md`
     §2), mirroring `course_author.py`:

       * ``VLMDeckAuthor`` (the REAL path): calls the shared VLM ChatClient,
         parses, validates, and **auto-retries** on a schema violation with the
         error injected into the reprompt -- up to
         `config.PPT_MAKER_OUTLINE_MAX_RETRIES` times -- then raises a clear
         `OutlineError` if it still cannot get a valid deck. The whole loop is
         pure Python over the frozen ChatClient interface, so pytest exercises
         it in the sandbox with a stub client (a malformed-then-valid stub
         drives the retry path).

       * ``MockDeckAuthor`` (the sandbox default): deterministically builds a
         coherent, schema-valid deck from the spec, so the WHOLE downstream
         pipeline -- slide images, python-pptx render, PDF export -- runs end to
         end in the sandbox without the real VLM. Only authoring *quality* is a
         Phase-8 ledger row (`docs/DEFERRED_VERIFICATION.md`).

  5. **Export / import** -- `deck_to_json()` / `deck_from_json()` round-trip a
     deck through a JSON string (re-validated on import) so a user can keep an
     outline across restarts even though the app itself stays ephemeral.

All Python is OS-agnostic; no model file is ever downloaded here.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from backend import config, vlm

log = logging.getLogger("offline_ai.atelier.ppt_maker.outline")

# The one schema version this module writes + accepts.
SCHEMA_VERSION = 1

# The four slide kinds. A deck is [title, agenda, content+, closing] in order.
SLIDE_TITLE = "title"
SLIDE_AGENDA = "agenda"
SLIDE_CONTENT = "content"
SLIDE_CLOSING = "closing"
SLIDE_TYPES = (SLIDE_TITLE, SLIDE_AGENDA, SLIDE_CONTENT, SLIDE_CLOSING)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class OutlineError(RuntimeError):
    """Base class for everything this module raises."""


class DeckParseError(OutlineError, ValueError):
    """The VLM reply could not be parsed into a JSON object."""


class DeckValidationError(OutlineError, ValueError):
    """A deck dict violates the schema. `errors` lists every problem."""

    def __init__(self, errors: Sequence[str]) -> None:
        self.errors = list(errors)
        super().__init__("; ".join(self.errors) or "invalid deck")


class UnsupportedToneError(OutlineError, ValueError):
    """A tone outside `config.PPT_MAKER_TONES`."""


# ---------------------------------------------------------------------------
# The authoring request
# ---------------------------------------------------------------------------


@dataclass
class DeckSpec:
    """The `{topic, audience, slide_count, tone, source_notes}` a deck is
    authored from (§7.2 item 5)."""

    topic: str
    audience: str = "a general audience"
    slide_count: int = config.PPT_MAKER_DEFAULT_SLIDES
    tone: str = config.PPT_MAKER_DEFAULT_TONE
    source_notes: str = ""

    def normalized(self) -> "DeckSpec":
        topic = (self.topic or "").strip()
        audience = (self.audience or "").strip() or "a general audience"
        tone = (self.tone or "").strip().lower() or config.PPT_MAKER_DEFAULT_TONE
        notes = (self.source_notes or "").strip()
        if not topic:
            raise OutlineError("topic must not be empty")
        if tone not in config.PPT_MAKER_TONES:
            raise UnsupportedToneError(
                f"unsupported tone '{self.tone}' -- must be one of "
                f"{list(config.PPT_MAKER_TONES)}"
            )
        count = int(self.slide_count)
        count = max(config.PPT_MAKER_MIN_SLIDES, min(config.PPT_MAKER_MAX_SLIDES, count))
        return DeckSpec(
            topic=topic,
            audience=audience,
            slide_count=count,
            tone=tone,
            source_notes=notes,
        )

    @property
    def content_slide_count(self) -> int:
        """How many CONTENT slides sit between the fixed title/agenda/closing
        trio. `slide_count` is the TOTAL; a deck always has >=1 content slide."""
        return max(1, self.slide_count - 3)


# ===========================================================================
# The schema + validation
# ===========================================================================
# `validate_deck()` walks the structure collecting PATH-QUALIFIED error strings
# ("slides[3].bullets: ...") rather than raising on the first problem, because
# the whole list is what gets fed back to the VLM on a retry -- one round-trip
# fixes everything, not one error at a time.


def _need_str(value: Any, path: str, errors: List[str], *, allow_empty: bool = False) -> None:
    if not isinstance(value, str):
        errors.append(f"{path}: must be a string (got {type(value).__name__})")
    elif not allow_empty and not value.strip():
        errors.append(f"{path}: must not be empty")


def _validate_slide(slide: Any, path: str, errors: List[str], *, index: int, total: int) -> None:
    if not isinstance(slide, dict):
        errors.append(f"{path}: each slide must be an object (got {type(slide).__name__})")
        return
    stype = slide.get("type")
    if stype not in SLIDE_TYPES:
        errors.append(f"{path}.type: must be one of {list(SLIDE_TYPES)} (got {stype!r})")
        return

    # Position rules: first == title, second == agenda, last == closing, and the
    # slides in between must be content. This is what makes the outline a real
    # deck (§7.2 "title slide, agenda, content slides ..., closing").
    if index == 0 and stype != SLIDE_TITLE:
        errors.append(f"{path}.type: the FIRST slide must be a 'title' slide (got {stype!r})")
    if index == 1 and stype != SLIDE_AGENDA:
        errors.append(f"{path}.type: the SECOND slide must be an 'agenda' slide (got {stype!r})")
    if index == total - 1 and stype != SLIDE_CLOSING:
        errors.append(f"{path}.type: the LAST slide must be a 'closing' slide (got {stype!r})")
    if 1 < index < total - 1 and stype != SLIDE_CONTENT:
        errors.append(
            f"{path}.type: slides between the agenda and the closing must be "
            f"'content' slides (got {stype!r})"
        )

    _need_str(slide.get("title"), f"{path}.title", errors)

    if stype == SLIDE_TITLE:
        _need_str(slide.get("subtitle"), f"{path}.subtitle", errors, allow_empty=True)
    elif stype == SLIDE_AGENDA:
        bullets = slide.get("bullets")
        if not isinstance(bullets, list) or not bullets:
            errors.append(f"{path}.bullets: an agenda must list at least one item")
        else:
            _validate_bullets(bullets, f"{path}.bullets", errors)
    elif stype == SLIDE_CONTENT:
        bullets = slide.get("bullets")
        if not isinstance(bullets, list) or not bullets:
            errors.append(f"{path}.bullets: a content slide needs at least one bullet")
        else:
            _validate_bullets(bullets, f"{path}.bullets", errors)
        _need_str(slide.get("speaker_notes"), f"{path}.speaker_notes", errors)
        # image_prompt is OPTIONAL; only type-check it when present + non-null.
        if slide.get("image_prompt") not in (None, ""):
            _need_str(slide.get("image_prompt"), f"{path}.image_prompt", errors)
    elif stype == SLIDE_CLOSING:
        # A closing carries a title and an optional short message + optional
        # bullets (e.g. "Thank you" + contact / takeaways).
        if "bullets" in slide and slide["bullets"] not in (None, []):
            bullets = slide.get("bullets")
            if not isinstance(bullets, list):
                errors.append(f"{path}.bullets: must be a list of strings")
            else:
                _validate_bullets(bullets, f"{path}.bullets", errors)
        _need_str(slide.get("subtitle"), f"{path}.subtitle", errors, allow_empty=True)


def _validate_bullets(bullets: List[Any], path: str, errors: List[str]) -> None:
    if len(bullets) > config.PPT_MAKER_MAX_BULLETS:
        errors.append(
            f"{path}: at most {config.PPT_MAKER_MAX_BULLETS} bullets (got {len(bullets)})"
        )
    for bi, bullet in enumerate(bullets):
        if not isinstance(bullet, str) or not bullet.strip():
            errors.append(f"{path}[{bi}]: every bullet must be a non-empty string")


def validate_deck(deck: Any) -> List[str]:
    """Return a list of human-readable schema errors for `deck` (empty ==
    valid). Used both as the test oracle and as the retry reprompt text."""
    errors: List[str] = []
    if not isinstance(deck, dict):
        return [f"deck: must be a JSON object (got {type(deck).__name__})"]

    version = deck.get("schema_version", SCHEMA_VERSION)
    if version != SCHEMA_VERSION:
        errors.append(f"schema_version: must be {SCHEMA_VERSION} (got {version!r})")

    _need_str(deck.get("title"), "title", errors)
    _need_str(deck.get("subtitle"), "subtitle", errors, allow_empty=True)
    _need_str(deck.get("audience"), "audience", errors, allow_empty=True)

    tone = deck.get("tone")
    if tone is not None and tone not in config.PPT_MAKER_TONES:
        errors.append(
            f"tone: must be one of {list(config.PPT_MAKER_TONES)} (got {tone!r})"
        )

    slides = deck.get("slides")
    if not isinstance(slides, list) or not slides:
        errors.append("slides: must be a non-empty list")
        return errors
    if len(slides) < config.PPT_MAKER_MIN_SLIDES:
        errors.append(
            f"slides: a deck needs at least {config.PPT_MAKER_MIN_SLIDES} slides "
            f"(title, agenda, >=1 content, closing) (got {len(slides)})"
        )
    if len(slides) > config.PPT_MAKER_MAX_SLIDES:
        errors.append(
            f"slides: at most {config.PPT_MAKER_MAX_SLIDES} slides (got {len(slides)})"
        )
    total = len(slides)
    for si, slide in enumerate(slides):
        _validate_slide(slide, f"slides[{si}]", errors, index=si, total=total)
    return errors


# ---------------------------------------------------------------------------
# Normalization + ids (so the frontend can address any slide stably)
# ---------------------------------------------------------------------------


def normalize_deck(deck: Dict[str, Any], spec: Optional[DeckSpec] = None) -> Dict[str, Any]:
    """Return a copy of `deck` with a `schema_version`, a deck `id`, and a
    stable per-slide `index` baked in, so the render + image layers and the
    frontend can address any slide by index. Assumes `deck` already validated."""
    out = json.loads(json.dumps(deck))  # deep copy, plain JSON only
    out.setdefault("schema_version", SCHEMA_VERSION)
    out["id"] = out.get("id") or f"deck-{uuid.uuid4().hex[:12]}"
    if spec is not None:
        out.setdefault("audience", spec.audience)
        out.setdefault("tone", spec.tone)
        out.setdefault("topic", spec.topic)
    for si, slide in enumerate(out.get("slides", [])):
        slide["index"] = si
    return out


def deck_summary(deck: Dict[str, Any]) -> Dict[str, Any]:
    """A compact card for the deck-list UI (no slide bodies)."""
    slides = deck.get("slides", [])
    image_slots = sum(1 for s in slides if (s.get("image_prompt") or "").strip())
    return {
        "id": deck.get("id"),
        "title": deck.get("title"),
        "topic": deck.get("topic", ""),
        "audience": deck.get("audience", ""),
        "tone": deck.get("tone", ""),
        "slide_count": len(slides),
        "image_slots": image_slots,
    }


def image_prompt_slides(deck: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The slides (index + prompt) carrying an image-prompt (§7.2 "slides that
    carry an image-prompt"). Read by `slide_images.py`."""
    out: List[Dict[str, Any]] = []
    for si, slide in enumerate(deck.get("slides", [])):
        prompt = (slide.get("image_prompt") or "").strip()
        if prompt:
            out.append({"index": si, "title": slide.get("title", ""), "prompt": prompt})
    return out


# ---------------------------------------------------------------------------
# Export / import (keep an outline across restarts -- the app stays ephemeral)
# ---------------------------------------------------------------------------


def deck_to_json(deck: Dict[str, Any]) -> str:
    """Serialize a deck to a pretty JSON string for download."""
    return json.dumps(deck, indent=2, ensure_ascii=False)


def deck_from_json(text: str) -> Dict[str, Any]:
    """Parse + VALIDATE an imported deck JSON string, returning a normalized
    deck (fresh id). Raises `DeckParseError` / `DeckValidationError`."""
    try:
        raw = json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        raise DeckParseError(f"not valid JSON: {exc}") from exc
    if isinstance(raw, dict):
        raw.pop("id", None)  # re-key on import so two imports don't collide
    errors = validate_deck(raw)
    if errors:
        raise DeckValidationError(errors)
    return normalize_deck(raw)


# ===========================================================================
# The authoring prompt + reply parsing
# ===========================================================================

_SYSTEM_PROMPT = (
    "You are an expert presentation designer. You turn a topic into a clean, "
    "well-structured slide deck and you output ONLY strict, valid JSON -- no "
    "markdown, no code fences, no commentary before or after the JSON object."
)


def _schema_hint(spec: DeckSpec) -> str:
    """A compact, model-facing description of the required JSON shape."""
    return (
        "Return a single JSON object with this exact shape:\n"
        "{\n"
        f'  "schema_version": {SCHEMA_VERSION},\n'
        '  "title": "<deck title>",\n'
        '  "subtitle": "<optional one-line subtitle>",\n'
        f'  "audience": "{spec.audience}",\n'
        f'  "tone": "{spec.tone}",\n'
        '  "slides": [\n'
        '    {"type":"title","title":"<deck title>","subtitle":"<presenter or '
        'one-line hook>"},\n'
        '    {"type":"agenda","title":"Agenda","bullets":["<section 1>","<section '
        '2>", "..."]},\n'
        '    {"type":"content","title":"<slide title>","bullets":["<concise '
        'point>","<concise point>"],"speaker_notes":"<what the presenter says '
        'for this slide>","image_prompt":"<OPTIONAL vivid description of an '
        'illustration for this slide, for an illustrator; no text in the image; '
        'omit or use null if the slide needs no image>"},\n'
        '    {"type":"closing","title":"<closing title, e.g. Thank you>",'
        '"subtitle":"<optional sign-off>","bullets":["<optional takeaways or '
        'contact>"]}\n'
        "  ]\n"
        "}\n"
        f"The deck MUST have EXACTLY {spec.slide_count} slides in this order: 1 "
        f"'title', then 1 'agenda', then {spec.content_slide_count} 'content' "
        f"slide(s), then 1 'closing'. Every 'content' slide MUST carry 2-5 short "
        f"'bullets' and a 'speaker_notes' string. Keep bullets concise (a phrase, "
        f"not a paragraph). Add an 'image_prompt' only to the content slides that "
        f"genuinely benefit from an illustration."
    )


def build_authoring_messages(
    spec: DeckSpec,
    *,
    grounding_context: str = "",
    previous_errors: Optional[Sequence[str]] = None,
) -> List[dict]:
    """The chat messages that ask the VLM to author the deck. `grounding_context`
    (from the shared KB, when source notes were supplied) is injected before the
    schema so the model grounds on the user's documents. On a retry,
    `previous_errors` is injected so the model corrects exactly what failed."""
    user = (
        f"Create a {spec.tone} slide deck of EXACTLY {spec.slide_count} slides "
        f"for {spec.audience} on the topic: {spec.topic}.\n\n"
    )
    if spec.source_notes:
        user += f"Base the content on these source notes:\n{spec.source_notes}\n\n"
    if grounding_context:
        user += (
            "Relevant context retrieved from the user's Knowledge Base (prefer "
            "this where it is relevant, and stay faithful to it):\n"
            f"{grounding_context}\n\n"
        )
    user += _schema_hint(spec)
    if previous_errors:
        joined = "\n".join(f"- {e}" for e in previous_errors)
        user += (
            "\n\nYour previous reply did NOT satisfy the schema. Fix every one "
            "of these problems and return corrected STRICT JSON only:\n" + joined
        )
    return [
        vlm.make_text_message("system", _SYSTEM_PROMPT),
        vlm.make_text_message("user", user),
    ]


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.S | re.I)


def parse_deck_json(text: str) -> Dict[str, Any]:
    """Extract a JSON object from a (possibly fenced or chatty) VLM reply.
    Tries, in order: the whole string, a ```json fenced block, and the span from
    the first '{' to the last '}'. Raises `DeckParseError`."""
    candidates: List[str] = []
    stripped = (text or "").strip()
    if stripped:
        candidates.append(stripped)
    fence = _FENCE_RE.search(text or "")
    if fence:
        candidates.append(fence.group(1).strip())
    start, end = (text or "").find("{"), (text or "").rfind("}")
    if start != -1 and end != -1 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(parsed, dict):
            return parsed
    raise DeckParseError(
        "could not find a JSON object in the model reply (the model must return "
        "strict JSON, not prose)"
    )


# ===========================================================================
# KB grounding of the optional source notes (reuses Text Hub's grounding)
# ===========================================================================


def ground_source_notes(spec: DeckSpec) -> tuple[str, List[dict]]:
    """Ground the deck's source notes (or topic, if no notes) on the shared KB,
    returning `(context_block, sources)`. An empty/irrelevant KB is a
    transparent no-op (`("", [])`) so the outline is authored from the topic
    alone. Reuses Text Hub's `kb_client.ground()` -- PPT Maker keeps no index of
    its own (§7.2 "grounded via the shared KB")."""
    query = (spec.source_notes or "").strip() or spec.topic
    if not query:
        return "", []
    # Import lazily so a bare `outline` import (schema/validation tests) does not
    # pull the KB/embedding stack.
    from backend.products.text_hub import kb_client

    result = kb_client.ground(
        query,
        budget_tokens=config.PPT_MAKER_KB_BUDGET_TOKENS,
        k=config.PPT_MAKER_KB_QUERY_K,
        min_score=config.PPT_MAKER_KB_MIN_SCORE,
        max_images=0,  # deck authoring is text-only; never attach KB images
    )
    if not result.grounded:
        return "", []
    log.info(
        "ppt_maker: outline grounded on %d KB source(s): %s",
        len(result.sources), ", ".join(result.source_names()),
    )
    return result.context_block, result.source_payload


# ===========================================================================
# The authors (mock / real split, chosen by component_mode("vlm"))
# ===========================================================================


class VLMDeckAuthor:
    """The REAL author: prompt the VLM, parse, validate, auto-retry on a schema
    violation with the error in the reprompt, then normalize. Written now, run
    against the real Qwen-VL in Phase 8 -- but the whole loop is pure Python over
    the frozen `vlm.ChatClient`, so pytest exercises it in the sandbox with a
    stub client (including the malformed-then-valid retry path)."""

    backend = "real"

    def __init__(
        self,
        client: Optional["vlm.ChatClient"] = None,
        *,
        max_retries: Optional[int] = None,
    ) -> None:
        self._client = client
        self._max_retries = (
            config.PPT_MAKER_OUTLINE_MAX_RETRIES
            if max_retries is None
            else int(max_retries)
        )

    def _resolve_client(self) -> "vlm.ChatClient":
        return self._client if self._client is not None else vlm.get_client()

    async def author(self, spec: DeckSpec, *, grounding_context: str = "") -> Dict[str, Any]:
        spec = spec.normalized()
        client = self._resolve_client()
        errors: List[str] = []
        last_reason = "no reply"
        for attempt in range(self._max_retries + 1):
            messages = build_authoring_messages(
                spec,
                grounding_context=grounding_context,
                previous_errors=errors if attempt else None,
            )
            reply = await client.chat(messages, max_tokens=4096, temperature=0.4)
            try:
                raw = parse_deck_json(reply)
            except DeckParseError as exc:
                errors = [str(exc)]
                last_reason = str(exc)
                log.warning(
                    "deck authoring attempt %d: unparseable reply (%s) -- retrying",
                    attempt + 1, exc,
                )
                continue
            # The model may omit audience/tone; pin them from the spec before
            # validating so it is judged only on the slide content.
            raw.setdefault("audience", spec.audience)
            raw.setdefault("tone", spec.tone)
            errors = validate_deck(raw)
            if not errors:
                log.info(
                    "deck authored for '%s' (%d slides) on attempt %d",
                    spec.topic, len(raw.get("slides", [])), attempt + 1,
                )
                return normalize_deck(raw, spec)
            last_reason = f"{len(errors)} schema error(s)"
            log.warning(
                "deck authoring attempt %d: %d schema error(s) -- retrying with "
                "the errors in the reprompt", attempt + 1, len(errors),
            )
        raise OutlineError(
            f"the VLM did not produce a schema-valid deck after "
            f"{self._max_retries + 1} attempt(s) ({last_reason}). Last errors: "
            f"{errors[:5]}"
        )


class MockDeckAuthor:
    """The sandbox author (`component_mode('vlm')=='mock'`): deterministically
    build a coherent, schema-valid deck from the spec, with NO VLM call, so the
    whole PPT Maker pipeline runs end to end in the sandbox. Authoring *quality*
    is a Phase-8 ledger row. `grounding_context`, when present, is woven into the
    speaker notes so the grounded path is observable in mock mode too."""

    backend = "mock"

    async def author(self, spec: DeckSpec, *, grounding_context: str = "") -> Dict[str, Any]:
        spec = spec.normalized()
        deck = build_mock_deck(spec, grounded=bool(grounding_context))
        errors = validate_deck(deck)
        if errors:  # pragma: no cover -- guards the builder against itself
            raise OutlineError(
                f"mock deck builder produced an invalid deck: {errors[:3]}"
            )
        log.info(
            "[mock author] built a deterministic %d-slide deck for '%s' "
            "(grounded=%s; real VLM authoring is a Phase-8 ledger row)",
            spec.slide_count, spec.topic, bool(grounding_context),
        )
        return normalize_deck(deck, spec)


def get_author(
    client: Optional["vlm.ChatClient"] = None,
    *,
    max_retries: Optional[int] = None,
) -> Any:
    """The author for the current `component_mode('vlm')` -- real or mock.
    Passing an explicit `client` forces the real author (tests use this to drive
    the parse/validate/retry loop with a stub client)."""
    if client is not None or config.component_mode("vlm") == "real":
        return VLMDeckAuthor(client, max_retries=max_retries)
    return MockDeckAuthor()


# ===========================================================================
# The deterministic mock deck (sandbox demo content)
# ===========================================================================


def build_mock_deck(spec: DeckSpec, *, grounded: bool = False) -> Dict[str, Any]:
    """Deterministically build a coherent, schema-valid deck for `spec` (sandbox
    content). Exactly `spec.slide_count` slides: a title, an agenda, N content
    slides (a couple carrying an image-prompt so the slide-image path has work),
    and a closing. Content is a sensible outline-shaped placeholder keyed off the
    topic; real prose needs the real VLM (a Phase-8 ledger row)."""
    spec = spec.normalized()
    topic = spec.topic
    n_content = spec.content_slide_count

    # A small rotating set of content-section angles so an N-slide deck reads as
    # a coherent progression rather than N identical slides.
    angles = [
        ("Overview", "what it is and why it matters"),
        ("Background", "the context and the problem it addresses"),
        ("Key concepts", "the core ideas, defined plainly"),
        ("How it works", "the mechanism, step by step"),
        ("Benefits", "the concrete value it delivers"),
        ("Challenges", "the honest limitations and trade-offs"),
        ("In practice", "a worked example or use case"),
        ("Best practices", "what to do, and what to avoid"),
        ("Roadmap", "where it is heading next"),
        ("Summary", "the points worth remembering"),
    ]

    slides: List[Dict[str, Any]] = []

    grounded_note = (
        " (grounded on the retrieved Knowledge Base context)" if grounded else ""
    )

    # 1) Title slide.
    slides.append(
        {
            "type": SLIDE_TITLE,
            "title": topic if len(topic) <= 80 else topic[:77] + "…",
            "subtitle": f"A {spec.tone} overview for {spec.audience}",
        }
    )

    # 2) Agenda -- the DISTINCT section themes of the content slides, capped at
    # the bullet ceiling so a large deck's agenda stays a readable summary
    # rather than one bullet per content slide.
    agenda_bullets: List[str] = []
    for i in range(n_content):
        title = angles[i % len(angles)][0]
        if title not in agenda_bullets:
            agenda_bullets.append(title)
        if len(agenda_bullets) >= config.PPT_MAKER_MAX_BULLETS:
            break
    slides.append(
        {
            "type": SLIDE_AGENDA,
            "title": "Agenda",
            "bullets": agenda_bullets,
        }
    )

    # 3..N-1) Content slides.
    for i in range(n_content):
        section, gist = angles[i % len(angles)]
        bullets = [
            f"{section}: {gist}",
            f"Key point about {topic.lower()}",
            f"Why this matters for {spec.audience}",
        ]
        slide: Dict[str, Any] = {
            "type": SLIDE_CONTENT,
            "title": f"{section}",
            "bullets": bullets,
            "speaker_notes": (
                f"Speaking notes for the '{section}' slide of the {topic} deck: "
                f"expand on {gist}, tailored to {spec.audience} in a {spec.tone} "
                f"register{grounded_note}."
            ),
        }
        # Give the first two content slides an image-prompt so the optional
        # slide-image path (Task 6.3 manual test: "3 generated images") always
        # has work in the mock deck; a 10-slide deck has 7 content slides, so
        # tag three of them.
        if i < 3:
            slide["image_prompt"] = (
                f"a clean editorial illustration representing {section.lower()} "
                f"of {topic}"
            )
        slides.append(slide)

    # N) Closing.
    slides.append(
        {
            "type": SLIDE_CLOSING,
            "title": "Thank you",
            "subtitle": f"Questions about {topic}?",
            "bullets": ["Recap the key takeaways", "Open the floor for discussion"],
        }
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "title": topic if len(topic) <= 80 else topic[:77] + "…",
        "subtitle": f"A {spec.tone} overview for {spec.audience}",
        "topic": topic,
        "audience": spec.audience,
        "tone": spec.tone,
        "slides": slides,
    }
