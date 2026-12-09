"""story.py -- the VLM writes the story as STRICT JSON (Task 6.4).

`01_PROJECT_DESIGN.md` §7.2 item 6 + `dev_phases/PHASE_6_ATELIER.md` Task 6.4:
"VLM writes the story from {premise, audience age, mood, page count, format:
cartoon/cinematic/childbook} as structured pages: text + an illustration prompt
per page that ALWAYS re-describes each recurring character with a canonical
description block (generated once, injected verbatim into every page's prompt)".

Cross-page character consistency is the NAMED risk for Storyforge, and this
module owns the *prompt-level* half of the answer (illustrate.py owns the
model-level half -- character LoRA + IP-Adapter + fixed seed). The mechanism:

  1. Each recurring character carries ONE ``canonical_description`` -- a rich,
     purely-visual block (species/build, hair, eyes, skin, clothing, colors,
     distinguishing features). The VLM writes it ONCE.
  2. Every page names the ``character_ids`` present on it and a ``scene`` (the
     action / setting / pose / expression -- NOT the character's fixed
     appearance).
  3. ``compose_page_prompt()`` builds each page's ``illustration_prompt`` by
     injecting the canonical block(s) VERBATIM ahead of the scene. It is the
     single source of truth: the prompt is RECOMPOSED (never hand-typed by the
     model) on author, on edit, and on a character-description change, so the
     canonical block can never drift page to page.

Everything else follows the shape the (since removed) PPT Maker outline used:

  * **The schema + validation** -- `validate_story()` returns path-qualified
    error strings (empty == valid); the same list is both the test oracle and
    the text fed back into the VLM on a retry.
  * **The authors, behind the mock/real split** (`01_SANDBOX_WORKFLOW.md` §2):
      - ``VLMStoryAuthor`` (REAL): prompt -> parse -> validate -> auto-retry
        with the error in the reprompt (up to `STORYFORGE_AUTHOR_MAX_RETRIES`),
        then normalize. Pure Python over the frozen `vlm.ChatClient`, so pytest
        drives the parse/validate/retry loop with a stub client.
      - ``MockStoryAuthor`` (sandbox default): deterministically builds a
        coherent, schema-valid story with ONE recurring character across ALL
        pages -- exactly the manual-test shape ("an 8-page childbook with one
        recurring character") -- so the WHOLE downstream pipeline (illustrate,
        PDF, narrate) runs end to end in the sandbox. Only authoring QUALITY is
        a Phase-8 ledger row.
  * **Export / import** -- `story_to_json()` / `story_from_json()` round-trip a
    story so a user keeps it across restarts even though the app is ephemeral.

All Python is OS-agnostic; no model file is downloaded here.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from backend import config, vlm

log = logging.getLogger("offline_ai.atelier.storyforge.story")

# The one schema version this module writes + accepts.
SCHEMA_VERSION = 1


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class StoryError(RuntimeError):
    """Base class for everything this module raises."""


class StoryParseError(StoryError, ValueError):
    """The VLM reply could not be parsed into a JSON object."""


class StoryValidationError(StoryError, ValueError):
    """A story dict violates the schema. `errors` lists every problem."""

    def __init__(self, errors: Sequence[str]) -> None:
        self.errors = list(errors)
        super().__init__("; ".join(self.errors) or "invalid story")


class UnsupportedFormatError(StoryError, ValueError):
    """A format outside `config.STORYFORGE_FORMATS`."""


# ---------------------------------------------------------------------------
# The authoring request
# ---------------------------------------------------------------------------


@dataclass
class StorySpec:
    """The `{premise, audience age, mood, page count, format}` a story is
    authored from (§7.2 item 6)."""

    premise: str
    audience_age: int = config.STORYFORGE_DEFAULT_AGE
    mood: str = config.STORYFORGE_DEFAULT_MOOD
    page_count: int = config.STORYFORGE_DEFAULT_PAGES
    format: str = config.STORYFORGE_DEFAULT_FORMAT

    def normalized(self) -> "StorySpec":
        premise = (self.premise or "").strip()
        mood = (self.mood or "").strip().lower() or config.STORYFORGE_DEFAULT_MOOD
        fmt = (self.format or "").strip().lower() or config.STORYFORGE_DEFAULT_FORMAT
        if not premise:
            raise StoryError("premise must not be empty")
        if fmt not in config.STORYFORGE_FORMATS:
            raise UnsupportedFormatError(
                f"unsupported format '{self.format}' -- must be one of "
                f"{list(config.STORYFORGE_FORMATS)}"
            )
        age = int(self.audience_age)
        age = max(config.STORYFORGE_MIN_AGE, min(config.STORYFORGE_MAX_AGE, age))
        pages = int(self.page_count)
        pages = max(config.STORYFORGE_MIN_PAGES, min(config.STORYFORGE_MAX_PAGES, pages))
        return StorySpec(
            premise=premise,
            audience_age=age,
            mood=mood,
            page_count=pages,
            format=fmt,
        )

    @property
    def format_meta(self) -> Dict[str, Any]:
        return config.STORYFORGE_FORMATS[self.format]


# ===========================================================================
# The schema + validation
# ===========================================================================
# `validate_story()` collects PATH-QUALIFIED error strings rather than raising
# on the first problem, because the whole list is what gets fed back to the VLM
# on a retry -- one round-trip fixes everything, not one error at a time.


def _need_str(value: Any, path: str, errors: List[str], *, allow_empty: bool = False) -> None:
    if not isinstance(value, str):
        errors.append(f"{path}: must be a string (got {type(value).__name__})")
    elif not allow_empty and not value.strip():
        errors.append(f"{path}: must not be empty")


def _validate_character(ch: Any, path: str, errors: List[str], ids: List[str]) -> None:
    if not isinstance(ch, dict):
        errors.append(f"{path}: each character must be an object (got {type(ch).__name__})")
        return
    _need_str(ch.get("id"), f"{path}.id", errors)
    _need_str(ch.get("name"), f"{path}.name", errors)
    _need_str(ch.get("canonical_description"), f"{path}.canonical_description", errors)
    cid = ch.get("id")
    if isinstance(cid, str) and cid.strip():
        ids.append(cid.strip())


def _validate_page(
    page: Any, path: str, errors: List[str], character_ids: set
) -> None:
    if not isinstance(page, dict):
        errors.append(f"{path}: each page must be an object (got {type(page).__name__})")
        return
    _need_str(page.get("text"), f"{path}.text", errors)
    _need_str(page.get("scene"), f"{path}.scene", errors)
    ids = page.get("character_ids")
    if not isinstance(ids, list):
        errors.append(f"{path}.character_ids: must be a list of character ids")
        return
    for j, cid in enumerate(ids):
        if not isinstance(cid, str) or not cid.strip():
            errors.append(f"{path}.character_ids[{j}]: must be a non-empty string")
        elif character_ids and cid.strip() not in character_ids:
            errors.append(
                f"{path}.character_ids[{j}]: '{cid}' is not a defined character "
                f"(must be one of {sorted(character_ids)})"
            )


def validate_story(story: Any) -> List[str]:
    """Return a list of human-readable schema errors for `story` (empty ==
    valid). Used both as the test oracle and as the retry reprompt text."""
    errors: List[str] = []
    if not isinstance(story, dict):
        return [f"story: must be a JSON object (got {type(story).__name__})"]

    version = story.get("schema_version", SCHEMA_VERSION)
    if version != SCHEMA_VERSION:
        errors.append(f"schema_version: must be {SCHEMA_VERSION} (got {version!r})")

    _need_str(story.get("title"), "title", errors)
    _need_str(story.get("premise"), "premise", errors, allow_empty=True)

    fmt = story.get("format")
    if fmt is not None and fmt not in config.STORYFORGE_FORMATS:
        errors.append(
            f"format: must be one of {list(config.STORYFORGE_FORMATS)} (got {fmt!r})"
        )

    characters = story.get("characters")
    char_ids: List[str] = []
    if not isinstance(characters, list) or not characters:
        errors.append("characters: must be a non-empty list of recurring characters")
    else:
        if len(characters) > config.STORYFORGE_MAX_CHARACTERS:
            errors.append(
                f"characters: at most {config.STORYFORGE_MAX_CHARACTERS} recurring "
                f"characters (got {len(characters)})"
            )
        for ci, ch in enumerate(characters):
            _validate_character(ch, f"characters[{ci}]", errors, char_ids)
        dupes = {cid for cid in char_ids if char_ids.count(cid) > 1}
        if dupes:
            errors.append(f"characters: duplicate character id(s) {sorted(dupes)}")

    pages = story.get("pages")
    if not isinstance(pages, list) or not pages:
        errors.append("pages: must be a non-empty list")
        return errors
    if len(pages) < config.STORYFORGE_MIN_PAGES:
        errors.append(
            f"pages: a story needs at least {config.STORYFORGE_MIN_PAGES} pages "
            f"(got {len(pages)})"
        )
    if len(pages) > config.STORYFORGE_MAX_PAGES:
        errors.append(
            f"pages: at most {config.STORYFORGE_MAX_PAGES} pages (got {len(pages)})"
        )
    id_set = set(char_ids)
    for pi, page in enumerate(pages):
        _validate_page(page, f"pages[{pi}]", errors, id_set)

    # The consistency story needs at least one recurring character actually
    # appearing on a page (else there is nothing to keep consistent).
    if id_set and isinstance(pages, list):
        if not any(
            isinstance(p, dict) and any(c in id_set for c in (p.get("character_ids") or []))
            for p in pages
        ):
            errors.append(
                "pages: at least one page must feature a defined character "
                "(a recurring character is what Storyforge keeps consistent)"
            )
    return errors


# ===========================================================================
# The canonical-block prompt composer (THE consistency mechanism)
# ===========================================================================


def compose_page_prompt(
    page: Dict[str, Any], characters_by_id: Dict[str, Dict[str, Any]]
) -> str:
    """Build a page's illustration prompt by injecting each present character's
    ``canonical_description`` VERBATIM ahead of the scene. This is the single
    source of truth for cross-page character consistency: the block is composed
    from `characters_by_id`, never hand-typed by the model, so it is byte-for-
    byte identical on every page a character appears (§7.2 "a canonical
    description block ... injected verbatim into every page's prompt").

    The STYLE suffix (the chosen LoRA look) is intentionally NOT added here --
    illustrate.py appends it at render time so the same story renders in any
    style. Character-free pages fall back to the scene alone.
    """
    scene = (page.get("scene") or "").strip()
    blocks: List[str] = []
    for cid in page.get("character_ids") or []:
        ch = characters_by_id.get(cid)
        if not ch:
            continue
        name = (ch.get("name") or "").strip()
        desc = (ch.get("canonical_description") or "").strip()
        if not desc:
            continue
        blocks.append(f"{name}: {desc}" if name else desc)
    prefix = " ".join(blocks)
    if prefix and scene:
        return f"{prefix} Scene: {scene}"
    return prefix or scene


def characters_by_id(story: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """`{character_id: character}` for the story's recurring characters."""
    out: Dict[str, Dict[str, Any]] = {}
    for ch in story.get("characters", []):
        cid = (ch.get("id") or "").strip()
        if cid:
            out[cid] = ch
    return out


def recompose_prompts(story: Dict[str, Any]) -> Dict[str, Any]:
    """Recompute every page's ``illustration_prompt`` from the (possibly edited)
    scenes + character canonical descriptions. Called on author, on edit, and on
    import so the verbatim-canonical-block invariant always holds. Mutates and
    returns `story`."""
    by_id = characters_by_id(story)
    for page in story.get("pages", []):
        page["illustration_prompt"] = compose_page_prompt(page, by_id)
    return story


# ---------------------------------------------------------------------------
# Normalization + ids (so the frontend can address any page/character stably)
# ---------------------------------------------------------------------------


def normalize_story(story: Dict[str, Any], spec: Optional[StorySpec] = None) -> Dict[str, Any]:
    """Return a copy of `story` with `schema_version`, a story `id`, per-page
    `index`, and freshly-composed `illustration_prompt`s baked in. Assumes
    `story` already validated."""
    out = json.loads(json.dumps(story))  # deep copy, plain JSON only
    out.setdefault("schema_version", SCHEMA_VERSION)
    out["id"] = out.get("id") or f"story-{uuid.uuid4().hex[:12]}"
    if spec is not None:
        out.setdefault("premise", spec.premise)
        out.setdefault("audience_age", spec.audience_age)
        out.setdefault("mood", spec.mood)
        out.setdefault("format", spec.format)
    for pi, page in enumerate(out.get("pages", [])):
        page["index"] = pi
        page.setdefault("character_ids", [])
    recompose_prompts(out)
    return out


def story_summary(story: Dict[str, Any]) -> Dict[str, Any]:
    """A compact card for the story-list UI (no page bodies)."""
    pages = story.get("pages", [])
    characters = story.get("characters", [])
    return {
        "id": story.get("id"),
        "title": story.get("title"),
        "premise": story.get("premise", ""),
        "audience_age": story.get("audience_age"),
        "mood": story.get("mood", ""),
        "format": story.get("format", ""),
        "page_count": len(pages),
        "characters": [
            {"id": c.get("id"), "name": c.get("name")} for c in characters
        ],
    }


# ---------------------------------------------------------------------------
# Export / import (keep a story across restarts -- the app stays ephemeral)
# ---------------------------------------------------------------------------


def story_to_json(story: Dict[str, Any]) -> str:
    """Serialize a story to a pretty JSON string for download."""
    return json.dumps(story, indent=2, ensure_ascii=False)


def story_from_json(text: str) -> Dict[str, Any]:
    """Parse + VALIDATE an imported story JSON string, returning a normalized
    story (fresh id). Raises `StoryParseError` / `StoryValidationError`."""
    try:
        raw = json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        raise StoryParseError(f"not valid JSON: {exc}") from exc
    if isinstance(raw, dict):
        raw.pop("id", None)  # re-key on import so two imports don't collide
    errors = validate_story(raw)
    if errors:
        raise StoryValidationError(errors)
    return normalize_story(raw)


# ===========================================================================
# The authoring prompt + reply parsing
# ===========================================================================

_SYSTEM_PROMPT = (
    "You are an expert children's-book and story author and art director. You "
    "turn a premise into a warm, coherent, age-appropriate illustrated story, "
    "and you output ONLY strict, valid JSON -- no markdown, no code fences, no "
    "commentary before or after the JSON object."
)


def _schema_hint(spec: StorySpec) -> str:
    """A compact, model-facing description of the required JSON shape, with the
    CONSISTENCY rules stated explicitly (canonical descriptions are visual and
    fixed; scenes describe action only)."""
    fmt = spec.format_meta
    return (
        "Return a single JSON object with this exact shape:\n"
        "{\n"
        f'  "schema_version": {SCHEMA_VERSION},\n'
        '  "title": "<story title>",\n'
        f'  "premise": "{spec.premise}",\n'
        f'  "audience_age": {spec.audience_age},\n'
        f'  "mood": "{spec.mood}",\n'
        f'  "format": "{spec.format}",\n'
        '  "characters": [\n'
        '    {"id":"<short_snake_case_id>","name":"<name>","canonical_description":'
        '"<a RICH, PURELY VISUAL description used to draw this character '
        'identically on every page: species/build, age, hair, eyes, skin, exact '
        'clothing and colors, and any distinguishing features. NO actions, NO '
        'setting -- appearance only.>"}\n'
        "  ],\n"
        '  "pages": [\n'
        '    {"text":"<the story prose read aloud on this page>","scene":"<what '
        'is HAPPENING in the picture: the action, pose, expression, and setting '
        '-- do NOT restate the character\'s fixed appearance, that is added '
        'automatically>","character_ids":["<ids of characters on this page>"]}\n'
        "  ]\n"
        "}\n"
        f"Write EXACTLY {spec.page_count} pages. Define 1 to "
        f"{config.STORYFORGE_MAX_CHARACTERS} recurring characters; the SAME main "
        f"character(s) must appear on most pages (this is an illustrated book "
        f"whose character must look identical throughout). Keep the '{spec.format}' "
        f"format ({fmt['description']}) and a {spec.mood} mood, written for a "
        f"{spec.audience_age}-year-old audience with about "
        f"{fmt['sentences_per_page']} sentence(s) of 'text' per page. The "
        f"'canonical_description' is written ONCE per character and must be "
        f"detailed enough to redraw them consistently; the per-page 'scene' must "
        f"NOT repeat that appearance."
    )


def build_authoring_messages(
    spec: StorySpec,
    *,
    previous_errors: Optional[Sequence[str]] = None,
) -> List[dict]:
    """The chat messages that ask the VLM to author the story. On a retry,
    `previous_errors` is injected so the model corrects exactly what failed."""
    user = (
        f"Write a {spec.mood} {spec.format} story of EXACTLY {spec.page_count} "
        f"pages for a {spec.audience_age}-year-old, based on this premise: "
        f"{spec.premise}.\n\n"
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


def parse_story_json(text: str) -> Dict[str, Any]:
    """Extract a JSON object from a (possibly fenced or chatty) VLM reply.
    Tries, in order: the whole string, a ```json fenced block, and the span from
    the first '{' to the last '}'. Raises `StoryParseError`."""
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
    raise StoryParseError(
        "could not find a JSON object in the model reply (the model must return "
        "strict JSON, not prose)"
    )


# ===========================================================================
# The authors (mock / real split, chosen by component_mode('vlm'))
# ===========================================================================


class VLMStoryAuthor:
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
            config.STORYFORGE_AUTHOR_MAX_RETRIES
            if max_retries is None
            else int(max_retries)
        )

    def _resolve_client(self) -> "vlm.ChatClient":
        return self._client if self._client is not None else vlm.get_client()

    async def author(self, spec: StorySpec) -> Dict[str, Any]:
        spec = spec.normalized()
        client = self._resolve_client()
        errors: List[str] = []
        last_reason = "no reply"
        for attempt in range(self._max_retries + 1):
            messages = build_authoring_messages(
                spec, previous_errors=errors if attempt else None
            )
            reply = await client.chat(messages, max_tokens=4096, temperature=0.6)
            try:
                raw = parse_story_json(reply)
            except StoryParseError as exc:
                errors = [str(exc)]
                last_reason = str(exc)
                log.warning(
                    "story authoring attempt %d: unparseable reply (%s) -- retrying",
                    attempt + 1, exc,
                )
                continue
            # The model may omit the echoed spec fields; pin them before
            # validating so it is judged only on characters + pages.
            raw.setdefault("premise", spec.premise)
            raw.setdefault("audience_age", spec.audience_age)
            raw.setdefault("mood", spec.mood)
            raw.setdefault("format", spec.format)
            errors = validate_story(raw)
            if not errors:
                log.info(
                    "story authored for '%s' (%d pages, %d character(s)) on attempt %d",
                    spec.premise[:40], len(raw.get("pages", [])),
                    len(raw.get("characters", [])), attempt + 1,
                )
                return normalize_story(raw, spec)
            last_reason = f"{len(errors)} schema error(s)"
            log.warning(
                "story authoring attempt %d: %d schema error(s) -- retrying with "
                "the errors in the reprompt", attempt + 1, len(errors),
            )
        raise StoryError(
            f"the VLM did not produce a schema-valid story after "
            f"{self._max_retries + 1} attempt(s) ({last_reason}). Last errors: "
            f"{errors[:5]}"
        )


class MockStoryAuthor:
    """The sandbox author (`component_mode('vlm')=='mock'`): deterministically
    build a coherent, schema-valid story with ONE recurring character across ALL
    pages, with NO VLM call, so the whole Storyforge pipeline runs end to end in
    the sandbox. This is exactly the manual-test shape ("an 8-page childbook with
    one recurring character"). Authoring QUALITY is a Phase-8 ledger row."""

    backend = "mock"

    async def author(self, spec: StorySpec) -> Dict[str, Any]:
        spec = spec.normalized()
        story = build_mock_story(spec)
        errors = validate_story(story)
        if errors:  # pragma: no cover -- guards the builder against itself
            raise StoryError(
                f"mock story builder produced an invalid story: {errors[:3]}"
            )
        log.info(
            "[mock author] built a deterministic %d-page %s story for '%s' "
            "(1 recurring character; real VLM authoring is a Phase-8 ledger row)",
            spec.page_count, spec.format, spec.premise[:40],
        )
        return normalize_story(story, spec)


def get_author(
    client: Optional["vlm.ChatClient"] = None,
    *,
    max_retries: Optional[int] = None,
) -> Any:
    """The author for the current `component_mode('vlm')` -- real or mock.
    Passing an explicit `client` forces the real author (tests use this to drive
    the parse/validate/retry loop with a stub client)."""
    if client is not None or config.component_mode("vlm") == "real":
        return VLMStoryAuthor(client, max_retries=max_retries)
    return MockStoryAuthor()


# ===========================================================================
# The deterministic mock story (sandbox demo content)
# ===========================================================================


def build_mock_story(spec: StorySpec) -> Dict[str, Any]:
    """Deterministically build a coherent, schema-valid story for `spec` (sandbox
    content). ONE recurring hero appears on EVERY page (the consistency subject),
    with a rich canonical description; each page's scene is a distinct beat of a
    simple arc keyed off the premise. Real prose needs the real VLM (a Phase-8
    ledger row)."""
    spec = spec.normalized()
    premise = spec.premise
    hero_id = "hero"
    hero_name = "Pip"
    hero_desc = (
        "a small round red fox cub with a fluffy white-tipped tail, big amber "
        "eyes, and rounded ears, wearing a little teal scarf and a tiny brass "
        "compass on a cord; soft warm orange fur, friendly hopeful expression"
    )

    # A simple story arc: setup -> journey beats -> resolution, so an N-page
    # story reads as a progression rather than N identical pages.
    beats = [
        ("sets out from home", "standing at a round green door with a small "
                               "backpack, looking out at a sunny meadow"),
        ("meets a new friend", "greeting a cheerful bluebird perched on a "
                               "mossy log, one paw raised in a wave"),
        ("faces a small problem", "pausing at the edge of a bubbling stream, "
                                  "peering at the stepping stones across it"),
        ("finds a clever idea", "crouching to roll a fallen log into place as "
                                "a bridge, tail curled with effort"),
        ("crosses the challenge", "trotting carefully across the log bridge, "
                                  "arms out for balance, tongue out in focus"),
        ("helps someone else", "sharing a red berry with a shy hedgehog beside "
                               "a flowering bush"),
        ("reaches the goal", "reaching a hilltop at golden hour, gazing at a "
                             "wide valley below with wonder"),
        ("returns home happy", "waving goodbye to friends by the round green "
                               "door as the first stars appear"),
        ("shares the adventure", "sitting by a warm fire retelling the day, "
                                 "paws animated mid-story"),
        ("dreams of tomorrow", "curled up asleep with the compass beside the "
                               "pillow, a gentle smile on its face"),
    ]

    pages: List[Dict[str, Any]] = []
    n = spec.page_count
    for i in range(n):
        # Always include the last beat ("returns home / dreams") as the final
        # page so the arc closes, otherwise walk the beats in order.
        if i == n - 1:
            action, scene = beats[-1]
        else:
            action, scene = beats[i % (len(beats) - 1)]
        text = (
            f"{hero_name} {action}. "
            f"It was a {spec.mood} day in the tale of {premise}."
        )
        pages.append(
            {
                "text": text,
                "scene": scene,
                "character_ids": [hero_id],
            }
        )

    title = _mock_title(premise, hero_name)
    return {
        "schema_version": SCHEMA_VERSION,
        "title": title,
        "premise": premise,
        "audience_age": spec.audience_age,
        "mood": spec.mood,
        "format": spec.format,
        "characters": [
            {"id": hero_id, "name": hero_name, "canonical_description": hero_desc}
        ],
        "pages": pages,
    }


def _mock_title(premise: str, hero_name: str) -> str:
    short = premise if len(premise) <= 48 else premise[:45] + "…"
    return f"{hero_name} and {short}"
