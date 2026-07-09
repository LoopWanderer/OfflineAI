"""scene_partner.py -- scene script + turn-taking + fuzzy-match advance (Task 6.7).

`01_PROJECT_DESIGN.md` §7.2 item 4: "the user pastes or generates (VLM) a scene
script and picks their character; the VLM plays the other parts in a turn-taking
loop, each cue line optionally voiced via `tts.synthesize()` (voice per character
from the session voice library); user replies by recording; whisper transcribes
to advance the script (fuzzy-match the expected line, tolerate paraphrase)".

This module owns the SCRIPT half of Acting Coach:

  1. **The script schema + parse** -- a scene is an ordered list of lines
     (`{index, character, text}`) plus the character roster. `parse_script()`
     turns a pasted "NAME: line" transcript into that structure (tolerant of
     stage directions, blank lines, and wrapped lines); `validate_script()`
     returns human-readable errors (empty == valid), reused as the retry
     reprompt for the generator.

  2. **The scene generator, behind the mock/real split**
     (`dev_phases/01_SANDBOX_WORKFLOW.md` §2, mirroring `course_author.py`):
       * ``VLMSceneAuthor`` (REAL, also runnable against the sandbox VLM in
         tests): prompts the shared VLM for STRICT JSON, parses, validates, and
         auto-retries on a schema violation with the error in the reprompt.
       * ``MockSceneAuthor`` (the sandbox default): deterministically builds a
         coherent two-hander from the premise so the whole run-through -- voiced
         cues, record, transcribe, advance, feedback -- runs end to end in the
         sandbox. Only authoring QUALITY is a Phase-8 ledger row.

  3. **The fuzzy-match advance** (`fuzzy_match`) -- a normalized-token similarity
     (difflib ratio blended with expected-token coverage) that tolerates
     paraphrase and filler, so a close-enough delivery advances the script. This
     is pure Python -- it runs FOR REAL in the sandbox and is the "advance the
     script" logic the run-through drives.

All Python is OS-agnostic; no model file is ever downloaded here.
"""

from __future__ import annotations

import difflib
import json
import logging
import re
import unicodedata
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from backend import config, vlm

log = logging.getLogger("offline_ai.atelier.acting_coach.scene")

SCHEMA_VERSION = 1

# A "NAME: text" cue line. NAME is 1-4 words, letters/digits/spaces/._'- , then a
# colon. Kept deliberately permissive so real pasted scripts parse.
_LINE_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9 ._'\-]{0,40}?)\s*:\s*(.*\S.*)$")
# Stage directions to strip from a spoken line: (parenthetical) or [bracketed].
_DIRECTION_RE = re.compile(r"[\(\[][^\)\]]*[\)\]]")
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.S | re.I)


class SceneError(RuntimeError):
    """Base class for everything this module raises."""


class ScriptParseError(SceneError):
    """A pasted script could not be parsed into any cue lines."""


class SceneParseError(SceneError):
    """A VLM reply could not be parsed into a JSON object."""


class SceneValidationError(SceneError):
    """A script dict violates the schema. `errors` lists every problem."""

    def __init__(self, errors: Sequence[str]) -> None:
        self.errors = list(errors)
        super().__init__("; ".join(self.errors) or "invalid scene")


class SceneAuthoringError(SceneError):
    """The generator could not produce a valid scene within the retry budget."""


# ---------------------------------------------------------------------------
# Parsing a pasted script
# ---------------------------------------------------------------------------


def _clean_line_text(text: str) -> str:
    """Strip stage directions and collapse whitespace so only spoken words
    remain (what the user is meant to say / the partner voices)."""
    stripped = _DIRECTION_RE.sub(" ", text or "")
    return re.sub(r"\s+", " ", stripped).strip()


def parse_script(text: str, *, title: Optional[str] = None) -> Dict[str, Any]:
    """Parse a pasted "NAME: line" script into a normalized scene dict. Wrapped
    continuation lines (no "NAME:" prefix) append to the previous cue; stage
    directions are stripped; blank lines separate. Raises `ScriptParseError`
    when no cue line is found."""
    if not (text or "").strip():
        raise ScriptParseError("the pasted script was empty")
    if len(text) > config.ACTING_SCRIPT_MAX_CHARS:
        raise ScriptParseError(
            f"the script is too long ({len(text)} chars; max "
            f"{config.ACTING_SCRIPT_MAX_CHARS})"
        )

    lines: List[Dict[str, Any]] = []
    for raw in text.splitlines():
        match = _LINE_RE.match(raw)
        if match:
            character = re.sub(r"\s+", " ", match.group(1)).strip()
            spoken = _clean_line_text(match.group(2))
            if spoken:
                lines.append({"character": character, "text": spoken})
        elif lines and raw.strip():
            # A wrapped continuation of the previous cue line.
            extra = _clean_line_text(raw)
            if extra:
                lines[-1]["text"] = f"{lines[-1]['text']} {extra}".strip()

    if not lines:
        raise ScriptParseError(
            "no cue lines found -- format each line as 'CHARACTER: their line' "
            "(one line per cue)"
        )
    if len(lines) > config.ACTING_SCRIPT_MAX_LINES:
        raise ScriptParseError(
            f"too many lines ({len(lines)}; max {config.ACTING_SCRIPT_MAX_LINES})"
        )

    script = {
        "title": (title or "").strip() or "Pasted scene",
        "source": "pasted",
        "characters": _character_order(lines),
        "lines": lines,
    }
    errors = validate_script(script)
    if errors:
        raise SceneValidationError(errors)
    return normalize_script(script)


def _character_order(lines: Sequence[Dict[str, Any]]) -> List[str]:
    """Characters in order of first appearance (case-insensitive de-dupe, first
    surface form kept)."""
    seen: Dict[str, str] = {}
    for line in lines:
        name = str(line.get("character", "")).strip()
        key = name.casefold()
        if key and key not in seen:
            seen[key] = name
    return list(seen.values())


# ---------------------------------------------------------------------------
# Schema validation + normalization
# ---------------------------------------------------------------------------


def validate_script(script: Any) -> List[str]:
    """Return human-readable schema errors for `script` (empty == valid). Used
    as both the test oracle and the VLM retry reprompt."""
    errors: List[str] = []
    if not isinstance(script, dict):
        return ["script: must be a JSON object"]

    characters = script.get("characters")
    if not isinstance(characters, list) or not characters:
        errors.append("characters: must be a non-empty array of names")
        characters = characters if isinstance(characters, list) else []
    char_set = {str(c).strip().casefold() for c in characters if str(c).strip()}
    if 0 < len(characters) < 2:
        errors.append("characters: a scene needs at least 2 characters")
    if len(characters) > config.ACTING_SCRIPT_MAX_CHARACTERS:
        errors.append(
            f"characters: too many ({len(characters)}; max "
            f"{config.ACTING_SCRIPT_MAX_CHARACTERS})"
        )

    lines = script.get("lines")
    if not isinstance(lines, list) or not lines:
        errors.append("lines: must be a non-empty array of cue lines")
        return errors
    for i, line in enumerate(lines):
        path = f"lines[{i}]"
        if not isinstance(line, dict):
            errors.append(f"{path}: must be an object")
            continue
        character = str(line.get("character", "")).strip()
        text = str(line.get("text", "")).strip()
        if not character:
            errors.append(f"{path}.character: must be a non-empty string")
        elif char_set and character.casefold() not in char_set:
            errors.append(
                f"{path}.character: '{character}' is not one of the declared characters"
            )
        if not text:
            errors.append(f"{path}.text: must be a non-empty spoken line")
    return errors


def normalize_script(script: Dict[str, Any], *, title: Optional[str] = None) -> Dict[str, Any]:
    """Return a copy of `script` with a schema version, an id, a title, a
    reconciled character roster, and re-indexed lines."""
    out = json.loads(json.dumps(script))  # deep copy, plain JSON only
    out.setdefault("schema_version", SCHEMA_VERSION)
    out["id"] = out.get("id") or f"scene-{uuid.uuid4().hex[:10]}"
    out["title"] = (title or out.get("title") or "").strip() or "Scene"
    out.setdefault("source", "generated")

    lines = out.get("lines") or []
    for i, line in enumerate(lines):
        line["index"] = i
        line["character"] = str(line.get("character", "")).strip()
        line["text"] = str(line.get("text", "")).strip()
    out["lines"] = lines
    # Reconcile the roster to exactly the characters that actually speak, in
    # first-appearance order (a generated roster may over/under-list).
    out["characters"] = _character_order(lines) or list(out.get("characters") or [])
    return out


def scene_summary(script: Dict[str, Any]) -> Dict[str, Any]:
    lines = script.get("lines") or []
    return {
        "id": script.get("id"),
        "title": script.get("title"),
        "source": script.get("source"),
        "characters": list(script.get("characters") or []),
        "line_count": len(lines),
    }


def script_to_json(script: Dict[str, Any]) -> str:
    return json.dumps(script, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# The scene generator (VLM) -- mock / real split, chosen by component_mode("vlm")
# ---------------------------------------------------------------------------


@dataclass
class SceneSpec:
    """The inputs to VLM scene generation."""

    premise: str
    user_character: str = "ME"
    other_character: str = "PARTNER"
    n_lines: int = config.ACTING_GEN_DEFAULT_LINES
    language: str = config.ACTING_DEFAULT_LANGUAGE

    def normalized(self) -> "SceneSpec":
        premise = (self.premise or "").strip() or "a tense conversation between two people"
        user = (self.user_character or "ME").strip().upper()[:24] or "ME"
        other = (self.other_character or "PARTNER").strip().upper()[:24] or "PARTNER"
        if other.casefold() == user.casefold():
            other = "PARTNER" if user != "PARTNER" else "SCENE PARTNER"
        n = max(config.ACTING_GEN_MIN_LINES, min(config.ACTING_GEN_MAX_LINES, int(self.n_lines)))
        lang = self.language if self.language in config.ACTING_LANGUAGES else config.ACTING_DEFAULT_LANGUAGE
        return SceneSpec(premise=premise, user_character=user, other_character=other,
                         n_lines=n, language=lang)


def build_authoring_messages(spec: SceneSpec, *, previous_errors: Optional[Sequence[str]] = None) -> List[dict]:
    """The chat messages that ask the VLM to author the scene as STRICT JSON. On
    a retry, `previous_errors` is injected so the model corrects what failed."""
    lang_name = config.ACTING_LANGUAGES.get(spec.language, "English")
    user = (
        f"Write a short two-hander scene in {lang_name} for two characters named "
        f"{spec.other_character} and {spec.user_character}. Premise: {spec.premise}.\n\n"
        f"Write about {spec.n_lines} lines of dialogue, alternating between the two "
        f"characters and starting with {spec.other_character}. Keep each line short "
        f"and performable, with a clear emotional arc.\n\n"
        'Return STRICT JSON only, shaped exactly like:\n'
        '{"title":"<scene title>","characters":["' + spec.other_character + '","'
        + spec.user_character + '"],"lines":[{"character":"' + spec.other_character
        + '","text":"<line>"},{"character":"' + spec.user_character + '","text":"<line>"}]}'
    )
    if previous_errors:
        joined = "\n".join(f"- {e}" for e in previous_errors)
        user += (
            "\n\nYour previous reply did NOT satisfy the schema. Fix every one of "
            "these problems and return corrected STRICT JSON only:\n" + joined
        )
    return [
        vlm.make_text_message("system", config.ACTING_SCENE_SYSTEM_PROMPT),
        vlm.make_text_message("user", user),
    ]


def parse_scene_json(text: str) -> Dict[str, Any]:
    """Extract a JSON object from a (possibly fenced or chatty) VLM reply."""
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
    raise SceneParseError(
        "could not find a JSON object in the model reply (the model must return "
        "strict JSON, not prose)"
    )


class VLMSceneAuthor:
    """The REAL author: prompt the VLM, parse, validate, auto-retry on a schema
    violation with the error in the reprompt. Pure Python over the frozen
    `vlm.ChatClient`, so pytest exercises it (including the malformed-then-valid
    retry path) with a stub client."""

    backend = "real"

    def __init__(self, client: Optional["vlm.ChatClient"] = None, *, max_retries: Optional[int] = None) -> None:
        self._client = client
        self._max_retries = config.ACTING_AUTHOR_MAX_RETRIES if max_retries is None else int(max_retries)

    def _resolve_client(self) -> "vlm.ChatClient":
        return self._client if self._client is not None else vlm.get_client()

    async def author(self, spec: SceneSpec) -> Dict[str, Any]:
        spec = spec.normalized()
        client = self._resolve_client()
        errors: List[str] = []
        for attempt in range(self._max_retries + 1):
            messages = build_authoring_messages(spec, previous_errors=errors if attempt else None)
            reply = await client.chat(messages, max_tokens=2048, temperature=0.6)
            try:
                raw = parse_scene_json(reply)
            except SceneParseError as exc:
                errors = [str(exc)]
                log.warning("scene authoring attempt %d: unparseable reply (%s) -- retrying", attempt + 1, exc)
                continue
            errors = validate_script(raw)
            if not errors:
                log.info("scene authored for '%s' on attempt %d", spec.premise[:48], attempt + 1)
                return normalize_script(raw)
            log.warning(
                "scene authoring attempt %d: %d schema error(s) -- retrying with the errors in the reprompt",
                attempt + 1, len(errors),
            )
        raise SceneAuthoringError(
            f"could not author a valid scene after {self._max_retries + 1} attempt(s): "
            + "; ".join(errors)
        )


class MockSceneAuthor:
    """The sandbox default (`component_mode('vlm') == 'mock'`): deterministically
    builds a coherent two-hander from the premise so the whole downstream
    run-through runs end to end without the real VLM. Only authoring QUALITY is a
    Phase-8 ledger row."""

    backend = "mock"

    async def author(self, spec: SceneSpec) -> Dict[str, Any]:
        spec = spec.normalized()
        topic = spec.premise.strip().rstrip(".")
        other, me = spec.other_character, spec.user_character
        # A small pool of alternating beats woven around the premise. Lines are
        # attributed alternately starting with `other` (so the user has a cue to
        # react to first).
        beats = [
            (other, f"We need to talk about {topic}."),
            (me, f"I know. I have been thinking about {topic} too."),
            (other, "Then why did you not say anything sooner?"),
            (me, "Because I was afraid of how you would take it."),
            (other, "You do not get to decide that for me."),
            (me, "You are right. I should have trusted you."),
            (other, "So what happens now?"),
            (me, "Now we face it together, whatever it takes."),
            (other, "I want to believe you. I really do."),
            (me, "Then let me prove it, one day at a time."),
            (other, "That is all I ever asked for."),
            (me, "Then it is a promise."),
            (other, "Do not make a promise you cannot keep."),
            (me, "This one I will keep."),
            (other, "Good. Because I am not going anywhere."),
            (me, "Neither am I."),
            (other, "Then we start now."),
            (me, "We start now."),
            (other, "Together."),
            (me, "Together."),
        ]
        lines = [{"character": c, "text": t} for c, t in beats[: spec.n_lines]]
        script = {
            "title": f"Scene: {topic[:48]}",
            "source": "generated",
            "characters": [other, me],
            "lines": lines,
        }
        return normalize_script(script)


def get_author(client: Optional["vlm.ChatClient"] = None) -> Any:
    """The mock or real author per `component_mode('vlm')` (client override for
    tests)."""
    if config.component_mode("vlm") == "real":
        return VLMSceneAuthor(client)
    return MockSceneAuthor()


# ---------------------------------------------------------------------------
# Fuzzy-match advance (tolerate paraphrase) -- pure, runs for real
# ---------------------------------------------------------------------------


def _normalize(text: str) -> str:
    norm = unicodedata.normalize("NFD", (text or "").casefold())
    norm = "".join(ch for ch in norm if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", norm)


def _tokens(text: str) -> List[str]:
    return _WORD_RE.findall(_normalize(text))


@dataclass
class MatchResult:
    """The result of comparing what the user SAID to the EXPECTED line."""

    matched: bool
    ratio: float          # blended 0..1 similarity (the advance decision uses this)
    seq_ratio: float      # difflib ordered-token ratio
    coverage: float       # fraction of expected tokens present in what was said
    expected: str
    said: str

    def to_public(self) -> Dict[str, Any]:
        return {
            "matched": self.matched,
            "ratio": round(self.ratio, 3),
            "seq_ratio": round(self.seq_ratio, 3),
            "coverage": round(self.coverage, 3),
            "expected": self.expected,
            "said": self.said,
        }


def fuzzy_match(expected: str, said: str, *, threshold: Optional[float] = None) -> MatchResult:
    """Compare `said` to `expected` with a paraphrase-tolerant, order-insensitive
    similarity: the blend of difflib's ordered-token ratio and the fraction of
    the EXPECTED line's tokens that appear in what was said. Matches (advances)
    when the blend reaches `threshold` (default `config.ACTING_ADVANCE_MIN_RATIO`).
    Pure + deterministic -- the tests drive it with a faithful line, a close
    paraphrase, and a wrong line."""
    thresh = config.ACTING_ADVANCE_MIN_RATIO if threshold is None else float(threshold)
    exp_tokens = _tokens(expected)
    said_tokens = _tokens(said)
    if not exp_tokens:
        # Nothing to match against -- treat any non-empty reply as advancing.
        matched = bool(said_tokens)
        return MatchResult(matched, 1.0 if matched else 0.0, 0.0, 0.0, expected, said)

    seq_ratio = difflib.SequenceMatcher(a=exp_tokens, b=said_tokens, autojunk=False).ratio()
    said_set = set(said_tokens)
    covered = sum(1 for tok in exp_tokens if tok in said_set)
    coverage = covered / len(exp_tokens)
    ratio = 0.4 * seq_ratio + 0.6 * coverage
    return MatchResult(
        matched=ratio >= thresh,
        ratio=ratio,
        seq_ratio=seq_ratio,
        coverage=coverage,
        expected=expected,
        said=said,
    )
