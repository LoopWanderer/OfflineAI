"""longform.py -- the Novel Writer + long-book pipeline (Task 1.6).

`01_PROJECT_DESIGN.md` §3.2 "Novel Writer", §3.3 "Long-book method", and the
`02_DEVELOPMENT_PLAN.md` risk-register row "7B brain vs 14B text depth"
(a 7B brain is weaker on the deepest reasoning, so the 200-300 page book
pipeline has to be VALIDATED on a short book before it is trusted). This is the
novel ENGINE the `POST /api/text_hub/novel` route (in
`backend/products/text_hub/service.py`) calls into -- the long-form sibling of
`writers.py`'s essay engine, but with the extra machinery a book needs:

1. **A StoryBible** (characters, settings, timeline, style rules, open plot
   threads) generated from the premise and **UPDATED after every chapter**,
   injected into every generation call. `StoryBible` renders to a compact,
   token-budgeted prompt block so it can ride in front of every scene without
   busting the context window.

2. **Hierarchical generation**: premise -> book outline (per-chapter arcs) ->
   per-chapter outline (scene beats) -> scene prose. Each level asks the VLM
   for a compact JSON plan and falls back to a deterministic STRUCTURAL planner
   when the reply cannot be parsed (the sandbox mock emits no JSON) -- not a
   fake pass, a real template planner that threads ONE named cast through every
   chapter, advances a per-chapter timeline, and opens plot threads early and
   resolves them by the finale, so the sandbox validation reads *structurally*
   consistent (names / timeline / threads resolve). Only the PROSE quality
   needs the real Qwen2.5-VL (Phase 8).

3. **Notes on every finished chapter** (`record_chapter`, KI-187): the model reads
   the chapter it wrote and notes what happened, the facts later chapters must keep
   and the plot questions the text answered. The rolling summaries, the StoryBible's
   update and the consistency check are made from these notes, not from the plan: a
   question counts as answered only when the text answers it. Chapter N's prompt
   carries the summaries of chapters 1..N-1, and each scene the end of the scene
   before it, so later chapters stay coherent without re-sending the whole draft. In a long book the older chapters shrink to one line each,
   the oldest of them in the StoryBible's synopsis; none drops out (KI-012).

4. **Retrieval of facts**: the facts noted after each chapter are indexed in a
   **session-local FAISS index** -- the KB embedding utilities
   (`retrieve.Retriever` + `build_embedder`), but a SEPARATE index that is NEVER
   the shared Knowledge Base. Each scene gets the earlier facts closest to it.
   (It used to get earlier passages as they stood, and copied them, KI-187.)
   A scene that still repeats earlier sentences is written once more
   (`prose.write_anew`).

5. A **checkpointed async job**: chapters are written incrementally (the job's
   public result is republished after every chapter, so a poll mid-run can read
   and download the draft-so-far), progress shows chapter/scene, and the job
   survives within the server session but is wiped on exit like everything else
   -- the UI warns the user to download the draft.

6. **Token budgeting**: every generation call's estimated prompt+output tokens
   are computed, LOGGED, and checked against `VLM_CTX_SIZE`; each injected
   block (bible / summaries / previous-chapter tail / retrieved passages) is
   packed to its own token budget so the assembled prompt never overflows. The
   per-call budget records ride out on the result (`token_log`) so "token logs
   show no context overflows" is an assertable sandbox fact.

Sandbox note (`dev_phases/01_SANDBOX_WORKFLOW.md` §2): the hierarchical
planning, the StoryBible generate/update/merge, the rolling summaries, the
session-local FAISS retrieval (real faiss-cpu + the mock/real embedder), the
assembly, and the token budgeting are ALL pure Python over the established
`vlm.ChatClient` + `retrieve.Retriever` interfaces, so they run FOR REAL here against `vlm.MockVLMClient` and the mock
embedder. Only the generated *prose quality*, real semantic retrieval, real
tokenizer counts, and real per-chapter wall-clock need the GPU and are deferred
to Phase 8 (`docs/DEFERRED_VERIFICATION.md`).

The Novel Writer does NOT ground on the shared Knowledge Base (owner decision,
2026-12-08: only the Chatbot and the Essay Writer may, behind a toggle). The
premise and every scene used to be grounded on it for worldbuilding facts; that
was removed. The session-local DRAFT index above is unrelated and stays.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from pydantic import BaseModel

from backend import config, vlm
from backend.knowledge_base.retrieve import Chunk, Retriever, build_embedder
from backend.products.text_hub import prose, text_checks

log = logging.getLogger("offline_ai.text_hub.longform")


# ===========================================================================
# Token estimation + per-call context budgeting
# ===========================================================================
# "Keep every generation call within the VLM's context budget -- compute and
# log token usage per call" (Task 1.6). We reuse the dependency-free char/4
# estimator used across the codebase (session / translate / essay / KB). It is
# monotonic and roughly right; the EXACT real-tokenizer count is a Phase-8 row,
# but the budgeting arithmetic and the overflow guard are real here.


def estimate_tokens(text: str) -> int:
    """Rough, dependency-free token estimate: ceil(chars / chars-per-token)."""
    if not text:
        return 0
    return int(math.ceil(len(text) / max(1, config.KB_CHARS_PER_TOKEN)))


def tokens_to_chars(tokens: int) -> int:
    """The character budget for a token budget (the inverse of the estimate)."""
    return max(0, int(tokens)) * max(1, config.KB_CHARS_PER_TOKEN)


def messages_text(messages: Sequence[dict]) -> str:
    """Flatten every text part of a message list (system + user, plain-string
    and multimodal list content) -- what the token estimate is computed over."""
    parts: List[str] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    parts.append(part.get("text", ""))
    return "\n".join(parts)


class ContextBudgetError(RuntimeError):
    """A generation call's assembled prompt + requested output would exceed the
    VLM context window. Raised BEFORE the call so a would-be overflow is a clean
    failure, never a silently truncated prompt. By construction (every injected
    block is packed to its own budget, all well under the window) this never
    fires in normal operation -- it is the defensive backstop that makes "no
    context overflows" a guarantee, not a hope."""


@dataclass
class CallBudget:
    """One generation call's token accounting -- what gets logged and rides out
    on the result's `token_log` so the "no overflows" check is assertable."""

    label: str
    prompt_tokens: int
    max_output_tokens: int
    window: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.max_output_tokens

    @property
    def headroom(self) -> int:
        return self.window - self.total_tokens

    @property
    def overflow(self) -> bool:
        return self.total_tokens > self.window

    def to_public(self) -> dict:
        return {
            "label": self.label,
            "prompt_tokens": self.prompt_tokens,
            "max_output_tokens": self.max_output_tokens,
            "total_tokens": self.total_tokens,
            "window": self.window,
            "headroom": self.headroom,
            "overflow": self.overflow,
        }


class TokenAccountant:
    """Records + logs a `CallBudget` for every VLM call in a novel run and, as a
    defensive guard, refuses a call whose prompt+output would overflow the
    window (`ContextBudgetError`). `window` defaults to `VLM_CTX_SIZE`."""

    def __init__(self, window: Optional[int] = None) -> None:
        self.window = int(window if window is not None else config.VLM_CTX_SIZE)
        self.calls: List[CallBudget] = []

    def account(
        self, label: str, messages: Sequence[dict], max_output_tokens: int
    ) -> CallBudget:
        prompt_tokens = estimate_tokens(messages_text(messages))
        budget = CallBudget(
            label=label,
            prompt_tokens=prompt_tokens,
            max_output_tokens=int(max_output_tokens),
            window=self.window,
        )
        self.calls.append(budget)
        log.info(
            "novel token budget: %-22s prompt~%5d + out<=%5d = %5d / %5d "
            "(headroom %5d)%s",
            label, budget.prompt_tokens, budget.max_output_tokens,
            budget.total_tokens, budget.window, budget.headroom,
            "  !! OVERFLOW" if budget.overflow else "",
        )
        if budget.overflow:
            raise ContextBudgetError(
                f"generation call '{label}' would use ~{budget.total_tokens} "
                f"tokens (prompt ~{budget.prompt_tokens} + output "
                f"<= {budget.max_output_tokens}) but the VLM context window is "
                f"{budget.window}. A long-book block was not packed to budget."
            )
        return budget

    # -- summary -------------------------------------------------------------

    @property
    def peak_total(self) -> int:
        return max((c.total_tokens for c in self.calls), default=0)

    @property
    def overflow_count(self) -> int:
        return sum(1 for c in self.calls if c.overflow)

    def summary(self) -> dict:
        return {
            "calls": len(self.calls),
            "window": self.window,
            "peak_total_tokens": self.peak_total,
            "min_headroom": min((c.headroom for c in self.calls), default=self.window),
            "overflows": self.overflow_count,
        }


# ===========================================================================
# The normalized request spec
# ===========================================================================


class NovelSpecError(ValueError):
    """A novel request that cannot proceed (e.g. an empty premise)."""


def clamp_chapters(value: Optional[int]) -> int:
    """The requested chapter count, defaulted and clamped."""
    if value is None:
        return config.NOVEL_DEFAULT_CHAPTERS
    try:
        n = int(value)
    except (TypeError, ValueError):
        return config.NOVEL_DEFAULT_CHAPTERS
    return max(config.NOVEL_MIN_CHAPTERS, min(config.NOVEL_MAX_CHAPTERS, n))


def clamp_words_per_chapter(value: Optional[int]) -> int:
    """The requested per-chapter length (words), defaulted and clamped."""
    if value is None:
        return config.NOVEL_DEFAULT_WORDS_PER_CHAPTER
    try:
        n = int(value)
    except (TypeError, ValueError):
        return config.NOVEL_DEFAULT_WORDS_PER_CHAPTER
    return max(
        config.NOVEL_MIN_WORDS_PER_CHAPTER,
        min(config.NOVEL_MAX_WORDS_PER_CHAPTER, n),
    )


@dataclass
class NovelSpec:
    """A validated, normalized novel request -- what the pipeline works from."""

    premise: str
    genre: Optional[str]
    target_chapters: int
    words_per_chapter: int
    style_notes: Optional[str] = None

    @classmethod
    def build(
        cls,
        *,
        premise: str,
        genre: Optional[str] = None,
        target_chapters: Optional[int] = None,
        words_per_chapter: Optional[int] = None,
        style_notes: Optional[str] = None,
    ) -> "NovelSpec":
        clean_premise = (premise or "").strip()
        if not clean_premise:
            raise NovelSpecError("premise must not be empty")
        return cls(
            premise=clean_premise,
            genre=(genre or "").strip() or None,
            target_chapters=clamp_chapters(target_chapters),
            words_per_chapter=clamp_words_per_chapter(words_per_chapter),
            style_notes=(style_notes or "").strip() or None,
        )

    @property
    def genre_display(self) -> str:
        return self.genre or "literary"

    @property
    def target_words(self) -> int:
        return self.target_chapters * self.words_per_chapter


def plan_scene_count(words_per_chapter: int) -> int:
    """How many scenes to plan for a chapter of `words_per_chapter` words,
    clamped so a short chapter is not a single stub and a long one is not
    dozens of thin scenes. Drives the deterministic fallback chapter outline; a
    parseable model outline uses its own scene count."""
    raw = round(words_per_chapter / max(1, config.NOVEL_WORDS_PER_SCENE))
    return max(
        config.NOVEL_MIN_SCENES_PER_CHAPTER,
        min(config.NOVEL_MAX_SCENES_PER_CHAPTER, int(raw)),
    )


def words_per_scene(words_per_chapter: int, n_scenes: int) -> int:
    return max(50, int(round(words_per_chapter / max(1, n_scenes))))


def scene_max_output_tokens(per_scene_words: int) -> int:
    scaled = int(math.ceil(per_scene_words * config.NOVEL_SCENE_WORDS_TO_TOKENS))
    return max(
        config.NOVEL_SCENE_MIN_OUTPUT_TOKENS,
        min(config.NOVEL_SCENE_MAX_OUTPUT_TOKENS, scaled),
    )


def count_words(text: str) -> int:
    return len(text.split()) if text else 0


# ===========================================================================
# Packing lists into a budget
# ===========================================================================

_MIN_ITEM_CHARS = 24  # shorter than this, a list item says nothing


def _clip(text: str, width: int) -> str:
    return text if len(text) <= width else text[:max(0, width - 1)].rstrip() + "…"


def _clip_items(items: Sequence[str], chars: int) -> List[str]:
    """`items`, one per line, in at most `chars` characters. The longest ones are
    shortened first, all to the same width, so every item keeps its beginning.
    When even that is not enough the last ones go, and a line says how many."""
    def room_for(width: int, count: int) -> bool:
        return sum(min(len(item), width) + 1 for item in items[:count]) <= chars - note_chars

    for count in range(len(items), 0, -1):
        left_out = len(items) - count
        note = [f"  …and {left_out} more"] if left_out else []
        note_chars = len(note[0]) + 1 if note else 0
        longest = max(len(item) for item in items[:count])
        if not room_for(min(longest, _MIN_ITEM_CHARS), count):
            continue
        low, high = min(longest, _MIN_ITEM_CHARS), longest
        while low < high:
            middle = (low + high + 1) // 2
            low, high = (middle, high) if room_for(middle, count) else (low, middle - 1)
        return [_clip(item, low) for item in items[:count]] + note
    return []


# ===========================================================================
# The StoryBible -- generated from the premise, UPDATED after every chapter
# ===========================================================================


@dataclass
class Character:
    name: str
    role: str = ""          # protagonist / antagonist / supporting / ...
    description: str = ""    # traits, appearance, motivation
    arc: str = ""            # where they are going

    def to_public(self) -> dict:
        return {"name": self.name, "role": self.role,
                "description": self.description, "arc": self.arc}


@dataclass
class Setting:
    name: str
    description: str = ""

    def to_public(self) -> dict:
        return {"name": self.name, "description": self.description}


@dataclass
class TimelineEvent:
    label: str              # what happened
    chapter: int = 0        # which chapter it occurred in (0 = premise/backstory)

    def to_public(self) -> dict:
        return {"chapter": self.chapter, "label": self.label}


@dataclass
class PlotThread:
    description: str
    answer: str = ""        # how it turns out: planned, then as the text has it
    status: str = "open"    # "open" | "resolved"
    opened_chapter: int = 0
    resolve_by_chapter: int = 0   # the chapter it is SCHEDULED to resolve in
    resolved_chapter: int = 0     # the chapter it was actually resolved in

    @property
    def is_resolved(self) -> bool:
        return self.status == "resolved"

    def to_public(self) -> dict:
        return {
            "description": self.description,
            "answer": self.answer,
            "status": self.status,
            "opened_chapter": self.opened_chapter,
            "resolve_by_chapter": self.resolve_by_chapter,
            "resolved_chapter": self.resolved_chapter,
        }


@dataclass
class StoryBible:
    """The living reference every generation call is grounded on. Generated from
    the premise and UPDATED after every chapter (`update_after_chapter`). Its
    `render()` is the compact, token-budgeted block injected into prompts."""

    title: str
    premise: str
    genre: str
    logline: str
    characters: List[Character] = field(default_factory=list)
    settings: List[Setting] = field(default_factory=list)
    timeline: List[TimelineEvent] = field(default_factory=list)
    style_rules: List[str] = field(default_factory=list)
    threads: List[PlotThread] = field(default_factory=list)
    facts: List[Tuple[int, str]] = field(default_factory=list)  # (chapter, fact), as written
    synopsis: str = ""       # what happened, one line per finished chapter
    model_authored: bool = False
    revision: int = 0        # bumped on every update -- proves "updated after every chapter"

    # -- lookups -------------------------------------------------------------

    def character_names(self) -> List[str]:
        return [c.name for c in self.characters]

    def open_threads(self) -> List[PlotThread]:
        return [t for t in self.threads if not t.is_resolved]

    def resolved_threads(self) -> List[PlotThread]:
        return [t for t in self.threads if t.is_resolved]

    def due_threads(self, chapter: int, last_chapter: int) -> List[PlotThread]:
        """The open questions that chapter `chapter` has to answer: those planned for it,
        those an earlier chapter left open, and at the end of the book all of them."""
        return [t for t in self.open_threads()
                if chapter >= last_chapter or 0 < t.resolve_by_chapter <= chapter]

    # -- the injected prompt block (token-budgeted) --------------------------

    def recaps(self) -> List[str]:
        """The synopsis as one short line per finished chapter, oldest first."""
        return self.synopsis.splitlines()

    def render(self, *, budget_tokens: Optional[int] = None,
               recap_chapters: Optional[int] = None) -> str:
        """A compact, human-readable STORY BIBLE block for the prompt, packed to
        at most `budget_tokens` (default `config.NOVEL_BIBLE_BUDGET_TOKENS`).

        `recap_chapters` is how many chapters, from the first, the synopsis
        section covers: those the rolling summaries have no room for (default:
        all of them).

        Each section has a guaranteed share of the budget, and what a section
        does not need goes to the others. In a long book the long sections are
        shortened line by line, so the open threads, the synopsis and the cast
        always survive (KI-012: the block used to be cut off at its end, where
        the open threads were)."""
        budget = (
            config.NOVEL_BIBLE_BUDGET_TOKENS if budget_tokens is None else int(budget_tokens)
        )
        char_budget = tokens_to_chars(budget)

        def character(c: Character) -> str:
            return (f"  - {c.name}" + (f" ({c.role})" if c.role else "")
                    + (f": {c.description}" if c.description else "")
                    + (f" [arc: {c.arc}]" if c.arc else ""))

        def event(ev: TimelineEvent) -> str:
            return f"  - [{f'ch.{ev.chapter}' if ev.chapter else 'backstory'}] {ev.label}"

        identity = [f"Title: {self.title}", f"Genre: {self.genre}"]
        if self.logline:
            identity.append(f"Logline: {self.logline}")
        # (header, items, guaranteed share), in the order they are printed.
        sections = {
            "identity": ("STORY BIBLE (canon -- keep every detail consistent):", identity, 0.12),
            "characters": ("Characters:", [character(c) for c in self.characters], 0.22),
            "settings": ("Settings:", [
                f"  - {s.name}" + (f": {s.description}" if s.description else "")
                for s in self.settings], 0.04),
            "style": ("Style rules:", [f"  - {rule}" for rule in self.style_rules], 0.04),
            "open": ("Open plot threads (must be tracked, and resolved by the end):", [
                f"  - {t.description} (opened ch.{t.opened_chapter})"
                for t in self.open_threads()], 0.20),
            "resolved": ("Resolved plot threads (do not reopen):", [
                f"  - {t.description} (resolved ch.{t.resolved_chapter}"
                + (f": {t.answer})" if t.answer else ")")
                for t in self.resolved_threads()], 0.0),
            "facts": ("Facts so far (never contradict them; newest first):", [
                f"  - {fact} (ch.{chapter})" for chapter, fact in reversed(self.facts)], 0.0),
            "synopsis": ("What happened in earlier chapters:", [
                f"  - {line}" for line in self.recaps()[:recap_chapters]], 0.38),
            "timeline": ("Timeline so far:", [event(ev) for ev in self.timeline[-6:]], 0.0),
        }

        def size(name: str) -> int:
            header, items, _ = sections[name]
            return len(header) + 1 + sum(len(item) + 1 for item in items) if items else 0

        rooms = {name: min(size(name), int(char_budget * share))
                 for name, (_, _, share) in sections.items()}
        spare = char_budget - sum(rooms.values())
        for name in ("identity", "open", "characters", "synopsis", "facts", "style",
                     "settings", "resolved", "timeline"):
            extra = min(spare, size(name) - rooms[name])
            rooms[name] += extra
            spare -= extra

        lines: List[str] = []
        for name, (header, items, _) in sections.items():
            packed = _clip_items(items, rooms[name] - len(header) - 1) if items else []
            if packed or name == "identity":
                lines += [header, *packed]
        return "\n".join(lines)[:char_budget]

    # -- update after a chapter ---------------------------------------------

    def update_after_chapter(
        self,
        chapter_index: int,
        chapter_plan: "ChapterPlan",
        chapter_outline: "ChapterOutline",
        chapter_summary: str,
        record: Optional["ChapterRecord"] = None,
    ) -> None:
        """Evolve the bible with what chapter `chapter_index` (1-based)
        established: fold in any new named characters / settings the chapter
        introduced, append a timeline event, close the threads that were answered,
        add the facts, and extend the running synopsis by one line.

        With a `record` all of this is what the text says (KI-187). Without one (the
        sandbox, whose text says nothing) it is what the plan says, and the threads
        scheduled for this chapter count as resolved.
        Bumps `revision` so "updated after every chapter" is observable."""
        known = {c.name.lower() for c in self.characters}
        for name in chapter_outline.character_names():
            if name and name.lower() not in known:
                self.characters.append(Character(name=name, role="supporting",
                                                 description="introduced mid-story"))
                known.add(name.lower())
        known_settings = {s.name.lower() for s in self.settings}
        for name in chapter_outline.setting_names():
            if name and name.lower() not in known_settings:
                self.settings.append(Setting(name=name))
                known_settings.add(name.lower())
        if record is None:
            event, recap = chapter_plan.arc, chapter_beats(chapter_outline) or chapter_summary
            answered = {t.description: t.answer for t in self.threads
                        if t.resolve_by_chapter == chapter_index}
        else:
            event, recap = _first_sentence(record.happened), record.happened
            answered = record.answered
            self.facts += [(chapter_index, fact) for fact in record.facts]
        self.timeline.append(TimelineEvent(chapter=chapter_index, label=event))
        for thread in self.open_threads():
            if thread.description in answered:
                thread.status = "resolved"
                thread.resolved_chapter = chapter_index
                thread.answer = answered[thread.description] or thread.answer
        recap = " ".join(recap.split())
        self.synopsis = (f"{self.synopsis}\n" if self.synopsis else "") + \
            f"Ch.{chapter_index}: {recap}"
        self.revision += 1

    # -- public payload ------------------------------------------------------

    def to_public(self) -> dict:
        return {
            "title": self.title,
            "genre": self.genre,
            "logline": self.logline,
            "revision": self.revision,
            "model_authored": self.model_authored,
            "characters": [c.to_public() for c in self.characters],
            "settings": [s.to_public() for s in self.settings],
            "timeline": [e.to_public() for e in self.timeline],
            "style_rules": list(self.style_rules),
            "threads": [t.to_public() for t in self.threads],
            "facts": [{"chapter": chapter, "fact": fact} for chapter, fact in self.facts],
            "open_threads": len(self.open_threads()),
            "resolved_threads": len(self.resolved_threads()),
            "synopsis": self.synopsis,
        }


# ===========================================================================
# Deterministic cast / setting / thread derivation (the fallback planner)
# ===========================================================================
# When the VLM's reply cannot be parsed (the sandbox mock emits no JSON, or a
# real model is chatty), we build a STRUCTURALLY consistent bible from the
# premise. This is a real template planner -- not a fake -- exactly like the
# essay writer's `build_fallback_outline`. It threads ONE stable named cast
# through the whole book so the sandbox validation is genuinely consistent.

# Words that look capitalized but are not character names (sentence starters,
# common nouns) -- filtered when mining names from the premise.
_NAME_STOPWORDS = frozenset({
    "The", "A", "An", "In", "On", "At", "When", "After", "Before", "But", "And",
    "Or", "As", "It", "He", "She", "They", "We", "You", "I", "His", "Her",
    "Their", "This", "That", "There", "Then", "Now", "Once", "One", "Two",
    "For", "From", "With", "Without", "Into", "Onto", "Of", "To", "By", "Up",
    "Down", "Out", "Over", "Under", "Chapter", "Story", "Novel", "Book",
    "While", "Because", "Although", "Though", "Since", "Until", "Where", "What",
    "Who", "Whom", "Which", "How", "Why", "Meanwhile", "However", "Yet", "So",
})
# Titles / honorifics that precede a name rather than being one ("Detective
# Mara Voss" -> "Mara Voss"). Stripped from the front of a mined name run.
_NAME_TITLES = frozenset({
    "Detective", "Doctor", "Dr", "Captain", "Inspector", "Officer", "Sergeant",
    "King", "Queen", "Prince", "Princess", "Lord", "Lady", "Sir", "Dame",
    "Mr", "Mrs", "Ms", "Miss", "Professor", "Prof", "Father", "Mother",
    "Sister", "Brother", "Uncle", "Aunt", "General", "Colonel", "Major",
    "Agent", "Judge", "Mayor", "President", "Master", "Mistress", "Saint",
})
# One name = a run of capitalized words (so "Mara Voss" stays one character).
_NAME_RE = re.compile(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*\b")

# A small deterministic name pool so a premise with too few proper nouns still
# yields a stable, named cast (placeholder names in the sandbox; a real model
# invents premise-appropriate ones). Order is fixed -> deterministic.
_NAME_POOL = [
    "Ada", "Bram", "Cora", "Dane", "Esme", "Finn", "Greta", "Hale",
    "Iris", "Jonah", "Kira", "Lars", "Mira", "Nolan", "Orla", "Pax",
]
_SETTING_POOL = ["the old city", "the harbor district", "the northern road",
                 "the family estate", "the border town"]


def _mine_names(premise: str, limit: int) -> List[str]:
    """Proper-noun-looking name runs from the premise, in first-appearance
    order, minus sentence-starters and leading titles ("Detective Mara Voss" ->
    "Mara Voss"). Deterministic."""
    seen: List[str] = []
    for match in _NAME_RE.finditer(premise):
        tokens = match.group(0).split()
        # Strip a leading title/honorific.
        if len(tokens) > 1 and tokens[0] in _NAME_TITLES:
            tokens = tokens[1:]
        # A single leftover token that is a sentence-starter/common word is not
        # a name; a multi-word run is kept even if its first word is common.
        if len(tokens) == 1 and (tokens[0] in _NAME_STOPWORDS or tokens[0] in _NAME_TITLES):
            continue
        name = " ".join(tokens)
        if name and name not in seen:
            seen.append(name)
        if len(seen) >= limit:
            break
    return seen


def _derive_cast(premise: str, genre: str) -> List[Character]:
    """A protagonist + antagonist + one or two supporting characters. Named from
    the premise where possible, else from the deterministic pool."""
    mined = _mine_names(premise, 4)
    pool = [n for n in _NAME_POOL if n not in mined]
    names: List[str] = []
    for i in range(4):
        if i < len(mined):
            names.append(mined[i])
        else:
            names.append(pool[i - len(mined)] if (i - len(mined)) < len(pool) else f"Character {i+1}")
    roles = [
        ("protagonist", "the point-of-view lead whose choices drive the story",
         "grows from reluctance to resolve"),
        ("antagonist", "the opposing force the protagonist must overcome",
         "escalates the pressure until the climax"),
        ("supporting", "an ally who complicates and aids the protagonist",
         "tested loyalty pays off late"),
        ("supporting", "a foil who reflects the theme",
         "a quiet turn near the end"),
    ]
    cast: List[Character] = []
    for name, (role, desc, arc) in zip(names, roles):
        cast.append(Character(name=name, role=role, description=desc, arc=arc))
    return cast


def _derive_settings(premise: str) -> List[Setting]:
    # Reuse mined proper nouns not used as the leading cast as place candidates
    # is unreliable; a stable primary setting + a secondary keeps it simple and
    # consistent (a real model names premise-specific places).
    return [
        Setting(name=_SETTING_POOL[0], description="the primary setting the story opens in"),
        Setting(name=_SETTING_POOL[1], description="a secondary location the plot moves to"),
    ]


def _derive_style_rules(spec: NovelSpec) -> List[str]:
    rules = [
        f"Genre: {spec.genre_display}. Honor its conventions and tone.",
        "Third-person limited past tense, following the protagonist.",
        "Show through action and concrete sensory detail; avoid summary narration.",
        "Keep character names, relationships, and established facts consistent with the bible.",
    ]
    if spec.style_notes:
        rules.append(f"Author's style notes: {spec.style_notes}")
    return rules


def _derive_threads(premise: str, n_chapters: int, cast: Sequence[Character]) -> List[PlotThread]:
    """A central conflict (resolves in the FINAL chapter) plus one or two
    subplots (resolve earlier), each scheduled so every thread is closed by the
    end -- the property the validation run checks."""
    lead = cast[0].name if cast else "the protagonist"
    foe = cast[1].name if len(cast) > 1 else "the antagonist"
    ally = cast[2].name if len(cast) > 2 else "an ally"
    threads = [
        PlotThread(
            description=f"The central conflict: {lead} versus {foe}, set up by the premise",
            opened_chapter=1,
            resolve_by_chapter=n_chapters,
        ),
    ]
    if n_chapters >= 2:
        threads.append(PlotThread(
            description=f"The bond between {lead} and {ally} is tested",
            opened_chapter=1,
            resolve_by_chapter=max(1, n_chapters - 1),
        ))
    if n_chapters >= 4:
        threads.append(PlotThread(
            description=f"A secret from the premise surfaces and reshapes {lead}'s goal",
            opened_chapter=2,
            resolve_by_chapter=max(2, math.ceil(n_chapters / 2)),
        ))
    return threads


def _title_from_premise(premise: str, genre: str) -> str:
    """A deterministic working title (the sandbox path -- a real model authors a
    real one). Prefer the leading mined NAME (the protagonist), else a few
    salient capitalized words, else a short slice of the premise."""
    names = _mine_names(premise, 1)
    if names:
        return names[0]
    words = re.findall(r"[A-Za-z']+", premise)
    if not words:
        return "Untitled Novel"
    salient: List[str] = []
    for w in words:
        if w[:1].isupper() and w not in _NAME_STOPWORDS and w not in _NAME_TITLES and w not in salient:
            salient.append(w)
    if len(salient) >= 2:
        return " ".join(salient[:3])
    # Fall back to a short evocative slice of the premise.
    return " ".join(words[:5]).title()


def build_fallback_bible(spec: NovelSpec) -> StoryBible:
    """A deterministic StoryBible from the premise (the sandbox path / non-JSON
    real reply). Structurally consistent by construction: a stable named cast,
    a primary setting, style rules from the genre + notes, and scheduled plot
    threads that all resolve by the finale."""
    cast = _derive_cast(spec.premise, spec.genre_display)
    threads = _derive_threads(spec.premise, spec.target_chapters, cast)
    lead = cast[0].name if cast else "the protagonist"
    return StoryBible(
        title=_title_from_premise(spec.premise, spec.genre_display),
        premise=spec.premise,
        genre=spec.genre_display,
        logline=f"A {spec.genre_display} novel following {lead}: {spec.premise}",
        characters=cast,
        settings=_derive_settings(spec.premise),
        timeline=[TimelineEvent(chapter=0, label=f"Backstory / premise: {spec.premise}")],
        style_rules=_derive_style_rules(spec),
        threads=threads,
        synopsis="",
        model_authored=False,
    )


# ===========================================================================
# StoryBible JSON parsing (a real model's structured reply)
# ===========================================================================


def _extract_json_object(text: str) -> Optional[dict]:
    """Pull the first balanced `{...}` object out of `text` and json.load it
    (shared shape with writers.py). None when there is no parseable object --
    the caller then uses the deterministic fallback."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        char = text[i]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1])
                except (json.JSONDecodeError, ValueError):
                    break
    try:
        return json.loads(text[start : text.rfind("}") + 1])
    except (json.JSONDecodeError, ValueError):
        return None


def _as_str(value, default: str = "") -> str:
    return str(value).strip() if value is not None else default


def parse_bible(reply: str, spec: NovelSpec) -> Optional[StoryBible]:
    """Parse a VLM StoryBible reply into a `StoryBible`. Returns None when the
    reply has no usable JSON object or names no characters (the caller then
    falls back). The scheduled thread-resolution chapters are filled in when the
    model omits them, so a model-authored bible still closes every thread by the
    end (the consistency guarantee does not depend on the model volunteering a
    schedule)."""
    obj = _extract_json_object(reply or "")
    if not isinstance(obj, dict):
        return None
    raw_chars = obj.get("characters")
    if not isinstance(raw_chars, list) or not raw_chars:
        return None
    characters: List[Character] = []
    for entry in raw_chars:
        if isinstance(entry, dict):
            name = _as_str(entry.get("name"))
            if not name:
                continue
            characters.append(Character(
                name=name, role=_as_str(entry.get("role")),
                description=_as_str(entry.get("description")),
                arc=_as_str(entry.get("arc")),
            ))
        elif isinstance(entry, str) and entry.strip():
            characters.append(Character(name=entry.strip()))
    if not characters:
        return None

    settings = [
        Setting(name=_as_str(s.get("name") if isinstance(s, dict) else s),
                description=_as_str(s.get("description")) if isinstance(s, dict) else "")
        for s in (obj.get("settings") or [])
        if _as_str(s.get("name") if isinstance(s, dict) else s)
    ]
    style_rules = [
        _as_str(r) for r in (obj.get("style_rules") or []) if _as_str(r)
    ]
    if not style_rules:
        style_rules = _derive_style_rules(spec)

    threads: List[PlotThread] = []
    for i, t in enumerate(obj.get("threads") or obj.get("open_threads") or []):
        desc = _as_str(t.get("description") if isinstance(t, dict) else t)
        if not desc:
            continue
        resolve_by, answer = 0, ""
        if isinstance(t, dict):
            answer = _as_str(t.get("answer"))
            try:
                resolve_by = int(t.get("resolve_by_chapter") or 0)
            except (TypeError, ValueError):
                resolve_by = 0
        threads.append(PlotThread(description=desc, answer=answer, opened_chapter=1,
                                  resolve_by_chapter=resolve_by))
    if not threads:
        threads = _derive_threads(spec.premise, spec.target_chapters, characters)
    # Guarantee every thread has a valid resolution schedule within the book,
    # and that at least one thread closes in the FINAL chapter.
    _schedule_threads(threads, spec.target_chapters)

    return StoryBible(
        title=_as_str(obj.get("title")) or _title_from_premise(spec.premise, spec.genre_display),
        premise=spec.premise,
        genre=_as_str(obj.get("genre")) or spec.genre_display,
        logline=_as_str(obj.get("logline")) or f"A {spec.genre_display} novel: {spec.premise}",
        characters=characters,
        settings=settings or _derive_settings(spec.premise),
        timeline=[TimelineEvent(chapter=0, label=f"Backstory / premise: {spec.premise}")],
        style_rules=style_rules,
        threads=threads,
        synopsis="",
        model_authored=True,
    )


def _schedule_threads(threads: List[PlotThread], n_chapters: int) -> None:
    """Ensure every thread resolves within the book and at least one resolves in
    the final chapter -- so 'threads resolve' holds regardless of what the model
    volunteered."""
    if not threads:
        return
    for i, thread in enumerate(threads):
        if not (1 <= thread.resolve_by_chapter <= n_chapters):
            # Spread unscheduled threads across the back half of the book.
            thread.resolve_by_chapter = max(1, n_chapters - i)
        thread.opened_chapter = thread.opened_chapter or 1
    # The last thread (the central one, by convention) closes at the finale.
    threads[0].resolve_by_chapter = n_chapters


async def generate_story_bible(
    spec: NovelSpec, *, client: vlm.ChatClient, accountant: TokenAccountant,
) -> StoryBible:
    """Draft the StoryBible from the premise: ask the VLM for a compact JSON
    bible, parse it, and fall back to the deterministic structural bible on any
    failure."""
    system = (
        "You are a meticulous story architect. From the premise, build a STORY "
        "BIBLE: the cast, the settings, the style rules, and the open plot "
        "threads that the whole novel must stay consistent with."
    )
    directive = (
        f"Premise: {spec.premise}\n"
        f"Genre: {spec.genre_display}\n"
        f"Planned length: {spec.target_chapters} chapters of about "
        f"{spec.words_per_chapter} words each."
        + (f"\nStyle notes: {spec.style_notes}" if spec.style_notes else "")
        + "\n\nReturn ONLY a single JSON object (no prose before or after):\n"
        '{"title": "<title>", "genre": "<genre>", "logline": "<one sentence>", '
        '"characters": [{"name": "<name>", "role": "protagonist|antagonist|'
        'supporting", "description": "<traits>", "arc": "<where they go>"}], '
        '"settings": [{"name": "<place>", "description": "<what it is>"}], '
        '"style_rules": ["<rule>"], "threads": [{"description": "<open '
        'question/conflict>", "answer": "<how it turns out: the concrete solution, with '
        'names and reasons>", "resolve_by_chapter": <int>}]}'
    )
    bible = await prose.ask_for_json(
        client, _messages(system, directive), parse=lambda reply: parse_bible(reply, spec),
        max_tokens=config.NOVEL_BIBLE_MAX_TOKENS, temperature=0.5,
        label="bible:generate", account=accountant.account,
    ) or build_fallback_bible(spec)
    log.info(
        "novel bible: '%s', %d character(s), %d thread(s), %s",
        bible.title, len(bible.characters), len(bible.threads),
        "model-authored" if bible.model_authored else "fallback template",
    )
    return bible


# ===========================================================================
# Book outline (per-chapter arcs) -- hierarchical level 1
# ===========================================================================


@dataclass
class ChapterPlan:
    number: int             # 1-based
    title: str
    arc: str                # one-line dramatic function of the chapter
    pov: str = ""           # point-of-view character name
    focus_threads: List[str] = field(default_factory=list)
    from_template: bool = False  # the app's standard plan, not the model's own

    def to_public(self) -> dict:
        return {"number": self.number, "title": self.title, "arc": self.arc,
                "pov": self.pov, "focus_threads": list(self.focus_threads)}


# "Chapter 2: The Climb Begins", in the languages of the app: the number is printed anyway.
# Not "Chapter One Hundred": a colon, a full stop or a dash has to follow, or nothing.
_NUMBERED_TITLE_RE = re.compile(
    r"^\s*(?:(?:chapter|kapitel|cap[ií]tulo|chapitre|глава)\s+(?:\d+|[ivxl]+|one|two|three|four|five|six|seven|"
    r"eight|nine|ten|eleven|twelve)\s*(?:[:.\-–—：]+\s*|$)|第\s*[\d一二三四五六七八九十]+\s*章\s*[:：]?\s*)", re.IGNORECASE)


def chapter_title(title: str, number: int) -> str:
    """A chapter's title without its number (KI-189); "Chapter 3" when that is all."""
    return _NUMBERED_TITLE_RE.sub("", title).strip() or f"Chapter {number}"


def chapter_heading(number: int, title: str) -> str:
    """What is printed above a chapter."""
    return f"Chapter {number}" if title in ("", f"Chapter {number}") else f"Chapter {number}: {title}"


@dataclass
class BookOutline:
    chapters: List[ChapterPlan]

    @property
    def template_chapters(self) -> List[int]:
        return [c.number for c in self.chapters if c.from_template]

    @property
    def model_authored(self) -> bool:
        return not self.template_chapters


# Standard dramatic beats scaled across N chapters (setup -> climax ->
# resolution). Used by the deterministic fallback so the book has a real shape.
_ARC_BEATS = [
    "Setup: establish the protagonist, the world, and the ordinary situation.",
    "Inciting incident: the event that disrupts the status quo and sets the goal.",
    "Rising action: the first real obstacle and the cost of pursuing the goal.",
    "Complication: an ally, a setback, and a raised stake.",
    "Midpoint turn: a revelation that reframes the conflict.",
    "Escalation: the antagonist presses; the protagonist's plan strains.",
    "Crisis: the low point where the goal seems lost.",
    "Climax: the decisive confrontation that resolves the central conflict.",
    "Resolution: the aftermath, the new normal, and threads tied off.",
]


def _beat_for(chapter_number: int, n_chapters: int) -> str:
    """Map chapter `chapter_number` (1-based) onto a dramatic beat, stretching
    the standard arc across `n_chapters` so a 5-chapter and a 40-chapter book
    both open on setup and end on resolution."""
    if n_chapters <= 1:
        return _ARC_BEATS[0]
    if chapter_number == 1:
        return _ARC_BEATS[0]
    if chapter_number == n_chapters:
        return _ARC_BEATS[-1]
    if chapter_number == n_chapters - 1:
        return _ARC_BEATS[-2]
    # Middle chapters sample the rising-action beats.
    span = _ARC_BEATS[1:-2]
    idx = int((chapter_number - 2) / max(1, n_chapters - 3) * (len(span) - 1)) if n_chapters > 3 else 0
    return span[max(0, min(len(span) - 1, idx))]


def _fallback_chapter(n: int, spec: NovelSpec, bible: StoryBible) -> ChapterPlan:
    """Chapter `n` of the standard plan: a dramatic beat from the standard arc, a
    rotating POV among the cast, and the threads it should touch -- with the scheduled
    resolutions surfaced so the finale chapters close them."""
    cast = bible.character_names() or ["the protagonist"]
    focus = [t.description for t in bible.threads if t.resolve_by_chapter == n]
    if not focus:
        focus = [t.description for t in bible.threads if not t.is_resolved][:1]
    return ChapterPlan(
        number=n, title=f"Chapter {n}", arc=_beat_for(n, spec.target_chapters),
        pov=cast[(n - 1) % len(cast)], focus_threads=focus, from_template=True,
    )


def build_fallback_outline(spec: NovelSpec, bible: StoryBible) -> BookOutline:
    """The standard plan for the whole book (the sandbox path)."""
    return BookOutline([_fallback_chapter(n, spec, bible)
                        for n in range(1, spec.target_chapters + 1)])


def _chapter_entries(reply: str) -> List[dict]:
    """The chapters in a plan reply, in order. Of a reply that was cut off, every chapter
    before the cut (KI-200: the whole reply used to be thrown away)."""
    obj = _extract_json_object(reply)
    if isinstance(obj, dict) and isinstance(obj.get("chapters"), list):
        found = obj["chapters"]
    else:
        found, decoder = [], json.JSONDecoder()
        at = reply.find("[", max(0, reply.find('"chapters"'))) + 1
        while at > 0:
            at = reply.find("{", at)
            try:
                entry, at = decoder.raw_decode(reply, at) if at >= 0 else (None, -1)
            except ValueError:
                break
            found.append(entry)
    return [e for e in found if isinstance(e, dict)
            and (_as_str(e.get("title")) or _as_str(e.get("arc")) or _as_str(e.get("summary")))]


def _model_chapters(
    reply: str, first: int, last: int, spec: NovelSpec, bible: StoryBible,
) -> List[ChapterPlan]:
    """Chapters `first` to `last` from the model's reply: as many as it gave, in order."""
    entries = _chapter_entries(reply or "")
    # Asked for chapters 13 to 24, a model may start again at 1: keep those asked for.
    numbers = [str(n) for n in range(first, last + 1)]
    asked_for = [e for e in entries if _as_str(e.get("number")) in numbers]
    cast = bible.character_names() or ["the protagonist"]
    plans = []
    for n, entry in zip(range(first, last + 1), asked_for or entries):
        plans.append(ChapterPlan(
            number=n, title=chapter_title(_as_str(entry.get("title")), n),
            arc=(_as_str(entry.get("arc")) or _as_str(entry.get("summary"))
                 or _beat_for(n, spec.target_chapters)),
            pov=_as_str(entry.get("pov")) or cast[(n - 1) % len(cast)],
            focus_threads=[t.description for t in bible.threads if t.resolve_by_chapter == n],
        ))
    return plans


def outline_parts(target_chapters: int) -> int:
    """How many replies the chapter plan of a book takes when all goes well."""
    return math.ceil(target_chapters / max(1, config.NOVEL_OUTLINE_PART_CHAPTERS))


async def generate_book_outline(
    spec: NovelSpec, bible: StoryBible, *, client: vlm.ChatClient,
    accountant: TokenAccountant,
    on_part: Optional[Callable[[int, int], None]] = None,
    is_cancelled: Optional[Callable[[], bool]] = None,
) -> BookOutline:
    """Draft the per-chapter book outline from the premise + bible.

    A long book's plan doesn't fit in one reply (KI-200), so it is asked for in parts of
    `NOVEL_OUTLINE_PART_CHAPTERS`, each with what is planned so far. A part that comes back
    short goes on from where it stopped. Chapters the model still doesn't plan get the
    standard plan, marked `from_template`."""
    system = (
        "You are a novelist planning a book. Break the premise into a chapter "
        "outline whose chapters form a complete dramatic arc from setup to "
        "resolution, and by the final chapter every open plot thread is closed."
    )
    total = spec.target_chapters
    size = max(1, config.NOVEL_OUTLINE_PART_CHAPTERS)
    calls_left = 2 * outline_parts(total) + 4  # some parts short, or asked for twice
    chapters: List[ChapterPlan] = []
    empty_replies = 0
    while len(chapters) < total:
        first = len(chapters) + 1
        last = min(total, first + size - 1)
        if calls_left <= 0:
            chapters += [_fallback_chapter(n, spec, bible) for n in range(first, total + 1)]
            break
        if is_cancelled is not None and is_cancelled():
            raise NovelCancelled()
        if on_part is not None:
            on_part(first, last)
        if total <= size and first == 1:
            ask = f"Plan EXACTLY {total} chapters, each about {spec.words_per_chapter} words."
        else:
            so_far = "\n".join(f"{c.number}. {c.title}: {c.arc[:160]}" for c in chapters)
            ask = (
                f"The book has {total} chapters of about {spec.words_per_chapter} words each. "
                "It is planned in parts."
                + (f"\n\nPlanned so far:\n{so_far}\n\nGo on from there. " if so_far else " ")
                + f"Now plan EXACTLY {last - first + 1} chapters: numbers {first} to {last}. "
                + ("They end the book: resolve the conflict and close every open thread."
                   if last == total else
                   f"The story goes on until chapter {total}, so don't resolve it yet.")
            )
        directive = (
            f"{bible.render()}\n\n{ask} Return ONLY a JSON object:\n"
            '{"chapters": [{"number": <chapter number>, "title": "<title>", "arc": "<one-line '
            'dramatic function of this chapter>", "pov": "<point-of-view character>"}]}'
        )
        messages = [
            vlm.make_text_message("system", system),
            vlm.make_text_message("user", directive),
        ]
        accountant.account(f"book_outline:{first}", messages, config.NOVEL_OUTLINE_MAX_TOKENS)
        calls_left -= 1
        reply = await client.chat(
            messages, max_tokens=config.NOVEL_OUTLINE_MAX_TOKENS, temperature=0.5
        )
        planned = _model_chapters(reply, first, last, spec, bible)
        empty_replies = 0 if planned else empty_replies + 1
        if empty_replies == 2:  # asked twice: the standard plan for this part
            planned = [_fallback_chapter(n, spec, bible) for n in range(first, last + 1)]
            empty_replies = 0
        chapters += planned
    outline = BookOutline(chapters=chapters)
    log.info("novel book outline: %d chapter(s), %d of them from the fallback template",
             total, len(outline.template_chapters))
    return outline


def plan_notes(bible: StoryBible, outline: BookOutline) -> List[str]:
    """What the user should know about the plan: where it isn't the model's own."""
    notes = []
    if not bible.model_authored:
        notes.append("The AI's story bible couldn't be used, so the characters, places and "
                     "plot threads are standard ones.")
    missing = outline.template_chapters
    if len(missing) == len(outline.chapters):
        notes.append("The AI's chapter plan couldn't be used, so the book follows a standard "
                     "plan: setup, complications, climax, resolution.")
    elif missing:
        notes.append(f"The AI didn't plan every chapter. A standard plan was used for "
                     f"{_chapters(missing)}.")
    return notes


def _chapters(numbers: Sequence[int]) -> str:
    """[12, 13, 14, 20] as "chapters 12 to 14, 20"."""
    runs: List[List[int]] = []
    for n in numbers:
        if runs and runs[-1][1] == n - 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    which = ", ".join(str(a) if a == b else f"{a} to {b}" for a, b in runs)
    return f"chapter{'s' if len(numbers) > 1 else ''} {which}"


# ===========================================================================
# Chapter outline (scene beats) -- hierarchical level 2
# ===========================================================================


@dataclass
class Scene:
    number: int             # 1-based within the chapter
    beat: str               # what happens in the scene (goal / conflict / turn)
    setting: str = ""
    characters: List[str] = field(default_factory=list)

    def to_public(self) -> dict:
        return {"number": self.number, "beat": self.beat, "setting": self.setting,
                "characters": list(self.characters)}


@dataclass
class ChapterOutline:
    number: int
    scenes: List[Scene]
    model_authored: bool = False

    def character_names(self) -> List[str]:
        names: List[str] = []
        for scene in self.scenes:
            for name in scene.characters:
                if name and name not in names:
                    names.append(name)
        return names

    def setting_names(self) -> List[str]:
        names: List[str] = []
        for scene in self.scenes:
            if scene.setting and scene.setting not in names:
                names.append(scene.setting)
        return names


def build_fallback_chapter_outline(
    spec: NovelSpec, bible: StoryBible, plan: ChapterPlan, n_scenes: int
) -> ChapterOutline:
    """A deterministic scene breakdown for one chapter (the sandbox path). Each
    scene advances the chapter's arc, names the POV plus one other cast member,
    and stays in a known setting -- so every scene references only the bible's
    canon (the property the validation run checks)."""
    cast = bible.character_names() or ["the protagonist"]
    settings = [s.name for s in bible.settings] or ["the primary setting"]
    scene_functions = [
        "Open on the chapter's situation and the POV's immediate goal.",
        "Introduce the obstacle that complicates the goal.",
        "A confrontation or discovery that turns the scene.",
        "Consequences land; the stakes rise for what comes next.",
        "A quieter beat that deepens a relationship or plants a detail.",
        "Close on a hook that pulls into the next chapter.",
    ]
    scenes: List[Scene] = []
    for s in range(n_scenes):
        pov = plan.pov or cast[0]
        other = cast[(cast.index(pov) + 1) % len(cast)] if pov in cast else (cast[0] if cast else pov)
        fn = scene_functions[s] if s < len(scene_functions) else \
            f"Advance the chapter's arc (beat {s + 1})."
        beat = f"{fn} (Chapter arc: {plan.arc})"
        if plan.focus_threads:
            beat += f" Touch the thread: {plan.focus_threads[0]}."
        scenes.append(Scene(
            number=s + 1,
            beat=beat,
            setting=settings[(plan.number + s) % len(settings)],
            characters=[pov] + ([other] if other != pov else []),
        ))
    return ChapterOutline(number=plan.number, scenes=scenes, model_authored=False)


def parse_chapter_outline(
    reply: str, spec: NovelSpec, bible: StoryBible, plan: ChapterPlan, n_scenes: int
) -> Optional[ChapterOutline]:
    """Parse a VLM chapter-outline reply. None on no usable JSON. Character /
    setting names the model volunteers are kept ONLY when they are in the bible
    canon; anything off-canon is dropped back to the POV + a known setting, so a
    scene can never introduce an unnamed stranger (a consistency guard that does
    not depend on the model behaving)."""
    obj = _extract_json_object(reply or "")
    if not isinstance(obj, dict):
        return None
    raw = obj.get("scenes")
    if not isinstance(raw, list) or not raw:
        return None
    canon = {c.lower(): c for c in bible.character_names()}
    canon_settings = {s.name.lower(): s.name for s in bible.settings}
    default_setting = bible.settings[0].name if bible.settings else "the primary setting"
    scenes: List[Scene] = []
    for i, entry in enumerate(raw):
        if isinstance(entry, dict):
            beat = _as_str(entry.get("beat")) or _as_str(entry.get("summary")) or f"Scene {i + 1}"
            raw_chars = entry.get("characters") or []
            chars = [canon[_as_str(c).lower()] for c in raw_chars if _as_str(c).lower() in canon]
            raw_setting = _as_str(entry.get("setting"))
            setting = canon_settings.get(raw_setting.lower(), default_setting)
        else:
            beat, chars, setting = _as_str(entry) or f"Scene {i + 1}", [], default_setting
        if not chars:
            chars = [plan.pov] if plan.pov else bible.character_names()[:1]
        scenes.append(Scene(number=i + 1, beat=beat, setting=setting, characters=chars))
    if not scenes:
        return None
    return ChapterOutline(number=plan.number, scenes=scenes, model_authored=True)


async def generate_chapter_outline(
    spec: NovelSpec, bible: StoryBible, plan: ChapterPlan,
    prior_summaries: Sequence[str], *, client: vlm.ChatClient,
    accountant: TokenAccountant,
) -> ChapterOutline:
    """Break one chapter into scene beats, given the bible + the book outline's
    arc for this chapter + the rolling summaries of earlier chapters."""
    n_scenes = plan_scene_count(spec.words_per_chapter)
    system = (
        "You are a novelist breaking a chapter into scenes. Each scene advances "
        "the chapter's dramatic function and stays consistent with the story "
        "bible. Only use characters and settings that already exist in the bible."
    )
    due = bible.due_threads(plan.number, spec.target_chapters)
    directive = (
        f"{_story_blocks(bible, prior_summaries)}"
        f"\n\nChapter {plan.number} of {spec.target_chapters} -- dramatic "
        f"function: {plan.arc}\nPoint of view: {plan.pov}\n"
        + (f"By the end of this chapter the reader must know the answer to:\n{_questions(due)}\n" if due else "")
        + f"Plan {n_scenes} scene(s). Each brings something new: don't let anyone find out, or do, "
        f"what they have already found out or done. Return ONLY a JSON object:\n"
        '{"scenes": [{"beat": "<what happens: goal, conflict, turn>", '
        '"setting": "<a bible setting>", "characters": ["<bible names>"]}]}'
    )
    outline = await prose.ask_for_json(
        client, _messages(system, directive),
        parse=lambda reply: parse_chapter_outline(reply, spec, bible, plan, n_scenes),
        max_tokens=config.NOVEL_CHAPTER_OUTLINE_MAX_TOKENS, temperature=0.5,
        label=f"ch{plan.number}:outline", account=accountant.account,
    ) or build_fallback_chapter_outline(spec, bible, plan, n_scenes)
    log.info(
        "novel ch.%d outline: %d scene(s), %s",
        plan.number, len(outline.scenes),
        "model-authored" if outline.model_authored else "fallback template",
    )
    return outline


# ===========================================================================
# Prompt-block helpers (all token-budgeted)
# ===========================================================================

def _messages(system: str, directive: str) -> List[dict]:
    """A plain [system, user] prompt."""
    return [
        vlm.make_text_message("system", system),
        vlm.make_text_message("user", directive),
    ]


def _questions(threads: Sequence[PlotThread]) -> str:
    """Plot questions with their planned answers, for the one who has to write them."""
    return "\n".join(f"- {t.description}" + (f" (the answer: {t.answer})" if t.answer else "") for t in threads)


_RECAP_CHARS = 100  # one line for a chapter that no longer fits in full


def _pack_summaries(
    summaries: Sequence[str], recaps: Sequence[str], *, budget_tokens: int
) -> Tuple[str, int]:
    """The rolling-summary block (chapters 1..N-1) in `budget_tokens`, and how many
    of the oldest chapters it has no room for (the story bible recaps those).

    While everything fits, every chapter is there in full. In a longer book the
    newest chapters keep their full summary in half of the budget, and the ones
    before them get one short line each (from `recaps`) in the other half."""
    if not summaries:
        return "Story so far: (this is the first chapter).", 0
    if len(recaps) != len(summaries):
        recaps = summaries
    header = "Story so far (chapter summaries):"
    room = tokens_to_chars(budget_tokens) - len(header) - 1
    full = [f"- {summary}" for summary in summaries]
    if sum(len(line) + 1 for line in full) <= room:
        return "\n".join([header, *full]), 0

    note = "- …(chapters 1-{}: see the story bible above)"
    room -= len(note) + 4
    lines: List[str] = []
    used = 0
    chapter = len(full)  # the next one to add, counted from 1
    while chapter and (not lines or used + len(full[chapter - 1]) + 1 <= room // 2):
        lines.append(_clip(full[chapter - 1], max(_MIN_ITEM_CHARS, room - 1)))
        used += len(lines[-1]) + 1
        chapter -= 1
    while chapter:
        line = _clip(f"- {recaps[chapter - 1]}", _RECAP_CHARS)
        if used + len(line) + 1 > room:
            break
        lines.append(line)
        used += len(line) + 1
        chapter -= 1
    if chapter:
        lines.append(note.format(chapter))
    return "\n".join([header, *reversed(lines)]), chapter


def _story_blocks(bible: StoryBible, prior_summaries: Sequence[str]) -> str:
    """The story bible and the chapter summaries, each packed to its own budget.
    Between them they mention every finished chapter, however long the book is."""
    summaries, left_to_bible = _pack_summaries(
        prior_summaries, bible.recaps(), budget_tokens=config.NOVEL_SUMMARIES_BUDGET_TOKENS
    )
    rendered = bible.render(budget_tokens=config.NOVEL_BIBLE_BUDGET_TOKENS,
                            recap_chapters=left_to_bible)
    return f"{rendered}\n\n{summaries}"


def _prev_tail_block(previous_text: str, *, budget_tokens: int, what: str = "previous chapter") -> str:
    """The full text of the ENDING of what comes just before (§3.3): the scene before
    in the same chapter, or the previous chapter. Capped to both a word count
    (`config.NOVEL_PREV_TAIL_WORDS`) and `budget_tokens`."""
    if not previous_text:
        return ""
    words = previous_text.split()
    tail_words = words[-config.NOVEL_PREV_TAIL_WORDS:]
    tail = " ".join(tail_words)
    char_budget = tokens_to_chars(budget_tokens)
    if len(tail) > char_budget:
        tail = "…" + tail[-char_budget:]
    return f"The {what} ended:\n…{tail}"


def _retrieval_block(passages: Sequence[dict], *, budget_tokens: int) -> str:
    """A continuity block of the EARLIER facts closest to this scene, retrieved
    from the session-local index, packed to `budget_tokens`. Empty string when
    nothing was retrieved (the opening chapter)."""
    if not passages:
        return ""
    char_budget = tokens_to_chars(budget_tokens)
    lines: List[str] = []
    used = 0
    for hit in passages:
        text = (hit.get("chunk_text") or "").strip()
        if not text:
            continue
        meta = hit.get("metadata") or {}
        where = meta.get("locator") or ""
        remaining = char_budget - used
        if lines and remaining <= 0:
            break
        if len(text) > remaining > 0:
            text = text[:remaining].rstrip() + "…"
        used += len(text)
        lines.append(f"- {where + ': ' if where else ''}{text}")
    if not lines:
        return ""
    return "From your notes on earlier chapters (keep these facts):\n" + "\n".join(lines)


# ===========================================================================
# Scene prose generation -- hierarchical level 3
# ===========================================================================

_LEADING_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+.*(?:\n|$)")
_QUOTE_PAIRS = [('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’")]


def _clean_scene_text(text: str) -> str:
    """Tidy a scene reply: drop a leading markdown heading and one layer of
    wrapping quotes. The 'prose only' contract is enforced by the prompt; this
    only undoes the two most common slips (mirrors writers._clean_section_text)."""
    cleaned = (text or "").strip()
    cleaned = _LEADING_HEADING_RE.sub("", cleaned, count=1).strip()
    if len(cleaned) >= 2:
        for open_q, close_q in _QUOTE_PAIRS:
            if cleaned[0] == open_q and cleaned[-1] == close_q:
                inner = cleaned[1:-1].strip()
                if inner:
                    cleaned = inner
                break
    return cleaned.strip()


def build_scene_system_prompt(spec: NovelSpec, bible: StoryBible) -> str:
    return (
        f"You are writing a {bible.genre} novel titled \"{bible.title}\". Write "
        f"vivid, immersive scene prose consistent with the story bible. Do NOT "
        f"restate the chapter or scene heading, do NOT add notes about your "
        f"process, and do NOT mention being an AI. Output only the scene's prose."
    )


def build_scene_directive(
    *,
    bible: StoryBible,
    plan: ChapterPlan,
    scene: Scene,
    n_scenes: int,
    prior_summaries: Sequence[str],
    prev_chapter_tail: str,
    retrieved: Sequence[dict],
    per_scene_words: int,
    earlier_scenes: Sequence["GeneratedScene"] = (),
    due: Sequence[PlotThread] = (),
) -> str:
    """Assemble one scene's user-turn directive, folding in the bible, the
    rolling summaries, the end of the scene before (`earlier_scenes` are those of
    this chapter; without one, the previous chapter's ending), and the retrieved
    earlier facts -- EACH packed to its own token budget so the whole prompt stays
    within the context window (see `TokenAccountant`)."""
    story = _story_blocks(bible, prior_summaries)
    parts: List[str] = [story]
    if earlier_scenes:
        done = "\n".join(f"- scene {s.scene}: {_clip(_first_sentence(s.beat), 200)}" for s in earlier_scenes)
        parts.append(f"This chapter so far:\n{done}")
    tail = _prev_tail_block(
        earlier_scenes[-1].text if earlier_scenes else prev_chapter_tail,
        budget_tokens=config.NOVEL_PREV_TAIL_BUDGET_TOKENS,
        what="scene before this one" if earlier_scenes else "previous chapter")
    if tail:
        parts.append(tail)
    retrieval = _retrieval_block([p for p in retrieved if str(p.get("chunk_text", "")).strip() not in story],
                                 budget_tokens=config.NOVEL_RETRIEVAL_BUDGET_TOKENS)
    if retrieval:
        parts.append(retrieval)
    who = ", ".join(scene.characters) if scene.characters else (plan.pov or "the protagonist")
    parts.append(
        f"Now write Chapter {plan.number}, scene {scene.number} of {n_scenes}.\n"
        f"Point of view: {plan.pov}\n"
        f"Setting: {scene.setting}\n"
        f"Characters present: {who}\n"
        f"What happens in this scene: {scene.beat}\n"
        + (f"In this scene the reader learns, plainly and on the page, the answer to:\n{_questions(due)}\n"
           if due else "")
        + ("Go straight on from the ending above: don't tell again what the reader has just read, and "
           "don't open with the weather, the light or the time of day.\n" if tail else "")
        + f"Aim for about {per_scene_words} words of prose. Keep every name and "
        f"established fact consistent with the story bible above. End on something that is done, "
        f"said or seen, not on a look back or ahead."
    )
    return "\n\n".join(p for p in parts if p)


@dataclass
class GeneratedScene:
    chapter: int
    scene: int
    beat: str
    setting: str
    characters: List[str]
    text: str
    retrieved: int = 0      # how many earlier facts were retrieved for continuity


async def generate_scene(
    spec: NovelSpec,
    bible: StoryBible,
    plan: ChapterPlan,
    outline: ChapterOutline,
    scene: Scene,
    *,
    prior_summaries: Sequence[str],
    prev_chapter_tail: str,
    per_scene_words: int,
    draft_index: "DraftIndex",
    client: vlm.ChatClient,
    accountant: TokenAccountant,
    earlier_scenes: Sequence[GeneratedScene] = (),
    due: Sequence[PlotThread] = (),
    known: Set[str] = frozenset(),
) -> GeneratedScene:
    """Write one scene: retrieve the closest earlier facts, assemble the budgeted
    prompt, account for its tokens, call the VLM, and clean the reply. `due`: the
    plot questions this scene has to answer. `known`: the book's sentences so far
    (`text_checks.known_sentences`); a scene that repeats them is written once more."""
    # 1. Retrieve earlier facts for continuity (session-local index).
    retrieved = draft_index.retrieve(
        f"{scene.beat} {' '.join(scene.characters)} {scene.setting}",
        k=config.NOVEL_RETRIEVAL_K,
    )
    system = build_scene_system_prompt(spec, bible)
    directive = build_scene_directive(
        bible=bible, plan=plan, scene=scene, n_scenes=len(outline.scenes),
        prior_summaries=prior_summaries, prev_chapter_tail=prev_chapter_tail,
        retrieved=retrieved, per_scene_words=per_scene_words,
        earlier_scenes=earlier_scenes, due=due,
    )
    text = await prose.write_anew(
        client, _messages(system, directive), earlier=known, clean=_clean_scene_text,
        max_tokens=scene_max_output_tokens(per_scene_words), temperature=0.8,
        label=f"ch{plan.number}/sc{scene.number}:prose", account=accountant.account,
    )
    return GeneratedScene(
        chapter=plan.number, scene=scene.number, beat=scene.beat,
        setting=scene.setting, characters=list(scene.characters), text=text,
        retrieved=len(retrieved),
    )


# ===========================================================================
# Rolling chapter summary (deterministic structural trim)
# ===========================================================================


def _first_sentence(text: str) -> str:
    """`text` up to its first full stop; the one in "Dr. Vale" does not count."""
    end = next(iter(text_checks.sentence_ends(text)), len(text))
    return text[:end].rstrip(".!?…")


def chapter_beats(outline: ChapterOutline) -> str:
    """What happened in a chapter, in a few words: its first scene beats."""
    return "; ".join(_first_sentence(scene.beat) for scene in outline.scenes[:3])


@dataclass
class ChapterRecord:
    """What the model noted on reading a chapter it had written (KI-187)."""

    happened: str                       # in a few sentences, with how it ends
    facts: List[str] = field(default_factory=list)  # what later chapters must keep
    answered: Dict[str, str] = field(default_factory=dict)  # plot question -> its answer


_MOST_FACTS = 8
# "Not answered yet" filed under the answered questions.
_NO_ANSWER_RE = re.compile(
    r"\b(?:not (?:yet )?(?:answered|revealed|resolved|known|clear|stated|explained)|un(?:known|resolved|clear|answered)|"
    r"remains? (?:open|a mystery|to be)|still open|no answer)\b", re.IGNORECASE)


def parse_record(reply: str, open_threads: Sequence[PlotThread]) -> Optional[ChapterRecord]:
    """The notes in the model's reply, or None. A question counts as answered only when
    it is one of `open_threads` and the notes say what the answer is."""
    obj = _extract_json_object(reply or "")
    happened = " ".join(_as_str(obj.get("happened")).split()) if isinstance(obj, dict) else ""
    if not happened:
        return None
    facts = [" ".join(_as_str(f).split()) for f in (obj.get("facts") or []) if isinstance(f, str) and f.strip()]
    answered: Dict[str, str] = {}
    for entry in obj.get("answered") or []:
        if not isinstance(entry, dict):
            continue
        number, answer = _as_str(entry.get("question")), " ".join(_as_str(entry.get("answer")).split())
        if number.isdigit() and 1 <= int(number) <= len(open_threads) and answer and not _NO_ANSWER_RE.search(answer):
            answered[open_threads[int(number) - 1].description] = answer
    return ChapterRecord(happened=happened, facts=facts[:_MOST_FACTS], answered=answered)


async def record_chapter(
    plan: ChapterPlan, chapter_text: str, open_threads: Sequence[PlotThread],
    *, client: vlm.ChatClient, accountant: TokenAccountant,
) -> Optional[ChapterRecord]:
    """Have the model read a finished chapter and note what it says: one call a chapter,
    a second one when the first reply can't be read. None when that can't be read
    either, and in the sandbox, whose chapters say nothing."""
    if vlm.is_canned(client):
        return None
    system = (
        "You keep the notes on a novel while it is being written. Read the chapter and note only what "
        "its text says. Don't guess, and don't add what might come later."
    )
    questions = "\n".join(f"{n}. {t.description}" for n, t in enumerate(open_threads, start=1))
    # Counted in bytes: a Chinese character is three of them and nearly a token of its own.
    raw, room = chapter_text.encode(), tokens_to_chars(accountant.window * 2 // 3)
    if len(raw) > room:  # a very long chapter: its beginning and its end
        chapter_text = (f"{raw[:room // 3].decode(errors='ignore')}\n\n[…]\n\n"
                        f"{raw[-(room * 2 // 3):].decode(errors='ignore')}")
    directive = (
        (f"Questions the book still has to answer:\n{questions}\n\n" if questions else "")
        + f"{chapter_heading(plan.number, plan.title)}\n\n{chapter_text}\n\n---\nReturn ONLY a JSON object:\n"
        '{"happened": "<what happens in this chapter, in order, in 50 to 80 words, with how it ends>", '
        '"facts": ["<a fact later chapters must not contradict: who now knows, has, promised or did what>"], '
        '"answered": [{"question": <number from the list>, "answer": "<the answer as the text gives it>"}]}\n'
        'Put a question under "answered" only if this chapter\'s text gives its answer clearly. A hint, a '
        "suspicion or a plan to find out is no answer. An empty list is fine."
    )
    record = await prose.ask_for_json(
        client, _messages(system, directive), parse=lambda reply: parse_record(reply, open_threads),
        max_tokens=config.NOVEL_CHAPTER_OUTLINE_MAX_TOKENS, temperature=0.2,
        label=f"ch{plan.number}:notes", account=accountant.account,
    )
    if record is None:
        log.warning("novel ch.%d: no usable notes on it; later chapters get its plan instead", plan.number)
    return record


def summarize_chapter(
    plan: ChapterPlan, outline: ChapterOutline, chapter_text: str,
    *, max_words: Optional[int] = None, record: Optional[ChapterRecord] = None,
) -> str:
    """A compact summary of a finished chapter for the rolling context fed to later
    chapters: what happened according to the `record`, or, without one, what the
    chapter's OUTLINE says (its arc + who appeared + the scene beats). Bounded to
    `config.NOVEL_CHAPTER_SUMMARY_WORDS`."""
    limit = config.NOVEL_CHAPTER_SUMMARY_WORDS if max_words is None else int(max_words)
    if record is not None:
        words = f"Ch.{plan.number} ({plan.title}): {record.happened}".split()
        return " ".join(words) if len(words) <= limit else " ".join(words[:limit]) + "…"
    who = ", ".join(outline.character_names()) or plan.pov
    beats = chapter_beats(outline)
    # The plan's line is short here: what happened must fit after it.
    arc = " ".join(plan.arc.split(":")[0].split()[:20])
    summary = f"Ch.{plan.number} ({arc}): featuring {who}. {beats}."
    words = summary.split()
    if len(words) > limit:
        summary = " ".join(words[:limit]) + "…"
    return summary


# ===========================================================================
# The session-local draft FAISS index (SEPARATE from the shared KB)
# ===========================================================================


class DraftIndex:
    """A session-local FAISS index over the notes on the draft-so-far, for
    per-scene continuity retrieval. It REUSES the KB embedding utilities
    (`retrieve.Retriever` + `build_embedder`) but is a **completely separate
    index** -- its own directory under the session temp tree -- so it NEVER
    touches the shared Knowledge Base (`kb_service.get_kb()`), and it is
    securely deleted with the rest of the session on page exit.

    Sandbox note: `Retriever` + faiss-cpu run FOR REAL here; only the embedder's
    semantic quality (mock feature-hash vs real bge-m3) is deferred to Phase 8.
    """

    def __init__(self, retriever: Retriever) -> None:
        self._retriever = retriever
        self._indexed_chapters = 0

    @classmethod
    def session_local(cls, index_dir: Path, *, embedder=None) -> "DraftIndex":
        """Build a draft index rooted at `index_dir` (created if absent). The
        embedder defaults to the KB's configured one (`build_embedder()` --
        mock feature-hash in the sandbox, bge-m3 in real mode) but the FAISS
        index files live under `index_dir`, never in the KB store."""
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        retriever = Retriever(
            index_dir=index_dir,
            faiss_path=index_dir / "draft.faiss",
            meta_path=index_dir / "draft_meta.json",
            embedder=embedder if embedder is not None else build_embedder(),
        )
        return cls(retriever)

    def add_notes(self, chapter: int, notes: Sequence[str]) -> int:
        """Index what is known from a finished chapter, each note on its own, so later
        chapters can retrieve it. Returns how many were added."""
        locator = f"Chapter {chapter}"
        chunks = [Chunk(text=note.strip(), media_type="draft", metadata={"chapter": chapter, "locator": locator})
                  for note in notes if note.strip()]
        if not chunks:
            return 0
        self._indexed_chapters += 1
        return len(self._retriever.add_chunks(f"ch{chapter}", chunks, source_file=locator, media_type="draft"))

    def retrieve(self, query: str, *, k: int) -> List[dict]:
        """Top-`k` notes on earlier chapters most relevant to `query`. Everything
        in the index is EARLIER by construction (a chapter is indexed only after
        it is written), so no self-exclusion is needed."""
        return self._retriever.query(query, k)

    @property
    def indexed_chapters(self) -> int:
        return self._indexed_chapters

    @property
    def chunk_count(self) -> int:
        return self._retriever.chunk_count()


# ===========================================================================
# Assembly -- the finished (or in-progress) novel
# ===========================================================================


@dataclass
class NovelChapter:
    number: int
    title: str
    arc: str
    text: str
    summary: str = ""
    scene_count: int = 0

    @property
    def word_count(self) -> int:
        return count_words(self.text)


@dataclass
class NovelResult:
    """The finished (or checkpoint-in-progress) novel, plus everything needed to
    render, download, and inspect it. `to_public()` is the job payload."""

    spec: NovelSpec
    bible: StoryBible
    chapters: List[NovelChapter]
    accountant: TokenAccountant
    complete: bool = False
    sample: bool = False     # written by the mock model, whose text says nothing
    standard_scenes: List[int] = field(default_factory=list)  # chapters without a scene plan of the model's
    unread: List[int] = field(default_factory=list)  # chapters the model gave no usable notes on

    # -- rendering -----------------------------------------------------------

    @property
    def title(self) -> str:
        return self.bible.title

    @property
    def draft_markdown(self) -> str:
        parts = [f"# {self.title}", "", f"*{self.bible.logline}*"]
        for ch in self.chapters:
            parts.append("")
            parts.append(f"## {chapter_heading(ch.number, ch.title)}")
            parts.append("")
            parts.append(ch.text.rstrip())
        return "\n".join(parts).rstrip() + "\n"

    @property
    def draft_text(self) -> str:
        parts = [self.title, "=" * len(self.title), "", self.bible.logline]
        for ch in self.chapters:
            parts.append("")
            heading = chapter_heading(ch.number, ch.title)
            parts.append(heading)
            parts.append("-" * len(heading))
            parts.append("")
            parts.append(ch.text)
        return "\n".join(parts).rstrip() + "\n"

    @property
    def word_count(self) -> int:
        return sum(ch.word_count for ch in self.chapters)

    @property
    def repeated_share(self) -> float:
        """How much of the book stands in sentences it had used before (KI-187)."""
        return 0.0 if self.sample else text_checks.Repeats("\n\n".join(ch.text for ch in self.chapters), set()).share

    def to_public(self) -> dict:
        return {
            "title": self.title,
            "genre": self.bible.genre,
            "premise": self.spec.premise,
            "complete": self.complete,
            "target_chapters": self.spec.target_chapters,
            "words_per_chapter": self.spec.words_per_chapter,
            "chapter_count": len(self.chapters),
            "word_count": self.word_count,
            "draft_markdown": self.draft_markdown,
            "draft_text": self.draft_text,
            "chapters": [
                {"index": ch.number, "title": ch.title, "arc": ch.arc,
                 "text": ch.text, "word_count": ch.word_count,
                 "scene_count": ch.scene_count}
                for ch in self.chapters
            ],
            "story_bible": self.bible.to_public(),
            "token_log": [c.to_public() for c in self.accountant.calls],
            "token_summary": self.accountant.summary(),
            "consistency": check_consistency(self).to_public(),
            "projection": project_full_length(self.spec, self.accountant).to_public(),
            "download_note": (
                "This draft lives only in the server session and is WIPED when "
                "you leave the page. Download the .md or .txt to keep it."
            ),
        }


# ===========================================================================
# Consistency check (the validation-run gate) + full-length projection
# ===========================================================================


@dataclass
class ConsistencyReport:
    """The structural consistency of a finished draft -- the sandbox-tier gate
    the 5-chapter validation must pass ("names, timeline, threads resolve")."""

    ok: bool
    checks: Dict[str, bool]
    issues: List[str]
    detail: Dict[str, object]

    def to_public(self) -> dict:
        return {"ok": self.ok, "checks": dict(self.checks),
                "issues": list(self.issues), "detail": dict(self.detail)}


def check_consistency(result: NovelResult) -> ConsistencyReport:
    """Verify what a consistent novel must hold, as far as a program can. Checks: a
    named cast exists; the timeline advanced one event per completed chapter in
    order; every plot thread is resolved, the central one included; the bible was
    updated once per chapter; no chapter is empty; the model could note down what
    happens in every chapter; and the text does not repeat itself.

    The threads and the timeline come from the model's notes on the written text
    (`record_chapter`), so "resolved" means that the text gives the answer (KI-187).
    In the sandbox they come from the plan."""
    bible = result.bible
    n_done = len(result.chapters)
    checks: Dict[str, bool] = {}
    issues: List[str] = []

    # 1. A named cast.
    checks["has_named_cast"] = len(bible.characters) >= 1
    if not checks["has_named_cast"]:
        issues.append("story bible has no named characters")

    # 2. Timeline advanced one event per completed chapter, in order. The bible
    # starts with a chapter-0 backstory event, then gains one per chapter.
    chapter_events = [e for e in bible.timeline if e.chapter >= 1]
    checks["timeline_advances"] = len(chapter_events) == n_done
    if not checks["timeline_advances"]:
        issues.append(
            f"timeline has {len(chapter_events)} chapter event(s) for {n_done} "
            f"written chapter(s)"
        )
    in_order = all(
        chapter_events[i].chapter == i + 1 for i in range(len(chapter_events))
    )
    checks["timeline_in_order"] = in_order
    if not in_order:
        issues.append("timeline events are not in chapter order")

    # 3. Threads: on a COMPLETE draft every thread must be resolved, within the
    # book, and the central thread resolves at the finale. On a partial
    # checkpoint we only require that nothing resolved out of range.
    if result.complete:
        unresolved = [t for t in bible.threads if not t.is_resolved]
        checks["threads_resolved"] = not unresolved
        if unresolved:
            issues.append(f"{len(unresolved)} plot thread(s) left unresolved")
        checks["central_thread_resolved"] = bool(bible.threads) and bible.threads[0].is_resolved
        if not checks["central_thread_resolved"]:
            issues.append("the book does not resolve its central plot thread")
    bad_resolution = [
        t for t in bible.threads
        if t.is_resolved and not (1 <= t.resolved_chapter <= n_done)
    ]
    checks["resolutions_in_range"] = not bad_resolution
    if bad_resolution:
        issues.append("a thread resolved outside the written chapter range")

    # 4. The bible was updated once per completed chapter.
    checks["bible_updated_per_chapter"] = bible.revision == n_done
    if not checks["bible_updated_per_chapter"]:
        issues.append(
            f"story bible revision {bible.revision} != {n_done} written chapter(s)"
        )

    # 5. No empty chapter.
    empty = [ch.number for ch in result.chapters if not ch.text.strip()]
    checks["no_empty_chapters"] = not empty
    if empty:
        issues.append(f"chapter(s) with no prose: {empty}")

    # 6. The notes on every chapter could be read: without them, 2 and 3 say nothing.
    checks["chapters_read"] = not result.unread
    if result.unread:
        issues.append(f"no usable notes on chapter(s) {result.unread}: their threads and events are unchecked")

    # 7. It does not tell the same thing in the same words again.
    repeated = result.repeated_share
    checks["not_repetitive"] = repeated <= prose.MOST_REPEATED
    if not checks["not_repetitive"]:
        issues.append(f"{repeated:.0%} of the text repeats earlier sentences")

    ok = all(checks.values())
    detail = {
        "characters": bible.character_names(),
        "chapter_events": [e.to_public() for e in chapter_events],
        "threads": [t.to_public() for t in bible.threads],
        "bible_revision": bible.revision,
        "chapters_written": n_done,
        "repeated_share": round(repeated, 3),
    }
    return ConsistencyReport(ok=ok, checks=checks, issues=issues, detail=detail)


def book_notes(result: NovelResult) -> List[str]:
    """What the user should know about the finished book, besides `plan_notes`."""
    notes = []
    if result.standard_scenes:
        notes.append(f"The AI's scene plan couldn't be used for {_chapters(result.standard_scenes)}, "
                     "so a standard one was used there.")
    unanswered = [t.description.rstrip(".?!") for t in result.bible.open_threads()]
    if unanswered:
        notes.append("These questions of the plot may still be open: " + "; ".join(unanswered) + ".")
    if result.unread:
        notes.append(f"The AI couldn't sum up {_chapters(result.unread)}. Check there that the story holds together.")
    if result.repeated_share > prose.MOST_REPEATED:
        notes.append(f"About {result.repeated_share:.0%} of the text repeats earlier sentences.")
    return notes


@dataclass
class FullLengthProjection:
    """A projection of a full 200-300 page run from the validation run's shape
    (chapters × per-call counts × a per-call wall-clock estimate). The
    per-call SECONDS are a real-mode measurement (deferred); the arithmetic and
    the call counts are real here."""

    target_pages_low: int
    target_pages_high: int
    words_per_page: int
    chapters_low: int
    chapters_high: int
    calls_per_chapter: float
    seconds_per_call_estimate: float
    minutes_low: float
    minutes_high: float
    note: str

    def to_public(self) -> dict:
        return {
            "target_pages": [self.target_pages_low, self.target_pages_high],
            "words_per_page": self.words_per_page,
            "estimated_chapters": [self.chapters_low, self.chapters_high],
            "calls_per_chapter": round(self.calls_per_chapter, 2),
            "seconds_per_call_estimate": self.seconds_per_call_estimate,
            "estimated_minutes": [round(self.minutes_low, 1), round(self.minutes_high, 1)],
            "note": self.note,
        }


# VLM calls made ONCE per book, before the chapter loop: the StoryBible generation + the
# book outline, in parts. Second tries (a reply that can't be read, a scene that was cut
# off or repeats itself) and a closing scene for open questions come on top.
def setup_calls(chapters: int) -> int:
    return 1 + outline_parts(chapters)


def project_full_length(
    spec: NovelSpec, accountant: TokenAccountant,
    *, words_per_page: int = 275, seconds_per_call: float = 20.0,
) -> FullLengthProjection:
    """Project the wall-clock for a 200-300 page book from THIS run's call
    profile. `seconds_per_call` is a placeholder for the real ~7B per-call
    generation time (a Phase-8 measurement); the chapter count and the
    calls/chapter come from the real pipeline shape (one chapter-outline call +
    one call per scene + one for the notes on the finished chapter)."""
    calls_per_chapter = plan_scene_count(spec.words_per_chapter) + 2  # scenes + outline + notes
    def chapters_for(pages: int) -> int:
        words = pages * words_per_page
        return max(1, math.ceil(words / max(1, spec.words_per_chapter)))
    ch_low, ch_high = chapters_for(200), chapters_for(300)
    def minutes_for(chapters: int) -> float:
        return (chapters * calls_per_chapter + setup_calls(chapters)) * seconds_per_call / 60.0
    return FullLengthProjection(
        target_pages_low=200, target_pages_high=300, words_per_page=words_per_page,
        chapters_low=ch_low, chapters_high=ch_high,
        calls_per_chapter=calls_per_chapter,
        seconds_per_call_estimate=seconds_per_call,
        minutes_low=minutes_for(ch_low), minutes_high=minutes_for(ch_high),
        note=(
            f"At {spec.words_per_chapter} words/chapter and ~{words_per_page} "
            f"words/page, a 200-300pp book is ~{ch_low}-{ch_high} chapters. "
            f"Each chapter costs ~{calls_per_chapter:.0f} VLM calls (one chapter "
            f"outline + one per scene + one for the notes on it), plus "
            f"{setup_calls(ch_low)}-{setup_calls(ch_high)} setup calls (bible + book outline). "
            f"Seconds/call is a real-mode measurement (DEFERRED_VERIFICATION). "
            f"See the module README."
        ),
    )


# ===========================================================================
# Progress reporting + cancellation
# ===========================================================================


@dataclass
class NovelEvent:
    """One progress tick handed to `run_novel(..., on_event=...)`. The route maps
    these onto the async `Job` (jobs.py) so the poll shows chapter/scene."""

    stage: str  # "bible" | "planning" | "outline" | "chapter_start" | "scene" | "reading" | "chapter_done" | "assembling"
    chapter: int = 0
    total_chapters: int = 0
    scene: int = 0
    total_scenes: int = 0
    title: str = ""
    outline: Optional[BookOutline] = None
    last_chapter: int = 0  # "planning": chapters `chapter` to `last_chapter`
    notes: List[str] = field(default_factory=list)  # "outline" and "assembling": what to tell the user


class NovelCancelled(RuntimeError):
    """Raised inside `run_novel` when `is_cancelled()` goes True (the session was
    wiped -- the user left the product mid-generation)."""


def _noop_event(_event: NovelEvent) -> None:
    return None


async def _pace_mock() -> None:
    """A small per-step pause in MOCK mode only, so chapter/scene progress is
    observable during the sandbox demo. Real generation is slow enough; tests
    keep the delay at 0."""
    if config.component_mode("vlm") != "real":
        delay = config.NOVEL_MOCK_STEP_DELAY_S
        if delay > 0:
            await asyncio.sleep(delay)


# ===========================================================================
# The end-to-end pipeline
# ===========================================================================


def _due_in_scene(due: Sequence[PlotThread], scene: int, n_scenes: int) -> List[PlotThread]:
    """Which of a chapter's due questions scene `scene` answers: one a scene, counted
    from the end, so the central one (the first) comes last."""
    return [t for i, t in enumerate(due) if max(1, n_scenes - i) == scene]


async def run_novel(
    spec: NovelSpec,
    *,
    draft_index: DraftIndex,
    client: Optional[vlm.ChatClient] = None,
    accountant: Optional[TokenAccountant] = None,
    on_event: Optional[Callable[[NovelEvent], None]] = None,
    is_cancelled: Optional[Callable[[], bool]] = None,
    checkpoint: Optional[Callable[[NovelResult], None]] = None,
) -> NovelResult:
    """The Task 1.6 long-book pipeline: bible -> book outline -> per chapter
    {chapter outline -> per scene [retrieve + write] -> notes on what was written ->
    summary, index and bible from those notes} -> assemble. When the last chapter
    leaves a question of the plot open, one closing scene answers it.

    `draft_index` is the SESSION-LOCAL FAISS index (never the shared KB). Safe
    to call directly (tests, the demo, the job worker); the route wraps it in
    the async-job + Model-Manager plumbing.

    `on_event(NovelEvent)` fires at each milestone. `is_cancelled()` is polled at
    each chapter/scene boundary so a session wipe stops the worker promptly.
    `checkpoint(NovelResult)` -- when given -- is called after every chapter with
    the draft-so-far so the job republishes an incrementally growing result.
    """
    chat_client = client if client is not None else vlm.get_client()
    acct = accountant if accountant is not None else TokenAccountant()
    emit = on_event or _noop_event
    cancelled = is_cancelled or (lambda: False)

    if cancelled():
        raise NovelCancelled()

    # -- Level 0: the StoryBible from the premise ------------------------------
    emit(NovelEvent(stage="bible", total_chapters=spec.target_chapters))
    bible = await generate_story_bible(spec, client=chat_client, accountant=acct)

    # -- Level 1: the book outline (per-chapter arcs) --------------------------
    if cancelled():
        raise NovelCancelled()
    outline = await generate_book_outline(
        spec, bible, client=chat_client, accountant=acct, is_cancelled=cancelled,
        on_part=lambda first, last: emit(NovelEvent(
            stage="planning", chapter=first, last_chapter=last, total_chapters=spec.target_chapters)),
    )
    notes = plan_notes(bible, outline)
    emit(NovelEvent(stage="outline", total_chapters=len(outline.chapters), outline=outline, notes=notes))

    chapters: List[NovelChapter] = []
    prior_summaries: List[str] = []
    prev_chapter_tail = ""
    known: Set[str] = set()  # the book's sentences so far

    result = NovelResult(spec=spec, bible=bible, chapters=chapters, accountant=acct,
                         complete=False, sample=vlm.is_canned(chat_client))

    total = len(outline.chapters)
    for plan in outline.chapters:
        if cancelled():
            raise NovelCancelled()
        emit(NovelEvent(stage="chapter_start", chapter=plan.number, total_chapters=total,
                        title=plan.title))

        # -- Level 2: this chapter's scene beats -------------------------------
        chapter_outline = await generate_chapter_outline(
            spec, bible, plan, prior_summaries, client=chat_client, accountant=acct
        )
        if not chapter_outline.model_authored:
            result.standard_scenes.append(plan.number)
        scenes = chapter_outline.scenes
        per_scene = words_per_scene(spec.words_per_chapter, len(scenes))
        written: List[GeneratedScene] = []

        # -- Level 3: write each scene -----------------------------------------
        async def write(scene: Scene, due: Sequence[PlotThread]) -> None:
            if cancelled():
                raise NovelCancelled()
            emit(NovelEvent(stage="scene", chapter=plan.number, total_chapters=total,
                            scene=scene.number, total_scenes=len(scenes), title=plan.title))
            written.append(await generate_scene(
                spec, bible, plan, chapter_outline, scene,
                prior_summaries=prior_summaries, prev_chapter_tail=prev_chapter_tail,
                per_scene_words=per_scene, draft_index=draft_index,
                client=chat_client, accountant=acct,
                earlier_scenes=list(written), due=due, known=known,
            ))
            known.update(text_checks.known_sentences(written[-1].text))
            await _pace_mock()

        async def read() -> Optional[ChapterRecord]:
            if cancelled():
                raise NovelCancelled()
            emit(NovelEvent(stage="reading", chapter=plan.number, total_chapters=total, title=plan.title))
            return await record_chapter(plan, "\n\n".join(s.text for s in written if s.text),
                                        bible.open_threads(), client=chat_client, accountant=acct)

        due = bible.due_threads(plan.number, total)
        for scene in list(scenes):
            await write(scene, _due_in_scene(due, scene.number, len(scenes)))

        # -- Note what the chapter really says, and go on from that ------------
        record = await read()
        unanswered = [t for t in bible.open_threads() if t.description not in record.answered] if record else []
        if unanswered and plan.number == total:
            scenes.append(Scene(
                number=len(scenes) + 1, setting=scenes[-1].setting, characters=scenes[-1].characters,
                beat="The closing scene of the book. What was still open comes out and is settled."))
            await write(scenes[-1], unanswered)
            again = await read()
            if again is not None:
                record = ChapterRecord(happened=again.happened, facts=again.facts,
                                       answered={**record.answered, **again.answered})
        if record is None and not vlm.is_canned(chat_client):
            result.unread.append(plan.number)
            record = ChapterRecord(happened=chapter_beats(chapter_outline) or plan.arc)  # as planned; nothing answered

        chapter_text = "\n\n".join(s.text for s in written if s.text)
        summary = summarize_chapter(plan, chapter_outline, chapter_text, record=record)
        chapters.append(NovelChapter(
            number=plan.number, title=plan.title, arc=plan.arc,
            text=chapter_text, summary=summary, scene_count=len(scenes),
        ))
        prior_summaries.append(summary)
        prev_chapter_tail = chapter_text
        # For the later chapters' retrieval: the facts, or, without any, what was planned.
        await asyncio.to_thread(draft_index.add_notes, plan.number,
                                (record.facts if record else []) or [s.beat for s in scenes])

        # -- UPDATE the StoryBible after every chapter -------------------------
        bible.update_after_chapter(plan.number, plan, chapter_outline, summary, record)

        log.info(
            "novel ch.%d/%d done: %d scene(s), %d words, bible rev %d, "
            "%d thread(s) open",
            plan.number, total, len(scenes), count_words(chapter_text),
            bible.revision, len(bible.open_threads()),
        )
        emit(NovelEvent(stage="chapter_done", chapter=plan.number, total_chapters=total,
                        title=plan.title))
        # Checkpoint: republish the draft-so-far so a poll can read/download it.
        if checkpoint is not None:
            checkpoint(result)

    result.complete = True
    emit(NovelEvent(stage="assembling", total_chapters=total, notes=[*notes, *book_notes(result)]))
    log.info(
        "novel assembled: '%s', %d chapter(s), %d words, %d call(s), peak "
        "%d/%d tokens, %d overflow(s)",
        result.title, len(chapters), result.word_count, len(acct.calls),
        acct.peak_total, acct.window, acct.overflow_count,
    )
    return result


# ===========================================================================
# Wire (request) models
# ===========================================================================


class NovelRequest(BaseModel):
    """`{premise, genre, target_chapters, words_per_chapter, style_notes}` --
    the exact shape `PHASE_1_TEXT_HUB.md` Task 1.6 specifies."""

    premise: str
    genre: Optional[str] = None
    target_chapters: Optional[int] = None
    words_per_chapter: Optional[int] = None
    style_notes: Optional[str] = None
