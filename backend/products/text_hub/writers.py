"""writers.py -- service-style Essay Writer (Task 1.5).

`01_PROJECT_DESIGN.md` §3.2 (service-style writers) and §3.3 ("Long-book
method"). This is the essay ENGINE the `POST /api/text_hub/essay` route (in
`backend/products/text_hub/service.py`) calls into -- it owns everything
essay-specific, exactly as `translate.py` owns translation and `personas.py`
owns the persona prompts. The route only adds the async-job plumbing
(`jobs.py`), the Model-Manager lazy-load, and the idle-policy bookkeeping.
(Novel Writer + the long-book pipeline are Task 1.6 and land in `longform.py`;
this module is the essay half of `writers.py`.)

The pipeline, per the task:

1. **Outline.** The VLM drafts an outline -- a title, a one-sentence thesis,
   and an ordered section plan (Introduction first, Conclusion last) -- as a
   compact JSON object, grounded on the shared Knowledge Base via
   `kb_client.ground()` when the user switched "Use Knowledge Base" on (off by
   default; owner decision 2026-12-08). The JSON is parsed; when it cannot be parsed (a
   chatty model, or the sandbox mock which does not emit JSON), a
   deterministic structural outline is built instead so the pipeline always
   makes progress. **This is not a fake pass** -- the fallback is a real
   template planner; only the *quality* of a model-authored outline (thesis
   depth, topic-specific headings) is a Phase-8 check.

2. **Sections.** Each section is written in order with the full outline, the
   thesis, and short rolling **summaries of the previously written sections**
   in context (the §3.3 rolling-summary idea, applied per section), grounded
   on that section's own subtopic so the retrieved material is relevant to
   what is being written. A section that repeats earlier sentences is written
   once more, one that ran out of room gets its ending (`prose.py`), and the
   "In conclusion…" the model likes to put under every section is taken off
   all but the last (KI-186, KI-187).

3. **Assemble.** The pieces are joined under the title with section headings,
   in Markdown (`# Title` / `## Heading`) and a plain-text rendering, so the
   frontend's download-as-`.txt`/`.md` button has both.

A finished essay also supports a **"revise section N: <instruction>"**
follow-up (`revise_section`) that regenerates a SINGLE section against the
same outline and the other sections' summaries plus the user's instruction,
reusing the resident VLM (service-style: "stay resident for refinement").

**Attached files** (2026-12-08): files the user attached to the Essay Writer
(`attachments.py`) are excerpted into the outline call and every section call,
whether or not the KB switch is on; attached images ride along too (capped with
any KB images at the VLM memory guard's per-prompt limit).

Sandbox note (`dev_phases/01_SANDBOX_WORKFLOW.md` §2): outline planning,
section ordering, the rolling summaries, assembly, word/section budgeting,
KB grounding, and revision are ALL pure Python over the established
`vlm.ChatClient` + `kb_client.ground()` interfaces, so they run FOR REAL here
against the `MockVLMClient` and the real FAISS-backed KB. Only the generated
*prose quality* and real length adherence need the real Qwen2.5-VL and are
deferred to Phase 8 (`docs/DEFERRED_VERIFICATION.md`).
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Set

from pydantic import BaseModel, Field

from backend import config, vlm
from backend.products.text_hub import attachments as attach
from backend.products.text_hub import kb_client, length_wish, prose, text_checks

log = logging.getLogger("offline_ai.text_hub.writers")


# ===========================================================================
# Essay types (01_PROJECT_DESIGN.md §3.2: "argumentative/expository/etc.")
# ===========================================================================


@dataclass(frozen=True)
class EssayType:
    """One supported essay type: `code` is the canonical wire id, `display`
    the word used in prompts, `guidance` a one-line instruction that shapes
    the writing, and `body_headings` the structural fallback headings used
    (Introduction + these + Conclusion) when the VLM's outline cannot be
    parsed. `aliases` are extra accepted spellings normalized to `code`."""

    code: str
    display: str
    guidance: str
    body_headings: Sequence[str]
    aliases: Sequence[str] = ()


_ESSAY_TYPES: List[EssayType] = [
    EssayType(
        code="argumentative",
        display="argumentative",
        guidance=(
            "Take a clear position and defend it with reasoning and evidence; "
            "fairly acknowledge and then rebut the strongest counterargument."
        ),
        body_headings=[
            "Background and Context",
            "The Central Argument",
            "Supporting Evidence",
            "Counterarguments and Rebuttal",
            "Wider Implications",
        ],
        aliases=["argument", "argue"],
    ),
    EssayType(
        code="expository",
        display="expository",
        guidance=(
            "Explain the topic clearly and objectively -- define key terms and "
            "walk through how things work -- without taking sides."
        ),
        body_headings=[
            "Background and Context",
            "Key Concepts",
            "How It Works",
            "Illustrative Examples",
            "Challenges and Limitations",
        ],
        aliases=["explain", "informative", "expositional"],
    ),
    EssayType(
        code="persuasive",
        display="persuasive",
        guidance=(
            "Persuade the reader toward a viewpoint using a balance of logic, "
            "credibility, and measured appeal, closing with a call to "
            "reflection or action."
        ),
        body_headings=[
            "Framing the Issue",
            "The Core Case",
            "Compelling Evidence",
            "Answering the Doubts",
            "A Call to Action",
        ],
        aliases=["persuade"],
    ),
    EssayType(
        code="narrative",
        display="narrative",
        guidance=(
            "Tell a coherent story with a clear arc, using vivid concrete "
            "detail and a reflective throughline."
        ),
        body_headings=[
            "Setting the Scene",
            "Rising Action",
            "The Turning Point",
            "Falling Action",
            "Reflection",
        ],
        aliases=["story", "personal"],
    ),
    EssayType(
        code="descriptive",
        display="descriptive",
        guidance=(
            "Paint a vivid, sensory picture of the subject, organized so the "
            "reader forms a clear mental image."
        ),
        body_headings=[
            "First Impressions",
            "Defining Features",
            "Sensory Detail",
            "Context and Significance",
        ],
        aliases=["describe", "description"],
    ),
    EssayType(
        code="compare_contrast",
        display="compare-and-contrast",
        guidance=(
            "Examine two or more subjects side by side, drawing out the "
            "meaningful similarities and differences and what they reveal."
        ),
        body_headings=[
            "Overview of Each Subject",
            "Key Similarities",
            "Key Differences",
            "Weighing the Trade-offs",
        ],
        aliases=["compare", "comparison", "compare/contrast", "compare-contrast", "contrast"],
    ),
    EssayType(
        code="analytical",
        display="analytical",
        guidance=(
            "Break the subject into its parts, examine how they relate, and "
            "build toward an interpretation supported by evidence."
        ),
        body_headings=[
            "Background and Context",
            "Breaking Down the Parts",
            "Analysis and Interpretation",
            "Evidence and Examples",
            "Synthesis",
        ],
        aliases=["analysis", "analyze", "analyse"],
    ),
]

ESSAY_TYPES: Dict[str, EssayType] = {t.code: t for t in _ESSAY_TYPES}

# The default type for a blank / unrecognized `essay_type`. Expository is the
# neutral "general essay". Unlike a translation's target language (a hard
# constraint that must be one of seven), the essay type is a soft stylistic
# hint, so an unknown value defaults rather than 422-ing the request.
DEFAULT_ESSAY_TYPE = "expository"

_ESSAY_ALIAS_TO_CODE: Dict[str, str] = {}
for _t in _ESSAY_TYPES:
    for _alias in {_t.code, _t.display.lower(), *[a.lower() for a in _t.aliases]}:
        _ESSAY_ALIAS_TO_CODE[_alias] = _t.code


def normalize_essay_type(value: Optional[str]) -> EssayType:
    """Resolve `value` (code, display, or alias; case/space-insensitive) to an
    `EssayType`. A blank or unrecognized value returns the default
    (`expository`) rather than raising -- the type is a soft hint."""
    key = (value or "").strip().lower().replace(" ", "_")
    code = _ESSAY_ALIAS_TO_CODE.get(key)
    if code is None:
        # Try the raw (non-underscored) form too, e.g. "compare/contrast".
        code = _ESSAY_ALIAS_TO_CODE.get((value or "").strip().lower())
    if code is None:
        if key:
            log.info("essay: unknown essay_type %r -- defaulting to %s",
                     value, DEFAULT_ESSAY_TYPE)
        return ESSAY_TYPES[DEFAULT_ESSAY_TYPE]
    return ESSAY_TYPES[code]


def list_essay_types() -> List[EssayType]:
    return list(_ESSAY_TYPES)


# ===========================================================================
# The normalized request spec
# ===========================================================================


class EssaySpecError(ValueError):
    """An essay request that cannot proceed (e.g. an empty topic)."""


@dataclass
class EssaySpec:
    """A validated, normalized essay request -- what the pipeline works from."""

    topic: str
    essay_type: EssayType
    target_words: int
    tone: Optional[str] = None
    extra_instructions: Optional[str] = None
    # The "Use Knowledge Base" switch (off by default).
    use_kb: bool = False
    # The files attached to the Essay Writer when the job started (a snapshot,
    # so removing a file mid-run does not change a half-written essay).
    attachments: List[attach.Attachment] = field(default_factory=list)

    @classmethod
    def build(
        cls,
        *,
        topic: str,
        essay_type: Optional[str] = None,
        target_words: Optional[int] = None,
        tone: Optional[str] = None,
        extra_instructions: Optional[str] = None,
        use_kb: Optional[bool] = None,
        attachments: Optional[Sequence[attach.Attachment]] = None,
    ) -> "EssaySpec":
        clean_topic = (topic or "").strip()
        if not clean_topic:
            raise EssaySpecError("topic must not be empty")
        return cls(
            topic=clean_topic,
            essay_type=normalize_essay_type(essay_type),
            target_words=clamp_target_words(target_words),
            tone=(tone or "").strip() or None,
            extra_instructions=(extra_instructions or "").strip() or None,
            use_kb=config.TEXT_HUB_KB_DEFAULT_ON if use_kb is None else bool(use_kb),
            attachments=list(attachments or []),
        )


def clamp_target_words(value: Optional[int]) -> int:
    """The requested length, defaulted and clamped to the supported range."""
    if value is None:
        return config.ESSAY_DEFAULT_TARGET_WORDS
    try:
        words = int(value)
    except (TypeError, ValueError):
        return config.ESSAY_DEFAULT_TARGET_WORDS
    return max(config.ESSAY_MIN_TARGET_WORDS, min(config.ESSAY_MAX_TARGET_WORDS, words))


def plan_section_count(target_words: int) -> int:
    """How many sections to plan for `target_words` (Introduction + body +
    Conclusion), clamped so a short essay is not a single stub and a long one
    is not dozens of thin sections. Drives the deterministic fallback outline;
    a parseable model outline uses its own count instead."""
    raw = round(target_words / max(1, config.ESSAY_WORDS_PER_SECTION))
    return max(config.ESSAY_MIN_SECTIONS, min(config.ESSAY_MAX_SECTIONS, int(raw)))


# ===========================================================================
# Outline structures
# ===========================================================================


@dataclass
class OutlineSection:
    heading: str
    focus: str = ""


@dataclass
class EssayOutline:
    title: str
    thesis: str
    sections: List[OutlineSection]
    grounded: bool = False
    sources: List[kb_client.GroundingSource] = field(default_factory=list)
    model_authored: bool = False  # True when parsed from the VLM, False for the fallback
    attachments_used: List[str] = field(default_factory=list)


# ===========================================================================
# Word / token budgeting
# ===========================================================================


def _estimate_tokens(text: str) -> int:
    """Dependency-free rough token count (the same no-tokenizer trick used by
    session/translate/KB): ceil(chars / chars-per-token)."""
    if not text:
        return 0
    return int(math.ceil(len(text) / max(1, config.KB_CHARS_PER_TOKEN)))


def words_per_section(target_words: int, n_sections: int) -> int:
    """Even split of the word budget across sections (a per-section target the
    prompt asks the model to aim for)."""
    return max(50, int(round(target_words / max(1, n_sections))))


def section_max_output_tokens(per_section_words: int) -> int:
    """Generation ceiling for one section: the per-section word target scaled
    by the words->tokens factor (with headroom), clamped to [MIN, MAX]."""
    scaled = int(math.ceil(per_section_words * config.ESSAY_SECTION_WORDS_TO_TOKENS))
    return max(
        config.ESSAY_SECTION_MIN_OUTPUT_TOKENS,
        min(config.ESSAY_SECTION_MAX_OUTPUT_TOKENS, scaled),
    )


def count_words(text: str) -> int:
    return len(text.split()) if text else 0


# ===========================================================================
# Prompting -- written to be correct for the REAL VLM, not just the mock
# ===========================================================================
# Like translate.py, the KB context is framed as REFERENCE material, not a
# chat-style "cite your sources" instruction (kb_client.GROUNDING_INSTRUCTION)
# -- an essay should read as flowing prose that DRAWS ON the sources, not one
# peppered with "[source: x]" markers. The grounded documents still surface to
# the user as the "grounded on: X" chips (from grounding.sources).

_ESSAY_GROUNDING_INSTRUCTION = (
    "Draw on the reference material from the user's Knowledge Base below "
    "where it is relevant, in your own words. This context is for your "
    "reference only: do not print citation markers, quote it verbatim at "
    "length, or mention the Knowledge Base -- just write the essay text."
)


def _tone_clause(tone: Optional[str]) -> str:
    return f" Write in a {tone} tone." if tone else ""


def build_outline_system_prompt(spec: EssaySpec) -> str:
    return (
        f"You are an expert essay planner. Plan a {spec.essay_type.display} "
        f"essay on the user's topic. {spec.essay_type.guidance}"
    )


def build_outline_directive(spec: EssaySpec, n_sections: int) -> str:
    """The user-turn instruction for the outline call: what to plan and the
    exact JSON shape to return (so a real model's reply is machine-parseable;
    the mock's non-JSON reply triggers the deterministic fallback)."""
    extra = f"\nExtra instructions: {spec.extra_instructions}" if spec.extra_instructions else ""
    tone = f"\nTone: {spec.tone}" if spec.tone else ""
    return (
        f"Topic: {spec.topic}{tone}{extra}\n"
        f"Target length: about {spec.target_words} words, so plan about "
        f"{n_sections} sections, with an Introduction first and a Conclusion "
        f"last.\n\n"
        f"Return ONLY a single JSON object (no prose before or after), in "
        f"exactly this form:\n"
        f'{{"title": "<essay title>", "thesis": "<one-sentence thesis>", '
        f'"sections": [{{"heading": "Introduction", "focus": "<what it '
        f'covers>"}}, {{"heading": "<section heading>", "focus": "<what it '
        f'covers>"}}, {{"heading": "Conclusion", "focus": "<what it '
        f'covers>"}}]}}'
    )


def build_section_system_prompt(spec: EssaySpec, title: str) -> str:
    return (
        f"You are an expert essay writer. You are writing a "
        f"{spec.essay_type.display} essay titled \"{title}\". "
        f"{spec.essay_type.guidance}{_tone_clause(spec.tone)} Write in "
        f"flowing, well-structured prose. Do NOT restate the section heading "
        f"as a title line, do NOT add meta-commentary or notes about your "
        f"process, and do NOT mention being an AI. Output only the section's "
        f"prose."
    )


def build_section_directive(
    *,
    thesis: str,
    outline_headings: Sequence[str],
    prior_summaries: Sequence[str],
    section: OutlineSection,
    per_section_words: int,
    revise_instruction: Optional[str] = None,
    current_text: Optional[str] = None,
    is_last: bool = True,
    wished: Optional[int] = None,
) -> str:
    """The user-turn instruction for one section's generation (or revision).
    `is_last`: nothing comes after it, so it may sum up the essay. `wished`: how long
    a revised section should get, when the user wants it longer or shorter (KI-240)."""
    headings = "; ".join(f"{i}. {h}" for i, h in enumerate(outline_headings, start=1))
    parts = [f"Essay thesis: {thesis}", f"Full outline: {headings}"]
    if prior_summaries:
        joined = "\n".join(f"- {s}" for s in prior_summaries if s)
        if joined:
            parts.append(f"What has been written so far (summaries):\n{joined}")
    if revise_instruction and current_text is not None:
        parts.append(
            f"The current text of the section \"{section.heading}\" is:\n"
            f"{current_text}"
        )
        parts.append(
            f"Revise this section per the following instruction, keeping it "
            f"consistent with the outline and the rest of the essay: "
            f"{revise_instruction}"
        )
        now, unit = length_wish.length_of(current_text)
        parts.append(
            _length_request(now, wished, unit) if wished else
            f"The section has about {now} {unit} now. Keep it about that long, unless the instruction asks for "
            f"another length."
        )
    else:
        focus = f" It should cover: {section.focus}." if section.focus else ""
        parts.append(
            f"Now write the section titled \"{section.heading}\".{focus} "
            f"Aim for about {per_section_words} words. Write about the topic itself, never about the "
            f"essay or its sections, and don't say again what earlier sections have said."
            + ("" if is_last else " The essay goes on after this section: end on its last point, without "
               "summing up and without an \"In conclusion\".")
        )
    return "\n\n".join(parts)


def _length_request(now: int, wished: int, unit: str) -> str:
    """A length the model can keep to: a number, and for a long text so many paragraphs."""
    paragraphs = max(1, round(wished / (120 if unit == "words" else 200)))
    shape = f", in {paragraphs} paragraphs of about {wished // paragraphs} {unit} each" if paragraphs > 1 else ""
    how = (
        "Go further into each point and add new ones, with reasons, details and examples; don't say the same in "
        "more words." if wished > now else
        "Keep the most important points and leave the others out."
    )
    return f"The section has {now} {unit} now. Write about {wished} {unit}{shape}. {how}"


_ATTACHMENT_DIRECTIVE = (
    "Use the files the user attached (above) as source material where they are "
    "relevant, in your own words."
)


def _grounded_messages(
    system: str,
    directive: str,
    grounding: kb_client.GroundingResult,
    excerpt: Optional[attach.Excerpt] = None,
    attached_images: Sequence[str] = (),
) -> List[dict]:
    """Assemble the [system, user] messages for one VLM call.

    KB grounding (when the switch is on and the KB had something): reuse
    kb_client's assembled context block but swap its leading chat-style
    instruction for the essay-appropriate one, keep the marker + source labels
    + retrieved text (so the sandbox mock's grounded tag still fires), and
    attach any KB image parts. Attached files: their excerpt goes first in the
    user turn and their images are attached ahead of any KB images. Neither ->
    a plain two-message prompt."""
    has_excerpt = excerpt is not None and excerpt.has_content
    if has_excerpt:
        directive = f"{directive}\n\n{_ATTACHMENT_DIRECTIVE}"
    if grounding.grounded:
        context = grounding.context_block.replace(
            kb_client.GROUNDING_INSTRUCTION, _ESSAY_GROUNDING_INSTRUCTION, 1
        )
        user_text = f"{context}\n\n{config.KB_GROUNDING_QUESTION_LABEL}\n{directive}"
    else:
        user_text = directive
    if has_excerpt:
        user_text = f"{excerpt.block}\n\n{user_text}"
    image_urls = list(attached_images) + list(grounding.image_data_urls)
    if not image_urls:
        return [
            vlm.make_text_message("system", system),
            vlm.make_text_message("user", user_text),
        ]
    content: List[dict] = [{"type": "text", "text": user_text}]
    for url in image_urls:
        content.append({"type": "image_url", "image_url": {"url": url}})
    return [
        vlm.make_text_message("system", system),
        {"role": "user", "content": content},
    ]


def _attached_images(spec: EssaySpec) -> List[str]:
    return attach.image_data_urls(spec.attachments, config.VLM_MAX_IMAGES_PER_PROMPT)


async def _ground_if_on(spec: EssaySpec, query: str) -> kb_client.GroundingResult:
    """KB grounding only when the essay's "Use Knowledge Base" switch is on;
    KB images get whatever image room the attached images leave."""
    if not spec.use_kb:
        return kb_client.GroundingResult(grounded=False)
    room = max(0, config.VLM_MAX_IMAGES_PER_PROMPT - len(_attached_images(spec)))
    return await asyncio.to_thread(
        kb_client.ground, query, config.ESSAY_KB_GROUNDING_BUDGET_TOKENS, max_images=room,
    )


def _excerpt_for(spec: EssaySpec, query: str) -> attach.Excerpt:
    return attach.excerpt_block(spec.attachments, query, config.ESSAY_ATTACH_BUDGET_TOKENS)


# ===========================================================================
# Output cleaning
# ===========================================================================

_QUOTE_PAIRS = [('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’"), ("«", "»")]
_LEADING_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+.*(?:\n|$)")


def _clean_section_text(text: str, heading: str) -> str:
    """Tidy a section reply: strip a leading Markdown heading or a bare
    repetition of the section heading the model sometimes emits despite being
    told not to, and strip one layer of wrapping quotes. The 'prose only'
    contract is enforced primarily by the prompt -- this only undoes the two
    most common slips."""
    cleaned = (text or "").strip()
    # Drop a leading "# Heading" / "## Heading" markdown line.
    cleaned = _LEADING_HEADING_RE.sub("", cleaned, count=1).strip()
    # Drop a bare first line that is just the heading (optionally with a colon).
    first_line, _, rest = cleaned.partition("\n")
    normalized = first_line.strip().rstrip(":").strip().lower()
    if normalized and normalized == heading.strip().lower():
        cleaned = rest.strip()
    # Strip one layer of matching wrapping quotes.
    if len(cleaned) >= 2:
        for open_q, close_q in _QUOTE_PAIRS:
            if cleaned[0] == open_q and cleaned[-1] == close_q:
                inner = cleaned[1:-1].strip()
                if inner:
                    cleaned = inner
                break
    return cleaned.strip()


_SUMMING_UP_RE = re.compile(r"(?:in (?:conclusion|summary)|to (?:conclude|sum up|summarize)|all in all)\b", re.IGNORECASE)


def _without_summing_up(text: str) -> str:
    """A section in the middle of the essay without the conclusion of its own that the
    model likes to end it with (KI-187)."""
    paragraphs = re.split(r"\n\s*\n", text.strip())
    if len(paragraphs) >= 3 and _SUMMING_UP_RE.match(paragraphs[-1].lstrip()):
        return "\n\n".join(paragraphs[:-1])
    return text


def summarize_section(text: str, *, max_words: Optional[int] = None) -> str:
    """A cheap, deterministic extractive summary of a written section for the
    NEXT section's rolling context: collapse whitespace and keep the first
    `max_words` words (default `config.ESSAY_SECTION_SUMMARY_WORDS`), adding an
    ellipsis when truncated. No extra VLM round-trip -- real summary-driven
    cross-section coherence quality is a Phase-8 check."""
    limit = config.ESSAY_SECTION_SUMMARY_WORDS if max_words is None else int(max_words)
    words = (text or "").split()
    if not words:
        return ""
    if len(words) <= limit:
        return " ".join(words)
    return " ".join(words[:limit]) + "…"


# ===========================================================================
# Outline generation (VLM JSON with a deterministic fallback)
# ===========================================================================


def _extract_json_object(text: str) -> Optional[dict]:
    """Pull the first balanced `{...}` object out of `text` and json.load it.
    Returns None when there is no object or it does not parse (the mock's
    non-JSON reply, a chatty real model) -- the caller then uses the fallback.
    Brace-counting is naive about braces inside strings, so on any failure we
    also try a first-`{`..last-`}` slice before giving up."""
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


def parse_outline(reply: str, spec: EssaySpec) -> Optional[EssayOutline]:
    """Parse a VLM outline reply into an `EssayOutline`. Returns None if the
    reply has no usable JSON object or lacks a valid section list (>= 2
    sections, each with a heading) -- the caller then falls back."""
    obj = _extract_json_object(reply or "")
    if not isinstance(obj, dict):
        return None
    raw_sections = obj.get("sections")
    if not isinstance(raw_sections, list) or len(raw_sections) < 2:
        return None
    sections: List[OutlineSection] = []
    for entry in raw_sections:
        if isinstance(entry, dict):
            heading = str(entry.get("heading", "")).strip()
            focus = str(entry.get("focus", "")).strip()
        else:
            heading = str(entry).strip()
            focus = ""
        if heading:
            sections.append(OutlineSection(heading=heading, focus=focus))
    if len(sections) < 2:
        return None
    title = str(obj.get("title", "")).strip() or _title_from_topic(spec.topic)
    thesis = str(obj.get("thesis", "")).strip() or _fallback_thesis(spec)
    return EssayOutline(
        title=title, thesis=thesis, sections=sections, model_authored=True
    )


def _title_from_topic(topic: str) -> str:
    """A readable title from a raw topic string. A short lowercase topic is
    Title-Cased; anything already looking like a title (has uppercase, or is
    long) is used as-is."""
    topic = topic.strip().rstrip(".")
    if not topic:
        return "Essay"
    if len(topic) <= 60 and topic == topic.lower():
        return topic.title()
    return topic


def _fallback_thesis(spec: EssaySpec) -> str:
    return (
        f"This {spec.essay_type.display} essay examines {spec.topic}, laying "
        f"out its key aspects and what they mean."
    )


def build_fallback_outline(spec: EssaySpec) -> EssayOutline:
    """A deterministic structural outline used when the VLM's reply cannot be
    parsed (the sandbox mock, or a non-JSON real reply). Introduction + body
    sections drawn from the essay type's heading pool + Conclusion, sized to
    `plan_section_count(target_words)`. Real topic-specific headings come from
    the model in real mode; this keeps the pipeline correct and testable."""
    total = plan_section_count(spec.target_words)
    n_body = max(1, total - 2)  # reserve intro + conclusion
    pool = list(spec.essay_type.body_headings)
    body: List[OutlineSection] = []
    for i in range(n_body):
        heading = pool[i] if i < len(pool) else f"Further Considerations {i - len(pool) + 2}"
        body.append(OutlineSection(heading=heading, focus=f"{heading} of {spec.topic}"))
    sections = (
        [OutlineSection(
            heading="Introduction",
            focus=f"Introduce {spec.topic} and state the thesis.",
        )]
        + body
        + [OutlineSection(
            heading="Conclusion",
            focus=f"Draw the threads together and close on {spec.topic}.",
        )]
    )
    return EssayOutline(
        title=_title_from_topic(spec.topic),
        thesis=_fallback_thesis(spec),
        sections=sections,
        model_authored=False,
    )


async def generate_outline(
    spec: EssaySpec, *, client: vlm.ChatClient
) -> EssayOutline:
    """Draft the outline: ground the topic on the KB (when the switch is on)
    and on the attached files, ask the VLM for a JSON plan, parse it
    (deterministic fallback on failure), and carry the grounding sources
    through onto the outline."""
    n_sections = plan_section_count(spec.target_words)
    ground_query = spec.topic
    if spec.extra_instructions:
        ground_query = f"{spec.topic}. {spec.extra_instructions}"
    grounding = await _ground_if_on(spec, ground_query)
    excerpt = _excerpt_for(spec, ground_query)
    system = build_outline_system_prompt(spec)
    directive = build_outline_directive(spec, n_sections)
    messages = _grounded_messages(
        system, directive, grounding, excerpt, _attached_images(spec)
    )
    outline = await prose.ask_for_json(
        client, messages, parse=lambda reply: parse_outline(reply, spec),
        max_tokens=config.ESSAY_OUTLINE_MAX_TOKENS, temperature=0.4, label="essay outline",
    ) or build_fallback_outline(spec)
    outline.grounded = grounding.grounded
    outline.sources = list(grounding.sources)
    outline.attachments_used = list(excerpt.used)
    log.info(
        "essay outline: %d section(s), %s, %s",
        len(outline.sections),
        "model-authored" if outline.model_authored else "fallback template",
        "grounded" if grounding.grounded else "model-only",
    )
    return outline


# ===========================================================================
# Section generation
# ===========================================================================


@dataclass
class GeneratedSection:
    heading: str
    focus: str
    text: str
    summary: str
    grounded: bool = False
    sources: List[kb_client.GroundingSource] = field(default_factory=list)
    attachments_used: List[str] = field(default_factory=list)


async def _nearer_to(
    wished: int, text: str, client: vlm.ChatClient, messages: List[dict], heading: str, settings: dict,
) -> str:
    """`text`, or a second try when it is far from the wished length and the second is nearer."""
    length, unit = length_wish.length_of(text)
    if not text or vlm.is_canned(client) or not length_wish.is_far_off(length, wished):
        return text
    log.info("%s: %d %s where %d were wished for; asking once more", settings["label"], length, unit, wished)
    again = [*messages, vlm.make_text_message("assistant", text), vlm.make_text_message("user", (
        f"That is too {'short' if length < wished else 'long'}. {_length_request(length, wished, unit)} "
        "Write the whole section again, and only the section."))]
    second = _clean_section_text(await prose.write(client, again, **settings), heading)
    return second if second and abs(length_wish.length_of(second)[0] - wished) < abs(length - wished) else text


async def generate_section(
    spec: EssaySpec,
    outline: EssayOutline,
    index: int,
    *,
    prior_summaries: Sequence[str],
    per_section_words: int,
    client: vlm.ChatClient,
    revise_instruction: Optional[str] = None,
    current_text: Optional[str] = None,
    known: Set[str] = frozenset(),
) -> GeneratedSection:
    """Write (or revise) one section: ground on the section's own subtopic
    (the KB when the switch is on, and the attached files), build the prompt with the outline + thesis + prior-section summaries, call
    the VLM, and clean the reply. A new section that repeats `known` (the essay's sentences
    so far, `text_checks.known_sentences`) is written once more; a revision may keep
    what it revises, and is written once more when it misses a length the user asked for."""
    section = outline.sections[index]
    headings = [s.heading for s in outline.sections]
    wished = None
    if revise_instruction:
        now, unit = length_wish.length_of(current_text or "")
        wished = length_wish.wished_length(revise_instruction, now)
        # Room for what it has now, or for what it should get.
        per_section_words = max(per_section_words, wished or now) if unit == "words" else per_section_words
    ground_query = f"{spec.topic}. {section.heading}. {section.focus}".strip()
    if revise_instruction:
        ground_query = f"{ground_query} {revise_instruction}"
    grounding = await _ground_if_on(spec, ground_query)
    excerpt = _excerpt_for(spec, ground_query)
    system = build_section_system_prompt(spec, outline.title)
    directive = build_section_directive(
        thesis=outline.thesis,
        outline_headings=headings,
        prior_summaries=prior_summaries,
        section=section,
        per_section_words=per_section_words,
        revise_instruction=revise_instruction,
        current_text=current_text,
        is_last=index == len(outline.sections) - 1,
        wished=wished,
    )
    messages = _grounded_messages(
        system, directive, grounding, excerpt, _attached_images(spec)
    )
    settings = {"max_tokens": section_max_output_tokens(per_section_words), "temperature": 0.7,
                "label": f"essay section {index + 1}"}
    if revise_instruction:
        if wished:
            settings["max_tokens"] = int(math.ceil(
                max(settings["max_tokens"], 1.2 * wished * config.ESSAY_SECTION_WORDS_TO_TOKENS)))
        text = _clean_section_text(await prose.write(client, messages, **settings), section.heading)
        if wished:
            text = await _nearer_to(wished, text, client, messages, section.heading, settings)
    else:
        text = await prose.write_anew(
            client, messages, earlier=known, clean=lambda reply: _clean_section_text(reply, section.heading),
            **settings)
        if index < len(outline.sections) - 1:
            text = _without_summing_up(text)
    return GeneratedSection(
        heading=section.heading,
        focus=section.focus,
        text=text,
        summary=summarize_section(text),
        grounded=grounding.grounded,
        sources=list(grounding.sources),
        attachments_used=list(excerpt.used),
    )


# ===========================================================================
# Assembly
# ===========================================================================


@dataclass
class EssaySection:
    heading: str
    focus: str
    text: str
    summary: str = ""


@dataclass
class EssayResult:
    """The finished (or in-progress-complete) essay, plus everything needed to
    render it, download it, and revise a single section."""

    title: str
    thesis: str
    essay_type: str  # canonical code
    essay_type_display: str
    target_words: int
    tone: Optional[str]
    extra_instructions: Optional[str]
    sections: List[EssaySection]
    sources: List[kb_client.GroundingSource] = field(default_factory=list)
    outline_grounded: bool = False
    outline_model_authored: bool = False
    use_kb: bool = False
    attachments_used: List[str] = field(default_factory=list)
    topic: str = ""  # what the user asked for; a revision looks this up (KI-016)

    # -- rendering ------------------------------------------------------------

    @property
    def essay_markdown(self) -> str:
        parts = [f"# {self.title}"]
        for section in self.sections:
            parts.append(f"## {section.heading}\n\n{section.text}".rstrip())
        return "\n\n".join(parts) + "\n"

    @property
    def essay_text(self) -> str:
        """A plain-text rendering (for the download-as-.txt button): the title
        and each heading underlined, no Markdown markers."""
        parts = [self.title, "=" * len(self.title)]
        for section in self.sections:
            parts.append("")
            parts.append(section.heading)
            parts.append("-" * len(section.heading))
            parts.append("")
            parts.append(section.text)
        return "\n".join(parts).rstrip() + "\n"

    @property
    def word_count(self) -> int:
        return count_words(self.title) + sum(count_words(s.text) for s in self.sections)

    @property
    def source_payload(self) -> List[dict]:
        """Deduped grounding sources (by passage) for the "grounded on: X"
        chips -- the same KB passage can ground the outline and several
        sections and should show once."""
        seen: set = set()
        out: List[dict] = []
        for source in self.sources:
            key = (source.doc_id, source.chunk_index)
            if key in seen:
                continue
            seen.add(key)
            out.append(source.to_public())
        return out

    def to_public(self) -> dict:
        """The JSON payload the job result carries to the frontend."""
        return {
            "title": self.title,
            "thesis": self.thesis,
            "essay_type": self.essay_type,
            "essay_type_display": self.essay_type_display,
            "target_words": self.target_words,
            "tone": self.tone,
            "word_count": self.word_count,
            "essay_markdown": self.essay_markdown,
            "essay_text": self.essay_text,
            "sections": [
                {"index": i + 1, "heading": s.heading, "text": s.text}
                for i, s in enumerate(self.sections)
            ],
            "sources": self.source_payload,
            "outline_grounded": self.outline_grounded,
            "use_kb": self.use_kb,
            "attachments_used": list(self.attachments_used),
        }


# ===========================================================================
# Progress reporting + cancellation
# ===========================================================================


@dataclass
class EssayEvent:
    """One progress tick handed to `run_essay(..., on_event=...)`. The route
    maps these onto the async `Job` (jobs.py) so the frontend poll shows which
    section is being written."""

    stage: str  # "outline" | "section_start" | "section_done" | "assembling"
    index: int = 0  # 1-based section index (for section_* events)
    total: int = 0
    heading: str = ""
    outline: Optional[EssayOutline] = None


class EssayCancelled(RuntimeError):
    """Raised inside `run_essay` when `is_cancelled()` goes True (the session
    was wiped -- the user left the product mid-generation)."""


def _noop_event(_event: EssayEvent) -> None:  # default on_event
    return None


async def _pace_mock() -> None:
    """A small per-section pause in MOCK mode only, so the "writing section N"
    progress is actually observable to a poller/human during the sandbox demo.
    Real generation is slow enough on its own; tests keep the delay at 0."""
    if config.component_mode("vlm") != "real":
        delay = config.ESSAY_MOCK_SECTION_DELAY_S
        if delay > 0:
            await asyncio.sleep(delay)


# ===========================================================================
# The end-to-end pipeline
# ===========================================================================


async def run_essay(
    spec: EssaySpec,
    *,
    client: Optional[vlm.ChatClient] = None,
    on_event: Optional[Callable[[EssayEvent], None]] = None,
    is_cancelled: Optional[Callable[[], bool]] = None,
) -> EssayResult:
    """The Task 1.5 pipeline: outline -> sections (in order, with rolling
    summaries) -> assemble. Safe to call directly (tests, the demo, the job
    worker) -- the route only wraps it in the async-job + Model-Manager
    plumbing.

    `on_event(EssayEvent)` fires at each milestone (outline ready, each
    section's start/finish, assembling) so a caller can surface live progress.
    `is_cancelled()` is polled at each section boundary; when it goes True
    (the session was wiped) an `EssayCancelled` is raised so the worker stops
    promptly instead of finishing an essay nobody will see.
    """
    chat_client = client if client is not None else vlm.get_client()
    emit = on_event or _noop_event
    cancelled = is_cancelled or (lambda: False)

    if cancelled():
        raise EssayCancelled()

    outline = await generate_outline(spec, client=chat_client)
    emit(EssayEvent(stage="outline", total=len(outline.sections), outline=outline))

    per_section = words_per_section(spec.target_words, len(outline.sections))
    sources: List[kb_client.GroundingSource] = list(outline.sources)
    used_files: List[str] = list(outline.attachments_used)
    written: List[EssaySection] = []
    prior_summaries: List[str] = []
    known: Set[str] = set()  # the essay's sentences so far

    total = len(outline.sections)
    for index, outline_section in enumerate(outline.sections):
        if cancelled():
            raise EssayCancelled()
        human_index = index + 1
        emit(EssayEvent(
            stage="section_start", index=human_index, total=total,
            heading=outline_section.heading,
        ))
        generated = await generate_section(
            spec, outline, index,
            prior_summaries=prior_summaries,
            per_section_words=per_section,
            client=chat_client,
            known=known,
        )
        known.update(text_checks.known_sentences(generated.text))
        written.append(EssaySection(
            heading=generated.heading, focus=generated.focus,
            text=generated.text, summary=generated.summary,
        ))
        prior_summaries.append(f"{generated.heading}: {generated.summary}")
        sources.extend(generated.sources)
        used_files.extend(n for n in generated.attachments_used if n not in used_files)
        log.info(
            "essay section %d/%d '%s' done (%d words%s)",
            human_index, total, generated.heading, count_words(generated.text),
            ", grounded" if generated.grounded else "",
        )
        emit(EssayEvent(
            stage="section_done", index=human_index, total=total,
            heading=outline_section.heading,
        ))
        await _pace_mock()

    emit(EssayEvent(stage="assembling", total=total))
    result = EssayResult(
        title=outline.title,
        thesis=outline.thesis,
        essay_type=spec.essay_type.code,
        essay_type_display=spec.essay_type.display,
        target_words=spec.target_words,
        tone=spec.tone,
        extra_instructions=spec.extra_instructions,
        sections=written,
        sources=sources,
        outline_grounded=outline.grounded,
        outline_model_authored=outline.model_authored,
        use_kb=spec.use_kb,
        attachments_used=used_files,
        topic=spec.topic,
    )
    log.info(
        "essay assembled: '%s', %d section(s), %d words, %d grounding source(s)",
        result.title, len(result.sections), result.word_count,
        len(result.source_payload),
    )
    return result


# ===========================================================================
# Single-section revision ("revise section N: <instruction>")
# ===========================================================================

_REVISE_COMMAND_RE = re.compile(
    r"^\s*revise\s+section\s+(\d+)\s*[:\-]\s*(.+)$", re.IGNORECASE | re.DOTALL
)


def parse_revise_command(text: str) -> Optional[tuple]:
    """Parse a "revise section N: <instruction>" follow-up string into
    `(section_number, instruction)` (1-based N), or None if it does not match.
    Lets the frontend send the raw command the task specifies, while the
    route can also accept explicit fields."""
    match = _REVISE_COMMAND_RE.match(text or "")
    if match is None:
        return None
    return int(match.group(1)), match.group(2).strip()


def _result_to_spec(
    result: EssayResult,
    *,
    use_kb: Optional[bool] = None,
    attachments: Optional[Sequence[attach.Attachment]] = None,
) -> EssaySpec:
    """Reconstruct the `EssaySpec` from a finished result so revision builds
    the same prompts the original generation did. The KB switch carries over
    from the essay unless the revision sets it; the attached files are the
    ones attached NOW (so a file added for the revision is used)."""
    return EssaySpec(
        topic=result.topic or result.title,  # the user's own words (KI-016)
        essay_type=ESSAY_TYPES.get(result.essay_type, ESSAY_TYPES[DEFAULT_ESSAY_TYPE]),
        target_words=result.target_words,
        tone=result.tone,
        extra_instructions=result.extra_instructions,
        use_kb=result.use_kb if use_kb is None else bool(use_kb),
        attachments=list(attachments or []),
    )


def _result_to_outline(result: EssayResult) -> EssayOutline:
    return EssayOutline(
        title=result.title,
        thesis=result.thesis,
        sections=[OutlineSection(heading=s.heading, focus=s.focus) for s in result.sections],
        grounded=result.outline_grounded,
        model_authored=result.outline_model_authored,
    )


async def revise_section(
    result: EssayResult,
    section_number: int,
    instruction: str,
    *,
    client: Optional[vlm.ChatClient] = None,
    on_event: Optional[Callable[[EssayEvent], None]] = None,
    use_kb: Optional[bool] = None,
    attachments: Optional[Sequence[attach.Attachment]] = None,
) -> EssayResult:
    """Regenerate a SINGLE section (1-based `section_number`) of a finished
    essay against `instruction`, reusing the outline and the OTHER sections'
    summaries, then reassemble. Returns the updated `EssayResult` (a new
    object; the input is not mutated). Raises `IndexError` for an out-of-range
    section number and `EssaySpecError` for a blank instruction."""
    if not (1 <= section_number <= len(result.sections)):
        raise IndexError(
            f"section {section_number} is out of range -- this essay has "
            f"{len(result.sections)} section(s) (1..{len(result.sections)})"
        )
    if not (instruction or "").strip():
        raise EssaySpecError("a revision instruction must not be empty")

    chat_client = client if client is not None else vlm.get_client()
    emit = on_event or _noop_event
    index = section_number - 1
    spec = _result_to_spec(result, use_kb=use_kb, attachments=attachments)
    outline = _result_to_outline(result)
    per_section = words_per_section(result.target_words, len(result.sections))

    # The other sections' summaries give the revision the same continuity the
    # original write had (minus the section being replaced).
    prior_summaries = [
        f"{s.heading}: {s.summary or summarize_section(s.text)}"
        for i, s in enumerate(result.sections)
        if i != index
    ]

    emit(EssayEvent(
        stage="section_start", index=section_number, total=len(result.sections),
        heading=result.sections[index].heading,
    ))
    generated = await generate_section(
        spec, outline, index,
        prior_summaries=prior_summaries,
        per_section_words=per_section,
        client=chat_client,
        revise_instruction=instruction.strip(),
        current_text=result.sections[index].text,
    )
    emit(EssayEvent(
        stage="section_done", index=section_number, total=len(result.sections),
        heading=result.sections[index].heading,
    ))

    new_sections = list(result.sections)
    new_sections[index] = EssaySection(
        heading=generated.heading, focus=generated.focus,
        text=generated.text, summary=generated.summary,
    )
    # Merge the revision's grounding sources into the essay's (deduped in the
    # payload) so a source newly drawn on by the revised section is listed.
    merged_sources = list(result.sources) + list(generated.sources)
    log.info(
        "essay revision: section %d '%s' rewritten (%d words%s)",
        section_number, generated.heading, count_words(generated.text),
        ", grounded" if generated.grounded else "",
    )
    return EssayResult(
        title=result.title,
        thesis=result.thesis,
        essay_type=result.essay_type,
        essay_type_display=result.essay_type_display,
        target_words=result.target_words,
        tone=result.tone,
        extra_instructions=result.extra_instructions,
        sections=new_sections,
        sources=merged_sources,
        outline_grounded=result.outline_grounded,
        outline_model_authored=result.outline_model_authored,
        use_kb=spec.use_kb,
        attachments_used=list(result.attachments_used)
        + [n for n in generated.attachments_used if n not in result.attachments_used],
        topic=result.topic,
    )


# ===========================================================================
# Wire (request) models
# ===========================================================================


class EssayRequest(BaseModel):
    """`{topic, essay_type, target_words, tone, extra_instructions}` -- the
    shape `PHASE_1_TEXT_HUB.md` Task 1.5 specifies -- plus `use_kb`, the
    "Use Knowledge Base" switch (null -> `config.TEXT_HUB_KB_DEFAULT_ON`, off).
    Files attached to the Essay Writer are always used."""

    topic: str
    essay_type: Optional[str] = None
    target_words: Optional[int] = None
    tone: Optional[str] = None
    extra_instructions: Optional[str] = None
    use_kb: Optional[bool] = None


class ReviseRequest(BaseModel):
    """A "revise section N: <instruction>" follow-up. Either send the raw
    `command` string (parsed with `parse_revise_command`) or the explicit
    `section_index` (1-based) + `instruction` fields."""

    command: Optional[str] = None
    section_index: Optional[int] = Field(default=None, ge=1)
    instruction: Optional[str] = None
    # null -> keep the essay's own "Use Knowledge Base" setting.
    use_kb: Optional[bool] = None
