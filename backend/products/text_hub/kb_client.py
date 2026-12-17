"""kb_client.py -- Text Hub's Knowledge Base grounding layer (Task 1.3).

`01_PROJECT_DESIGN.md` §3.2 "Knowledge-Base grounding with fallback" and
§8.2 "Query". This is the ONE grounding entry point every Text Hub feature
calls before it generates -- the chatbot today (Task 1.2 chat path),
Translation / Essay / Novel later (Tasks 1.4-1.6). It sits on top of the
shared Knowledge Base (`backend/knowledge_base`); Text Hub keeps no index of
its own.

The contract is a single function:

    ground(query, budget_tokens) -> GroundingResult

which:

1. **Queries the shared KB** -- `kb_service.get_kb().query(query, k)`.
2. **Applies a relevance threshold** -- a hit whose bge-m3 cosine is below
   `config.TEXT_HUB_KB_MIN_SCORE` is dropped (with a visual pack on, a hit only
   that pack found is kept when its document has a hit over the floor; see
   `_over_floor`). When the KB is EMPTY, or nothing
   clears the threshold, `ground()` returns an EMPTY grounding
   (`grounded=False`, no context, no sources) so the caller proceeds
   **model-only with zero user-visible difference** -- the automatic fallback
   the design doc asks for. Chat and essays call it only when the user has
   switched the Knowledge Base on (`config.TEXT_HUB_KB_DEFAULT_ON`, off).
3. **Assembles a bounded context block** from the surviving hits -- retrieved
   text chunks tagged with their **source names** (and a page/timecode
   locator when present), and for image / video-keyframe / PDF-page hits the
   **actual original files** (resolved via `kb.resolve_media`, read into
   base64 `data:` URLs) so the VLM answers grounded on the real pixels, not
   just the caption (§8.2). Text is capped to `budget_tokens`; attached images
   are capped to what the VLM memory guard still allows (`max_images`), so a
   grounded prompt never busts the 16GB per-prompt image budget.
4. **Returns source metadata** (`GroundingResult.source_payload`) so the UI can
   render the small "grounded on: X" chips.

`GroundingResult.apply_to_messages()` does the wiring: it folds the context
block and the KB image parts INTO the current user message (the model reads
the retrieved context immediately before the question, and the KB images ride
in a user-role message where Qwen2.5-VL expects them). It never mutates the
stored session history -- only the message list sent to the VLM for this one
turn -- so nothing about grounding is persisted, and a not-grounded result is
a transparent no-op copy.

Sandbox note (`dev_phases/01_SANDBOX_WORKFLOW.md`): every branch here is pure
Python over the real FAISS store + `resolve_media`, so it runs FOR REAL in the
sandbox against the mock embedder / mock VLM. Only the *quality* of retrieval
(real bge-m3 semantics) and the *quality* of the grounded answer (real
Qwen2.5-VL) are deferred to Phase 8 (docs/DEFERRED_VERIFICATION.md) -- the
grounding mechanism, the threshold fallback, the context assembly, the media
attachment, and the source attribution are all verified here.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

from backend import config, vlm
from backend.knowledge_base import kb_service

log = logging.getLogger("offline_ai.text_hub.kb_client")

# Hit media types whose ORIGINAL file is an image we can attach to the VLM
# prompt (via resolve_media -> media_path). A plain "text"/"audio_segment"
# hit contributes its text only.
_VISUAL_MEDIA_TYPES = frozenset({"image", "video_keyframe", "pdf_page"})

# The instruction that heads the grounded context block. Stable + recognizable
# so tests and the demo can assert the grounded prompt carries it (and so a
# reader of a server log can see exactly what the model was told to do).
GROUNDING_INSTRUCTION = (
    "Answer the user's question using the retrieved context from their "
    "Knowledge Base below. Prefer this context when it is relevant and cite "
    "the source name(s) you draw on. If the context does not cover the "
    "question, say so briefly and answer from your own knowledge."
)


# ---------------------------------------------------------------------------
# Value types
# ---------------------------------------------------------------------------


@dataclass
class GroundingSource:
    """One attributed source behind a grounded answer -- what a "grounded on:
    X" chip renders. `name` is the human display name (the original uploaded
    filename); `detail` is a short locator (page / timecode) when the KB
    recorded one; `has_media` is True when the actual image/frame was attached
    to the VLM prompt (not just the caption text)."""

    doc_id: str
    name: str
    media_type: str
    score: float
    chunk_index: int = 0
    detail: str = ""
    has_media: bool = False

    def to_public(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "name": self.name,
            "media_type": self.media_type,
            "score": round(float(self.score), 4),
            "detail": self.detail,
            "has_media": self.has_media,
        }


@dataclass
class GroundingResult:
    """The outcome of grounding one query.

    `grounded` is False for the fallback path (empty KB / nothing over the
    threshold): `context_block` is "", `image_data_urls` and `sources` are
    empty, and `apply_to_messages()` returns the messages unchanged -- the
    caller generates model-only with no user-visible difference. When
    `grounded` is True, `context_block` is the assembled text context,
    `image_data_urls` are the KB image `data:` URLs to attach, and `sources`
    carries the attribution for the UI chips (`source_payload`).
    """

    grounded: bool
    context_block: str = ""
    image_data_urls: List[str] = field(default_factory=list)
    sources: List[GroundingSource] = field(default_factory=list)
    hits: List[dict] = field(default_factory=list)
    considered: int = 0  # hits the KB returned before threshold filtering

    @property
    def source_payload(self) -> List[dict]:
        """The source metadata the SSE stream / UI consumes for the chips."""
        return [s.to_public() for s in self.sources]

    def source_names(self) -> List[str]:
        """Unique, order-preserving display names (a quick 'grounded on: a, b')."""
        seen: set = set()
        names: List[str] = []
        for source in self.sources:
            if source.name not in seen:
                seen.add(source.name)
                names.append(source.name)
        return names

    def apply_to_messages(self, messages: Sequence[dict]) -> List[dict]:
        """Return a grounded COPY of `messages` for this turn.

        The context block is prepended to the last user message's text and the
        KB image parts are appended to it, so the model reads the retrieved
        context immediately before the question and sees the retrieved images.
        A not-grounded result (or a message list with no user turn) is a
        transparent no-op copy -- the model-only path is byte-identical to
        having never called `ground()`.
        """
        out = [dict(message) for message in messages]
        if not self.grounded or not out:
            return out
        for index in range(len(out) - 1, -1, -1):
            if out[index].get("role") == "user":
                out[index] = _augment_user_message(
                    out[index], self.context_block, self.image_data_urls
                )
                return out
        # No user turn to attach to (unusual) -- fall back to a leading
        # user-role context message so the grounding still reaches the model.
        out.insert(
            0, vlm.make_image_message(self.context_block, *self.image_data_urls)
        )
        return out


def _empty(considered: int = 0) -> GroundingResult:
    """The model-only fallback result (grounded=False)."""
    return GroundingResult(grounded=False, considered=considered)


# ---------------------------------------------------------------------------
# The grounding entry point
# ---------------------------------------------------------------------------


def ground(
    query: str,
    budget_tokens: int,
    *,
    kb: Optional[kb_service.KnowledgeBase] = None,
    k: Optional[int] = None,
    min_score: Optional[float] = None,
    max_images: Optional[int] = None,
) -> GroundingResult:
    """Ground `query` on the shared Knowledge Base within `budget_tokens`.

    Args:
        query: the user's text to retrieve on. Blank -> model-only (no-op).
        budget_tokens: the token budget for the assembled TEXT context (images
            are budgeted separately by `max_images`). Converted to a character
            budget via `config.KB_CHARS_PER_TOKEN`.
        kb: the KnowledgeBase to query (defaults to the app singleton; injectable
            so tests run against an isolated store / a fake KB).
        k: how many hits to retrieve before threshold + budget filtering
            (default `config.TEXT_HUB_KB_QUERY_K`).
        min_score: the relevance floor (default `config.TEXT_HUB_KB_MIN_SCORE`);
            hits below it are dropped.
        max_images: how many KB images may be attached (default
            `config.VLM_MAX_IMAGES_PER_PROMPT`). The caller passes the budget
            REMAINING after any user-dropped images so the memory guard is
            never busted.

    Returns a `GroundingResult`; `grounded=False` is the automatic model-only
    fallback (empty KB, nothing over the threshold, a blank query, or a KB
    error -- grounding never breaks generation).
    """
    query = (query or "").strip()
    if not query:
        return _empty()

    kb = kb if kb is not None else kb_service.get_kb()
    top_k = int(k if k is not None else config.TEXT_HUB_KB_QUERY_K)
    threshold = float(
        min_score if min_score is not None else config.TEXT_HUB_KB_MIN_SCORE
    )
    image_budget = (
        config.VLM_MAX_IMAGES_PER_PROMPT if max_images is None else int(max_images)
    )

    try:
        hits = kb.query(query, top_k)
    except Exception:  # noqa: BLE001 -- grounding must never break generation
        log.exception("KB grounding query failed -- falling back to model-only")
        return _empty()

    considered = len(hits)
    kept = _over_floor(hits, threshold)
    if not kept:
        # Empty KB, or only weak/irrelevant matches -> model-only, no visible diff.
        log.info(
            "KB grounding: %d hit(s) considered, none >= %.2f -- model-only",
            considered, threshold,
        )
        return _empty(considered)

    # Resolve the ORIGINAL image/keyframe/page files so we can attach real
    # pixels (not just captions). A failure degrades to text-only grounding.
    try:
        kept = kb.resolve_media(kept)
    except Exception:  # noqa: BLE001 -- degrade to text-only, never fail
        log.exception("resolve_media failed -- grounding on retrieved text only")

    # Assemble the context. Any unexpected failure here degrades to model-only
    # rather than breaking the chat (grounding is an enhancement, never a hard
    # dependency of generation).
    try:
        context_block, images, sources = _assemble(
            kb, kept, budget_tokens=budget_tokens, image_budget=image_budget
        )
    except Exception:  # noqa: BLE001 -- model-only fallback, never propagate
        log.exception("KB grounding assembly failed -- falling back to model-only")
        return _empty(considered)
    log.info(
        "KB grounding: %d/%d hit(s) over %.2f -> %d source(s), %d image(s) attached",
        len(sources), considered, threshold, len(sources), len(images),
    )
    return GroundingResult(
        grounded=True,
        context_block=context_block,
        image_data_urls=images,
        sources=sources,
        hits=kept,
        considered=considered,
    )


def _text_cosine(hit: dict) -> Optional[float]:
    """The hit's bge-m3 cosine. A blended hit (visual pack on) carries it in
    `cosine` -- its `score` is a fused rank -- and None when only a visual pack
    found it; a plain text-search hit's `score` IS the cosine (KI-032)."""
    if "cosine" in hit:
        return None if hit["cosine"] is None else float(hit["cosine"])
    return float(hit.get("score", 0.0))


def _over_floor(hits: Sequence[dict], threshold: float) -> List[dict]:
    """The hits that clear the relevance floor, in their retrieval order.

    A hit passes on its bge-m3 cosine. A hit that a visual pack surfaced
    (SigLIP image/keyframe, ColQwen page) passes when ANOTHER hit from the
    SAME document passed on cosine: a PDF's page image grounds alongside its
    relevant text, a video's keyframe alongside its relevant transcript.
    Visual scores never meet the floor directly (a different, uncalibrated
    scale, and the visual channels return their top-k unconditionally), so
    an unrelated document's images never ride along (KI-032)."""

    def on_cosine(hit: dict) -> bool:
        cosine = _text_cosine(hit)
        return cosine is not None and cosine >= threshold

    passed_docs = {hit.get("doc_id") for hit in hits if on_cosine(hit)}
    kept = []
    for hit in hits:
        sources = (hit.get("metadata") or {}).get("retrieval_sources") or ()
        visual = any(source != "text" for source in sources)
        if on_cosine(hit) or (visual and hit.get("doc_id") in passed_docs):
            kept.append(hit)
    return kept


# ---------------------------------------------------------------------------
# Context assembly
# ---------------------------------------------------------------------------


def _assemble(
    kb: kb_service.KnowledgeBase,
    hits: Sequence[dict],
    *,
    budget_tokens: int,
    image_budget: int,
) -> tuple[str, List[str], List[GroundingSource]]:
    """Build the (context_block, image_data_urls, sources) triple from the
    surviving hits (already sorted by score desc). Text is packed until the
    character budget derived from `budget_tokens` is spent; images are attached
    for visual hits until `image_budget` is spent. The first hit is always
    included (truncated if it alone exceeds the budget) so a non-empty `kept`
    always yields a non-empty grounding."""
    char_budget = max(1, int(budget_tokens)) * max(1, config.KB_CHARS_PER_TOKEN)
    entries: List[str] = []
    images: List[str] = []
    sources: List[GroundingSource] = []
    used_chars = 0

    for hit in hits:
        remaining = char_budget - used_chars
        if entries and remaining <= 0:
            break  # text budget spent (but we always keep the first hit)

        text = (hit.get("chunk_text") or "").strip()
        if remaining > 0 and len(text) > remaining:
            text = text[:remaining].rstrip() + "…"  # ellipsis
        used_chars += len(text)

        media_type = hit.get("media_type", "text")
        name = _display_name(kb, hit)
        detail = _locator(hit)

        # Attach the real image for a visual hit while the image budget lasts.
        attached = False
        if len(images) < image_budget and media_type in _VISUAL_MEDIA_TYPES:
            media_path = hit.get("media_path")
            if media_path:
                try:
                    images.append(vlm.image_file_to_data_url(media_path))
                    attached = True
                except Exception:  # noqa: BLE001 -- caption still grounds the hit
                    log.warning(
                        "could not attach KB media %s (grounding on caption "
                        "only)", media_path, exc_info=True,
                    )

        index = len(entries) + 1
        label = _source_label(index, name, detail, attached)
        entries.append(f"{label}\n{text}" if text else label)
        sources.append(
            GroundingSource(
                doc_id=hit.get("doc_id", ""),
                name=name,
                media_type=media_type,
                score=float(hit.get("score", 0.0)),
                chunk_index=int(hit.get("chunk_index", 0)),
                detail=detail,
                has_media=attached,
            )
        )

    context_block = (
        f"{GROUNDING_INSTRUCTION}\n\n{config.KB_GROUNDING_PROMPT_MARKER}\n"
        + "\n\n".join(entries)
    )
    return context_block, images, sources


def _source_label(index: int, name: str, detail: str, attached: bool) -> str:
    parts = [f"source: {name}"]
    if detail:
        parts.append(detail)
    if attached:
        parts.append("image attached below")
    return f"[{index}] ({' · '.join(parts)})"


def _display_name(kb: kb_service.KnowledgeBase, hit: dict) -> str:
    """The best human-readable source name for a hit's chip / attribution: the
    original uploaded filename from the KB manifest, falling back to the stored
    file's basename, then the doc id."""
    doc_id = hit.get("doc_id")
    if doc_id:
        try:
            record = kb.get_doc(doc_id)
        except Exception:  # noqa: BLE001 -- naming must never break grounding
            record = None
        if record is not None and getattr(record, "original_filename", ""):
            return record.original_filename
    source_file = hit.get("source_file")
    if source_file:
        return Path(source_file).name
    return doc_id or "Knowledge Base"


def _locator(hit: dict) -> str:
    """A short locator string for a hit: page for documents, a timecode for
    video keyframes / audio segments. Empty when the KB recorded none."""
    meta = hit.get("metadata") or {}
    page = meta.get("page")
    if page is not None:
        return f"p.{page}"
    timecode = meta.get("timecode")
    if timecode is None:
        timecode = meta.get("start")
    if timecode is not None:
        try:
            return _format_timecode(float(timecode))
        except (TypeError, ValueError):
            return ""
    return ""


def _format_timecode(seconds: float) -> str:
    total = int(round(seconds))
    return f"{total // 60}:{total % 60:02d}"


# ---------------------------------------------------------------------------
# Message wiring (used by apply_to_messages)
# ---------------------------------------------------------------------------


def _augment_user_message(
    message: dict, context_block: str, image_urls: Sequence[str]
) -> dict:
    """Fold the grounding into one user message: prepend the context block to
    its text and append the KB image parts. Preserves any text the user typed
    and any images they dropped (those stay ahead of the KB images)."""
    role = message.get("role", "user")
    content = message.get("content")
    existing_text = ""
    existing_images: List[dict] = []
    if isinstance(content, str):
        existing_text = content
    elif isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text":
                existing_text = part.get("text", "")
            elif part.get("type") == "image_url":
                existing_images.append(part)

    grounded_text = _compose_prompt(context_block, existing_text)
    new_content: List[dict] = [{"type": "text", "text": grounded_text}]
    new_content.extend(existing_images)
    for url in image_urls:
        new_content.append({"type": "image_url", "image_url": {"url": url}})
    return {"role": role, "content": new_content}


def _compose_prompt(context_block: str, user_text: str) -> str:
    """The grounded user turn: the retrieved context first, then the question."""
    question = user_text.strip() or "Please answer using the context above."
    return f"{context_block}\n\n{config.KB_GROUNDING_QUESTION_LABEL}\n{question}"
