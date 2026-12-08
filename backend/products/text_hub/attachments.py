"""attachments.py -- files attached straight into the Chatbot or the Essay Writer.

The owner asked (2026-12-08) to upload files directly into the Chatbot and the
Essay Writer, without first adding them to the Knowledge Base. These attachments
are SESSION-ONLY, unlike the KB:

  * parsed ONCE on upload (documents -> text; images -> a data URL), then held
    in the ephemeral `SessionStore` under the `text_hub` product, so they are
    wiped with everything else when the user leaves Text Hub;
  * kept per FEATURE (`chat`, `essay`), so a file attached to the chat never
    leaks into an essay and vice versa;
  * independent of the Knowledge Base toggle: an attached file is always used
    by the feature it was attached to.

Each chat turn / essay call gets an EXCERPT of the attached documents that fits
a token budget (`excerpt_block`): every document whole when they all fit, else
the passages that best match the query, picked by a plain lexical score (no
model needed, so it behaves the same in mock and real mode). Small files, such
as a song's lyrics, always go in whole.

Parsing reuses the Knowledge Base's own parsers (pdfplumber/pypdf for PDF,
python-docx for DOCX) so a document reads the same here as in the KB.

Pure Python over the session store; the router lives in `service.py`.
"""

from __future__ import annotations

import base64
import html
import io
import logging
import math
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from backend import config, session

log = logging.getLogger("offline_ai.text_hub.attachments")

PRODUCT_ID = "text_hub"
SCOPE_CHAT = "chat"
SCOPE_ESSAY = "essay"
SCOPES = (SCOPE_CHAT, SCOPE_ESSAY)
# Images are accepted only where they persist sensibly across calls (the essay
# sends them with the outline and every section). The chat's per-message image
# drop already covers images there.
IMAGE_SCOPES = (SCOPE_ESSAY,)

_KIND_DOCUMENT = "document"
_KIND_IMAGE = "image"

_IMAGE_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
}

# The frame the excerpt block sits in (config, so the mock VLM can spot it).
ATTACHMENT_BLOCK_HEADER = config.TEXT_HUB_ATTACH_BLOCK_HEADER
ATTACHMENT_BLOCK_END = config.TEXT_HUB_ATTACH_BLOCK_END


class AttachmentError(ValueError):
    """A file that cannot be attached (type, size, count, unreadable)."""


@dataclass
class Attachment:
    """One attached file. `text` is the extracted document text (documents);
    `data_url` the image (images). `truncated` is True when the text was cut
    at `TEXT_HUB_ATTACH_MAX_CHARS`."""

    id: str
    name: str
    kind: str
    size_bytes: int
    text: str = ""
    data_url: str = ""
    truncated: bool = False
    pages: Optional[int] = None

    @property
    def chars(self) -> int:
        return len(self.text)

    def to_public(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "size_bytes": self.size_bytes,
            "chars": self.chars,
            "approx_tokens": approx_tokens(self.text),
            "truncated": self.truncated,
            "pages": self.pages,
            "preview": _preview(self.text) if self.kind == _KIND_DOCUMENT else "",
        }


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


# Chinese/Japanese/Korean characters: roughly one token EACH, not one per
# KB_CHARS_PER_TOKEN characters, so a CJK document is budgeted honestly and a
# "4000-token" excerpt can never be four times that in the real tokenizer.
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]")


def approx_tokens(text: str) -> int:
    """The no-tokenizer estimate used across the project (KB_CHARS_PER_TOKEN
    characters per token), with each CJK character counted as a token."""
    if not text:
        return 0
    cjk = len(_CJK_RE.findall(text))
    other = len(text) - cjk
    return int(math.ceil(other / float(config.KB_CHARS_PER_TOKEN) + cjk))


def _preview(text: str, limit: int = 160) -> str:
    flat = " ".join((text or "").split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


def _check_scope(scope: str) -> str:
    key = (scope or "").strip().lower()
    if key not in SCOPES:
        raise AttachmentError(f"unknown attachment target '{scope}' -- use one of {list(SCOPES)}")
    return key


def _session_key(scope: str) -> str:
    return f"text_hub_attachments:{scope}"


def _display_name(filename: str) -> str:
    name = Path(filename or "file").name.strip() or "file"
    return name[:120]


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_RTF_CONTROL_RE = re.compile(r"\\[a-zA-Z]+-?\d* ?|[{}]")


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-16"):
        try:
            text = data.decode(encoding)
            if encoding == "utf-16" and "\x00" in text:
                continue
            return text
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", errors="replace")


def _html_to_text(raw: str) -> str:
    text = _SCRIPT_RE.sub(" ", raw)
    text = re.sub(r"<\s*(br|/p|/div|/li|/h\d)\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = _TAG_RE.sub(" ", text)
    text = html.unescape(text)
    return re.sub(r"[ \t]+", " ", text)


def _rtf_to_text(raw: str) -> str:
    text = raw.replace("\\par", "\n")
    return _RTF_CONTROL_RE.sub("", text)


def _parse_pdf(data: bytes, store: session.SessionStore, name: str) -> tuple:
    from backend.knowledge_base import ingest

    path = store.save_upload(PRODUCT_ID, f"attach_{name}", data)
    try:
        pages = ingest._extract_pdf_pages(path)  # noqa: SLF001 -- reuse the KB parser
    finally:
        try:
            session.secure_delete_tree(path)
        except Exception:  # noqa: BLE001 -- the session wipe is the guarantee
            log.debug("text_hub: could not remove a parsed attachment", exc_info=True)
    parts = []
    for number, page_text in enumerate(pages, start=1):
        if page_text and page_text.strip():
            parts.append(f"[page {number}]\n{page_text.strip()}")
    return "\n\n".join(parts), len(pages)


def _parse_docx(data: bytes) -> str:
    import docx

    document = docx.Document(io.BytesIO(data))
    parts = [p.text for p in document.paragraphs if p.text and p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n\n".join(parts)


def parse_upload(
    filename: str, data: bytes, *, scope: str, store: Optional[session.SessionStore] = None
) -> Attachment:
    """Turn an uploaded file into an `Attachment` (not yet stored). Raises
    `AttachmentError` for an unsupported type, an empty/oversized file, or a
    document with no extractable text."""
    scope = _check_scope(scope)
    name = _display_name(filename)
    suffix = Path(name).suffix.lower()
    if not data:
        raise AttachmentError(f"'{name}' is empty")
    if len(data) > config.TEXT_HUB_ATTACH_MAX_BYTES:
        raise AttachmentError(
            f"'{name}' is {len(data) / 1e6:.1f} MB; the limit is "
            f"{config.TEXT_HUB_ATTACH_MAX_BYTES / 1e6:.0f} MB per file"
        )
    attachment_id = f"att-{uuid.uuid4().hex[:10]}"

    if suffix in config.TEXT_HUB_ATTACH_IMAGE_EXTENSIONS:
        if scope not in IMAGE_SCOPES:
            raise AttachmentError(
                "images go into the chat with the image button (they are sent with "
                "one message); attach documents here"
            )
        mime = _IMAGE_MIME.get(suffix, "image/png")
        data_url = f"data:{mime};base64," + base64.b64encode(data).decode("ascii")
        return Attachment(
            id=attachment_id, name=name, kind=_KIND_IMAGE, size_bytes=len(data), data_url=data_url,
        )

    if suffix not in config.TEXT_HUB_ATTACH_DOC_EXTENSIONS:
        allowed = ", ".join(config.TEXT_HUB_ATTACH_DOC_EXTENSIONS)
        if scope in IMAGE_SCOPES:
            allowed += ", " + ", ".join(config.TEXT_HUB_ATTACH_IMAGE_EXTENSIONS)
        raise AttachmentError(f"'{name}': unsupported file type '{suffix or '?'}' (supported: {allowed})")

    pages: Optional[int] = None
    try:
        if suffix == ".pdf":
            text, pages = _parse_pdf(data, store or session.get_store(), name)
        elif suffix == ".docx":
            text = _parse_docx(data)
        else:
            text = _decode_text(data)
            if suffix in (".html", ".htm", ".xml"):
                text = _html_to_text(text)
            elif suffix == ".rtf":
                text = _rtf_to_text(text)
    except AttachmentError:
        raise
    except Exception as exc:  # noqa: BLE001 -- a broken file is the user's error, not a crash
        log.info("text_hub: could not parse an attachment (%s): %s", suffix, type(exc).__name__)
        raise AttachmentError(f"could not read '{name}': {type(exc).__name__}") from exc

    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise AttachmentError(
            f"'{name}' has no extractable text (a scanned PDF needs OCR; add it to the "
            f"Knowledge Base as an image instead)"
        )
    truncated = len(text) > config.TEXT_HUB_ATTACH_MAX_CHARS
    if truncated:
        text = text[: config.TEXT_HUB_ATTACH_MAX_CHARS]
    return Attachment(
        id=attachment_id, name=name, kind=_KIND_DOCUMENT, size_bytes=len(data),
        text=text, truncated=truncated, pages=pages,
    )


# ---------------------------------------------------------------------------
# The per-feature list in the session store
# ---------------------------------------------------------------------------


def list_attachments(scope: str, store: Optional[session.SessionStore] = None) -> List[Attachment]:
    scope = _check_scope(scope)
    store = store or session.get_store()
    return list(store.get_result(PRODUCT_ID, _session_key(scope), None) or [])


def add_attachment(
    scope: str, attachment: Attachment, store: Optional[session.SessionStore] = None
) -> List[Attachment]:
    scope = _check_scope(scope)
    store = store or session.get_store()
    current = list_attachments(scope, store)
    if len(current) >= config.TEXT_HUB_ATTACH_MAX_FILES:
        raise AttachmentError(
            f"at most {config.TEXT_HUB_ATTACH_MAX_FILES} files can be attached here; "
            f"remove one first"
        )
    current.append(attachment)
    store.record_result(PRODUCT_ID, _session_key(scope), current)
    log.info(
        "text_hub: attached a %s to %s (%d file(s) now, %d chars)",
        attachment.kind, scope, len(current), attachment.chars,
    )
    return current


def remove_attachment(
    scope: str, attachment_id: str, store: Optional[session.SessionStore] = None
) -> bool:
    scope = _check_scope(scope)
    store = store or session.get_store()
    current = list_attachments(scope, store)
    kept = [a for a in current if a.id != attachment_id]
    if len(kept) == len(current):
        return False
    store.record_result(PRODUCT_ID, _session_key(scope), kept)
    return True


def clear_attachments(scope: str, store: Optional[session.SessionStore] = None) -> int:
    scope = _check_scope(scope)
    store = store or session.get_store()
    current = list_attachments(scope, store)
    store.record_result(PRODUCT_ID, _session_key(scope), [])
    return len(current)


# ---------------------------------------------------------------------------
# Picking what goes into a prompt
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_STOPWORDS = frozenset(
    """a an and are as at be but by for from has have i in is it its me my of on or
    our so that the their them then there these they this to was we what when where
    which who why will with you your about can could would should do does did not""".split()
)


def _terms(text: str) -> List[str]:
    """Lower-cased content words. A run of CJK characters (no spaces between
    words) becomes its overlapping character bigrams, so a CJK query can match
    a CJK passage."""
    out: List[str] = []
    for match in _WORD_RE.finditer(text or ""):
        word = match.group(0).lower()
        if _CJK_RE.search(word):
            chars = [c for c in word]
            if len(chars) == 1:
                out.append(word)
            else:
                out.extend(a + b for a, b in zip(chars, chars[1:]))
        elif word not in _STOPWORDS:
            out.append(word)
    return out


@dataclass
class _Passage:
    doc_index: int
    order: int
    name: str
    text: str
    score: float = 0.0


def _split_passages(text: str, size: int) -> List[str]:
    """Paragraph-aware split into pieces of at most ~`size` characters."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: List[str] = []
    current = ""
    for paragraph in paragraphs:
        while len(paragraph) > size:
            cut = paragraph.rfind(" ", 0, size)
            cut = cut if cut > size // 2 else size
            if current:
                pieces.append(current)
                current = ""
            pieces.append(paragraph[:cut].strip())
            paragraph = paragraph[cut:].strip()
        if current and len(current) + 2 + len(paragraph) > size:
            pieces.append(current)
            current = paragraph
        else:
            current = f"{current}\n\n{paragraph}" if current else paragraph
    if current:
        pieces.append(current)
    return pieces


def _score_passages(passages: List[_Passage], query: str) -> None:
    """A small BM25-style score: matching query terms, weighted by how rare the
    term is among the passages. Ties keep document order."""
    query_terms = set(_terms(query))
    if not query_terms or not passages:
        return
    term_sets = [set(_terms(p.text)) for p in passages]
    n = len(passages)
    for passage, terms in zip(passages, term_sets):
        score = 0.0
        for term in query_terms & terms:
            df = sum(1 for other in term_sets if term in other)
            score += math.log(1.0 + n / df)
        passage.score = score


@dataclass
class Excerpt:
    """What one prompt gets from the attachments: the text block (empty when
    nothing is attached) and which files it drew on."""

    block: str = ""
    used: List[str] = field(default_factory=list)
    whole: bool = True  # every attached document went in complete

    @property
    def has_content(self) -> bool:
        return bool(self.block)


def excerpt_block(
    attachments: Sequence[Attachment], query: str, budget_tokens: int
) -> Excerpt:
    """Build the reference block for one prompt from the attached DOCUMENTS
    (images are handled by `image_data_urls`). Everything goes in when it fits
    `budget_tokens`; otherwise the best-matching passages, in document order,
    with the first passage of each document kept when there is room (it usually
    names what the document is)."""
    documents = [a for a in attachments if a.kind == _KIND_DOCUMENT and a.text]
    if not documents:
        return Excerpt()
    budget = max(50, int(budget_tokens))

    def render(sections: Dict[int, List[str]], whole: bool) -> str:
        lines = [ATTACHMENT_BLOCK_HEADER]
        for index, doc in enumerate(documents):
            if index not in sections:
                continue
            label = f"[file: {doc.name}]" if whole else f"[file: {doc.name} -- excerpts]"
            lines.append(label)
            lines.append("\n...\n".join(sections[index]))
        lines.append(ATTACHMENT_BLOCK_END)
        return "\n\n".join(lines)

    total = sum(approx_tokens(d.text) for d in documents)
    if total <= budget:
        sections = {i: [d.text] for i, d in enumerate(documents)}
        return Excerpt(block=render(sections, True), used=[d.name for d in documents], whole=True)

    passages: List[_Passage] = []
    for index, doc in enumerate(documents):
        for order, piece in enumerate(_split_passages(doc.text, config.TEXT_HUB_ATTACH_PASSAGE_CHARS)):
            passages.append(_Passage(doc_index=index, order=order, name=doc.name, text=piece))
    _score_passages(passages, query)

    chosen: List[_Passage] = []
    used = 0
    # The opening passage of each document first, then by score.
    openers = [p for p in passages if p.order == 0]
    ranked = sorted(
        (p for p in passages if p.order != 0), key=lambda p: (-p.score, p.doc_index, p.order)
    )
    for passage in openers + ranked:
        if passage.order != 0 and passage.score <= 0 and chosen:
            break
        cost = approx_tokens(passage.text) + 4
        if used + cost > budget:
            if passage.order == 0:
                continue
            break
        chosen.append(passage)
        used += cost

    if not chosen:  # a single huge opening passage: cut it to the budget
        first = passages[0]
        keep = max(1, int(len(first.text) * (budget - 4) / max(1, approx_tokens(first.text))))
        chosen = [_Passage(first.doc_index, 0, first.name, first.text[:keep])]

    sections: Dict[int, List[str]] = {}
    for passage in sorted(chosen, key=lambda p: (p.doc_index, p.order)):
        sections.setdefault(passage.doc_index, []).append(passage.text)
    names = [documents[i].name for i in sorted(sections)]
    return Excerpt(block=render(sections, False), used=names, whole=False)


def image_data_urls(attachments: Sequence[Attachment], max_images: int) -> List[str]:
    """The attached images' data URLs, capped (the VLM memory guard's
    per-prompt image limit)."""
    if max_images <= 0:
        return []
    return [a.data_url for a in attachments if a.kind == _KIND_IMAGE and a.data_url][:max_images]


def fold_into_user_message(message: dict, excerpt: Excerpt) -> dict:
    """Return a copy of a user `message` with the excerpt placed ahead of the
    user's own text (any images in the message are kept)."""
    if not excerpt.has_content:
        return dict(message)
    content = message.get("content")
    prefix = f"{excerpt.block}\n\n"
    if isinstance(content, str):
        return {**message, "content": prefix + content}
    if isinstance(content, list):
        new_parts: List[dict] = []
        placed = False
        for part in content:
            if not placed and isinstance(part, dict) and part.get("type") == "text":
                new_parts.append({**part, "text": prefix + part.get("text", "")})
                placed = True
            else:
                new_parts.append(part)
        if not placed:
            new_parts.insert(0, {"type": "text", "text": excerpt.block})
        return {**message, "content": new_parts}
    return {**message, "content": excerpt.block}


def apply_to_messages(messages: Sequence[dict], excerpt: Excerpt) -> List[dict]:
    """Fold the excerpt into the LAST user message of a chat prompt."""
    out = [dict(m) for m in messages]
    if not excerpt.has_content:
        return out
    for index in range(len(out) - 1, -1, -1):
        if out[index].get("role") == "user":
            out[index] = fold_into_user_message(out[index], excerpt)
            return out
    out.append({"role": "user", "content": excerpt.block})
    return out
