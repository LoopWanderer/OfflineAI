"""layout.py -- render the story to a picture-book PDF with reportlab (Task 6.4).

`01_PROJECT_DESIGN.md` §7.2 item 6 + `dev_phases/PHASE_6_ATELIER.md` Task 6.4:
"reportlab PDF: picture-book layout (image + text per page), cover, title page;
bundled fonts". This module is PURE PYTHON over `reportlab`, so -- per
`dev_phases/01_SANDBOX_WORKFLOW.md` §3 ("Pillow/reportlab/python-pptx rendering
... runs FOR REAL in the sandbox") -- the ENTIRE PDF path is exercised here for
real: a genuine, openable multi-page PDF with a cover, a title page, and one
image+text page per story page. Nothing about the PDF is mocked; only the
illustration QUALITY that fills it is a Phase-8 concern.

**Bundled fonts (no downloads).** The layout uses reportlab's built-in Type-1
font families -- Helvetica (titles) and Times-Roman (body) -- which ship inside
the `reportlab` wheel and are embedded/handled by the PDF viewer with NO external
font file to fetch. That satisfies "bundled fonts; no downloads": a Storyforge
PDF renders identically offline on any machine without a font install. (A future
custom .ttf can be registered via `pdfmetrics.registerFont` without changing the
call sites -- see `_BODY_FONT`/`_TITLE_FONT`.)

Missing page images are handled gracefully (a soft placeholder panel with the
page text), so the book exports at any point in the page-by-page review -- the
user need not have illustrated every page first.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from backend.products.atelier.storyforge_studio import story as story_mod

log = logging.getLogger("offline_ai.atelier.storyforge.layout")

# reportlab is a REAL sandbox dependency (§3 of the sandbox workflow). Import it
# lazily so a bare `layout` import (helpers/constants) does not require it, and
# so a clear error is raised if the wheel is ever absent.
try:  # pragma: no cover - import guard
    from reportlab.lib.pagesizes import A4  # noqa: F401  (referenced in docstring math)
    from reportlab.lib.units import inch
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfbase.pdfmetrics import stringWidth
    from reportlab.pdfgen import canvas

    _REPORTLAB_IMPORT_ERROR: Optional[Exception] = None
except Exception as exc:  # pragma: no cover - only when the wheel is missing
    canvas = None  # type: ignore[assignment]
    inch = 72.0  # type: ignore[assignment]
    _REPORTLAB_IMPORT_ERROR = exc


# Built-in Type-1 fonts (ship inside the reportlab wheel; no font file needed).
_TITLE_FONT = "Helvetica-Bold"
_BODY_FONT = "Times-Roman"
_META_FONT = "Helvetica"

# A pleasant square-ish picture-book page (points; 1 inch = 72pt). Portrait,
# image on top, text below -- the classic childbook proportion.
_PAGE_W = 7.5 * 72.0   # 540pt
_PAGE_H = 9.0 * 72.0   # 648pt
_MARGIN = 0.6 * 72.0

# Soft palette (RGB 0..1) -- warm, storybook-friendly, theme-neutral.
_INK = (0.15, 0.16, 0.20)
_MUTED = (0.42, 0.44, 0.50)
_ACCENT = (0.20, 0.42, 0.62)
_PANEL = (0.94, 0.93, 0.90)
_PAGE_BG = (0.996, 0.992, 0.976)


class LayoutError(RuntimeError):
    """Raised when the PDF cannot be built (e.g. reportlab missing)."""


def reportlab_available() -> bool:
    """True iff reportlab imported (it is a required sandbox dep, so this is a
    guard against a broken install, not a capability gate)."""
    return canvas is not None


# ---------------------------------------------------------------------------
# Text wrapping (measured against the chosen font, so lines never overflow)
# ---------------------------------------------------------------------------


def _wrap(text: str, font: str, size: float, max_width: float) -> List[str]:
    """Greedy word-wrap `text` to `max_width` points at `font`/`size`. Falls
    back to hard-splitting a single word longer than the line."""
    words = (text or "").split()
    lines: List[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if stringWidth(candidate, font, size) <= max_width or not current:
            # A single word wider than the line: hard-split it.
            if not current and stringWidth(word, font, size) > max_width:
                piece = ""
                for ch in word:
                    if stringWidth(piece + ch, font, size) <= max_width or not piece:
                        piece += ch
                    else:
                        lines.append(piece)
                        piece = ch
                current = piece
            else:
                current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _draw_wrapped(
    c: "canvas.Canvas",
    text: str,
    *,
    x: float,
    top: float,
    width: float,
    font: str,
    size: float,
    leading: float,
    color=_INK,
    align: str = "left",
    max_lines: Optional[int] = None,
) -> float:
    """Draw wrapped `text` starting at baseline `top`, returning the y of the
    next line below the block."""
    c.setFont(font, size)
    c.setFillColorRGB(*color)
    lines = _wrap(text, font, size, width)
    if max_lines is not None and len(lines) > max_lines:
        lines = lines[:max_lines]
        if lines:
            lines[-1] = lines[-1].rstrip() + "…"
    y = top
    for line in lines:
        if align == "center":
            lw = stringWidth(line, font, size)
            c.drawString(x + (width - lw) / 2.0, y, line)
        else:
            c.drawString(x, y, line)
        y -= leading
    return y


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------


def _image_reader(png_bytes: bytes) -> "ImageReader":
    return ImageReader(io.BytesIO(png_bytes))


def _draw_image_fit(
    c: "canvas.Canvas", png_bytes: bytes, *, x: float, y: float, w: float, h: float
) -> None:
    """Draw the image scaled to FIT the (x, y, w, h) box, preserving aspect and
    centering. Falls back to a soft panel if the image can't be read."""
    try:
        reader = _image_reader(png_bytes)
        iw, ih = reader.getSize()
        scale = min(w / iw, h / ih) if iw and ih else 1.0
        dw, dh = iw * scale, ih * scale
        c.drawImage(
            reader, x + (w - dw) / 2.0, y + (h - dh) / 2.0, dw, dh,
            preserveAspectRatio=True, mask="auto",
        )
    except Exception as exc:  # noqa: BLE001 - a bad image must not break the book
        log.warning("storyforge layout: unreadable page image (%s) -- placeholder", exc)
        _draw_panel(c, x, y, w, h, "illustration pending")


def _draw_panel(c: "canvas.Canvas", x: float, y: float, w: float, h: float, label: str) -> None:
    c.setFillColorRGB(*_PANEL)
    c.roundRect(x, y, w, h, 10, stroke=0, fill=1)
    c.setFillColorRGB(*_MUTED)
    c.setFont(_META_FONT, 11)
    lw = stringWidth(label, _META_FONT, 11)
    c.drawString(x + (w - lw) / 2.0, y + h / 2.0, label)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------


def _fill_page_bg(c: "canvas.Canvas") -> None:
    c.setFillColorRGB(*_PAGE_BG)
    c.rect(0, 0, _PAGE_W, _PAGE_H, stroke=0, fill=1)


def _draw_cover(c: "canvas.Canvas", story: Dict[str, Any], cover_png: Optional[bytes]) -> None:
    _fill_page_bg(c)
    inner = _PAGE_W - 2 * _MARGIN
    # Cover image fills the upper two-thirds.
    img_h = _PAGE_H * 0.60
    img_y = _PAGE_H - _MARGIN - img_h
    if cover_png:
        _draw_image_fit(c, cover_png, x=_MARGIN, y=img_y, w=inner, h=img_h)
    else:
        _draw_panel(c, _MARGIN, img_y, inner, img_h, "cover illustration")
    # Title block below.
    title = story.get("title") or "A Storyforge Book"
    _draw_wrapped(
        c, title, x=_MARGIN, top=img_y - 0.6 * 72.0, width=inner,
        font=_TITLE_FONT, size=26, leading=30, color=_INK, align="center",
    )
    fmt = story.get("format", "")
    mood = story.get("mood", "")
    subtitle = " ".join(w for w in [f"A {mood}" if mood else "A", f"{fmt} story"] if w).strip()
    c.setFillColorRGB(*_ACCENT)
    c.setFont(_META_FONT, 13)
    sw = stringWidth(subtitle, _META_FONT, 13)
    c.drawString(_MARGIN + (inner - sw) / 2.0, img_y - 1.4 * 72.0, subtitle)
    c.showPage()


def _draw_title_page(c: "canvas.Canvas", story: Dict[str, Any]) -> None:
    _fill_page_bg(c)
    inner = _PAGE_W - 2 * _MARGIN
    y = _PAGE_H - _MARGIN - 0.4 * 72.0
    y = _draw_wrapped(
        c, story.get("title") or "A Storyforge Book",
        x=_MARGIN, top=y, width=inner, font=_TITLE_FONT, size=22, leading=27, color=_INK,
    )
    y -= 14
    age = story.get("audience_age")
    meta = f"A {story.get('mood', '')} {story.get('format', '')} story".strip()
    if age:
        meta += f" · for age {age}"
    c.setFillColorRGB(*_ACCENT)
    c.setFont(_META_FONT, 12)
    c.drawString(_MARGIN, y, meta)
    y -= 30
    premise = (story.get("premise") or "").strip()
    if premise:
        c.setFillColorRGB(*_MUTED)
        c.setFont(_META_FONT, 11)
        c.drawString(_MARGIN, y, "Premise")
        y -= 18
        y = _draw_wrapped(
            c, premise, x=_MARGIN, top=y, width=inner,
            font=_BODY_FONT, size=13, leading=18, color=_INK,
        )
        y -= 20
    characters = story.get("characters") or []
    if characters:
        c.setFillColorRGB(*_MUTED)
        c.setFont(_META_FONT, 11)
        c.drawString(_MARGIN, y, "Characters")
        y -= 18
        for ch in characters:
            name = (ch.get("name") or "").strip() or "(unnamed)"
            desc = (ch.get("canonical_description") or "").strip()
            c.setFillColorRGB(*_INK)
            c.setFont(_TITLE_FONT, 12)
            c.drawString(_MARGIN, y, name)
            y -= 16
            if desc:
                y = _draw_wrapped(
                    c, desc, x=_MARGIN + 12, top=y, width=inner - 12,
                    font=_BODY_FONT, size=10.5, leading=14, color=_MUTED, max_lines=3,
                )
            y -= 10
            if y < _MARGIN + 60:
                break
    c.showPage()


def _draw_story_page(
    c: "canvas.Canvas", page: Dict[str, Any], png_bytes: Optional[bytes], number: int
) -> None:
    _fill_page_bg(c)
    inner = _PAGE_W - 2 * _MARGIN
    # Image occupies the top ~62% of the usable height.
    img_h = (_PAGE_H - 2 * _MARGIN) * 0.62
    img_y = _PAGE_H - _MARGIN - img_h
    if png_bytes:
        _draw_image_fit(c, png_bytes, x=_MARGIN, y=img_y, w=inner, h=img_h)
    else:
        _draw_panel(c, _MARGIN, img_y, inner, img_h, "illustration pending")
    # Text below the image.
    text_top = img_y - 0.35 * 72.0
    _draw_wrapped(
        c, page.get("text") or "", x=_MARGIN, top=text_top, width=inner,
        font=_BODY_FONT, size=14, leading=20, color=_INK,
    )
    # Page number, centered at the foot.
    c.setFillColorRGB(*_MUTED)
    c.setFont(_META_FONT, 10)
    label = str(number)
    lw = stringWidth(label, _META_FONT, 10)
    c.drawString(_PAGE_W / 2.0 - lw / 2.0, _MARGIN * 0.5, label)
    c.showPage()


# ---------------------------------------------------------------------------
# The public builder
# ---------------------------------------------------------------------------


def build_book_pdf(
    story: Dict[str, Any],
    page_images: Dict[int, bytes],
    *,
    out_path: Path,
    cover_image: Optional[bytes] = None,
) -> Path:
    """Render `story` to a picture-book PDF at `out_path`: a cover, a title page,
    then one image+text page per story page. `page_images` maps a page index to
    its PNG bytes (missing pages get a soft placeholder). `cover_image` defaults
    to the first available page image. Returns `out_path`."""
    if not reportlab_available():  # pragma: no cover - only when wheel missing
        raise LayoutError(
            f"reportlab is required to build the storybook PDF but did not import: "
            f"{_REPORTLAB_IMPORT_ERROR}"
        )
    errors = story_mod.validate_story(story)
    if errors:
        raise LayoutError(f"cannot lay out an invalid story: {errors[:3]}")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pages = sorted(story.get("pages", []), key=lambda p: int(p.get("index", 0)))

    if cover_image is None:
        for p in pages:
            img = page_images.get(int(p.get("index", -1)))
            if img:
                cover_image = img
                break

    c = canvas.Canvas(str(out_path), pagesize=(_PAGE_W, _PAGE_H))
    c.setTitle(story.get("title") or "Storyforge Book")
    c.setAuthor("OFFLINE AI — Storyforge Studio")

    _draw_cover(c, story, cover_image)
    _draw_title_page(c, story)
    for i, page in enumerate(pages):
        png = page_images.get(int(page.get("index", i)))
        _draw_story_page(c, page, png, number=i + 1)
    c.save()

    log.info(
        "storyforge layout: built '%s' -- %d story page(s) + cover + title (%d bytes)",
        out_path.name, len(pages), out_path.stat().st_size,
    )
    return out_path
