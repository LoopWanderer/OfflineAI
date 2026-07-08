"""render_pptx.py -- render a validated deck to an editable .pptx (+ PDF).

`01_PROJECT_DESIGN.md` §7.2 item 5 + `dev_phases/PHASE_6_ATELIER.md` Task 6.3:
"python-pptx rendering with 2-3 clean built-in themes (bundled fonts/colors; no
downloads), speaker notes included, plus PDF export (via LibreOffice headless if
bundled, else a documented pptx-only fallback)".

This module is PURE PYTHON over `python-pptx` (+ an optional LibreOffice
subprocess for PDF), so -- per `dev_phases/01_SANDBOX_WORKFLOW.md` §3
("Pillow/reportlab/python-pptx rendering ... runs FOR REAL in the sandbox") --
the ENTIRE render path is exercised here for real: the .pptx is a genuine,
openable, EDITABLE file with real text boxes, real bullet paragraphs, and real
speaker notes; nothing about the deck file is mocked. The one capability-gated
step is PDF export, which shells out to a headless `soffice`/`libreoffice`; when
no such binary is on PATH the caller falls back to pptx-only with the honest
note (`config.PPT_MAKER_PDF_UNAVAILABLE_NOTE`).

Themes (§7.2 "2-3 clean built-in themes; bundled fonts/colors; no downloads")
are pure-data palettes in `config.PPT_MAKER_THEMES` -- background/title/body/
accent hex colors + font NAMES that ship with PowerPoint/LibreOffice. No font
file is downloaded; a viewer without a named font gets a close substitute, so a
deck is never broken by a missing font.

Design intent: the rendered deck is EDITABLE, not a flattened image. Every
string is a real text run the user can retype in PowerPoint/Impress; images
(from `slide_images.py`) are inserted as real picture shapes the user can move
or delete. That is what the Task-6.3 "Done when" ("opens correctly ... with
editable text, notes, and images") checks.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend import config
from backend.products.atelier.ppt_maker import outline as ol

log = logging.getLogger("offline_ai.atelier.ppt_maker.render")

# python-pptx is a REAL sandbox dependency (§3 of the sandbox workflow). Import
# it lazily so a bare `render_pptx` import for the theme/helpers does not require
# it (and so a clear error is raised if the wheel is ever absent).
try:  # pragma: no cover - import guard
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from pptx.util import Emu, Pt

    _PPTX_IMPORT_ERROR: Optional[Exception] = None
except Exception as exc:  # pragma: no cover - only when the wheel is missing
    Presentation = None  # type: ignore[assignment]
    _PPTX_IMPORT_ERROR = exc


# 16:9 widescreen, the modern default (EMU: 1 inch = 914400).
_SLIDE_WIDTH_EMU = 12192000   # 13.333 in
_SLIDE_HEIGHT_EMU = 6858000   # 7.5 in


class RenderError(RuntimeError):
    """Base class for everything this module raises."""


class PdfExportUnavailableError(RenderError):
    """No LibreOffice/`soffice` binary was found to convert the deck to PDF.
    The caller falls back to pptx-only with `config.PPT_MAKER_PDF_UNAVAILABLE_NOTE`."""


# ---------------------------------------------------------------------------
# Themes
# ---------------------------------------------------------------------------


def resolve_theme(theme_id: Optional[str]) -> Dict[str, Any]:
    """Return the theme palette for `theme_id`, defaulting to
    `config.PPT_MAKER_DEFAULT_THEME`. Unknown ids fall back to the default
    rather than raising, so a stale/edited deck never fails to render."""
    themes = config.PPT_MAKER_THEMES
    key = (theme_id or "").strip() or config.PPT_MAKER_DEFAULT_THEME
    if key not in themes:
        log.warning("ppt_maker: unknown theme '%s' -- using '%s'", theme_id, config.PPT_MAKER_DEFAULT_THEME)
        key = config.PPT_MAKER_DEFAULT_THEME
    theme = dict(themes[key])
    theme["id"] = key
    return theme


def _rgb(hex6: str) -> "RGBColor":
    return RGBColor.from_string(hex6)


# ---------------------------------------------------------------------------
# The renderer
# ---------------------------------------------------------------------------


def render_deck(
    deck: Dict[str, Any],
    *,
    out_path: Path,
    theme: Optional[str] = None,
    images: Optional[Dict[int, bytes]] = None,
) -> Path:
    """Render `deck` (a validated deck dict) to an editable .pptx at `out_path`.

    Args:
        deck: a schema-valid deck (see `outline.validate_deck`).
        out_path: where to write the .pptx (parent dirs are created).
        theme: a `config.PPT_MAKER_THEMES` id (defaults to the deck's own
            `theme`, then `config.PPT_MAKER_DEFAULT_THEME`).
        images: optional `{slide_index: png_bytes}` from `slide_images.py`; a
            slide with an image is laid out with the picture beside its bullets.

    Returns `out_path`. Raises `RenderError` on an invalid deck or a missing
    python-pptx wheel.
    """
    if Presentation is None:  # pragma: no cover - only when the wheel is missing
        raise RenderError(
            f"python-pptx is not installed ({_PPTX_IMPORT_ERROR}); it is a "
            f"required sandbox dependency (requirements.txt)"
        )
    errors = ol.validate_deck(deck)
    if errors:
        raise RenderError(f"cannot render an invalid deck: {errors[:3]}")

    images = images or {}
    palette = resolve_theme(theme or deck.get("theme"))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prs = Presentation()
    prs.slide_width = Emu(_SLIDE_WIDTH_EMU)
    prs.slide_height = Emu(_SLIDE_HEIGHT_EMU)
    blank = prs.slide_layouts[6]  # the fully blank layout -- we place every shape

    for si, slide_data in enumerate(deck.get("slides", [])):
        slide = prs.slides.add_slide(blank)
        _paint_background(slide, prs, palette)
        stype = slide_data.get("type")
        if stype == ol.SLIDE_TITLE:
            _render_title_slide(slide, prs, slide_data, palette)
        elif stype == ol.SLIDE_AGENDA:
            _render_agenda_slide(slide, prs, slide_data, palette)
        elif stype == ol.SLIDE_CLOSING:
            _render_closing_slide(slide, prs, slide_data, palette)
        else:  # content
            _render_content_slide(slide, prs, slide_data, palette, image=images.get(si))
        _attach_speaker_notes(slide, slide_data)

    prs.save(str(out_path))
    log.info(
        "ppt_maker: rendered %d-slide deck '%s' (theme=%s, %d image(s)) -> %s",
        len(deck.get("slides", [])), deck.get("title"), palette["id"], len(images), out_path.name,
    )
    return out_path


# ---------------------------------------------------------------------------
# Per-slide renderers
# ---------------------------------------------------------------------------


def _paint_background(slide, prs, palette: Dict[str, Any]) -> None:
    """Fill the slide background with the theme color via a full-bleed rectangle
    behind everything (python-pptx's blank layout has no theme background)."""
    from pptx.enum.shapes import MSO_SHAPE

    rect = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Emu(0), Emu(0), prs.slide_width, prs.slide_height
    )
    rect.fill.solid()
    rect.fill.fore_color.rgb = _rgb(palette["background"])
    rect.line.fill.background()
    rect.shadow.inherit = False
    # Send it to the back so text/pictures sit on top.
    spTree = rect._element.getparent()
    spTree.remove(rect._element)
    spTree.insert(2, rect._element)


def _add_textbox(slide, left, top, width, height):
    box = slide.shapes.add_textbox(Emu(left), Emu(top), Emu(width), Emu(height))
    tf = box.text_frame
    tf.word_wrap = True
    return box, tf


def _style_run(run, *, font_name: str, size_pt: int, color_hex: str, bold: bool = False) -> None:
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.color.rgb = _rgb(color_hex)


def _render_title_slide(slide, prs, data: Dict[str, Any], palette: Dict[str, Any]) -> None:
    _, tf = _add_textbox(slide, 914400, 2400000, _SLIDE_WIDTH_EMU - 1828800, 1600000)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _style_run(p.add_run(), font_name=palette["title_font"], size_pt=44,
               color_hex=palette["title_color"], bold=True)
    p.runs[0].text = data.get("title", "")

    subtitle = (data.get("subtitle") or "").strip()
    if subtitle:
        _, sf = _add_textbox(slide, 914400, 4050000, _SLIDE_WIDTH_EMU - 1828800, 900000)
        sp = sf.paragraphs[0]
        sp.alignment = PP_ALIGN.CENTER
        _style_run(sp.add_run(), font_name=palette["body_font"], size_pt=22,
                   color_hex=palette["accent_color"])
        sp.runs[0].text = subtitle


def _render_agenda_slide(slide, prs, data: Dict[str, Any], palette: Dict[str, Any]) -> None:
    _add_heading(slide, data.get("title", "Agenda"), palette)
    bullets = [b for b in (data.get("bullets") or []) if isinstance(b, str) and b.strip()]
    _, tf = _add_textbox(slide, 1000000, 1900000, _SLIDE_WIDTH_EMU - 2000000, 4300000)
    for i, bullet in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(10)
        num = p.add_run()
        num.text = f"{i + 1}.  "
        _style_run(num, font_name=palette["title_font"], size_pt=24,
                   color_hex=palette["accent_color"], bold=True)
        run = p.add_run()
        run.text = bullet
        _style_run(run, font_name=palette["body_font"], size_pt=24, color_hex=palette["body_color"])


def _render_content_slide(
    slide, prs, data: Dict[str, Any], palette: Dict[str, Any], *, image: Optional[bytes] = None
) -> None:
    _add_heading(slide, data.get("title", ""), palette)
    bullets = [b for b in (data.get("bullets") or []) if isinstance(b, str) and b.strip()]

    # With an image, bullets take the left ~55% and the picture the right ~40%.
    if image:
        body_width = int((_SLIDE_WIDTH_EMU - 2000000) * 0.55)
    else:
        body_width = _SLIDE_WIDTH_EMU - 2000000

    _, tf = _add_textbox(slide, 1000000, 1900000, body_width, 4300000)
    for i, bullet in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(10)
        marker = p.add_run()
        marker.text = "•  "
        _style_run(marker, font_name=palette["body_font"], size_pt=22,
                   color_hex=palette["accent_color"], bold=True)
        run = p.add_run()
        run.text = bullet
        _style_run(run, font_name=palette["body_font"], size_pt=22, color_hex=palette["body_color"])

    if image:
        _insert_picture(slide, prs, image)


def _render_closing_slide(slide, prs, data: Dict[str, Any], palette: Dict[str, Any]) -> None:
    _, tf = _add_textbox(slide, 914400, 2500000, _SLIDE_WIDTH_EMU - 1828800, 1400000)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _style_run(p.add_run(), font_name=palette["title_font"], size_pt=40,
               color_hex=palette["title_color"], bold=True)
    p.runs[0].text = data.get("title", "Thank you")

    subtitle = (data.get("subtitle") or "").strip()
    if subtitle:
        _, sf = _add_textbox(slide, 914400, 3900000, _SLIDE_WIDTH_EMU - 1828800, 700000)
        sp = sf.paragraphs[0]
        sp.alignment = PP_ALIGN.CENTER
        _style_run(sp.add_run(), font_name=palette["body_font"], size_pt=22,
                   color_hex=palette["accent_color"])
        sp.runs[0].text = subtitle

    bullets = [b for b in (data.get("bullets") or []) if isinstance(b, str) and b.strip()]
    if bullets:
        _, bf = _add_textbox(slide, 914400, 4700000, _SLIDE_WIDTH_EMU - 1828800, 1500000)
        for i, bullet in enumerate(bullets):
            bp = bf.paragraphs[0] if i == 0 else bf.add_paragraph()
            bp.alignment = PP_ALIGN.CENTER
            _style_run(bp.add_run(), font_name=palette["body_font"], size_pt=18,
                       color_hex=palette["body_color"])
            bp.runs[0].text = bullet


def _add_heading(slide, title: str, palette: Dict[str, Any]) -> None:
    """A slide heading + a thin accent rule beneath it (the theme's signature)."""
    from pptx.enum.shapes import MSO_SHAPE

    _, tf = _add_textbox(slide, 914400, 700000, _SLIDE_WIDTH_EMU - 1828800, 1000000)
    p = tf.paragraphs[0]
    _style_run(p.add_run(), font_name=palette["title_font"], size_pt=32,
               color_hex=palette["title_color"], bold=True)
    p.runs[0].text = title or ""
    # Accent underline rule.
    rule = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Emu(914400), Emu(1650000), Emu(2400000), Emu(52000)
    )
    rule.fill.solid()
    rule.fill.fore_color.rgb = _rgb(palette["accent_color"])
    rule.line.fill.background()
    rule.shadow.inherit = False


def _insert_picture(slide, prs, image_bytes: bytes) -> None:
    """Insert `image_bytes` (PNG) as a real, movable picture shape on the right
    half of the slide, scaled to fit while preserving aspect."""
    import io

    left = int(_SLIDE_WIDTH_EMU * 0.58)
    top = 1950000
    max_width = _SLIDE_WIDTH_EMU - left - 700000
    try:
        slide.shapes.add_picture(io.BytesIO(image_bytes), Emu(left), Emu(top), width=Emu(max_width))
    except Exception as exc:  # noqa: BLE001 -- a bad image must not break the deck
        log.warning("ppt_maker: could not insert slide image (%s) -- skipping", exc)


def _attach_speaker_notes(slide, data: Dict[str, Any]) -> None:
    """Attach the slide's speaker notes to its notes page (§7.2 "speaker notes
    included"). python-pptx's notes_slide creates the notes page on demand."""
    notes = (data.get("speaker_notes") or "").strip()
    if not notes:
        return
    slide.notes_slide.notes_text_frame.text = notes


# ===========================================================================
# PDF export (LibreOffice headless, capability-gated)
# ===========================================================================


def find_libreoffice() -> Optional[str]:
    """Return the path to a headless LibreOffice/`soffice` binary, or None if
    none is on PATH. Probed in `config.PPT_MAKER_LIBREOFFICE_BINARIES` order
    (Windows Office bundles `soffice`; a system LibreOffice is `libreoffice`)."""
    for name in config.PPT_MAKER_LIBREOFFICE_BINARIES:
        if not name:
            continue
        found = shutil.which(name)
        if found:
            return found
    return None


def pdf_export_available() -> bool:
    """True iff PDF export can run here (a LibreOffice binary is on PATH). The
    UI shows `config.PPT_MAKER_PDF_UNAVAILABLE_NOTE` when this is False."""
    return find_libreoffice() is not None


def export_pdf(pptx_path: Path, *, out_dir: Optional[Path] = None) -> Path:
    """Convert `pptx_path` to a PDF beside it (or in `out_dir`) via headless
    LibreOffice. Raises `PdfExportUnavailableError` when no LibreOffice binary is
    on PATH -- the caller then falls back to pptx-only with the honest note.

    This is the ONE step that shells out to an external binary. It is OS-agnostic
    (no shell string, an argv list, `pathlib` paths) so it works on the Windows
    production target as well as the Linux sandbox. In the sandbox a real
    `soffice` is usually present, so this path is exercised for real; on a
    machine without LibreOffice it degrades cleanly.
    """
    pptx_path = Path(pptx_path)
    if not pptx_path.is_file():
        raise RenderError(f"no such .pptx to convert: {pptx_path}")
    binary = find_libreoffice()
    if binary is None:
        raise PdfExportUnavailableError(config.PPT_MAKER_PDF_UNAVAILABLE_NOTE)

    out_dir = Path(out_dir) if out_dir is not None else pptx_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    # `--outdir` puts <stem>.pdf in out_dir. A dedicated, empty `-env:UserInstallation`
    # profile avoids clobbering / colliding with any real user profile and lets
    # concurrent conversions run without a "soffice already running" lock.
    profile_dir = out_dir / ".lo_profile"
    argv = [
        binary,
        "--headless",
        "--norestore",
        "--nolockcheck",
        f"-env:UserInstallation=file://{profile_dir.resolve()}",
        "--convert-to",
        "pdf",
        "--outdir",
        str(out_dir.resolve()),
        str(pptx_path.resolve()),
    ]
    log.info("ppt_maker: converting %s -> PDF via %s", pptx_path.name, binary)
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            timeout=config.PPT_MAKER_PDF_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RenderError(
            f"LibreOffice PDF conversion timed out after "
            f"{config.PPT_MAKER_PDF_TIMEOUT_S:.0f}s"
        ) from exc
    except OSError as exc:  # pragma: no cover - binary vanished between which() and run()
        raise PdfExportUnavailableError(config.PPT_MAKER_PDF_UNAVAILABLE_NOTE) from exc

    pdf_path = out_dir / (pptx_path.stem + ".pdf")
    if proc.returncode != 0 or not pdf_path.is_file():
        stderr = (proc.stderr or b"").decode("utf-8", "replace")[:400]
        raise RenderError(
            f"LibreOffice PDF conversion failed (exit {proc.returncode}): {stderr}"
        )
    log.info("ppt_maker: wrote PDF %s (%d bytes)", pdf_path.name, pdf_path.stat().st_size)
    return pdf_path
