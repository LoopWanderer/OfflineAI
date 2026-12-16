"""invitations.py -- Flux invitation backgrounds + Pillow text overlay (Task 6.5).

`01_PROJECT_DESIGN.md` §7.2 item 2 + `dev_phases/PHASE_6_ATELIER.md` Task 6.5:
"Invitations -- Flux T2I with invitation-layout prompts + text overlay via Pillow
(bundled fonts), a few preset styles". Thin orchestration in two stages:

  1. **Background** -- the chosen preset style (`config.WEDDING_INVITE_STYLES`)
     drives the SHARED Flux T2I recipe (`image_studio/workflows/generate_t2i.json`,
     reused through `comfy_driver` exactly like PPT Maker's slide images and the
     Language Teacher flashcards) to render a TEXT-FREE decorative card
     background. No new recipe, no new loader -- Wedding orchestrates the engine
     that already exists.

  2. **Text overlay** -- the couple's wording (names, date, venue, message) is
     laid over the background with Pillow, using bundled fonts (`config`'s
     `WEDDING_INVITE_TITLE_FONT` / `_BODY_FONT`) and the style's palette. A
     translucent panel keeps the text legible over any background. Pure Pillow,
     no model -- it runs identically in the sandbox and on the production box.

VRAM discipline (§7.1): Flux is the only engine the Invitations tab loads, under
Wedding's OWN product-scope; `acquire_engine()` swaps out any resident SIBLING
first, then Flux renders the background; the overlay is CPU-only. Because the
card is small (`768x1024`, well under the fp8 OOM edge) no Q5_K_S fallback is
needed.

Sandbox (`01_SANDBOX_WORKFLOW.md`): `comfy_driver`'s MockComfyClient returns a
labelled placeholder PNG for the background, and the Pillow overlay is fully
real -- so the WHOLE invitation (background request + real text composition)
renders end to end here; only real Flux background QUALITY (and the real branded
fonts) are Phase-8 ledger rows (DV-235/DV-236).
"""

from __future__ import annotations

import bisect
import hashlib
import io
import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from backend import comfy_driver, config, model_manager, vlm

log = logging.getLogger("offline_ai.atelier.wedding.invitations")

PRODUCT_ID = config.WEDDING_PRODUCT_ID

# The shared Flux T2I recipe (Image Studio owns the file; Wedding reuses it, per
# §7.3). Resolved relative to this package so there is no import of Image Studio's
# service module (which would pull heavy deps).
_IMAGE_STUDIO_WORKFLOWS = (
    Path(__file__).resolve().parents[1].parent / "image_studio" / "workflows"
)
INVITE_BACKGROUND_WORKFLOW = _IMAGE_STUDIO_WORKFLOWS / "generate_t2i.json"

# Bundled fonts live here on the production machine (see fonts/README.md). The
# loader falls back to Pillow's built-in font when a file is absent, so the
# overlay always renders in the sandbox.
FONTS_DIR = Path(__file__).resolve().parent / "fonts"

ProgressCb = Callable[[float, str], None]


def _noop_progress(_fraction: float, _phase: str) -> None:  # pragma: no cover - trivial
    pass


class InvitationError(RuntimeError):
    """Base class for everything this module raises."""


class UnknownStyleError(InvitationError, ValueError):
    """A style id outside `config.WEDDING_INVITE_STYLES`."""


# ===========================================================================
# Styles
# ===========================================================================


def resolve_style(style_id: Optional[str]) -> Dict[str, Any]:
    """Return the style entry (with its id) for `style_id`, defaulting to
    `config.WEDDING_DEFAULT_INVITE_STYLE`. Raises `UnknownStyleError`."""
    sid = (style_id or "").strip() or config.WEDDING_DEFAULT_INVITE_STYLE
    style = config.WEDDING_INVITE_STYLES.get(sid)
    if style is None:
        raise UnknownStyleError(
            f"unknown invitation style '{style_id}' -- must be one of "
            f"{list(config.WEDDING_INVITE_STYLES)}"
        )
    return {"id": sid, **style}


# ===========================================================================
# The wording the couple supplies
# ===========================================================================


@dataclass
class InvitationFields:
    """The couple's wording, laid over the background. Only `couple_names` is
    required; the rest are optional lines the overlay renders when present."""

    couple_names: str
    date: str = ""
    time: str = ""
    venue: str = ""
    headline: str = "Together with their families"
    message: str = "request the pleasure of your company"
    rsvp: str = ""

    def normalized(self) -> "InvitationFields":
        names = (self.couple_names or "").strip()
        if not names:
            raise InvitationError("the couple's names are required for an invitation")
        return InvitationFields(
            couple_names=names,
            date=(self.date or "").strip(),
            time=(self.time or "").strip(),
            venue=(self.venue or "").strip(),
            headline=(self.headline or "").strip(),
            message=(self.message or "").strip(),
            rsvp=(self.rsvp or "").strip(),
        )

    def signature(self) -> str:
        """A stable per-wording signature (feeds the deterministic seed so the
        same invitation re-renders identically)."""
        joined = "|".join(
            [self.couple_names, self.date, self.time, self.venue, self.headline,
             self.message, self.rsvp]
        )
        return hashlib.sha1(joined.encode("utf-8")).hexdigest()


# ===========================================================================
# Engine acquisition -- Flux only, swapping out any resident sibling first
# ===========================================================================


def acquire_engine(*, manager=None, product_id: Optional[str] = None) -> dict:
    """Make the fp8 Flux base the ONLY Wedding engine resident under `product_id`,
    unloading any resident SIBLING from `WEDDING_ENGINE_KEYS` first. Returns the
    post-acquire status."""
    manager = manager or model_manager.get_manager()
    product_id = product_id or PRODUCT_ID
    target_key = config.WEDDING_IMAGE_KEY
    status = manager.status()
    loaded = set(status["loaded_models"])
    resident_others = loaded & (set(config.WEDDING_ENGINE_KEYS) - {target_key})
    if status["active_product"] == product_id and resident_others:
        log.info(
            "Wedding: swapping engine -- unloading %s before loading '%s' "
            "(one engine at a time, §7.1)",
            sorted(resident_others), target_key,
        )
        manager.unload_product(product_id)
    return manager.acquire(product_id, [target_key])


def release_engine(*, manager=None, product_id: Optional[str] = None) -> bool:
    """Unload whatever Wedding engine is resident (the "then RELEASE" step after
    the invitation renders). Returns True iff something was unloaded."""
    manager = manager or model_manager.get_manager()
    product_id = product_id or PRODUCT_ID
    return manager.unload_product(product_id)


# ===========================================================================
# The Flux background (shared generate_t2i recipe)
# ===========================================================================


def _stable_seed(text: str) -> int:
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest(), 16) % (2**32)


def _background_params(style: Dict[str, Any], seed_text: str) -> Dict[str, dict]:
    """Inject into the shared generate_t2i recipe by node title (the same titles
    Image Studio's generate + PPT Maker's slide images use)."""
    return {
        "title:Positive Prompt": {"text": style["prompt"]},
        "title:Negative Prompt": {"text": config.WEDDING_INVITE_NEGATIVE_PROMPT},
        "title:Flux Guidance": {"guidance": float(config.WEDDING_INVITE_GUIDANCE)},
        "title:Sampler": {
            "seed": _stable_seed(seed_text),
            "steps": int(config.WEDDING_INVITE_STEPS),
            "denoise": 1.0,
        },
        "title:Empty Latent": {
            "width": int(config.WEDDING_INVITE_WIDTH),
            "height": int(config.WEDDING_INVITE_HEIGHT),
            "batch_size": 1,
        },
    }


def render_background(
    style: Dict[str, Any], *, seed_text: str, save_dir: Path
) -> bytes:
    """Render ONE text-free invitation background via the shared Flux T2I recipe
    (the engine has already been acquired). Returns the PNG bytes."""
    try:
        images = comfy_driver.run_workflow(
            INVITE_BACKGROUND_WORKFLOW,
            _background_params(style, seed_text),
            save_dir=Path(save_dir) / "background",
            workflow_name="wedding_invitation_background",
        )
    except comfy_driver.ComfyError as exc:
        raise InvitationError(f"invitation background generation failed: {exc}") from exc
    if not images:
        raise InvitationError("invitation background generation returned no image")
    return images[0].data


# ===========================================================================
# The Pillow text overlay (bundled fonts, real in the sandbox)
# ===========================================================================


def _load_font(filename: str, size: int):
    """Load a bundled TTF at `size`, falling back to Pillow's built-in font when
    the file is absent (the sandbox). Real branded fonts are a Phase-8
    reconciliation item (DV-236)."""
    from PIL import ImageFont

    path = FONTS_DIR / filename
    if path.is_file():
        try:
            return ImageFont.truetype(str(path), size)
        except OSError:  # pragma: no cover - a corrupt bundled font
            log.warning("wedding: bundled font '%s' unreadable -- default font", filename)
    # Pillow >= 10 accepts a size for the built-in font; older ones ignore it.
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # pragma: no cover - very old Pillow
        return ImageFont.load_default()


def _text_width(draw, text: str, font) -> float:
    try:
        box = draw.textbbox((0, 0), text, font=font)
        return box[2] - box[0]
    except AttributeError:  # pragma: no cover - ancient Pillow
        return draw.textlength(text, font=font)


# Writing without spaces between the words (Chinese, Japanese): a line may break
# after any character, except before closing and after opening punctuation.
_NO_SPACES_RE = re.compile(
    "[(\u3008\u300a\u300c\u300e\u3010\u3014\u3016\uff08\uff3b\uff5b]*"
    "[\u2e80-\u2fdf\u3005-\u3007\u3021-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff10-\uff9f\U00020000-\U0003ffff]"
    "[)!?,.\u00b7\u3001\u3002\u3009\u300b\u300d\u300f\u3011\u3015\u3017\u30fb\u30fc\uff01\uff09\uff0c\uff0e\uff1a\uff1b\uff1f\uff3d\uff5d]*"
)


def _pieces(word: str) -> List[str]:
    """`word` cut where a line may break inside it: nowhere in a word of a script
    with spaces, after every character of one without."""
    pieces: List[str] = []
    end = 0
    for match in _NO_SPACES_RE.finditer(word):
        if match.start() > end:
            pieces.append(word[end:match.start()])
        pieces.append(match.group())
        end = match.end()
    if end < len(word):
        pieces.append(word[end:])
    return pieces


def _fitting(draw, text: str, font, max_width: float) -> int:
    """How many characters of `text` fit on one line, at least one."""
    most = 16
    while most < len(text) and _text_width(draw, text[:most], font) <= max_width:
        most *= 2
    counts = range(1, min(most, len(text)) + 1)
    return max(1, bisect.bisect_right(counts, max_width, key=lambda n: _text_width(draw, text[:n], font)))


def _wrap(draw, text: str, font, max_width: float) -> List[str]:
    """Greedy wrap `text` to `max_width` px: between words, between the characters
    of a script without spaces, and inside a word that is wider than a line on its
    own, such as a web address (KI-064)."""
    lines: List[str] = []
    current = ""
    for word in text.split():
        glue = " " if current else ""
        for piece in _pieces(word):
            if _text_width(draw, current + glue + piece, font) <= max_width:
                current += glue + piece
            else:
                if current:
                    lines.append(current)
                while (cut := _fitting(draw, piece, font, max_width)) < len(piece):
                    lines.append(piece[:cut])
                    piece = piece[cut:]
                current = piece
            glue = ""
    if current:
        lines.append(current)
    return lines


# The wording shrinks until it fits the card, down to this size for the small print
# (on a 768 px wide card; about 7 pt on a 5 x 7 inch print). Longer wording is refused.
_SMALLEST_TEXT_PX = 14
# Far more than fits at the smallest size: refused without measuring it.
_MAX_WORDING_CHARS = 4000


@dataclass
class _Layout:
    """The wording broken into lines that fit the card."""

    blocks: List[Dict[str, Any]]  # each: lines, heights, font, color ("text" | "accent"), gap
    height: int  # of the whole stack


def _layout_at(draw, fields: InvitationFields, width: int, height: int, scale: float) -> _Layout:
    """The stack of lines, top to bottom, with every font at `scale` of its normal size."""
    inner_width = width - 2 * int(width * 0.10)

    def font(name: str, smallest: int, share: float):
        return _load_font(name, int(max(smallest, int(width * share)) * scale))

    names_font = font(config.WEDDING_INVITE_TITLE_FONT, 28, 0.11)
    head_font = font(config.WEDDING_INVITE_BODY_FONT, 14, 0.035)
    body_font = font(config.WEDDING_INVITE_BODY_FONT, 14, 0.040)
    date_time = " · ".join(p for p in (fields.date, fields.time) if p)
    wording = [
        (fields.headline, head_font, "text", 0.018),
        (fields.couple_names, names_font, "text", 0.028),
        (fields.message, body_font, "text", 0.022),
        (date_time, body_font, "accent", 0.012),
        (fields.venue, body_font, "text", 0.012),
        (fields.rsvp, head_font, "accent", 0.0),
    ]
    blocks: List[Dict[str, Any]] = []
    for text, text_font, color, gap in wording:
        if text:
            lines = _wrap(draw, text, text_font, inner_width)
            blocks.append({"lines": lines, "heights": [_line_height(draw, line, text_font) for line in lines],
                           "font": text_font, "color": color, "gap": int(height * gap * scale)})
    total = sum(sum(block["heights"]) for block in blocks) + sum(block["gap"] for block in blocks[:-1])
    return _Layout(blocks, total)


def lay_out_wording(fields: InvitationFields, width: int, height: int) -> _Layout:
    """The wording at the largest size at which it fits a `width` x `height` card:
    the normal size unless it is long. Raises `InvitationError`, in words for the
    page, when it doesn't fit even at the smallest size (KI-064)."""
    from PIL import Image, ImageDraw

    too_long = InvitationError(
        "The wording is too long for the card. Please shorten it, for example the message or the venue."
    )
    if sum(len(text) for text in (fields.headline, fields.couple_names, fields.message, fields.date,
                                  fields.time, fields.venue, fields.rsvp)) > _MAX_WORDING_CHARS:
        raise too_long
    draw = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    # What the panel behind the text can hold: the card less its edge and padding.
    room = height - 2 * (int(width * 0.10) // 2) - 2 * int(height * 0.045)
    smallest = min(1.0, _SMALLEST_TEXT_PX / max(14, int(width * 0.035)))
    scale = 1.0
    while True:
        layout = _layout_at(draw, fields, width, height, scale)
        if layout.height <= room:
            return layout
        if scale <= smallest:
            raise too_long
        # Half the size takes about a quarter of the height: go close to the size that
        # fits in one step, then on in small ones.
        scale = max(smallest, scale * min(0.95, 1.05 * math.sqrt(room / layout.height)))


def compose_overlay(background_png: bytes, fields: InvitationFields, style: Dict[str, Any]) -> bytes:
    """Lay the couple's wording over `background_png` with Pillow + bundled fonts,
    returning the finished invitation PNG. A translucent panel keeps the text
    legible over any background; the palette comes from the style."""
    from PIL import Image, ImageDraw, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(background_png)) as opened:
            card = opened.convert("RGBA")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvitationError(f"could not read the invitation background ({exc})") from exc

    width, height = card.size
    palette = style.get("overlay", {})
    text_color = _hex_to_rgb(palette.get("text", "#33251a"))
    accent_color = _hex_to_rgb(palette.get("accent", "#b08d4c"))
    panel_color = _hex_to_rgb(palette.get("panel", "#fffdf7"))

    colors = {"text": text_color, "accent": accent_color}
    margin = int(width * 0.10)
    layout = lay_out_wording(fields, width, height)
    total_height = layout.height

    # A translucent panel behind the text, centred vertically.
    pad = int(height * 0.045)
    panel_top = max(margin // 2, (height - total_height) // 2 - pad)
    panel_bottom = min(height - margin // 2, (height + total_height) // 2 + pad)
    panel = Image.new("RGBA", card.size, (0, 0, 0, 0))
    panel_draw = ImageDraw.Draw(panel)
    panel_draw.rounded_rectangle(
        [margin // 2, panel_top, width - margin // 2, panel_bottom],
        radius=int(width * 0.03),
        fill=(*panel_color, 205),
        outline=(*accent_color, 180),
        width=max(2, int(width * 0.004)),
    )
    card = Image.alpha_composite(card, panel)
    draw = ImageDraw.Draw(card)

    # Draw the text, centred.
    y = (height - total_height) // 2
    for block in layout.blocks:
        for line, line_height in zip(block["lines"], block["heights"]):
            line_w = _text_width(draw, line, block["font"])
            x = (width - line_w) / 2
            draw.text((x, y), line, font=block["font"], fill=(*colors[block["color"]], 255))
            y += line_height
        y += block["gap"]

    out = io.BytesIO()
    card.convert("RGB").save(out, format="PNG")
    log.info(
        "wedding: composed invitation overlay for '%s' (%dx%d, style=%s, %d block(s))",
        fields.couple_names, width, height, style["id"], len(layout.blocks),
    )
    return out.getvalue()


def _line_height(draw, text: str, font) -> int:
    try:
        box = draw.textbbox((0, 0), text or "Ag", font=font)
        return int((box[3] - box[1]) * 1.35)
    except AttributeError:  # pragma: no cover - ancient Pillow
        return int(font.size * 1.35)


def _hex_to_rgb(value: str) -> tuple:
    text = (value or "").lstrip("#")
    if len(text) != 6:
        return (51, 37, 26)
    try:
        return tuple(int(text[i : i + 2], 16) for i in (0, 2, 4))
    except ValueError:  # pragma: no cover - a malformed hex
        return (51, 37, 26)


# ===========================================================================
# The whole invitation (background -> overlay), the service's entry point
# ===========================================================================


@dataclass
class InvitationResult:
    """One rendered invitation: the finished PNG + the facts the UI/tests read."""

    png_bytes: bytes
    style_id: str
    width: int
    height: int
    fields: InvitationFields
    meta: Dict[str, Any] = field(default_factory=dict)

    def data_url(self) -> str:
        return vlm.image_bytes_to_data_url(self.png_bytes, "image/png")


def render_invitation(
    fields: InvitationFields,
    *,
    style_id: Optional[str] = None,
    save_dir: Path,
    manager=None,
    acquire: bool = True,
    release: bool = True,
    on_progress: Optional[ProgressCb] = None,
) -> InvitationResult:
    """Render a full invitation: acquire Flux (swapping out any sibling), render
    the text-free background via the shared T2I recipe, RELEASE Flux, then lay the
    couple's wording over it with Pillow. Returns an `InvitationResult`."""
    fields = fields.normalized()
    style = resolve_style(style_id)
    # Before the background, which takes the graphics card a while.
    lay_out_wording(fields, config.WEDDING_INVITE_WIDTH, config.WEDDING_INVITE_HEIGHT)
    manager = manager or model_manager.get_manager()
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    progress = on_progress or _noop_progress

    if acquire:
        acquire_engine(manager=manager)
    progress(0.15, f"Designing the {style['name']} background…")
    log.info(
        "Wedding: rendering '%s' invitation background via Flux (est VRAM %.2fGB)",
        style["id"], manager.estimated_vram_gb(),
    )
    try:
        background = render_background(
            style, seed_text=f"{style['id']}|{fields.signature()}", save_dir=save_dir
        )
    finally:
        if release:
            released = release_engine(manager=manager)
            log.info("Wedding: released Flux after the invitation background (unloaded=%s)", released)

    progress(0.7, "Setting the wording…")
    png = compose_overlay(background, fields, style)
    progress(1.0, "Invitation ready")
    return InvitationResult(
        png_bytes=png,
        style_id=style["id"],
        width=int(config.WEDDING_INVITE_WIDTH),
        height=int(config.WEDDING_INVITE_HEIGHT),
        fields=fields,
        meta={"style_name": style["name"], "est_vram_gb": manager.estimated_vram_gb()},
    )
