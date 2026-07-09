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

import hashlib
import io
import logging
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


def _wrap(draw, text: str, font, max_width: float) -> List[str]:
    """Greedy word-wrap `text` to `max_width` px."""
    words = text.split()
    if not words:
        return []
    lines: List[str] = []
    current = words[0]
    for word in words[1:]:
        trial = f"{current} {word}"
        if _text_width(draw, trial, font) <= max_width:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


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

    draw = ImageDraw.Draw(card)
    margin = int(width * 0.10)
    inner_width = width - 2 * margin

    # Fonts scale with the card size.
    names_font = _load_font(config.WEDDING_INVITE_TITLE_FONT, max(28, int(width * 0.11)))
    head_font = _load_font(config.WEDDING_INVITE_BODY_FONT, max(14, int(width * 0.035)))
    body_font = _load_font(config.WEDDING_INVITE_BODY_FONT, max(14, int(width * 0.040)))

    # Build the stack of lines (label, font, colour) top to bottom.
    blocks: List[Dict[str, Any]] = []
    if fields.headline:
        blocks.append({"lines": _wrap(draw, fields.headline, head_font, inner_width),
                       "font": head_font, "color": text_color, "gap": int(height * 0.018)})
    blocks.append({"lines": _wrap(draw, fields.couple_names, names_font, inner_width),
                   "font": names_font, "color": text_color, "gap": int(height * 0.028)})
    if fields.message:
        blocks.append({"lines": _wrap(draw, fields.message, body_font, inner_width),
                       "font": body_font, "color": text_color, "gap": int(height * 0.022)})
    date_time = " · ".join(p for p in (fields.date, fields.time) if p)
    if date_time:
        blocks.append({"lines": _wrap(draw, date_time, body_font, inner_width),
                       "font": body_font, "color": accent_color, "gap": int(height * 0.012)})
    if fields.venue:
        blocks.append({"lines": _wrap(draw, fields.venue, body_font, inner_width),
                       "font": body_font, "color": text_color, "gap": int(height * 0.012)})
    if fields.rsvp:
        blocks.append({"lines": _wrap(draw, fields.rsvp, head_font, inner_width),
                       "font": head_font, "color": accent_color, "gap": 0})

    # Measure the total text height.
    line_heights: List[List[int]] = []
    total_height = 0
    for bi, block in enumerate(blocks):
        heights = [_line_height(draw, line, block["font"]) for line in block["lines"]]
        line_heights.append(heights)
        total_height += sum(heights)
        if bi < len(blocks) - 1:
            total_height += block["gap"]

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
    for bi, block in enumerate(blocks):
        for line, lh in zip(block["lines"], line_heights[bi]):
            line_w = _text_width(draw, line, block["font"])
            x = (width - line_w) / 2
            draw.text((x, y), line, font=block["font"], fill=(*block["color"], 255))
            y += lh
        if bi < len(blocks) - 1:
            y += block["gap"]

    out = io.BytesIO()
    card.convert("RGB").save(out, format="PNG")
    log.info(
        "wedding: composed invitation overlay for '%s' (%dx%d, style=%s, %d block(s))",
        fields.couple_names, width, height, style["id"], len(blocks),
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
