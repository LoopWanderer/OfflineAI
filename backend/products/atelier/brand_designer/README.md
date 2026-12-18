# Brand Designer

A logo and brand kit for a product, from a short brief. Added on 2026-12-08
(owner request). **No new model**: the VLM and Flux that other products
already use, one at a time, plus Pillow.

- **Design spec:** `01_PROJECT_DESIGN.md §7.2` (item 4)
- **Settings:** `backend/config.py` §15n-2 (`BRAND_*`)

Mounted under `/api/atelier/brand_designer/...` (via
`backend/products/atelier/__init__.py`), under its own Model-Manager /
idle-policy / session product scope (`config.BRAND_PRODUCT_ID`).

## Models (`config.MODEL_TABLE`)

The code loads `image_primary` (FLUX.1-dev) and `vlm` (Qwen2.5-VL-7B). `python scripts/export_product.py brand_designer` lists them with their VRAM, files and licences.

## The flow (frontend: `frontend/js/atelier_brand_designer.js`)

| Step | Endpoint | Engine | What comes back |
|------|----------|--------|-----------------|
| 1. Concept | `POST /concept` (job) | VLM | name ideas, taglines, a 5-colour palette with roles, a font pairing, a brand voice and logo ideas |
| 2. Logo marks | `POST /logos` (job) | Flux (shared `generate_t2i.json`) | 1–4 **text-free** marks in the chosen style (symbol, emblem, mascot, line, monogram) |
| 3. Brand kit | `POST /kit` (sync) | none (Pillow) | the files below plus `brand_kit_<name>.zip` |

Also `GET /config` (the form's choices: logo styles, moods, fonts and whether each
font file was found) and `GET /job/{id}` (the concept and logo jobs' poll). The
concept asks the VLM for five colours; a kit accepts 2 to 6.

The owner can skip step 1 and type their own name, palette and idea, and can
upload their own mark instead of drawing one in step 2.

Marks are drawn on a plain **light grey** background, not white: on white,
FLUX softens some marks (8–13 px edges on a pastel brief) and their pale fills
melt into the background, so the cut-out turns blotchy (KI-102, KI-097). The kit
keys out whatever plain colour the border has, and trims to the clearly opaque
pixels (`BRAND_MARK_TRIM_ALPHA`, plus a 2 px margin) so a faint gradient in the
background can't shrink the mark.

A glow or a soft shadow can't be cut out cleanly, so the request asks for a mark without
them, and `logos.without_light_effects` takes them out of the idea: "a small glowing
lamp" is drawn as "a small lamp" (KI-253). Rays and beams stay, as solid shapes: a sun or
a lighthouse lives from them. The wish stands in the request itself;
FLUX runs at CFG 1.0 here and never sees a negative prompt.

What the cut-out (`kit.extract_mark`) does at the edge (KI-233): only background
that connects to the picture's border goes, so pale fills stay solid; an edge
pixel gets the mark's own colour and its share of it; the light rim an image
model draws around a strong shape goes, and so do loose crumbs; a shadow that
fades out stays a see-through shadow. Background inside a ring or an O stays.

A glow has no edge to cut along. Where the cut would run through one, or through a soft
shadow, the mark stands on a light tile (`kit.Mark`, KI-253): a piece of its own drawing
with round corners, or the whole app icon and avatar. Only the transparent files are
without it; there the edge can look ragged, and the kit says so. `kit._frays`
decides from the picture: along the cut there is no edge, and it goes on fading outside
or getting stronger inside. Its limits come from the 88 marks of the hardware checks, all
1024 px. Nothing changes for a mark that is cut out cleanly.

On a product photo the name is written in the light ink of the dark logo where the dark
one couldn't be read (`kit.product_mockup`, KI-215): the photo under the letters decides.

Kit files: `logo_mark.png` (transparent, background keyed out),
`logo_horizontal.png` (+ `_light`/`_dark`), `logo_stacked.png`, `app_icon.png`,
`social_avatar.png`, `palette.png`, `business_card.png`, `brand_sheet.png`,
`product_mockup.jpg` (only with a product photo) and `brand.json`. The business card is
1050 × 600 px and its file says 300 dpi, so it prints at 3.5 × 2 inches (KI-273). A tagline that
comes out smaller than 6 pt on it (from about 40 letters) gets a note on the page.
In the horizontal logos a tagline wider than the name and than three times the logo's height
(`LOCKUP_TAGLINE_WRAP`; about 35 letters) goes on two lines, so the name keeps its size (KI-400).

## Honest limits

- **Flux can't spell.** Marks are drawn without lettering; the name and
  tagline are set in a real font by Pillow. The monogram style asks for one
  letter only.
- **Fonts.** `fonts.py` looks for the files listed in `config.BRAND_FONTS` in
  `fonts/` first, then the system font folders. With none found it uses
  Pillow's built-in font and the kit's notes say so. See `fonts/README.md`.
- **Mockup.** The product mockup is a flat overlay, not a 3D wrap.
- **No trademark check.** Nothing here can check names or marks against
  registered trademarks offline.

## Files

- `concept.py` — the brief, the VLM concept author (schema-checked, retried up to
  2 times, the last time from scratch; small slips in its JSON are mended by
  `backend/model_json.py`, KI-245) and the sandbox mock.
- `logos.py` — the logo prompt (style + moods + named colours) and the Flux call.
- `kit.py` — mark extraction, colour contrast helpers, every kit layout, the zip.
- `fonts.py` — font lookup across the bundled folder and system folders.
- `service.py` — the API router.

## Sandbox

Runs end to end in mock mode: the VLM returns a deterministic concept per
mood, ComfyUI returns labelled placeholder PNGs, and the kit is built for
real. Tests: `tests/test_atelier_brand_designer.py`; offline check P6-09 in
`scripts/verify_phase6.py`. Real quality (`docs/DEFERRED_VERIFICATION.md`), seen on
Linux: the marks (DV-285; an idea that glows still gives a glow or a shadow in half of
them, DV-396) and the concepts (DV-284; 20 of 20 arrive, DV-388). DV-286 is pending.
