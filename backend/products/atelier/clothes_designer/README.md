# Clothes Designer

Designs clothes for the person in a full-body photo from the owner's
per-piece choices, then tries the designs on that photo. Added on 2026-12-08
(owner request). **No new model**: the VLM, Flux, FLUX.1-Fill + CatVTON,
BiRefNet and Real-ESRGAN that Image Studio already uses, one at a time.

- **Design spec:** `01_PROJECT_DESIGN.md §7.2` (item 5)
- **Settings:** `backend/config.py` §15n-3 (`CLOTHES_*`)

Mounted under `/api/atelier/clothes_designer/...` (via
`backend/products/atelier/__init__.py`), under its own Model-Manager /
idle-policy / session product scope (`config.CLOTHES_PRODUCT_ID`).

## Models (`config.MODEL_TABLE`)

The code loads `image_inpaint` (FLUX.1-Fill-dev), `image_primary` (FLUX.1-dev), `image_removebg` (BiRefNet), `image_upscale` (Real-ESRGAN) and `vlm` (Qwen2.5-VL-7B). `python scripts/export_product.py clothes_designer` lists them with their VRAM, files and licences.

## The flow (frontend: `frontend/js/atelier_clothes_designer.js`)

| Step | Endpoint | Engine | What it does |
|------|----------|--------|--------------|
| 1. Photo (optional suggestions) | `POST /analyze` (job) | VLM | reads the photo for clothes and colours only (current outfit, colours that suit) and suggests options; "Use these suggestions" fills the form |
| 2. Design | `POST /design` (job) | Flux (shared `generate_t2i.json`) | one prompt per piece from its options (top: type, neckline, sleeve, fit, length, fabric, pattern; bottom: type, rise, cut, length…; dress; outerwear), 1–3 variants each (2 unless told otherwise), garment on plain light grey (KI-223) |
| 3. Try on | `POST /tryon` (job) | BiRefNet → CatVTON on FLUX.1-Fill → Real-ESRGAN | puts the chosen variants on the photo one after another: bottom or dress first, then the top, then outerwear; each output becomes the next pass's person; a garment keeps its shape, with white around it where the photo has another shape; optional 2× upscale |

A dress replaces the top and bottom; the API refuses both together.
Also `GET /config` (the form's choices) and `GET /job/{id}` (the poll).

## Masks

- BiRefNet cuts the person out once; each piece's mask
  is the silhouette inside that piece's body band (`config.CLOTHES_OUTLINE_BANDS`),
  grown a little so a looser garment fits, and never above the band's top
  (the head and face stay untouched). A piece for the lower body ends where
  the shoes begin, so that they stay (KI-257): `tryon.shoe_top` looks for the
  hem in the photo, between 90 and 97 % of the person's height, and a fixed
  height (96 %) takes over where it can't be told (`config.CLOTHES_SHOE_TOP_*`).
  Its area begins at 38 % of the height, above the old waistband, or a strip
  of the old trousers would stay (KI-248).
  A dress up to "midi" ends where the shoes begin too; a "maxi" reaches to the
  ground, so shoes can change under one.
  Outerwear that is "thigh length" or "knee length" and a top of "tunic
  length" get a longer area
  (`config.CLOTHES_OUTLINE_LENGTHS`, KI-214), and below the hips that area also
  covers the gap between the legs, as a coat hangs across it.
- Image Studio's automatic try-on mask isn't used: no installed node pack
  provides its `CatVTONAutoMasker` node (KI-049, won't fix).

## Honest limits

- Each piece is a separate try-on pass, so layers are approximate: outerwear
  is painted over the top, and hands, hair or shoes inside the garment area
  may be repainted.
- The photo is read only for styling. The analysis prompt forbids comments
  on weight, attractiveness, age, ethnicity or gender, and a sentence about
  the body that comes anyway is taken out (`stylist.only_clothes`, KI-222).
- The try-on needs the whole person. The page warns when the model doesn't
  see the head and the feet (`full_body`).
- Flux designs a garment that matches the options; it is not a sewing pattern.

## Files

- `catalog.py` — piece/option validation (from `config.CLOTHES_PIECES`), garment
  and try-on prompts, the try-on order.
- `stylist.py` — the VLM photo analysis (schema-checked, retried up to
  2 times, the last time from scratch, KI-245) and the sandbox mock.
- `tryon.py` — body outline masks and the layered try-on chain.
- `service.py` — the API router.

The single try-on pass is `image_studio.service.run_tryon_pass`, shared with
Image Studio's own Try-on.

## Sandbox

Runs end to end in mock mode: the VLM returns a deterministic analysis,
ComfyUI returns labelled placeholder PNGs, the mock background removal is
opaque (so the outline is a full-width band), and the chain, order and engine
swaps run for real. Tests: `tests/test_atelier_clothes_designer.py`; offline
check P6-10 in `scripts/verify_phase6.py`. Real quality
(`docs/DEFERRED_VERIFICATION.md`), seen on Linux: the photo analysis (DV-287; 30 of
30 arrive, DV-388), the designs (DV-288) and the try-on (DV-289, DV-387, DV-403).
