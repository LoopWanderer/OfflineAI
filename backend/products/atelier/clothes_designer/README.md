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

## The flow (frontend: `frontend/js/atelier_clothes_designer.js`)

| Step | Endpoint | Engine | What it does |
|------|----------|--------|--------------|
| 1. Photo (optional suggestions) | `POST /analyze` (job) | VLM | reads the photo for clothes and colours only (current outfit, colours that suit) and suggests options; "Use these suggestions" fills the form |
| 2. Design | `POST /design` (job) | Flux (shared `generate_t2i.json`) | one prompt per piece from its options (top: type, neckline, sleeve, fit, length, fabric, pattern; bottom: type, rise, cut, length…; dress; outerwear), 1–3 variants each, garment on a plain background |
| 3. Try on | `POST /tryon` (job) | BiRefNet → CatVTON on FLUX.1-Fill → Real-ESRGAN | puts the chosen variants on the photo one after another: bottom or dress first, then the top, then outerwear; each output becomes the next pass's person; a garment keeps its shape, with white around it where the photo has another shape; optional 2× upscale |

A dress replaces the top and bottom; the API refuses both together.

## Masks

- **outline** (default): BiRefNet cuts the person out once; each piece's mask
  is the silhouette inside that piece's body band (`config.CLOTHES_OUTLINE_BANDS`),
  grown a little so a looser garment fits, and never above the band's top
  (the head and face stay untouched). A piece for the lower body ends where
  the shoes begin, so that they stay (KI-257): `tryon.shoe_top` looks for the
  hem in the photo, and a fixed height takes over where it can't be told.
  A dress still reaches to the ground, so shoes can change under one.
  Outerwear that is "thigh length" or "knee length" gets a longer area
  (`config.CLOTHES_OUTLINE_LENGTHS`, KI-214), and below the hips that area also
  covers the gap between the legs, as a coat hangs across it.
- **auto**: Image Studio's automatic try-on mask (`tryon_mask.json`). No
  installed node pack provides its `CatVTONAutoMasker` node (KI-049), so on
  real hardware it fails and the chain falls back to the outline for that
  piece, with a note in the result.

## Honest limits

- Each piece is a separate try-on pass, so layers are approximate: outerwear
  is painted over the top, and hands, hair or shoes inside the garment area
  may be repainted.
- The photo is read only for styling. The analysis prompt forbids comments
  on weight, attractiveness, age, ethnicity or gender.
- Flux designs a garment that matches the options; it is not a sewing pattern.

## Files

- `catalog.py` — piece/option validation (from `config.CLOTHES_PIECES`), garment
  and try-on prompts, the try-on order.
- `stylist.py` — the VLM photo analysis (schema-checked, retried) and the sandbox mock.
- `tryon.py` — body outline masks and the layered try-on chain.
- `service.py` — the API router.

The single try-on pass is `image_studio.service.run_tryon_pass`, shared with
Image Studio's own Try-on.

## Sandbox

Runs end to end in mock mode: the VLM returns a deterministic analysis,
ComfyUI returns labelled placeholder PNGs, the mock background removal is
opaque (so the outline is a full-width band), and the chain, order and engine
swaps run for real. Tests: `tests/test_atelier_clothes_designer.py`; offline
check P6-10 in `scripts/verify_phase6.py`. Real quality is in the Phase-8
ledger (`docs/DEFERRED_VERIFICATION.md`, DV-287..DV-289).
