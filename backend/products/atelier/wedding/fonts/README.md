# Wedding invitation fonts (bundled)

`invitations.py` lays the couple's wording over the Flux-generated background
with Pillow, using the fonts named in `backend/config.py`:

- `WEDDING_INVITE_TITLE_FONT` (default `GreatVibes-Regular.ttf`) — the couple's
  names, an elegant script.
- `WEDDING_INVITE_BODY_FONT` (default `EBGaramond-Regular.ttf`) — the headline,
  message, date/venue, and RSVP lines, a classic serif.

## Sandbox behaviour

These TTF files are **not committed** — the sandbox has no fonts to bundle and
no network to fetch them. `invitations._load_font()` therefore falls back to
Pillow's built-in default font when a file is absent, so the overlay renders end
to end in mock mode (with a plainer typeface). The composition, wrapping,
panel, palette, and layout are all fully real regardless.

## Production bundle (Phase 8)

Drop the real, open-licence TTFs into this folder on the production machine (no
download at runtime — the app may be offline):

- **Great Vibes** — SIL Open Font License — https://fonts.google.com/specimen/Great+Vibes
- **EB Garamond** — SIL Open Font License — https://fonts.google.com/specimen/EB+Garamond

Any OFL/Apache-licensed script + serif pair works; override the filenames with
`OFFLINE_AI_WEDDING_INVITE_TITLE_FONT` / `OFFLINE_AI_WEDDING_INVITE_BODY_FONT`.
Reconciling the real fonts is deferred verification row **DV-236**.
