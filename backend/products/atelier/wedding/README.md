# Wedding

Full-lifecycle wedding helper that **orchestrates existing engines (no new heavy
models)** — the only new integration is the optional MuseTalk lip-sync pack.

- **Design spec:** `01_PROJECT_DESIGN.md §7.2.2`
- **Built in:** `dev_phases/PHASE_6_ATELIER.md` (Task 6.5)

Mounted under `/api/atelier/wedding/...` (via `backend/products/atelier/__init__.py`)
under its own Model-Manager/idle-policy/session product-scope
(`config.WEDDING_PRODUCT_ID`), one engine at a time.

## Lifecycle tabs (frontend: `frontend/js/atelier_wedding.js`)

| Tab | Module | Engine reused |
|-----|--------|---------------|
| **Plan** | `planner.py` + `presets.py` | VLM (checklists / timelines / budgets, KB-grounded) + a planner chat; guest-list CSV in/out |
| **Invite** | `invitations.py` | Shared Flux T2I recipe (`generate_t2i.json`) + Pillow text overlay (bundled fonts) |
| **Photos** | `photo_tools.py` | Image Studio's restore / retouch / upscale / background recipes, verbatim |
| **Music** | `service.py` → `audio_studio.music.generate()` | ACE-Step, wedding-tuned prompt presets |
| **Keepsakes** | `talking_photo.py` | XTTS voice line → **MuseTalk** lip-sync (optional pack, capability-gated, load-swapped) |

## Files

- `presets.py` — plan templates/schema/validation, guest-list CSV, form catalogs.
- `planner.py` — VLM plan author (mock/real, KB-grounded, auto-retry) + chat helper.
- `invitations.py` — Flux background + Pillow overlay.
- `photo_tools.py` — dispatch to reused Image Studio Edit recipes.
- `talking_photo.py` — MuseTalk engine wrapper (mock/real), capability gate, exclusive load-swap.
- `jobs.py` — the shared async background job.
- `service.py` — the API router for all five tabs.
- `fonts/` — bundled invitation fonts (documented; real TTFs added in Phase 8).

## Sandbox

Everything runs end to end in `EXECUTION_MODE="mock"`: the VLM, Flux, ACE-Step,
XTTS, and MuseTalk touchpoints go through the behavior mocks, so a checklist, an
invitation, a retouched photo, a 60 s song, and a representative talking-photo
clip all render. Real engine QUALITY + the MuseTalk pack are Phase-8 ledger rows
(`docs/DEFERRED_VERIFICATION.md`, DV-233..DV-238).
