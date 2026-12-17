# Wedding

Full-lifecycle wedding helper that **orchestrates existing engines (no new heavy
models)**. The Keepsakes tab (an XTTS + MuseTalk talking photo) was removed on
2026-12-08 (owner decision).

- **Design spec:** `01_PROJECT_DESIGN.md §7.2.2`
- **Built in:** `dev_phases/PHASE_6_ATELIER.md` (Task 6.5)

Mounted under `/api/atelier/wedding/...` (via `backend/products/atelier/__init__.py`)
under its own Model-Manager/idle-policy/session product-scope
(`config.WEDDING_PRODUCT_ID`), one engine at a time (Music unloads a planner
VLM that is still warm before ACE-Step loads, KI-135, fixed 2026-12-12).

## Lifecycle tabs (frontend: `frontend/js/atelier_wedding.js`)

| Tab | Module | Engine reused |
|-----|--------|---------------|
| **Plan** | `planner.py` + `presets.py` + `budget.py` | VLM (checklists / timelines / budgets, KB-grounded) + a planner chat; guest-list CSV in/out |
| **Invite** | `invitations.py` | Shared Flux T2I recipe (`generate_t2i.json`) + Pillow text overlay (bundled fonts) |
| **Photos** | `photo_tools.py` | Image Studio's restore / retouch / upscale / background recipes, verbatim |
| **Music** | `service.py` → `audio_studio.music.generate()` | ACE-Step, wedding-tuned prompt presets |

## Files

- `presets.py` — plan templates/schema/validation, guest-list CSV, form catalogs.
- `budget.py` — the sums of a budget (KI-241): the model gives a price, a unit (guest, table, hour, piece,
  total) and a quantity for each line, the code multiplies, and compares the plan with the couple's offers. Where a
  price "per guest" is counted once, two kinds of the same thing are in the plan or every menu is for every guest, the
  model is asked one more time. On the page price and number are fields, and the
  estimate follows them; one typed by hand stays, with the worked-out one below it. No currency sign: the app doesn't
  know the couple's currency (KI-211).
- `choices.py` — what there is to choose from in a new budget (KI-241, `OWNER_DECISIONS.md` BC). Every guest eats one
  menu, so the special ones (vegetarian, children …) are taken off the main one: 40 − 6 − 3 = 31. A special menu for
  everybody that the couple's notes don't mention counts for nobody. Where it isn't clear, no number changes and the line
  is marked. Two lines for the same thing are marked too; on the page "Keep only this one" leaves the other out of the
  total, "Count it too" takes it back. It happens once, when the plan is made: what somebody typed and saved plans
  stay as they are.
- `hours.py` — people paid by the hour (KI-213): whether a line's note names other hours than its sum uses ("4 waiters
  for 4 hours each", counted with one). Such a line is marked by `choices.py`; no number changes.
- `names.py` — what a line is when its name doesn't say it (KI-260): five lines called by the caterer's name get the names
  the offer has for their prices, or what their notes say, and the caterer goes into the note. Before anything else
  reads the names, and only in a plan that is being made.
- `tables.py` — what stands on a table is counted once per table and not per guest (KI-261, `OWNER_DECISIONS.md` BH).
  The page says so on the line. Place cards, napkins, favours and the like stay, and so does a number somebody asked for.
- `planner.py` — VLM plan author (mock/real, KB-grounded, auto-retry) + chat helper.
- `invitations.py` — Flux background + Pillow overlay.
- `photo_tools.py` — dispatch to reused Image Studio Edit recipes.
- `jobs.py` — the shared async background job.
- `service.py` — the API router for all four tabs.
- `fonts/` — bundled invitation fonts (documented; real TTFs added in Phase 8).

## Sandbox

Everything runs end to end in `EXECUTION_MODE="mock"`: the VLM, Flux and ACE-Step
touchpoints go through the behavior mocks, so a checklist, an invitation, a
retouched photo and a 60 s song all render. Real engine QUALITY is in the Phase-8
ledger (`docs/DEFERRED_VERIFICATION.md`, DV-235..DV-238).
