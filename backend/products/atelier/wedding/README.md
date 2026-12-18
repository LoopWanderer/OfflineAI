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

## Models (`config.MODEL_TABLE`)

The code loads `image_facerestore` (GFPGAN), `image_inpaint` (FLUX.1-Fill-dev), `image_primary` (FLUX.1-dev), `image_removebg` (BiRefNet), `image_upscale` (Real-ESRGAN), `music` (ACE-Step) and `vlm` (Qwen2.5-VL-7B). `python scripts/export_product.py wedding` lists them with their VRAM, files and licences.

## Lifecycle tabs (frontend: `frontend/js/atelier_wedding.js`)

| Tab | Module | Engine reused |
|-----|--------|---------------|
| **Plan** | `planner.py` + `presets.py` + the budget's modules (`budget`, `names`, `choices`, `hours`, `tables`) | VLM (checklists / timelines / budgets, KB-grounded) + a planner chat; guest-list CSV in/out |
| **Invite** | `invitations.py` | Shared Flux T2I recipe (`generate_t2i.json`) + Pillow text overlay (bundled fonts) |
| **Photos** | `photo_tools.py` | Image Studio's restore / retouch / upscale / background recipes, verbatim |
| **Music** | `service.py` → `audio_studio.music.generate()` | ACE-Step, wedding-tuned prompt presets |

## Endpoints (`service.py`)

```
GET    /config                    the form's choices
GET    /job/{id}                  poll a plan, invitation, photo or song job
GET    /plans                     the plans of this session
POST   /plan                      write a checklist, timeline or budget -> job
GET    /plan/{id}                 one plan
PUT    /plan/{id}                 save the couple's changes
DELETE /plan/{id}                 remove it
GET    /plan/{id}/export          the plan as JSON
POST   /plan/import               read such a file
POST   /chat                      the planner chat (SSE)
GET    /guests                    the guest list
PUT    /guests                    save it
POST   /guests/import             read a CSV
GET    /guests/export             write a CSV
POST   /invitation                -> job
POST   /photo                     -> job
POST   /music                     -> job
```

## Limits (`backend/config.py`, `WEDDING_*`)

- 24 plans in a session (`WEDDING_MAX_PLANS`). A full library is refused before the writing
  starts, so no finished plan is lost (KI-244). 1,000 guests in the list.
- A plan the model got wrong is asked for again, up to 2 times (`WEDDING_PLAN_MAX_RETRIES`).
- From the Knowledge Base: the 6 best passages with a score of 0.45 or more, 1,200 tokens.
- Invitations are 768×1024 pixels. Songs last 5 to 180 seconds, 60 unless told otherwise.

## Files

- `presets.py` — plan templates/schema/validation, guest-list CSV, form catalogs.
- `budget.py` — the sums of a budget (KI-241): the model gives a price, a unit (guest, table, hour, piece,
  total) and a quantity for each line, the code multiplies, and compares the plan with the couple's offers. Where a
  price "per guest" is counted once, two kinds of the same thing are in the plan or every menu is for every guest, the
  model is asked one more time. The same goes for people paid by the hour without hours, and for a line with more guests
  than come. The second plan is taken unless it raises more questions than the first. On the page price and number are
  fields, and the estimate follows them; one typed by hand stays, with the worked-out one below it. No currency sign:
  the app doesn't know the couple's currency (KI-211).
- `choices.py` — what there is to choose from in a new budget (KI-241, `OWNER_DECISIONS.md` BC). Every guest eats one
  menu, so the special ones (vegetarian, children …) are taken off the main one: 40 − 6 − 3 = 31. A special menu for
  everybody that the couple's notes don't mention counts for nobody. Where it isn't clear, no number changes and the line
  is marked. Two lines for the same thing are marked too; on the page "Keep only this one" leaves the other out of the
  total, "Count it too" takes it back. It happens once, when the plan is made: what somebody typed and saved plans
  stay as they are. Where nobody said how many guests come, every line counted per guest or per table asks
  for the number, and so does any other line of more than one piece (KI-271; not people paid by the hour,
  not a price for the whole).
- `hours.py` — people paid by the hour (KI-213): whether a line's note names other hours than its sum uses ("4 waiters
  for 4 hours each", counted with one). Such a line is marked by `choices.py`; no number changes.
- `names.py` — what a line is when its name doesn't say it (KI-260): five lines called by the caterer's name get the names
  the offer has for their prices, or what their notes say, and the caterer goes into the note. So do names as general as
  "Catering" four times. Where the offer says more than the name, its words are added in brackets. Before anything else
  reads the names, and only in a plan that is being made. Last, `price_of_another` marks a line whose price the
  offers give for one thing while its name or note names another ("Flowers" at the bridal bouquet's 80, with the
  note "Tischgesteck", which costs 26): the page asks about the price (KI-271); nothing changes.
- `tables.py` — what stands on a table is counted once per table and not per guest (KI-261, `OWNER_DECISIONS.md` BH).
  The page says so on the line. Place cards, napkins, favours and the like stay, and so does a number somebody asked for.
  How many tables: what the couple says, or one for every 8 guests (`WEDDING_GUESTS_PER_TABLE`). Where nobody said how
  many guests come, nothing changes.
  A bridal bouquet, a flower arch, a cake stand and the like, counted once per guest, is counted once (KI-267).
- `left_over.py` — what the couple's offers have a price for and the new budget has no line for (KI-265), such as the
  waiters the model forgot. The page names these things above the table, the other choices (the second bouquet) after
  them. No number changes and no line is added; a thing goes from the list once a line has its name or its price.
- `planner.py` — VLM plan author (mock/real, KB-grounded, auto-retry) + chat helper. The order for a new budget
  (`VLMPlanAuthor`): `budget.work_out`, `names.name_the_lines`, the one second question (`budget.doubts`),
  `choices.look_over`, `tables.one_each`, `tables.one_only`, `choices.mark_headcount`, `names.price_of_another`,
  `left_over.note`. The sentences beside a marked line are
  the page's (`showChoices` in `frontend/js/atelier_wedding.js`).
- `invitations.py` — Flux background + Pillow overlay.
- `lettering.py` — which font prints which letters (KI-203): each word goes to the first font that has all of its
  letters. A letter that no font has is refused with a message before the picture is made, not printed as a box.
- `photo_tools.py` — dispatch to reused Image Studio Edit recipes.
- `jobs.py` — the shared async background job.
- `service.py` — the API router for all four tabs.
- `fonts/` — the invitation fonts: Great Vibes and EB Garamond are in the repo; Noto Serif CJK (Chinese, Japanese,
  Korean) is downloaded (`fonts/README.md`).

## Sandbox

Everything runs end to end in `EXECUTION_MODE="mock"`: the VLM, Flux and ACE-Step
touchpoints go through the behavior mocks, so a checklist, an invitation, a
retouched photo and a 60 s song all render. Real engine QUALITY
(`docs/DEFERRED_VERIFICATION.md`): DV-235, DV-237 and DV-238 passed on Linux, DV-236 is pending.
