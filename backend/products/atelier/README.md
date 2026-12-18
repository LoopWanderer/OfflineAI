# Atelier

Umbrella for the creative suite. Each sub-module is its own Model-Manager /
idle-policy / session product-scope (`atelier_<module id>`), so opening one never
loads another's models, and Atelier never exceeds the 16 GB VRAM ceiling.

- **Design spec:** `01_PROJECT_DESIGN.md §7`
- **Built in:** `dev_phases/PHASE_6_ATELIER.md` (Language Teacher, Wedding); Brand
  Designer and Clothes Designer were specified in the 2026-12-08 scope update
  (`docs/PROJECT_STATUS.md` §6a and their own READMEs)

## Models (`config.MODEL_TABLE`)

Its modules load `image_facerestore` (GFPGAN), `image_inpaint` (FLUX.1-Fill-dev), `image_primary` (FLUX.1-dev), `image_removebg` (BiRefNet), `image_upscale` (Real-ESRGAN), `music` (ACE-Step), `stt` (faster-whisper large-v3), `tts` (XTTS-v2) and `vlm` (Qwen2.5-VL-7B). Each module's README names its own. `python scripts/export_product.py atelier` lists them with their VRAM, files and licences.

## Sub-modules

| Module | Folder | What it does |
|--------|--------|--------------|
| Language Teacher | `language_teacher/` | VLM-authored courses, Flux flashcards, XTTS audio, word-level speaking practice (faster-whisper) |
| Wedding | `wedding/` | planning (KB-grounded), invitations, photo touch-ups and music (first dance, ceremony, cocktail hour, reception party), all on engines built elsewhere |
| Brand Designer | `brand_designer/` | a brand concept for a product (VLM), text-free logo marks (Flux), and a ready-to-use brand kit with the name set in a real font (Pillow) |
| Clothes Designer | `clothes_designer/` | reads a full-body photo, designs each piece from the owner's options (Flux), then tries the pieces on the photo (CatVTON on FLUX.1-Fill) |

PPT Maker, Dance Coach and Acting Coach were removed on 2026-12-08 (owner
decision), as were Wedding's Keepsakes tab and Storyforge's short-clip output.
Brand Designer and Clothes Designer were added the same day. Storyforge Studio
itself was removed on 2026-12-12 (owner decision).

## How it fits together

- `service.py` holds the `SUB_MODULES` catalog (`GET /api/atelier/modules`; the
  page's four cards are written into `atelier.html`), a per-module status
  (`GET /api/atelier/{module}/status`: loaded models and estimated VRAM) and the
  switch hook (`POST /api/atelier/switch`): leaving a sub-module first cancels
  its running jobs (KI-002), then unloads its models and wipes its session,
  before the next one opens.
- Leaving the Atelier page does the same for the open sub-module: on pagehide
  the page beacons `POST /api/session/wipe` for `atelier_<module>` (KI-130), which
  cancels its running jobs, wipes its session and unloads its models at once;
  nothing is sent while the picker is showing.
- A running job keeps its models (KI-001): a second job in the same sub-module
  that needs another engine fails with "Busy: the <job> is still running. Try
  again when it finishes." (e.g. "the Wedding song"; the plain job names are in
  `backend/job_names.py`), and a direct request (the speaking check, the planner
  chat) gets a 503 with that text. Release VRAM stops every running job and frees everything (it asks
  first while a job runs). The Cancel button beside a progress bar stops that job alone
  (`POST /api/jobs/{id}/cancel`).
- `__init__.py` aggregates every sub-module's router under `/api/atelier/<id>/...`,
  so `backend/main.py` mounts one router for the whole suite.
- `design_jobs.py` is the small job/upload/download helper Brand Designer and
  Clothes Designer share (background jobs kept in the session store, data-URL
  decoding with a size cap of 30 MB, "one engine at a time" within a sub-module).
- `backend/model_json.py` reads the JSON the language model writes and mends small slips in it
  (KI-245); every sub-module that asks for JSON uses it.
- The frontend is `frontend/pages/atelier.html` plus one `frontend/js/atelier_<id>.js`
  per sub-module.

## Tests and checks

`tests/test_atelier.py` (picker, switch, wipe), one test file per sub-module, and
`scripts/verify_phase6.py` (the offline journey across every sub-module; checklist
in `docs/VERIFY_PHASE6.md`).
