# Atelier

Umbrella for the creative suite. Each sub-module is its own Model-Manager /
idle-policy / session product-scope (`atelier_<module id>`), so opening one never
loads another's models, and Atelier never exceeds the 16 GB VRAM ceiling.

- **Design spec:** `01_PROJECT_DESIGN.md §7`
- **Built in:** `dev_phases/PHASE_6_ATELIER.md`

## Sub-modules

| Module | Folder | What it does |
|--------|--------|--------------|
| Language Teacher | `language_teacher/` | VLM-authored courses, Flux flashcards, XTTS audio, word-level speaking practice (faster-whisper) |
| Storyforge Studio | `storyforge_studio/` | illustrated stories with a consistent recurring character, narration and a PDF picture book |
| Wedding | `wedding/` | planning (KB-grounded), invitations, photo touch-ups and a first-dance song, all on engines built elsewhere |

PPT Maker, Dance Coach and Acting Coach were removed on 2026-12-08 (owner
decision), as were Wedding's Keepsakes tab and Storyforge's short-clip output.

## How it fits together

- `service.py` holds the picker (`GET /api/atelier/modules`, the `SUB_MODULES`
  catalog) and the switch hook (`POST /api/atelier/switch`): leaving a sub-module
  unloads its models and wipes its session immediately, before the next one opens.
- `__init__.py` aggregates every sub-module's router under `/api/atelier/<id>/...`,
  so `backend/main.py` mounts one router for the whole suite.
- The frontend is `frontend/pages/atelier.html` plus one `frontend/js/atelier_<id>.js`
  per sub-module.

## Tests and checks

`tests/test_atelier.py` (picker, switch, wipe), one test file per sub-module, and
`scripts/verify_phase6.py` (the offline journey across every sub-module; checklist
in `docs/VERIFY_PHASE6.md`).
