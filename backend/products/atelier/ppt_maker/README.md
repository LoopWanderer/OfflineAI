# PPT Maker (Task 6.3)

VLM → schema-enforced slide JSON → **python-pptx** → editable `.pptx` (+ PDF),
with optional Flux slide images.

- **Design spec:** `01_PROJECT_DESIGN.md` §7.2 item 5
- **Built in:** `dev_phases/PHASE_6_ATELIER.md` Task 6.3

## Modules

| File | Role |
|------|------|
| `outline.py` | The VLM authors a deck as **STRICT JSON** — a documented schema: an ordered slide list (`title` → `agenda` → `content`+ → `closing`), where a content slide carries `title`, `bullets`, `speaker_notes`, and an optional `image_prompt`. `validate_deck()` collects path-qualified errors (including position rules: first=title, last=closing); `VLMDeckAuthor` parses + validates + **auto-retries** with the error in the reprompt; `MockDeckAuthor` builds a deterministic, coherent deck in the sandbox. Optional **source notes are grounded on the shared KB** via Text Hub's `kb_client.ground()`. Export/import round-trips an outline through JSON. |
| `render_pptx.py` | Renders the deck with **python-pptx**: 3 clean built-in **themes** (bundled palettes + font names, no downloads), real editable text runs, **speaker notes** on the notes page, and inserted slide **pictures**. **PDF export** shells out to headless LibreOffice (`soffice`/`libreoffice`), capability-gated — when no binary is on PATH, the caller falls back to `.pptx`-only with a documented honest note. |
| `slide_images.py` | Optional **Flux T2I** images for image-prompt slides (shared `image_studio/workflows/generate_t2i.json`, 1024×576). Owns the VRAM sequence **batch (Flux) → release** via `acquire_engine()`, which keeps the VLM and Flux from ever co-residing (one engine at a time, §7.1). |
| `service.py` | The FastAPI router under `/api/atelier/ppt_maker/...` — the module-view flow. |
| `jobs.py` | The async job outline / images / render submissions use. |

## The module-view flow

**form → editable outline → render → download `.pptx`/`.pdf`** (§7.2). The
outline is authored, shown for the user to edit (persisted back with `PUT
/deck/{id}`, re-validated), optionally illustrated with Flux, then rendered.

## Endpoints

```
GET    /api/atelier/ppt_maker/config          tones/themes/bounds/pdf-availability
GET    /api/atelier/ppt_maker/decks           session deck list
POST   /api/atelier/ppt_maker/outline         author outline -> job id
GET    /api/atelier/ppt_maker/deck/{id}        full deck
PUT    /api/atelier/ppt_maker/deck/{id}        persist the edited outline (validated)
DELETE /api/atelier/ppt_maker/deck/{id}        drop a deck
GET    /api/atelier/ppt_maker/deck/{id}/export download outline JSON
POST   /api/atelier/ppt_maker/import           import outline JSON
POST   /api/atelier/ppt_maker/images           batch Flux slide images -> job id
POST   /api/atelier/ppt_maker/render           python-pptx (+PDF) -> job id
GET    /api/atelier/ppt_maker/job/{id}         poll outline/images/render jobs
```

Each Atelier sub-module is its **own** product-scope (`atelier_ppt_maker`);
switching away unloads + wipes it. Every download travels as an in-memory
base64 `data:` URL — no separate file-serving route.

## Themes

Three built-in, pure-data palettes in `config.PPT_MAKER_THEMES` — **Aurora**
(indigo on white), **Graphite** (charcoal + amber), **Meadow** (green on
cream). Colors are hex RGB; fonts are named (Calibri/Corbel etc.) so a viewer
without a font gets a close substitute — no font file is ever downloaded.

## Sandbox vs. hardware

The **python-pptx render runs FOR REAL** in the sandbox (§3 of the sandbox
workflow): the `.pptx` is a genuine, openable, editable file. Mocked/deferred:
real VLM authoring **quality** (DV-218/219), real Flux image **quality**
(DV-220), the VLM↔Flux VRAM hand-off on real hardware (DV-221), and **real
LibreOffice PDF conversion** (DV-222 — the sandbox `soffice` is present but
non-functional, so the fallback path is what runs here). See
`docs/DEFERRED_VERIFICATION.md`.

Demo: `python scripts/demo_ppt_maker.py`.
