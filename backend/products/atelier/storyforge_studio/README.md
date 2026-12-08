# Storyforge Studio

Illustrated stories (childbook, cartoon or cinematic) with a consistent recurring
character, narration and a PDF picture book.

- **Design spec:** `01_PROJECT_DESIGN.md §7.2.6`
- **Built in:** `dev_phases/PHASE_6_ATELIER.md` (Task 6.4)

Mounted under `/api/atelier/storyforge_studio/...` under its own product-scope
(`config.STORYFORGE_PRODUCT_ID`), one engine at a time.

## Pipeline

| Step | Module | Engine |
|------|--------|--------|
| **Author** | `story.py` | VLM writes the story as schema-validated JSON (retries on a bad reply). Each recurring character gets a canonical description that is injected verbatim into every page prompt |
| **Illustrate** | `illustrate.py` | Flux per page, fixed seed. Page 1 renders on fp8 and becomes the character reference; later pages stack the IP-Adapter, which drops Flux to GGUF Q5_K_S so it fits 16 GB |
| **Narrate** | `narrate.py` | XTTS per page plus a whole-book clip (MP3 when ffmpeg is present, else WAV) |
| **PDF** | `layout.py` | reportlab picture book: cover, title page, one image + text page per story page |

`jobs.py` is the shared background job; `service.py` is the router. The short
Wan2.2 clip output ("animate this page") was removed on 2026-12-08.

## Sandbox

Everything runs end to end in mock mode: the VLM, Flux and XTTS touchpoints return
placeholder output, while the schema, the fp8 → Q5_K_S switch, the narration
plumbing and the real reportlab PDF all run for real. Real quality is in
`docs/DEFERRED_VERIFICATION.md` (DV-223…DV-231).
