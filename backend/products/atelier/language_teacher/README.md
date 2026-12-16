# Language Teacher (Task 6.2)

Self-authoring courses + multi-modal lessons for the 7 languages
(en/es/fr/de/ru/zh/ja), with word-level speaking-practice feedback.

- **Design spec:** `01_PROJECT_DESIGN.md` §7.2 item 1
- **Built in:** `dev_phases/PHASE_6_ATELIER.md` Task 6.2

## Modules

| File | Role |
|------|------|
| `course_author.py` | The VLM authors a course as **STRICT JSON** — a documented schema (`units → lessons → items`; items are vocab entries with flashcard prompts, example sentences, grammar notes, and exercises with answers). `validate_course()` collects path-qualified errors; `VLMCourseAuthor` parses + validates + **auto-retries** with the error in the reprompt when the reply is no course at all; `MockCourseAuthor` builds a deterministic, coherent course in the sandbox. Export/import round-trips a course through JSON so a user can keep it across restarts. |
| `corrections.py` | Two short requests instead of writing the course again (KI-246): the fields that are wrong, each with what is wrong with it, and the English title, description and headings, asked for from a list of what the lessons teach. |
| `lesson_render.py` | Renders a lesson: **flashcards** via the shared Flux **T2I recipe** (`image_studio/workflows/generate_t2i.json`, batch-queued, cached in the session) and **audio** for every foreign string via `tts.synthesize()` (XTTS-v2). Owns the VRAM sequence **flashcards (Flux) → release → narrate (XTTS)** via `acquire_engine()`, which keeps the four Language-Teacher engines (VLM/Flux/XTTS/whisper) from ever co-residing. If the voice fails, the result still has the cards and `sound_missing` says so; asking again makes only the missing sound. Exercise answer checking, mirrored in the client (near-identical: the JS uses `toLowerCase()` where Python uses `casefold()`, and its punctuation set differs slightly). |
| `speaking.py` | Speaking practice: normalized-token **word-by-word alignment** of a whisper transcript onto the target sentence, per-word ✓/✗, and the verbatim honest note. |
| `service.py` | The FastAPI router under `/api/atelier/language_teacher/...`. |
| `jobs.py` | The async job authoring + lesson-media submissions use. |

## Honest limit

Speaking practice shows, verbatim:

> Offline pronunciation scoring is approximate — feedback is word-level, not phoneme-level.

## Endpoints

```
GET    /api/atelier/language_teacher/config             languages/levels/note
GET    /api/atelier/language_teacher/courses            session course list
POST   /api/atelier/language_teacher/author             author -> job id
GET    /api/atelier/language_teacher/course/{id}         full course
DELETE /api/atelier/language_teacher/course/{id}         drop a course
GET    /api/atelier/language_teacher/course/{id}/export  download course JSON
POST   /api/atelier/language_teacher/import              import course JSON
POST   /api/atelier/language_teacher/lesson_media        flashcards + audio -> job id
POST   /api/atelier/language_teacher/speaking            transcribe + word feedback
GET    /api/atelier/language_teacher/job/{id}            poll author + media jobs
```

## Sandbox

Everything model-facing runs behind the established engine interfaces (VLM /
ComfyUI-Flux / XTTS / whisper), so the whole pipeline runs end to end in
`EXECUTION_MODE="mock"`. Prove it: `pytest tests/test_language_teacher.py` and
`python scripts/demo_language_teacher.py`. Real authoring/image/audio/transcription
quality + real VRAM are deferred to Phase 8 (`docs/DEFERRED_VERIFICATION.md`
rows DV-211…DV-217).
