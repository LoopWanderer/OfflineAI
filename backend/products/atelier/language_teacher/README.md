# Language Teacher (Task 6.2)

Self-authoring courses + multi-modal lessons for the 7 languages
(en/es/fr/de/ru/zh/ja), with word-level speaking-practice feedback.

- **Design spec:** `01_PROJECT_DESIGN.md` §7.2 item 1
- **Built in:** `dev_phases/PHASE_6_ATELIER.md` Task 6.2

## Models (`config.MODEL_TABLE`)

The code loads `image_primary` (FLUX.1-dev), `stt` (faster-whisper large-v3), `tts` (XTTS-v2) and `vlm` (Qwen2.5-VL-7B). `python scripts/export_product.py language_teacher` lists them with their VRAM, files and licences.

## Modules

| File | Role |
|------|------|
| `course_author.py` | The VLM authors a course as **STRICT JSON** — a documented schema (`units → lessons → items`; items are vocab entries with flashcard prompts, example sentences, grammar notes, and exercises with answers). `validate_course()` collects path-qualified errors; `VLMCourseAuthor` parses + validates + **auto-retries** with the error in the reprompt when the reply is no course at all; `MockCourseAuthor` builds a deterministic, coherent course in the sandbox. Export/import round-trips a course through JSON so a user can keep it across restarts. |
| `corrections.py` | Two short requests instead of writing the course again (KI-246): the fields that are wrong, each with what is wrong with it, and the English title, description and headings, asked for from a list of what the lessons teach. |
| `exercises.py` | Exercises with one right answer (KI-220): the code sets the gap where the answer goes, the model then solves its own exercises without seeing the answers and one it answers otherwise, or in two ways, is dropped, and a lesson left without any gets one made from its own words. `normalize_answer()`, which compares answers, is here too. |
| `wording.py` | Which language a text is in, from its script and its small words (KI-199, KI-220). A course explains itself in English, and a flashcard's description must be English, because FLUX draws little else. |
| `lesson_render.py` | Renders a lesson: **flashcards** via the shared Flux **T2I recipe** (`image_studio/workflows/generate_t2i.json`, batch-queued, cached in the session) and **audio** for every foreign string via `tts.synthesize()` (XTTS-v2). Owns the VRAM sequence **flashcards (Flux) → release → narrate (XTTS)** via `acquire_engine()`, which keeps the four Language-Teacher engines (VLM/Flux/XTTS/whisper) from ever co-residing. If the voice fails, the result still has the cards and `sound_missing` says so; asking again makes only the missing sound. After Cancel the finished cards stay (KI-249). `check_answer()` checks an exercise; the page does the same itself (near-identical: the JS uses `toLowerCase()` where Python uses `casefold()`, and its punctuation list lacks the full-width full stop "。"). |
| `speaking.py` | Speaking practice: normalized-token **word-by-word alignment** of a whisper transcript onto the target sentence, per-word ✓/✗, and the verbatim honest note. Chinese characters that are read the same count as the same (KI-067; needs `pypinyin`, which comes with the voice engine), and so do katakana and hiragana; a word in kanji against the same word in kana doesn't. |
| `service.py` | The FastAPI router under `/api/atelier/language_teacher/...`. |
| `jobs.py` | The async job authoring + lesson-media submissions use. |

## Limits (`backend/config.py`, `LANGUAGE_TEACHER_*`)

- 12 courses in a session. A full library is refused before the writing starts (KI-244).
- A course has at least 2 units: a missing one is asked for. An unusable reply is asked for again up to 2 times, and
  so are single wrong fields; what is still wrong then is taken out.
- Flashcards are 768 px, 20 steps.
- The page says that the course was written by AI and may have mistakes.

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
quality + real VRAM: rows DV-211…DV-217 in `docs/DEFERRED_VERIFICATION.md`, run on
Linux on 2026-12-16. Courses are written reliably now (DV-400), but still have wrong
facts and thin lessons, and 85 % of the exercises have one right answer (DV-389).
