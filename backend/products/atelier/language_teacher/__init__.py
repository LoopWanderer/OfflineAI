"""Language Teacher sub-module (Atelier, Task 6.2).

Self-authoring courses + multi-modal lessons for the 7 languages
(`01_PROJECT_DESIGN.md` §7.2 item 1):

    course_author.py  -- the VLM authors a course as STRICT JSON (schema +
                         validation + auto-retry; export/import for persistence).
    lesson_render.py  -- render lessons: text, Flux flashcards (batch-queued),
                         XTTS audio; the flashcards->release->narrate VRAM
                         sequence; client-mirrored exercise checking.
    speaking.py       -- speaking practice: faster-whisper (language-pinned) +
                         normalized-token word-level feedback + the honest note.
    service.py        -- the FastAPI router (mounted under
                         /api/atelier/language_teacher/...).
    jobs.py           -- the async job the authoring + lesson-media submits use.
"""
