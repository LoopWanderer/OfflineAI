"""Language Teacher sub-module (Atelier, Task 6.2).

Self-authoring courses + multi-modal lessons for the 7 languages
(`01_PROJECT_DESIGN.md` §7.2 item 1):

    course_author.py  -- the VLM authors a course as STRICT JSON (schema +
                         validation + auto-retry; export/import for persistence).
    corrections.py    -- short requests that put the headings and single wrong fields
                         of a course right (KI-246).
    wording.py        -- what a flashcard, a heading and the tutor may say, and which
                         pictures a lesson gets.
    exercises.py      -- puts the exercises right that the model wrote wrongly, and
                         compares answers (the page has the same comparison).
    lesson_render.py  -- render lessons: text, Flux flashcards (batch-queued),
                         XTTS audio; the flashcards->release->narrate VRAM
                         sequence.
    speaking.py       -- speaking practice: faster-whisper (language-pinned) +
                         normalized-token word-level feedback + the honest note.
    service.py        -- the FastAPI router (mounted under
                         /api/atelier/language_teacher/...).
    jobs.py           -- the async job the authoring + lesson-media submits use.
"""
