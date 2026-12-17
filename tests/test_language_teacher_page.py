"""The Language Teacher's lesson page in a real browser: the Record button and its
microphone (KI-225), and a lesson whose sound failed (KI-224)."""

from __future__ import annotations

import ast
import inspect
import json
import re
from pathlib import Path

import pytest

from backend.products.atelier.language_teacher import exercises
from tests.test_recorder_js import MICROPHONE

PIXEL = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"

# One course with two lessons. `media` is what the media job ends with, after `mediaMs`.
SERVER = """
let media = { flashcards: [], audio: [], sound_missing: '' }, mediaMs = 0, doneAt = 0, switchMs = 0, ended = '';
const sent = [];
const lesson = (title, words) => ({ title, items: words.map((w) => (
  { type: 'vocab', term: w, translation: w, example: w + ' bitte' })) });
const course = { id: 'c1', title: 'German', language: 'de', level: 'A1', units: [
  { title: 'Unit 1', lessons: [lesson('Food', ['Brot', 'Apfel']), lesson('Travel', ['Zug', 'Bus'])] }] };
const summary = { id: 'c1', title: 'German', language_name: 'German', level: 'A1', lesson_count: 2, focus: 'x' };
const job = () => Date.now() < doneAt
  ? { id: 'm1', status: 'running', phase: 'Drawing', progress: 0.5 }
  : { id: 'm1', status: ended ? 'error' : 'complete', phase: 'Ready', progress: 1, result: media, error: ended };
const answer = async (method, path, body) => {
  if (path.endsWith('/switch')) { await later(switchMs); return {}; }
  if (path.endsWith('/language_teacher/config')) return { languages: [{ code: 'de', name: 'German' }], levels: ['A1'] };
  if (path.endsWith('/courses')) return { courses: [summary] };
  if (path.endsWith('/course/c1')) return course;
  if (path.endsWith('/lesson_media')) { sent.push(body); doneAt = Date.now() + mediaMs; return job(); }
  if (path.endsWith('/job/m1')) return job();
  return {};
};
"""

OPEN = MICROPHONE + """
const click = (el) => el.click();
const button = (name) => [...document.querySelectorAll('#view-language_teacher button')]
  .find((b) => shown(b) && b.textContent.trim() === name);
const openCourse = async () => { click(button('Open')); await later(200); };
const chooseLesson = async (n) => {
  byId('lt-lesson-select').value = String(n);
  byId('lt-lesson-select').dispatchEvent(new Event('change'));
  await later(200);
};
const recorders = () => document.querySelectorAll('#lt-recorder .recorder-btn').length;
const live = () => mics.filter((m) => m.live).length;
const recorded = () => !document.querySelector('#lt-recorder .recorder-preview').hidden;
click(document.querySelector('.hub-card[data-module=language_teacher]'));
await later(500);
await openCourse();
"""


@pytest.fixture()
def lesson_page(open_page):
    return lambda script: open_page("pages/atelier.html", OPEN + script, answers=SERVER)


# ---------------------------------------------------------------------------
# KI-225: the Record button
# ---------------------------------------------------------------------------


def test_a_lesson_opens_with_a_record_button_and_no_microphone(lesson_page):
    assert lesson_page("""
        const opened = [shown(button('Record')), recorders(), mics.length];
        click(button('Record')); await later(100);
        return [opened, mics.length, live()];
    """) == [[True, 1, 0], 1, 1]


@pytest.mark.parametrize("leave", [
    "await chooseLesson(1);",
    "click(byId('lt-course-back')); await later(200);",
    "click(document.querySelector('#view-language_teacher [data-atelier-back]')); await later(200);",
], ids=["another_lesson", "back_to_the_courses", "out_of_the_teacher"])
@pytest.mark.parametrize("during", ["", "askMs = 100;"], ids=["recording", "microphone_being_asked_for"])
def test_leaving_a_lesson_closes_the_microphone_and_drops_the_recording(lesson_page, leave, during):
    assert lesson_page(f"""
        {during}
        click(button('Record')); await later(50);
        {leave}
        const left = [recorders(), live(), recorded()];
        await later(500);
        return [left, [recorders(), live(), recorded()]];
    """) == [[1, 0, False]] * 2


def test_a_finished_recording_is_not_scored_in_another_lesson(lesson_page):
    """It was kept, so "Check pronunciation" compared it with the new lesson's sentence."""
    assert lesson_page("""
        click(button('Record')); await later(50); click(button('Stop')); await later(200);
        const before = recorded();
        await chooseLesson(1);
        click(button('Check pronunciation')); await later(100);
        return [before, recorded(), byId('lt-speaking-error').textContent];
    """) == [True, False, "Record yourself first, then check."]


def test_the_microphone_closes_before_the_server_has_unloaded_its_models(lesson_page):
    assert lesson_page("""
        click(button('Record')); await later(50);
        switchMs = 5000;
        click(document.querySelector('#view-language_teacher [data-atelier-back]')); await later(50);
        return live();
    """) == 0


def test_there_is_one_recorder_after_coming_back(lesson_page):
    assert lesson_page("""
        click(byId('lt-course-back')); await later(200); await openCourse();
        await chooseLesson(1); await chooseLesson(0);
        click(button('Record')); await later(50);
        return [recorders(), mics.length, live(), shown(button('Stop'))];
    """) == [1, 1, 1, True]


def test_cards_that_come_in_leave_the_recording_and_the_sentence_alone(lesson_page):
    assert lesson_page("""
        mediaMs = 1500;
        click(button('Prepare flashcards & audio')); await later(100);
        byId('lt-speaking-target').value = 'Apfel';
        click(button('Record')); await later(50); click(button('Stop')); await later(200);
        await later(4000);
        return [Boolean(button('Regenerate flashcards & audio')), recorded(), byId('lt-speaking-target').value];
    """) == [True, True, "Apfel"]


# ---------------------------------------------------------------------------
# KI-224: a lesson without its sound; KI-206: cards of another lesson
# ---------------------------------------------------------------------------

CARDS = f"flashcards: [{{ id: 'i0:card', item_index: 0, term: 'Brot', data_url: '{PIXEL}' }}]"


def test_a_lesson_without_sound_shows_its_cards_and_says_so(lesson_page):
    assert lesson_page("""
        media = { %s, audio: [], sound_missing: 'This lesson has no sound.' };
        click(button('Prepare flashcards & audio')); await later(3000);
        const first = [document.querySelectorAll('.lt-flashcard').length, shown(byId('lt-lesson-error')),
                       byId('lt-lesson-error').textContent];
        media = { ...media, sound_missing: '' };
        click(button('Try the sound again')); await later(3000);
        return [first, sent.map((b) => b.force), shown(byId('lt-lesson-error')),
                Boolean(button('Regenerate flashcards & audio'))];
    """ % CARDS) == [[1, True, "This lesson has no sound."], [False, False], False, True]


def test_what_one_lesson_says_is_gone_in_the_next(lesson_page):
    assert lesson_page("""
        media = { %s, audio: [], sound_missing: 'This lesson has no sound.' };
        click(button('Prepare flashcards & audio')); await later(3000);
        await chooseLesson(1);
        return [shown(byId('lt-lesson-error')), document.querySelectorAll('.lt-flashcard').length];
    """ % CARDS) == [False, 0]


def test_cards_are_not_shown_in_a_lesson_opened_meanwhile(lesson_page):
    """KI-206: the bread of the first lesson stood under the second one's train."""
    assert lesson_page("""
        mediaMs = 1500; media = { %s, audio: [], sound_missing: '' };
        click(button('Prepare flashcards & audio')); await later(100);
        await chooseLesson(1); await later(4000);
        const other = document.querySelectorAll('.lt-flashcard').length;
        return [other, Boolean(button('Prepare flashcards & audio')), shown(byId('lt-media-progress'))];
    """ % CARDS) == [0, True, False]


# ---------------------------------------------------------------------------
# KI-249: Cancel isn't a failure, and what was finished stays
# ---------------------------------------------------------------------------


def test_a_cancelled_lesson_keeps_its_cards_and_does_not_say_failed(lesson_page):
    assert lesson_page("""
        media = { %s, audio: [], sound_missing: '', unfinished: true };
        ended = 'Stopped: you cancelled it.';
        click(button('Prepare flashcards & audio')); await later(3000);
        const stopped = [document.querySelectorAll('.lt-flashcard').length, byId('lt-lesson-error').textContent];
        ended = ''; media = { ...media, unfinished: false };
        click(button('Make the missing flashcards & audio')); await later(3000);
        return [stopped, sent.map((s) => s.force), shown(byId('lt-lesson-error')),
                Boolean(button('Regenerate flashcards & audio'))];
    """ % CARDS) == [[1, "Stopped: you cancelled it."], [False, False], False, True]


def test_a_lesson_that_failed_says_so_and_keeps_its_cards(lesson_page):
    assert lesson_page("""
        media = { %s, audio: [], sound_missing: '', unfinished: true }; ended = 'the disk is full';
        click(button('Prepare flashcards & audio')); await later(3000);
        return [document.querySelectorAll('.lt-flashcard').length, byId('lt-lesson-error').textContent];
    """ % CARDS) == [1, "Media generation failed: the disk is full"]


def test_a_cancelled_lesson_without_cards_stays_as_it_was(lesson_page):
    assert lesson_page("""
        media = null; ended = 'Stopped: you cancelled it.';
        click(button('Prepare flashcards & audio')); await later(3000);
        return [Boolean(button('Prepare flashcards & audio')), byId('lt-lesson-error').textContent];
    """) == [True, "Stopped: you cancelled it."]


def test_every_lesson_says_that_the_course_is_written_by_ai(lesson_page):
    """KI-220: no check finds a wrong fact. The note is there in every lesson and can't be closed."""
    assert lesson_page("""
        const note = byId('lt-ai-note');
        const first = shown(note);
        await chooseLesson(1);
        return [first, shown(note), note.textContent.replace(/\\s+/g, ' ').trim(), note.querySelectorAll('button').length];
    """) == [True, True, ("This course is written by AI. Words, grammar rules and facts can be wrong, "
                          "so check them before you rely on them."), 0]


# ---------------------------------------------------------------------------
# KI-218: "你好。" counted as wrong on the page for "你好"
# ---------------------------------------------------------------------------


def test_an_answer_with_a_full_stop_is_right_in_every_language(open_page):
    """The page compares answers itself, with a list of signs of its own. It had "." twice and not "。"."""
    server = SERVER.replace("items: words.map((w) => (", "items: words.map((w) => w.answer ? w : (")
    ends = [".", "!", "?", "…", "。", "！", "？", "、", " "]
    seen = open_page("pages/atelier.html", OPEN + """
        const ends = %s;
        course.units[0].lessons.push(lesson('Signs', [
          { type: 'exercise', exercise_type: 'fill', question: 'Hello?', answer: '你好' }]));
        click(byId('lt-course-back')); await later(200); await openCourse(); await chooseLesson(2);
        const input = document.querySelector('.lt-exercise-input');
        const say = (text) => { input.value = text; click(button('Check')); return document.querySelector('.lt-exercise-feedback').textContent; };
        return [ends.map((end) => say('你好' + end)), say('你好吗')];
    """ % json.dumps(ends), answers=server)
    right = [exercises.normalize_answer("你好" + end) == "你好" for end in ends]
    assert seen[0] == ["✓ Correct" if ok else "✗ Not quite" for ok in right] and right[4] and seen[1] == "✗ Not quite"


def test_the_page_and_the_app_leave_out_the_same_signs():
    root = Path(__file__).parent.parent
    script = (root / "frontend/js/atelier_language_teacher.js").read_text(encoding="utf-8")
    signs = json.loads(re.search(r'const _PUNCT = (".*");', script)[1])
    code = inspect.getsource(exercises.normalize_answer)
    assert len(set(signs)) == len(signs) and set(signs) == set(ast.literal_eval(re.search(r'norm\.strip\((".*")\)', code)[1]))
