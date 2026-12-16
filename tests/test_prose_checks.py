"""Novels and essays are judged by what was written, not by the plan (KI-187), and a text
that ran out of room gets its ending (KI-186)."""

import asyncio
import json
import re

import pytest

from backend import vlm
from backend.products.text_hub import longform, prose, text_checks, writers

A = "The keeper carried the lamp down to the harbour wall."
B = "Nobody in the village had seen the boat come in that night."
C = "She counted the coins twice and put them back in the tin."
LONG = f"{A} {B} {C}"


def run(coro):
    return asyncio.run(coro)


def user(messages):
    content = messages[-1]["content"]
    return content if isinstance(content, str) else " ".join(part.get("text", "") for part in content)


class Model:
    """Gives `replies` one after the other and keeps what it was asked."""

    def __init__(self, *replies):
        self.replies, self.asked, self.settings = list(replies), [], []

    async def chat(self, messages, **settings):
        self.asked.append(messages)
        self.settings.append(settings)
        return self.replies.pop(0)


def cut(text):
    return vlm.Reply(text, finish_reason="length")


# --- sentences ----------------------------------------------------------------------------


@pytest.mark.parametrize("text, kept", [
    (f"{A} And then the", A), (f'"{A}" she said. And', f'"{A}" she said.'), ("He met Dr. Vale in the", "He met Dr. Vale in the"),
    ("灯は消えた。そして彼", "灯は消えた。"), (A, A), ("no end at all", "no end at all"),
])
def test_a_text_up_to_its_last_whole_sentence(text, kept):
    assert text_checks.to_last_sentence(text) == kept


def test_repeats_count_only_whole_sentences_of_some_length():
    known = text_checks.known_sentences(f"{A} She nodded.")
    assert text_checks.Repeats(f"{B} She nodded.", known).share == 0
    repeats = text_checks.Repeats(f"{A.upper()} {B}", known)
    assert repeats.sentences == [A.upper()] and 0.4 < repeats.share < 0.6
    assert 0.4 < text_checks.Repeats(f"{A} {A}", set()).share < 0.6  # within the text itself


def test_only_paragraphs_repeated_whole_are_dropped():
    known = text_checks.known_sentences(f"{A} {B}")
    assert text_checks.drop_repeated_paragraphs(f"It rained.\n\n{A} {B}\n\n{A} {C}\n\nShe nodded.", known) == \
        f"It rained.\n\n{A} {C}\n\nShe nodded."


# --- asking for text -------------------------------------------------------------------------


def test_a_text_that_ran_out_of_room_gets_its_ending():
    model = Model(cut(f"{A}\n\n{B} She coun"), C)
    assert run(prose.write(model, [vlm.make_text_message("user", "Write.")], max_tokens=50, temperature=0.8)) == \
        f"{A}\n\n{B} {C}"
    assert model.asked[1][1]["role"] == "assistant" and "cut off" in user(model.asked[1])


def test_an_ending_that_is_cut_off_too_stops_at_a_whole_sentence_and_repeats_nothing():
    model = Model(cut(f"{A} {B}\n\nShe"), cut(f"{A} {B}\n\n{C} And when"))
    assert run(prose.write(model, [vlm.make_text_message("user", "Write.")], max_tokens=50, temperature=0.8)) == \
        f"{A} {B}\n\n{C}"


def test_a_finished_text_is_one_call():
    model = Model(vlm.Reply(LONG, finish_reason="stop"))
    assert run(prose.write(model, [vlm.make_text_message("user", "Write.")], max_tokens=50, temperature=0.8)) == LONG
    assert "repeat_penalty" not in model.settings[0]


@pytest.mark.parametrize("second, kept", [(C, C), (f"{A} {B}", f"{A} {C}")], ids=["better", "worse"])
def test_a_text_that_repeats_is_written_once_more(second, kept):
    known = text_checks.known_sentences(f"{A} {B}")
    model = Model(f"{A} {C}", second)
    assert run(prose.write_anew(model, [vlm.make_text_message("user", "Write.")], earlier=known, clean=str.strip,
                                max_tokens=50, temperature=0.8)) == kept
    assert f"- {A}" in user(model.asked[1]) and C not in user(model.asked[1])
    assert model.settings[1]["repeat_penalty"] > 1


def test_a_plan_that_was_cut_off_gets_more_room():
    """KI-186: the story bible fell back to the template, most likely because it was cut off."""
    model = Model(cut('{"title": "The Be'), '{"title": "The Bell"}')
    assert run(prose.ask_for_json(model, [vlm.make_text_message("user", "Plan.")], parse=longform._extract_json_object,
                                  max_tokens=800, temperature=0.5)) == {"title": "The Bell"}
    assert [s["max_tokens"] for s in model.settings] == [800, 1600]
    model = Model("Sure!", "Of course!")
    assert run(prose.ask_for_json(model, [vlm.make_text_message("user", "Plan.")], parse=longform._extract_json_object,
                                  max_tokens=800, temperature=0.5)) is None
    assert [s["max_tokens"] for s in model.settings] == [800, 800]


# --- the essay -----------------------------------------------------------------------------


class Essayist:
    """Writes like the real one did: every section ends with a conclusion of its own."""

    def __init__(self, sections):
        self.sections, self.prompts = sections, []

    async def chat(self, messages, **settings):
        prompt = user(messages)
        self.prompts.append(prompt)
        if '{"title":' in prompt:
            return json.dumps({"title": "Cars", "thesis": "They should go.",
                               "sections": [{"heading": h, "focus": "cars"} for h in self.sections]})
        if "cut off" in prompt:
            return "The last point is made here."
        number = sum("section titled" in p for p in self.prompts)
        own = [f"Point {number}.{i} is about the streets and it is a good one." for i in (1, 2)]
        text = f"{own[0]}\n\n{own[1]}\n\nIn conclusion, section {number} says it all again."
        return cut(text + "\n\nAnd one more thi") if number == 2 else text


def _essay(model):
    spec = writers.EssaySpec(topic="Cars", essay_type=writers.ESSAY_TYPES[writers.DEFAULT_ESSAY_TYPE],
                             target_words=900, tone=None, extra_instructions=None)
    return run(writers.run_essay(spec, client=model))


def test_only_the_last_section_of_an_essay_sums_up():
    model = Essayist(["Introduction", "Costs", "Air", "Conclusion"])
    essay = _essay(model)
    assert ["In conclusion" in s.text for s in essay.sections] == [False, True, False, True]
    # Section 2 was cut off in its fourth paragraph: it ends with a whole sentence now.
    assert essay.sections[1].text.endswith("The last point is made here.")
    writing = [p for p in model.prompts if "section titled" in p]
    assert ["goes on after this section" in p for p in writing] == [True, True, True, False]
    assert all("never about the essay or its sections" in p for p in writing)


def test_an_essay_section_that_repeats_an_earlier_one_is_written_again():
    outline = json.dumps({"title": "Cars", "thesis": "They should go.",
                          "sections": [{"heading": "Introduction"}, {"heading": "Conclusion"}]})
    model = Model(outline, LONG, LONG, "Something new is said about cars in this one.")
    assert [s.text for s in _essay(model).sections] == [LONG, "Something new is said about cars in this one."]


# --- the novel ------------------------------------------------------------------------------

THREADS = ["Who rings the bell?", "Where is the mayor's boat?"]


class Novelist:
    """A model that writes two scenes a chapter. `answers`: which questions each chapter's text
    answers, {chapter: [thread]}; the closing scene answers `closing`. `repeats`: the scene
    it copies from the first one at its first try. `unreadable`: chapters it gives no notes on."""

    def __init__(self, answers=None, closing=(), repeats=0, unreadable=(), cut_off=0):
        self.answers = {1: [], 2: [1], 3: [0]} if answers is None else answers
        self.closing, self.repeats, self.unreadable, self.cut_off = closing, repeats, unreadable, cut_off
        self.prompts, self.scenes = [], 0

    def of(self, kind):
        return [p for p in self.prompts if kind in p]

    async def chat(self, messages, **settings):
        prompt = user(messages)
        self.prompts.append(prompt)
        if '"characters": [{' in prompt:
            return json.dumps({
                "title": "The Bell", "genre": "mystery", "logline": "A bell rings.",
                "characters": [{"name": "Mara", "role": "keeper"}, {"name": "Tom", "role": "mayor"}],
                "settings": [{"name": "Harbour", "description": "cold"}], "style_rules": ["Short."],
                "threads": [{"description": THREADS[0], "answer": "Tom rings it to warn his son", "resolve_by_chapter": 3},
                            {"description": THREADS[1], "answer": "in the mill pond", "resolve_by_chapter": 2}]})
        if '{"chapters": [' in prompt:
            return json.dumps({"chapters": [
                {"number": 1, "title": "Chapter 1: The First Toll", "arc": "The bell rings", "pov": "Mara"},
                {"number": 2, "title": "Chapter Two - Fog", "arc": "The search", "pov": "Mara"},
                {"number": 3, "title": "Chapter 3", "arc": "The end", "pov": "Mara"}]})
        if '{"scenes": [' in prompt:
            n = len(self.of('{"scenes": ['))
            return json.dumps({"scenes": [
                {"beat": f"PLAN{n}.{i} Mara looks for the ringer.", "setting": "Harbour", "characters": ["Mara"]} for i in (1, 2)]})
        if '"happened": ' in prompt:
            n = int(re.search(r"^Chapter (\d+)", prompt, re.MULTILINE).group(1))
            if n in self.unreadable:
                return "What a lovely chapter!"
            closed = "closing scene text" in prompt
            listed = re.findall(r"^(\d+)\. (.+)$", prompt, re.MULTILINE)
            answered = [THREADS[i] for i in (self.closing if closed else self.answers.get(n, []))]
            return json.dumps({"happened": f"WRITTEN{n} Mara finds a rope.", "facts": [f"FACT{n} the rope is red"],
                               "answered": [{"question": int(k), "answer": f"ANSWER{n}"} for k, q in listed if q in answered]
                               + [{"question": 1, "answer": "not yet revealed"}, {"question": 9, "answer": "x"}]})
        if "cut off" in prompt:
            return "The boat turned for home at last."
        if "repeated sentences" in prompt:
            return "A quite different thing happened by the old mill that day."
        self.scenes += 1
        if self.scenes == self.repeats:
            return self.first
        kind = "closing scene text" if "closing scene of the book" in prompt else "scene text"
        text = (f"{kind} {self.scenes} opens on the water near the harbour.\n\n"
                f"Middle {self.scenes} of it is told at some length here.\n\nTAIL{self.scenes} is how it ends for now.")
        if self.scenes == 1:
            self.first = text
        return cut(text + " And then") if self.scenes == self.cut_off else text


def _novel(tmp_path, model, **kwargs):
    spec = longform.NovelSpec.build(premise="A bell rings in a drowned village.", target_chapters=3, words_per_chapter=1400)
    return run(longform.run_novel(spec, client=model, draft_index=longform.DraftIndex.session_local(tmp_path / "draft"), **kwargs))


def test_a_scene_goes_on_from_the_scene_before(tmp_path):
    """The second scene of a chapter used to get the end of the last chapter, as the first had."""
    model = Novelist()
    _novel(tmp_path, model)
    scenes = model.of("Now write Chapter")
    assert len(scenes) == 6
    assert "scene before this one ended" in scenes[1] and "TAIL1" in scenes[1]
    assert "previous chapter ended" in scenes[2] and "TAIL2" in scenes[2]
    assert "TAIL3" in scenes[3] and "TAIL2" not in scenes[3]
    assert "- scene 1: PLAN2.1" in scenes[3]
    assert "Go straight on" not in scenes[0] and all("Go straight on" in s for s in scenes[1:])


def test_later_chapters_get_facts_and_what_happened_not_old_prose_or_the_plan(tmp_path):
    model = Novelist()
    book = _novel(tmp_path, model)
    last = model.of("Now write Chapter 3")[0]
    assert "FACT1 the rope is red" in last and "FACT2" in last and "WRITTEN1" in last and "WRITTEN2" in last
    assert last.count("FACT1") == 1  # not said twice
    for old in ("PLAN1", "PLAN2", "scene text 1", "Middle 1", "TAIL1"):
        assert old not in last
    assert [c.summary.split(": ", 1)[1] for c in book.chapters] == [f"WRITTEN{n} Mara finds a rope." for n in (1, 2, 3)]
    assert [e.label for e in book.bible.timeline if e.chapter] == [f"WRITTEN{n} Mara finds a rope" for n in (1, 2, 3)]
    reading = model.of('"happened": ')
    assert len(reading) == 3 and "TAIL1" in reading[0] and "TAIL2" in reading[0]


def test_each_question_has_a_planned_answer_and_a_scene_that_gives_it(tmp_path):
    model = Novelist()
    _novel(tmp_path, model)
    plans, scenes = model.of('{"scenes": ['), model.of("Now write Chapter")
    assert ["in the mill pond" in p for p in plans] == [False, True, False]
    assert ["Tom rings it to warn" in p for p in plans] == [False, False, True]
    assert ["the answer: in the mill pond" in s for s in scenes] == [False] * 3 + [True] + [False] * 2
    assert ["the answer: Tom rings it" in s for s in scenes] == [False] * 5 + [True]


def test_a_question_is_resolved_only_when_the_text_answers_it(tmp_path):
    """Both real books reported every thread resolved and "consistency: ok", and solved nothing."""
    seen = []
    model = Novelist(answers={2: [1]})
    book = _novel(tmp_path, model, on_event=seen.append)
    assert [(t.description, t.status) for t in book.bible.threads] == [(THREADS[0], "open"), (THREADS[1], "resolved")]
    assert book.bible.threads[1].answer == "ANSWER2"
    report = longform.check_consistency(book)
    assert not report.ok and not report.checks["threads_resolved"] and not report.checks["central_thread_resolved"]
    assert any("Who rings the bell" in note for note in seen[-1].notes)


def test_a_question_left_open_at_the_end_gets_a_closing_scene(tmp_path):
    model = Novelist(answers={1: []}, closing=(0, 1))
    book = _novel(tmp_path, model)
    closing = model.of("closing scene of the book")[0]
    assert "Tom rings it to warn" in closing and "in the mill pond" in closing and "TAIL6" in closing
    assert book.chapters[2].scene_count == 3 and "closing scene text" in book.chapters[2].text
    assert longform.check_consistency(book).ok and longform.book_notes(book) == []
    assert len(_calls(book)) == 2 + 3 * 4 + 2


def _calls(book):
    return book.accountant.calls


def test_a_book_that_solves_itself_needs_one_call_more_a_chapter(tmp_path):
    book = _novel(tmp_path, Novelist())
    assert longform.check_consistency(book).ok and longform.book_notes(book) == []
    assert len(_calls(book)) == 2 + 3 * (1 + 2 + 1)


def test_a_chapter_without_usable_notes_answers_nothing(tmp_path):
    model = Novelist(unreadable=(2,))
    book = _novel(tmp_path, model)
    assert book.unread == [2] and book.bible.threads[1].status == "open"
    assert "PLAN2.1" in book.chapters[1].summary  # the plan is all there is
    report = longform.check_consistency(book)
    assert not report.ok and not report.checks["chapters_read"]
    assert any("couldn't sum up chapter 2." in note for note in longform.book_notes(book))


@pytest.mark.parametrize("sentence", ["The tide came in and nobody spoke of it. ", "潮が満ちても誰も何も言わなかった。"])
def test_a_chapter_too_long_for_the_window_is_noted_from_its_beginning_and_end(sentence):
    text = "BEGIN " + sentence * (90_000 // len(sentence)) + " END"
    model = Model(json.dumps({"happened": "The tide came in.", "answered": [], "facts": []}))
    plan = longform.ChapterPlan(number=1, title="Tide", arc="", pov="Mara")
    record = run(longform.record_chapter(plan, text, [], client=model, accountant=longform.TokenAccountant(window=16384)))
    sent = user(model.asked[0])
    assert record.happened == "The tide came in."
    assert "BEGIN" in sent and " END" in sent and "[…]" in sent and len(sent.encode()) < 4 * 12_000


def test_a_scene_that_copies_an_earlier_one_is_written_again(tmp_path):
    book = _novel(tmp_path, Novelist(repeats=4))
    assert "A quite different thing" in book.chapters[1].text
    assert book.repeated_share == 0 and longform.check_consistency(book).checks["not_repetitive"]


def test_a_book_that_repeats_itself_is_not_called_consistent(tmp_path):
    book = _novel(tmp_path, Novelist())
    book.chapters[2].text = book.chapters[0].text
    assert not longform.check_consistency(book).checks["not_repetitive"]
    assert any("repeats earlier sentences" in note for note in longform.book_notes(book))


def test_a_scene_that_was_cut_off_is_finished(tmp_path):
    """KI-186: the second real book ended in mid-sentence."""
    book = _novel(tmp_path, Novelist(cut_off=6))
    assert book.chapters[2].text.endswith("The boat turned for home at last.")
    assert "And then" not in book.chapters[2].text


@pytest.mark.parametrize("title, number, printed", [
    ("Chapter 1: The First Toll", 1, "Chapter 1: The First Toll"), ("chapter two - Fog", 2, "Chapter 2: Fog"),
    ("Chapter IV. Ice", 4, "Chapter 4: Ice"), ("Chapter 3", 3, "Chapter 3"), ("", 3, "Chapter 3"),
    ("Kapitel 2: Nebel", 2, "Chapter 2: Nebel"), ("第三章：霧", 3, "Chapter 3: 霧"), ("Глава 5. Лёд", 5, "Chapter 5: Лёд"),
    ("Chapters of Ice", 2, "Chapter 2: Chapters of Ice"), ("Chapter and Verse", 2, "Chapter 2: Chapter and Verse"),
    ("The Last Chapter", 9, "Chapter 9: The Last Chapter"), ("Chapter One Hundred Sheep", 1, "Chapter 1: Chapter One Hundred Sheep"),
])
def test_a_chapter_number_is_printed_once(title, number, printed):
    """KI-189: "Chapter 2: The Climb" was printed as a bare "Chapter 2"."""
    assert longform.chapter_heading(number, longform.chapter_title(title, number)) == printed


def test_chapter_titles_are_in_the_files_and_on_the_page(tmp_path, open_page):
    book = _novel(tmp_path, Novelist())
    for text in (book.draft_markdown, book.draft_text):
        assert "Chapter 1: The First Toll\n" in text and "Chapter 2: Fog\n" in text and "Chapter 3\n" in text
    result = json.dumps(book.to_public())
    assert open_page("pages/text_hub.html", """
        byId('novel-premise').value = 'A bell.';
        byId('novel-form').requestSubmit();
        await later(3000);
        return [...document.querySelectorAll('#novel-result h4')].map((h) => h.textContent);
    """, answers=f"""
        const answer = (method, path) => /novel|job/.test(path)
          ? {{ id: 'n1', status: 'done', phase: 'Done', sections: [], meta: {{}}, result: {result} }} : {{}};
    """)[:3] == ["Chapter 1: The First Toll", "Chapter 2: Fog", "Chapter 3"]
