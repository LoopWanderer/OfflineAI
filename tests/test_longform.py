"""Tests for the Text Hub Novel Writer + long-book pipeline (Task 1.6).

`dev_phases/PHASE_1_TEXT_HUB.md` Task 1.6, `01_PROJECT_DESIGN.md` §3.2 "Novel
Writer" / §3.3 "Long-book method", and the `02_DEVELOPMENT_PLAN.md`
risk-register row "7B brain vs 14B text depth" (validate the 200-300pp pipeline
on a short book first). `backend/products/text_hub/longform.py` is the long-book
ENGINE behind `POST /api/text_hub/novel`: the StoryBible (generated from the
premise + UPDATED after every chapter), hierarchical generation (premise ->
book outline -> per-chapter outline -> scene beats -> scene prose), rolling
chapter summaries, a SESSION-LOCAL FAISS draft index (the KB embedding utilities
but a SEPARATE index -- never the shared KB), a checkpointed async job, and
per-call token budgeting.

Everything here runs FOR REAL in the sandbox (dev_phases/01_SANDBOX_WORKFLOW.md
§2): the hierarchical planning + deterministic fallbacks, the bible
generate/update/merge, the rolling summaries, the FAISS retrieval (real
faiss-cpu + the mock embedder), the assembly, the token budgeting, the
consistency check, and the job/route wiring are all genuine code paths under
test; only the VLM is the behavior mock (`vlm.MockVLMClient`), so only the
generated *prose quality*, real semantic retrieval, and real tokenizer counts
are deferred to Phase 8 (`docs/DEFERRED_VERIFICATION.md`).
"""

from __future__ import annotations

import asyncio
import json
import re
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend import config, idle_policy, model_manager, resource_monitor, session, vlm
from backend.knowledge_base import kb_service, retrieve
from backend.main import app
from backend.products.text_hub import jobs, longform

client = TestClient(app)


def run(coro):
    return asyncio.run(coro)


def _mock_client() -> vlm.MockVLMClient:
    return vlm.MockVLMClient(token_delay_s=0)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def kb_env(monkeypatch, tmp_path):
    """An isolated, EMPTY temp-backed KnowledgeBase swapped in as the app-wide
    singleton, so `kb_client.ground()` (called with no explicit kb=, exactly as
    longform.py calls it) retrieves against a store THIS test controls -- and so
    a test can assert the SHARED KB is never touched by the draft index."""
    kb = kb_service.KnowledgeBase(
        store_dir=tmp_path / "kb",
        retriever=retrieve.Retriever(index_dir=tmp_path / "kb" / "index"),
    )
    monkeypatch.setattr(kb_service, "_kb", kb)
    return kb


@pytest.fixture()
def draft_index(tmp_path):
    """A session-local draft index rooted in a throwaway temp dir (never the
    shared KB store)."""
    return longform.DraftIndex.session_local(tmp_path / "draft")


@pytest.fixture()
def novel_env(monkeypatch, tmp_path):
    """Route-level isolation (mirrors test_writers.py's essay_env): the no-GPU
    VRAM fallback, an isolated temp KB, a throwaway session temp root, a
    zero-delay mock VLM, and fresh Model-Manager/idle-policy/session state."""
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    kb = kb_service.KnowledgeBase(
        store_dir=tmp_path / "kb",
        retriever=retrieve.Retriever(index_dir=tmp_path / "kb" / "index"),
    )
    monkeypatch.setattr(kb_service, "_kb", kb)
    store = session.get_store()
    monkeypatch.setattr(store, "tmp_root", tmp_path / "session_tmp")
    mock = _mock_client()
    monkeypatch.setattr(vlm, "_client", mock)
    manager = model_manager.get_manager()
    policy = idle_policy.get_policy()
    manager.release_all()
    policy.clear()
    store.wipe_all()
    yield SimpleNamespace(kb=kb, mock=mock, manager=manager, policy=policy, store=store)
    manager.release_all()
    policy.clear()
    store.wipe_all()


PREMISE = (
    "Detective Mara Voss hunts a jewel thief across the flooding old city while "
    "her estranged partner Bram guards a secret that could sink them both."
)


def _spec(premise=PREMISE, **kw) -> longform.NovelSpec:
    kw.setdefault("target_chapters", 5)
    kw.setdefault("words_per_chapter", 1000)
    return longform.NovelSpec.build(premise=premise, **kw)


async def _run(spec, *, index, client=None, **kw) -> longform.NovelResult:
    return await longform.run_novel(
        spec, draft_index=index, client=client or _mock_client(), **kw
    )


# ===========================================================================
# NovelSpec -- normalization, clamping, validation
# ===========================================================================


def test_novel_spec_build_normalizes_and_validates():
    spec = longform.NovelSpec.build(
        premise="  a robot learns to paint  ", genre="  sci-fi ",
        target_chapters=5, words_per_chapter=1200, style_notes="  wry ",
    )
    assert spec.premise == "a robot learns to paint"
    assert spec.genre == "sci-fi"
    assert spec.target_chapters == 5
    assert spec.words_per_chapter == 1200
    assert spec.style_notes == "wry"
    assert spec.target_words == 6000


def test_novel_spec_rejects_empty_premise():
    with pytest.raises(longform.NovelSpecError):
        longform.NovelSpec.build(premise="   ")


def test_novel_spec_blank_optionals_become_none():
    spec = longform.NovelSpec.build(premise="x", genre="  ", style_notes="")
    assert spec.genre is None and spec.style_notes is None
    assert spec.genre_display == "literary"  # a display default, not None


def test_clamp_chapters_defaults_and_clamps():
    assert longform.clamp_chapters(None) == config.NOVEL_DEFAULT_CHAPTERS
    assert longform.clamp_chapters(0) == config.NOVEL_MIN_CHAPTERS
    assert longform.clamp_chapters(10_000) == config.NOVEL_MAX_CHAPTERS
    assert longform.clamp_chapters(7) == 7
    assert longform.clamp_chapters("nope") == config.NOVEL_DEFAULT_CHAPTERS


def test_clamp_words_per_chapter_defaults_and_clamps():
    assert longform.clamp_words_per_chapter(None) == config.NOVEL_DEFAULT_WORDS_PER_CHAPTER
    assert longform.clamp_words_per_chapter(1) == config.NOVEL_MIN_WORDS_PER_CHAPTER
    assert longform.clamp_words_per_chapter(1_000_000) == config.NOVEL_MAX_WORDS_PER_CHAPTER


def test_plan_scene_count_scales_and_clamps():
    assert longform.plan_scene_count(1400) == 2  # ~700 words/scene
    assert longform.plan_scene_count(100) == config.NOVEL_MIN_SCENES_PER_CHAPTER
    assert longform.plan_scene_count(1_000_000) == config.NOVEL_MAX_SCENES_PER_CHAPTER


def test_scene_max_output_tokens_is_clamped():
    assert longform.scene_max_output_tokens(1) == config.NOVEL_SCENE_MIN_OUTPUT_TOKENS
    assert longform.scene_max_output_tokens(100_000) == config.NOVEL_SCENE_MAX_OUTPUT_TOKENS


# ===========================================================================
# Name mining (the deterministic cast planner)
# ===========================================================================


def test_mine_names_joins_runs_and_strips_titles():
    assert longform._mine_names("Detective Mara Voss chased the thief.", 4) == ["Mara Voss"]
    got = longform._mine_names("Elin fled while Warden Kael pursued.", 4)
    assert "Elin" in got


def test_mine_names_filters_sentence_starters():
    # "When"/"While"/"The" are sentence-starters, not names.
    assert longform._mine_names("When the storm broke, all was lost.", 4) == []


def test_derive_cast_uses_pool_when_premise_has_no_names():
    cast = longform._derive_cast("a lonely lighthouse keeper finds a bottle", "drama")
    assert len(cast) == 4
    assert cast[0].name in longform._NAME_POOL
    assert cast[0].role == "protagonist"


# ===========================================================================
# StoryBible -- fallback build, render budget, JSON parse, update
# ===========================================================================


def test_build_fallback_bible_is_structurally_consistent():
    spec = _spec(target_chapters=5)
    bible = longform.build_fallback_bible(spec)
    assert not bible.model_authored
    assert len(bible.characters) >= 1
    assert "Mara Voss" in bible.character_names()
    assert bible.style_rules
    # Threads are scheduled to resolve WITHIN the book, central one at the end.
    assert bible.threads
    assert bible.threads[0].resolve_by_chapter == 5
    assert all(1 <= t.resolve_by_chapter <= 5 for t in bible.threads)


def test_bible_render_respects_token_budget():
    bible = longform.build_fallback_bible(_spec())
    # A tiny budget forces truncation; a generous one does not.
    tiny = bible.render(budget_tokens=20)
    assert len(tiny) <= longform.tokens_to_chars(20)
    assert "STORY BIBLE" in tiny
    big = bible.render(budget_tokens=2000)
    assert "Characters:" in big and "plot threads" in big.lower()


def test_bible_update_after_chapter_evolves_and_bumps_revision():
    spec = _spec(target_chapters=3)
    bible = longform.build_fallback_bible(spec)
    plan = longform.ChapterPlan(number=1, title="Chapter 1", arc="Setup: the world.")
    outline = longform.build_fallback_chapter_outline(spec, bible, plan, 2)
    before = bible.revision
    open_before = len(bible.open_threads())
    bible.update_after_chapter(1, plan, outline, "Ch.1 summary")
    assert bible.revision == before + 1
    assert bible.timeline[-1].chapter == 1
    # The thread scheduled for ch.1 (the bond, resolve_by=n-1=2? no -> ch3 book)
    # -- at least the counters are consistent.
    assert len(bible.open_threads()) <= open_before
    assert "Ch.1" in bible.synopsis


def test_parse_bible_reads_model_json():
    spec = _spec(target_chapters=4)
    reply = (
        'Here is the bible: {"title": "Tidewrack", "genre": "mystery", '
        '"logline": "A detective races the flood.", '
        '"characters": [{"name": "Mara", "role": "protagonist", '
        '"description": "sharp", "arc": "learns to trust"}, '
        '{"name": "Bram", "role": "antagonist"}], '
        '"settings": [{"name": "the old city"}], '
        '"style_rules": ["noir, first person"], '
        '"threads": [{"description": "who is the thief", "resolve_by_chapter": 4}]}'
    )
    bible = longform.parse_bible(reply, spec)
    assert bible is not None and bible.model_authored
    assert bible.title == "Tidewrack"
    assert bible.character_names() == ["Mara", "Bram"]
    assert bible.threads[0].resolve_by_chapter == 4  # central closes at finale


def test_parse_bible_returns_none_on_non_json():
    # The mock VLM emits no JSON -> None -> caller falls back.
    assert longform.parse_bible("[mock vlm] no json here", _spec()) is None
    assert longform.parse_bible("", _spec()) is None


# ===========================================================================
# Book outline + chapter outline (hierarchical levels 1 + 2)
# ===========================================================================


def test_fallback_outline_has_arc_shape_and_exact_count():
    spec = _spec(target_chapters=5)
    bible = longform.build_fallback_bible(spec)
    outline = longform.build_fallback_outline(spec, bible)
    assert len(outline.chapters) == 5
    assert "Setup" in outline.chapters[0].arc
    assert "Resolution" in outline.chapters[-1].arc


class _Planner:
    """A model that plans the chapters it is asked for. `per_reply`: how many fit in one
    reply before it is cut off (KI-200: about 30 short ones in 1,400 tokens). `fails`:
    numbers of the requests it answers with prose. `restarts`: counts from 1 in every part."""

    def __init__(self, per_reply=99, fails=(), restarts=False):
        self.per_reply, self.fails, self.restarts = per_reply, fails, restarts
        self.asked = []  # the chapters each request asks for
        self.prompts = []

    async def chat(self, messages, *, max_tokens=None, temperature=None, **kwargs):
        prompt = longform.messages_text(messages)
        if '{"chapters": [' not in prompt:
            return "The tide came in."
        self.prompts.append(prompt)
        part = re.search(r"numbers (\d+) to (\d+)", prompt)
        whole = re.search(r"Plan EXACTLY (\d+) chapters", prompt)
        first, last = (int(part[1]), int(part[2])) if part else (1, int(whole[1]))
        self.asked.append((first, last))
        if len(self.asked) in self.fails:
            return "Of course! What a lovely premise."
        shift = first - 1 if self.restarts else 0
        reply = json.dumps({"chapters": [
            {"number": n - shift, "title": f"Title {n}", "arc": f"Arc {{{n}}}", "pov": "Mara"}
            for n in range(first, last + 1)]})
        cut = reply.find(f'"title": "Title {first + self.per_reply}"')
        return reply if cut < 0 else reply[:cut + 5]


def _planned(client, chapters):
    spec = _spec(target_chapters=chapters)
    bible = longform.build_fallback_bible(spec)
    parts = []
    outline = run(longform.generate_book_outline(
        spec, bible, client=client, accountant=longform.TokenAccountant(),
        on_part=lambda first, last: parts.append((first, last))))
    assert [c.number for c in outline.chapters] == list(range(1, chapters + 1))
    assert parts == client.asked
    return outline, longform.plan_notes(bible, outline)[1:]  # the first is about the bible


def test_a_long_books_plan_is_asked_for_in_parts():
    """KI-200: 60 chapters don't fit in one reply; the cut-off reply was thrown away and
    the book silently got the app's standard plan."""
    client = _Planner(per_reply=30)
    outline, notes = _planned(client, 60)
    assert [c.title for c in outline.chapters] == [f"Title {n}" for n in range(1, 61)]
    assert client.asked == [(1, 12), (13, 24), (25, 36), (37, 48), (49, 60)]
    assert outline.model_authored and notes == []
    assert "12. Title 12: Arc {12}" in client.prompts[1]  # it knows what came before
    assert ["end the book" in p for p in client.prompts] == [False] * 4 + [True]


def test_a_short_books_plan_is_still_one_request():
    client = _Planner()
    assert _planned(client, 12)[0].model_authored
    assert client.asked == [(1, 12)] and "in parts" not in client.prompts[0]


@pytest.mark.parametrize("client", [_Planner(per_reply=5), _Planner(restarts=True)],
                         ids=["cut_off", "counts_from_1_again"])
def test_a_plan_that_comes_back_otherwise_is_completed(client):
    outline, notes = _planned(client, 24)
    assert [c.title for c in outline.chapters] == [f"Title {n}" for n in range(1, 25)]
    assert notes == []


def test_one_bad_reply_is_asked_for_again():
    client = _Planner(fails=(2,))
    outline, notes = _planned(client, 24)
    assert client.asked == [(1, 12), (13, 24), (13, 24)]
    assert outline.model_authored and notes == []


def test_the_user_is_told_which_chapters_follow_the_standard_plan():
    outline, notes = _planned(_Planner(fails=(2, 3)), 36)
    assert outline.template_chapters == list(range(13, 25))
    assert outline.chapters[24].title == "Title 25"
    assert len(notes) == 1 and "chapters 13 to 24." in notes[0]

    outline, notes = _planned(_Planner(fails=range(1, 99)), 5)
    assert outline.template_chapters == [1, 2, 3, 4, 5] and not outline.model_authored
    assert len(notes) == 1 and "standard plan" in notes[0]


def test_a_model_that_plans_one_chapter_at_a_time_is_not_asked_for_ever():
    client = _Planner(per_reply=1)
    outline, notes = _planned(client, 24)
    assert len(client.asked) == 8
    assert outline.template_chapters == list(range(9, 25)) and "9 to 24" in notes[0]


STORY = longform.Story(truth="TRUTH the pilot did it.", answers=[], ending="ENDING the bell is raised.",
                       acts=["ACT1 the theft", "ACT2 the flight", "ACT3 the trial"])


def _planned_with_story(client, chapters):
    spec = _spec(target_chapters=chapters)
    bible = longform.build_fallback_bible(spec)
    bible.truth, bible.acts, bible.ending = STORY.truth, STORY.acts, STORY.ending
    outline = run(longform.generate_book_outline(spec, bible, client=client, accountant=longform.TokenAccountant()))
    return outline


class _Repeater:
    """Plans 12 chapters a reply. In its second part chapter 15 is chapter 3 again, unless
    it is told so (or, `stubborn`, even then)."""

    def __init__(self, stubborn=False):
        self.stubborn, self.prompts = stubborn, []

    async def chat(self, messages, **settings):
        prompt = longform.messages_text(messages)
        self.prompts.append(prompt)
        first, last = map(int, re.search(r"numbers (\d+) to (\d+)", prompt).groups())
        repeat = "told some things twice" not in prompt or self.stubborn
        chapters = []
        for n in range(first, last + 1):
            own = "".join(chr(97 + int(d)) for d in str(3 if n == 15 and repeat else n))
            chapters.append({"number": n, "title": f"The {own} tide", "pov": "Mara",
                             "arc": " ".join(f"{word}{own}x" for word in ("boat", "rope", "lamp", "coin", "mast"))})
        return json.dumps({"chapters": chapters})


def test_each_part_of_a_long_plan_gets_only_its_own_act():
    """KI-237: shown the whole story, a plan of 60 chapters was over by chapter 10."""
    client = _Repeater()
    _planned_with_story(client, 30)
    first, second, _, third = client.prompts  # the second part was asked for twice
    assert "chapters 1 to 10: ACT1" in first and "don't tell any of it yet: ACT2" in first and "ACT3" not in first
    assert "chapters 11 to 20: ACT2" in second and "ACT1" not in second and "don't tell any of it yet: ACT3" in second
    assert "chapters 21 to 30: ACT3" in third and "ACT2" not in third and "ENDING" in third
    assert "ENDING" not in first + second and all("TRUTH" in p for p in client.prompts)


@pytest.mark.parametrize("stubborn", [False, True])
def test_a_chapter_that_tells_an_earlier_one_again_is_planned_anew(stubborn):
    client = _Repeater(stubborn)
    outline = _planned_with_story(client, 24)
    assert len(client.prompts) == 3  # once more, not for ever
    assert "chapter 15 (The d tide" in client.prompts[2] and "chapter 3 (The d tide" in client.prompts[2]
    titles = [c.title for c in outline.chapters]
    assert len(titles) == 24 and (len(set(titles)) == 23) == stubborn


@pytest.mark.parametrize("acts, total, spans", [
    (5, 60, [(1, 12), (13, 24), (25, 36), (37, 48), (49, 60)]), (3, 25, [(1, 8), (9, 17), (18, 25)]),
    (2, 13, [(1, 6), (7, 13)]),
    (3, 5, [(1, 2), (3, 3), (4, 5)]), (3, 3, [(1, 1), (2, 2), (3, 3)]), (1, 1, [(1, 1)]), (2, 2, [(1, 1), (2, 2)]),
])
def test_the_acts_share_out_the_chapters(acts, total, spans):
    assert longform._act_spans(acts, total) == spans and longform._n_acts(total) == acts


def test_a_story_needs_all_its_parts_and_an_ending():
    good = {"truth": "T", "answers": ["a", "b", "c"], "parts": ["1", {"part": 2, "happens": "2"}, "3", "4"], "ending": "E"}
    story = longform.parse_story(json.dumps(good), 2, 3)
    assert story.acts == ["1", "2", "3 4"] and story.answers == ["a", "b"] and story.ending == "E"
    assert longform.parse_story(json.dumps(good), 4, 3).answers == ["a", "b", "c", ""]
    assert longform.parse_story(json.dumps({**good, "ending": ""}), 2, 3) is None
    assert longform.parse_story(json.dumps(good), 2, 5) is None and longform.parse_story("Sure!", 2, 3) is None


def test_an_answer_that_says_nothing_is_asked_for_again():
    """KI-239: the planned answer was "a secret about the truth", so no text could give one."""
    spec = _spec(target_chapters=3)
    bible = longform.build_fallback_bible(spec)
    bible.threads = [longform.PlotThread(description=q) for q in ("What is in the box?", "Who sent it?")]
    prompts = []

    class Vague:
        async def chat(self, messages, **settings):
            prompts.append(longform.messages_text(messages))
            box = "A great secret." if len(prompts) == 1 else "The mayor's forged map."
            return json.dumps({"truth": "T", "answers": [box, "Her uncle Bram"], "parts": ["1", "2", "3"], "ending": "E"})

    run(longform.generate_story(spec, bible, client=Vague(), accountant=longform.TokenAccountant()))
    assert len(prompts) == 2 and prompts[1].endswith("- What is in the box?")
    assert [t.answer for t in bible.threads] == ["The mayor's forged map.", "Her uncle Bram"]


def test_a_thread_with_several_questions_becomes_several():
    """KI-239: one of three was answered, and all three counted as solved."""
    assert longform._single_questions("What is the key for? Who is the stranger? What does he hide?") == \
        ["What is the key for?", "Who is the stranger?", "What does he hide?"]
    assert longform._single_questions("Who sent it, and why?") == ["Who sent it, and why?"]
    assert longform._single_questions("The feud of the two houses") == ["The feud of the two houses"]


def test_an_open_question_is_not_taken_up_in_every_chapter_after_its_own():
    bible = longform.build_fallback_bible(_spec(target_chapters=9))
    bible.threads = [longform.PlotThread(description="Q", resolve_by_chapter=3)]
    assert [n for n in range(1, 10) if bible.due_threads(n, 9)] == [3, 4, 9]


def test_the_novel_job_carries_the_notes(draft_index, monkeypatch):
    from backend.products.text_hub import service

    monkeypatch.setattr(service, "_touch_novel_idle", lambda: None)
    job = jobs.new_job("text_hub", "novel")
    seen = []
    report = service._make_novel_reporter(job)

    def on_event(event):
        report(event)
        seen.append(job.to_public()["phase"])

    run(_run(_spec(target_chapters=2), index=draft_index, client=_Planner(fails=range(99)),
             on_event=on_event))
    assert "Planning the chapters" in seen
    notes = job.to_public()["meta"]["notes"]
    assert "story bible" in notes[0] and "chapter plan" in notes[1]
    # And, when the book is finished, what is wrong with it (KI-187).
    assert "scene plan" in notes[2] and "may still be open" in notes[3] and "couldn't sum up" in notes[4]


def test_the_novel_page_shows_the_notes(open_page):
    """At once, not only when the first chapter is done; and gone with the next draft."""
    assert open_page("pages/text_hub.html", """
        byId('novel-premise').value = 'A thief.';
        byId('novel-form').requestSubmit();
        await later(3000);
        const seen = [[byId('novel-notes').textContent, byId('novel-notes').hidden]];
        notes = [];
        byId('novel-form').requestSubmit();
        await later(3000);
        seen.push([byId('novel-notes').textContent, byId('novel-notes').hidden]);
        return seen;
    """, answers="""
        let notes = ['A standard plan was used.'];
        const answer = (method, path) => /novel|job/.test(path)
          ? { id: 'n1', status: 'running', phase: 'Writing', sections: [], meta: { notes } } : {};
    """) == [["A standard plan was used.", False], ["", True]]


def test_the_novel_page_shows_what_a_stopped_book_had_planned_and_where_an_answer_stands(open_page):
    """KI-237, KI-239: the rest of the plan, and the sentence that answers a question."""
    assert open_page("pages/text_hub.html", """
        byId('novel-premise').value = 'A thief.';
        byId('novel-form').requestSubmit();
        await later(3000);
        const items = [...byId('novel-bible-body').querySelectorAll('li')].map((li) => li.textContent);
        return [items, byId('novel-result').hidden, byId('novel-error').textContent];
    """, answers="""
        const result = { title: 'T', complete: false, chapter_count: 1, word_count: 2,
          chapters: [{ index: 1, title: 'Fog', heading: 'Chapter 1: Fog', text: 'It rained.' }],
          story_bible: { threads: [{ description: 'Who rings?', status: 'resolved', resolved_chapter: 1, answer: 'Tom',
                                     evidence: '"It was Tom."' }] },
          plan: { chapters: [{ number: 1, heading: 'Chapter 1: Fog', arc: 'A' }, { number: 2, heading: 'Kapitel 2: Eis', arc: 'They skate.' }] } };
        const answer = (method, path) => /novel|job/.test(path)
          ? { id: 'n1', status: 'cancelled', error: 'Stopped.', sections: [], meta: {}, result } : {};
    """) == [["Who rings? (resolved ch.1: Tom) — in the text: “It was Tom.”", "Kapitel 2: Eis — They skate."],
             False, "Stopped."]


@pytest.mark.parametrize("status", ["complete", "cancelled"])
def test_the_novel_page_always_says_that_a_book_is_a_draft(open_page, status):
    """KI-237, KI-239: events still come twice, and no check finds them all."""
    before, after, copied = open_page("pages/text_hub.html", """
        document.querySelector('.hub-card[data-view=novel]').click();
        const said = () => ['novel-form-note', 'novel-draft-note']
          .filter((id) => !byId(id).closest('[hidden]')).map((id) => byId(id).textContent);
        const before = said();
        byId('novel-premise').value = 'A thief.';
        byId('novel-form').requestSubmit();
        await until(() => !byId('novel-result').hidden, 'the book');
        return [before, said(), byId('novel-output').textContent];
    """, answers="""
        const result = { title: 'T', complete: %s, chapter_count: 1, word_count: 2, draft_markdown: '# T',
          chapters: [{ index: 1, title: 'Fog', text: 'It rained.' }], story_bible: {} };
        const answer = (method, path) => /novel|job/.test(path)
          ? { id: 'n1', status: '%s', phase: 'Done', error: '', sections: [], meta: {}, result } : {};
    """ % (("true" if status == "complete" else "false"), status))
    assert len(before) == 1 and len(after) == 2
    for text in before + after:
        assert "draft" in text and "vents can repeat" in text
    assert "draft" not in copied  # what is read and copied is the book alone


def test_fallback_chapter_outline_scene_count_and_canon():
    spec = _spec(words_per_chapter=1400)  # -> 2 scenes
    bible = longform.build_fallback_bible(spec)
    plan = longform.build_fallback_outline(spec, bible).chapters[0]
    outline = longform.build_fallback_chapter_outline(spec, bible, plan, 2)
    assert len(outline.scenes) == 2
    # Every scene references only bible-canon characters + settings.
    canon = set(bible.character_names())
    for scene in outline.scenes:
        assert set(scene.characters) <= canon
        assert scene.setting in {s.name for s in bible.settings}


def test_parse_chapter_outline_drops_off_canon_names():
    spec = _spec()
    bible = longform.build_fallback_bible(spec)
    plan = longform.build_fallback_outline(spec, bible).chapters[0]
    # "Stranger" is not in the bible -> dropped; the known POV is kept.
    reply = (
        '{"scenes": [{"beat": "a meeting", "setting": "nowhere", '
        '"characters": ["Stranger"]}]}'
    )
    outline = longform.parse_chapter_outline(reply, spec, bible, plan, 1)
    assert outline is not None
    canon = set(bible.character_names())
    for scene in outline.scenes:
        assert set(scene.characters) <= canon  # off-canon "Stranger" dropped
        assert scene.setting in {s.name for s in bible.settings}


# ===========================================================================
# Token budgeting -- the "no context overflows" guarantee
# ===========================================================================


def test_token_accountant_records_and_flags_overflow():
    acct = longform.TokenAccountant(window=100)
    small = [vlm.make_text_message("user", "hi")]
    b = acct.account("small", small, max_output_tokens=10)
    assert not b.overflow and b.total_tokens == b.prompt_tokens + 10
    # A message that busts the window raises ContextBudgetError (the guard).
    big = [vlm.make_text_message("user", "x" * 10_000)]
    with pytest.raises(longform.ContextBudgetError):
        acct.account("big", big, max_output_tokens=10)


class _NoGuardAccountant(longform.TokenAccountant):
    """Books every call and lets it through, even one over the window. KI-017: the
    real one raises on an overflow, so a test that only read its log afterwards
    could never see one."""

    def account(self, label, messages, max_output_tokens):
        try:
            return super().account(label, messages, max_output_tokens)
        except longform.ContextBudgetError:
            return self.calls[-1]


class _LongBookClient:
    """Answers like a wordy real model: a full story bible, a story, and scenes that
    name their chapter. Keeps what it was sent."""

    THINGS = ("ledger", "lighthouse", "drowned bell", "forged map", "sealed letter", "missing pilot")
    THREADS = [f"Thread {i}: the matter of the {word} that nobody at the harbour will "
               f"speak about until the tide has turned for good"
               for i, word in enumerate(THINGS, start=1)]
    ANSWERS = [f"At the harbour PersonA told the matter of the {word}: the pilot sold it for money." for word in THINGS]

    def __init__(self, chapters, *, prose=150):
        self.chapters = chapters
        self.prose = prose  # sentences per scene
        self.sent = []  # (prompt text, max_tokens)

    def of(self, kind):
        return [prompt for prompt, _ in self.sent if kind in prompt]

    @staticmethod
    def event(n, scene):
        own = "".join(chr(97 + int(digit)) for digit in f"{n}{scene}")  # no two scenes alike
        return f"Clue{n}x turns up and " + " ".join(f"{word}{own}x" for word in ("boat", "rope", "lamp", "coin") * 5)

    async def chat(self, messages, *, max_tokens=None, temperature=None, **kwargs):
        prompt = longform.messages_text(messages)
        self.sent.append((prompt, max_tokens))
        if '"characters": [{' in prompt:
            return json.dumps({
                "title": "The Flooded City", "genre": "mystery", "logline": "A thief. " * 60,
                "characters": [
                    {"name": f"Person{c}", "role": "supporting", "description": "patient " * 30,
                     "arc": "learns to let go " * 8} for c in "ABCDEFGHIJ"],
                "settings": [{"name": f"Place {i}", "description": "salt and fog " * 12}
                             for i in range(8)],
                "style_rules": ["Keep every sentence short and every storm long " * 3] * 5,
                "threads": [{"description": t, "resolve_by_chapter": self.chapters}
                            for t in self.THREADS],
            })
        if '"answers": [' in prompt:
            parts = len(re.findall(r"^- part \d+: ", prompt, re.MULTILINE))
            return json.dumps({"truth": "The pilot sank the city. " * 20, "answers": self.ANSWERS,
                               "parts": [f"ACT{n} " + "the tide takes one more street " * 14 for n in range(1, parts + 1)],
                               "ending": "ENDING the bell is raised " * 12})
        if '{"chapters": [' in prompt:
            part = re.search(r"numbers (\d+) to (\d+)", prompt)
            first, last = part.groups() if part else (1, self.chapters)
            return json.dumps({"chapters": [
                {"number": n, "title": f"The {n}th tide", "arc": "The harbour learns a secret " * 20,
                 "pov": "PersonA"} for n in range(int(first), int(last) + 1)]})
        if '{"scenes": [' in prompt:
            chapters = re.findall(r"^(\d+)\. The \d+th tide", prompt, re.MULTILINE)
            return json.dumps({"scenes": [
                {"chapter": int(n), "event": self.event(n, scene), "change": "PersonA now has the key of the boat house",
                 "setting": "Place 1", "characters": ["PersonA", "PersonB"]} for n in chapters for scene in (1, 2)]})
        if '"missing": ' in prompt:
            return json.dumps({"missing": "", "happened": True})
        if '"answered": <true' in prompt:
            thing = re.search(r"Question: .*matter of the (.+) that nobody", prompt).group(1)
            sentence = self.ANSWERS[self.THINGS.index(thing)]
            return json.dumps({"answer": f"The pilot sold the {thing} for money", "sentence": sentence, "answered": True})
        if '"happened": ' in prompt:
            n = int(re.search(r"^Chapter (\d+)", prompt, re.MULTILINE).group(1))
            open_questions = len(re.findall(r"^\d+\. Thread ", prompt, re.MULTILINE))
            return json.dumps({
                "happened": f"Clue{n}x turns up in Dr. Vale's boat and " + "PersonA hides it from PersonB " * 14,
                "now": [f"Person{c}: " + "waits in the boat house, wet through, " * 3 for c in "ABCDEFGH"],
                "facts": [f"Fact {n}.{i}: " + "the key is in the boat house " * 3 for i in range(8)],
                "answered": [{"question": q, "answer": "The pilot sold it for money.", "sentence": self.ANSWERS[q - 1]}
                             for q in range(1, open_questions + 1)] if n == self.chapters else []})
        tide = [f"The tide of call {len(self.sent)} came in and line {i} spoke of it." for i in range(self.prose)]
        last = f"Chapter {self.chapters}, scene 2" in prompt
        return " ".join([*tide, *(self.ANSWERS if last else [])])


def _long_book(draft_index, chapters=60, **kwargs):
    client, accountant = _LongBookClient(chapters, **kwargs), _NoGuardAccountant()
    result = run(_run(_spec(target_chapters=chapters, words_per_chapter=1400),
                      index=draft_index, client=client, accountant=accountant))
    return result, client


def _largest_call(client) -> int:
    """Measured on what was really sent, not on the accountant's own log."""
    return max(longform.estimate_tokens(prompt) + max_tokens for prompt, max_tokens in client.sent)


_WINDOW_WITH_MARGIN = config.VLM_CTX_SIZE - config.NOVEL_CTX_SAFETY_MARGIN_TOKENS


def test_a_60_chapter_novel_never_overflows_the_context(draft_index):
    result, client = _long_book(draft_index)
    assert result.complete and len(result.chapters) == 60 and result.bible.model_authored
    assert _largest_call(client) <= _WINDOW_WITH_MARGIN
    assert result.accountant.summary()["overflows"] == 0
    # The bible, the story, 5 parts of chapters, 10 of scenes; 2 scenes and the notes a chapter;
    # then a look at each of the six answers and at the ending.
    assert len(client.sent) == result.accountant.summary()["calls"] == 1 + 1 + 5 + 10 + 60 * 3 + 6 + 1
    assert longform.setup_calls(60, 2) == 1 + 1 + 5 + 10 + 1
    assert longform.check_consistency(result).ok


def test_the_no_overflow_check_sees_an_overflow(draft_index, monkeypatch):
    # The control for the test above: without the packing it does fail.
    monkeypatch.setattr(config, "NOVEL_PREV_TAIL_BUDGET_TOKENS", 100_000)
    monkeypatch.setattr(config, "NOVEL_PREV_TAIL_WORDS", 100_000)
    result, client = _long_book(draft_index, chapters=3, prose=700)
    assert _largest_call(client) > _WINDOW_WITH_MARGIN
    assert result.accountant.summary()["overflows"] > 0


def test_the_real_accountant_stops_a_call_over_the_window(draft_index, monkeypatch):
    monkeypatch.setattr(config, "NOVEL_PREV_TAIL_BUDGET_TOKENS", 100_000)
    monkeypatch.setattr(config, "NOVEL_PREV_TAIL_WORDS", 100_000)
    client = _LongBookClient(3, prose=700)
    with pytest.raises(longform.ContextBudgetError):
        run(_run(_spec(target_chapters=3, words_per_chapter=6000), index=draft_index,
                 client=client, accountant=longform.TokenAccountant()))
    assert client.sent and _largest_call(client) <= config.VLM_CTX_SIZE


def test_every_earlier_chapter_and_open_thread_is_in_a_long_novels_prompts(draft_index):
    # KI-012: past chapter ~8 the early chapters dropped out, the synopsis was in no
    # prompt at all, and the open threads were the first thing cut from the bible.
    _, client = _long_book(draft_index)
    last_scenes = client.of("Now write Chapter 60")
    assert len(last_scenes) == 2
    for prompt in last_scenes:
        story, _, _ = prompt.partition("The previous chapter ended:")
        story, _, _ = story.partition("From your notes on earlier chapters")
        missing = [n for n in range(1, 60) if f"Clue{n}x" not in story]
        assert not missing
        for i in range(1, 7):
            assert f"Thread {i}: the matter of the" in story
        for name in "ABCDEFGHIJ":
            assert f"- Person{name}" in story
        assert story.index("Clue1x") < story.index("Clue30x") < story.index("Clue59x")


def test_a_short_novel_still_gets_every_summary_in_full(draft_index):
    result, client = _long_book(draft_index, chapters=5)
    last_scene = client.of("Now write Chapter 5")[0]
    for chapter in result.chapters[:-1]:
        assert f"- {chapter.summary}" in last_scene
    assert "What happened in earlier chapters" not in last_scene  # not said twice


@pytest.mark.parametrize("budget", [0, 5, 20, 60, 150, 400, 1200])
def test_the_bible_and_the_summaries_stay_within_any_budget(draft_index, budget):
    result, _ = _long_book(draft_index, chapters=20)
    limit = longform.tokens_to_chars(budget)
    assert len(result.bible.render(budget_tokens=budget)) <= limit
    if budget >= 60:
        summaries = [c.summary for c in result.chapters]
        block, _ = longform._pack_summaries(
            summaries, result.bible.recaps(), budget_tokens=budget)
        assert len(block) <= limit
    assert len(longform._state_block(result.bible, budget_tokens=budget)) <= limit


def test_a_summary_does_not_end_at_an_abbreviation():
    assert longform._first_sentence("Dr. Vale lies to Mr. Hale. Then he runs.") == \
        "Dr. Vale lies to Mr. Hale"
    assert longform._first_sentence("J. Bram waits") == "J. Bram waits"


# ===========================================================================
# Rolling chapter summary
# ===========================================================================


def test_summarize_chapter_is_bounded_and_informative():
    spec = _spec()
    bible = longform.build_fallback_bible(spec)
    plan = longform.build_fallback_outline(spec, bible).chapters[0]
    outline = longform.build_fallback_chapter_outline(spec, bible, plan, 2)
    summary = longform.summarize_chapter(plan, outline, "some prose " * 200)
    assert 0 < len(summary.split()) <= config.NOVEL_CHAPTER_SUMMARY_WORDS + 1
    assert "Ch.1" in summary


# ===========================================================================
# Draft index -- session-local, SEPARATE from the shared KB
# ===========================================================================


def test_draft_index_is_separate_from_shared_kb(kb_env, tmp_path):
    idx = longform.DraftIndex.session_local(tmp_path / "draft")
    idx.add_notes(1, ["Mara crept along the flooded quay counting the lantern lights."])
    assert idx.chunk_count >= 1
    # The SHARED KB is completely untouched by the draft index.
    assert kb_env.retriever.chunk_count() == 0
    # The draft index files live under the draft dir, not the KB store.
    assert (tmp_path / "draft" / "draft.faiss").exists()
    assert kb_env.retriever.faiss_path != (tmp_path / "draft" / "draft.faiss")


def test_draft_index_retrieves_earlier_passages(tmp_path):
    idx = longform.DraftIndex.session_local(tmp_path / "draft")
    idx.add_notes(1, ["The lighthouse beam swept the black water where the smuggler waited.",
                      "In the market, Mara bought bread and asked about the jeweller."])
    hits = idx.retrieve("lighthouse beam over black water", k=2)
    assert hits
    # The lexical mock embedder ranks the lighthouse note first.
    assert "lighthouse" in hits[0]["chunk_text"].lower()


def test_full_run_populates_the_draft_index_without_touching_kb(kb_env, tmp_path):
    idx = longform.DraftIndex.session_local(tmp_path / "draft")
    run(_run(_spec(target_chapters=3), index=idx))
    assert idx.indexed_chapters == 3
    assert idx.chunk_count >= 3
    assert kb_env.retriever.chunk_count() == 0  # the shared KB never gained a chunk


# ===========================================================================
# The end-to-end pipeline + the VALIDATION RUN (the Task-1.6 "Done when")
# ===========================================================================


def test_validation_run_five_chapter_novella_is_consistent(draft_index):
    """The headline: a 5-chapter novella reads STRUCTURALLY consistent (names,
    timeline, threads resolve) and the token logs show no context overflows."""
    result = run(_run(_spec(target_chapters=5), index=draft_index))
    assert result.complete
    assert len(result.chapters) == 5

    report = longform.check_consistency(result)
    assert report.ok, report.issues
    # Names: a stable named cast, and every chapter references only the bible.
    assert report.checks["has_named_cast"]
    # Timeline: one event per chapter, in order.
    assert report.checks["timeline_advances"]
    assert report.checks["timeline_in_order"]
    # Threads: all resolved, the central one included.
    assert report.checks["threads_resolved"]
    assert report.checks["central_thread_resolved"]
    # The bible was updated once per chapter.
    assert result.bible.revision == 5
    # No context overflows.
    assert result.accountant.summary()["overflows"] == 0


def test_run_updates_bible_after_every_chapter(draft_index):
    result = run(_run(_spec(target_chapters=4), index=draft_index))
    # One timeline event per chapter (plus the chapter-0 backstory event).
    chapter_events = [e for e in result.bible.timeline if e.chapter >= 1]
    assert [e.chapter for e in chapter_events] == [1, 2, 3, 4]
    assert result.bible.revision == 4


def test_run_calls_checkpoint_with_the_plan_and_then_once_per_chapter(draft_index):
    seen = []
    def checkpoint(res: longform.NovelResult):
        seen.append(len(res.chapters))
    run(_run(_spec(target_chapters=3), index=draft_index, checkpoint=checkpoint))
    assert seen == [0, 1, 2, 3]  # the plan, then one per finished chapter


def test_run_emits_chapter_and_scene_progress(draft_index):
    stages = []
    run(_run(_spec(target_chapters=2, words_per_chapter=1400),
             index=draft_index, on_event=lambda e: stages.append(e.stage)))
    assert stages[0] == "bible"
    assert "outline" in stages
    assert stages.count("chapter_start") == 2
    assert stages.count("scene") >= 2  # >=1 scene/chapter
    assert stages[-1] == "assembling"


def test_run_cancellation_stops_early(draft_index):
    calls = {"n": 0}
    def is_cancelled():
        calls["n"] += 1
        return calls["n"] > 8  # trip partway through
    with pytest.raises(longform.NovelCancelled):
        run(_run(_spec(target_chapters=5), index=draft_index, is_cancelled=is_cancelled))


# ===========================================================================
# NovelResult -- rendering, payload, download
# ===========================================================================


def test_novel_result_renders_markdown_and_text(draft_index):
    result = run(_run(_spec(target_chapters=2), index=draft_index))
    md = result.draft_markdown
    txt = result.draft_text
    assert md.startswith("# ")
    assert "## Chapter 1" in md and "## Chapter 2" in md
    assert result.title in txt
    assert "Chapter 1" in txt
    assert result.word_count > 0


def test_novel_result_to_public_shape(draft_index):
    pub = run(_run(_spec(target_chapters=2), index=draft_index)).to_public()
    for key in ("title", "genre", "premise", "complete", "chapter_count",
                "word_count", "draft_markdown", "draft_text", "chapters",
                "story_bible", "token_log", "token_summary",
                "consistency", "projection", "download_note"):
        assert key in pub, key
    assert "sources" not in pub  # the Novel Writer no longer uses the KB
    assert pub["complete"] is True
    assert len(pub["chapters"]) == 2
    assert pub["consistency"]["ok"]
    assert pub["token_summary"]["overflows"] == 0
    assert "download" in pub["download_note"].lower()
    assert pub["story_bible"]["revision"] == 2


# ===========================================================================
# Consistency check -- negative cases (the gate really gates)
# ===========================================================================


def _minimal_result(spec, chapters, *, complete=True) -> longform.NovelResult:
    bible = longform.build_fallback_bible(spec)
    acct = longform.TokenAccountant()
    return longform.NovelResult(spec=spec, bible=bible, chapters=chapters,
                                accountant=acct, complete=complete)


def test_consistency_flags_unresolved_threads(draft_index):
    spec = _spec(target_chapters=3)
    bible = longform.build_fallback_bible(spec)
    # A finished draft whose bible was never updated -> threads still open,
    # timeline never advanced -> the check FAILS (as it must).
    result = longform.NovelResult(
        spec=spec, bible=bible,
        chapters=[longform.NovelChapter(number=i, title=f"Chapter {i}", arc="x",
                                        text="prose") for i in (1, 2, 3)],
        accountant=longform.TokenAccountant(), complete=True,
    )
    report = longform.check_consistency(result)
    assert not report.ok
    assert not report.checks["threads_resolved"]
    assert not report.checks["timeline_advances"]


def test_consistency_flags_empty_chapter(draft_index):
    spec = _spec(target_chapters=1)
    result = _minimal_result(
        spec, [longform.NovelChapter(number=1, title="Chapter 1", arc="x", text="  ")]
    )
    report = longform.check_consistency(result)
    assert not report.ok
    assert not report.checks["no_empty_chapters"]


# ===========================================================================
# Full-length projection (the 200-300pp documentation)
# ===========================================================================


def test_projection_scales_with_chapter_length():
    acct = longform.TokenAccountant()
    short = longform.project_full_length(_spec(words_per_chapter=1000), acct)
    long = longform.project_full_length(_spec(words_per_chapter=2500), acct)
    # Fewer chapters when each chapter is longer.
    assert long.chapters_low < short.chapters_low
    assert short.target_pages_low == 200 and short.target_pages_high == 300
    pub = short.to_public()
    assert pub["estimated_chapters"][0] <= pub["estimated_chapters"][1]
    assert pub["estimated_minutes"][0] <= pub["estimated_minutes"][1]


# ===========================================================================
# No Knowledge Base: the Novel Writer never consults it (owner decision
# 2026-12-08), even when the KB holds lore that matches the premise
# ===========================================================================

KB_LORE = (
    b"World lore: the flooding old city of Tidewrack is ruled by lantern guilds; "
    b"the jewel called the Tidewrack Pearl controls the floods and every thief "
    b"in the flooding old city covets it."
)


def test_run_ignores_matching_kb_lore(kb_env, draft_index, monkeypatch):
    # A lore document whose vocabulary overlaps the premise (the mock embedder
    # is lexical) used to ground the draft. Now the KB is never consulted.
    from backend.products.text_hub import kb_client

    kb_env.add(filename="lore.txt", content_type="text/plain", data=KB_LORE)

    def _boom(*_args, **_kwargs):
        raise AssertionError("the Novel Writer must not ground on the Knowledge Base")

    monkeypatch.setattr(kb_client, "ground", _boom)
    mock = _mock_client()
    premise = "A thief hunts the Tidewrack Pearl across the flooding old city."
    result = run(_run(_spec(premise=premise, target_chapters=2), index=draft_index, client=mock))
    assert result.complete
    sent = " ".join(
        part.get("text", "") if isinstance(part, dict) else str(part)
        for call in mock.calls
        for message in call["messages"]
        for part in (message["content"] if isinstance(message["content"], list)
                     else [message["content"]])
    )
    assert "lantern guilds" not in sent  # a phrase only the lore document has
    assert config.KB_GROUNDING_PROMPT_MARKER not in sent


# ===========================================================================
# The route -- POST /novel is a checkpointed async job (Task 1.6)
# ===========================================================================


def _submit_and_finish(payload: dict, *, timeout: float = 20.0) -> dict:
    response = client.post("/api/text_hub/novel", json=payload)
    assert response.status_code == 200, response.text
    job_id = response.json()["id"]
    assert jobs.join(job_id, timeout=timeout), "novel job did not finish in time"
    poll = client.get(f"/api/text_hub/job/{job_id}")
    assert poll.status_code == 200
    return poll.json()


def test_route_novel_runs_a_job_to_completion(novel_env):
    job = _submit_and_finish(
        {"premise": PREMISE, "genre": "mystery", "target_chapters": 5,
         "words_per_chapter": 800}
    )
    assert job["status"] == "complete"
    assert job["kind"] == "novel"
    result = job["result"]
    assert result["chapter_count"] == 5
    assert result["consistency"]["ok"], result["consistency"]["issues"]
    assert result["token_summary"]["overflows"] == 0
    assert result["draft_markdown"] and result["draft_text"]
    # Every chapter section ends 'done'.
    assert all(s["status"] == "done" for s in job["sections"])


def test_route_novel_lazy_loads_then_idle_state(novel_env):
    resp = client.post("/api/text_hub/novel",
                       json={"premise": PREMISE, "target_chapters": 1, "words_per_chapter": 400})
    assert resp.status_code == 200
    # Service-style: submitting loads the VLM through the Model Manager.
    assert "vlm" in novel_env.manager.status()["loaded_models"]
    jobs.join(resp.json()["id"], timeout=20)


def test_route_novel_rejects_empty_premise(novel_env):
    assert client.post("/api/text_hub/novel", json={"premise": " "}).status_code == 422
    assert client.post("/api/text_hub/novel", json={}).status_code == 422


def test_route_job_wiped_on_session_exit(novel_env):
    job = _submit_and_finish(
        {"premise": PREMISE, "target_chapters": 1, "words_per_chapter": 400}
    )
    job_id = job["id"]
    assert client.get(f"/api/text_hub/job/{job_id}").status_code == 200
    # Leaving the product wipes the ephemeral session -> the job 404s and the
    # session-local draft index is gone with it.
    client.post("/api/session/wipe", json={"product_id": "text_hub"})
    assert client.get(f"/api/text_hub/job/{job_id}").status_code == 404


def test_route_download_note_warns_to_download(novel_env):
    job = _submit_and_finish(
        {"premise": PREMISE, "target_chapters": 1, "words_per_chapter": 400}
    )
    note = job["result"]["download_note"].lower()
    assert "wiped" in note and "download" in note


def test_route_draft_index_never_touches_shared_kb(novel_env):
    # A full novel run through the route indexes the draft in the SESSION-LOCAL
    # index; the shared KB gains nothing.
    _submit_and_finish(
        {"premise": PREMISE, "target_chapters": 2, "words_per_chapter": 500}
    )
    assert kb_service.get_kb().retriever.chunk_count() == 0


def test_route_projection_documents_full_length(novel_env):
    job = _submit_and_finish(
        {"premise": PREMISE, "target_chapters": 2, "words_per_chapter": 1500}
    )
    projection = job["result"]["projection"]
    assert projection["target_pages"] == [200, 300]
    assert projection["estimated_chapters"][0] >= 1
    assert "README" in projection["note"]


def _novel_job_hit_by(exc_factory, *, wipe_first, store):
    """Run `_run_novel_job` with a `run_novel` that raises what llama-server's
    stop does to a running request (optionally after the page was left)."""
    from backend.products.text_hub import service as text_hub_service

    spec = longform.NovelSpec.build(premise=PREMISE, target_chapters=1, words_per_chapter=400)
    job = jobs.new_job("text_hub", "novel")
    job.mark_running(stage="bible", phase="Building the story bible")
    store.record_result("text_hub", text_hub_service._job_key(job.id), job)

    async def fake_run_novel(*_args, **_kwargs):
        if wipe_first:
            store.wipe("text_hub")
        raise exc_factory()

    return job, text_hub_service, fake_run_novel, spec


def test_a_novel_whose_request_dies_because_the_page_was_left_reads_cancelled(novel_env, monkeypatch, caplog):
    """KI-156 (machine 3, 2026-12-15, DV-294 case 4): leaving Text Hub mid-chapter
    stops llama-server under the running request, which fails with a 503; the job
    was logged as "novel job … failed" with a traceback at ERROR. It is the cancel."""
    import httpx

    def http_503():
        request = httpx.Request("POST", "http://127.0.0.1:8080/v1/chat/completions")
        return httpx.HTTPStatusError("503", request=request, response=httpx.Response(503, request=request))

    job, svc, fake, spec = _novel_job_hit_by(http_503, wipe_first=True, store=novel_env.store)
    monkeypatch.setattr(longform, "run_novel", fake)
    with caplog.at_level("INFO", logger="offline_ai"):
        asyncio.run(svc._run_novel_job(job, spec, novel_env.store))
    assert job.status == jobs.STATUS_CANCELLED
    assert not [r for r in caplog.records if r.levelname == "ERROR"]
    assert any("cancelled" in r.getMessage() and job.id in r.getMessage() for r in caplog.records)


def test_a_novel_failure_with_the_page_still_open_stays_a_failure(novel_env, monkeypatch, caplog):
    job, svc, fake, spec = _novel_job_hit_by(lambda: RuntimeError("boom"), wipe_first=False, store=novel_env.store)
    monkeypatch.setattr(longform, "run_novel", fake)
    with caplog.at_level("INFO", logger="offline_ai"):
        asyncio.run(svc._run_novel_job(job, spec, novel_env.store))
    assert job.status == jobs.STATUS_ERROR
    assert any(r.levelname == "ERROR" and "failed" in r.getMessage() for r in caplog.records)
