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


def test_chinese_characters_in_an_english_text_are_written_anew():
    """KI-210: "Her voice was 坚决而坚定." stood in a real English book."""
    ask = [vlm.make_text_message("user", "Write.")]
    model = Model(f"{A} Her voice was 坚决而坚定.", f"{A} Her voice was firm.")
    assert run(prose.write_anew(model, ask, earlier=set(), clean=str.strip, max_tokens=50, temperature=0.8,
                                book="A keeper in Wales.")) == \
        f"{A} Her voice was firm."
    assert "went over into Chinese" in user(model.asked[1]) and "repeat_penalty" not in model.settings[1]
    # Asked for, or in a Chinese text: one call.
    for request, book, text in (("Write.", "An exit with the sign 出口.", f"{A} The sign said 出口."),
                                ("写", "一个守塔人的故事", "灯灭了。她走下堤岸，没有回头。OK。"),
                                ("写", "Write it in Chinese.", "灯灭了。她走下堤岸，没有回头。OK。")):
        model = Model(text)
        assert run(prose.write_anew(model, [vlm.make_text_message("user", request)], earlier=set(), clean=str.strip,
                                    max_tokens=50, temperature=0.8, book=book)) == text


def test_a_scene_that_goes_over_to_chinese_is_written_anew():
    """However much of it is Chinese: the book tells the language, not the scene itself."""
    chinese = "灯灭了。她走下堤岸，没有回头。" * 8
    for slipped in (f"{A} {chinese}", chinese):
        model = Model(slipped, f"{A} {C}")
        assert run(prose.write_anew(model, [vlm.make_text_message("user", "Write.")], earlier=set(), clean=str.strip,
                                    max_tokens=50, temperature=0.8, book="A keeper in Wales.")) == f"{A} {C}"
    # Of two tries with Chinese in them the one with less of it is kept.
    model = Model(f"{A} {chinese}", f"{A} 坚决。")
    assert run(prose.write_anew(model, [vlm.make_text_message("user", "Write.")], earlier=set(), clean=str.strip,
                                max_tokens=50, temperature=0.8, book="A keeper in Wales.")) == f"{A} 坚决。"


@pytest.mark.parametrize("book, text, strays", [
    ("Das Dorf am See", "Sie ging 坚决 weiter.", "坚决"),
    ("Смотритель маяка", "Она шла 坚决 дальше.", "坚决"),
    ("灯台守の話。主人公はAnna。", "アンナは坂を下りた。Anna。", ""),
    ("A Chinese merchant in London", "He was 坚决 and left the shop at noon with the last of the silk.", "坚决"),
    ("A keeper named 安娜 in a small town in Wales", "She was 坚决.", "坚决"),
])
def test_which_characters_are_strays(book, text, strays):
    assert text_checks.stray_characters(text, book=book) == strays


def test_a_word_that_slipped_in_once_isnt_allowed_from_then_on():
    """KI-251: "back to 文明" stood three times in a book, since the request for a scene holds
    the end of the one before it."""
    ask = [vlm.make_text_message("user", "The scene before ended: They went back to 文明. Write the next one.")]
    model = Model(f"{A} They spoke of 文明.", f"{A} They spoke of home.")
    assert run(prose.write_anew(model, ask, earlier=set(), clean=str.strip, max_tokens=50, temperature=0.8,
                                book="A keeper in Wales.")) == f"{A} They spoke of home."


# --- the language of a book -----------------------------------------------------------------

SPANISH = ("La hermana Lila se encontraba sentada frente al fuego en la cabaña, las paredes de madera y la chimenea en "
           "llamas.\n\nElla se volvió hacia Lila con una expresión pensativa.\n\n—Pero lo más importante es que él nos dejó un "
           "legado que debemos proteger —respondió Ella.")
ENGLISH = ("Lila sat by the fire in the hut and looked at the walls that her father had built with his own hands.\n\n"
           "Ella turned to her and said that it was the most important thing he had ever given to them.\n\n"
           "The wind was in the chimney, and they did not speak of it again before the morning came.")
SISTERS = "Two sisters who haven't spoken for ten years inherit a mountain hut from their father."
EN = frozenset({"english"})


@pytest.mark.parametrize("book, plan, so_far, languages", [
    (SISTERS, "", "", {"english"}), (SISTERS, "", SPANISH, {"english"}),  # what was written doesn't tell
    ("Dos hermanas que no se hablan desde hace diez años heredan una cabaña en la montaña de su padre.", "", "", {"spanish"}),
    ("Две сестры наследуют горную хижину своего отца.", "", "", {"russian"}),
    ("一对十年没有说过话的姐妹继承了父亲的山间小屋。", "", "", {"chinese"}),
    # Too short to tell: then the plan does.
    ("A bell in Wales.", "", "", set()), ("A bell in Wales.", "The keeper of the bell finds that it was cast for her father.", "", {"english"}),
    # Another language is named: either will do, until the first scene is there.
    (f"{SISTERS} Write it in Spanish.", "", "", {"english", "spanish"}), (f"{SISTERS} Write it in Spanish.", "", SPANISH, {"spanish"}),
    (f"{SISTERS} One is a Spanish captain.", "", ENGLISH, {"english"}), (f"{SISTERS} Schreib es auf Deutsch.", "", "", {"english", "german"}),
    # Languages the app doesn't know: nothing is checked.
    (f"{SISTERS} Write it in Italian.", "", "", set()), (f"{SISTERS} They have an Italian father.", "", ENGLISH, {"english"}),
    ("Due sorelle che non si parlano da dieci anni ereditano dal padre un rifugio in montagna e la chiave.", "", "", set()),
    ("Duas irmãs que não se falam há dez anos herdam do pai uma cabana na montanha e a chave.", "", "", set()),
    ("Twee zussen die elkaar al tien jaar niet hebben gesproken erven een berghut van hun vader.", "", "", set()),
    ("Дві сестри, які не розмовляли десять років, успадковують гірську хатину свого батька.", "", "", set()),
])
def test_the_language_of_a_book(book, plan, so_far, languages):
    assert text_checks.book_languages(book, plan, so_far) == languages


@pytest.mark.parametrize("text, meant, language", [
    (SPANISH, EN, "spanish"), (ENGLISH, EN, None), (ENGLISH, frozenset({"spanish"}), "english"),
    (f"{ENGLISH}\n\n{SPANISH}", EN, "spanish"), (SPANISH, EN | {"spanish"}, None), (SPANISH, frozenset(), None),
    # A letter, a verse or a sentence in another language is a part of the story.
    (f"{ENGLISH}\n\n—Pero lo más importante es que él nos dejó un legado que debemos proteger.\n\n{ENGLISH}", EN, None),
    (ENGLISH.replace("again", 'again: "La cabaña es de los dos y no se vende", it said,'), EN, None),
    ("Sí.\n\nNo.", EN, None),
])
def test_which_text_is_in_the_wrong_language(text, meant, language):
    assert text_checks.foreign_language(text, meant) == language


def _scene(*replies, languages=EN, book=SISTERS, earlier=frozenset()):
    model = Model(*replies)
    text = run(prose.write_anew(model, [vlm.make_text_message("user", "Write.")], earlier=set(earlier), clean=str.strip,
                                max_tokens=50, temperature=0.8, book=book, languages=languages))
    return text, [user(asked) for asked in model.asked]


def test_a_scene_in_the_wrong_language_is_written_anew():
    """KI-251: a scene of an English book came out in Spanish from beginning to end."""
    text, asked = _scene(SPANISH, ENGLISH)
    assert text == ENGLISH
    assert "went over into Spanish. Write every word of it in English." in asked[1]


def test_a_second_try_in_the_wrong_language_isnt_kept_over_a_better_first_one():
    """As it happened: six Chinese characters, and then no Chinese and no English either."""
    slipped = f"{ENGLISH} Her voice was 坚决而坚定."
    text, asked = _scene(slipped, SPANISH, ENGLISH)
    assert text == ENGLISH and "went over into Chinese. Write every word of it in English." in asked[1]
    assert "went over into Spanish" in asked[2] and "Chinese" not in asked[2]
    text, asked = _scene(slipped, SPANISH, SPANISH)  # never more than three
    assert text == slipped and len(asked) == 3
    known = text_checks.known_sentences(ENGLISH)
    text, asked = _scene(f"{ENGLISH}\n\n{A} {B}", SPANISH, SPANISH, earlier=known)
    assert A in text and "Spanish" not in text and len(asked) == 3
    # One that only repeats is asked for twice in all, as before.
    text, asked = _scene(f"{ENGLISH}\n\n{A}", f"{ENGLISH}\n\n{A} {B}", earlier=known)
    assert len(asked) == 2


def test_where_the_language_isnt_known_the_request_names_none():
    _, asked = _scene(f"{ENGLISH} 坚决.", ENGLISH, languages=frozenset())
    assert "in the language of the rest of the book" in asked[1]


def test_chinese_is_cut_out_of_a_line():
    line = "Ella discovers the list of names in the cracked bell,震惊并开始调查钟的历史。"
    assert text_checks.without_strays(line, SISTERS) == "Ella discovers the list of names in the cracked bell"
    assert text_checks.without_strays("She goes 坚决 back, 3 times.", SISTERS) == "She goes back, 3 times."
    assert text_checks.without_strays("钟的历史", SISTERS) == "钟的历史"  # nothing else is left
    assert text_checks.without_strays("安娜 goes 坚决 home.", "A keeper named 安娜 in a small town in Wales") == "安娜 goes home."


# --- what a sentence is about --------------------------------------------------------------


@pytest.mark.parametrize("event, earlier, told", [
    ("Ilse finds the brass key under the floor of the old mill.", "In the mill Ilse found a brass key below the floor.", True),
    ("Ilse opens the mill door with the brass key.", "In the mill Ilse found a brass key below the floor.", False),
    ("伊尔丝在旧磨坊的地板下发现了一把黄铜钥匙。", "伊尔丝在旧磨坊的地板下找到一把黄铜钥匙。", True),
    ("伊尔丝用钥匙打开了门。", "伊尔丝在旧磨坊的地板下找到一把黄铜钥匙。", False),
])
def test_the_same_event_in_other_words_is_seen(event, earlier, told):
    assert bool(text_checks.told_before(event, ["Nothing much.", earlier], "Ilse 伊尔丝")) == told


@pytest.mark.parametrize("quote, found", [
    (B, 1), (B.upper().rstrip("."), 1), (f"“{B}”", 1), ("Nobody in the village had seen the boat", 1),
    (f"{B} {C}", 1), (B.replace("come in", "came in"), 1),  # it and the next one; one slip of the pen
    ("No one from the village saw that boat arrive.", None), ("the boat", None), ("", None),
])
def test_a_sentence_is_found_only_where_it_stands(quote, found):
    assert text_checks.find_quote(quote, LONG) == found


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
ANSWERS = ["It was Tom who rings the bell, to warn his son.", "The mayor's boat lies in the mill pond."]
EVENTS = ["Mara looks for the ringer", "She rows out into the fog", "The mill door is locked", "A net comes up empty",
          "Tom shows her his lantern", "They cut down the rope"]
ENDING = "Mara takes the rope off the bell and throws it into the sea."


class Novelist:
    """A model that writes two scenes a chapter. `answers`: which questions each chapter's text
    answers, {chapter: [thread]}; the closing scene answers `closing`. `claims`: what its notes
    say is answered, the same way, when that is something else. `repeats`: the scene it copies
    from the first one at its first try. `unreadable`: chapters it gives no notes on. `no_scenes`:
    chapters its scene plan leaves out. `ends`: whether the planned ending has happened."""

    def __init__(self, answers=None, closing=(), repeats=0, unreadable=(), cut_off=0, claims=None, no_scenes=(),
                 ends=True, gullible=False):
        self.answers = {1: [], 2: [1], 3: [0]} if answers is None else answers
        self.claims = self.answers if claims is None else claims
        self.closing, self.repeats, self.unreadable, self.cut_off = closing, repeats, unreadable, cut_off
        self.no_scenes, self.ends, self.gullible = no_scenes, ends, gullible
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
        if '"answers": [' in prompt:
            return json.dumps({"truth": "Tom's son smuggles salt.", "answers": ["Tom rings it to warn his son", "in the mill pond"],
                               "parts": ["ACT1 The bell rings.", "ACT2 They search.", "ACT3 It comes out."], "ending": ENDING})
        if '"event": ' in prompt:
            return json.dumps({"scenes": [
                {"chapter": n, "event": f"PLAN{n}.{i} {EVENTS[2 * n + i - 3]}.", "change": f"CHANGE{n}.{i} she has a rope",
                 "setting": "Harbour", "characters": ["Mara"]} for n in (1, 2, 3) if n not in self.no_scenes for i in (1, 2)]})
        if '{"scenes": [' in prompt:
            n = re.search(r"^Chapter (\d+) of", prompt, re.MULTILINE).group(1)
            return json.dumps({"scenes": [
                {"beat": f"LATE{n}.{i} Mara looks for the ringer.", "setting": "Harbour", "characters": ["Mara"]} for i in (1, 2)]})
        if '"missing": ' in prompt:
            return json.dumps({"missing": "" if self.ends else "the rope", "happened": self.ends})
        if '"answered": <true' in prompt:
            passage, question = re.search(r"Passage:\n(.*)\n\nQuestion: (.*?)\n", prompt, re.DOTALL).groups()
            true = ANSWERS[THREADS.index(question)]
            return json.dumps({"answer": f"ANSWER: {true}", "sentence": true, "answered": self.gullible or true in passage})
        if '"happened": ' in prompt:
            n = int(re.search(r"^(?:Chapter|Kapitel|Capítulo) (\d+)", prompt, re.MULTILINE).group(1))
            if n in self.unreadable:
                return "What a lovely chapter!"
            closed = "closing scene text" in prompt
            listed = re.findall(r"^(\d+)\. (.+)$", prompt, re.MULTILINE)
            claimed = self.closing if closed else self.claims.get(n, [])
            return json.dumps({"happened": f"WRITTEN{n} Mara finds a rope.", "facts": [f"FACT{n} the rope is red"],
                               "now": [f"Mara: NOW{n} in the mill"],
                               "answered": [{"question": int(k), "answer": f"ANSWER{n}", "sentence": ANSWERS[THREADS.index(q)]}
                                            for k, q in listed if THREADS.index(q) in claimed]
                               + [{"question": 1, "answer": "not yet revealed"}, {"question": 9, "answer": "x"}]})
        if "cut off" in prompt:
            return "The boat turned for home at last."
        if "repeated sentences" in prompt:
            return "A quite different thing happened by the old mill that day."
        self.scenes += 1
        if self.scenes == self.repeats:
            return self.first
        closes = "closing scene of the book" in prompt
        kind = "closing scene text" if closes else "scene text"
        n, scene = map(int, re.search(r"Now write Chapter (\d+), scene (\d+)", prompt).groups())
        told = [ANSWERS[i] for i in (self.closing if closes else self.answers.get(n, []) if scene == 2 else [])]
        text = (f"{kind} {self.scenes} opens on the water near the harbour.\n\n"
                f"Middle {self.scenes} of it is told at some length here. {' '.join(told)}\n\n"
                f"TAIL{self.scenes} is how it ends for now.")
        if self.scenes == 1:
            self.first = text
        return cut(text + " And then") if self.scenes == self.cut_off else text


def _novel(tmp_path, model, premise="A bell rings in a drowned village.", **kwargs):
    spec = longform.NovelSpec.build(premise=premise, target_chapters=3, words_per_chapter=1400)
    return run(longform.run_novel(spec, client=model, draft_index=longform.DraftIndex.session_local(tmp_path / "draft"), **kwargs))


@pytest.mark.parametrize("reply, beat, title", [
    ({"lines": ["1. Mara finds the rope and is shocked.", "The Bell's Story"]}, "Mara finds the rope and is shocked.", "The Bell's Story"),
    ({"lines": ["Mara finds the rope,震惊。", ""]}, "Mara finds the rope", "The Bell"),  # what is left of it goes
    ({"lines": ["only one"]}, "Mara finds the rope", "The Bell"),
])
def test_chinese_in_the_plan_is_written_again(tmp_path, reply, beat, title):
    """KI-251: the scenes took it up from the plan, and a stopped book showed it."""
    class Slips(Novelist):
        async def chat(self, messages, **settings):
            if "went over into Chinese" in user(messages):
                self.prompts.append(user(messages))
                return json.dumps(reply)
            return (await super().chat(messages, **settings)).replace(
                "PLAN1.1 Mara looks for the ringer.", "Mara finds the rope,震惊并开始调查。").replace(
                "CHANGE1.1 she has a rope", "The Bell 钟的历史")

    model, plans = Slips(), []
    _novel(tmp_path, model, checkpoint=lambda book: plans.append(json.dumps(book.to_public(), ensure_ascii=False)))
    asked = model.of("went over into Chinese")
    assert asked and "1. Mara finds the rope,震惊并开始调查。\n2. The Bell 钟的历史" in asked[0]
    scene = model.of("Now write Chapter 1, scene 1")[0]
    assert f"What happens in this scene: {beat}\n" in scene and f"By its end this is different: {title}\n" in scene
    assert "震惊" not in scene and "钟" not in plans[0]


def test_a_plan_without_chinese_costs_no_call(tmp_path):
    model = Novelist()
    _novel(tmp_path, model)
    assert not model.of("went over into Chinese")


def test_a_scene_goes_on_from_the_scene_before(tmp_path):
    """The second scene of a chapter used to get the end of the last chapter, as the first had."""
    model = Novelist()
    _novel(tmp_path, model)
    scenes = model.of("Now write Chapter")
    assert len(scenes) == 6
    assert "scene before this one ended" in scenes[1] and "TAIL1" in scenes[1]
    assert "previous chapter ended" in scenes[2] and "TAIL2" in scenes[2]
    assert "TAIL3" in scenes[3] and "TAIL2" not in scenes[3]
    assert "- scene 1: PLAN2.1" in scenes[3] and "→ CHANGE2.1" in scenes[3]
    assert "Go straight on" not in scenes[0] and all("Go straight on" in s for s in scenes[1:])


def test_later_chapters_get_facts_and_what_happened_not_old_prose_or_the_plan(tmp_path):
    model = Novelist()
    book = _novel(tmp_path, model)
    last = model.of("Now write Chapter 3")[0]
    assert "FACT1 the rope is red" in last and "FACT2" in last and "WRITTEN1" in last and "WRITTEN2" in last
    assert last.count("FACT1") == 1  # not said twice
    assert "NOW2" in last and "NOW1" not in last  # where Mara is now, not where she was
    for old in ("PLAN1", "PLAN2", "scene text 1", "Middle 1", "TAIL1"):
        assert old not in last
    assert [c.summary.split(": ", 1)[1] for c in book.chapters] == [f"WRITTEN{n} Mara finds a rope." for n in (1, 2, 3)]
    assert [e.label for e in book.bible.timeline if e.chapter] == [f"WRITTEN{n} Mara finds a rope" for n in (1, 2, 3)]
    reading = model.of('"happened": "<what')
    assert len(reading) == 3 and "TAIL1" in reading[0] and "TAIL2" in reading[0]


def test_each_question_has_a_planned_answer_and_a_scene_that_gives_it(tmp_path):
    model = Novelist()
    _novel(tmp_path, model)
    plans, scenes = model.of('"event": '), model.of("Now write Chapter")
    assert len(plans) == 1
    first, second, third = re.findall(r"^\d\. .+(?:\n   .+)?", plans[0], re.MULTILINE)
    assert "learns the answer" not in first and "in the mill pond" in second and "Tom rings it to warn" in third
    assert ["the answer: in the mill pond" in s for s in scenes] == [False] * 3 + [True] + [False] * 2
    assert ["the answer: Tom rings it" in s for s in scenes] == [False] * 5 + [True]


def test_a_question_is_resolved_only_when_the_text_answers_it(tmp_path):
    """Both real books reported every thread resolved and "consistency: ok", and solved nothing."""
    seen = []
    model = Novelist(answers={2: [1]})
    book = _novel(tmp_path, model, on_event=seen.append)
    assert [(t.description, t.status) for t in book.bible.threads] == [(THREADS[0], "open"), (THREADS[1], "resolved")]
    assert ANSWERS[1] in book.bible.threads[1].answer and book.bible.threads[1].evidence == ANSWERS[1]
    assert book.bible.to_public()["threads"][1]["evidence"] in book.draft_markdown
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
    assert ENDING in closing  # it is the last scene of the book now
    assert len(_calls(book)) == 4 + 3 * 3 + 2 + 2  # the plan, the chapters, the closing scene and its notes, two answers


def _calls(book):
    return book.accountant.calls


def test_a_book_that_solves_itself_needs_no_second_tries(tmp_path):
    book = _novel(tmp_path, Novelist())
    assert longform.check_consistency(book).ok and longform.book_notes(book) == []
    assert len(_calls(book)) == longform.setup_calls(3) + 3 * (2 + 1) + 2  # and a look at both answers


def test_notes_that_claim_an_answer_the_text_does_not_give_solve_nothing(tmp_path):
    """KI-239: two real books were reported as solved and weren't."""
    model = Novelist(answers={}, claims={1: [0], 2: [1], 3: [0, 1]})
    book = _novel(tmp_path, model)
    assert [t.status for t in book.bible.threads] == ["open", "open"]
    assert not model.of('"answered": <true')  # the sentence isn't in the chapter: nothing to look at
    assert not longform.check_consistency(book).ok


def test_the_reader_of_a_passage_has_to_copy_the_sentence_from_it(tmp_path):
    """The sentence stands in the chapter, but the one who checks it makes up another."""
    model = Novelist(answers={}, gullible=True)
    bible = longform.PlotThread(description=THREADS[0], answer="Tom rings it")
    sentences = ["Who rings the bell at night, Mara asked.", "Nobody in the village rings it, said Tom."]
    assert run(longform._confirmed(bible, 1, sentences, client=model, accountant=longform.TokenAccountant(), label="")) is None
    sentences.append(ANSWERS[0])
    answer, sentence = run(longform._confirmed(bible, 1, sentences, client=model, accountant=longform.TokenAccountant(), label=""))
    assert sentence == ANSWERS[0] and "Tom" in answer


def test_a_passage_about_something_else_is_not_even_looked_at():
    model = Model()  # would fail if it were asked
    thread = longform.PlotThread(description="What was the sealed box meant for, and who built it?")
    assert run(longform._confirmed(thread, 0, ["The oxygen ran low."], client=model,
                                   accountant=longform.TokenAccountant(), label="")) is None


def test_an_answer_the_notes_miss_is_found_by_its_planned_words(tmp_path):
    """KI-239: the third real book gave its answer in its last lines and was reported open."""
    book = _novel(tmp_path, Novelist(claims={}))
    assert [t.status for t in book.bible.threads] == ["resolved", "resolved"]
    assert book.bible.threads[0].evidence == ANSWERS[0]


def test_the_last_chapters_know_how_the_book_ends(tmp_path):
    """KI-237: the planned ending was in no prompt."""
    model = Novelist()
    _novel(tmp_path, model)
    scenes = model.of("Now write Chapter")
    assert [ENDING in s for s in scenes] == [False, False, True, True, True, True]
    assert ["last scene of the book" in s for s in scenes] == [False] * 5 + [True]
    assert [s.count("in the next scene") for s in scenes] == [1] * 5 + [0]
    assert "PLAN2.1" in scenes[1]  # what comes next, over the end of the chapter


def test_a_book_that_is_stopped_keeps_its_plan(tmp_path):
    """KI-237: what was planned for the rest was lost with the book."""
    seen, stop = [], []

    def checkpoint(result):
        seen.append((result.draft_markdown, result.draft_text, result.to_public()["plan"]))
        stop.extend([1] * (len(result.chapters) == 1))

    with pytest.raises(longform.NovelCancelled):
        _novel(tmp_path, Novelist(), checkpoint=checkpoint, is_cancelled=lambda: bool(stop))
    assert len(seen) == 2
    for text in seen[-1][:2]:
        written, _, rest = text.partition("Not written yet")
        assert "TAIL2" in written and "PLAN" not in written
        assert "PLAN1" not in rest and "PLAN2.1" in rest and "CHANGE3.2" in rest and rest.index("PLAN3.2") < rest.index(ENDING)
    plan = seen[0][2]  # already before the first chapter is written
    assert plan["ending"] == ENDING and len(plan["parts"]) == 3 and [len(c["scenes"]) for c in plan["chapters"]] == [2, 2, 2]
    assert "Not written yet" not in _novel(tmp_path, Novelist()).draft_markdown


def test_a_book_without_its_ending_gets_one_more_scene(tmp_path):
    model = Novelist(ends=False)
    book = _novel(tmp_path, model)
    assert book.chapters[2].scene_count == 3 and ENDING in model.of("closing scene of the book")[0]


def test_a_chapter_without_planned_scenes_gets_them_when_it_is_written(tmp_path):
    model = Novelist(no_scenes=(2,))
    book = _novel(tmp_path, model)
    assert len(model.of('"event": ')) == 2  # asked for once more first
    assert "LATE2.1" in model.of("Now write Chapter 2")[0] and "PLAN3.1" in model.of("Now write Chapter 3")[0]
    assert book.standard_scenes == []


def test_a_chapter_without_usable_notes_answers_nothing(tmp_path):
    model = Novelist(unreadable=(2,))
    book = _novel(tmp_path, model)
    assert book.unread == [2] and book.bible.threads[1].status == "open"
    assert "PLAN2.1" in book.chapters[1].summary  # the plan is all there is
    report = longform.check_consistency(book)
    assert not report.ok and not report.checks["chapters_read"]
    assert any("couldn't sum up chapter 2." in note for note in longform.book_notes(book))


NOTES = '{"happened": "The sisters reach the hut.", "now": %s, "facts": ["Ella found the key"], "answered": []}'


@pytest.mark.parametrize("now, lines", [
    ('["Ella: in the hut", "The map: lost"]', ["Ella: in the hut", "The map: lost"]),  # as it was asked for before
    ('{"Ella": "in the hut", "The map": "lost"}', ["Ella: in the hut", "The map: lost"]),  # as it is now
    ('["Ella and Lila": "outside the chamber", "The map": "lost"]', ["Ella and Lila: outside the chamber", "The map: lost"]),
    ('[{"Ella": "in the hut", "Lila": "gone"}, "The map: lost"]', ["Ella: in the hut", "Lila: gone", "The map: lost"]),
    ('[{"name": "Ella", "where": "in the hut", "how": "tired"}]', ["Ella: in the hut, tired"]),
    ('{"Ella": {"where": "in the hut", "how": "tired"}, "Lila": "", "Tom": ["wet", "cold"]}', ["Ella: in the hut, tired", "Tom: wet, cold"]),
    ("[]", []), ("null", []), ("7", []),
])
def test_how_things_stand_is_read_however_the_model_writes_it(now, lines):
    """KI-250: 29 of 70 chapters had no notes, most because of the third one here."""
    record = longform.parse_record(NOTES % now, [])
    assert record.now == lines and record.facts == ["Ella found the key"]


@pytest.mark.parametrize("first, told", [
    ('{"happened": "She said "go" and left.", "now": {}}', 'It goes wrong here: {"happened": "She said "go" and left.'),
    (cut('{"happened": "They go.", "facts": ["They go", "They go", "They'), "until it was cut off. Write at most 8 entries"),
    ("What a lovely chapter!", "was no valid JSON. "),
    ('{"now": {"Ella": "in the hut"}}', 'said nothing under "happened"'),
])
def test_the_second_try_at_the_notes_hears_what_was_wrong(first, told):
    model = Model(first, NOTES % '{"Ella": "in the hut"}')
    plan = longform.ChapterPlan(number=1, title="Tide", arc="", pov="Mara")
    record = run(longform.record_chapter(plan, "They go.", [], client=model, accountant=longform.TokenAccountant(window=16384)))
    assert record.now == ["Ella: in the hut"]
    asked, again = map(user, model.asked)
    assert again.startswith(asked) and told in again[len(asked):] and "Your last try" not in asked
    # The example asks for an object: as a list of "name: how" it led to the slip.
    assert '"now": {"<name' in asked and not re.search(r'\["<[^"]*>: <', asked)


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


UHR = ("Die Uhrmacherin Greta Albers findet in der Standuhr ihres verstorbenen Vaters einen Brief an eine Frau, deren Namen sie nie "
       "gehört hat. Sie will die Frau finden, bevor die Werkstatt verkauft wird.")
FARO = ("Inés Roldán llega a un faro abandonado de la costa gallega para catalogar los libros de su tío. En el último diario alguien ha "
        "arrancado una página, y cada noche la lámpara se enciende sola.")


class Listener(Novelist):
    """Keeps the system prompts too, and what each request is for."""

    def __init__(self):
        super().__init__(no_scenes=(2,))
        self.asked = []

    async def chat(self, messages, **settings):
        self.asked.append((messages[0]["content"], user(messages)))
        return await super().chat(messages, **settings)


@pytest.mark.parametrize("premise, language, heading", [(UHR, "German", "Kapitel"), (FARO, "Spanish", "Capítulo")])
def test_the_books_language_is_named_from_the_first_request_on(tmp_path, premise, language, heading):
    """KI-259: 9 of 13 scenes came in English first, because nothing had said which language the book is in."""
    model = Listener()
    book = _novel(tmp_path, model, premise)
    plans = [prompt for system, prompt in model.asked if "Now write Chapter" not in prompt]
    for wanted in ('"characters": [{', '{"chapters": [', '"answers": [', '"event": ', '{"scenes": [{"beat"', '"happened": "<'):
        assert any(wanted in prompt for prompt in plans), wanted
        assert all(f"Write every text in {language}, also the titles." in prompt for prompt in plans if wanted in prompt), wanted
    scenes = [system for system, prompt in model.asked if "Now write Chapter" in prompt]
    assert len(scenes) >= 6 and all(system.endswith(f" Write in {language}.") for system in scenes)
    for text in (book.draft_markdown, book.draft_text):
        assert f"{heading} 1: The First Toll\n" in text and f"{heading} 3\n" in text and "Chapter" not in text
    public = book.to_public()
    assert [c["heading"] for c in public["chapters"]] == [c["heading"] for c in public["plan"]["chapters"]]


@pytest.mark.parametrize("premise", [SISTERS, "A bell.", "Ein Leuchtturm.", f"{SISTERS} One is a Spanish captain."])
def test_an_english_book_is_asked_for_as_before(tmp_path, premise):
    model = Listener()
    book = _novel(tmp_path, model, premise)
    assert not any("Write every text in" in prompt or " Write in " in system for system, prompt in model.asked)
    assert "\n## Chapter 1: The First Toll\n" in book.draft_markdown


def test_headings_in_the_seven_languages():
    said = [longform.chapter_heading(2, "X", language) for language in ("", "german", "spanish", "french", "russian", "chinese", "japanese")]
    assert said == ["Chapter 2: X", "Kapitel 2: X", "Capítulo 2: X", "Chapitre 2: X", "Глава 2: X", "第2章：X", "第2章：X"]
    # What the model puts before its own title goes in each of them.
    assert [longform.chapter_title(heading, 2) for heading in said] == ["X"] * 7
    assert longform.chapter_heading(2, "Chapter 2", "german") == "Kapitel 2"


@pytest.mark.parametrize("title, left", [
    ("Kapitel Eins: Der Brief", "Der Brief"), ("Kapitel Einundzwanzig – Das Ende", "Das Ende"), ("Capítulo uno: La carta", "La carta"),
    ("Capítulo treinta y dos: Fin", "Fin"), ("Chapitre premier : La lettre", "La lettre"), ("Chapitre vingt et un : La fin", "La fin"),
    ("Глава первая: Письмо", "Письмо"), ("Глава двадцать вторая. Конец", "Конец"), ("Chapter Thirteen: The Key", "The Key"),
    ("Kapitel Drei", "Chapter 3"),
    # No number of a chapter: these are titles.
    ("Chapter One Hundred", "Chapter One Hundred"), ("Chapitre Un amour: fin", "Chapitre Un amour: fin"),
    ("Kapitel Acht Leben: Ende", "Kapitel Acht Leben: Ende"), ("Глава семьи: тайна", "Глава семьи: тайна")])
def test_a_number_in_words_goes_from_a_title_too(title, left):
    assert longform.chapter_title(title, 3) == left


@pytest.mark.parametrize("question, answer, says_nothing", [
    ("Wem gehört der Brief?", "Es ist ein altes Geheimnis der Vergangenheit", True), ("Wem gehört der Brief?", "Seiner Schwester Klara", False),
    ("¿Quién enciende la lámpara?", "Un secreto misterioso del pasado", True), ("¿Quién enciende la lámpara?", "Su tío Brais, que sigue vivo", False)])
def test_an_answer_that_says_nothing_in_the_books_language(question, answer, says_nothing):
    assert longform._says_nothing(question, answer) == says_nothing


@pytest.mark.parametrize("answer, kept", [("noch nicht bekannt", False), ("Das bleibt offen", False), ("aún no se sabe", False), ("ещё не раскрыто", False),
                                          ("Der Unbekannte ist ihr Bruder", True), ("El desconocido es su tío", True), ("Неизвестный — её брат", True)])
def test_no_answer_is_filed_as_one_in_the_books_language(answer, kept):
    reply = json.dumps({"happened": "x", "answered": [{"question": 1, "answer": answer, "sentence": "y"}]})
    assert bool(longform.parse_record(reply, [longform.PlotThread("Wer?", 1, 1)]).answered) == kept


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
