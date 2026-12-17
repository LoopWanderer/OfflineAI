"""A novel's plan is looked at once more, and only the chapters that tell an earlier one again are
planned anew (KI-237). The chapters are from a real plan of 25 (DV-393)."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path

import pytest

from backend import config
from backend.products.text_hub import longform

REAL = [
    ("The Night of the Stranger", "Ilse Marrow, a ferry operator, receives a mysterious key from her grandfather on her ninth birthday. One night, a "
     "Stranger asks her for the key."),
    ("The Hidden Vault", "Ilse discovers the hidden vault in her grandfather's house. She finds a diary that reveals her grandfather's past as a detective."),
    ("The Hidden Past", "Ilse visits the Key House and finds a diary that reveals her grandfather's past as a detective, uncovering clues about the "
     "missing person."),
    ("The Confrontation at Dawn", "Ilse and the Stranger face off at dawn, with Ilse deciding to help her grandfather's son uncover the truth about the "
     "missing person."),
    ("The Local Mystery", "Ilse investigates further, uncovering the local community's role in the missing person's disappearance and the subsequent cover-up."),
    ("The Confrontation at Dawn", "Ilse and the Stranger face off at dawn, with Ilse deciding to help her grandfather's son uncover the truth about the "
     "missing person. The Stranger reveals his true identity and motive."),
    ("The Local Community's Role", "Ilse investigates further and uncovers the local community's role in the missing person's disappearance and the "
     "subsequent cover-up. She gathers evidence to support her case."),
    ("The Final Resolution", "The Stranger sails away, and Ilse throws the key into the lake."),
]
NEW = {3: ("The Ferry Adrift", "The mooring rope is cut at night and Ilse has to swim for her boat."), 6: ("A Bill of Sale", "A solicitor shows Ilse that "
       "the ferry was sold behind her back."), 7: ("The Deaf Organist", "An old organist writes down the name that he has kept to himself for forty years.")}


def plan_of(chapters=REAL, **more):
    return longform.BookOutline([longform.ChapterPlan(number=n, title=title, arc=arc, pov="Ilse Marrow", **more)
                                 for n, (title, arc) in enumerate(chapters, start=1)])


BIBLE = longform.StoryBible(title="The Key of Secrets", premise="A key.", genre="mystery", logline="", ending="The key sinks into the lake.",
                            acts=["ACT1", "ACT2", "ACT3"], characters=[longform.Character("Ilse Marrow"), longform.Character("Stranger")])


class Planner:
    """Answers with `new[chapter]`, a list for one answer after the other."""

    def __init__(self, new):
        self.new, self.asked = {n: list(c) if isinstance(c, list) else [c] for n, c in new.items()}, []

    async def chat(self, messages, **settings):
        prompt = messages[-1]["content"]
        number = int(prompt.split("Plan chapter ")[1].split()[0])
        self.asked.append((number, prompt))
        answers = self.new[number]
        title, arc = answers.pop(0) if len(answers) > 1 else answers[0]
        return json.dumps({"chapters": [{"number": number, "title": title, "arc": arc, "pov": "Stranger"}]})


def planned_anew(client, outline, premise="A key that nobody was ever meant to use, and a ferry on a lake in the mountains."):
    spec = longform.NovelSpec.build(premise=premise, target_chapters=len(outline.chapters))
    accountant = longform.TokenAccountant()
    asyncio.run(longform.plan_doubles_anew(spec, BIBLE, outline, client=client, accountant=accountant))
    return [plan.title for plan in outline.chapters], accountant


def test_the_repeats_are_found():
    """They were found before too: the part they stood in was asked for once more, with new repeats in it."""
    assert longform.doubled_chapters(BIBLE, plan_of()) == {3: [2], 6: [4], 7: [5]}
    assert longform.doubled_chapters(BIBLE, plan_of([REAL[0]] * 3, from_template=True)) == {}  # the standard plan repeats its words


def test_only_the_chapters_that_repeat_others_are_planned_anew():
    outline, client = plan_of(), Planner(NEW)
    kept = [plan for plan in outline.chapters if plan.number not in NEW]
    titles, accountant = planned_anew(client, outline)
    assert titles == [NEW[n][0] if n in NEW else REAL[n - 1][0] for n in range(1, 9)]
    assert all(any(plan is old for old in kept) for plan in outline.chapters if plan.number not in NEW)
    assert outline.chapters[5].pov == "Stranger" and outline.chapters[5].number == 6
    assert [number for number, _ in client.asked] == [3, 6, 7] == [int(call.label.split(":")[1]) for call in accountant.calls]
    assert not longform.doubled_chapters(BIBLE, outline)


def test_what_the_model_is_told_about_the_chapter():
    outline, client = plan_of(), Planner(NEW)
    planned_anew(client, outline)
    prompt = dict(client.asked)[6]
    before, after = prompt.split("The chapters after it")
    assert "3. The Ferry Adrift" in before and "The Hidden Past" not in before  # already planned anew
    assert "5. The Local Mystery" in before and "7. The Local Community's Role" in after and "8. The Final Resolution" in after
    assert "tells again what is told here:\n4. The Confrontation at Dawn" in after
    assert "follows from chapter 5 and leads to chapter 7." in after and "- chapters 4 to 5: ACT2" not in prompt and "ACT3" in prompt
    assert "How the book ends" not in prompt and "Write every text in" not in prompt


def test_the_planned_ending_stays():
    """Once the last chapter was planned anew too, and the ending was gone (DV-410, the owner's answer AD)."""
    outline, client = plan_of([*REAL[:2], REAL[1], REAL[1]]), Planner({3: NEW[3]})
    assert planned_anew(client, outline)[0] == [REAL[0][0], REAL[1][0], "The Ferry Adrift", REAL[1][0]]
    assert [number for number, _ in client.asked] == [3] and outline.chapters[3].arc == REAL[1][1]
    assert longform.doubled_chapters(BIBLE, outline) == {4: [2]}  # found and left


@pytest.mark.parametrize("chapters, asked", [(30, True), (31, False), (60, False)])
def test_a_longer_book_is_left_as_it_is(chapters, asked):
    client = Planner({n: REAL[1] for n in range(1, chapters)})
    planned_anew(client, plan_of([REAL[1]] * chapters))
    assert bool(client.asked) is asked
    assert config.NOVEL_REPLAN_MAX_CHAPTERS == 30


# From the plans of DV-410: a whole line of the plan so far as the title of a later chapter (KI-268).
CALL = ("The Spirits' Call: The spirits, now more responsive, call to Ilse and the Stranger, urging them to use the key to free them. The key's "
        "glow intensifies, indicating the imminent release of the spirits.")


@pytest.mark.parametrize("title, left", [
    (CALL, "The Spirits' Call"), ("Chapter 3: " + CALL, "The Spirits' Call"), ("3. " + CALL, "The Spirits' Call"), (CALL[:160], "The Spirits' Call"),
    ("The Shape-Shifting Ritual: Elara finds a ritual.", "The Shape-Shifting Ritual"), ("钥匙的召唤：钥匙比以往更加明亮，伊尔莎和陌生人一起呼唤湖中的灵魂。", "钥匙的召唤"),
    ("Der Ruf: Ilse hört die Stimmen aus dem See zum ersten Mal.", "Der Ruf"),
    # titles that stay
    ("The Key of Secrets: Conclusion", "The Key of Secrets: Conclusion"), ("The Stranger: Who Is He?", "The Stranger: Who Is He?"),
    ("Ilse: A Ferry on the Lake", "Ilse: A Ferry on the Lake"), ("Part Two: Mr. Marrow Jr.", "Part Two: Mr. Marrow Jr."), ("终章：湖底的钥匙", "终章：湖底的钥匙"),
    ("The Hidden Vault", "The Hidden Vault"), ("At 12:30", "At 12:30"), (":", ":")])
def test_a_title_with_the_whole_chapter_in_it_ends_at_its_colon(title, left):
    assert longform.chapter_title(title, 3) == left


def test_so_the_title_is_compared_and_the_story_isnt_lost():
    spec = longform.NovelSpec.build(premise="A key.", target_chapters=3)
    reply = json.dumps({"chapters": [{"number": 1, "title": "The Spirits' Call", "arc": REAL[0][1]}, {"number": 2, "title": CALL, "arc": REAL[1][1]},
                                     {"number": 3, "title": CALL}]})
    plans = longform._model_chapters(reply, 1, 3, spec, BIBLE)
    assert [plan.title for plan in plans] == ["The Spirits' Call"] * 3 and plans[1].arc == REAL[1][1]
    assert plans[2].arc == CALL.split(": ", 1)[1]  # the reply says what happens only there
    assert longform.doubled_chapters(BIBLE, longform.BookOutline(plans)) == {2: [1], 3: [1, 2]}


def test_a_new_one_that_is_no_better_is_not_kept(caplog):
    caplog.set_level("INFO")
    same = ("Dawn Again", REAL[3][1])
    # Tried twice, the second answer is better; tried twice, neither is; a title that another chapter has.
    outline, client = plan_of(), Planner({3: [REAL[1], NEW[3]], 6: same, 7: ("The Hidden Vault", "A storm sinks the boat house.")})
    titles, accountant = planned_anew(client, outline)
    assert titles[2] == "The Ferry Adrift" and titles[5:7] == ["The Confrontation at Dawn", "The Local Community's Role"]
    assert [number for number, _ in client.asked] == [3, 6, 7, 3][:4] and len(accountant.calls) == 4  # half as many calls as chapters
    assert "chapters 3, 6 to 7 told an earlier one again; still so after planning them anew: chapters 6 to 7" in caplog.text


def test_how_many_calls_it_takes_at_most(monkeypatch):
    outline = plan_of([REAL[1]] * 25)
    client = Planner({n: REAL[1] for n in range(1, 26)})
    planned_anew(client, outline)
    assert len(client.asked) == 12  # about a minute, as long as the plan itself
    monkeypatch.setattr(config, "NOVEL_REPLAN_SHARE", 2.0)
    client.asked.clear()
    planned_anew(client, outline)
    assert len(client.asked) == 46  # never more than twice for the same one, and never the last
    monkeypatch.setattr(config, "NOVEL_REPLAN_SHARE", 0)  # switched off
    client.asked.clear()
    assert planned_anew(client, outline)[0] == ["The Hidden Vault"] * 25 and not client.asked


def test_a_reply_that_says_nothing_changes_nothing():
    class Silent(Planner):
        async def chat(self, messages, **settings):
            await super().chat(messages)
            return "I'm sorry." if len(self.asked) % 2 else '{"chapters": [{"number": 3, "title": "Fog"}]}'
    outline = plan_of()
    assert planned_anew(Silent(NEW), outline)[0] == [title for title, _ in REAL]


def test_a_plan_without_repeats_costs_nothing():
    client = Planner({})
    planned_anew(client, plan_of(REAL[:2]))
    assert not client.asked


def test_a_german_book_gets_a_german_chapter():
    client = Planner(NEW)
    planned_anew(client, plan_of(), "Die Fährfrau Ilse Marrow bekommt von ihrem Großvater einen Schlüssel und verspricht ihm, dass sie ihn nie benutzt.")
    assert all("Write every text in German" in prompt for _, prompt in client.asked)


# --- the tool ---------------------------------------------------------------------


@pytest.fixture()
def tool():
    spec = importlib.util.spec_from_file_location("plan_novels", Path(__file__).parent.parent / "scripts" / "plan_novels.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_tool_counts_the_repeats_of_saved_plans(tool, tmp_path, capsys):
    saved = tmp_path / "plan.json"
    saved.write_text(json.dumps({"result": tool.as_json(BIBLE, plan_of([*REAL, (f"The Hidden Vault: {REAL[0][1]}", "Fog.")]))}))
    assert tool.main(["--saved", str(saved)]) == 0
    out = capsys.readouterr().out
    assert "== 4 of 9 chapters repeat an earlier one: [3, 6, 7, 9]" in out and "  9. The Hidden Vault: Fog." in out and "missing person. The Stranger reveals his true identity and motive.   << again: 4" in out


def test_the_tool_plans_a_book_and_looks_again(tool, capsys, monkeypatch):
    class Model(Planner):
        async def chat(self, messages, **settings):
            prompt = messages[-1]["content"]
            if "Plan chapter " in prompt:
                return await super().chat(messages, **settings)
            if '"characters": [{' in prompt:
                return json.dumps({"title": "T", "characters": [{"name": "Ilse Marrow"}, {"name": "Stranger"}], "threads": [{"description": "Who?"}]})
            if '"answers": [' in prompt:
                return json.dumps({"truth": "x", "answers": ["Tom"], "parts": ["a", "b", "c"], "ending": "e"})
            return json.dumps({"chapters": [{"number": n, "title": t, "arc": a} for n, (t, a) in enumerate(REAL, start=1)]})
    before, after = asyncio.run(tool.plan_book(Model(NEW), "ilse", 8))
    out = capsys.readouterr().out
    assert "-- planned anew: 3, 6, 7" in out and "3 repeated an earlier one, 0 still do ([])" in out
    assert before["plan"]["chapters"][2]["title"] == "The Hidden Past" and after["plan"]["chapters"][2]["title"] == "The Ferry Adrift"


def test_the_tool_says_that_it_needs_the_real_model(tool, capsys):
    assert tool.main([]) == 2 and "OFFLINE_AI_EXECUTION_MODE=real" in capsys.readouterr().out
