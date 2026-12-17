"""Plan novels without writing them, and count the chapters that tell an earlier one again (KI-237).

Run from the repo root, with the app stopped (the script loads the language model itself):

    OFFLINE_AI_EXECUTION_MODE=real python scripts/plan_novels.py [--chapters 25 60] [--times 3] [--out DIR]
    python scripts/plan_novels.py --saved plan.json [more.json]

For each book it prints the plan as the app's Novel page would make it, with the chapters that
repeat an earlier one marked, then plans those chapters anew (`longform.plan_doubles_anew`) and
prints what came of it: how many repeats there were before and after, how many chapters were
asked for again, and the seconds for both. A plan of 25 chapters takes one to two minutes.
`--out` keeps every plan, before and after, as JSON. `--saved` counts the repeats in plans that
are there already: files from `--out`, or a finished book's job result. It needs no model. A
title with the whole chapter in it counts as the app takes it now, up to its colon (KI-268).
A book of more than 30 chapters isn't planned anew (`OFFLINE_AI_NOVEL_REPLAN_MAX_CHAPTERS`).

The count is by words (`text_checks.told_before`). Whether a chapter really tells something new
has to be read: the same find in other words isn't counted.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import config, model_manager, vlm  # noqa: E402
from backend.products.text_hub import longform  # noqa: E402

# The books of DV-378 and DV-393, so that the numbers can be compared.
PREMISES = {
    "ilse": ("mystery", 400, (
        "On her ninth birthday Ilse Marrow gets a brass key from her grandfather and promises him never "
        "to use it before he is dead. Forty years later she runs a ferry on a lake, and one night a "
        "stranger asks her for the key.")),
    "map": ("fantasy", 200, (
        "A cartographer is hired to draw a map of an island that changes shape every winter, and finds "
        "her own name on a map made a hundred years ago.")),
}


def show(bible: longform.StoryBible, outline: longform.BookOutline, only: object = None) -> dict:
    """Print the chapters (or those in `only`) and which of them repeat an earlier one."""
    doubled = longform.doubled_chapters(bible, outline)
    for plan in outline.chapters:
        if only is None or plan.number in only:
            mark = f"   << again: {', '.join(map(str, doubled[plan.number]))}" if plan.number in doubled else ""
            print(f"  {plan.number:3}. {plan.title}: {plan.arc}{mark}")
    return doubled


def as_json(bible: longform.StoryBible, outline: longform.BookOutline) -> dict:
    return {"story_bible": bible.to_public(), "plan": {"chapters": [plan.to_public() for plan in outline.chapters]}}


async def plan_book(client: vlm.ChatClient, name: str, chapters: int) -> tuple:
    """One book's plan: (what `as_json` gives before, and after)."""
    genre, words, premise = PREMISES[name]
    spec = longform.NovelSpec.build(premise=premise, genre=genre, target_chapters=chapters, words_per_chapter=words)
    accountant = longform.TokenAccountant()
    started = time.monotonic()
    bible = await longform.generate_story_bible(spec, client=client, accountant=accountant)
    await longform.generate_story(spec, bible, client=client, accountant=accountant)
    outline = await longform.generate_book_outline(spec, bible, client=client, accountant=accountant)
    planned, calls = time.monotonic(), len(accountant.calls)
    doubled = show(bible, outline)
    before, old = as_json(bible, outline), {plan.number: plan for plan in outline.chapters}
    await longform.plan_doubles_anew(spec, bible, outline, client=client, accountant=accountant)
    done = time.monotonic()
    new = [plan.number for plan in outline.chapters if plan is not old[plan.number]]
    print(f"  -- planned anew: {', '.join(map(str, new)) or 'none'}")
    left = show(bible, outline, only=new)
    print(f"  == {name}, {chapters} chapters: {len(doubled)} repeated an earlier one, {len(left)} still do ({sorted(left)}). "
          f"The plan took {planned - started:.0f} s and {calls} calls, the second look {done - planned:.0f} s and "
          f"{len(accountant.calls) - calls} calls.", flush=True)
    return before, as_json(bible, outline)


async def plan_books(args: argparse.Namespace) -> int:
    client = vlm.get_client()
    if vlm.is_canned(client):
        print("The sandbox's language model can't plan a book. Set OFFLINE_AI_EXECUTION_MODE=real.")
        return 2
    for chapters in args.chapters:
        for name in args.books:
            for time_ in range(1, args.times + 1):
                print(f"\n=== {name}, {chapters} chapters, plan {time_} of {args.times}")
                plans = await plan_book(client, name, chapters)
                for part, plan in zip(("before", "after"), plans) if args.out else ():
                    args.out.mkdir(parents=True, exist_ok=True)
                    (args.out / f"{name}_{chapters}_{time_}_{part}.json").write_text(
                        json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


def count_saved(files: list) -> int:
    for file in files:
        saved = json.loads(file.read_text(encoding="utf-8"))
        saved = saved.get("result") or saved
        bible = longform.StoryBible(title="", premise="", genre="", logline="", characters=[
            longform.Character(name=who["name"]) for who in saved["story_bible"]["characters"]])
        outline = longform.BookOutline([longform.ChapterPlan(number=c["number"], arc=c["arc"],
                                                             title=longform.chapter_title(c["title"], c["number"]))
                                        for c in saved["plan"]["chapters"]])
        print(f"\n=== {file.name}")
        doubled = show(bible, outline)
        print(f"  == {len(doubled)} of {len(outline.chapters)} chapters repeat an earlier one: {sorted(doubled)}")
    return 0


def main(argv: list = None) -> int:
    parser = argparse.ArgumentParser(description="Plan novels without writing them, and count repeated chapters.")
    parser.add_argument("--chapters", type=int, nargs="+", default=[25], help="lengths of the books to plan (default: 25)")
    parser.add_argument("--books", nargs="+", choices=sorted(PREMISES), default=["ilse"], help="which story (default: ilse)")
    parser.add_argument("--times", type=int, default=3, help="plans for each (default: 3; every one comes out differently)")
    parser.add_argument("--out", type=Path, help="folder for the plans as JSON")
    parser.add_argument("--saved", type=Path, nargs="+", help="only count the repeats in these saved plans")
    args = parser.parse_args(argv)
    if args.saved:
        return count_saved(args.saved)
    if config.component_mode("vlm") != "real":
        return asyncio.run(plan_books(args))
    manager = model_manager.get_manager()
    manager.acquire("text_hub", ["vlm"])
    try:
        return asyncio.run(plan_books(args))
    finally:
        manager.release_all()


if __name__ == "__main__":
    sys.exit(main())
