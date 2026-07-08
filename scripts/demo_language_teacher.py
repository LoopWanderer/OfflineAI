"""Task 6.2 mock-mode demo: Atelier -> Language Teacher, end to end.

Run from the repo root:

    python scripts/demo_language_teacher.py

Reproduces the Task-6.2 manual test in the sandbox (`EXECUTION_MODE="mock"`):
author a Spanish A1 course, complete one lesson including flashcards, audio, and
one speaking exercise -- driving the exact `/api/atelier/language_teacher/*`
calls `frontend/js/atelier_language_teacher.js` makes, against the real FastAPI
app via `TestClient` (no server process, no network).

Logging is turned up so the Model Manager's ENGINE SWAPS -- the Task-6.2
"Done when: engine swaps logged correctly" -- are visible in the console
exactly as an operator watching the real server would see them: the VLM authors,
then Flux draws the flashcards, then Flux is RELEASED, then XTTS narrates, then
whisper scores the speaking attempt -- never two heavy engines co-resident.

Only the engine touchpoints (VLM / ComfyUI-Flux / XTTS / whisper) are mocked;
the schema validation + auto-retry, the render batching + VRAM sequencing, the
session course library + export/import, and the word-level speaking alignment
are all the REAL code paths. Audio/image QUALITY + real transcription are
Phase-8 ledger rows (docs/DEFERRED_VERIFICATION.md).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import logging  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(name)s: %(message)s")

from fastapi.testclient import TestClient  # noqa: E402

from backend import model_manager, resource_monitor  # noqa: E402
from backend.products.atelier.language_teacher import jobs  # noqa: E402

BASE = "/api/atelier/language_teacher"


def rule(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def poll(client: TestClient, job_id: str, timeout: float = 60.0) -> dict:
    assert jobs.join(job_id, timeout=timeout), f"job {job_id} did not finish"
    return client.get(f"{BASE}/job/{job_id}").json()


def main() -> int:
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001
    from backend.main import app

    manager = model_manager.get_manager()
    manager.release_all()
    client = TestClient(app)

    rule("OFFLINE AI -- Language Teacher, end-to-end (mock mode)")
    print("  Manual test: author a Spanish A1 course, complete one lesson.")

    # 1. The form data the view loads (languages / levels / honest note).
    cfg = client.get(f"{BASE}/config").json()
    print(f"\n  languages: {[l['code'] for l in cfg['languages']]}")
    print(f"  levels:    {cfg['levels']}")
    print(f"  honest note (speaking): {cfg['pronunciation_note']!r}")

    # 2. Author a Spanish A1 course (the VLM authors; mock builds a coherent one).
    rule("1) Author a Spanish A1 course  (VLM loads, authors STRICT JSON)")
    resp = client.post(
        f"{BASE}/author",
        json={"language": "es", "level": "A1", "focus": "travel and greetings"},
    )
    resp.raise_for_status()
    done = poll(client, resp.json()["id"])
    course = done["result"]["course"]
    summary = done["result"]["summary"]
    print(f"\n  authored '{course['title']}'  (backend={done['meta'].get('backend')})")
    print(f"  {summary['unit_count']} unit(s), {summary['lesson_count']} lesson(s)")
    lesson = course["units"][0]["lessons"][0]
    print(f"  first lesson: {lesson['title']}  ({len(lesson['items'])} items)")
    for item in lesson["items"][:4]:
        if item["type"] == "vocab":
            print(f"    vocab   {item['term']!r} = {item['translation']!r}  (card: {item['flashcard_prompt'][:32]}…)")
        elif item["type"] == "example":
            print(f"    example {item['text']!r}")
        elif item["type"] == "grammar":
            print(f"    grammar {item['title']!r}")
        elif item["type"] == "exercise":
            print(f"    exercise[{item['exercise_type']}] {item['question']!r} -> {item['answer']!r}")

    # 3. Render the lesson media: flashcards (Flux) -> RELEASE -> audio (XTTS).
    rule("2) Render lesson media  (Flux flashcards -> RELEASE -> XTTS narration)")
    print("  Watch the log: 'swapping engine' + 'released Flux before narration'.")
    resp = client.post(
        f"{BASE}/lesson_media",
        json={"course_id": course["id"], "unit_index": 0, "lesson_index": 0},
    )
    resp.raise_for_status()
    media = poll(client, resp.json()["id"])["result"]
    print(f"\n  {len(media['flashcards'])} flashcard image(s) generated:")
    for card in media["flashcards"]:
        print(f"    - {card['term']!r}: {card['data_url'][:42]}… ({len(card['data_url'])} chars)")
    print(f"  {len(media['audio'])} audio clip(s) synthesized:")
    for clip in media["audio"][:4]:
        print(f"    - [{clip['kind']}] {clip['text']!r}: {clip['duration_s']}s")

    # 4. One speaking exercise: target sentence -> transcript -> word feedback.
    rule("3) Speaking practice  (whisper transcribe -> word-level feedback)")
    target = None
    for item in lesson["items"]:
        if item["type"] == "vocab" and item.get("example"):
            target = item["example"]
            break
    target = target or lesson["items"][0].get("term", "hola")
    print(f"  target sentence: {target!r}")

    for label, spoken in (("a good attempt", target), ("an off attempt", "adios amigo mio")):
        resp = client.post(
            f"{BASE}/speaking",
            # mock_spoken_text stands in for the recording ONLY in mock mode, so
            # the demo shows sensible feedback (real mode transcribes the mic).
            json={"target": target, "language": "es", "mock_spoken_text": spoken},
        )
        resp.raise_for_status()
        fb = resp.json()
        marks = "  ".join(("✓" if w["ok"] else "✗") + w["word"] for w in fb["words"])
        print(f"\n  {label}: heard {spoken!r}")
        print(f"    score {fb['score']}%  ({fb['matched']}/{fb['total']} words):  {marks}")
    print(f"\n  honest note shown with every result:\n    {fb['note']!r}")

    # 5. Export the course so it survives a restart (the app stays ephemeral).
    rule("4) Export the course as JSON  (keep it across restarts)")
    export = client.get(f"{BASE}/course/{course['id']}/export").json()
    print(f"  download: {export['filename']}  ({len(export['data_url'])} chars, data: URL)")

    rule("Final VRAM state")
    status = manager.status()
    print(f"  active_product : {status['active_product']}")
    print(f"  loaded_models  : {status['loaded_models']}  (one engine at a time)")
    print(f"  estimated VRAM : {status['estimated_vram_gb']} GB  (<= 16GB budget)")
    manager.release_all()
    print(f"  after release  : {manager.estimated_vram_gb()} GB")

    rule("DONE -- authored + rendered + spoke a Spanish A1 lesson, engines swapped cleanly")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
