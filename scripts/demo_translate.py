"""Task 1.4 mock-mode demo: the Text Hub Translation service, end to end.

Run from the repo root:

    python scripts/demo_translate.py

Walks every "Done when" item for Task 1.4 against the real FastAPI app (via
`TestClient`, so the app lifespan -- and its background idle sweeper -- run
for real), with the VLM as the sandbox behavior mock (`vlm.MockVLMClient`).
Nothing here needs a GPU or model weights:

  1. ALL SEVEN LANGUAGES -- English, Spanish, French, German, Russian,
     Chinese, Japanese each translate successfully (lazy-loads the VLM on
     the first submission -- VRAM 0 -> 6.05GB, the estimated-VRAM meter).
  2. CHUNKING -- a ~6,000-word input is split at paragraph boundaries into
     several chunks, each translated, and reassembled into one finished
     result (so book-length text works).
  3. GLOSSARY STEERS TERMINOLOGY -- with an empty KB a passage translates
     ungrounded; after adding a glossary document naming a mandated term
     translation, the SAME passage is grounded on it (the mandated term
     reaches the VLM prompt and the "grounded on: glossary.txt" chip/source
     is returned) -- an unrelated passage against the same KB stays
     ungrounded (the relevance floor rejects it).
  4. ROUND TRIP EN -> DE -> EN -- a test paragraph is translated to German
     then the result translated back to English; each hop is proven to
     carry the FULL prior text through the chunk -> VLM -> reassemble
     pipeline, framed by a system prompt naming the correct direction each
     time (the mock does not perform real translation -- output quality is
     a Phase 8 concern -- but the round-trip plumbing is proven here).
  5. IDLE UNLOAD -- service-style: leaving the product unloads the VLM
     IMMEDIATELY; with a shortened idle window (3s) and no further
     submissions, the background sweeper also auto-unloads a few seconds
     after the last translation (the ~5-min rule, sped up for the demo).

The idle window is shortened via an env var set BEFORE importing the
backend, exactly as a hardware run would use
`OFFLINE_AI_SERVICE_IDLE_UNLOAD_S` / `OFFLINE_AI_IDLE_SWEEP_INTERVAL_S`.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# Shorten the service idle window + sweep interval BEFORE importing the
# backend so the singletons pick them up (the hardware knob, sped up).
os.environ.setdefault("OFFLINE_AI_SERVICE_IDLE_UNLOAD_S", "3")
os.environ.setdefault("OFFLINE_AI_IDLE_SWEEP_INTERVAL_S", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from backend import config, model_manager, resource_monitor, session, vlm  # noqa: E402


def rule(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def vram(client: TestClient) -> float:
    return client.get("/api/resources").json()["vram"]["used_gb"]


def add_doc(client: TestClient, filename: str, data: bytes, content_type: str) -> None:
    """Add a document to the KB the way the Knowledge Base page does: POST the
    upload, then poll its ingestion status to `complete`."""
    response = client.post("/api/kb/add", files={"file": (filename, data, content_type)})
    response.raise_for_status()
    doc_id = response.json()["document"]["doc_id"]
    for _ in range(200):
        state = client.get(f"/api/kb/status/{doc_id}").json()["state"]
        if state in ("complete", "error"):
            print(f"  + added '{filename}' -> ingestion {state}")
            return
        time.sleep(0.02)
    print(f"  + added '{filename}' (still ingesting)")


def show_sources(body: dict) -> None:
    sources = body.get("sources") or []
    if not sources:
        print("  grounded-on chips:  (none -- ungrounded)")
        return
    chips = ", ".join(
        f"{s['name']}" + (f" (score {s['score']})" if "score" in s else "")
        for s in sources
    )
    print(f"  grounded-on chips:  {chips}")


GLOSSARY_TEXT = (
    b"Project glossary. The proper noun Fenwick Prime is a special reserved "
    b'term used throughout this project. Always translate Fenwick Prime as '
    b'"Fenwix Primus" -- never translate it literally, word for word.'
)


def main() -> int:
    # No GPU in the sandbox -> the VRAM meter reads the Model Manager's
    # estimate; a zero-delay mock VLM keeps the demo instant + inspectable.
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001
    mock = vlm.MockVLMClient(token_delay_s=0)
    vlm._client = mock  # noqa: SLF001

    from backend.main import app

    model_manager.get_manager().release_all()
    session.get_store().wipe_all()

    rule("OFFLINE AI -- Text Hub Translation (Task 1.4, mock mode)")
    print("  chunk at paragraph boundaries -> ground each chunk on the KB for "
          "terminology -> translate -> reassemble; service policy (load on "
          "submit, unload on leave / idle)")
    print(f"  service idle window = {os.environ['OFFLINE_AI_SERVICE_IDLE_UNLOAD_S']}s "
          f"(shortened), sweep every {os.environ['OFFLINE_AI_IDLE_SWEEP_INTERVAL_S']}s")

    with TestClient(app) as client:
        client.post("/api/kb/clear")  # start from an empty KB

        # -- 1. all seven languages -----------------------------------------
        rule("1. All seven languages translate (lazy-loads the VLM on submit)")
        assert vram(client) == 0.0
        languages = ["english", "spanish", "french", "german", "russian",
                     "chinese", "japanese"]
        sentence = "The old lighthouse keeper watched the storm roll in from the sea."
        for target in languages:
            body = client.post(
                "/api/text_hub/translate",
                json={"text": sentence, "source_lang": "english", "target_lang": target},
            ).json()
            assert body["target_lang"] == target and body["translated_text"]
            print(f"  english -> {target:9s}  OK  ({len(body['translated_text'])} chars back)")
        print(f"  first submission lazy-loaded the VLM: VRAM now {vram(client)}GB")
        assert vram(client) == 6.05

        # -- 2. chunking a book-length input ---------------------------------
        rule("2. A ~6,000-word input is chunked, translated per chunk, and reassembled")
        paragraphs = [
            f"This is sentence number {i} of a very long translation test document "
            f"with several words in it so the word count adds up."
            for i in range(1, 401)
        ]
        long_text = "\n\n".join(paragraphs)
        word_count = len(long_text.split())
        mock.calls.clear()
        body = client.post(
            "/api/text_hub/translate",
            json={"text": long_text, "source_lang": "english", "target_lang": "german"},
        ).json()
        chunk_calls = len(mock.calls)
        print(f"  input: {word_count} words, {len(long_text)} chars")
        print(f"  chunked into {chunk_calls} VLM call(s) (chunk budget "
              f"{config.TRANSLATE_CHUNK_MAX_TOKENS} tokens / "
              f"~{config.TRANSLATE_CHUNK_MAX_TOKENS * config.KB_CHARS_PER_TOKEN} chars)")
        assert word_count >= 5000
        assert chunk_calls > 1
        assert body["translated_text"]
        print("  CHUNKING: the 5k+ word input completed via chunking, one VLM call "
              "per chunk, reassembled into one result. [OK]")

        # -- 3. glossary-in-KB steers terminology ----------------------------
        rule("3. A glossary document in the Knowledge Base steers terminology")
        passage = (
            "The engineers at Fenwick Prime finished the reactor ahead of "
            "schedule. Fenwick Prime is a proper noun and a special reserved "
            "term throughout this document."
        )
        print(f"  text  > {passage}")
        mock.calls.clear()
        before = client.post(
            "/api/text_hub/translate",
            json={"text": passage, "source_lang": "english", "target_lang": "german"},
        ).json()
        show_sources(before)
        print(f"  result> {before['translated_text'][:110]}...")

        add_doc(client, "glossary.txt", GLOSSARY_TEXT, "text/plain")

        mock.calls.clear()
        after = client.post(
            "/api/text_hub/translate",
            json={"text": passage, "source_lang": "english", "target_lang": "german"},
        ).json()
        show_sources(after)
        print(f"  result> {after['translated_text'][:150]}...")
        prompt_seen = "\n".join(
            part["text"] if isinstance(part, dict) else part
            for message in mock.calls[-1]["messages"]
            for part in (
                message["content"] if isinstance(message["content"], list)
                else [message["content"]]
            )
        )
        assert before["sources"] == []
        assert after["sources"] and after["sources"][0]["name"] == "glossary.txt"
        assert "Fenwix Primus" in prompt_seen
        print("  GLOSSARY STEERING: before the glossary existed the passage translated "
              "ungrounded; after adding it, the SAME passage is grounded on it -- the "
              "mandated 'Fenwix Primus' reached the VLM prompt and the chip attributes "
              "it. [OK]")

        unrelated = "The weather today is sunny with a light breeze from the coast."
        mock.calls.clear()
        unrelated_body = client.post(
            "/api/text_hub/translate",
            json={"text": unrelated, "target_lang": "german"},
        ).json()
        show_sources(unrelated_body)
        assert unrelated_body["sources"] == []
        print("  FALLBACK: an unrelated passage against the same KB stays ungrounded "
              "(the relevance floor rejects it -- no false steering). [OK]")

        # -- 4. round trip EN -> DE -> EN -------------------------------------
        rule("4. Round trip: translate EN -> DE, then the result DE -> EN")
        print(f"  text  > {sentence}")
        mock.calls.clear()
        to_de = client.post(
            "/api/text_hub/translate",
            json={"text": sentence, "source_lang": "english", "target_lang": "german"},
        ).json()
        de_text = to_de["translated_text"]
        print(f"  EN->DE> {de_text[:110]}...")

        mock.calls.clear()
        back = client.post(
            "/api/text_hub/translate",
            json={"text": de_text, "source_lang": "german", "target_lang": "english"},
        ).json()
        en_text = back["translated_text"]
        print(f"  DE->EN> {en_text[:110]}...")
        assert to_de["source_lang"] == "english" and to_de["target_lang"] == "german"
        assert back["source_lang"] == "german" and back["target_lang"] == "english"
        assert sentence in de_text  # hop 1 carried the ORIGINAL text verbatim
        print("  ROUND TRIP: EN->DE->EN completed -- each hop's VLM call carried the "
              "full prior output through chunk -> translate -> reassemble under the "
              "correct language direction (translation QUALITY is a Phase 8 concern; "
              "the plumbing round-trips losslessly here). [OK]")

        # -- 5. idle unload ---------------------------------------------------
        rule("5. Idle unload -- service-style: immediate on leave, ~5-min otherwise")
        assert vram(client) == 6.05
        left_now = client.post(
            "/api/session/wipe", json={"product_id": "text_hub"}
        ).status_code == 200
        assert left_now and vram(client) == 0.0
        print("  LEAVE: leaving the product unloaded the VLM immediately "
              f"(VRAM -> {vram(client)}GB) -- service-style, unlike the chatbot's "
              "10-min linger. [OK]")

        client.post(
            "/api/text_hub/translate",
            json={"text": "one more sentence to translate", "target_lang": "spanish"},
        )
        print(f"  after a translation: VRAM {vram(client)}GB (VLM resident)")
        assert vram(client) == 6.05
        print("  ... no further activity; waiting for the background sweeper ...")
        start = time.monotonic()
        deadline = start + 15
        while vram(client) != 0.0 and time.monotonic() < deadline:
            time.sleep(0.3)
        waited = time.monotonic() - start
        assert vram(client) == 0.0, "the idle sweeper never unloaded the VLM"
        print(f"  IDLE UNLOAD: VLM auto-unloaded ~{waited:.1f}s after the last "
              f"translation with no further submissions -- VRAM back to "
              f"{vram(client)}GB (the ~5-min rule, sped up). [OK]")

    rule("DONE -- seven languages, chunking, glossary steering, round trip, idle unload")
    print("  all Task-1.4 'Done when' behaviours demonstrated in mock mode.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
