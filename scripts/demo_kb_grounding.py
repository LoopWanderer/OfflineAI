"""Task 1.3 mock-mode demo: KB grounding with automatic fallback, end to end.

Run from the repo root:

    python scripts/demo_kb_grounding.py

Walks the Task 1.3 "Done when" against the real FastAPI app (via `TestClient`,
so the app lifespan + the start/stop KB store wipe run for real), with the VLM
as the sandbox behavior mock (`vlm.MockVLMClient`) and the mock bge-m3
embedder. Nothing here needs a GPU or model weights.

The headline is the two paths, on the SAME question:

  1. MODEL-ONLY  -- with an empty Knowledge Base the chat answers model-only;
     no grounding context reaches the VLM and there are no "grounded on" chips.
     (On real hardware the 7B model answers from its own knowledge, which for
     an obscure, private, or updated fact can be wrong/outdated -- exactly what
     grounding fixes; the real wrong->right answer is DV-045.)
  2. ADD THE CORRECTING DOCUMENT to the KB (via POST /api/kb/add, like the
     Knowledge Base page).
  3. GROUNDED   -- the same question now retrieves that document: the fact +
     its source name are folded into the VLM prompt, the answer streams a
     `sources` prelude that drives the "grounded on: X" chips, and the (mock)
     reply is visibly grounded.
  4. FALLBACK   -- an unrelated question against the same KB stays model-only
     (the relevance threshold rejects weak matches -- no false grounding).
  5. IMAGE      -- an image in the KB is attached to the prompt as the ACTUAL
     pixels (via resolve_media), and its chip is flagged with an image marker.
  6. SWITCH     -- grounding needs the "Use Knowledge Base" switch (Chatbot
     and Essay Writer only; off by default since 2026-12-08): the same
     question with the switch off stays model-only. Steps 1-5 send
     use_kb=true.

Everything runs FOR REAL in the sandbox (FAISS retrieval, resolve_media, the
SSE plumbing); only the retrieval *quality* (real bge-m3) and the grounded
*answer* (real Qwen2.5-VL) are deferred to Phase 8 (DV-044..DV-046).
"""

from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path

# The mock embedder only counts shared words and scores the picture in step 5 lower
# than the real bge-m3 would, so this demo uses a lower limit than the app's 0.45.
os.environ.setdefault("OFFLINE_AI_TEXT_HUB_KB_MIN_SCORE", "0.30")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from backend import config, model_manager, resource_monitor, session, vlm  # noqa: E402


def rule(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def sse_events(body: str) -> list[dict]:
    events: list[dict] = []
    for block in body.split("\n\n"):
        line = block.strip()
        if line.startswith("data:"):
            data = line[len("data:"):].strip()
            if data and data != "[DONE]":
                events.append(json.loads(data))
    return events


def sse_reply(body: str) -> str:
    return "".join(e["token"] for e in sse_events(body) if "token" in e)


def sources_of(body: str):
    return next((e["sources"] for e in sse_events(body) if "sources" in e), None)


def context_text(messages: list[dict]) -> str:
    parts: list[str] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    parts.append(part["text"])
    return "\n".join(parts)


def image_parts(messages: list[dict]) -> int:
    return sum(
        1
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "image_url"
    )


def add_doc(client: TestClient, filename: str, data: bytes, content_type: str) -> None:
    """Add a document to the KB the way the Knowledge Base page does: POST the
    upload, then poll its ingestion status to `complete`."""
    response = client.post(
        "/api/kb/add",
        files={"file": (filename, data, content_type)},
    )
    response.raise_for_status()
    doc_id = response.json()["document"]["doc_id"]
    for _ in range(200):
        state = client.get(f"/api/kb/status/{doc_id}").json()["state"]
        if state in ("complete", "error"):
            print(f"  + added '{filename}' -> ingestion {state}")
            return
        time.sleep(0.02)
    print(f"  + added '{filename}' (still ingesting)")


def new_chat(client: TestClient) -> None:
    """Start a fresh chat session (general mode) so each ask below is a clean
    turn, not a follow-up carrying prior history."""
    client.post("/api/text_hub/chat/persona", json={"persona": None})


def show_chips(body: str) -> None:
    sources = sources_of(body)
    if not sources:
        print("  grounded-on chips:  (none -- model-only)")
        return
    chips = ", ".join(
        f"{s['name']}"
        + (f" · {s['detail']}" if s["detail"] else "")
        + (" [image]" if s["has_media"] else "")
        + f" (score {s['score']})"
        for s in sources
    )
    print(f"  grounded-on chips:  {chips}")


def main() -> int:
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001
    mock = vlm.MockVLMClient(token_delay_s=0)
    vlm._client = mock  # noqa: SLF001

    from backend.main import app

    model_manager.get_manager().release_all()
    session.get_store().wipe_all()

    rule("OFFLINE AI -- Text Hub KB grounding with automatic fallback (Task 1.3, mock)")
    print("  with 'Use Knowledge Base' on, each message is grounded on the shared KB;")
    print("  empty/irrelevant KB -> model-only, zero user-visible difference")
    print(f"  relevance floor = {config.TEXT_HUB_KB_MIN_SCORE}, context budget = "
          f"{config.TEXT_HUB_KB_GROUNDING_BUDGET_TOKENS} tokens")

    question = "What is the smallest planet in the Solar System?"

    with TestClient(app) as client:
        client.post("/api/kb/clear")  # start from an empty KB

        # -- 1. MODEL-ONLY (empty KB) --------------------------------------
        rule("1. Empty KB  ->  the answer is MODEL-ONLY (automatic fallback)")
        print(f"  user  > {question}")
        mock.calls.clear()
        body = client.post("/api/text_hub/chat", json={"use_kb": True, "message": question}).text
        print(f"  bot   > {sse_reply(body)[:110]}...")
        show_chips(body)
        grounded_in_prompt = config.KB_GROUNDING_PROMPT_MARKER in context_text(
            mock.calls[-1]["messages"]
        )
        print(f"  KB context in the VLM prompt?  {grounded_in_prompt}  "
              f"(model answers from its own knowledge)")
        assert sources_of(body) is None and not grounded_in_prompt

        # -- 2. add the correcting document --------------------------------
        rule("2. Add the correcting document to the Knowledge Base (POST /api/kb/add)")
        add_doc(
            client, "planet_facts.txt",
            b"Fact sheet. The smallest planet in our Solar System is Mercury. "
            b"Mercury is also the planet closest to the Sun.",
            "text/plain",
        )

        # -- 3. GROUNDED (same question) -----------------------------------
        rule("3. Same question  ->  now GROUNDED and ATTRIBUTED (KB has the fact)")
        new_chat(client)
        print(f"  user  > {question}")
        mock.calls.clear()
        body = client.post("/api/text_hub/chat", json={"use_kb": True, "message": question}).text
        print(f"  bot   > {sse_reply(body)[:130]}...")
        show_chips(body)
        prompt = context_text(mock.calls[-1]["messages"])
        assert config.KB_GROUNDING_PROMPT_MARKER in prompt and "Mercury" in prompt
        marker = config.KB_GROUNDING_PROMPT_MARKER
        excerpt = prompt[prompt.index(marker): prompt.index(marker) + 180]
        print("  --- the retrieved context folded into the VLM prompt ---")
        for line in excerpt.splitlines():
            print(f"    | {line}")
        print("  GROUNDED: the KB fact + its source reached the model; the chips "
              "attribute it. [OK]")

        # -- 4. automatic fallback on an unrelated question ----------------
        rule("4. Unrelated question, SAME KB  ->  still model-only (relevance floor)")
        new_chat(client)
        unrelated = "Give me a recipe for a chocolate cake."
        print(f"  user  > {unrelated}")
        mock.calls.clear()
        body = client.post("/api/text_hub/chat", json={"use_kb": True, "message": unrelated}).text
        print(f"  bot   > {sse_reply(body)[:110]}...")
        show_chips(body)
        assert sources_of(body) is None
        print("  FALLBACK: the planet fact was NOT force-fed into an unrelated "
              "answer (no false grounding). [OK]")

        # -- 5. image grounding: the actual pixels are attached ------------
        rule("5. An image in the KB  ->  the ACTUAL pixels are attached to the prompt")
        buffer = io.BytesIO()
        Image.new("RGB", (96, 96), "red").save(buffer, format="PNG")
        add_doc(client, "diagram.png", buffer.getvalue(), "image/png")
        new_chat(client)
        image_q = ("describe this image in detail mention the main subjects "
                   "notable objects colours text and setting")
        print(f"  user  > {image_q}")
        mock.calls.clear()
        body = client.post("/api/text_hub/chat", json={"use_kb": True, "message": image_q}).text
        print(f"  bot   > {sse_reply(body)[:130]}...")
        show_chips(body)
        n_images = image_parts(mock.calls[-1]["messages"])
        print(f"  image parts attached to the VLM prompt (resolve_media): {n_images}")
        assert n_images >= 1
        assert any(s["has_media"] for s in (sources_of(body) or []))
        print("  IMAGE GROUNDING: the original picture -- not just its caption -- "
              "was handed to the vision model. [OK]")

        # -- 6. the switch: off by default, Chat + Essay only -----------------
        rule("6. 'Use Knowledge Base' switch -- off by default (since 2026-12-08)")
        off_body = client.post(
            "/api/text_hub/chat", json={"message": image_q}
        ).text
        print(f"  same question with the switch OFF -> sources: {sources_of(off_body)}")
        assert sources_of(off_body) is None
        html = client.get("/pages/text_hub.html").text
        js = client.get("/js/text_hub.js").text
        has_switches = 'id="chat-use-kb"' in html and 'id="essay-use-kb"' in html
        print(f"  switch on the Chatbot and the Essay Writer?  {has_switches}")
        print(f"  chip renderer wired in text_hub.js?  {'renderGroundingChips' in js}")
        assert has_switches and "renderGroundingChips" in js and "use_kb" in js
        print("  SWITCH: grounding happens only when the user turns it on. [OK]")

        client.post("/api/kb/clear")

    rule("DONE -- both paths shown: model-only fallback AND grounded, attributed answers")
    print("  Deferred to Phase 8 (real weights / GPU): the real model answering a")
    print("  question WRONG model-only then RIGHT once grounded (DV-045), real bge-m3")
    print("  semantic retrieval (DV-044), and the real grounded image answer (DV-046).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
