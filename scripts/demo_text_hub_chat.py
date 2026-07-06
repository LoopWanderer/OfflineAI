"""Task 1.2 mock-mode demo: the Text Hub chatbot, end to end.

Run from the repo root:

    python scripts/demo_text_hub_chat.py

Walks every "Done when" item for Task 1.2 against the real FastAPI app
(via `TestClient`, so the app lifespan -- and its background idle sweeper
-- run for real), with the VLM as the sandbox behavior mock
(`vlm.MockVLMClient`). Nothing here needs a GPU or model weights:

  1. PERSONAS -- the fourteen selector personas load with no model.
  2. STREAMING + SESSION RECALL -- a multi-turn conversation where turn 3
     references a fact from turn 1 (the messages the VLM is sent provably
     carry the earlier turn); the first message lazy-loads the VLM.
  3. CLEAR-ON-SWITCH -- selecting a new persona clears the session (server
     turns gone + a "session cleared" affordance) and the prior history is
     provably absent from the next message's context.
  4. IMAGE DROP -- a 2000x1500 image dropped into the chat is downscaled by
     the VLM memory guard to the 1024px long edge before the vision model
     sees it, and is stored in (then wiped from) the session temp folder.
  5. IDLE UNLOAD -- with a SHORTENED chatbot idle window (3s) and a 1s
     sweep, the VLM auto-unloads a few seconds after the last message with
     no further activity (the ~10-min rule, sped up for the demo).

The idle windows are shortened via env vars set BEFORE importing the
backend, exactly as a hardware run would use
`OFFLINE_AI_CHATBOT_IDLE_UNLOAD_S` / `OFFLINE_AI_IDLE_SWEEP_INTERVAL_S`.
"""

from __future__ import annotations

import base64
import io
import os
import sys
import time
from pathlib import Path

# Shorten the chatbot idle window + sweep interval BEFORE importing the
# backend so the singletons pick them up (the hardware knob, sped up).
os.environ.setdefault("OFFLINE_AI_CHATBOT_IDLE_UNLOAD_S", "3")
os.environ.setdefault("OFFLINE_AI_IDLE_SWEEP_INTERVAL_S", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from backend import model_manager, resource_monitor, session, vlm  # noqa: E402
from backend.products.text_hub import personas  # noqa: E402


def rule(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def sse_tokens(body: str) -> list[str]:
    tokens: list[str] = []
    for block in body.split("\n\n"):
        line = block.strip()
        if line.startswith("data:"):
            data = line[len("data:"):].strip()
            if data and data != "[DONE]":
                payload = json.loads(data)
                if "token" in payload:
                    tokens.append(payload["token"])
    return tokens


def sse_reply(body: str) -> str:
    return "".join(sse_tokens(body))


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


def png_data_url(width: int, height: int, colour: str = "red") -> str:
    image = Image.new("RGB", (width, height), colour)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def vram(client: TestClient) -> float:
    return client.get("/api/resources").json()["vram"]["used_gb"]


def main() -> int:
    # No GPU in the sandbox -> the VRAM meter reads the Model Manager's
    # estimate; a zero-delay mock VLM keeps the demo instant + inspectable.
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001
    mock = vlm.MockVLMClient(token_delay_s=0)
    vlm._client = mock  # noqa: SLF001

    from backend.main import app

    model_manager.get_manager().release_all()
    session.get_store().wipe_all()

    rule("OFFLINE AI -- Text Hub chatbot (Task 1.2, mock mode)")
    print("  personas + session-aware SSE streaming + clear-on-switch + image guard")
    print(f"  chatbot idle window = {os.environ['OFFLINE_AI_CHATBOT_IDLE_UNLOAD_S']}s "
          f"(shortened), sweep every {os.environ['OFFLINE_AI_IDLE_SWEEP_INTERVAL_S']}s")

    with TestClient(app) as client:
        # -- 1. personas ----------------------------------------------------
        rule("1. GET /api/text_hub/personas -- the fourteen chips (loads nothing)")
        chips = client.get("/api/text_hub/personas").json()
        print(f"  {len(chips)} personas: " + ", ".join(c["label"] for c in chips))
        print(f"  VRAM after listing personas: {vram(client)}GB (flat -- lazy-load rule)")
        assert vram(client) == 0.0

        # -- 2. streaming + multi-turn session recall -----------------------
        rule("2. Multi-turn chat -- turn 3 references a fact from turn 1")
        turn1 = "My name is Marco and my favourite number is 42."
        print(f"  user  > {turn1}")
        r1 = client.post("/api/text_hub/chat", json={"message": turn1})
        print(f"  bot   > {sse_reply(r1.text)[:90]}...")
        print(f"  (first message lazy-loaded the VLM: VRAM now {vram(client)}GB)")
        assert vram(client) == 6.05

        turn2 = "I live in Zurich."
        print(f"\n  user  > {turn2}")
        client.post("/api/text_hub/chat", json={"message": turn2})

        turn3 = "What is my favourite number?"
        print(f"\n  user  > {turn3}")
        mock.calls.clear()
        r3 = client.post("/api/text_hub/chat", json={"message": turn3})
        print(f"  bot   > {sse_reply(r3.text)[:90]}...")
        ctx = context_text(mock.calls[-1]["messages"])
        assert "favourite number is 42" in ctx
        print("  RECALL: the turn-3 prompt to the VLM contains turn-1's fact "
              "('favourite number is 42') -- session-aware. [OK]")

        # -- 3. clear-on-switch --------------------------------------------
        rule("3. Persona switch CLEARS the session (server + provably)")
        print(f"  session before switch: {len(client_turns())} turns")
        secret = "The secret passphrase is BANANA-77."
        client.post("/api/text_hub/chat", json={"message": secret})
        print(f"  user  > {secret}  (added to the general-mode history)")
        switch = client.post("/api/text_hub/chat/persona", json={"persona": "history"}).json()
        print(f"\n  [click 'Historian' chip] -> {switch['message']}")
        print(f"  turns cleared: {switch['turns_cleared']}; server session now "
              f"{len(client_turns())} turns")
        assert client_turns() == []
        mock.calls.clear()
        client.post(
            "/api/text_hub/chat",
            json={"message": "Tell me about ancient Rome.", "persona": "history"},
        )
        ctx = context_text(mock.calls[-1]["messages"])
        assert "BANANA-77" not in ctx
        assert ctx.startswith(personas.PERSONAS["history"].system_prompt.split("\n")[0])
        print("  CLEAR-ON-SWITCH: the next message's context has NO prior history "
              "('BANANA-77' gone) and runs under the Historian system prompt. [OK]")

        # back to general for the image demo (also clears)
        client.post("/api/text_hub/chat/persona", json={"persona": None})

        # -- 4. image drop through the memory guard ------------------------
        rule("4. Drop an image into the chat -> the VLM memory guard")
        big = png_data_url(2000, 1500, "red")
        print("  user  > 'What is in this image?'  [attached 2000x1500 PNG]")
        r = client.post(
            "/api/text_hub/chat",
            json={"message": "What is in this image?", "images": [big]},
        )
        reply = sse_reply(r.text)
        print(f"  bot   > {reply[:120]}...")
        assert "1024x768" in reply
        temp_dir = session.get_store().temp_dir("text_hub")
        saved = [p.name for p in temp_dir.iterdir()]
        print(f"  IMAGE GUARD: 2000x1500 downscaled to 1024x768 BEFORE the vision "
              f"model; stored in the session temp folder: {saved} [OK]")

        # -- 5. idle unload (shortened window) -----------------------------
        rule("5. Idle unload fires -- the ~10-min chatbot window (shortened to 3s)")
        model_manager.get_manager().release_all()
        session.get_store().wipe_all()
        print(f"  VRAM at rest: {vram(client)}GB")
        client.post("/api/text_hub/chat", json={"message": "one last question"})
        print(f"  after a chat message: VRAM {vram(client)}GB (VLM resident)")
        assert vram(client) == 6.05
        print("  ... no further activity; waiting for the background sweeper ...")
        start = time.monotonic()
        deadline = start + 15
        while vram(client) != 0.0 and time.monotonic() < deadline:
            time.sleep(0.3)
        waited = time.monotonic() - start
        assert vram(client) == 0.0, "the idle sweeper never unloaded the VLM"
        print(f"  IDLE UNLOAD: VLM auto-unloaded ~{waited:.1f}s after the last "
              f"message, no user action -- VRAM back to {vram(client)}GB. [OK]")

    rule("DONE -- personas, streaming recall, clear-on-switch, image guard, idle unload")
    print("  all five Task-1.2 'Done when' behaviours demonstrated in mock mode.")
    return 0


def client_turns() -> list:
    return session.get_store().get_turns("text_hub")


if __name__ == "__main__":
    raise SystemExit(main())
