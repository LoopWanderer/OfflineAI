"""Task 1.1 mock-mode demo: the Text Hub routing shell, end to end.

Run from the repo root:

    python scripts/demo_text_hub.py

It drives the live backend through the same `/api/text_hub/*` calls
`frontend/js/text_hub.js` makes from `frontend/pages/text_hub.html`, and
prints what each of the four cards' views would render:

1. confirms opening the product (`POST /api/products/text_hub/activate`)
   loads nothing -- the VRAM meter (Model Manager estimate) stays at 0;
2. lists the Chatbot personas and submits the three service stubs
   (translate / novel / essay) and prints the stub response each view
   would show. The Chatbot card is now the Task 1.2 STREAMED chatbot
   (`POST /api/text_hub/chat` lazy-loads the VLM and streams tokens), so
   it is demonstrated separately in `scripts/demo_text_hub_chat.py` and
   only its no-model surface (`GET /api/text_hub/personas`) is shown here;
3. confirms that opening the page + listing personas + submitting the
   three service stubs STILL loaded nothing -- proving the lazy-load rule
   holds for everything except an actual chat message (translate / novel /
   essay remain pure routing stubs; their real logic is Tasks 1.4-1.6).

This runs against the real FastAPI app via `TestClient` (no separate
server process, no network). In the sandbox (`EXECUTION_MODE="mock"`)
every response is a deterministic placeholder; only the routing, the
request/response contracts, and the lazy-load guarantee are being
demonstrated here -- real generation lands in Tasks 1.2/1.4/1.5/1.6.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from backend import model_manager, resource_monitor  # noqa: E402


def rule(title: str) -> None:
    print(f"\n{'=' * 68}\n{title}\n{'=' * 68}")


def print_models_status(client: TestClient, label: str) -> None:
    status = client.get("/api/models/status").json()
    vram = client.get("/api/resources").json()["vram"]
    print(f"  {label}: models/status={status}  vram.used_gb={vram['used_gb']}")
    assert status == {
        "active_product": None,
        "loaded_models": [],
        "estimated_vram_gb": 0.0,
    }, "the lazy-load rule was violated -- something got loaded"
    assert vram["used_gb"] == 0.0


def main() -> int:
    # No real NVIDIA GPU in this sandbox; force the no-GPU fallback so the
    # VRAM reading is the Model Manager's estimate (deterministic here).
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001

    from backend.main import app

    manager = model_manager.get_manager()
    manager.release_all()

    rule("OFFLINE AI -- Text Hub routing shell (mock mode)")
    print("  Driving the exact /api/text_hub/* calls frontend/js/text_hub.js makes.")

    with TestClient(app) as client:
        rule("1. Open the product -> POST /api/products/text_hub/activate")
        activate = client.post("/api/products/text_hub/activate").json()
        print(f"  {activate}")
        print_models_status(client, "after opening the page")

        rule("2. Chatbot card -> GET /api/text_hub/personas (the selector chips)")
        persona_list = client.get("/api/text_hub/personas").json()
        print(f"  {len(persona_list)} personas: "
              + ", ".join(p["label"] for p in persona_list))
        print("  NOTE: POST /api/text_hub/chat is now the Task 1.2 STREAMED chatbot --")
        print("  it lazy-loads the VLM and streams tokens over SSE, so it is NOT")
        print("  exercised in this routing-shell demo (that would load a model).")
        print("  See scripts/demo_text_hub_chat.py for the full chatbot walkthrough")
        print("  (multi-turn recall, clear-on-switch, image guard, idle unload).")
        print_models_status(client, "after listing personas (still nothing loaded)")

        rule("3. Translation card -> POST /api/text_hub/translate")
        translate = client.post(
            "/api/text_hub/translate",
            json={
                "text": "The quick brown fox jumps over the lazy dog.",
                "source_lang": "english",
                "target_lang": "spanish",
                "register": "formal",
            },
        ).json()
        print(f"  request : english -> spanish, register=formal")
        print(f"  response: {translate}")

        rule("4. Novel Writer card -> POST /api/text_hub/novel")
        novel = client.post(
            "/api/text_hub/novel",
            json={
                "premise": "A lighthouse keeper discovers a message in a bottle "
                "that predicts the future.",
                "genre": "magical realism",
                "target_chapters": 5,
                "words_per_chapter": 1500,
            },
        ).json()
        print(f"  request : premise='A lighthouse keeper discovers...' genre='magical realism'")
        print(f"  response: {novel}")

        rule("5. Essay Writer card -> POST /api/text_hub/essay")
        essay = client.post(
            "/api/text_hub/essay",
            json={
                "topic": "The economics of remote work",
                "essay_type": "argumentative",
                "target_words": 1200,
            },
        ).json()
        print(f"  request : topic='The economics of remote work', type=argumentative")
        print(f"  response: {essay}")

        rule("6. Validation -- every endpoint rejects empty required input")
        for path, payload in (
            ("/api/text_hub/chat", {"message": "   "}),
            ("/api/text_hub/translate", {"text": "", "target_lang": "spanish"}),
            ("/api/text_hub/novel", {"premise": ""}),
            ("/api/text_hub/essay", {"topic": ""}),
        ):
            r = client.post(path, json=payload)
            print(f"  POST {path}  {payload}  ->  {r.status_code}")
            assert r.status_code == 422

        rule("7. Still nothing loaded after every card was used")
        print_models_status(client, "after submitting all four forms")

    rule("DONE -- four working views, VRAM flat throughout, stubs all responded")
    print(
        "  page-open lazy-load rule, all four stub endpoints, and input "
        "validation: OK"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
