"""Task 1.1 mock-mode demo: the Text Hub routing shell, end to end.

Run from the repo root:

    python scripts/demo_text_hub.py

It drives the live backend through the same `/api/text_hub/*` calls
`frontend/js/text_hub.js` makes from `frontend/pages/text_hub.html`:

1. confirms opening the product (`POST /api/products/text_hub/activate`)
   loads nothing -- the VRAM meter (Model Manager estimate) stays at 0;
2. lists the Chatbot personas (`GET /api/text_hub/personas`, no model);
3. points at the per-card demos: since Tasks 1.2 and 1.4-1.6 every card's
   submit loads the VLM, so this shell demo no longer submits them (KI-095;
   `demo_text_hub_chat.py`, `demo_translate.py`, `demo_novel.py`,
   `demo_essay.py` walk each one);
4. checks every endpoint rejects empty input with a 422;
5. confirms nothing was loaded by any of it -- the lazy-load rule.

This runs against the real FastAPI app via `TestClient` (no separate
server process, no network). In the sandbox (`EXECUTION_MODE="mock"`)
only the routing, the request contracts and the lazy-load guarantee are
demonstrated here.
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

        rule("3. Translation, Novel and Essay cards")
        print("  Each submit now loads the VLM (Tasks 1.4-1.6), so this shell demo stops")
        print("  before them (KI-095). Their walkthroughs: scripts/demo_translate.py,")
        print("  demo_novel.py and demo_essay.py.")

        rule("4. Validation -- every endpoint rejects empty required input (nothing loads)")
        for path, payload in (
            ("/api/text_hub/chat", {"message": "   "}),
            ("/api/text_hub/translate", {"text": "", "target_lang": "spanish"}),
            ("/api/text_hub/novel", {"premise": ""}),
            ("/api/text_hub/essay", {"topic": ""}),
        ):
            r = client.post(path, json=payload)
            print(f"  POST {path}  {payload}  ->  {r.status_code}")
            assert r.status_code == 422

        rule("5. Still nothing loaded after the four rejected submits")
        print_models_status(client, "after the validation checks")

    rule("DONE -- page open, personas and validation, VRAM flat throughout")
    print("  page-open lazy-load rule, the personas list and input validation: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
