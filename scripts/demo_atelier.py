"""Task 6.1 mock-mode demo: the Atelier picker + sub-module switch shell.

Run from the repo root:

    python scripts/demo_atelier.py

Walks the exact `/api/atelier/*` calls `frontend/js/atelier.js` makes from
`frontend/pages/atelier.html`, with logging turned up so the Model
Manager's UNLOAD hook line -- Task 6.1's "Done when" headline -- is
visible in the console exactly as an operator watching the real server
would see it (mirroring `scripts/demo_model_manager.py`'s
`logging.basicConfig` convention).

1. lists the six picker cards (`GET /api/atelier/modules`);
2. opens Language Teacher from the bare picker -- confirms its status
   shows nothing loaded, and the VRAM meter (Model Manager estimate)
   stays at 0;
3. simulates what a Task 6.2+ feature handler will do on submit --
   directly acquires `vlm` under Language Teacher's OWN product-scope
   (`atelier_language_teacher`) -- so the switch below has something
   real to unload;
4. switches to Wedding -- `POST /api/atelier/switch` fires the UNLOAD
   hook (always logs, here showing a REAL unload) and the SESSION-WIPE
   hook for Language Teacher, both visible before Wedding's view would
   render; confirms the Model Manager is back to baseline and Wedding's
   own status still shows nothing loaded (opening a view loads nothing);
5. switches again with NOTHING resident -- the same unload hook still
   fires and logs, just as "nothing to unload" (the state every
   sub-module is in until Task 6.2+ wires real `acquire()` calls);
6. returns to the bare picker -- the hooks fire one last time.

Runs against the real FastAPI app via `TestClient` (no separate server
process, no network). In the sandbox (`EXECUTION_MODE="mock"`) `vlm` is
the behavior-mock llama-server backend; only the engine touchpoint is
mocked -- the Model Manager's acquire/unload ordering and this task's
switch-hook bookkeeping are the real code paths under test.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import logging  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)-7s %(name)s: %(message)s",
)

from fastapi.testclient import TestClient  # noqa: E402

from backend import model_manager, resource_monitor  # noqa: E402


def rule(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def show(label: str, payload: dict) -> None:
    print(f"  {label}:")
    print("    " + json.dumps(payload, indent=2).replace("\n", "\n    "))


def main() -> int:
    # No real NVIDIA GPU in this sandbox; force the no-GPU fallback so the
    # VRAM reading is the Model Manager's estimate (deterministic here).
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001

    from backend.main import app

    manager = model_manager.get_manager()
    manager.release_all()

    rule("OFFLINE AI -- Atelier picker + sub-module switch shell (mock mode)")
    print("  Driving the exact /api/atelier/* calls frontend/js/atelier.js makes.")

    with TestClient(app) as client:
        rule("1. The picker -> GET /api/atelier/modules")
        modules = client.get("/api/atelier/modules").json()
        for m in modules:
            print(f"  {m['icon']}  {m['name']:<20} ({m['id']})")
        assert {m["id"] for m in modules} == {
            "language_teacher", "wedding", "dance_coach",
            "acting_coach", "ppt_maker", "storyforge_studio",
        }

        rule("2. Open Language Teacher from the picker -> POST /api/atelier/switch")
        switch = client.post(
            "/api/atelier/switch", json={"to_module": "language_teacher"}
        ).json()
        show("response", switch)
        status = client.get("/api/atelier/language_teacher/status").json()
        show("GET /api/atelier/language_teacher/status", status)
        vram = client.get("/api/resources").json()["vram"]
        print(f"  VRAM meter: {vram['used_gb']} / {vram['total_gb']} GB")
        assert status["loaded_models"] == [] and vram["used_gb"] == 0.0, (
            "opening a sub-module must load nothing"
        )

        rule(
            "3. Simulate a Task 6.2 feature handler's submit -- acquire ['vlm'] "
            "under 'atelier_language_teacher'"
        )
        manager.acquire("atelier_language_teacher", ["vlm"])
        status = client.get("/api/atelier/language_teacher/status").json()
        show("GET /api/atelier/language_teacher/status (now resident)", status)
        assert status["active"] is True and status["loaded_models"] == ["vlm"]

        rule(
            "4. Switch to Wedding -> POST /api/atelier/switch "
            "(watch for the unload hook's log line above this rule)"
        )
        switch = client.post(
            "/api/atelier/switch",
            json={"to_module": "wedding", "from_module": "language_teacher"},
        ).json()
        show("response", switch)
        assert switch["unloaded"] is True, "the unload hook should have freed a real load"
        wedding_status = client.get("/api/atelier/wedding/status").json()
        language_teacher_status = client.get(
            "/api/atelier/language_teacher/status"
        ).json()
        show("GET /api/atelier/wedding/status (opening it loaded nothing)", wedding_status)
        show(
            "GET /api/atelier/language_teacher/status (unloaded + wiped)",
            language_teacher_status,
        )
        assert wedding_status["loaded_models"] == []
        assert language_teacher_status["loaded_models"] == []
        assert manager.status()["active_product"] is None

        rule(
            "5. Switch again with NOTHING resident -- the same hook still fires "
            "and logs 'nothing to unload'"
        )
        switch = client.post(
            "/api/atelier/switch",
            json={"to_module": "dance_coach", "from_module": "wedding"},
        ).json()
        show("response", switch)
        assert switch["unloaded"] is False

        rule("6. Back to the bare picker -> POST /api/atelier/switch {to_module: null}")
        switch = client.post(
            "/api/atelier/switch", json={"from_module": "dance_coach"}
        ).json()
        show("response", switch)

        rule("7. VRAM flat throughout -- final check")
        final = client.get("/api/resources").json()["vram"]
        models_status = client.get("/api/models/status").json()
        show("GET /api/models/status", models_status)
        print(f"  VRAM meter: {final['used_gb']} / {final['total_gb']} GB")
        assert final["used_gb"] == 0.0
        assert models_status == {
            "active_product": None,
            "loaded_models": [],
            "estimated_vram_gb": 0.0,
        }

    rule(
        "DONE -- picker + six sub-modules render nothing, switching fires the "
        "unload + session-wipe hooks (log lines above), VRAM back to baseline"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
