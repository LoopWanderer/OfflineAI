"""Mock-mode demo for Task 0.5 -- lazy-load + idle-unload policy.

Run from the repo root:

    python scripts/demo_idle_policy.py

Walks the exact "Done when" manual check with SHORTENED idle windows
(service 4s, chatbot 6s, sweep every 1s) against the real ModelManager +
IdlePolicy + background sweeper (only the engine touchpoints are mocks,
per dev_phases/01_SANDBOX_WORKFLOW.md):

  1. opening a product loads NOTHING -- the estimated-VRAM "meter" stays
     flat at 0.00GB;
  2. a fake service submission lazy-loads inside the feature handler
     (meter rises), a follow-up submission keeps the models resident
     (services are iterative -- no unload after a result);
  3. with no further submissions the background sweeper auto-unloads
     after the idle window (meter back to 0.00GB);
  4. chatbot-style: leaving the product does NOT unload; the idle window
     does;
  5. service-style: leaving the product unloads IMMEDIATELY.

To watch the same thing through the real HTTP API + browser meter, run
the server with shortened windows and drive the stand-in feature handler:

    OFFLINE_AI_SERVICE_IDLE_UNLOAD_S=20 OFFLINE_AI_IDLE_SWEEP_INTERVAL_S=2 \
        uvicorn backend.main:app
    # open a product page: VRAM bar stays flat
    curl -X POST localhost:8000/api/dev/submit \
         -H 'Content-Type: application/json' \
         -d '{"product_id": "image_studio", "style": "service", "model_keys": ["image_control"]}'
    # VRAM bar rises; ~20s after the last submission it drops on its own
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)-7s %(name)s: %(message)s",
)

from backend.idle_policy import (  # noqa: E402  (after logging setup)
    STYLE_CHATBOT,
    STYLE_SERVICE,
    IdlePolicy,
    run_sweeper,
)
from backend.model_manager import get_manager  # noqa: E402

SERVICE_IDLE_S = 4.0   # shortened from 300s
CHATBOT_IDLE_S = 6.0   # shortened from 600s
SWEEP_EVERY_S = 1.0    # shortened from 30s


def show(label: str, status: dict) -> None:
    print(f"\n=== {label} ===")
    print(json.dumps(status, indent=2))
    print()


async def wait_until_unloaded(manager, timeout_s: float) -> float:
    """Poll until the sweeper empties the manager; return seconds waited."""
    start = time.monotonic()
    while manager.status()["loaded_models"]:
        if time.monotonic() - start > timeout_s:
            raise TimeoutError("sweeper never unloaded the models")
        await asyncio.sleep(0.2)
    return time.monotonic() - start


async def main() -> None:
    manager = get_manager()
    policy = IdlePolicy(
        manager=manager,
        chatbot_idle_s=CHATBOT_IDLE_S,
        service_idle_s=SERVICE_IDLE_S,
    )
    sweeper = asyncio.create_task(run_sweeper(policy, interval_s=SWEEP_EVERY_S))
    try:
        show("baseline (nothing loaded)", manager.status())

        print(">>> 1. opening Image Studio (what /activate does) -- must "
              "load NOTHING\n")
        policy.touch("image_studio")
        show("after opening the product -- VRAM flat", manager.status())
        assert manager.status()["estimated_vram_gb"] == 0.0

        print(">>> 2. fake service submission -- the feature handler "
              "lazy-loads\n")
        policy.register_feature("image_studio", "virtual_staging", STYLE_SERVICE)
        policy.touch("image_studio", feature="virtual_staging")
        show("after submission #1 -- meter rises",
             manager.acquire("image_studio", ["image_control"]))

        await asyncio.sleep(2)
        print(">>> submission #2 two seconds later -- iterative service: "
              "models stay resident, window restarts\n")
        policy.touch("image_studio", feature="virtual_staging")
        show("after submission #2 (no unload after a result)",
             manager.status())
        print("idle tracking:", json.dumps(policy.snapshot()))

        print(f"\n>>> 3. no further submissions -- waiting for the "
              f"{SERVICE_IDLE_S:.0f}s (shortened) service idle window ...\n")
        waited = await wait_until_unloaded(manager, timeout_s=15)
        show(f"auto-unloaded by the sweeper after ~{waited:.1f}s idle",
             manager.status())
        assert manager.status()["estimated_vram_gb"] == 0.0

        print(">>> 4. chatbot-style: first chat message lazy-loads the "
              "VLM ...\n")
        policy.register_feature("text_hub", "chat", STYLE_CHATBOT)
        policy.touch("text_hub", feature="chat")
        show("after the first chat message", manager.acquire("text_hub", ["vlm"]))
        print(">>> ... leaving Text Hub (session wipe) -- chatbot-style "
              "does NOT unload on exit\n")
        policy.product_left("text_hub")
        show("after leaving -- still resident", manager.status())
        assert manager.status()["loaded_models"] == ["vlm"]
        print(f">>> ... but the {CHATBOT_IDLE_S:.0f}s (shortened) chatbot "
              f"idle window still applies ...\n")
        waited = await wait_until_unloaded(manager, timeout_s=15)
        show(f"auto-unloaded by the sweeper after ~{waited:.1f}s idle",
             manager.status())

        print(">>> 5. service-style again, then LEAVING the product -- "
              "unloads immediately, no waiting\n")
        policy.touch("image_studio", feature="virtual_staging")
        manager.acquire("image_studio", ["image_control"])
        policy.product_left("image_studio")
        show("right after leaving -- already unloaded", manager.status())
        assert manager.status()["estimated_vram_gb"] == 0.0

        print("demo complete: lazy-load, iterative-service residency, both "
              "idle windows, and leave-unload all verified in mock mode.")
    finally:
        sweeper.cancel()
        try:
            await sweeper
        except asyncio.CancelledError:
            pass


if __name__ == "__main__":
    asyncio.run(main())
