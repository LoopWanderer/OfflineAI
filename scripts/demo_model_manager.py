"""Mock-mode demo for Task 0.4 -- Model Manager core.

Run from the repo root:

    python scripts/demo_model_manager.py

Walks the Model Manager through the exact scenario in the task's "Done
when": acquire product A (Text Hub / the VLM), then acquire product B
(Image Studio / Flux) -- the log lines prove A is unloaded BEFORE B
loads (one-product-at-a-time) -- then Release VRAM (release_all), with
the estimated-VRAM "meter" printed after every step. Everything runs in
EXECUTION_MODE="mock" (dev_phases/01_SANDBOX_WORKFLOW.md): the manager's
ordering/locking/bookkeeping is the real code path; only the engine
touchpoints (llama-server, ComfyUI, torch) are mocks.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)-7s %(name)s: %(message)s",
)

from backend.model_manager import get_manager  # noqa: E402  (after logging setup)


def show(label: str, status: dict) -> None:
    print(f"\n=== {label} ===")
    print(json.dumps(status, indent=2))
    print()


def main() -> None:
    manager = get_manager()
    show("baseline (nothing loaded)", manager.status())

    print(">>> acquire('text_hub', ['vlm'])  -- product A's first message\n")
    show("after product A", manager.acquire("text_hub", ["vlm"]))

    print(">>> acquire('text_hub', ['vlm'])  -- again: idempotent, no reloads\n")
    show("after idempotent re-acquire", manager.acquire("text_hub", ["vlm"]))

    print(">>> acquire('image_studio', ['image_primary'])"
          "  -- product B (ComfyUI-served): watch A unload FIRST\n")
    show(
        "after product B (A fully unloaded first)",
        manager.acquire("image_studio", ["image_primary"]),
    )

    print(">>> acquire('image_studio', ['image_primary', 'image_upscale'])"
          "  -- same product, a second model: only the missing model loads\n")
    show(
        "after adding a model within product B",
        manager.acquire("image_studio", ["image_primary", "image_upscale"]),
    )

    print(">>> release_all()  -- the dashboard Release VRAM button\n")
    manager.release_all()
    show("after Release VRAM (back to baseline)", manager.status())


if __name__ == "__main__":
    main()
