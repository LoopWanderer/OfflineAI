"""Task 2.1 acceptance script: round-trip a trivial workflow through ComfyUI.

Run from the repo root:

    python scripts/test_comfy_driver.py [--slow] [--workflow PATH]

What it does, in order:

1. prints the execution mode + the resource snapshot (VRAM/RAM);
2. lazy-loads the image engine through the Model Manager
   (`acquire("image_studio", ["image_primary"])`) -- in REAL mode this starts
   the `engines/comfyui/` portable headless and waits for `/system_stats`;
3. runs the trivial bundled workflow (`backend/products/image_studio/
   workflows/trivial.json` -- EmptyImage -> SaveImage, no model weights) and
   prints the streamed PROGRESS EVENTS + the saved result image path(s);
4. prints the resource snapshot again;
5. demonstrates the OOM path: a typed `ComfyOutOfMemoryError` is raised and
   the documented fallback hook retries with a lighter variant;
6. releases everything via the Model Manager (Release VRAM -> ComfyUI `/free`
   + full stop) and prints the final snapshot.

Sandbox (`EXECUTION_MODE="mock"`): no GPU, no ComfyUI, no weights. The mock
client validates the workflow, simulates progress, and returns a Pillow
placeholder PNG; the OOM/fallback path runs for real via a sentinel node. On
the dev GPU machine set `OFFLINE_AI_EXECUTION_MODE=real` (and/or flip
`COMPONENT_MODE["comfy"]`) and paste the output back -- rows DV-071..DV-076 in
`docs/DEFERRED_VERIFICATION.md`. The trivial workflow deliberately loads NO
model weights, so it round-trips on any ComfyUI; the real VRAM drop on `/free`
is proven with a weighted Flux recipe (Task 2.3) per the ledger.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow `python scripts/test_comfy_driver.py` from the repo root without install.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import comfy_driver, config, model_manager, resource_monitor  # noqa: E402

PRODUCT_ID = "image_studio"
TRIVIAL_WORKFLOW = (
    config.PRODUCTS_DIR / "image_studio" / "workflows" / "trivial.json"
)


def print_resources(label: str) -> None:
    res = resource_monitor.get_resources()
    print(
        f"[resources] {label}: "
        f"VRAM {res['vram']['used_gb']:.2f}/{res['vram']['total_gb']:.2f}GB, "
        f"RAM {res['ram']['used_gb']:.2f}/{res['ram']['total_gb']:.2f}GB"
    )


def on_progress(event: comfy_driver.ProgressEvent) -> None:
    if event.type == "progress":
        pct = f"{(event.fraction or 0) * 100:5.1f}%"
        print(f"    [progress] {pct} (step {event.value}/{event.max}, node {event.node})")
    elif event.type == "executing":
        print(f"    [executing] node {event.node}")
    elif event.type == "executed":
        print(f"    [executed] node {event.node}")
    else:
        print(f"    [{event.type}]")


def run_trivial(workflow_path: Path) -> None:
    print(f"\n=== TRIVIAL WORKFLOW ROUND-TRIP ({workflow_path.name}) ===")
    images = comfy_driver.run_workflow(
        workflow_path,
        {
            "title:Canvas": {"width": 384, "height": 256, "color": 2263842},
            "title:Save": {"filename_prefix": "offline_ai_comfy_test"},
        },
        on_progress=on_progress,
    )
    for image in images:
        print(f"  -> result image: {image.path}  size={image.size}")
    if not images:
        raise SystemExit("FAIL: the workflow produced no images")


def demo_oom_and_fallback() -> None:
    print("\n=== OOM -> TYPED EXCEPTION + FALLBACK HOOK ===")
    if config.component_mode("comfy") != "mock":
        print(
            "  [real mode] Forcing a genuine CUDA OOM needs a heavy weighted "
            "workflow that busts 16GB -- deferred to Phase 8 "
            "(docs/DEFERRED_VERIFICATION.md DV-075). The typed exception + "
            "fallback wiring is exercised in mock mode + pytest."
        )
        return

    # A heavy workflow carrying the mock OOM sentinel node (the mock raises a
    # real ComfyOutOfMemoryError; ComfyUI would reject this node, so it is
    # mock-only). The lighter fallback is the trivial recipe.
    heavy = {
        "1": {"class_type": "KSampler", "inputs": {"seed": 1, "steps": 8},
              "_meta": {"title": "Sampler"}},
        "2": {"class_type": comfy_driver.MOCK_OOM_SENTINEL, "inputs": {},
              "_meta": {"title": comfy_driver.MOCK_OOM_TITLE}},
        "3": {"class_type": "SaveImage",
              "inputs": {"filename_prefix": "heavy", "images": ["1", 0]}},
    }

    try:
        comfy_driver.run_workflow(heavy, workflow_name="heavy_reference_1024px")
    except comfy_driver.ComfyOutOfMemoryError as exc:
        print(f"  typed exception raised: {type(exc).__name__}")
        print(f"    node={exc.node_id} ({exc.node_type}), exc_type={exc.exception_type}")

    # In real usage `primary` and `fallback` are two format variants of the
    # SAME recipe (same node titles), so shared params fit both. Here the two
    # fixtures differ structurally, so the demo passes no params.
    downgrades: list = []
    images, variant = comfy_driver.run_workflow_with_fallback(
        heavy,
        TRIVIAL_WORKFLOW,
        on_downgrade=lambda e: downgrades.append(e),
        workflow_name="heavy_reference_1024px",
    )
    print(
        f"  fallback: primary OOM'd -> ran lighter variant "
        f"('{variant}'), {len(images)} image(s); on_downgrade hook fired: "
        f"{len(downgrades) == 1}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--workflow", type=Path, default=TRIVIAL_WORKFLOW,
        help="workflow JSON to run (default: the bundled trivial.json)",
    )
    parser.add_argument(
        "--slow", action="store_true",
        help="mock mode: pause between simulated steps so progress is visible",
    )
    args = parser.parse_args()

    if args.slow:
        config.COMFY_MOCK_STEP_DELAY_S = 0.15

    print(
        f"EXECUTION_MODE={config.EXECUTION_MODE}, "
        f"component_mode('comfy')={config.component_mode('comfy')}"
    )
    print(f"ComfyUI base URL: {config.COMFY_BASE_URL}")
    print_resources("baseline (before load)")

    # Lazy-load the image engine the way every feature handler does: through
    # the Model Manager. In real mode acquire() starts the ComfyUI portable
    # (ComfyUIManager.load -> start, readiness awaited inside).
    manager = model_manager.get_manager()
    status = manager.acquire(PRODUCT_ID, ["image_primary"])
    print(f"[model manager] after acquire: {status}")
    print_resources("image engine loaded")

    run_trivial(args.workflow)
    print_resources("after workflow (must stay < 16GB on the GPU box)")

    demo_oom_and_fallback()

    # Release: ComfyUI /free (unload models + soft cache clear) + full stop of
    # the process on shutdown. On the GPU machine, VRAM returns to baseline
    # after a weighted workflow (DV-073).
    manager.release_all()
    comfy_driver.shutdown()
    print(f"\n[model manager] after release_all: {manager.status()}")
    print_resources("after release_all (must be back at baseline)")
    print("\nOK: ComfyUI driver round-trip complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
