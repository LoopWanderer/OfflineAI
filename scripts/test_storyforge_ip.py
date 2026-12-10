"""Phase-8 manual test: Storyforge **cross-page character consistency** through
the IP-Adapter (Task 6.4; ledger rows DV-223..).

Run from the repo root:

    python scripts/test_storyforge_ip.py                         # pixar_3d, current settings
    python scripts/test_storyforge_ip.py --style anime --out /tmp/sf
    python scripts/test_storyforge_ip.py \\
        --ip-adapter flux-ip-adapter.safetensors flux-ip-adapter-v2.safetensors \\
        --ip-weight 1.0 0.85 0.75 0.6 --out /tmp/sf_v1_v2

A one-character book in miniature, driven through `illustrate.illustrate_story`
exactly as the Storyforge job runs it: page 1 renders the character on the fp8
base with no IP-Adapter and becomes the **character reference**; every later
page stacks the IP-Adapter on that reference and drops to GGUF Q5_K_S. The pages
use the story's fixed per-character seed, so a sweep differs only in the
IP-Adapter.

Options:

    --style ID           one of config.STORYFORGE_STYLES (default pixar_3d)
    --character TEXT     the canonical character description put in every page
    --scene TEXT [...]   the later pages' scenes (default: two)
    --reference PATH     use this image as the character reference instead of
                         rendering page 1
    --ip-adapter FILE [...]  IP-Adapter checkpoint(s) for the later pages
                         (default: config.STORYFORGE_IP_ADAPTER)
    --ip-weight W [...]  IP-Adapter strength(s); the later pages render once per
                         checkpoint x value, back to back on the loaded Q5_K_S
                         base (default: config.STORYFORGE_IP_ADAPTER_WEIGHT)
    --out DIR            save page 1 and every later page there
    --verbose            the backend's INFO log lines with timestamps

The settings are applied by setting the config values in this process (the
page plan reads them per page), the same values the OFFLINE_AI_STORYFORGE_*
environment variables set at import.

Mock mode (no GPU): the images are Pillow placeholders. On the GPU machine set
`OFFLINE_AI_COMPONENT_MODES=comfy=real` and look at the saved pages: the
character should stay the same across pages.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import comfy_driver, config, model_manager, resource_monitor  # noqa: E402
from backend.products.atelier.storyforge_studio import illustrate  # noqa: E402

DEFAULT_CHARACTER = (
    "Pip, a small red fox with a white-tipped bushy tail and big amber eyes, "
    "wearing a blue knitted scarf"
)
DEFAULT_SCENES = (
    "reading a picture book under a big oak tree at night, lantern light",
    "sailing a small wooden boat on a calm lake at sunrise",
)
FIRST_SCENE = "standing in a sunny meadow full of flowers, waving hello"
CHARACTER_ID = "pip"


def build_story(character: str, scenes: Sequence[str]) -> dict:
    """A minimal story dict in the shape `illustrate_story` reads: page 0 is the
    establishing character page, pages 1..N the given scenes; every page carries
    the canonical character description (as story.compose_page_prompt does)."""
    pages = [{"index": 0, "text": "", "character_ids": [CHARACTER_ID],
              "illustration_prompt": f"{character}, {FIRST_SCENE}"}]
    for i, scene in enumerate(scenes, start=1):
        pages.append({"index": i, "text": "", "character_ids": [CHARACTER_ID],
                      "illustration_prompt": f"{character}, {scene}"})
    return {"id": "ip-consistency-test", "title": "IP-Adapter consistency test",
            "pages": pages}


def weight_tag(weight: Optional[float]) -> str:
    return "default" if weight is None else f"{weight:g}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--style", default="pixar_3d", choices=sorted(config.STORYFORGE_STYLES))
    parser.add_argument("--character", default=DEFAULT_CHARACTER)
    parser.add_argument("--scene", nargs="+", default=list(DEFAULT_SCENES), metavar="TEXT")
    parser.add_argument("--reference", type=Path, default=None, metavar="PATH")
    parser.add_argument("--ip-adapter", nargs="+", default=None, metavar="FILE")
    parser.add_argument("--ip-weight", type=float, nargs="+", default=None, metavar="W")
    parser.add_argument("--out", type=Path, default=None, metavar="DIR")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.verbose:
        logging.basicConfig(level=logging.INFO,
                            format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = args.out
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="sf_ip_"))
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001
    manager = model_manager.get_manager()
    manager.release_all()

    story = build_story(args.character, args.scene)
    later = [p["index"] for p in story["pages"][1:]]
    weights: List[Optional[float]] = list(args.ip_weight) if args.ip_weight else [None]
    adapters: List[Optional[str]] = list(args.ip_adapter) if args.ip_adapter else [None]
    defaults = (config.STORYFORGE_IP_ADAPTER, config.STORYFORGE_IP_ADAPTER_WEIGHT)
    print(f"component_mode('comfy')={config.component_mode('comfy')}, style={args.style}, "
          f"IP-Adapter={args.ip_adapter or config.STORYFORGE_IP_ADAPTER}, strengths="
          f"{[weight_tag(w) for w in weights]} (default {defaults[1]:g})")
    try:
        reference = args.reference
        if reference is None:
            first = illustrate.illustrate_story(story, style_id=args.style, save_dir=work / "p1",
                                                manager=manager, only_indices=[0], release=False)
            reference = Path(first[0]["_image_path"])
            print(f"page 1: base={first[0]['base']} ip_adapter={first[0]['ip_adapter']} "
                  f"seed={first[0]['seed']}")
            if out is not None:
                shutil.copyfile(reference, out / f"page1_{args.style}.png")
        for n, (adapter, weight) in enumerate((a, w) for a in adapters for w in weights):
            if adapter is not None:
                config.STORYFORGE_IP_ADAPTER = adapter
            if weight is not None:
                config.STORYFORGE_IP_ADAPTER_WEIGHT = weight
            results = illustrate.illustrate_story(
                story, style_id=args.style, reference_image_path=reference,
                save_dir=work / f"run{n}", manager=manager,
                only_indices=later, release=False)
            for r in results:
                print(f"page {r['page_index'] + 1}: {Path(config.STORYFORGE_IP_ADAPTER).stem} "
                      f"strength {weight_tag(weight)} "
                      f"base={r['base']} ip_adapter={r['ip_adapter']} seed={r['seed']}")
                if out is not None and r.get("_image_path"):
                    stem = Path(config.STORYFORGE_IP_ADAPTER).stem
                    shutil.copyfile(r["_image_path"], out / (
                        f"page{r['page_index'] + 1}_{args.style}_{stem}_ip{weight_tag(weight)}.png"))
    finally:
        config.STORYFORGE_IP_ADAPTER, config.STORYFORGE_IP_ADAPTER_WEIGHT = defaults
        illustrate.release_engines(manager=manager)
        manager.release_all()
        comfy_driver.shutdown()
        shutil.rmtree(work, ignore_errors=True)
    print("\nOK: Storyforge IP-Adapter pages rendered.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
