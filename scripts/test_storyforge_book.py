"""Phase-8 manual test: a whole **Storyforge book through the app** -- the VLM
writes the story (`POST /story`), then `POST /illustrate` draws every page in
one or more styles (DV-223, DV-225, DV-226).

Run from the repo root:

    python scripts/test_storyforge_book.py --out /tmp/book            # mock
    OFFLINE_AI_COMPONENT_MODES=comfy=real,vlm=real \\
        python scripts/test_storyforge_book.py --styles pixar_3d anime --timeout 3600 --out /tmp/book

It goes through the real endpoints in-process (FastAPI TestClient), like the
other smoke scripts: the author job (the VLM, `config.STORYFORGE_VLM_KEY`), then
one full illustrate batch per style. A full batch resets the character
reference, so each style sets its own from its first character page (fp8) and
stacks the IP-Adapter on it for the later pages (Q5_K_S).

Options:

    --premise TEXT / --pages N / --age N / --mood TEXT / --format ID
                         the story request (default: the DV-223 fox premise, 8
                         pages, childbook, age 6, adventurous)
    --story PATH         skip the VLM: import this story JSON (`POST /import`)
                         instead, e.g. one saved by an earlier run
    --styles ID [...]    the styles to illustrate the book in, one batch each
                         (default: pixar_3d anime)
    --timeout S          seconds to wait for each job (default 3600; also raises
                         the driver's per-prompt limit, config.COMFY_EXECUTION_TIMEOUT_S)
    --out DIR            save story.json and every page as <style>/page_NN.png,
                         plus each batch's job meta
    --verbose            the backend's INFO log lines with timestamps

It prints whether the story validates (`validate_story`), the characters and
each page's base, IP-Adapter, seed and time, and fails on a failed job, an
invalid story, or a page count that does not match the story. Whether the
character stays the same is for your eyes: open the pages side by side.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import config, model_manager, resource_monitor  # noqa: E402
from backend.products.atelier.storyforge_studio import jobs  # noqa: E402
from backend.products.atelier.storyforge_studio import story as st  # noqa: E402

API = "/api/atelier/storyforge_studio"
PRODUCT_ID = config.STORYFORGE_PRODUCT_ID
DEFAULT_PREMISE = "a small fox who wants to see the ocean"
DEFAULT_STYLES = ("pixar_3d", "anime")
DEFAULT_TIMEOUT_S = 3600.0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--premise", default=DEFAULT_PREMISE)
    parser.add_argument("--pages", type=int, default=8)
    parser.add_argument("--age", type=int, default=6)
    parser.add_argument("--mood", default="adventurous")
    parser.add_argument("--format", default="childbook")
    parser.add_argument("--story", type=Path, default=None, metavar="PATH",
                        help="import this story JSON instead of asking the VLM")
    parser.add_argument("--styles", nargs="+", default=list(DEFAULT_STYLES),
                        choices=sorted(config.STORYFORGE_STYLES), metavar="ID")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, metavar="S")
    parser.add_argument("--out", type=Path, default=None, metavar="DIR")
    parser.add_argument("--verbose", action="store_true")
    return parser


def wait(client, job_id: str, timeout: float) -> dict:
    """Wait for a Storyforge job and return its public state."""
    jobs.join(job_id, timeout=timeout)
    return client.get(f"{API}/job/{job_id}").json()


def save_page(out: Path, style: str, page: dict) -> Path:
    folder = out / style
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"page_{int(page['page_index']) + 1:02d}.png"
    path.write_bytes(base64.b64decode(page["data_url"].split(",", 1)[1]))
    return path


def describe_story(story: dict) -> None:
    errors = st.validate_story(story)
    print(f"story '{story.get('title')}' id={story.get('id')}: {len(story.get('pages', []))} "
          f"page(s); validate_story -> {errors or 'OK'}", flush=True)
    for ch in story.get("characters") or []:
        print(f"  character {ch.get('id')!r} ({ch.get('name')}): "
              f"{ch.get('canonical_description')!r}", flush=True)
    for page in story.get("pages") or []:
        print(f"  page {int(page.get('index', 0)) + 1}: {page.get('text')!r}", flush=True)
        print(f"     scene: {page.get('scene')!r} characters={page.get('character_ids')}",
              flush=True)


def get_story(client, args: argparse.Namespace) -> "tuple[int, Optional[dict]]":
    """(rc, story): author it with the VLM, or import `--story`."""
    if args.story is not None:
        response = client.post(f"{API}/import",
                               json={"story": json.loads(args.story.read_text())})
        if response.status_code != 200:
            print(f"FAIL import: HTTP {response.status_code} {response.text[:300]}")
            return 1, None
        story_id = response.json()["summary"]["id"]
        return 0, client.get(f"{API}/story/{story_id}").json()["story"]
    t0 = time.time()
    response = client.post(f"{API}/story", json={
        "premise": args.premise, "page_count": args.pages, "audience_age": args.age,
        "mood": args.mood, "format": args.format})
    if response.status_code != 200:
        print(f"FAIL /story: HTTP {response.status_code} {response.text[:300]}")
        return 1, None
    final = wait(client, response.json()["id"], args.timeout)
    print(f"author job {final['id']}: status={final['status']} error={final.get('error')!r} "
          f"{time.time() - t0:.0f}s end {time.time():.0f} meta={final.get('meta')}", flush=True)
    if final["status"] != "complete":
        return 1, None
    return 0, final["result"]["story"]


def illustrate(client, args: argparse.Namespace, story: dict, style: str) -> int:
    t0 = time.time()
    print(f"=== illustrate style={style} start {t0:.0f}", flush=True)
    response = client.post(f"{API}/illustrate", json={"story_id": story["id"], "style": style})
    if response.status_code != 200:
        print(f"FAIL /illustrate {style}: HTTP {response.status_code} {response.text[:300]}")
        return 1
    final = wait(client, response.json()["id"], args.timeout)
    print(f"=== illustrate {style}: status={final['status']} error={final.get('error')!r} "
          f"{time.time() - t0:.0f}s end {time.time():.0f} phase={final.get('phase')!r}",
          flush=True)
    if final["status"] != "complete":
        return 1
    pages = final["result"]["images"]
    for page in pages:
        line = (f"  {style} page {int(page['page_index']) + 1}: base={page.get('base')} "
                f"({page.get('base_key')}) ip_adapter={page.get('ip_adapter')} "
                f"seed={page.get('seed')}")
        if args.out is not None:
            line += f" -> {save_page(args.out, style, page)}"
        print(line, flush=True)
    meta = final.get("meta") or {}
    print(f"  meta: {meta}", flush=True)
    if args.out is not None:
        (args.out / style).mkdir(parents=True, exist_ok=True)
        (args.out / style / "meta.json").write_text(json.dumps(
            {"meta": meta, "reference": final["result"].get("reference"),
             "pages": [{k: v for k, v in p.items() if k != "data_url"} for p in pages]},
            indent=2, default=str))
    expected = len(story.get("pages") or [])
    if len(pages) != expected:
        print(f"FAIL {style}: {len(pages)} page(s) drawn, the story has {expected}")
        return 1
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpcore", "websockets", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
    saved_timeout = config.COMFY_EXECUTION_TIMEOUT_S
    if args.timeout > config.COMFY_EXECUTION_TIMEOUT_S:
        config.COMFY_EXECUTION_TIMEOUT_S = args.timeout
    print(f"comfy={config.component_mode('comfy')} vlm={config.component_mode('vlm')} "
          f"styles={args.styles} timeout={args.timeout:.0f}s", flush=True)
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001
    from fastapi.testclient import TestClient
    from backend.main import app

    manager = model_manager.get_manager()
    manager.release_all()
    rc = 0
    try:
        with TestClient(app) as client:
            client.post(f"/api/products/{PRODUCT_ID}/activate")
            rc, story = get_story(client, args)
            if story is not None:
                describe_story(story)
                if args.out is not None:
                    (args.out / "story.json").write_text(json.dumps(story, indent=2))
                if st.validate_story(story):
                    rc = 1
                for style in args.styles:
                    rc = illustrate(client, args, story, style) or rc
            client.post("/api/session/wipe", json={"product_id": PRODUCT_ID})
    finally:
        config.COMFY_EXECUTION_TIMEOUT_S = saved_timeout
        manager.release_all()
    print("OK" if rc == 0 else "FAILED", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
