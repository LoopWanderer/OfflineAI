"""Real-hardware smoke test: Image Studio **Face swap** (ReActor) and the
**child-face** novelty (PuLID-Flux on Flux GGUF Q5_K_S) -- Task 2.9, through the
real endpoints. The real-mode twin of `scripts/demo_faceswap_childface.py`
(which only works in mock mode: crude Pillow portraits, 120 s timeouts and a
mock out-of-memory step).

Run from the repo root with `OFFLINE_AI_COMPONENT_MODES=comfy=real`:

    python scripts/test_faceswap.py swap            --source FACE --target PHOTO
    python scripts/test_faceswap.py swap-norestore  --source FACE --target PHOTO
    python scripts/test_faceswap.py after-generate  --source FACE --target PHOTO
    python scripts/test_faceswap.py childface       --parent-a A --parent-b B [--ages 2 8 15]
    python scripts/test_faceswap.py all ...         # after-generate, swap-norestore, childface

Several cases can be named at once; they run in that order in one process.

- `swap` / `swap-norestore`: `POST /api/image_studio/faceswap` with the GFPGAN
  restore pass on / off (DV-117, DV-119). Asserts only the base-independent
  `image_faceswap` tool is resident: no Flux base (DV-118).
- `after-generate`: a Generate T2I first (loads the ~11 GB fp8 base), then a
  swap with restore on: the fp8 base must be unloaded before the swap runs
  (DV-118; read `--verbose` for the order).
- `childface`: `POST /api/image_studio/childface`, once per `--ages` value, back
  to back on the loaded Q5_K_S base (DV-120..DV-122). Asserts only
  `image_control` is resident; `--expect-q4km` fails a run that did not end on
  the Q4_K_M out-of-memory fallback.

Options:

    --source P / --target P        the face to swap from / the photo to swap it onto
    --parent-a P / --parent-b P    the child-face parents
                                   (each defaults to a crude Pillow portrait)
    --ages N [N ...]               child-face ages (default 2 8 15)
    --size PX                      child-face edge (default config, 1024)
    --seed N                       the child-face sampler seed (the API has no seed
                                   field, so this pins the service's random edit seed
                                   in this process) and the after-generate render's
    --timeout S                    seconds to wait for each job (default 1800); also
                                   raises the driver's per-prompt limit
                                   (COMFY_EXECUTION_TIMEOUT_S), in this process only
    --expect-q4km                  childface: fail unless it ended on Q4_K_M
    --out DIR                      save every result, the inputs and the job meta
    --verbose                      the backend's INFO log lines with timestamps

Photos of people: use made (synthetic) faces, never photos of real people.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence

# Allow `python scripts/test_faceswap.py ...` from the repo root without install.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import config, model_manager, resource_monitor  # noqa: E402
from backend.products.image_studio import jobs  # noqa: E402

PRODUCT_ID = "image_studio"
VRAM_LIMIT_GB = 16.0
DEFAULT_TIMEOUT_S = 1800.0
DEFAULT_AGES = [2, 8, 15]
CASES = ["swap", "swap-norestore", "after-generate", "childface"]
ALL_CASES = ["after-generate", "swap-norestore", "childface"]


def rule(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}", flush=True)


def _decode(data_url: str) -> bytes:
    return base64.b64decode(data_url.split(",", 1)[1])


def _data_url(image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def file_data_url(path: Path) -> str:
    suffix = path.suffix.lower().lstrip(".") or "png"
    mime = "image/jpeg" if suffix in ("jpg", "jpeg") else f"image/{suffix}"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def portrait(skin: str = "#e2b48c", hair: str = "#3a2a1a", bg: str = "#dfe6ee") -> str:
    """A crude frontal 'portrait' (the mock demo's) for when no photo is given."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (384, 448), bg)
    draw = ImageDraw.Draw(image)
    cx = 192
    draw.ellipse([cx - 70, 30, cx + 70, 90], fill=hair)
    draw.ellipse([cx - 60, 50, cx + 60, 210], fill=skin)
    draw.ellipse([cx - 34, 110, cx - 14, 130], fill="#2b2b2b")
    draw.ellipse([cx + 14, 110, cx + 34, 130], fill="#2b2b2b")
    draw.rectangle([cx - 90, 230, cx + 90, 448], fill="#4a6fa5")
    return _data_url(image)


def image_or_portrait(path: Optional[Path], **colours) -> str:
    return file_data_url(path) if path is not None else portrait(**colours)


def raise_comfy_execution_timeout(config_module, timeout: float) -> float:
    """Raise ``COMFY_EXECUTION_TIMEOUT_S`` to ``timeout`` for this process, never
    lower it, and return the value in force (KI-090, KI-103; as test_generate.py)."""
    if timeout > config_module.COMFY_EXECUTION_TIMEOUT_S:
        config_module.COMFY_EXECUTION_TIMEOUT_S = timeout
    return config_module.COMFY_EXECUTION_TIMEOUT_S


def pin_edit_seed(seed: Optional[int]):
    """Make the service's random edit seed return `seed` (child-face has no seed
    field); returns the original so it can be put back. `None` leaves it random."""
    from backend.products.image_studio import service

    original = service._edit_seed  # noqa: SLF001
    if seed is not None:
        service._edit_seed = lambda: int(seed)  # noqa: SLF001
    return original


def loaded_line(client) -> "tuple[float, list]":
    status = client.get("/api/models/status").json()
    res = client.get("/api/resources").json()
    print(f"    [vram] Model-Manager estimate {status['estimated_vram_gb']:.2f}GB "
          f"(loaded: {status['loaded_models'] or 'none'}); "
          f"meter used {res['vram']['used_gb']:.2f}/{res['vram']['total_gb']:.2f}GB", flush=True)
    return float(status["estimated_vram_gb"]), list(status["loaded_models"])


def check_fallback(meta: dict) -> List[str]:
    """Problems with a child-face job that should have ended on the Q4_K_M fallback."""
    problems = []
    if meta.get("base") != "Q4_K_M":
        problems.append(f"meta.base={meta.get('base')!r}, not 'Q4_K_M'")
    if not meta.get("downgraded"):
        problems.append("meta.downgraded is not true")
    return problems


class Run:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.source = image_or_portrait(args.source, skin="#e2b48c", hair="#3a2a1a")
        self.target = image_or_portrait(args.target, skin="#c98d63", hair="#111111", bg="#cbd6e2")
        self.parent_a = image_or_portrait(args.parent_a, skin="#e8c4a0", hair="#5a3a1a")
        self.parent_b = image_or_portrait(args.parent_b, skin="#a9724b", hair="#0c0c0c", bg="#e6ded0")
        self.rc = 0

    def save(self, label: str, final: dict, inputs: dict) -> None:
        out = self.args.out
        if out is None:
            return
        out.mkdir(parents=True, exist_ok=True)
        stem = re.sub(r"[^a-z0-9.]+", "_", label.lower()).strip("_")
        for i, img in enumerate(final["images"]):
            suffix = "" if i == 0 else f"_{i}"
            (out / f"{stem}{suffix}.png").write_bytes(_decode(img["data_url"]))
        for name, url in inputs.items():
            (out / f"{stem}_{name}.png").write_bytes(_decode(url))
        (out / f"{stem}_meta.json").write_text(
            json.dumps({"status": final["status"], "phase": final.get("phase"),
                        "meta": final["meta"]}, indent=2, default=str), encoding="utf-8")
        print(f"  saved {stem}.png (+ inputs, meta) to {out}", flush=True)

    def job(self, client, label: str, path: str, payload: dict, expect_loaded: str) -> dict:
        rule(f"{label}")
        started = time.time()
        response = client.post(path, json=payload)
        if response.status_code != 200:
            raise SystemExit(f"FAIL {label}: HTTP {response.status_code} {response.text[:300]}")
        job_id = response.json()["id"]
        print(f"  POST {path} -> job {job_id} started {started:.0f}; after acquire:", flush=True)
        loaded_line(client)
        if not jobs.join(job_id, timeout=self.args.timeout):
            raise SystemExit(f"FAIL {label}: job did not finish within {self.args.timeout:.0f}s "
                             f"(raise --timeout)")
        final = client.get(f"/api/image_studio/job/{job_id}").json()
        print(f"  -> status={final['status']} error={final.get('error')!r} "
              f"{time.time() - started:.0f}s (end {time.time():.0f}) phase={final.get('phase')!r}",
              flush=True)
        if final["status"] != "complete":
            raise SystemExit(f"FAIL {label}: status={final['status']} error={final.get('error')}")
        meta = final["meta"]
        from PIL import Image

        with Image.open(io.BytesIO(_decode(final["images"][0]["data_url"]))) as decoded:
            print(f"     {len(final['images'])} image(s); first {decoded.format} {decoded.size}; "
                  f"base={meta.get('base')!r}", flush=True)
        est = float(meta.get("est_peak_vram_gb", meta.get("est_vram_gb", 0.0)) or 0.0)
        mm, loaded = loaded_line(client)
        print(f"  PEAK VRAM (estimate) {est:.2f}GB  {'OK <16GB' if est < VRAM_LIMIT_GB else 'OVER 16GB!'}")
        if est >= VRAM_LIMIT_GB or mm >= VRAM_LIMIT_GB:
            raise SystemExit(f"FAIL {label}: peak VRAM (est {est:.2f} / MM {mm:.2f}) >= {VRAM_LIMIT_GB}GB")
        if loaded != [expect_loaded]:
            raise SystemExit(f"FAIL {label}: expected only '{expect_loaded}' resident, got {loaded}")
        return final


def run_swap(client, run: Run, *, restore: bool, label: Optional[str] = None) -> None:
    label = label or f"swap (restore {'on' if restore else 'off'})"
    payload = {"source_image": run.source, "target_image": run.target, "restore": restore}
    final = run.job(client, f"FACE SWAP :: {label}", "/api/image_studio/faceswap", payload,
                    config.IMAGE_STUDIO_FACESWAP_KEY)
    if final["meta"].get("restore") is not restore:
        raise SystemExit(f"FAIL {label}: meta.restore={final['meta'].get('restore')!r}")
    run.save(label, final, {"source": run.source, "target": run.target})
    print(f"  OK {label}: ReActor swap, base-independent (only "
          f"'{config.IMAGE_STUDIO_FACESWAP_KEY}' resident)", flush=True)


def run_after_generate(client, run: Run) -> None:
    rule("FACE SWAP :: after-generate (warm the fp8 base first)")
    request = {"mode": "t2i", "prompt": "a mountain lake at sunrise, photograph"}
    if run.args.seed is not None:
        request["seed"] = run.args.seed
    started = time.time()
    gen = client.post("/api/image_studio/generate", json=request)
    if gen.status_code != 200:
        raise SystemExit(f"FAIL after-generate: generate HTTP {gen.status_code} {gen.text[:300]}")
    if not jobs.join(gen.json()["id"], timeout=run.args.timeout):
        raise SystemExit("FAIL after-generate: the Generate render did not finish")
    print(f"  Generate done in {time.time() - started:.0f}s (end {time.time():.0f}); "
          f"before the swap:", flush=True)
    _, loaded = loaded_line(client)
    if config.IMAGE_STUDIO_GEN_PRIMARY_KEY not in loaded:
        raise SystemExit(f"FAIL after-generate: the fp8 base is not resident before the swap: {loaded}")
    run_swap(client, run, restore=True, label="swap after generate (restore on)")


def run_childface(client, run: Run) -> None:
    for age in run.args.ages:
        label = f"childface age {age}"
        payload = {"parent_a_image": run.parent_a, "parent_b_image": run.parent_b, "age": age}
        if run.args.size:
            payload.update(width=run.args.size, height=run.args.size)
        final = run.job(client, f"CHILD FACE :: {label}", "/api/image_studio/childface", payload,
                        config.IMAGE_STUDIO_CHILDFACE_KEY)
        meta = final["meta"]
        print(f"     age={meta.get('age')} prompt={meta.get('prompt')!r} "
              f"downgraded={meta.get('downgraded')} novelty={meta.get('novelty')}", flush=True)
        if not meta.get("novelty") or not meta.get("disclaimer"):
            raise SystemExit(f"FAIL {label}: the novelty disclaimer is missing from the meta")
        if run.args.expect_q4km:
            problems = check_fallback(meta)
            print("=== Q4_K_M FALLBACK " + ("OK" if not problems else "FAIL: " + "; ".join(problems)),
                  flush=True)
            if problems:
                run.rc = 1
        run.save(label, final, {"parent_a": run.parent_a, "parent_b": run.parent_b})
        print(f"  OK {label}: PuLID-Flux blend on {meta.get('base')}", flush=True)


RUNNERS = {
    "swap": lambda c, r: run_swap(c, r, restore=True),
    "swap-norestore": lambda c, r: run_swap(c, r, restore=False),
    "after-generate": run_after_generate,
    "childface": run_childface,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("case", nargs="+", choices=[*CASES, "all"])
    parser.add_argument("--source", type=Path, default=None)
    parser.add_argument("--target", type=Path, default=None)
    parser.add_argument("--parent-a", type=Path, default=None)
    parser.add_argument("--parent-b", type=Path, default=None)
    parser.add_argument("--ages", type=int, nargs="+", default=list(DEFAULT_AGES), metavar="N")
    parser.add_argument("--size", type=int, default=None, metavar="PX")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, metavar="S")
    parser.add_argument("--expect-q4km", action="store_true")
    parser.add_argument("--out", type=Path, default=None, metavar="DIR")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.verbose:
        logging.basicConfig(level=logging.INFO,
                            format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # The VRAM pre-check reads the Model Manager estimate, not the card: a block
    # held by a second process (to force a real OOM) must not refuse the job.
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001
    from fastapi.testclient import TestClient
    from backend.main import app

    wanted: List[str] = []
    for name in args.case:
        for case in (ALL_CASES if name == "all" else [name]):
            if case not in wanted:
                wanted.append(case)

    manager = model_manager.get_manager()
    manager.release_all()
    saved_timeout = config.COMFY_EXECUTION_TIMEOUT_S
    exec_timeout = raise_comfy_execution_timeout(config, args.timeout)
    original_seed = pin_edit_seed(args.seed)
    print(f"=== cases={wanted} comfy={config.component_mode('comfy')} "
          f"extra_args={' '.join(config.COMFY_EXTRA_ARGS) or '-'} "
          f"timeout={args.timeout:.0f}s (per ComfyUI prompt {exec_timeout:.0f}s) "
          f"seed={args.seed if args.seed is not None else 'random'}", flush=True)
    run = Run(args)
    try:
        with TestClient(app) as client:
            client.post(f"/api/products/{PRODUCT_ID}/activate")
            for case in wanted:
                RUNNERS[case](client, run)
            client.post("/api/session/wipe", json={"product_id": PRODUCT_ID})
    finally:
        config.COMFY_EXECUTION_TIMEOUT_S = saved_timeout
        from backend.products.image_studio import service

        service._edit_seed = original_seed  # noqa: SLF001
        manager.release_all()
    print(f"\n=== done rc={run.rc}", flush=True)
    return run.rc


if __name__ == "__main__":
    raise SystemExit(main())
