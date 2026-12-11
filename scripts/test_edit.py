"""Task 2.4 acceptance / manual test matrix: Image Studio **Edit**.

Run from the repo root. **One command per sub-mode** (this IS the manual test
matrix to run on the GPU machine in Phase 8):

    python scripts/test_edit.py inpaint                 # FLUX.1-Fill, painted mask
    python scripts/test_edit.py outpaint                # FLUX.1-Fill, canvas padding
    python scripts/test_edit.py removebg                # BiRefNet (base-independent)
    python scripts/test_edit.py replacebg               # BiRefNet -> Fill re-composition
    python scripts/test_edit.py upscale                 # Real-ESRGAN 2x + 4x (base-independent)
    python scripts/test_edit.py facerestore             # GFPGAN (base-independent)
    python scripts/test_edit.py all                     # the whole matrix

`--out DIR` saves each sub-mode's first result image there. `--prompt TEXT`
replaces the built-in prompt of the prompted sub-modes (inpaint, outpaint,
replacebg), `--mask PATH` paints the inpaint region from a file (white =
regenerate) instead of the built-in ellipse, `--strength S` sets the face-restore
strength (default 0.7), and `--seed N` pins the edit seed in this process (the
Edit endpoints have no seed field).

`--timeout S` sets how long to wait for each job (default 1800 s: loading a new
model combination from slow storage takes 5-7 min, KI-090). It also raises the
driver's per-prompt limit (`COMFY_EXECUTION_TIMEOUT_S`, default 1800 s) to
match when it is longer, for this process only (KI-103).

Each sub-mode drives the real `POST /api/image_studio/*` Edit endpoint (so the
Model Manager service policy + `backend/comfy_driver.py` run for real), polls
the job to completion, and prints the result size, the base used, the RESIDENT
model keys, and the **peak VRAM** (the Model Manager estimate; on the GPU box
cross-check `nvidia-smi` / the dashboard bar). Every run asserts peak VRAM <
16GB, and each base-independent sub-mode (upscale / face-restore / background
REMOVAL) asserts the Flux/Fill base is UNLOADED -- the "plain upscale never
pulls 11GB of fp8 into VRAM" guarantee (Task 2.4 "Done when"), verifiable on the
meter.

Sandbox (`EXECUTION_MODE="mock"`): no GPU, no ComfyUI, no weights -- every image
is a Pillow placeholder labelled with the injected params, and VRAM is the Model
Manager estimate. On the dev GPU machine set `OFFLINE_AI_EXECUTION_MODE=real`
(and/or flip `COMPONENT_MODE["comfy"]`) and paste the output back -- rows
DV-082..DV-089 in `docs/DEFERRED_VERIFICATION.md`. Use `--image PATH` to feed a
real photo instead of the built-in synthetic sample.
"""

from __future__ import annotations

import argparse
import base64
import io
import sys
from pathlib import Path

# Allow `python scripts/test_edit.py ...` from the repo root without install.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import model_manager, resource_monitor  # noqa: E402
from backend.products.image_studio import jobs  # noqa: E402

PRODUCT_ID = "image_studio"
VRAM_LIMIT_GB = 16.0
# Long enough for a cold load of a new model combination from the RunPod
# network volume (5-7 min) plus the job itself (KI-090).
DEFAULT_TIMEOUT_S = 1800.0

# Which sub-modes are base-independent (must run with NO Flux/Fill base loaded).
_BASE_INDEPENDENT = {"removebg", "upscale", "facerestore"}
# The Flux/Fill base keys that must NOT be resident during a base-independent run.
_FLUX_BASE_KEYS = {"image_primary", "image_control", "image_inpaint"}


def rule(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def sample_image_data_url(image_path: "Path | None", colour: str = "steelblue") -> str:
    """A real photo if `--image` was given, else a synthetic 512x512 sample so
    every sub-mode is self-contained in the sandbox."""
    from PIL import Image, ImageDraw

    if image_path is not None:
        data = image_path.read_bytes()
        suffix = image_path.suffix.lower().lstrip(".") or "png"
        mime = "image/jpeg" if suffix in ("jpg", "jpeg") else f"image/{suffix}"
        return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")

    image = Image.new("RGB", (512, 512), colour)
    draw = ImageDraw.Draw(image)
    draw.ellipse([150, 120, 362, 400], fill="orange", outline="white", width=6)
    draw.rectangle([40, 40, 472, 472], outline="white", width=4)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def mask_data_url(size: int = 512) -> str:
    """A synthetic inpaint mask: a white ellipse (the region to regenerate) on
    black. On the GPU machine the mask comes from the frontend brush canvas;
    this stand-in exercises the same backend path."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (size, size), "black")
    draw = ImageDraw.Draw(image)
    draw.ellipse([size * 0.3, size * 0.15, size * 0.7, size * 0.55], fill="white")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def peak_vram(client) -> "tuple[float, list]":
    status = client.get("/api/models/status").json()
    res = client.get("/api/resources").json()
    print(
        f"    [vram] Model-Manager estimate {status['estimated_vram_gb']:.2f}GB "
        f"(loaded: {status['loaded_models'] or 'none'}); "
        f"meter used {res['vram']['used_gb']:.2f}/{res['vram']['total_gb']:.2f}GB"
    )
    return float(status["estimated_vram_gb"]), list(status["loaded_models"])


def result_filename(label: str) -> str:
    """'upscale 2x' -> 'upscale_2x.png', 'inpaint (painted mask)' -> 'inpaint_painted_mask.png'."""
    import re
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_") + ".png"


def run_submode(client, label: str, path: str, payload: dict, expect_base_independent: bool,
                 *, timeout: float = DEFAULT_TIMEOUT_S, out: "Path | None" = None) -> dict:
    rule(f"EDIT :: {label}")
    print(f"  POST {path}")
    response = client.post(path, json=payload)
    if response.status_code != 200:
        raise SystemExit(f"FAIL {label}: HTTP {response.status_code} {response.text}")
    job_id = response.json()["id"]
    print(f"  job {job_id} started; VRAM after acquire:")
    peak, loaded = peak_vram(client)

    if not jobs.join(job_id, timeout=timeout):
        raise SystemExit(f"FAIL {label}: job did not finish within {timeout:.0f}s "
                         f"(raise --timeout)")
    final = client.get(f"/api/image_studio/job/{job_id}").json()
    if final["status"] != "complete":
        raise SystemExit(f"FAIL {label}: status={final['status']} error={final.get('error')}")

    meta = final["meta"]
    img = final["images"][0]
    data = base64.b64decode(img["data_url"].split(",", 1)[1])
    from PIL import Image

    with Image.open(io.BytesIO(data)) as decoded:
        size = decoded.size
    print(f"  -> {len(final['images'])} image(s); first {decoded.format} {size}")
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / result_filename(label)).write_bytes(data)
        print(f"     saved {result_filename(label)} to {out}")
    print(f"     mode={final['mode']} base={meta.get('base')!r} "
          f"base_independent={meta.get('base_independent')}")
    peak2, loaded = peak_vram(client)
    peak = max(peak, peak2)
    print(f"  PEAK VRAM (estimate) {peak:.2f}GB  {'OK <16GB' if peak < VRAM_LIMIT_GB else 'OVER 16GB!'}")
    if peak >= VRAM_LIMIT_GB:
        raise SystemExit(f"FAIL {label}: peak VRAM {peak:.2f}GB exceeds {VRAM_LIMIT_GB}GB")

    if expect_base_independent:
        if meta.get("base_independent") is not True:
            raise SystemExit(f"FAIL {label}: expected a base-independent run, meta={meta}")
        stray = _FLUX_BASE_KEYS.intersection(loaded)
        if stray:
            raise SystemExit(f"FAIL {label}: Flux/Fill base {stray} resident during a "
                             f"base-independent run -- 'plain {label} pulled the base into VRAM'")
        print(f"  BASE-INDEPENDENT OK: Flux/Fill base UNLOADED (loaded={loaded})")
    return final


def build_matrix(img: str, mask: str, prompt: "str | None" = None,
                 strength: float = 0.7) -> "list[tuple]":
    """(label, path, payload, expect_base_independent) per sub-mode; `prompt`
    replaces the built-in prompt of inpaint, outpaint and replacebg, `strength`
    is the face-restore blend."""
    return [
        ("inpaint (painted mask)", "/api/image_studio/inpaint",
         {"image": img, "mask": mask, "prompt": prompt or "a colourful hot air balloon"}, False),
        ("outpaint (extend right)", "/api/image_studio/inpaint",
         {"image": img, "outpaint": True, "direction": "right",
          "prompt": prompt or "more of the same landscape"}, False),
        ("removebg (BiRefNet)", "/api/image_studio/removebg", {"image": img}, True),
        ("replacebg (BiRefNet + Fill)", "/api/image_studio/removebg",
         {"image": img, "replace": True, "prompt": prompt or "a sunlit beach at golden hour"},
         False),
        ("upscale 2x", "/api/image_studio/upscale", {"image": img, "scale": 2}, True),
        ("upscale 4x", "/api/image_studio/upscale", {"image": img, "scale": 4}, True),
        ("facerestore", "/api/image_studio/facerestore", {"image": img, "strength": strength},
         True),
    ]


_ALIASES = {
    "inpaint": ["inpaint (painted mask)"],
    "outpaint": ["outpaint (extend right)"],
    "removebg": ["removebg (BiRefNet)"],
    "replacebg": ["replacebg (BiRefNet + Fill)"],
    "upscale": ["upscale 2x", "upscale 4x"],
    "facerestore": ["facerestore"],
}


def raise_comfy_execution_timeout(config_module, timeout: float) -> float:
    """Let one ComfyUI prompt run as long as ``--timeout`` allows (KI-090, KI-103).

    Besides the job wait, the driver stops any single ComfyUI prompt after
    ``config.COMFY_EXECUTION_TIMEOUT_S`` (1800 s by default; it was 600 s when a
    cold 2048x2048 reference job was cut off at step 21/25), read when the
    ComfyUI client is first built. Raise it to ``--timeout`` for this process
    only (never lower it) and return the value in force.
    """
    if timeout > config_module.COMFY_EXECUTION_TIMEOUT_S:
        config_module.COMFY_EXECUTION_TIMEOUT_S = timeout
    return config_module.COMFY_EXECUTION_TIMEOUT_S


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "submode",
        choices=[*_ALIASES, "all"],
        help="which Edit sub-mode to run",
    )
    parser.add_argument("--image", type=Path, default=None,
                        help="use a real input image instead of the synthetic sample")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, metavar="S",
                        help=f"seconds to wait for each job (default {DEFAULT_TIMEOUT_S:.0f})")
    parser.add_argument("--out", type=Path, default=None, metavar="DIR",
                        help="save each sub-mode's first result image there")
    parser.add_argument("--prompt", default=None, metavar="TEXT",
                        help="replace the built-in prompt of inpaint, outpaint and replacebg")
    parser.add_argument("--mask", type=Path, default=None, metavar="PATH",
                        help="inpaint: a painted mask file (white = regenerate)")
    parser.add_argument("--strength", type=float, default=0.7, metavar="S",
                        help="facerestore: the restore strength (default 0.7)")
    parser.add_argument("--seed", type=int, default=None, metavar="N",
                        help="pin the edit seed in this process (default: random)")
    parser.add_argument("--slow", action="store_true",
                        help="mock mode: pause between simulated steps so progress is visible")
    return parser


def main(argv: "list[str] | None" = None) -> int:
    args = build_parser().parse_args(argv)

    from backend import config
    if args.slow:
        config.COMFY_MOCK_STEP_DELAY_S = 0.1

    # No real GPU in the sandbox -> Model Manager estimate drives the meter.
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001
    from fastapi.testclient import TestClient
    from backend.main import app

    manager = model_manager.get_manager()
    manager.release_all()

    default_exec_timeout = config.COMFY_EXECUTION_TIMEOUT_S
    exec_timeout = raise_comfy_execution_timeout(config, args.timeout)
    print(f"EXECUTION_MODE={config.EXECUTION_MODE}, "
          f"component_mode('comfy')={config.component_mode('comfy')}, "
          f"timeout={args.timeout:.0f}s (per ComfyUI prompt {exec_timeout:.0f}s)")

    img = sample_image_data_url(args.image)
    mask = (f"data:image/png;base64,{base64.b64encode(args.mask.read_bytes()).decode()}"
            if args.mask is not None else mask_data_url())

    from backend.products.image_studio import service
    original_seed = service._edit_seed  # noqa: SLF001
    if args.seed is not None:
        service._edit_seed = lambda: int(args.seed)  # noqa: SLF001
        print(f"edit seed pinned to {args.seed}")

    matrix = build_matrix(img, mask, args.prompt, args.strength)
    if args.submode == "all":
        wanted = [row for row in matrix]
    else:
        labels = set(_ALIASES[args.submode])
        wanted = [row for row in matrix if row[0] in labels]

    try:
        with TestClient(app) as client:
            client.post("/api/products/image_studio/activate")
            for label, path, payload, base_indep in wanted:
                run_submode(client, label, path, payload, base_indep, timeout=args.timeout,
                            out=args.out)
                # Leaving the product between runs frees VRAM (service policy) so
                # each sub-mode's peak is measured from a clean baseline.
                client.post("/api/session/wipe", json={"product_id": PRODUCT_ID})
    finally:
        config.COMFY_EXECUTION_TIMEOUT_S = default_exec_timeout
        service._edit_seed = original_seed  # noqa: SLF001

    manager.release_all()
    print("\nOK: Edit matrix complete. In mock mode the images are Pillow "
          "placeholders; run with OFFLINE_AI_EXECUTION_MODE=real on the GPU box "
          "for real renders + real VRAM (DV-082..DV-089).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
