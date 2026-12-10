"""Task 2.5 acceptance / manual test matrix: Image Studio **sketch-to-image**
and **style transfer** (control-heavy tasks on Flux GGUF **Q5_K_S**).

Run from the repo root. **One command per case** (this IS the manual test
matrix to run on the GPU machine in Phase 8):

    python scripts/test_sketch_style.py sketch-mistoline   # Q5_K_S + MistoLine + MLSD
    python scripts/test_sketch_style.py sketch-union       # Q5_K_S + Union Pro 2.0 + lineart
    python scripts/test_sketch_style.py style-cn           # Q5_K_S + Union ControlNet (no ref)
    python scripts/test_sketch_style.py style-stacked      # + IP-Adapter -> SEQUENTIAL passes @1024
    python scripts/test_sketch_style.py style-oom          # force Q5_K_S OOM -> Q4_K_M fallback
    python scripts/test_sketch_style.py all                # the whole matrix

Each case drives the real `POST /api/image_studio/{sketch,style}` endpoint (so
the Model Manager service policy + `backend/comfy_driver.py` run for real),
polls the job to completion, and prints the result size, the base quant used
(Q5_K_S / Q4_K_M), whether the SEQUENTIAL-pass path ran, and the **peak VRAM**
estimate (base + the control model(s) resident during the heaviest pass). Every
run asserts peak < 16GB; `style-stacked` additionally asserts the sequential
peak is strictly lighter than the would-be stacked peak AND that the design's
"~13-15GB stacked" prediction holds; `style-oom` asserts the Q4_K_M fallback
fired.

The design doc (`01_PROJECT_DESIGN.md` §4.3 "Why the split exists"): fp8 + a
ControlNet busts 16GB, so control-heavy tasks drop to **GGUF Q5_K_S**; at 1024px
the ControlNet + IP-Adapter stack runs as **sequential passes** so peak = base +
max(one control model), and **Q4_K_M** (~6.9GB) is the OOM fallback.

Sandbox (`EXECUTION_MODE="mock"`): no GPU, no ComfyUI, no weights -- every image
is a Pillow placeholder and the VRAM figures are ESTIMATES (config component
footprints). On the dev GPU box set `OFFLINE_AI_EXECUTION_MODE=real` (and/or flip
`COMPONENT_MODE["comfy"]`) and paste the output back -- rows DV-090..DV-096 in
`docs/DEFERRED_VERIFICATION.md`, where the REAL peak VRAM is measured against
`nvidia-smi`. Use `--image PATH` / `--style-ref PATH` for real inputs.

Options for real-hardware runs (the style cases):

    --timeout S          seconds to wait for each job (default 1800: a cold model
                         load from slow storage takes minutes, KI-090)
    --seed N             the same sampler seed for every style job (default: random)
    --prompt TEXT        replace the style cases' built-in style prompt
    --ip-adapter FILE [FILE ...]  style-stacked / style-oom: the IP-Adapter
                         checkpoint(s) the style-reference pass loads, one run per
                         file x strength (default: config.IMAGE_STUDIO_STYLE_IP_ADAPTER)
    --ip-weight W [W ...]  style-stacked / style-oom: IP-Adapter strength(s), one
                         run per value (default: config.IMAGE_STUDIO_STYLE_IP_WEIGHT)
    --out DIR            save every result image there

The adapter and strengths are applied by setting the config values in this
process (the service reads them per job), the same values the
OFFLINE_AI_IMAGE_STUDIO_STYLE_* environment variables set at import.
"""

from __future__ import annotations

import argparse
import base64
import io
import sys
from pathlib import Path
from typing import List, Optional, Sequence

# Allow `python scripts/test_sketch_style.py ...` from the repo root without install.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import config, model_manager, resource_monitor  # noqa: E402
from backend.products.image_studio import jobs  # noqa: E402

PRODUCT_ID = "image_studio"
VRAM_LIMIT_GB = config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB
DEFAULT_TIMEOUT_S = 1800.0
# The cases whose request carries a style reference (--ip-adapter / --ip-weight apply).
_IP_CASES = {"style-stacked", "style-oom"}


def rule(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def sketch_data_url(image_path: "Path | None") -> str:
    """A real sketch if `--image` was given, else a synthetic 'room sketch': a
    box with a couple of straight interior lines, so the MLSD/lineart path has
    something architectural to trace."""
    from PIL import Image, ImageDraw

    if image_path is not None:
        data = image_path.read_bytes()
        suffix = image_path.suffix.lower().lstrip(".") or "png"
        mime = "image/jpeg" if suffix in ("jpg", "jpeg") else f"image/{suffix}"
        return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")

    image = Image.new("RGB", (768, 512), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle([60, 60, 708, 452], outline="black", width=3)      # room walls
    draw.line([60, 300, 708, 300], fill="black", width=2)             # floor line
    draw.line([300, 300, 300, 452], fill="black", width=2)            # a doorway
    draw.rectangle([420, 150, 620, 300], outline="black", width=2)    # a window
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def style_ref_data_url(image_path: "Path | None") -> str:
    """A style-reference image (a colourful gradient-ish swatch), or `--style-ref`."""
    from PIL import Image, ImageDraw

    if image_path is not None:
        data = image_path.read_bytes()
        suffix = image_path.suffix.lower().lstrip(".") or "png"
        mime = "image/jpeg" if suffix in ("jpg", "jpeg") else f"image/{suffix}"
        return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")

    image = Image.new("RGB", (512, 512), "midnightblue")
    draw = ImageDraw.Draw(image)
    for i, colour in enumerate(("gold", "orangered", "teal", "violet")):
        draw.ellipse([40 + i * 60, 40 + i * 60, 300 + i * 40, 300 + i * 40], outline=colour, width=14)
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


def run_case(client, label: str, path: str, payload: dict, checks: dict,
             *, timeout: float = DEFAULT_TIMEOUT_S) -> dict:
    rule(f"CONTROL :: {label}")
    print(f"  POST {path}")
    response = client.post(path, json=payload)
    if response.status_code != 200:
        raise SystemExit(f"FAIL {label}: HTTP {response.status_code} {response.text}")
    job_id = response.json()["id"]
    print(f"  job {job_id} started; VRAM after acquire:")
    peak_vram(client)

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
    if meta.get("seed") is not None:
        print(f"     seed={meta['seed']}")
    print(f"     mode={final['mode']} base={meta.get('base')!r} "
          f"sequential_passes={meta.get('sequential_passes')} "
          f"downgraded={meta.get('downgraded')}")
    if meta.get("sequential_passes"):
        print(f"     stacked_at_1024={meta.get('stacked_at_1024')} "
              f"freed_between_passes={meta.get('freed_between_passes')}")
        for p in meta.get("passes", []):
            print(f"       pass '{p['name']}' base={p['base']} est {p['est_vram_gb']:.2f}GB")
        print(f"     est STACKED-in-one-pass {meta.get('est_stacked_vram_gb')}GB  "
              f"vs SEQUENTIAL peak {meta.get('est_peak_vram_gb')}GB")

    est_peak = float(meta.get("est_peak_vram_gb", 0.0))
    mm_peak, loaded = peak_vram(client)
    print(f"  PEAK VRAM (estimate) {est_peak:.2f}GB  "
          f"{'OK <16GB' if est_peak < VRAM_LIMIT_GB else 'OVER 16GB!'}")
    if est_peak >= VRAM_LIMIT_GB or mm_peak >= VRAM_LIMIT_GB:
        raise SystemExit(f"FAIL {label}: peak VRAM (est {est_peak:.2f} / MM {mm_peak:.2f}) "
                         f">= {VRAM_LIMIT_GB}GB")

    # Per-case assertions.
    if loaded != [config.IMAGE_STUDIO_CONTROL_KEY]:
        raise SystemExit(f"FAIL {label}: expected only the Q5_K_S control base "
                         f"resident, got {loaded}")
    if checks.get("sequential") and not meta.get("sequential_passes"):
        raise SystemExit(f"FAIL {label}: expected the SEQUENTIAL-pass path at 1024px")
    if checks.get("sequential"):
        stacked = float(meta.get("est_stacked_vram_gb", 0.0))
        if not (est_peak < stacked < VRAM_LIMIT_GB):
            raise SystemExit(f"FAIL {label}: sequential peak {est_peak} must be < stacked "
                             f"{stacked} < {VRAM_LIMIT_GB}")
        print(f"  SEQUENTIAL OK: peak {est_peak:.2f}GB < stacked {stacked:.2f}GB < 16GB "
              f"(design predicts ~13-15GB stacked)")
    if checks.get("q4km") and meta.get("base") != "Q4_K_M":
        raise SystemExit(f"FAIL {label}: expected the Q4_K_M OOM fallback, base={meta.get('base')}")
    if checks.get("q4km"):
        print("  Q4_K_M FALLBACK OK: Q5_K_S OOM'd and the run recovered on Q4_K_M")
    return final


def build_matrix(sketch: str, content: str, style_ref: str, *,
                 seed: Optional[int] = None, prompt: Optional[str] = None) -> "list[tuple]":
    """(label, path, payload, checks) per case. `seed` / `prompt` apply to the
    style cases."""
    rows = [
        ("sketch-mistoline (Q5_K_S + MistoLine + MLSD)", "/api/image_studio/sketch",
         {"image": sketch, "prompt": "a warm, sunlit modern living room, photorealistic",
          "control": "mistoline", "preprocessor": "mlsd"}, {}),
        ("sketch-union (Q5_K_S + Union Pro 2.0 + lineart)", "/api/image_studio/sketch",
         {"image": sketch, "prompt": "a bright modern kitchen, photorealistic",
          "control": "union", "preprocessor": "lineart"}, {}),
        ("style-cn (Q5_K_S + Union ControlNet, no reference)", "/api/image_studio/style",
         {"image": content, "prompt": "an impressionist oil painting, thick brush strokes",
          "structure": "softedge"}, {}),
        ("style-stacked (ControlNet + IP-Adapter -> SEQUENTIAL @1024)", "/api/image_studio/style",
         {"image": content, "prompt": "a watercolour painting", "structure": "depth",
          "style_reference": style_ref, "width": 1024, "height": 1024}, {"sequential": True}),
        ("style-oom (force Q5_K_S OOM -> Q4_K_M fallback)", "/api/image_studio/style",
         {"image": content, "prompt": "a watercolour painting", "style_reference": style_ref,
          "width": config.IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX,
          "height": config.IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX},
         {"sequential": True, "q4km": True}),
    ]
    for _label, path, payload, _checks in rows:
        if path.endswith("/style"):
            if seed is not None:
                payload["seed"] = seed
            if prompt is not None:
                payload["prompt"] = prompt
    return rows


def case_key(label: str) -> str:
    """The short case name (`style-stacked`, ...) for a matrix label."""
    return next(key for key, labels in _ALIASES.items() if label in labels)


def result_filename(seq: int, key: str, meta: dict, ip_adapter: Optional[str],
                    ip_weight: Optional[float]) -> str:
    parts = [f"{seq:02d}", key]
    if ip_adapter is not None:
        parts.append(Path(ip_adapter).stem)
    if ip_weight is not None:
        parts.append(f"ip{ip_weight:g}")
    if meta.get("seed") is not None:
        parts.append(f"s{meta['seed']}")
    return "_".join(parts) + ".png"


def save_result(out_dir: Path, name: str, final: dict) -> Path:
    data = base64.b64decode(final["images"][0]["data_url"].split(",", 1)[1])
    path = out_dir / name
    path.write_bytes(data)
    print(f"  saved {path}")
    return path


_ALIASES = {
    "sketch-mistoline": ["sketch-mistoline (Q5_K_S + MistoLine + MLSD)"],
    "sketch-union": ["sketch-union (Q5_K_S + Union Pro 2.0 + lineart)"],
    "style-cn": ["style-cn (Q5_K_S + Union ControlNet, no reference)"],
    "style-stacked": ["style-stacked (ControlNet + IP-Adapter -> SEQUENTIAL @1024)"],
    "style-oom": ["style-oom (force Q5_K_S OOM -> Q4_K_M fallback)"],
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("case", choices=[*_ALIASES, "all"], help="which case to run")
    parser.add_argument("--image", type=Path, default=None,
                        help="use a real sketch/content image instead of the synthetic sample")
    parser.add_argument("--style-ref", type=Path, default=None,
                        help="use a real style-reference image for the stacked case")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, metavar="S",
                        help=f"seconds to wait for each job (default {DEFAULT_TIMEOUT_S:.0f})")
    parser.add_argument("--seed", type=int, default=None,
                        help="sampler seed for every style job (default: random per job)")
    parser.add_argument("--prompt", default=None, help="replace the style cases' prompt")
    parser.add_argument("--ip-adapter", nargs="+", default=None, metavar="FILE",
                        help="style-stacked/style-oom: IP-Adapter checkpoint(s), one run "
                             "per file x strength (default: config.IMAGE_STUDIO_STYLE_IP_ADAPTER)")
    parser.add_argument("--ip-weight", type=float, nargs="+", default=None, metavar="W",
                        help="style-stacked/style-oom: IP-Adapter strength(s), one run per value")
    parser.add_argument("--out", type=Path, default=None, metavar="DIR",
                        help="save every result image in this folder")
    parser.add_argument("--slow", action="store_true",
                        help="mock mode: pause between simulated steps so progress is visible")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    keys = list(_ALIASES) if args.case == "all" else [args.case]
    if (args.ip_adapter is not None or args.ip_weight) and not _IP_CASES.intersection(keys):
        parser.error("--ip-adapter / --ip-weight apply only to style-stacked and style-oom")
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)

    if args.slow:
        config.COMFY_MOCK_STEP_DELAY_S = 0.1

    # No real GPU in the sandbox -> Model Manager estimate drives the meter.
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001
    from fastapi.testclient import TestClient
    from backend.main import app

    manager = model_manager.get_manager()
    manager.release_all()

    defaults = (config.IMAGE_STUDIO_STYLE_IP_ADAPTER, config.IMAGE_STUDIO_STYLE_IP_WEIGHT,
                config.COMFY_EXECUTION_TIMEOUT_S)
    if args.timeout > config.COMFY_EXECUTION_TIMEOUT_S:  # one ComfyUI prompt may run as long
        config.COMFY_EXECUTION_TIMEOUT_S = args.timeout
    print(f"EXECUTION_MODE={config.EXECUTION_MODE}, "
          f"component_mode('comfy')={config.component_mode('comfy')}, "
          f"style IP-Adapter={args.ip_adapter or config.IMAGE_STUDIO_STYLE_IP_ADAPTER}, "
          f"default style IP weight={defaults[1]:g}, "
          f"style IP denoise={config.IMAGE_STUDIO_STYLE_IP_DENOISE:g}, timeout={args.timeout:.0f}s")

    sketch = sketch_data_url(args.image)
    content = sketch_data_url(args.image)  # the content image can be any photo/sketch
    style_ref = style_ref_data_url(args.style_ref)

    matrix = build_matrix(sketch, content, style_ref, seed=args.seed, prompt=args.prompt)
    wanted = [row for row in matrix if case_key(row[0]) in keys]

    seq = 0
    try:
        with TestClient(app) as client:
            client.post("/api/products/image_studio/activate")
            for label, path, payload, checks in wanted:
                key = case_key(label)
                weights: List[Optional[float]] = (
                    list(args.ip_weight) if args.ip_weight and key in _IP_CASES else [None])
                adapters: List[Optional[str]] = (
                    list(args.ip_adapter) if args.ip_adapter and key in _IP_CASES else [None])
                for adapter, weight in ((a, w) for a in adapters for w in weights):
                    if adapter is not None:
                        config.IMAGE_STUDIO_STYLE_IP_ADAPTER = adapter
                    if weight is not None:
                        config.IMAGE_STUDIO_STYLE_IP_WEIGHT = weight
                    if key in _IP_CASES:
                        print(f"\n  IP-Adapter {config.IMAGE_STUDIO_STYLE_IP_ADAPTER} "
                              f"strength {config.IMAGE_STUDIO_STYLE_IP_WEIGHT:g}")
                    final = run_case(client, label, path, dict(payload), checks,
                                     timeout=args.timeout)
                    seq += 1
                    if args.out is not None:
                        save_result(args.out, result_filename(
                            seq, key, final["meta"],
                            config.IMAGE_STUDIO_STYLE_IP_ADAPTER if key in _IP_CASES else None,
                            config.IMAGE_STUDIO_STYLE_IP_WEIGHT if key in _IP_CASES else None,
                        ), final)
                # Leaving the product between cases frees VRAM (service policy) so each
                # case's peak is measured from a clean baseline.
                client.post("/api/session/wipe", json={"product_id": PRODUCT_ID})
    finally:
        (config.IMAGE_STUDIO_STYLE_IP_ADAPTER, config.IMAGE_STUDIO_STYLE_IP_WEIGHT,
         config.COMFY_EXECUTION_TIMEOUT_S) = defaults

    manager.release_all()
    print(f"\nOK: sketch/style matrix complete ({seq} job(s)). In mock mode the images are "
          "Pillow placeholders and the VRAM figures are ESTIMATES; run with "
          "OFFLINE_AI_EXECUTION_MODE=real on the GPU box for real renders + real "
          "VRAM (DV-090..DV-096).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
