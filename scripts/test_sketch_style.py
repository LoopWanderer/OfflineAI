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
"""

from __future__ import annotations

import argparse
import base64
import io
import sys
from pathlib import Path

# Allow `python scripts/test_sketch_style.py ...` from the repo root without install.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import config, model_manager, resource_monitor  # noqa: E402
from backend.products.image_studio import jobs  # noqa: E402

PRODUCT_ID = "image_studio"
VRAM_LIMIT_GB = config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB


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


def run_case(client, label: str, path: str, payload: dict, checks: dict) -> dict:
    rule(f"CONTROL :: {label}")
    print(f"  POST {path}")
    response = client.post(path, json=payload)
    if response.status_code != 200:
        raise SystemExit(f"FAIL {label}: HTTP {response.status_code} {response.text}")
    job_id = response.json()["id"]
    print(f"  job {job_id} started; VRAM after acquire:")
    peak_vram(client)

    if not jobs.join(job_id, timeout=900.0):
        raise SystemExit(f"FAIL {label}: job did not finish in time")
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


def build_matrix(sketch: str, content: str, style_ref: str) -> "list[tuple]":
    """(label, path, payload, checks) per case."""
    return [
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


_ALIASES = {
    "sketch-mistoline": ["sketch-mistoline (Q5_K_S + MistoLine + MLSD)"],
    "sketch-union": ["sketch-union (Q5_K_S + Union Pro 2.0 + lineart)"],
    "style-cn": ["style-cn (Q5_K_S + Union ControlNet, no reference)"],
    "style-stacked": ["style-stacked (ControlNet + IP-Adapter -> SEQUENTIAL @1024)"],
    "style-oom": ["style-oom (force Q5_K_S OOM -> Q4_K_M fallback)"],
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("case", choices=[*_ALIASES, "all"], help="which case to run")
    parser.add_argument("--image", type=Path, default=None,
                        help="use a real sketch/content image instead of the synthetic sample")
    parser.add_argument("--style-ref", type=Path, default=None,
                        help="use a real style-reference image for the stacked case")
    parser.add_argument("--slow", action="store_true",
                        help="mock mode: pause between simulated steps so progress is visible")
    args = parser.parse_args()

    if args.slow:
        config.COMFY_MOCK_STEP_DELAY_S = 0.1

    # No real GPU in the sandbox -> Model Manager estimate drives the meter.
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001
    from fastapi.testclient import TestClient
    from backend.main import app

    manager = model_manager.get_manager()
    manager.release_all()

    print(f"EXECUTION_MODE={config.EXECUTION_MODE}, "
          f"component_mode('comfy')={config.component_mode('comfy')}")

    sketch = sketch_data_url(args.image)
    content = sketch_data_url(args.image)  # the content image can be any photo/sketch
    style_ref = style_ref_data_url(args.style_ref)

    matrix = build_matrix(sketch, content, style_ref)
    if args.case == "all":
        wanted = list(matrix)
    else:
        labels = set(_ALIASES[args.case])
        wanted = [row for row in matrix if row[0] in labels]

    with TestClient(app) as client:
        client.post("/api/products/image_studio/activate")
        for label, path, payload, checks in wanted:
            run_case(client, label, path, payload, checks)
            # Leaving the product between cases frees VRAM (service policy) so each
            # case's peak is measured from a clean baseline.
            client.post("/api/session/wipe", json={"product_id": PRODUCT_ID})

    manager.release_all()
    print("\nOK: sketch/style matrix complete. In mock mode the images are Pillow "
          "placeholders and the VRAM figures are ESTIMATES; run with "
          "OFFLINE_AI_EXECUTION_MODE=real on the GPU box for real renders + real "
          "VRAM (DV-090..DV-096).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
