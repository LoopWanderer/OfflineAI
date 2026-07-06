"""Task 2.3 acceptance / manual test matrix: Image Studio **Generate**.

Run from the repo root. **One command per sub-mode** (this IS the manual test
matrix to run on the GPU machine in Phase 8):

    python scripts/test_generate.py t2i                     # text-to-image
    python scripts/test_generate.py i2i                     # image-to-image
    python scripts/test_generate.py reference               # IP-Adapter only
    python scripts/test_generate.py reference --control depth   # + ControlNet depth
    python scripts/test_generate.py reference --control canny   # + ControlNet canny
    python scripts/test_generate.py reference --control pose    # + ControlNet pose
    python scripts/test_generate.py oom-fallback           # force fp8 -> Q5_K_S
    python scripts/test_generate.py all                    # the whole matrix

Each sub-mode drives the real `POST /api/image_studio/generate` endpoint (so
the Model Manager service policy + `backend/comfy_driver.py` run for real),
polls the job to completion, and prints the result size, the base format used
(fp8 / Q5_K_S), and the **peak VRAM** (the Model Manager estimate; on the GPU
box cross-check `nvidia-smi` / the dashboard bar). Every run asserts peak VRAM
< 16GB and releases VRAM at the end.

`oom-fallback` raises the resolution above the fp8 edge to force the documented
fp8 -> Q5_K_S downgrade (design doc §4.3): in the sandbox the mock ComfyUI
raises a typed `ComfyOutOfMemoryError`; on real hardware a genuine 1536px
reference-guided run busts the fp8 budget. Either way the driver retries once on
the GGUF Q5_K_S variant and the final image is produced from the lighter recipe.

Sandbox (`EXECUTION_MODE="mock"`): no GPU, no ComfyUI, no weights -- every image
is a Pillow placeholder labelled with the injected params, and VRAM is the Model
Manager estimate. On the dev GPU machine set `OFFLINE_AI_EXECUTION_MODE=real`
(and/or flip `COMPONENT_MODE["comfy"]`) and paste the output back -- rows
DV-077..DV-081 in `docs/DEFERRED_VERIFICATION.md`. Use `--image PATH` to feed a
real input/reference photo instead of the built-in synthetic sample.
"""

from __future__ import annotations

import argparse
import base64
import io
import sys
from pathlib import Path

# Allow `python scripts/test_generate.py ...` from the repo root without install.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import model_manager, resource_monitor  # noqa: E402
from backend.products.image_studio import jobs  # noqa: E402

PRODUCT_ID = "image_studio"
VRAM_LIMIT_GB = 16.0


def rule(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def sample_image_data_url(image_path: Path | None, colour: str = "steelblue") -> str:
    """A real photo if `--image` was given, else a synthetic 512x512 sample so
    the i2i / reference sub-modes are self-contained in the sandbox."""
    from PIL import Image, ImageDraw

    if image_path is not None:
        data = image_path.read_bytes()
        suffix = image_path.suffix.lower().lstrip(".") or "png"
        mime = "image/jpeg" if suffix in ("jpg", "jpeg") else f"image/{suffix}"
        return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")

    image = Image.new("RGB", (512, 512), colour)
    draw = ImageDraw.Draw(image)
    draw.ellipse([128, 128, 384, 384], fill="orange", outline="white", width=6)
    draw.rectangle([40, 40, 472, 472], outline="white", width=4)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def peak_vram(client) -> float:
    status = client.get("/api/models/status").json()
    res = client.get("/api/resources").json()
    print(
        f"    [vram] Model-Manager estimate {status['estimated_vram_gb']:.2f}GB "
        f"(loaded: {status['loaded_models'] or 'none'}); "
        f"meter used {res['vram']['used_gb']:.2f}/{res['vram']['total_gb']:.2f}GB"
    )
    return float(status["estimated_vram_gb"])


def run_submode(client, label: str, payload: dict) -> dict:
    rule(f"GENERATE :: {label}")
    print(f"  POST /api/image_studio/generate  {{mode={payload.get('mode', 't2i')}, "
          f"size={payload.get('width', 1024)}x{payload.get('height', 1024)}, "
          f"control={payload.get('control', 'none')}}}")
    response = client.post("/api/image_studio/generate", json=payload)
    if response.status_code != 200:
        raise SystemExit(f"FAIL {label}: HTTP {response.status_code} {response.text}")
    job_id = response.json()["id"]
    print(f"  job {job_id} started; peak VRAM after fp8 acquire:")
    peak = peak_vram(client)

    if not jobs.join(job_id, timeout=600.0):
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
    print(f"     base={meta.get('base')} variant={meta.get('variant')} "
          f"downgraded={meta.get('downgraded', False)} seed={meta.get('seed')}")
    peak = max(peak, peak_vram(client))
    print(f"  PEAK VRAM (estimate) {peak:.2f}GB  {'OK <16GB' if peak < VRAM_LIMIT_GB else 'OVER 16GB!'}")
    if peak >= VRAM_LIMIT_GB:
        raise SystemExit(f"FAIL {label}: peak VRAM {peak:.2f}GB exceeds {VRAM_LIMIT_GB}GB")
    return final


SUBMODES = {
    "t2i": lambda img: {"mode": "t2i", "prompt": "a red fox in a snowy forest, cinematic"},
    "i2i": lambda img: {"mode": "i2i", "prompt": "turn it into an oil painting",
                         "images": [img], "denoise": 0.6},
    "reference": lambda img: {"mode": "reference", "prompt": "the same subject on a beach",
                              "images": [img]},
    "oom-fallback": lambda img: {"mode": "reference", "prompt": "a portrait in this style",
                                 "images": [img], "width": 1536, "height": 1536,
                                 "control": "depth"},
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("submode", choices=[*SUBMODES, "reference-all", "all"],
                        help="which Generate sub-mode to run")
    parser.add_argument("--control", choices=["none", "depth", "canny", "pose"],
                        default=None, help="reference: ControlNet structure mode")
    parser.add_argument("--image", type=Path, default=None,
                        help="use a real input/reference image instead of the synthetic sample")
    parser.add_argument("--slow", action="store_true",
                        help="mock mode: pause between simulated steps so progress is visible")
    args = parser.parse_args()

    from backend import config
    if args.slow:
        config.COMFY_MOCK_STEP_DELAY_S = 0.1

    # No real GPU in the sandbox -> Model Manager estimate drives the meter.
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001
    from fastapi.testclient import TestClient
    from backend.main import app

    manager = model_manager.get_manager()
    manager.release_all()

    print(f"EXECUTION_MODE={config.EXECUTION_MODE}, "
          f"component_mode('comfy')={config.component_mode('comfy')}, "
          f"fp8 OOM edge={config.IMAGE_STUDIO_GEN_FP8_OOM_EDGE_PX}px")

    img = sample_image_data_url(args.image)

    with TestClient(app) as client:
        client.post("/api/products/image_studio/activate")

        if args.submode == "all":
            plan = ["t2i", "i2i", "reference", "oom-fallback"]
        elif args.submode == "reference-all":
            plan = ["reference", "reference", "reference"]
        else:
            plan = [args.submode]

        control_cycle = ["depth", "canny", "pose"]
        for i, name in enumerate(plan):
            payload = SUBMODES[name](img)
            if name == "reference":
                if args.submode == "reference-all":
                    payload["control"] = control_cycle[i]
                elif args.control:
                    payload["control"] = args.control
            label = name if payload.get("control", "none") in ("none", None) \
                else f"{name} (control={payload['control']})"
            run_submode(client, label, payload)
            # Leaving the product between runs frees VRAM (service policy) so
            # each sub-mode's peak is measured from a clean baseline.
            client.post("/api/session/wipe", json={"product_id": PRODUCT_ID})

    manager.release_all()
    print("\nOK: Generate matrix complete. In mock mode the images are Pillow "
          "placeholders; run with OFFLINE_AI_EXECUTION_MODE=real on the GPU box "
          "for real renders + real VRAM (DV-077..DV-081).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
