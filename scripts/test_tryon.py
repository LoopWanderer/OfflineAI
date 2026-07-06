"""Task 2.6 acceptance / manual test matrix: Image Studio **Try-On**
(CatVTON-Flux on FLUX.1-Fill-dev).

Run from the repo root. **One command per case** (this IS the manual test
matrix to run on the GPU machine in Phase 8 -- 2 people x 2 garments, plus the
manual-mask fallback, the auto-mask preview, and the clothes-designer flow):

    python scripts/test_tryon.py p1g1        # person 1 + garment 1 (top, auto mask)
    python scripts/test_tryon.py p1g2        # person 1 + garment 2 (dress, auto mask)
    python scripts/test_tryon.py p2g1        # person 2 + garment 1 (top, auto mask)
    python scripts/test_tryon.py p2g2        # person 2 + garment 2 (trousers, auto mask)
    python scripts/test_tryon.py manual      # person 1 + garment 1, PAINTED mask fallback
    python scripts/test_tryon.py mask        # auto-mask preview (loads no Fill base)
    python scripts/test_tryon.py designer    # design a garment (T2I) -> try it on
    python scripts/test_tryon.py all         # the whole matrix

Each try-on case drives the real `POST /api/image_studio/tryon` endpoint (so the
Model Manager service policy + `backend/comfy_driver.py` run for real), polls the
job to completion, and prints the result size, the mask source (auto/manual), the
garment category, and the **peak VRAM** estimate. Every run asserts the FLUX.1-Fill
base (`image_inpaint`) is the ONLY thing resident (the CatVTON LoRA attaches
inside the workflow) and peak VRAM < 16GB. `mask` asserts the preview returns a
real mask while loading NOTHING; `designer` runs the Generate T2I recipe then
feeds the garment into try-on.

The design doc (`01_PROJECT_DESIGN.md` §4.2b): FLUX.1-Fill-dev fp8 + the
**CatVTON-Flux LoRA** + mask/densepose prep; the risk register prefers CatVTON
over IDM-VTON on 16GB (a small LoRA vs ~40GB full weights).

Sandbox (`EXECUTION_MODE="mock"`): no GPU, no ComfyUI, no weights -- every image
is a Pillow placeholder, the auto mask is a geometric Pillow mask, and the VRAM
figures are ESTIMATES. On the dev GPU box set `OFFLINE_AI_EXECUTION_MODE=real`
(and flip `COMPONENT_MODE["comfy"]` / `["tryon_mask"]`) and paste the output back
-- rows DV-097..DV-102 in `docs/DEFERRED_VERIFICATION.md`, where the REAL try-on
quality + masking + peak VRAM are checked against `nvidia-smi`. Use
`--person PATH` / `--garment PATH` for real photos.
"""

from __future__ import annotations

import argparse
import base64
import io
import sys
from pathlib import Path

# Allow `python scripts/test_tryon.py ...` from the repo root without install.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import config, model_manager, resource_monitor  # noqa: E402
from backend.products.image_studio import jobs  # noqa: E402

PRODUCT_ID = "image_studio"
VRAM_LIMIT_GB = 16.0
TRYON_KEY = config.IMAGE_STUDIO_TRYON_KEY


def rule(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def _data_url(image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _file_data_url(image_path: Path) -> str:
    data = image_path.read_bytes()
    suffix = image_path.suffix.lower().lstrip(".") or "png"
    mime = "image/jpeg" if suffix in ("jpg", "jpeg") else f"image/{suffix}"
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


def person_data_url(which: int, override: "Path | None") -> str:
    """A real photo (`--person`) or a synthetic 'standing person' -- a simple
    full/half-body figure so the automatic masker has a plausible body to mask."""
    if override is not None:
        return _file_data_url(override)
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (384, 640), "#dfe6ee")
    draw = ImageDraw.Draw(image)
    cx = 192
    skin, shirt, pants = "#e2b48c", ("#4a6fa5" if which == 1 else "#8a4a4a"), "#33384a"
    draw.ellipse([cx - 46, 40, cx + 46, 132], fill=skin)               # head
    draw.rectangle([cx - 80, 150, cx + 80, 380], fill=shirt)           # torso / top
    draw.rectangle([cx - 78, 150, cx - 40, 360], fill=shirt)           # left arm
    draw.rectangle([cx + 40, 150, cx + 78, 360], fill=shirt)           # right arm
    draw.rectangle([cx - 70, 380, cx - 6, 600], fill=pants)            # left leg
    draw.rectangle([cx + 6, 380, cx + 70, 600], fill=pants)            # right leg
    return _data_url(image)


def garment_data_url(which: int, override: "Path | None") -> str:
    """A real garment (`--garment`) or a synthetic flat-lay garment on white."""
    if override is not None:
        return _file_data_url(override)
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (384, 512), "white")
    draw = ImageDraw.Draw(image)
    if which == 1:  # a T-shirt
        draw.polygon([(120, 90), (264, 90), (320, 150), (280, 200), (264, 160),
                      (264, 420), (120, 420), (120, 160), (104, 200), (64, 150)],
                     fill="#c0392b")
    else:  # trousers
        draw.polygon([(150, 80), (234, 80), (250, 460), (206, 460), (192, 220),
                      (178, 460), (134, 460)], fill="#2c3e50")
    return _data_url(image)


def painted_mask_data_url(person_url: str) -> str:
    """A synthetic 'painted' mask for the manual fallback: a white torso block on
    a black canvas at the person image's resolution."""
    from PIL import Image, ImageDraw

    data = base64.b64decode(person_url.split(",", 1)[1])
    with Image.open(io.BytesIO(data)) as img:
        width, height = img.size
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    draw.rectangle([int(width * 0.28), int(height * 0.22), int(width * 0.72), int(height * 0.60)], fill=255)
    return _data_url(mask.convert("RGB"))


def show_vram(client) -> "tuple[float, list]":
    status = client.get("/api/models/status").json()
    res = client.get("/api/resources").json()
    print(
        f"    [vram] Model-Manager estimate {status['estimated_vram_gb']:.2f}GB "
        f"(loaded: {status['loaded_models'] or 'none'}); "
        f"meter used {res['vram']['used_gb']:.2f}/{res['vram']['total_gb']:.2f}GB"
    )
    return float(status["estimated_vram_gb"]), list(status["loaded_models"])


def run_tryon_case(client, label: str, payload: dict, checks: dict) -> dict:
    rule(f"TRY-ON :: {label}")
    print(f"  POST /api/image_studio/tryon  (category={payload.get('category')}, "
          f"mask={'manual' if payload.get('mask') else 'auto'})")
    response = client.post("/api/image_studio/tryon", json=payload)
    if response.status_code != 200:
        raise SystemExit(f"FAIL {label}: HTTP {response.status_code} {response.text}")
    job_id = response.json()["id"]
    print(f"  job {job_id} started; VRAM after acquire:")
    show_vram(client)

    if not jobs.join(job_id, timeout=900.0):
        raise SystemExit(f"FAIL {label}: job did not finish in time")
    final = client.get(f"/api/image_studio/job/{job_id}").json()
    if final["status"] != "complete":
        raise SystemExit(f"FAIL {label}: status={final['status']} error={final.get('error')}")

    meta = final["meta"]
    from PIL import Image

    img = final["images"][0]
    data = base64.b64decode(img["data_url"].split(",", 1)[1])
    with Image.open(io.BytesIO(data)) as decoded:
        size = decoded.size
    print(f"  -> {len(final['images'])} image(s); first {decoded.format} {size}")
    print(f"     mode={final['mode']} base={meta.get('base')!r} "
          f"category={meta.get('category')!r} mask_source={meta.get('mask_source')!r}")

    est = float(meta.get("est_vram_gb", 0.0))
    mm_peak, loaded = show_vram(client)
    print(f"  PEAK VRAM (estimate) {est:.2f}GB  {'OK <16GB' if est < VRAM_LIMIT_GB else 'OVER 16GB!'}")
    if est >= VRAM_LIMIT_GB or mm_peak >= VRAM_LIMIT_GB:
        raise SystemExit(f"FAIL {label}: peak VRAM (est {est:.2f} / MM {mm_peak:.2f}) >= {VRAM_LIMIT_GB}GB")
    if loaded != [TRYON_KEY]:
        raise SystemExit(f"FAIL {label}: expected only the Fill base '{TRYON_KEY}' resident, got {loaded}")
    if checks.get("category") and meta.get("category") != checks["category"]:
        raise SystemExit(f"FAIL {label}: category={meta.get('category')} != {checks['category']}")
    if checks.get("mask_source") and meta.get("mask_source") != checks["mask_source"]:
        raise SystemExit(f"FAIL {label}: mask_source={meta.get('mask_source')} != {checks['mask_source']}")
    print(f"  OK {label}: CatVTON try-on complete on the Fill base + LoRA, <16GB")
    return final


def run_mask_preview(client, person_url: str, category: str) -> None:
    rule("TRY-ON :: mask (auto-detect preview, loads NO Fill base)")
    before = client.get("/api/models/status").json()
    response = client.post(
        "/api/image_studio/tryon/mask",
        json={"person_image": person_url, "category": category},
    )
    if response.status_code != 200:
        raise SystemExit(f"FAIL mask: HTTP {response.status_code} {response.text}")
    body = response.json()
    from PIL import Image

    data = base64.b64decode(body["mask"].split(",", 1)[1])
    with Image.open(io.BytesIO(data)) as mask:
        white = sum(1 for px in mask.convert("L").tobytes() if px > 200)
        total = mask.size[0] * mask.size[1]
    print(f"  -> mask {body['width']}x{body['height']} category={body['category']!r}; "
          f"white(clothing) pixels {white}/{total} ({100 * white / total:.1f}%)")
    after = client.get("/api/models/status").json()
    if after["loaded_models"] != before["loaded_models"]:
        raise SystemExit(f"FAIL mask: the preview loaded a model {after['loaded_models']} "
                         f"(it must load nothing)")
    if not (0 < white < total):
        raise SystemExit("FAIL mask: expected a real clothing region (some but not all white)")
    print("  OK mask: a real agnostic mask returned, NO model loaded (truly lazy)")


def run_designer(client, garment_prompt: str, person_url: str) -> None:
    rule("TRY-ON :: designer (Generate T2I garment -> try it on)")
    print(f"  POST /api/image_studio/generate  (design: {garment_prompt!r})")
    gen = client.post(
        "/api/image_studio/generate",
        json={"mode": "t2i", "prompt": garment_prompt + config.IMAGE_STUDIO_TRYON_GARMENT_PROMPT_SUFFIX},
    )
    if gen.status_code != 200:
        raise SystemExit(f"FAIL designer: generate HTTP {gen.status_code} {gen.text}")
    gen_id = gen.json()["id"]
    if not jobs.join(gen_id, timeout=900.0):
        raise SystemExit("FAIL designer: garment generation did not finish")
    gen_final = client.get(f"/api/image_studio/job/{gen_id}").json()
    if gen_final["status"] != "complete" or not gen_final["images"]:
        raise SystemExit(f"FAIL designer: garment generation status={gen_final['status']}")
    designed_garment = gen_final["images"][0]["data_url"]
    print(f"  designed garment ({gen_final['meta'].get('base')}); feeding into try-on…")
    # One click in the UI moves the designed garment into the garment slot; here we
    # just pass it straight into the try-on call.
    run_tryon_case(
        client, "designer -> tryon",
        {"person_image": person_url, "garment_image": designed_garment, "category": "upper"},
        {"category": "upper", "mask_source": "auto"},
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "case",
        choices=["p1g1", "p1g2", "p2g1", "p2g2", "manual", "mask", "designer", "all"],
        help="which case to run",
    )
    parser.add_argument("--person", type=Path, default=None, help="use a real person photo")
    parser.add_argument("--garment", type=Path, default=None, help="use a real garment photo")
    parser.add_argument("--slow", action="store_true",
                        help="mock mode: pause between simulated steps so progress is visible")
    args = parser.parse_args()

    if args.slow:
        config.COMFY_MOCK_STEP_DELAY_S = 0.1

    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001
    from fastapi.testclient import TestClient
    from backend.main import app

    manager = model_manager.get_manager()
    manager.release_all()

    print(f"EXECUTION_MODE={config.EXECUTION_MODE}, "
          f"component_mode('comfy')={config.component_mode('comfy')}, "
          f"component_mode('tryon_mask')={config.component_mode('tryon_mask')}")

    p1 = person_data_url(1, args.person)
    p2 = person_data_url(2, args.person)
    g1 = garment_data_url(1, args.garment)
    g2 = garment_data_url(2, args.garment)

    # (alias, kind, args) -- "kind" routes to the matching runner.
    cases = {
        "p1g1": ("tryon", {"person_image": p1, "garment_image": g1, "category": "upper"},
                 {"category": "upper", "mask_source": "auto"}),
        "p1g2": ("tryon", {"person_image": p1, "garment_image": g2, "category": "overall"},
                 {"category": "overall", "mask_source": "auto"}),
        "p2g1": ("tryon", {"person_image": p2, "garment_image": g1, "category": "upper"},
                 {"category": "upper", "mask_source": "auto"}),
        "p2g2": ("tryon", {"person_image": p2, "garment_image": g2, "category": "lower"},
                 {"category": "lower", "mask_source": "auto"}),
        "manual": ("tryon", {"person_image": p1, "garment_image": g1, "category": "upper",
                             "mask": painted_mask_data_url(p1)},
                   {"category": "upper", "mask_source": "manual"}),
        "mask": ("mask", None, None),
        "designer": ("designer", None, None),
    }
    order = ["p1g1", "p1g2", "p2g1", "p2g2", "manual", "mask", "designer"]
    wanted = order if args.case == "all" else [args.case]

    with TestClient(app) as client:
        client.post("/api/products/image_studio/activate")
        for alias in wanted:
            kind, payload, checks = cases[alias]
            if kind == "tryon":
                run_tryon_case(client, alias, payload, checks)
            elif kind == "mask":
                run_mask_preview(client, p1, "upper")
            elif kind == "designer":
                run_designer(client, "a red silk evening dress", p2)
            # Leave the product between cases so each peak is from a clean baseline.
            client.post("/api/session/wipe", json={"product_id": PRODUCT_ID})

    manager.release_all()
    print("\nOK: try-on matrix complete. In mock mode the images are Pillow "
          "placeholders, the auto mask is a geometric Pillow mask, and the VRAM "
          "figures are ESTIMATES; run with OFFLINE_AI_EXECUTION_MODE=real on the "
          "GPU box for real try-on renders + real masking + real VRAM "
          "(DV-097..DV-102).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
