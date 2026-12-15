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

Several cases can be named at once (`p1g1 p2g2 designer`); they run in that
order in one process.

Options for real-hardware runs:

    --timeout S          seconds to wait for each job (default 1800, KI-090: a
                         cold Fill load can pass the old fixed 900 s); also
                         raises the driver's per-prompt limit
                         (COMFY_EXECUTION_TIMEOUT_S) to match, in this process only
    --seed N             the sampler seed for every job (the try-on API has no
                         seed field, so this pins the service's random edit seed
                         in this process; default: random)
    --person P / --person2 P     real photos of person 1 / person 2 (without
                         --person2, person 2 is --person too, as before)
    --garment P / --garment2 P   real garment photos (likewise)
    --garment2-category C        the category of garment 2 in p1g2 and p2g2
                         (default: overall for p1g2, lower for p2g2, as before)
    --masks DIR          painted masks, one per person and category, named
                         person1_upper.png, person2_lower.png, ... (white = the
                         region to regenerate). With it, every try-on case uses
                         its person's painted mask (mask_source manual) instead
                         of the automatic one. On the card, use it: the
                         automatic mask is KI-049, won't fix (2026-12-15)
    --design-prompt TEXT / --design-category C   the designer case's garment
                         prompt (default "a red silk evening dress") and the
                         category it is tried on as (default upper)
    --out DIR            save each case's result, the inputs, the painted mask
                         and the job meta there

Each try-on case drives the real `POST /api/image_studio/tryon` endpoint (so the
Model Manager service policy + `backend/comfy_driver.py` run for real), polls the
job to completion, and prints the result size, the mask source (auto/manual), the
garment category, the job time and the **peak VRAM** estimate. Every run asserts
the FLUX.1-Fill base (`image_inpaint`) is the ONLY thing resident (the CatVTON
LoRA attaches inside the workflow) and peak VRAM < 16GB. `mask` asserts the
preview returns a real mask while loading NOTHING; `designer` runs the Generate
T2I recipe then feeds the garment into try-on.

The design doc (`01_PROJECT_DESIGN.md` §4.2b): FLUX.1-Fill-dev fp8 + the
**CatVTON-Flux LoRA** + mask/densepose prep; the risk register prefers CatVTON
over IDM-VTON on 16GB (a small LoRA vs ~40GB full weights).

Sandbox (`EXECUTION_MODE="mock"`): no GPU, no ComfyUI, no weights -- every image
is a Pillow placeholder, the auto mask is a geometric Pillow mask, and the VRAM
figures are ESTIMATES. On the GPU box set `OFFLINE_AI_COMPONENT_MODES=comfy=real`
(the real automatic mask, `tryon_mask=real`, will not run: KI-049 was closed as
won't fix on 2026-12-15 and the page offers only the painted mask; pass
`--masks`. With `tryon_mask` mock, "auto" is the geometric mask) and look at the saved results
-- rows DV-097..DV-102 in `docs/DEFERRED_VERIFICATION.md`, where the REAL try-on
quality + masking + peak VRAM are checked against `nvidia-smi`.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

# Allow `python scripts/test_tryon.py ...` from the repo root without install.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import config, model_manager, resource_monitor  # noqa: E402
from backend.products.image_studio import jobs  # noqa: E402

PRODUCT_ID = "image_studio"
VRAM_LIMIT_GB = 16.0
TRYON_KEY = config.IMAGE_STUDIO_TRYON_KEY
DEFAULT_TIMEOUT_S = 1800.0
CASES = ["p1g1", "p1g2", "p2g1", "p2g2", "manual", "mask", "designer"]
DEFAULT_DESIGN_PROMPT = "a red silk evening dress"


def rule(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}", flush=True)


def _data_url(image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _file_data_url(image_path: Path) -> str:
    data = image_path.read_bytes()
    suffix = image_path.suffix.lower().lstrip(".") or "png"
    mime = "image/jpeg" if suffix in ("jpg", "jpeg") else f"image/{suffix}"
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


def _decode(data_url: str) -> bytes:
    return base64.b64decode(data_url.split(",", 1)[1])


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

    with Image.open(io.BytesIO(_decode(person_url))) as img:
        width, height = img.size
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    draw.rectangle([int(width * 0.28), int(height * 0.22), int(width * 0.72), int(height * 0.60)], fill=255)
    return _data_url(mask.convert("RGB"))


def mask_file(masks_dir: Path, person: int, category: str) -> Path:
    """The painted mask for one person and category in `--masks DIR`."""
    path = masks_dir / f"person{person}_{category}.png"
    if not path.is_file():
        raise SystemExit(f"FAIL: --masks has no {path.name} (needed for person {person}, "
                         f"category {category})")
    return path


def raise_comfy_execution_timeout(config_module, timeout: float) -> float:
    """Let one ComfyUI prompt run as long as ``--timeout`` allows (KI-090, KI-103):
    raise ``COMFY_EXECUTION_TIMEOUT_S`` to ``timeout`` for this process, never
    lower it, and return the value in force (the same helper as test_generate.py)."""
    if timeout > config_module.COMFY_EXECUTION_TIMEOUT_S:
        config_module.COMFY_EXECUTION_TIMEOUT_S = timeout
    return config_module.COMFY_EXECUTION_TIMEOUT_S


def pin_edit_seed(seed: Optional[int]):
    """Make the service's random edit seed (`_edit_seed`, used by try-on, which
    has no seed field) return `seed`; returns the original so it can be put back.
    `None` leaves it random."""
    from backend.products.image_studio import service

    original = service._edit_seed  # noqa: SLF001
    if seed is not None:
        service._edit_seed = lambda: int(seed)  # noqa: SLF001
    return original


def show_vram(client) -> "tuple[float, list]":
    status = client.get("/api/models/status").json()
    res = client.get("/api/resources").json()
    print(
        f"    [vram] Model-Manager estimate {status['estimated_vram_gb']:.2f}GB "
        f"(loaded: {status['loaded_models'] or 'none'}); "
        f"meter used {res['vram']['used_gb']:.2f}/{res['vram']['total_gb']:.2f}GB",
        flush=True,
    )
    return float(status["estimated_vram_gb"]), list(status["loaded_models"])


def save_case(out: "Path | None", label: str, payload: dict, final: dict) -> None:
    """Write the result, the inputs, any painted mask and the meta to `out`."""
    if out is None:
        return
    out.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
    for i, img in enumerate(final["images"]):
        suffix = "" if i == 0 else f"_{i}"
        (out / f"{stem}_result{suffix}.png").write_bytes(_decode(img["data_url"]))
    (out / f"{stem}_person.png").write_bytes(_decode(payload["person_image"]))
    (out / f"{stem}_garment.png").write_bytes(_decode(payload["garment_image"]))
    if payload.get("mask"):
        (out / f"{stem}_mask.png").write_bytes(_decode(payload["mask"]))
    (out / f"{stem}_meta.json").write_text(
        json.dumps({"status": final["status"], "phase": final.get("phase"),
                    "meta": final["meta"]}, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"  saved {stem}_result.png (+ inputs, meta) to {out}", flush=True)


def run_tryon_case(client, label: str, payload: dict, checks: dict, *,
                   timeout: float = DEFAULT_TIMEOUT_S, out: "Path | None" = None) -> dict:
    rule(f"TRY-ON :: {label}")
    print(f"  POST /api/image_studio/tryon  (category={payload.get('category')}, "
          f"mask={'manual' if payload.get('mask') else 'auto'})", flush=True)
    started = time.time()
    response = client.post("/api/image_studio/tryon", json=payload)
    if response.status_code != 200:
        raise SystemExit(f"FAIL {label}: HTTP {response.status_code} {response.text}")
    job_id = response.json()["id"]
    print(f"  job {job_id} started {started:.0f}; VRAM after acquire:", flush=True)
    show_vram(client)

    if not jobs.join(job_id, timeout=timeout):
        raise SystemExit(f"FAIL {label}: job did not finish within {timeout:.0f}s (raise --timeout)")
    final = client.get(f"/api/image_studio/job/{job_id}").json()
    if final["status"] != "complete":
        raise SystemExit(f"FAIL {label}: status={final['status']} error={final.get('error')}")

    meta = final["meta"]
    from PIL import Image

    img = final["images"][0]
    with Image.open(io.BytesIO(_decode(img["data_url"]))) as decoded:
        size = decoded.size
        fmt = decoded.format
    print(f"  -> {len(final['images'])} image(s); first {fmt} {size}; "
          f"job {time.time() - started:.0f}s (end {time.time():.0f})", flush=True)
    print(f"     mode={final['mode']} base={meta.get('base')!r} "
          f"category={meta.get('category')!r} mask_source={meta.get('mask_source')!r}", flush=True)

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
    save_case(out, label, payload, final)
    print(f"  OK {label}: CatVTON try-on complete on the Fill base + LoRA, <16GB", flush=True)
    return final


def run_mask_preview(client, person_url: str, category: str, *, out: "Path | None" = None) -> None:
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

    with Image.open(io.BytesIO(_decode(body["mask"]))) as mask:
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
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / f"mask_preview_{category}.png").write_bytes(_decode(body["mask"]))
    print("  OK mask: a real agnostic mask returned, NO model loaded (truly lazy)")


def run_designer(client, garment_prompt: str, person_url: str, *, category: str = "upper",
                 mask: Optional[str] = None, seed: Optional[int] = None,
                 timeout: float = DEFAULT_TIMEOUT_S, out: "Path | None" = None) -> None:
    rule("TRY-ON :: designer (Generate T2I garment -> try it on)")
    print(f"  POST /api/image_studio/generate  (design: {garment_prompt!r})", flush=True)
    started = time.time()
    request = {"mode": "t2i", "prompt": garment_prompt + config.IMAGE_STUDIO_TRYON_GARMENT_PROMPT_SUFFIX}
    if seed is not None:
        request["seed"] = seed
    gen = client.post("/api/image_studio/generate", json=request)
    if gen.status_code != 200:
        raise SystemExit(f"FAIL designer: generate HTTP {gen.status_code} {gen.text}")
    gen_id = gen.json()["id"]
    if not jobs.join(gen_id, timeout=timeout):
        raise SystemExit(f"FAIL designer: garment generation did not finish within {timeout:.0f}s")
    gen_final = client.get(f"/api/image_studio/job/{gen_id}").json()
    if gen_final["status"] != "complete" or not gen_final["images"]:
        raise SystemExit(f"FAIL designer: garment generation status={gen_final['status']}")
    designed_garment = gen_final["images"][0]["data_url"]
    print(f"  designed garment ({gen_final['meta'].get('base')}) in {time.time() - started:.0f}s "
          f"(end {time.time():.0f}); VRAM before the try-on:", flush=True)
    show_vram(client)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "designer_designed_garment.png").write_bytes(_decode(designed_garment))
    # One click in the UI moves the designed garment into the garment slot; here we
    # just pass it straight into the try-on call.
    payload = {"person_image": person_url, "garment_image": designed_garment, "category": category}
    if mask:
        payload["mask"] = mask
    run_tryon_case(
        client, "designer -> tryon", payload,
        {"category": category, "mask_source": "manual" if mask else "auto"},
        timeout=timeout, out=out,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("case", nargs="+", choices=[*CASES, "all"], help="which case(s) to run")
    parser.add_argument("--person", type=Path, default=None, help="person 1 photo (and person 2 without --person2)")
    parser.add_argument("--person2", type=Path, default=None, help="person 2 photo")
    parser.add_argument("--garment", type=Path, default=None, help="garment 1 photo (and garment 2 without --garment2)")
    parser.add_argument("--garment2", type=Path, default=None, help="garment 2 photo")
    parser.add_argument("--garment2-category", default=None,
                        help="category of garment 2 (default: overall for p1g2, lower for p2g2)")
    parser.add_argument("--masks", type=Path, default=None, metavar="DIR",
                        help="painted masks person{1,2}_{upper,lower,overall}.png")
    parser.add_argument("--design-prompt", default=DEFAULT_DESIGN_PROMPT)
    parser.add_argument("--design-category", default="upper")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, metavar="S")
    parser.add_argument("--out", type=Path, default=None, metavar="DIR")
    parser.add_argument("--slow", action="store_true",
                        help="mock mode: pause between simulated steps so progress is visible")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.slow:
        config.COMFY_MOCK_STEP_DELAY_S = 0.1

    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001
    from fastapi.testclient import TestClient
    from backend.main import app

    manager = model_manager.get_manager()
    manager.release_all()

    saved_timeout = config.COMFY_EXECUTION_TIMEOUT_S
    exec_timeout = raise_comfy_execution_timeout(config, args.timeout)
    original_seed = pin_edit_seed(args.seed)
    print(f"EXECUTION_MODE={config.EXECUTION_MODE}, "
          f"component_mode('comfy')={config.component_mode('comfy')}, "
          f"component_mode('tryon_mask')={config.component_mode('tryon_mask')}, "
          f"timeout={args.timeout:.0f}s (per ComfyUI prompt {exec_timeout:.0f}s), "
          f"seed={args.seed if args.seed is not None else 'random'}, "
          f"masks={'painted (' + str(args.masks) + ')' if args.masks else 'auto'}", flush=True)

    p1 = person_data_url(1, args.person)
    p2 = person_data_url(2, args.person2 or args.person)
    g1 = garment_data_url(1, args.garment)
    g2 = garment_data_url(2, args.garment2 or args.garment)
    g2_cat_p1 = args.garment2_category or "overall"
    g2_cat_p2 = args.garment2_category or "lower"
    persons = {1: p1, 2: p2}

    def tryon_case(person: int, garment: str, category: str) -> tuple:
        payload = {"person_image": persons[person], "garment_image": garment, "category": category}
        source = "auto"
        if args.masks is not None:
            payload["mask"] = _file_data_url(mask_file(args.masks, person, category))
            source = "manual"
        return ("tryon", payload, {"category": category, "mask_source": source})

    manual_mask = (_file_data_url(mask_file(args.masks, 1, "upper")) if args.masks is not None
                   else painted_mask_data_url(p1))
    # (alias, kind, args) -- "kind" routes to the matching runner.
    cases = {
        "p1g1": tryon_case(1, g1, "upper"),
        "p1g2": tryon_case(1, g2, g2_cat_p1),
        "p2g1": tryon_case(2, g1, "upper"),
        "p2g2": tryon_case(2, g2, g2_cat_p2),
        "manual": ("tryon", {"person_image": p1, "garment_image": g1, "category": "upper",
                             "mask": manual_mask},
                   {"category": "upper", "mask_source": "manual"}),
        "mask": ("mask", None, None),
        "designer": ("designer", None, None),
    }
    wanted = []
    for name in args.case:
        for alias in (CASES if name == "all" else [name]):
            if alias not in wanted:
                wanted.append(alias)

    try:
        with TestClient(app) as client:
            client.post("/api/products/image_studio/activate")
            for alias in wanted:
                kind, payload, checks = cases[alias]
                if kind == "tryon":
                    run_tryon_case(client, alias, payload, checks, timeout=args.timeout, out=args.out)
                elif kind == "mask":
                    run_mask_preview(client, p1, "upper", out=args.out)
                elif kind == "designer":
                    design_mask = (_file_data_url(mask_file(args.masks, 2, args.design_category))
                                   if args.masks is not None else None)
                    run_designer(client, args.design_prompt, p2, category=args.design_category,
                                 mask=design_mask, seed=args.seed, timeout=args.timeout, out=args.out)
                # Leave the product between cases so each peak is from a clean baseline.
                client.post("/api/session/wipe", json={"product_id": PRODUCT_ID})
    finally:
        config.COMFY_EXECUTION_TIMEOUT_S = saved_timeout
        from backend.products.image_studio import service

        service._edit_seed = original_seed  # noqa: SLF001
        manager.release_all()

    print("\nOK: try-on matrix complete. In mock mode the images are Pillow "
          "placeholders, the auto mask is a geometric Pillow mask, and the VRAM "
          "figures are ESTIMATES; on the GPU box run with comfy=real "
          "for real try-on renders + real VRAM (DV-097..DV-102).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
