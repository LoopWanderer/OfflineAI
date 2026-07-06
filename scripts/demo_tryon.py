"""Task 2.6 mock-mode demo: virtual Try-On (CatVTON-Flux on FLUX.1-Fill-dev).

Run from the repo root (works in the sandbox -- no GPU, no weights, no ComfyUI):

    python scripts/demo_tryon.py

It drives the live backend through the same `/api/image_studio/tryon` and
`/api/image_studio/tryon/mask` calls `frontend/js/image_studio.js` makes, and
narrates the try-on flow the design prescribes (`01_PROJECT_DESIGN.md` §4.2b):

1. **automatic mask** -- POST /tryon/mask detects the clothing region on the
   person photo and returns the agnostic mask, loading NO Flux base (the design's
   "automatic first"). In the sandbox this is a geometric Pillow mask; on the GPU
   it is the SCHP+DensePose agnostic mask.
2. **try-on (auto)** -- person + garment -> the garment worn, on FLUX.1-Fill-dev
   fp8 + the **CatVTON-Flux LoRA** (a small LoRA, not ~40GB of IDM-VTON weights --
   the risk register prefers CatVTON on 16GB). The meter shows only the ~11GB Fill
   base; < 16GB throughout.
3. **manual mask fallback** -- a painted mask (the Task 2.4 canvas) is used
   directly instead of auto-detecting.
4. **clothes designer** -- generate a garment via the Generate T2I recipe, then
   feed it into try-on in one click.

Every image is written to `scripts/_demo_out/tryon/` so you can open the geometric
agnostic mask + the placeholder results. In mock mode the try-on renders are
Pillow placeholders and the VRAM figures are ESTIMATES; the routing, the
mask/densepose prep contract, the Model-Manager lazy-load + service-policy unload,
and the CatVTON masked-inpaint plumbing are REAL code paths. Real try-on quality +
measured VRAM land on the GPU box (Phase 8; docs/DEFERRED_VERIFICATION.md
DV-097..DV-102).
"""

from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from backend import config, model_manager, resource_monitor  # noqa: E402
from backend.products.image_studio import jobs  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "_demo_out" / "tryon"


def rule(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def _data_url(image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def standing_person(top_colour: str = "#4a6fa5") -> str:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (384, 640), "#dfe6ee")
    draw = ImageDraw.Draw(image)
    cx = 192
    draw.ellipse([cx - 46, 40, cx + 46, 132], fill="#e2b48c")
    draw.rectangle([cx - 80, 150, cx + 80, 380], fill=top_colour)
    draw.rectangle([cx - 70, 380, cx - 6, 600], fill="#33384a")
    draw.rectangle([cx + 6, 380, cx + 70, 600], fill="#33384a")
    return _data_url(image)


def flat_garment() -> str:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (384, 512), "white")
    draw = ImageDraw.Draw(image)
    draw.polygon([(120, 90), (264, 90), (320, 150), (280, 200), (264, 160),
                  (264, 420), (120, 420), (120, 160), (104, 200), (64, 150)], fill="#c0392b")
    return _data_url(image)


def painted_mask(person_url: str) -> str:
    from PIL import Image, ImageDraw

    data = base64.b64decode(person_url.split(",", 1)[1])
    with Image.open(io.BytesIO(data)) as img:
        w, h = img.size
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rectangle([int(w * 0.28), int(h * 0.22), int(w * 0.72), int(h * 0.60)], fill=255)
    return _data_url(mask.convert("RGB"))


def vram_line(client) -> str:
    status = client.get("/api/models/status").json()
    return (f"VRAM meter: {status['estimated_vram_gb']:.2f}GB "
            f"(loaded: {status['loaded_models'] or 'none'})")


def save_data_url(data_url: str, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = base64.b64decode(data_url.split(",", 1)[1])
    (OUT_DIR / name).write_bytes(data)
    print(f"      saved -> scripts/_demo_out/tryon/{name}")


def run_tryon(client, label: str, payload: dict, save_as: str) -> dict:
    print(f"\n-- {label}")
    print(f"   POST /api/image_studio/tryon  (category={payload.get('category')}, "
          f"mask={'manual' if payload.get('mask') else 'auto'})")
    response = client.post("/api/image_studio/tryon", json=payload)
    if response.status_code != 200:
        raise SystemExit(f"  FAIL: HTTP {response.status_code} {response.text}")
    job_id = response.json()["id"]
    print(f"   job {job_id} started -> {vram_line(client)}")
    if not jobs.join(job_id, timeout=120.0):
        raise SystemExit("  FAIL: job did not finish")
    final = client.get(f"/api/image_studio/job/{job_id}").json()
    if final["status"] != "complete":
        raise SystemExit(f"  FAIL: status={final['status']} error={final.get('error')}")
    meta = final["meta"]
    print(f"   -> complete: base={meta.get('base')} category={meta.get('category')} "
          f"mask_source={meta.get('mask_source')}; est peak {meta.get('est_vram_gb')}GB")
    print(f"      {vram_line(client)}")
    save_data_url(final["images"][0]["data_url"], save_as)
    return final


def main() -> int:
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001
    from backend.main import app

    manager = model_manager.get_manager()
    manager.release_all()

    rule("Task 2.6 -- virtual Try-On (CatVTON-Flux on FLUX.1-Fill-dev)")
    print(f"EXECUTION_MODE={config.EXECUTION_MODE}, "
          f"component_mode('comfy')={config.component_mode('comfy')}, "
          f"component_mode('tryon_mask')={config.component_mode('tryon_mask')}")
    print("§4.2b: FLUX.1-Fill-dev fp8 + the CatVTON-Flux LoRA + mask/densepose prep.")
    print("The risk register prefers CatVTON over IDM-VTON on 16GB: a small LoRA on")
    print(f"the Fill base ('{config.IMAGE_STUDIO_TRYON_KEY}') vs ~40GB of full weights.")

    person = standing_person()
    garment = flat_garment()

    with TestClient(app) as client:
        client.post("/api/products/image_studio/activate")
        print(f"\nOpened Image Studio (no model loaded yet) -> {vram_line(client)}")
        save_data_url(person, "person.png")
        save_data_url(garment, "garment.png")

        rule("1) Automatic mask -- detect the clothing region (loads NO Fill base)")
        preview = client.post(
            "/api/image_studio/tryon/mask",
            json={"person_image": person, "category": "upper"},
        )
        body = preview.json()
        print(f"   POST /api/image_studio/tryon/mask -> mask {body['width']}x{body['height']} "
              f"category={body['category']}")
        print(f"   {vram_line(client)}  (the preview is lazy -- nothing loaded)")
        save_data_url(body["mask"], "auto_mask.png")

        rule("2) Try-On (automatic mask) -- person + garment -> the garment worn")
        run_tryon(client, "auto-mask try-on on the Fill base + CatVTON LoRA",
                  {"person_image": person, "garment_image": garment, "category": "upper"},
                  "result_auto.png")

        rule("3) Manual mask fallback -- a painted mask (Task 2.4 canvas) is used directly")
        run_tryon(client, "manual-mask try-on",
                  {"person_image": person, "garment_image": garment, "category": "upper",
                   "mask": painted_mask(person)},
                  "result_manual.png")

        rule("4) Clothes designer -- generate a garment (T2I), then try it on in one click")
        design_prompt = "a green bomber jacket" + config.IMAGE_STUDIO_TRYON_GARMENT_PROMPT_SUFFIX
        print(f"   POST /api/image_studio/generate (t2i)  design={'a green bomber jacket'!r}")
        gen = client.post("/api/image_studio/generate", json={"mode": "t2i", "prompt": design_prompt})
        gen_id = gen.json()["id"]
        jobs.join(gen_id, timeout=120.0)
        gen_final = client.get(f"/api/image_studio/job/{gen_id}").json()
        designed = gen_final["images"][0]["data_url"]
        print(f"   designed a garment ({gen_final['meta'].get('base')}); feeding into try-on…")
        save_data_url(designed, "designed_garment.png")
        run_tryon(client, "try on the DESIGNED garment",
                  {"person_image": person, "garment_image": designed, "category": "upper"},
                  "result_designed.png")

        print("\nLeaving Image Studio (service policy unloads the Fill base)…")
        client.post("/api/session/wipe", json={"product_id": "image_studio"})
        print(f"-> {vram_line(client)}")

    manager.release_all()
    rule("Demo complete")
    print(f"Images written to {OUT_DIR} -- open auto_mask.png to see the geometric")
    print("agnostic mask (white = the clothing region try-on regenerates).")
    print("In mock mode the try-on renders are Pillow placeholders and the VRAM")
    print("figures are ESTIMATES; the routing, the mask/densepose prep contract, the")
    print("Model-Manager lazy-load/unload, and the CatVTON masked-inpaint plumbing")
    print("are REAL. Real try-on quality + measured VRAM are Phase-8 work on the GPU")
    print("box (docs/DEFERRED_VERIFICATION.md DV-097..DV-102).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
