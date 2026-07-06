"""Task 2.5 mock-mode demo: sketch-to-image + style transfer on Flux GGUF Q5_K_S.

Run from the repo root (works in the sandbox -- no GPU, no weights, no ComfyUI):

    python scripts/demo_sketch_style.py

It drives the live backend through the same `/api/image_studio/{sketch,style}`
calls `frontend/js/image_studio.js` makes, and narrates the control-heavy path
the "One Model & Format Rule" prescribes (`01_PROJECT_DESIGN.md` §4.2b / §4.3):

1. **sketch-to-image** -- a synthetic "room sketch" -> a render, on Flux GGUF
   **Q5_K_S** + a line ControlNet (MistoLine for architecture) with an MLSD
   preprocessor. Single ControlNet pass; the VRAM meter shows only the Q5_K_S
   control base (fp8 would bust 16GB with a ControlNet -- that's the whole reason
   this task is on GGUF).
2. **style transfer, single pass** -- a content image + a style prompt on Q5_K_S
   + Union ControlNet (soft-edge structure), no reference image.
3. **style transfer, SEQUENTIAL passes** -- add a style-reference image and the
   ControlNet + IP-Adapter would stack; at 1024px they instead run as two passes
   (structure, then style, with ComfyUI's VRAM freed between them) so peak VRAM =
   base + max(one control model) instead of base + both. The demo prints the
   would-be stacked estimate (~13-15GB, the design's prediction) next to the
   actual sequential peak (~13GB) -- both < 16GB.
4. **Q4_K_M OOM fallback** -- raising the resolution past the Q5_K_S OOM edge
   forces the mock to OOM on Q5_K_S; the SAME recipe recovers on the lighter
   Q4_K_M quant (a `unet_name` swap, not a second recipe).

Everything runs against the real FastAPI app via `TestClient`. In mock mode the
images are Pillow placeholders and the VRAM figures are ESTIMATES from config
component footprints; the routing, Model-Manager lazy-load + service-policy
unload, the sequential-pass orchestration, and the OOM->Q4_K_M fallback are all
REAL code paths. The real renders + measured VRAM land on the GPU box (Phase 8;
`docs/DEFERRED_VERIFICATION.md` DV-090..DV-096).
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


def rule(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def room_sketch() -> str:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (768, 512), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle([60, 60, 708, 452], outline="black", width=3)
    draw.line([60, 300, 708, 300], fill="black", width=2)
    draw.rectangle([420, 150, 620, 300], outline="black", width=2)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def swatch(colour: str = "midnightblue") -> str:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (512, 512), colour)
    draw = ImageDraw.Draw(image)
    for i, c in enumerate(("gold", "orangered", "teal")):
        draw.ellipse([40 + i * 70, 40 + i * 70, 300 + i * 40, 300 + i * 40], outline=c, width=16)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def vram_line(client) -> str:
    status = client.get("/api/models/status").json()
    return (f"VRAM meter: {status['estimated_vram_gb']:.2f}GB "
            f"(loaded: {status['loaded_models'] or 'none'})")


def run(client, label: str, path: str, payload: dict) -> dict:
    print(f"\n-- {label}")
    print(f"   POST {path}")
    response = client.post(path, json=payload)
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
    img = final["images"][0]
    data = base64.b64decode(img["data_url"].split(",", 1)[1])
    from PIL import Image

    with Image.open(io.BytesIO(data)) as decoded:
        size = decoded.size
    print(f"   -> complete: {len(final['images'])} image {decoded.format} {size}; "
          f"base={meta.get('base')}")
    if meta.get("sequential_passes"):
        print(f"      SEQUENTIAL passes (stacked_at_1024={meta.get('stacked_at_1024')}, "
              f"freed_between_passes={meta.get('freed_between_passes')}):")
        for p in meta.get("passes", []):
            print(f"        - {p['name']:10s} on {p['base']}: est {p['est_vram_gb']:.2f}GB")
        print(f"      would-be STACKED (one pass): {meta.get('est_stacked_vram_gb')}GB  "
              f"->  SEQUENTIAL peak: {meta.get('est_peak_vram_gb')}GB")
    else:
        print(f"      single pass; est peak VRAM {meta.get('est_peak_vram_gb')}GB")
    print(f"      {vram_line(client)}")
    return final


def main() -> int:
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001
    from backend.main import app

    manager = model_manager.get_manager()
    manager.release_all()

    rule("Task 2.5 -- control-heavy tasks on Flux GGUF Q5_K_S (sketch + style)")
    print(f"EXECUTION_MODE={config.EXECUTION_MODE}, "
          f"component_mode('comfy')={config.component_mode('comfy')}")
    print("The format rule (§4.3): fp8 + a ControlNet busts 16GB, so sketch/style")
    print("run on GGUF Q5_K_S; a ControlNet + IP-Adapter stack at 1024px runs as")
    print("SEQUENTIAL passes; Q4_K_M is the OOM fallback.")
    b = config.IMAGE_STUDIO_CN_Q5KS_BASE_VRAM_GB
    cn = config.IMAGE_STUDIO_CN_CONTROLNET_VRAM_GB
    ip = config.IMAGE_STUDIO_CN_IPADAPTER_VRAM_GB
    print(f"VRAM estimate model: Q5_K_S base {b}GB + ControlNet {cn}GB + IP-Adapter "
          f"{ip}GB\n  stacked-in-one-pass = {b + cn + ip:.1f}GB (design ~13-15GB); "
          f"sequential peak = {b + max(cn, ip):.1f}GB; both < 16GB.")

    sketch = room_sketch()

    with TestClient(app) as client:
        client.post("/api/products/image_studio/activate")
        print(f"\nOpened Image Studio (no model loaded yet) -> {vram_line(client)}")

        rule("1) Sketch -> Image  (Q5_K_S + MistoLine + MLSD, single ControlNet pass)")
        run(client, "a rough room sketch -> a coherent render", "/api/image_studio/sketch",
            {"image": sketch, "prompt": "a warm sunlit modern living room, photorealistic",
             "control": "mistoline", "preprocessor": "mlsd"})

        rule("2) Style transfer, single pass  (Q5_K_S + Union ControlNet, no reference)")
        run(client, "content + style prompt (structure preserved)", "/api/image_studio/style",
            {"image": sketch, "prompt": "an impressionist oil painting, thick brush strokes",
             "structure": "softedge"})

        rule("3) Style transfer, SEQUENTIAL passes  (+ style reference -> IP-Adapter @1024)")
        run(client, "ControlNet pass, then IP-Adapter pass (never co-resident)",
            "/api/image_studio/style",
            {"image": sketch, "prompt": "a watercolour painting", "structure": "depth",
             "style_reference": swatch(), "width": 1024, "height": 1024})

        rule("4) Q4_K_M OOM fallback  (raise resolution past the Q5_K_S OOM edge)")
        run(client, "Q5_K_S OOMs -> the SAME recipe recovers on Q4_K_M",
            "/api/image_studio/style",
            {"image": sketch, "prompt": "a watercolour painting", "style_reference": swatch(),
             "width": config.IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX,
             "height": config.IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX})

        print("\nLeaving Image Studio (service policy unloads the control base)…")
        client.post("/api/session/wipe", json={"product_id": "image_studio"})
        print(f"-> {vram_line(client)}")

    manager.release_all()
    rule("Demo complete")
    print("Every image above is a Pillow placeholder (mock mode); the routing,")
    print("Model-Manager lazy-load/unload, the sequential-pass orchestration, and")
    print("the Q5_K_S->Q4_K_M OOM fallback are REAL. Real renders + measured VRAM")
    print("are Phase-8 work on the GPU box (docs/DEFERRED_VERIFICATION.md).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
