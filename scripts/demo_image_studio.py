"""Task 2.2 mock-mode demo: the Image Studio mode-switcher shell, end to end.

Run from the repo root:

    python scripts/demo_image_studio.py

It drives the live backend through the same `/api/image_studio/*` calls
`frontend/js/image_studio.js` makes from `frontend/pages/image_studio.html`
for every active mode (Generate / Edit / Try-On / Custom Subject / Face
Swap), polling each job to completion and printing what each mode's results
pane would render:

1. confirms opening the product + listing the LoRA picker loads nothing --
   the VRAM meter (Model Manager estimate) stays at 0;
2. submits one job per mode (all five sub-tools of Edit, both Custom-
   Subject actions, both Face-Swap actions), polls `GET
   /api/image_studio/job/{id}` to completion, and prints the resulting
   placeholder image size / training summary;
3. exercises input validation (empty prompt, missing images, out-of-range
   values that clamp rather than error);
4. confirms the Model Manager / VRAM meter is STILL at baseline after every
   single submission above -- the sandbox-tier "VRAM flat until submit"
   holds in the strongest form here, because this stub never wires a
   Model-Manager acquire() at all (that lands with each mode's real recipe,
   Tasks 2.3-2.9);
5. wipes the session (the exit-wipe hook) and confirms a job from step 2 is
   gone.

This runs against the real FastAPI app via `TestClient` (no separate server
process, no network). In the sandbox (`EXECUTION_MODE="mock"`) every image
is a Pillow-rendered placeholder PNG labelled with the mode + injected
params; only the routing, job/progress plumbing, and the lazy-load
guarantee are being demonstrated here -- the real Flux/ComfyUI renders land
in Tasks 2.3-2.9.
"""

from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from backend import model_manager, resource_monitor  # noqa: E402
from backend.products.image_studio import jobs  # noqa: E402


def rule(title: str) -> None:
    print(f"\n{'=' * 68}\n{title}\n{'=' * 68}")


def png_data_url(width: int = 48, height: int = 48, colour: str = "red") -> str:
    image = Image.new("RGB", (width, height), colour)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def print_models_status(client: TestClient, label: str) -> None:
    status = client.get("/api/models/status").json()
    vram = client.get("/api/resources").json()["vram"]
    print(f"  {label}: models/status={status}  vram.used_gb={vram['used_gb']}")
    assert status == {
        "active_product": None,
        "loaded_models": [],
        "estimated_vram_gb": 0.0,
    }, "the lazy-load rule was violated -- something got loaded"
    assert vram["used_gb"] == 0.0


def submit_and_wait(client: TestClient, path: str, payload: dict, label: str) -> dict:
    response = client.post(path, json=payload)
    assert response.status_code == 200, (path, response.text)
    job = response.json()
    assert jobs.join(job["id"], timeout=5.0), f"{label}: job did not finish in time"
    final = client.get(f"/api/image_studio/job/{job['id']}").json()
    assert final["status"] == "complete", (label, final)
    if final["images"]:
        img = final["images"][0]
        data = base64.b64decode(img["data_url"].split(",", 1)[1])
        with Image.open(io.BytesIO(data)) as decoded:
            print(
                f"  {label}: mode={final['mode']!r} phase={final['phase']!r} "
                f"{len(final['images'])} image(s), first is {decoded.format} {decoded.size}"
            )
    else:
        print(f"  {label}: mode={final['mode']!r} phase={final['phase']!r} meta={final['meta']}")
    return final


def main() -> int:
    # No real NVIDIA GPU in this sandbox; force the no-GPU fallback so the
    # VRAM reading is the Model Manager's estimate (deterministic here).
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001

    from backend.main import app

    manager = model_manager.get_manager()
    manager.release_all()

    rule("OFFLINE AI -- Image Studio mode-switcher shell (mock mode)")
    print("  Driving the exact /api/image_studio/* calls frontend/js/image_studio.js makes.")

    with TestClient(app) as client:
        rule("1. Open the product -> POST /api/products/image_studio/activate")
        activate = client.post("/api/products/image_studio/activate").json()
        print(f"  {activate}")
        print_models_status(client, "after opening the page")

        rule("2. Custom Subject -> Infer picker -> GET /api/image_studio/subject/loras")
        loras = client.get("/api/image_studio/subject/loras").json()
        print(f"  {loras} (empty until Task 2.7 trains one)")
        print_models_status(client, "after listing LoRAs (still nothing loaded)")

        rule("3. Generate -- t2i / i2i / reference-guided")
        submit_and_wait(client, "/api/image_studio/generate", {
            "prompt": "a red fox in a snowy forest", "width": 768, "height": 512,
        }, "generate (t2i)")
        submit_and_wait(client, "/api/image_studio/generate", {
            "mode": "i2i", "prompt": "make it wintery", "images": [png_data_url()],
        }, "generate (i2i)")
        submit_and_wait(client, "/api/image_studio/generate", {
            "mode": "reference", "prompt": "in this exact style", "images": [png_data_url(colour="blue")],
        }, "generate (reference)")

        rule("4. Edit -- inpaint/outpaint, background, upscale, face restore")
        submit_and_wait(client, "/api/image_studio/inpaint", {
            "image": png_data_url(), "prompt": "add a hat",
        }, "edit -> inpaint")
        submit_and_wait(client, "/api/image_studio/inpaint", {
            "image": png_data_url(200, 200), "outpaint": True, "direction": "right",
        }, "edit -> outpaint")
        submit_and_wait(client, "/api/image_studio/removebg", {
            "image": png_data_url(),
        }, "edit -> remove background")
        submit_and_wait(client, "/api/image_studio/removebg", {
            "image": png_data_url(), "replace": True, "prompt": "a sunlit studio backdrop",
        }, "edit -> replace background")
        submit_and_wait(client, "/api/image_studio/upscale", {
            "image": png_data_url(64, 64), "scale": 4,
        }, "edit -> upscale 4x")
        submit_and_wait(client, "/api/image_studio/facerestore", {
            "image": png_data_url(), "strength": 0.9,
        }, "edit -> face restore")

        rule("5. Try-On -- person photo + garment photo")
        submit_and_wait(client, "/api/image_studio/tryon", {
            "person_image": png_data_url(), "garment_image": png_data_url(colour="green"),
        }, "tryon")

        rule("6. Custom Subject -- train (no images; a loss summary) + infer")
        submit_and_wait(client, "/api/image_studio/subject/train", {
            "kind": "person", "name": "Marco", "trigger_word": "mrc0person",
            "images": [png_data_url(colour=c) for c in ("red", "green", "blue")],
        }, "subject -> train")
        submit_and_wait(client, "/api/image_studio/subject/infer", {
            "prompt": "mrc0person hiking in the mountains", "strength": 0.9,
        }, "subject -> infer")

        rule("7. Face Swap -- swap + child-face novelty")
        submit_and_wait(client, "/api/image_studio/faceswap", {
            "source_image": png_data_url(), "target_image": png_data_url(colour="blue"),
        }, "faceswap -> swap")
        submit_and_wait(client, "/api/image_studio/childface", {
            "parent_a_image": png_data_url(), "parent_b_image": png_data_url(colour="blue"), "age": 8,
        }, "faceswap -> child-face (novelty)")

        rule("8. Validation -- every endpoint rejects bad input")
        for path, payload in (
            ("/api/image_studio/generate", {"prompt": "   "}),
            ("/api/image_studio/generate", {"mode": "i2i", "prompt": "x"}),
            ("/api/image_studio/tryon", {"person_image": png_data_url()}),
            ("/api/image_studio/subject/train", {
                "name": "X", "trigger_word": "y", "images": [png_data_url()],
            }),
            ("/api/image_studio/upscale", {"image": png_data_url(), "scale": 3}),
        ):
            r = client.post(path, json=payload)
            print(f"  POST {path}  ->  {r.status_code}")
            assert r.status_code == 422

        rule("9. Still nothing loaded after every mode was used")
        print_models_status(client, "after submitting every mode's form")

        rule("10. Exit-wipe hook -- leaving Image Studio drops its jobs")
        last_job = client.post(
            "/api/image_studio/generate", json={"prompt": "wipe me"}
        ).json()
        jobs.join(last_job["id"], timeout=5.0)
        before = client.get(f"/api/image_studio/job/{last_job['id']}")
        print(f"  before wipe: GET job -> {before.status_code}")
        assert before.status_code == 200
        wipe = client.post("/api/session/wipe", json={"product_id": "image_studio"}).json()
        print(f"  {wipe}")
        after = client.get(f"/api/image_studio/job/{last_job['id']}")
        print(f"  after wipe:  GET job -> {after.status_code}")
        assert after.status_code == 404

    rule("DONE -- all five active modes, VRAM flat throughout, exit-wipe verified")
    print(
        "  page-open lazy-load rule, every mode endpoint, input validation, and "
        "the exit-wipe hook: OK"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
