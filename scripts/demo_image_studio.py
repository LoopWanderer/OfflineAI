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
2. **Generate is REAL (Task 2.3):** t2i / i2i / reference-guided each lazy-load
   the fp8 Flux base through the Model Manager and run a real ComfyUI recipe --
   the VRAM meter RISES to the fp8 footprint on submit and stays warm across
   iterative generation; then the fp8 -> Q5_K_S OOM fallback is forced by
   raising the resolution; then leaving the product unloads it (service policy);
3. **Edit is REAL (Task 2.4):** inpaint/outpaint load the FLUX.1-Fill fp8 base,
   while upscale/face-restore/background-removal are **base-independent** -- the
   meter shows only the small BiRefNet/Real-ESRGAN/GFPGAN tool (never the 11GB
   base), and switching to a base-independent tool unloads a heavier base first;
4. runs Try-On, Custom Subject (caption, review, train, infer) and Face Swap,
   each of which loads its own models on submit;
5. exercises input validation (empty prompt, missing images/mask, out-of-range
   values that clamp rather than error);
6. confirms the Model Manager / VRAM meter is back at baseline after leaving the
   product (every mode's models were unloaded);
7. wipes the session (the exit-wipe hook) and confirms a job is gone.

This runs against the real FastAPI app via `TestClient` (no separate server
process, no network). In the sandbox (`EXECUTION_MODE="mock"`) every image
is a Pillow-rendered placeholder PNG labelled with the mode + injected
params; the routing, job/progress plumbing, the Model-Manager lazy-load +
service-policy unload, and the OOM->fallback path are all real. The real
Flux/ComfyUI renders land on the GPU machine (Phase 8).
"""

from __future__ import annotations

import base64
import io
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Keep the demo self-contained (KI-146): Custom Subject's mock training would
# otherwise write a placeholder "Marco" LoRA into the app's real LoRA store,
# which persists across restarts and lists in every LoRA picker, and a run
# folder into the real `training_runs/`. Set before `backend` is imported.
_tmp = tempfile.mkdtemp(prefix="offline_ai_demo_image_studio_")
os.environ.setdefault("OFFLINE_AI_IMAGE_STUDIO_LORAS_DIR", str(Path(_tmp) / "loras"))
os.environ.setdefault("OFFLINE_AI_IMAGE_STUDIO_TRAIN_RUNS_DIR", str(Path(_tmp) / "training_runs"))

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


def print_models_loaded(client: TestClient, label: str, expected_keys: list) -> None:
    status = client.get("/api/models/status").json()
    vram = client.get("/api/resources").json()["vram"]
    print(f"  {label}: models/status={status}  vram.used_gb={vram['used_gb']}")
    assert status["loaded_models"] == expected_keys, (label, status)
    assert 0 < status["estimated_vram_gb"] < 16, (label, status)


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

        rule("3. Generate (REAL, Task 2.3) -- t2i / i2i / reference-guided")
        print("  Generate now loads the fp8 Flux base through the Model Manager")
        print("  and runs a real ComfyUI workflow recipe (VRAM rises on submit).")
        submit_and_wait(client, "/api/image_studio/generate", {
            "prompt": "a red fox in a snowy forest", "width": 768, "height": 512,
        }, "generate (t2i)")
        submit_and_wait(client, "/api/image_studio/generate", {
            "mode": "i2i", "prompt": "make it wintery", "images": [png_data_url()], "denoise": 0.5,
        }, "generate (i2i)")
        submit_and_wait(client, "/api/image_studio/generate", {
            "mode": "reference", "prompt": "in this exact style",
            "images": [png_data_url(colour="blue")], "control": "depth",
        }, "generate (reference + ControlNet depth)")
        print_models_loaded(client, "after 3 generations (fp8 base warm)", ["image_primary"])

        rule("3b. fp8 -> Q5_K_S OOM fallback (force it by RAISING the resolution)")
        fb = submit_and_wait(client, "/api/image_studio/generate", {
            "mode": "reference", "prompt": "a portrait in this style",
            "images": [png_data_url()], "width": 1536, "height": 1536, "control": "depth",
        }, "generate (reference @1536 -> OOM)")
        assert fb["meta"]["variant"] == "fallback" and fb["meta"]["base"] == "Q5_K_S", fb["meta"]
        print(f"  downgraded={fb['meta']['downgraded']}, base now Q5_K_S (image_control)")
        print_models_loaded(client, "after the downgrade (Q5_K_S, fp8 freed first)", ["image_control"])

        rule("3c. Leaving the product unloads the base (service policy)")
        client.post("/api/session/wipe", json={"product_id": "image_studio"})
        print_models_status(client, "after leaving Image Studio (VRAM back to baseline)")

        rule("4. Edit (REAL, Task 2.4) -- inpaint/outpaint (Fill) + base-independent tools")
        print("  Inpaint/outpaint load the FLUX.1-Fill fp8 base; upscale/restore/removebg")
        print("  are base-independent -- the meter shows ONLY the small tool, no 11GB base.")
        submit_and_wait(client, "/api/image_studio/inpaint", {
            "image": png_data_url(128, 128), "mask": png_data_url(128, 128, "white"),
            "prompt": "add a hat",
        }, "edit -> inpaint (painted mask)")
        print_models_loaded(client, "  inpaint on the Fill base", ["image_inpaint"])
        submit_and_wait(client, "/api/image_studio/inpaint", {
            "image": png_data_url(200, 200), "outpaint": True, "direction": "right",
        }, "edit -> outpaint")
        # Switching to a base-independent tool UNLOADS the 11GB Fill base first.
        submit_and_wait(client, "/api/image_studio/removebg", {
            "image": png_data_url(),
        }, "edit -> remove background (BiRefNet, base-independent)")
        print_models_loaded(client, "  removebg -- Fill base UNLOADED, only BiRefNet", ["image_removebg"])
        submit_and_wait(client, "/api/image_studio/removebg", {
            "image": png_data_url(), "replace": True, "prompt": "a sunlit studio backdrop",
        }, "edit -> replace background (BiRefNet + Fill)")
        submit_and_wait(client, "/api/image_studio/upscale", {
            "image": png_data_url(64, 64), "scale": 4,
        }, "edit -> upscale 4x (Real-ESRGAN, base-independent)")
        print_models_loaded(client, "  upscale -- never pulls the 11GB base, only Real-ESRGAN", ["image_upscale"])
        submit_and_wait(client, "/api/image_studio/facerestore", {
            "image": png_data_url(), "strength": 0.9,
        }, "edit -> face restore (GFPGAN, base-independent)")
        print_models_loaded(client, "  facerestore -- base-independent GFPGAN only", ["image_facerestore"])
        # Leaving the product unloads Edit's models (service policy), so the
        # modes below start from a clean baseline.
        client.post("/api/session/wipe", json={"product_id": "image_studio"})
        print_models_status(client, "after leaving Image Studio (Edit models unloaded)")

        rule("5. Try-On -- person photo + garment photo")
        submit_and_wait(client, "/api/image_studio/tryon", {
            "person_image": png_data_url(), "garment_image": png_data_url(colour="green"),
        }, "tryon")

        rule("6. Custom Subject -- auto-caption, review, train (a loss summary) + infer")
        # The page's flow (§4.4): the VLM captions the photos, the user reviews
        # them, and training requires the reviewed captions back (KI-138).
        images = [png_data_url(colour=c) for c in ("red", "green", "blue")]
        captioned = submit_and_wait(client, "/api/image_studio/subject/caption", {
            "kind": "person", "name": "Marco", "trigger_word": "mrc0person", "images": images,
        }, "subject -> caption")
        captions = captioned["meta"]["captions"]
        print(f"  reviewed captions: {captions}")
        submit_and_wait(client, "/api/image_studio/subject/train", {
            "kind": "person", "name": "Marco", "trigger_word": "mrc0person",
            "images": images, "captions": captions,
        }, "subject -> train")
        submit_and_wait(client, "/api/image_studio/subject/infer", {
            "prompt": "mrc0person hiking in the mountains", "strength": 0.9,
        }, "subject -> infer")

        rule("7. Face Swap")
        submit_and_wait(client, "/api/image_studio/faceswap", {
            "source_image": png_data_url(), "target_image": png_data_url(colour="blue"),
        }, "faceswap -> swap")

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

        rule("9. Leaving the product unloads every mode's models (service policy)")
        # Try-On, Custom Subject and Face Swap are no longer stubs: each loads
        # its models on submit (KI-138), so check the unload on leaving.
        status = client.get("/api/models/status").json()
        print(f"  before leaving: loaded_models={status['loaded_models']}")
        client.post("/api/session/wipe", json={"product_id": "image_studio"})
        print_models_status(client, "after leaving Image Studio (VRAM back to baseline)")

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

    rule("DONE -- every mode ran, VRAM back to baseline on leaving, exit-wipe OK")
    print(
        "  page-open lazy-load rule, Generate's real Model-Manager load + "
        "OOM fallback + service-policy unload, every mode's endpoint, input "
        "validation, and the exit-wipe hook: OK"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
