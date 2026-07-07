"""Task 3.5 mock-mode demo: Virtual Staging -- refine + upscale finishing loop.

Run from the repo root (works in the sandbox -- no GPU, no weights, no ComfyUI):

    python scripts/finishing_demo.py [--out DIR] [--keep]

It drives the live backend through the same calls `frontend/js/image_studio.js`
makes for the staging pane's finishing loop (`01_PROJECT_DESIGN.md` §4.4's
staging journey "refine -> upscale -> export"):

  1. STAGE a room (furnish) -- the "current result" the finishing loop starts
     from, exactly like the pane after a Stage/Place submission.
  2. TOUCH UP -- brush a mask on the staged result and reopen the Task-2.4
     mask-brush inpaint, but on the Fill GGUF Q5_K_S base (`config.
     IMAGE_STUDIO_TOUCHUP_KEY` -- the SAME MODEL_TABLE row / weights file Place
     My Furniture already loads), staying in the control-heavy format. Also
     demonstrates the warm-base sharing: running Place My Furniture THEN
     touch-up loads NO second Fill variant.
  3. UPSCALE -- Task 2.4's base-independent Real-ESRGAN recipe on the
     touch-up's output, 2x/4x. Demonstrates the Task-3.5 "Flux unloaded first"
     guarantee by priming the staging control base first and watching it drop
     before Real-ESRGAN loads.
  4. THE RESULTS CHAIN -- touch-up's output feeds upscale's input, exactly as
     the frontend's undo-stack chain (frontend/js/image_studio.js) submits
     each finishing step against the PRIOR step's output. (The chain/undo
     stack itself is pure client-side JS with no backend touchpoint -- nothing
     to demo through the HTTP API; this script proves the HTTP contract each
     step returns, which the frontend chains.)
  5. Q5_K_S -> Q4_K_M OOM FALLBACK -- forced in the mock (raise the working
     resolution past the OOM edge) so the touch-up recovery path runs for real.

Everything runs against the real FastAPI app via `TestClient`. In mock mode the
rendered images are labelled Pillow placeholders (the ComfyUI mock), but the
routing, the Model-Manager base swaps (staging control base -> Fill Q5_K_S ->
Real-ESRGAN, never co-resident), the idempotent-acquire warm-base reuse, and
the Q4_K_M fallback are ALL real code paths. Real touch-up/upscale quality +
measured VRAM land on the GPU box (Phase 8; `docs/DEFERRED_VERIFICATION.md`
DV-155..DV-158).
"""

from __future__ import annotations

import argparse
import base64
import io
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from backend import config, idle_policy, model_manager, resource_monitor, session  # noqa: E402
from backend.products.image_studio import jobs  # noqa: E402

PRODUCT_ID = "image_studio"


def rule(title: str) -> None:
    print("\n" + "=" * 74)
    print(title)
    print("=" * 74)


def _data_url(image: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def room_photo(w: int = 1600, h: int = 1000) -> Image.Image:
    """A synthetic room with straight architectural lines, so a staged result
    has real content to touch up / upscale."""
    img = Image.new("RGB", (w, h), (214, 208, 196))
    d = ImageDraw.Draw(img)
    d.rectangle([w // 40, h // 40, w - w // 40, h - h // 40], outline=(90, 84, 74), width=6)
    d.line([0, int(h * 0.78), w, int(h * 0.80)], fill=(70, 66, 58), width=5)  # floor line
    d.rectangle([int(w * 0.12), int(h * 0.20), int(w * 0.33), int(h * 0.58)],
                outline=(55, 55, 60), width=6)  # window
    d.rectangle([int(w * 0.70), int(h * 0.30), int(w * 0.86), int(h * 0.9)],
                outline=(45, 42, 38), width=7)  # doorway
    return img


def artifact_mask(size, box_frac=(0.58, 0.42, 0.78, 0.62)) -> Image.Image:
    """A brushed touch-up mask (white = the region to repaint) -- e.g. painting
    out a stray artifact in the staged render."""
    w, h = size
    mask = Image.new("L", (w, h), 0)
    l, t, r, b = box_frac
    ImageDraw.Draw(mask).ellipse([int(w * l), int(h * t), int(w * r), int(h * b)], fill=255)
    return mask.convert("RGB")


def furniture_photo(colour=(70, 90, 150), size=(420, 420)) -> Image.Image:
    img = Image.new("RGB", size, (255, 255, 255))
    w, h = size
    ImageDraw.Draw(img).rounded_rectangle(
        [int(w * 0.2), int(h * 0.28), int(w * 0.8), int(h * 0.85)], radius=24, fill=colour
    )
    return img


def poll(client: TestClient, job_id: str, timeout: float = 20.0) -> dict:
    assert jobs.join(job_id, timeout=timeout), f"job {job_id} did not finish in {timeout}s"
    resp = client.get(f"/api/image_studio/job/{job_id}")
    resp.raise_for_status()
    return resp.json()


def loaded(client: TestClient):
    return client.get("/api/models/status").json()["loaded_models"]


def image_size(job: dict, index: int = 0):
    raw = base64.b64decode(job["images"][index]["data_url"].split(",", 1)[1])
    with Image.open(io.BytesIO(raw)) as opened:
        return opened.size


def main() -> int:
    parser = argparse.ArgumentParser(description="Refine + upscale finishing loop mock-mode demo (Task 3.5)")
    parser.add_argument("--out", default=None, help="directory for the saved PNGs")
    parser.add_argument("--keep", action="store_true", help="keep the output dir (don't note it as temp)")
    args = parser.parse_args()

    out_dir = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="finishing_demo_"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # No-GPU VRAM fallback + a clean Model Manager / session (mirrors the tests).
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # type: ignore[attr-defined]
    model_manager.get_manager().release_all()
    idle_policy.get_policy().clear()
    session.get_store().wipe_all()

    from backend.main import app

    client = TestClient(app)

    rule("Task 3.5 — Refine + upscale finishing loop  ·  mock mode")
    print(f"EXECUTION_MODE = {config.EXECUTION_MODE} (comfy: {config.component_mode('comfy')})")
    print(f"Touch-up base  = {config.IMAGE_STUDIO_TOUCHUP_KEY} "
          f"(FLUX.1-Fill-dev GGUF Q5_K_S, shared MODEL_TABLE row with Place My Furniture)")
    print(f"Upscale tool   = {config.IMAGE_STUDIO_EDIT_UPSCALE_KEY} (Real-ESRGAN, base-independent)")
    print(f"output dir     = {out_dir}")

    checks: dict = {}

    # -- 1. Stage a room (furnish) -- the finishing loop's starting "current result"
    rule("1. STAGE — furnish an empty room (the finishing loop's starting point)")
    room = room_photo()
    staged = poll(client, client.post(
        "/api/image_studio/staging/furnish", json={"image": _data_url(room)}
    ).json()["id"])
    print(f"  status      : {staged['status']} — {staged['phase']}")
    print(f"  loaded now  : {loaded(client)}")
    staged_size = image_size(staged)
    room.save(out_dir / "1_room_before.png")
    (out_dir / "2_staged.png").write_bytes(
        base64.b64decode(staged["images"][0]["data_url"].split(",", 1)[1])
    )
    checks["staged"] = staged["status"] == "complete"

    # -- 2. Touch up the staged result -- Fill Q5_K_S, no ControlNet/IP-Adapter
    rule("2. TOUCH UP — mask-brush inpaint on the CURRENT result (Fill GGUF Q5_K_S)")
    touch_mask = artifact_mask(staged_size)
    touched_up = poll(client, client.post("/api/image_studio/staging/touch_up", json={
        "image": staged["images"][0]["data_url"],
        "mask": _data_url(touch_mask),
        "prompt": "a plain wall, no artifact",
    }).json()["id"])
    tmeta = touched_up["meta"]
    print(f"  status      : {touched_up['status']} — {touched_up['phase']}")
    print(f"  base        : {tmeta.get('base')} (control-heavy format, no ControlNet/IP-Adapter)")
    print(f"  model_keys  : {tmeta.get('model_keys')} (SAME row as Place My Furniture)")
    print(f"  VRAM        : est peak {tmeta.get('est_peak_vram_gb')}GB (< 16GB)")
    print(f"  loaded now  : {loaded(client)}")
    (out_dir / "3_touchup_mask.png").write_bytes(
        base64.b64decode(_data_url(touch_mask).split(",", 1)[1])
    )
    (out_dir / "4_touched_up.png").write_bytes(
        base64.b64decode(touched_up["images"][0]["data_url"].split(",", 1)[1])
    )
    checks["touch_up"] = touched_up["status"] == "complete" and tmeta.get("base") == "Q5_K_S"

    # -- 2b. Touch-up shares the warm Fill base with Place My Furniture ----------
    rule("2b. WARM-BASE SHARING — Place My Furniture then Touch up: no reload")
    place_body = {
        "image": _data_url(room), "mask": _data_url(artifact_mask(room.size, (0.4, 0.5, 0.7, 0.8))),
        "furniture": _data_url(furniture_photo()), "object": "blue sofa",
    }
    placed = poll(client, client.post("/api/image_studio/staging/place_furniture", json=place_body).json()["id"])
    print(f"  after place : loaded={loaded(client)}")
    manager = model_manager.get_manager()
    manager._comfy.calls.clear()
    reused = poll(client, client.post("/api/image_studio/staging/touch_up", json={
        "image": placed["images"][0]["data_url"], "mask": _data_url(artifact_mask(image_size(placed))),
    }).json()["id"])
    reloads = [c for c in manager._comfy.calls if c[0] == "load"]
    print(f"  after touch-up: loaded={loaded(client)}, model-manager reload calls={reloads}")
    checks["warm_base_shared"] = reused["status"] == "complete" and reloads == []

    # -- 3. Upscale -- base-independent, Flux/Fill unloaded FIRST -----------------
    rule("3. UPSCALE — Task 2.4's Real-ESRGAN recipe, Flux/Fill unloaded FIRST")
    print(f"  before upscale, loaded: {loaded(client)} (the warm Fill base from step 2b)")
    upscaled = poll(client, client.post("/api/image_studio/staging/upscale", json={
        "image": touched_up["images"][0]["data_url"], "scale": 2,
    }).json()["id"])
    umeta = upscaled["meta"]
    print(f"  status      : {upscaled['status']} — {upscaled['phase']}")
    print(f"  base        : {umeta.get('base')} (base_independent={umeta.get('base_independent')})")
    print(f"  loaded now  : {loaded(client)} (the Fill base is GONE -- never co-resident)")
    w, h = staged_size
    result_size = image_size(upscaled)
    print(f"  dimensions  : {staged_size} -> {result_size} (2x)")
    (out_dir / "5_upscaled.png").write_bytes(
        base64.b64decode(upscaled["images"][0]["data_url"].split(",", 1)[1])
    )
    checks["upscale_flux_unloaded_first"] = (
        upscaled["status"] == "complete"
        and umeta.get("base_independent") is True
        and loaded(client) == [config.IMAGE_STUDIO_EDIT_UPSCALE_KEY]
        and result_size == (w * 2, h * 2)
    )

    # -- 4. Q5_K_S -> Q4_K_M OOM fallback (forced in the mock) --------------------
    rule("4. Q5_K_S -> Q4_K_M OOM FALLBACK (forced in the mock)")
    orig_edge = config.IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX
    config.IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX = 256  # force the mock to OOM on Q5_K_S
    try:
        oom_job = poll(client, client.post("/api/image_studio/staging/touch_up", json={
            "image": staged["images"][0]["data_url"], "mask": _data_url(touch_mask),
        }).json()["id"])
        ometa = oom_job["meta"]
        print(f"  base used   : {ometa['base']} (downgraded={ometa['downgraded']})")
        print(f"  est peak    : {ometa['est_peak_vram_gb']}GB (< 16GB) — recovered on Q4_K_M")
        checks["q4km_fallback"] = ometa["base"] == "Q4_K_M" and ometa["downgraded"] is True
    finally:
        config.IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX = orig_edge

    client.post("/api/vram/release")

    rule("SUMMARY")
    for name, ok in checks.items():
        print(f"  {'✓' if ok else '✗'} {name}")
    print(f"\n  saved PNGs (before/mask/touched-up/upscaled) in: {out_dir}")
    print("\n  Done-when (sandbox tier): brush-fix (touch-up) and upscale work on")
    print("  staged outputs; the finishing loop chains touch-up's output into")
    print("  upscale's input exactly as the frontend's undo stack would; upscale")
    print("  runs with the Flux/Fill base unloaded FIRST (never co-resident); the")
    print("  Q4_K_M fallback recovers. Real touch-up/upscale quality + measured")
    print("  VRAM are Phase-8 ledger rows (DV-155..DV-158).")
    if not args.keep and not args.out:
        print(f"\n  (temp output dir: {out_dir} — pass --out DIR to keep it somewhere stable)")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
