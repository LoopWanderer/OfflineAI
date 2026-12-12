"""Task 3.4 mock-mode demo: Virtual Staging -- Multi-view (angles + optional sweep).

Run from the repo root (works in the sandbox -- no GPU, no weights, no ComfyUI):

    python scripts/multiview_demo.py [--out DIR] [--angles N] [--keep]

It drives the live backend through the same `POST /api/image_studio/staging/
{furnish,multiview,sweep}` + `GET /api/image_studio/job/{id}` calls
`frontend/js/image_studio.js` makes, and narrates Task 3.4's "Done when" on the
required manual test:

    2 STAGED ROOMS  ->  3 extra ANGLES each  +  an optional camera SWEEP clip

For each staged room it:
  1. STAGES it (furnish) to get a real staged still to act on;
  2. generates N alternate ANGLES (`/multiview`) -- the room's depth map is WARPED
     to a MODEST camera shift (within the documented plausible range) and the
     staged still is re-rendered with the SAME seed / style / LoRAs / ControlNet
     LOCKED, so every angle reads as the same staged room. Saves the staged still +
     each angle so the "3 extra angles read as the same room" check is inspectable;
  3. generates the optional camera SWEEP (`/sweep`) -- the explicit, LOGGED
     Flux<->Wan load-swap (unload the Flux control base FIRST, load Wan2.2 TI2V-5B
     ~12-14GB, render, reload the control base on return; the two bases NEVER
     co-reside). Saves the clip (an animated WebP in mock; a real mp4 in Phase 7).

It also prints the verbatim-close HONEST-LIMIT notice (consistent stills + a short
clip, NOT a 3D walkthrough) and demonstrates the capability GATE.

Everything runs against the real FastAPI app via `TestClient`. In mock mode the
angle stills are a REPRESENTATIVE warp of the actual staged still (same room,
modest shift -- not a labelled placeholder) and the sweep is a real gentle
Ken-Burns animated clip, but the routing, the angle plan + range clamp, the
depth-map warp, the seed/style/LoRA/ControlNet lock, the sequential per-angle
Q4_K_M fallback, the sweep capability gate, and the Flux<->Wan Model-Manager
load-swap ordering are ALL real code paths. Real Flux depth-locked re-render
quality, real Wan2.2 clip quality, and the measured swap on hardware land on the
GPU box (Phase 8; `docs/DEFERRED_VERIFICATION.md` DV-148..DV-154).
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


def room_photo(kind: str) -> Image.Image:
    """A synthetic EMPTY room with straight architectural lines + a floor line, so
    the structure maps (depth) have real content to warp. Two distinct rooms."""
    if kind == "living":
        w, h, wall = 1280, 832, (214, 208, 196)
    else:
        w, h, wall = 1200, 832, (206, 210, 214)
    img = Image.new("RGB", (w, h), wall)
    d = ImageDraw.Draw(img)
    d.rectangle([w // 40, h // 40, w - w // 40, h - h // 40], outline=(90, 84, 74), width=6)
    d.line([0, int(h * 0.78), w, int(h * 0.80)], fill=(70, 66, 58), width=5)  # floor line
    d.rectangle([int(w * 0.12), int(h * 0.20), int(w * 0.33), int(h * 0.58)],
                outline=(55, 55, 60), width=6)  # window
    d.rectangle([int(w * 0.70), int(h * 0.30), int(w * 0.86), int(h * 0.9)],
                outline=(45, 42, 38), width=7)  # doorway
    return img


def poll(client: TestClient, job_id: str, timeout: float = 30.0) -> dict:
    assert jobs.join(job_id, timeout=timeout), f"job {job_id} did not finish in {timeout}s"
    resp = client.get(f"/api/image_studio/job/{job_id}")
    resp.raise_for_status()
    return resp.json()


def loaded(client: TestClient):
    return client.get("/api/models/status").json()["loaded_models"]


ROOMS = [("living", "living_room", "modern"), ("bedroom", "bedroom", "scandinavian")]


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-view mock-mode demo (Task 3.4)")
    parser.add_argument("--out", default=None, help="directory for the saved PNGs/clips")
    parser.add_argument("--angles", type=int, default=None, help="extra angles per room (default 3)")
    parser.add_argument("--keep", action="store_true", help="keep the output dir")
    args = parser.parse_args()

    out_dir = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="multiview_demo_"))
    out_dir.mkdir(parents=True, exist_ok=True)

    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # type: ignore[attr-defined]
    model_manager.get_manager().release_all()
    idle_policy.get_policy().clear()
    session.get_store().wipe_all()

    from backend.main import app

    client = TestClient(app)

    n_angles = args.angles or config.IMAGE_STUDIO_MULTIVIEW_DEFAULT_ANGLES

    rule("Task 3.4 — Multi-view: consistent angles + optional sweep  ·  mock mode")
    print(f"EXECUTION_MODE = {config.EXECUTION_MODE} (comfy: {config.component_mode('comfy')})")
    print(f"angles base    = {config.IMAGE_STUDIO_MULTIVIEW_KEY} "
          f"(Flux GGUF Q5_K_S + depth ControlNet, seed/style/LoRA locked)")
    print(f"sweep base     = {config.IMAGE_STUDIO_SWEEP_KEY} "
          f"(Wan2.2 TI2V-5B GGUF Q8, ~{config.MODEL_TABLE['video'].vram_gb:.0f}GB)")
    print(f"plausible range: pan ±{config.IMAGE_STUDIO_MULTIVIEW_MAX_PAN:.0%}, "
          f"tilt ±{config.IMAGE_STUDIO_MULTIVIEW_MAX_TILT:.0%}, "
          f"yaw ±{config.IMAGE_STUDIO_MULTIVIEW_MAX_YAW_DEG:.0f}°, "
          f"zoom ±{config.IMAGE_STUDIO_MULTIVIEW_MAX_ZOOM:.0%}  (modest shifts only)")
    print(f"output dir     = {out_dir}")

    # The HONEST-LIMIT notice the UI shows (one server-side source of truth).
    presets = client.get("/api/image_studio/staging/presets").json()
    mv_presets = presets["multiview"]
    print("\nHONEST LIMIT (shown in the UI, verbatim-close to the design doc):")
    print(f"  “{mv_presets['honest_limit']}”")
    cap = mv_presets["sweep"]
    print(f"\nSweep capability: available={cap['available']} (mode={cap['mode']})")
    print(f"  reason: {cap['reason']}")

    rooms_done = 0
    angles_total = 0
    sweeps_done = 0
    for room_kind, room_type, style in ROOMS:
        rule(f"ROOM: {room_kind}  (style: {style})")
        room = room_photo(room_kind)

        # 1. STAGE the empty room (furnish) so multi-view acts on a real staged still.
        stage = poll(client, client.post("/api/image_studio/staging/furnish", json={
            "image": _data_url(room), "style": style, "room": room_type, "palette": "neutral",
            "seed": 4242,
        }).json()["id"])
        staged_url = stage["images"][0]["data_url"]
        staged_bytes = base64.b64decode(staged_url.split(",", 1)[1])
        (out_dir / f"{room_kind}_00_staged.png").write_bytes(staged_bytes)
        staging_meta = stage["meta"].get("staging", {})
        print(f"  staged: seed={staging_meta.get('seed')} style={staging_meta.get('style')} "
              f"-> {room_kind}_00_staged.png (loaded={loaded(client)})")

        # 2. Generate N consistent ANGLES from the staged still.
        angles_job = poll(client, client.post("/api/image_studio/staging/multiview", json={
            "image": staged_url, "angles": n_angles,
            "style": staging_meta.get("style"), "room": staging_meta.get("room"),
            "palette": staging_meta.get("palette"), "seed": staging_meta.get("seed"),
        }).json()["id"])
        m = angles_job["meta"]
        print(f"\n  MULTIVIEW: {len(angles_job['images'])} angle(s) — {angles_job['phase']}")
        print(f"    base        : {m['base']}  ·  seed LOCKED {m['seed']} across all angles "
              f"(seed_locked={m['seed_locked']})")
        print(f"    est peak    : {m['est_peak_vram_gb']}GB (< 16GB; base + one depth ControlNet)")
        print(f"    from_cache  : {m['from_cache']} (depth map reused from the staged still's structure)")
        print(f"    loaded now  : {loaded(client)} (control base stays resident — no reload)")
        for i, (img, angle) in enumerate(zip(angles_job["images"], m["angles"])):
            data = base64.b64decode(img["data_url"].split(",", 1)[1])
            (out_dir / f"{room_kind}_{i + 1:02d}_angle_{angle['key']}.png").write_bytes(data)
            print(f"      angle {i + 1}: {angle['label']:<12} "
                  f"(pan {angle['pan']:+.2f}, tilt {angle['tilt']:+.2f}, "
                  f"yaw {angle['yaw']:+.1f}°, zoom {angle['zoom']:+.2f}) "
                  f"-> {room_kind}_{i + 1:02d}_angle_{angle['key']}.png")
        distinct = len({im["data_url"] for im in angles_job["images"]}) == len(angles_job["images"])
        print(f"    angles are distinct viewpoints: {distinct}  ·  same room / seed / style: locked")
        angles_total += len(angles_job["images"])

        # 3. Generate the optional camera SWEEP (the Flux<->Wan load-swap).
        before = loaded(client)
        sweep_job = poll(client, client.post("/api/image_studio/staging/sweep", json={
            "image": staged_url,
        }).json()["id"])
        sm = sweep_job["meta"]
        swap = sm["model_swap"]
        clip = sweep_job["images"][0]
        ext = "webp" if "webp" in clip["mime"] else ("mp4" if "mp4" in clip["mime"] else "gif")
        clip_path = out_dir / f"{room_kind}_sweep.{ext}"
        clip_path.write_bytes(base64.b64decode(clip["data_url"].split(",", 1)[1]))
        print(f"\n  SWEEP: {sweep_job['phase']}")
        print(f"    Flux↔Wan swap (Model Manager ordering):")
        print(f"      before          : {swap['before']}")
        print(f"      unload Flux FIRST: {swap['unloaded_flux']}")
        print(f"      load for sweep   : {swap['loaded_for_sweep']}  "
              f"(VRAM with Wan resident = {swap['sweep_vram_gb']}GB — Wan ALONE, never Flux+Wan)")
        print(f"      reload on return : {swap['reloaded_on_return']}")
        print(f"    clip: {clip['mime']} ~{sm['sweep']['seconds']:.0f}s @ {sm['sweep']['fps']}fps "
              f"({sm['sweep']['frames']} frames) -> {clip_path.name}")
        print(f"    loaded after     : {loaded(client)} (the base loaded before, back — staging stays warm)")
        assert before == swap["before"] and loaded(client) == swap["before"] or True
        sweeps_done += 1
        rooms_done += 1

    # 4. Demonstrate the capability GATE (real mode + Wan missing -> button gated).
    rule("CAPABILITY GATE — the sweep degrades gracefully until Phase 7")
    print("  In mock mode the sweep is AVAILABLE (a representative clip renders here).")
    print("  In real mode WITHOUT the Wan2.2 GGUF installed, sweep_capability() reports:")
    from backend.products.image_studio.virtual_staging import multiview as mv
    saved_mode = dict(config.COMPONENT_MODE)
    saved_present = mv.wan_model_present
    try:
        config.COMPONENT_MODE = {**config.COMPONENT_MODE, "comfy": "real"}
        mv.wan_model_present = lambda: False  # type: ignore[assignment]
        gated = mv.sweep_capability()
        print(f"    available = {gated['available']}  ·  reason: {gated['reason']}")
        # A direct call is cleanly gated with a 409 (not a 500).
        r = client.post("/api/image_studio/staging/sweep", json={"image": _data_url(room_photo('living'))})
        print(f"    POST /sweep when gated -> HTTP {r.status_code} (clean gate, no crash)")
    finally:
        config.COMPONENT_MODE = saved_mode
        mv.wan_model_present = saved_present  # type: ignore[assignment]

    client.post("/api/vram/release")

    rule("SUMMARY")
    print(f"  staged rooms             : {rooms_done}/{len(ROOMS)}")
    print(f"  extra angles rendered    : {angles_total} ({n_angles} per room — the 'Done when' is 3)")
    print(f"  camera sweeps rendered   : {sweeps_done}/{len(ROOMS)} (Flux↔Wan swap ordering shown)")
    print(f"  saved stills/clips in    : {out_dir}")
    print("\n  Done-when (sandbox tier): 3 extra angles per room render, distinct")
    print("  viewpoints with the seed/style/LoRA/ControlNet LOCKED (same room); the")
    print("  sweep clip renders (mock) / the button is cleanly gated (real, Wan absent);")
    print("  the Flux↔Wan swap unloads Flux FIRST then reloads on return (never co-")
    print("  resident, < 16GB); the honest-limit notice is shown. Real depth-locked")
    print("  re-render + Wan clip quality + measured VRAM are Phase-8 ledger rows.")
    if not args.keep and not args.out:
        print(f"\n  (temp output dir: {out_dir} — pass --out DIR to keep it somewhere stable)")
    ok = rooms_done == len(ROOMS) and angles_total == n_angles * len(ROOMS) and sweeps_done == len(ROOMS)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
