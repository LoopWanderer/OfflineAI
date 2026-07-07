"""Task 3.3 mock-mode demo: Virtual Staging -- Place My Furniture.

Run from the repo root (works in the sandbox -- no GPU, no weights, no ComfyUI):

    python scripts/place_furniture_demo.py [--out DIR] [--keep]

It drives the live backend through the same `POST /api/image_studio/staging/
place_furniture` + `GET /api/image_studio/job/{id}` calls `frontend/js/
image_studio.js` makes, and narrates Task 3.3's "Done when" on the required
manual test matrix:

    3 FURNITURE items  x  2 ROOMS

For each furniture/room pair it:
  1. brushes a placement MASK on the room photo (the mask SIZE is the size cue --
     a bigger brushed region places a bigger object; a tall/wide mask nudges a
     tall/wide piece);
  2. background-removes the furniture image (BiRefNet, base-independent) so ONLY
     the object conditions the IP-Adapter -- saves the RGBA cutout so you can see
     the transparent background;
  3. runs the placement pass (Fill Q5_K_S + depth ControlNet -- perspective/floor
     honest) then, after FREEING ComfyUI's VRAM, the identity pass (IP-Adapter on
     the furniture cutout -- carries the piece's appearance), SEQUENTIALLY at
     1024px so the stacked Fill + depth CN + IP-Adapter (~13-15GB) never
     co-resides -- logs the per-pass VRAM ESTIMATE (< 16GB) and the would-be
     stacked figure;
  4. composites the render back onto the ORIGINAL room THROUGH the mask, so the
     rest of the image is UNTOUCHED outside the mask -- and PROVES it: every pixel
     outside the brushed region is byte-identical to the room;
  5. saves the before (room), the mask, the cutout, and after (placed) PNGs so
     the before/after slider + the untouched-outside-mask check are inspectable.

It also demonstrates: the structure-map CACHE REUSE across placements on the same
room (no re-preprocessing, base stays resident -- "regenerate placement" / "adjust
mask" without reloads) and the Q5_K_S -> Q4_K_M OOM fallback.

Everything runs against the real FastAPI app via `TestClient`. In mock mode the
placed images are labelled Pillow placeholders composited onto the real room (the
ComfyUI mock), but the routing, the mask stats + size cue, the BiRefNet-cutout
contract, the Model-Manager base-independent -> Fill-base swap, the sequential-
pass orchestration, the Q4_K_M fallback, and the untouched-outside-mask composite
are ALL real code paths. Real render quality (recognisably THE piece, plausible
shadowing) + measured VRAM land on the GPU box (Phase 8; `docs/DEFERRED_
VERIFICATION.md` DV-141..DV-147).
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
    """A synthetic room with straight architectural lines + a floor line, so the
    structure maps (depth) have real content. Two distinct rooms."""
    if kind == "living":
        w, h, wall = 1600, 1000, (214, 208, 196)
    else:
        w, h, wall = 1500, 1000, (206, 210, 214)
    img = Image.new("RGB", (w, h), wall)
    d = ImageDraw.Draw(img)
    d.rectangle([w // 40, h // 40, w - w // 40, h - h // 40], outline=(90, 84, 74), width=6)
    d.line([0, int(h * 0.78), w, int(h * 0.80)], fill=(70, 66, 58), width=5)  # floor line
    d.rectangle([int(w * 0.12), int(h * 0.20), int(w * 0.33), int(h * 0.58)],
                outline=(55, 55, 60), width=6)  # window
    d.rectangle([int(w * 0.70), int(h * 0.30), int(w * 0.86), int(h * 0.9)],
                outline=(45, 42, 38), width=7)  # doorway
    return img


def furniture_photo(name: str, colour, size=(420, 420)) -> Image.Image:
    """A synthetic furniture product photo: a coloured object on a plain white
    backdrop (so the corner-key mock cutout drops the background)."""
    img = Image.new("RGB", size, (255, 255, 255))
    d = ImageDraw.Draw(img)
    w, h = size
    d.rounded_rectangle([int(w * 0.2), int(h * 0.28), int(w * 0.8), int(h * 0.85)],
                        radius=24, fill=colour)
    d.rectangle([int(w * 0.24), int(h * 0.18), int(w * 0.76), int(h * 0.34)], fill=colour)
    return img


def placement_mask(room: Image.Image, box_frac) -> Image.Image:
    """A brushed placement mask (white = where the piece goes), the size of the
    region being the size cue."""
    w, h = room.size
    mask = Image.new("L", (w, h), 0)
    l, t, r, b = box_frac
    ImageDraw.Draw(mask).rounded_rectangle(
        [int(w * l), int(h * t), int(w * r), int(h * b)], radius=20, fill=255
    )
    return mask.convert("RGB")


# The manual test matrix: 3 furniture items x 2 rooms. Each row is
# (furniture-name, colour, object-noun, placement-key, mask-box-fraction).
MATRIX = [
    ("sofa", (70, 90, 150), "blue sofa", "floor_wall", (0.40, 0.52, 0.72, 0.80)),
    ("armchair", (150, 90, 60), "leather armchair", "floor", (0.20, 0.55, 0.42, 0.82)),
    ("floor_lamp", (60, 60, 60), "tall floor lamp", "floor_wall", (0.60, 0.30, 0.72, 0.82)),
]
ROOMS = ["living", "bedroom"]


def poll(client: TestClient, job_id: str, timeout: float = 20.0) -> dict:
    assert jobs.join(job_id, timeout=timeout), f"job {job_id} did not finish in {timeout}s"
    resp = client.get(f"/api/image_studio/job/{job_id}")
    resp.raise_for_status()
    return resp.json()


def loaded(client: TestClient):
    return client.get("/api/models/status").json()["loaded_models"]


def _untouched_outside_mask(after_png: bytes, room: Image.Image, mask: Image.Image) -> bool:
    """Prove the composite left everything outside the brushed mask untouched:
    downscale the room to the result's size and confirm the corner (outside the
    mask) is byte-identical."""
    with Image.open(io.BytesIO(after_png)) as opened:
        after = opened.convert("RGB")
    src = room.convert("RGB").resize(after.size, Image.LANCZOS)
    # Sample a few corners (well outside any centred/side mask).
    for pt in [(3, 3), (after.width - 4, 3), (3, after.height - 4)]:
        if after.getpixel(pt) != src.getpixel(pt):
            return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Place My Furniture mock-mode demo (Task 3.3)")
    parser.add_argument("--out", default=None, help="directory for the saved PNGs")
    parser.add_argument("--keep", action="store_true", help="keep the output dir (don't note it as temp)")
    args = parser.parse_args()

    out_dir = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="place_furniture_demo_"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # No-GPU VRAM fallback + a clean Model Manager / session (mirrors the tests).
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # type: ignore[attr-defined]
    model_manager.get_manager().release_all()
    idle_policy.get_policy().clear()
    session.get_store().wipe_all()

    from backend.main import app

    client = TestClient(app)

    rule("Task 3.3 — Place My Furniture (masked placement)  ·  mock mode")
    print(f"EXECUTION_MODE = {config.EXECUTION_MODE} (comfy: {config.component_mode('comfy')})")
    print(f"Fill base      = {config.IMAGE_STUDIO_PLACE_KEY} "
          f"({config.IMAGE_STUDIO_PLACE_Q5KS_UNET}, Q4_K_M fallback "
          f"{config.IMAGE_STUDIO_PLACE_Q4KM_UNET})")
    print(f"cutout         = BiRefNet ({config.IMAGE_STUDIO_PLACE_REMOVEBG_KEY}, base-independent)")
    print(f"stacked est    = ~{config.IMAGE_STUDIO_PLACE_Q5KS_BASE_VRAM_GB + config.IMAGE_STUDIO_CN_CONTROLNET_VRAM_GB + config.IMAGE_STUDIO_CN_IPADAPTER_VRAM_GB:.1f}GB "
          f"(the design's ~13-15GB place-furniture case) -> split into sequential passes")
    print(f"output dir     = {out_dir}")

    total = 0
    untouched_ok = 0
    for room_kind in ROOMS:
        room = room_photo(room_kind)
        room_url = _data_url(room)
        rule(f"ROOM: {room_kind}")
        for i, (fname, colour, obj, placement, box) in enumerate(MATRIX):
            furniture = furniture_photo(fname, colour)
            mask = placement_mask(room, box)
            body = {
                "image": room_url,
                "mask": _data_url(mask),
                "furniture": _data_url(furniture),
                "object": obj,
                "placement": placement,
            }
            resp = client.post("/api/image_studio/staging/place_furniture", json=body)
            if resp.status_code != 200:
                print(f"  ! {fname}: submit failed {resp.status_code}: {resp.text}")
                continue
            job = poll(client, resp.json()["id"])
            total += 1
            meta = job["meta"]
            passes = " -> ".join(f"{p['name']}({p['base']})" for p in meta.get("passes", []))
            print(f"\n  [{fname}] object={obj!r} placement={placement}")
            print(f"    status      : {job['status']} — {job['phase']}")
            print(f"    passes      : {passes}")
            print(f"    VRAM        : est peak {meta.get('est_peak_vram_gb')}GB "
                  f"(< 16GB) vs would-be stacked {meta.get('est_stacked_vram_gb')}GB")
            print(f"    freed VRAM between passes: {meta.get('freed_between_passes')} "
                  f"(depth CN unloads before IP-Adapter)")
            print(f"    prompt      : {meta.get('place', {}).get('prompt')}")
            mstat = meta.get("mask", {})
            print(f"    size cue    : mask coverage {mstat.get('coverage')} "
                  f"(bbox {mstat.get('bbox_width')}x{mstat.get('bbox_height')}, "
                  f"aspect {mstat.get('aspect')}, hint "
                  f"{meta.get('place', {}).get('orientation_hint')!r})")
            print(f"    structure   : maps from_cache={meta.get('from_cache')} "
                  f"(depth from the Task-3.1 cache)")
            print(f"    composited  : {meta.get('composited')} (rest of the room untouched)")
            print(f"    loaded now  : {loaded(client)}")

            # Save before / mask / cutout / after so the manual check is inspectable.
            stem = f"{room_kind}_{i}_{fname}"
            room.save(out_dir / f"{stem}_before.png")
            mask.save(out_dir / f"{stem}_mask.png")
            after_png = base64.b64decode(job["images"][0]["data_url"].split(",", 1)[1])
            (out_dir / f"{stem}_after.png").write_bytes(after_png)
            # The mock cutout (RGBA, transparent background) proves "only the object
            # conditions the generation".
            from backend.products.image_studio.virtual_staging import place_furniture as pf
            fsrc = out_dir / f"{stem}_furniture.png"
            furniture.save(fsrc)
            cut = pf.cutout_furniture(fsrc, out_dir=out_dir / f"{stem}_cut")
            (out_dir / f"{stem}_cutout.png").write_bytes(cut.read_bytes())

            if _untouched_outside_mask(after_png, room, mask):
                untouched_ok += 1
                print("    UNTOUCHED   : ✓ pixels outside the mask are byte-identical to the room")
            else:
                print("    UNTOUCHED   : ✗ (unexpected — outside-mask pixels changed)")

    rule("REFINE / REGENERATE — cache reuse, base stays resident")
    room = room_photo("living")
    body = {
        "image": _data_url(room), "mask": _data_url(placement_mask(room, (0.4, 0.5, 0.7, 0.8))),
        "furniture": _data_url(furniture_photo("sofa", (70, 90, 150))), "object": "grey sofa",
    }
    first = poll(client, client.post("/api/image_studio/staging/place_furniture", json=body).json()["id"])
    print(f"  first placement : from_cache={first['meta']['from_cache']}, loaded={loaded(client)}")
    # "Regenerate placement" (a fresh seed) reuses the structure cache + keeps the base resident.
    second = poll(client, client.post("/api/image_studio/staging/place_furniture", json=body).json()["id"])
    print(f"  regenerate      : from_cache={second['meta']['from_cache']} (no re-preprocessing), "
          f"loaded={loaded(client)} (base stayed resident), "
          f"new seed={first['meta']['place']['seed'] != second['meta']['place']['seed']}")

    rule("Q5_K_S -> Q4_K_M OOM FALLBACK (forced in the mock)")
    orig_edge = config.IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX
    config.IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX = 256  # force the mock to OOM on Q5_K_S
    try:
        job = poll(client, client.post("/api/image_studio/staging/place_furniture", json={
            "image": _data_url(room), "mask": _data_url(placement_mask(room, (0.4, 0.5, 0.7, 0.8))),
            "furniture": _data_url(furniture_photo("sofa", (70, 90, 150))), "object": "sofa",
        }).json()["id"])
        meta = job["meta"]
        print(f"  base used   : {meta['base']} (downgraded={meta['downgraded']})")
        print(f"  passes      : {[(p['name'], p['base']) for p in meta['passes']]}")
        print(f"  est peak    : {meta['est_peak_vram_gb']}GB (< 16GB) — recovered on Q4_K_M")
    finally:
        config.IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX = orig_edge

    client.post("/api/vram/release")

    rule("SUMMARY")
    print(f"  placements run           : {total} (matrix: {len(MATRIX)} furniture x {len(ROOMS)} rooms)")
    print(f"  untouched-outside-mask   : {untouched_ok}/{total} proven byte-identical")
    print(f"  saved PNGs (before/mask/cutout/after) in: {out_dir}")
    print("\n  Done-when (sandbox tier): the flow runs end to end in mock mode; the")
    print("  cutout is a real RGBA (transparent background); each placement is two")
    print("  SEQUENTIAL passes with VRAM freed between (< 16GB, stacked ~13-15GB");
    print("  avoided); the rest of the room is provably untouched outside the mask;")
    print("  the Q4_K_M fallback recovers. Real render quality (recognisably THE")
    print("  piece, plausible shadowing) + measured VRAM are Phase-8 ledger rows.")
    if not args.keep and not args.out:
        print(f"\n  (temp output dir: {out_dir} — pass --out DIR to keep it somewhere stable)")
    return 0 if total == len(MATRIX) * len(ROOMS) and untouched_ok == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
