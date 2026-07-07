"""Task 3.1 mock-mode demo: Virtual Staging STRUCTURE EXTRACTION on 3 room photos.

Run from the repo root (works in the sandbox -- no GPU, no weights, no ComfyUI):

    python scripts/staging_structure_demo.py [--out DIR] [--keep]

It drives the live backend through the same `POST /api/image_studio/staging/
structure` + `GET /api/image_studio/staging/structure/{key}/map/{which}` calls
`frontend/js/image_studio.js` makes, and narrates Task 3.1's "Done when":

1. **three sample room photos** -- an empty living room (landscape), a furnished
   bedroom (landscape), and a narrow hallway (portrait), each drawn with real
   straight architectural lines (walls, a window, doorways, a floor line) so the
   extracted line map is meaningful. All are OVERSIZED so the downscale-to-
   working-resolution path (portrait + landscape + large) is exercised.
2. for each photo: extract the **line map** (MLSD/lineart -- for MistoLine Flux)
   + the **depth map** (for ControlNet Union Pro 2.0), save both to disk, and hit
   the **debug endpoint** for source/line/depth so extraction quality is
   inspectable (open the PNGs the demo prints).
3. **base-independent** -- the VRAM meter shows only the small `image_structure`
   preprocessor set; the ~8GB Flux control base is NEVER loaded.
4. **cached reuse** -- re-extracting the SAME photo returns instantly with
   `from_cache=True` and NO preprocessing + NO model load (the "second op skips
   preprocessing, log line" acceptance item). Watch for the
   `staging structure: CACHE HIT ... SKIPPING preprocessing` log line.

Everything runs against the real FastAPI app via `TestClient`. In mock mode the
maps are genuinely-usable representative maps built from the ACTUAL photo with
Pillow (edge-detected lines; a smooth luminance/gradient depth proxy) -- NOT the
generic labelled placeholder -- so the preview + quality inspection are real; the
routing, the per-upload cache, the Model-Manager base-independent lazy-load, and
the debug endpoint are all REAL code paths. Real MLSD/depth quality + measured
VRAM land on the GPU box (Phase 8; `docs/DEFERRED_VERIFICATION.md` DV-129..DV-132).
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

from backend import config, idle_policy, model_manager, resource_monitor, session  # noqa: E402
from backend.products.image_studio import jobs  # noqa: E402

PRODUCT_ID = "image_studio"


def rule(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def _png_data_url(image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def empty_living_room():
    """A large landscape empty room: walls, a window, a doorway, a floor line."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (1920, 1200), (214, 208, 196))
    d = ImageDraw.Draw(img)
    d.rectangle([40, 40, 1880, 1160], outline=(120, 112, 100), width=6)   # room box
    d.line([40, 900, 1880, 930], fill=(90, 84, 74), width=6)              # floor line
    d.rectangle([220, 250, 620, 700], outline=(60, 60, 66), width=10)     # window
    d.line([420, 250, 420, 700], fill=(60, 60, 66), width=6)              # window mullion
    d.line([220, 475, 620, 475], fill=(60, 60, 66), width=6)
    d.rectangle([1300, 380, 1600, 1010], outline=(48, 44, 40), width=12)  # doorway
    return img


def furnished_bedroom():
    """A landscape furnished room: walls + a window + a bed + a dresser."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (1680, 1120), (206, 210, 214))
    d = ImageDraw.Draw(img)
    d.rectangle([30, 30, 1650, 1090], outline=(110, 114, 120), width=6)
    d.line([30, 820, 1650, 850], fill=(84, 88, 96), width=6)              # floor line
    d.rectangle([180, 210, 520, 560], outline=(56, 58, 64), width=10)     # window
    d.rectangle([700, 620, 1400, 980], outline=(70, 60, 52), width=8)     # bed frame
    d.rectangle([720, 560, 1380, 640], outline=(70, 60, 52), width=6)     # headboard
    d.rectangle([120, 640, 430, 980], outline=(66, 56, 48), width=8)      # dresser
    return img


def narrow_hallway():
    """A portrait hallway: tall walls, a tall door, baseboards (stress-tests the
    portrait + downscale path)."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (1080, 1800), (200, 196, 188))
    d = ImageDraw.Draw(img)
    d.rectangle([40, 40, 1040, 1760], outline=(118, 112, 104), width=6)
    d.line([40, 120, 1040, 120], fill=(96, 90, 82), width=5)              # crown line
    d.line([40, 1660, 1040, 1660], fill=(96, 90, 82), width=6)            # baseboard
    d.rectangle([360, 520, 720, 1560], outline=(50, 46, 42), width=12)    # tall door
    d.rectangle([560, 1000, 610, 1080], outline=(160, 140, 60), width=6)  # door knob
    return img


SAMPLES = [
    ("empty_living_room", empty_living_room),
    ("furnished_bedroom", furnished_bedroom),
    ("narrow_hallway", narrow_hallway),
]


def print_resources(label: str) -> None:
    res = resource_monitor.get_resources()
    vram = res["vram"]
    status = model_manager.get_manager().status()
    print(
        f"  [{label}] VRAM used ~{vram['used_gb']:.2f}GB | loaded={status['loaded_models']} "
        f"| active_product={status['active_product']}"
    )


def _poll(client: TestClient, job_id: str, timeout: float = 10.0) -> dict:
    assert jobs.join(job_id, timeout=timeout), f"job {job_id} did not finish"
    return client.get(f"/api/image_studio/job/{job_id}").json()


def extract(client: TestClient, name: str, data_url: str, out_dir: Path, *, force: bool = False) -> dict:
    response = client.post(
        "/api/image_studio/staging/structure",
        json={"image": data_url, "line_preprocessor": "mlsd", "force": force},
    )
    assert response.status_code == 200, (response.status_code, response.text)
    job = _poll(client, response.json()["id"])
    assert job["status"] == "complete", job
    meta = job["meta"]
    s = meta["structure"]
    from_cache = bool(meta.get("from_cache"))
    tag = "  <-- CACHE HIT (skipped preprocessing)" if from_cache else ""
    print(
        f"  {name}: {s['orientation']} {s['working_width']}x{s['working_height']} | "
        f"line={s['line_preprocessor_node']} depth={s['depth_preprocessor_node']} | "
        f"mode={s['mode']} from_cache={from_cache}{tag}"
    )
    key = meta["upload_key"]
    # Save the two maps (from the job's data URLs) + the source (via the debug endpoint).
    for which, image in (("line", job["images"][0]), ("depth", job["images"][1])):
        raw = base64.b64decode(image["data_url"].split(",", 1)[1])
        (out_dir / f"{name}_{which}.png").write_bytes(raw)
    for which in ("source", "line", "depth"):
        dbg = client.get(f"/api/image_studio/staging/structure/{key}/map/{which}")
        assert dbg.status_code == 200, (which, dbg.status_code)
        assert dbg.headers["content-type"] == "image/png"
        if which == "source":
            (out_dir / f"{name}_source.png").write_bytes(dbg.content)
    return job


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None,
                        help="directory to write the sample photos + maps into")
    parser.add_argument("--keep", action="store_true",
                        help="keep the session temp dir (default: leave it)")
    args = parser.parse_args()

    out_dir = args.out or Path(tempfile.mkdtemp(prefix="staging_structure_demo_"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # No-GPU VRAM fallback so the meter reads the Model Manager's estimate.
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # type: ignore[attr-defined]
    model_manager.get_manager().release_all()
    idle_policy.get_policy().clear()
    session.get_store().wipe_all()

    from backend.main import app  # imported after the monkeypatch above

    client = TestClient(app)

    rule("Task 3.1 -- Virtual Staging structure extraction (mock mode)")
    print(f"EXECUTION_MODE = {config.EXECUTION_MODE} | structure mode = "
          f"{config.component_mode('structure')}")
    print(f"working edge <= {config.IMAGE_STUDIO_STRUCTURE_WORKING_EDGE}px | "
          f"Model-Manager key = '{config.IMAGE_STUDIO_STRUCTURE_KEY}' (base-independent)")
    print(f"output dir: {out_dir}")
    print_resources("start")

    rule("1) Extract structure from 3 sample room photos")
    photos = {}
    for name, builder in SAMPLES:
        image = builder()
        (out_dir / f"{name}.png").write_bytes(base64.b64decode(_png_data_url(image).split(",", 1)[1]))
        photos[name] = _png_data_url(image)
        print(f"  built sample '{name}' ({image.size[0]}x{image.size[1]} -- oversized)")
    print()
    for name in photos:
        extract(client, name, photos[name], out_dir)

    print()
    print_resources("after 3 extractions")
    loaded = model_manager.get_manager().status()["loaded_models"]
    assert loaded == [config.IMAGE_STUDIO_STRUCTURE_KEY], loaded
    print("  base-independent CONFIRMED: only the small preprocessor set is loaded "
          "(no Flux base).")

    rule("2) Cached reuse -- the SAME photo skips preprocessing (2nd op)")
    print("  Re-extracting 'empty_living_room' (watch for the CACHE HIT log line):")
    first_job = _poll(
        client,
        client.post("/api/image_studio/staging/structure",
                    json={"image": photos["empty_living_room"]}).json()["id"],
    )
    assert first_job["meta"]["from_cache"] is True, first_job["meta"]
    print(f"  -> from_cache={first_job['meta']['from_cache']}, "
          f"phase='{first_job['phase']}' (no preprocessing, no model load)")

    rule("3) force=true re-extracts even on a cache hit")
    forced = extract(client, "empty_living_room", photos["empty_living_room"], out_dir, force=True)
    assert forced["meta"]["from_cache"] is False
    print("  -> force=true re-ran the preprocessors (from_cache=False).")

    rule("Done -- inspect the maps")
    print(f"  Sample photos + line/depth/source maps written to:\n    {out_dir}")
    print("  Open e.g. empty_living_room_line.png (white architectural lines on "
          "black) and\n  empty_living_room_depth.png (near=bright / far=dark depth "
          "proxy).")
    print("\n  In the UI: Image Studio -> Virtual Staging -> upload a room photo -> "
          "Extract structure\n  -> the collapsible 'Structure preview' shows both maps.")

    if not args.keep and args.out is None:
        print(f"\n  (temp output kept at {out_dir}; delete when done)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
