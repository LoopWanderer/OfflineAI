"""Task 3.2 mock-mode demo: Virtual Staging furnish / restyle / exterior.

Run from the repo root (works in the sandbox -- no GPU, no weights, no ComfyUI):

    python scripts/staging_demo.py [--out DIR] [--keep]

It drives the live backend through the same `POST /api/image_studio/staging/
{furnish|restyle|exterior}` + `GET /api/image_studio/job/{id}` calls
`frontend/js/image_studio.js` makes, and narrates Task 3.2's "Done when" on the
required 6-photo manual test matrix:

    2 EMPTY rooms   x 2 styles  -> furnish
    2 FURNISHED     x 2 styles  -> restyle
    2 EXTERIORS     x 2 styles  -> exterior

For each photo/style it:
  1. locks geometry with MistoLine (lineart) + ControlNet Union depth conditioned
     on the Task-3.1 structure maps (walls/windows/doors stay put -- overlay the
     saved `*_line.png` on the staged output to check);
  2. builds the furnishing/restyle/exterior prompt from the style preset + room +
     palette (+ exterior aspects), optionally with an interior style LoRA;
  3. logs the per-run peak-VRAM ESTIMATE (< 16GB) and the would-be STACKED figure
     that busts 16GB -- which is why the ControlNet pass and any IP-Adapter
     reference pass run as SEQUENTIAL passes at 1024px;
  4. saves the before (source) + after (staged) PNGs so the before/after slider
     and the geometry-lock overlay are inspectable.

It also demonstrates: a SEQUENTIAL 2-pass run (with an IP-Adapter reference),
"REFINE AGAIN" reusing the cached structure maps with NO model reload (the base
stays resident -- service policy), and the Q5_K_S -> Q4_K_M OOM fallback.

Everything runs against the real FastAPI app via `TestClient`. In mock mode the
staged images are labelled Pillow placeholders (the ComfyUI mock), but the
routing, the prompt build, the preset/LoRA resolution, the per-upload structure
cache, the Model-Manager base-independent -> control-base swap, the sequential-
pass orchestration, and the Q4_K_M fallback are ALL real code paths. Real render
quality + measured VRAM land on the GPU box (Phase 8; `docs/DEFERRED_
VERIFICATION.md` DV-133..DV-140).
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


# ---------------------------------------------------------------------------
# The 6-photo matrix -- synthetic room / exterior photos with real straight
# architectural lines so the geometry-lock maps are meaningful.
# ---------------------------------------------------------------------------


def empty_room_a():
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (1920, 1200), (216, 210, 198))
    d = ImageDraw.Draw(img)
    d.rectangle([40, 40, 1880, 1160], outline=(120, 112, 100), width=6)
    d.line([40, 900, 1880, 930], fill=(90, 84, 74), width=6)              # floor line
    d.rectangle([220, 250, 620, 700], outline=(60, 60, 66), width=10)     # window
    d.rectangle([1300, 380, 1600, 1010], outline=(48, 44, 40), width=12)  # doorway
    return img


def empty_room_b():
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (1600, 1200), (204, 206, 210))  # portrait-ish
    d = ImageDraw.Draw(img)
    d.rectangle([36, 36, 1564, 1164], outline=(112, 116, 122), width=6)
    d.line([36, 940, 1564, 960], fill=(86, 90, 98), width=6)
    d.rectangle([160, 220, 480, 640], outline=(56, 58, 64), width=10)     # window
    d.line([320, 220, 320, 640], fill=(56, 58, 64), width=6)              # mullion
    return img


def furnished_room_a():
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (1680, 1120), (206, 210, 214))
    d = ImageDraw.Draw(img)
    d.rectangle([30, 30, 1650, 1090], outline=(110, 114, 120), width=6)
    d.line([30, 820, 1650, 850], fill=(84, 88, 96), width=6)
    d.rectangle([180, 210, 520, 560], outline=(56, 58, 64), width=10)     # window
    d.rectangle([700, 620, 1400, 980], outline=(70, 60, 52), width=8)     # sofa/bed
    d.rectangle([120, 640, 430, 980], outline=(66, 56, 48), width=8)      # cabinet
    return img


def furnished_room_b():
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (1800, 1120), (212, 206, 200))
    d = ImageDraw.Draw(img)
    d.rectangle([34, 34, 1766, 1086], outline=(116, 110, 104), width=6)
    d.line([34, 860, 1766, 890], fill=(90, 84, 78), width=6)
    d.rectangle([1300, 240, 1660, 640], outline=(58, 60, 66), width=10)   # window
    d.rectangle([260, 660, 980, 1000], outline=(74, 62, 54), width=8)     # sofa
    d.rectangle([1080, 720, 1360, 1000], outline=(70, 60, 52), width=8)   # side table
    return img


def exterior_a():
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (2000, 1200), (196, 206, 216))  # sky-ish top
    d = ImageDraw.Draw(img)
    d.rectangle([300, 360, 1500, 980], outline=(96, 88, 80), width=10)    # house box
    d.polygon([(300, 360), (900, 140), (1500, 360)], outline=(80, 72, 64))  # roof
    d.rectangle([520, 620, 720, 980], outline=(60, 52, 46), width=10)     # door
    d.rectangle([980, 560, 1240, 780], outline=(58, 60, 66), width=8)     # window
    d.line([0, 980, 2000, 1000], fill=(70, 90, 60), width=8)              # ground/lawn line
    return img


def exterior_b():
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (1920, 1280), (200, 208, 214))
    d = ImageDraw.Draw(img)
    d.rectangle([260, 420, 1660, 1040], outline=(100, 92, 84), width=10)  # facade
    d.polygon([(260, 420), (960, 200), (1660, 420)], outline=(84, 76, 68))
    d.rectangle([420, 700, 640, 1040], outline=(60, 52, 46), width=10)    # door
    d.rectangle([1100, 640, 1420, 860], outline=(56, 58, 64), width=8)    # window
    d.line([0, 1040, 1920, 1060], fill=(70, 92, 58), width=10)            # lawn line
    return img


# (label, mode, photo-factory, [style_a, style_b], extras) -- the matrix.
MATRIX = [
    ("empty_room_a",     "furnish",  empty_room_a,     ["modern", "scandinavian"], {"room": "living_room", "palette": "neutral"}),
    ("empty_room_b",     "furnish",  empty_room_b,     ["farmhouse", "minimalist"], {"room": "bedroom", "palette": "warm"}),
    ("furnished_room_a", "restyle",  furnished_room_a, ["luxury", "industrial"], {"room": "living_room", "palette": "cool"}),
    ("furnished_room_b", "restyle",  furnished_room_b, ["coastal", "midcentury"], {"room": "living_room", "palette": "neutral"}),
    ("exterior_a",       "exterior", exterior_a,       ["farmhouse", "modern"], {"exterior_aspects": ["lawn", "facade", "sky"]}),
    ("exterior_b",       "exterior", exterior_b,       ["luxury", "coastal"], {"exterior_aspects": ["lawn", "sky"]}),
]


def print_resources(label: str) -> None:
    res = resource_monitor.get_resources()
    vram = res["vram"]
    status = model_manager.get_manager().status()
    print(
        f"  [{label}] VRAM used ~{vram['used_gb']:.2f}GB | loaded={status['loaded_models']} "
        f"| active_product={status['active_product']}"
    )


def _poll(client: TestClient, job_id: str, timeout: float = 12.0) -> dict:
    assert jobs.join(job_id, timeout=timeout), f"job {job_id} did not finish"
    return client.get(f"/api/image_studio/job/{job_id}").json()


def stage(client: TestClient, mode: str, body: dict, out_dir: Path, name: str) -> dict:
    resp = client.post(f"/api/image_studio/staging/{mode}", json=body)
    assert resp.status_code == 200, (resp.status_code, resp.text)
    job = _poll(client, resp.json()["id"])
    assert job["status"] == "complete", job
    meta = job["meta"]
    st = meta["staging"]
    limit = config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB
    seq = "sequential 2-pass" if meta.get("sequential_passes") else "single geometry pass"
    fits = "OK" if meta["est_peak_vram_gb"] < limit else "!!"
    busts = "busts 16GB" if meta["est_stacked_vram_gb"] > limit else "fits"
    print(
        f"  {name}: base={meta['base']} | fidelity={st['structure_fidelity']} "
        f"(strength {st['control_strength']}/{st['depth_strength']}) | "
        f"creativity={st['creativity']} (denoise {st['denoise']}) | lora={st['lora']}"
    )
    print(
        f"      {seq} | peak ~{meta['est_peak_vram_gb']:.1f}GB < {limit:.0f}GB [{fits}] "
        f"| would-be stacked ~{meta['est_stacked_vram_gb']:.1f}GB ({busts}) | "
        f"structure from_cache={meta.get('from_cache')}"
    )
    print(f"      prompt: {st['prompt'][:96]}...")
    # Save before (source, via the structure debug endpoint) + after (staged).
    key = meta["structure"]["upload_key"]
    src = client.get(f"/api/image_studio/staging/structure/{key}/map/source")
    line = client.get(f"/api/image_studio/staging/structure/{key}/map/line")
    if src.status_code == 200:
        (out_dir / f"{name}_before.png").write_bytes(src.content)
    if line.status_code == 200:
        (out_dir / f"{name}_line.png").write_bytes(line.content)  # overlay this to check geometry
    raw = base64.b64decode(job["images"][0]["data_url"].split(",", 1)[1])
    (out_dir / f"{name}_after.png").write_bytes(raw)
    return job


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None,
                        help="directory to write the before/after PNGs into")
    parser.add_argument("--keep", action="store_true", help="keep the session temp dir")
    args = parser.parse_args()

    out_dir = args.out or Path(tempfile.mkdtemp(prefix="staging_demo_"))
    out_dir.mkdir(parents=True, exist_ok=True)

    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # type: ignore[attr-defined]
    model_manager.get_manager().release_all()
    idle_policy.get_policy().clear()
    session.get_store().wipe_all()

    from backend.main import app  # imported after the monkeypatch above

    client = TestClient(app)

    rule("Task 3.2 -- Virtual Staging: furnish / restyle / exterior (mock mode)")
    print(f"EXECUTION_MODE = {config.EXECUTION_MODE} | comfy mode = "
          f"{config.component_mode('comfy')} | control base = {config.IMAGE_STUDIO_STAGING_KEY} "
          f"(Flux GGUF Q5_K_S)")
    print(f"Writing before/after PNGs to: {out_dir}")
    print("Overlay each *_line.png on its *_after.png to confirm walls/windows/doors stay put.")

    rule("The 6-photo matrix: 2 empty x 2 styles + 2 furnished x 2 styles + 2 exteriors x 2 styles")
    for name, mode, factory, styles, extras in MATRIX:
        data_url = _png_data_url(factory())
        print(f"\n[{mode.upper()}] {name}")
        for style in styles:
            body = {"image": data_url, "style": style, **extras}
            stage(client, mode, body, out_dir, f"{name}_{style}")
        print_resources(f"after {name}")

    rule("Sequential 2-pass: furnish + an IP-Adapter style reference (§4.3)")
    room = _png_data_url(empty_room_a())
    ref = _png_data_url(furnished_room_a())
    job = stage(client, "furnish",
                {"image": room, "style": "luxury", "reference": ref, "creativity": 0.5},
                out_dir, "seq_furnish_with_reference")
    passes = [(p["name"], p["base"], p["est_vram_gb"]) for p in job["meta"]["passes"]]
    print(f"  passes: {passes} | freed_between_passes={job['meta'].get('freed_between_passes')}")
    print("  -> the ControlNet stack is freed before the IP-Adapter loads, so the two never co-reside.")

    rule("Refine again: same photo + a new style -> cache reuse, NO reload (service policy)")
    print_resources("before refine")
    stage(client, "furnish", {"image": room, "style": "modern"}, out_dir, "refine_again")
    print_resources("after refine")
    print("  -> structure from_cache=True and the control base stayed resident (no reload).")

    rule("Q5_K_S -> Q4_K_M OOM fallback (forced by raising the resolution edge in the sandbox)")
    edge = config.IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX
    config.IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX = 256  # force the mock to OOM on Q5_K_S
    try:
        job = stage(client, "furnish", {"image": _png_data_url(empty_room_b()), "style": "modern"},
                    out_dir, "oom_fallback")
        assert job["meta"]["base"] == "Q4_K_M", job["meta"]
        print("  -> Q5_K_S OOM'd, ComfyUI VRAM freed, retried on Q4_K_M (~11.9GB) -- staged OK.")
    finally:
        config.IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX = edge

    rule("Release VRAM -> baseline")
    client.post("/api/vram/release")
    print_resources("after release")

    rule("Done (sandbox tier)")
    print("All staging modes ran end to end on the 6-photo matrix; geometry is locked by")
    print("MistoLine + Union depth (overlay the saved line maps to verify), the sequential")
    print("path keeps peak VRAM < 16GB while the stacked alternative busts it, refine-again")
    print("reuses the cache with no reload, and the Q4_K_M fallback recovers from OOM.")
    print("Real render quality + measured VRAM: docs/DEFERRED_VERIFICATION.md (DV-133..DV-140).")

    if not args.keep:
        session.get_store().wipe_all()
    model_manager.get_manager().release_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
