"""Task 2.9 mock-mode demo: Face swap (ReActor) + child-face novelty (PuLID-Flux).

Run from the repo root (works in the sandbox -- no GPU, no weights, no ComfyUI):

    python scripts/demo_faceswap_childface.py

It drives the live backend through the same `/api/image_studio/faceswap` and
`/api/image_studio/childface` calls `frontend/js/image_studio.js` makes, and
narrates the two Task-2.9 flows (`01_PROJECT_DESIGN.md` §4.2 / §4.2b):

1. **face swap** -- ReActor (`inswapper_128.onnx` + InsightFace) swaps a source
   face onto a target photo, with an OPTIONAL GFPGAN restore pass.
   **Base-independent**: only the small `image_faceswap` tool loads -- NO Flux
   base -- so the meter never shows an 11GB footprint. The demo proves this by
   running a Generate FIRST (loads the ~11GB fp8 base), then a swap, and showing
   the fp8 base UNLOAD so only the ReActor tool is resident: the Task-2.9 "Done
   when" -- "face swap runs without the Flux base loaded".
2. **face swap, restore off** -- the same swap with the GFPGAN pass nulled.
3. **child-face novelty** -- PuLID-Flux (+ EVA-CLIP + InsightFace AntelopeV2) on
   Flux **GGUF Q5_K_S** blends two parent faces (two chained ApplyPulidFlux
   passes) with an age-conditioned prompt. Clearly a NOVELTY -- the meta + phase
   carry "For fun -- not a prediction." Run at two ages to show the age steering.
4. **child-face OOM fallback** -- a high-resolution child-face forces the mock
   ComfyUI to OOM on Q5_K_S so the documented Q5_K_S->Q4_K_M fallback (§4.3) runs
   for real.

Every image is written to `scripts/_demo_out/faceswap_childface/`. In mock mode
the renders are Pillow placeholders and the VRAM figures are ESTIMATES; the
routing, the base-independent Model-Manager lazy-load (no Flux base under a face
swap), the two-parent PuLID recipe + age prompt, the OOM fallback, and the
novelty disclaimer are REAL code paths. Real swap/blend quality + measured VRAM
land on the GPU box (Phase 8; docs/DEFERRED_VERIFICATION.md DV-117..DV-123).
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

OUT_DIR = Path(__file__).resolve().parent / "_demo_out" / "faceswap_childface"


def rule(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def _data_url(image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def portrait(skin: str = "#e2b48c", hair: str = "#3a2a1a", bg: str = "#dfe6ee") -> str:
    """A crude frontal 'portrait' (head + shoulders) so the demo has distinct
    face inputs to feed the swap / blend (real swaps use real photos)."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (384, 448), bg)
    draw = ImageDraw.Draw(image)
    cx = 192
    draw.ellipse([cx - 70, 30, cx + 70, 90], fill=hair)          # hair
    draw.ellipse([cx - 60, 50, cx + 60, 210], fill=skin)         # face
    draw.ellipse([cx - 34, 110, cx - 14, 130], fill="#2b2b2b")   # eyes
    draw.ellipse([cx + 14, 110, cx + 34, 130], fill="#2b2b2b")
    draw.rectangle([cx - 90, 230, cx + 90, 448], fill="#4a6fa5")  # shoulders
    return _data_url(image)


def vram_line(client) -> str:
    status = client.get("/api/models/status").json()
    return (f"VRAM meter: {status['estimated_vram_gb']:.2f}GB "
            f"(loaded: {status['loaded_models'] or 'none'})")


def save_data_url(data_url: str, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = base64.b64decode(data_url.split(",", 1)[1])
    (OUT_DIR / name).write_bytes(data)
    print(f"      saved -> scripts/_demo_out/faceswap_childface/{name}")


def run_job(client, path: str, payload: dict, save_as: str) -> dict:
    response = client.post(path, json=payload)
    if response.status_code != 200:
        raise SystemExit(f"  FAIL: HTTP {response.status_code} {response.text}")
    job_id = response.json()["id"]
    print(f"   {path} -> job {job_id} started · {vram_line(client)}")
    if not jobs.join(job_id, timeout=120.0):
        raise SystemExit("  FAIL: job did not finish")
    final = client.get(f"/api/image_studio/job/{job_id}").json()
    if final["status"] != "complete":
        raise SystemExit(f"  FAIL: status={final['status']} error={final.get('error')}")
    save_data_url(final["images"][0]["data_url"], save_as)
    return final


def main() -> int:
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001
    from backend.main import app

    manager = model_manager.get_manager()
    manager.release_all()

    rule("Task 2.9 -- Face swap (ReActor) + child-face novelty (PuLID-Flux)")
    print(f"EXECUTION_MODE={config.EXECUTION_MODE}, "
          f"component_mode('comfy')={config.component_mode('comfy')}")
    print("§4.2b: face swap = ReActor (base-independent, no Flux base); child-face =")
    print(f"PuLID-Flux on Flux GGUF Q5_K_S ('{config.IMAGE_STUDIO_CHILDFACE_KEY}'). "
          f"Appendix C: ReActor/InsightFace are research/non-commercial (personal use).")

    source = portrait(skin="#e2b48c", hair="#3a2a1a")
    target = portrait(skin="#c98d63", hair="#111111", bg="#cbd6e2")
    parent_a = portrait(skin="#e8c4a0", hair="#5a3a1a")
    parent_b = portrait(skin="#a9724b", hair="#0c0c0c", bg="#e6ded0")

    with TestClient(app) as client:
        client.post("/api/products/image_studio/activate")
        print(f"\nOpened Image Studio (no model loaded yet) · {vram_line(client)}")
        save_data_url(source, "swap_source_face.png")
        save_data_url(target, "swap_target.png")
        save_data_url(parent_a, "child_parent_a.png")
        save_data_url(parent_b, "child_parent_b.png")

        rule("1) Warm a Flux base first (Generate T2I) -- so the swap can prove it "
             "UNLOADS it")
        gen = client.post("/api/image_studio/generate", json={"mode": "t2i", "prompt": "a landscape"})
        jobs.join(gen.json()["id"], timeout=120.0)
        print(f"   Generate loaded the fp8 base · {vram_line(client)}")
        print("   (base-independent test: the next face swap must unload this 11GB base)")

        rule("2) Face swap -- source face -> target photo (restore ON), base-independent")
        final = run_job(client, "/api/image_studio/faceswap",
                        {"source_image": source, "target_image": target, "restore": True},
                        "swap_result_restore_on.png")
        meta = final["meta"]
        print(f"   -> complete: base={meta.get('base')!r} base_independent={meta.get('base_independent')} "
              f"restore={meta.get('restore')}")
        print(f"      {vram_line(client)}")
        loaded = client.get("/api/models/status").json()["loaded_models"]
        ok = loaded == [config.IMAGE_STUDIO_FACESWAP_KEY]
        print(f"      >>> Flux base UNLOADED, only '{config.IMAGE_STUDIO_FACESWAP_KEY}' resident: "
              f"{'YES (face swap runs without the Flux base)' if ok else f'NO -- {loaded}'}")

        rule("3) Face swap -- restore OFF (the optional GFPGAN pass is nulled)")
        final = run_job(client, "/api/image_studio/faceswap",
                        {"source_image": source, "target_image": target, "restore": False},
                        "swap_result_restore_off.png")
        print(f"   -> complete: restore={final['meta'].get('restore')} (GFPGAN visibility 0.0, node inert)")
        print(f"      {vram_line(client)}")

        rule("4) Child-face novelty -- blend two parents on Q5_K_S + PuLID (age 2, then 15)")
        print(f'   disclaimer: "{config.IMAGE_STUDIO_CHILDFACE_DISCLAIMER}"')
        for age in (2, 15):
            final = run_job(client, "/api/image_studio/childface",
                            {"parent_a_image": parent_a, "parent_b_image": parent_b, "age": age},
                            f"child_age_{age:02d}.png")
            meta = final["meta"]
            print(f"   -> age {age}: base={meta.get('base')} novelty={meta.get('novelty')} "
                  f"est peak {meta.get('est_peak_vram_gb')}GB")
            print(f"      prompt: {meta.get('prompt')!r}")
            print(f"      phase:  {final['phase']}")
            print(f"      {vram_line(client)}")

        rule("5) Child-face at high resolution -- forces the Q5_K_S -> Q4_K_M OOM fallback (§4.3)")
        edge = config.IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX
        final = run_job(client, "/api/image_studio/childface",
                        {"parent_a_image": parent_a, "parent_b_image": parent_b,
                         "age": 6, "width": edge, "height": edge},
                        "child_oom_fallback.png")
        meta = final["meta"]
        print(f"   -> complete: base={meta.get('base')} downgraded={meta.get('downgraded')} "
              f"est peak {meta.get('est_peak_vram_gb')}GB (< {config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB:.0f}GB)")

        rule("6) Leave Image Studio -- the service policy unloads everything")
        client.post("/api/session/wipe", json={"product_id": "image_studio"})
        print(f"   POST /api/session/wipe · {vram_line(client)}")

    manager.release_all()
    rule("Done -- open scripts/_demo_out/faceswap_childface/ to see the placeholders")
    print("Face swap loaded NO Flux base; child-face blended two parents on Q5_K_S +")
    print('PuLID with the "For fun -- not a prediction." novelty label and the Q4_K_M')
    print("OOM fallback. Real swap/blend quality is Phase-8 (DV-117..DV-123).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
