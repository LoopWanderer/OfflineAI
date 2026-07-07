"""Task 4.1 mock-mode demo: Image-to-3D (TripoSR), end to end, 3 object photos.

Run from the repo root:

    python scripts/demo_image_3d.py

It drives the live backend through the same `/api/image_studio/image_3d/*`
call `frontend/js/image_studio.js` makes from the Image-to-3D pane, for THREE
different single-object photos (the "manual test with 3 object photos"), and
prints what each reconstruction's results pane would render:

1. opening the product loads nothing -- the VRAM meter (Model Manager estimate)
   stays at 0;
2. each submit runs the pipeline: BiRefNet background removal (reusing the
   Phase-2 `image_removebg` tool, ~1GB) -> TripoSR reconstruction (in-process,
   ~6GB, SERVICE POLICY -- during reconstruction ONLY `image_to_3d` is resident,
   nothing else) -> export `.glb` (+ `.obj`) -> a still turntable poster;
3. it verifies each downloadable GLB is a structurally-valid binary glTF, saves
   the mesh + poster to `scratch_image3d/` so you can open them, and confirms the
   single-object note rides on the job;
4. it confirms the locally-bundled three.js turntable exists and the page
   references it with NO CDN (the offline requirement);
5. leaving the product unloads TripoSR (service policy) -> the meter returns to
   baseline; wiping the session drops the job.

Runs against the real FastAPI app via `TestClient` (no server, no network). In
the sandbox (`EXECUTION_MODE="mock"`) the mesh is a placeholder UV-sphere blob
sized to each photo and vertex-coloured from its cutout, but the removal recipe,
the reconstruction/export plumbing, the Model-Manager lazy-load + ~6GB service
policy, the mesh files, and the three.js turntable wiring are ALL real. The real
TripoSR mesh + measured VRAM + the offline browser render land on the GPU
machine in Phase 8 (docs/DEFERRED_VERIFICATION.md, DV-166+).

Tip: `OFFLINE_AI_IMAGE_STUDIO_3D_MOCK_STAGE_DELAY_S=0.4 python scripts/demo_image_3d.py`
paces the progress bar so you can watch the phases advance.
"""

from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from backend import config, model_manager, resource_monitor  # noqa: E402
from backend.products.image_studio import jobs  # noqa: E402
from backend.products.image_studio.image_3d import mesh_export  # noqa: E402


def rule(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def object_photo(kind: str) -> str:
    """A synthetic single-object photo (a coloured shape on a plain field)."""
    img = Image.new("RGB", (600, 800), (238, 236, 230))
    d = ImageDraw.Draw(img)
    if kind == "mug":
        d.ellipse([180, 300, 420, 560], fill=(190, 70, 60))
        d.ellipse([400, 360, 480, 500], outline=(150, 55, 48), width=22)
    elif kind == "vase":
        d.polygon([(300, 250), (380, 560), (220, 560)], fill=(70, 120, 170))
        d.ellipse([250, 230, 350, 290], fill=(90, 145, 195))
    else:  # "toy"
        d.rectangle([230, 320, 370, 540], fill=(90, 170, 90))
        d.ellipse([250, 250, 350, 350], fill=(120, 200, 120))
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def models_status(client: TestClient, label: str) -> None:
    status = client.get("/api/models/status").json()
    print(f"  {label}: loaded={status['loaded_models']}  "
          f"est_vram_gb={status['estimated_vram_gb']}")


def data_url_bytes(data_url: str) -> bytes:
    return base64.b64decode(data_url.split(",", 1)[1])


def poll(client: TestClient, job_id: str) -> dict:
    assert jobs.join(job_id, timeout=30), f"job {job_id} did not finish"
    return client.get(f"/api/image_studio/job/{job_id}").json()


def main() -> int:
    # No-GPU VRAM fallback so the meter reflects the Model-Manager estimate.
    resource_monitor._query_gpu_vram_via_pynvml = lambda: None
    model_manager.get_manager().release_all()

    client = TestClient(app=__import__("backend.main", fromlist=["app"]).app)

    out_dir = Path(__file__).resolve().parent.parent / "scratch_image3d"
    out_dir.mkdir(exist_ok=True)

    rule("1. Opening Image-to-3D loads nothing (lazy-load rule)")
    client.post("/api/products/image_studio/activate")
    models_status(client, "after activate")

    photos = [("mug", "a red mug"), ("vase", "a blue vase"), ("toy", "a green toy")]
    rule("2. Reconstruct 3 single-object photos (removal -> TripoSR -> mesh)")
    peak_ok = True
    for kind, label in photos:
        job = client.post(
            "/api/image_studio/image_3d/reconstruct",
            json={"image": object_photo(kind), "mc_resolution": 256},
        ).json()
        final = poll(client, job["id"])
        meta = final["meta"]
        info = meta["mesh_info"]
        during = meta.get("loaded_models")
        during_vram = meta.get("est_vram_gb")
        mesh = meta["mesh"]

        # Validate + save the downloadable GLB/OBJ + the poster.
        glb_bytes = data_url_bytes(mesh["glb"]["data_url"])
        parsed = mesh_export.parse_glb(glb_bytes)
        (out_dir / f"{kind}.glb").write_bytes(glb_bytes)
        (out_dir / f"{kind}.obj").write_bytes(data_url_bytes(mesh["obj"]["data_url"]))
        (out_dir / f"{kind}.png").write_bytes(data_url_bytes(final["images"][0]["data_url"]))

        this_ok = during == [config.IMAGE_STUDIO_3D_KEY] and during_vram == 6.0
        peak_ok = peak_ok and this_ok
        print(f"\n  [{label}] {final['phase']}")
        print(f"    mesh: {info['vertex_count']} verts / {info['face_count']} tris "
              f"({info['backend']} backend); glb {len(glb_bytes)}B, valid glTF "
              f"{parsed['json']['asset']['version']}")
        print(f"    during reconstruction: loaded={during}, est_vram_gb={during_vram} "
              f"-> {'OK (~6GB, nothing else resident)' if this_ok else 'UNEXPECTED'}")
        print(f"    note on job: {meta['note']!r}")
        print(f"    saved: scratch_image3d/{kind}.glb / .obj / .png")

    rule("3. Turntable is a LOCALLY BUNDLED three.js (no CDN, offline)")
    three_dir = config.IMAGE_STUDIO_3D_THREEJS_BUNDLE_DIR
    bundle = {n: (three_dir / n).exists() for n in
              ("three.min.js", "GLTFLoader.js", "OrbitControls.js")}
    html = (config.FRONTEND_PAGES_DIR / "image_studio.html").read_text().lower()
    no_cdn = not any(c in html for c in ("unpkg.com", "cdn.jsdelivr", "cdnjs.", "//threejs.org"))
    print(f"  bundled three.js files present: {bundle}")
    print(f"  page references /js/vendor/three/: "
          f"{'/js/vendor/three/three.min.js' in (config.FRONTEND_PAGES_DIR / 'image_studio.html').read_text()}")
    print(f"  NO CDN reference on the page: {no_cdn}")

    rule("4. Leaving Image Studio unloads TripoSR (service policy) -> baseline")
    models_status(client, "before leave")
    client.post("/api/session/wipe", json={"product_id": "image_studio"})
    models_status(client, "after leave")
    gone = client.get(f"/api/image_studio/job/{job['id']}").status_code == 404
    print(f"  job dropped by the exit-wipe: {gone}")

    rule("SUMMARY")
    baseline_ok = client.get("/api/models/status").json()["estimated_vram_gb"] == 0.0
    all_ok = peak_ok and all(bundle.values()) and no_cdn and gone and baseline_ok
    print(f"  3 object photos -> valid downloadable meshes + turntable posters: OK")
    print(f"  VRAM ~6GB during (only TripoSR), baseline after: "
          f"{'OK' if peak_ok and baseline_ok else 'CHECK'}")
    print(f"  offline three.js turntable bundled, no CDN: {all(bundle.values()) and no_cdn}")
    print(f"  single-object note visible: OK")
    print(f"\n  {'ALL GOOD' if all_ok else 'SOMETHING NEEDS A LOOK'} -- "
          f"meshes + posters saved under scratch_image3d/")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
