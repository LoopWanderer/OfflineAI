"""Tests for Image-to-3D -- TripoSR (Task 4.1).

`01_PROJECT_DESIGN.md` §4.2 "Image-to-3D (TripoSR) -- single image -> mesh +
turntable (single objects)" + the risk row "TRELLIS needs >=24GB -- cut. Use
TripoSR". Task 4.1 turns one single-object photo into a downloadable mesh
(`.glb` + `.obj`) + an interactive turntable, via: BiRefNet background removal
(reusing the Phase-2 `image_removebg` tool) -> TripoSR reconstruction (in-process,
~6GB, service policy -- nothing else resident) -> export -> a locally-bundled
three.js turntable.

Covers:
  * `mesh_export.py` -- valid binary glTF (GLB parses; positions/indices/colours
    accessors), Wavefront OBJ, the UV-sphere generator, and the software poster
    render (all pure numpy + Pillow).
  * `triposr.py` -- the mock reconstructor builds a valid mesh + sidecar; the
    load/unload flag; the mode switch (`build_reconstructor` picks mock in the
    sandbox); Model-Manager registration.
  * `service.py` (HTTP) -- the reconstruct endpoint round-trips through the
    shared job poll, carries the mesh as data URLs + the single-object note, the
    poster as the job image, VRAM ~6GB with ONLY `image_to_3d` resident during
    reconstruction and baseline after leaving the product, the remove-background
    on/off paths, and the upload-size / bad-image guards.
  * The offline turntable -- the three.js bundle is present and LOCAL (no CDN),
    the page references it, and the viewer loads the GLB in-memory (parse()).

Sandbox (`dev_phases/01_SANDBOX_WORKFLOW.md`): everything here runs in mock mode;
real TripoSR mesh quality, measured VRAM, and the offline browser render are
Phase-8 ledger rows (docs/DEFERRED_VERIFICATION.md, DV-166+).
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend import config, idle_policy, model_manager, resource_monitor, session
from backend.main import app
from backend.products.image_studio import jobs
from backend.products.image_studio.image_3d import mesh_export, triposr
from backend.products.image_studio.image_3d import service as image_3d_service

client = TestClient(app)

THREEJS_DIR = config.IMAGE_STUDIO_3D_THREEJS_BUNDLE_DIR
IMAGE_STUDIO_HTML = config.FRONTEND_PAGES_DIR / "image_studio.html"
VIEWER_JS = config.FRONTEND_JS_DIR / "image3d_viewer.js"


# ---------------------------------------------------------------------------
# Helpers + fixtures
# ---------------------------------------------------------------------------


def _object_image(width: int = 600, height: int = 800, colour=(210, 70, 55)) -> Image.Image:
    """A synthetic single object (a coloured blob) centred on a plain field --
    the head-on single-object photo TripoSR is meant for."""
    img = Image.new("RGB", (width, height), (238, 236, 230))
    d = ImageDraw.Draw(img)
    d.ellipse([width * 0.25, height * 0.28, width * 0.75, height * 0.72], fill=colour)
    return img


def _png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _object_png(width: int = 600, height: int = 800) -> str:
    return "data:image/png;base64," + base64.b64encode(
        _png_bytes(_object_image(width, height))
    ).decode("ascii")


@pytest.fixture()
def studio_env(monkeypatch, tmp_path):
    """Fresh Model Manager / idle policy / session (temp tree) + no-GPU VRAM
    fallback + a clean TripoSR singleton (mirrors test_virtual_staging.py)."""
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    store = session.get_store()
    monkeypatch.setattr(store, "tmp_root", tmp_path / "session_tmp")
    manager = model_manager.get_manager()
    policy = idle_policy.get_policy()
    manager.release_all()
    policy.clear()
    store.wipe_all()
    triposr.reset_reconstructor()
    yield
    manager.release_all()
    policy.clear()
    store.wipe_all()
    triposr.reset_reconstructor()


def _poll(job_id: str, timeout: float = 20.0) -> dict:
    assert jobs.join(job_id, timeout=timeout), f"job {job_id} did not finish"
    response = client.get(f"/api/image_studio/job/{job_id}")
    assert response.status_code == 200
    return response.json()


def _loaded():
    return client.get("/api/models/status").json()["loaded_models"]


def _data_url_bytes(data_url: str) -> bytes:
    return base64.b64decode(data_url.split(",", 1)[1])


# ===========================================================================
# mesh_export.py -- GLB / OBJ / poster (pure Python, no engine)
# ===========================================================================


def test_uv_sphere_is_a_valid_triangle_mesh():
    mesh = mesh_export.uv_sphere(rings=8, segments=12)
    assert mesh.vertex_count > 0
    assert mesh.face_count == 8 * 12 * 2  # two triangles per grid quad
    assert mesh.faces.max() < mesh.vertex_count  # every index in range


def test_build_glb_is_structurally_valid_and_parses():
    mesh = mesh_export.uv_sphere(rings=6, segments=8)
    mesh.colors = np.tile(np.array([[200, 50, 40]], dtype=np.uint8), (mesh.vertex_count, 1))
    glb = mesh_export.build_glb(mesh)

    # 4-byte aligned, correct magic/length.
    assert len(glb) % 4 == 0
    assert glb[:4] == b"glTF"
    parsed = mesh_export.parse_glb(glb)
    gltf = parsed["json"]
    assert gltf["asset"]["version"] == "2.0"
    prim = gltf["meshes"][0]["primitives"][0]
    # POSITION + COLOR_0 attributes + an indices accessor + triangles.
    assert prim["attributes"]["POSITION"] is not None
    assert "COLOR_0" in prim["attributes"]
    assert prim["mode"] == 4
    assert len(gltf["accessors"]) == 3  # indices, positions, colours
    # The POSITION accessor carries min/max (required by the spec).
    pos = gltf["accessors"][prim["attributes"]["POSITION"]]
    assert len(pos["min"]) == 3 and len(pos["max"]) == 3


def test_build_glb_without_colours_omits_color0():
    mesh = mesh_export.uv_sphere(rings=5, segments=6)
    parsed = mesh_export.parse_glb(mesh_export.build_glb(mesh))
    prim = parsed["json"]["meshes"][0]["primitives"][0]
    assert "COLOR_0" not in prim["attributes"]
    assert len(parsed["json"]["accessors"]) == 2  # indices + positions only


def test_write_glb_and_obj_files(tmp_path):
    mesh = mesh_export.uv_sphere(rings=6, segments=8)
    glb_path = mesh_export.write_glb(mesh, tmp_path / "m.glb")
    obj_path = mesh_export.write_obj(mesh, tmp_path / "m.obj")
    assert glb_path.read_bytes()[:4] == b"glTF"
    obj_text = obj_path.read_text()
    assert obj_text.count("\nv ") + obj_text.startswith("v ") >= mesh.vertex_count - 1
    assert "\nf " in obj_text  # has faces
    # OBJ faces are 1-indexed and never reference vertex 0.
    face_lines = [ln for ln in obj_text.splitlines() if ln.startswith("f ")]
    assert face_lines and all(int(tok) >= 1 for ln in face_lines for tok in ln.split()[1:])


def test_parse_glb_rejects_garbage():
    with pytest.raises(ValueError):
        mesh_export.parse_glb(b"not a glb at all")


def test_build_glb_rejects_empty_mesh():
    empty = mesh_export.Mesh(vertices=np.zeros((0, 3)), faces=np.zeros((0, 3)))
    with pytest.raises(ValueError):
        mesh_export.build_glb(empty)


def test_render_preview_png_is_a_png():
    mesh = mesh_export.uv_sphere(rings=8, segments=12)
    mesh.colors = np.tile(np.array([[120, 200, 90]], dtype=np.uint8), (mesh.vertex_count, 1))
    png = mesh_export.render_preview_png(mesh, size=96)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    with Image.open(io.BytesIO(png)) as img:
        assert img.size == (96, 96)
        # The mesh is drawn (not a blank background) -> more than one colour.
        assert len(img.convert("RGB").getcolors(maxcolors=100000)) > 1


# ===========================================================================
# triposr.py -- the mock reconstructor + Model-Manager wiring
# ===========================================================================


def test_build_reconstructor_is_mock_in_sandbox():
    assert config.component_mode("triposr") == "mock"
    assert isinstance(triposr.build_reconstructor(), triposr.MockTripoSR)


def test_mock_reconstruct_produces_valid_mesh_and_sidecar(tmp_path):
    src = tmp_path / "obj.png"
    src.write_bytes(_png_bytes(_object_image()))
    out = tmp_path / "out"
    events = []
    result = triposr.MockTripoSR().reconstruct(
        src, out, foreground_ratio=0.85, mc_resolution=256,
        on_progress=lambda f, p: events.append((f, p)),
    )
    assert isinstance(result, triposr.MeshResult)
    assert result.backend == "mock"
    assert result.vertex_count > 0 and result.face_count > 0
    # Valid, parseable GLB + a real OBJ + a poster + the input sidecar.
    assert mesh_export.parse_glb(result.glb_path)["json"]["asset"]["version"] == "2.0"
    assert result.obj_path.read_text().startswith("# OFFLINE AI")
    assert result.preview_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    sidecar = json.loads((out / "model.json").read_text())
    assert sidecar["backend"] == "mock"
    assert sidecar["source_image"] == "obj.png"
    # Progress ran monotonically to 1.0.
    assert events[0][0] <= events[-1][0]
    assert events[-1][0] == pytest.approx(1.0)


def test_mock_reconstruct_echoes_photo_aspect(tmp_path):
    """A tall photo yields a taller-than-wide blob (the mock echoes aspect)."""
    src = tmp_path / "tall.png"
    src.write_bytes(_png_bytes(_object_image(400, 800)))
    result = triposr.MockTripoSR().reconstruct(
        src, tmp_path / "out", foreground_ratio=0.85, mc_resolution=128
    )
    lo, hi = mesh_export.parse_glb(result.glb_path)["json"]["accessors"][1]["min"], None
    # Reload the mesh bounds from the accessor min/max (y-extent > x-extent).
    acc = mesh_export.parse_glb(result.glb_path)["json"]["accessors"][1]
    x_extent = acc["max"][0] - acc["min"][0]
    y_extent = acc["max"][1] - acc["min"][1]
    assert y_extent > x_extent


def test_reconstructor_load_unload_flag():
    rec = triposr.MockTripoSR()
    assert not rec.is_loaded
    rec.load()
    assert rec.is_loaded
    rec.unload()
    assert not rec.is_loaded


def test_register_with_manager_wires_the_loader(studio_env):
    manager = model_manager.get_manager()
    triposr.register_with_manager(manager)
    entry = manager.registry[config.IMAGE_STUDIO_3D_KEY]
    assert entry.loader is not None and entry.unloader is not None
    # Acquiring it runs the loader -> the singleton is loaded + ~6GB on the meter.
    manager.acquire("image_studio", [config.IMAGE_STUDIO_3D_KEY])
    assert triposr.get_reconstructor().is_loaded
    assert manager.estimated_vram_gb() == pytest.approx(6.0)
    manager.release_all()
    assert not triposr.get_reconstructor().is_loaded


# ===========================================================================
# service.py (HTTP) -- the reconstruct endpoint end to end
# ===========================================================================


def test_reconstruct_round_trips_to_a_downloadable_mesh(studio_env):
    resp = client.post("/api/image_studio/image_3d/reconstruct", json={"image": _object_png()})
    assert resp.status_code == 200
    job = resp.json()
    assert job["mode"] == "image_3d"
    final = _poll(job["id"])
    assert final["status"] == "complete", final
    assert final["progress"] == 1.0

    meta = final["meta"]
    # The mesh files are carried as downloadable data URLs...
    mesh = meta["mesh"]
    assert mesh["glb"]["filename"] == "model.glb"
    assert mesh["obj"]["filename"] == "model.obj"
    assert mesh["glb"]["data_url"].startswith("data:model/gltf-binary;base64,")
    # ...and the GLB actually parses as a valid glTF (the downloadable artifact).
    glb_bytes = _data_url_bytes(mesh["glb"]["data_url"])
    assert mesh_export.parse_glb(glb_bytes)["json"]["asset"]["version"] == "2.0"
    assert _data_url_bytes(mesh["obj"]["data_url"]).startswith(b"# OFFLINE AI")

    # A still poster is the job image (feeds the results grid + the viewer poster).
    assert len(final["images"]) == 1
    assert final["images"][0]["mime"] == "image/png"

    # The single-object note is on the job (the "note is visible" requirement).
    assert "single objects photographed head-on" in meta["note"]
    assert meta["mesh_info"]["backend"] == "mock"
    assert meta["mesh_info"]["face_count"] > 0


def test_reconstruction_uses_only_triposr_vram_then_baseline(studio_env, monkeypatch):
    """VRAM ~6GB during reconstruction with NOTHING else resident (service
    policy), and baseline after leaving Image Studio (the Task-4.1 "Done when")."""
    captured = {}
    real_reconstruct = triposr.MockTripoSR.reconstruct

    def spy(self, *args, **kwargs):
        status = model_manager.get_manager().status()
        captured["loaded"] = list(status["loaded_models"])
        captured["vram"] = status["estimated_vram_gb"]
        return real_reconstruct(self, *args, **kwargs)

    monkeypatch.setattr(triposr.MockTripoSR, "reconstruct", spy)

    job = client.post(
        "/api/image_studio/image_3d/reconstruct", json={"image": _object_png()}
    ).json()
    final = _poll(job["id"])
    assert final["status"] == "complete"

    # At the moment TripoSR ran, ONLY image_to_3d was resident at ~6GB -- the
    # BiRefNet removal tool was unloaded first (nothing else co-resident).
    assert captured["loaded"] == [config.IMAGE_STUDIO_3D_KEY]
    assert captured["vram"] == pytest.approx(6.0)
    # The job meta records the same for the UI.
    assert final["meta"]["est_vram_gb"] == pytest.approx(6.0)
    assert final["meta"]["loaded_models"] == [config.IMAGE_STUDIO_3D_KEY]

    # Leaving Image Studio (service-style) drops everything to baseline.
    assert _loaded() == [config.IMAGE_STUDIO_3D_KEY]
    client.post("/api/session/wipe", json={"product_id": "image_studio"})
    assert _loaded() == []
    assert client.get("/api/models/status").json()["estimated_vram_gb"] == pytest.approx(0.0)


def test_remove_background_pre_pass_feeds_the_cutout(studio_env, tmp_path):
    """With remove_background=True the BiRefNet cutout (not the raw upload) is
    what TripoSR reconstructs (the sidecar records the source it received)."""
    job = client.post(
        "/api/image_studio/image_3d/reconstruct",
        json={"image": _object_png(), "remove_background": True},
    ).json()
    final = _poll(job["id"])
    assert final["status"] == "complete"
    assert final["meta"]["remove_background"] is True
    # The per-job results dir holds the sidecar naming the reconstructed source.
    results = session.get_store().tmp_root / "image_studio" / "results" / job["id"]
    sidecar = json.loads((results / "model.json").read_text())
    assert sidecar["source_image"] == "cutout.png"  # the BiRefNet output


def test_remove_background_off_uses_the_upload_directly(studio_env):
    job = client.post(
        "/api/image_studio/image_3d/reconstruct",
        json={"image": _object_png(), "remove_background": False},
    ).json()
    final = _poll(job["id"])
    assert final["status"] == "complete"
    results = session.get_store().tmp_root / "image_studio" / "results" / job["id"]
    sidecar = json.loads((results / "model.json").read_text())
    assert sidecar["source_image"].startswith("image3d_input")


def test_mc_resolution_is_clamped(studio_env):
    job = client.post(
        "/api/image_studio/image_3d/reconstruct",
        json={"image": _object_png(), "mc_resolution": 99999},
    ).json()
    final = _poll(job["id"])
    assert final["meta"]["mc_resolution"] == config.IMAGE_STUDIO_3D_MC_RESOLUTION_MAX


def test_oversized_upload_is_rejected(studio_env, monkeypatch):
    monkeypatch.setattr(config, "IMAGE_STUDIO_3D_MAX_UPLOAD_MB", 0)
    resp = client.post("/api/image_studio/image_3d/reconstruct", json={"image": _object_png()})
    assert resp.status_code == 413


def test_bad_image_is_rejected(studio_env):
    resp = client.post(
        "/api/image_studio/image_3d/reconstruct",
        json={"image": "data:image/png;base64,not-valid-base64-image"},
    )
    assert resp.status_code == 422


def test_job_poll_404_after_wipe(studio_env):
    job = client.post("/api/image_studio/image_3d/reconstruct", json={"image": _object_png()}).json()
    _poll(job["id"])
    client.post("/api/session/wipe", json={"product_id": "image_studio"})
    assert client.get(f"/api/image_studio/job/{job['id']}").status_code == 404


# ===========================================================================
# The offline turntable -- locally-bundled three.js (no CDN)
# ===========================================================================


def test_threejs_is_bundled_locally():
    for name in ("three.min.js", "GLTFLoader.js", "OrbitControls.js"):
        path = THREEJS_DIR / name
        assert path.exists(), f"missing bundled three.js file: {name}"
        assert path.stat().st_size > 1000, f"{name} looks truncated"
    # The addons register the globals the viewer relies on.
    assert "THREE.GLTFLoader" in (THREEJS_DIR / "GLTFLoader.js").read_text()
    assert "THREE.OrbitControls" in (THREEJS_DIR / "OrbitControls.js").read_text()


def test_page_references_only_the_local_bundle_no_cdn():
    html = IMAGE_STUDIO_HTML.read_text()
    assert "/js/vendor/three/three.min.js" in html
    assert "/js/vendor/three/GLTFLoader.js" in html
    assert "/js/vendor/three/OrbitControls.js" in html
    assert "/js/image3d_viewer.js" in html
    # NO CDN reference for three.js anywhere on the page (the offline rule).
    lowered = html.lower()
    for cdn in ("unpkg.com", "cdn.jsdelivr", "cdnjs.", "//threejs.org"):
        assert cdn not in lowered, f"page references a CDN ({cdn}) -- must be offline"


def test_viewer_loads_glb_in_memory_and_autorotates():
    """The viewer parses the GLB from an in-memory ArrayBuffer (zero network) and
    drives an auto-rotate turntable."""
    src = VIEWER_JS.read_text()
    assert "GLTFLoader" in src and ".parse(" in src  # in-memory, not .load(url)
    assert "autoRotate" in src
    assert "base64ToArrayBuffer" in src


def test_single_object_note_is_visible_on_the_page():
    html = IMAGE_STUDIO_HTML.read_text()
    assert "Works best on single objects photographed head-on" in html
    # The Image-to-3D mode is no longer a "coming soon" placeholder.
    assert 'data-mode="image3d"' in html
    assert 'class="studio-view" id="view-image3d"' in html
