"""Tests for Virtual Staging -- structure extraction (Task 3.1 ⭐).

`01_PROJECT_DESIGN.md` §4.2 "Virtual Staging" + §4.3 (MistoLine = the MLSD-
equivalent for architecture). Task 3.1 turns one uploaded room photo into the two
control maps that lock geometry -- an MLSD/lineart map (for MistoLine Flux) and a
depth map (for ControlNet Union Pro 2.0) -- cached per upload so every later
staging op reuses them without re-preprocessing.

Covers the module contract (`structure.py`): downscale-to-working-resolution for
portrait / landscape / oversized photos; genuinely-representative mock maps
(edge-detected lines, a smooth depth proxy) derived from the actual photo; the
per-upload cache (a second op reuses, skipping preprocessing; a different
preprocessor / `force` / a wipe re-extracts); the base-independent preprocessor
recipes (parse, validate, inject, reference NO Flux base). And the HTTP surface
(`virtual_staging/service.py`): the extract endpoint round-trips through the
shared job poll, lazy-loads EXACTLY the small `image_structure` set (never the
Flux base) on a miss and skips the load entirely on a cache hit, the debug map
endpoint serves the maps as PNGs, and leaving the product unloads the set.

Sandbox (`dev_phases/01_SANDBOX_WORKFLOW.md`): everything here runs in mock mode;
real MLSD/depth quality + measured VRAM are Phase-8 ledger rows.
"""

from __future__ import annotations

import base64
import io
import os
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend import comfy_driver, config, idle_policy, model_manager, resource_monitor, session
from backend.main import app
from backend.products.image_studio import jobs
from backend.products.image_studio.virtual_staging import describe, staging, structure
from backend.products.image_studio.virtual_staging import service as vs_service

client = TestClient(app)

STRUCTURE_KEY = config.IMAGE_STUDIO_STRUCTURE_KEY
STAGING_KEY = config.IMAGE_STUDIO_STAGING_KEY
# furnish/restyle render on the Fill base (the fill_band recipe, KI-109).
PLACE_KEY_FILL = config.IMAGE_STUDIO_PLACE_KEY


# ---------------------------------------------------------------------------
# Helpers + fixtures
# ---------------------------------------------------------------------------


def _room_image(width: int = 1600, height: int = 1000, colour=(205, 200, 190)) -> Image.Image:
    """A synthetic room with straight architectural lines (walls, a window, a
    doorway, a floor line) so the extracted line map has real structure."""
    img = Image.new("RGB", (width, height), colour)
    d = ImageDraw.Draw(img)
    d.rectangle([width // 40, height // 40, width - width // 40, height - height // 40],
                outline=(90, 84, 74), width=max(3, width // 260))
    d.line([0, int(height * 0.78), width, int(height * 0.80)], fill=(70, 66, 58),
           width=max(3, width // 320))
    d.rectangle([int(width * 0.12), int(height * 0.22), int(width * 0.34), int(height * 0.6)],
                outline=(55, 55, 60), width=max(4, width // 200))  # window
    d.rectangle([int(width * 0.68), int(height * 0.34), int(width * 0.84), int(height * 0.9)],
                outline=(45, 42, 38), width=max(5, width // 170))  # doorway
    return img


def _png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _room_png(width: int = 1600, height: int = 1000, colour=(205, 200, 190)) -> str:
    return "data:image/png;base64," + base64.b64encode(
        _png_bytes(_room_image(width, height, colour))
    ).decode("ascii")


@pytest.fixture()
def staging_env(monkeypatch, tmp_path):
    """Fresh Model Manager / idle policy / session (temp tree) + no-GPU VRAM
    fallback for every test (mirrors tests/test_image_studio.py's studio_env)."""
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    store = session.get_store()
    monkeypatch.setattr(store, "tmp_root", tmp_path / "session_tmp")
    manager = model_manager.get_manager()
    policy = idle_policy.get_policy()
    manager.release_all()
    policy.clear()
    store.wipe_all()
    describe.clear_cache()
    yield
    manager.release_all()
    policy.clear()
    store.wipe_all()
    describe.clear_cache()


def _fresh_store(tmp_path) -> session.SessionStore:
    """A throwaway SessionStore for direct-module (non-HTTP) contract tests."""
    return session.SessionStore(tmp_root=tmp_path / "structure_store")


def _poll(job_id: str, timeout: float = 6.0) -> dict:
    assert jobs.join(job_id, timeout=timeout), f"job {job_id} did not finish"
    response = client.get(f"/api/image_studio/job/{job_id}")
    assert response.status_code == 200
    return response.json()


def _loaded():
    return client.get("/api/models/status").json()["loaded_models"]


def _gray(path):
    with Image.open(path) as opened:
        img = opened.convert("L")
    return list(img.tobytes()), img.size  # "L" -> one byte per pixel


# ===========================================================================
# The module contract -- extract, downscale, representative maps (no HTTP)
# ===========================================================================


def test_extract_produces_line_and_depth_maps_at_working_size(tmp_path):
    store = _fresh_store(tmp_path)
    maps = structure.extract_structure(_png_bytes(_room_image(1600, 1000)), store=store)
    assert maps.mode == "mock"
    assert maps.from_cache is False
    assert maps.orientation == "landscape"
    # Downscaled: long edge capped at the working edge (1024), aspect preserved.
    assert maps.working_width == 1024
    assert maps.working_height == 640
    # All three files exist, RGB, at the working size.
    for which in structure.MAP_KINDS:
        with Image.open(maps.map_path(which)) as img:
            assert img.mode == "RGB"
            assert img.size == (1024, 640)
    # The preprocessor names are the design's MLSD (default) + Depth-Anything-V2.
    assert maps.line_preprocessor == "mlsd"
    assert maps.line_preprocessor_node == "M-LSDPreprocessor"
    assert maps.depth_preprocessor_node == "DepthAnythingV2Preprocessor"


def test_mock_line_map_is_white_lines_on_black_not_blank(tmp_path):
    store = _fresh_store(tmp_path)
    maps = structure.extract_structure(_png_bytes(_room_image()), store=store)
    pixels, _size = _gray(maps.line_path)
    bright = sum(1 for p in pixels if p > 200)
    # A line map: mostly black, with a MINORITY of bright pixels tracing the
    # room's straight edges -- representative, not a blank or a full-white frame.
    assert bright > 0, "line map has no lines"
    assert bright < 0.5 * len(pixels), "line map is not mostly black"
    assert min(pixels) == 0 and max(pixels) == 255


def test_mock_depth_map_is_a_smooth_full_range_gradient(tmp_path):
    store = _fresh_store(tmp_path)
    maps = structure.extract_structure(_png_bytes(_room_image()), store=store)
    pixels, (w, h) = _gray(maps.depth_path)
    # A depth proxy: a broad range of values (not a flat fill) and, thanks to the
    # near/far vertical gradient, the bottom rows read NEARER (brighter) than the
    # top rows on average.
    assert max(pixels) - min(pixels) > 100, "depth map is nearly flat"
    top = sum(pixels[: w * (h // 5)]) / (w * (h // 5))
    bottom = sum(pixels[-w * (h // 5):]) / (w * (h // 5))
    assert bottom > top, "depth proxy is not near-bright at the bottom (floor)"


def test_downscale_handles_portrait_landscape_and_small(tmp_path):
    store = _fresh_store(tmp_path)
    # Oversized portrait -> long edge (height) capped at 1024, portrait kept.
    portrait = structure.extract_structure(_png_bytes(_room_image(900, 2400)), store=store)
    assert portrait.orientation == "portrait"
    assert portrait.working_height == 1024
    assert portrait.working_width == 384
    # Oversized landscape -> width capped.
    landscape = structure.extract_structure(_png_bytes(_room_image(2400, 900)), store=store)
    assert landscape.orientation == "landscape"
    assert landscape.working_width == 1024
    # A SMALL photo is NOT upscaled (only floored to /16).
    small = structure.extract_structure(_png_bytes(_room_image(400, 300)), store=store)
    assert small.working_width == 400 and small.working_height == 288


def test_working_size_floors_to_multiples_of_16():
    for (w, h) in [(1600, 1000), (900, 2400), (1234, 567), (401, 301)]:
        ww, wh = structure.working_size(w, h)
        assert ww % 16 == 0 and wh % 16 == 0
        assert max(ww, wh) <= config.IMAGE_STUDIO_STRUCTURE_WORKING_EDGE


def test_working_size_stays_16_aligned_with_a_nonstandard_min_edge(monkeypatch):
    # An operator overriding MIN_EDGE to a non-16 value must not break the /16
    # alignment invariant (the floor is itself aligned to /16).
    monkeypatch.setattr(config, "IMAGE_STUDIO_STRUCTURE_MIN_EDGE", 100)
    ww, wh = structure.working_size(400, 300)
    assert ww % 16 == 0 and wh % 16 == 0


def test_exif_orientation_is_applied_so_maps_are_not_sideways(tmp_path):
    # A portrait phone photo is commonly STORED landscape with an EXIF Orientation
    # tag; without exif_transpose the maps would come out rotated 90° from the room
    # the user sees. Build a landscape image tagged Orientation=6 (rotate for
    # display -> portrait) and confirm extraction treats it as PORTRAIT.
    store = _fresh_store(tmp_path)
    landscape = _room_image(800, 400)  # stored w > h
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation: rotate 90° CW to display
    buffer = io.BytesIO()
    landscape.save(buffer, format="JPEG", exif=exif)
    maps = structure.extract_structure(buffer.getvalue(), store=store)
    # After exif_transpose the image is portrait (tall), not the stored landscape.
    assert maps.orientation == "portrait"
    assert maps.working_height > maps.working_width


def test_peek_cache_agrees_with_extract_for_an_exif_rotated_photo(tmp_path):
    # A portrait phone photo stored landscape with EXIF Orientation=6 (the common
    # real-estate case): extract_structure transposes it before measuring, so
    # peek_cache MUST transpose too -- else it computes a different working size,
    # a false cache MISS, and the "second op skips preprocessing" fast path never
    # fires for rotated photos (and staging picks the wrong first model to load).
    store = _fresh_store(tmp_path)
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90° CW to display -> portrait
    buffer = io.BytesIO()
    _room_image(800, 400).save(buffer, format="JPEG", exif=exif)
    data = buffer.getvalue()
    assert structure.peek_cache(data, store=store) is None  # cold: a true miss
    maps = structure.extract_structure(data, store=store)
    hit = structure.peek_cache(data, store=store)
    assert hit is not None, "peek_cache must agree with extract on a rotated photo"
    assert hit.cache_key == maps.cache_key


def test_unknown_line_preprocessor_is_rejected(tmp_path):
    store = _fresh_store(tmp_path)
    with pytest.raises(structure.StructureError):
        structure.extract_structure(_png_bytes(_room_image()), line_preprocessor="nope", store=store)


def test_undecodable_photo_raises_structure_error(tmp_path):
    store = _fresh_store(tmp_path)
    with pytest.raises(structure.StructureError):
        structure.extract_structure(b"not an image", store=store)


# ===========================================================================
# The per-upload cache -- reuse, invalidation
# ===========================================================================


def test_second_extraction_reuses_the_cache_skipping_preprocessing(tmp_path):
    store = _fresh_store(tmp_path)
    data = _png_bytes(_room_image())
    first = structure.extract_structure(data, store=store)
    assert first.from_cache is False
    second = structure.extract_structure(data, store=store)
    assert second.from_cache is True
    # Same maps (same cache key + same files).
    assert second.cache_key == first.cache_key
    assert second.line_path == first.line_path
    assert second.depth_path == first.depth_path


def test_peek_cache_predicts_the_hit_without_preprocessing(tmp_path):
    store = _fresh_store(tmp_path)
    data = _png_bytes(_room_image())
    assert structure.peek_cache(data, store=store) is None  # cold
    structure.extract_structure(data, store=store)
    hit = structure.peek_cache(data, store=store)
    assert hit is not None and hit.from_cache is True
    # A DIFFERENT preprocessor is a miss (different maps).
    assert structure.peek_cache(data, line_preprocessor="lineart", store=store) is None


def test_a_different_line_preprocessor_re_extracts(tmp_path):
    store = _fresh_store(tmp_path)
    data = _png_bytes(_room_image())
    mlsd = structure.extract_structure(data, line_preprocessor="mlsd", store=store)
    lineart = structure.extract_structure(data, line_preprocessor="lineart", store=store)
    assert lineart.from_cache is False
    assert lineart.line_preprocessor == "lineart"
    assert lineart.line_preprocessor_node == "LineArtPreprocessor"
    assert lineart.cache_key != mlsd.cache_key


def test_force_re_extracts_even_on_a_hit(tmp_path):
    store = _fresh_store(tmp_path)
    data = _png_bytes(_room_image())
    structure.extract_structure(data, store=store)
    forced = structure.extract_structure(data, store=store, force=True)
    assert forced.from_cache is False


def test_a_wipe_invalidates_the_cache(tmp_path):
    store = _fresh_store(tmp_path)
    data = _png_bytes(_room_image())
    maps = structure.extract_structure(data, store=store)
    assert structure.get_cached(maps.upload_key, store=store) is not None
    store.wipe("image_studio")
    # The cache entry AND the map files are gone.
    assert structure.get_cached(maps.upload_key, store=store) is None
    assert not maps.files_exist()


def test_the_same_photo_yields_a_stable_upload_key():
    data = _png_bytes(_room_image())
    assert structure.compute_upload_key(data) == structure.compute_upload_key(data)
    assert structure.compute_upload_key(data) != structure.compute_upload_key(
        _png_bytes(_room_image(colour=(10, 20, 30)))
    )


# ===========================================================================
# The recipes -- base-independent (no Flux base), parse / validate / inject
# ===========================================================================


def test_structure_recipes_parse_validate_and_load_no_flux_base():
    from backend import comfy_driver as cd

    for name in (config.IMAGE_STUDIO_STRUCTURE_LINE_WORKFLOW,
                 config.IMAGE_STUDIO_STRUCTURE_DEPTH_WORKFLOW):
        workflow = cd.load_workflow(structure.WORKFLOWS_DIR / f"{name}.json")
        cd.validate_workflow(workflow, strict_models=True)
        files = {r.filename for r in cd.collect_model_references(workflow)}
        # Base-independent: NO Flux base of any quant is referenced.
        assert "flux1-dev-Q5_K_S.gguf" not in files, (name, files)
        assert "flux1-dev-fp8.safetensors" not in files, (name, files)
        assert "flux1-dev-Q4_K_M.gguf" not in files, (name, files)
        # The graph is preprocess-only: no sampler, no VAE decode.
        types = {n["class_type"] for n in workflow.values()}
        assert "AIO_Preprocessor" in types
        assert "KSampler" not in types


def test_structure_recipes_inject_into_the_real_nodes():
    from backend import comfy_driver as cd

    for name, node in (
        (config.IMAGE_STUDIO_STRUCTURE_LINE_WORKFLOW, "M-LSDPreprocessor"),
        (config.IMAGE_STUDIO_STRUCTURE_DEPTH_WORKFLOW, "DepthAnythingV2Preprocessor"),
    ):
        wf = cd.load_workflow(structure.WORKFLOWS_DIR / f"{name}.json")
        injected = cd.inject_params(
            wf, {"title:Preprocessor": {"preprocessor": node, "resolution": 1024}}
        )
        cd.resolve_node(injected, "title:Room Photo")
        cd.resolve_node(injected, "title:Save")
        cd.validate_workflow(injected, strict_models=True)


def test_structure_model_table_row_is_base_independent():
    spec = config.MODEL_TABLE[STRUCTURE_KEY]
    assert spec.engine == "comfy"
    assert spec.vram_gb <= 2.0  # small preprocessors, not the ~8GB Flux base
    assert spec.files == ()  # AIO_Preprocessor names its model by string, not a loader widget


# ===========================================================================
# The HTTP surface -- endpoint round-trip, base-independent, debug, cache
# ===========================================================================


def test_extract_endpoint_round_trips_and_loads_only_the_preprocessors(staging_env):
    response = client.post(
        "/api/image_studio/staging/structure", json={"image": _room_png(1600, 1000)}
    )
    assert response.status_code == 200
    job = _poll(response.json()["id"])
    assert job["status"] == "complete"
    assert job["mode"] == "staging_structure"
    # Two maps: line then depth, both decodable PNGs.
    assert len(job["images"]) == 2
    assert [img["mime"] for img in job["images"]] == ["image/png", "image/png"]
    for img in job["images"]:
        raw = base64.b64decode(img["data_url"].split(",", 1)[1])
        with Image.open(io.BytesIO(raw)) as decoded:
            assert decoded.format == "PNG"
    # Base-independent: ONLY the small preprocessor set is loaded (no Flux base).
    assert _loaded() == [STRUCTURE_KEY]
    meta = job["meta"]
    assert meta["base_independent"] is True
    assert meta["from_cache"] is False
    assert meta["structure"]["orientation"] == "landscape"
    assert 0 < meta["est_vram_gb"] < 16


def test_extract_cache_hit_skips_the_model_load(staging_env):
    payload = {"image": _room_png()}
    first = _poll(client.post("/api/image_studio/staging/structure", json=payload).json()["id"])
    assert first["meta"]["from_cache"] is False
    # Release everything, then re-extract the SAME photo: the cache hit must
    # return complete WITHOUT loading any model (the "skips preprocessing" path).
    client.post("/api/vram/release")
    assert _loaded() == []
    second = client.post("/api/image_studio/staging/structure", json=payload)
    job = _poll(second.json()["id"])
    assert job["status"] == "complete"
    assert job["meta"]["from_cache"] is True
    assert len(job["images"]) == 2
    assert _loaded() == []  # NOTHING loaded -- the load was skipped


def test_force_re_extracts_through_the_endpoint(staging_env):
    payload = {"image": _room_png()}
    _poll(client.post("/api/image_studio/staging/structure", json=payload).json()["id"])
    forced = client.post(
        "/api/image_studio/staging/structure", json={**payload, "force": True}
    )
    job = _poll(forced.json()["id"])
    assert job["meta"]["from_cache"] is False
    assert _loaded() == [STRUCTURE_KEY]


def test_debug_endpoint_serves_the_maps_as_pngs(staging_env):
    job = _poll(
        client.post("/api/image_studio/staging/structure", json={"image": _room_png()}).json()["id"]
    )
    key = job["meta"]["upload_key"]
    for which in ("source", "line", "depth"):
        resp = client.get(f"/api/image_studio/staging/structure/{key}/map/{which}")
        assert resp.status_code == 200, which
        assert resp.headers["content-type"] == "image/png"
        with Image.open(io.BytesIO(resp.content)) as img:
            assert img.format == "PNG"


def test_debug_endpoint_404s_for_unknown_key_and_422s_for_bad_map(staging_env):
    job = _poll(
        client.post("/api/image_studio/staging/structure", json={"image": _room_png()}).json()["id"]
    )
    key = job["meta"]["upload_key"]
    assert client.get("/api/image_studio/staging/structure/deadbeef/map/line").status_code == 404
    assert client.get(f"/api/image_studio/staging/structure/{key}/map/bogus").status_code == 422


def test_extract_honours_the_lineart_preprocessor(staging_env):
    job = _poll(
        client.post(
            "/api/image_studio/staging/structure",
            json={"image": _room_png(), "line_preprocessor": "lineart"},
        ).json()["id"]
    )
    assert job["meta"]["structure"]["line_preprocessor"] == "lineart"
    assert job["meta"]["structure"]["line_preprocessor_node"] == "LineArtPreprocessor"


def test_extract_rejects_an_undecodable_image(staging_env):
    response = client.post(
        "/api/image_studio/staging/structure",
        json={"image": "data:image/png;base64,not-valid!!"},
    )
    assert response.status_code == 422
    assert _loaded() == []


def test_leaving_the_product_unloads_the_preprocessors(staging_env):
    _poll(client.post("/api/image_studio/staging/structure", json={"image": _room_png()}).json()["id"])
    assert _loaded() == [STRUCTURE_KEY]
    # The page-exit wipe (service-style feature) unloads immediately.
    client.post("/api/session/wipe", json={"product_id": "image_studio"})
    assert _loaded() == []


def test_extract_returns_503_when_the_preprocessors_fail_to_load(staging_env, monkeypatch):
    from backend import comfy_driver as cd

    manager = model_manager.get_manager()

    def boom(*_args, **_kwargs):
        raise cd.ComfyFilesMissingError("ComfyUI portable missing")

    monkeypatch.setattr(manager, "acquire", boom)
    response = client.post("/api/image_studio/staging/structure", json={"image": _room_png()})
    assert response.status_code == 503
    assert "ComfyUI portable missing" in response.json()["detail"]
    assert _loaded() == []


def test_switching_from_a_flux_base_unloads_it_before_extraction(staging_env):
    # A warm heavier base (e.g. from Generate) must NOT stay resident when
    # structure extraction runs -- the "no Flux base loaded" guarantee.
    model_manager.get_manager().acquire("image_studio", ["image_primary"])
    assert _loaded() == ["image_primary"]
    job = _poll(
        client.post("/api/image_studio/staging/structure", json={"image": _room_png()}).json()["id"]
    )
    assert job["status"] == "complete"
    assert _loaded() == [STRUCTURE_KEY]  # the fp8 base was unloaded first


# ===========================================================================
# Task 3.2 -- furnish / restyle / exterior staging ⭐
# ===========================================================================
# `01_PROJECT_DESIGN.md` §4.2b row "Virtual Staging" (Flux GGUF Q5_K_S + MistoLine
# lineart + Union depth + IP-Adapter, sequential), §4.3's VRAM note. The core
# generation: geometry-locked furnish/restyle/exterior on Q5_K_S, style presets
# (+ optional interior LoRAs), control-strength sliders, sequential passes, and
# the Q4_K_M OOM fallback. Everything runs in mock mode; real render quality +
# measured VRAM are Phase-8 ledger rows (DV-133..).


# --- the module contract: presets / prompt / sliders / VRAM (no HTTP) ------


def test_style_room_palette_presets_resolve_and_default():
    assert staging.resolve_style(None) == config.IMAGE_STUDIO_STAGING_DEFAULT_STYLE
    assert staging.resolve_style("Scandinavian") == "scandinavian"
    assert staging.resolve_room(None) == config.IMAGE_STUDIO_STAGING_DEFAULT_ROOM
    assert staging.resolve_palette("cool") == "cool"
    # The public views the presets endpoint serves (labels only).
    styles = staging.style_presets()
    assert "modern" in styles and "label" in styles["modern"] and "has_lora" in styles["modern"]
    # Lawn and sky are hidden (KI-109, the owner's call 2026-12-12): only facade is offered.
    assert set(staging.exterior_aspects()) == {"facade"}


def test_lawn_and_sky_are_hidden_but_still_accepted_when_named(monkeypatch):
    # KI-109: the lawn and sky choices barely change the picture (DV-140) and the
    # Fill-band sheet didn't fix them, so the UI doesn't offer them and the
    # default leaves them out; a request that names them is still accepted.
    assert config.IMAGE_STUDIO_STAGING_HIDDEN_EXTERIOR_ASPECTS == ("lawn", "sky")
    assert set(config.IMAGE_STUDIO_STAGING_EXTERIOR_ASPECTS) == {"lawn", "facade", "sky"}
    assert staging.default_exterior_aspects() == ["facade"]
    assert staging.resolve_exterior_aspects(None) == ["facade"]
    assert staging.resolve_exterior_aspects(["sky", "lawn"]) == ["lawn", "sky"]
    plan = staging.plan(mode="exterior", seed=1)
    assert plan.exterior_aspects == ["facade"]
    lawn = config.IMAGE_STUDIO_STAGING_EXTERIOR_ASPECTS["lawn"]["prompt"]
    sky = config.IMAGE_STUDIO_STAGING_EXTERIOR_ASPECTS["sky"]["prompt"]
    assert lawn not in plan.prompt and sky not in plan.prompt
    assert config.IMAGE_STUDIO_STAGING_EXTERIOR_ASPECTS["facade"]["prompt"] in plan.prompt
    # Un-hiding (the env override set to "") offers all three again.
    monkeypatch.setattr(config, "IMAGE_STUDIO_STAGING_HIDDEN_EXTERIOR_ASPECTS", ())
    assert set(staging.exterior_aspects()) == {"lawn", "facade", "sky"}
    assert staging.default_exterior_aspects() == ["lawn", "facade", "sky"]


def test_build_prompt_furnish_restyle_exterior():
    furnish = staging.build_prompt("furnish", style="modern", room="living_room", palette="neutral")
    assert "living room" in furnish and "modern" in furnish and "neutral" in furnish
    restyle = staging.build_prompt("restyle", style="luxury", room="bedroom", palette="warm")
    assert "restyled in" in restyle and "layout" in restyle
    exterior = staging.build_prompt("exterior", style="farmhouse", room="auto",
                                    palette="none", aspects=["lawn", "sky"])
    # exterior uses the short style LABEL + the aspect fragments, no interior wording.
    assert "farmhouse home" in exterior and "lawn" in exterior and "sky" in exterior
    assert "interior design" not in exterior


def test_build_prompt_drops_empty_fragments():
    # room "auto" + palette "none" contribute nothing -> no dangling ", ," holes.
    text = staging.build_prompt("furnish", style="minimalist", room="auto", palette="none")
    assert ", ," not in text and not text.strip().startswith(",")
    assert "minimalist" in text


def test_control_strength_is_biased_to_geometry_fidelity():
    # The floor is HIGH: even fidelity 0 keeps a meaningful control strength.
    assert staging.control_strength(0.0) == config.IMAGE_STUDIO_STAGING_MIN_CONTROL_STRENGTH
    assert staging.control_strength(1.0) == config.IMAGE_STUDIO_STAGING_MAX_CONTROL_STRENGTH
    default = staging.control_strength(config.IMAGE_STUDIO_STAGING_DEFAULT_STRUCTURE_FIDELITY)
    assert default >= 0.85, "the default fidelity must lock geometry firmly"
    # Depth CN is scaled below the lineart CN.
    assert staging.depth_strength(0.85) < staging.control_strength(0.85)


def test_sampler_params_map_per_mode(monkeypatch):
    # furnish/restyle (fill_band): Fill re-draws the band from scratch at Fill's
    # guidance whatever the creativity (creativity moves the band instead).
    for mode in ("furnish", "restyle"):
        for c in (0.0, 1.0):
            assert staging.sampler_params(mode, c) == (1.0, config.IMAGE_STUDIO_PLACE_GUIDANCE)
    # exterior (control, img2img): creativity IS the denoise (monotonic).
    assert staging.sampler_params("exterior", 0.0)[0] < staging.sampler_params("exterior", 1.0)[0]
    # The old empty-latent furnish recipe, still reachable by config: creativity
    # loosens guidance at a fixed denoise 1.0.
    monkeypatch.setitem(config.IMAGE_STUDIO_STAGING_MODE_SAMPLER, "furnish", {
        "recipe": "control", "workflow": "furnish", "latent": "empty", "denoise": 1.0,
        "guidance_min": 2.5, "guidance_max": 4.5})
    d0, g0 = staging.sampler_params("furnish", 0.0)
    d1, g1 = staging.sampler_params("furnish", 1.0)
    assert d0 == d1 == 1.0 and g1 < g0


def test_fill_band_sliders_move_the_band_and_the_depth():
    default_c = config.IMAGE_STUDIO_STAGING_DEFAULT_CREATIVITY
    default_f = config.IMAGE_STUDIO_STAGING_DEFAULT_STRUCTURE_FIDELITY
    # The tested defaults: furnish from 45 % down at depth 0.65 (0.75 until the owner's
    # answer AC, 2026-12-18, KI-262), restyle from 40 % at 0.5.
    assert staging.band_top("furnish", default_c) == 0.45
    assert staging.band_top("restyle", default_c) == 0.40
    assert staging.fill_depth_strength("furnish", default_f) == 0.65
    assert staging.fill_depth_strength("restyle", default_f) == 0.5
    # More creativity -> a taller band (a smaller top), within the clamp.
    assert staging.band_top("furnish", 1.0) < 0.45 < staging.band_top("furnish", 0.0)
    cfg = config.IMAGE_STUDIO_STAGING_MODE_SAMPLER["furnish"]
    for c in (0.0, 1.0):
        assert cfg["band_top_min"] <= staging.band_top("furnish", c) <= cfg["band_top_max"]
    # More fidelity -> a stronger depth ControlNet, never above 1.
    assert staging.fill_depth_strength("furnish", 0.0) < 0.65 < staging.fill_depth_strength("furnish", 1.0) <= 1.0


def test_furnish_depth_is_065_and_only_furnish_changed():
    """KI-262, the owner's answer AC (2026-12-18): Furnish draws at depth 0.65
    (what 0.6 on the slider gave before), the slider still starts at 0.85, and
    Restyle and Exterior keep their recipes."""
    cfg = config.IMAGE_STUDIO_STAGING_MODE_SAMPLER
    assert cfg["furnish"]["depth"] == 0.65
    assert config.IMAGE_STUDIO_STAGING_DEFAULT_STRUCTURE_FIDELITY == 0.85
    assert cfg["restyle"]["depth"] == 0.5 and cfg["restyle"]["band_top"] == 0.40
    assert cfg["exterior"]["recipe"] == "control" and "depth" not in cfg["exterior"]
    # The slider still reaches past the old value and below the new one.
    assert staging.fill_depth_strength("furnish", 1.0) > 0.65
    assert staging.fill_depth_strength("furnish", 0.0) < 0.4


def test_vram_estimate_per_recipe_fits():
    limit = config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB
    # fill_band = the Fill base + one depth ControlNet; control = the dev base + two.
    assert staging.pass_vram_gb("furnish", "Q5_K_S") == staging.fill_pass_vram_gb("Q5_K_S") < limit
    assert staging.pass_vram_gb("exterior", "Q5_K_S") == staging.geometry_pass_vram_gb("Q5_K_S") < limit
    for mode in ("furnish", "exterior"):
        assert staging.pass_vram_gb(mode, "Q4_K_M") < staging.pass_vram_gb(mode, "Q5_K_S")


def test_resolve_style_lora_none_by_default_and_resolves_when_present(monkeypatch, tmp_path):
    # No LoRA files in the sandbox store -> prompt-only (never an error).
    monkeypatch.setattr(config, "IMAGE_STUDIO_LORAS_DIR", tmp_path)
    assert staging.resolve_style_lora("modern") is None
    # Point the preset at a file AND place it in the store -> it resolves.
    monkeypatch.setitem(config.IMAGE_STUDIO_STAGING_STYLE_PRESETS, "modern",
                        {**config.IMAGE_STUDIO_STAGING_STYLE_PRESETS["modern"],
                         "lora": "interior-modern.safetensors", "lora_strength": 0.7})
    assert staging.resolve_style_lora("modern") is None  # named but absent -> None
    (tmp_path / "interior-modern.safetensors").write_bytes(b"\x00")
    lora = staging.resolve_style_lora("modern")
    assert lora is not None and lora.filename == "interior-modern.safetensors" and lora.strength == 0.7


def test_plan_defaults_and_validation():
    opt = staging.plan(mode="furnish")
    assert opt.mode == "furnish" and opt.recipe == "fill_band" and opt.latent == "fill"
    assert opt.control_strength is None  # no MistoLine in the Fill recipe
    assert opt.depth_strength == 0.65 and opt.band_top == 0.45
    assert opt.denoise == 1.0 and opt.guidance == config.IMAGE_STUDIO_PLACE_GUIDANCE
    assert opt.seed is not None and opt.prompt and opt.floor == "" and opt.reference == ""
    restyle = staging.plan(mode="restyle")
    assert restyle.recipe == "fill_band" and restyle.band_top == 0.40 and restyle.depth_strength == 0.5
    exterior = staging.plan(mode="exterior")
    assert exterior.recipe == "control" and exterior.latent == "img2img"
    assert exterior.control_strength >= 0.85 and exterior.band_top is None
    # The mode's base: the Fill base for fill_band, the dev control base for control.
    assert staging.mode_model_key("furnish") == config.IMAGE_STUDIO_PLACE_KEY
    assert staging.mode_model_key("exterior") == STAGING_KEY
    for bad in (dict(mode="nope"), dict(mode="furnish", style="nope"),
                dict(mode="restyle", palette="nope"),
                dict(mode="exterior", exterior_aspects=["moon"])):
        with pytest.raises(staging.StagingError):
            staging.plan(**bad)


def test_the_weak_presets_name_their_furniture_and_the_default_palette_is_none():
    # DV-134, the owner's pick from the 2026-12-12 sheets: with palette "No
    # preference" and these words each preset reads as its style on the empty
    # living room (seed 20261210); the shorter words and the warm neutral palette
    # came out as the modern room.
    assert config.IMAGE_STUDIO_STAGING_DEFAULT_PALETTE == "none"
    presets = config.IMAGE_STUDIO_STAGING_STYLE_PRESETS
    wanted = {
        "scandinavian": ("light grey wool sofa", "round white-oak coffee table", "sheepskin throw",
                         "spindle-back birch lounge chair"),
        "farmhouse": ("white slipcovered linen sofa", "reclaimed-wood coffee table",
                      "woven seagrass baskets", "buffalo-check plaid throw"),
        "luxury": ("deep emerald velvet sofa", "Calacatta marble coffee table on polished brass legs",
                   "channel-tufted velvet armchairs", "sculptural brass floor lamp"),
        "traditional": ("rolled-arm Chesterfield sofa in oxblood leather", "wingback armchairs in floral chintz",
                        "Persian rug", "brass table lamps with pleated shades"),
    }
    for style, phrases in wanted.items():
        for phrase in phrases:
            assert phrase in presets[style]["prompt"], (style, phrase)
        assert presets[style]["lora"] is None
    # Farmhouse's iron floor lamp drew a twisted sculpture on the sheet: left out.
    assert "floor lamp" not in presets["farmhouse"]["prompt"]
    # The default furnish prompt carries the preset's words and no palette words.
    opt = staging.plan(mode="furnish", style="traditional", room="living_room", seed=1)
    assert opt.palette == "none"
    assert presets["traditional"]["prompt"] in opt.prompt
    for pal in config.IMAGE_STUDIO_STAGING_PALETTES.values():
        if pal["prompt"]:
            assert pal["prompt"] not in opt.prompt
    assert ", ," not in opt.prompt


def test_floor_and_reference_phrases_go_where_they_were_tested():
    # The round-16 prompt: the floor phrase right before "professionally staged".
    opt = staging.plan(mode="furnish", style="modern", room="dining_room", seed=1)
    phrase = "on the existing polished grey concrete floor"
    with_floor = staging.with_descriptions(opt, floor=phrase)
    assert with_floor.prompt == opt.prompt.replace(
        ", professionally staged", f", {phrase}, professionally staged", 1)
    assert with_floor.floor == phrase and with_floor.seed == opt.seed
    # The round-14 prompt: the reference phrase in the palette's place.
    caption = ("in the style of the reference: art deco, a palette of pink, green, white "
               "and gold, velvet, marble, brass, walnut finishes, warm and inviting")
    neutral = config.IMAGE_STUDIO_STAGING_PALETTES["neutral"]["prompt"]
    opt_neutral = staging.plan(mode="furnish", style="modern", room="dining_room",
                               palette="neutral", seed=1)
    with_ref = staging.with_descriptions(opt_neutral, reference=caption)
    assert with_ref.prompt == opt_neutral.prompt.replace(neutral, caption)
    # With the default palette ("No preference", empty) the reference takes the
    # same slot: right after the style words, before "professionally staged".
    assert opt.palette == "none" and neutral not in opt.prompt
    with_ref = staging.with_descriptions(opt, reference=caption)
    style_words = config.IMAGE_STUDIO_STAGING_STYLE_PRESETS["modern"]["prompt"]
    assert f"{style_words}, {caption}, professionally staged" in with_ref.prompt
    # Restyle: the floor phrase sits before "professionally staged" too.
    restyle = staging.plan(mode="restyle", style="modern", room="living_room", seed=1)
    assert staging.with_descriptions(restyle, floor=phrase).prompt == restyle.prompt.replace(
        ", professionally staged", f", {phrase}, professionally staged", 1)
    # No phrase -> the prompt plan() built, with no dangling comma.
    assert staging.with_descriptions(opt).prompt == opt.prompt and ", ," not in opt.prompt


def test_describe_builds_the_phrases_from_the_vlm_json():
    reply = ('Sure: {"style": "Art Deco", "colours": ["pink", "green", "white", "gold"], '
             '"materials": ["velvet", "marble", "brass", "walnut"], "light": "warm and inviting"}')
    fields = describe.reference_fields(describe.parse_json(reply))
    # The same phrase the round-14 harness built from the same reply.
    assert describe.reference_phrase(fields) == (
        "in the style of the reference: art deco, a palette of pink, green, white and gold, "
        "velvet, marble, brass, walnut finishes, warm and inviting")
    # A piece of furniture or a room in a field is dropped, never prompted.
    fields = describe.reference_fields({"style": "glam", "colours": ["pink"],
                                        "materials": ["velvet sofa", "brass"], "light": "bedroom"})
    assert fields["materials"] == ["brass"] and fields["light"] == ""
    # The floor: lower case, no trailing "floor", in the configured phrase.
    assert describe.clean_floor("Polished grey concrete floor.") == "polished grey concrete"
    assert describe.floor_phrase("Light oak flooring") == "on the existing light oak floor"
    # A plural surface reads as a compound: the 2026-12-11 empty_room reply.
    assert describe.floor_phrase("light oak boards") == "on the existing light oak board floor"
    for nothing in ("", "not visible", "unknown"):
        assert describe.floor_phrase(nothing) == ""
    assert describe.parse_json("no json here") is None


@pytest.mark.parametrize("question", ["FLOOR_PROMPT", "REFERENCE_PROMPT", "REFERENCE_PROMPT_EXTERIOR"])
def test_the_questions_about_a_photo_give_no_example(question):
    """KI-212: the art-deco reference came back with "walnut", the question's own example."""
    asked = getattr(config, f"IMAGE_STUDIO_STAGING_{question}")
    words = set(re.findall(r"[a-z]+", asked.lower()))
    assert "e.g" not in asked and "for example" not in asked and "such as" not in asked
    assert not words & {"velvet", "brass", "walnut", "marble", "render", "brick", "cedar", "cladding", "slate", "oak",
                        "concrete", "carpet", "boards", "polished", "grey", "beige", "white", "red"}
    # The form itself, sent back as it is, is no answer.
    form = describe.parse_json(re.search(r"\{.*\}", asked).group(0))
    assert form is not None
    if question == "FLOOR_PROMPT":
        assert describe.clean_floor(form["floor"]) == ""
    else:
        assert set(form) == {"style", "colours", "materials", "light"}
        assert describe.reference_phrase(describe.reference_fields(form)) == ""


def test_describe_real_mode_bad_reply_gives_no_phrase_and_good_reply_is_cached(
        monkeypatch, tmp_path):
    real_mode = config.component_mode
    monkeypatch.setattr(config, "component_mode",
                        lambda name: "real" if name == "vlm" else real_mode(name))
    photo = tmp_path / "room.png"
    Image.new("RGB", (64, 48), (128, 128, 130)).save(photo)
    describe.clear_cache()
    asked = []
    monkeypatch.setattr(describe, "_ask", lambda prompt, image: asked.append(prompt) or "sorry")
    said = describe.describe("furnish", image_path=photo)
    assert said.floor_phrase == "" and said.warnings  # real mode: no pixel stand-in
    monkeypatch.setattr(describe, "_ask",
                        lambda prompt, image: asked.append(prompt) or '{"floor": "grey concrete"}')
    said = describe.describe("furnish", image_path=photo)
    assert said.floor_phrase == "on the existing grey concrete floor" and said.source == "vlm"
    assert describe.needs_vlm("furnish", image=photo.read_bytes(), reference=None) is False
    said = describe.describe("furnish", image_path=photo)
    assert said.source == "cache" and len(asked) == 2  # the third call never asked
    # exterior asks no floor and its reference prompt is the exterior one.
    assert describe.wants_floor("exterior") is False
    assert describe.reference_prompt("exterior") == config.IMAGE_STUDIO_STAGING_REFERENCE_PROMPT_EXTERIOR
    describe.clear_cache()


# --- the recipes: geometry lock, manifest, LoRA variants, reference pass ----


def _staging_wf(name):
    return comfy_driver.load_workflow(staging.WORKFLOWS_DIR / f"{name}.json")


def test_staging_recipes_lock_geometry_on_q5ks_and_reference_manifest():
    for name in ("furnish", "restyle", "exterior"):
        wf = _staging_wf(name)
        comfy_driver.validate_workflow(wf, strict_models=True)  # base: all files known
        files = {r.filename for r in comfy_driver.collect_model_references(wf)}
        # Q5_K_S base + BOTH geometry ControlNets present.
        assert config.IMAGE_STUDIO_CN_Q5KS_UNET in files, name
        assert "mistoline_flux.dev_v1.safetensors" in files, name
        assert "FLUX.1-dev-ControlNet-Union-Pro-2.0-fp8.safetensors" in files, name
        # Two ControlNetApplyAdvanced (double stack) chained into the sampler.
        applies = [n for n in wf.values() if n.get("class_type") == "ControlNetApplyAdvanced"]
        assert len(applies) == 2, name
        # The injection targets the service/staging.py addresses all resolve.
        for sel in ("title:Apply MistoLine", "title:Apply Union Depth", "title:Union Type",
                    "title:Line Map", "title:Depth Map", "title:Positive Prompt",
                    "title:Negative Prompt", "title:Sampler"):
            comfy_driver.resolve_node(wf, sel)


def test_furnish_is_empty_latent_restyle_exterior_are_img2img():
    furnish = _staging_wf("furnish")
    assert any(n.get("class_type") == "EmptySD3LatentImage" for n in furnish.values())
    for name in ("restyle", "exterior"):
        wf = _staging_wf(name)
        assert any(n.get("class_type") == "VAEEncode" for n in wf.values()), name
        comfy_driver.resolve_node(wf, "title:Room Image")
        comfy_driver.resolve_node(wf, "title:Resize Input")


def test_staging_lora_variants_need_extra_known_models():
    for name in ("furnish_lora", "restyle_lora", "exterior_lora"):
        wf = _staging_wf(name)
        comfy_driver.resolve_node(wf, "title:Style LoRA")  # the LoRA splice exists
        # The placeholder filename fails strict validation on its own...
        with pytest.raises(comfy_driver.ComfyWorkflowError):
            comfy_driver.validate_workflow(wf, strict_models=True)
        # ...but passes once a real store LoRA is injected + declared known.
        injected = comfy_driver.inject_params(
            wf, {"title:Style LoRA": {"lora_name": "interior.safetensors"}}
        )
        comfy_driver.validate_workflow(
            injected, strict_models=True, extra_known_models=["interior.safetensors"]
        )


def test_fill_band_recipe_is_fill_with_union_depth_on_the_fill_base():
    wf = _staging_wf("fill_band")
    comfy_driver.validate_workflow(wf, strict_models=True)
    files = {r.filename for r in comfy_driver.collect_model_references(wf)}
    assert config.IMAGE_STUDIO_PLACE_Q5KS_UNET in files
    assert "FLUX.1-dev-ControlNet-Union-Pro-2.0-fp8.safetensors" in files
    assert "mistoline_flux.dev_v1.safetensors" not in files
    types = [n.get("class_type") for n in wf.values()]
    assert "InpaintModelConditioning" in types and "ApplyFluxIPAdapter" not in types
    assert types.count("ControlNetApplyAdvanced") == 1
    for sel in ("title:Load Fill Model", "title:Room Image", "title:Mask Image",
                "title:Depth Map", "title:Apply Union Depth", "title:Union Type",
                "title:Resize Input", "title:Resize Mask", "title:Flux Guidance",
                "title:Positive Prompt", "title:Negative Prompt", "title:Sampler"):
        comfy_driver.resolve_node(wf, sel)
    # The OOM fallback swaps the FILL loader to the Fill Q4_K_M file.
    q4 = staging._q4km_variant(wf, staging._loader_for("fill_band"))  # noqa: SLF001
    comfy_driver.validate_workflow(q4, strict_models=True)
    assert q4[comfy_driver.resolve_node(q4, "title:Load Fill Model")]["inputs"]["unet_name"] \
        == config.IMAGE_STUDIO_PLACE_Q4KM_UNET
    # The LoRA variant: the splice sits between the Fill loader and the sampler.
    lora = _staging_wf("fill_band_lora")
    splice_id = comfy_driver.resolve_node(lora, "title:Style LoRA")
    assert lora[splice_id]["inputs"]["model"][0] == comfy_driver.resolve_node(lora, "title:Load Fill Model")
    assert lora[comfy_driver.resolve_node(lora, "title:Sampler")]["inputs"]["model"][0] == splice_id
    with pytest.raises(comfy_driver.ComfyWorkflowError):
        comfy_driver.validate_workflow(lora, strict_models=True)
    injected = comfy_driver.inject_params(lora, {"title:Style LoRA": {"lora_name": "interior.safetensors"}})
    comfy_driver.validate_workflow(injected, strict_models=True,
                                   extra_known_models=["interior.safetensors"])


def test_band_mask_is_white_from_the_band_top_down(tmp_path):
    maps = structure.extract_structure(
        base64.b64decode(_room_png(800, 600).split(",", 1)[1]), store=_fresh_store(tmp_path))
    out = staging.write_band_mask(maps, 0.45, tmp_path / "band.png")
    with Image.open(out) as opened:
        assert opened.mode == "RGB" and opened.size == (maps.working_width, maps.working_height)
        mask = opened.convert("L")
    top = int(0.45 * maps.working_height)
    assert mask.getpixel((5, top - 1)) == 0 and mask.getpixel((5, top)) == 255
    assert mask.getpixel((maps.working_width - 1, maps.working_height - 1)) == 255


def _keep_png(width, height, box) -> bytes:
    """A "Keep this" brush as the page sends it: black, white inside `box` (fractions)."""
    brushed = Image.new("RGB", (width, height), (0, 0, 0))
    l, t, r, b = box
    brushed.paste((255, 255, 255), (int(l * width), int(t * height), int(r * width), int(b * height)))
    out = io.BytesIO()
    brushed.save(out, format="PNG")
    return out.getvalue()


def test_what_is_brushed_to_keep_stays_out_of_the_band(tmp_path):
    """KI-270, the owner's answer CG: the brushed lower left (fitted units) stays the photo.
    The brush comes at the photo's own size (1600 x 1000) and is laid onto the working size."""
    maps = structure.extract_structure(
        base64.b64decode(_room_png(1600, 1000).split(",", 1)[1]), store=_fresh_store(tmp_path))
    keep = _keep_png(1600, 1000, (0.0, 0.5, 0.4, 1.0))
    out = staging.write_band_mask(maps, 0.45, tmp_path / "band.png", keep=keep)
    w, h = maps.working_width, maps.working_height
    with Image.open(out) as opened:
        mask = opened.convert("L")
    assert mask.getpixel((5, int(0.47 * h))) == 255        # band, above the brush
    assert mask.getpixel((5, h - 1)) == 0                   # brushed: stays the photo
    assert mask.getpixel((int(0.39 * w), int(0.8 * h))) == 0
    assert mask.getpixel((int(0.41 * w), int(0.8 * h))) == 255  # beside the brush: furnished
    assert mask.getpixel((5, int(0.3 * h))) == 0            # above the band, as before
    assert set(mask.histogram()[1:255]) == {0}  # only black and white


def test_the_keep_brush_is_checked():
    keep = _keep_png(800, 600, (0.0, 0.5, 0.4, 1.0))
    assert staging.check_keep("furnish", keep, 0.45) == (keep, staging.kept_share(keep, 0.45))
    assert 0.3 < staging.kept_share(keep, 0.45) < 0.4
    assert staging.check_keep("furnish", _keep_png(800, 600, (0, 0, 0, 0)), 0.45) == (None, 0.0)
    with pytest.raises(staging.StagingError, match="nothing left to furnish"):
        staging.check_keep("furnish", _keep_png(800, 600, (0, 0.4, 1, 1)), 0.45)
    for mode in ("restyle", "exterior"):
        with pytest.raises(staging.StagingError, match="Furnish only"):
            staging.check_keep(mode, keep, 0.45)
    with pytest.raises(staging.StagingError, match="could not read"):
        staging.check_keep("furnish", b"not a picture", 0.45)


# --- the HTTP surface: the three endpoints as pollable jobs -----------------


def _stage(mode, **body):
    body.setdefault("image", _room_png())
    resp = client.post(f"/api/image_studio/staging/{mode}", json=body)
    assert resp.status_code == 200, resp.text
    return _poll(resp.json()["id"], timeout=10.0)


def test_furnish_keeps_what_is_brushed(staging_env):
    """KI-270: the job's band mask leaves the brushed part out, and the meta says how much."""
    keep = "data:image/png;base64," + base64.b64encode(_keep_png(1600, 1000, (0.0, 0.5, 0.4, 1.0))).decode()
    job = _stage("furnish", keep=keep)
    assert job["status"] == "complete" and 0.3 < job["meta"]["kept"] < 0.4
    band = vs_service._staging_results_dir(job["id"]) / "staging_band_mask.png"
    with Image.open(band) as opened:
        mask = opened.convert("L")
    assert mask.getpixel((5, mask.height - 1)) == 0 and mask.getpixel((mask.width - 5, mask.height - 1)) == 255
    plain = _stage("furnish")
    assert plain["meta"]["kept"] == 0.0


@pytest.mark.parametrize("mode, box, said", [
    ("restyle", (0.0, 0.5, 0.4, 1.0), "Furnish only"),
    ("furnish", (0.0, 0.0, 1.0, 1.0), "nothing left to furnish"),
])
def test_a_keep_brush_that_cannot_be_used_is_refused(staging_env, mode, box, said):
    keep = "data:image/png;base64," + base64.b64encode(_keep_png(1600, 1000, box)).decode()
    resp = client.post(f"/api/image_studio/staging/{mode}", json={"image": _room_png(), "keep": keep})
    assert resp.status_code == 422 and said in resp.json()["detail"]


def test_furnish_round_trips_on_the_fill_base_with_the_floor_phrase(staging_env, monkeypatch):
    acquired = []
    real_acquire = vs_service._acquire_edit_models
    monkeypatch.setattr(vs_service, "_acquire_edit_models",
                        lambda manager, keys: acquired.append(list(keys)) or real_acquire(manager, keys))
    job = _stage("furnish", style="scandinavian", room="living_room", palette="cool")
    assert job["status"] == "complete"
    assert job["mode"] == "staging_furnish"
    assert len(job["images"]) == 1
    # The preprocessors, then the VLM (the floor), then ONLY the Fill base.
    assert acquired == [[config.IMAGE_STUDIO_STRUCTURE_KEY], [config.KB_VLM_KEY], [PLACE_KEY_FILL]]
    assert _loaded() == [PLACE_KEY_FILL]
    meta = job["meta"]
    assert meta["base"] == "Q5_K_S"
    assert meta["sequential_passes"] is False and meta["freed_between_passes"] is False
    assert [p["name"] for p in meta["passes"]] == ["fill_band"]
    assert 0 < meta["est_peak_vram_gb"] < config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB
    assert meta["est_stacked_vram_gb"] == meta["est_peak_vram_gb"]  # one pass, nothing stacked
    staged = meta["staging"]
    assert staged["recipe"] == "fill_band" and staged["band_top"] == 0.45
    assert staged["depth_strength"] == 0.65 and staged["control_strength"] is None
    assert "scandinavian" in staged["prompt"].lower()
    # Mock VLM: the floor phrase is made from the photo's pixels and is in the prompt.
    assert meta["describe"]["source"] == "pixels"
    assert staged["floor"] and staged["floor"].startswith("on the existing ")
    assert staged["floor"] in staged["prompt"]
    # The structure maps were extracted + carried on the meta.
    assert meta["structure"]["line_preprocessor"] == "mlsd"


def test_the_session_wipe_drops_the_cached_descriptions(staging_env):
    # KI-137: the VLM's floor phrase for the user's photo was kept in RAM
    # until the server stopped. It now goes with the Image Studio session.
    job = _stage("furnish", image=_room_png(), style="modern")
    assert job["status"] == "complete" and job["meta"]["describe"]["floor"]
    assert len(describe._cache) == 1  # noqa: SLF001 -- the floor phrase, cached

    client.post("/api/session/wipe", json={"product_id": "text_hub"})
    assert len(describe._cache) == 1  # noqa: SLF001 -- another product's wipe keeps it

    client.post("/api/session/wipe", json={"product_id": "image_studio"})
    assert len(describe._cache) == 0  # noqa: SLF001 -- gone with the session

    _stage("furnish", image=_room_png(), style="modern")
    client.post("/api/session/wipe")  # no product id: every session
    assert len(describe._cache) == 0  # noqa: SLF001


def test_furnish_reuses_structure_cache_and_refine_keeps_base_resident(staging_env, monkeypatch):
    image = _room_png()
    first = _stage("furnish", image=image, style="modern")
    assert first["meta"]["from_cache"] is False
    assert _loaded() == [PLACE_KEY_FILL]
    # "Refine again": same photo, different style -> the structure maps AND the
    # floor description come from cache, so the VLM is not loaded again and the
    # Fill base STAYS resident (no reload).
    acquired = []
    real_acquire = vs_service._acquire_edit_models
    monkeypatch.setattr(vs_service, "_acquire_edit_models",
                        lambda manager, keys: acquired.append(list(keys)) or real_acquire(manager, keys))
    second = _stage("furnish", image=image, style="luxury")
    assert second["status"] == "complete"
    assert second["meta"]["from_cache"] is True
    assert second["meta"]["describe"]["source"] == "cache"
    assert [config.KB_VLM_KEY] not in acquired
    assert _loaded() == [PLACE_KEY_FILL]
    assert "luxury" in second["meta"]["staging"]["prompt"]
    assert second["meta"]["staging"]["floor"] == first["meta"]["staging"]["floor"]


def test_restyle_with_reference_puts_its_description_in_the_prompt(staging_env):
    job = _stage(
        "restyle", style="industrial", reference=_room_png(colour=(30, 110, 80)),
        structure_fidelity=0.9, creativity=0.5,
    )
    assert job["status"] == "complete"
    meta = job["meta"]
    # One Fill pass; no IP-Adapter pass any more (KI-111).
    assert [p["name"] for p in meta["passes"]] == ["fill_band"]
    assert meta["sequential_passes"] is False
    staged = meta["staging"]
    assert staged["has_reference"] is True
    assert staged["reference"].startswith("in the style of the reference: a palette of ")
    assert staged["reference"] in staged["prompt"]
    # The reference replaces the palette fragment.
    assert config.IMAGE_STUDIO_STAGING_PALETTES["neutral"]["prompt"] not in staged["prompt"]
    # The sliders moved off the defaults: a taller band, a stronger depth.
    assert staged["band_top"] < 0.40 and staged["depth_strength"] > 0.5


def test_exterior_stages_with_the_aspect_toggles(staging_env):
    job = _stage("exterior", style="coastal", exterior_aspects=["lawn", "facade"])
    assert job["status"] == "complete" and job["mode"] == "staging_exterior"
    prompt = job["meta"]["staging"]["prompt"]
    assert "coastal home" in prompt and "lawn" in prompt and "facade" in prompt
    assert "sky" not in prompt  # only the toggled aspects
    # exterior keeps the control recipe on the dev base; no floor, so no VLM.
    assert job["meta"]["passes"][0]["name"] == "geometry_controlnet"
    assert job["meta"]["staging"]["recipe"] == "control"
    assert "describe" not in job["meta"]
    assert _loaded() == [STAGING_KEY]


def test_exterior_reference_uses_the_exterior_description_prompt(staging_env, monkeypatch):
    asked = []
    monkeypatch.setattr(describe, "_ask", lambda prompt, image: asked.append(prompt) or (
        '{"style": "Cape Cod", "colours": ["white", "slate blue"], '
        '"materials": ["cedar shingles"], "light": "soft morning"}'))
    job = _stage("exterior", style="coastal", reference=_room_png(colour=(200, 210, 230)))
    assert job["status"] == "complete"
    assert asked == [config.IMAGE_STUDIO_STAGING_REFERENCE_PROMPT_EXTERIOR]
    assert job["meta"]["staging"]["reference"] == (
        "in the style of the reference: cape cod, a palette of white and slate blue, "
        "cedar shingles finishes, soft morning")
    assert job["meta"]["staging"]["reference"] in job["meta"]["staging"]["prompt"]


def test_staging_renders_without_the_phrases_when_the_vlm_fails(staging_env, monkeypatch):
    def broken(prompt, image):
        raise RuntimeError("llama-server did not answer")

    monkeypatch.setattr(describe, "_ask", broken)
    job = _stage("furnish", style="modern")
    assert job["status"] == "complete"
    assert job["meta"]["staging"]["floor"] is None
    assert "on the existing" not in job["meta"]["staging"]["prompt"]
    assert any("VLM step failed" in w for w in job["meta"]["describe"]["warnings"])
    assert _loaded() == [PLACE_KEY_FILL]


def test_staging_q4km_oom_fallback_downgrades(staging_env, monkeypatch):
    # Force the mock ComfyUI to OOM on the Q5_K_S primary (lower the OOM edge
    # below the ~1024 working size), so the documented Q5_K_S->Q4_K_M fallback
    # runs for real in the sandbox.
    monkeypatch.setattr(config, "IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX", 256)
    for mode in ("furnish", "exterior"):  # the Fill recipe and the control recipe
        job = _stage(mode, style="modern")
        assert job["status"] == "complete", mode
        meta = job["meta"]
        assert meta["base"] == "Q4_K_M" and meta["downgraded"] is True, mode
        assert meta["passes"][0]["base"] == "Q4_K_M", mode
        assert meta["est_peak_vram_gb"] == staging.pass_vram_gb(mode, "Q4_K_M"), mode
        assert meta["est_peak_vram_gb"] < config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB


def test_whole_number_sliders_read_as_integers_when_set_from_the_presets():
    # KI-140: loadStagingPresets sets the extra-angles default through
    # setSlider, which wrote toFixed(2): "3.00" until the slider was moved.
    import re

    js = (config.FRONTEND_DIR / "js" / "image_studio.js").read_text(encoding="utf-8")
    body = js[js.index("function setSlider(id, value)"):]
    body = body[:body.index("\n  }\n") + 4]
    assert "Number.isInteger(step) && step >= 1" in body
    assert "String(Math.round(Number(value)))" in body and "toFixed(2)" in body
    html = (config.FRONTEND_DIR / "pages" / "image_studio.html").read_text(encoding="utf-8")
    steps = {m.group(1): m.group(2) for m in re.finditer(
        r'<input type="range" id="(staging-[a-z-]+)"[^>]*step="([0-9.]+)"', html)}
    assert steps["staging-angle-count"] == "1"           # integer read-out
    assert float(steps["staging-fidelity"]) < 1           # still two decimals
    assert float(steps["staging-creativity"]) < 1


def test_staging_presets_endpoint(staging_env):
    body = client.get("/api/image_studio/staging/presets").json()
    assert "modern" in body["styles"] and body["default_style"] == config.IMAGE_STUDIO_STAGING_DEFAULT_STYLE
    assert "living_room" in body["rooms"] and "neutral" in body["palettes"]
    # "No preference" is the default palette (DV-134, 2026-12-12).
    assert body["default_palette"] == "none" and body["palettes"]["none"] == "No preference"
    # Lawn and sky hidden (KI-109): the UI gets facade only, ticked by default.
    assert body["exterior_aspects"] == {"facade": "Facade dressing"}
    assert body["default_exterior_aspects"] == ["facade"]
    # The control-strength defaults are surfaced (biased toward fidelity).
    assert body["defaults"]["structure_fidelity"] >= 0.7
    assert "creativity" in body["defaults"]


def test_staging_rejects_bad_selections_with_422(staging_env):
    assert client.post("/api/image_studio/staging/furnish",
                       json={"image": _room_png(), "style": "nope"}).status_code == 422
    assert client.post("/api/image_studio/staging/exterior",
                       json={"image": _room_png(), "exterior_aspects": ["moon"]}).status_code == 422
    # A bad/undecodable image is a 422 too, before any model loads.
    assert client.post("/api/image_studio/staging/furnish",
                       json={"image": "data:image/png;base64,nope!!"}).status_code == 422
    assert _loaded() == []


def test_staging_returns_503_when_the_base_fails_to_load(staging_env, monkeypatch):
    manager = model_manager.get_manager()

    def boom(*_a, **_k):
        raise comfy_driver.ComfyFilesMissingError("ComfyUI portable missing")

    monkeypatch.setattr(manager, "acquire", boom)
    resp = client.post("/api/image_studio/staging/furnish", json={"image": _room_png()})
    assert resp.status_code == 503
    assert "ComfyUI portable missing" in resp.json()["detail"]
    assert _loaded() == []


def test_staging_refuses_at_once_when_the_vlm_load_is_busy(staging_env, monkeypatch, tmp_path):
    """KI-147: when the first model to load is the VLM and a running job holds
    the models, the busy refusal was logged as "the VLM did not load" and the
    job queued anyway, to fail on its next load. It must be the 503 now, with
    no job started."""
    source = tmp_path / "room.png"
    source.write_bytes(b"png")
    monkeypatch.setattr(structure, "peek_cache",
                        lambda *_a, **_k: type("Cached", (), {"source_path": source})())
    monkeypatch.setattr(describe, "needs_vlm", lambda *_a, **_k: True)
    manager = model_manager.get_manager()

    def busy(product_id, keys, *_a, **_k):
        assert list(keys) == [config.KB_VLM_KEY]
        raise model_manager.ModelBusyError(
            "Busy: the Image Studio test job is still running. Try again when it finishes.")

    monkeypatch.setattr(manager, "acquire", busy)
    started = []
    monkeypatch.setattr(jobs, "new_job", lambda *a, **k: started.append(a) or (_ for _ in ()).throw(
        AssertionError("a job was started")))
    resp = client.post("/api/image_studio/staging/furnish", json={"image": _room_png()})
    assert resp.status_code == 503
    assert resp.json()["detail"].startswith("Busy: the Image Studio test job is still running")
    assert started == []


def test_staging_attaches_an_interior_lora_when_present_in_the_store(staging_env, monkeypatch, tmp_path):
    # Point the "modern" preset at a store LoRA and place the file there: the job
    # runs the *_lora recipe and records the attached LoRA on its meta.
    monkeypatch.setattr(config, "IMAGE_STUDIO_LORAS_DIR", tmp_path)
    monkeypatch.setitem(config.IMAGE_STUDIO_STAGING_STYLE_PRESETS, "modern",
                        {**config.IMAGE_STUDIO_STAGING_STYLE_PRESETS["modern"],
                         "lora": "interior-modern.safetensors", "lora_strength": 0.7})
    (tmp_path / "interior-modern.safetensors").write_bytes(b"\x00")
    job = _stage("furnish", style="modern")
    assert job["status"] == "complete"
    assert job["meta"]["staging"]["lora"] == "interior-modern.safetensors"
    assert job["meta"]["staging"]["lora_strength"] == 0.7


def test_leaving_the_product_unloads_the_staging_base(staging_env):
    _stage("furnish", style="modern")
    assert _loaded() == [PLACE_KEY_FILL]
    client.post("/api/session/wipe", json={"product_id": "image_studio"})
    assert _loaded() == []


# ===========================================================================
# Task 3.3 -- Place My Furniture (masked placement) ⭐
# ===========================================================================
# `01_PROJECT_DESIGN.md` §4.2b row "Place My Furniture (masked)" (FLUX.1-Fill-dev
# GGUF Q5_K_S + IP-Adapter + depth ControlNet + Fill inpaint -- the stacked case
# the format rule exists for) + the Phase 3 risk "furniture placement realism".
# The differentiator: brush a mask, upload a specific furniture image, composite
# it into the masked region realistically. Everything runs in mock mode; real
# render quality (recognisably THE piece, plausible shadowing) + measured VRAM
# are Phase-8 ledger rows (DV-141..). The sandbox proves: the cutout, the paste,
# the blend pass, the Q4_K_M fallback, the VRAM accounting, and -- with real
# Pillow -- the "untouched outside the mask" composite guarantee + the size cue.

from backend.products.image_studio.virtual_staging import place_furniture  # noqa: E402

PLACE_KEY = config.IMAGE_STUDIO_PLACE_KEY
REMOVEBG_KEY = config.IMAGE_STUDIO_PLACE_REMOVEBG_KEY


def _mask_image(width: int, height: int, box_frac=(0.55, 0.45, 0.9, 0.85)) -> Image.Image:
    """A brushed placement mask (white region = where the furniture goes)."""
    mask = Image.new("L", (width, height), 0)
    l, t, r, b = box_frac
    ImageDraw.Draw(mask).rectangle(
        [int(width * l), int(height * t), int(width * r), int(height * b)], fill=255
    )
    return mask.convert("RGB")


def _mask_png(width: int = 1600, height: int = 1000, box_frac=(0.55, 0.45, 0.9, 0.85)) -> str:
    return "data:image/png;base64," + base64.b64encode(
        _png_bytes(_mask_image(width, height, box_frac))
    ).decode("ascii")


def _furniture_image(colour=(120, 80, 50)) -> Image.Image:
    """A synthetic furniture product photo: a coloured object on a white backdrop
    (so the corner-key mock cutout drops the background)."""
    img = Image.new("RGB", (400, 400), (255, 255, 255))
    ImageDraw.Draw(img).rectangle([100, 110, 300, 340], fill=colour)
    return img


def _furniture_png(colour=(120, 80, 50)) -> str:
    return "data:image/png;base64," + base64.b64encode(
        _png_bytes(_furniture_image(colour))
    ).decode("ascii")


def _place(**body):
    body.setdefault("image", _room_png())
    body.setdefault("mask", _mask_png())
    body.setdefault("furniture", _furniture_png())
    resp = client.post("/api/image_studio/staging/place_furniture", json=body)
    assert resp.status_code == 200, resp.text
    return _poll(resp.json()["id"], timeout=15.0)


# --- the module contract: placements / prompt / mask / cutout / plan / VRAM ---


def test_placements_resolve_and_default():
    assert place_furniture.resolve_placement(None) == config.IMAGE_STUDIO_PLACE_DEFAULT_PLACEMENT
    assert place_furniture.resolve_placement("Floor") == "floor"
    with pytest.raises(place_furniture.PlaceFurnitureError):
        place_furniture.resolve_placement("on the moon")
    pubs = place_furniture.placements()
    assert "floor_wall" in pubs and isinstance(pubs["floor_wall"], str)


def test_build_prompt_matches_the_design_examples():
    text = place_furniture.build_prompt("sofa", "floor_wall")
    assert "a sofa standing on the floor against the wall" in text
    assert "matching the room's lighting" in text
    # A blank object falls back to the generic noun.
    assert config.IMAGE_STUDIO_PLACE_DEFAULT_OBJECT in place_furniture.build_prompt("", "floor")
    # The orientation hint from the mask shape is folded in.
    assert place_furniture.build_prompt("bookshelf", "floor_wall", orientation_hint="tall") \
        .startswith("a tall bookshelf")
    # ...but not duplicated when the object already carries it ("tall floor lamp").
    assert place_furniture.build_prompt("tall floor lamp", "floor", orientation_hint="tall") \
        .startswith("a tall floor lamp standing")


def test_build_prompt_uses_an_before_a_vowel(monkeypatch):
    # KI-113: the template hard-coded "a", so the prompt read "a armchair".
    assert place_furniture.build_prompt("armchair", "floor").startswith("an armchair ")
    assert place_furniture.build_prompt("ottoman", "floor", orientation_hint="wide") \
        .startswith("a wide ottoman ")
    assert place_furniture.build_prompt("the blue sofa", "floor").startswith("the blue sofa ")
    assert place_furniture.with_article("my desk") == "my desk"
    assert place_furniture.with_article("Eames chair") == "an Eames chair"
    # an older override that still writes "a {object}" never doubles the article
    monkeypatch.setattr(config, "IMAGE_STUDIO_PLACE_PROMPT_TEMPLATE", "a {object} {placement}")
    assert not place_furniture.build_prompt("armchair", "floor").startswith("a an ")


def test_prepare_mask_stats_and_alignment(tmp_path):
    stats = place_furniture.prepare_mask(
        _png_bytes(_mask_image(800, 600)), working=(1024, 640), out_path=tmp_path / "m.png"
    )
    # Aligned to the working size; the saved mask is a real binary region.
    assert (stats.width, stats.height) == (1024, 640)
    assert 0.0 < stats.coverage < 1.0
    assert stats.bbox_width > 0 and stats.bbox_height > 0
    with Image.open(tmp_path / "m.png") as saved:
        assert saved.size == (1024, 640)
        assert saved.convert("L").getextrema() == (0, 255)  # black + white, a real mask


def test_prepare_mask_rejects_empty_and_tiny(tmp_path):
    # Fully black -> empty.
    with pytest.raises(place_furniture.PlaceFurnitureError):
        place_furniture.prepare_mask(
            _png_bytes(Image.new("RGB", (400, 300), (0, 0, 0))),
            working=(512, 384), out_path=tmp_path / "e.png",
        )
    # A single-pixel dot -> below the min-coverage floor.
    dot = Image.new("L", (400, 300), 0)
    dot.putpixel((10, 10), 255)
    with pytest.raises(place_furniture.PlaceFurnitureError):
        place_furniture.prepare_mask(
            _png_bytes(dot.convert("RGB")), working=(512, 384), out_path=tmp_path / "d.png"
        )


def test_validate_mask_returns_coverage_and_rejects_bad():
    cov = place_furniture.validate_mask(_png_bytes(_mask_image(800, 600)))
    assert cov > config.IMAGE_STUDIO_PLACE_MIN_MASK_COVERAGE
    with pytest.raises(place_furniture.PlaceFurnitureError):
        place_furniture.validate_mask(b"not an image")
    with pytest.raises(place_furniture.PlaceFurnitureError):
        place_furniture.validate_mask(_png_bytes(Image.new("RGB", (100, 100), (0, 0, 0))))


def test_mock_cutout_is_rgba_object_on_transparent_background(tmp_path):
    src = tmp_path / "furniture.png"
    _furniture_image().save(src)
    out = place_furniture.cutout_furniture(src, out_dir=tmp_path)
    with Image.open(out) as opened:
        cut = opened.convert("RGBA")
    assert cut.mode == "RGBA"
    alpha = cut.getchannel("A")
    lo, hi = alpha.getextrema()
    assert lo == 0 and hi == 255, "cutout must have transparent + opaque regions"
    # The plain-white corners drop out; the coloured object at the centre survives.
    assert cut.getpixel((2, 2))[3] == 0, "corner (background) should be transparent"
    assert cut.getpixel((cut.width // 2, cut.height // 2))[3] == 255, "object centre opaque"


def test_plan_defaults_seed_and_orientation_from_mask(tmp_path):
    # A wide mask (bbox aspect >= WIDE) folds a "wide" hint into the prompt.
    wide = place_furniture.prepare_mask(
        _png_bytes(_mask_image(1000, 1000, box_frac=(0.1, 0.6, 0.9, 0.8))),
        working=(1024, 1024), out_path=tmp_path / "w.png",
    )
    opt = place_furniture.plan(object_label="rug", placement="rug", mask_stats=wide)
    assert opt.orientation_hint == "wide" and "wide rug" in opt.prompt
    assert opt.seed is not None and opt.ip_weight == config.IMAGE_STUDIO_PLACE_IP_WEIGHT
    # No mask_stats -> no orientation hint; bad placement raises.
    assert place_furniture.plan(object_label="lamp").orientation_hint == ""
    with pytest.raises(place_furniture.PlaceFurnitureError):
        place_furniture.plan(placement="floating in the air")


def test_place_vram_estimate_one_blend_pass_fits():
    limit = config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB
    # One pass: the Fill base + the IP-Adapter, no ControlNet.
    assert place_furniture.blend_pass_vram_gb("Q5_K_S") == round(
        config.IMAGE_STUDIO_PLACE_Q5KS_BASE_VRAM_GB + config.IMAGE_STUDIO_CN_IPADAPTER_VRAM_GB, 2)
    assert place_furniture.blend_pass_vram_gb("Q5_K_S") < limit
    # Q4_K_M is the deep recovery -- comfortably lighter.
    assert place_furniture.blend_pass_vram_gb("Q4_K_M") < place_furniture.blend_pass_vram_gb("Q5_K_S")


def test_paste_puts_the_cutout_in_the_mask_box_standing_on_its_bottom(tmp_path):
    room = tmp_path / "room.png"
    Image.new("RGB", (400, 300), (200, 200, 200)).save(room)
    # A tall red piece on a transparent canvas with a wide empty margin.
    piece = Image.new("RGBA", (300, 300), (0, 0, 0, 0))
    ImageDraw.Draw(piece).rectangle([100, 50, 199, 249], fill=(220, 20, 20, 255))
    cut = tmp_path / "cut.png"
    piece.save(cut)
    stats = place_furniture.MaskStats(width=400, height=300, coverage=0.2,
                                      bbox=(100, 100, 300, 280), aspect=200 / 180)
    out = place_furniture.paste_cutout(room_path=room, cutout_path=cut, mask_stats=stats,
                                       out_path=tmp_path / "pasted.png", working=(400, 300))
    with Image.open(out) as opened:
        img = opened.convert("RGB")
    red = Image.eval(img.split()[0], lambda v: 255 if v > 150 else 0)
    green = Image.eval(img.split()[1], lambda v: 255 if v < 100 else 0)
    from PIL import ImageChops
    l, t, r, b = ImageChops.multiply(red, green).getbbox()
    # Cropped to the opaque piece (100 x 200), scaled to 94 % of the box height
    # (180 * 0.94 = 169 px tall, aspect kept -> ~85 px wide), centred on the
    # box (x 200), standing 2 % of the box height above its bottom (280 - 3.6).
    assert abs((b - t) - 169) <= 2 and abs((r - l) - 85) <= 2
    assert abs((l + r) / 2 - 200) <= 1.5
    assert abs(b - (280 - 0.02 * 180)) <= 1.5


def test_composite_leaves_everything_outside_the_mask_untouched(tmp_path):
    # The headline "Done when": the rest of the image is untouched outside the mask.
    original = Image.new("RGB", (256, 256), (200, 190, 170))
    original.save(tmp_path / "orig.png")
    mask = _mask_image(256, 256, box_frac=(0.5, 0.5, 0.95, 0.95))
    mask.convert("L").save(tmp_path / "mask.png")
    render = Image.new("RGB", (256, 256), (10, 20, 30))
    rbuf = io.BytesIO()
    render.save(rbuf, format="PNG")
    merged = place_furniture.composite_over_original(
        original_path=tmp_path / "orig.png", rendered=rbuf.getvalue(),
        mask_path=tmp_path / "mask.png", working=(256, 256),
    )
    with Image.open(io.BytesIO(merged)) as opened:
        out = opened.convert("RGB")
    # The feather is clipped INSIDE the brush, so EVERY pixel outside the brushed
    # region (mask x,y in [128,243]) is byte-identical -- even just outside it.
    assert out.getpixel((3, 3)) == (200, 190, 170)  # far corner
    assert out.getpixel((100, 100)) == (200, 190, 170)  # just outside the brush
    assert out.getpixel((124, 124)) == (200, 190, 170)  # 4px outside the brush edge
    # The interior of the masked region (well inside the inner feather) is the render.
    assert out.getpixel((185, 185)) == (10, 20, 30)


# --- the recipes: sequential split, Fill Q5_K_S base, Q4_K_M swap -----------


def _place_wf(name):
    return comfy_driver.load_workflow(place_furniture.WORKFLOWS_DIR / f"{name}.json")


def test_place_blend_recipe_is_fill_plus_the_v2_ip_adapter():
    blend = _place_wf(config.IMAGE_STUDIO_PLACE_IDENTITY_WORKFLOW)
    comfy_driver.validate_workflow(blend, strict_models=True)
    files = {r.filename for r in comfy_driver.collect_model_references(blend)}
    # The FILL Q5_K_S base (not the dev Q5_K_S) + the v2 adapter + CLIP-vision.
    assert config.IMAGE_STUDIO_PLACE_Q5KS_UNET in files
    assert config.IMAGE_STUDIO_PLACE_IP_ADAPTER in files and "clip_vision_l.safetensors" in files
    types = {n.get("class_type") for n in blend.values()}
    assert {"InpaintModelConditioning", "ApplyFluxIPAdapter"} <= types
    assert "ControlNetApplyAdvanced" not in types
    # The place_furniture.py injection targets all resolve.
    for sel in ("title:Positive Prompt", "title:Negative Prompt", "title:Flux Guidance",
                "title:Resize Input", "title:Resize Mask", "title:Sampler", "title:Load Fill Model",
                "title:Load IP-Adapter", "title:IP-Adapter Apply", "title:Furniture Cutout",
                "title:Base Image", "title:Mask Image"):
        comfy_driver.resolve_node(blend, sel)
    # The params the job injects validate (the adapter file is a known model).
    opts = place_furniture.plan(object_label="armchair", seed=1)
    assert (opts.ip_adapter, opts.ip_weight, opts.blend_denoise) == (
        "flux-ip-adapter-v2.safetensors", 1.0, 0.65)
    injected = comfy_driver.inject_params(blend, place_furniture._blend_params(opts, (1024, 768)))  # noqa: SLF001
    comfy_driver.validate_workflow(injected, strict_models=True)


def test_place_recipes_q4km_unet_swap_validates():
    wf = _place_wf(config.IMAGE_STUDIO_PLACE_IDENTITY_WORKFLOW)
    swapped = place_furniture._q4km_variant(wf)  # noqa: SLF001
    comfy_driver.validate_workflow(swapped, strict_models=True)
    assert swapped[comfy_driver.resolve_node(swapped, "title:Load Fill Model")]["inputs"][
        "unet_name"] == config.IMAGE_STUDIO_PLACE_Q4KM_UNET


def test_place_model_table_row_is_the_fill_q5ks_stacked_case():
    spec = config.MODEL_TABLE[PLACE_KEY]
    assert spec.engine == "comfy"
    assert spec.files == ("flux1-fill-dev-Q5_K_S.gguf",)
    assert spec.vram_gb < config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB
    # Both Fill GGUF quants are in the offline-bundle manifest.
    known = comfy_driver.known_model_files()
    assert "flux1-fill-dev-Q5_K_S.gguf" in known
    assert "flux1-fill-dev-Q4_K_M.gguf" in known


# --- the HTTP surface: the endpoint as a pollable job -----------------------


def test_place_furniture_round_trips_paste_blend_and_composited(staging_env):
    job = _place(object="brown armchair", placement="floor_wall")
    assert job["status"] == "complete"
    assert job["mode"] == "staging_place_furniture"
    assert len(job["images"]) == 1
    # Only the Fill Q5_K_S base is resident at the end (the cutout tool + the
    # structure preprocessors were swapped out one at a time).
    assert _loaded() == [PLACE_KEY]
    meta = job["meta"]
    assert meta["base"] == "Q5_K_S"
    # ONE pass: the pasted cutout blended by Fill + IP-Adapter (KI-113).
    assert [p["name"] for p in meta["passes"]] == ["paste_blend"]
    assert meta["sequential_passes"] is False and meta["freed_between_passes"] is False
    assert meta["composited"] is True
    assert 0 < meta["est_peak_vram_gb"] < config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB
    assert meta["est_stacked_vram_gb"] == meta["est_peak_vram_gb"]
    assert meta["place"]["blend_denoise"] == 0.65 and meta["place"]["ip_weight"] == 1.0
    assert meta["place"]["ip_adapter"] == "flux-ip-adapter-v2.safetensors"
    # The placement prompt + the mask size cue are recorded.
    assert "brown armchair standing on the floor against the wall" in meta["place"]["prompt"]
    assert 0 < meta["mask"]["coverage"] < 1
    assert meta["structure"]["line_preprocessor"] == "mlsd"


def _mask_stats(coverage: float) -> place_furniture.MaskStats:
    return place_furniture.MaskStats(width=1024, height=768, coverage=coverage,
                                     bbox=(300, 400, 500, 700), aspect=0.67)


def test_place_blend_denoise_drops_to_045_below_ten_percent_of_the_picture():
    # KI-125, the owner's pick from the 2026-12-12 sheet: 0.65 broke a small piece
    # (3.4 %), 0.45 kept it at 6.4 % and 9.2 % but blurred it at 12.8 %.
    assert config.IMAGE_STUDIO_PLACE_SMALL_BOX_COVERAGE == 0.10
    assert config.IMAGE_STUDIO_PLACE_SMALL_BOX_DENOISE == 0.45
    assert config.IMAGE_STUDIO_PLACE_IDENTITY_DENOISE == 0.65
    for coverage in (0.005, 0.034, 0.064, 0.092, 0.0999):
        assert place_furniture.plan(object_label="armchair", mask_stats=_mask_stats(coverage),
                                    seed=1).blend_denoise == 0.45, coverage
    for coverage in (0.10, 0.128, 0.266, 0.9):
        assert place_furniture.plan(object_label="armchair", mask_stats=_mask_stats(coverage),
                                    seed=1).blend_denoise == 0.65, coverage
    # Before the mask is aligned (the endpoint's first plan) it is the identity denoise.
    assert place_furniture.plan(object_label="armchair", seed=1).blend_denoise == 0.65


def test_place_blend_denoise_threshold_and_value_follow_config(monkeypatch):
    monkeypatch.setattr(config, "IMAGE_STUDIO_PLACE_SMALL_BOX_COVERAGE", 0.05)
    monkeypatch.setattr(config, "IMAGE_STUDIO_PLACE_SMALL_BOX_DENOISE", 0.3)
    assert place_furniture.blend_denoise_for(_mask_stats(0.04)) == 0.3
    assert place_furniture.blend_denoise_for(_mask_stats(0.06)) == 0.65


def test_place_furniture_small_mask_blends_at_045_through_the_app(staging_env):
    # A box of 15 % x 20 % of the room (3 % of the picture) -> the worker re-plans
    # with the aligned mask's coverage and the blend runs at 0.45.
    job = _place(mask=_mask_png(box_frac=(0.40, 0.60, 0.55, 0.80)), object="armchair")
    assert job["status"] == "complete"
    meta = job["meta"]
    assert meta["mask"]["coverage"] < config.IMAGE_STUDIO_PLACE_SMALL_BOX_COVERAGE
    assert meta["place"]["blend_denoise"] == 0.45
    # The default mask (14 %) keeps 0.65 (test_place_furniture_round_trips_...).


def test_place_furniture_leaves_the_room_untouched_outside_the_mask(staging_env):
    # The headline "Done when", proven through the whole HTTP stack: the composited
    # result's pixels OUTSIDE the brushed mask are byte-identical to the room (the
    # working-size source served by the structure debug endpoint).
    job = _place(image=_room_png(1600, 1000), mask=_mask_png(1600, 1000),
                 object="side table")
    key = job["meta"]["structure"]["upload_key"]
    src = client.get(f"/api/image_studio/staging/structure/{key}/map/source")
    assert src.status_code == 200
    with Image.open(io.BytesIO(src.content)) as opened:
        source = opened.convert("RGB")
    result_raw = base64.b64decode(job["images"][0]["data_url"].split(",", 1)[1])
    with Image.open(io.BytesIO(result_raw)) as opened:
        result = opened.convert("RGB")
    assert result.size == source.size, "composite is at the structure working size"
    # The mask was brushed bottom-right (0.55..0.9 x, 0.45..0.85 y); the top-left
    # corner is far outside it -> identical to the original room.
    assert result.getpixel((3, 3)) == source.getpixel((3, 3))
    assert result.getpixel((3, source.height - 3)) == source.getpixel((3, source.height - 3))


def test_place_furniture_reuses_structure_cache_and_keeps_base_resident(staging_env):
    image = _room_png()
    first = _place(image=image, object="sofa")
    assert first["meta"]["from_cache"] is False
    assert _loaded() == [PLACE_KEY]
    # "Regenerate placement" / "adjust mask": same room -> the structure maps are
    # REUSED from cache and the control base STAYS resident (no reload).
    second = _place(image=image, object="sofa", mask=_mask_png(box_frac=(0.1, 0.5, 0.5, 0.9)))
    assert second["status"] == "complete"
    assert second["meta"]["from_cache"] is True
    assert _loaded() == [PLACE_KEY]


def test_place_furniture_uses_a_fresh_seed_each_time_unless_pinned(staging_env):
    image = _room_png()
    a = _place(image=image, object="lamp")
    b = _place(image=image, object="lamp")
    # No seed pinned -> "regenerate placement" gives a new variation.
    assert a["meta"]["place"]["seed"] != b["meta"]["place"]["seed"]
    # A pinned seed reproduces.
    c = _place(image=image, object="lamp", seed=4242)
    assert c["meta"]["place"]["seed"] == 4242


def test_place_furniture_q4km_oom_fallback_downgrades(staging_env, monkeypatch):
    # Force the mock ComfyUI to OOM on the Q5_K_S primary (lower the OOM edge below
    # the ~1024 working size) so the Q5_K_S->Q4_K_M fallback runs for real.
    monkeypatch.setattr(config, "IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX", 256)
    job = _place(object="cabinet")
    assert job["status"] == "complete"
    meta = job["meta"]
    assert meta["base"] == "Q4_K_M" and meta["downgraded"] is True
    assert len(meta["passes"]) == 1 and meta["passes"][0]["base"] == "Q4_K_M"
    assert meta["est_peak_vram_gb"] == place_furniture.blend_pass_vram_gb("Q4_K_M")


def test_place_furniture_rejects_bad_inputs_with_422(staging_env):
    good = {"image": _room_png(), "mask": _mask_png(), "furniture": _furniture_png()}
    # Empty mask.
    empty_mask = "data:image/png;base64," + base64.b64encode(
        _png_bytes(Image.new("RGB", (400, 300), (0, 0, 0)))
    ).decode("ascii")
    assert client.post("/api/image_studio/staging/place_furniture",
                       json={**good, "mask": empty_mask}).status_code == 422
    # Bad placement.
    assert client.post("/api/image_studio/staging/place_furniture",
                       json={**good, "placement": "on the ceiling"}).status_code == 422
    # Undecodable furniture image.
    assert client.post("/api/image_studio/staging/place_furniture",
                       json={**good, "furniture": "data:image/png;base64,nope!!"}).status_code == 422
    # Nothing loaded after any rejection.
    assert _loaded() == []


def test_place_furniture_returns_503_when_the_base_fails_to_load(staging_env, monkeypatch):
    manager = model_manager.get_manager()

    def boom(*_a, **_k):
        raise comfy_driver.ComfyFilesMissingError("ComfyUI portable missing")

    monkeypatch.setattr(manager, "acquire", boom)
    resp = client.post("/api/image_studio/staging/place_furniture",
                       json={"image": _room_png(), "mask": _mask_png(), "furniture": _furniture_png()})
    assert resp.status_code == 503
    assert "ComfyUI portable missing" in resp.json()["detail"]
    assert _loaded() == []


def test_place_furniture_presets_expose_placements(staging_env):
    body = client.get("/api/image_studio/staging/presets").json()
    assert "floor_wall" in body["placements"]
    assert body["default_placement"] == config.IMAGE_STUDIO_PLACE_DEFAULT_PLACEMENT
    assert body["default_object"] == config.IMAGE_STUDIO_PLACE_DEFAULT_OBJECT


def test_leaving_the_product_unloads_the_place_base(staging_env):
    _place(object="ottoman")
    assert _loaded() == [PLACE_KEY]
    client.post("/api/session/wipe", json={"product_id": "image_studio"})
    assert _loaded() == []


# ===========================================================================
# Multi-view: consistent angles (Task 3.4)
# ===========================================================================
# `01_PROJECT_DESIGN.md` §4.2b row "Multi-view staging" (Flux GGUF Q5_K_S + depth
# ControlNet, seed/style locked) + §4.4's HONEST LIMIT. From the staged result,
# generate N alternate viewpoints by warping the depth map to a modest camera
# shift and re-rendering with the seed/style/LoRAs/ControlNet LOCKED. The
# pan-and-zoom clip under it is tests/test_panzoom.py.

from backend.products.image_studio.virtual_staging import multiview  # noqa: E402

MULTIVIEW_KEY = config.IMAGE_STUDIO_MULTIVIEW_KEY


def _staged_png(width: int = 1280, height: int = 800) -> str:
    """A synthetic STAGED still (a furnished room with 2D structure) -- the input
    the multi-view endpoint acts on."""
    return _room_png(width, height)


def _mv(**body) -> dict:
    if "image" not in body:
        body["image"] = _staged_png()
    resp = client.post("/api/image_studio/staging/multiview", json=body)
    assert resp.status_code == 200, resp.text
    return _poll(resp.json()["id"])


# -- Angle planning + the documented plausible range ------------------------


def test_plan_angles_default_is_three_distinct_modest_moves():
    angles = multiview.plan_angles()
    assert len(angles) == config.IMAGE_STUDIO_MULTIVIEW_DEFAULT_ANGLES == 3
    assert len({a.key for a in angles}) == 3  # distinct viewpoints
    # step_in, not step_back, is the third: stepping back uncovers all four
    # edges and the re-render drew a frame line there (KI-115, 2026-12-11).
    assert [a.key for a in angles] == ["pan_left", "pan_right", "step_in"]
    assert [a.key for a in multiview.plan_angles(4)][3] == "step_back"
    # every move is a MODEST shift within the documented plausible range
    for a in angles:
        assert abs(a.pan) <= config.IMAGE_STUDIO_MULTIVIEW_MAX_PAN
        assert abs(a.tilt) <= config.IMAGE_STUDIO_MULTIVIEW_MAX_TILT
        assert abs(a.yaw) <= config.IMAGE_STUDIO_MULTIVIEW_MAX_YAW_DEG
        assert abs(a.zoom) <= config.IMAGE_STUDIO_MULTIVIEW_MAX_ZOOM


def test_plan_angles_clamps_out_of_range_and_caps_count():
    # A request over the max angle count is capped (each angle is a full render).
    big = multiview.plan_angles(99)
    assert len(big) == config.IMAGE_STUDIO_MULTIVIEW_MAX_ANGLES
    assert len({a.key for a in big}) == len(big)  # still distinct
    # An out-of-range raw angle is clamped to the plausible range (the honest
    # limit enforced in code, not just documented).
    wild = multiview._clamp_angle({"key": "x", "pan": 9.0, "tilt": -9.0, "yaw": 90.0, "zoom": 9.0})
    assert wild.pan == config.IMAGE_STUDIO_MULTIVIEW_MAX_PAN
    assert wild.tilt == -config.IMAGE_STUDIO_MULTIVIEW_MAX_TILT
    assert wild.yaw == config.IMAGE_STUDIO_MULTIVIEW_MAX_YAW_DEG
    assert wild.zoom == config.IMAGE_STUDIO_MULTIVIEW_MAX_ZOOM


def test_resolve_angle_count_rejects_nonsense():
    with pytest.raises(multiview.MultiviewError):
        multiview.resolve_angle_count(0)
    with pytest.raises(multiview.MultiviewError):
        multiview.resolve_angle_count("lots")


# -- The angle warp (KI-115 option C: the whole frame moved, the strip filled) --


def _depth_png_2d(tmp_path, width=512, height=384):
    """A depth map with structure in BOTH axes (so a horizontal pan/yaw is
    distinguishable from a vertical tilt) -- a flat gradient would be invariant."""
    from PIL import Image

    img = Image.new("L", (width, height))
    px = img.load()
    for y in range(height):
        for x in range(width):
            px[x, y] = (x * 160) // width + (y * 95) // height
    path = tmp_path / "depth.png"
    img.convert("RGB").save(path)
    return path


def test_warp_depth_map_is_distinct_per_angle_and_borderless(tmp_path):
    from PIL import Image

    depth = _depth_png_2d(tmp_path)
    angles = multiview.plan_angles(3)
    outs = []
    for i, a in enumerate(angles):
        p = multiview.warp_depth_map(depth, a, out_path=tmp_path / f"w{i}.png")
        outs.append(p.read_bytes())
        with Image.open(p) as im:
            assert im.size == (512, 384)  # same size
    assert len(set(outs)) == 3, "each angle warps the depth to a distinct viewpoint"


def test_warped_depth_continues_the_ramp_into_the_uncovered_strip(tmp_path):
    # A flat fill of the strip leaves a crease where the depth ramp stops, and
    # the depth ControlNet draws it as a frame line (2026-12-10). The strip must
    # carry the ramp on: the slope unbroken at the strip's border, still rising
    # (eased off) to the frame's edge, never clipped -- also when a linear
    # continuation would run past 255.
    import numpy as np
    from PIL import Image

    width, height = 512, 384
    for top in (180, 230):  # 230: a straight continuation would pass 255
        img = Image.fromarray(np.tile(np.linspace(20, top, width), (height, 1)).astype(np.uint8))
        path = tmp_path / f"ramp_{top}.png"
        img.convert("RGB").save(path)
        for key in ("pan_right", "step_back"):
            angle = next(a for a in multiview.plan_angles(6) if a.key == key)
            out = multiview.warp_depth_map(path, angle, out_path=tmp_path / f"{top}_{key}.png")
            row = np.asarray(Image.open(out).convert("L"), dtype=np.float64)[height // 2]
            _, valid = multiview.warp_full_frame(Image.new("L", (width, height)), angle)
            border = int(np.flatnonzero(valid[height // 2])[-1])  # last real column
            assert border < width - 8, (top, key, border)  # the move uncovered a strip
            inside = (row[border] - row[border - 12]) / 12.0
            outside = (row[border + 6] - row[border]) / 6.0
            assert outside >= 0.5 * inside > 0, (top, key, inside, outside)  # no crease
            assert (np.diff(row[border - 12:]) >= -1).all(), (top, key)  # still rising
            assert row[-1] > row[border] and row.max() < 255, (top, key, row[-12:].tolist())


def test_warp_is_deterministic_and_reuses_the_shared_transform(tmp_path):
    depth = _depth_png_2d(tmp_path)
    a = multiview.plan_angles(1)[0]
    one = multiview.warp_depth_map(depth, a, out_path=tmp_path / "a.png").read_bytes()
    two = multiview.warp_depth_map(depth, a, out_path=tmp_path / "b.png").read_bytes()
    assert one == two  # deterministic (no Date.now/random in the warp)


def _bar_still(tmp_path, width=512, height=384):
    """A grey frame with one bright vertical bar at the centre column and a dark
    centred square -- so a horizontal move and a change of scale are measurable."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (width, height), (120, 120, 120))
    d = ImageDraw.Draw(img)
    d.rectangle([width // 2 - 3, 0, width // 2 + 2, height], fill=(250, 250, 250))
    d.rectangle([width // 2 - 60, height // 2 - 60, width // 2 + 59, height // 2 + 59],
                fill=(20, 20, 20))
    path = tmp_path / "bar_still.png"
    img.save(path)
    return path


def _bar_column(image):
    """The centroid column of the bright bar along the middle row band."""
    import numpy as np

    a = np.asarray(image.convert("L"), dtype=np.float32)
    band = a[: a.shape[0] // 6].mean(axis=0)  # above the dark square
    weights = np.clip(band - 200.0, 0.0, None)
    return float((weights * np.arange(a.shape[1])).sum() / weights.sum())


def test_full_view_quad_of_the_identity_angle_is_the_whole_frame():
    still = multiview.AnglePlan("same", "Same", 0.0, 0.0, 0.0, 0.0)
    quad = multiview._full_view_quad(512, 384, still)
    assert quad == pytest.approx((0, 0, 0, 384, 512, 384, 512, 0))


def test_pan_angles_move_the_view_by_the_planned_camera_move(tmp_path):
    # KI-115: the 2026-12-10 angles measured 0 px of movement. The full-frame warp
    # puts the frame's corners where the pan plus a real yaw turn puts them, and
    # PIL's QUAD fills between them bilinearly -- so a vertical line lands where
    # that interpolation of the corners says, well away from where it was.
    from PIL import Image

    width = 512
    still = Image.open(_bar_still(tmp_path, width=width)).convert("RGB")
    by_key = {a.key: a for a in multiview.plan_angles(3)}
    for key in ("pan_left", "pan_right"):
        a = by_key[key]
        ulx, _, llx, _, lrx, _, urx, _ = multiview._full_view_quad(width, 384, a)
        assert ulx == pytest.approx(llx) and urx == pytest.approx(lrx)  # verticals stay vertical
        expected = width * (width / 2 - ulx) / (urx - ulx)
        warped, _ = multiview.warp_full_frame(still, a)
        assert _bar_column(warped) == pytest.approx(expected, abs=2.0), key
        assert abs(expected - width / 2) > 0.1 * width, key
    left = _bar_column(multiview.warp_full_frame(still, by_key["pan_left"])[0])
    right = _bar_column(multiview.warp_full_frame(still, by_key["pan_right"])[0])
    assert left - right > 0.2 * width  # mirror moves to either side of the centre


def test_yaw_is_a_keystone_not_a_sideways_stretch():
    # A real turn gives the two sides of the frame different heights (the
    # 2026-12-10 "yaw" moved both left corners equally: a stretch, no keystone).
    # Turning right, the output's right edge reaches over a TALLER stretch of the
    # photo, so the room's right side comes out smaller (further away).
    turn = multiview.AnglePlan("turn", "Turn", 0.0, 0.0, 4.0, 0.0)
    ulx, uly, llx, lly, lrx, lry, urx, ury = multiview._full_view_quad(512, 384, turn)
    assert (lry - ury) - (lly - uly) > 10.0
    mirror = multiview.AnglePlan("turn", "Turn", 0.0, 0.0, -4.0, 0.0)
    ulx, uly, llx, lly, lrx, lry, urx, ury = multiview._full_view_quad(512, 384, mirror)
    assert (lly - uly) - (lry - ury) > 10.0


def test_step_back_shows_more_of_the_room_not_less(tmp_path):
    # KI-115: the old inset window magnified every angle (step back zoomed IN).
    import numpy as np
    from PIL import Image

    still = Image.open(_bar_still(tmp_path)).convert("RGB")
    back = next(a for a in multiview.plan_angles(6) if a.key == "step_back")
    closer = next(a for a in multiview.plan_angles(6) if a.key == "step_in")

    def square_width(image):
        # the dark run through the centre (the uncovered strip is black too,
        # until it is filled, so count only the run the centre sits in)
        row = np.asarray(image.convert("L"))[image.height // 2 + 20] < 60
        c = image.width // 2
        left = c
        while left > 0 and row[left - 1]:
            left -= 1
        right = c
        while right < image.width - 1 and row[right + 1]:
            right += 1
        return right - left + 1

    base = square_width(still)
    assert square_width(multiview.warp_full_frame(still, back)[0]) < base
    assert square_width(multiview.warp_full_frame(still, closer)[0]) > base
    _, valid = multiview.warp_full_frame(still, back)
    # stepping back uncovers a strip on all four edges; stepping in uncovers none
    assert not valid[0].all() and not valid[-1].all()
    assert not valid[:, 0].all() and not valid[:, -1].all()
    assert multiview.warp_full_frame(still, closer)[1].all()


def test_warp_angle_inputs_fill_the_strip_and_mask_it_for_a_full_rerender(tmp_path):
    import numpy as np
    from PIL import Image

    still_path = tmp_path / "still.png"
    _room_image(512, 384).save(still_path)
    depth = _depth_png_2d(tmp_path)
    back = next(a for a in multiview.plan_angles(6) if a.key == "step_back")
    inputs = multiview.warp_angle_inputs(still_path, depth, back, denoise=0.45,
                                         save_dir=tmp_path, index=2)
    assert inputs.start_path.name == "angle_02_start.png"
    assert inputs.mask_path.name == "angle_02_mask.png"
    assert inputs.depth_path.name == "angle_02_depth.png"
    assert 0.0 < inputs.uncovered < 0.2
    start = np.asarray(Image.open(inputs.start_path).convert("RGB"))
    # the uncovered corner is filled from the room around it, not left black
    assert start[0, 0].min() > 40 and start[-1, -1].min() > 40
    mask = np.asarray(Image.open(inputs.mask_path).convert("L"))
    light = round(255 * multiview.denoise_mask_value(0.45))
    assert mask[0, 0] == 255 and mask[-1, -1] == 255  # the strip: re-rendered fully
    assert abs(int(mask[mask.shape[0] // 2, mask.shape[1] // 2]) - light) <= 1  # the rest: light


def test_denoise_mask_value_matches_a_flux_img2img_denoise():
    assert multiview.denoise_mask_value(1.0) == 1.0
    assert multiview.denoise_mask_value(0.45) == pytest.approx(0.721, abs=0.001)
    assert multiview.denoise_mask_value(0.30) == pytest.approx(0.575, abs=0.001)
    values = [multiview.denoise_mask_value(d) for d in (0.2, 0.4, 0.6, 0.8)]
    assert values == sorted(values)


def test_mock_render_angle_is_the_start_image_the_real_render_uses(tmp_path):
    # The mock and the real path stay in step: the sandbox angle IS the warped,
    # filled still the real render starts from (distinct per angle, same size).
    from PIL import Image

    still_path = tmp_path / "still.png"
    _room_image(512, 384).save(still_path)
    depth = _depth_png_2d(tmp_path)
    outs = []
    for i, a in enumerate(multiview.plan_angles(3)):
        inputs = multiview.warp_angle_inputs(still_path, depth, a, denoise=0.45,
                                             save_dir=tmp_path, index=i)
        p = multiview._mock_render_angle(inputs, a, tmp_path / f"ang{i}.png")
        assert p.read_bytes() == inputs.start_path.read_bytes()
        outs.append(p.read_bytes())
        with Image.open(p) as im:
            assert im.size == (512, 384)
    assert len(set(outs)) == 3


# -- The locked re-render options (seed / style / LoRA all locked) -----------


def test_plan_locks_seed_style_and_carries_the_style_prompt():
    opts = multiview.plan(style="scandinavian", room="bedroom", palette="warm",
                          angle_count=3, seed=4242)
    assert opts.seed == 4242
    assert opts.style == "scandinavian"
    assert opts.angle_count == 3
    # the re-render prompt folds in the SAME style + palette fragments (locked look)
    assert "scandinavian" in opts.prompt.lower()
    pub = opts.to_public()
    assert pub["seed_locked"] is True and pub["style_locked"] is True


def test_plan_rejects_bad_selections():
    with pytest.raises(multiview.MultiviewError):
        multiview.plan(style="does-not-exist")


def test_multiview_vram_estimate_fits():
    # An angle re-render is base + ONE depth ControlNet (no IP-Adapter) -> < 16GB.
    assert multiview.angle_pass_vram_gb("Q5_K_S") < config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB
    assert multiview.angle_pass_vram_gb("Q4_K_M") < multiview.angle_pass_vram_gb("Q5_K_S")


# -- The blind-authored recipes parse / validate / inject -------------------


def _mv_wf(name):
    return comfy_driver.load_workflow(multiview.WORKFLOWS_DIR / f"{name}.json")


def test_multiview_recipes_are_depth_locked_q5ks_and_reference_manifest():
    for name in ("multiview", "multiview_lora"):
        wf = _mv_wf(name)
        extra = ["interior_style.safetensors"] if name.endswith("_lora") else []
        report = comfy_driver.validate_workflow(wf, strict_models=True, extra_known_models=extra)
        assert report.unknown_models == [], (name, report.unknown_models)
        titles = {n.get("_meta", {}).get("title") for n in wf.values()}
        # depth ControlNet locked; the img2img staged still; the seed/prompt hooks
        for needed in ("Load Diffusion Model", "Apply Union Depth", "Depth Map",
                       "Staged Image", "Sampler", "Positive Prompt", "Denoise Mask",
                       "Set Denoise Mask", "Differential Diffusion"):
            assert needed in titles, (name, needed)
        # the Q5_K_S control base (the multi-view row's format)
        assert wf["10"]["inputs"]["unet_name"] == config.IMAGE_STUDIO_CN_Q5KS_UNET
        # KI-115 option C: the sampler runs at denoise 1.0 from the masked latent
        # on the DifferentialDiffusion model (the mask carries the light touch)
        by_title = {n.get("_meta", {}).get("title"): (k, n) for k, n in wf.items()}
        sampler = by_title["Sampler"][1]["inputs"]
        assert sampler["denoise"] == 1.0
        assert sampler["latent_image"] == [by_title["Set Denoise Mask"][0], 0]
        assert sampler["model"] == [by_title["Differential Diffusion"][0], 0]
        dd_model = by_title["Differential Diffusion"][1]["inputs"]["model"][0]
        assert wf[dd_model]["class_type"] == ("LoraLoaderModelOnly" if name.endswith("_lora")
                                              else "UnetLoaderGGUF")
    # the LoRA variant splices a LoraLoaderModelOnly the SAME store uses
    lora_wf = _mv_wf("multiview_lora")
    assert any(n.get("class_type") == "LoraLoaderModelOnly" for n in lora_wf.values())


def test_multiview_q4km_unet_swap_validates():
    wf = multiview._q4km_variant(_mv_wf("multiview"))
    assert wf["10"]["inputs"]["unet_name"] == config.IMAGE_STUDIO_CN_Q4KM_UNET
    report = comfy_driver.validate_workflow(wf, strict_models=True)
    assert report.unknown_models == []


# -- run_multiview module orchestration (mock) ------------------


def _fake_maps(tmp_path, width=512, height=384):
    still = _room_image(width, height)
    source = tmp_path / "source.png"
    still.save(source)
    depth = _depth_png_2d(tmp_path, width, height)
    return structure.StructureMaps(
        upload_key="k", cache_key="c", source_path=source, line_path=depth,
        depth_path=depth, working_width=width, working_height=height,
        orientation="landscape", line_preprocessor="mlsd",
        line_preprocessor_node="M-LSDPreprocessor",
        depth_preprocessor_node="DepthAnythingV2Preprocessor", mode="mock",
    )


def test_run_multiview_produces_distinct_seed_locked_angles(tmp_path):
    maps = _fake_maps(tmp_path)
    opts = multiview.plan(style="modern", angle_count=3, seed=777)
    res = multiview.run_multiview(options=opts, maps=maps, save_dir=tmp_path)
    assert len(res.images) == 3
    assert len(res.warped_depths) == 3
    assert res.base_used == "Q5_K_S"
    assert res.est_peak_vram_gb < config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB
    # the SAME seed is locked across every angle (the consistency guarantee)
    assert res.options.seed == 777
    # the angle stills are DISTINCT viewpoints (not the same frame N times)
    assert len({im.data for im in res.images}) == 3


def test_run_multiview_renders_from_the_warped_still_with_the_mask(tmp_path, monkeypatch):
    # KI-115: the real path uploaded the UNWARPED still, so every angle came back
    # where it was. It must start from the warped, filled still with the mask, at
    # sampler denoise 1.0 -- and the mock must return that same start image.
    calls = []
    real_run = comfy_driver.run_workflow

    def spy(workflow, params, **kwargs):
        calls.append((params, dict(kwargs.get("input_images") or {})))
        return real_run(workflow, params, **kwargs)

    monkeypatch.setattr(multiview.comfy_driver, "run_workflow", spy)
    maps = _fake_maps(tmp_path)
    opts = multiview.plan(style="modern", angle_count=3, seed=5)
    res = multiview.run_multiview(options=opts, maps=maps, save_dir=tmp_path)
    assert len(calls) == 3
    for i, (params, images) in enumerate(calls):
        assert params["title:Sampler"]["denoise"] == 1.0
        assert Path(images["title:Staged Image"]).name == f"angle_{i:02d}_start.png"
        assert Path(images["title:Staged Image"]) != maps.source_path
        assert Path(images["title:Denoise Mask"]).name == f"angle_{i:02d}_mask.png"
        assert Path(images["title:Depth Map"]).name == f"angle_{i:02d}_depth.png"
        assert res.images[i].data == Path(images["title:Staged Image"]).read_bytes()
    assert all("uncovered_pct" in p for p in res.passes)


def test_run_multiview_q4km_fallback_downgrades_the_rest(tmp_path, monkeypatch):
    # Force the mock ComfyUI to OOM below the working size so the first angle
    # downgrades; the rest then stay on Q4_K_M.
    monkeypatch.setattr(config, "IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX", 256)
    maps = _fake_maps(tmp_path)
    opts = multiview.plan(style="modern", angle_count=3, seed=1)
    res = multiview.run_multiview(options=opts, maps=maps, save_dir=tmp_path)
    assert res.base_used == "Q4_K_M"
    assert all(p["base"] == "Q4_K_M" for p in res.passes)


# -- HTTP: /multiview -------------------------------------------------------


def test_multiview_round_trips_three_consistent_angles(staging_env):
    job = _mv(angles=3, style="modern", room="living_room", palette="neutral", seed=4242)
    assert job["status"] == "complete"
    assert job["mode"] == "staging_multiview"
    assert len(job["images"]) == 3, "3 extra angles per room"
    # only the shared control base is resident at the end (structure preprocessors
    # swapped out); the base stays warm for another op.
    assert _loaded() == [MULTIVIEW_KEY]
    meta = job["meta"]
    assert meta["base"] == "Q5_K_S"
    # the SAME seed is locked across every angle -> they read as the same room
    assert meta["seed"] == 4242 and meta["seed_locked"] is True
    assert meta["multiview"]["style"] == "modern"
    assert len(meta["angles"]) == 3 and len({a["key"] for a in meta["angles"]}) == 3
    # every angle move stays within the documented plausible range
    rng = meta["plausible_range"]
    for a in meta["angles"]:
        assert abs(a["pan"]) <= rng["max_pan"] and abs(a["zoom"]) <= rng["max_zoom"]
    # the honest limit rides the job meta + the peak fits
    assert "3D walkthrough" in meta["honest_limit"]
    assert 0 < meta["est_peak_vram_gb"] < config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB
    # the angle stills are distinct viewpoints
    assert len({im["data_url"] for im in job["images"]}) == 3


def test_multiview_reuses_structure_cache_and_keeps_base_resident(staging_env, monkeypatch):
    # An angle that uncovers nothing is made from the photo's own maps (KI-258).
    monkeypatch.setattr(config, "IMAGE_STUDIO_MULTIVIEW_ANGLES", (STEP_IN,))
    image = _staged_png()
    first = _mv(image=image, seed=1)
    assert first["meta"]["from_cache"] is False
    assert _loaded() == [MULTIVIEW_KEY]
    # a second multi-view on the same still reuses the depth maps (no re-preprocess)
    # and keeps the control base resident (no reload).
    second = _mv(image=image, seed=2)
    assert second["meta"]["from_cache"] is True
    assert _loaded() == [MULTIVIEW_KEY]


# -- The wider picture the angles are cut from (KI-258) ---------------------

STEP_IN = next(a for a in config.IMAGE_STUDIO_MULTIVIEW_ANGLES if a["key"] == "step_in")
WIDEN_KEY = config.IMAGE_STUDIO_MULTIVIEW_WIDEN_KEY


@pytest.fixture
def engine_calls(monkeypatch):
    """Each recipe run of a job with the model resident for it, and the pictures it got."""
    calls, real_run = [], comfy_driver.run_workflow

    def spy(workflow, params, **kwargs):
        calls.append((kwargs.get("workflow_name"), _loaded(), dict(kwargs.get("input_images") or {}), params))
        return real_run(workflow, params, **kwargs)

    monkeypatch.setattr(comfy_driver, "run_workflow", spy)
    return calls


def test_only_the_sides_the_angles_uncover_are_widened():
    angles = {a.key: a for a in multiview.plan_angles(6)}
    three = multiview.pads_for(multiview.plan_angles(3), (1024, 768))
    assert three == (160, 32, 160, 32)  # a turn also looks a little past the top and the bottom
    left, top, right, bottom = multiview.pads_for([angles["pan_left"]], (1024, 768))
    assert left == 160 and right == 0
    assert multiview.pads_for([angles["high"]], (1024, 768)) == (0, 48, 0, 0)
    assert multiview.pads_for([angles["step_in"]], (1024, 768)) == multiview.NO_PADS
    # as far as every angle looks, never less, and in steps of 16
    for size in ((1024, 768), (768, 1024), (1024, 1024), (512, 384)):
        pads = multiview.pads_for(multiview.plan_angles(6), size)
        assert all(p % 16 == 0 for p in pads)
        from PIL import Image

        wide = Image.new("L", (size[0] + pads[0] + pads[2], size[1] + pads[1] + pads[3]))
        for angle in angles.values():
            warped, valid = multiview.warp_full_frame(wide, angle, pads=pads)
            assert warped.size == size and valid.all(), (size, angle.key)


def test_the_still_is_painted_wider_once_and_every_angle_is_cut_from_it(staging_env, engine_calls):
    import numpy as np
    from PIL import Image

    job = _mv(angles=4, style="modern", palette="warm", seed=4242)
    assert job["status"] == "complete", job["error"]
    assert len(job["images"]) == 4
    names = [name for name, *_ in engine_calls]
    assert names == ["multiview_widen"] + [f"multiview_angle_{i:02d}" for i in range(4)]
    # one model at a time: Fill, then (after the preprocessors) the control base
    assert [loaded for _, loaded, *_ in engine_calls] == [[WIDEN_KEY]] + 4 * [[MULTIVIEW_KEY]]
    assert _loaded() == [MULTIVIEW_KEY]

    _, _, images, params = engine_calls[0]
    assert params["title:Sampler"]["seed"] == 4242
    width, height = params["title:Resize Input"]["width"], params["title:Resize Input"]["height"]
    prompt = params["title:Positive Prompt"]["text"].lower()
    assert "wider view" in prompt and "modern" in prompt and "warm" in prompt
    mask = np.asarray(Image.open(images["title:Mask Image"]).convert("L"))
    assert mask.shape == (height, width) and width > height > 600
    assert mask[:, 0].min() == 255 and mask[height // 2, width // 2] == 0

    meta = job["meta"]
    assert meta["widened"] is True and meta["widened_base"] == "Q5_K_S"
    assert meta["from_cache"] is False
    light = round(255 * multiview.denoise_mask_value(config.IMAGE_STUDIO_MULTIVIEW_DENOISE))
    for _, _, images, _ in engine_calls[1:]:
        # the light touch all over: no angle paints a strip of its own any more
        angle_mask = np.asarray(Image.open(images["title:Denoise Mask"]).convert("L"))
        assert abs(int(angle_mask.max()) - light) <= 1 and angle_mask.min() == angle_mask.max()
    assert all(p["widened"] for p in meta["passes"])
    assert meta["passes"][0]["uncovered_pct"] > 10  # what the photo itself doesn't show


def _green_painter(monkeypatch):
    """A Fill that paints everything green, as the real engine's answer."""
    import io as _io

    from PIL import Image

    def paint(_workflow, params, **_kwargs):
        size = (params["title:Resize Input"]["width"], params["title:Resize Input"]["height"])
        buffer = _io.BytesIO()
        Image.new("RGB", size, (0, 200, 0)).save(buffer, format="PNG")
        return [comfy_driver.ComfyImage(filename="wide.png", data=buffer.getvalue())]

    monkeypatch.setattr(comfy_driver, "run_workflow", paint)
    monkeypatch.setattr(config, "component_mode", lambda name: "real")


def test_all_angles_show_the_same_invented_part_and_the_photo_stays(tmp_path, monkeypatch):
    import numpy as np
    from PIL import Image

    still = Image.new("RGB", (512, 384), (180, 60, 60))
    angles = multiview.plan_angles(4)
    pads = multiview.pads_for(angles, still.size)
    _green_painter(monkeypatch)
    path, base = multiview.widen_still(still, pads, save_dir=tmp_path,
                                       options=multiview.plan(style="modern", angle_count=4, seed=3))
    assert base == "Q5_K_S"
    wide = np.asarray(Image.open(path).convert("RGB")).astype(int)
    left, top, right, bottom = pads
    inner = wide[top + 12:top + 384 - 12, left + 12:left + 512 - 12]
    assert (inner == (180, 60, 60)).all()                       # the photo, pixel for pixel
    assert (wide[:, :left] == (0, 200, 0)).all()                # what Fill painted
    edge = wide[top + 200, left:left + 8]
    assert (np.diff(edge[:, 0]) >= 0).all() and 0 < edge[3, 0] < 180  # and no hard edge between

    # A depth map comes back in a size of its own (the preprocessor's short edge).
    Image.new("L", (wide.shape[1] * 2, wide.shape[0] * 2), 90).save(tmp_path / "d.png")
    source = multiview.wide_still(path, tmp_path / "d.png", pads)
    assert Image.open(source.depth_path).size == (wide.shape[1], wide.shape[0])
    assert (source.working_width, source.working_height) == still.size
    for i, angle in enumerate(angles):
        inputs = multiview.warp_angle_inputs(source.source_path, source.depth_path, angle, denoise=0.45,
                                             save_dir=tmp_path, index=i, pads=pads)
        start = np.asarray(Image.open(inputs.start_path).convert("RGB")).astype(int)
        side = {"pan_left": start[190, 2], "pan_right": start[190, -3], "step_back": start[190, 2]}
        if angle.key in side:
            assert side[angle.key][1] > 150 and side[angle.key][0] < 60, angle.key
        else:
            assert (start[:, :, 1] < 100).all()  # a step closer shows the photo alone
        assert Image.open(inputs.depth_path).size == still.size


def test_the_depth_map_is_read_from_the_wider_picture(staging_env, monkeypatch, tmp_path):
    seen = []
    real = structure.depth_map_of
    monkeypatch.setattr(structure, "depth_map_of",
                        lambda path, out: (seen.append((path.name, _loaded())), real(path, out))[1])
    assert _mv(seed=1)["meta"]["widened"] is True
    assert seen == [("wide.png", [STRUCTURE_KEY])]


def test_the_wider_picture_stays_for_the_next_set(staging_env, engine_calls, monkeypatch):
    """KI-263: the same still, seed and margins need no Fill; anything else that the
    wider picture is made from does."""
    depths, real = [], structure.depth_map_of
    monkeypatch.setattr(structure, "depth_map_of", lambda *a: (depths.append(1), real(*a))[1])
    image = _staged_png(1024, 768)

    def painted(**kwargs):
        engine_calls.clear()
        job = _mv(**{"image": image, "angles": 3, "seed": 5, "style": "modern", **kwargs})
        assert job["status"] == "complete", job["error"]
        assert job["meta"]["widened"] is True and job["meta"]["widened_base"] == "Q5_K_S"
        wider = [name for name, *_ in engine_calls].count("multiview_widen")
        assert job["meta"]["from_cache"] is not bool(wider)
        return wider, [im["data_url"] for im in job["images"]]

    first = painted()
    assert first[0] == 1 and len(depths) == 1
    again = painted()
    assert again[0] == 0 and len(depths) == 1
    assert [loaded for _, loaded, *_ in engine_calls] == 3 * [[MULTIVIEW_KEY]]  # Fill never came in
    assert again[1] == first[1]                       # cut from the same picture
    assert painted(seed=6)[0] == 1                    # another seed paints something else there
    assert painted(style="luxury")[0] == 1            # the style is in Fill's words
    assert painted(angles=6)[0] == 1                  # six angles look further up and down
    assert painted(image=_staged_png(768, 1024))[0] == 1
    assert painted()[0] == 0                          # the first one is still there
    for kept in (session.get_store().temp_dir("image_studio") / "multiview").rglob("wide.png"):
        kept.unlink()
    assert painted()[0] == 1                          # its file is gone: painted again


def test_a_failed_wider_picture_is_tried_again_next_time(staging_env, engine_calls, monkeypatch):
    image, real = _staged_png(), structure.depth_map_of

    def no_depth(*_a):
        raise comfy_driver.ComfyExecutionError("boom")

    monkeypatch.setattr(structure, "depth_map_of", no_depth)
    assert _mv(image=image, seed=5)["meta"]["widened"] is False
    monkeypatch.setattr(structure, "depth_map_of", real)
    engine_calls.clear()
    assert _mv(image=image, seed=5)["meta"]["widened"] is True
    assert engine_calls[0][0] == "multiview_widen"


def test_a_step_closer_is_not_widened(staging_env, engine_calls, monkeypatch):
    monkeypatch.setattr(config, "IMAGE_STUDIO_MULTIVIEW_ANGLES", (STEP_IN,))
    job = _mv(angles=1, seed=1)
    assert job["status"] == "complete"
    assert [name for name, *_ in engine_calls] == ["multiview_angle_00"]
    assert "widened" not in job["meta"]


@pytest.mark.parametrize("error", [
    comfy_driver.ComfyExecutionError("boom"), comfy_driver.ComfyOutOfMemoryError("CUDA out of memory"),
    comfy_driver.ComfyWorkflowError("flux1-fill-dev-Q5_K_S.gguf is missing"), RuntimeError("boom"),
], ids=["engine", "memory", "no_model", "other"])
def test_when_widening_fails_the_angles_are_made_as_before(staging_env, monkeypatch, error):
    import numpy as np
    from PIL import Image

    masks, real_run = [], comfy_driver.run_workflow

    def no_fill(workflow, params, **kwargs):
        if kwargs.get("workflow_name") == "multiview_widen":
            raise error
        masks.append(np.asarray(Image.open(kwargs["input_images"]["title:Denoise Mask"]).convert("L")))
        return real_run(workflow, params, **kwargs)

    monkeypatch.setattr(comfy_driver, "run_workflow", no_fill)
    job = _mv(angles=3, seed=7)
    assert job["status"] == "complete", job["error"]
    assert len({im["data_url"] for im in job["images"]}) == 3
    assert job["meta"]["widened"] is False
    assert masks[0][:, 0].min() == 255 and masks[1][:, -1].min() == 255  # each fills its own strip
    assert not any(p["widened"] for p in job["meta"]["passes"])


def test_widening_uses_the_smaller_model_when_memory_runs_out(staging_env, monkeypatch):
    unets, real_run = [], comfy_driver.run_workflow

    def once(workflow, params, **kwargs):
        if kwargs.get("workflow_name") == "multiview_widen":
            unets.append(workflow["10"]["inputs"]["unet_name"])
            if len(unets) == 1:
                raise comfy_driver.ComfyOutOfMemoryError("CUDA out of memory")
        return real_run(workflow, params, **kwargs)

    monkeypatch.setattr(comfy_driver, "run_workflow", once)
    meta = _mv(angles=3, seed=7)["meta"]
    assert unets == [config.IMAGE_STUDIO_PLACE_Q5KS_UNET, config.IMAGE_STUDIO_PLACE_Q4KM_UNET]
    assert meta["widened"] is True and meta["widened_base"] == "Q4_K_M"
    assert meta["base"] == "Q5_K_S"  # the angles start on their own usual model


def test_widening_can_be_switched_off_to_compare(staging_env, engine_calls, monkeypatch):
    monkeypatch.setattr(config, "IMAGE_STUDIO_MULTIVIEW_WIDEN", False)
    _mv(angles=3, seed=7)
    assert [name for name, *_ in engine_calls] == [f"multiview_angle_{i:02d}" for i in range(3)]


def test_multiview_seed_is_fresh_unless_pinned(staging_env):
    image = _staged_png()
    a = _mv(image=image)
    b = _mv(image=image)
    assert a["meta"]["seed"] != b["meta"]["seed"]  # fresh batch-locked seed each run
    c = _mv(image=image, seed=99)
    assert c["meta"]["seed"] == 99


def test_multiview_default_angle_count(staging_env):
    job = _mv()  # no count -> the configured default (3)
    assert len(job["images"]) == config.IMAGE_STUDIO_MULTIVIEW_DEFAULT_ANGLES


def test_several_angles_share_one_progress_bar(tmp_path):
    """KI-228: the bar ran to 100 % and started again for each angle."""
    seen = []
    res = multiview.run_multiview(
        options=multiview.plan(style="modern", angle_count=3), maps=_fake_maps(tmp_path), save_dir=tmp_path,
        on_progress=lambda e: seen.append((e.value, e.max)) if e.type == "progress" else None)
    steps = config.COMFY_MOCK_STEPS
    assert len(res.images) == 3
    assert seen == [(i, 3 * steps) for i in range(1, 3 * steps + 1)]


@pytest.mark.parametrize("path, body", [
    ("furnish", {"style": "modern"}), ("restyle", {"style": "modern"}), ("exterior", {"style": "modern"}),
    ("multiview", {"angle_count": 3}), ("place_furniture", {"object_label": "armchair"}),
    ("lookaround", {"stage": "furnish", "style": "modern"}),
])
@pytest.mark.parametrize("out_of_memory", [False, True], ids=["", "second_try"])
def test_the_staging_bar_never_goes_back(staging_env, trail, monkeypatch, path, body, out_of_memory):
    """KI-247: reading the room filled the bar to 10 %, then the drawing began at 4 %."""
    monkeypatch.setattr(config, "COMFY_MOCK_STEPS", 28)  # one step is less than the 10 %
    body = {"image": _room_png(), **body}
    if path == "place_furniture":
        body.update(mask=_mask_png(), furniture=_furniture_png())
    if out_of_memory:
        real_run, broke = comfy_driver.run_workflow, []

        def runs_out_once(*args, **kwargs):
            images = real_run(*args, **kwargs)
            if not broke and any(" step " in phase for _, phase in trail):
                broke.append(True)  # at the end of the first picture, on the bigger model
                raise comfy_driver.ComfyOutOfMemoryError("CUDA out of memory")
            return images

        monkeypatch.setattr(comfy_driver, "run_workflow", runs_out_once)
    resp = client.post(f"/api/image_studio/staging/{path}", json=body)
    assert resp.status_code == 200, resp.text
    job = _poll(resp.json()["id"], timeout=30)
    assert job["status"] == "complete", job["error"]
    bars = [bar for bar, _ in trail]
    assert bars == sorted(bars), trail
    assert sum("step 1/" in phase for _, phase in trail) >= (2 if out_of_memory else 1)


def test_multiview_rejects_bad_selection_with_422(staging_env):
    resp = client.post("/api/image_studio/staging/multiview",
                       json={"image": _staged_png(), "style": "on-the-moon"})
    assert resp.status_code == 422
    assert _loaded() == []


def test_multiview_returns_503_when_the_base_fails_to_load(staging_env, monkeypatch):
    manager = model_manager.get_manager()

    def boom(*_a, **_k):
        raise comfy_driver.ComfyFilesMissingError("ComfyUI portable missing")

    monkeypatch.setattr(manager, "acquire", boom)
    resp = client.post("/api/image_studio/staging/multiview", json={"image": _staged_png()})
    assert resp.status_code == 503
    assert "ComfyUI portable missing" in resp.json()["detail"]
    assert _loaded() == []


def test_leaving_the_product_unloads_the_multiview_base(staging_env):
    _mv()
    assert _loaded() == [MULTIVIEW_KEY]
    client.post("/api/session/wipe", json={"product_id": "image_studio"})
    assert _loaded() == []


# -- /presets carries the multi-view pickers + honest limit -----------------


def test_presets_expose_multiview_and_honest_limit(staging_env):
    body = client.get("/api/image_studio/staging/presets").json()
    mv = body["multiview"]
    assert len(mv["angles"]) >= 3
    assert mv["default_angles"] == config.IMAGE_STUDIO_MULTIVIEW_DEFAULT_ANGLES
    assert mv["max_angles"] == config.IMAGE_STUDIO_MULTIVIEW_MAX_ANGLES
    # the DOCUMENTED plausible range is surfaced (the honest limit made concrete)
    assert mv["plausible_range"]["max_pan"] == config.IMAGE_STUDIO_MULTIVIEW_MAX_PAN
    # the verbatim-close honest-limit copy (one server-side source of truth)
    assert mv["honest_limit"] == config.IMAGE_STUDIO_MULTIVIEW_HONEST_LIMIT
    assert "consistent stills" in mv["honest_limit"]
    assert "not a 3D walkthrough" in mv["honest_limit"]


# ===========================================================================
# Refine + upscale finishing loop (Task 3.5)
# ===========================================================================
# `01_PROJECT_DESIGN.md` §4.4's staging journey ("refine -> upscale -> export").
# (1) "Touch up" -- the Task-2.4 mask-brush inpaint reopened on the CURRENT
# staged/placed result, but on the Fill GGUF Q5_K_S base (SHARED MODEL_TABLE row
# with Place My Furniture) instead of Task 2.4's fp8 base, staying in the
# control-heavy format; a single plain pass, no ControlNet/IP-Adapter. (2)
# "Upscale" -- Task 2.4's Real-ESRGAN recipe composed verbatim, base-independent
# (the Flux base is unloaded FIRST). (3) The results-chain + undo stack are
# frontend-only (frontend/js/image_studio.js) -- nothing to unit-test here beyond
# the HTTP contract each finishing step returns, which the frontend chains.

from backend.products.image_studio.virtual_staging import finishing  # noqa: E402

TOUCHUP_KEY = config.IMAGE_STUDIO_TOUCHUP_KEY
UPSCALE_KEY = config.IMAGE_STUDIO_EDIT_UPSCALE_KEY


def _result_size(job: dict, index: int = 0) -> tuple:
    raw = base64.b64decode(job["images"][index]["data_url"].split(",", 1)[1])
    with Image.open(io.BytesIO(raw)) as opened:
        return opened.size


def _touch_up(**body) -> dict:
    body.setdefault("image", _room_png())
    body.setdefault("mask", _mask_png())
    resp = client.post("/api/image_studio/staging/touch_up", json=body)
    assert resp.status_code == 200, resp.text
    return _poll(resp.json()["id"], timeout=15.0)


def _staging_upscale(**body) -> dict:
    body.setdefault("image", _room_png())
    body.setdefault("scale", 2)
    resp = client.post("/api/image_studio/staging/upscale", json=body)
    assert resp.status_code == 200, resp.text
    return _poll(resp.json()["id"], timeout=15.0)


# --- the module contract: working size / VRAM estimate / the recipe --------


def test_touchup_working_size_matches_the_fill_family_budget():
    # Same budget + /16 alignment as Task 2.4's inpaint (image_studio.service.
    # _edit_working_size) -- touch-up only changes the BASE format, not the size.
    edge = config.IMAGE_STUDIO_EDIT_FILL_MAX_EDGE
    w, h = finishing.working_size((1600, 1000))
    assert max(w, h) <= edge
    assert w % 16 == 0 and h % 16 == 0
    # A degenerate (0,0) input still returns a valid square working size.
    dw, dh = finishing.working_size((0, 0))
    assert dw == dh == (edge // 16) * 16


def test_touchup_vram_estimate_reuses_place_furniture_figures():
    # No ControlNet/IP-Adapter stack here -- base-only IS the true peak, and it
    # reuses Place My Furniture's per-quant Fill-base estimates verbatim (the
    # SAME weights file).
    assert finishing.base_vram_gb("Q5_K_S") == config.IMAGE_STUDIO_PLACE_Q5KS_BASE_VRAM_GB
    assert finishing.base_vram_gb("Q4_K_M") == config.IMAGE_STUDIO_PLACE_Q4KM_BASE_VRAM_GB
    assert finishing.base_vram_gb("Q4_K_M") < finishing.base_vram_gb("Q5_K_S")
    assert finishing.base_vram_gb("Q5_K_S") < config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB


def test_touchup_recipe_is_a_plain_fill_q5ks_pass_no_controlnet_or_ipadapter():
    wf = comfy_driver.load_workflow(finishing.WORKFLOWS_DIR / f"{config.IMAGE_STUDIO_TOUCHUP_WORKFLOW}.json")
    comfy_driver.validate_workflow(wf, strict_models=True)
    # Runs on the FILL Q5_K_S base (shared with Place My Furniture).
    files = {r.filename for r in comfy_driver.collect_model_references(wf)}
    assert config.IMAGE_STUDIO_PLACE_Q5KS_UNET in files
    # A PLAIN inpaint -- no depth ControlNet, no IP-Adapter (unlike place_furniture).
    types = {n.get("class_type") for n in wf.values()}
    assert "InpaintModelConditioning" in types
    assert "ControlNetApplyAdvanced" not in types
    assert "ApplyFluxIPAdapter" not in types
    # The service's injection targets all resolve.
    for sel in ("title:Positive Prompt", "title:Negative Prompt", "title:Flux Guidance",
                "title:Resize Input", "title:Resize Mask", "title:Sampler",
                "title:Load Fill Model", "title:Input Image", "title:Mask Image"):
        comfy_driver.resolve_node(wf, sel)


def test_touchup_recipe_q4km_unet_swap_validates():
    wf = comfy_driver.load_workflow(finishing.WORKFLOWS_DIR / f"{config.IMAGE_STUDIO_TOUCHUP_WORKFLOW}.json")
    swapped = comfy_driver.inject_params(
        wf, {"title:Load Fill Model": {"unet_name": config.IMAGE_STUDIO_PLACE_Q4KM_UNET}}
    )
    comfy_driver.validate_workflow(swapped, strict_models=True)


def test_touchup_key_is_the_shared_fill_q5ks_model_table_row():
    # touch-up reuses the SAME MODEL_TABLE row as Place My Furniture -- no new
    # row, no new manifest entries needed.
    assert TOUCHUP_KEY == config.IMAGE_STUDIO_PLACE_KEY
    assert config.MODEL_TABLE[TOUCHUP_KEY].files == ("flux1-fill-dev-Q5_K_S.gguf",)


# --- the HTTP surface: touch-up -- the pollable job -------------------------


def test_touch_up_round_trips_on_the_shared_fill_q5ks_base(staging_env):
    job = _touch_up(prompt="a plain wall, no lamp")
    assert job["status"] == "complete"
    assert job["mode"] == "staging_touch_up"
    assert len(job["images"]) == 1
    assert _loaded() == [TOUCHUP_KEY]
    meta = job["meta"]
    assert meta["base"] == "Q5_K_S"
    assert meta["prompt"] == "a plain wall, no lamp"
    assert meta["model_keys"] == [TOUCHUP_KEY]
    assert 0 < meta["est_peak_vram_gb"] < config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB
    assert meta["est_peak_vram_gb"] == config.IMAGE_STUDIO_PLACE_Q5KS_BASE_VRAM_GB


def test_touch_up_prompt_is_optional_for_a_context_aware_fill(staging_env):
    job = _touch_up(prompt="")
    assert job["status"] == "complete"
    # Mirrors Task 2.4's inpaint convention: a blank prompt is recorded as None.
    assert job["meta"]["prompt"] is None


def test_touch_up_requires_a_painted_mask(staging_env):
    # An EMPTY mask and an OMITTED mask both hit the SAME clear 422 (mask is
    # Optional[str], mirroring Task 2.4's InpaintRequest -- an omitted field
    # must not fall through to FastAPI's generic "field required" error).
    resp = client.post("/api/image_studio/staging/touch_up",
                       json={"image": _room_png(), "mask": "", "prompt": "x"})
    assert resp.status_code == 422
    assert "painted mask is required" in resp.json()["detail"]
    resp2 = client.post("/api/image_studio/staging/touch_up", json={"image": _room_png()})
    assert resp2.status_code == 422
    assert "painted mask is required" in resp2.json()["detail"]
    assert _loaded() == []


def test_touch_up_rejects_undecodable_inputs(staging_env):
    good = {"image": _room_png(), "mask": _mask_png()}
    assert client.post("/api/image_studio/staging/touch_up",
                       json={**good, "image": "data:image/png;base64,####"}).status_code == 422
    assert client.post("/api/image_studio/staging/touch_up",
                       json={**good, "mask": "data:image/png;base64,####"}).status_code == 422


def test_touch_up_shares_the_warm_fill_base_with_place_furniture(staging_env):
    # Place My Furniture and touch-up load the literal SAME MODEL_TABLE row
    # ('image_place') -- running one after the other must NOT reload the base.
    place_job = _place(object="sofa")
    assert place_job["status"] == "complete"
    assert _loaded() == [config.IMAGE_STUDIO_PLACE_KEY]
    manager = model_manager.get_manager()
    manager._comfy.calls.clear()  # window the touch-up call for the "no reload" proof
    touchup_job = _touch_up(image=place_job["images"][0]["data_url"])
    assert touchup_job["status"] == "complete"
    assert _loaded() == [TOUCHUP_KEY]
    loads = [c for c in manager._comfy.calls if c[0] == "load"]
    assert loads == [], f"touch-up reloaded the Fill base unnecessarily: {loads}"


def test_touch_up_q4km_oom_fallback_recovers(staging_env, monkeypatch):
    # Force the mock ComfyUI to OOM on the Q5_K_S primary (lower the OOM edge
    # below the working size) so the Q5_K_S->Q4_K_M fallback runs for real.
    monkeypatch.setattr(config, "IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX", 256)
    job = _touch_up()
    assert job["status"] == "complete"
    meta = job["meta"]
    assert meta["base"] == "Q4_K_M" and meta["downgraded"] is True
    assert meta["est_peak_vram_gb"] == config.IMAGE_STUDIO_PLACE_Q4KM_BASE_VRAM_GB
    assert meta["est_peak_vram_gb"] < config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB


def test_touch_up_returns_503_when_the_base_fails_to_load(staging_env, monkeypatch):
    manager = model_manager.get_manager()

    def boom(*_a, **_k):
        raise comfy_driver.ComfyFilesMissingError("ComfyUI portable missing")

    monkeypatch.setattr(manager, "acquire", boom)
    resp = client.post("/api/image_studio/staging/touch_up",
                       json={"image": _room_png(), "mask": _mask_png()})
    assert resp.status_code == 503
    assert _loaded() == []


def test_leaving_the_product_unloads_the_touch_up_base(staging_env):
    _touch_up()
    assert _loaded() == [TOUCHUP_KEY]
    client.post("/api/session/wipe", json={"product_id": "image_studio"})
    assert _loaded() == []


# --- the HTTP surface: upscale -- Task 2.4's recipe, composed verbatim -----


def test_staging_upscale_scales_the_output_dimensions(staging_env):
    job = _staging_upscale(image=_room_png(200, 100), scale=4)
    assert _result_size(job) == (800, 400)


def test_staging_upscale_mode_and_meta_are_staging_scoped(staging_env):
    job = _staging_upscale(scale=2)
    assert job["status"] == "complete"
    assert job["mode"] == "staging_upscale"
    meta = job["meta"]
    assert meta["sub_mode"] == "upscale"
    assert meta["scale"] == 2
    assert meta["base_independent"] is True
    assert meta["model_keys"] == [UPSCALE_KEY]


def test_staging_upscale_unloads_a_warm_flux_control_base_first(staging_env):
    # Prime a staging base (as if the user had just staged a room), so the "Flux
    # unloaded first" claim is meaningful, not just "never loaded". furnish
    # leaves the Fill base resident, exterior the dev control base.
    _stage("exterior")
    assert _loaded() == [config.IMAGE_STUDIO_STAGING_KEY]

    job = _staging_upscale()
    assert job["status"] == "complete"
    # Real-ESRGAN ONLY -- the control base is gone, never co-resident with it.
    assert _loaded() == [UPSCALE_KEY]
    _stage("furnish")
    assert _loaded() == [config.IMAGE_STUDIO_PLACE_KEY]
    assert _staging_upscale()["status"] == "complete"
    assert _loaded() == [UPSCALE_KEY]


def test_staging_upscale_rejects_an_unsupported_factor(staging_env):
    resp = client.post("/api/image_studio/staging/upscale", json={"image": _room_png(), "scale": 3})
    assert resp.status_code == 422
    assert _loaded() == []


def test_leaving_the_product_unloads_the_staging_upscale_tool(staging_env):
    _staging_upscale()
    assert _loaded() == [UPSCALE_KEY]
    client.post("/api/session/wipe", json={"product_id": "image_studio"})
    assert _loaded() == []


# --- end-to-end: the finishing loop chains on a staged result ---------------


def test_finishing_loop_chains_touch_up_then_upscale_on_a_staged_result(staging_env):
    # The Task-3.5 "Done when": brush-fix and upscale work on STAGED outputs,
    # composed one after another exactly as the frontend's undo-stack chain
    # would submit them (each step's input is the PRIOR step's output).
    staged_job = _stage("furnish")
    assert staged_job["status"] == "complete"
    staged_size = _result_size(staged_job)

    touched_up = _touch_up(image=staged_job["images"][0]["data_url"])
    assert touched_up["status"] == "complete"
    assert touched_up["meta"]["base"] in ("Q5_K_S", "Q4_K_M")
    # Touch-up's working size (IMAGE_STUDIO_EDIT_FILL_MAX_EDGE) and staging's
    # (IMAGE_STUDIO_STRUCTURE_WORKING_EDGE) are independently configured but
    # share the same 1024 default, so the plain touch-up pass doesn't resize
    # here -- same canvas as the staged input.
    assert _result_size(touched_up) == staged_size

    upscaled = _staging_upscale(image=touched_up["images"][0]["data_url"], scale=2)
    assert upscaled["status"] == "complete"
    assert upscaled["meta"]["base_independent"] is True
    w, h = staged_size
    assert _result_size(upscaled) == (w * 2, h * 2)
    # The finishing loop never left the Flux control/Fill base resident once
    # Real-ESRGAN (base-independent) ran -- consistent with "Flux unloaded first".
    assert _loaded() == [UPSCALE_KEY]


def test_the_docs_do_not_promise_a_disclosure_export():
    """KI-047: the owner dropped Task 3.6, and no route exports a disclosure."""
    from backend.main import app as whole_app
    from backend.products.image_studio.virtual_staging import service as staging

    assert "There is no AB-723 disclosure" in " ".join(staging.__doc__.split())
    assert not [path for path in whole_app.openapi()["paths"] if "disclosure" in path]
