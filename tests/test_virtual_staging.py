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

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend import comfy_driver, config, idle_policy, model_manager, resource_monitor, session
from backend.main import app
from backend.products.image_studio import jobs
from backend.products.image_studio.virtual_staging import staging, structure

client = TestClient(app)

STRUCTURE_KEY = config.IMAGE_STUDIO_STRUCTURE_KEY
STAGING_KEY = config.IMAGE_STUDIO_STAGING_KEY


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
    yield
    manager.release_all()
    policy.clear()
    store.wipe_all()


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
    assert set(staging.exterior_aspects()) == {"lawn", "facade", "sky"}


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


def test_sampler_params_map_per_mode():
    # furnish: denoise fixed 1.0 (empty latent), creativity loosens guidance.
    d0, g0 = staging.sampler_params("furnish", 0.0)
    d1, g1 = staging.sampler_params("furnish", 1.0)
    assert d0 == 1.0 and d1 == 1.0
    assert g1 < g0, "more creativity -> lower guidance for furnish"
    # restyle/exterior: creativity IS the denoise (monotonic), guidance fixed.
    assert staging.sampler_params("restyle", 0.0)[0] < staging.sampler_params("restyle", 1.0)[0]
    assert staging.sampler_params("exterior", 0.0)[0] < staging.sampler_params("exterior", 1.0)[0]


def test_vram_estimate_sequential_fits_stacked_busts():
    # The whole point of the sequential split: the geometry pass fits, but the
    # would-be stacked (both CNs + IP-Adapter) busts the 16GB ceiling.
    limit = config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB
    assert staging.geometry_pass_vram_gb("Q5_K_S") < limit
    assert staging.reference_pass_vram_gb("Q5_K_S") < limit
    assert staging.stacked_vram_gb("Q5_K_S") > limit
    # Q4_K_M is the deep recovery -- comfortably under.
    assert staging.geometry_pass_vram_gb("Q4_K_M") < staging.geometry_pass_vram_gb("Q5_K_S")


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
    assert opt.mode == "furnish" and opt.control_strength >= 0.85 and opt.denoise == 1.0
    assert opt.seed is not None and opt.prompt
    # `latent` is resolved once onto the options (empty for furnish, img2img else).
    assert opt.latent == "empty"
    assert staging.plan(mode="restyle").latent == "img2img"
    assert staging.plan(mode="exterior").latent == "img2img"
    for bad in (dict(mode="nope"), dict(mode="furnish", style="nope"),
                dict(mode="restyle", palette="nope"),
                dict(mode="exterior", exterior_aspects=["moon"])):
        with pytest.raises(staging.StagingError):
            staging.plan(**bad)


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


def test_staging_reference_recipe_is_ipadapter_with_no_controlnet():
    wf = _staging_wf(config.IMAGE_STUDIO_STAGING_REF_WORKFLOW)
    comfy_driver.validate_workflow(wf, strict_models=True)
    types = {n.get("class_type") for n in wf.values()}
    assert "ApplyFluxIPAdapter" in types
    assert "ControlNetApplyAdvanced" not in types  # geometry already locked in pass 1
    files = {r.filename for r in comfy_driver.collect_model_references(wf)}
    assert "flux-ip-adapter.safetensors" in files and "clip_vision_l.safetensors" in files


# --- the HTTP surface: the three endpoints as pollable jobs -----------------


def _stage(mode, **body):
    body.setdefault("image", _room_png())
    resp = client.post(f"/api/image_studio/staging/{mode}", json=body)
    assert resp.status_code == 200, resp.text
    return _poll(resp.json()["id"], timeout=10.0)


def test_furnish_round_trips_and_loads_only_the_control_base(staging_env):
    job = _stage("furnish", style="scandinavian", room="living_room", palette="cool")
    assert job["status"] == "complete"
    assert job["mode"] == "staging_furnish"
    assert len(job["images"]) == 1
    # Only the Q5_K_S control base is resident (never fp8 + the small preprocessors).
    assert _loaded() == [STAGING_KEY]
    meta = job["meta"]
    assert meta["base"] == "Q5_K_S"
    assert meta["sequential_passes"] is False  # no reference -> single geometry pass
    assert meta["passes"][0]["name"] == "geometry_controlnet"
    assert 0 < meta["est_peak_vram_gb"] < config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB
    assert meta["est_stacked_vram_gb"] > config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB
    assert "scandinavian" in meta["staging"]["prompt"].lower()
    assert meta["staging"]["control_strength"] >= 0.85  # biased to fidelity
    # The structure maps were extracted + carried on the meta (geometry-lock check).
    assert meta["structure"]["line_preprocessor"] == "mlsd"


def test_furnish_reuses_structure_cache_and_refine_keeps_base_resident(staging_env):
    image = _room_png()
    first = _stage("furnish", image=image, style="modern")
    assert first["meta"]["from_cache"] is False
    assert _loaded() == [STAGING_KEY]
    # "Refine again": same photo, different style -> the structure maps are REUSED
    # from cache (no re-preprocessing) and the control base STAYS resident (no
    # reload) -- the "iterative refine works without reloads" acceptance item.
    second = _stage("furnish", image=image, style="luxury")
    assert second["status"] == "complete"
    assert second["meta"]["from_cache"] is True
    assert _loaded() == [STAGING_KEY]
    assert "luxury" in second["meta"]["staging"]["prompt"]


def test_restyle_with_reference_runs_sequential_passes(staging_env):
    job = _stage(
        "restyle", style="industrial", reference=_room_png(colour=(120, 110, 100)),
        structure_fidelity=0.9, creativity=0.5,
    )
    assert job["status"] == "complete"
    meta = job["meta"]
    assert meta["sequential_passes"] is True
    assert [p["name"] for p in meta["passes"]] == ["geometry_controlnet", "ipadapter_reference"]
    assert meta["freed_between_passes"] is True  # VRAM freed so the CNs unload before IP-Adapter
    # Sequential peak stays under the ceiling; the stacked alternative would bust it.
    assert meta["est_peak_vram_gb"] < config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB
    assert meta["est_stacked_vram_gb"] > config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB


def test_exterior_stages_with_the_aspect_toggles(staging_env):
    job = _stage("exterior", style="coastal", exterior_aspects=["lawn", "facade"])
    assert job["status"] == "complete" and job["mode"] == "staging_exterior"
    prompt = job["meta"]["staging"]["prompt"]
    assert "coastal home" in prompt and "lawn" in prompt and "facade" in prompt
    assert "sky" not in prompt  # only the toggled aspects


def test_staging_q4km_oom_fallback_downgrades(staging_env, monkeypatch):
    # Force the mock ComfyUI to OOM on the Q5_K_S primary (lower the OOM edge
    # below the ~1024 working size), so the documented Q5_K_S->Q4_K_M fallback
    # runs for real in the sandbox.
    monkeypatch.setattr(config, "IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX", 256)
    job = _stage("furnish", style="modern")
    assert job["status"] == "complete"
    meta = job["meta"]
    assert meta["base"] == "Q4_K_M" and meta["downgraded"] is True
    assert meta["passes"][0]["base"] == "Q4_K_M"
    assert meta["est_peak_vram_gb"] < config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB


def test_reference_pass_stays_on_q4km_once_pass1_downgrades(staging_env, monkeypatch):
    monkeypatch.setattr(config, "IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX", 256)
    job = _stage("restyle", style="luxury", reference=_room_png(colour=(90, 90, 90)))
    assert job["status"] == "complete"
    passes = job["meta"]["passes"]
    assert len(passes) == 2 and all(p["base"] == "Q4_K_M" for p in passes)


def test_staging_presets_endpoint(staging_env):
    body = client.get("/api/image_studio/staging/presets").json()
    assert "modern" in body["styles"] and body["default_style"] == config.IMAGE_STUDIO_STAGING_DEFAULT_STYLE
    assert "living_room" in body["rooms"] and "neutral" in body["palettes"]
    assert set(body["exterior_aspects"]) == {"lawn", "facade", "sky"}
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
    assert _loaded() == [STAGING_KEY]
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
# are Phase-8 ledger rows (DV-141..). The sandbox proves: the cutout, the
# sequential passes, the Q4_K_M fallback, the VRAM accounting, and -- with real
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


def test_place_vram_estimate_sequential_fits_stacked_is_the_13_15gb_case():
    limit = config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB
    # Each sequential pass fits with headroom...
    assert place_furniture.placement_pass_vram_gb("Q5_K_S") < limit
    assert place_furniture.identity_pass_vram_gb("Q5_K_S") < limit
    # ...and the would-be stacked peak is the design's ~13-15GB case (still < 16,
    # but the split is what gives 1024px headroom).
    stacked = place_furniture.stacked_vram_gb("Q5_K_S")
    assert 13.0 <= stacked <= 15.5, stacked
    assert place_furniture.placement_pass_vram_gb("Q5_K_S") < stacked
    # Q4_K_M is the deep recovery -- comfortably lighter.
    assert place_furniture.placement_pass_vram_gb("Q4_K_M") < place_furniture.placement_pass_vram_gb("Q5_K_S")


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


def test_place_recipes_are_the_sequential_split_on_fill_q5ks():
    placement = _place_wf(config.IMAGE_STUDIO_PLACE_PLACEMENT_WORKFLOW)
    identity = _place_wf(config.IMAGE_STUDIO_PLACE_IDENTITY_WORKFLOW)
    comfy_driver.validate_workflow(placement, strict_models=True)
    comfy_driver.validate_workflow(identity, strict_models=True)
    # Both run on the FILL Q5_K_S base (not the dev Q5_K_S).
    for wf in (placement, identity):
        files = {r.filename for r in comfy_driver.collect_model_references(wf)}
        assert config.IMAGE_STUDIO_PLACE_Q5KS_UNET in files
    # Pass 1 = Fill inpaint + depth ControlNet (NO IP-Adapter).
    p_types = {n.get("class_type") for n in placement.values()}
    assert "InpaintModelConditioning" in p_types
    assert "ControlNetApplyAdvanced" in p_types
    assert "ApplyFluxIPAdapter" not in p_types
    # Pass 2 = Fill inpaint + IP-Adapter (NO ControlNet) -- never co-resident.
    i_types = {n.get("class_type") for n in identity.values()}
    assert "InpaintModelConditioning" in i_types
    assert "ApplyFluxIPAdapter" in i_types
    assert "ControlNetApplyAdvanced" not in i_types
    ifiles = {r.filename for r in comfy_driver.collect_model_references(identity)}
    assert "flux-ip-adapter.safetensors" in ifiles and "clip_vision_l.safetensors" in ifiles
    # The service/place_furniture.py injection targets all resolve.
    for sel in ("title:Positive Prompt", "title:Negative Prompt", "title:Flux Guidance",
                "title:Resize Input", "title:Resize Mask", "title:Sampler", "title:Load Fill Model"):
        comfy_driver.resolve_node(placement, sel)
        comfy_driver.resolve_node(identity, sel)
    comfy_driver.resolve_node(placement, "title:Apply Union Depth")
    comfy_driver.resolve_node(placement, "title:Depth Map")
    comfy_driver.resolve_node(identity, "title:IP-Adapter Apply")
    comfy_driver.resolve_node(identity, "title:Furniture Cutout")


def test_place_recipes_q4km_unet_swap_validates():
    for name in (config.IMAGE_STUDIO_PLACE_PLACEMENT_WORKFLOW,
                 config.IMAGE_STUDIO_PLACE_IDENTITY_WORKFLOW):
        wf = _place_wf(name)
        swapped = comfy_driver.inject_params(
            wf, {"title:Load Fill Model": {"unet_name": config.IMAGE_STUDIO_PLACE_Q4KM_UNET}}
        )
        comfy_driver.validate_workflow(swapped, strict_models=True)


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


def test_place_furniture_round_trips_sequential_and_composited(staging_env):
    job = _place(object="brown armchair", placement="floor_wall")
    assert job["status"] == "complete"
    assert job["mode"] == "staging_place_furniture"
    assert len(job["images"]) == 1
    # Only the Fill Q5_K_S control base is resident at the end (the cutout tool +
    # the structure preprocessors were swapped out one at a time).
    assert _loaded() == [PLACE_KEY]
    meta = job["meta"]
    assert meta["base"] == "Q5_K_S"
    # Sequential: placement (depth ControlNet) then identity (IP-Adapter).
    assert meta["sequential_passes"] is True
    assert [p["name"] for p in meta["passes"]] == \
        ["placement_depth_controlnet", "ipadapter_identity"]
    assert meta["freed_between_passes"] is True  # depth CN unloads before IP-Adapter
    assert meta["composited"] is True
    # The sequential peak fits; the would-be stacked is the ~13-15GB case.
    assert 0 < meta["est_peak_vram_gb"] < config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB
    assert 13.0 <= meta["est_stacked_vram_gb"] <= 15.5
    # The placement prompt + the mask size cue are recorded.
    assert "brown armchair standing on the floor against the wall" in meta["place"]["prompt"]
    assert 0 < meta["mask"]["coverage"] < 1
    assert meta["structure"]["line_preprocessor"] == "mlsd"  # depth from the Task-3.1 cache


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


def test_place_furniture_q4km_oom_fallback_downgrades_both_passes(staging_env, monkeypatch):
    # Force the mock ComfyUI to OOM on the Q5_K_S primary (lower the OOM edge below
    # the ~1024 working size) so the Q5_K_S->Q4_K_M fallback runs for real.
    monkeypatch.setattr(config, "IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX", 256)
    job = _place(object="cabinet")
    assert job["status"] == "complete"
    meta = job["meta"]
    assert meta["base"] == "Q4_K_M" and meta["downgraded"] is True
    # Once pass 1 downgrades, pass 2 stays on Q4_K_M.
    assert len(meta["passes"]) == 2 and all(p["base"] == "Q4_K_M" for p in meta["passes"])
    assert meta["est_peak_vram_gb"] < config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB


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
# Multi-view: consistent angles + optional sweep (Task 3.4)
# ===========================================================================
# `01_PROJECT_DESIGN.md` §4.2b row "Multi-view staging" (Flux GGUF Q5_K_S + depth
# ControlNet, seed/style locked; Wan2.2 sweep) + §4.4's HONEST LIMIT. From the
# staged result, generate N alternate viewpoints by warping the depth map to a
# modest camera shift and re-rendering with the seed/style/LoRAs/ControlNet
# LOCKED; plus the optional Wan2.2 camera-sweep clip behind an explicit,
# capability-gated Flux<->Wan load-swap.

from backend.products.image_studio.virtual_staging import multiview  # noqa: E402

MULTIVIEW_KEY = config.IMAGE_STUDIO_MULTIVIEW_KEY
SWEEP_KEY = config.IMAGE_STUDIO_SWEEP_KEY


def _staged_png(width: int = 1280, height: int = 800) -> str:
    """A synthetic STAGED still (a furnished room with 2D structure) -- the input
    the multi-view / sweep endpoints act on."""
    return _room_png(width, height)


def _mv(**body) -> dict:
    if "image" not in body:
        body["image"] = _staged_png()
    resp = client.post("/api/image_studio/staging/multiview", json=body)
    assert resp.status_code == 200, resp.text
    return _poll(resp.json()["id"])


def _sweep(**body) -> dict:
    if "image" not in body:
        body["image"] = _staged_png()
    resp = client.post("/api/image_studio/staging/sweep", json=body)
    assert resp.status_code == 200, resp.text
    return _poll(resp.json()["id"])


# -- Angle planning + the documented plausible range ------------------------


def test_plan_angles_default_is_three_distinct_modest_moves():
    angles = multiview.plan_angles()
    assert len(angles) == config.IMAGE_STUDIO_MULTIVIEW_DEFAULT_ANGLES == 3
    assert len({a.key for a in angles}) == 3  # distinct viewpoints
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


# -- The depth-map warp (pure Pillow, borderless, deterministic) ------------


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


def test_warp_is_deterministic_and_reuses_the_shared_transform(tmp_path):
    depth = _depth_png_2d(tmp_path)
    a = multiview.plan_angles(1)[0]
    one = multiview.warp_depth_map(depth, a, out_path=tmp_path / "a.png").read_bytes()
    two = multiview.warp_depth_map(depth, a, out_path=tmp_path / "b.png").read_bytes()
    assert one == two  # deterministic (no Date.now/random in the warp)


def test_mock_render_angle_warps_the_actual_staged_still(tmp_path):
    # The sandbox angle is a REPRESENTATIVE warp of the ACTUAL staged still (same
    # room, modest shift) -- not a labelled placeholder -- so it reads as the same
    # room. Distinct per angle, same size, borderless (a corner isn't black).
    from PIL import Image

    still = _room_image(512, 384)
    still_path = tmp_path / "still.png"
    still.save(still_path)
    angles = multiview.plan_angles(3)
    outs = []
    for i, a in enumerate(angles):
        p = multiview._mock_render_angle(still_path, a, tmp_path / f"ang{i}.png")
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
    # The sweep peak is the Wan row (Flux unloaded first -> the two never stack).
    assert multiview.sweep_vram_gb() == config.MODEL_TABLE["video"].vram_gb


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
                       "Staged Image", "Sampler", "Positive Prompt"):
            assert needed in titles, (name, needed)
        # the Q5_K_S control base (the multi-view row's format)
        assert wf["10"]["inputs"]["unet_name"] == config.IMAGE_STUDIO_CN_Q5KS_UNET
    # the LoRA variant splices a LoraLoaderModelOnly the SAME store uses
    lora_wf = _mv_wf("multiview_lora")
    assert any(n.get("class_type") == "LoraLoaderModelOnly" for n in lora_wf.values())


def test_multiview_q4km_unet_swap_validates():
    wf = multiview._q4km_variant(_mv_wf("multiview"))
    assert wf["10"]["inputs"]["unet_name"] == config.IMAGE_STUDIO_CN_Q4KM_UNET
    report = comfy_driver.validate_workflow(wf, strict_models=True)
    assert report.unknown_models == []


def test_sweep_recipe_is_wan_ti2v_and_references_manifest():
    wf = _mv_wf("sweep")
    report = comfy_driver.validate_workflow(wf, strict_models=True)
    assert report.unknown_models == [], report.unknown_models
    # the Wan diffusion GGUF (Q8) + its umt5 encoder + Wan VAE all resolve
    refs = {r.filename for r in report.model_refs}
    assert config.IMAGE_STUDIO_SWEEP_WAN_UNET in refs
    titles = {n.get("_meta", {}).get("title") for n in wf.values()}
    for needed in ("Staged Image", "Wan Image To Video", "Sampler", "Video Combine"):
        assert needed in titles, needed


def test_video_model_table_row_names_the_wan_gguf():
    row = config.MODEL_TABLE["video"]
    assert row.engine == "comfy"
    assert config.IMAGE_STUDIO_SWEEP_WAN_UNET in row.files
    # 12-14GB -- cannot co-reside with the ~14GB Flux control base.
    assert 12.0 <= row.vram_gb <= 14.0


# -- run_multiview / run_sweep module orchestration (mock) ------------------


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


def test_run_multiview_q4km_fallback_downgrades_the_rest(tmp_path, monkeypatch):
    # Force the mock ComfyUI to OOM below the working size so the first angle
    # downgrades; the rest then stay on Q4_K_M.
    monkeypatch.setattr(config, "IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX", 256)
    maps = _fake_maps(tmp_path)
    opts = multiview.plan(style="modern", angle_count=3, seed=1)
    res = multiview.run_multiview(options=opts, maps=maps, save_dir=tmp_path)
    assert res.base_used == "Q4_K_M"
    assert all(p["base"] == "Q4_K_M" for p in res.passes)


def test_run_sweep_mock_renders_a_multi_frame_clip(tmp_path):
    from PIL import Image

    still = tmp_path / "still.png"
    _room_image(768, 512).save(still)
    res = multiview.run_sweep(staged_still_path=still, save_dir=tmp_path)
    assert res.mode == "mock"
    assert res.mime in ("image/webp", "image/gif")
    with Image.open(io.BytesIO(res.clip.data)) as im:
        assert getattr(im, "n_frames", 1) > 1  # a real animation, not a still
    assert res.est_peak_vram_gb == multiview.sweep_vram_gb()


# -- sweep_capability gate --------------------------------------------------


def test_sweep_capability_available_in_mock():
    cap = multiview.sweep_capability()
    assert cap["available"] is True and cap["mode"] == "mock"


def test_sweep_capability_gated_when_wan_missing_in_real(monkeypatch):
    monkeypatch.setattr(config, "COMPONENT_MODE", {**config.COMPONENT_MODE, "comfy": "real"})
    monkeypatch.setattr(multiview, "wan_model_present", lambda: False)
    cap = multiview.sweep_capability()
    assert cap["available"] is False and cap["installed"] is False
    assert "Phase 7" in cap["reason"]


def test_sweep_capability_disabled_by_config(monkeypatch):
    monkeypatch.setattr(config, "IMAGE_STUDIO_SWEEP_ENABLED", False)
    assert multiview.sweep_capability()["available"] is False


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


def test_multiview_reuses_structure_cache_and_keeps_base_resident(staging_env):
    image = _staged_png()
    first = _mv(image=image, seed=1)
    assert first["meta"]["from_cache"] is False
    assert _loaded() == [MULTIVIEW_KEY]
    # a second multi-view on the same still reuses the depth maps (no re-preprocess)
    # and keeps the control base resident (no reload).
    second = _mv(image=image, seed=2)
    assert second["meta"]["from_cache"] is True
    assert _loaded() == [MULTIVIEW_KEY]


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


# -- HTTP: /sweep -- the explicit, logged Flux<->Wan load-swap --------------


def test_sweep_round_trips_and_renders_a_clip(staging_env):
    job = _sweep()
    assert job["status"] == "complete"
    assert job["mode"] == "staging_sweep"
    assert len(job["images"]) == 1
    clip = job["images"][0]
    # the clip carries a video/animation mime (NOT forced to image/png)
    assert clip["mime"] in ("image/webp", "image/gif", "video/mp4")
    meta = job["meta"]
    assert meta["sweep"]["mode"] == "mock"
    assert meta["sweep"]["frames"] > 1
    assert "3D walkthrough" in meta["honest_limit"]


def test_sweep_swap_unloads_flux_first_and_reloads_on_return(staging_env):
    # Prime the staging control base (as if the user just staged), so the swap has
    # a Flux stack to unload.
    _mv(seed=1)
    assert _loaded() == [MULTIVIEW_KEY]

    job = _sweep()
    assert job["status"] == "complete"
    swap = job["meta"]["model_swap"]
    # unload the Flux stack FIRST, then load Wan (~13GB) -- never co-resident.
    assert swap["before"] == [MULTIVIEW_KEY]
    assert swap["unloaded_flux"] == [MULTIVIEW_KEY]
    assert swap["loaded_for_sweep"] == SWEEP_KEY
    # the VRAM estimate WITH Wan resident is Wan ALONE (~13GB), not Flux+Wan (~27GB)
    assert swap["sweep_vram_gb"] == config.MODEL_TABLE[SWEEP_KEY].vram_gb
    assert swap["sweep_vram_gb"] < config.IMAGE_STUDIO_CN_VRAM_LIMIT_GB
    assert job["meta"]["est_peak_vram_gb"] == multiview.sweep_vram_gb()
    # reload on return: the control base is back, so a staging refine stays warm.
    assert swap["reloaded_on_return"] == MULTIVIEW_KEY
    assert _loaded() == [MULTIVIEW_KEY]


def test_sweep_model_manager_ordering_flux_freed_before_wan(staging_env):
    # The hardware-ordering proof (in mock): the ComfyUI free-memory call for the
    # Flux stack happens BEFORE the Wan load, and Wan is freed before the control
    # base reloads -- the correct swap ordering the design mandates.
    _mv(seed=7)  # control base resident
    manager = model_manager.get_manager()
    manager._comfy.calls.clear()  # window the swap's engine calls
    _sweep()
    calls = list(manager._comfy.calls)
    loads = [i for i, c in enumerate(calls) if c[0] == "load"]
    frees = [i for i, c in enumerate(calls) if c[0] == "free_memory"]
    video_load = next(i for i, c in enumerate(calls) if c == ("load", SWEEP_KEY))
    control_reload = next(
        i for i, c in enumerate(calls) if c == ("load", MULTIVIEW_KEY)
    )
    # a free-memory (the Flux unload) precedes the Wan load...
    assert any(f < video_load for f in frees), calls
    # ...and a free-memory (the Wan unload) precedes the control-base reload.
    assert video_load < control_reload
    assert any(video_load < f < control_reload for f in frees), calls


def test_sweep_capability_endpoint(staging_env):
    cap = client.get("/api/image_studio/staging/sweep/capability").json()
    assert cap["available"] is True and cap["mode"] == "mock"


def test_sweep_is_cleanly_gated_with_409_when_unavailable(staging_env, monkeypatch):
    # When Wan isn't available (gated), the endpoint 409s cleanly (the button is
    # hidden client-side; a direct call still degrades gracefully, no 500).
    monkeypatch.setattr(multiview, "sweep_capability",
                        lambda: {"available": False, "mode": "real", "installed": False,
                                 "reason": "Wan2.2 TI2V-5B isn’t installed yet."})
    resp = client.post("/api/image_studio/staging/sweep", json={"image": _staged_png()})
    assert resp.status_code == 409
    assert "isn’t installed yet" in resp.json()["detail"]
    assert _loaded() == []


def test_sweep_swaps_back_even_when_the_render_fails(staging_env, monkeypatch):
    # A mid-sweep failure must still free the ~13GB Wan (swap-back in a finally),
    # so the machine never gets stuck with Wan resident.
    _mv(seed=1)
    monkeypatch.setattr(multiview, "run_sweep",
                        lambda **_k: (_ for _ in ()).throw(
                            comfy_driver.ComfyExecutionError("sweep boom")))
    resp = client.post("/api/image_studio/staging/sweep", json={"image": _staged_png()})
    job = _poll(resp.json()["id"])
    assert job["status"] == "error"
    assert "sweep boom" in job["error"]
    # reloaded on return -> the control base, NOT Wan, is resident (Wan freed).
    assert _loaded() == [MULTIVIEW_KEY]


def test_leaving_the_product_after_a_sweep_unloads_everything(staging_env):
    _sweep()
    # reload-on-return left the control base resident.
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
    assert "consistent stills and a short clip" in mv["honest_limit"]
    assert "not a 3D walkthrough" in mv["honest_limit"]
    # the sweep capability rides along so the button gates client-side
    assert mv["sweep"]["available"] is True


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
    # Prime the staging control base (as if the user had just staged a room), so
    # the "Flux unloaded first" claim is meaningful, not just "never loaded".
    _stage("furnish")
    assert _loaded() == [config.IMAGE_STUDIO_STAGING_KEY]

    job = _staging_upscale()
    assert job["status"] == "complete"
    # Real-ESRGAN ONLY -- the control base is gone, never co-resident with it.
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
