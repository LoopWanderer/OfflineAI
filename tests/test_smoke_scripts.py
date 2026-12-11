"""scripts/test_generate.py, test_edit.py, test_sketch_style.py,
test_storyforge_ip.py, test_staging.py, test_tryon.py, test_subject_infer.py and test_faceswap.py -- the smoke scripts' options (the KI-090 job timeout, which also raises the driver's
per-prompt limit, KI-103; and the --seed / --size / --ip-weight / --image /
--out options added for the real-hardware Generate checks), plus end-to-end
mock runs of an IP-Adapter strength sweep and the OOM fallback."""

import base64
import importlib.util
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

from backend import comfy_driver, config, idle_policy, model_manager, resource_monitor, session

_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def _load(name: str, filename: str):
    # scripts/ is not a package -- load by path, under a name pytest won't collect.
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


gen = _load("smoke_test_generate", "test_generate.py")
edit = _load("smoke_test_edit", "test_edit.py")
sketch = _load("smoke_test_sketch_style", "test_sketch_style.py")
storyforge = _load("smoke_test_storyforge_ip", "test_storyforge_ip.py")

IMAGES = [("puck", "data:image/png;base64,AAA"), ("bridge", "data:image/png;base64,BBB")]


# --- KI-090: the job timeout is an option with a cold-load default -----------

def test_both_scripts_default_to_a_timeout_long_enough_for_a_cold_load():
    assert gen.build_parser().parse_args(["t2i"]).timeout == 1800
    assert edit.build_parser().parse_args(["inpaint"]).timeout == 1800


def test_timeout_is_overridable():
    assert gen.build_parser().parse_args(["t2i", "--timeout", "2400"]).timeout == 2400
    assert edit.build_parser().parse_args(["upscale", "--timeout", "90"]).timeout == 90


@pytest.mark.parametrize("script", [gen, edit], ids=["test_generate", "test_edit"])
def test_timeout_raises_the_drivers_per_prompt_limit_but_never_lowers_it(script):
    # KI-103: the driver stops one ComfyUI prompt at COMFY_EXECUTION_TIMEOUT_S
    # (600 s then, 1800 s now), so a longer --timeout alone could not outlast it.
    from types import SimpleNamespace
    cfg = SimpleNamespace(COMFY_EXECUTION_TIMEOUT_S=600.0)
    assert script.raise_comfy_execution_timeout(cfg, 1800) == 1800
    assert cfg.COMFY_EXECUTION_TIMEOUT_S == 1800
    cfg = SimpleNamespace(COMFY_EXECUTION_TIMEOUT_S=600.0)
    assert script.raise_comfy_execution_timeout(cfg, 90) == 600
    assert cfg.COMFY_EXECUTION_TIMEOUT_S == 600


# --- --size --------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [("2048x2048", (2048, 2048)), ("1216X832", (1216, 832)),
                                            (" 768 x 1344 ", (768, 1344))])
def test_parse_size_accepts_w_x_h(text, expected):
    assert gen.parse_size(text) == expected


@pytest.mark.parametrize("text", ["2048", "0x1024", "axb", "1024x", "-5x10"])
def test_parse_size_rejects_anything_else(text):
    with pytest.raises(Exception):
        gen.parse_size(text)


def test_size_overrides_the_oom_fallback_default_of_1536():
    (default,), = gen.build_plan("oom-fallback", IMAGES[:1])
    assert (default.payload["width"], default.payload["height"]) == (1536, 1536)
    (bigger,), = gen.build_plan("oom-fallback", IMAGES[:1], size=(2048, 2048))
    assert (bigger.payload["width"], bigger.payload["height"]) == (2048, 2048)
    assert bigger.payload["control"] == "depth"


# --- the run plan ----------------------------------------------------------------

def test_strength_sweep_is_one_group_of_photo_x_weight_runs_with_one_seed():
    plan = gen.build_plan("reference", IMAGES, seed=42, ip_weights=[0.85, 0.55, 0.4])
    assert len(plan) == 1, "a sweep must not unload between its runs"
    runs = plan[0]
    assert [(r.image_name, r.ip_weight) for r in runs] == [
        ("puck", 0.85), ("puck", 0.55), ("puck", 0.4),
        ("bridge", 0.85), ("bridge", 0.55), ("bridge", 0.4),
    ]
    assert {r.payload["seed"] for r in runs} == {42}
    assert [r.payload["images"] for r in runs[:3]] == [["data:image/png;base64,AAA"]] * 3
    assert runs[3].payload["images"] == ["data:image/png;base64,BBB"]
    assert runs[0].label == "reference image=puck ip=0.85"


def test_without_options_the_plan_is_the_old_single_run():
    (run,), = gen.build_plan("reference", IMAGES[:1], control="canny")
    assert run.ip_weight is None
    assert "seed" not in run.payload  # random per job, as before
    assert run.payload["control"] == "canny"
    assert run.payload["prompt"] == "the same subject on a beach"


def test_reference_all_is_three_groups_depth_canny_pose():
    plan = gen.build_plan("reference-all", IMAGES[:1])
    assert [g[0].control for g in plan] == ["depth", "canny", "pose"]


def test_all_applies_ip_weights_only_to_the_ip_adapter_submodes():
    plan = gen.build_plan("all", IMAGES[:1], ip_weights=[0.5, 0.7])
    by_submode = {g[0].submode: [r.ip_weight for r in g] for g in plan}
    assert by_submode == {"t2i": [None], "i2i": [None],
                          "reference": [0.5, 0.7], "oom-fallback": [0.5, 0.7]}


def test_t2i_runs_once_and_ip_weight_is_rejected_there():
    (run,), = gen.build_plan("t2i", IMAGES, prompt="a person standing, arms raised")
    assert run.payload["prompt"] == "a person standing, arms raised"
    assert "images" not in run.payload
    with pytest.raises(ValueError, match="ip-weight"):
        gen.build_plan("t2i", IMAGES, ip_weights=[0.5])
    with pytest.raises(SystemExit):
        gen.main(["i2i", "--ip-weight", "0.5"])  # argparse error, before the app starts


def test_result_filename_describes_the_run():
    run = gen.Run("reference", {"images": ["x"], "control": "pose"}, "my photo", 0.55)
    assert gen.result_filename(3, run, 42) == "03_reference_pose_my-photo_ip0.55_s42.png"
    t2i = gen.Run("t2i", {}, "sample", None)
    assert gen.result_filename(1, t2i, None) == "01_t2i.png"


def test_fallback_verdict_needs_both_variant_and_base():
    assert gen.fallback_verdict({"variant": "fallback", "base": "Q5_K_S"}).startswith("FALLBACK FIRED")
    assert gen.fallback_verdict({"variant": "primary", "base": "fp8"}).startswith("FALLBACK DID NOT")
    assert gen.fallback_verdict({"variant": "fallback", "base": "fp8"}).startswith("FALLBACK DID NOT")


# --- end to end, mock mode ----------------------------------------------------------

@pytest.fixture()
def mock_app_env(monkeypatch, tmp_path):
    """The app in mock mode with every on-disk side effect in tmp."""
    monkeypatch.setattr(config, "COMPONENT_MODE", {**config.COMPONENT_MODE, "comfy": "mock"})
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    store_dir = tmp_path / "kb_store"
    store_dir.mkdir()
    (store_dir / "README.md").write_text("test store\n", encoding="utf-8")
    monkeypatch.setattr(config, "KB_STORE_DIR", store_dir)
    monkeypatch.setattr(config, "KB_INDEX_DIR", store_dir / "index")
    monkeypatch.setattr(config, "KB_ORIGINALS_DIR", store_dir / "originals")
    store = session.get_store()
    monkeypatch.setattr(store, "tmp_root", tmp_path / "session_tmp")
    manager = model_manager.get_manager()
    manager.release_all()
    idle_policy.get_policy().clear()
    yield tmp_path
    manager.release_all()
    idle_policy.get_policy().clear()
    store.wipe_all()


def test_ip_sweep_end_to_end_sends_each_strength_with_the_same_seed(mock_app_env, monkeypatch, capsys):
    sent = []
    real_run = comfy_driver.run_workflow_with_fallback

    def spy(primary, fallback, params=None, **kwargs):
        sent.append((params["title:IP-Adapter Apply"]["ip_scale"], params["title:Sampler"]["seed"]))
        return real_run(primary, fallback, params, **kwargs)

    monkeypatch.setattr(comfy_driver, "run_workflow_with_fallback", spy)
    photo = mock_app_env / "photo.png"
    Image.new("RGB", (64, 48), "gold").save(photo)
    out = mock_app_env / "out"
    default = config.IMAGE_STUDIO_GEN_DEFAULT_IP_WEIGHT

    assert gen.main(["reference", "--image", str(photo), "--seed", "7",
                     "--ip-weight", "0.7", "0.4", "--out", str(out), "--timeout", "60"]) == 0

    assert sent == [(0.7, 7), (0.4, 7)]
    assert config.IMAGE_STUDIO_GEN_DEFAULT_IP_WEIGHT == default, "the default is restored"
    saved = sorted(p.name for p in out.iterdir())
    assert saved == ["01_reference_photo_ip0.7_s7.png", "02_reference_photo_ip0.4_s7.png"]
    with Image.open(out / saved[0]) as img:
        assert img.format == "PNG"
    assert "IP-Adapter strength 0.4" in capsys.readouterr().out


def test_ip_adapter_option_selects_the_checkpoint_for_the_run(mock_app_env, monkeypatch):
    sent = []
    real_run = comfy_driver.run_workflow_with_fallback

    def spy(primary, fallback, params=None, **kwargs):
        sent.append(params["title:Load IP-Adapter"]["ipadatper"])
        return real_run(primary, fallback, params, **kwargs)

    monkeypatch.setattr(comfy_driver, "run_workflow_with_fallback", spy)
    default = config.IMAGE_STUDIO_GEN_IP_ADAPTER
    assert gen.main(["reference", "--ip-adapter", "flux-ip-adapter.safetensors",
                     "--timeout", "60"]) == 0
    assert sent == ["flux-ip-adapter.safetensors"]
    assert config.IMAGE_STUDIO_GEN_IP_ADAPTER == default, "restored after the run"


def test_ip_adapter_option_is_rejected_without_a_reference_run():
    with pytest.raises(SystemExit):
        gen.main(["t2i", "--ip-adapter", "flux-ip-adapter-v2.safetensors"])


def test_oom_fallback_end_to_end_reports_that_the_fallback_fired(mock_app_env, capsys):
    # Mock mode forces the OOM at >= IMAGE_STUDIO_GEN_FP8_OOM_EDGE_PX (1536).
    assert gen.main(["oom-fallback", "--size", "1536x1536", "--timeout", "60"]) == 0
    printed = capsys.readouterr().out
    assert "FALLBACK FIRED" in printed
    assert "base=Q5_K_S variant=fallback" in printed


@pytest.mark.parametrize("script, argv", [(gen, ["t2i"]), (edit, ["upscale"])],
                         ids=["test_generate", "test_edit"])
def test_main_runs_jobs_under_the_raised_per_prompt_limit_and_restores_it(
        mock_app_env, monkeypatch, script, argv):
    seen = []
    monkeypatch.setattr(script, "run_submode",
                        lambda *a, **k: seen.append(config.COMFY_EXECUTION_TIMEOUT_S) or {})
    before = config.COMFY_EXECUTION_TIMEOUT_S
    assert script.main([*argv, "--timeout", str(before + 1200)]) == 0
    assert seen and set(seen) == {before + 1200}  # upscale runs 2x and 4x
    assert config.COMFY_EXECUTION_TIMEOUT_S == before, "restored after the run"


def test_saved_result_is_the_job_image(tmp_path):
    png = tmp_path / "src.png"
    Image.new("RGB", (8, 8), "red").save(png)
    data_url = "data:image/png;base64," + base64.b64encode(png.read_bytes()).decode()
    final = {"images": [{"data_url": data_url}], "meta": {"seed": 5}}
    path = gen.save_result(tmp_path, 2, gen.Run("t2i", {}, "sample", None), final)
    assert path.name == "02_t2i_s5.png"
    assert path.read_bytes() == png.read_bytes()


# --- test_sketch_style.py: style-reference sweeps (KI-089) ---------------------

def test_sketch_style_timeout_defaults_to_a_cold_load():
    assert sketch.build_parser().parse_args(["style-cn"]).timeout == 1800


def test_sketch_style_ip_options_need_a_style_reference_case():
    with pytest.raises(SystemExit):
        sketch.main(["style-cn", "--ip-weight", "0.5"])
    with pytest.raises(SystemExit):
        sketch.main(["sketch-union", "--ip-adapter", "flux-ip-adapter-v2.safetensors"])


def test_sketch_style_sweep_end_to_end(mock_app_env, monkeypatch):
    sent = []
    real_run = comfy_driver.run_workflow

    def spy(workflow, params=None, *args, **kwargs):
        if params and "title:IP-Adapter Apply" in params:
            sent.append((params["title:Load IP-Adapter"]["ipadatper"],
                         params["title:IP-Adapter Apply"]["ip_scale"],
                         params["title:Sampler"]["seed"]))
        return real_run(workflow, params, *args, **kwargs)

    monkeypatch.setattr(comfy_driver, "run_workflow", spy)
    out = mock_app_env / "out"
    defaults = (config.IMAGE_STUDIO_STYLE_IP_ADAPTER, config.IMAGE_STUDIO_STYLE_IP_WEIGHT)
    v1, v2 = "flux-ip-adapter.safetensors", "flux-ip-adapter-v2.safetensors"
    assert sketch.main(["style-stacked", "--ip-adapter", v1, v2,
                        "--ip-weight", "0.7", "0.4", "--seed", "9", "--prompt", "a painting",
                        "--out", str(out), "--timeout", "60"]) == 0
    assert sent == [(v1, 0.7, 9), (v1, 0.4, 9), (v2, 0.7, 9), (v2, 0.4, 9)]
    assert (config.IMAGE_STUDIO_STYLE_IP_ADAPTER, config.IMAGE_STUDIO_STYLE_IP_WEIGHT) == defaults
    assert sorted(p.name for p in out.iterdir()) == [
        "01_style-stacked_flux-ip-adapter_ip0.7_s9.png",
        "02_style-stacked_flux-ip-adapter_ip0.4_s9.png",
        "03_style-stacked_flux-ip-adapter-v2_ip0.7_s9.png",
        "04_style-stacked_flux-ip-adapter-v2_ip0.4_s9.png"]


# --- test_storyforge_ip.py: character pages through the IP-Adapter (KI-089) -----

def test_storyforge_story_puts_the_character_on_every_page():
    story = storyforge.build_story("Pip the fox", ["at sea", "at night"])
    assert [p["index"] for p in story["pages"]] == [0, 1, 2]
    assert all(p["illustration_prompt"].startswith("Pip the fox, ") for p in story["pages"])
    assert all(p["character_ids"] == [storyforge.CHARACTER_ID] for p in story["pages"])


def test_storyforge_sweep_end_to_end(mock_app_env, monkeypatch):
    sent = []
    real_run = comfy_driver.run_workflow

    def spy(workflow, params=None, *args, **kwargs):
        ip = (params or {}).get("title:IP-Adapter Apply")
        sent.append((Path(workflow).name, ip and params["title:Load IP-Adapter"]["ipadatper"],
                     ip and ip["ip_scale"], params["title:Sampler"]["seed"]))
        return real_run(workflow, params, *args, **kwargs)

    monkeypatch.setattr(comfy_driver, "run_workflow", spy)
    out = mock_app_env / "out"
    defaults = (config.STORYFORGE_IP_ADAPTER, config.STORYFORGE_IP_ADAPTER_WEIGHT)
    v1, v2 = "flux-ip-adapter.safetensors", "flux-ip-adapter-v2.safetensors"
    assert storyforge.main(["--ip-adapter", v1, v2, "--ip-weight", "0.9", "0.5",
                            "--out", str(out)]) == 0
    first, *later = sent
    assert first[:3] == ("illustrate.json", None, None)  # page 1: fp8, no IP-Adapter
    ip = "illustrate_ip_q5ks.json"
    assert [s[:3] for s in later] == (  # adapters x strengths, two later pages each
        [(ip, v1, 0.9)] * 2 + [(ip, v1, 0.5)] * 2 + [(ip, v2, 0.9)] * 2 + [(ip, v2, 0.5)] * 2)
    assert len({s[3] for s in sent}) == 1, "one fixed seed for the character's pages"
    assert (config.STORYFORGE_IP_ADAPTER, config.STORYFORGE_IP_ADAPTER_WEIGHT) == defaults
    names = sorted(p.name for p in out.iterdir())
    assert len(names) == 9 and names[0] == "page1_pixar_3d.png"
    assert "page3_pixar_3d_flux-ip-adapter_ip0.9.png" in names
    assert "page2_pixar_3d_flux-ip-adapter-v2_ip0.5.png" in names


# --- test_staging.py: real-mode Virtual Staging smoke (DV-137 / DV-145 / DV-151) --

staging = _load("smoke_test_staging", "test_staging.py")


def test_staging_parser_defaults_and_options():
    args = staging.build_parser().parse_args(["furnish", "--image", "room.png"])
    assert (args.timeout, args.seed, args.size, args.out, args.expect_q4km) == (
        1800, None, None, None, False)
    assert args.mask_box == staging.DEFAULT_MASK_BOX
    args = staging.build_parser().parse_args(
        ["place", "--image", "r.png", "--furniture", "f.png", "--mask-box", "0.1,0.2,0.5,0.9",
         "--seed", "5", "--size", "768", "--timeout", "3600", "--expect-q4km"])
    assert (args.mask_box, args.seed, args.size, args.timeout, args.expect_q4km) == (
        (0.1, 0.2, 0.5, 0.9), 5, 768, 3600, True)


@pytest.mark.parametrize("text", ["0.1,0.2,0.5", "0.5,0.2,0.1,0.9", "0,0,1.2,1", "a,b,c,d"])
def test_staging_mask_box_rejects_bad_boxes(text):
    with pytest.raises(Exception):
        staging.parse_box(text)


def test_staging_rejects_options_that_do_not_apply(tmp_path):
    with pytest.raises(SystemExit):
        staging.main(["place", "--image", str(tmp_path / "room.png")])  # no --furniture
    with pytest.raises(SystemExit):
        staging.main(["multiview", "--image", "s.png", "--reference", "r.png"])


def test_staging_fallback_check_needs_every_pass_on_q4km():
    ok = {"base": "Q4_K_M", "downgraded": True,
          "passes": [{"name": "geometry_controlnet", "base": "Q4_K_M"},
                     {"name": "ipadapter_reference", "base": "Q4_K_M"}]}
    assert staging.check_fallback(ok) == []
    mixed = {**ok, "passes": [ok["passes"][0], {"name": "ipadapter_reference", "base": "Q5_K_S"}]}
    assert any("not on Q4_K_M" in p for p in staging.check_fallback(mixed))
    assert len(staging.check_fallback({"base": "Q5_K_S", "downgraded": False, "passes": []})) == 3


def test_staging_warns_when_comfy_is_real_but_the_structure_maps_are_mock():
    # `structure` defaults to mock and comfy=real does not flip it: a real render
    # steered by the mock maps must be flagged, never silently passed off.
    assert "structure=real" in staging.structure_mode_warning("real", "mock")
    assert staging.structure_mode_warning("real", "real") is None
    assert staging.structure_mode_warning("mock", "mock") is None


def _png(image) -> bytes:
    import io
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_staging_outside_mask_check_counts_only_pixels_outside_the_mask():
    source = Image.new("RGB", (40, 30), (200, 180, 160))
    mask = staging.box_mask((40, 30), (0.25, 0.25, 0.75, 0.75))
    inside_only = source.copy()
    inside_only.paste((10, 20, 30), (15, 12, 25, 18))  # well inside the box
    changed, total = staging.changed_outside_mask(_png(inside_only), _png(source), _png(mask))
    assert changed == 0 and 0 < total < 40 * 30
    leaked = inside_only.copy()
    leaked.putpixel((1, 1), (0, 0, 0))
    leaked.putpixel((38, 28), (0, 0, 0))
    assert staging.changed_outside_mask(_png(leaked), _png(source), _png(mask))[0] == 2


def test_staging_furnish_fallback_end_to_end(mock_app_env, capsys, caplog):
    # Mock ComfyUI forces the Q5_K_S OOM at a working edge >= 1536: the Fill band
    # pass must end on Q4_K_M, and --size / --timeout apply only during the run.
    # The reference goes through the (mock) VLM into the prompt.
    room = mock_app_env / "room.png"
    Image.new("RGB", (1600, 1200), (210, 205, 195)).save(room)
    ref = mock_app_env / "ref.png"
    Image.new("RGB", (64, 64), "teal").save(ref)
    out = mock_app_env / "out"
    before = (config.COMFY_EXECUTION_TIMEOUT_S, config.IMAGE_STUDIO_STRUCTURE_WORKING_EDGE)
    assert staging.main(["furnish", "--image", str(room), "--reference", str(ref),
                         "--seed", "11", "--size", "1536", "--timeout", str(before[0] + 600),
                         "--out", str(out), "--expect-q4km"]) == 0
    printed = capsys.readouterr().out
    assert "Q4_K_M FALLBACK OK" in printed
    assert "retrying on Q4_K_M" in caplog.text  # the service's own fallback log line
    assert (config.COMFY_EXECUTION_TIMEOUT_S, config.IMAGE_STUDIO_STRUCTURE_WORKING_EDGE) == before
    names = {p.name for p in out.iterdir()}
    assert {"furnish_after.png", "furnish_line.png", "furnish_meta.json"} <= names
    assert (out / "furnish_job" / "staging_band_mask.png").is_file()
    assert "in the style of the reference: a palette of" in printed  # the printed prompt
    with Image.open(out / "furnish_after.png") as img:
        assert max(img.size) == 1536


def test_staging_expect_q4km_fails_a_run_that_stayed_on_q5ks(mock_app_env, capsys):
    room = mock_app_env / "room.png"
    Image.new("RGB", (640, 480), (210, 205, 195)).save(room)
    assert staging.main(["furnish", "--image", str(room), "--seed", "3",
                         "--timeout", "60", "--expect-q4km"]) == 1
    assert "Q4_K_M FALLBACK FAIL" in capsys.readouterr().out


def test_staging_place_end_to_end_leaves_the_room_untouched_outside_the_mask(mock_app_env, capsys):
    room = mock_app_env / "room.png"
    Image.new("RGB", (640, 480), (190, 200, 210)).save(room)
    piece = mock_app_env / "chair.png"
    Image.new("RGB", (256, 256), "white").save(piece)
    out = mock_app_env / "out"
    assert staging.main(["place", "--image", str(room), "--furniture", str(piece),
                         "--object", "armchair", "--seed", "4", "--timeout", "60",
                         "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "outside-mask pixels changed: 0 of" in printed
    assert (out / "place_after.png").is_file()
    assert (out / "place_job" / "furniture_cutout.png").is_file()


def test_staging_multiview_end_to_end_saves_every_angle(mock_app_env):
    staged = mock_app_env / "staged.png"
    Image.new("RGB", (640, 480), (150, 120, 100)).save(staged)
    out = mock_app_env / "out"
    assert staging.main(["multiview", "--image", str(staged), "--angles", "3", "--seed", "8",
                         "--timeout", "60", "--out", str(out)]) == 0
    assert sorted(p.name for p in out.glob("multiview_angle_*.png")) == [
        "multiview_angle_00.png", "multiview_angle_01.png", "multiview_angle_02.png"]


def test_staging_refine_steps_the_seed_or_keeps_it_and_cycles_the_styles():
    # DV-138 (refine again) and DV-134 (one room in every preset on one seed).
    args = staging.build_parser().parse_args(
        ["furnish", "--image", "r.png", "--seed", "100", "--refine", "3",
         "--refine-styles", "scandinavian", "coastal"])
    base = {"style": "modern", "seed": 100}
    assert [staging.refine_payload(base, args, i) for i in (1, 2, 3)] == [
        {"style": "scandinavian", "seed": 101}, {"style": "coastal", "seed": 102},
        {"style": "scandinavian", "seed": 103}]
    args.refine_same_seed = True
    assert staging.refine_payload(base, args, 2) == {"style": "coastal", "seed": 100}
    assert base == {"style": "modern", "seed": 100}  # the first job's payload is untouched


def test_staging_furnish_then_finishing_steps_end_to_end(mock_app_env, capsys):
    room = mock_app_env / "room.png"
    Image.new("RGB", (640, 480), (200, 190, 170)).save(room)
    out = mock_app_env / "out"
    assert staging.main(["furnish", "--image", str(room), "--style", "modern", "--seed", "8",
                         "--refine", "1", "--refine-styles", "coastal", "--refine-same-seed",
                         "--then", "touchup", "upscale", "--timeout", "60",
                         "--out", str(out)]) == 0
    capsys.readouterr()
    names = {p.name for p in out.iterdir()}
    for name in ("furnish_after.png", "refine1_coastal_after.png", "then_touchup_after.png",
                 "then_upscale_after.png"):
        assert name in names, sorted(names)
    meta = json.loads((out / "refine1_coastal_meta.json").read_text())
    assert meta["staging"]["style"] == "coastal" and meta["staging"]["seed"] == 8


def test_staging_seed_pins_touchup_and_the_fp8_inpaint_then_restores_them():
    # DV-155: touch-up and its fp8 comparison have no seed field.
    from backend.products.image_studio import service as edit_service
    from backend.products.image_studio.virtual_staging import finishing
    before = (finishing.random, edit_service._edit_seed)
    pinned = staging.pin_finishing_seeds(77)
    try:
        assert finishing.random.randint(0, 2**32 - 1) == 77
        assert edit_service._edit_seed() == 77
    finally:
        staging.unpin_finishing_seeds(pinned)
    assert (finishing.random, edit_service._edit_seed) == before
    staging.unpin_finishing_seeds(staging.pin_finishing_seeds(None))
    assert (finishing.random, edit_service._edit_seed) == before


# --- test_storyforge_book.py: a whole book through the app (DV-223 / DV-225) ----

book = _load("smoke_test_storyforge_book", "test_storyforge_book.py")


def test_book_authors_and_illustrates_every_page_per_style(mock_app_env, capsys):
    out = mock_app_env / "book"
    assert book.main(["--pages", "4", "--styles", "pixar_3d", "anime", "--timeout", "60",
                      "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "validate_story -> OK" in text
    for style in ("pixar_3d", "anime"):
        assert sorted(p.name for p in (out / style).glob("page_*.png")) == [
            "page_01.png", "page_02.png", "page_03.png", "page_04.png"]
        meta = json.loads((out / style / "meta.json").read_text())
        assert (meta["meta"]["fp8_pages"], meta["meta"]["q5ks_pages"]) == (1, 3)
    assert json.loads((out / "story.json").read_text())["pages"]


def test_book_imports_a_saved_story_instead_of_asking_the_vlm(mock_app_env, capsys):
    first = mock_app_env / "first"
    assert book.main(["--pages", "3", "--styles", "pixar_3d", "--timeout", "60",
                      "--out", str(first)]) == 0
    capsys.readouterr()
    again = mock_app_env / "again"
    assert book.main(["--story", str(first / "story.json"), "--styles", "vector",
                      "--timeout", "60", "--out", str(again)]) == 0
    text = capsys.readouterr().out
    assert "author job" not in text
    assert len(list((again / "vector").glob("page_*.png"))) == 3


# --- test_tryon.py / test_subject_infer.py (KI-090) and test_faceswap.py ------

tryon = _load("smoke_test_tryon", "test_tryon.py")
subject = _load("smoke_test_subject_infer", "test_subject_infer.py")
faceswap = _load("smoke_test_faceswap", "test_faceswap.py")


@pytest.mark.parametrize("script, argv", [
    (tryon, ["p1g1"]), (subject, ["none"]), (faceswap, ["swap"]),
], ids=["test_tryon", "test_subject_infer", "test_faceswap"])
def test_ki090_scripts_default_to_a_cold_load_timeout_and_raise_the_per_prompt_limit(script, argv):
    # KI-090: test_tryon.py and test_subject_infer.py hard-coded a 900 s job wait.
    assert script.build_parser().parse_args(argv).timeout == 1800
    assert script.build_parser().parse_args([*argv, "--timeout", "3600"]).timeout == 3600
    from types import SimpleNamespace
    cfg = SimpleNamespace(COMFY_EXECUTION_TIMEOUT_S=1800.0)
    assert script.raise_comfy_execution_timeout(cfg, 3600) == 3600
    assert script.raise_comfy_execution_timeout(SimpleNamespace(COMFY_EXECUTION_TIMEOUT_S=1800.0), 60) == 1800


@pytest.mark.parametrize("script", [tryon, faceswap], ids=["test_tryon", "test_faceswap"])
def test_seed_pin_makes_the_edit_seed_fixed_and_is_undone(script):
    from backend.products.image_studio import service
    before = service._edit_seed
    original = script.pin_edit_seed(4242)
    try:
        assert service._edit_seed() == 4242 and service._edit_seed() == 4242
    finally:
        service._edit_seed = original
    assert service._edit_seed is before
    assert script.pin_edit_seed(None) is before and service._edit_seed is before


def test_tryon_painted_masks_are_used_per_person_and_category(mock_app_env, monkeypatch):
    masks = mock_app_env / "masks"
    masks.mkdir()
    for person in (1, 2):
        for category in ("upper", "lower"):
            Image.new("L", (64, 96), 255).save(masks / f"person{person}_{category}.png")
    from fastapi.testclient import TestClient
    sent = []
    real_post = TestClient.post

    def spy(self, url, *a, **kw):
        if url.endswith("/tryon"):
            body = kw.get("json") or {}
            sent.append((body.get("category"), bool(body.get("mask"))))
        return real_post(self, url, *a, **kw)

    monkeypatch.setattr(TestClient, "post", spy)
    out = mock_app_env / "out"
    assert tryon.main(["p1g1", "p2g2", "--masks", str(masks), "--garment2-category", "lower",
                       "--seed", "9", "--timeout", "60", "--out", str(out)]) == 0
    assert sent == [("upper", True), ("lower", True)]
    for stem in ("p1g1", "p2g2"):
        assert (out / f"{stem}_result.png").is_file() and (out / f"{stem}_mask.png").is_file()
        import json
        meta = json.loads((out / f"{stem}_meta.json").read_text())["meta"]
        assert meta["mask_source"] == "manual"
    with pytest.raises(SystemExit):  # a missing mask file is a clear failure, not an auto mask
        tryon.main(["p1g2", "--masks", str(masks), "--timeout", "60"])  # no person1_overall.png


def test_subject_upload_of_a_real_file_feeds_the_later_strength_sweep(mock_app_env, monkeypatch, capsys):
    monkeypatch.setattr(config, "IMAGE_STUDIO_LORAS_DIR", mock_app_env / "loras")
    from scripts.mock_fluxgym import write_minimal_safetensors
    lora = mock_app_env / "my_style.safetensors"
    write_minimal_safetensors(lora, "my_style", 16)
    out = mock_app_env / "out"
    assert subject.main(["none", "upload", "strengths", "--upload-file", str(lora),
                         "--trigger", "mystyle", "--prompt", "mystyle, a fox", "--seed", "21",
                         "--strengths", "0.3", "1.2", "--timeout", "60", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "stored as 'my-style'" in printed  # the store slugs the file name
    import json
    metas = {p.name: json.loads(p.read_text())["meta"] for p in out.glob("*_meta.json")}
    sweep = sorted((m["strength"], m["lora_id"], m["seed"]) for m in metas.values()
                   if m.get("lora_id") and m["strength"] != 1.0)
    assert sweep == [(0.3, "my-style", 21), (1.2, "my-style", 21)]
    plain = [m for m in metas.values() if m.get("lora_id") is None]
    assert len(plain) == 1 and plain[0]["seed"] == 21


def test_subject_switch_captions_three_photos_then_renders_on_the_fp8_base_alone(mock_app_env):
    assert subject.main(["switch", "--timeout", "60"]) == 0


def test_faceswap_matrix_end_to_end_saves_every_result(mock_app_env):
    out = mock_app_env / "out"
    assert faceswap.main(["all", "--ages", "2", "15", "--seed", "3", "--timeout", "60",
                          "--out", str(out)]) == 0
    names = {p.name for p in out.glob("*.png")}
    assert {"swap_after_generate_restore_on.png", "swap_restore_off.png",
            "childface_age_2.png", "childface_age_15.png"} <= names


def test_faceswap_expect_q4km_fails_a_childface_that_stayed_on_q5ks(mock_app_env, capsys):
    assert faceswap.main(["childface", "--ages", "6", "--timeout", "60", "--expect-q4km"]) == 1
    assert "Q4_K_M FALLBACK FAIL" in capsys.readouterr().out
    assert faceswap.check_fallback({"base": "Q4_K_M", "downgraded": True}) == []


def test_edit_saves_each_submode_result_under_a_readable_name(mock_app_env):
    assert edit.result_filename("inpaint (painted mask)") == "inpaint_painted_mask.png"
    assert edit.result_filename("upscale 2x") == "upscale_2x.png"
    out = mock_app_env / "out"
    assert edit.main(["upscale", "--timeout", "60", "--out", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["upscale_2x.png", "upscale_4x.png"]


def test_edit_prompt_mask_and_seed_reach_the_inpaint_request(mock_app_env, monkeypatch):
    # A real photo needs its own prompt and mask (the built-in ellipse lands on a
    # face); the Edit endpoints have no seed field, so --seed pins it in-process.
    from backend.products.image_studio import service
    from fastapi.testclient import TestClient
    sent = []
    real_post = TestClient.post

    def spy(self, url, *a, **kw):
        if url.endswith(("/inpaint", "/removebg")):
            sent.append((url, (kw.get("json") or {}).get("prompt"),
                         (kw.get("json") or {}).get("mask", "")[:30]))
        return real_post(self, url, *a, **kw)

    monkeypatch.setattr(TestClient, "post", spy)
    mask = mock_app_env / "mask.png"
    Image.new("L", (512, 512), 0).save(mask)
    before = service._edit_seed
    assert edit.main(["inpaint", "--prompt", "a glass of orange juice", "--mask", str(mask),
                      "--seed", "42", "--timeout", "60"]) == 0
    assert service._edit_seed is before  # restored
    assert sent == [("/api/image_studio/inpaint", "a glass of orange juice",
                     "data:image/png;base64,iVBORw0K")]
    args = edit.build_parser().parse_args(["replacebg"])
    assert (args.prompt, args.mask, args.seed) == (None, None, None)
    rows = {r[0]: r[2] for r in edit.build_matrix("img", "m", "a beach", 0.3)}
    assert rows["facerestore"]["strength"] == 0.3
    assert rows["replacebg (BiRefNet + Fill)"]["prompt"] == "a beach"
    assert "prompt" not in rows["removebg (BiRefNet)"]
