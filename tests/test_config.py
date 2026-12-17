"""Tests for backend.config (Task 0.1 -- repository skeleton + config)."""

import os
from pathlib import Path

from backend import config


def test_import_has_no_side_effects_besides_env_and_print(capsys):
    # config is already imported by the time this test runs; re-importing
    # must not raise or require any third-party package.
    import importlib

    importlib.reload(config)
    captured = capsys.readouterr()
    assert "[backend.config]" in captured.out


def test_base_dir_is_repo_root():
    assert config.BASE_DIR == Path(__file__).resolve().parent.parent
    assert (config.BASE_DIR / "01_PROJECT_DESIGN.md").is_file()
    assert (config.BASE_DIR / "02_DEVELOPMENT_PLAN.md").is_file()


def test_key_paths_resolve_under_base_dir():
    for path in (
        config.ENV_DIR,
        config.WHEELHOUSE_DIR,
        config.HF_HOME_DIR,
        config.MODELS_GGUF_DIR,
        config.ENGINES_DIR,
        config.COMFYUI_DIR,
        config.LLAMA_CPP_DIR,
        config.BACKEND_DIR,
        config.PRODUCTS_DIR,
        config.KNOWLEDGE_BASE_DIR,
        config.FRONTEND_DIR,
        config.SCRIPTS_DIR,
        config.DOCS_DIR,
    ):
        assert config.BASE_DIR in path.parents

    assert config.LLAMA_SERVER_EXE.parent == config.LLAMA_CPP_DIR
    assert config.VLM_BACKBONE_PATH.parent == config.MODELS_GGUF_DIR
    assert config.VLM_MMPROJ_PATH.parent == config.MODELS_GGUF_DIR


def test_offline_env_switches_set_at_import_time():
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert os.environ["HF_HOME"] == str(config.HF_HOME_DIR)


def test_set_offline_env_is_idempotent_and_reapplies_switches():
    os.environ["HF_HUB_OFFLINE"] = "0"  # simulate drift
    config.set_offline_env()
    assert os.environ["HF_HUB_OFFLINE"] == "1"


def test_execution_mode_defaults_to_mock():
    assert config.EXECUTION_MODE == "mock"


def test_component_mode_dict_matches_sandbox_workflow_spec():
    # The 8 base components from dev_phases/01_SANDBOX_WORKFLOW.md §2, plus the
    # two optional Knowledge-Base visual packs added in Task 0.13 (siglip,
    # colqwen), plus the Try-On mask/densepose prep added in Task 2.6
    # (tryon_mask), plus the FluxGym LoRA trainer added in Task 2.7 (fluxgym),
    # plus the Virtual Staging structure extractor added in Task 3.1 (structure)
    # -- each its own engine wrapper keying off component_mode(). The rPPG ROI
    # extractor and the four Atelier engines (lip_sync, dance_pose, acting_ser,
    # acting_fer) went with their features on 2026-12-08; RVC (Convert Voice)
    # and TripoSR (Image-to-3D) on 2026-12-12.
    expected_keys = {
        "vlm", "comfy", "whisper", "tts",
        "music", "embeddings",
        "siglip", "colqwen",
        "tryon_mask",
        "fluxgym",
        "structure",
    }
    assert set(config.COMPONENT_MODE.keys()) == expected_keys
    assert all(v == "mock" for v in config.COMPONENT_MODE.values())


def test_component_mode_helper_overrides_and_falls_back():
    assert config.component_mode("vlm") == "mock"
    # a name with no explicit override falls back to EXECUTION_MODE
    assert config.component_mode("some_unregistered_engine") == config.EXECUTION_MODE

    config.COMPONENT_MODE["vlm"] = "real"
    try:
        assert config.component_mode("vlm") == "real"
    finally:
        config.COMPONENT_MODE["vlm"] = "mock"


import pytest


@pytest.fixture
def restore_modes(monkeypatch):
    """Snapshot COMPONENT_MODE/EXECUTION_MODE and restore them afterwards, so
    re-resolving modes from a patched environment can't leak into other tests."""
    saved = dict(config.COMPONENT_MODE)
    saved_exec = config.EXECUTION_MODE
    yield monkeypatch
    config.COMPONENT_MODE.clear()
    config.COMPONENT_MODE.update(saved)
    config.EXECUTION_MODE = saved_exec


def test_execution_mode_real_flips_every_component(restore_modes):
    """All but Try-On's automatic mask: its recipe can't run (KI-049), so a try-on without a
    painted mask failed in full real mode (KI-217). Named itself, it is real."""
    restore_modes.delenv("OFFLINE_AI_COMPONENT_MODES", raising=False)
    restore_modes.setattr(config, "EXECUTION_MODE", "real")
    config._resolve_component_modes()
    assert {name for name, mode in config.COMPONENT_MODE.items() if mode != "real"} == {"tryon_mask"}
    assert config.component_mode("vlm") == "real" and config.component_mode("tryon_mask") == "mock"
    restore_modes.setenv("OFFLINE_AI_COMPONENT_MODES", "tryon_mask=real")
    config._resolve_component_modes()
    assert config.component_mode("tryon_mask") == "real"


def test_component_modes_env_overrides_individual_components(restore_modes):
    restore_modes.setattr(config, "EXECUTION_MODE", "mock")
    restore_modes.setenv(
        "OFFLINE_AI_COMPONENT_MODES", " vlm=real, embeddings=real ,whisper=real"
    )
    config._resolve_component_modes()
    assert config.component_mode("vlm") == "real"
    assert config.component_mode("embeddings") == "real"
    assert config.component_mode("whisper") == "real"
    assert config.component_mode("comfy") == "mock"


@pytest.mark.parametrize(
    "raw", ["vlm=fake", "vlm", "nonexistent_engine=real", "=real"]
)
def test_component_modes_env_rejects_typos_loudly(restore_modes, raw):
    restore_modes.setattr(config, "EXECUTION_MODE", "mock")
    restore_modes.setenv("OFFLINE_AI_COMPONENT_MODES", raw)
    with pytest.raises(ValueError):
        config._resolve_component_modes()


def test_bad_execution_mode_rejected(restore_modes):
    restore_modes.setattr(config, "EXECUTION_MODE", "Real")
    with pytest.raises(ValueError):
        config._resolve_component_modes()


def test_llama_server_binary_name_matches_platform():
    expected = "llama-server.exe" if os.name == "nt" else "llama-server"
    if "OFFLINE_AI_LLAMA_SERVER_EXE" not in os.environ:
        assert config.LLAMA_SERVER_EXE.name == expected


def test_comfy_python_matches_platform_layout():
    # Windows: the portable's embedded interpreter. Linux: the venv created by
    # scripts/setup_comfyui_linux.sh (there is no Linux portable build).
    if "OFFLINE_AI_COMFY_PYTHON_EXE" in os.environ:
        pytest.skip("overridden by the environment")
    rel = config.COMFY_PYTHON_EXE.relative_to(config.COMFYUI_DIR)
    if os.name == "nt":
        assert rel == Path("python_embeded") / "python.exe"
    else:
        assert rel == Path("venv") / "bin" / "python"


def test_model_table_has_one_entry_per_job_in_the_rule_table():
    expected_keys = {
        "vlm", "embeddings", "image_primary", "image_control",
        "image_inpaint", "tts", "tts_emotional", "stt",
        "music",
        # Base-independent Edit + face tools (§4.2b "Base-independent"):
        # BiRefNet / Real-ESRGAN / GFPGAN (Task 2.4) and ReActor face swap
        # (Task 2.9) each get their OWN small MODEL_TABLE row so the Model
        # Manager accounts for their footprints separately -- acquiring one
        # never pulls the ~11GB Flux/Fill base into VRAM.
        "image_removebg", "image_upscale", "image_facerestore", "image_faceswap",
        # Video face swap (Task 7.2, §6.2/§6.3 "video face swap (ReActor)"): the
        # SAME base-independent ReActor + InsightFace + GFPGAN stack applied per
        # frame across a clip gets its OWN small row so acquiring it for Video
        # Studio does not load the ~11GB Flux base -- the Task-7.2 "runs without
        # any diffusion base loaded".
        "video_faceswap",
        # Virtual Staging structure extraction (Task 3.1): the controlnet_aux
        # MLSD/lineart + Depth-Anything-V2 preprocessors get their OWN small row
        # too, base-independent -- extracting a room's control maps never pulls
        # the ~8GB Flux Q5_K_S control base into VRAM.
        "image_structure",
        # Virtual Staging -- Place My Furniture (Task 3.3, §4.2b row "Place My
        # Furniture (masked)"): FLUX.1-Fill-dev GGUF Q5_K_S -- the stacked
        # (Fill inpaint + depth ControlNet + IP-Adapter) case the format rule
        # exists for. A SEPARATE base from image_control (dev Q5_K_S) and
        # image_inpaint (fp8 Fill).
        "image_place",
        # Optional Knowledge-Base visual packs (Task 0.13, §8.3) -- both flagged
        # OFF by default; ColQwen needs a MODEL_TABLE entry so the Model Manager
        # can drive its VLM-unload load-swap.
        "siglip", "colqwen",
        # Custom-Subject LoRA training (Task 2.7, §4.2b "Custom Subject --
        # training"): the FluxGym/kohya trainer subprocess gets its own row so
        # it can be acquired EXCLUSIVELY (the whole GPU for hours) and aborted
        # via its registered unloader (Release VRAM).
        "lora_train",
        # (RVC's `voice_conversion` and `voice_train` rows went with Convert
        # Voice on 2026-12-12, and TripoSR's `image_to_3d` with Image-to-3D the
        # same day.)
    }
    assert set(config.MODEL_TABLE.keys()) == expected_keys
    assert len(config.MODEL_TABLE) == 19


def test_visual_pack_specs_are_optional_and_flagged_off_by_default():
    # Task 0.13: both packs are optional and default OFF; the KB works without.
    assert config.MODEL_TABLE["siglip"].optional is True
    assert config.MODEL_TABLE["colqwen"].optional is True
    assert config.KB_SIGLIP_ENABLED is False
    assert config.KB_COLQWEN_ENABLED is False
    # ColQwen cannot co-reside with the VLM (~16GB); SigLIP is small/co-resident.
    assert config.MODEL_TABLE["colqwen"].vram_gb >= 15.0
    assert config.MODEL_TABLE["siglip"].vram_gb <= 1.0


def test_model_table_entries_are_well_formed():
    for key, spec in config.MODEL_TABLE.items():
        assert spec.key == key
        assert spec.job
        assert spec.model_id
        assert spec.format
        assert spec.engine
        assert isinstance(spec.vram_gb, float)
        assert spec.vram_gb >= 0.0
        assert spec.vram_note
        assert isinstance(spec.files, tuple)


def test_vlm_spec_transcribed_correctly():
    vlm = config.MODEL_TABLE["vlm"]
    assert vlm.model_id == "ggml-org/Qwen2.5-VL-7B-Instruct-GGUF"
    assert "Q4_K_M" in vlm.format and "mmproj" in vlm.format
    assert vlm.engine == "vlm"
    assert len(vlm.files) == 2
    assert any("mmproj" in f for f in vlm.files)


def test_image_split_matches_the_fp8_vs_gguf_rule():
    primary = config.MODEL_TABLE["image_primary"]
    control = config.MODEL_TABLE["image_control"]
    assert primary.model_id == "black-forest-labs/FLUX.1-dev"
    assert control.model_id == "city96/FLUX.1-dev-gguf"
    assert "fp8" in primary.format
    assert "GGUF" in control.format
    assert primary.engine == control.engine == "comfy"
    assert primary.gated is True


def test_optional_and_cpu_only_jobs_flagged_sensibly():
    assert config.MODEL_TABLE["tts_emotional"].optional is True
    assert config.MODEL_TABLE["embeddings"].vram_gb == 0.0


def test_every_model_spec_engine_has_a_component_mode_or_is_inprocess():
    known_engines = set(config.COMPONENT_MODE.keys()) | {"inprocess"}
    for spec in config.MODEL_TABLE.values():
        assert spec.engine in known_engines, (spec.key, spec.engine)


def test_idle_policy_timeouts_match_the_design_doc():
    # "When models load and unload": chatbot ~10 min, service ~5 min,
    # sweep every 30s (Task 0.5). These are the defaults -- each can be
    # shortened via its OFFLINE_AI_*_S env var for manual verification.
    assert config.CHATBOT_IDLE_UNLOAD_S == 10 * 60
    assert config.SERVICE_IDLE_UNLOAD_S == 5 * 60
    assert config.IDLE_SWEEP_INTERVAL_S == 30
    assert config.IDLE_SWEEP_INTERVAL_S < config.SERVICE_IDLE_UNLOAD_S


def test_xtts_licence_is_accepted_without_a_prompt():
    # KI-098: coqui-tts asks on stdin at every XTTS-v2 load unless this is set;
    # the owner accepted the CPML on 2026-12-15. Both launchers set it as well.
    assert os.environ["COQUI_TOS_AGREED"] == "1"
    root = Path(__file__).resolve().parent.parent
    assert "export COQUI_TOS_AGREED=1" in (root / "start_offline_ai.sh").read_text(encoding="utf-8")
    assert 'set "COQUI_TOS_AGREED=1"' in (root / "start_offline_ai.bat").read_text(encoding="utf-8")


def test_the_audio_estimates_match_the_card():
    """KI-165 (the owner's answer L, 2026-12-15): the meter's estimates for the
    audio engines follow machine 3's measurements -- ACE-Step ~8.1GB resident
    (8.34GB peak), XTTS-v2 2.0-2.2GB peak -- not the design's <4GB / ~5GB."""
    assert config.MODEL_TABLE["music"].vram_gb == 8.5
    assert config.MODEL_TABLE["tts"].vram_gb == 2.5
    assert config.AUDIO_STUDIO_ACE_CPU_OFFLOAD is False  # offload stays off
