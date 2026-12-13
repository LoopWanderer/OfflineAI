"""scripts/download_comfy_models.py -- the ComfyUI model manifest.

Checks the entries for the interior style LoRA and the CatVTON masker files, and that a download goes through the
optional model store (scripts/model_store.py). No network: the Hugging Face
download is faked.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from backend import config
from scripts import download_comfy_models as dcm
from scripts import model_store

REPO = Path(__file__).resolve().parent.parent
BY_KEY = {m.key: m for m in dcm.MANIFEST}


def test_keys_are_unique():
    assert len(BY_KEY) == len(dcm.MANIFEST)


def test_interior_style_lands_in_the_app_lora_store():
    entry = BY_KEY["interior_style"]
    recipe = json.loads((REPO / "backend/products/image_studio/virtual_staging/workflows"
                         / "multiview_lora.json").read_text(encoding="utf-8"))
    assert entry.name == recipe["70"]["inputs"]["lora_name"]
    assert entry.app_loras and dcm.APP_LORAS_DIR == Path(config.IMAGE_STUDIO_LORAS_DIR)
    assert entry.dest == Path(config.IMAGE_STUDIO_LORAS_DIR) / "interior_style.safetensors"
    assert json.loads(entry.sidecar)["trigger_word"] == "interior"


def test_catvton_masker_files_go_to_the_hf_cache():
    keys = [k for k in BY_KEY if k.startswith("catvton_") and k != "catvton_lora"]
    assert len(keys) == 5
    assert all(BY_KEY[k].hf_cache and BY_KEY[k].repo == "zhengchong/CatVTON" for k in keys)


def test_every_gguf_base_the_control_jobs_load_is_downloadable():
    """KI-106: the Q4_K_M out-of-memory fallback named files no downloader fetched,
    so the retry would fail on a missing model. Every GGUF the control jobs and
    their fallbacks swap into `unet_name` must have a manifest entry."""
    names = {m.name: m for m in dcm.MANIFEST if m.folder == "unet"}
    for setting in ("IMAGE_STUDIO_CN_Q5KS_UNET", "IMAGE_STUDIO_CN_Q4KM_UNET",
                    "IMAGE_STUDIO_PLACE_Q5KS_UNET", "IMAGE_STUDIO_PLACE_Q4KM_UNET"):
        assert getattr(config, setting) in names, setting


def test_the_q4km_fallbacks_come_from_repos_that_publish_them():
    dev, fill = BY_KEY["flux_q4km"], BY_KEY["fill_q4km"]
    assert (dev.repo, dev.filename, dev.group) == (
        "unsloth/FLUX.1-dev-GGUF", "flux1-dev-Q4_K_M.gguf", "core")
    # saved under the name the recipes swap in, not the repo's ggml-model-... name
    assert (fill.repo, fill.filename, fill.name, fill.group) == (
        "t8star/FLUX.1-Fill-dev-GGUF-Aix", "ggml-model-Q4_K_M.gguf",
        "flux1-fill-dev-Q4_K_M.gguf", "fill")
    assert fill.dest.name == config.IMAGE_STUDIO_PLACE_Q4KM_UNET


def test_a_renamed_download_lands_under_the_manifest_name(tmp_path, monkeypatch, fake_hub):
    repo = _sandbox(tmp_path, monkeypatch, store=True)
    dcm.download(BY_KEY["fill_q4km"])
    dest = repo / "engines/comfyui/ComfyUI/models/unet/flux1-fill-dev-Q4_K_M.gguf"
    assert dest.is_symlink() and dest.is_file()
    assert Path(dest.resolve()) == (tmp_path / "store/engines/comfyui/ComfyUI/models/unet"
                                    / "flux1-fill-dev-Q4_K_M.gguf")
    assert fake_hub[0][:2] == ("t8star/FLUX.1-Fill-dev-GGUF-Aix", "ggml-model-Q4_K_M.gguf")


@pytest.fixture()
def fake_hub(monkeypatch):
    """A huggingface_hub stand-in whose hf_hub_download writes a small file."""
    calls = []

    def hf_hub_download(repo, filename, local_dir=None):
        calls.append((repo, filename, local_dir))
        out = Path(local_dir) / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"w" * 64)
        return str(out)

    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download = hf_hub_download
    errors = types.ModuleType("huggingface_hub.errors")
    errors.GatedRepoError = type("GatedRepoError", (Exception,), {})
    errors.RepositoryNotFoundError = type("RepositoryNotFoundError", (Exception,), {})
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", errors)
    return calls


def _sandbox(tmp_path, monkeypatch, store: bool):
    repo = tmp_path / "repo"
    monkeypatch.setattr(model_store, "REPO_ROOT", repo)
    monkeypatch.setattr(model_store, "LOCAL_FILE", repo / "model_store.local")
    monkeypatch.delenv(model_store.ENV_VAR, raising=False)
    if store:
        monkeypatch.setenv(model_store.ENV_VAR, str(tmp_path / "store"))
    monkeypatch.setattr(dcm, "MODELS_DIR", repo / "engines/comfyui/ComfyUI/models")
    monkeypatch.setattr(dcm, "APP_LORAS_DIR", repo / "backend/products/image_studio/loras")
    return repo


def test_download_without_a_store_writes_in_place(tmp_path, monkeypatch, fake_hub):
    repo = _sandbox(tmp_path, monkeypatch, store=False)
    entry = BY_KEY["catvton_lora"]
    dcm.download(entry)
    dest = repo / "engines/comfyui/ComfyUI/models/loras/catvton-flux-lora.safetensors"
    assert dest.is_file() and not dest.is_symlink()


def test_download_with_a_store_links_the_file_and_writes_the_sidecar(tmp_path, monkeypatch, fake_hub):
    repo = _sandbox(tmp_path, monkeypatch, store=True)
    entry = BY_KEY["interior_style"]
    dcm.download(entry)
    dest = repo / "backend/products/image_studio/loras/interior_style.safetensors"
    assert dest.is_symlink() and dest.is_file()
    assert Path(dest.resolve()) == (tmp_path / "store/backend/products/image_studio/loras"
                                    / "interior_style.safetensors")
    # the download was staged on the store's disk, not the project's
    assert str(tmp_path / "store" / ".download") in str(fake_hub[0][2])
    sidecar = dest.with_suffix(".json")
    assert not sidecar.is_symlink() and json.loads(sidecar.read_text())["id"] == "interior_style"
    assert dcm.status(entry).startswith("TOO SMALL")  # the fake file is 64 bytes


def test_the_child_face_models_are_no_longer_downloaded():
    # The child-face mode, the only user of PuLID-Flux and its helpers, was removed
    # on 2026-12-12; the face-swap models stay.
    for key in ("pulid_flux", "antelopev2", "eva02_clip_l", "bisenet"):
        assert key not in BY_KEY, key
    assert {"inswapper", "buffalo_l", "retinaface_r50", "parsenet"} <= set(BY_KEY)


def test_the_storyforge_style_loras_are_no_longer_downloaded():
    # Storyforge Studio, the only user of the five illustration style LoRAs, was
    # removed on 2026-12-12; Virtual Staging's interior style LoRA stays.
    for key in ("style_realism", "style_cinematic", "style_pixar_3d", "style_anime", "style_vector"):
        assert key not in BY_KEY, key
    assert [m.key for m in dcm.MANIFEST if m.group == "styles"] == ["interior_style"]
    for name in ("flux_realism_lora.safetensors", "flux_cinematic_lora.safetensors",
                 "flux_pixar_3d_lora.safetensors", "flux_anime_lora.safetensors",
                 "flux_vector_lora.safetensors"):
        assert name not in config.COMFY_AUX_MODEL_FILES, name


def test_the_wan_gates_look_where_the_downloader_puts_the_wan_unet(tmp_path, monkeypatch):
    """KI-124: the staging sweep's and Video Studio's capability gates probed
    models_gguf/wan2.2-ti2v-5b-gguf-q8/, which nothing fills; the downloader puts the
    Wan UNet in ComfyUI's models/unet/, where the recipes load it. So on a machine
    with Wan installed both features said "isn't installed yet" (HTTP 409)."""
    from backend.products.image_studio.virtual_staging import multiview
    from backend.products.video_studio import service as video_service

    wan = BY_KEY["wan_ti2v_q8"]
    assert wan.name == config.IMAGE_STUDIO_SWEEP_WAN_UNET == config.VIDEO_STUDIO_WAN_UNET
    assert config.WAN22_VIDEO_GGUF_DIR == config.COMFYUI_DIR / "ComfyUI" / "models" / wan.folder

    folder = tmp_path / wan.folder
    monkeypatch.setattr(config, "WAN22_VIDEO_GGUF_DIR", folder)
    assert not multiview.wan_model_present() and not video_service.wan_model_present()
    folder.mkdir()
    (folder / wan.name).write_bytes(b"gguf")
    assert multiview.wan_model_present() and video_service.wan_model_present()


def test_reactors_nsfw_check_model_is_downloaded():
    """KI-150: ReActor's swap node runs an NSFW check that downloads its model on
    first use; offline the download fails, every image counts as unsafe and the
    swap returns a black image. All three files ReActor looks for must be in the
    manifest, in the folder ReActor reads them from."""
    reactor_files = ("config.json", "model.safetensors", "preprocessor_config.json")
    entries = [m for m in dcm.MANIFEST if m.repo == "AdamCodd/vit-base-nsfw-detector"]
    assert sorted(m.name for m in entries) == sorted(reactor_files)
    for m in entries:
        assert m.group == "faces" and not (m.hf_cache or m.app_loras or m.url)
        assert m.dest == dcm.MODELS_DIR / "nsfw_detector" / "vit-base-nsfw-detector" / m.name
