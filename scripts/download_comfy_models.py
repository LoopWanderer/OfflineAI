#!/usr/bin/env python
"""download_comfy_models.py -- fetch the ComfyUI model files the image/video
recipes reference, into engines/comfyui/ComfyUI/models/<folder>/<name>.

Companion to scripts/download_all.py (which fetches the VLM / embeddings /
whisper caches). Every recipe under backend/products/**/workflows/*.json loads
its weights BY FILENAME; this manifest maps each of those filenames to where it
is published and the ComfyUI models/ folder it must land in, renaming on the way
when the published name differs.

Run on a networked machine (dev / bring-up); the result copies verbatim to an
offline box with the rest of engines/comfyui/.

    python scripts/download_comfy_models.py --list            # plan + on-disk status
    python scripts/download_comfy_models.py --group core      # download a group
    python scripts/download_comfy_models.py --only ae --only clip_l
    python scripts/download_comfy_models.py --check           # status only, exit 1 if missing

On a machine whose project disk is short of space, configure a model store
(scripts/model_store.py: OFFLINE_AI_MODEL_STORE or <repo>/model_store.local) and
new downloads are written there, with a symlink at the path below.

Gated entries (Black Forest Labs' repos) need a Hugging Face account that has
accepted the model license, logged in with
    HF_HOME=<repo>/hf_home env/bin/hf auth login
LICENSES: FLUX.1-dev and everything derived from it (fp8 / GGUF conversions,
Fill, the ControlNets / IP-Adapter / PuLID trained for it) are under the
FLUX.1-dev NON-COMMERCIAL license. See docs/MODEL_SOURCES.md.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts import model_store  # noqa: E402

MODELS_DIR = Path(
    os.environ.get(
        "OFFLINE_AI_COMFY_MODELS_DIR",
        str(REPO_ROOT / "engines" / "comfyui" / "ComfyUI" / "models"),
    )
)

# The app's shared LoRA store (config.IMAGE_STUDIO_LORAS_DIR). ComfyUI reads it
# through engines/comfyui/ComfyUI/extra_model_paths.yaml (written by
# scripts/setup_comfyui_linux.sh), so a LoRA the app picks from the store by
# filename (staging style LoRAs, trained/uploaded subjects) lives here.
APP_LORAS_DIR = Path(
    os.environ.get(
        "OFFLINE_AI_IMAGE_STUDIO_LORAS_DIR",
        str(REPO_ROOT / "backend" / "products" / "image_studio" / "loras"),
    )
)


@dataclass(frozen=True)
class ComfyModel:
    key: str
    group: str          # core | fill | control | reference | tools | faces | preproc | tryon | styles | video
    folder: str         # ComfyUI models/ sub-folder
    name: str           # filename the recipes reference
    repo: str           # Hugging Face repo id
    filename: str       # path of the file inside the repo
    approx_gb: float
    license: str
    gated: bool = False
    note: str = ""
    url: str = ""       # direct download (e.g. an official GitHub release) instead of the HF repo
    unzip: bool = False # url is a .zip extracted into dest.parent; `name` is one file it contains
    unzip_root: str = ""  # with unzip: extract into models/<unzip_root> instead (zips with their own top folder)
    hf_cache: bool = False  # fetch into the shared HF cache (HF_HOME), for node packs that call
                            # hf_hub_download themselves and, offline, read it from there
    app_loras: bool = False  # lands in the app's shared LoRA store (APP_LORAS_DIR), not models/
    sidecar: str = ""   # with app_loras: JSON written beside it as <stem>.json (label, trigger word)

    @property
    def dest(self) -> Path:
        if self.hf_cache:
            return _hf_cached_path(self.repo, self.filename)
        if self.app_loras:
            return APP_LORAS_DIR / self.name
        return MODELS_DIR / self.folder / self.name

    @property
    def where(self) -> str:
        if self.hf_cache:
            return f"HF cache {self.repo}/{self.filename}"
        if self.app_loras:
            return f"app LoRA store/{self.name}"
        return f"models/{self.folder}/{self.name}"


def _hf_cached_path(repo: str, filename: str) -> Path:
    """Where the HF cache holds repo/filename (huggingface_hub reads HF_HOME when
    first imported, so main() sets it before anything calls this)."""
    from huggingface_hub import try_to_load_from_cache

    hit = try_to_load_from_cache(repo, filename)
    if isinstance(hit, str):
        return Path(hit)
    return _hf_repo_dir(repo) / "not-downloaded" / filename


def _hf_repo_dir(repo: str) -> Path:
    """The repo's models--org--name folder in the HF cache."""
    return Path(os.environ.get("HF_HOME", REPO_ROOT / "hf_home")) / "hub" / ("models--" + repo.replace("/", "--"))


# comfyui_controlnet_aux's default checkpoint folder, relative to MODELS_DIR.
_AUX_CKPTS = "../custom_nodes/comfyui_controlnet_aux/ckpts"

MANIFEST: tuple[ComfyModel, ...] = (
    # --- core: plain Flux generation (fp8) + the control-heavy base (Q5_K_S) ---
    ComfyModel("flux_fp8", "core", "unet", "flux1-dev-fp8.safetensors",
               "Kijai/flux-fp8", "flux1-dev-fp8.safetensors", 11.9,
               "FLUX.1-dev Non-Commercial", note="fp8 (e4m3fn) diffusion model only"),
    ComfyModel("flux_q5ks", "core", "unet", "flux1-dev-Q5_K_S.gguf",
               "city96/FLUX.1-dev-gguf", "flux1-dev-Q5_K_S.gguf", 8.3,
               "FLUX.1-dev Non-Commercial"),
    # The Q5_K_S -> Q4_K_M out-of-memory fallback of the control recipes (sketch,
    # style, child face, staging, multiview: config.IMAGE_STUDIO_CN_Q4KM_UNET).
    # city96 publishes no Q4_K_M (KI-106); unsloth's has the same GGUF layout.
    ComfyModel("flux_q4km", "core", "unet", "flux1-dev-Q4_K_M.gguf",
               "unsloth/FLUX.1-dev-GGUF", "flux1-dev-Q4_K_M.gguf", 6.93,
               "FLUX.1-dev Non-Commercial", note="OOM fallback for the Q5_K_S control recipes"),
    ComfyModel("t5_q5km", "core", "clip", "t5-v1_1-xxl-encoder-Q5_K_M.gguf",
               "city96/t5-v1_1-xxl-encoder-gguf", "t5-v1_1-xxl-encoder-Q5_K_M.gguf", 3.4,
               "Apache-2.0"),
    ComfyModel("clip_l", "core", "clip", "clip_l.safetensors",
               "comfyanonymous/flux_text_encoders", "clip_l.safetensors", 0.25, "MIT (OpenAI CLIP)"),
    ComfyModel("ae", "core", "vae", "ae.safetensors",
               "black-forest-labs/FLUX.1-dev", "ae.safetensors", 0.34,
               "FLUX.1-dev Non-Commercial", gated=True),
    # --- fill: inpaint / outpaint / try-on / masked placement ---
    ComfyModel("fill_fp8", "fill", "unet", "flux1-fill-dev-fp8.safetensors",
               "boricuapab/flux1-fill-dev-fp8", "flux1-fill-dev-fp8.safetensors", 11.9,
               "FLUX.1-dev Non-Commercial", gated=True),
    # The Fill GGUF for the stacked place-furniture / touch-up recipes (Fill +
    # IP-Adapter + ControlNet would not fit 16GB on fp8). The repo first named in
    # config.MODEL_TABLE (QuantStack/FLUX.1-Fill-dev-GGUF) does not exist.
    ComfyModel("fill_q5ks", "fill", "unet", "flux1-fill-dev-Q5_K_S.gguf",
               "YarvixPA/FLUX.1-Fill-dev-GGUF", "flux1-fill-dev-Q5_K_S.gguf", 8.29,
               "FLUX.1-dev Non-Commercial"),
    # Its Q5_K_S -> Q4_K_M out-of-memory fallback (place furniture, the staging
    # touch-up: config.IMAGE_STUDIO_PLACE_Q4KM_UNET). YarvixPA publishes no Q4_K_M
    # (KI-106); this one, by the ComfyUI workflow author T8star-Aix, is a real Fill
    # model (384 input channels) in the same GGUF layout. Its card states no
    # licence; the FLUX.1-dev Non-Commercial licence covers the weights.
    ComfyModel("fill_q4km", "fill", "unet", "flux1-fill-dev-Q4_K_M.gguf",
               "t8star/FLUX.1-Fill-dev-GGUF-Aix", "ggml-model-Q4_K_M.gguf", 6.94,
               "FLUX.1-dev Non-Commercial", note="OOM fallback for the Fill Q5_K_S recipes"),
    # --- tryon: the CatVTON-Flux LoRA that tryon.json's `Apply CatVTON LoRA`
    # (LoraLoaderModelOnly) puts on the Fill base: Image Studio's Try-on and
    # Atelier's Clothes Designer. Published by the CatVTON-Flux authors
    # (github.com/nftblackmagic/catvton-flux) as diffusers LoRA weights; renamed
    # to the name config.IMAGE_STUDIO_TRYON_LORA expects.
    ComfyModel("catvton_lora", "tryon", "loras", "catvton-flux-lora.safetensors",
               "xiaozaa/catvton-flux-lora-alpha", "pytorch_lora_weights.safetensors", 0.72,
               "CC BY-NC-SA 2.0 (non-commercial)", note="CatVTON-Flux LoRA for FLUX.1-Fill-dev"),
    # The automatic try-on mask's human parsing (tryon_mask.json, KI-049): the
    # DensePose R50-FPN checkpoint + its two configs and the two SCHP parsers
    # (ATR, LIP) that CatVTON's AutoMasker combines. The CatVTON node pack
    # (pzc163/Comfyui-CatVTON, docs/COMFYUI_CUSTOM_NODES.md) reads them with
    # snapshot_download("zhengchong/CatVTON"), so they go into the shared HF cache;
    # offline, a partial snapshot of just these folders is enough.
    *(ComfyModel(key, "tryon", "", Path(filename).name, "zhengchong/CatVTON", filename, gb,
                 "CC BY-NC-SA 4.0 (non-commercial)", hf_cache=True)
      for key, filename, gb in (
          ("catvton_densepose", "DensePose/model_final_162be9.pkl", 0.256),
          ("catvton_densepose_cfg", "DensePose/densepose_rcnn_R_50_FPN_s1x.yaml", 1.8e-7),
          ("catvton_densepose_base_cfg", "DensePose/Base-DensePose-RCNN-FPN.yaml", 1.5e-6),
          ("catvton_schp_atr", "SCHP/exp-schp-201908301523-atr.pth", 0.267),
          ("catvton_schp_lip", "SCHP/exp-schp-201908261155-lip.pth", 0.267),
      )),
    # --- styles: Storyforge's five illustration style LoRAs (config.STORYFORGE_STYLES,
    # whose `trigger` and `strength` follow each model card) and the interior
    # style LoRA Virtual Staging's style presets / multiview can attach. All are
    # FLUX.1-dev LoRAs; ComfyUI 0.47 loads both the XLabs and kohya formats.
    ComfyModel("style_realism", "styles", "loras", "flux_realism_lora.safetensors",
               "XLabs-AI/flux-lora-collection", "realism_lora_comfy_converted.safetensors", 0.0224,
               "FLUX.1-dev Non-Commercial", note="no trigger word"),
    ComfyModel("style_cinematic", "styles", "loras", "flux_cinematic_lora.safetensors",
               "alvdansen/flux_film_foto", "araminta_k_flux_film_foto.safetensors", 0.344,
               "CreativeML OpenRAIL-M", note="film look; trigger 'flmft photo style'"),
    ComfyModel("style_pixar_3d", "styles", "loras", "flux_pixar_3d_lora.safetensors",
               "prithivMLmods/Canopus-Pixar-3D-Flux-LoRA", "Canopus-Pixar-3D-FluxDev-LoRA.safetensors",
               0.613, "CreativeML OpenRAIL-M", note="trigger 'Pixar 3D'"),
    ComfyModel("style_anime", "styles", "loras", "flux_anime_lora.safetensors",
               "XLabs-AI/flux-lora-collection", "anime_lora_comfy_converted.safetensors", 0.0448,
               "FLUX.1-dev Non-Commercial", note="no trigger word ('anime' in the prompt)"),
    ComfyModel("style_vector", "styles", "loras", "flux_vector_lora.safetensors",
               "Shakker-Labs/FLUX.1-dev-LoRA-Vector-Journey", "FLUX-dev-lora-Vector-Journey.safetensors",
               0.613, "FLUX.1-dev Non-Commercial",
               note="trigger 'artistic style blends reality and illustration elements.'"),
    # multiview_lora.json's default lora_name. Lives in the app's shared store,
    # because staging attaches a style LoRA only when the store has the file
    # (staging.resolve_style_lora). The model card states no license.
    ComfyModel("interior_style", "styles", "", "interior_style.safetensors",
               "SedatAl/Interior-Flux-Lora", "interior-lora.safetensors", 0.0794,
               "none stated on the model card (personal use only)", app_loras=True,
               note="trigger 'interior'",
               sidecar='{"id": "interior_style", "label": "Interior style (SedatAl/Interior-Flux-Lora)", '
                       '"trigger_word": "interior", "kind": "style", "source": "downloaded"}'),
    # --- control: sketch / style-CN / staging structure ---
    ComfyModel("cn_union_pro2_fp8", "control", "controlnet",
               "FLUX.1-dev-ControlNet-Union-Pro-2.0-fp8.safetensors",
               "ABDALLALSWAITI/FLUX.1-dev-ControlNet-Union-Pro-2.0-fp8",
               "diffusion_pytorch_model.safetensors", 2.14, "FLUX.1-dev Non-Commercial"),
    ComfyModel("mistoline", "control", "controlnet", "mistoline_flux.dev_v1.safetensors",
               "TheMistoAI/MistoLine_Flux.dev", "mistoline_flux.dev_v1.safetensors", 2.79,
               "FLUX.1-dev Non-Commercial"),
    # --- reference: IP-Adapter ---
    ComfyModel("flux_ip_adapter", "reference", "xlabs/ipadapters", "flux-ip-adapter.safetensors",
               "XLabs-AI/flux-ip-adapter", "ip_adapter.safetensors", 1.0,
               "FLUX.1-dev Non-Commercial"),
    ComfyModel("flux_ip_adapter_v2", "reference", "xlabs/ipadapters", "flux-ip-adapter-v2.safetensors",
               "XLabs-AI/flux-ip-adapter-v2", "ip_adapter.safetensors", 1.1,
               "FLUX.1-dev Non-Commercial",
               note="16 image tokens, same nodes as v1; Generate's reference mode "
                    "(config.IMAGE_STUDIO_GEN_IP_ADAPTER, KI-089)"),
    ComfyModel("clip_vision_l", "reference", "clip_vision", "clip_vision_l.safetensors",
               "openai/clip-vit-large-patch14", "model.safetensors", 1.7, "MIT"),
    # --- tools: base-independent Edit tools ---
    ComfyModel("realesrgan_x4", "tools", "upscale_models", "RealESRGAN_x4plus.pth",
               "lllyasviel/Annotators", "RealESRGAN_x4plus.pth", 0.07, "BSD-3-Clause"),
    ComfyModel("realesrgan_x2", "tools", "upscale_models", "RealESRGAN_x2plus.pth",
               "xinntao/Real-ESRGAN (GitHub release v0.2.1)", "RealESRGAN_x2plus.pth", 0.067,
               "BSD-3-Clause",
               url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"),
    # ReActorRestoreFace's face detector. ReActor fetches it from GitHub on first
    # use (models/facedetection/), which fails on an offline machine.
    ComfyModel("retinaface_r50", "tools", "facedetection", "detection_Resnet50_Final.pth",
               "xinntao/facexlib (GitHub release v0.1.0)", "detection_Resnet50_Final.pth", 0.109,
               "MIT",
               url="https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth"),
    # ...and its face-parsing net (same first-use GitHub fetch, seen on the
    # real Linux bring-up run of facerestore.json).
    ComfyModel("parsenet", "tools", "facedetection", "parsing_parsenet.pth",
               "sczhou/CodeFormer (GitHub release v0.1.0)", "parsing_parsenet.pth", 0.085,
               "S-Lab License 1.0 (non-commercial)",
               url="https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/parsing_parsenet.pth"),
    ComfyModel("gfpgan_14", "tools", "facerestore_models", "GFPGANv1.4.pth",
               "gmk123/GFPGAN", "GFPGANv1.4.pth", 0.35, "Apache-2.0 (GFPGAN)"),
    # ComfyUI_BiRefNet_ll registers models/BiRefNet (case matters on Linux).
    ComfyModel("birefnet", "tools", "BiRefNet", "BiRefNet.safetensors",
               "ZhengPeng7/BiRefNet", "model.safetensors", 0.44, "MIT"),
    # --- faces: face swap / child-face identity blend ---
    ComfyModel("inswapper", "faces", "insightface", "inswapper_128.onnx",
               "ezioruan/inswapper_128.onnx", "inswapper_128.onnx", 0.55,
               "non-commercial research (InsightFace)"),
    # InsightFace analysis pack ReActor's face swap detects faces with. ReActor
    # downloads + unzips it on first use; pre-fetch it for offline machines.
    ComfyModel("buffalo_l", "faces", "insightface/models/buffalo_l", "det_10g.onnx",
               "Gourieff/ReActor (HF dataset, models/buffalo_l.zip)", "models/buffalo_l.zip", 0.016,
               "non-commercial research (InsightFace)", unzip=True,
               url="https://huggingface.co/datasets/Gourieff/ReActor/resolve/main/models/buffalo_l.zip"),
    ComfyModel("pulid_flux", "faces", "pulid", "pulid_flux_v0.9.1.safetensors",
               "guozinan/PuLID", "pulid_flux_v0.9.1.safetensors", 1.1, "Apache-2.0"),
    # PuLID-Flux's two extra models (KI-071). AntelopeV2: the face analysis pack
    # its InsightFace loader opens from models/insightface/models/antelopev2/ (the
    # source its README names; the zip has its own antelopev2/ folder).
    # EVA02-CLIP-L-336: its EVA-CLIP loader calls hf_hub_download itself, so the
    # file goes into the shared HF cache that ComfyUI runs with (HF_HOME, offline).
    ComfyModel("antelopev2", "faces", "insightface/models/antelopev2", "glintr100.onnx",
               "MonsterMMORPG/tools (antelopev2.zip)", "antelopev2.zip", 0.26,
               "non-commercial research (InsightFace)", unzip=True, unzip_root="insightface/models",
               url="https://huggingface.co/MonsterMMORPG/tools/resolve/main/antelopev2.zip"),
    ComfyModel("eva02_clip_l", "faces", "", "EVA02_CLIP_L_336_psz14_s6B.pt",
               "QuanSun/EVA-CLIP", "EVA02_CLIP_L_336_psz14_s6B.pt", 0.86, "MIT", hf_cache=True),
    # PuLID-Flux's face helper (the pip facexlib, not ReActor's copy) also loads the
    # BiSeNet face parser. scripts/patches/ComfyUI-PuLID-Flux-comfy047.patch points
    # it at models/facedetection/, where the retinaface_r50 + parsenet entries
    # above already land; without the patch facexlib fetches all three from GitHub
    # into its own package folder on first use (KI-119).
    ComfyModel("bisenet", "faces", "facedetection", "parsing_bisenet.pth",
               "xinntao/facexlib (GitHub release v0.2.0)", "parsing_bisenet.pth", 0.053, "MIT",
               url="https://github.com/xinntao/facexlib/releases/download/v0.2.0/parsing_bisenet.pth"),
    # --- video: Wan2.2 TI2V-5B (Video Studio Style, Virtual Staging's sweep clip) ---
    ComfyModel("wan_ti2v_q8", "video", "unet", "wan2.2-ti2v-5b-Q8_0.gguf",
               "QuantStack/Wan2.2-TI2V-5B-GGUF", "Wan2.2-TI2V-5B-Q8_0.gguf", 5.4, "Apache-2.0"),
    ComfyModel("umt5_q8", "video", "clip", "umt5-xxl-encoder-Q8_0.gguf",
               "city96/umt5-xxl-encoder-gguf", "umt5-xxl-encoder-Q8_0.gguf", 6.04, "Apache-2.0"),
    ComfyModel("wan_vae", "video", "vae", "wan2.2_vae.safetensors",
               "Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/vae/wan2.2_vae.safetensors", 1.41,
               "Apache-2.0"),
    # --- preproc: comfyui_controlnet_aux checkpoints for the AIO_Preprocessor
    # names the recipes use. The pack downloads them on first use into
    # custom_nodes/comfyui_controlnet_aux/ckpts/<repo>/<file>, which fails
    # offline (HF_HUB_OFFLINE=1; seen on the real reference-guided run).
    # Canny and Scribble need no model.
    *(ComfyModel(key, "preproc", _AUX_CKPTS + "/" + repo, name, repo, name, gb, lic)
      for key, repo, name, gb, lic in (
          ("aux_depth_v2_l", "depth-anything/Depth-Anything-V2-Large",
           "depth_anything_v2_vitl.pth", 1.34, "CC-BY-NC-4.0"),
          ("aux_hed", "lllyasviel/Annotators", "ControlNetHED.pth", 0.029, "Apache-2.0 (HED)"),
          ("aux_mlsd", "lllyasviel/Annotators", "mlsd_large_512_fp32.pth", 0.0063, "Apache-2.0 (M-LSD)"),
          ("aux_lineart", "lllyasviel/Annotators", "sk_model.pth", 0.017, "MIT (informative-drawings)"),
          ("aux_lineart_coarse", "lllyasviel/Annotators", "sk_model2.pth", 0.017, "MIT (informative-drawings)"),
          ("aux_openpose_body", "lllyasviel/Annotators", "body_pose_model.pth", 0.21,
           "non-commercial (CMU OpenPose)"),
          ("aux_openpose_hand", "lllyasviel/Annotators", "hand_pose_model.pth", 0.15,
           "non-commercial (CMU OpenPose)"),
          ("aux_openpose_face", "lllyasviel/Annotators", "facenet.pth", 0.15,
           "non-commercial (CMU OpenPose)"),
      )),
)

GROUPS = sorted({m.group for m in MANIFEST})


def status(m: ComfyModel) -> str:
    if not m.dest.is_file():
        return "MISSING"
    size = m.dest.stat().st_size / 1e9
    if size < m.approx_gb * 0.8:
        return f"TOO SMALL ({size:.2f}GB, expect ~{m.approx_gb}GB)"
    return f"OK ({size:.2f}GB)"


def _download_url(m: ComfyModel, staging: Path) -> Path:
    import urllib.request

    staging.mkdir(parents=True, exist_ok=True)
    path = staging / (Path(m.url).name if m.unzip else m.name)
    with urllib.request.urlopen(m.url, timeout=60) as resp, open(path, "wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    return path


def download(m: ComfyModel) -> None:
    """Fetch one entry to m.dest, or, with a model store configured, into the
    store with a symlink at m.dest (scripts/model_store.py)."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    if m.hf_cache:
        # The whole models--org--name folder moves to the store as one unit, so
        # the cache's own relative snapshot -> blob links keep working.
        model_store.place(_hf_repo_dir(m.repo), is_dir=True)
        try:
            hf_hub_download(m.repo, m.filename)
        except (GatedRepoError, RepositoryNotFoundError) as exc:
            raise SystemExit(f"[{m.key}] {m.repo} refused the download ({type(exc).__name__}).") from exc
        return
    staging = model_store.staging_dir(MODELS_DIR / ".download" / m.key)
    if m.url:
        path = _download_url(m, staging)
        if m.unzip:
            import zipfile

            extract_to = model_store.place(MODELS_DIR / m.unzip_root if m.unzip_root else m.dest.parent,
                                           is_dir=True)
            with zipfile.ZipFile(path) as zf:
                zf.extractall(extract_to)
        else:
            shutil.move(path, model_store.place(m.dest))
        shutil.rmtree(staging, ignore_errors=True)
        return
    try:
        path = hf_hub_download(m.repo, m.filename, local_dir=staging)
    except (GatedRepoError, RepositoryNotFoundError) as exc:
        raise SystemExit(
            f"[{m.key}] {m.repo} refused the download ({type(exc).__name__}). "
            f"Gated repo: accept the license on https://huggingface.co/{m.repo} "
            f"and log in: HF_HOME={REPO_ROOT / 'hf_home'} env/bin/hf auth login"
        ) from exc
    shutil.move(path, model_store.place(m.dest))
    shutil.rmtree(staging, ignore_errors=True)
    if m.sidecar:
        m.dest.with_suffix(".json").write_text(m.sidecar + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--group", action="append", choices=GROUPS, help="download a group (repeatable)")
    ap.add_argument("--only", action="append", metavar="KEY", help="download one entry (repeatable)")
    ap.add_argument("--list", action="store_true", help="print the plan + on-disk status")
    ap.add_argument("--check", action="store_true", help="status only; exit 1 if any selected file is missing")
    args = ap.parse_args(argv)

    # Downloads need the network; the app's offline switches must not block it.
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.setdefault("HF_HOME", str(REPO_ROOT / "hf_home"))

    selected = [
        m for m in MANIFEST
        if (not args.group and not args.only)
        or (args.group and m.group in args.group)
        or (args.only and m.key in args.only)
    ]
    if args.only:
        unknown = set(args.only) - {m.key for m in MANIFEST}
        if unknown:
            ap.error(f"unknown key(s) {sorted(unknown)}; known: {[m.key for m in MANIFEST]}")

    if args.list or args.check:
        missing = 0
        for m in selected:
            st = status(m)
            missing += not st.startswith("OK")
            gate = " [GATED]" if m.gated else ""
            print(f"{m.group:9s} {m.key:18s} {st:32s} {m.where}  <- {m.repo}{gate}  ({m.license})")
        print(f"models dir: {MODELS_DIR}")
        print(model_store.describe())
        return 1 if (args.check and missing) else 0

    if not args.group and not args.only:
        ap.error("choose --group/--only (or --list / --check)")
    print(model_store.describe(), flush=True)
    for m in selected:
        if status(m).startswith("OK"):
            print(f"[{m.key}] already present -- skip")
            continue
        print(f"[{m.key}] {m.repo}/{m.filename} -> {m.where} (~{m.approx_gb}GB)", flush=True)
        download(m)
        print(f"[{m.key}] {status(m)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
