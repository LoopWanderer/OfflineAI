# Model Sources & Licenses

Where every model file comes from, where it goes, and under what license. The download scripts are
the source of truth; this page explains them.

| Script | What it fetches | Where it goes |
|---|---|---|
| `scripts/download_all.py --phase N` | VLM (Qwen2.5-VL GGUF + mmproj), bge-m3, faster-whisper | `models_gguf/`, `hf_home/` |
| `scripts/download_comfy_models.py --group G` | every file the ComfyUI recipes load by name | `engines/comfyui/ComfyUI/models/<folder>/` |

All of these folders are gitignored. `--list` / `--check-only` print on-disk status at any time.

## Licensing (read before shipping anything)

- **FLUX.1-dev Non-Commercial license** covers the FLUX.1-dev base in every format (fp8, GGUF),
  FLUX.1-Fill-dev, the FLUX VAE as distributed in the FLUX.1-dev repo, and the add-ons trained for
  FLUX.1-dev (ControlNet Union Pro 2.0, MistoLine, XLabs IP-Adapter). **Non-commercial use only.**
  The design (`01_PROJECT_DESIGN.md`) accepts this for a personal, single-user install.
- The official Black Forest Labs repos are **gated**. Accept the license on the model page with a
  Hugging Face account, then log in so the scripts can use your token:
  `HF_HOME=$PWD/hf_home env/bin/hf auth login` (Windows: `set HF_HOME=%CD%\hf_home` then
  `env\Scripts\hf auth login`).
- **InSwapper (`inswapper_128.onnx`)** and the InsightFace **`buffalo_l`** pack are released by InsightFace for non-commercial research only.
- **Also non-commercial:** Depth-Anything-V2-Large (CC-BY-NC-4.0; the Small model is Apache-2.0),
  the CMU OpenPose weights (`body_pose_model.pth`, `hand_pose_model.pth`, `facenet.pth`) and
  CodeFormer's `parsing_parsenet.pth` (S-Lab License 1.0).
- The fp8 Fill file comes from the third-party repo `boricuapab/flux1-fill-dev-fp8`, which has its
  own license gate: accept it as well as the two Black Forest Labs pages.
- Qwen2.5-VL-7B: Apache-2.0. bge-m3, faster-whisper, BiRefNet, Real-ESRGAN, GFPGAN, PuLID, T5,
  CLIP: permissive (MIT / Apache-2.0 / BSD).

## Text, retrieval and speech (`download_all.py`)

| Key | Repo | Files | Size |
|---|---|---|---|
| vlm | `ggml-org/Qwen2.5-VL-7B-Instruct-GGUF` | `Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf` + `mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf` (saved as `Qwen2.5-VL-7B-Instruct-mmproj-f16.gguf`) | 4.7 + 1.35 GB |
| embeddings | `BAAI/bge-m3` | snapshot | 2.2 GB |
| stt | `Systran/faster-whisper-large-v3` | snapshot | 3.1 GB |

The previously listed repo `bartowski/Qwen2.5-VL-7B-Instruct-GGUF` doesn't exist (KI-082).

## ComfyUI models (`download_comfy_models.py`)

| Group | Recipe filename → `models/` folder | Source repo (file) | Size | Gated |
|---|---|---|---|---|
| core | `unet/flux1-dev-fp8.safetensors` | `Kijai/flux-fp8` | 11.9 GB | no |
| core | `unet/flux1-dev-Q5_K_S.gguf` | `city96/FLUX.1-dev-gguf` | 8.3 GB | no |
| core | `clip/t5-v1_1-xxl-encoder-Q5_K_M.gguf` | `city96/t5-v1_1-xxl-encoder-gguf` | 3.4 GB | no |
| core | `clip/clip_l.safetensors` | `comfyanonymous/flux_text_encoders` | 0.25 GB | no |
| core | `vae/ae.safetensors` | `black-forest-labs/FLUX.1-dev` | 0.34 GB | **yes** |
| fill | `unet/flux1-fill-dev-fp8.safetensors` | `boricuapab/flux1-fill-dev-fp8` | 11.9 GB | **yes** |
| control | `controlnet/FLUX.1-dev-ControlNet-Union-Pro-2.0-fp8.safetensors` | `ABDALLALSWAITI/FLUX.1-dev-ControlNet-Union-Pro-2.0-fp8` (`diffusion_pytorch_model.safetensors`) | 2.14 GB | no |
| control | `controlnet/mistoline_flux.dev_v1.safetensors` | `TheMistoAI/MistoLine_Flux.dev` | 2.79 GB | no |
| reference | `xlabs/ipadapters/flux-ip-adapter.safetensors` | `XLabs-AI/flux-ip-adapter` (`ip_adapter.safetensors`) | 0.98 GB | no |
| reference | `clip_vision/clip_vision_l.safetensors` | `openai/clip-vit-large-patch14` (`model.safetensors`) | 1.71 GB | no |
| tools | `upscale_models/RealESRGAN_x4plus.pth` | `lllyasviel/Annotators` | 0.07 GB | no |
| tools | `facerestore_models/GFPGANv1.4.pth` | `gmk123/GFPGAN` | 0.35 GB | no |
| tools | `RealESRGAN_x2plus.pth` → `upscale_models/` | official GitHub release `xinntao/Real-ESRGAN` v0.2.1 | 0.07 GB | no |
| tools | `facedetection/detection_Resnet50_Final.pth` (ReActor face-restore detector) | official GitHub release `xinntao/facexlib` v0.1.0 | 0.11 GB | no |
| tools | `facedetection/parsing_parsenet.pth` (ReActor face-restore parsing net) | official GitHub release `sczhou/CodeFormer` v0.1.0 | 0.09 GB | no |
| tools | `BiRefNet/BiRefNet.safetensors` (capital `BiRefNet/`: the node pack's folder; case matters on Linux) | `ZhengPeng7/BiRefNet` (`model.safetensors`) | 0.44 GB | no |
| faces | `insightface/inswapper_128.onnx` | `ezioruan/inswapper_128.onnx` | 0.55 GB | no |
| faces | `insightface/models/buffalo_l/` (ReActor face detection; unzipped) | HF dataset `Gourieff/ReActor` (`models/buffalo_l.zip`) | 0.34 GB | no |
| faces | `pulid/pulid_flux_v0.9.1.safetensors` | `guozinan/PuLID` | 1.14 GB | no |
| preproc | `depth_anything_v2_vitl.pth` → `custom_nodes/comfyui_controlnet_aux/ckpts/depth-anything/Depth-Anything-V2-Large/` (Depth-Anything-V2 preprocessor) | `depth-anything/Depth-Anything-V2-Large` | 1.34 GB | no |
| preproc | `ControlNetHED.pth`, `mlsd_large_512_fp32.pth`, `sk_model.pth`, `sk_model2.pth`, `body_pose_model.pth`, `hand_pose_model.pth`, `facenet.pth` → `custom_nodes/comfyui_controlnet_aux/ckpts/lllyasviel/Annotators/` (HED, M-LSD, LineArt, OpenPose preprocessors) | `lllyasviel/Annotators` | 0.58 GB total | no |

The `preproc` files land in the controlnet_aux pack's own `ckpts/` folder, which is where it looks before trying to download (KI-087). Canny and Scribble need no model.

Entries with a direct URL (GitHub releases, the ReActor zip) are fetched with `urllib` instead of the HF hub; the zip is extracted in place.

**Not yet in any downloader** (see KI-085). The recipes reference some of these by name, and `scripts/check_workflows.py` reports them as "not in options": `flux_pixar_3d_lora.safetensors` (Storyforge style LoRA), `interior_style.safetensors` (multiview style LoRA), FLUX.1-Fill-dev Q5_K_S GGUF (`flux1-fill-dev-Q5_K_S.gguf`,
used by the stacked place-furniture recipe), CatVTON-Flux LoRA, the SCHP human-parsing checkpoint,
EVA-CLIP / AntelopeV2 for PuLID, Wan2.2 TI2V-5B GGUF + VAE + UMT5 encoder, XTTS-v2, RVC + its
assets, ACE-Step, TripoSR, and FluxGym. (MediaPipe, MuseTalk, MimicMotion and the SER/FER
classifiers are no longer needed: their features were removed on 2026-12-08.)

The fp8 and GGUF conversions come from community repos because Black Forest Labs publishes only
the full-precision (bf16) weights. They're the standard conversions used with ComfyUI and are under
the same FLUX.1-dev license. Size checks guard against truncated downloads; checksums can be added
to the manifest if you want stronger integrity guarantees.
