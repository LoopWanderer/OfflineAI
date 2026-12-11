# Model Sources & Licenses

Where every model file comes from, where it goes, and under what license. The download scripts are
the source of truth; this page explains them.

| Script | What it fetches | Where it goes |
|---|---|---|
| `scripts/download_all.py --phase N [--packs] [--only KEY]` | VLM (Qwen2.5-VL GGUF + mmproj), bge-m3, faster-whisper; FluxGym's T5; TripoSR; XTTS-v2, RVC assets, ACE-Step; with `--packs` the optional SigLIP-2, ColQwen2.5 and Higgs Audio v2 | `models_gguf/`, `hf_home/`, `engines/fluxgym/models/`, `engines/rvc/assets/` |
| `scripts/download_comfy_models.py --group G` | every file the ComfyUI recipes load by name | `engines/comfyui/ComfyUI/models/<folder>/` (a few into `hf_home/` or the app's LoRA store) |

All of these folders are gitignored. `--list` / `--dry-run` / `--check-only` print on-disk status at any time.

**Model store (one machine only).** Where the project disk is short of space, put the path of another
disk in `model_store.local` at the repo root (gitignored) or in `OFFLINE_AI_MODEL_STORE`. Both
downloaders then write new files under that folder (same relative path) and leave a symlink at the
usual path, so the app and engines see the same layout (`scripts/model_store.py`). Without it,
everything downloads in place: this is the default, and what the production PC uses. The RunPod
bring-up machine uses it (`/home/kasm-user/oa-models`, the container disk); a dangling link after a
pod restart reads as missing, and re-running the downloader fetches it again.

## Licensing (read before shipping anything)

- **FLUX.1-dev Non-Commercial license** covers the FLUX.1-dev base in every format (fp8, GGUF),
  FLUX.1-Fill-dev, the FLUX VAE as distributed in the FLUX.1-dev repo, and the add-ons trained for
  FLUX.1-dev (ControlNet Union Pro 2.0, MistoLine, XLabs IP-Adapter). **Non-commercial use only.**
  The design (`01_PROJECT_DESIGN.md`) accepts this for a personal, single-user install.
- The official Black Forest Labs repos are **gated**. Accept the license on the model page with a
  Hugging Face account, then log in so the scripts can use your token:
  `HF_HOME=$PWD/hf_home env/bin/hf auth login` (Windows: `set HF_HOME=%CD%\hf_home` then
  `env\Scripts\hf auth login`).
- **InSwapper (`inswapper_128.onnx`)** and the InsightFace **`buffalo_l`** and **AntelopeV2** packs are released by InsightFace for non-commercial research only.
- **Also non-commercial:** Depth-Anything-V2-Large (CC-BY-NC-4.0; the Small model is Apache-2.0),
  the CMU OpenPose weights (`body_pose_model.pth`, `hand_pose_model.pth`, `facenet.pth`),
  CodeFormer's `parsing_parsenet.pth` (S-Lab License 1.0) and the CatVTON-Flux try-on LoRA
  (CC BY-NC-SA 2.0).
- The fp8 Fill file comes from the third-party repo `boricuapab/flux1-fill-dev-fp8`, which has its
  own license gate: accept it as well as the two Black Forest Labs pages.
- **Also non-commercial or restricted (added 2026-12-09):** XTTS-v2 (Coqui Public Model License,
  non-commercial; coqui-tts asks to accept it, KI-098), CatVTON's DensePose/SCHP masker files
  (CC BY-NC-SA 4.0), Higgs Audio v2 (Boson community license), the Storyforge style LoRAs built on
  FLUX.1-dev (XLabs realism/anime and Shakker-Labs Vector Journey: FLUX.1-dev Non-Commercial;
  alvdansen film look and Canopus Pixar 3D: CreativeML OpenRAIL-M), and the interior style LoRA
  (`SedatAl/Interior-Flux-Lora`), whose model card states **no license**: personal use only.
- Qwen2.5-VL-7B: Apache-2.0. bge-m3, faster-whisper, BiRefNet, Real-ESRGAN, GFPGAN, PuLID, T5,
  CLIP, EVA02-CLIP, Wan2.2 TI2V-5B (with its UMT5 encoder and VAE), TripoSR, ACE-Step, SigLIP-2,
  ColQwen2.5, the RVC assets: permissive (MIT / Apache-2.0 / BSD).

## Text, retrieval and speech (`download_all.py`)

| Key | Repo | Files | Size |
|---|---|---|---|
| vlm | `ggml-org/Qwen2.5-VL-7B-Instruct-GGUF` | `Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf` + `mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf` (saved as `Qwen2.5-VL-7B-Instruct-mmproj-f16.gguf`) | 4.7 + 1.35 GB |
| embeddings | `BAAI/bge-m3` | snapshot | 2.2 GB |
| stt | `Systran/faster-whisper-large-v3` | snapshot | 3.1 GB |

The previously listed repo `bartowski/Qwen2.5-VL-7B-Instruct-GGUF` doesn't exist (KI-082).

### Engines for Stages 3–5 and training (`download_all.py`, added 2026-12-09)

| Key (phase) | Repo | What lands where | Size |
|---|---|---|---|
| fluxgym_t5 (2) | `comfyanonymous/flux_text_encoders` | `t5xxl_fp16.safetensors` → `engines/fluxgym/models/clip/` (`config.FLUXGYM_T5XXL`; the ComfyUI bundle only has the Q5_K_M GGUF) | 9.8 GB |
| triposr (4) | `stabilityai/TripoSR` | `config.yaml` + `model.ckpt` → HF cache (`TSR.from_pretrained`) | 1.68 GB |
| triposr_dino (4) | `facebook/dino-vitb16` | `config.json` only → HF cache (TripoSR's image tokenizer builds its ViT from it) | <1 KB |
| xtts (5) | `tts-hub/XTTS-v2` | snapshot without `samples/` and `dvae.pth` → HF cache, the repo and ignore list coqui-tts 0.28 uses for `xtts_v2` | 2.1 GB |
| rvc_assets (5) | `lj1995/VoiceConversionWebUI` | `hubert_base.pt`, `rmvpe.pt`, `pretrained_v2/f0G40k.pth` + `f0D40k.pth` → `engines/rvc/assets/{hubert,rmvpe,pretrained_v2}/` (`config.AUDIO_STUDIO_RVC_*`) | 0.59 GB |
| music (5) | `ACE-Step/ACE-Step-v1-3.5B` (now redirects to `ACE-Music/ACE-Step-v1-3.5B`; the cache keeps the old id the code asks for) | full snapshot → HF cache (`ACEStepPipeline(checkpoint_dir=hf_home/hub)`) | 8.3 GB |
| siglip (pack) | `google/siglip2-base-patch16-224` | snapshot → HF cache | 1.5 GB |
| colqwen (pack) | `vidore/colqwen2.5-v0.2` | the PEFT adapter → HF cache | 0.26 GB |
| colqwen_base (pack) | `vidore/colqwen2.5-base` | the base the adapter names → HF cache | 7.5 GB |
| higgs (pack) | `bosonai/higgs-audio-v2-generation-3B-base` (now redirects to `bosonai/higgs-tts-2-3b-base`) | full snapshot → HF cache | 11.6 GB |
| higgs_tokenizer (pack) | `bosonai/higgs-audio-v2-tokenizer` | full snapshot → HF cache | 0.81 GB |

Packs are the app's optional, feature-flagged-off features; fetch them with `--packs`. Snapshots that
a loader reads with `snapshot_download` (Higgs, ACE-Step, XTTS) are fetched whole, or with exactly
the loader's own patterns: huggingface_hub 1.x refuses an offline snapshot that misses files.
Example (everything above): `env/bin/python scripts/download_all.py --phase 7 --packs`.
Real runs skip the two Flux scaffold entries of phase 2, and the integrity checks list them as `[SKIP]`; the ComfyUI files come from the next script.

## ComfyUI models (`download_comfy_models.py`)

| Group | Recipe filename → `models/` folder | Source repo (file) | Size | Gated |
|---|---|---|---|---|
| core | `unet/flux1-dev-fp8.safetensors` | `Kijai/flux-fp8` | 11.9 GB | no |
| core | `unet/flux1-dev-Q5_K_S.gguf` | `city96/FLUX.1-dev-gguf` | 8.3 GB | no |
| core | `unet/flux1-dev-Q4_K_M.gguf` (the Q5_K_S control recipes' out-of-memory fallback, `config.IMAGE_STUDIO_CN_Q4KM_UNET`; city96 publishes no Q4_K_M, KI-106; sha256 `88b506c0…`) | `unsloth/FLUX.1-dev-GGUF` | 6.93 GB | no |
| core | `clip/t5-v1_1-xxl-encoder-Q5_K_M.gguf` | `city96/t5-v1_1-xxl-encoder-gguf` | 3.4 GB | no |
| core | `clip/clip_l.safetensors` | `comfyanonymous/flux_text_encoders` | 0.25 GB | no |
| core | `vae/ae.safetensors` | `black-forest-labs/FLUX.1-dev` | 0.34 GB | **yes** |
| fill | `unet/flux1-fill-dev-fp8.safetensors` | `boricuapab/flux1-fill-dev-fp8` | 11.9 GB | **yes** |
| fill | `unet/flux1-fill-dev-Q5_K_S.gguf` (stacked place-furniture / touch-up) | `YarvixPA/FLUX.1-Fill-dev-GGUF` | 8.3 GB | no |
| fill | `ggml-model-Q4_K_M.gguf` → `unet/flux1-fill-dev-Q4_K_M.gguf` (its out-of-memory fallback, `config.IMAGE_STUDIO_PLACE_Q4KM_UNET`; YarvixPA publishes no Q4_K_M, KI-106; by the ComfyUI workflow author T8star-Aix, a real Fill model, 384 input channels; the card states no licence, the FLUX.1-dev Non-Commercial licence covers the weights; sha256 `24f456bc…`) | `t8star/FLUX.1-Fill-dev-GGUF-Aix` | 6.94 GB | no |
| tryon | `pytorch_lora_weights.safetensors` → `loras/catvton-flux-lora.safetensors` (CatVTON-Flux LoRA for the Fill base; Image Studio Try-on and Atelier's Clothes Designer) | `xiaozaa/catvton-flux-lora-alpha` | 0.72 GB | no |
| control | `controlnet/FLUX.1-dev-ControlNet-Union-Pro-2.0-fp8.safetensors` | `ABDALLALSWAITI/FLUX.1-dev-ControlNet-Union-Pro-2.0-fp8` (`diffusion_pytorch_model.safetensors`) | 2.14 GB | no |
| control | `controlnet/mistoline_flux.dev_v1.safetensors` | `TheMistoAI/MistoLine_Flux.dev` | 2.79 GB | no |
| reference | `xlabs/ipadapters/flux-ip-adapter.safetensors` | `XLabs-AI/flux-ip-adapter` (`ip_adapter.safetensors`) | 0.98 GB | no |
| reference | `xlabs/ipadapters/flux-ip-adapter-v2.safetensors` (v2, 16 image tokens; Generate's reference mode since 2026-12-09, `config.IMAGE_STUDIO_GEN_IP_ADAPTER`; Style transfer and Storyforge since 2026-12-10, `config.IMAGE_STUDIO_STYLE_IP_ADAPTER` / `config.STORYFORGE_IP_ADAPTER`; KI-089. v1 above is still used by Place and Staging) | `XLabs-AI/flux-ip-adapter-v2` (`ip_adapter.safetensors`) | 1.06 GB | no |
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
| faces | `insightface/models/antelopev2/` (PuLID's face analysis; the zip's own `antelopev2/` folder is extracted into `insightface/models/`) | `MonsterMMORPG/tools` (`antelopev2.zip`, the source the PuLID-Flux README names) | 0.36 GB | no |
| faces | `EVA02_CLIP_L_336_psz14_s6B.pt` → the **Hugging Face cache** (`hf_home/`), where PuLID's EVA-CLIP loader looks | `QuanSun/EVA-CLIP` | 0.86 GB | no |
| faces | `facedetection/parsing_bisenet.pth` (PuLID-Flux's face parser, read from `facedetection/` with the KI-119 patch; it also uses the two `facedetection/` files above) | official GitHub release `xinntao/facexlib` v0.2.0 | 0.05 GB | no |
| video | `unet/wan2.2-ti2v-5b-Q8_0.gguf` (renamed from `Wan2.2-TI2V-5B-Q8_0.gguf`) | `QuantStack/Wan2.2-TI2V-5B-GGUF` | 5.4 GB | no |
| video | `clip/umt5-xxl-encoder-Q8_0.gguf` (Wan's text encoder, kept in RAM) | `city96/umt5-xxl-encoder-gguf` | 6.0 GB | no |
| video | `vae/wan2.2_vae.safetensors` | `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` (`split_files/vae/wan2.2_vae.safetensors`) | 1.4 GB | no |
| preproc | `depth_anything_v2_vitl.pth` → `custom_nodes/comfyui_controlnet_aux/ckpts/depth-anything/Depth-Anything-V2-Large/` (Depth-Anything-V2 preprocessor) | `depth-anything/Depth-Anything-V2-Large` | 1.34 GB | no |
| preproc | `ControlNetHED.pth`, `mlsd_large_512_fp32.pth`, `sk_model.pth`, `sk_model2.pth`, `body_pose_model.pth`, `hand_pose_model.pth`, `facenet.pth` → `custom_nodes/comfyui_controlnet_aux/ckpts/lllyasviel/Annotators/` (HED, M-LSD, LineArt, OpenPose preprocessors) | `lllyasviel/Annotators` | 0.58 GB total | no |

The `preproc` files land in the controlnet_aux pack's own `ckpts/` folder, which is where it looks before trying to download (KI-087). Canny and Scribble need no model.

| tryon | DensePose R50-FPN (`DensePose/model_final_162be9.pkl` + its two `.yaml` configs) and SCHP ATR + LIP (`SCHP/exp-schp-201908301523-atr.pth`, `SCHP/exp-schp-201908261155-lip.pth`) → the **HF cache**, where the CatVTON node pack's `LoadAutoMasker` reads them (`snapshot_download("zhengchong/CatVTON")`; a partial snapshot is enough offline) | `zhengchong/CatVTON` | 0.79 GB | no |
| styles | `loras/flux_realism_lora.safetensors` (Storyforge "Realistic") | `XLabs-AI/flux-lora-collection` (`realism_lora_comfy_converted.safetensors`) | 0.02 GB | no |
| styles | `loras/flux_cinematic_lora.safetensors` (Storyforge "Cinematic / Film look"; trigger `flmft photo style`) | `alvdansen/flux_film_foto` (`araminta_k_flux_film_foto.safetensors`) | 0.34 GB | no |
| styles | `loras/flux_pixar_3d_lora.safetensors` (Storyforge "Pixar / Disney 3D", the default; trigger `Pixar 3D`) | `prithivMLmods/Canopus-Pixar-3D-Flux-LoRA` | 0.61 GB | no |
| styles | `loras/flux_anime_lora.safetensors` (Storyforge "Anime") | `XLabs-AI/flux-lora-collection` (`anime_lora_comfy_converted.safetensors`) | 0.04 GB | no |
| styles | `loras/flux_vector_lora.safetensors` (Storyforge "Vector"; trigger `artistic style blends reality and illustration elements.`) | `Shakker-Labs/FLUX.1-dev-LoRA-Vector-Journey` | 0.61 GB | no |
| styles | `interior_style.safetensors` → the **app's LoRA store** `backend/products/image_studio/loras/` (+ an `interior_style.json` sidecar, trigger `interior`): the multiview recipe's default, and selectable as a staging style LoRA; ComfyUI sees the store through `extra_model_paths.yaml` (KI-099) | `SedatAl/Interior-Flux-Lora` (`interior-lora.safetensors`) | 0.08 GB | no |

The style LoRAs were chosen on 2026-12-09 (Hugging Face, FLUX.1-dev base, not gated, the most used for
each look); the triggers are set in `config.STORYFORGE_STYLES`. How each looks on real pages is not
checked yet. The staging style presets still name no LoRA (`lora: None`), so the interior LoRA is used
only when picked or set in a preset.

Entries with a direct URL (GitHub releases, the ReActor zip) are fetched with `urllib` instead of the HF hub; the zip is extracted in place.

**Not in any downloader:** nothing the recipes or engines load (KI-085 fixed 2026-12-09). The
CatVTON node pack is code, not a model: see `docs/COMFYUI_CUSTOM_NODES.md`. (MediaPipe, MuseTalk,
MimicMotion and the SER/FER classifiers are no longer needed: their features were removed on 2026-12-08.)

The fp8 and GGUF conversions come from community repos because Black Forest Labs publishes only
the full-precision (bf16) weights. They're the standard conversions used with ComfyUI and are under
the same FLUX.1-dev license. Size checks guard against truncated downloads; checksums can be added
to the manifest if you want stronger integrity guarantees.
