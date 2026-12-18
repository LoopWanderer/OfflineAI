# Licences

OFFLINE AI is installed for one person's own, non-commercial use (`01_PROJECT_DESIGN.md` Appendix C). For that use, the
non-commercial licences of several models are acceptable, and the owner has accepted them.

**If OFFLINE AI is ever sold, used for paid work, or offered to other people as a service,** every row of section 1 must
be replaced or licensed for that use first, and the conditions of section 2 must be met.

This page lists the parts and what each one is used for. `docs/MODEL_SOURCES.md` says where each file comes from. This is
not legal advice: the licence on each model's page is what counts.

How it was checked (2026-12-18):
- the licence recorded for each entry of `scripts/download_all.py` and `scripts/download_comfy_models.py`;
- the licence files of the engines and node packs installed on machine 3;
- the package information of the three Python environments, `env/`, `engines/comfyui/venv/` and `engines/fluxgym/env/`.

---

## 1. Non-commercial or restricted: replace or license before any commercial use

| Part | Licence | Used for | Before commercial use |
|---|---|---|---|
| **FLUX.1-dev**: the fp8, Q5_K_S and Q4_K_M files, and the FLUX VAE (`ae.safetensors`) | FLUX.1-dev Non-Commercial License | every FLUX picture: Image Studio (generate, edit, sketch, style, reference), Virtual Staging, the Language Teacher's pictures, the Wedding invitations, the Brand Designer's logo marks, the Clothes Designer's designs, Video Studio's Anime look. Custom Subject training trains on the fp8 file | a commercial licence from Black Forest Labs, or a base model with a commercial licence. A new base model would change every picture recipe and the LoRA training |
| **FLUX.1-Fill-dev**: the fp8, Q5_K_S and Q4_K_M files | FLUX.1-dev Non-Commercial License | Edit (fill in, extend, replace the background), Virtual Staging (furnish, Place My Furniture, touch-up), Try-On | as FLUX.1-dev |
| **ControlNet Union Pro 2.0** and **MistoLine** | FLUX.1-dev Non-Commercial License (trained for FLUX.1-dev) | Sketch → Image; Virtual Staging (furnish, restyle, exterior, extra angles); Generate with a reference image; Style | they work only with FLUX.1-dev: replaced or licensed with it |
| **XLabs IP-Adapter v2** | FLUX.1-dev Non-Commercial License | Generate with a reference image, Style transfer, Place My Furniture | as above |
| **CatVTON-Flux try-on LoRA** | CC BY-NC-SA 2.0: non-commercial, share-alike | Try-On in Image Studio; the Clothes Designer's try-on | another try-on model with a commercial licence |
| **Interior style LoRA** (`SedatAl/Interior-Flux-Lora`) | none stated on its model card: personal use only | Virtual Staging's style recipes (`*_lora.json`) and extra angles | ask its author, or drop the style LoRA |
| **InSwapper** (`inswapper_128.onnx`) and InsightFace's **buffalo_l** | InsightFace: non-commercial research only | Face Swap in Image Studio and Video Studio | a face-swap model with a commercial licence |
| **CodeFormer's face parser** (`parsing_parsenet.pth`) | S-Lab License 1.0: non-commercial | restoring faces after a face swap, and Face Restore | another face parser |
| **Depth-Anything-V2-Large** | CC-BY-NC-4.0: non-commercial | Virtual Staging's depth maps; depth guidance in Generate with a reference image | Depth-Anything-V2-Small is Apache-2.0, but smaller: the results would change |
| **CMU OpenPose** weights (body, hand, face) | non-commercial (Carnegie Mellon University) | pose guidance in Generate with a reference image | a pose detector with a commercial licence, or drop pose guidance |
| **XTTS-v2** | Coqui Public Model License: non-commercial. The owner accepted it on 2026-12-15, and the app sets `COQUI_TOS_AGREED=1` (KI-098) | Audio Studio's speech and voice cloning; the Language Teacher's spoken lessons | Coqui, the company that sold commercial licences, closed in 2024. Commercial use would need another speech model |

**Not in 1.0** (optional packs, not installed; `OWNER_DECISIONS.md` CA):
- Higgs Audio v2 (Boson Higgs Audio 2 Community License).
- ColQwen2.5. Its adapter is MIT, but its model card puts the Qwen2.5-VL 3B model under the Qwen Research License, which is non-commercial.

---

## 2. Engines and libraries with conditions on passing them on

The GPL and AGPL let anyone use the software on their own computer. Their conditions apply when the software is passed on
to others, and for the AGPL also when it is offered to others over a network. In that case, the source code and the
licence texts must go with it. The LGPL and MPL set the same kind of conditions, for their own files only.

| Part | Licence | Where |
|---|---|---|
| ComfyUI | GPL-3.0 | `engines/comfyui/ComfyUI/` |
| Node packs ComfyUI-ReActor, ComfyUI_IPAdapter_plus, ComfyUI-KJNodes, ComfyUI-MultiGPU, ComfyUI-VideoHelperSuite | GPL-3.0 | `engines/comfyui/ComfyUI/custom_nodes/` |
| ultralytics (ReActor loads it at every start) and albumentationsx | AGPL-3.0 | ComfyUI's venv |
| color-matcher, comfyui-embedded-docs | GPL-3.0 | ComfyUI's venv |
| coqui-tts (the code that runs XTTS-v2) | MPL-2.0 | `env/` |
| num2words, soxr | LGPL | `env/` |
| unidic-lite's dictionary (Japanese speech) | BSD, or the GPL or LGPL, at your choice | `env/` |
| text-unidecode | Artistic License or GPL | FluxGym's venv |
| NVIDIA's CUDA libraries (`nvidia-*` packages) | NVIDIA's own licence: free to use, with rules for passing them on | all three venvs |

Everything else is under permissive licences (MIT, BSD, Apache-2.0, ISC), which ask only that their copyright notices go
along with the software:
- llama.cpp (MIT);
- FluxGym (MIT) and its sd-scripts (Apache-2.0);
- the node packs comfyui_controlnet_aux, ComfyUI-GGUF and x-flux-comfyui (Apache-2.0), and ComfyUI_BiRefNet_ll (MIT);
- torch, transformers, diffusers, onnxruntime, faster-whisper, CTranslate2, ACE-Step, FastAPI;
- three.js r128 (MIT), in `frontend/js/vendor/three/`.

---

## 3. Models with permissive licences

No action is needed for these:

| Model | Licence | Used for |
|---|---|---|
| Qwen2.5-VL-7B (GGUF) | Apache-2.0 | the chat model and picture reading (Appendix C's "Qwen-VL terms": the 7B model is Apache-2.0) |
| bge-m3 | MIT | the Knowledge Base search |
| faster-whisper large-v3 | MIT | transcription |
| ACE-Step v1 3.5B | Apache-2.0 | Make Music; the Wedding songs |
| T5-XXL encoders | Apache-2.0 | FLUX's text encoder, and FluxGym's |
| CLIP-L (text encoder and vision model) | MIT | FLUX's second text encoder; the IP-Adapter's vision model |
| BiRefNet | MIT | Remove Background; the cut-out in Place My Furniture; the Wedding photos |
| Real-ESRGAN ×2 and ×4 | BSD-3-Clause | Upscale |
| GFPGAN v1.4 | Apache-2.0 | face restore |
| RetinaFace (facexlib) | MIT | face detection for restore and swap |
| ViT NSFW detector (`AdamCodd/vit-base-nsfw-detector`) | Apache-2.0 | ReActor's check before a face swap |
| HED, M-LSD, LineArt preprocessors | Apache-2.0, Apache-2.0, MIT | the line maps of Sketch, Style and Virtual Staging |

---

## 4. Fonts

- **The Wedding invitations** use EB Garamond, Great Vibes and Noto Serif CJK, all under the SIL Open Font License 1.1.
  Their licence texts are beside them in `backend/products/atelier/wedding/fonts/`.
- **The Brand Designer** uses fonts already installed on the PC. It takes the first font of each style it finds
  (`BRAND_FONTS` in `backend/config.py`):
  - Inter, Playfair Display, Montserrat and JetBrains Mono, if they are installed. All four are under the SIL Open Font License.
  - Otherwise the DejaVu, Liberation or URW fonts that come with Ubuntu.
  - The Windows fonts in the list are found only on Windows.

  These licences allow using the font to set text in a picture.

---

## 5. This repository

The code is public on GitHub, without a licence file. By default, that lets others read it, but not copy or reuse it.
Adding a licence is the owner's choice.

## 6. Virtual Staging disclosure

A "Virtually Staged / digitally altered" label for staged pictures was planned, then left out by the owner (Task 3.6), so
the app doesn't add one. For personal use that is fine. If staged pictures are ever used in a real property listing, a
disclosure duty may apply. The design cited California AB 723, from memory: check the law that applies before relying
on it (`01_PROJECT_DESIGN.md` Appendix C).
