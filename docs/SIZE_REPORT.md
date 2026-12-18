# Size report (Task 9.2)

> **Status (2026-12-18):** machine 3's install (its checkout at `5688052`) measured by `scripts/size_audit.py`. This is a report
> only: nothing was deleted. Whatever goes, the owner picks it from §4. After that, DV-438 deletes it and runs the
> acceptance suite again on the card. The figures are machine 3's install; the owner's PC will differ a little, so
> run the script there too.

GB here is 1,000,000,000 bytes, and each file is counted once. A link counts where its bytes are, except in the
Hugging Face cache, where each blob counts under the model that uses it.

## 1. How to run it

```bash
env/bin/python scripts/size_audit.py --out size_report.md --json size_report.json
```

It reads the size of every file in the install. For big model files of the same size, it also reads the first and
last MiB of each, to tell copies apart. It never opens the Hugging Face login files. It takes about 15 seconds and
needs no card. `--root DIR` measures another install, and `--no-home` skips the caches in the home folder. Its
report has every table this page summarises:
- the size of each part;
- each job's files;
- every model file, with its downloader entry, its job, what names it, and its licence;
- the flags;
- the list of what could go.

## 2. Machine 3's install against the targets

| What | GB | Target (`01_PROJECT_DESIGN.md` "Reducing total size") |
|---|--:|---|
| The whole install, as it is | 132.41 | |
| **Lean core**: chat, documents and pictures | **65.52** | 40–55 GB: **missed by 10.5 GB** (§4 brings it to 50.0) |
| **Full suite**: every product, plus the optional packs not installed (21.60 GB, estimated from the downloader) | **153.97** | 150–200 GB: **met** |
| Runtime data (acceptance runs, training runs, outputs) | 0.03 | |

The design names no exact contents for the lean core, so the script uses this: the app's Python, llama.cpp with the
VLM, bge-m3 and faster-whisper, ComfyUI with its Python and node packs, and the ComfyUI `core` group, plus the
repository. That makes Text Hub, the Knowledge Base, and Image Studio's pictures (plain and control-heavy) work.

| Lean core part | GB |
|---|--:|
| `flux1-dev-fp8.safetensors` (`image_primary`) | 11.90 |
| ComfyUI's Python (`engines/comfyui/venv`) | 9.14 |
| `flux1-dev-Q5_K_S.gguf` (`image_control`) | 8.29 |
| The app's Python (`env`) | 7.35 |
| `flux1-dev-Q4_K_M.gguf` (the out-of-memory fallback of the control recipes, KI-106) | 6.93 |
| The VLM (`models_gguf`) | 6.04 |
| bge-m3 (`embeddings`) | 4.54 |
| T5 Q5_K_M text encoder | 3.39 |
| faster-whisper large-v3 (`stt`) | 3.09 |
| ComfyUI's node packs (most of it is the preprocessors' checkpoints) | 2.08 |
| llama.cpp | 2.06 |
| The VAE, CLIP-L, ComfyUI's code, the repository | 0.73 |

## 3. What Task 9.2 asks to check

- **One model per job, no duplicated checkpoints: holds.** No model file is there twice, by size and by the first
  and last MiB of each. FluxGym links its FLUX.1-dev fp8, CLIP-L and VAE to ComfyUI's copies rather than keeping its
  own. Its T5 (`t5xxl_fp16.safetensors`, 9.79 GB) is a second format of the T5 that ComfyUI has as a GGUF
  (3.39 GB). It is not a copy: kohya, the trainer, can't read GGUF.
- **FLUX.1 comes in three formats on purpose.** For FLUX.1-dev: fp8 for plain pictures and training (11.90 GB),
  Q5_K_S for the control recipes (8.29 GB), and the Q4_K_M fallback when Q5_K_S runs out of memory (6.93 GB).
  FLUX.1-Fill has the same three: fp8 11.90, Q5_K_S 8.29 and Q4_K_M 6.94 GB. That is 54.3 GB together, and it is the
  design's "fixed compact formats" plus KI-106's fallbacks.
- **Every model file is mapped to a job, and every ComfyUI file is named by something in the app:**
  - `MODEL_TABLE`, a recipe, or the code;
  - a preprocessor name in the settings (OpenPose: Generate's "pose" control);
  - or the node pack that loads it by its own folder (ReActor's face detection and image check).

  No model file is on disk that a downloader doesn't list. So KI-049's CatVTON masker models aren't here (the
  `tryon` group now holds only the CatVTON LoRA), and neither are Wan2.2's three files.
- **One file nothing loads: bge-m3's ONNX copy** (`onnx/model.onnx_data`, 2.27 GB). The Knowledge Base loads the
  PyTorch weights with sentence-transformers on the CPU (`backend/knowledge_base/retrieve.py`).
  `scripts/download_all.py` fetches the whole repository, so every install gets this copy (KI-300).
- **pip caches, test folders, non-CUDA torch:**
  - no pip or uv cache inside the install, and the home folder's caches are nearly empty (under 1 MB);
  - the packages' test folders come to 0.18 GB in the three Pythons, and `__pycache__` to 0.35 GB (it comes back on
    the next start);
  - all three torch builds are CUDA builds: the app's and ComfyUI's for CUDA 13.2 (torch 2.15.0), FluxGym's for
    CUDA 12.4.
- **The same libraries in more than one Python: 7.72 GB.** The app's Python, ComfyUI's and FluxGym's each keep their
  own copy:
  - NVIDIA's CUDA libraries, numpy, scipy and OpenCV are in all three: one copy would save 4.66 GB;
  - torch, triton and more of NVIDIA's libraries are in the app's and ComfyUI's: 2.91 GB;
  - the rest are smaller.

  Each file was matched by its place, size, and first and last MiB.
- **Only a build uses `engines/llama_cpp/src`** (1.11 GB: the source, about 0.57 GB of git history and 0.34 GB of build tree).
  The app runs `engines/llama_cpp/llama-server` and its `lib/`.
- **The optional packs are not installed** (SigLIP-2, ColQwen2.5 with its base, Higgs Audio v2 with its tokenizer:
  about 21.6 GB), as decided in `OWNER_DECISIONS.md` CA.
- **A login on disk:** the Hugging Face token is in `hf_home/token` and `hf_home/stored_tokens` (not opened). It is
  needed only to download the gated models, so it can go once the downloads are done.

## 4. What could go: for the owner to decide

**The owner chose C and E** (`OWNER_DECISIONS.md` CS, 2026-12-18): bge-m3's ONNX copy is no longer downloaded
(KI-300, fixed), and the login is deleted after the last download (`INSTALL_LINUX.md` §5). The rest stays; the lean
core stays at about 63 GB, which the owner accepted. On the owner's PC: DV-438.

Nothing has been deleted. Each line says what it frees and what it costs. "Lean core" is the GB it takes off the
lean core.

| | What | GB freed | Lean core | What it costs |
|---|---|--:|--:|---|
| A | One copy of each library the Pythons share, by hard links (§3) | 7.72 | 5.24 | None while the packages stay as they are; updating a package in one Python undoes it for that file. Needs a script, written and tested first. |
| B | The Q4_K_M fallbacks: `flux1-dev-Q4_K_M.gguf` and `flux1-fill-dev-Q4_K_M.gguf` | 13.87 | 6.93 | A control or Fill run that runs out of memory on Q5_K_S then fails instead of retrying smaller (KI-106). |
| C | bge-m3's ONNX copy, and an ignore pattern so that `download_all.py` stops fetching it (KI-300) | 2.27 | 2.27 | None known: the app never loads it. |
| D | `engines/llama_cpp/src` | 1.11 | 1.11 | Rebuilding llama.cpp needs the source again, from the network. |
| E | The Hugging Face login (`hf_home/token`, `hf_home/stored_tokens`) | 0 | 0 | The gated models can't be downloaded again without logging in. |
| F | The packages' test folders | 0.18 | 0.11 | A package update brings them back. |
| G | `acceptance_runs/` and the engines' logs | 0.06 | 0.02 | Their history goes. |

With A, C and D the lean core comes to 56.9 GB; with B as well, 50.0 GB, inside the target. Anything chosen comes to
the bug-fix session through the coordinator, and DV-438 checks the app afterwards.

## 5. The split: lean core, the rest of 1.0, optional packs

| | GB | What |
|---|--:|---|
| Lean core | 65.52 | §2 |
| The rest of 1.0 | 66.85 | FLUX.1-Fill (three formats), the ControlNets, the IP-Adapter, the preprocessors, BiRefNet, Real-ESRGAN, GFPGAN, ReActor; FluxGym (its Python, its T5); ACE-Step (8.26), XTTS-v2 (1.88); the git history |
| Optional packs, not installed | 21.60 | SigLIP-2, ColQwen2.5 with its base, Higgs Audio v2 with its tokenizer |
| Full suite | 153.97 | the three above |

## 6. Machine 3's install by part

| Part | GB |
|---|--:|
| ComfyUI: model files | 69.00 |
| Hugging Face cache (`hf_home`) | 17.84 |
| FluxGym: model files | 9.79 |
| ComfyUI: its Python | 9.14 |
| FluxGym: its Python | 8.72 |
| The app's Python | 7.35 |
| The VLM (`models_gguf`) | 6.04 |
| ComfyUI: node packs | 2.08 |
| llama.cpp | 2.06 |
| The rest (ComfyUI's and FluxGym's code, the LoRA store, the repository and its history, runs) | 0.39 |
| **The whole install** | **132.41** |
