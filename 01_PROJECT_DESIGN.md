# OFFLINE AI — Project Design Document

> **What this document is.** A complete, plain-language + technical description of the **OFFLINE AI** project: what it is, the hardware it runs on, how to install it on a computer with no internet, how a user moves through it, how the code is organized, and a detailed breakdown of every product. Written so **both a non-technical person and a developer can understand it**, and so the owner can locate and hand over the code for any single product easily.
>
> **Companion document.** `02_DEVELOPMENT_PLAN.md` describes *how and in what order to build* this project.
>
> **Scope change, 2026-12-08 (owner decision).** Removed: the rPPG heart-rate mode (Image Studio); Video Studio's user-facing Generate mode (text/image/video-to-video; the Wan engine stayed for Style and the staging sweep until 2026-12-15); Atelier's PPT Maker, Dance Coach and Acting Coach; Wedding's talking-photo Keepsakes; Storyforge's short-clip output. Changed: in Text Hub only the Chatbot and the Essay Writer use the Knowledge Base, and only when the user switches it on; both take attached files; two personas (Artist, Musician) were added. Added: Image Studio's **Enhance** mode and Virtual Staging's **look-around tour** (§4.2), Video Studio's **Enhance** option on Upscale (§6), and Atelier's **Brand Designer** and **Clothes Designer** (§7.2). The sections below describe the product as it is now. The original task plans in `dev_phases/` are kept as history.
>
> **Scope change, 2026-12-12 (owner decision).** Removed: Image Studio's child-face novelty (PuLID-Flux) and Audio Studio's Convert Voice tab (RVC voice/singing conversion and train-a-voice); later the same day, Atelier's Storyforge Studio (illustrated, narrated storybooks) with its five style LoRAs, and then Image Studio's Image-to-3D mode (TripoSR) with its three.js turntable viewer.
>
> **Scope change, 2026-12-15 (owner decision).** Wan2.2 is out of the app, so no video-generation model is left. Virtual Staging's camera sweep is now a **pan-and-zoom clip** made in code from the staged photo ("I don't want to use generative AI model for walk-through video"), and Video Studio's Style is **six classic image filters** on the CPU, plus an **Anime** look that FLUX redraws (§4.2b, §6). Pixel art and film noir went with the old Style.

---

## Project Name
**OFFLINE AI** — a suite of AI products that runs entirely on one personal computer, with **no internet connection required at any time during use**.

---

## Project Objective
Give a single user (the owner) one application, opened in a web browser, whose dashboard shows six tiles: **Text Hub, Image Studio, Audio Studio, Video Studio, Atelier,** and **Knowledge Base**. Each is a "product" (or, for the Knowledge Base, a built-in background service) grouping many related features.

Four rules shape every decision:
1. **Fully offline in production.** No network access; everything installed without the internet; nothing "phones home."
2. **16GB of GPU memory (VRAM) is the ceiling.** Every model fits and runs within 16GB.
3. **One product at a time.** Using a product loads only its models (opening its page loads nothing; the first action does); switching unloads the old ones first. This makes a large suite possible on a fixed, modest amount of GPU memory.
4. **Nothing is remembered across server restarts.** Live chat/session text and temporary uploads are wiped when the user leaves a product. The shared **Knowledge Base** lives on disk only **while the server is running** so the text features that use it can ground on it during a session — but it is **wiped both when the server stops and when it starts** (start-time wipe is a safety net after a crash). Nothing survives a restart, except on purpose the Custom Subject LoRA store (a trained or uploaded LoRA is a durable artifact). ComfyUI's own `input/` and `output/` folders keep none of the app's files either: each job's uploads and results are deleted right after the job, and the app's leftovers on start, stop and session wipe (KI-003); any other file there is left alone. The session folders under `session_tmp/` are wiped when their product is left, and all of them when the server starts and when it stops (KI-149).

### The six dashboard tiles at a glance
- **Text Hub** — all text work: chatbot-style features (general chat + expert personas) and service-style features (translation, novel writer, essay writer). The Chatbot and the Essay Writer can ground on the shared Knowledge Base when the user switches it on.
- **Image Studio** — all image work: generation, editing (inpaint/outpaint, background, upscale, face restore), sketch-to-image, style transfer, virtual try-on, the Custom Subject (person/object) LoRA trainer, face swap, one-click photo **Enhance** — **plus Virtual Staging** as a mode. (Image-to-3D was removed on 2026-12-12.)
- **Audio Studio** — TTS + voice cloning, transcription, music.
- **Video Studio** — video face swap, upscale, style.
- **Atelier** — the creative suite: **Language Teacher, Wedding, Brand Designer, and Clothes Designer**, each a separate module inside Atelier that loads only its own models.
- **Knowledge Base** — a built-in background service (not a heavy product): the shared RAG store that Text Hub's Chatbot and Essay Writer (when switched on) and Atelier's Wedding planner query. Shown as the last tile so the user can add/manage documents.

### When models load and unload
- **Load (lazy — nothing loads until the user acts):**
  - *Chatbot-style features:* on the user's **first chat message**.
  - *Service-style features* (translation, writers, image/audio/video/Atelier services): on **input submission** — when the user submits the input that kicks off the service.
- **Unload:**
  - *Chatbot-style features:* after **~10 minutes of no activity** (600 s; the idle windows count from the end of the last job, and a running job holds them, KI-128).
  - *Service-style features:* on **leaving the product**, or after a **short idle (≈5 min) with no further submissions** — **not** on every single result. (Many services are iterative — stage a room, then refine or request another angle — so models stay resident while the user keeps working, and unload only when they're clearly done. This still guarantees one product's models in VRAM at a time.)
  - The **"Release VRAM"** button, in every page's top bar, unloads everything immediately on demand: it stops every running job on every page (a LoRA training and queued Knowledge Base documents too; the owner's answer O, 2026-12-15), stops llama-server and asks ComfyUI to free its memory. While a job runs it asks first. To stop one job only, use the **Cancel** button beside its progress bar; the loaded models stay (the owner's answer P, 2026-12-16).

---

## The One Model & Format Rule (read this first — it removes all model-selection confusion)

The whole suite deliberately uses **one model per job, in one fixed format.** Similar features share the same model. This table is the source of truth; every product section below points back to it.

| Job (covers all these features) | The one model | The one format | VRAM |
|---|---|---|---|
| **All text AND all image/video understanding** (every chatbot persona, translation, writers, RAG answering, image/video captioning, document/image/video Q&A) | **Qwen2.5-VL-7B-Instruct** | **GGUF Q4_K_M + mmproj-f16** (two files) | ~4.7GB model + ~1.35GB mmproj (more with images/video) |
| RAG text retrieval (embeddings) | bge-m3 | as published (runs on CPU) | ~0 |
| **Most image tasks** (text-to-image, image-to-image, reference-guided, background fill, custom-subject inference) + **LoRA training** | **Flux.1-dev** | **fp8 safetensors (~11GB)** — primary base (also the file training requires); T5 offloaded to system RAM | ~13.5–15.5GB base-only; fits |
| **Control-heavy image tasks** (staging an exterior, sketch-to-image, style-via-ControlNet, multi-view, Video Studio's Anime look) | **Flux.1-dev** | **GGUF Q5_K_S (~8.3GB)** — used only where fp8 + control models bust 16GB | ~13–15GB with ControlNet+IP-Adapter |
| **Inpaint / outpaint / try-on / masked placement** | **FLUX.1-Fill-dev** | **fp8**; **GGUF Q5_K_S** for furnish, restyle, touch-up, Place My Furniture, and painting a photo wider for the extra angles | fits |
| **All speech: text-to-speech + voice cloning**, all 7 languages | XTTS-v2 | as published | ~2–2.5GB |
| Optional rich-emotional narration | Higgs Audio v2 | as published | heavy (optional pack) |
| Transcription (speech-to-text; also used for video/audio RAG) | faster-whisper large-v3 | as published | ~3.5–3.8GB |
| Music generation | ACE-Step | as published | ~8–8.5GB, 10.4GB for a moment |

### Why a vision LLM (VLM) is the single text brain
A single **vision-language model (Qwen2.5-VL-7B-Instruct in GGUF)** handles **all text tasks AND all image/video understanding** — chat, every persona, translation, writing, **captioning images for LoRA training**, and **answering questions over uploaded documents, images, and videos** (multi-modal RAG). It is a **two-file** model: a text-backbone GGUF (Q4_K_M) plus an **mmproj** vision-encoder file (kept at F16) that gives it sight; both live in the same folder. Using one multimodal brain is what makes the "everything is a RAG chatbot, over any media" design clean. (Trade-off acknowledged: a 7B brain is below a 14B at the deepest pure-text reasoning — most relevant to the 200–300 page book feature — which is the accepted cost of gaining native image/video understanding.)

### One image model: Flux.1-dev (GGUF) for everything
The project uses **Flux.1-dev as the single image model for all image tasks** — SDXL is no longer used. Flux is higher quality than SDXL (prompt adherence, coherence, in-image text) even when quantized, and the GGUF format + CPU/RAM offloading make even the hard cases fit 16GB. Two important, precise points:
- **fp8 is the primary base; GGUF is the specialist.** LoRA **training cannot use GGUF** (it's inference-only), so the **fp8 safetensors (~11GB)** must be on the machine anyway — so fp8 is also used as the inference base for every task where it fits in 16GB (plain generation, image-to-image, single-reference, background fill, custom-subject inference). The **GGUF Q5_K_S (~8.3GB)** is used **only** for the control-heavy tasks where fp8 + a ControlNet (+ IP-Adapter) would bust 16GB — Virtual Staging, sketch-to-image, style-via-ControlNet, and multi-view. The rule: **base + stacked ControlNet/IP-Adapter → GGUF; everything else → fp8.**
- **Why the split exists (the VRAM math, T5 always in system RAM).** fp8 base alone ≈13.5–15.5GB → fits. fp8 + one ControlNet ≈16–18GB → busts 16GB. fp8 + ControlNet + IP-Adapter ≈18–20GB → far over. But **Q5_K_S + ControlNet + IP-Adapter ≈13–15GB → fits.** That's exactly why control-heavy tasks drop to GGUF while everything else stays on fp8. Q4_K_M (~6.9GB) is the fallback if OOM still occurs. (The staging stack once ran its ControlNet and IP-Adapter passes sequentially; since 2026-12-11 every staging step is one pass: furnish/restyle Fill-inpaint a band with Union depth, Place blends with one Fill + IP-Adapter v2 pass, and a style reference is described by the VLM instead.) Single-reference generation sits right at the fp8 edge and should fall back to Q5_K_S if it OOMs at 1024px.

### The format rule in one breath
VLM brain → **GGUF Q4_K_M + mmproj-f16** (two files); image (Flux.1-dev) → **fp8 safetensors** as the primary base for most tasks **+ GGUF Q5_K_S** for control-heavy tasks; **everything else used exactly as published.** Fallback lever if image OOM: Q5_K_S → Q4_K_M.

### These are tools, not choices
The Flux toolkit — **ControlNet Union Pro 2.0** (depth/canny/pose/soft-edge; use the FP8 version), **MistoLine Flux** (lineart, the straight-line/architecture control that replaces SDXL's MLSD), **IP-Adapter** (reference), **BiRefNet** (background), **Real-ESRGAN** (upscale), **GFPGAN** (face restore), **ReActor** (face swap), **CatVTON-Flux LoRA on FLUX.1-Fill-dev** (try-on) — are small standard tools that attach to Flux. The owner never picks between them; each does one job. BiRefNet/Real-ESRGAN/GFPGAN/ReActor are base-model-independent.

---

## Technical Stack (Backend, Frontend)

**In one sentence:** a Python "brain" (the backend) manages the AI models and the GPU memory, and a set of static web pages (the frontend) is what the user sees and clicks; the two talk over a local connection that never leaves the computer.

### Backend (the engine room)
- **Python with FastAPI** exposes the project's features as a local API **and serves the static frontend pages**.
- **The Model Manager** — the most important component. It knows which models each product needs (the table above), loads them when the product's first action needs them, **unloads** the previous product's models first, reports live VRAM/RAM, enforces **one-product-at-a-time**, and exposes a **"release all VRAM"** command for the button in every page's top bar. While a job runs, the models it uses are leased: a request that would unload them is refused at once with a plain message naming the running job ("Busy: the Video Studio face swap is still running. Try again when it finishes."); only "release all VRAM" overrides that, and it asks first while a job runs (KI-001; the owner's decisions B6 and B8, 2026-12-15).
- **Text + vision brain (the VLM):** Qwen2.5-VL-7B-Instruct in **GGUF** — a text-backbone GGUF (Q4_K_M) plus its **mmproj-f16** vision-encoder file. Served locally by **llama.cpp** (`llama-server`, which supports vision via libmtmd/mtmd), exposed to the frontend through FastAPI. This keeps serving simple (no vLLM/AutoAWQ needed).
- **Image / video engine:** ComfyUI in API mode — driven by saved workflow recipes; told to free GPU memory between products.
- **Other models** (faster-whisper, bge-m3, XTTS-v2, ACE-Step, the optional SigLIP-2 / ColQwen2.5 packs) load directly in Python and unload when the product is left or idles out. LoRA training runs FluxGym as a subprocess.
- **VLM memory guard:** the backend caps images-per-prompt, image resolution, and video-frame count so the VLM stays within 16GB during image/video understanding.

### Frontend (what the user sees) — static HTML / CSS / JavaScript served by FastAPI
The frontend is a **plain static website (HTML, CSS, JavaScript)** — **no React, no Node.js, no build step.** FastAPI serves the pages directly (mounts the `frontend/` folder as static files and serves `index.html`), and the pages talk to the backend with ordinary `fetch()` calls to `/api/...`. Chosen because it is simpler for a single-user local tool, **removes Node.js/npm and the build toolchain** from the offline install, and **reduces total project size.**

What it provides:
- **The launcher** — a grid of product tiles; clicking one opens that product and hides the rest.
- **The always-visible resource meter** — on every page, two live bars (VRAM, RAM) updated by a small timer polling `/api/resources`.
- **The "Release VRAM" button** in every page's top bar — one `fetch()` to `/api/vram/release` that stops every running job and completely frees GPU memory; the VRAM bar drops to baseline. It asks first while a job runs.
- **A "Cancel" button** beside every job's progress bar — stops that job alone.
- **One page per product**, each tailored to its task.
- **Exit = wipe** — leaving a product calls `/api/session/wipe`, which also cancels the product's running jobs and discards what they produced (a LoRA training and a Knowledge Base ingestion go on; KI-002).

### Why not Docker / not a JS framework
For a single offline user, Docker and a JS framework add packaging weight with no benefit. The project ships as a **prepared Python environment + a shared model cache + a static frontend folder** — lighter and easier to install offline.

---

## Production Computer Spec & OS / Driver / Required Running Environment

### Does the brand/model of NVIDIA card matter?
**No — only the capabilities matter.** The requirement is **16GB VRAM on an NVIDIA RTX card + 64GB system RAM.** Output *quality* is set by the **model and its format** (the table), not by which card runs it: a cheaper 16GB card produces the **same output** as an expensive one, just **slower**. Since the owner accepts more latency, **the cheapest current 16GB NVIDIA RTX card is a sound choice.** The only practical difference between 16GB cards is memory bandwidth, which affects speed, not quality.

### Recommended production machine
| Component | Recommendation | Why |
|---|---|---|
| **GPU** | Any **16GB NVIDIA RTX** card; cheapest sensible today: **RTX 5060 Ti 16GB** (~$429). RTX 4060 Ti 16GB also works. | 16GB is the hard requirement; quality identical across 16GB cards, only speed differs. |
| **System RAM** | **64GB DDR5** | Parts of large models offload to system RAM. |
| **CPU** | 6–8 core modern CPU (Ryzen 5 7600 / Core i5-14400F) | Adequate; the GPU does the heavy lifting. |
| **Motherboard** | Board with a **PCIe x16 slot** (B650 / B760) | The GPU plugs in here. |
| **Storage** | **1–2 TB NVMe SSD** | Model cache is 40–200GB depending on products installed. |
| **Power supply** | **650–750W 80+ Gold** | Comfortably powers a 16GB card. |
| **OS** | **Linux (Ubuntu, 64-bit)** | The owner's choice since 2026-12-17; it was Windows before. Tested on Ubuntu 20.04. |

**Approximate total (with a 16GB GPU): ~$1,000–1,300.**

### A laptop cannot host this
A Core i5 laptop with 16GB RAM cannot run this even with add-ons: desktop GPUs install into an internal **PCIe x16 slot** laptops don't have, and external-GPU-over-cable is bandwidth-limited and often unsupported. **A small desktop tower is the realistic minimum.** The GPU and RAM install *inside* the case — **never via USB**.

### Driver and runtime environment
- **NVIDIA GPU driver** — one that supports CUDA 13.2 (595 series).
- **CUDA Toolkit** — a few of its packages, to build llama.cpp once (`docs/INSTALL_LINUX.md` §3a); PyTorch and ComfyUI bring their own CUDA runtime.
- **Python 3.11 or 3.12.**
- **The prepared project** — code + Python virtual environment + offline wheelhouse + shared model cache + the static frontend folder.
- **No Node.js / npm.** The VLM is served by **llama.cpp (`llama-server`)**, which supports GGUF vision models via the mmproj file.

---

## How to Install and Run the Project on the Production Computer

`docs/INSTALL_LINUX.md` is the guide; this is the idea behind it. There is no Node/npm step (static frontend), and the VLM is served by llama.cpp (GGUF + mmproj). *(Until 2026-12-17 this section described a Windows PC that gets everything as an encrypted bundle. Its scripts and guide were never run and are deleted; git has them up to commit `8f2b4c7`.)*

### The principle
Separate three things: **Python packages** (one environment for the app, one for ComfyUI, one for FluxGym), **AI model weights** (downloaded once into one shared cache, never duplicated per product), and **code + static frontend** (from git, or copied).

### With a network for the installation (tested)
1. Install the NVIDIA driver, git, ffmpeg and uv.
2. Clone the repo, create `env/` and install `requirements.txt` (FastAPI, faster-whisper, sentence-transformers, which brings `torch` and `transformers`, FAISS, the document readers, …). There is no `diffusers` or `llama-cpp-python`: images and video run in ComfyUI's own environment, and the VLM in llama.cpp's `llama-server`.
3. Build `llama-server` and set up ComfyUI with the two scripts (`build_llama_cpp_linux.sh`, `setup_comfyui_linux.sh`).
4. Download every model with the two download scripts (`download_all.py`, `download_comfy_models.py`), which write into one shared cache (`hf_home/`), `models_gguf/` and ComfyUI's `models/` (exact files, repos, folders and sizes: `docs/MODEL_SOURCES.md`).
5. **Verify offline:** disconnect the network and confirm each product opens, loads, runs once, and unloads. From then on the app needs no network.

### Without a network at any time (scripts exist, never run)
Collect the packages on another Linux machine with the same Python version (`scripts/build_wheelhouse.sh`), copy them over with the models and `engines/`, and run `scripts/install_offline.sh`. Release 1.0 doesn't need this: the owner's PC has a network while it is installed.

### Running it day to day
Run **`./start_offline_ai.sh --open`** → it launches the FastAPI backend (which serves the static frontend), the VLM via **llama.cpp** on demand, and ComfyUI as needed, then opens the browser at `http://127.0.0.1:8000`. Until Task 8.5 changes the default, every engine starts as a stand-in (mock mode) unless the real ones are switched on (`docs/INSTALL_LINUX.md` §2).

### Reducing total size (a stated priority)
- **One model per job** (the table) — never duplicated. Small **LoRAs** (10–220MB) add styles, not full checkpoints.
- **Fixed compact formats:** VLM GGUF Q4_K_M (~4.7GB) + mmproj-f16 (~1.35GB); Flux **fp8 (~11GB, primary base + training)** + Flux **GGUF Q5_K_S (~8.3GB, control-heavy tasks)**.
- **Static frontend** removes Node/npm/`node_modules` and the build toolchain.
- **One required embedder (bge-m3)** for the shared Knowledge Base; SigLIP/ColQwen are optional packs only.
- **Optional packs** (Higgs Audio v2, SigLIP-2, ColQwen2.5) added later only if wanted.
- **Prune the environment:** only CUDA-build PyTorch; strip caches/tests.
- **Targets:** **lean core ≈ 40–55GB**; **full suite ≈ 150–200GB.**

---

## UX / User Journey Across the Project
1. **Start.** Run `./start_offline_ai.sh`; the backend starts and serves the dashboard; the browser opens.
2. **Dashboard.** Six tiles: **Text Hub, Image Studio, Audio Studio, Video Studio, Atelier, Knowledge Base.** At the top, the **VRAM and RAM meters** are always visible. A **"Release VRAM"** button frees GPU memory on demand.
3. **Open a product.** Click a tile. **No model loads yet** — the product page opens first.
4. **Act → lazy load.** Models load only when the user acts: a chatbot-style feature loads on the **first message**; a service-style feature loads on **input submission**. The Model Manager unloads any previously-loaded product's models first (VRAM meter rises).
5. **Use the product.** For chatbots, replies **stream token-by-token** (see Backend → streaming). For services, the result returns when the job finishes; models stay resident so the user can refine.
6. **Unload.** Chatbots unload after ~10 min idle; services unload on leaving the product or after ~5 min idle. **Only one product's models are ever in memory.**
7. **Privacy.** Leaving a product **wipes** its live session (chat text, in-memory results, temp uploads). The **Knowledge Base** holds only documents the user explicitly added, exists only while the server runs, and is **wiped on server stop and on server start** — nothing survives a restart. Conversations are never written to the Knowledge Base.
8. **Shut down.** Closing the app stops the backend; no conversation data is left behind (only the Knowledge Base the user chose to build). The Knowledge Base and every session folder under `session_tmp/` are wiped at stop, and again at the next start in case of a crash (KI-149).

---

## Project Folder Structure
Each product lives in its own self-contained folder, so handing over "the code for Virtual Staging" is one command, `python scripts/export_product.py virtual_staging`: a zip of `backend/products/image_studio/virtual_staging/` and its page, with a manifest of the shared parts it needs (Task 9.3). The tree below is the layout as built (2026-12-17).

```
offline_ai/
├─ start_offline_ai.sh             # the launcher: backend (serves the frontend); --open opens the browser, --dev restarts on edits
├─ requirements.txt                # the app's Python packages (FastAPI, faster-whisper, sentence-transformers, FAISS, ...)
├─ wheelhouse/                     # offline package installers (gitignored)
├─ env/                            # Python virtual environment (gitignored)
├─ hf_home/                        # SINGLE shared model cache for ALL products (gitignored)
├─ models_gguf/                    # the VLM's GGUF backbone + mmproj
│
├─ engines/
│  ├─ comfyui/                     # ComfyUI (checkout + venv) — shared image/video engine
│  ├─ llama_cpp/                   # llama-server — serves the VLM (GGUF + mmproj)
│  └─ fluxgym/                     # the LoRA trainer (its own venv) + its T5 in models/
├─ training_runs/                  # one folder per LoRA training run (runtime, gitignored)
├─ session_tmp/                    # each product's session files (runtime; wiped when the product is left, and at server start and stop)
│
├─ backend/
│  ├─ main.py                      # FastAPI app; API routes + serves the static frontend
│  ├─ model_manager.py             # loads/unloads; tracks VRAM/RAM; leases; release-all-VRAM
│  ├─ idle_policy.py               # the idle windows (chatbot 600 s, service 300 s) and the sweeper
│  ├─ job_context.py               # job tickets: a wipe cancels the product's running jobs (KI-002)
│  ├─ comfy_driver.py              # starts/stops ComfyUI, runs a workflow, fetches results, OOM fallback
│  ├─ dev_mode.py                  # --dev: backend auto-restart + page reloads (Linux); dev_mode_client.js is its page half
│  ├─ origin_guard.py              # answers only the app's own pages (KI-004)
│  ├─ uploads.py                   # uploads with a size limit, written straight to disk
│  ├─ clip_io.py                   # short clips in and out with ffmpeg
│  ├─ host_memory.py               # gives a model's RAM back to the system after an unload
│  ├─ job_names.py                 # the plain job names in the "Busy" messages
│  ├─ model_json.py                # reads the JSON in a model's reply, small slips mended
│  ├─ vlm.py                       # Qwen2.5-VL load/serve via llama.cpp (GGUF+mmproj); memory guard; SSE streaming
│  ├─ resource_monitor.py          # feeds the live VRAM/RAM meters
│  ├─ session.py                   # ephemeral in-memory sessions; rolling summary; wipe-on-exit, at start and at stop
│  ├─ chat_memory.py               # what the user said in a long chat, kept word for word (KI-182)
│  ├─ knowledge_base/              # shared RAG store (wiped on server start/stop), used by the text features that switch it on
│  │  ├─ kb_service.py             # add/list/open/download/delete/clear; ingest; query
│  │  ├─ ingest.py                 # parse+chunk docs, VLM-caption images, transcribe video+audio
│  │  ├─ retrieve.py               # bge-m3 retrieval (+ SigLIP-2 visual)
│  │  ├─ colqwen_index.py           # optional page-as-image indexing (VLM-unload swap)
│  │  ├─ file_server.py             # serves ONLY files in store/ (open-in-tab / download)
│  │  ├─ lifecycle.py               # wipe store on server start AND stop
│  │  └─ store/                     # FAISS index + originals (cleared on every start/stop)
│  ├─ config.py                    # paths, offline switches, the model table
│  └─ products/                    # ONE folder per product (easy hand-off)
│     ├─ text_hub/                 # chatbot personas + service-style: translation, novel, essay
│     ├─ image_studio/             # generate/edit/sketch/style/try-on/custom-subject/face swap/enhance
│     │  ├─ loras/                 # the LoRA store (interior style, trained and uploaded LoRAs; survives restarts)
│     │  └─ virtual_staging/       # staging + place-my-furniture + multi-view + pan-and-zoom clip + touch-up + look-around (a mode)
│     ├─ audio_studio/             # TTS + cloning / STT / music
│     ├─ video_studio/             # face swap, upscale, style
│     └─ atelier/                  # umbrella; each sub-module loads only its own models
│        ├─ language_teacher/      # 7-language course generator + practice
│        ├─ wedding/               # full-lifecycle wedding helper
│        ├─ brand_designer/        # logo + brand kit
│        └─ clothes_designer/      # design clothes + try them on
│
├─ frontend/                       # STATIC site (HTML/CSS/JS) — no build step
│  ├─ index.html                   # dashboard: 6 tiles
│  ├─ css/style.css
│  ├─ js/
│  │  ├─ resource_meter.js         # always-visible VRAM/RAM bars
│  │  ├─ release_vram.js           # the Release VRAM button in every top bar
│  │  ├─ job_cancel.js             # the Cancel button beside every job's progress bar
│  │  ├─ session_wipe.js           # wipes the product's session when its page is left
│  │  ├─ stream.js                 # reads SSE token stream into chat bubbles
│  │  ├─ api.js                    # fetch() helpers to /api
│  │  └─ <product>.js, ...         # one script per page and Atelier module; mask brush, recorder, 360° viewer
│  └─ pages/                       # text_hub, image_studio, audio_studio, video_studio,
│                                  # atelier (+ its sub-module views), knowledge_base, dev_chat (dev only)
│
├─ scripts/                        # packaging + per-phase verify + acceptance scripts
│  ├─ download_all.py              # fetch models into hf_home/ + models_gguf/ (--phase N, --packs)
│  ├─ download_comfy_models.py     # every ComfyUI model file, by group
│  ├─ build_wheelhouse.sh          # pip download -r requirements.txt -d wheelhouse
│  ├─ install_offline.sh           # venv + pip install --no-index from wheelhouse
│  ├─ setup_comfyui_linux.sh, build_llama_cpp_linux.sh  # the Linux engine installs
│  ├─ test_*.py, check_workflows.py # real-hardware smoke tests (Phase 8)
│  ├─ demo_*.py                    # mock-mode demos (scripts/README.md)
│  ├─ acceptance.py                # the master acceptance suite (Task 9.1, docs/ACCEPTANCE.md)
│  ├─ export_product.py            # one product as a zip with a manifest of what it needs (Task 9.3)
│  ├─ size_audit.py                # what the install takes on disk, and what could go (Task 9.2; deletes nothing)
│  └─ verify_phase*.py             # per-phase offline checks (0–3, 5–7; Phase 4 has none; run for real in Phase 8)
│
├─ 01_PROJECT_DESIGN.md            # this document (lives at the repo root)
├─ 02_DEVELOPMENT_PLAN.md          # the build plan (repo root)
├─ dev_phases/                     # task-level build guide — read before coding
│  ├─ 00_CLAUDE_MODEL_GUIDE.md     # which Claude model + effort per task
│  ├─ 01_SANDBOX_WORKFLOW.md       # mock-first, GPU-free workflow (mandatory)
│  └─ PHASE_0_*.md … PHASE_9_*.md  # one doc per phase (0–7 build, 8 bring-up, 9 acceptance)
│
└─ docs/                           # generated during the build (created as phases run)
   ├─ PROJECT_STATUS.md            # read first: where things stand and what's next
   ├─ DEFERRED_VERIFICATION.md     # the Phase-8 hardware-check ledger
   ├─ KNOWN_ISSUES.md · BRINGUP_LOG.md · OWNER_DECISIONS.md
   ├─ INSTALL_LINUX.md · MODEL_SOURCES.md · COMFYUI_CUSTOM_NODES.md · FLUXGYM_SETUP.md
   ├─ VERIFY_PHASE0.md … PHASE7.md # per-phase offline checklists (Phase 4's is a retired note)
   ├─ VRAM_MEASURED.md             # what every job takes on the 16 GB card (Task 8.4)
   └─ ACCEPTANCE.md · TROUBLESHOOTING.md · LICENSES.md · SIZE_REPORT.md  # Phase 9
```

**Each product/sub-module folder** contains `service.py`, its ComfyUI `workflows/` or prompts, a per-module `README.md`, and helpers — so handing over, say, Virtual Staging is `scripts/export_product.py virtual_staging`, which zips that folder and its page with a `MANIFEST.md` of the shared modules, models, licences and engines it needs. **Shared things** (the model cache, the VLM, ComfyUI, the Knowledge Base) are *referenced*, never copied per product.

---

## Master Download List (everything to fetch on the dev machine)

> **GATED** items require a one-time Hugging Face login + license acceptance on the dev machine. **No Node.js/npm.** The VLM is served by **llama.cpp**.
>
> This table names the jobs. The exact files, repos, folders, sizes and licences, including the Q4_K_M out-of-memory fallbacks, the preprocessor checkpoints, the interior LoRA and the face tools, are in `docs/MODEL_SOURCES.md` and the two downloaders (`scripts/download_all.py`, `scripts/download_comfy_models.py --list`). Rows corrected to the code on 2026-12-13.

**Toolchain (official):**
- NVIDIA GPU driver: https://www.nvidia.com/en-us/drivers/
- CUDA Toolkit (only if compiling native extensions): https://developer.nvidia.com/cuda-downloads
- uv (brings Python 3.12): https://docs.astral.sh/uv/
- git, curl, wget, ffmpeg, build-essential: from the distribution
- 7-Zip (encrypted transit archive): https://www.7-zip.org/download.html
- llama.cpp (serves the VLM, GGUF + mmproj vision; built from source by `scripts/build_llama_cpp_linux.sh`): https://github.com/ggml-org/llama.cpp
- ComfyUI (cloned by `scripts/setup_comfyui_linux.sh`): https://github.com/comfyanonymous/ComfyUI
- ComfyUI-Manager (optional; the Linux setup doesn't install it): https://github.com/ltdrdata/ComfyUI-Manager

**AI models:**

| Job | Identifier | Note |
|---|---|---|
| **Text + vision brain (all text, captioning, RAG)** | Qwen2.5-VL-7B-Instruct **GGUF** — backbone `...-Q4_K_M.gguf` **+** `...-mmproj-f16.gguf` (both files, same folder) | served via llama.cpp; GGUF repo: `ggml-org/Qwen2.5-VL-7B-Instruct-GGUF` |
| RAG text embeddings | `BAAI/bge-m3` | MIT; CPU |
| Image base — primary (most tasks + training) | FLUX.1-dev → **flux1-dev fp8 safetensors (~11.9GB)** from `Kijai/flux-fp8` (`ComfyUI/models/unet/` for inference; also FluxGym for training) | not gated (the licence is still FLUX.1-dev non-commercial); the file training requires, reused for inference |
| Image base — control-heavy tasks | `city96/FLUX.1-dev-gguf` → **flux1-dev-Q5_K_S.gguf (~8.3GB)** | used only where fp8 + ControlNet busts 16GB (staging, sketch, style-CN, multi-view) |
| Text encoders | `city96/t5-v1_1-xxl-encoder-gguf` (T5, Q5_K_M, offload to RAM) + `comfyanonymous/flux_text_encoders` (clip_l) → `models/clip/` | |
| VAE | `black-forest-labs/FLUX.1-dev` → `ae.safetensors` → `models/vae/` | GATED |
| GGUF loader (node) | GitHub `city96/ComfyUI-GGUF` | + a MultiGPU/DisTorch offload node for T5→RAM |
| Flux control (depth/canny/pose/soft-edge) | `Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro-2.0` (FP8: `ABDALLALSWAITI/FLUX.1-dev-ControlNet-Union-Pro-2.0-fp8`) → `models/controlnet/` | ~4GB / FP8 smaller |
| Flux lineart / straight-line (MLSD-equivalent, sketch) | `TheMistoAI/MistoLine_Flux.dev` | loaded by core ComfyUI's ControlNetLoader; no extra node suite (KI-070) |
| MLSD + other preprocessors (node) | GitHub `Fannovel16/comfyui_controlnet_aux` | feeds line-maps to the ControlNet |
| Flux IP-Adapter (reference/style) | `XLabs-AI/flux-ip-adapter-v2` (in use) and `XLabs-AI/flux-ip-adapter` (v1), `openai/clip-vit-large-patch14` as `clip_vision_l`, + node GitHub `XLabs-AI/x-flux-comfyui` (patched, KI-088) | Generate's reference, Style, furniture placement |
| Inpaint/outpaint + try-on base | FLUX.1-Fill-dev: fp8 from `boricuapab/flux1-fill-dev-fp8`, Q5_K_S from `YarvixPA/FLUX.1-Fill-dev-GGUF`, Q4_K_M fallback from `t8star/FLUX.1-Fill-dev-GGUF-Aix` | GATED (accept on `black-forest-labs/FLUX.1-Fill-dev` and on `boricuapab/flux1-fill-dev-fp8`) |
| Virtual try-on | GitHub `nftblackmagic/catvton-flux` → **LoRA weights** on FLUX.1-Fill-dev → `models/loras/` | 16GB-viable via LoRA (full weights need 40GB) |
| Background removal | `ZhengPeng7/BiRefNet` | MIT; base-independent |
| Upscale | GitHub `xinntao/Real-ESRGAN` | base-independent |
| Face restore | GitHub `TencentARC/GFPGAN` | base-independent |
| Face swap | GitHub `Gourieff/ComfyUI-ReActor` + InSwapper + `buffalo_l` (`Gourieff/ReActor`) + ReActor's NSFW check (`AdamCodd/vit-base-nsfw-detector`, KI-150) | research/non-commercial |
| LoRA training | GitHub `cocktailpeanut/fluxgym` | trains Flux LoRA on 16GB (fp8 base) |
| **TTS + voice cloning (all speech)** | XTTS-v2 (the downloader takes the `tts-hub/XTTS-v2` mirror) | single voice engine; all 7 languages; non-commercial (CPML) |
| Emotional narration (optional) | `bosonai/higgs-audio-v2-generation-3B-base` + `bosonai/higgs-audio-v2-tokenizer` | heavy; optional pack |
| Transcription / video-audio RAG | `Systran/faster-whisper-large-v3` | MIT |
| Music | `ACE-Step/ACE-Step-v1-3.5B`, run by the `acestep` package (GitHub `ace-step/ACE-Step`) | Apache |
| **Knowledge-Base visual packs** | `google/siglip2-*` (co-resident visual embeddings); `vidore/colqwen2.5-v0.2` with its base `vidore/colqwen2.5-base` (visual-PDF, loaded via VLM-unload swap at ingestion) | both usable on 16GB; improve image / visual-doc retrieval |

---

## 1. Backend (in detail)
**Plain-language summary:** the backend does the thinking, manages the hardware, and serves the web pages.

### What it does
- **Serves the API and the static frontend.** API routes under `/api/...`; the `frontend/` folder is served as the website.
- **Manages models and memory (the Model Manager).** Knows each product's required models and VRAM cost; the first action in a product unloads the previous product's models and loads its own; enforces one-product-at-a-time. A running job's models are never unloaded under it: a request that needs them gone is refused with a busy message instead (KI-001).
- **Serves the VLM brain.** `vlm.py` loads Qwen2.5-VL-7B-Instruct (GGUF backbone + mmproj-f16) via **llama.cpp (`llama-server`)** and answers text + image/video prompts. It applies a **memory guard** (cap images-per-prompt, image resolution, video-frame count) so vision work stays within 16GB. It **lazy-loads** the model only on the first chat/first submit, and unloads it on the idle timeouts above.
- **Streams chatbot replies (Server-Sent Events).** For chatbot-style features the reply is streamed token-by-token so the user sees a live "typing" effect. llama.cpp produces tokens one at a time; FastAPI wraps that generator in a **`StreamingResponse`** with media type `text/event-stream`, emitting each token as a `data:` event; the browser reads the stream incrementally (`fetch()` + `ReadableStream`) and appends each chunk to the chat bubble. This needs no extra library and works fully offline. (Service-style features don't stream: they start a background job and the page polls it until the result is ready.)
- **Hosts the shared Knowledge Base.** `knowledge_base/` is a shared RAG store that Text Hub's Chatbot and Essay Writer query when their **Use Knowledge Base** switch is on, and Atelier's Wedding planner always does (each falls back to model-only answers when empty). Documents, images, videos, and **audio (mp3/wav)** the user adds are parsed/captioned/transcribed once and indexed into a FAISS store on disk (`knowledge_base/store/`) alongside the original files. The store lives **only while the server runs** and is **wiped on server start and stop** (see Appendix A). Items can be opened in a new tab or downloaded, deleted individually, or cleared entirely from the frontend.
- **Releases all VRAM on demand** — one command (the button in every page's top bar) unloads everything, even models a running job holds: it stops llama-server, asks ComfyUI to free its memory, ends a running LoRA training and clears PyTorch's GPU cache.
- **Cancels one job on demand** — the button beside a job's progress bar stops that job alone; its models stay loaded.
- **Stays offline** — sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HOME` at startup.
- **Answers only its own pages** — there is no login, so `origin_guard.py` refuses requests that come from other web pages (KI-004). To open the app under another name, list that name in `OFFLINE_AI_ALLOWED_HOSTS`.
- **Keeps everything ephemeral across restarts.** Live chat text, in-memory results, and temporary uploads live only in memory / a temp folder (`session_tmp/`) and are wiped when the product is left, and all of them when the server starts and stops (`session.py`, KI-149); a chat **rolling summary** is kept in memory during a session so the bot can synthesize earlier answers, then wiped. The **Knowledge Base** is stored on disk only **while the server runs** and is **wiped on server startup and shutdown** (startup wipe covers a prior crash). Only user-added source documents ever go into it; conversation text never does.
- **Feeds the meters** — `resource_monitor.py` reports live VRAM (via `pynvml`) and RAM.

### Key backend endpoints
- `GET /api/products`; `POST /api/products/{id}/activate` (opens page; load is deferred to first action).
- Product actions live under one prefix per product: `/api/text_hub/...` (`/chat` [SSE stream], `/translate/start` [the page's translation job], `/translate` [the same in one call, for scripts], `/essay`, `/novel`), `/api/image_studio/...` (`/generate`, `/staging/multiview`, ...), `/api/audio_studio/...`, `/api/video_studio/...`, `/api/atelier/<module>/...`. Only `activate` sits under `/api/products/{id}`.
- **Knowledge Base:** `POST /api/kb/add` (ingest a document), `GET /api/kb/status/{doc_id}`, `GET /api/kb/list`, `GET /api/kb/file/{doc_id}`, `DELETE /api/kb/{doc_id}`, `POST /api/kb/clear`, `POST /api/kb/query` (text features query the KB in-process, not through this route).
- `GET /api/resources`; `POST /api/vram/release`; `POST /api/session/wipe`; `GET /api/models/status` (what is loaded, by the Model Manager's estimates); `GET /api/jobs/running` (the plain names of the jobs running now: the Release VRAM button asks "A job is running. Stop it and free the GPU?" while there are any); `POST /api/jobs/{job_id}/cancel` (the Cancel button).
- ComfyUI jobs: `GET /api/comfy/jobs`, `GET /api/comfy/job/{job_id}`. Dev only: `POST /api/dev/submit`, `POST /api/dev/chat`, `GET /api/dev/state` (dev-mode reloads).
- `GET /` and static routes — serve the frontend.

### How models are served
The **VLM** via llama.cpp (`llama-server`), using the GGUF backbone + mmproj, streamed over SSE for chat; **image/video** via ComfyUI (with its free-memory call between products); **audio and retrieval models** (faster-whisper, bge-m3, XTTS-v2, ACE-Step, the optional visual packs) loaded directly in Python and unloaded when the product is left or idles out.

---

## 2. Frontend (in detail)
**Plain-language summary:** a plain static website (HTML/CSS/JS) served by the backend — no React, no Node, no build step.

- **The launcher** (`index.html`) — a grid of product tiles.
- **The always-visible resource meter** (`resource_meter.js`) — two live bars (VRAM, RAM) on every page, polling `/api/resources`.
- **The "Release VRAM" button** (`release_vram.js`) — one `fetch()` to `/api/vram/release`.
- **The "Cancel" button** (`job_cancel.js`) — beside every job's progress bar; one `fetch()` to `/api/jobs/{job_id}/cancel`.
- **One page per product** under `pages/`.
- **Exit = wipe** — leaving a product calls `/api/session/wipe`, which also cancels the product's running jobs and discards what they produced (a LoRA training and a Knowledge Base ingestion go on; KI-002).
- **No build:** the files in `frontend/` are the final site; FastAPI serves them directly; pages use plain `fetch()` (helpers in `api.js`).

---

> **Note for all product sections:** the model and format for every job are fixed by **"The One Model & Format Rule"** table near the top. Product sections name the job, not a menu.

## 3. Text Hub (all text work — chatbot-style + service-style)

### 3.1 Product Objective
All text features through the **VLM brain**. The Chatbot and the Essay Writer can ground on the shared **Knowledge Base** when the user switches it on. Two interaction styles live here: **chatbot-style** (turn-by-turn conversation) and **service-style** (submit input → get a finished output). Translation and the novel/essay writers are service-style, not chat — which is why this is the "Text Hub," not a chatbot.

### 3.2 Features
Text Hub's page shows **four choices: Chatbot, Translation, Novel Writer, Essay Writer.**

**Chatbot** (streamed; load on first message; unload after ~10 min idle):
- Opens as a **general chatbot** with a **persona selector**. The user can select **one persona at a time**; with **none selected it stays general**; **unselecting a persona returns to general.** **Switching persona clears the session** (each persona has its own system prompt; mixing histories would confuse the model).
- **Personas:** software engineer, architectural consultant, history, cooking, movie, politics, sports, finance, economy, health, MathGPT, virtual CEO assistant, idea-generator, HR expert, **artist** (teaches drawing, painting, colour, composition, art history; critiques a dropped image of the user's work), **musician** (teaches theory, instruments, songwriting, music history; gives song lyrics). A 7B model's recall of song lyrics is unreliable, so the Musician says so every time and quotes lyrics the user pasted or attached exactly; pasting or attaching the lyrics is the reliable path.
- **Attached files:** the user can attach documents (PDF, DOCX, TXT, Markdown, CSV, HTML, subtitles/lyrics files, ...) straight into the chat. They are read on every message (the passages that best match it when they are long), kept for the session only, and wiped on exit. Images are dropped per message as before.
- **Session-aware answers** within a session (in-context history + rolling summary; the facts the user gave stay in their own words, KI-182; wiped on exit or persona switch).

**Service-style** (submit → result; load on submit; unload on exit/idle):
- **Translation** across the supported languages.
- **Novel Writer** and **Essay Writer**, incl. **200–300 page books** (story → chapters and scenes planned for the whole book → prose, with a story bible, rolling summaries and the facts noted from earlier chapters). What comes out is a draft: events can repeat, above all in a long book, and the page says so (KI-239).
- The **Essay Writer** also takes **attached files** (documents and images) that the outline and every section draw on.

**Knowledge-Base grounding with fallback (Chatbot and Essay Writer only, behind a switch):** a **"Use Knowledge Base"** switch, **off by default**, on the Chatbot and the Essay Writer. With it on, the task retrieves relevant material when the KB has content, and **when the KB is empty or has nothing relevant it answers from the model's own knowledge.** **Translation and the Novel Writer never use the Knowledge Base** (owner decision, 2026-12-08). Attached files are separate from the KB and are used whether the switch is on or off.

### 3.3 Technical Stack
- **Brain:** Qwen2.5-VL-7B-Instruct (GGUF + mmproj), served by llama.cpp; chatbot replies streamed over SSE.
- **Grounding:** the shared **Knowledge Base** (see §8), Chatbot and Essay Writer only, when switched on — Text Hub keeps no index of its own; it queries the project-wide KB, which returns nothing when empty (→ model-only answer). Attached files are parsed once with the KB's parsers and held in the session; each prompt gets an excerpt that fits a token budget.
- **Long-book method:** premise → the story in acts, with its ending → chapter outline → all scenes of the book → prose. The whole book is planned before its first scene is written. After each chapter the model notes what happened; those notes feed the **story bible** injected each call, the **rolling chapter summaries**, and the **facts** each scene looks up, for consistency.

### 3.4 UX / User Journey
Dashboard → **Text Hub** → four cards: **Chatbot / Translation / Novel Writer / Essay Writer** (no model loaded yet).
- **Chatbot:** opens in general mode with a persona selector. Selecting a persona (one at a time) re-frames the assistant and **clears the chat**; unselecting returns to general (also clearing). Typing the first message lazy-loads the VLM and the reply **streams in live**; with **Use Knowledge Base** on, answers are grounded in the KB when it has something relevant, otherwise from the model alone. **Attach files** adds documents the chat reads on every message; a "read:" chip shows which files a reply used.
- **Translation / Novel / Essay:** fill the form and press **Translate** / **Start draft** / **Write essay** → loads the model and runs it (all three run as jobs with a progress view and a Cancel button; a book builds chapter by chapter, and only one essay or book runs at a time). The Essay Writer can take attached files and, with its switch on, ground on the KB.
Live text is wiped on exit; essays and novels are kept by downloading them (.md / .txt), a translation with its Copy button, and documents worth grounding on are added to the Knowledge Base explicitly.

### 3.5 Product Folder Structure
```
backend/products/text_hub/
├─ service.py            # mode routing (chat vs service), persona switching, SSE streaming
├─ personas.py           # all persona system prompts
├─ translate.py          # service-style translation
├─ writers.py            # essay writer (outline → sections → assemble; revise one section)
├─ longform.py           # novel writer (whole-book plan + story bible + rolling summaries + facts from earlier chapters)
├─ prose.py              # asks the model for text and gets all of it (cut-off, repeated or wrong-language replies asked again)
├─ text_checks.py        # finds those replies without a model
├─ length_wish.py        # "make it twice as long" as a number of words
├─ jobs.py               # async essay / novel / translation jobs
├─ kb_client.py          # queries the shared Knowledge Base (backend/knowledge_base)
├─ attachments.py        # files attached to the Chatbot / Essay Writer (session-only)
└─ README.md
frontend/pages/text_hub.html (+ js)
```
(Document/image/video ingestion and the vector index no longer live here — they belong to the shared **Knowledge Base** in §8, which Text Hub queries.)

---

## 4. Image Studio (all image work)

### 4.1 Product Objective
One home for every image task, all on a **single image model family: Flux.1-dev** (fp8 as the primary base, GGUF Q5_K_S for the control-heavy tasks, FLUX.1-Fill-dev for inpainting and try-on; §4.3). It also hosts **Virtual Staging** as a mode, since it starts from an uploaded image (Image-to-3D was removed on 2026-12-12).

### 4.2 Modes / Features
- **Generate** (Flux): text-to-image, **image-to-image**, and **reference-guided** generation — one or two reference images via **IP-Adapter** (carry content/style) and **ControlNet** (depth/canny/pose). Flux is not text-only.
- **Edit** (FLUX.1-Fill + toolkit): inpaint/outpaint, background removal/replacement, upscaling 2×/4×, blemish/face restoration.
- **Sketch → Image** and **Style Transfer** (Flux GGUF Q5_K_S + ControlNet; Style adds an optional reference through IP-Adapter v2): each its own mode.
- **Try-On** (FLUX.1-Fill + CatVTON-Flux LoRA): clothes designer + virtual try-on.
- **Custom Subject (Person or Object) trainer** (FluxGym): split train/infer.
- **Face swap** (ReActor). (The child-face "guess" novelty was removed on 2026-12-12.)
- **Virtual Staging** *(the #1-priority workflow)* — furnish/restyle/exterior + **Place My Furniture** (masked placement) + **multi-view** + a **look-around tour** (added 2026-12-08: a Street-View-style 360° view per room, from one photo — the AI invents the walls it cannot see — or a phone panorama, with rooms linked by arrows and the tour exportable as one offline HTML file). The AB-723 disclosure export was scoped out by the owner (not built; results download as `staged.png`).
- *(Image-to-3D (TripoSR: one photo → mesh + turntable) was removed on 2026-12-12.)*
- **Enhance** (added 2026-12-08) — one-click photo enhancer: exposure/colour fix, denoise and sharpen on the CPU (no model), then an upscale to 1×/2×/4× (Real-ESRGAN), with optional face restore (GFPGAN) and an optional **AI detail** pass (Flux fp8 img2img at a low denoise, 0.1–0.45). Each model step loads on its own; with the optional steps off and 1× it loads nothing.

### 4.2b Per-task model map (base format + tools)
The base is always paired with the shared T5 (offloaded to RAM) + CLIP-L + VAE (implicit below). **Rule: base + stacked ControlNet/IP-Adapter → GGUF Q5_K_S; everything else → fp8.**

| Task | Base + format | Other models / tools |
|---|---|---|
| Text-to-image | Flux.1-dev **fp8** | — |
| Image-to-image | Flux.1-dev **fp8** | — |
| Reference-guided gen | Flux.1-dev **fp8** *(→ Q5_K_S if OOM at 1024px)* | XLabs IP-Adapter v2 at 0.7 (+ CLIP-vision); optional ControlNet Union Pro 2.0 (depth/canny/pose) |
| Inpaint / outpaint | FLUX.1-Fill-dev **fp8** | — |
| Background replacement | FLUX.1-Fill-dev **fp8** | BiRefNet (removal) |
| Virtual try-on | FLUX.1-Fill-dev **fp8** | CatVTON-Flux LoRA; the user paints the clothing mask (the automatic mask was dropped, KI-049) |
| Custom Subject — **training** | Flux.1-dev **fp8** (required) | FluxGym; VLM captioning |
| Custom Subject — inference | Flux.1-dev **fp8** | trained `.safetensors` LoRA |
| Sketch-to-image | Flux.1-dev **GGUF Q5_K_S** | ControlNet Union Pro 2.0 / MistoLine + MLSD prep |
| Style transfer (ControlNet) | Flux.1-dev **GGUF Q5_K_S** | ControlNet Union Pro 2.0 (+ IP-Adapter v2 at 0.85 with a style reference, in the same pass) |
| **Virtual Staging** — furnish / restyle | FLUX.1-Fill-dev **GGUF Q5_K_S** (Fill-inpaints a band over the floor) | Union depth; the VLM names the floor and describes a style reference (no IP-Adapter) |
| **Virtual Staging** — exterior | Flux.1-dev **GGUF Q5_K_S** (img2img) | MistoLine (lineart/MLSD) + Union depth |
| Place My Furniture (masked) | FLUX.1-Fill-dev **GGUF Q5_K_S** | BiRefNet cutout pasted into the mask, then one Fill + IP-Adapter v2 pass (denoise 0.65; 0.45 under 10 % of the picture) |
| Multi-view staging | Flux.1-dev **GGUF Q5_K_S** | first FLUX.1-Fill-dev Q5_K_S paints the photo wider once, and every angle is cut from that (KI-258); then depth ControlNet (seed/style locked) |
| Pan-and-zoom clip | none: made in code, on the CPU | a crop of the staged photo moves across it (push in, pan left to right, pan right to left); 5 s at 30 fps, up to 1920 px; every frame is the photo |
| Look-around 360 (per room) | FLUX.1-Fill-dev **fp8** (paint the unseen parts, 1536×768) | the VLM first names the room's colours from the photo (KI-229); optional staging pass (the furnish/restyle Fill recipe above, with the VLM's floor phrase); Real-ESRGAN to 4096×2048 |
| Enhance — AI detail (optional) | Flux.1-dev **fp8** (img2img, low denoise, ≤1024px) | then GFPGAN / Real-ESRGAN, each loaded alone |

Base-independent (no Flux base loaded): **upscale** Real-ESRGAN, **face restore** GFPGAN, **face swap** ReActor (+ InsightFace), **bg removal** BiRefNet.

### 4.3 Technical Stack
- **Base (one model, two formats): Flux.1-dev.** **fp8 (~11GB)** is the primary base — used for training AND for every task that fits in 16GB (T2I, image-to-image, single-reference, background fill, custom-subject inference). **GGUF Q5_K_S (~8.3GB)** is used only for control-heavy tasks where fp8 + control models bust 16GB (Virtual Staging, sketch-to-image, style-via-ControlNet, multi-view). T5 always offloaded to system RAM. **Flux toolkit:** ControlNet Union Pro 2.0 (FP8) for depth/canny/pose/soft-edge; **MistoLine Flux** for lineart/straight-line (the MLSD-equivalent for architecture); **IP-Adapter** for reference; **FLUX.1-Fill-dev** for inpaint/outpaint/try-on; **CatVTON-Flux LoRA** (on FLUX.1-Fill) for try-on; base-independent **BiRefNet** (bg), **Real-ESRGAN** (upscale), **GFPGAN** (face restore), **ReActor** (face swap). **LoRA training:** FluxGym (fp8 base, low-VRAM). **Captioning for training:** the VLM auto-captions (review before train). **Staging multi-view:** depth-locked re-render of each extra angle.
- **VRAM note (why the split):** fp8 base alone ≈13.5–15.5GB (fits); fp8 + ControlNet ≈16–18GB (busts) → so control-heavy tasks use GGUF Q5_K_S, which with ControlNet + IP-Adapter lands ~13–15GB (fits). Every staging step is one pass (since 2026-12-11); fallback Q4_K_M. Single-reference sits at the fp8 edge → drop to Q5_K_S if it OOMs at 1024px.
- The Model Manager loads only the models the **active mode** needs, so Image Studio never exceeds 16GB.

### 4.4 UX / User Journey
Dashboard → **Image Studio** → pick a **mode** (Generate / Edit / Sketch → Image / Style Transfer / Try-On / Custom Subject / Face Swap / **Virtual Staging** / Enhance). The page opens with no model loaded; **submitting the mode's input** lazy-loads that mode's models.
- **Virtual Staging:** upload a room photo → structure (MLSD+depth) extracted → choose Furnish/Restyle/Exterior, or **Place My Furniture** (brush a mask, upload a furniture image), or **Multi-view** (consistent extra angles + an optional pan-and-zoom clip) → refine → touch up → upscale → download. (A disclosure export, "Virtually Staged / digitally altered" + retained original for California AB 723, was planned and scoped out by the owner; see Appendix C.) *Honest limit:* no free-roam 3D walkthrough from one photo. The **look-around tour** gives a Street-View-style 360° view per room (turn and zoom in place, arrows to the next room); built from one photo, everything outside the photo is invented.
- **Custom Subject:** Person/Object toggle → upload images → VLM auto-captions → review → train → **download the LoRA**; or **upload a LoRA** and generate.
Live inputs/outputs are wiped on exit.

### 4.5 Product Folder Structure
```
backend/products/image_studio/
├─ service.py            # mode routing
├─ workflows/            # generate t2i/i2i/ref (+ _q5ks) / inpaint / outpaint / removebg / replacebg / upscale / facerestore / faceswap / sketch (+ sketch_union) / style_cn / style_stacked / tryon / tryon_mask / subject_infer / trivial (driver test) JSON
├─ enhance.py            # the Enhance mode's CPU steps
├─ tryon_prep.py         # try-on canvas + mask prep
├─ jobs.py               # pollable jobs
├─ garment_words.py      # what a garment looks like, in words for the try-on
├─ caption.py            # VLM auto-captioning for training
├─ subject_train.py      # person/object LoRA training; emits downloadable .safetensors
├─ subject_infer.py      # loads uploaded LoRA, generates
├─ loras/                # shared LoRA store (referenced, not duplicated)
├─ virtual_staging/      # structure.py, staging.py, describe.py, place_furniture.py, multiview.py, panzoom.py, finishing.py, lookaround.py, room_colours.py, service.py, workflows/
└─ README.md
frontend/pages/image_studio.html (+ js)  # with a mode switcher
```

---

## 5. Audio Studio (TTS + cloning, transcription, music)

### 5.1 Product Objective
All speech and music tasks in one product.

### 5.2 Features
Text-to-speech with **multilingual voice cloning**; transcription; music generation (text prompt; +lyrics; +reference voice; your own singing + generated backing). Voice and singing conversion (RVC) was removed on 2026-12-12.

### 5.3 Technical Stack
- **The single voice engine (TTS + cloning, all 7 languages):** **XTTS-v2** — plain narration and voice cloning everywhere.
- **Optional emotional pack:** Higgs Audio v2 (heavier; load-one-at-a-time).
- **Transcription:** faster-whisper large-v3. **Music:** ACE-Step (text→music; text+lyrics→sung; +reference-voice approximate; "your singing + generated backing" via generate-instrumental-then-mix-your-vocal; also lyrics tags, duration, reference audio, repaint, retake, edit, extend).

### 5.4 UX / User Journey
Dashboard → **Audio Studio** → tabs **Text→Speech / Transcribe / Clone Voice / Make Music**. Models load on **submit**. Clone Voice (XTTS-v2) clones from a ~6s clip. Wiped on exit.

### 5.5 Product Folder Structure
```
backend/products/audio_studio/
├─ service.py
├─ tts.py                # XTTS (TTS + cloning); Higgs optional
├─ numbers_ja.py         # Japanese numbers as words, for the voice
├─ audio_io.py           # decode/encode clips, data URLs
├─ jobs.py               # pollable jobs
├─ stt.py                # faster-whisper
├─ music.py              # ACE-Step incl. instrumental+vocal mix
└─ README.md
frontend/pages/audio_studio.html (+ js)
```

---

## 6. Video Studio (face swap, upscale, style)

### 6.1 Product Objective
Short video editing.

### 6.2 Features
Video face swap; video upscaling, with an optional **Enhance** pass before it (added 2026-12-08: one exposure/colour correction for the whole clip so it cannot flicker, denoise using neighbouring frames, sharpen, optional GFPGAN face restore per frame); **Style**: six looks (cinematic film-look, watercolor, oil painting, ink comic, flat vector, cartoon) made with classic image filters, with a strength slider, no flicker and the audio kept, plus **Anime**, which FLUX redraws a few frames at a time and optical flow carries over the clip (labelled "Redrawn by AI: faces and details may change"). There is no video-generation model: the text/image/video-to-video Generate mode was removed on 2026-12-08 and Wan2.2 on 2026-12-15.

### 6.3 Technical Stack
ReActor video face swap; Real-ESRGAN per-frame upscale (+ OpenCV and GFPGAN for Enhance); numpy + OpenCV filters for Style (CPU, no model), and for its Anime look Flux.1-dev GGUF Q5_K_S + ControlNet Union, Qwen2.5-VL for the scene's description and OpenCV optical flow. **Cut:** every video-generation model (Wan2.2, HunyuanVideo), long/high-res video.

### 6.4 UX / User Journey
Dashboard → **Video Studio** → choose mode → upload → **submit** (Face Swap and Upscale load their model, Style's Anime loads FLUX, its filter looks load none) → render. Expectations set up front: short clips, from seconds (Style's filters) to about ten minutes (Anime). Wiped on exit.

### 6.5 Product Folder Structure
```
backend/products/video_studio/
├─ service.py            # Style's routes and job
├─ filters.py            # Style's six filter looks
├─ redraw.py             # Style's Anime: FLUX keyframes + optical flow
├─ workflows/            # the ReActor video face swap, the FLUX keyframes
├─ render.py             # the shared ffmpeg helpers (frames, mp4, audio)
├─ jobs.py               # pollable jobs with step progress + ETA
├─ faceswap.py
├─ upscale.py            # per-frame upscale + the Enhance option
└─ README.md
frontend/pages/video_studio.html (+ js)
```

---

## 7. Atelier (creative suite)

### 7.1 Product Objective
Atelier is an **umbrella** grouping distinct creative workflows. It is *not* one always-loaded product: each sub-module loads **only its own models** on submit and unloads on exit/idle, so Atelier never exceeds 16GB. All text inside Atelier uses the VLM brain; Wedding's planner grounds on the shared **Knowledge Base**.

### 7.2 Sub-modules
1. **Language Teacher** — self-authoring courses + multi-modal lessons for **English, Spanish, French, German, Russian, Chinese, Japanese**. VLM writes a course (JSON) → lessons render with text, flashcard images (Flux), and **XTTS** audio → speaking practice via **faster-whisper** with word-level feedback. The courses explain themselves in English. *Honest notes:* offline pronunciation scoring is approximate, and the model wrote the course, so it can contain wrong facts (KI-220); the page says both.
2. **Wedding** — full-lifecycle helper that **orchestrates existing engines** (no new heavy models): planning/checklists and a budget (the VLM writes the lines, code does the sums; KI-241), invitations/photo retouch/restore (Image Studio + Flux toolkit), custom song/background music (ACE-Step).
3. *(Storyforge Studio — illustrated, narrated storybooks with a recurring character — was removed on 2026-12-12.)*
4. **Brand Designer** — a logo and brand kit for a product (no new model). VLM brand concept from a short brief (name ideas, taglines, a 5-colour palette with roles, a font pairing, a voice, logo ideas) → Flux draws **text-free** logo marks (symbol, emblem, mascot, line, or a one-letter monogram) → Pillow builds the kit: transparent mark, horizontal/stacked lockups with the name set in a **real font**, app icon, social avatar, palette sheet, business card, brand sheet, optional product mockup, `brand.json`, and a zip. *Honest notes:* Flux can't spell, so lettering is never drawn by the model; the mockup is a flat overlay; nothing checks trademarks offline.
5. **Clothes Designer** — designs clothes for the person in an uploaded **full-body photo**, then tries them on (no new model). Optional VLM read of the photo for **neutral** styling suggestions (never comments on weight, looks, age, ethnicity or gender) → the owner picks per-piece options (top: type, neckline, sleeve, fit, length, fabric, pattern; bottom: type, rise, cut, length…; dress; outerwear) plus cut/occasion/style → Flux designs each piece (1–3 variants) → the chosen variants are tried on the photo **one piece at a time** (bottom or dress, then top, then outerwear): BiRefNet body-outline mask → CatVTON on FLUX.1-Fill → optional Real-ESRGAN 2×. *Honest note:* layering is approximate (outerwear is painted over the top).

### 7.3 Technical Stack
Reuses the master-table jobs: VLM (all text/authoring, brand concepts, the clothes photo read), Flux (flashcards, invitations, logo marks, garment designs; FLUX.1-Fill for Wedding's replace-background), GFPGAN / Real-ESRGAN / BiRefNet (Wedding's photo tools), FLUX.1-Fill + CatVTON with BiRefNet and Real-ESRGAN (the Clothes Designer try-on, Image Studio's recipes), Pillow (the brand kit), XTTS (all narration/voices, incl. all 7 teacher languages), faster-whisper (speaking practice), ACE-Step (music). (Atelier doesn't use Higgs: Language Teacher always narrates with XTTS.)

### 7.4 UX / User Journey
Dashboard → **Atelier** → a **sub-module picker** (Language Teacher / Wedding / Brand Designer / Clothes Designer). Choosing one opens its view on the same page; **submitting its input** lazy-loads just that sub-module's models. Switching sub-modules stops the previous one's running jobs, unloads its models and wipes its session. Live work is wiped on exit; anything worth keeping is exported (a course `.oaicourse.json`, a wedding plan `.oaiwedding.json`, the guest-list CSV, images, songs, the brand-kit zip).

### 7.5 Folder Structure
```
backend/products/atelier/
├─ language_teacher/     # course_author.py, lesson_render.py, speaking.py; exercises.py, corrections.py, wording.py (checks on what the model wrote)
├─ wedding/              # service.py (orchestrates other products), planner.py, presets.py; budget.py, choices.py, hours.py, names.py, tables.py (the budget's sums); invitations.py, lettering.py, photo_tools.py
├─ brand_designer/       # concept.py (VLM), logos.py (Flux), kit.py + fonts.py (Pillow)
├─ clothes_designer/     # catalog.py (piece options), stylist.py (VLM), tryon.py (outline mask + CatVTON chain)
├─ design_jobs.py        # the job / upload helpers the two designers share
└─ README.md
frontend/pages/atelier.html (+ per-sub-module views)
```

---

## 8. Knowledge Base (shared RAG service, lives only while the server runs)

### 8.1 Objective
A **built-in background service** (not a heavy product) providing **one shared RAG store** used by text tasks across the project — Text Hub's Chatbot and Essay Writer (when the user switches it on) and Atelier's Wedding planner. Translation, the Novel Writer and the Language Teacher don't use it. It appears as the **last dashboard tile** so the user can add and manage content. When it's empty, text tasks simply answer from the model's own knowledge (no grounding needed).

### 8.2 What it does
- **Add content:** the user adds **documents (PDF/DOCX/TXT), images, videos, and audio (mp3, wav, etc.)**, up to 4 GB a file. Each is ingested once:
  - *Documents* → parsed + chunked.
  - *Images* → **VLM-captioned.**
  - *Videos* → **keyframes captioned + audio transcribed (faster-whisper).**
  - *Audio (mp3/wav)* → **transcribed with faster-whisper** (with timestamps) — treated like a video's audio track.
  All become text embeddings (bge-m3) in a FAISS index, with the original files kept for answer-time viewing. Optionally, images/keyframes are also given **SigLIP-2 visual embeddings**, and, with that pack switched on, the first 50 pages of every PDF can be indexed page-as-image with **ColQwen2.5** (see §8.3).
- **Query (used by the Chatbot and Essay Writer when switched on, and the Wedding planner):** retrieve the most relevant chunks/captions/segments (only those that score 0.45 or more are used, KI-188); the backend feeds the **original retrieved images/keyframes** (not just captions) to the VLM so answers are grounded in the actual pixels.
- **Open / download content:** each item in the list can be **opened in a new browser tab** when the browser can render it (PDF, images, plain text, mp4, **mp3/wav**); **unsupported types (e.g. docx) download to the local machine instead.** The backend serves these files only from **inside the KB store** (never arbitrary disk paths) so a malformed request can't read other files.
- **Lifetime = the server's lifetime (fully ephemeral across restarts).** The KB is kept on disk **only while the server runs** (disk, not RAM, so large libraries don't exhaust memory). It is **wiped when the server stops and again when it starts** (the start-time wipe is a safety net after a crash). Nothing in the KB survives a restart. Conversation text is never written to it.
- **Manage from the frontend:** a **"Clear Knowledge Base"** button empties everything, and each item has its own **Delete** control (removing it from the index and disk).
- **Ingestion runs in the background:** it goes on after the KB page is left. Its VLM and whisper unload 5 minutes after the last document (at once if the page is left with nothing processing, KI-142); while a document processes they are held for it, so a conflicting request gets "Busy: the Knowledge Base's document processing is still running. …" (KI-001).

### 8.3 Using SigLIP-2 AND ColQwen2.5 (both are usable in this project)
The **default caption-and-index pipeline already does multi-modal RAG with no extra models** (VLM captions → bge-m3 index → VLM sees real images at answer time). Both optional models can be added on a 16GB card because neither needs to be resident *at the same instant* as the VLM in a conflicting way:
- **SigLIP-2 — co-resident, always usable.** It's small (a few hundred MB; CPU or a sliver of VRAM), so it runs **alongside** the VLM. Used at ingestion (embed each image/keyframe visually) and at retrieval (find visually-similar images). Benefit: images become findable by how they *look*, not only by their caption words — better recall on image-heavy libraries.
- **ColQwen2.5 — usable as an ingestion-time load-swap.** It's ~16GB, so it can't sit in VRAM next to the VLM. But **ingestion is a separate step from answering**, so the workable pattern is: when the user adds a PDF (with the pack on), the Model Manager **unloads the VLM → loads ColQwen → indexes the pages (page-as-image) → unloads ColQwen**; the VLM reloads lazily on its next use. Benefit: charts/tables/layout that text parsing loses are captured. This is the "visual-PDF" indexing mode — usable in this project, just as a swap step, not an always-on model.

Bottom line: **RAG works with none of them; SigLIP-2 adds visual image search cheaply; ColQwen2.5 adds visual-PDF indexing via a load-swap.** All three tiers are available on 16GB.

### 8.4 Technical Stack
bge-m3 embeddings (CPU); FAISS index on disk (wiped on server start/stop); VLM for captioning and answer-time vision; faster-whisper for video/audio transcription; **SigLIP-2** for visual image embeddings (co-resident); **ColQwen2.5** for page-as-image visual-PDF indexing (loaded via VLM-unload swap during ingestion).

### 8.5 UX / User Journey
Dashboard → **Knowledge Base** → **Add** documents / images / videos / **audio** (ingested once, with a progress indicator; with the ColQwen pack on, adding a PDF briefly swaps the VLM out for ColQwen). Items appear in a managed list where each can be **opened in a new tab** (or **downloaded** if unsupported) and **deleted**; a **Clear Knowledge Base** button empties everything. From then on, the Chatbot and Essay Writer ground on the KB when their **Use Knowledge Base** switch is on, and the Wedding planner always does (each falls back to model-only when the KB has nothing relevant). The KB exists only while the server runs and is wiped on stop/start.

### 8.6 Folder Structure
```
backend/knowledge_base/            # NOT under products/ — a shared background service
├─ kb_service.py                   # add / list / open / download / delete / clear; query API
├─ ingest.py                       # parse+chunk docs; VLM-caption images; transcribe video+audio
├─ retrieve.py                     # bge-m3 retrieval (+ SigLIP-2 visual)
├─ colqwen_index.py                # optional page-as-image indexing via VLM-unload load-swap
├─ file_server.py                  # serves ONLY files inside store/ (open-in-tab / download)
├─ lifecycle.py                    # wipe store on server startup AND shutdown
├─ store/                          # FAISS index + original files (cleared on every start/stop)
└─ README.md
frontend/pages/knowledge_base.html (+ js)   # list, open/download, per-item delete, Clear button
```

---

## Appendix A — Privacy & Ephemeral Sessions (all products)
Live session/chat state lives **only in memory / a temp folder**, never written to disk or logs; a chat **rolling summary** is kept in memory during a session and wiped with the rest. Temporary uploads used by a product (images, audio, video, documents dropped into a chat) are **securely deleted** on exit. Leaving the product (another page, a tab close, a reload) triggers the wipe, which also cancels the product's running jobs (a LoRA training, designed to run on overnight, and a Knowledge Base ingestion excepted); there is no idle-timeout wipe (an idle timeout unloads models only). The **"Release VRAM"** button frees all GPU memory on demand. The server also wipes all of `session_tmp/` when it starts and when it stops, which covers a stop with a page open and a crash (KI-149).

**The Knowledge Base is also ephemeral across restarts.** It holds only source files the user *explicitly adds*, exists on disk **only while the server runs**, and is **wiped both when the server stops and when it starts** (start-time wipe covers a crash that skipped clean shutdown). Conversation text is never written to it, and the user can delete individual items or clear it entirely from the frontend at any time. Nothing in the project survives a server restart, except on purpose the Custom Subject LoRA store (a trained or uploaded LoRA is a durable artifact).

## Appendix B — Code Protection (transit + at rest)
*(Not used: on 2026-12-17 the owner chose a plain install without an encrypted archive or PyArmor. The repository is public.)*

**Transit:** pack the whole project into one **7-Zip AES-256** archive with **filename encryption on** (`-mhe=on`); send the **password by a separate channel**. **At rest:** optionally **PyArmor**-obfuscate the shipped Python. **Honest limit:** local Python must be decryptable to run, so this defeats casual inspection only — the stated goal.

## Appendix C — Licensing & Disclosure Notes (personal use)
Use is **personal / non-commercial**, so non-commercial licenses (Flux.1-dev, FLUX.1-Fill-dev, CatVTON-Flux, XTTS-v2, ReActor/InsightFace, Higgs, Civitai Flux LoRAs, Qwen-VL terms) are acceptable. **If ever commercialized**, review and swap each as needed.

**Virtual-staging disclosure — verify before relying on it.** A staging export applying a "Virtually Staged / digitally altered" label was planned and then scoped out by the owner (Task 3.6, not built), so nothing applies the label today. The design cited it as **California AB 723 §10140.8 (eff. Jan 1 2026)**. That citation was written from memory and is **not legal advice** — confirm the exact bill number, section, effective date, and whether any such law applies to your jurisdiction and use before relying on it for a real listing. For the personal use assumed here (no real listings) that is acceptable; if staged images are ever used in a real listing, the disclosure duty still applies.
