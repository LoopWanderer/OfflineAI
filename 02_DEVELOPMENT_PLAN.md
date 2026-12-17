# OFFLINE AI — Development Plan

> **What this document is.** The build plan for OFFLINE AI: best-practice notes per capability, the recommended **order** of development, a per-product plan with milestones and risks, a phased roadmap, a size-reduction plan, and a risk register. Companion to `01_PROJECT_DESIGN.md`, which holds the authoritative **"One Model & Format Rule"** table.
>
> **How this plan is executed (read `dev_phases/` next).** The task-level breakdown of every phase lives in `dev_phases/`: start with `00_CLAUDE_MODEL_GUIDE.md`, then the mandatory `01_SANDBOX_WORKFLOW.md`, then `PHASE_0_*` → `PHASE_9_*`. Phases 0–7 are built **GPU-free in Claude Code on web** against a mock engine layer; all real-hardware verification is **authored in-phase but executed in Phase 8** (`dev_phases/PHASE_8_HARDWARE_BRINGUP.md`), with **Phase 9** (`PHASE_9_FINAL_ACCEPTANCE.md`) the final offline sign-off. Phases 8–9 are the consolidated hardware/acceptance stage this document originally called "Final"; the product build order (Phases 0–7) below is unchanged.
>
> **Scope change, 2026-12-08 (owner decision).** rPPG, Video Studio's user-facing Generate mode, PPT Maker, Dance Coach, Acting Coach, Wedding's Keepsakes and Storyforge's short clip were removed after they were built; Atelier's Brand Designer and Clothes Designer, Image Studio's Enhance, Virtual Staging's look-around tour and Video Studio's Enhance option were added. The phase plans below are kept as the record of what was built and in what order; `01_PROJECT_DESIGN.md` and `docs/PROJECT_STATUS.md` describe the product as it is now.
>
> **Scope change, 2026-12-12 (owner decision).** Image Studio's child-face novelty (PuLID-Flux, Phase 2) and Audio Studio's Convert Voice (RVC conversion and train-a-voice, Phase 5) were removed the same way, and later that day Atelier's Storyforge Studio (Phase 6) and Image Studio's Image-to-3D (TripoSR, Phase 4). With rPPG already gone, Phase 4 has no features left.
>
> **Scope change, 2026-12-15 (owner decision).** Wan2.2 is out, so the app has no video-generation model. Virtual Staging's camera sweep is now a pan-and-zoom clip made in code from the staged photo (Phase 3), and Video Studio's Style is six classic image filters plus an Anime look that FLUX redraws (Phase 7).
>
> **Scope change, 2026-12-17 (owner decision).** The target machine is Linux, not Windows, and nothing is tested on Windows. Where this plan says Windows, `.bat` or `llama-server.exe`, read the Linux way in `docs/INSTALL_LINUX.md`.
>
> **Where it stands (2026-12-17):** Phases 0–7 are built, Phase 8 is done except for the runs without a network, and Phase 9 is not started. The tables with every task are in `docs/PROJECT_STATUS.md` §2.
>
> **The non-negotiable rule:** the **final production mode runs completely offline.** Every phase defines an **offline verification** — disconnect the network and confirm the product still works. Under the sandbox workflow that verification is *written* in its phase and *run for real* in Phase 8.

---

## Guiding Principles
1. **Build the foundation before any product** — the offline-packaging pipeline and the Model Manager (load/unload, VRAM tracking, release-all-VRAM, the VLM serving + memory guard) de-risk everything.
2. **One model per job, one fixed format** — the master table. Similar features share the same model.
3. **One multimodal brain** — Qwen2.5-VL-7B-Instruct in **GGUF** (Q4_K_M backbone + mmproj-f16 vision file) handles all text + image/video understanding, served via **llama.cpp** (one program, no vLLM/AutoAWQ).
4. **One image model, two formats** — Flux.1-dev **fp8** as the primary base (training + all tasks that fit 16GB) and **GGUF Q5_K_S** only for control-heavy tasks (staging, sketch, style-CN, multi-view) where fp8 + control models bust 16GB; SDXL is not used. (Child face, the other Q5_K_S user, was removed on 2026-12-12.)
5. **Static frontend** — plain HTML/CSS/JS served by FastAPI; no React/Node/build step.
6. **Simplest, highest-value first** — the shared Knowledge Base + Text Hub first; Atelier and video last.
7. **Verify offline at every phase** — the check is authored in its phase and executed for real in Phase 8 (hardware bring-up), per `dev_phases/01_SANDBOX_WORKFLOW.md`.

---

## Research Notes — Trend / Best Practice per Capability
- **VLM brain.** Qwen2.5-VL-7B understands images and video (long clips, structured outputs, charts/tables). Runs as **GGUF**: a Q4_K_M text backbone (~4.7GB) + an mmproj-f16 vision file (~1.35GB), served by llama.cpp — comfortably inside 16GB with room for vision activation and context. Vision/video processing adds activation memory, so cap images-per-prompt, resolution, and frame count.
- **Multi-modal RAG (shared Knowledge Base).** Default = **caption-and-index** (VLM captions images/keyframes; faster-whisper transcribes **video and audio**; bge-m3 indexes all text incl. captions/transcripts; the VLM sees original retrieved media at answer time) — no new embedder. **Both visual packs are usable on 16GB:** **SigLIP-2** runs co-resident (small) for visual image retrieval; **ColQwen2.5** (~16GB) is used at ingestion via a **VLM-unload load-swap** to index visually-dense PDFs page-as-image. The KB **lives only while the server runs and is wiped on start and stop** (fully ephemeral). Text tasks fall back to model-only answers when the KB is empty.
- **Image (single model: Flux.1-dev, two formats).** **fp8** is the primary base — training (GGUF can't train) plus every task that fits 16GB (T2I, img2img, single-reference, background fill, custom-subject inference; Storyforge until its removal on 2026-12-12). **GGUF Q5_K_S** only where fp8 + ControlNet/IP-Adapter busts 16GB (staging, sketch, style-CN, multi-view; child face until 2026-12-12). Budget with T5 in RAM: fp8 alone ≈13.5–15.5GB fits; fp8+ControlNet ≈16–18GB busts; Q5_K_S+ControlNet+IP-Adapter ≈13–15GB fits. ComfyUI is the offline engine. **Staging:** MistoLine Flux lineart (MLSD-preprocessed) + ControlNet Union Pro 2.0 depth; masked furniture: IP-Adapter + FLUX.1-Fill inpaint; multi-view: depth-locked re-render. *(As built since 2026-12-11: furnish and restyle use FLUX.1-Fill with depth; the MistoLine recipe is the exterior's.)* **Try-on:** CatVTON-Flux LoRA on FLUX.1-Fill (16GB-viable; full weights need 40GB). Stacked ControlNet+IP-Adapter ~13–15GB at Q5_K_S — planned as two **sequential passes** at 1024px, one pass since 2026-12-11; fallback Q4_K_M. Style LoRAs include **realistic and cinematic** as well as stylized. Disclosure required for altered listing photos (AB 723, 2026).
- **LoRA training.** FluxGym (12/16/20GB) trains person OR object LoRAs from 10–30 images on 16GB with an fp8 base; slow — train overnight or on the dev machine, deploy the LoRA. Captioning by the VLM; always auto-caption then review.
- **Audio.** XTTS-v2 = single voice engine (narration + 6-second cloning, all 7 languages). Higgs v2 optional emotional. faster-whisper for STT (and video RAG). ACE-Step for music.
- **Video.** Face swap, upscale, filter looks and an Anime look redrawn by FLUX, on short clips. (Planned on Wan2.2, the hardest fit on 16GB; removed on 2026-12-15, the owner's decision.)
- *(The next four notes are about features that were removed on 2026-12-08 and 2026-12-12.)*
- **3D.** TripoSR (~6GB); TRELLIS needs ≥24GB (cut).
- **Dance/Acting.** MediaPipe + DTW (dance); SER + FER (acting) — objective feedback only.
- **Slides.** VLM → structured JSON → python-pptx; editable PPTX.
- **rPPG.** POS on CPU; not medical.
- **Deployment.** venv + wheelhouse, one HF_HOME cache, portable ComfyUI, static frontend, offline switches, llama.cpp for the VLM — no Docker, no Node.

---

## Recommended Order of Development (complexity × priority)
Owner's priority: **Virtual Staging is #1.**

| Order | What | Why here |
|---|---|---|
| **Phase 0** | Foundation: offline pipeline + Model Manager (release-all-VRAM) + VLM serving (llama.cpp, GGUF+mmproj) + memory guard + **shared Knowledge Base** (server-lifetime FAISS, wiped on start/stop; ingest) + static dashboard + VRAM/RAM meter + Release VRAM button + lazy-load/idle-unload + ephemeral sessions + **SSE streaming** | Everything depends on it |
| **Phase 1** | **Text Hub** (chatbot personas + service-style translation/writers) grounded on the Knowledge Base | One brain, all text features, highest leverage |
| **Phase 2** | **Image Studio** core (Flux **fp8** generation + Flux toolkit + Custom Subject trainer on fp8) | The shared image engine reused by Staging, Atelier |
| **Phase 3** | **Image Studio → Virtual Staging mode** (#1: furnish/restyle/exterior + Place My Furniture + multi-view) | Built on Phase 2's Flux control stack |
| **Phase 4** | **Image Studio → Image-to-3D + rPPG modes** *(both removed)* | Small additions on the same product |
| **Phase 5** | **Audio Studio** (XTTS voice + cloning, RVC *(removed)*, ACE-Step) | Needed by Atelier sub-modules |
| **Phase 6** | **Atelier** sub-modules: Language Teacher, PPT Maker, Storyforge, Wedding, Dance Coach, Acting Coach *(today: Language Teacher, Wedding, Brand Designer, Clothes Designer)* | Orchestration/creative/coaching reusing earlier engines |
| **Phase 7** | **Video Studio** | Hardest, heaviest; last |

> Virtual Staging (the #1 priority) is sequenced right after the shared image engine it depends on. Building Image Studio core first is what makes a fast, solid Virtual Staging possible. The Knowledge Base is built in Phase 0 because every text task depends on it. After Phase 7, **Phase 8 (hardware bring-up)** and **Phase 9 (final offline acceptance)** take the sandbox-built suite to the real 16GB machine — see `dev_phases/PHASE_8_HARDWARE_BRINGUP.md` and `PHASE_9_FINAL_ACCEPTANCE.md`.

---

## Per-Product Development Plan

### Phase 0 — Foundation
- **Milestones:** offline venv+wheelhouse install on a test machine; Model Manager (**lazy-load on first action, idle-unload**, VRAM tracking, **release-all-VRAM**); **VLM serving via llama.cpp** (GGUF backbone + mmproj-f16) with the **memory guard** and **SSE token streaming**; the **shared Knowledge Base** (server-lifetime FAISS, wiped on start/stop; ingest for documents/images/video/**audio**; open-in-tab/download; per-item delete + clear; SigLIP-2 co-resident; optional ColQwen load-swap); FastAPI serving the **static dashboard (6 tiles)** with a live VRAM/RAM meter + **Release VRAM button**; ephemeral session wipe + **rolling-summary store**; model table wired into config.
- **Risks:** VLM vision wiring (confirm the mmproj loads and image/video prompts work in llama.cpp/`llama-server`; match the llama.cpp build version that supports Qwen2.5-VL); VLM vision OOM (cap images/frames); VRAM not fully released (empty_cache + process fallback).
- **Offline verify:** install and run the empty shell with the network disconnected; confirm Release VRAM returns to baseline; confirm the VLM answers a text prompt and an image prompt within 16GB.

### Phase 1 — Text Hub (chatbot + service-style, grounded on the Knowledge Base)
- **Models:** Qwen2.5-VL-7B-Instruct (GGUF Q4_K_M + mmproj-f16); the shared Knowledge Base (bge-m3 + faster-whisper from Phase 0).
- **Milestones:** four entries (Chatbot / Translation / Novel Writer / Essay Writer); streamed VLM chat with a **persona selector** (one at a time; none = general; unselect → general; **switching persona clears the session**) + **session-aware recall**; **service-style translation**; **novel/essay writers** (bible + rolling summary + retrieval-over-draft; validate on a short book first) *(changed 2026-12-16: the whole book is planned before its first scene, and each scene looks up facts noted from earlier chapters, not passages)*; all four **ground on the KB when it has content and fall back to model-only when empty** *(changed 2026-12-08: Chatbot and Essay Writer ground only when their "Use Knowledge Base" switch is on, default off; Translation and Novel Writer never do)*.
- **Risks:** 7B text depth on long books (short-book validation first) *(it came true: novels repeat events, DV-060 and DV-064 failed, KI-239; the page calls a novel a draft)*; KB lifecycle correctness (wipe fires on both start and stop; conversations never written to KB); persona-switch reliably clears session.
- **VRAM:** ~7–12GB. **Offline verify** (incl. that a KB-grounded answer works with the network down).

### Phase 2 — Image Studio (core)
- **Models:** Flux.1-dev **fp8** (primary base + training) + **GGUF Q5_K_S** (control-heavy tasks); Flux toolkit (ControlNet Union Pro 2.0 FP8, MistoLine, IP-Adapter, FLUX.1-Fill, CatVTON-Flux LoRA, PuLID-Flux) + base-independent BiRefNet/Real-ESRGAN/GFPGAN/ReActor; FluxGym; VLM for captioning.
- **Milestones:** T2I / img2img / reference (Flux **fp8**) → inpaint/outpaint (FLUX.1-Fill fp8) / bg / upscale / face-restore → clothes-design + try-on (CatVTON-Flux) → **Custom Subject (Person/Object) trainer**: VLM auto-caption → review → train on **fp8** via FluxGym → **download `.safetensors`**; **infer**: upload LoRA → generate on **fp8**. Control-heavy tasks (sketch/staging/multi-view/child-face) switch to **Q5_K_S**.
- **Risks:** fp8 + ControlNet busts 16GB (so control-heavy tasks use Q5_K_S + T5-in-RAM; Q4_K_M fallback; the planned sequential passes at 1024px weren't needed, KI-105); single-reference & Storyforge-with-IP-Adapter sit at the fp8 edge (drop to Q5_K_S if OOM at 1024px); training uses fp8 not GGUF; training time (overnight / dev machine); non-commercial licenses (documented).
- **VRAM:** ~7–14GB. **Offline verify.**

### Phase 3 — Image Studio → Virtual Staging mode (priority)
- **Models:** Flux.1-dev **Q5_K_S** (control-heavy → GGUF, not fp8) + MistoLine (lineart/MLSD) + ControlNet Union Pro 2.0 (depth) + IP-Adapter; interior style LoRAs. *(Since 2026-12-11 furnish, restyle, touch-up and Place My Furniture run on FLUX.1-Fill Q5_K_S; Flux.1-dev draws the exterior and the extra angles.)* (The camera sweep ran on Wan2.2-5B until 2026-12-15; now a pan-and-zoom clip, no model.)
- **Milestones:** structure extraction → furnish/restyle/exterior → **Place My Furniture (masked placement)** → **multi-view (consistent angles + optional pan-and-zoom clip)** → inpaint refine → upscale → ~~export with AB-723 disclosure + retained original~~ (out of scope by the owner's decision; Task 3.6 not built). Added 2026-12-08: the look-around 360° tour.
- **Risks:** geometry drift; furniture placement realism; multi-view consistency (lock seed+style+ControlNet); over-promising navigation; legal compliance (disclosure day one).
- **VRAM:** ~8–12GB. **Offline verify.**

### Phase 4 — Image Studio → Image-to-3D + rPPG modes
*(Both modes were removed after they were built: rPPG on 2026-12-08, Image-to-3D on 2026-12-12.)*
- **Image-to-3D:** TripoSR (~6GB) turntable; single-object limit. **rPPG:** rPPG-Toolbox (POS on CPU) + MediaPipe ROI, framed as wellness/novelty, not medical.
- **Risks:** 3D quality on scenes (single objects only); rPPG light/motion sensitivity + skin-tone bias (state in UI).
- **VRAM:** ~0–6GB. **Offline verify.**

### Phase 5 — Audio Studio
- **Models:** XTTS-v2 (voice + cloning); Higgs v2 (optional); faster-whisper; RVC; ACE-Step.
- **Milestones:** TTS + cloning → STT → voice/singing conversion (Speech/Singing toggle, use-pretrained + train-voice) *(removed 2026-12-12)* → music (text / +lyrics / +reference voice / instrumental+vocal mix).
- **Risks:** Higgs heaviness (optional); singing pitch (RMVPE + tuned index).
- **VRAM:** ~2–8GB (measured: up to 10.4GB for a song). **Offline verify.**

### Phase 6 — Atelier (six sub-modules, each loads only its own models)
*(Removed after they were built: PPT Maker, Dance Coach and Acting Coach on 2026-12-08, Storyforge Studio on 2026-12-12. Added on 2026-12-08: Brand Designer and Clothes Designer, `01_PROJECT_DESIGN.md` §7.2.)*
- **Language Teacher:** VLM course JSON → lessons (text + Flux flashcards + XTTS audio for 7 languages) → speaking practice (faster-whisper, word-level feedback). Risk: pronunciation scoring approximate.
- **PPT Maker:** VLM → schema-enforced slide JSON → python-pptx → editable PPTX/PDF; optional local images.
- **Storyforge Studio:** VLM story → illustrate (Flux + uploaded character LoRA + IP-Adapter + fixed seed) → reportlab PDF book → XTTS narration (Higgs optional) → optional video. Risk: cross-page character consistency.
- **Wedding:** orchestrates existing engines (VLM/Image/Audio/Video); no new heavy models.
- **Dance Coach:** MediaPipe + DTW (core); MimicMotion reference (optional); ACE-Step music. Risk: objective mirror, not critique.
- **Acting Coach:** VLM scene partner + XTTS; SER + FER + Whisper pacing. Risk: objective signals only.
- **VRAM:** each sub-module sequential, ≤16GB at any moment. **Offline verify each.**

### Phase 7 — Video Studio
- **Model:** ReActor video; Real-ESRGAN. (Wan2.2 TI2V-5B GGUF Q8 until 2026-12-15.)
- **Milestones:** T2V/I2V *(removed 2026-12-08)* → face swap → upscale → style.
- **Risks:** short/low-res/multi-minute renders; 14B and HunyuanVideo cut.
- **VRAM:** ~12–16GB (tight) with Wan; without it, the Anime look is the heaviest (about 13GB). **Offline verify.**

---

## Phased Roadmap
> Phases 0–7 are built and mock-verified in Claude Code on web; each **authors** its offline `verify_phaseN` gate but **executes** it for real in Phase 8 (`dev_phases/01_SANDBOX_WORKFLOW.md`).

```
Phase 0  Foundation (pipeline + Model Manager + VLM serving + memory guard + SSE streaming + shared Knowledge Base + static dashboard + meters + Release VRAM + lazy-load/idle-unload) -> verify offline
Phase 1  Text Hub (chatbot personas + service-style translation/writers, KB-grounded)      -> verify offline
Phase 2  Image Studio core (Flux fp8 + Flux toolkit + Custom Subject trainer on fp8)                 -> verify offline
Phase 3  Image Studio -> Virtual Staging mode [#1] (furnish/restyle/exterior + Place My Furniture + multi-view) -> verify offline
Phase 4  Image Studio -> Image-to-3D + rPPG modes                                           -> verify offline
Phase 5  Audio Studio (XTTS voice + cloning + RVC + ACE-Step)                               -> verify offline
Phase 6  Atelier (Language Teacher, PPT Maker, Storyforge, Wedding, Dance Coach, Acting Coach) -> verify offline
Phase 7  Video Studio                                                                       -> verify offline
Phase 8  Hardware bring-up: install + download on the real 16GB machine, flip mock->real, reconcile blind-authored artifacts, run every phase's offline verify for real
Phase 9  Final offline acceptance: disconnect network, run every product end-to-end, then package the encrypted ship bundle
```

**The final production mode must run completely offline.** The Phase 9 closing test physically disconnects the network and confirms every product opens → loads models → runs one task → unloads → wipes the session, and that the **Release VRAM** button frees all GPU memory.

---

## Size-Reduction Plan (a stated priority)
- **One model per job** (master table) — never duplicated. Small **LoRAs** add styles.
- **Fixed compact formats:** VLM GGUF Q4_K_M (~4.7GB) + mmproj-f16 (~1.35GB); Flux **fp8 (~11GB, primary base + training)** + Flux **GGUF Q5_K_S (~8.3GB, control-heavy)**.
- **One required embedder (bge-m3)** for the shared Knowledge Base (ephemeral, wiped on server start/stop); SigLIP-2 co-resident and ColQwen load-swap are optional visual packs.
- **Static frontend** removes Node/npm/`node_modules` and the build toolchain.
- **Optional packs** (Higgs Audio v2, SigLIP-2, ColQwen2.5) added later only if wanted.
- **Prune the environment:** only CUDA-build PyTorch; strip caches/tests.
- **Targets:** **lean core ≈ 40–55GB**; **full suite ≈ 150–200GB.**

---

## Risk Register — Feasibility on 16GB
| Item | Verdict on 16GB | Action |
|---|---|---|
| VLM vision wiring (GGUF) | Needs the mmproj file + a recent llama.cpp build | Ship **both** GGUF files; pin a llama.cpp version with Qwen2.5-VL vision support |
| VLM vision/video memory | Balloons with many images/frames | **Cap images-per-prompt + resolution + frame count** (memory guard) |
| 7B brain vs 14B text depth | Weaker on deepest reasoning | Accepted trade for multimodal; validate the 200–300pp book pipeline *(checked on the card, 2026-12-17: novels up to about 25 chapters as drafts, longer ones go in circles, KI-239; whether that is enough for 1.0 is the owner's question CB)* |
| ColQwen2.5 visual-PDF RAG | ~16GB alone | **Optional separate mode**, can't co-run with VLM; default = caption-and-index |
| TRELLIS image-to-3D | Needs ≥24GB | **Cut.** Use TripoSR *(Image-to-3D itself was removed on 2026-12-12)* |
| Full HunyuanVideo / Wan2.2 14B | Too large | **Cut.** (Wan2.2 5B was used instead, until the owner dropped video generation on 2026-12-15) |
| Long / high-res video | Impractical | **Defer.** Short, lower-res only |
| fp8 base + ControlNet | ~16–18GB — busts 16GB | Control-heavy tasks use **Q5_K_S** instead of fp8 (Q5_K_S+CN+IP-Adapter ≈13–15GB, fits); T5→RAM; Q4_K_M fallback |
| Flux LoRA training (GGUF can't train) | Works on fp8, slow | Use **fp8 safetensors** (not GGUF) in FluxGym low-VRAM; train overnight / on dev machine |
| IDM-VTON try-on | Needs full 16GB | Prefer **CatVTON** |
| Higgs Audio v2 | Heavy | Optional pack; load-one-at-a-time |
| Single-photo 3D navigation | Not achievable | Multi-view = consistent stills + short clip; **say so in UI** |
| Dance/acting expert critique | Not achievable | **Objective mirror + score only; say so** *(Dance and Acting Coach removed 2026-12-08)* |
| Pronunciation phoneme scoring | Approximate | Word-level feedback; **say so** |
| rPPG accuracy | Light/motion-sensitive; not medical | **Wellness/novelty only; say so** *(rPPG removed 2026-12-08)* |
| Non-commercial licenses | Fine for **personal** use | Swap if ever commercialized |

---

## Definition of Done (per product)
1. Opens from the dashboard; models lazy-load on first action; Model Manager loads only its models; VRAM/RAM meters reflect it.
2. Performs its core task correctly.
3. Unloads cleanly when the user leaves; the **Release VRAM** button also frees everything.
4. Live session and temp files are wiped on exit; the Knowledge Base is wiped on server start and stop (nothing survives a restart, except on purpose the Custom Subject LoRA store; `session_tmp/` is wiped on server start and stop too since 2026-12-15, KI-149).
5. **Runs with the network physically disconnected.**

## Bottom Line
Build the foundation — including the **shared Knowledge Base** (kept only while the server runs; wiped on start and stop), VLM-via-llama.cpp serving with a memory guard, SSE streaming, and lazy-load/idle-unload — then ship **Text Hub → Image Studio core → Virtual Staging (priority) → Image-to-3D + rPPG → Audio Studio → Atelier (Language Teacher, PPT Maker, Storyforge, Wedding, Dance, Acting) → Video Studio.** *(That was the plan; the scope changes at the top say what was removed and added since.)* The dashboard shows six tiles (**Text Hub, Image Studio, Audio Studio, Video Studio, Atelier, Knowledge Base**). Use **one model per job** with **Qwen2.5-VL-7B-Instruct (GGUF + mmproj) as the single text+vision brain**, **a single image model, Flux.1-dev (fp8 primary base + training; GGUF Q5_K_S for control-heavy tasks)**, a **caption-and-index Knowledge Base** that needs no new embedder (SigLIP/ColQwen optional), a **static frontend**, a **Release VRAM** button, **streamed session-aware** chat, honest UI about approximate features, and a network-disconnected offline test at the end of every phase.
