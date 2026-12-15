# Deferred Verification Ledger

Append-only. Every task built under `dev_phases/01_SANDBOX_WORKFLOW.md`
that touches real hardware, model weights, or an external engine (GPU,
llama.cpp, ComfyUI, XTTS, ...) adds a row here instead of attempting
the check in the Claude Code on web sandbox. Phase 8
(`dev_phases/PHASE_8_HARDWARE_BRINGUP.md`) walks this table top to bottom
on the real 16GB production machine and flips each `⬜ pending` to
`✅ pass` / `❌ fail`.

**Status legend:** `⬜ pending` not run yet · `✅ pass` / `❌ fail` on the production (Windows)
machine · `🐧 pass on Linux` passed during the Linux bring-up (`docs/BRINGUP_LOG.md`). The Windows
run is still owed unless the row says otherwise · `🐧 partial` part of the check passed on Linux;
the note says what's left · `➖ retired` the feature was removed in the 2026-12-08 or 2026-12-12 scope change
(owner decision); the row stays for history and is not run.

| ID | Phase.Task | Check | How to run | Expected | Status |
|----|-----------|-------|-----------|----------|--------|
| DV-001 | 0.2 | `start_offline_ai.bat` activates `env\`, sets the offline env vars, boots uvicorn on port 8000, and auto-opens the default browser on a real Windows machine | Double-click `start_offline_ai.bat` (or run it from `cmd.exe`) after `scripts\install_offline.bat` has created `env\` | A browser window opens at `http://127.0.0.1:8000/` showing the six-tile dashboard within a few seconds; no console errors in the `cmd` window | ⬜ pending |
| DV-002 | 0.3 | `GET /api/resources` VRAM reading (`pynvml`) matches `nvidia-smi` on the real 16GB NVIDIA production machine | With the server running, in another terminal: `nvidia-smi --query-gpu=memory.used,memory.total --format=csv` alongside `curl http://127.0.0.1:8000/api/resources` (or just watch the VRAM bar in the browser) | `vram.used_gb`/`vram.total_gb` track `nvidia-smi`'s used/total (MiB→GB) within ~0.1GB rounding, and the bar visibly rises while a product's models are loaded and drops back to baseline after Release VRAM | ⬜ pending |
| DV-003 | 0.3 | `POST /api/vram/release` actually frees GPU memory (today it is a no-op stub; Task 0.4 wires it to `model_manager.release_all()`) | Load a product's models, note the VRAM bar, click "Release VRAM", watch the bar and cross-check with `nvidia-smi` | VRAM bar drops to baseline (~0GB used) immediately after the click | ⬜ pending |
| DV-004 | 0.4 | Acquiring product B after product A visibly unloads A first with REAL engines (one-product-at-a-time on real hardware) | In real mode, load product A's models (e.g. first Text Hub chat message), then trigger a product B action (e.g. an image generation); watch the server log and `nvidia-smi` (or the VRAM bar) side by side | The log shows the `one-product-at-a-time: ... unloading ... first` line and all of A's unload lines BEFORE any of B's `loading ...` lines; the VRAM meter visibly dips to ~baseline between A and B, then rises to B's footprint | ⬜ pending |
| DV-005 | 0.4 | `release_all()` hard-kill fallback works against a real wedged `llama-server.exe` on Windows | With the VLM loaded, make the llama-server unresponsive to a graceful stop (e.g. suspend the process with Process Explorer, or point the stop at a hung instance), then `curl -X POST http://127.0.0.1:8000/api/vram/release` | Log shows `graceful llama-server stop failed/timed out (10s) -- falling back to hard kill` then `llama-server hard-killed`; the process is gone from Task Manager and VRAM returns to baseline | ⬜ pending |
| DV-006 | 0.4 | `torch.cuda.empty_cache()` runs for real inside `release_all()` on the GPU box (in the sandbox torch is absent and the step logs a graceful skip) | With torch installed and any in-process model loaded, POST `/api/vram/release` and check the log | Log shows `torch.cuda.empty_cache() done` (not the "torch not installed" skip line); no exception | ⬜ pending |
| DV-007 | 0.5 | The idle sweeper frees REAL VRAM after the idle window (chatbot ~10 min / service ~5 min) with real engines | In real mode start the server with shortened windows: `set OFFLINE_AI_SERVICE_IDLE_UNLOAD_S=30` + `set OFFLINE_AI_IDLE_SWEEP_INTERVAL_S=5` then `start_offline_ai.bat`; trigger a real service submission (or `curl -X POST http://127.0.0.1:8000/api/dev/submit -H "Content-Type: application/json" -d "{\"product_id\": \"image_studio\", \"style\": \"service\", \"model_keys\": [\"image_control\"]}"`), then keep hands off the machine and watch `nvidia-smi` / the VRAM bar | VRAM rises on the submission, then drops back to baseline ~30-35s after the last submission with NO user action; server log shows `idle sweep: 'image_studio' expired -- models unloaded` | ⬜ pending |
| DV-008 | 0.5 | Leaving a product frees a service-style product's REAL VRAM immediately (no 5-minute wait) | With a real service product's models resident, `curl -X POST http://127.0.0.1:8000/api/session/wipe -H "Content-Type: application/json" -d "{\"product_id\": \"image_studio\"}"` (Task 0.8 wires the browser's page-leave beacon to this) while watching `nvidia-smi` | VRAM drops to baseline within seconds of the wipe call; log shows `product_left('image_studio'): service-style -- immediate unload`; a chatbot-style product wiped the same way stays resident until its 10-minute window | ⬜ pending |
| DV-009 | 0.6 | The shipped llama.cpp build supports Qwen2.5-VL vision via mmproj/libmtmd (pinned: >= b5332, 2025-05-09 — llama-server vision via libmtmd PR #12898 + Qwen2.5-VL support PR #12402) | `engines\llama_cpp\llama-server.exe --version`, then start the VLM once (first `scripts\test_vlm.py` run) and read `engines\llama_cpp\llama-server.log` | Version tag >= b5332; the log shows the mmproj/CLIP vision model loading without error (no "unknown model" / mmproj failure) | 🐧 pass on Linux (2026-12-07): llama.cpp build 13063 (CUDA 12.8, built from source); mmproj loads, vision works. Windows pending |
| DV-010 | 0.6 | VLM answers a TEXT prompt correctly through llama-server (real weights, real subprocess) | On the dev GPU machine: `set OFFLINE_AI_EXECUTION_MODE=real` (and flip `COMPONENT_MODE["vlm"]` to `"real"` in `backend/config.py`), then `python scripts\test_vlm.py` — paste the full output back into the Claude session | llama-server starts and reaches `/health` ready; the text answer names **Paris** | 🐧 pass on Linux (2026-12-07): text chat answered correctly via `llama-server`. Windows pending |
| DV-011 | 0.6 | VLM answers an IMAGE prompt correctly — the mmproj vision wiring works end-to-end (the phase's top risk) | Same `scripts\test_vlm.py` run, IMAGE PROMPT section (default image: generated red circle on white; `--image` for any local file) | The answer describes **a red circle** (shape + colour both right), not a hallucinated scene | 🐧 pass on Linux (2026-12-07): shapes, colours and printed text in an uploaded image read correctly. Windows pending |
| DV-012 | 0.6 | VRAM stays under 16GB during an image prompt (memory guard defaults hold on real hardware: max 4 images/prompt, 1024px long edge, max 8 video frames, ctx 16384) | Watch `nvidia-smi -l 1` (or the dashboard VRAM bar) while `scripts\test_vlm.py` runs its image prompt; optionally repeat with a 4-image prompt for the worst allowed case | Peak VRAM < 16GB throughout; no CUDA OOM in `llama-server.log` | ⬜ pending |
| DV-013 | 0.6 | Stopping the VLM via the Model Manager returns VRAM to baseline (release-all really kills llama-server) | `scripts\test_vlm.py` ends with `release_all()`; watch `nvidia-smi` at the final "after release_all" line (also covered by clicking Release VRAM with the VLM resident) | `llama-server.exe` gone from Task Manager; VRAM back to the pre-load baseline within seconds | 🐧 pass on Linux (2026-12-07): shutdown stops llama-server, VRAM back to 2 MiB. Windows pending |
| DV-014 | 0.7 | End-to-end SSE streaming relays REAL llama.cpp tokens to the browser as a live typing effect, and the first message lazy-loads the VLM | In real mode (`set OFFLINE_AI_EXECUTION_MODE=real`), run `start_offline_ai.bat`, open `http://127.0.0.1:8000/pages/dev_chat.html`, type a message and press Enter; watch the bubble and the VRAM bar. Wire-level check: `curl -N -X POST http://127.0.0.1:8000/api/dev/chat -H "Content-Type: application/json" -d "{\"prompt\":\"count to five\"}"` | The reply fills the bubble token-by-token (visible typing, not one lump); on the FIRST message the VRAM bar rises from baseline to ~6GB as llama-server lazy-loads (server log: `loading 'vlm' via llama_server ...`); the curl shows `data: {"token": ...}` events arriving over time, then `data: [DONE]` | 🐧 pass on Linux (2026-12-07): SSE tokens streamed (curl + UI); first message 31 s including lazy load. Windows pending |
| DV-015 | 0.7 | Closing the tab mid-reply STOPS real generation server-side (client disconnect aborts the llama-server request; llama.cpp stops decoding) | With a long reply streaming on the dev page, close the browser tab (or `Ctrl-C` a `curl -N` mid-stream); watch the server console and `nvidia-smi -l 1` | Server log shows `client disconnected mid-stream after N token(s) -- stopping VLM generation (text_hub)` (or the `stream cancelled ...` line); GPU utilisation drops immediately instead of the completion running to the end in the background; no further tokens are generated | ⬜ pending |
| DV-016 | 0.8 | The rolling summary produced by the REAL VLM is a coherent, faithful précis of the compressed turns (the sandbox mock proves the trigger, the in-memory turn/summary bookkeeping, and the wipe; only summary *quality* needs real weights) | On the GPU machine in real mode (`set OFFLINE_AI_EXECUTION_MODE=real`), shorten the trigger (`set OFFLINE_AI_SESSION_MAX_TURNS=6`), open `http://127.0.0.1:8000/pages/dev_chat.html`, and hold a chat past ~7 messages that carry facts (names, dates, numbers); then ask a question that can only be answered from the now-summarized early turns. (Server log shows `history over threshold -- summarizing N oldest turn(s) via the VLM` then `rolled N oldest turn(s) into the summary`.) | The answer correctly uses a fact stated ONLY in the summarized-out early turns, proving the real summary preserved it; the most recent turns stay verbatim; VRAM stays within the 16GB budget while summarizing | ⬜ pending |
| DV-017 | 0.9 | The REAL `BAAI/bge-m3` embedder loads on CPU offline and produces 1024-dim normalized embeddings (the sandbox uses the feature-hash `MockEmbedder`; FAISS/indexing/retrieval/persistence all run for real in the sandbox — only the embedding vectors are mocked) | On the production machine with the model in the shared HF cache: flip `COMPONENT_MODE["embeddings"]` to `"real"` in `backend/config.py` (or `set OFFLINE_AI_EXECUTION_MODE=real`), then `python -c "from backend.knowledge_base.retrieve import build_embedder; e=build_embedder(); v=e.embed(['hello world']); print(type(e).__name__, v.shape, float((v[0]**2).sum()))"` | Prints `BGEM3Embedder (1, 1024) ~1.0` (unit-norm) with NO network access and no download attempt; a missing model raises the clear `EmbeddingModelMissingError` pointing at `scripts/download_all.py` | 🐧 pass on Linux (2026-12-07): real bge-m3 on CPU, offline, KB ingest + retrieval. Windows pending |
| DV-018 | 0.9 | Real bge-m3 retrieval is SEMANTIC, not merely lexical: a query retrieves the right chunk even when it shares no words with it (the sandbox mock ranks by word overlap only) | In real embeddings mode, `POST /api/kb/add` a `.txt` describing "an automobile / motorcar", then `POST /api/kb/query {"text":"information about cars","k":3}` (note: the chunk never uses the word "car") | The top hit is the automobile chunk with a high cosine score, proving semantic (not just lexical) retrieval — the property the mock cannot demonstrate | ⬜ pending |
| DV-019 | 0.10 | The REAL VLM produces a descriptive, accurate caption for an ingested image (the sandbox mock returns a deterministic size+hash placeholder; the caption plumbing, indexing, and original-storage all run for real) | On the GPU machine in real mode (`set OFFLINE_AI_EXECUTION_MODE=real`, flip `COMPONENT_MODE["vlm"]`), `python scripts\test_kb_ingest.py` and read the IMAGE ingest + query output | The indexed caption describes the actual image (for the built-in red-circle sample: mentions a red circle / red shape on white), not a placeholder; the image query returns that image as the top hit | ⬜ pending |
| DV-020 | 0.10 | **Done-when headline:** a question about the test image is answered GROUNDED ON THE ACTUAL IMAGE — `resolve_media` hands the VLM the original pixels, not just the caption | `python scripts\test_kb_ingest.py` in real mode; read the "GROUNDED IMAGE ANSWER" section (VLM asked "what shape and colour?" with the resolved original attached) | The answer names **a red circle** (shape + colour), proving the answer is grounded on the retrieved pixels via `resolve_media`, not hallucinated from the caption text | ⬜ pending |
| DV-021 | 0.10 | REAL faster-whisper large-v3 transcribes audio (mp3/wav) into accurate, timestamped segments (the sandbox `MockTranscriber` fabricates deterministic segments from the probed duration; the segment/timecode indexing runs for real) | In real mode (`set OFFLINE_AI_EXECUTION_MODE=real`; whisper loads from the offline HF cache) ingest a short spoken-word `.wav`/`.mp3` via `POST /api/kb/add`, wait for `complete`, then `POST /api/kb/query` for a phrase in it | The transcript segments contain the real spoken words with plausible `{start,end}` timecodes; a query for a spoken phrase returns the matching `audio_segment` chunk; whisper loads/unloads through the Model Manager (`stt`) with no download attempt | 🐧 pass on Linux (2026-12-07): accurate timestamped transcript (GPU, ~3.8 GB) after the `av<19` fix (KI-083). Windows pending |
| DV-022 | 0.10 | REAL video keyframe decode (OpenCV/ffmpeg) extracts actual frames from a real video AND the audio track transcribes — the two-track video pipeline end-to-end (the sandbox synthesizes placeholder keyframes and mock-transcribes) | In real mode ingest a real `.mp4` (with speech) via `POST /api/kb/add`; inspect `store/originals/<doc_id>/keyframes/` and the `video_keyframe` + `audio_segment` chunks | Keyframe JPEGs are real decoded frames (not synthetic labels), each captioned by the VLM with a timecode; transcript segments carry the real audio; a query returns keyframe/transcript hits and `resolve_media` points at a real frame image | ⬜ pending |
| DV-023 | 0.10 | Peak VRAM stays < 16GB with the VLM (~6GB) and faster-whisper (~2.5GB) CO-RESIDENT during video ingestion (the sandbox meter shows the ~8.55GB estimate; only real hardware proves the actual footprint) | Watch `nvidia-smi -l 1` (or the dashboard VRAM bar) while `scripts\test_kb_ingest.py` ingests the video sample in real mode | Peak VRAM < 16GB throughout co-resident captioning+transcription; no CUDA OOM; `release_all()` at the end returns the bar to baseline | ⬜ pending |
| DV-024 | 0.11 | The Knowledge Base page's per-item progress indicator reflects the REAL captioning/transcription stages during a real video ingest (the sandbox polls the same `/api/kb/status/{doc_id}` route and renders the bar for real, but against the mock captioner/whisper's fast synthetic stages) | With the app running on the production machine (`start_offline_ai.bat`, real mode), open `http://127.0.0.1:8000/pages/knowledge_base.html`, drag in a real `.mp4` with speech, and watch that item's progress bar | The item's bar advances through the real stages — "extracting keyframes" → "captioning keyframes (frame N/M)" → "transcribing audio" → complete — pacing with the real VLM/whisper work (seconds, not the mock's sub-second), then settles on "Ready · N chunks"; Open opens the video in a tab | ⬜ pending |
| DV-025 | 0.12 | The three Phase-1 models actually download over the network into the shared caches and pass the integrity check with real sizes (the sandbox dry-run-tests the plan + integrity logic but fetches nothing) | On the dev machine (online): `python scripts\download_all.py --phase 1` then `python scripts\download_all.py --phase 1 --check-only` | Qwen2.5-VL Q4_K_M + mmproj land in `models_gguf\`, bge-m3 + faster-whisper-large-v3 in `hf_home\hub\…`; `--check-only` prints all PASS with sizes at/above the min floors (backbone ~4.7GB, mmproj ~1.35GB, bge-m3 ~2.27GB, whisper ~3.09GB) | ⬜ pending |
| DV-026 | 0.12 | The exact published `bartowski/Qwen2.5-VL-7B-Instruct-GGUF` filenames — especially the mmproj-f16 name — match one of `download_all.py`'s candidates, and the files land where the app loads them (`config.VLM_BACKBONE_PATH`/`VLM_MMPROJ_PATH`) | Inspect the repo's file list on huggingface.co (or after `--phase 1`, `dir models_gguf\`); confirm the backbone + mmproj resolved (renamed to the expected names if the published name differed) and `llama-server` loads both | Both GGUFs exist at the config paths; if NONE of the candidate mmproj names resolved, the script errored clearly — add the real published name to `GgufFile.repo_candidates` and re-run (blind-authored per §5) | 🐧 pass on Linux (2026-12-07): repo is `ggml-org/Qwen2.5-VL-7B-Instruct-GGUF` (bartowski id did not exist, KI-082); mmproj published as `mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf`, renamed on download |
| DV-027 | 0.12 | GATED repos fetch once the one-time HF login + license acceptance are in place; without them the failure is clear (Phase 2 models — the gated handling + notes are authored now and exercised by `--phase 2 --dry-run`) | On the dev machine with a token and accepted licenses: `python scripts\download_all.py --phase 2`; then repeat with the token removed | With token+license: `black-forest-labs/FLUX.1-dev` and `FLUX.1-Fill-dev` download with no 401/403. Without: the script prints the gated help block (token URL, "Agree and access repository", `hf auth login`) and fails clearly rather than hanging | ⬜ pending |
| DV-028 | 0.12 | `build_wheelhouse.bat` produces a COMPLETE wheelhouse on a Windows dev machine whose Python minor + arch (+ CUDA build for later phases) match production (authored blind; never executed in the Linux sandbox) | On the Windows dev box: `scripts\build_wheelhouse.bat` | `pip download -r requirements.txt -d wheelhouse` exits 0; `wheelhouse\` holds every requirement + transitive dependency as `.whl`/`.tar.gz`; the printed file count is non-zero | ⬜ pending |
| DV-029 | 0.12 | `install_offline.bat` creates the venv and installs everything from the wheelhouse with the NETWORK DISABLED, then `verify_offline_install.py` passes core + models (authored blind; the sandbox proves the verifier's import/app-boot tier for real, not the Windows venv/pip step) | On the production machine, network cable OUT: `scripts\install_offline.bat`, then `python scripts\verify_offline_install.py --require-models --phase 1` | `env\` is created; `pip install --no-index --find-links=.\wheelhouse -r requirements.txt` succeeds with no network; the verifier prints `VERIFY: PASS` for the offline-env, core-import (through `import backend.main`), and model-file tiers | ⬜ pending |
| DV-030 | 0.12 | **Done-when headline:** on a clean machine (or clean venv) with the network disabled the offline install completes AND `start_offline_ai.bat` boots the app | Clean machine, network cable OUT: run `scripts\install_offline.bat` then double-click `start_offline_ai.bat` | The six-tile dashboard renders at `http://127.0.0.1:8000/` with the VRAM/RAM meters live and ZERO network access; opening a product and acting loads then (on Release VRAM) unloads the VLM — the full offline round-trip (ties in DV-001) | ⬜ pending |
| DV-031 | 0.13 | The REAL `google/siglip2-*` dual encoder loads offline (CPU) and its retrieval is SEMANTIC: a visual-description query finds an image by its real learned APPEARANCE, even when the caption shares no words (the sandbox mock ranks by a crude pixel-colour hash; the second FAISS index, the blend, and the ingest/query plumbing all run for real in the sandbox — only the embedding vectors are mocked) | On the production machine with the pack fetched (`scripts\download_all.py --packs`): flip `COMPONENT_MODE["siglip"]` to `"real"` (or `OFFLINE_AI_EXECUTION_MODE=real`) and set `OFFLINE_AI_KB_SIGLIP_ENABLED=1`, ingest a photo whose caption omits a salient visual trait, then `POST /api/kb/query` describing that trait | The image is returned as a top hit with `metadata.retrieval_sources` including `siglip`, proving real visual-semantic retrieval (not the mock's colour heuristic); a missing model raises the clear `SiglipWeightsMissingError` and the pack degrades to a no-op | ⬜ pending |
| DV-032 | 0.13 | SigLIP-2 stays genuinely CO-RESIDENT with the VLM within the 16GB budget during image/keyframe ingest AND at query time (the sandbox meter shows only the Model-Manager estimate; real footprint needs hardware) | With both the VLM resident and `OFFLINE_AI_KB_SIGLIP_ENABLED=1` in real mode, ingest an image-heavy library and watch `nvidia-smi -l 1` | Peak VRAM < 16GB with the VLM (~6GB) and SigLIP-2 co-resident; no CUDA OOM; SigLIP runs on CPU (or a small VRAM slice) without evicting the VLM | ⬜ pending |
| DV-033 | 0.13 | The visual-pack weights actually download over the network via `--packs` and load: `google/siglip2-*` and `vidore/colqwen2.5-v0.2` (a PEFT adapter over Qwen2.5-VL — confirm whether the base resolves separately) land in the shared HF cache and the exact published filenames match (the sandbox `--packs --dry-run` validates the plan/repo-ids but fetches nothing) | On the dev machine (online): `python scripts\download_all.py --packs` then `python scripts\download_all.py --packs --check-only`; inspect `hf_home\hub\models--google--siglip2-*` and `models--vidore--colqwen2.5-v0.2` | Both snapshots present; SigLIP sentinel (`model.safetensors`) at/above its min floor; ColQwen adapter (+ base if separate) loads via colpali-engine with no missing-file error — pin the exact ColQwen files/base into the manifest if they differ (blind-authored per §5) | ⬜ pending |
| DV-034 | 0.13 | The ColQwen VLM-unload LOAD-SWAP frees and reclaims REAL VRAM in the proven order: VLM (~6GB) unloads to ~baseline, ColQwen (~16GB) loads under the 16GB budget, indexes the pages, unloads to baseline, and the VLM LAZY-RELOADS only on the next use (the sandbox proves the ORDERING + bookkeeping with mock engines; real gigabytes need the card) | In real mode with `OFFLINE_AI_KB_COLQWEN_ENABLED=1`, hold a chat (VLM resident), then ingest a chart-heavy PDF via `POST /api/kb/add` while watching `nvidia-smi -l 1` and the server log | The log shows `one-product-at-a-time: 'knowledge_base_visual_pdf' … unloading 'knowledge_base' (vlm) first` → llama-server stops → `loading 'colqwen'` → `unload_product … (colqwen)` → `ColQwen unloaded -- VLM will lazy-reload on next use`; `nvidia-smi` shows VLM VRAM drop, ColQwen peak < 16GB, then baseline; the next chat message re-loads the VLM | ⬜ pending |
| DV-035 | 0.13 | REAL ColQwen2.5 page-as-image retrieval (multi-vector MaxSim late interaction over real page RASTERS via PyMuPDF/pdf2image) returns the correct chart/table page for a visual query, grounded on the real page image (the sandbox mock indexes page TEXT with a single pooled vector and synthesises placeholder page images; the second index, page storage, `resolve_media`, and blend run for real) | In real mode, ingest a visually-dense PDF whose key fact lives in a CHART/figure (not the extractable text), then `POST /api/kb/query` for that fact and inspect the `pdf_page` hit + `resolve_media` path | The matching page is returned as a `pdf_page` hit blended into the KB results, and `resolve_media` points at the real rendered page raster (not a synthetic label) so the VLM can answer grounded on the chart the text parser missed | ⬜ pending |
| DV-036 | 0.14 | **Phase-0 acceptance gate:** `scripts/verify_phase0.py` passes ALL 14 checks in REAL mode on the production 16GB machine with the network cable OUT (the sandbox proves the same 14 checks in mock mode — real engines/weights/VRAM are what this adds). This is the aggregate that ties together the per-feature rows DV-001/002/003/008/010-015/018-024/029/030 | On the production machine: complete the offline install (`scripts\install_offline.bat`), **physically disconnect the network**, `set OFFLINE_AI_EXECUTION_MODE=real`, launch `start_offline_ai.bat`, then `python scripts\verify_phase0.py --base-url http://127.0.0.1:8000` (or standalone `python scripts\verify_phase0.py`) — paste the full output back | The script prints `PHASE 0 OFFLINE VERIFY: PASS (14/14 checks passed)` and exits 0; every P0-xx line is PASS with REAL engines (a real streamed VLM answer, real KB captions/transcripts, real `pynvml` meter) | ⬜ pending |
| DV-037 | 0.14 | The entire Phase-0 verify + a manual whole-product round-trip run with the network **PHYSICALLY DISCONNECTED** and make ZERO outbound network requests — nothing "phones home" at runtime (the sandbox cannot prove absence-of-network; it only sets the offline switches) | With the Ethernet cable OUT and Wi-Fi OFF, run `python scripts\verify_phase0.py` AND open a product in the browser and run one action; optionally watch a host firewall / `netstat -b` / Resource Monitor for outbound connection attempts from `python.exe`/`llama-server.exe` | Every checklist item passes with no network; no outbound connection attempts appear; no operation hangs waiting on a fetch (`HF_HUB_OFFLINE=1`/`TRANSFORMERS_OFFLINE=1` hold; models load from the local `hf_home\`/`models_gguf\`) | ⬜ pending |
| DV-038 | 0.14 | REAL peak VRAM stays < 16GB across a FULL `verify_phase0.py` real run and returns to baseline after Release VRAM (the sandbox meter shows only the Model-Manager estimate; real gigabytes need the card — leans on DV-012/013 but observed across the whole phase-0 verify, incl. co-resident VLM+whisper during video ingest, DV-023) | Watch `nvidia-smi -l 1` (or the dashboard VRAM bar) through an entire `python scripts\verify_phase0.py` real run | Peak VRAM < 16GB at every point (VLM chat, image prompt, KB video ingest with VLM+whisper co-resident); after the Release-VRAM check the bar returns to the pre-load baseline; no CUDA OOM in `engines\llama_cpp\llama-server.log` | ⬜ pending |
| DV-039 | 0.14 | The browser-observed items `verify_phase0.py` cannot automate all hold on the real machine: the dashboard auto-opens, the meters visibly move, the reply types out token-by-token, and the in-page Release VRAM button drops the bar (the API-level checks pass in the sandbox; the visual UX needs a human at the production machine) | Follow `docs/VERIFY_PHASE0.md` §3-§11 by hand in the browser on the production machine (cable out) | Dashboard opens automatically at `127.0.0.1:8000`; VRAM/RAM bars update live; the dev-chat reply fills token-by-token (visible typing); clicking Release VRAM visibly drops the VRAM bar to baseline; the KB page shows per-item progress and Open/Download/Delete/Clear all work | ⬜ pending |
| DV-040 | 1.2 | Each of the fourteen personas (sixteen since 2026-12-08: Artist and Musician added) visibly steers the REAL VLM in character (the persona system prompt reframes tone + expertise; the sandbox mock only echoes the system-prompt marker, so persona *routing* is proven but not persona *behaviour*) | In real mode (`set OFFLINE_AI_EXECUTION_MODE=real`, `COMPONENT_MODE["vlm"]="real"`), open `http://127.0.0.1:8000/pages/text_hub.html` → Chatbot, and for each chip ask a matching question (e.g. MathGPT: "solve 2x+3=11 step by step"; Chef: "substitute for buttermilk"; Software Engineer: "review this Python function") | Each persona answers in character — MathGPT shows step-by-step working, the Chef gives a substitution + technique, the Software Engineer reviews code with edge cases — and the sensitive personas (Finance/Health/HR) include their responsible caveat; switching a chip re-frames the next answer | ⬜ pending |
| DV-041 | 1.2 | Multi-turn SESSION RECALL through the REAL VLM in the Text Hub chat: turn 3 answers correctly using a fact stated only in turn 1, AND after the rolling-summary trigger a fact from a summarized-out early turn is still recalled (the sandbox proves the history/summary is *threaded into the prompt*; only the real model *using* it needs weights — the chat-path companion to DV-016) | In real mode, hold a Text Hub chat: state a fact ("my project is codenamed Kestrel"), chat several more turns (past `OFFLINE_AI_SESSION_MAX_TURNS`, shortened for the check), then ask a question answerable only from the early turn | The reply correctly uses the early fact ("Kestrel"), proving session-aware recall via the verbatim history and the rolling summary; the most recent turns stay verbatim; VRAM stays < 16GB | ⬜ pending |
| DV-042 | 1.2 | Dropping an image into the chat yields a correct REAL vision answer grounded on the actual pixels, THROUGH the memory guard, within budget (the sandbox proves the guard downscales + caps and the image reaches the VLM; only the real vision output needs weights — the chat-path companion to DV-011) | In real mode, on the Text Hub Chatbot, drop an image (e.g. the red-circle sample or any photo) and ask "what is in this image?"; watch `nvidia-smi -l 1` | The answer describes the real image content (not a placeholder), the server log/`llama-server.log` shows the guarded (downscaled ≤1024px) image was sent, and peak VRAM stays < 16GB with no CUDA OOM | ⬜ pending |
| DV-043 | 1.2 | The Text Hub chatbot's ~10-min idle window unloads the REAL VLM (chatbot-style) with no activity, freeing VRAM to baseline; a PERSONA SWITCH clears the chat but keeps the VLM resident (the sandbox proves the policy timing with a fake clock + shortened window and the estimated-VRAM meter; real gigabytes need the card — a Text-Hub specialization of DV-007) | In real mode with a shortened window (`set OFFLINE_AI_CHATBOT_IDLE_UNLOAD_S=30`, `OFFLINE_AI_IDLE_SWEEP_INTERVAL_S=5`), send one Text Hub chat message, then (a) switch persona and confirm the VLM stays loaded, and (b) leave the machine idle and watch `nvidia-smi` | On (a) the VRAM bar stays at the VLM footprint after a persona switch (only the chat clears); on (b) VRAM drops to baseline ~30-35s after the last message with no user action, server log `idle sweep: 'text_hub' expired -- models unloaded` | ⬜ pending |
| DV-044 | 1.3 | Real bge-m3 makes chat KB grounding SEMANTIC: a chat question grounds on a KB document it shares NO words with (the sandbox mock embedder ranks by lexical overlap only, so it can demonstrate word-overlap grounding but not meaning-based grounding). The chat-path companion to DV-018. | In real mode (`set OFFLINE_AI_EXECUTION_MODE=real`, flip `COMPONENT_MODE["vlm"]` and `["embeddings"]`), add a `.txt` describing "an automobile / motorcar" to the KB (the word "car" never appears), then open `http://127.0.0.1:8000/pages/text_hub.html` → Chatbot and ask "tell me about cars" | The reply is grounded on the automobile document and the "grounded on: <file>" chip shows it, proving real semantic retrieval steered the answer (not lexical overlap); an unrelated question still falls back to model-only with no chip | ⬜ pending |
| DV-045 | 1.3 | **Done-when headline:** the real 7B VLM answers a question WRONG (or "I don't know" / outdated) model-only, then RIGHT and ATTRIBUTED once the correcting document is added to the KB — the full wrong→right grounding demo on real hardware (the sandbox proves the mechanism: context injected + sources chips vs a clean model-only fallback; the mock VLM cannot demonstrate real knowledge changing) | In real mode, open Text Hub → Chatbot and ask a question the 7B model gets wrong / is unsure about (a private, niche, or post-training fact); note the model-only answer; add the correcting document via the Knowledge Base page; ask the same question again | The first answer is wrong/uncertain with NO "grounded on" chip; after adding the doc the second answer is correct, cites/uses the document's fact, and shows the "grounded on: <file>" chip — the both-paths live demo | ⬜ pending |
| DV-046 | 1.3 | A chat question about an IMAGE in the KB is answered grounded on the ACTUAL pixels the real VLM sees — `resolve_media` hands it the retrieved original, not just the caption — within the 16GB budget (the sandbox proves the original file is attached through the memory guard; only the real vision answer needs weights). Chat-path companion to DV-020/DV-042. | In real mode, add an image to the KB whose content is NOT in its filename (e.g. a photo of a specific object), open Text Hub → Chatbot and ask a question about that image's content; watch `nvidia-smi -l 1` | The answer describes the real image content (grounded on the retrieved pixels, not hallucinated from the filename/caption), the "grounded on: <image> 🖼" chip is shown, and peak VRAM stays < 16GB with no CUDA OOM | ⬜ pending |
| DV-047 | 1.3 | The relevance threshold `config.TEXT_HUB_KB_MIN_SCORE` (default 0.30) cleanly separates relevant from irrelevant hits on REAL bge-m3 cosine scores — the sandbox default is tuned to the mock feature-hash distribution, and real bge-m3 cosine similarities cluster on a different scale, so the production floor must be confirmed/retuned | In real embeddings mode, add 2–3 KB documents, then `POST /api/kb/query` with a RELEVANT and an UNRELATED chat question and read the cosine `score`s; confirm relevant hits sit above and unrelated below the configured floor (retune via `OFFLINE_AI_TEXT_HUB_KB_MIN_SCORE` if the distribution warrants) | Relevant questions ground (chip shown) and unrelated questions fall back to model-only (no chip) with the production threshold; the chosen `TEXT_HUB_KB_MIN_SCORE` is recorded in this ledger | ⬜ pending |
| DV-048 | 1.4 | **Done-when headline:** real Qwen2.5-VL translation QUALITY across all seven languages (the sandbox mock produces a canned echo of the request, not a translation — every "all seven languages translate" claim ultimately rests on this) | In real mode, open Text Hub → Translation and translate a representative paragraph into each of the seven languages (English, Spanish, French, German, Russian, Chinese, Japanese); have a fluent speaker (or back-translation) assess fidelity | Each language produces a fluent, faithful translation preserving meaning/register/formatting, with NO commentary/preamble/quotes in the output (the "translation only" prompt contract holds against the real model, not just the mock) | ⬜ pending |
| DV-049 | 1.4 | **Done-when headline:** the real VLM actually USES a glossary's mandated term (the sandbox proves the term reaches the prompt via `kb_client.ground()`; whether the real model OBEYS it is a generation-quality question that needs weights) | In real mode, add a glossary document naming a mandated translation for a specific term (e.g. a proper noun or product name), translate a passage containing that term, then remove the glossary and translate the same passage again | WITH the glossary the output renders the term as mandated; WITHOUT it, the model's own (possibly different) default rendering returns — proving the glossary genuinely steers the real model's terminology choice, not just the prompt it receives | ➖ retired (2026-12-08: translation no longer uses the Knowledge Base) |
| DV-050 | 1.4 | Real bge-m3 makes PER-CHUNK terminology grounding SEMANTIC — a translation chunk that shares no exact words with a glossary entry still retrieves it (the sandbox mock embedder ranks by lexical overlap only). The translate-path companion to DV-044/DV-018. | In real mode (flip `COMPONENT_MODE["embeddings"]` to `"real"`), add a glossary entry phrased differently than a test passage that clearly concerns the same term/concept, then translate that passage | The glossary entry is retrieved and folded into that chunk's prompt despite low lexical overlap, proving semantic (not just lexical) terminology retrieval | ➖ retired (2026-12-08: translation no longer uses the Knowledge Base) |
| DV-051 | 1.4 | Cross-chunk terminology CONSISTENCY on a real long (book-length) translation: each chunk is translated independently (no chunk sees a prior chunk's translation) — does the real model render a recurring proper noun/term identically in every chunk it appears in, and does a steering glossary correct any drift? (The sandbox proves the chunking/reassembly plumbing; only real-model consistency needs weights — informs whether Task 1.6's long-book pipeline needs a stronger consistency mechanism too.) | In real mode, translate a multi-thousand-word document containing a recurring proper noun/term several chunks apart: once with NO glossary, once WITH a glossary entry for that term | Record whether the no-glossary run shows any drift in how the term is rendered across chunks, and confirm the glossary run renders it identically everywhere — the answer is a design input for Task 1.6, not a pass/fail gate | ⬜ pending (glossary half retired 2026-12-08: translation no longer uses the KB; run the no-glossary half only) |
| DV-052 | 1.4 | Real peak VRAM stays < 16GB across a translation run — including a long, many-chunk submission — and returns to baseline immediately on leaving the product (service-style) or via Release VRAM (the sandbox meter is the Model-Manager estimate only) | In real mode, watch `nvidia-smi -l 1` while translating a long document end to end, then leave the product / click Release VRAM | Peak VRAM stays < 16GB throughout (no CUDA OOM even on the largest chunk's generation) and drops to baseline immediately after leaving the product | ⬜ pending |
| DV-053 | 1.4 | Wall-clock feasibility of ONE synchronous, non-streamed HTTP response for a genuinely book-length translation (hundreds of sequential chunks, each a real ~7B-model generation call) — confirms whether the single-request/response shape `PHASE_1_TEXT_HUB.md` specifies holds up in practice, or should move to a job/progress pattern like Essay/Novel (Tasks 1.5/1.6) for very large inputs | In real mode, submit a 200+ page document (or a synthetic input of comparable chunk count) to `POST /api/text_hub/translate` and time the end-to-end request | The wall-clock time is recorded and judged UX-acceptable for a single request, OR flagged as a follow-up design item if not (this row is a decision input, not a strict pass/fail) | ⬜ pending |
| DV-054 | 1.5 | The real VLM produces a COHERENT essay of the requested type that actually reaches ~the target length (the headline "~1500-word essay" demonstration). The sandbox mock emits short canned per-section text, so only real weights write real prose and hit the word budget. | In real mode (`set OFFLINE_AI_EXECUTION_MODE=real`, flip `COMPONENT_MODE["vlm"]`), `POST /api/text_hub/essay {"topic": "...", "essay_type": "argumentative", "target_words": 1500}`, poll the job to completion, read `result.essay_markdown` and `result.word_count` | The assembled essay reads coherently as an argumentative essay, the sections follow the outline, and `word_count` lands near 1500 (within a reasonable band) — not the short mock placeholder | ⬜ pending |
| DV-055 | 1.5 | The real VLM's OUTLINE call returns PARSEABLE JSON with a real, topic-specific thesis + section plan, so `writers.parse_outline` uses the model's plan (`model_authored=True`) rather than the deterministic fallback template. The sandbox always falls back because the mock emits no JSON — only a real model exercises the JSON path + real planning quality. | In real mode, run an essay and check the server log line `essay outline: N section(s), model-authored, ...` (not "fallback template"); inspect the section headings | The outline is `model-authored` with a coherent thesis and topic-specific headings (Introduction first, Conclusion last); the JSON parsed on the first try | ⬜ pending |
| DV-056 | 1.5 | Rolling per-section summaries actually keep later sections COHERENT with earlier ones on real prose (no contradiction/repetition across sections). The sandbox proves the summaries reach each section's prompt ("What has been written so far"); only real weights show whether they preserve continuity. Essay companion to the long-book consistency question (DV-051, Task 1.6). | In real mode, generate a multi-section essay and read it end to end, watching for a later section contradicting or verbatim-repeating an earlier one | The essay reads as one continuous argument — later sections build on earlier ones without contradiction or blatant repetition, evidencing that the rolling summaries carried real continuity | ⬜ pending |
| DV-057 | 1.5 | A real single-section revision genuinely changes ONLY the targeted section's prose per the instruction, while staying consistent with the unchanged sections. The sandbox proves the MECHANISM (only section N is re-generated; the others are byte-identical) but the mock text may not visibly change; real weights show a real, instruction-following rewrite. | In real mode, complete an essay, then `POST /api/text_hub/essay/{id}/revise {"section_index": 2, "instruction": "add concrete figures"}` and diff section 2 before/after | Section 2's prose visibly changes to follow the instruction (e.g. now contains concrete figures) while every other section is unchanged and the essay still reads consistently | ⬜ pending |
| DV-058 | 1.5 | Grounding actually STEERS essay content — the real model weaves the retrieved KB facts into the prose (not just receives them in the prompt) — AND per-section retrieval is SEMANTIC, not lexical (a section retrieves relevant KB material even without exact word overlap). Essay companions to DV-049 (steering) and DV-050/DV-018 (semantic retrieval). | In real mode with `COMPONENT_MODE["embeddings"]="real"`, add two KB documents with distinctive facts, generate an essay on the topic, and check whether those specific facts appear in the prose | The essay's prose reflects facts drawn from BOTH KB documents; the "grounded on: X" sources list both; a section retrieves the relevant document even when phrased differently from it | ⬜ pending |
| DV-059 | 1.5 | Real peak VRAM stays < 16GB across a FULL essay job (outline + every section + a revision, VLM resident throughout for refinement) and returns to baseline on leaving the product (service-style) / Release VRAM; and the async-job per-section wall-clock is UX-acceptable with the live poll (the sandbox meter is the Model-Manager estimate only; the job just paces faster/slower). | In real mode, watch `nvidia-smi -l 1` while running an essay job to completion + one revision, then leave the product; also note the per-section timing the progress poll shows | Peak VRAM < 16GB throughout (no CUDA OOM on any section's generation), VRAM drops to baseline immediately on leaving the product, and the per-section progress advances at a UX-acceptable pace | ⬜ pending |
| DV-060 | 1.6 | **Done-when headline:** the real Qwen2.5-VL writes COHERENT novel prose whose 5-chapter validation novella actually READS consistently — names, voice, timeline, and threads hold across chapters, not just in the structural bible (the sandbox mock echoes the prompt, so `check_consistency()` proves the structural machinery — bible/timeline/threads-resolve — but readable-prose consistency ultimately rests on this). This is the `02_DEVELOPMENT_PLAN.md` risk-register gate "7B brain vs 14B text depth" before the 200–300pp path is trusted. | In real mode (`set OFFLINE_AI_EXECUTION_MODE=real`, flip `COMPONENT_MODE["vlm"]`), `POST /api/text_hub/novel {"premise": "...", "genre": "mystery", "target_chapters": 5, "words_per_chapter": 1500}`, poll to completion, download the `.md` and READ it end to end | The novella reads as one coherent story: the same characters keep their names/traits, the timeline is consistent, the plot threads set up early are resolved by chapter 5, and there are no contradictions/blatant repetitions between chapters — the 7B model holds long-range consistency well enough to trust the long path (or the gap is recorded as a design input) | ⬜ pending |
| DV-061 | 1.6 | The real VLM's STORY BIBLE JSON path: `parse_bible` uses the model's structured bible (`model_authored=True`) with a real premise-specific cast/settings/style-rules/threads rather than the deterministic fallback template, AND the per-chapter bible UPDATE reflects what actually happened in the chapter (a real model authoring the update, vs the sandbox's deterministic merge). The sandbox always falls back (the mock emits no JSON). | In real mode, run a novel and check the server log `novel bible: '<title>', N character(s), M thread(s), model-authored` (not "fallback template"); inspect `result.story_bible` after each chapter | The bible is `model-authored` with a coherent premise-specific cast and threads scheduled to resolve within the book; after each chapter the timeline/threads/synopsis reflect that chapter's real events | ⬜ pending |
| DV-062 | 1.6 | The real VLM's book-outline and chapter-outline JSON paths (`parse_book_outline` / `parse_chapter_outline`, `model_authored=True`): a real setup→climax→resolution arc across chapters and real scene beats within a chapter, versus the sandbox's deterministic beat/scene templates. Off-canon characters/settings the model volunteers are still dropped to bible canon (the consistency guard runs in both modes). | In real mode, run a novel and check the logs `novel book outline: N chapter(s), model-authored` and `novel ch.K outline: M scene(s), model-authored`; read the resulting arcs/beats | The book outline forms a real dramatic arc and each chapter's scenes are topic-specific beats (not the generic template), while every scene still references only bible-canon characters/settings | ⬜ pending |
| DV-063 | 1.6 | Real bge-m3 makes the SESSION-LOCAL draft retrieval SEMANTIC: a scene retrieves a continuity-relevant EARLIER passage from the draft-so-far even when it shares few exact words (the sandbox mock embedder ranks by lexical overlap only). Companion to DV-018/DV-044/DV-050/DV-051 — but over the SEPARATE draft index, never the shared KB. | In real mode (flip `COMPONENT_MODE["embeddings"]` to `"real"`), run a multi-chapter novel where a later scene concerns something established earlier in different words; inspect the retrieved passages folded into that scene's prompt (server log / the `retrieved` count) | The earlier passage is retrieved on meaning, not lexical overlap, and the real model uses it to keep the later scene consistent with the earlier one; the retrieval stays entirely within the session-local index (the shared KB is untouched) | ⬜ pending |
| DV-064 | 1.6 | **The risk-register go/no-go** (`02_DEVELOPMENT_PLAN.md` "7B brain vs 14B text depth"): with the full consistency machinery running for real (bible injected every call + rolling summaries + previous-chapter tail + semantic draft retrieval), does the real 7B VLM hold names/timeline/threads consistent well enough across the validation novella to GREENLIGHT the 200–300pp path — or does the machinery need strengthening (e.g. a VLM-authored prose chapter-summary, deeper retrieval, a model-driven bible update)? A design-input decision, not a strict pass/fail (mirrors DV-051). | In real mode, run the 5-chapter validation novella (DV-060) and specifically audit cross-chapter consistency: pick 3–4 canon facts (a character trait, a timeline fact, an open thread) and check each is honored in every later chapter | Record whether the 7B model + this machinery hold consistency across 5 chapters; if yes, greenlight the long path; if drift appears, log which mechanism to strengthen (the decision + evidence recorded here) before running a full-length book | ⬜ pending |
| DV-065 | 1.6 | A real FULL-LENGTH run (a 200–300 page book — hundreds of chapters/scenes, each a real ~7B generation) completes with peak VRAM < 16GB throughout, the CHECKPOINTED job lets the user download the draft-so-far mid-run, and the projected wall-clock (README table) is confirmed or updated. Also confirms the 5-chapter validation run's peak VRAM < 16GB. The sandbox meter is the Model-Manager estimate only; the token budget guarantees no context overflow, but real gigabytes/hours need the card. | In real mode, watch `nvidia-smi -l 1` while running a `target_chapters` sized for 200–300pp to completion; mid-run, poll `GET /job/{id}` and download the partial `.md`; time the whole run | Peak VRAM stays < 16GB across the entire run (no CUDA OOM on any scene), the mid-run download returns a valid partial draft, the run completes, and the measured wall-clock is recorded (updating the README projection if it differs) | ⬜ pending |
| DV-066 | 1.6 | The real per-call generation time `seconds_per_call` that `project_full_length()` / the README table use is a PLACEHOLDER (20 s/call). Measure the real ~7B scene-generation seconds on the 16GB card and update the projection so the documented 200–300pp wall-clock is real. | In real mode, run the 5-chapter validation novella and read the per-call timing from the job progress / server log; average the scene-prose call seconds | The real seconds/call is measured and the module README's full-length projection table + `project_full_length(seconds_per_call=…)` default are updated to match (the call COUNTS are already exact — only the per-call seconds were an estimate) | ⬜ pending |
| DV-067 | 1.7 | **Phase-1 acceptance gate:** `scripts/verify_phase1.py` passes ALL 13 checks in REAL mode on the production 16GB machine with the network cable OUT (the sandbox proves the same 13 checks in mock mode — real engines/weights/VRAM are what this adds). This is the aggregate that ties together the per-feature rows DV-040…DV-066 | On the production machine: complete Phase 0's offline install + verify (`docs/VERIFY_PHASE0.md`), **physically disconnect the network**, `set OFFLINE_AI_EXECUTION_MODE=real` (and export generous idle windows per DV-043), then `python scripts\verify_phase1.py` — paste the full output back | The script prints `PHASE 1 OFFLINE VERIFY: PASS (13/13 checks passed)` and exits 0; every P1-xx line is PASS with REAL engines (real persona-steered replies, real translations, real essay/novel prose, real KB-grounded answers) | ⬜ pending |
| DV-068 | 1.7 | The entire Phase-1 verify + a manual whole-Text-Hub round-trip run with the network **PHYSICALLY DISCONNECTED** and make ZERO outbound network requests (the sandbox cannot prove absence-of-network; it only sets the offline switches — mirrors DV-037) | With the Ethernet cable OUT and Wi-Fi OFF, run `python scripts\verify_phase1.py` AND open Text Hub in the browser and use all four cards; optionally watch a host firewall / `netstat -b` / Resource Monitor for outbound connection attempts from `python.exe`/`llama-server.exe` | Every checklist item passes with no network; no outbound connection attempts appear; no operation hangs waiting on a fetch | ⬜ pending |
| DV-069 | 1.7 | REAL peak VRAM stays < 16GB across a FULL `verify_phase1.py` real run (chat across all 14 personas, 16 since 2026-12-08, + translate + essay + novel + KB grounding, none co-resident with anything heavier) and returns to baseline after Release VRAM (the sandbox meter is the Model-Manager estimate only — leans on DV-012/DV-023/DV-038 but observed across the whole Phase-1 verify) | Watch `nvidia-smi -l 1` (or the dashboard VRAM bar) through an entire `python scripts\verify_phase1.py` real run | Peak VRAM < 16GB at every point; after the Release-VRAM check the bar returns to the pre-load baseline; no CUDA OOM in `engines\llama_cpp\llama-server.log` | ⬜ pending |
| DV-070 | 1.7 | The browser-observed items `verify_phase1.py` cannot automate all hold on the real machine: each persona chip visibly renders + steers the real VLM in character, the reply visibly types out token-by-token, the "session cleared" banner shows on a persona switch, the essay/novel per-section/chapter progress bars advance live, the download buttons work, and the in-page Release VRAM button drops the bar (the API-level checks pass in the sandbox; the visual UX needs a human at the production machine) | Follow `docs/VERIFY_PHASE1.md` §2-§9 by hand in the browser on the production machine (cable out) | The chatbot reply visibly types out; each of the 14 persona chips is selectable and re-frames the next answer in character; the "session cleared" affordance shows on switch; the essay/novel progress bars advance per section/chapter; the download-as-.md/.txt buttons work; clicking Release VRAM visibly drops the VRAM bar to baseline | ⬜ pending |
| DV-071 | 2.1 | The shipped ComfyUI portable starts headless via the Model Manager and stops cleanly on the real machine: `acquire('image_studio', ['image_primary'])` spawns `engines\comfyui\python_embeded\python.exe -s ComfyUI\main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch ...`, reaches `/system_stats`, and `comfy_driver.shutdown()` (app exit) kills it (the sandbox drives ComfyUIManager start/stop against injected fake processes/health checks — the real launch flags + readiness are blind-authored per §5) | On the dev GPU machine: `set OFFLINE_AI_EXECUTION_MODE=real` (or flip `COMPONENT_MODE["comfy"]`), then `python scripts\test_comfy_driver.py` — paste the full output; also confirm `engines\comfyui\comfyui.log` shows the server ready and Task Manager shows the process gone after the run | ComfyUI reaches readiness within the timeout (`/system_stats` 200); the acceptance script's acquire prints the started engine; the process is gone from Task Manager after `release_all()` + shutdown; no console errors; reconcile any launch-flag mismatch (§5) | 🐧 pass on Linux (2026-12-07): ComfyUI 0.47.0 from `engines/comfyui/venv` started headless by the Model Manager, `/system_stats` ready, process gone after shutdown. Cold start takes minutes on slow disks (KI-086). Windows pending |
| DV-072 | 2.1 | A workflow round-trips through the REAL ComfyUI HTTP+WebSocket API with live progress events and a fetched result image (the sandbox proves submit→progress→executed→fetch against an httpx.MockTransport + a fake WebSocket; only the real engine proves the wire protocol matches this ComfyUI build) | In real mode `python scripts\test_comfy_driver.py` runs the bundled `trivial.json` (EmptyImage→SaveImage, no weights, so it runs without Flux); read the printed progress lines + result path, and open the PNG under `engines\comfyui\ComfyUI\output\` | The `/prompt` submit returns a `prompt_id`, the WebSocket streams `execution_start`/`progress`/`executing`/`executed` events (progress advances 0→100%), and `/view` returns a real saved PNG at the printed path; no `node_errors` | 🐧 pass on Linux (2026-12-07): `trivial.json` round-trip with live WS events and the fetched 384×256 PNG. Windows pending |
| DV-073 | 2.1 | ComfyUI's free-memory API drops REAL VRAM (the "release = POST /free" contract): after a WEIGHTED Flux workflow loads models, `release_all()`→ComfyUI `/free` (unload_models + soft cache clear) returns the VRAM bar toward baseline, visible on the meter (the sandbox meter is the Model-Manager estimate; `trivial.json` loads no weights, so real gigabytes need a real recipe — pair with the Task 2.3 generate recipe) | In real mode, run a real Flux recipe (Task 2.3 `generate_t2i.json`) so ComfyUI loads the fp8 base, watch `nvidia-smi -l 1` / the dashboard VRAM bar, then click Release VRAM (or `curl -X POST /api/vram/release`) and watch the bar | VRAM rises to the Flux footprint on the run, then drops toward baseline within seconds of `/free`; the server log shows `ComfyUI /free called`; the process stays alive (warm) — a full stop only happens on app shutdown | 🐧 pass on Linux, machine 2 (2026-12-11): `test_subject_infer.py release` — a weighted fp8 render (+ the cinematic LoRA, 1024²), then `POST /api/vram/release` 5 s later: the log shows `release_all` → ComfyUI `/free`, and `nvidia-smi` fell from 11.9 GB to 0.38 GB within 2 s; ComfyUI still answered (`/system_stats`) afterwards |
| DV-074 | 2.1 | A real node error surfaces as a readable typed `ComfyExecutionError` (not a bare 500): a workflow whose node raises during execution propagates ComfyUI's `execution_error` with the node id/type + exception message (the sandbox proves the WS `execution_error` → typed-exception mapping against a fake WebSocket; only real ComfyUI proves the message shape matches) | In real mode, submit a workflow with a deliberately bad input (e.g. a KSampler referencing a missing latent, or an out-of-range value) via the driver and read the raised exception | The driver raises `ComfyExecutionError` naming the offending node id + `node_type` and ComfyUI's exception message, surfaced to the caller as a clean error (no hung WebSocket, no unhandled 500) | 🐧 pass on Linux, machine 2 (2026-12-11): an 8×8 `EmptyImage` into core `ImageBlur` with `blur_radius` 31 (validates, then fails in torch) through `comfy_driver.run_workflow`: `ComfyExecutionError` in 0.4 s with `node_id` 2, `node_type` ImageBlur, `exception_type` RuntimeError, ComfyUI's message ("Padding size should be less than the corresponding input dimension…") and an 8-line traceback. The child-face crash (KI-118) surfaced the same way: `ComfyUI node 'KSampler' (id 3) failed: TypeError: …` as the job's error |
| DV-075 | 2.1 | A real CUDA OOM surfaces as the typed `ComfyOutOfMemoryError` AND the documented fallback hook retries the lighter variant (the sandbox forces OOM via a sentinel node + `run_workflow_with_fallback` for real; only the GPU proves a genuine `torch.cuda.OutOfMemoryError` is classified as OOM by `_classify_execution_error`) | In real mode, force an OOM (e.g. reference-guided at 1024px on the fp8 edge, or raise resolution) and drive it through `run_workflow_with_fallback(primary_fp8, fallback_q5ks, ...)` (the Task 2.3 generate path) while watching the server log | ComfyUI's OOM `execution_error` (exception_type contains `OutOfMemory` / message "CUDA out of memory") raises `ComfyOutOfMemoryError`; the fallback hook logs the downgrade and the Q5_K_S variant completes; the final image is produced from the lighter recipe | 🐧 pass on Linux, machine 2 (2026-12-11), on the Task 2.3 generate path: ComfyUI started with `--highvram` (dynamic VRAM off, KI-091), `test_generate.py oom-fallback --control depth` (reference + depth at 1536², a made living-room photo, seed 20261210). fp8 (12,262 MB) and the Union ControlNet (2,042 MB) loaded in full, then the KSampler raised a genuine `torch.OutOfMemoryError` ("Allocation on device 0 would exceed allowed memory") at 15.74 GB on the card; ComfyUI logged "Got an OOM, unloading all loaded models". The driver's `_classify_execution_error` raised the typed `ComfyOutOfMemoryError`, `run_workflow_with_fallback` logged "ComfyUI OOM on the primary workflow -- downgrading to the lighter variant (generate_ref_q5ks.json)", and the Q5_K_S recipe completed (25 steps at 8.5 s/it, 315 s): a coherent 1536² room, `meta.variant == "fallback"`, `base == "Q5_K_S"`, `downgraded == true`. 563 s for the job; peak RAM 8.3 GB. Same result as DV-079 on the pod (2026-12-09) |
| DV-076 | 2.1 | The required custom nodes install into the offline portable and load with ZERO network access: ComfyUI-GGUF (+ a MultiGPU/DisTorch T5→RAM offload node), controlnet_aux, x-flux-comfyui, MistoControlNet-Flux-dev, ReActor — and ComfyUI-Manager is in offline mode (blind-authored install steps per `docs/COMFYUI_CUSTOM_NODES.md`, reconciled here) | On the production machine, network cable OUT: follow `docs/COMFYUI_CUSTOM_NODES.md` (custom_nodes copied in, deps installed into `python_embeded`, Manager `network_mode=offline`), start ComfyUI, and read `engines\comfyui\comfyui.log` | Every listed custom node loads without error and with no download attempt; `GET /object_info` lists their node classes (UnetLoaderGGUF, the DisTorch/MultiGPU loader, the controlnet_aux preprocessors, XLabs IP-Adapter/sampler, MistoLine, ReActor); confirm/rename any model filename that differs from the manifest in `config.COMFY_AUX_MODEL_FILES` | 🐧 partial on Linux (2026-12-07): 10 packs load with `HF_HUB_OFFLINE=1`, 1,606 node types; not yet run with the network cut; MistoControlNet not installed (KI-070), AntelopeV2/EVA-CLIP not fetched (KI-071), CatVTON pack missing (KI-049) |
| DV-077 | 2.3 | All three Generate sub-modes produce CORRECT images on the real 16GB card: text-to-image, image-to-image (input honored + `denoise` strength visible), and reference-guided (IP-Adapter carries the reference's content/style) — the `generate_{t2i,i2i,ref}.json` recipes actually render on real Flux fp8 (the sandbox returns Pillow placeholders labelled with the injected params) | On the dev GPU machine: `set OFFLINE_AI_EXECUTION_MODE=real` (and/or flip `COMPONENT_MODE["comfy"]`), then run the manual test matrix `python scripts\test_generate.py t2i`, `... i2i --image <photo>`, `... reference --image <photo>` — paste the output and open the saved PNGs | Each sub-mode returns a coherent Flux render (not a placeholder): t2i matches the prompt; i2i preserves the input's structure while restyling per `denoise`; reference-guided visibly carries the reference image's content/style via IP-Adapter; no `node_errors` in `comfyui.log` | 🐧 pass on Linux (2026-12-09): t2i (1024², fp8) and i2i (denoise 0.6, composition kept, visible change) correct (2026-12-08). Reference-guided follows its depth / canny / pose control (DV-081) and, since Generate switched to the XLabs **v2** IP-Adapter at 0.7 (KI-089), visibly carries the reference's content: in a 3-photo × 4-strength sweep v2 rendered clean at every strength and brought back the bridge's walkway and railings, the forest's backlit path and the puck table, where v1 smeared (≥ 0.7) or carried almost nothing (0.65). End to end with the new defaults (reference + depth, bridge photo): a clean suspension bridge with cables, railings, conifers and a mountain on the depth structure. Colour does not carry (the yellow puck comes out black) and objects come back generic. No `node_errors` |
| DV-078 | 2.3 | Peak VRAM per Generate sub-mode stays < 16GB on the real card (the "Done when" budget). The sandbox meter is the Model-Manager estimate (fp8 ≈14.5GB, Q5_K_S ≈14.0GB); real gigabytes need the GPU | Watch `nvidia-smi -l 1` (or the dashboard VRAM bar) while running `python scripts\test_generate.py all` in real mode | Peak VRAM < 16GB throughout every sub-mode (t2i / i2i / reference / the 1536px fallback); no CUDA OOM in `comfyui.log` except the deliberately-forced one in DV-079; `release_all` returns the bar to baseline | 🐧 pass on Linux (2026-12-08; more peaks 2026-12-09): real nvidia-smi peaks t2i/i2i 12.2 GB; reference 1024² 15.25 GB (control none), 15.45 GB (canny), 15.77 GB (pose), and depth 15.4 GB; with the v2 IP-Adapter 15.27 GB (control none) and 15.43 GB (depth); reference+depth 1536² 15.7 GB; 2048² 14.70 GB (dynamic VRAM streams the weights; that job was cut off before the decode by the driver's 600 s limit, KI-103). The OOM forced with `--highvram` for DV-079 peaked at 15.74 GB on fp8 and 15.93 GB on the Q5_K_S retry. All < 16 GB but with little headroom when IP-Adapter and ControlNet stack on fp8. Peak process RAM 19.1 GB (2026-12-08; at most 17.4 GB on 2026-12-09) of the 29.5 GB cgroup |
| DV-079 | 2.3 | The fp8 → Q5_K_S OOM fallback fires for real: reference-guided that busts the fp8 budget raises a genuine `torch.cuda.OutOfMemoryError`, the driver classifies it as `ComfyOutOfMemoryError`, retries once on the `generate_ref_q5ks.json` variant, logs the downgrade, and the final image is produced from the Q5_K_S recipe (design doc §4.3). The sandbox forces this via a mock sentinel at ≥1536px; only the GPU proves a real OOM triggers the same path | In real mode: `python scripts\test_generate.py oom-fallback` (reference @1536px); if the fp8 base does NOT OOM at 1536px on the specific card, raise the resolution / add a second ControlNet until it does. Read the server log | Log shows the fp8 OOM → `downgrading to GGUF Q5_K_S (generate_ref_q5ks.json)`; the Model Manager swaps `image_primary` → `image_control` (fp8 freed first, VRAM never stacks the two bases); the job completes with `meta.variant=="fallback"`, `base=="Q5_K_S"`, peak < 16GB | 🐧 pass on Linux (2026-12-09), forced with ComfyUI's `--highvram` (`OFFLINE_AI_COMFY_EXTRA_ARGS`; it turns off ComfyUI 0.47's dynamic VRAM, which otherwise streams weights instead of running out, KI-091). `test_generate.py oom-fallback` (reference + depth, 1536², real bridge photo): fp8 (12,262 MB) + ControlNet (2,042 MB) loaded in full, then KSampler raised a genuine `torch.OutOfMemoryError` (cudaMallocAsync) at 15.74 GB; ComfyUI logged "Got an OOM, unloading all loaded models"; the driver classified it as `ComfyOutOfMemoryError` and logged `downgrading to the lighter variant (generate_ref_q5ks.json)`; `unload_product` + `/free` ran, then `image_control` was acquired and the Q5_K_S recipe submitted 0.8 s after the OOM. nvidia-smi fell from 13.5 GB to 0.15 GB before the Q5_K_S load began (never stacked). Result: a 1536² image, `meta.variant=="fallback"`, `base=="Q5_K_S"`, `downgraded=True`, 918 s; Q5_K_S peak 15.93 GB (the final VAE decode, after the allocator trimmed its pool). The image follows the depth structure but shows the KI-089 grain at IP 0.85. Under the default flags this path is not reached at 1536² (see KI-091) |
| DV-080 | 2.3 | The blind-authored Generate recipe nodes load + run on the real ComfyUI build (reconciliation, §5): the **T5→RAM offload** loader (`DualCLIPLoaderGGUFMultiGPU` `device=cpu`, or the DisTorch equivalent), the XLabs **`ApplyFluxIPAdapter`**, **`SetUnionControlNetType`**, the `controlnet_aux` **`AIO_Preprocessor`** preprocessor names (`DepthAnythingV2Preprocessor`/`CannyEdgePreprocessor`/`OpenposePreprocessor`), and the `UNETLoader`/`UnetLoaderGGUF` weight-dtype widgets. The sandbox only validates the JSON parses + filenames resolve | In real mode run each sub-mode once and read `comfyui.log` + the recipe's node validation; where a node class / widget / preprocessor name differs from the blind-authored JSON, rename it in the recipe (and any filename in `config.COMFY_AUX_MODEL_FILES`) and re-run | Every recipe node resolves against the installed custom nodes (no "unknown node type" / missing-widget errors); T5 is confirmed resident in system RAM (not VRAM) during a run; the reconciled node/widget names are committed back into `workflows/generate_*.json` | 🐧 pass on Linux (2026-12-09): `DualCLIPLoaderGGUFMultiGPU device=cpu` (T5 stays in RAM: "CLIP/text encoder model load device: cpu"), `LoadFluxIPAdapter` + `ApplyFluxIPAdapter` (with the KI-088 patch), `SetUnionControlNetType`, and `AIO_Preprocessor` with all three preprocessors (Depth-Anything-V2 2026-12-08; `CannyEdgePreprocessor` and `OpenposePreprocessor` 2026-12-09, OpenPose loading its body/hand/face checkpoints from the pre-fetched `ckpts/`, offline). `UNETLoader` fp8 runs in every fp8 recipe, and `UnetLoaderGGUF` (`flux1-dev-Q5_K_S.gguf`) ran in the forced fallback (DV-079). The reconciled names are in the recipes since `9a756c1` |
| DV-081 | 2.3 | Reference-guided ControlNet works in each mode on real hardware: depth / canny / pose each preprocess the structure image with the matching `controlnet_aux` preprocessor and steer the Flux generation via ControlNet Union Pro 2.0 (the recipe stacks IP-Adapter + ControlNet on the fp8 base — verify it fits or documents the Q5_K_S drop) | In real mode: `python scripts\test_generate.py reference --control depth --image <photo>`, then `--control canny`, then `--control pose` | Each control mode produces an image whose structure follows the preprocessed control (depth layout / canny edges / body pose) while IP-Adapter carries style; peak VRAM < 16GB (or the run cleanly falls back to Q5_K_S per DV-079); `control="none"` produces IP-Adapter-only output with the ControlNet pass inert | 🐧 pass on Linux (2026-12-09): all three modes steer the structure on fp8 (no fallback needed). Depth (2026-12-08): pose and framing follow the control image. Canny, on a real photo of a suspension bridge: the deck planks, rails, railing posts, cables and vanishing point of the result sit on the edge map computed with the pack's own `CannyDetector` (100/200, 1024 px). Pose, on a t2i photo of a man with his right arm raised: OpenPose finds the same skeleton in the result, 18/18 joints within 1–22 px (mean 10 px at 1024²). Real peaks 15.45 GB (canny) and 15.77 GB (pose). `control="none"` ran 18 times in the IP-Adapter strength sweeps: no structure carried over, as expected. Image quality at the default IP strength is still poor in all modes (KI-089) |
| DV-082 | 2.4 | **Inpaint respects the painted mask precisely** on real hardware (FLUX.1-Fill-dev fp8): the frontend brush mask (`Mask Image` → `ImageToMask`) regenerates ONLY the brushed region per the prompt; pixels outside the mask are untouched. The sandbox proves the mask round-trips through the recipe (uploaded, injected, resized alongside the image) but returns a Pillow placeholder — only the GPU shows the actual masked edit | On the dev GPU machine: `set OFFLINE_AI_EXECUTION_MODE=real` (and/or flip `COMPONENT_MODE["comfy"]`), then `python scripts\test_edit.py inpaint --image <photo>` (or paint a region in the UI and submit); open the saved PNG | The brushed region becomes the prompted content and everything OUTSIDE the mask is pixel-identical to the input (mask respected precisely); no `node_errors` in `comfyui.log`; `InpaintModelConditioning` + the Fill base loaded | 🐧 pass on Linux, machine 2 (2026-12-11), on a real (made) café portrait: a painted mask over the coffee cup with "a tall glass of fresh orange juice on a saucer" (seed 20261210) gave a glass of juice on the same saucer, lit and blurred like the photo; outside the mask mean 2.3/255, 0.02 % of pixels over 24/255 (the VAE round trip). The script's built-in ellipse lands on the face in a portrait: there Fill redrew the face (adding glasses) instead of "a colourful hot air balloon" — Fill follows the photo when mask and prompt don't fit together (KI-121). Earlier (pod, 2026-12-08): Fill fp8 drew the prompted balloon inside the ellipse mask, outside the mask unchanged (synthetic mask on a 1024² render) |
| DV-083 | 2.4 | **Outpaint extends the canvas** in the chosen direction with a coherent seam (FLUX.1-Fill-dev fp8 + `ImagePadForOutpaint`): the padding pixels the service injects (per-side, aligned to 16px) become new, plausibly-continued scene | In real mode: `python scripts\test_edit.py outpaint --image <photo>` (try each direction via the UI: up/down/left/right/all) | The output canvas is larger in the requested direction and the extension blends into the original (feathered seam, no hard edge); peak VRAM < 16GB | 🐧 pass on Linux, machine 2 (2026-12-11): `right` on a real café portrait, 1024→1424 px in 206 s (cold), the window and the street continue, no visible seam. Earlier (pod, 2026-12-08): `right` 1024→1424 px, coherent continuation; a faint vertical seam is visible in the snow near the new edge. Other directions not run |
| DV-084 | 2.4 | **BiRefNet background removal is base-independent** AND clean: returns a transparent-background PNG (alpha matte tight to the subject), with **NO Flux/Fill base loaded** — the meter shows only ~1GB BiRefNet, never the ~11GB base (the "Done when": removebg runs with the Flux base UNLOADED) | In real mode: `python scripts\test_edit.py removebg --image <photo>` while watching `nvidia-smi -l 1` / the dashboard VRAM bar; open the saved PNG in something that shows transparency | The subject is cleanly cut out on a transparent background; the VRAM bar rises only to ~1GB (BiRefNet) and no `flux1-*` weights load (`comfyui.log`); `test_edit.py` prints `BASE-INDEPENDENT OK` | 🐧 pass on Linux, machine 2 (2026-12-11): the real-photo matte check — a café portrait: fine hair strands kept, no halo on a green check, the cup and saucer kept with the subject, the table removed; alpha 0–255; 3.9 s; only `image_removebg` resident. Earlier (pod, 2026-12-07): RGBA PNG with real alpha (0–255); only `image_removebg` resident (meter 1.40 GB), no Flux base; after the KI-072 recipe fix, on a synthetic image |
| DV-085 | 2.4 | **Background replacement** chains BiRefNet removal → FLUX.1-Fill re-composition from the text prompt: the subject is preserved and only the background is regenerated (mask inverted); peak VRAM < 16GB with BiRefNet + Fill co-resident | In real mode: `python scripts\test_edit.py replacebg --image <photo>` (prompt e.g. "a sunlit beach at golden hour") | The subject is unchanged while the background becomes the prompted scene; peak VRAM < 16GB (BiRefNet ~1GB + Fill ~11GB); no OOM in `comfyui.log` | 🐧 partial on Linux, machine 2 (2026-12-11): on a real café portrait the subject is kept and the background regenerated, but it follows the photo more than the prompt: "a sunlit beach at golden hour" drew another café interior (random seed and seed 20261210, 162–170 s); a full-sentence prompt ("…on a sunlit sandy beach at golden hour, the sea and the sunset sky behind her…") got a sunset sea on one side with the café window still on the other (KI-121). The prompt does reach the sampler (ComfyUI's history). Peak 13.0 GB. Earlier (pod, 2026-12-08): subject kept pixel-faithful, background regenerated from the prompt (sunset beach) on a made image with little context; BiRefNet + Fill resident (meter 12 GB, real peak ≤ 13.2 GB) |
| DV-086 | 2.4 | **Real-ESRGAN 2×/4× upscale is base-independent** and genuinely higher-res: output = input×scale with real detail, and the meter shows only ~0.5GB (Real-ESRGAN), **NEVER the 11GB base** ("plain upscale never pulls 11GB of fp8 into VRAM") | In real mode: `python scripts\test_edit.py upscale --image <photo>` (runs 2× and 4×) while watching `nvidia-smi`; compare output dimensions/detail to the input | Output is 2×/4× the input size with Real-ESRGAN detail (not a naive resize); the VRAM bar rises only to ~0.5GB and no `flux1-*` loads; `x2plus` used for 2× and `x4plus` for 4× (`comfyui.log`) | 🐧 pass on Linux, machine 2 (2026-12-11): a 1024×768 photo → 2048×1536 (2×, 2.4 s) and 4096×3072 (4×, 9.8 s), only `image_upscale` resident; sharper than bicubic (eyelashes), slightly painterly. Earlier (pod, 2026-12-07): 512→1024 (2×, 3.3 s) and 512→2048 (4×, 5.5 s); only `image_upscale` resident (meter ≤1.40 GB); `RealESRGAN_x2plus.pth` added to the downloader |
| DV-087 | 2.4 | **GFPGAN face restore is base-independent** and improves faces: the strength/`visibility` control blends the restored face; the meter shows only ~1GB (GFPGAN), no Flux base | In real mode: `python scripts\test_edit.py facerestore --image <face-photo>`; try strength 0.3 vs 1.0 in the UI | Faces are visibly restored (sharper eyes/skin) and the strength slider changes how strongly (visibility); VRAM ~1GB, no `flux1-*` load; `ReActorRestoreFace` + `GFPGANv1.4.pth` resolve | 🐧 pass on Linux, machine 2 (2026-12-11): on a face degraded on purpose (the café portrait shrunk to 256×192, blurred, JPEG q25, scaled back): strength 0.3 firms up the eyes and outline a little; 1.0 rebuilds a sharp, clean face, partly invented (a more generic face than the original). On a clean FLUX face at 0.7 it changes little (mean 0.43/255, all inside the face box). 2–9 s, only `image_facerestore` resident. Earlier (pod, 2026-12-07): base-independent (meter 0.78 GB, 9.9 s) on a synthetic image with no face; first run downloaded `parsing_parsenet.pth`, now pre-fetched (KI-074) |
| DV-088 | 2.4 | The blind-authored Edit recipe nodes load + run on the real ComfyUI build (reconciliation, §5): core `InpaintModelConditioning` / `ImagePadForOutpaint` / `ImageToMask` / `UpscaleModelLoader` / `ImageUpscaleWithModel`, ReActor `ReActorRestoreFace` (+ `facedetection`/`visibility` widgets), and BiRefNet `LoadRembgByBiRefNetModel` + `RembgByBiRefNet`; plus the filenames `flux1-fill-dev-fp8.safetensors`, `RealESRGAN_x{2,4}plus.pth`, `GFPGANv1.4.pth`, `BiRefNet.safetensors`. The sandbox only validates the JSON parses + filenames resolve | In real mode run each Edit sub-mode once (`python scripts\test_edit.py all --image <photo>`) and read `comfyui.log` + each recipe's node validation; where a node class / widget / filename differs from the blind-authored JSON, rename it in the recipe (and any filename in `config.COMFY_AUX_MODEL_FILES` / the MODEL_TABLE `files`) and re-run | Every Edit recipe node resolves against the installed nodes (no "unknown node type" / missing-widget); the reconciled node/widget/filenames are committed back into `workflows/{inpaint,outpaint,removebg,replacebg,upscale,facerestore}.json` | 🐧 pass on Linux, machine 2 (2026-12-11): `test_edit.py all --image <real photo>` ran every Edit recipe on ComfyUI 0.47 with no node error and no download: inpaint and outpaint (`InpaintModelConditioning`, `ImagePadForOutpaint`, `ImageToMask`, `flux1-fill-dev-fp8.safetensors`), removebg and replacebg (`LoadRembgByBiRefNetModel` + `RembgByBiRefNet`, `BiRefNet.safetensors`), upscale (`UpscaleModelLoader` + `ImageUpscaleWithModel`, `RealESRGAN_x2plus.pth` / `x4plus`), face restore (`ReActorRestoreFace`, `GFPGANv1.4.pth`) |
| DV-089 | 2.4 | Peak VRAM per Edit sub-mode < 16GB on the real card, and switching sub-modes swaps the base cleanly: after an inpaint (Fill base ~11GB resident), a base-independent submit UNLOADS the base first so the meter drops to the tool's footprint (never stacks) | Watch `nvidia-smi -l 1` (or the dashboard bar) while running `python scripts\test_edit.py all --image <photo>`, and in the UI do an inpaint then an upscale back-to-back | Every sub-mode peaks < 16GB; the base-independent tools stay ≤ ~1GB; the inpaint→upscale transition visibly drops the bar from ~11GB to ~0.5GB (the Fill base freed via ComfyUI `/free` before the tool loads), never a combined ~11.5GB | 🐧 pass on Linux (2026-12-08): edit matrix in one process: Fill jobs real peak 13.2 GB; each base-independent tool unloaded the Fill base first (only its own ≤ 1 GB model resident) |
| DV-090 | 2.5 | Sketch-to-image produces a COHERENT render from a rough sketch on Flux GGUF Q5_K_S + a line ControlNet (MistoLine default; Union Pro 2.0 alt) with an MLSD/lineart `controlnet_aux` preprocessor | On the GPU box in real mode (`set OFFLINE_AI_EXECUTION_MODE=real`), `python scripts\test_sketch_style.py sketch-mistoline --image <room_sketch.png>` then `... sketch-union --image <room_sketch.png>` — paste the output | Each run completes with an image whose structure follows the sketch's lines and whose content matches the prompt (a rough room sketch → a plausible furnished room); the MLSD/lineart map is visibly traced, not ignored | 🐧 partial on Linux (2026-12-10): `test_sketch_style.py sketch-mistoline` and `sketch-union` at 1024² on a made rough room sketch (wobbly doubled pencil lines: a window with curtains, a picture, a door, a sofa, a floor lamp, a plant, a coffee table on a rug). **MistoLine + M-LSD:** the render follows the sketch's floor perspective, the floor/back-wall line and the sofa's place, so the map is traced, not ignored; but it is a sepia illustration rather than the prompted photoreal room, with stippled edges, and it reinterprets parts: the upper back wall is off, the window became a glow, the lamp a fireplace, the coffee table was dropped (the rug kept). MistoLine loads through core `ControlNetLoader` (KI-070). **Union + lineart** at MistoLine's 0.85 / end 1.0 redrew every pencil line as thin wires on grey, with no kitchen; at 0.7 / 0.8 still a line drawing; at **0.5 / 0.6** (now the Union default, KI-107) a photographic kitchen inside the sketch's room box and perspective, with the furniture outlines ignored; re-run through the app with the new defaults (ComfyUI received 0.5 / 0.6): a coherent photographic modern kitchen in the sketch's room box and one-point perspective, an island where the sofa and table were, the furniture outlines again not followed; peak 11.39 GB VRAM, 7.6 GB RAM, 422 s from cold. At 1536² (the four DV-094 runs, random seeds) MistoLine kept the pencil lines as glowing outlines on brown; only one also shaded the room and furniture under them. Still owed: MistoLine (the default) matching the prompt's look and keeping the sketch's objects, and Union keeping more of the furniture (other prompts, strengths and sketches; KI-107) |
| DV-091 | 2.5 | Sketch peak VRAM < 16GB on the real card (Flux Q5_K_S base + one ControlNet ≈13GB; T5 offloaded to system RAM) — the whole reason this task is on GGUF not fp8 | Watch `nvidia-smi -l 1` (or the dashboard bar) while `python scripts\test_sketch_style.py sketch-mistoline` runs | Peak VRAM < 16GB (≈13GB), matching the service's logged `est_peak_vram_gb`; no CUDA OOM in `comfyui.log`; the meter shows only the Q5_K_S control base resident (`image_control`) | 🐧 pass on Linux (2026-12-10): `sketch-mistoline` at 1024²: **real peak 11.80 GB** (nvidia-smi every 2 s) against the logged 13.0 GB estimate, peak RAM 8.1 GB; `sketch-union` 11.39 GB / 7.5 GB. No OOM in `comfyui.log`; only `image_control` resident (the script checks the Model Manager after each job). 4.0–4.1 s/step; 438 s for a cold job (ComfyUI start and model load), ~2 min warm. At 1536² under `--highvram` it peaked at 15.9 GB (DV-094) |
| DV-092 | 2.5 | Style transfer PRESERVES STRUCTURE: the Union ControlNet's soft-edge/depth map from the content image holds the layout while the style prompt restyles it (single pass, no reference) | `python scripts\test_sketch_style.py style-cn --image <photo.png>` in real mode; compare the result to the input | The output keeps the content's structure/composition (edges/depth preserved) but adopts the prompted style; peak VRAM < 16GB (≈13GB) | 🐧 pass on Linux (2026-12-10): `style-cn` on the Skykomish River bridge photo (soft-edge/HED structure, "an impressionist oil painting, thick brush strokes", seed 20261209, 1024²): the vanishing point, the deck lines, the railings and the cables stay where they are in the photo, painted in an impressionist style; the mountain and trees behind dissolve into a painted sky. Real peak 11.39 GB VRAM, 8.3 GB RAM; 344 s (288 s in ComfyUI, 4.15 s/step) |
| DV-093 | 2.5 | **Done-when headline:** stacked runs (ControlNet AND IP-Adapter) stay < 16GB with the SEQUENTIAL-pass path demonstrably used at 1024px — the design predicts ~13–15GB for the stacked case | `python scripts\test_sketch_style.py style-stacked --image <photo.png> --style-ref <style.png>` in real mode while watching `nvidia-smi -l 1`; also check `comfyui.log` for the two prompt submissions + the `/free` between them | Two distinct passes run (structure ControlNet, then IP-Adapter img2img) with a ComfyUI `/free` between them; MEASURED peak VRAM < 16GB and near the logged sequential estimate (~13GB), NOT the stacked ~14.6GB; a control single-pass-stacked variant (for comparison) sits ~13–15GB as the design predicts | 🐧 pass on Linux (2026-12-10), with the check changed: since KI-105 (the owner's choice) Style runs the ControlNet and the IP-Adapter **in one pass** (`style_stacked.json`), so the stacked case is what runs, and it stays under 16 GB. `test_sketch_style.py style-stacked` at 1024² (the bridge photo, depth structure, the impasto night reference, prompt "a painting", seed 20261209, v2 at 0.85): **one** ComfyUI prompt, no `/free`, meta `stacked=true`, `sequential_passes=false`; **measured peak 12.30 GB** VRAM (dynamic VRAM on; 13.82 GB in the KI-105 runs with models kept warm) against the 14.6 GB estimate, the design's ~13–15 GB; peak RAM 13.1 GB; 446 s from a cold start. The image is pixel-identical to the result the owner approved in the KI-105 comparison: the reference's navy starry sky and glowing orb over the bridge, with the deck, railings and cables in place. History: the old sequential path measured 12.99 GB (2026-12-09) but could not carry the reference (KI-105) |
| DV-094 | 2.5 | The Q5_K_S → Q4_K_M OOM fallback fires on a REAL CUDA OOM and the run recovers (a `unet_name` swap on the same recipe, not a second file) | Force a genuine OOM on the real card — raise the resolution (`python scripts\test_sketch_style.py style-oom`, which requests 1536²) or stack on a tighter VRAM budget — and read the server log + result | The log shows `Q5_K_S OOM ... retrying on Q4_K_M (flux1-dev-Q4_K_M.gguf)` and ComfyUI `/free` before the retry; the job completes on Q4_K_M (`meta.base == "Q4_K_M"`, `downgraded == true`) with peak VRAM well under 16GB; a sequential run keeps pass 2 on Q4_K_M too | 🐧 pass on Linux (2026-12-10): forced with `OFFLINE_AI_COMFY_EXTRA_ARGS=--highvram` plus a second process holding 3.5 GiB of VRAM (3.68 GB with its CUDA context), on a MistoLine sketch at 1536² through the real `POST /api/image_studio/sketch`. The Q5_K_S KSampler ran out of memory (`torch.OutOfMemoryError`) after 262 s; the service logged `Q5_K_S OOM ... freeing ComfyUI VRAM and retrying on Q4_K_M (flux1-dev-Q4_K_M.gguf)`, called ComfyUI `/free` 42 ms later and resubmitted the same recipe with only `unet_name` swapped. Q4_K_M loaded completely (6,647 MB, plus the 2,661 MB ControlNet), sampled at 7.56 s/step, and the job completed in 673 s with `meta.base == "Q4_K_M"`, `downgraded == true` and the phase "Done — 1 image (Q4_K_M fallback)". ComfyUI's own peak was ~12.2 GB (15.92 GB on the card minus the 3.68 GB held); peak RAM 6.5 GB. `--highvram` alone was not enough: Q5_K_S at 1536² samples in ~13.2 GB, so it still fitted with 0, 1.0 and 2.5 GiB held, and when the VAE decode ran short ComfyUI switched to a tiled decode by itself, which the service never sees. At 1536² both quants kept the sketch's pencil lines as glowing outlines on brown (a MistoLine quality issue at that size, DV-090). The row's sequential-run clause no longer applies: sketch is one pass and Style now runs one stacked pass (KI-105) |
| DV-095 | 2.5 | The blind-authored control-node names + `SetUnionControlNetType` type strings + `controlnet_aux` preprocessor names resolve on real ComfyUI with the Task-2 custom nodes installed | With ComfyUI + custom nodes installed (ComfyUI-GGUF, comfyui_controlnet_aux, x-flux-comfyui, MistoControlNet-Flux-dev), submit each recipe once (the `test_sketch_style.py` runs above) and read `comfyui.log` for node-resolution/`node_errors` | No `node_errors`/unknown-node failures for `UnetLoaderGGUF`, `DualCLIPLoaderGGUFMultiGPU`, `ControlNetLoader`, `SetUnionControlNetType` (types `canny/lineart/mlsd`, `soft_edge`, `depth`), `AIO_Preprocessor` (`MLSDPreprocessor`/`LineArtPreprocessor`/`ScribblePreprocessor`/`HEDPreprocessor`/`DepthAnythingV2Preprocessor`), `ApplyFluxIPAdapter`; where a real name differs, update the recipe/config and re-run (the Phase-8 reconciliation list — see `backend/products/image_studio/workflows/README.md`) | 🐧 pass on Linux (2026-12-10): all four control recipes ran on the real ComfyUI with no `node_errors`: `sketch.json` (MistoLine through core `ControlNetLoader`, KI-070; `M-LSDPreprocessor`), `sketch_union.json` (Union type `canny/lineart/anime_lineart/mlsd`; `LineArtPreprocessor`), `style_cn.json` (`soft_edge` + `HEDPreprocessor`; `depth` + `DepthAnythingV2Preprocessor`, 2026-12-09) and `style_stacked.json` (`LoadFluxIPAdapter` / `ApplyFluxIPAdapter` with the depth ControlNet). `ScribblePreprocessor` is checked against `/object_info` only (`scripts/check_workflows.py`, 44/45 today, the one failure being `tryon_mask.json`, KI-049). The MistoControlNet-Flux-dev pack is not needed (KI-070). Earlier: names fixed against `/object_info` on 2026-12-07 (KI-073) |
| DV-096 | 2.5 | Switching between a control mode (sketch/style) and another product unloads the Q5_K_S control base cleanly on real hardware (one-product-at-a-time) | In the UI (real mode): run a sketch (Q5_K_S resident ~13GB), then a Generate (fp8) or a base-independent Edit tool; watch the log + `nvidia-smi` | The log shows `image_control` unloaded (ComfyUI `/free`) BEFORE the next base loads; the meter dips toward baseline between them, never stacking the Q5_K_S base with the next product's models; leaving Image Studio / Release VRAM returns the bar to baseline | 🐧 pass on Linux (2026-12-10): a MistoLine sketch (Q5_K_S, `image_control`) through the real API, then Atelier opened and Brand Designer drew 2 logo marks on FLUX fp8 (`image_primary`) without Image Studio's page-leave wipe, so the Model Manager's switch did the unloading; then Release VRAM. The log shows "one-product-at-a-time: 'atelier_brand_designer' is switching in -- unloading 'image_studio' (image_control) first" and ComfyUI `/free` 23 ms later, before `image_primary` loaded. nvidia-smi (every 2 s): 11.80 GB during the sketch (13.18 GB at its VAE decode), down to 0.15 GB (ComfyUI's own context) within ~9 s of the switch, and the fp8 load began only after that (to 12.49 GB, 13.96 GB peak), so the two bases never shared VRAM. Release VRAM took it back to 0.15 GB within 4 s (0.00 GB once the app stopped ComfyUI). RAM peaked at 18.3 GB for a few seconds during the switch's `/free` (ComfyUI moves the weights to CPU before dropping them), then 5.5 GB. Run from a script, not the UI, so the dashboard bar itself was not watched |
| DV-097 | 2.6 | **Done-when headline:** try-on results are PLAUSIBLE on the 2×2 test matrix (2 people × 2 garments) — CatVTON-Flux on FLUX.1-Fill-dev fp8 + the CatVTON LoRA regenerates the person's clothing region so the garment is worn naturally. The sandbox proves the plumbing (mask → concat → Fill inpaint → crop) but returns a Pillow placeholder — only the GPU shows real try-on quality | On the GPU box in real mode (`set OFFLINE_AI_EXECUTION_MODE=real`, flip `COMPONENT_MODE["comfy"]` + `["tryon_mask"]`), `python scripts\test_tryon.py all --person <photo> --garment <photo>` (or the UI: upload person + garment, submit) — paste the output and open the results | Each of the 2 people × 2 garments produces a plausible dressed result: the garment's texture/shape is transferred onto the person within the masked region only, the face/background are untouched, and the fit reads naturally | 🐧 pass on Linux, machine 2 (2026-12-11), with painted masks: 2 made people × 2 made garments (seed 20261210; `test_tryon.py`): the striped top on both people and the rust-orange trousers on the man are plausible (texture and colour transferred, face, other clothes and background kept; sleeves short where the mask left the forearms out). The trousers on the woman first came back as blue jeans, on seeds 20261210 and 4242: the painted mask was narrower at the hips and left the jeans' edges in view. With a mask over the whole width of the jeans (hands included) they transfer cleanly: rust-orange trousers, the white T-shirt, face and trainers kept (KI-122, closed). 202–216 s a case from a clean baseline (sampling ~60 s) |
| DV-098 | 2.6 | **Automatic masking works on standing full/half-body photos** (the mask/densepose prep the CatVTON-Flux workflow expects): SCHP human-parsing + DensePose build the agnostic clothing mask by `cloth_type` (upper/lower/overall). The sandbox returns a geometric Pillow mask; only the GPU runs the real parsing | In real mode, `POST /api/image_studio/tryon/mask` (or click "Preview detected mask" in the UI) on a standing FULL-body and a HALF-body photo, for each category | The returned mask tightly covers the correct clothing region for the category (upper → torso, lower → legs, overall → torso+legs), aligned to the body; it is usable directly as the Fill inpaint mask and the auto try-on with it looks right | ⬜ pending |
| DV-099 | 2.6 | **The manual mask-brush fallback works** (reuses the Task 2.4 canvas): a painted mask is used directly instead of auto-detecting, and FLUX.1-Fill regenerates exactly the brushed region | In real mode, in the UI switch the mask to **Manual**, paint over the clothes on the person, upload a garment, and submit | The try-on replaces exactly the painted region with the garment; pixels outside the mask are untouched; the result is plausible (the fallback path is a real alternative to auto-masking) | 🐧 pass on Linux, machine 2 (2026-12-11): painted masks (`--masks`, `mask_source` manual) were used as given and only the painted region was regenerated. Outside the mask the result matches the photo to within the VAE round trip (mean 1.8–2.3/255, ≤ 0.07 % of pixels over 24/255): the result is not pasted back onto the photo, so not pixel-identical |
| DV-100 | 2.6 | **Peak VRAM < 16GB throughout** (the risk register's reason to prefer CatVTON over IDM-VTON on 16GB): the ~11GB FLUX.1-Fill-dev base + the small CatVTON LoRA (+ briefly the SCHP/DensePose mask models); NOT ~40GB of full IDM-VTON weights | Watch `nvidia-smi -l 1` (or the dashboard bar) while running `python scripts\test_tryon.py all` — note the mask-prep peak and the Fill-inpaint peak | Peak VRAM < 16GB for every case, matching the service's logged `est_vram_gb` (~11GB); only `image_inpaint` + the LoRA resident during the inpaint; the mask/densepose models are small and free before or coexist under 16GB; the `/tryon/mask` preview loads NO Fill base | 🐧 pass on Linux, machine 2 (2026-12-11): real peaks 12.3–14.1 GB per try-on case (`nvidia-smi` every 2 s), meter 11.0 GB with only `image_inpaint` resident; RAM 15.8–17.1 GB. The mask preview (`/tryon/mask`) not run: its recipe waits on KI-049 |
| DV-101 | 2.6 | The blind-authored `tryon.json` + `tryon_mask.json` nodes load + run on the real ComfyUI build (reconciliation, §5): the concat (`ImageConcanate`, KJNodes), the combined-mask chain (`SolidMask` / `MaskComposite` / `ImageCrop`, core), `LoraLoaderModelOnly` (`catvton-flux-lora.safetensors`), `InpaintModelConditioning`, and the CatVTON automasker (`CatVTONAutoMasker` + its `cloth_type` widget + the SCHP/DensePose filenames `exp-schp-201908301523-atr.pth`, `densepose_rcnn_R_50_FPN_s1x.pkl`). The sandbox only validates the JSON parses + filenames resolve | In real mode run a try-on + a mask preview once and read `comfyui.log` + each recipe's node validation; where a node class / widget / filename differs from the blind-authored JSON, rename it in the recipe (and any filename in `config.COMFY_AUX_MODEL_FILES` / `comfy_driver._LOADER_FILENAME_FIELDS`) and re-run. The real CatVTON-Flux ComfyUI graph may fold the concat/crop/mask into a dedicated node pair — reconcile against it | Every try-on recipe node resolves against the installed CatVTON-Flux + KJNodes + core nodes (no "unknown node type" / missing-widget); the reconciled node/widget/filenames are committed back into `workflows/{tryon,tryon_mask}.json` | 🐧 partial on Linux, machine 2 (2026-12-11): `tryon.json` resolves and runs on ComfyUI 0.47 with no node error (`ImageConcanate`, `SolidMask` / `MaskComposite` / `ImageCrop`, `LoraLoaderModelOnly` with `catvton-flux-lora.safetensors`, `InpaintModelConditioning`). `tryon_mask.json` still can't run (KI-049) |
| DV-102 | 2.6 | The **clothes-designer flow** works end to end on the GPU: the "design a garment" sub-pane generates a garment via the Generate **T2I** recipe (`POST /generate`), then feeds it into try-on in one click; switching from the designer (fp8 base) to try-on (Fill base) swaps the base cleanly (one-product-at-a-time, no stacking) | In real mode: `python scripts\test_tryon.py designer` (or the UI: open "Design a garment", enter a prompt, Design, then "Use for try-on", add a person, submit) while watching `nvidia-smi` | A garment is generated (fp8 T2I) and then worn on the person (Fill + CatVTON LoRA); the meter shows `image_primary` unload before `image_inpaint` loads (never both), peak < 16GB | 🐧 pass on Linux, machine 2 (2026-12-11): `test_tryon.py designer` — "a forest-green quilted bomber jacket" generated on fp8 (198 s, 12.2 GB on the card), then `image_primary` (14.5 GB on the meter) unloaded before `image_inpaint` (11.0 GB) loaded, never both; worn on the made man with the quilting, zip, ribbed collar and hem (short sleeves from the mask; tattoos invented on the bare forearms inside the mask); try-on peak 14.1 GB |
| DV-103 | 2.7 | FluxGym installs offline per `docs/FLUXGYM_SETUP.md`: the fluxgym + sd-scripts (sd3 branch) checkouts under `engines/fluxgym/`, its own venv built from the wheelhouse (no internet), and the four model files (fp8 base / clip_l / t5xxl_fp16 / ae) resolved — ideally hardlinked/env-pointed at the ComfyUI bundle's copies, not duplicated | On the production machine (network disconnected): follow `docs/FLUXGYM_SETUP.md` §2, then run its §2.4 smoke test (`engines\fluxgym\env\Scripts\python -m accelerate.commands.launch --help` and `... flux_train_network.py --help`) | Both `--help` invocations print usage with no import errors and no network attempt; `subject_train._loader`'s real-mode preflight (acquiring `lora_train` with `COMPONENT_MODE["fluxgym"]="real"`) reports nothing missing | ⬜ pending |
| DV-104 | 2.7 | **Done-when headline:** an end-to-end training run on the GPU machine (small epoch count) produces a `.safetensors` whose trigger token generates the subject via Task 2.8 inference | Real mode, in the UI: Person preset, 10–15 photos, auto-caption → review → train, with `OFFLINE_AI_IMAGE_STUDIO_TRAIN_PRESETS='{"person": {"network_dim": 16, "learning_rate": "8e-4", "max_train_epochs": 2, "num_repeats": 5, "resolution": 512}}'` for a short test run; when it completes, open Infer (Task 2.8), pick the LoRA, prompt with the trigger token | The run completes; the LoRA lands in `backend/products/image_studio/loras/` with its sidecar; download works; a T2I prompt containing the trigger token clearly renders the trained subject (likeness improves further with the full 16-epoch preset) | ⬜ pending |
| DV-105 | 2.7 | **Peak VRAM stays within the 16GB budget for the whole run** — the fp8 base + adafactor + `--fp8_base` + gradient checkpointing 16G profile, with the T5 pass only at the start (text-encoder outputs cached to disk) | Watch `nvidia-smi -l 5` across a real run's phases (caching latents → caching text encoder → stepping); paste min/max | No CUDA OOM; peak < 16GB during stepping; the T5 caching phase happens once up front and VRAM drops before stepping begins. If it OOMs: apply the documented 12G fallback (`--split_mode --network_args train_blocks=single`, `docs/FLUXGYM_SETUP.md` §3) and re-run | ⬜ pending |
| DV-106 | 2.7 | **Exclusive-GPU lock verified on hardware:** while training runs, EVERY other product's model load is refused with a readable 503, and release paths behave (Cancel / Release VRAM abort the subprocess; completion frees the lock) | During a live real run: submit a Text Hub chat and an Image Studio Generate (both should 503 "training in progress"); then click Release VRAM and check `nvidia-smi` + the job status | Both submits return 503 naming the training lock (no 500, no model load, no OOM); Release VRAM kills the trainer process within ~10s, the job shows `cancelled`, VRAM returns to baseline, and a subsequent chat loads the VLM normally | ⬜ pending |
| DV-107 | 2.7 | The blind-authored kohya invocation + stdout parsing reconcile against the REAL pinned FluxGym/sd-scripts: every flag in `subject_train.build_train_command()` is accepted, and the `steps:`/`epoch`/`avr_loss` regexes match the real tqdm output so the UI progress bar + loss curve advance | Start a real run; read `training_runs/<job-id>/train_command.txt` + `train.log`, and watch the trainer pane | The trainer starts without an unrecognized-argument error; the pane's progress %, epoch/step counters, and loss curve visibly track `train.log`; any renamed flag/output format is fixed in `build_train_command()` / `parse_progress_line()` and committed back | ⬜ pending |
| DV-108 | 2.7 | VLM auto-captioning quality on real photos: captions are accurate one-liners (trigger token first), the memory guard downscales each photo and keeps captioning ≤ the VLM budget | Real mode: upload 10+ real photos, click Auto-caption; watch the VRAM meter and read the caption table | Captions describe pose/clothing/setting usably (light edits at most); every caption starts with the trigger token; VRAM stays at the VLM's ~6GB footprint (one image per prompt, downscaled to 1024px) | ⬜ pending |
| DV-109 | 2.7 | The dev-machine alternate path: a LoRA trained externally (FluxGym UI on the dev machine) imports by file-drop into the shared store and works end to end | Follow `docs/FLUXGYM_SETUP.md` §4 on the dev machine; copy the `.safetensors` (+ optional sidecar) into `backend/products/image_studio/loras/`; open the Infer pane | The imported LoRA lists in the picker (with the sidecar's trigger pre-filled when present), downloads, and generates its subject via Task 2.8 | ⬜ pending |
| DV-110 | 2.7 | An overnight run SURVIVES leaving the page and re-attaches: session wipe kills neither the subprocess nor the pollable job, and the idle sweeper never unloads the training row | Start a real run; close the Image Studio tab (wipe fires), wait >10 min, reopen the page | The trainer subprocess kept running the whole time (`train.log` kept growing); reopening the Custom Subject pane auto-re-attaches (progress + loss curve resume); the Model Manager still shows `lora_train` held by `image_studio_training` | ⬜ pending |
| DV-111 | 2.8 | **Done-when headline:** a LoRA from Task 2.7 (or any downloaded Flux LoRA) generates its subject on real hardware -- the trigger token in the prompt visibly steers the fp8 base toward the trained likeness/object. The sandbox proves the plumbing (LoRA resolution, recipe injection, upload validation) but returns a Pillow placeholder -- only the GPU shows real LoRA-conditioned output | On the GPU box in real mode (`set OFFLINE_AI_EXECUTION_MODE=real`), open Custom Subject -> Infer, pick a Task-2.7 trained LoRA (or one imported per `docs/FLUXGYM_SETUP.md` §4), prompt with its trigger word, submit; or `python scripts\test_subject_infer.py lora --lora-id <id>` | The rendered image clearly resembles the trained subject/object; the SAME prompt with `lora_id` omitted renders a generic/unrelated image by comparison | 🐧 partial on Linux, machine 2 (2026-12-11), with Storyforge style LoRAs (the owner's choice; no subject LoRA yet): same prompt and seed with and without the LoRA. The cinematic LoRA (uploaded, trigger "flmft photo style", 1.0) visibly steers the render (a lit bridge instead of a neon street, cooler, flatter, film-like grading); the anime LoRA (no trigger, plain prompt) leaves a photoreal fox — it needs its style words, which Storyforge adds; the store's `interior_style` (trigger "interior", 0.8) changes the room but shows no style of its own. A trained subject's likeness is still owed The two uploaded Storyforge LoRAs (`cinematic-storyforge-sty`, `anime-storyforge-style-l`) were deleted on 2026-12-12 with Storyforge Studio, so the next run needs a subject LoRA from Task 2.7 or another upload. |
| DV-112 | 2.8 | The strength slider's measured perceptual effect on a REAL render: low strength (~0.1-0.3) barely nudges the output toward the subject, high strength (~1.2-1.5) dominates it (and may over-saturate/distort at the top of the range) | In real mode, generate the SAME prompt+seed at strength 0.2, 0.8, and 1.4 (`python scripts\test_subject_infer.py strengths --lora-id <id>` runs all three) | The three renders visibly differ in how strongly the subject's likeness comes through, tracking the slider | 🐧 pass on Linux, machine 2 (2026-12-11): the cinematic LoRA at 0.2 / 0.8 / 1.4 on one prompt and seed: 0.2 is almost the plain render, 0.8 takes the LoRA's composition and grading, 1.4 is darker and more graded still — the effect tracks the slider. With the anime LoRA and no style words the change is small (pose, softer at 1.4) |
| DV-113 | 2.8 | Peak VRAM stays within budget with the LoRA attached -- no separate Model-Manager row (config.py §15g): the meter should show ONLY the ~11GB fp8 footprint (+ the LoRA's small tensor overhead), matching Generate's own footprint | Watch `nvidia-smi -l 1` (or the dashboard bar) while running an Infer submit with a LoRA selected; compare against a plain Generate T2I run at the same resolution | Peak VRAM for the LoRA'd render is within a fraction of a GB of the plain T2I run's peak (both < 16GB); `loaded_models` shows only `image_primary` | 🐧 pass on Linux, machine 2 (2026-12-11): plain fp8 T2I 1024² peaked at 14.66 GB (cold), the LoRA renders at 12.55–14.31 GB (`nvidia-smi` every 2 s); `loaded_models` only `image_primary` (meter 14.5 GB). Warm renders 69 s, cold 179–186 s |
| DV-114 | 2.8 | The `extra_model_paths.yaml` mapping (`docs/FLUXGYM_SETUP.md` §5) actually resolves `<lora-id>.safetensors` from the shared store for ComfyUI's real `LoraLoaderModelOnly` node -- the blind-authored bridge between the app's LoRA store and the ComfyUI portable's own model search path | On the production machine, point `engines/comfyui/ComfyUI/extra_model_paths.yaml` at the store per the doc, drop/train a LoRA, run an Infer submit | ComfyUI resolves the filename with no "model not found" node error; the LoRA visibly applies (see DV-111) | 🐧 pass on Linux, machine 2 (2026-12-11): uploaded LoRAs (`cinematic-storyforge-sty`, `anime-storyforge-style-l`) and the store's `interior_style` resolved from the app's store through `extra_model_paths.yaml` (`offline_ai: loras:`) for `LoraLoaderModelOnly`, no "model not found", and they change the render (DV-111) |
| DV-115 | 2.8 | The upload slot accepts a REAL downloaded Flux LoRA (a community Flux dreambooth/style LoRA, not just this project's own trainer output) and it generates correctly end to end -- the sandbox only proves the header-sniff logic + store-write plumbing against the mock trainer's own minimal file shape | In real mode, download any Flux.1-dev LoRA `.safetensors` from a public source, upload it via the Infer pane's upload slot, then generate with its documented trigger word | The upload is accepted (no false-positive rejection of a real-world file's header/metadata shape) and the render shows the LoRA's effect | 🐧 pass on Linux, machine 2 (2026-12-11): two real community Flux LoRAs through the upload slot: the cinematic LoRA (344 MB, stored in 1.3 s as `cinematic-storyforge-sty`, the id slugged from the label) and the anime LoRA (45 MB), both accepted and both used to render; the cinematic one visibly changes the render. The slot caps a file at 512 MB: the 613 MB pixar_3d and vector LoRAs get a clean 413 and nothing is stored (checked in mock mode) |
| DV-116 | 2.8 | Switching between Custom-Subject Infer and Image Studio's other modes (Generate, Edit, Try-On, Custom-Subject captioning) swaps REAL engines/models cleanly (one-product-at-a-time), never stacking a warm VLM or a Q5_K_S base under the fp8 base Infer needs | In real mode: caption a few images (loads the VLM), then submit an Infer render; watch the log + `nvidia-smi` side by side | The log shows the VLM unloaded BEFORE the fp8 base loads; the meter dips toward baseline between them, never stacking; the same holds swapping from/to Edit's Q5_K_S or Fill bases | 🐧 partial on Linux, machine 2 (2026-12-11): `test_subject_infer.py switch` with the real VLM: three made photos captioned in 13 s (the VLM at 7.4 GB on `nvidia-smi`, 6.05 on the meter), then an Infer render with the uploaded cinematic LoRA: the log shows `unloading 'image_studio' (vlm)` → `llama-server stopped gracefully` → `loading 'image_primary'`, and the card fell to 0.15 GB before the fp8 base loaded (peak 12.3 GB after, only `image_primary`; 195 s cold). The render is right (a woman in a red raincoat on a wet street at night, the LoRA's lit bridge). Left: Infer to and from Edit's Fill or Q5_K_S base in one app session (the scripts start each run from a clean baseline). The same unload-first swap between `image_primary` and the Fill base did run in try-on's designer case, never both resident |
| DV-117 | 2.9 | **Done-when headline:** face swaps look CLEAN on frontal photos -- ReActor (InSwapper `inswapper_128.onnx` + InsightFace) swaps the source face onto the target photo with correct identity, skin-tone match, and no obvious seams/artefacts. The sandbox proves the plumbing (decode, base-independent acquire, recipe injection, job poll) but returns a Pillow placeholder -- only the GPU shows a real swapped face | On the GPU box in real mode (`set OFFLINE_AI_EXECUTION_MODE=real`), open Image Studio -> Face Swap -> Swap, upload a source face + a target photo (both frontal), submit | The result photo shows the target image with the SOURCE person's face convincingly swapped in on a frontal shot; the swapped face reads as the source identity with a clean blend | 🐧 pass on Linux, machine 2 (2026-12-11), made faces only: a frontal source (auburn hair, freckles) onto a made café portrait: the swapped face takes the source's shape (narrower jaw, her eyes, light freckles) and keeps the target's hair, smile, pose and light; skin tone matched, no seam; only the face box changed (0.9 % of pixels over 24/255). 27 s with restore, 8 s without |
| DV-118 | 2.9 | **Face swap runs with the Flux base UNLOADED** (base-independent -- Task-2.9 "Done when"): acquiring `image_faceswap` loads only ReActor + InsightFace (~1.5-2GB), NEVER the ~11GB Flux base, even coming straight from a Generate/Edit that had a Flux base warm. The sandbox proves the Model-Manager bookkeeping (`_loaded_models() == ['image_faceswap']`); real gigabytes need the card | In real mode: run a Generate T2I (loads the fp8 base), then submit a face swap; watch the server log + `nvidia-smi` side by side | The log shows the fp8 base unloaded BEFORE the swap runs; `nvidia-smi` shows VRAM drop to ~baseline then rise only to the small ReActor/InsightFace footprint (no 11GB Flux base under a face swap); peak < 16GB | 🐧 pass on Linux, machine 2 (2026-12-11): a Generate T2I first (fp8, 165 s), then the swap: the log shows `unload_product` (image_primary) and ComfyUI `/free` before `image_faceswap` loads; `nvidia-smi` 12.4 GB → 0.37 GB before the swap, which peaked at 0.7–1.3 GB |
| DV-119 | 2.9 | The optional GFPGAN restore pass (`ReActorRestoreFace`) measurably improves the swapped face on a real render (sharper, fewer swap artefacts) with `restore=true`, and is genuinely skipped/inert at `restore=false` (the sandbox only proves the `visibility` 0/1 injection) | In real mode, swap the same source+target once with restore on and once with restore off; compare the swapped face region | With restore ON the swapped face is visibly cleaner/sharper (GFPGAN applied); with restore OFF the raw ReActor swap comes through unrestored -- the toggle has a real perceptual effect | 🐧 pass on Linux, machine 2 (2026-12-11): the same swap with restore on is sharp (GFPGAN); with restore off it is visibly softer (the 128 px swapper's blur) — the toggle has a real effect |
| DV-120 | 2.9 | **Done-when headline:** child-face produces a PLAUSIBLE blended child image -- PuLID-Flux on Flux GGUF Q5_K_S blends the two parents' face embeddings (two chained `ApplyPulidFlux` passes) into a coherent child face that reads as a mix of both parents. The sandbox proves the plumbing (Q5_K_S acquire, two-parent PuLID recipe, age prompt, novelty meta) but returns a placeholder -- only the GPU shows a real blended child | On the GPU box in real mode, open Image Studio -> Face Swap -> Child-Face, upload two parent photos, set an age, submit | The rendered child face is a plausible, photorealistic blend of the two parents (recognisably drawing features from BOTH), at roughly the chosen age -- clearly the "For fun" novelty the pane labels it | ➖ retired (2026-12-12: child-face removed). Before removal: 🐧 partial on Linux, machine 2 (2026-12-11): `test_faceswap.py childface`, two made parents (a red-haired woman, a dark-skinned man), seed 20261210, after the KI-118/KI-119 patch. The child reads as a photoreal blend of both: a skin tone between theirs, dark wavy hair between his curls and her waves, his brown eyes, her face shape; the job carries the "For fun -- not a prediction." novelty label. Not "roughly the chosen age": see DV-121 (KI-123) |
| DV-121 | 2.9 | The age slider (0-17) actually conditions the apparent age of the guessed child on a real render (the sandbox proves the age -> prompt-phrase mapping, e.g. 6 -> "a 6-year-old young child"; only the real model shows the age steering the image) | In real mode, generate the SAME two parents at age ~2, ~8, and ~15 | The three renders show visibly different apparent ages (toddler vs young child vs teenager) tracking the slider, while both parents' blended likeness persists | ➖ retired (2026-12-12: child-face removed). Before removal: 🐧 partial on Linux, machine 2 (2026-12-11): the same two made parents at ages 2, 8 and 15 (seed 20261210). The blended likeness persists across all three, but **the age barely steers**: age 2 came out about 10–12 years old, and 8 and 15 came out as almost the same young teenager (KI-123: two PuLID passes at weight 0.9 hold the adults' faces over the age words). Lower weights (0.6, 0.4; a measurement-only sheet) give a rounder, slightly younger face, but ages 2 and 8 still come out the same; no default changed |
| DV-122 | 2.9 | **Peak VRAM < 16GB** for the child-face blend: the Q5_K_S base (~8.3GB) + the PuLID stack (PuLID-Flux + EVA-CLIP + InsightFace AntelopeV2) stays within budget, and the Q5_K_S -> Q4_K_M OOM fallback fires cleanly if it doesn't (the sandbox logs the ~13.5GB ESTIMATE + exercises the forced fallback; real gigabytes need the card) | Watch `nvidia-smi -l 1` while a child-face render runs in real mode; if it OOMs, confirm the log shows the `Q5_K_S OOM -- retrying on Q4_K_M` downgrade and the retry completing | Peak VRAM < 16GB throughout (base + PuLID stack); no unrecovered CUDA OOM -- either the Q5_K_S run fits, or the documented Q4_K_M fallback catches it and completes; `loaded_models` shows only `image_control` | ➖ retired (2026-12-12: child-face removed). Before removal: 🐧 pass on Linux, machine 2 (2026-12-11): three child-face renders on Q5_K_S + the PuLID stack, peak 10.8 GB on `nvidia-smi` (the app estimates 13.5 GB), RAM 9.7 GB; no OOM, so the Q4_K_M fallback didn't fire; `loaded_models` showed only `image_control`. 272 s for the first (cold), then 170 s each |
| DV-123 | 2.9 | The blind-authored `faceswap.json` + `childface.json` nodes load + run on the real ComfyUI build (reconciliation, §5): ReActor's `ReActorFaceSwap` (`swap_model`/`facedetection`/`face_restore_model` widgets) and the PuLID-Flux node set (`PulidFluxModelLoader` `pulid_file`, `PulidFluxEvaClipLoader`, `PulidFluxInsightFaceLoader` `provider`, `ApplyPulidFlux` `weight`/`start_at`/`end_at`) resolve against the installed custom nodes, with InsightFace AntelopeV2 + EVA-CLIP present in their model dirs | In real mode run one face swap and one child-face; if a node/class/widget name or a model path mismatches the installed ComfyUI-ReActor / ComfyUI-PuLID-Flux, reconcile the JSON + `docs/COMFYUI_CUSTOM_NODES.md` and re-run | Both recipes submit with no `node_errors`; the ReActor swap + the two-parent PuLID blend execute end to end; any class/widget/filename drift from the blind-authored values is corrected and noted here | 🐧 pass on Linux, machine 2 (2026-12-11): `faceswap.json` ran end to end with no `node_errors` (DV-117…119). `childface.json` submitted with no `node_errors`, but every run failed in `KSampler` until the pack was patched for ComfyUI 0.47 (KI-118), and PuLID's face helper fetched three facexlib models from GitHub (KI-119); both fixed by `scripts/patches/ComfyUI-PuLID-Flux-comfy047.patch` (plus a downloader entry for `parsing_bisenet.pth`), after which the two-parent blend ran end to end at three ages with no download in ComfyUI's log. EVA02-CLIP and AntelopeV2 loaded from disk (KI-071). The JSON's class and widget names needed no change. 2026-12-12: child-face, `childface.json` and the PuLID patch were removed; the face-swap half of this row still stands |
| DV-124 | 2.10 | **Done-when headline:** `scripts\verify_phase2.py` passes all 20 checks in REAL mode on the production machine with the network physically disconnected -- the single-command Phase-2 acceptance gate (mirrors DV-036 for Phase 0, DV-067 for Phase 1) | `set OFFLINE_AI_EXECUTION_MODE=real` (ComfyUI + the Flux fp8/GGUF weights installed per Phase 8), network cable out, then `python scripts\verify_phase2.py` | Prints `PHASE 2 OFFLINE VERIFY: PASS (20/20 checks passed)` and exits 0; every P2-03..P2-15 mode row shows the §4.2b-prescribed Model-Manager key(s) and base, now with REAL rendered images instead of Pillow placeholders | 🐧 partial on Linux, machine 3 (2026-12-15): `PHASE 2 OFFLINE VERIFY: PASS (20/20 checks passed)`, exit 0, with `OFFLINE_AI_COMPONENT_MODES=comfy=real,structure=real,vlm=real` (Phase 2 uses `comfy` and `vlm`), the offline switches set and `--face-source`/`--face-target` synthetic faces; 33 min, peak 15.17 GB VRAM (card, `measure.sh`), 22.1 GB RAM. Every mode row showed its prescribed key(s) and base. The network was connected (not cut), and the inputs other than the faces and the store LoRA are the script's drawn stand-ins, so those pictures show the wiring, not quality (`BRINGUP_LOG.md` 2026-12-15, KI-148). Its first run found KI-159 (fixed). The production machine's cable-out run is still owed |
| DV-125 | 2.10 | The network is physically disconnected for the ENTIRE Phase-2 walkthrough (mirrors DV-037 for Phase 0, DV-068 for Phase 1) -- every one of the thirteen Flux/ComfyUI modes plus Custom-Subject inference must complete with zero outbound network access | Pull the Ethernet cable / disable Wi-Fi before `scripts\verify_phase2.py` and before working through `docs\VERIFY_PHASE2.md` §2-§10 by hand; watch for any DNS/connection attempt in a packet monitor if available | Every mode completes; no outbound connection attempt is observed; `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` hold throughout (P2-01) | ⬜ pending |
| DV-126 | 2.10 | **The committed VRAM table** (`docs\VERIFY_PHASE2.md` §11): real per-mode peak VRAM (nvidia-smi), for all fourteen rows, replacing the sandbox `MODEL_TABLE` estimates -- the task's own "Done when": "the VRAM table is committed into the doc" | Watch `nvidia-smi -l 1` (or the dashboard VRAM bar) while running each of the fourteen modes once (T2I, img2img, reference, inpaint, outpaint, bg removal, bg replace, upscale, face restore, sketch, style transfer [incl. the sequential-pass case], try-on, subject infer, face swap); record each mode's peak | Every mode's REAL peak VRAM < 16GB and reasonably close to its logged/estimated figure (`est_vram_gb` / `est_peak_vram_gb` in the job's `meta`); the "Real peak VRAM (Phase 8)" column in `docs\VERIFY_PHASE2.md` §11 is filled in for all fourteen rows and committed | ⬜ pending |
| DV-127 | 2.10 | Every remaining hand-eyeball item in `docs\VERIFY_PHASE2.md`'s manual checklist (§2-§10) -- mode-switcher lazy-load, mask-brush painting, the sequential-pass style transfer, the try-on before/after, base-independent VRAM dips -- ticked on the production machine | Work through `docs\VERIFY_PHASE2.md` §2-§10 in the UI with the network out, ticking each box as observed | All boxes ticked; any mismatch between what the UI shows and what P2-03..P2-20 asserted is investigated and fixed before tagging `phase-2-complete` | ⬜ pending |
| DV-128 | 2.10 | Image Studio -> Text Hub product switch (Task 2.10's own checklist item) re-confirmed with BOTH REAL engines resident -- not just the Model-Manager's bookkeeping (already proven generically by DV-004 in Phase 0, before Image Studio/the real VLM both existed with real weights) | In real mode: run a Generate T2I (loads the real ~11GB fp8 checkpoint into ComfyUI), then send a Text Hub chat message; watch `nvidia-smi` and the server log side by side | The log shows `image_studio` (ComfyUI) unloaded -- ComfyUI's free-memory API called, VRAM drops -- BEFORE `llama-server` starts for the VLM; the meter never shows both the ~11GB Flux checkpoint and the ~6GB VLM resident at once | ⬜ pending |
| DV-129 | 3.1 | Virtual Staging structure extraction produces a CLEAN LINE MAP -- straight architectural lines (walls, windows, door frames) -- from a typical interior photo on the REAL controlnet_aux MLSD (and the lineart alternative) preprocessor via `structure_lines.json`. The sandbox only proves the plumbing with a Pillow edge-detect proxy | On the GPU box in real mode (`set OFFLINE_AI_EXECUTION_MODE=real`, flip `COMPONENT_MODE["structure"]="real"`): `python scripts\staging_structure_demo.py --out maps` then open `maps\*_line.png`; repeat with `line_preprocessor=lineart` in the UI | Each line map traces the room's real straight architectural lines (not the sandbox edge proxy) -- MLSD gives crisp straight lines, lineart a softer trace -- clean enough to lock geometry when overlaid on a staged output (the Task-3.2 fidelity check) | 🐧 pass on Linux, machine 2 (2026-12-11), on the real controlnet_aux preprocessors (`structure=real`), three made photos at 1024×768. **M-LSD** (`structure_lines.json`, the default; empty living room, house): straight architectural lines only — the ceiling line, wall corners, window frame and sill, door and its panels, skirting, the roofline, windows and door of the house; it also draws the edges of the sunlight patch on the wall as lines. **lineart** (`line_preprocessor=lineart`, the same photos plus a furnished bedroom): a denser drawing that keeps every architectural edge and adds texture (floorboards, the bedspread, siding, tree branches). Neither is the sandbox's edge proxy |
| DV-130 | 3.1 | Structure extraction produces a PLAUSIBLE DEPTH MAP (near/far ordering, honest floor/wall planes) from a typical interior photo on the REAL Depth-Anything-V2 preprocessor via `structure_depth.json`. The sandbox only proves the plumbing with a luminance/gradient proxy | Same real-mode run as DV-129; open `maps\*_depth.png` | Each depth map reads as real monocular depth (near surfaces brighter, far darker, planar floor/walls), usable for ControlNet Union Pro 2.0's depth mode in Task 3.2 -- not the sandbox gradient proxy | 🐧 pass on Linux, machine 2 (2026-12-11), Depth-Anything-V2 (`structure_depth.json`) on the same photos: near surfaces bright, far dark, planar floor and walls — the empty room's far wall darkest with the side walls and floor brightening toward the camera; the bedroom's bed brightest; the house mid-grey against a black sky with the lawn bright in front. Usable as Union's depth map (every furnish and restyle today ran on these maps) |
| DV-131 | 3.1 | The blind-authored structure recipe nodes resolve on the real ComfyUI build with `comfyui_controlnet_aux` installed: the `AIO_Preprocessor` class + the preprocessor strings (`MLSDPreprocessor`, `LineArtPreprocessor`, `DepthAnythingV2Preprocessor`) AND the preprocessor WEIGHTS (`config.IMAGE_STUDIO_STRUCTURE_PREPROCESSOR_MODELS`: `mlsd_large_512_fp32.pth`, `depth_anything_v2_vitl.pth`, `sk_model*.pth`) are present OFFLINE in the controlnet_aux model cache (these are loaded by string, not a loader widget, so the driver never validated them) | With ComfyUI + `comfyui_controlnet_aux` installed and the network cable OUT, run each structure recipe once (the DV-129 demo) and read `engines\comfyui\comfyui.log` | No unknown-node / unknown-preprocessor error and NO download attempt; where a real class/preprocessor name differs, reconcile it in `structure_{lines,depth}.json` + `config.IMAGE_STUDIO_STRUCTURE_*` (shared with the Task-2.5 sketch/style preprocessor names -- reconcile once) | 🐧 partial on Linux, machine 2 (2026-12-11): the recipes as built (`M-LSDPreprocessor`, `LineArtPreprocessor`, `DepthAnythingV2Preprocessor`) resolve on ComfyUI 0.47 with `comfyui_controlnet_aux`; each recipe ran (M-LSD and depth in every staging job, lineart in three) with no unknown-node or unknown-preprocessor error and no download attempt in `comfyui.log`; the weights load from the pack's `ckpts/` (`mlsd_large_512_fp32.pth`, `Depth-Anything-V2-Large/depth_anything_v2_vitl.pth`, `sk_model.pth`/`sk_model2.pth`), ComfyUI running with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`. The network cable wasn't pulled on machine 2: the cable-out half is owed |
| DV-132 | 3.1 | Structure extraction is BASE-INDEPENDENT on real hardware -- extracting a room's maps loads ONLY the small controlnet_aux preprocessors (~1-1.5GB), NEVER the ~8GB Flux control base -- and the per-upload cache truly skips a second run | In real mode, from a cold Model Manager (or after Release VRAM), POST `/api/image_studio/staging/structure`, watch `nvidia-smi` / the VRAM bar + the server log; then POST the SAME photo again | Peak VRAM stays ~1-2GB (`image_structure` only); the log shows `image_structure` acquired and NO `image_control`/Flux load; the second POST logs `staging structure: CACHE HIT ... SKIPPING preprocessing` and loads/renders nothing | 🐧 pass on Linux, machine 2 (2026-12-11): from an empty Model Manager, each extraction acquired only `image_structure` (est 1.5 GB) and nothing else (`loaded=['image_structure']` after each; no `image_control`/Flux load), 5.3–8.0 s per photo; a 0.2 s `nvidia-smi` trace peaked at **2.29 GB** (the 2 s sampler missed it). The same photo POSTed again returned `from_cache=True` in 0.1 s with no preprocessing (three photos), and every staging refine today logged `staging structure: CACHE HIT ... SKIPPING preprocessing` |
| DV-133 | 3.2 | **The #1 quality bar -- GEOMETRY DOES NOT DRIFT.** On the 6-photo matrix, staged outputs keep walls/windows/doors PUT: overlay each photo's line map on its staged result and the architectural lines still line up. The sandbox only proves the plumbing (labelled placeholder renders) | On the GPU box in real mode (`set OFFLINE_AI_EXECUTION_MODE=real`): `python scripts\staging_demo.py --out staged`, then in an image editor overlay `staged\*_line.png` at ~50% opacity on the matching `staged\*_after.png` | Walls, window frames and door frames in the staged render sit ON the line-map edges (no warped/extra/moved openings); MistoLine + Union depth held the geometry -- the design's risk #1 is mitigated. Tune the fidelity default / `IMAGE_STUDIO_STAGING_*_CONTROL_STRENGTH` up if any drift | 🐧 partial on Linux (2026-12-11): the geometry holds on every interior job through the app with the Fill band recipe (KI-109; `test_staging.py`, comfy, structure and VLM real, modern, 1024×768). The jobs: furnish on three empty rooms (living, bedroom, dining) × two seeds, restyle on two furnished rooms, and furnish with a reference and with the LoRA. Over each result, the walls, ceiling line, windows, doors, closet, arch and mouldings sit on the photo's M-LSD lines. Above the band's top the output is the photo itself, after a VAE round trip. Line recall in the top 60 % of the frame is 0.41–0.86 against the photos' own 0.44–0.92, a drop of 0.01–0.08 (furniture hides some low lines). No opening moved or warped. Two changes are inside the band: a window sill made deeper (living s20261210) and, on bedroom s4242, the headboard standing in front of the closet's lower half. Exterior (2026-12-10, one house, DV-140): roofline, chimney, windows, shutters, door and garage on the lines. Owed: a second style per room, and the second exterior through the app. Earlier (2026-12-10) the old recipe hardly changed the room, so it said little about drift Machine 2 (2026-12-11): all ten presets on one empty living room (seed 20261210, DV-134) keep the window, door, walls and ceiling line; inside the band every result turns the photo's white window sill into a dark wood ledge, and most add a radiator under it that isn't in the photo. |
| DV-134 | 3.2 | Staged FURNITURE is coherent and STYLE-FAITHFUL across the presets: furnish an empty room in each style (modern/scandinavian/farmhouse/luxury/minimalist/...) and the result reads as a plausibly-furnished room in that style; restyle swaps the look while keeping the layout | Real mode: for one empty room run `POST /api/image_studio/staging/furnish` with each style preset; for one furnished room run `/restyle` at a few `creativity` values; eyeball the results | Furniture is coherent (not melted/duplicated), the style is recognisable per preset, and restyle keeps the room's layout while changing the look; adjust the preset prompt fragments / the creativity denoise bands (`IMAGE_STUDIO_STAGING_MODE_SAMPLER`) if a style is weak | 🐧 partial on Linux, machine 2 (2026-12-11): all ten presets on the same empty living room and seed (20261210) in one warm session (`test_staging.py furnish --refine 9 --refine-same-seed --refine-styles ...`), Fill band recipe (KI-109). Every result is a coherent furnished room on the photo's own floor, nothing melted or duplicated. Five of the nine other presets read as their style: industrial (a brick wall, a stove, a metal coffee table), mid-century (walnut, tapered legs), coastal (a rattan chair, a pale-grey sofa), bohemian (plants, rattan, a pouf) and minimalist (sparse). Scandinavian, farmhouse, luxury and traditional come out as the modern room with small touches (a wooden chair; a marble-look table), the same beige sofa: each prompt carries its style words but also the default "a warm neutral palette", and the room's own light dominates. Restyle across presets not re-run here Owner's decision 2026-12-11: a sheet of the weak presets with palette "No preference" (stronger words if still weak), then the owner picks (`OWNER_DECISIONS.md` item 4). Sheets on machine 2, 2026-12-12 (BRINGUP_LOG "the owner's comparison sheets"): with palette "No preference" the four still come out as the modern room (`DV-134_palette_none.png`); with stronger preset words naming the furniture, rugs and lamps, each reads as its style (`DV-134_strong_words.png`; farmhouse's iron floor lamp came out as a twisted sculpture). The owner chose both the same day: the default palette is now "No preference" and the four presets carry the stronger words (farmhouse without the floor lamp). Confirmed through the app on machine 2: a farmhouse furnish with the new defaults (empty living room, seed 20261210, 235 s, 11.14 GB) draws the white slipcovered sofa, the reclaimed-wood table and the baskets, with no palette words in the prompt and no lamp sculpture. The furnish half now reads as its style for all ten presets; restyle across the presets is still to run. |
| DV-135 | 3.2 | The blind-authored staging recipe nodes resolve on the real ComfyUI build: MistoLine (`ControlNetLoader` `mistoline_flux.dev_v1.safetensors` + core `ControlNetApplyAdvanced`), ControlNet Union Pro 2.0 (`SetUnionControlNetType` `type="depth"`), the XLabs `ApplyFluxIPAdapter` (`flux-ip-adapter.safetensors` + `clip_vision_l.safetensors`), and the `Style LoRA` `LoraLoaderModelOnly` splice all load their models offline via `furnish/restyle/exterior[.json / _lora.json]` + `staging_ref.json` | With ComfyUI + the MistoControlNet / x-flux-comfyui / GGUF nodes installed and the network OUT, run `scripts\staging_demo.py` once and read `engines\comfyui\comfyui.log` | No unknown-node / unknown-widget error and NO download attempt; where a real class/widget/`type` string differs, reconcile it in the staging recipe JSONs + `config.IMAGE_STUDIO_STAGING_*` (the Union `depth` type + IP-Adapter node names are shared with Task 2.5 -- reconcile once) | 🐧 pass on Linux (2026-12-10): every staging recipe named here ran on the real ComfyUI 0.47 through `scripts/test_staging.py` (the brief's `staging_demo.py` is the mock-mode demo). `furnish.json`, `restyle.json` and `staging_ref.json` in five jobs (DV-136/137): MistoLine (`mistoline_flux.dev_v1.safetensors`) loads through core `ControlNetLoader` + `ControlNetApplyAdvanced` (KI-070), Union Pro 2.0 through `SetUnionControlNetType type="depth"`, and the XLabs `ApplyFluxIPAdapter` with `flux-ip-adapter.safetensors` + `clip_vision_l.safetensors`; the structure recipes (`structure_lines.json`, `structure_depth.json`) ran too. Then `exterior.json` and the three `_lora` recipes, one job each (a made house photo and the made empty room, 1024×768, seed 20261210): the app submitted 19 / 20 nodes for exterior, 17 / 18 for furnish and 19 / 20 for restyle, the extra node being `LoraLoaderModelOnly` with `interior_style.safetensors` at 0.8, read from the shared store through ComfyUI's extra `loras` search path; ComfyUI skipped only the LoRA's 216 CLIP keys (`lora_te1_*`, expected for a model-only loader). No unknown-node or unknown-widget error and no download attempt in `comfyui.log` (`HF_HUB_OFFLINE=1`; only the usual `clip missing: ['text_projection.weight']` warning). The network was not physically out: this pod refuses `unshare -n` (`Operation not permitted`), so the offline proof is the log. No recipe or config string needed reconciling |
| DV-136 | 3.2 | **Peak VRAM < 16GB with the SEQUENTIAL-PASS path confirmed at 1024px.** The geometry pass (base + MistoLine + Union depth) and the optional IP-Adapter reference pass never co-reside; measured peak stays under 16GB where the STACKED alternative (both CNs + IP-Adapter) would bust it | Real mode at 1024px: run `/restyle` WITH a `reference` image, watch `nvidia-smi -l 1` + the server log across both passes | Geometry pass peaks ~13-15.5GB, then VRAM DROPS (the `free_memory between staging passes` log line) before the IP-Adapter pass peaks ~12-13GB -- both < 16GB; the log's `est_peak_vram_gb` vs `est_stacked_vram_gb` bracket the measured figures. Fill the real peaks into `docs\VERIFY_PHASE3.md` and tune the `IMAGE_STUDIO_CN_*_VRAM_GB` estimates if they diverge | 🐧 pass on Linux (2026-12-10): `test_staging.py restyle` WITH a reference at 1024×768 (the 1024 working long edge; real maps; ComfyUI with `--highvram`, models kept resident; no hold; seed 20261210): the geometry pass (Q5_K_S 8,027 MB + Union 2,042 MB + MistoLine 2,661 MB, all loaded completely) peaked at **14.52 GB**; the `/free` between the passes (the driver's `ComfyUI /free called` line and `meta.freed_between_passes == true`; the row's `free_memory between staging passes` line is only logged when the free fails) dropped VRAM to 0.16 GB within 2 s; the IP-Adapter pass (Q5_K_S + adapter, 8,940 MB) peaked at **10.11 GB**. Both < 16 GB and never co-resident; the job's `est_peak_vram_gb` 15.5 and `est_stacked_vram_gb` 17.1 sit above the measured 14.52 GB. The same two passes on `/furnish` with a reference measured 14.52 / 11.23–12.76 GB (DV-137 runs A and D). Structure extraction peaked at 2.09–2.29 GB. The IP-pass estimate (12.1 GB) is close; the Q4_K_M ones are low (DV-137). Peaks filled into `docs/VERIFY_PHASE3.md`; estimates not changed (owner's call). Peak RAM 9.4 GB; 818 s from a cold start, ~6.4 min of it pass 2 (KI-104). **Since 2026-12-11 there are no sequential passes** (KI-109, KI-111): furnish and restyle run one Fill band pass (est 13.5 GB), measured at **11.16–11.29 GB** through the app (11.52 GB with the LoRA). That figure includes the VLM step, which stops before FLUX loads. Exterior keeps its one geometry pass (14.49–15.04 GB, DV-135) |
| DV-137 | 3.2 | The Q5_K_S -> Q4_K_M OOM fallback recovers on a REAL CUDA OOM (not the simulated sandbox one): if the geometry pass OOMs at 1024px the service frees ComfyUI's VRAM and retries on Q4_K_M, and in a 2-pass run pass 2 then stays on Q4_K_M | Real mode: push the resolution / a heavier control combo until the geometry pass OOMs (or temporarily shrink VRAM headroom), then re-run; read the log | The log shows `staging ...: Q5_K_S OOM ... retrying on Q4_K_M`, the render completes on Q4_K_M (~11.9GB), and the job `meta.base == "Q4_K_M"` with both passes on Q4_K_M -- no crash | 🐧 pass on Linux (2026-12-10): forced with `OFFLINE_AI_COMFY_EXTRA_ARGS=--highvram` plus a second process holding 2.0 GiB of VRAM (2,134 MiB with its CUDA context), on a furnish with a style reference (so two passes) through the real `POST /api/image_studio/staging/furnish` (`scripts/test_staging.py furnish --expect-q4km`, a made empty-room photo at 1024×768, the 1024 working long edge, seed 20261210). The geometry pass loaded Q5_K_S (8,027 MB) with Union depth (2,042 MB) and MistoLine (2,661 MB) completely, then ran out of memory at the first KSampler step after 215 s (`torch.OutOfMemoryError`: 13.21 GiB allocated, 54 MiB requested). The service logged `staging staging_furnish: Q5_K_S OOM (...) -- freeing ComfyUI VRAM and retrying on Q4_K_M (flux1-dev-Q4_K_M.gguf)`, called `/free` 35 ms later and resubmitted the recipe with only `unet_name` swapped: Q4_K_M (6,647 MB) and both ControlNets loaded completely, 3.2 s/step, 253 s. After the `/free` between passes, pass 2 (`staging_ref`, IP-Adapter) loaded Q4_K_M straight away (7,559 MB with the adapter), with no Q5_K_S attempt in either log, and finished in 324 s; three ComfyUI prompts in all. The job completed in 856 s, no crash, with `meta.base == "Q4_K_M"`, `downgraded == true`, both `meta.passes` on Q4_K_M and the phase "Staged — furnish (Q4_K_M fallback) · sequential ControlNet+IP-Adapter". ComfyUI's own peak was ~13.0 GB in pass 1 and ~11.65 GB in pass 2 (15.15 / 13.78 GB on the card minus the hold), against the 11.9 / 8.5 GB estimates (Q4_K_M saves only ~1.4 GB, not 3.6); 15.89 GB on the card at the OOM; peak RAM 9.5 GB. The Q4_K_M image differs from the Q5_K_S one by a mean 4.4/255. With 3.0 GiB held the Q4_K_M retry ran out of memory too and the job ended in an error with no third try (the message is ComfyUI's raw torch text, KI-110). These runs used the mock structure maps (KI-108); the fallback does not depend on them. Since 2026-12-11, furnish and restyle run on the Fill base (`fill_band.json`). There the fallback swaps `Load Fill Model` to `flux1-fill-dev-Q4_K_M.gguf`, the same loader and files as Place's fallback, which ran on the card in DV-145. Forced on the card for `fill_band` on 2026-12-11 (`--highvram`, 5.5 GiB held, the empty living room, seed 20261210, real maps and VLM): Q5_K_S failed with KI-112's device mismatch, which now counts as an OOM; the service called `/free` 24 ms later, Fill Q4_K_M and Union loaded completely, 28 steps at 3.0 s/step, and the job completed in 492 s with `meta.base == "Q4_K_M"`, `downgraded == true` and the phase "Staged — furnish (Q4_K_M fallback)". ComfyUI's share ~9.73 GB while sampling. With 7.0 GiB held both models ran out of memory and the job ended with the plain KI-110 message (`BRINGUP_LOG.md`, 2026-12-11) |
| DV-138 | 3.2 | Iterative "REFINE AGAIN" works WITHOUT reloads: re-submitting the same photo (new style / seed) reuses the cached structure maps AND keeps the control base resident -- no re-preprocessing, no Flux reload | Real mode: stage a room, then "Refine again" (or re-POST the same photo) a few times; watch the server log + `nvidia-smi` | Each refine logs `staging structure: CACHE HIT` (no preprocessing) and NO `image_control` reload -- the base stays resident (service policy), so refines are fast and VRAM stays flat; leaving Image Studio unloads it | 🐧 partial on Linux, machine 2 (2026-12-11): nine refines after a furnish, one app process: each logs `staging structure: CACHE HIT` (no preprocessing), the VLM floor description from its cache (0.0 s), and `'image_place' already loaded ... skipping`: the app keeps the base (since KI-109 staging runs on `image_place`, not `image_control`). But on the card the base does not stay resident: at each new prompt `nvidia-smi` falls from 11.2 GB to 0.38 GB and ComfyUI's log shows the text encoders and the Fill UNet (8.0 GB) loaded again, because its RAM-pressure cache drops them under the 31 GB cgroup (KI-116). Each refine took 202–220 s, of which sampling was 98 s (28 steps at 3.5 s/it); the cold furnish took 242 s |
| DV-139 | 3.2 | Interior style LoRAs from `loras/` actually STEER the render: point a style preset at a real interior LoRA (Civitai, Flux.1-D) in the shared store, and the staged result visibly reflects it. The sandbox only proves the `LoraLoaderModelOnly` plumbing (placeholder, prompt-only when absent) | Real mode: drop an interior `.safetensors` into `backend\products\image_studio\loras\`, set its filename on a preset (`OFFLINE_AI_IMAGE_STUDIO_STAGING_STYLE_PRESETS`), run `/furnish` with that style | The `*_lora.json` recipe runs (`meta.staging.lora` set), the LoRA loads via the store's `extra_model_paths.yaml` mapping (`docs\FLUXGYM_SETUP.md` §5), and the render shows the LoRA's aesthetic; `lora_strength` visibly changes its effect | 🐧 partial on Linux (2026-12-11): the plumbing holds and the LoRA now changes the render, but it shows no style of its own. On the new furnish recipe (`fill_band_lora.json`, `interior_style.safetensors` at 0.8 spliced after `Load Fill Model`, empty living room, seed 20261210, 392 s, 11.52 GB), only the LoRA's 216 CLIP keys were skipped, so its FLUX keys apply to the Fill model. Against the same job without it the render moved 6.4/255: a different arrangement (sofa, armchair, glass coffee table, ottoman, glass shelf, canvas) in the same neutral palette and photographic look. A little of that is a one-letter prompt difference ("boards"/"board"). Sampling was 47 % slower (4.84 against 3.3 s/step). Earlier (2026-12-10, the old recipes): furnish 6.9, restyle 1.0, exterior 1.2/255, 35 % slower. The service doesn't add the LoRA's trigger word (`interior`); the interior prompts contain it anyway. Not yet tried: a preset that names the LoRA, other strengths, another LoRA |
| DV-140 | 3.2 | EXTERIOR staging reads convincingly: dressing a home's lawn / facade / sky (the aspect toggles) improves curb appeal while keeping the house's structure locked | Real mode: run `/exterior` on 2 exterior photos with different aspect subsets + styles; eyeball the results | Lawn greens up, the facade cleans up, the sky brightens per the toggled aspects, and the house's walls/roofline/windows stay put (overlay the line map); untoggled aspects are left alone | 🐧 partial on Linux, machine 2 (2026-12-11), the structure half only: two made houses (the run-down two-storey and a brick bungalow, both with brown winter lawns and a grey sky), four jobs through the app (seed 20261210, `exterior.json`, denoise 0.56, 234–235 s each, 14.5 GB): house 1 with lawn only (farmhouse) and with facade + sky (modern); house 2 with all three aspects (coastal) and lawn + sky (traditional). Walls, roofline, chimneys, windows, doors and garage stay on the photo's lines. **Curb appeal fails**: the lawns stay brown (house 1, rippled) or turn into yellow-green clumps with grey gaps (house 2), the skies stay grey, and on house 1 the facade is cleaned even when only the lawn is toggled. The aspect toggles and the style barely reach the picture: the two jobs on each house differ by 1.4–1.5/255 against ~15/255 from the photo. KI-109's open part, as on the pod. 2026-12-12, machine 2: a sheet of Fill bands for the sky and the lawn (`KI-109_exterior_bands.png`, `OWNER_DECISIONS.md` item 7) keeps the house exactly but leaves the lawn brown and the sky grey too, with or without the palette words. The owner kept `exterior.json` and hid the lawn and sky choices (KI-109): the pane offers facade only |
| DV-141 | 3.3 | **Done-when headline #1 — the placed item is recognisably THE uploaded piece.** On the 3-furniture × 2-room matrix, the object composited into the mask reads as the SPECIFIC uploaded furniture (IP-Adapter conditioned on the BiRefNet cutout carries its identity), not a generic lookalike. The sandbox proves the plumbing (labelled placeholder composited onto the real room) but only the GPU shows real IP-Adapter identity transfer | On the GPU box in real mode (`set OFFLINE_AI_EXECUTION_MODE=real`): `python scripts\place_furniture_demo.py --out placed`, then open each `placed\*_after.png` next to its `*_furniture.png` | The placed piece is recognisably the uploaded item (silhouette, colour, material read through); if identity is weak, raise `OFFLINE_AI_IMAGE_STUDIO_PLACE_IP_WEIGHT` / lower `..._IDENTITY_DENOISE` and re-check | 🐧 partial on Linux (2026-12-11): the placed item is now the uploaded piece (KI-113 fixed: the cutout is pasted into the mask, then blended by one Fill + IP-Adapter v2 pass at 1.0, denoise 0.65). Through the app (seed 20261210, the default box mask): the mustard armchair in the empty living room and in the bedroom, and the teal two-seater sofa in the living room. Each keeps the piece's colour, type, pose and the size the mask sets; the bring-up harness also ran the armchair at seed 4242. Details drift: the armchair's rolled arms come out squared and its walnut legs black (light brown in the bedroom), and the sofa's sloped arms come out squarer. Owed: a third piece, so the 3 × 2 matrix is complete Machine 2 (2026-12-11), a third piece, a made walnut bookcase photo (five open shelves, a few books, a plant, a bowl), seed 20261210: in the empty living room (default box) it reads as that bookcase, walnut with five shelves, but its shelf contents are redrawn as stacks of papers and it is turned to face the camera; in the bedroom it comes out light pine and flat with no shadow, mid-carpet where the default box sits. 0 pixels changed outside the mask in all six placements (DV-147 included); 315–324 s each, 10.1–12.1 GB, RAM 16.7–24.8 GB. The armchair in a large box is clearly the piece; in a small box the blend destroys it (DV-147, KI-125). |
| DV-142 | 3.3 | **Done-when headline #2 — perspective + shadowing are plausible.** The placed piece sits on the floor plane with correct perspective and casts believable contact shadows, thanks to the depth ControlNet (Task-3.1 depth map) + the placement prompt. The sandbox composite is a flat placeholder; only the GPU shows real perspective/shadow | Same real-mode `place_furniture_demo.py` run; eyeball each `*_after.png` for floor contact + shadow direction matching the room's lighting | The object rests on the floor at the mask location with perspective consistent with the room and plausible contact shadows (not floating, not lit from the wrong side); tune `OFFLINE_AI_IMAGE_STUDIO_PLACE_DEPTH_STRENGTH` if perspective drifts | 🐧 partial on Linux (2026-12-11): with paste and blend (KI-113), each placed piece stands on the floor plane in the room's perspective, its legs on the floor, lit like the room. Seen on the armchair in two rooms and the sofa in one. The contact shadows are faint, weaker than in the 2026-12-10 runs, where Fill drew the whole object (the wrong one) with a clear shadow |
| DV-143 | 3.3 | **Peak VRAM < 16GB with the SEQUENTIAL-PASS path at 1024px** — this stack is the design doc's ~13–15GB case. The placement pass (Fill Q5_K_S + depth ControlNet) and the identity pass (Fill + IP-Adapter) never co-reside; measured peak stays under 16GB where the STACKED alternative (Fill + depth CN + IP-Adapter ≈ the config's ~15.1GB estimate) would sit right at the edge | Real mode at 1024px: run one placement, watch `nvidia-smi -l 1` + the server log across both passes | Placement pass peaks ~13–14GB, then VRAM DROPS (the `free_memory between place-furniture passes` log line) before the identity pass peaks ~12–13GB — both < 16GB; the job's `est_peak_vram_gb` vs `est_stacked_vram_gb` (~13.5 vs ~15.1) bracket the measured figures. Fill the real peaks into `docs\VERIFY_PHASE3.md` and tune the `IMAGE_STUDIO_PLACE_*_VRAM_GB` estimates if they diverge | 🐧 pass on Linux (2026-12-10): `test_staging.py place` at 1024×768 (the 1024 working long edge; real maps; ComfyUI with `--highvram`; no hold; seed 20261210): the placement pass (Fill Q5_K_S 8,031 MB + Union depth 2,042 MB, both loaded completely) sampled flat at **11.20 GB** and peaked at **12.35 GB** in the VAE decode; the `/free` between the passes (the driver's `ComfyUI /free called` line, `meta.freed_between_passes == true`) dropped VRAM to 0.16 GB within 2 s; the identity pass (Fill Q5_K_S + IP-Adapter, 8,943 MB) peaked at **10.27 GB**. Both < 16 GB and never co-resident, below the design's ~13–14 / ~12–13 GB and under the job's `est_peak_vram_gb` 13.5 and `est_stacked_vram_gb` 15.1. The BiRefNet cutout before them peaked at 2.38 GB. Peak RAM 11.4 GB; 774 s from a cold start, 395 s of it the identity pass (KI-104). Peaks in `docs/VERIFY_PHASE3.md`; estimates not changed. **Since 2026-12-11 Place runs ONE pass** (paste, then the Fill + IP-Adapter v2 blend; KI-113), est 12.6 GB, measured at **10.17–10.88 GB** (three jobs, cutout included), peak RAM 11.0–11.2 GB, 418–435 s a job from cold, of which ~92 s is sampling (the rest reloads the text encoders and the Fill GGUF, KI-104) |
| DV-144 | 3.3 | The blind-authored place-furniture recipe nodes resolve on the real ComfyUI build: the **Fill GGUF loader** (`UnetLoaderGGUF` on `flux1-fill-dev-Q5_K_S.gguf` / `flux1-fill-dev-Q4_K_M.gguf`, repo `QuantStack/FLUX.1-Fill-dev-GGUF`), the core `InpaintModelConditioning` (+`noise_mask`) inpaint graph, the Union depth `SetUnionControlNetType type="depth"`, and the XLabs `ApplyFluxIPAdapter` (`flux-ip-adapter.safetensors` + `clip_vision_l.safetensors`) all load offline via `place_furniture.json` + `place_furniture_ip.json` | With ComfyUI + the GGUF / MistoControlNet / x-flux-comfyui nodes installed and the network OUT, run `scripts\place_furniture_demo.py` once and read `engines\comfyui\comfyui.log` | No unknown-node / unknown-widget error and NO download attempt; the Fill GGUF quants download + load (they were added to `config.COMFY_AUX_MODEL_FILES`); where a real class/widget/`type` string differs, reconcile it in the recipe JSONs + `config.IMAGE_STUDIO_PLACE_*` (the Union depth type + IP-Adapter node names are shared with Tasks 2.5/3.2 — reconcile once) | 🐧 pass on Linux (2026-12-10): `place_furniture.json` and `place_furniture_ip.json` ran on the real ComfyUI 0.47 (`test_staging.py place`, three jobs): `UnetLoaderGGUF` on `flux1-fill-dev-Q5_K_S.gguf` and, after the forced OOM, `flux1-fill-dev-Q4_K_M.gguf` (both loaded completely; our files come from `YarvixPA/FLUX.1-Fill-dev-GGUF` and `t8star/FLUX.1-Fill-dev-GGUF-Aix`, KI-106, not QuantStack), the core `InpaintModelConditioning` + `ImageToMask` inpaint graph, Union `SetUnionControlNetType type="depth"`, and the XLabs `LoadFluxIPAdapter` / `ApplyFluxIPAdapter` (`flux-ip-adapter.safetensors` + `clip_vision_l.safetensors`); the BiRefNet cutout (`removebg.json`) too. No unknown-node or unknown-widget error and no download attempt in `comfyui.log` (`HF_HUB_OFFLINE=1`); the network was not physically out |
| DV-145 | 3.3 | The Q5_K_S → Q4_K_M OOM fallback recovers on a REAL CUDA OOM (not the simulated sandbox one): if the placement pass OOMs at 1024px the service frees ComfyUI's VRAM and retries on Q4_K_M, and pass 2 then stays on Q4_K_M | Real mode: push the resolution / VRAM headroom until the placement pass OOMs, then re-run; read the log | The log shows `place furniture ...: Q5_K_S OOM ... retrying on Q4_K_M`, the render completes on Q4_K_M, and the job `meta.base == "Q4_K_M"` with both passes on Q4_K_M — no crash | 🐧 pass on Linux (2026-12-10): forced with `OFFLINE_AI_COMFY_EXTRA_ARGS=--highvram` plus a second process holding 5.0 GiB (5,206 MiB with its CUDA context), on a placement through the real `POST /api/image_studio/staging/place_furniture` (`test_staging.py place --expect-q4km`: a made empty-room photo 1024×768, a mustard armchair photo, a box mask on the floor, seed 20261210). The placement pass loaded Fill Q5_K_S (8,031 MB) and Union depth completely; at step 0 ComfyUI's own VAE encode of the ControlNet hint ran out of memory and its tiled retry worked, then the FLUX forward pass ran out of memory (`torch.OutOfMemoryError`: 10.12 GiB allocated, 108 MiB requested) after 176 s. The service logged `place furniture place_furniture_placement: Q5_K_S OOM (...) -- freeing ComfyUI VRAM and retrying on Q4_K_M (flux1-fill-dev-Q4_K_M.gguf)`, called `/free` 33 ms later and resubmitted with only `unet_name` swapped: Fill Q4_K_M (6,749 MB) and Union loaded completely, 3.05 s/step, 188 s. After the `/free` between passes, the identity pass loaded Q4_K_M straight away (7,661 MB with the IP-Adapter; one `Q5_K_S OOM` line in the whole log) and finished in 290 s. The job completed in 749 s, no crash, with `meta.base == "Q4_K_M"`, `downgraded == true`, both `meta.passes` on Q4_K_M and the phase "Furniture placed — armchair (Q4_K_M fallback)"; **0 of 685,736 pixels outside the mask changed**. ComfyUI's own peak was ~10.7 GB (placement) and ~10.0 GB (identity), card 15.93 / 15.19 GB minus the hold, against the 9.9 / 9.0 GB estimates; peak RAM 10.4 GB. The Q4_K_M image matches the Q5_K_S one (2.9/255 inside the mask). With 5.5 GiB held, the OOM in the hint's VAE encode came back from ComfyUI's tiled retry as a device-mismatch `RuntimeError`, which the service did not treat as an OOM, so that job failed without a fallback (KI-112). KI-112 is fixed (2026-12-10: that message now counts as an OOM) and verified on the card (2026-12-11): the same graph, now `fill_band.json` for furnish, with the same 5.5 GiB hold hit the same device mismatch and this time retried and completed on Fill Q4_K_M (see DV-137). Place itself no longer has this pass: since 2026-12-11 it is paste + one Fill/IP-Adapter blend with no ControlNet, and its fallback has not been forced on the card on that recipe. The estimates quoted here are the old ones: Fill Q4_K_M is now estimated at 12.1 / 11.2 GB (base 9.6 GB) Seen again on machine 2 (2026-12-11) on the one-pass paste + blend that replaced the two passes (KI-113): ComfyUI with `--highvram`, the same made room and armchair, default box, seed 20261210. With nothing held, Fill Q5_K_S + the IP-Adapter v2 (8,943 MB) sampled at ~10.1 GB on the card (11.2 GB at decode), 326 s. With 6.4 GiB held (6,640 MiB), the blend ran out of memory on Q5_K_S (`torch.OutOfMemoryError`, ComfyUI "Got an OOM, unloading all loaded models"); the service logged `place furniture place_furniture_blend: Q5_K_S OOM (...) -- freeing ComfyUI VRAM and retrying on Q4_K_M (flux1-fill-dev-Q4_K_M.gguf)`, Q4_K_M + the adapter (7,661 MB) loaded in full and finished (28 steps at 2.9 s/it, 297 s). The job completed in 510 s: `meta.base == "Q4_K_M"`, `downgraded == true`, its one pass (`paste_blend`) on Q4_K_M, phase "Furniture placed — armchair (Q4_K_M fallback)", `--expect-q4km` OK, **0 of 685,736 pixels outside the mask changed**; the Q4_K_M armchair matches the Q5_K_S one (1.6/255 inside the mask). Card peak 15.92 GB with the hold. |
| DV-146 | 3.3 | REAL BiRefNet furniture-cutout QUALITY: the furniture image's background is cleanly removed (crisp object matte, no halo) so only the object conditions the IP-Adapter. The sandbox proves the cutout contract with a corner-keyed Pillow proxy (RGBA, transparent background, derived from the real pixels) — only the GPU shows real BiRefNet segmentation | Real mode: `place_furniture_demo.py` saves each `*_cutout.png`; open them (they should have a transparent background around the piece) | BiRefNet produces a clean RGBA cutout of the furniture (tight matte, background fully transparent), not the sandbox's corner-key approximation; the identity pass conditions on the object alone | 🐧 pass on Linux (2026-12-10/11): three made product photos cut out cleanly by the real BiRefNet (`removebg.json`): the mustard armchair (2026-12-10; crisp matte, no white halo, floor shadow removed), the teal two-seater sofa (2026-12-11; clean, legs kept, an edge as soft as the photo, which the blend pass redraws) and, on machine 2 (2026-12-11), a walnut bookcase in front of a wall: a crisp matte, the wall and its shadow removed, the back panel and the shelf contents kept (alpha 0–255, 0.6 % of pixels semi-transparent) |
| DV-147 | 3.3 | The size cue tuning holds on real renders: a bigger brushed mask places a proportionally bigger object, and a strongly tall/wide mask nudges a tall/wide piece (the sandbox proves the mask-stats → prompt-hint mapping; only the GPU shows the object actually scaling with the mask) | Real mode: place the same furniture into a small vs a large mask, and into a tall vs a wide mask; compare the object size/shape in the results | The object's size tracks the mask's coverage and its proportions follow the mask's aspect (tall mask → taller object, wide mask → wider); if the model ignores the mask extent, note it as a design input (e.g. add an explicit scale hint to the prompt) | 🐧 partial on Linux, machine 2 (2026-12-11): through `POST /api/image_studio/staging/place_furniture` (seed 20261210), the armchair in a small box (3.4 % of the room, 144 × 185 px) and a large one (26.6 %), and the bookcase in a tall box (aspect 0.34, 12.6 %) and a wide one (aspect 2.66, 15.7 %). **Size tracks the mask**: the large-box armchair is about three times the small one, and the tall-box bookcase reaches the top of the door where the default box gave a half-height one. **Proportions don't**: the cutout keeps its own aspect (scaled to fit 94 % of the box), so the wide box gives a small bookcase, not a wider one (by design since KI-113; a design input). Faults: in the small box the blend (Fill + IP-Adapter, denoise 0.65) turned the armchair into a legless yellow shell floating above the floor, though the pasted cutout was clean (KI-125); the tall-box bookcase floats a little above the floor, softer than the room, in front of the door; the wide-box one came out nearly black. 0 pixels changed outside any mask |
| DV-148 | 3.4 | **Done-when headline — 3 extra angles read as the SAME staged room.** On 2 staged rooms, the 3 alternate angles keep the SAME furniture, palette and style (the seed/style/LoRA/ControlNet lock holds through a REAL Flux depth-locked re-render). The sandbox proves the plumbing + a representative warp of the staged still; only the GPU shows real depth-ControlNet re-rendering | On the GPU box in real mode (`set OFFLINE_AI_EXECUTION_MODE=real`): stage 2 rooms, then `POST /api/image_studio/staging/multiview {"image": <staged>, "angles": 3, "style": ..., "seed": <staging seed>}`; view the 3 angles next to the staged still | Each of the 3 angles is recognisably the SAME room from a modest shifted viewpoint — same furniture pieces, same palette, same style — not a re-imagined room; if furnishing drifts, lower `IMAGE_STUDIO_MULTIVIEW_DENOISE` / raise `IMAGE_STUDIO_MULTIVIEW_DEPTH_STRENGTH` and re-check | 🐧 pass on Linux (2026-12-11), with the KI-115 fix (option C: each angle re-rendered from the WARPED still over the full frame; the strip the camera move uncovers filled, then re-drawn at denoise 1.0; the rest at a light touch through Differential Diffusion). Two staged rooms, through the app (`test_staging.py multiview`, 3 angles, modern, seed 20261210). (1) The living room the app furnished with the new recipe (KI-109), with the new default angles: pan_left moved +146 px, pan_right −145 px, step_in scale 1.051. All three show the same tan sofa and grey chaise, side table, lamp, radiator, vase and rug, in the same palette and light; 499 s, 11.26 GB. (2) The furnished living room photo, 6 angles: every angle moved as planned, with the same sofa, armchair, cabinet, rug, lamp, curtains and cushions. Also seen in the bring-up on the Fill-furnished bedroom: the same bed, closet and window in every angle. Residuals at the edges: the pans invent things in the uncovered strip (a dark doorway jamb, a vent plate, a sconce; on the bedroom a doorway into a lit bathroom), and the light-touch re-render adds small fixtures (a downlight, a sconce). step_back draws a frame line about 20 px in from the edges (its strip runs round all four sides), so it moved to 4th in the default order and the 3-angle default no longer uses it. Until 2026-12-10 every angle sat at a (0, 0) shift: the same view re-rendered (KI-115) |
| DV-149 | 3.4 | The DOCUMENTED plausible viewpoint range holds — a modest pan/tilt/yaw/zoom re-projects believably, but beyond the range the depth warp TEARS (disocclusion holes the re-render can't invent). Confirms the honest limit is set at the right magnitude | Real mode: temporarily widen `IMAGE_STUDIO_MULTIVIEW_MAX_PAN`/`_MAX_YAW_DEG` etc. and render angles at increasing magnitudes until artifacts appear; then confirm the shipped defaults (pan ±8%, tilt ±5%, yaw ±6°, zoom ±6%) stay clean | The shipped-default angles are artifact-free (no torn geometry, no stretched holes); the first visibly-torn magnitude is recorded, and the defaults sit safely below it (tune the `..._MAX_*` down if not) | 🐧 pass on Linux (2026-12-11; the widened-range run on 2026-12-10, after the KI-115 fix, through the app with the range widened by environment variables, furnished living room, seed 20261210, 5 angles, 699 s, 12.35 GB). The shipped range is pan 7 % + yaw 4°, zoom 5 % and tilt 4 %. At pan 8 % / yaw 6° (20.7 % of the frame uncovered) a thin seam appears at the strip's border. At 12 % / 9° (30.7 %) the strip is plausible, but a third of the frame is invented. At 18 % / 12° (42.1 %) it TEARS: nearly half the frame is a different space, set off by a frame-like line. Stepping back 12 % brings back the frame line, and a raise of 8 % was clean. So the first visible fault (a seam) is just past the shipped pan, and the clear tear is at 18 %: the defaults sit right at the edge, not safely below it. The shipped default angles (pan left, pan right, step closer) showed no tears on either room. Their residuals are invented strip content, a doorway or a sconce (DV-148). `..._MAX_*` not lowered (owner's call) |
| DV-150 | 3.4 | Per-angle peak VRAM < 16GB at 1024px — an angle re-render is the control base + ONE depth ControlNet (no IP-Adapter), so it sits well under the staging geometry pass; N angles run one-after-another on the resident base with NO reload | Real mode at 1024px: run a 3-angle multi-view, watch `nvidia-smi -l 1` + the server log across all three renders | Peak VRAM ~13–15GB throughout (base + depth CN), < 16GB; the log shows the control base loaded ONCE and reused for every angle (no reload between angles); `est_peak_vram_gb` on the job brackets the measured figure. Fill the real peak into `docs/VERIFY_PHASE3.md` | 🐧 pass on Linux (2026-12-10): a 3-angle multi-view at 1024×768 (`test_staging.py multiview` on a real furnish result; real maps; ComfyUI with `--highvram`; no hold; seed 20261210): angle 1 loaded Q5_K_S (8,027 MB) and Union depth (2,042 MB) completely and took 283 s from cold; angles 2 and 3 have **no load lines at all** in `comfyui.log` and took 94 s each, so the base stayed resident. Each angle sampled flat at 11.16 GB and peaked at **12.31–12.35 GB** in its VAE decode, under the 13.0 GB `est_peak_vram_gb` and the design's ~13–15 GB. Structure extraction of the staged still 2.09 GB. Peak RAM 7.3 GB; 547 s for the job. 2026-12-11, after the KI-115 fix (a mask and a start image uploaded per angle; Differential Diffusion; the new angle order): the base again loaded once, at 285 s from cold, then 96 s per angle, peaking at **11.26 GB**, RAM 8.9 GB |
| DV-151 | 3.4 | The Q5_K_S → Q4_K_M OOM fallback recovers on a REAL CUDA OOM during a multi-view re-render, and once one angle downgrades the remaining angles stay on Q4_K_M | Real mode: push the resolution / VRAM headroom until an angle OOMs, then re-run a multi-view; read the log | The log shows `multiview ...: Q5_K_S OOM ... retrying on Q4_K_M`, the angle completes on Q4_K_M, and the job `meta.base == "Q4_K_M"` with every angle's pass on Q4_K_M — no crash | 🐧 pass on Linux (2026-12-10): a room staged first with nothing held (DV-137 run D's furnish result), then `--highvram` plus a second process holding 5.0 GiB (5,206 MiB with its CUDA context), then the real `POST /api/image_studio/staging/multiview` with 3 angles (`test_staging.py multiview --angles 3 --expect-q4km`, modern, seed 20261210). Angle 1 loaded Q5_K_S and Union depth completely; at step 0 ComfyUI's VAE encode of the ControlNet hint ran out of memory and its tiled retry worked, then the FLUX forward pass ran out of memory (`torch.OutOfMemoryError`: 10.10 GiB allocated, 108 MiB requested) after 193 s. The service logged `multiview multiview_angle_00: Q5_K_S OOM (...) -- freeing ComfyUI VRAM and retrying on Q4_K_M (flux1-dev-Q4_K_M.gguf)`, called `/free` 33 ms later and resubmitted: Q4_K_M (6,647 MB) loaded, and angle 1 finished in 219 s. Angles 2 and 3 went **straight to Q4_K_M**: no GGUF read and no Q5_K_S attempt (one `Q5_K_S OOM` line in the whole log), 82 s each; under the hold ComfyUI moved the resident Q4_K_M weights between GPU and CPU around each VAE encode and decode, without an error. The job completed in 651 s, no crash, with `meta.base == "Q4_K_M"`, `downgraded == true`, all three `meta.passes` on Q4_K_M and the phase "3 consistent angle(s) — same room, seed locked (Q4_K_M fallback)". ComfyUI's own peak ~9.6 / 10.7 / 9.7 GB per angle (card 14.84 / 15.89 / 14.94 GB minus the hold) against the 9.4 GB estimate; peak RAM 8.5 GB. The Q4_K_M angles match the Q5_K_S ones of the no-hold run (0.8/255) |
| DV-152 | 3.4 | The blind-authored multi-view recipe nodes resolve on the real ComfyUI build: `multiview.json` / `multiview_lora.json` (Flux Q5_K_S `UnetLoaderGGUF` + Union depth `SetUnionControlNetType type="depth"` on the WARPED depth map + img2img `VAEEncode` of the staged still + the `LoraLoaderModelOnly` splice) all load offline | With ComfyUI + the GGUF / MistoControlNet nodes installed and the network OUT, run a multi-view once and read `engines\comfyui\comfyui.log` | No unknown-node / unknown-widget error and NO download attempt; where a real class/widget/`type` string differs, reconcile it in the multi-view recipe JSONs (the Union depth type + the GGUF loader are shared with Tasks 2.5/3.2 — reconcile once) | 🐧 pass on Linux (2026-12-10): `multiview.json` ran on the real ComfyUI 0.47 (`test_staging.py multiview`, 3 angles, then 3 more under the forced OOM): `UnetLoaderGGUF` on `flux1-dev-Q5_K_S.gguf` and, after the fallback, `flux1-dev-Q4_K_M.gguf`, Union `SetUnionControlNetType type="depth"` on the warped depth maps, and the img2img `VAEEncode` of the staged still. `multiview_lora.json` ran once with `--lora interior_style.safetensors` (1 angle, 384 s, 11.96 GB): `LoraLoaderModelOnly` applied the LoRA's 912 FLUX keys and skipped its 216 CLIP text-encoder keys ("lora key not loaded: lora_te1_...", expected for a model-only loader). No unknown-node or unknown-widget error and no download attempt in `comfyui.log` (`HF_HUB_OFFLINE=1`); the network was not physically out. At denoise 0.45 the LoRA changed the angle by only 0.4/255. 2026-12-11: the KI-115 nodes added to `multiview.json` and `multiview_lora.json` (`LoadImage` "Denoise Mask", `ImageToMask`, `SetLatentNoiseMask`, `DifferentialDiffusion`) ran on the real ComfyUI 0.47 in every multi-view job since. `check_workflows.py` passes both recipes against the live `/object_info` |
| DV-153 | 3.4 | **The Flux↔Wan LOAD-SWAP frees + reclaims REAL VRAM in the proven order** (the design's explicit swap): the Flux control base (~14GB) unloads to baseline FIRST, Wan2.2 TI2V-5B (~12–14GB) loads under 16GB, renders the sweep, unloads, and the control base RELOADS on return — the two bases NEVER co-reside. The sandbox proves the ORDERING + bookkeeping with mock engines (`model_swap` meta + the mock ComfyUI call sequence); real gigabytes need the card | Real mode with Wan installed: stage a room (control base resident), then `POST /api/image_studio/staging/sweep {"image": <staged>}` while watching `nvidia-smi -l 1` + the server log | The log shows the control base's ComfyUI free-memory BEFORE `loading 'video'`, `nvidia-smi` shows Flux VRAM drop → Wan peak < 16GB → baseline → control-base reload; the meter NEVER shows the ~14GB Flux + ~13GB Wan resident at once; `meta.model_swap` records `unloaded_flux`/`loaded_for_sweep`/`reloaded_on_return` | 🐧 pass on Linux, machine 2 (2026-12-11), after the KI-124 and KI-126 fixes: a furnish (`image_place`, the Fill Q5_K_S base since KI-109, 11.2 GB on the card), then `--then sweep`. The log shows ComfyUI `/free` before `loaded 'video'`; on the card 10.2 GB → 0.17 GB 8 s after the free, Wan from +39 s, peak 14.38 GB while sampling, then 8.3 GB → 0.17 GB 8 s after the closing free. Never both bases: the meter went 13.5 GB (Fill) → 13.0 GB (Wan). `meta.model_swap` = `{before: [image_place], unloaded_flux: [image_place], loaded_for_sweep: video, sweep_vram_gb: 13.0, reloaded_on_return: image_control}`; the return reloads `image_control`, not the `image_place` the furnish used (KI-127, owner's call). Peak RAM 21.1 GB. The same order was seen on the first (pre-KI-126) sweep, peak 15.9 GB. After the KI-127 fix (2026-12-12, machine 2): the same furnish then sweep returned to `image_place` (`reloaded_on_return: image_place`); furnish 242 s, sweep 292 s, peak 14.75 GB VRAM and 17.9 GB RAM over both |
| DV-154 | 3.4 | REAL Wan2.2 TI2V-5B camera-sweep clip QUALITY: a short (~3–5s) gentle camera pan of the staged room renders as a real mp4 (the honest short clip, not a fly-through), and the blind-authored `sweep.json` Wan nodes (`WanImageToVideo`, the umt5 GGUF encoder, the Wan VAE, `VHS_VideoCombine`) load offline. The sandbox proves the flow + gate with a representative animated-WebP clip; only Phase 7's Wan install shows the real clip | Real mode with the Wan pack installed (Phase 7): run a sweep; open the returned `video/mp4`; read `comfyui.log` | The clip is a smooth gentle pan holding the furniture steady (no morphing/flicker), ~3–5s @ 24fps; no unknown-node error and NO download attempt — reconcile the exact Wan node/widget names + the real client's video-output fetch in `sweep.json` if they differ; until installed, the capability gate cleanly hides the button | 🐧 pass on Linux, machine 2 (2026-12-11), after KI-126 (the recipe used Wan 2.1's `WanImageToVideo`; the first run drew an unrelated room in 24 min 40 s). With `Wan22ImageToVideoLatent`: a 704×528 mp4, 93 frames at 24 fps (3.9 s; the app asks for 96 and logs 96, Wan rounds the length to 4k+1), 291 s for the job (30 steps at 7.06 s/it). The clip is the staged room: a slow push-in drifting right, with window, door, radiator, sofa, chaise and plant held steady and the walls straight; no morphing, no flicker (frame-to-frame 0.5–3.5/255, brightness 174–178). Small changes in the last third: a magazine appears on the rug and the side table's items shift. No unknown node, no download attempt in `comfyui.log`; `VHS_VideoCombine` warns that pix_fmt, crf, save_metadata and trim_to_audio fall back to its defaults (yuv420p, 19, True, False). The mp4 was collected through the "gifs" key (KI-040) |
| DV-155 | 3.5 | REAL touch-up QUALITY on the Fill GGUF Q5_K_S base: the painted region regenerates convincingly (matches the room's lighting/perspective, no visible seam) and staying in the control-heavy Q5_K_S format (vs Task 2.4's fp8 inpaint) doesn't visibly hurt inpaint fidelity. The sandbox proves the plumbing (a labelled placeholder over the real staged input) — only the GPU shows real Fill-GGUF inpaint quality | On the GPU box in real mode (`set OFFLINE_AI_EXECUTION_MODE=real`): stage a room, brush a small artifact/object to remove, `POST /api/image_studio/staging/touch_up {"image": <staged>, "mask": <brushed>, "prompt": "..."}`; compare the result to the same touch-up run through `/api/image_studio/inpaint` (fp8) on the same input | The Q5_K_S touch-up convincingly repaints only the masked region with no visible seam/lighting mismatch, and reads as comparable quality to the fp8 inpaint on the same crop (confirming the format swap alone doesn't regress quality); if it's visibly worse, note the gap as a design input for whether touch-up should special-case fp8 when the Fill Q5_K_S base isn't already warm | 🐧 pass on Linux, machine 2 (2026-12-11): touch-up on the furnished living room, "a large leafy potted plant", seed 20261210, through `touch_up` (Fill Q5_K_S) and the same mask, prompt and seed through Edit's fp8 inpaint (`test_staging.py touchup` / `touchup-fp8`). With the box on open floor beside the radiator both drew a convincing plant in a white pot, lit and in perspective like the room, no seam; the two are nearly the same picture (outside the box 2.06 and 2.05/255 from the input, inside 22.0 and 22.4). With the box over the sofa's middle both redrew the sofa and no plant (Fill follows what surrounds a box; see KI-121). Q5_K_S 194–195 s, peak 9.2–10.4 GB; fp8 167–168 s, peak 12.2–13.8 GB: staying on Q5_K_S costs no visible quality |
| DV-156 | 3.5 | The blind-authored `touch_up.json` recipe resolves on the real ComfyUI build: the **Fill GGUF loader** (`UnetLoaderGGUF` on `flux1-fill-dev-Q5_K_S.gguf` / `flux1-fill-dev-Q4_K_M.gguf`, the SAME files Task 3.3's `place_furniture.json` already reconciles) driving a PLAIN `InpaintModelConditioning` (+`noise_mask`) graph with no ControlNet/IP-Adapter nodes | With ComfyUI + the GGUF nodes installed and the network OUT, run a touch-up once and read `engines\comfyui\comfyui.log` | No unknown-node / unknown-widget error and NO download attempt (the Fill GGUF quants are already in the manifest via Task 3.3); if the real node/widget names differ, reconcile in `touch_up.json` (shares `Load Fill Model` / `title:Sampler` naming with `place_furniture.json` — reconcile once) | 🐧 pass on Linux, machine 2 (2026-12-11): `touch_up.json` ran on the real build through `POST /api/image_studio/staging/touch_up` (chained after the furnish, `--then touchup`): `UnetLoaderGGUF` on `flux1-fill-dev-Q5_K_S.gguf` with the plain `InpaintModelConditioning` graph, no node error, no download, 195 s, peak 9.2 GB on `nvidia-smi` (estimate 11.0 GB). The job reports `base='Q5_K_S'`, phase "Touch-up applied — Fill Q5_K_S" |
| DV-157 | 3.5 | Touch-up peak VRAM stays < 16GB on the Fill Q5_K_S base (a single plain pass, no ControlNet/IP-Adapter — expected ~11GB, lighter than Place My Furniture's stacked ~13.5GB case), AND the Q5_K_S → Q4_K_M OOM fallback recovers on a REAL CUDA OOM | Real mode at 1024px: run a touch-up, watch `nvidia-smi -l 1`; then push the resolution / VRAM headroom until it OOMs and re-run | Peak VRAM ~11GB < 16GB (no ControlNet/IP-Adapter stacked); on a forced OOM the log shows `staging touch-up: Q5_K_S OOM ... retrying on Q4_K_M`, the render completes on Q4_K_M, and the job `meta.base == "Q4_K_M"` — no crash. Fill the real peak into `docs/VERIFY_PHASE3.md` and tune `IMAGE_STUDIO_PLACE_Q5KS_BASE_VRAM_GB` if it diverges (shared with Task 3.3) | 🐧 pass on Linux, machine 2 (2026-12-11). Peak: touch-ups on Fill Q5_K_S at 1024×768 peaked at 9.2 and 10.4 GB on `nvidia-smi` with the default flags, and at 9.2 GB with `--highvram` (Fill Q5_K_S 8,031 MB loaded in full, 25 steps at 3.3 s/it, 174 s), against the 11.0 GB estimate; `base='Q5_K_S'`. Forced OOM: with `--highvram` and 7.5 GiB held (7,766 MiB), the same touch-up (the furnished modern room, a box on the floor, "a large leafy potted plant", seed 20261210) ran out of memory on Q5_K_S (`torch.OutOfMemoryError`); the log reads `staging touch-up: Q5_K_S OOM (...) -- freeing ComfyUI VRAM and retrying on Q4_K_M (flux1-fill-dev-Q4_K_M.gguf)`, Q4_K_M (6,749 MB) finished (2.8 s/it), and the job completed in 295 s with `meta.base == "Q4_K_M"`, `downgraded == true`, phase "Touch-up applied — Fill Q4_K_M (Q4_K_M fallback)", no crash. Both draw the same plant (3.4/255 apart inside the box, 0.08/255 outside). Card peak 15.93 GB with the hold. `IMAGE_STUDIO_PLACE_Q5KS_BASE_VRAM_GB` not changed (the estimate is above the real peak) |
| DV-158 | 3.5 | **Upscale genuinely unloads the Flux/Fill base FIRST on real hardware** when called from a WARM staging session (staging control base, Place My Furniture's Fill base, or touch-up's Fill base already resident) — the Task-3.5 "upscale runs without the Flux base loaded" done-when, confirmed with real gigabytes (the sandbox proves the Model-Manager ordering with mock engines; DV-138-style companion check, staging-session-specific rather than Task 2.4's generic "never loads" case) | Real mode: stage a room (control base resident), watch `nvidia-smi -l 1`, then `POST /api/image_studio/staging/upscale {"image": <staged>, "scale": 2}` | `nvidia-smi` shows the ~13-15GB Flux/Fill footprint drop to baseline BEFORE Real-ESRGAN's ~0.3-0.5GB footprint rises (never co-resident); the server log shows the control/Fill base's ComfyUI free-memory BEFORE `loading 'image_upscale'` | 🐧 pass on Linux, machine 2 (2026-12-11): upscale chained after a furnish and a touch-up in the same session (the Fill base `image_place` resident): the log shows `unloading 'image_studio' (image_place)` and ComfyUI `/free` before `loading 'image_upscale'`; on `nvidia-smi` (every 2 s) 8.1 GB → 0.16 GB → 0.80 GB (the upscaler) → 0.16 GB, never together. 10 s for 2× (2048×1536); phase "Upscaled 2× — Flux base not loaded". Edges crisper than bicubic; fabric texture smoothed |
| DV-159 | 3.7 | **The Phase-3 offline verify runs in REAL mode with the network cable OUT** (zero outbound requests): `scripts/verify_phase3.py` drives the whole staging journey on real Flux/ComfyUI/Wan engines and prints PASS. The sandbox runs it in mock mode (PASS 17 / 1 skip / 0 fail) proving the plumbing + the sequential/fallback/swap orchestration + the VRAM accounting; only real engines/gigabytes + the cable-out network isolation need the machine | On the production machine, network cable OUT, real mode (`set OFFLINE_AI_EXECUTION_MODE=real`): `python scripts\verify_phase3.py` | Prints `PHASE 3 OFFLINE VERIFY: PASS (17 passed, 1 skipped, 0 failed / 18 checks)`, exit code 0; no outbound network attempt anywhere in the run; the single SKIP is the intentionally out-of-scope Task-3.6 export (P3-15), not a failure | 🐧 partial on Linux, machine 3 (2026-12-15): `PHASE 3 OFFLINE VERIFY: PASS (16 passed, 2 skipped, 0 failed / 18 checks)`, exit 0, with `comfy`, `structure` and `vlm` real (Wan2.2 for the sweep), the offline switches set and the made staging photos (`--room`, `--exterior`, `--reference`, `--furniture`); 34 min, peak 14.53 GB VRAM (card, `measure.sh`), 22.2 GB RAM. Besides P3-15 (the export, out of scope), P3-08 skipped: the forced Q4_K_M fallback is a mock lever, so in real mode it points to `scripts/test_staging.py --expect-q4km` (DV-137, DV-145, DV-151, DV-157). Every picture and the sweep's clip looked at; P3-09 placed the sofa over a chair already in the script's mask box and it came out wrong (KI-161). The network was connected (not cut); the production machine's cable-out run is still owed (`BRINGUP_LOG.md` 2026-12-15, KI-148) |
| DV-160 | 3.7 | Leaving Image Studio wipes the staging session on the real machine: the temp uploads/results folder, the in-memory job, AND the per-upload structure-map cache are all gone on page exit (nothing survives a leave) | Real mode: run a structure + furnish job, then leave the product (the page-leave beacon, or `POST /api/session/wipe {"product_id":"image_studio"}`); check the temp dir, a job poll, and `GET …/structure/{key}/map/line` | The temp folder is gone, the job poll 404s, and the structure debug map 404s; VRAM drops to baseline (service-style immediate unload) — mirrors P3-17 with real engines resident | 🐧 pass on Linux, machine 2 (2026-12-11): after a furnish (structure maps cached, 21 files in `session_tmp/image_studio/`, the job poll and `GET …/structure/{key}/map/line` both 200), `POST /api/session/wipe {"product_id":"image_studio"}` (HTTP 200 in 0.10 s): the temp folder is gone, the job poll and the line map both 404, `loaded_models == []`, and the card fell from 10.1 GB to **0.16 GB within 6.6 s** (service-style immediate unload) |
| DV-161 | 3.7 | **Real peak VRAM < 16GB across the WHOLE Phase-3 journey**, and the committed VRAM table's "Real peak" column filled in (the sandbox reports the per-pass ESTIMATE peak ~15.5GB — the furnish/restyle/exterior geometry pass — not measured gigabytes) | Real mode at 1024px: watch `nvidia-smi -l 1` while running each staging step once (structure → furnish → restyle+reference → exterior → place → multi-view → sweep → touch-up → upscale); record each step's peak into `docs/VERIFY_PHASE3.md` §12 | Every step's measured peak < 16GB; the tightest are the geometry pass (~15.5GB est) and Place My Furniture (~13.5GB est / ~15.1GB would-be stacked); fill the table + reconcile the `IMAGE_STUDIO_*_VRAM_GB` estimates if they diverge | 🐧 partial on Linux (2026-12-11): every step measured so far is under 16 GB, on the bring-up pod (`--highvram`, 1024×768), recipes as of 2026-12-11. Structure 2.09–2.29 GB. Furnish and restyle (the Fill band) 11.16–11.29 GB, 11.52 GB with the LoRA. Exterior 14.49 GB, 14.81–15.04 GB with the LoRA. Place 10.17–10.88 GB (the BiRefNet cutout 2.38 GB). Multi-view 11.26–12.41 GB per angle. The VLM step 7.41 GB, stopped before FLUX loads. Filled into `docs/VERIFY_PHASE3.md` §12. Not measured: the camera sweep (Wan; DV-153/154), touch-up (DV-157) and upscale (DV-158) |
| DV-162 | 3.7 | **The FULL staging journey runs end-to-end OFFLINE on real engines** (the Definition of Done: "the full journey passes offline on the production machine"): upload → structure → furnish → restyle → exterior → Place My Furniture → multi-view → sweep → touch-up → upscale, all with the network out | Real mode, cable out: walk `docs/VERIFY_PHASE3.md` §2–§13 in the browser on one room photo | Every step completes with a plausible result, the VRAM meter swaps (never stacks) between steps, and the journey finishes with Release VRAM → baseline and a session wipe on exit — no network access at any point | ⬜ pending |
| DV-163 | 3.7 | Release VRAM returns the staging footprint to baseline on the REAL GPU from a warm staging session (the ~13–15GB control/Fill base freed on demand) | Real mode: stage a room (control base resident), click Release VRAM (or `POST /api/vram/release`), watch `nvidia-smi` | The ~13–15GB footprint drops to baseline within seconds; `loaded_models == []`, `estimated_vram_gb == 0` (mirrors DV-003/DV-013 from inside staging; P3-16) | 🐧 pass on Linux, machine 2 (2026-12-11): a furnish (Fill Q5_K_S `image_place`, 10.3 GB on the card, meter 13.5 GB), then `POST /api/vram/release` (HTTP 200 in 0.02 s), `nvidia-smi` read every 0.5 s: 10.1 GB until +6.5 s, 8.1 GB at +7.1 s, **0.16 GB from +7.6 s** (ComfyUI acts on `/free` at its next idle check); `/api/models/status` then `loaded_models == []`, `estimated_vram_gb == 0.0`, `active_product == None`. A second furnish in the same session reloaded and gave the identical picture (0.0/255) |
| DV-164 | 3.7 | **The ~13–15GB stacked cases confirmed on real hardware and TUNED if over budget:** the furnish/restyle/exterior geometry pass (~15.5GB est) and Place My Furniture (~13.5GB est / ~15.1GB would-be stacked) measured < 16GB; where a real peak exceeds budget, apply the documented resolution step-down / pass-ordering levers (`VERIFY_PHASE3.md` §12) and re-document the final settings + table | Real mode at 1024px: measure the geometry pass + the placement/identity passes on `nvidia-smi -l 1`; if any OOMs, step the working edge down (896/768) or confirm the Q4_K_M fallback catches it, then update the doc | Both stacked cases sit < 16GB with the sequential-pass split; any over-budget step is tuned (step-down / ordering) and the final settings + VRAM table in `VERIFY_PHASE3.md` are updated to match the measured reality | 🐧 pass on Linux (2026-12-11): the stacked cases are now one pass each, and all measured < 16 GB. Exterior's geometry pass (dev base + MistoLine + Union depth, est 15.5 GB) read 14.49 GB, and 14.81–15.04 GB with a LoRA (DV-135). Furnish and restyle moved to the Fill band recipe (Fill + Union depth, est 13.5 GB) and read 11.16–11.52 GB (KI-109). Place My Furniture is one blend pass (Fill + IP-Adapter, est 12.6 GB) and read 10.17–10.88 GB (KI-113). The reference pass is gone (KI-111). No step needed tuning down. The estimates stay conservative (owner's call); `VERIFY_PHASE3.md` §12 is updated |
| DV-165 | 3.7 | The geometry-fidelity lineart-overlay spot check on a REAL journey render: overlaying the structure line map on the staged output shows walls/windows/doors sitting ON the line-map edges (no drift). The sandbox proves only the alignment precondition (the render is sized to the line map) + writes the overlay artifact | Real mode: after the journey's furnish/restyle render, overlay the upload's line map (`GET …/structure/{key}/map/line`) at ~50% opacity on the staged result (or `scripts\staging_demo.py --out staged`) | The architectural lines in the staged render coincide with the line-map edges — geometry did not drift (complements DV-133's 6-photo matrix with the journey's own render); if drift, raise the fidelity default / control strength | 🐧 pass on Linux, machine 2 (2026-12-11): the empty room's M-LSD line map (`…/structure/{key}/map/line`, saved by `test_staging.py`) overlaid in red on two real staged results, the modern furnish (`sweep2/furnish_after.png`) and the industrial refine from the presets run: the ceiling line, both wall corners, the window frame and sill, the door frame and all its panels, the light switch and the skirting on both sides sit on the line-map edges, with no drift, above and inside the Fill band (from 45 % of the height down). The furniture covers the floor lines; the industrial refine adds a brick panel under the window inside the band. The overlay sheet is in `~/bringup_inputs/stage2/` (not in the repo) |
| DV-166 | 4.1 | **Done-when headline:** REAL `stabilityai/TripoSR` reconstructs a plausible mesh of a single object from one head-on photo (the sandbox `MockTripoSR` builds a placeholder UV-sphere blob; only real weights produce a real object mesh). Requires `tsr` + a CUDA torch build + the weights in the shared HF cache | On the GPU machine: `pip install` the TripoSR deps (see `requirements.txt` real-mode block), fetch the weights, flip `COMPONENT_MODE["triposr"]` to `"real"` (or `set OFFLINE_AI_EXECUTION_MODE=real`), then `python scripts\demo_image_3d.py` (or reconstruct via the Image-to-3D pane) on 3 object photos | Each photo yields a downloadable `.glb`/`.obj` whose geometry recognizably matches the photographed object (not a sphere); the mesh opens in a 3D viewer; TripoSR loads/unloads through the Model Manager (`image_to_3d`) with no download attempt | ➖ retired (2026-12-12: Image-to-3D removed) |
| DV-167 | 4.1 | Peak VRAM is ~6GB during REAL TripoSR reconstruction with NOTHING else resident (service policy), and returns to baseline after leaving Image Studio / Release VRAM (the sandbox shows only the ~6GB Model-Manager estimate + `loaded_models == ['image_to_3d']`; real gigabytes need the card) | Watch `nvidia-smi -l 1` (or the dashboard VRAM bar) while `scripts\demo_image_3d.py` reconstructs in real mode; then leave the product / click Release VRAM | Peak VRAM ~6GB during reconstruction with only TripoSR resident (the BiRefNet removal tool freed first); no CUDA OOM; VRAM drops to baseline within seconds of leaving the product — mirrors the sandbox's `est_vram_gb == 6.0`, `loaded == ['image_to_3d']` | ➖ retired (2026-12-12: Image-to-3D removed) |
| DV-168 | 4.1 | The REAL BiRefNet removal pre-pass produces a clean object cutout and TripoSR reconstructs the ISOLATED object (the sandbox mock removebg returns a content-independent placeholder, so the mock mesh's colours/shape don't reflect the real object) — the reuse of the Phase-2 `image_removebg` tool in the 3D pipeline works end to end on real engines | Real mode (both `comfy` and `triposr` real): reconstruct a photo of an object on a busy background; inspect the intermediate `cutout.png` in the per-job results dir and the final mesh | The cutout cleanly isolates the object (background gone), and the reconstructed mesh is of the object alone (no background geometry); confirms removal → reconstruction hand-off on real weights | ➖ retired (2026-12-12: Image-to-3D removed) |
| DV-169 | 4.1 | The interactive three.js turntable renders the exported `.glb` in the browser and makes ZERO network requests — it loads entirely from the LOCALLY BUNDLED three.js (`frontend/js/vendor/three/`) and an in-memory ArrayBuffer, with the network cable OUT (the sandbox proves the bundle exists, the page references only local paths, and the viewer uses `GLTFLoader.parse()` on in-memory bytes; the actual WebGL render + zero-network observation need a browser) | On the production machine with the network **physically disconnected**, open `http://127.0.0.1:8000/pages/image_studio.html` → Image-to-3D, reconstruct an object, and watch the browser DevTools **Network** panel while the turntable appears | The mesh auto-rotates and can be orbited/zoomed; the Network panel shows the three.js files served from `/js/vendor/three/…` (local 200s) and NO request to any external host (unpkg/cdn/threejs.org) and NO request to fetch the mesh (it is parsed from memory); the viewer works fully offline | ➖ retired (2026-12-12: Image-to-3D removed) |
| DV-170 | 4.1 | The exported `.glb` (primary) and `.obj` (alternative) open correctly in EXTERNAL 3D tools — the real-path export goes through `trimesh` (blind-authored), and interoperability with Blender / the Windows 3D Viewer / the Khronos glTF validator can only be confirmed off the sandbox (which validates GLB structure with its own `parse_glb`, not a real glTF loader) | Download a real reconstruction's `.glb` and `.obj`; open the `.glb` in the Khronos glTF Validator (or Windows "3D Viewer") and the `.obj` in Blender | Both load without errors and show the reconstructed object with its geometry (and colours where present); the glTF validator reports no structural errors — confirms the `trimesh` real-export path and cross-tool interoperability | ➖ retired (2026-12-12: Image-to-3D removed) |
| DV-171 | 4.2 | **Done-when headline:** with REAL MediaPipe FaceMesh (`COMPONENT_MODE["rppg"]="real"`), a STEADY, well-lit face clip yields a plausible resting BPM + a clean pulse waveform (the sandbox `MockFaceROI` averages a fixed geometric forehead/cheek box, so the ROI is only approximate; real landmarks track the actual face). Requires `pip install mediapipe` (CPU) | On the machine (GPU not needed — CPU), `pip install mediapipe`, flip `COMPONENT_MODE["rppg"]` to `"real"` (or `set OFFLINE_AI_EXECUTION_MODE=real`), then record a ~25s steady clip and `python scripts\demo_rppg.py` (or use the rPPG pane) | The steady clip yields a BPM in a plausible resting range (~50–90) with a clean periodic waveform; MediaPipe FaceMesh loads/unloads through the Model Manager (`rppg`); the ROI tracks the forehead/cheeks as the face moves slightly | ➖ retired (2026-12-08: rPPG heart rate removed) |
| DV-172 | 4.2 | **Real webcam capture in a browser** (getUserMedia + MediaRecorder) records a clip client-side and the estimate runs end to end — the sandbox verifies the pane, the Record/Upload tabs, the upload path, and the whole backend via `TestClient`/Playwright, but cannot drive a real camera | On the production machine with a webcam, open `http://127.0.0.1:8000/pages/image_studio.html` → rPPG, click **Start camera**, allow the permission, **Record 25s**, then **Estimate heart rate** | The camera preview appears, the 25s countdown records, the clip previews, and the estimate returns a BPM + waveform (or the honest "unreliable" result) — the webcam→MediaRecorder→upload→POS round-trip works in a real browser at `127.0.0.1` (a secure context, so getUserMedia is allowed) | ➖ retired (2026-12-08: rPPG heart rate removed) |
| DV-173 | 4.2 | Real **MediaRecorder webm/mp4 clips decode via opencv on Windows** — the sandbox synthesises `.mp4` (mp4v) test clips and decodes them, but the browser's webm (VP8/VP9) output and the Windows opencv/ffmpeg codec set need the real machine (opencv could not *encode* VP8 in the sandbox; decode of a real browser webm is unverified there) | Real mode: record a clip in the browser (webm) OR save one from the pane, then confirm the backend decodes it — check the job completes with a frame count / duration in the meta (not a "could not read the clip" error) | The uploaded webm/mp4 decodes to the expected number of frames at the expected fps; if a codec is missing on Windows, install the ffmpeg build documented in `docs/INSTALL_OFFLINE.md` and re-confirm | ➖ retired (2026-12-08: rPPG heart rate removed) |
| DV-174 | 4.2 | **rPPG accuracy + the signal-quality gate thresholds tuned against REAL captures** — POS's accuracy is light/motion/skin-tone-sensitive (the risk row), and the sandbox proves the *plumbing + the gate LOGIC* on synthetic clips, not real-world accuracy. The `RPPG_MAX_MOTION` / `RPPG_MIN_SNR_DB` / brightness thresholds are first-guess defaults to reconcile | Real mode: record steady clips across a range of people, skin tones, and lighting; compare the estimated BPM to a reference (a fingertip pulse-oximeter or counted pulse); record which clips are (correctly) flagged unreliable | On good clips the BPM is within a few BPM of the reference; genuinely bad clips (motion/dim/uneven light) are flagged unreliable rather than returning a wrong number; tune the `OFFLINE_AI_RPPG_*` thresholds so the gate matches real behaviour, and re-confirm the "wellness/novelty, not medical" framing holds (never presented as accurate) | ➖ retired (2026-12-08: rPPG heart rate removed) |
| DV-175 | 4.2 | **ZERO VRAM during a real rPPG estimate** confirmed on the GPU meter — rPPG is CPU-only (MODEL_TABLE `rppg`, 0GB), and the sandbox shows the 0GB Model-Manager estimate + `loaded_models==['rppg']`; the real `nvidia-smi` reading confirms the meter never moves | Real mode: watch `nvidia-smi -l 1` (or the dashboard VRAM bar) while `scripts\demo_rppg.py` (or the pane) runs an estimate on a 25s clip | VRAM stays flat at baseline throughout the estimate (no GPU allocation at all) — mirrors the sandbox's `est_vram_gb == 0.0`, `loaded == ['rppg']`; confirms rPPG adds no GPU load | ➖ retired (2026-12-08: rPPG heart rate removed) |
| DV-176 | 4.3 | **Done-when headline:** `scripts\verify_phase4.py` → **PASS (8 passed, 0 failed)** in **real** mode with the network **physically disconnected** — the phase-closing gate itself (mirrors DV-159/DV-125/DV-068/DV-037), plus the session-wipe check (P4-07) re-confirmed on the real filesystem | Pull the Ethernet cable / disable Wi-Fi, `set OFFLINE_AI_EXECUTION_MODE=real` (TripoSR weights + optionally MediaPipe present), then `python scripts\verify_phase4.py` | All 8 checks print `[PASS]`, exit code 0, and no outbound network call is made anywhere in the run; leaving Image Studio after a reconstruction leaves no temp files behind | ➖ retired (2026-12-12: Image-to-3D removed) |
| DV-177 | 4.3 | Every **hand-eyeball item** in `docs/VERIFY_PHASE4.md` §2–§4 confirmed live on the production machine (the mesh recognizably matches the photographed object, the turntable orbits smoothly in a real browser, the waveform reads as a real pulse, both disclaimers are visibly rendered in the pane — not just present on the API `meta`) | Walk `docs/VERIFY_PHASE4.md` §2–§4 in the browser at `http://127.0.0.1:8000/pages/image_studio.html`, network out | Every checkbox ticked; nothing in the pane silently falls back to a placeholder | ➖ retired (2026-12-12: Image-to-3D removed) |
| DV-178 | 4.3 | The **committed VRAM table** (`docs/VERIFY_PHASE4.md` §7) has its "Real peak VRAM" column filled in, and confirms TripoSR's ~6GB peak on the real card (rPPG was removed on 2026-12-08) (the sandbox reports only the `MODEL_TABLE` ESTIMATE, not measured gigabytes) | Real mode: watch `nvidia-smi -l 1` while running §3 (Image-to-3D) then §4 (rPPG) once each | TripoSR's measured peak is ~6GB with nothing else resident; rPPG's measured peak is exactly the CPU-only baseline (no GPU allocation at all); fill in `docs/VERIFY_PHASE4.md` §7 with the real figures | ➖ retired (2026-12-12: Image-to-3D removed) |
| DV-179 | 5.1 | **A genuine PHYSICAL microphone** on the production Windows machine records cleanly through the shared recorder component (`frontend/js/recorder.js`) — the sandbox already proves the real getUserMedia→MediaRecorder→data-URL→POST pipeline end to end (a headless-Chromium Playwright run with `--use-fake-device-for-media-stream` recorded a genuine `audio/webm;codecs=opus` clip from Chromium's synthetic audio device on Clone Voice AND Convert Voice, staged it, and round-tripped it through `POST /api/audio_studio/clone` / `/convert` to a saved voice / a job result — this is stronger evidence than a plumbing-only mock, but a synthetic tone is not a real voice), so what's left is a REAL mic + a REAL spoken voice | On the production machine with a real microphone, open `http://127.0.0.1:8000/pages/audio_studio.html` → Clone Voice, click **Record**, allow the permission prompt, speak for ~6s, **Stop**, name it, **Save voice** — then use it from Text→Speech once Task 5.2 lands | The permission prompt appears and is granted; the countdown times out or Stop works; the preview `<audio>` plays back the real spoken voice; **Save voice** succeeds and the voice appears in the saved list; repeat once on another recorder instance (Transcribe, or Make Music's vocal; Convert Voice's left with the tab on 2026-12-12) | ⬜ pending |
| DV-180 | 5.1 | **Cross-browser MediaRecorder compatibility** on the production machine — only headless Chromium was exercised in the sandbox; Firefox natively records `audio/ogg` (not `audio/webm`) and Safari's MediaRecorder support/mimeTypes differ, and `recorder.js`'s `MediaRecorder.isTypeSupported` fallback chain (`audio/webm` → `audio/ogg` → browser default) is blind-authored against MDN docs, never exercised against a real non-Chromium engine | On the production machine (or any Windows box), open Audio Studio in Firefox and (if installed) Edge/Safari-on-Windows-equivalent; record a clip on Clone Voice in each and confirm it stages, previews, and saves | Every tested browser's "Record" produces a playable staged clip and a successful **Save voice** — confirms the mimeType fallback chain actually degrades gracefully outside Chromium, or names which browser needs a fix | ⬜ pending |
| DV-181 | 5.2 | **Real XTTS-v2 loads offline via the Model Manager (~4-6GB) and synthesizes intelligible speech in ALL 7 languages** (en/es/fr/de/ru/zh/ja) — the sandbox proves the whole pipeline (chunk→render→concat, lazy-load, session voice library) with a mock tone keyed on language/voice/engine; only real weights produce real speech | Real mode (`set OFFLINE_AI_EXECUTION_MODE=real`, or flip `COMPONENT_MODE["tts"]="real"`) with `coqui-tts` + the `coqui/XTTS-v2` weights in the shared HF cache: `python scripts\demo_tts.py` (or Text→Speech in the browser), one sentence per language | Each language produces a natural, intelligible clip in that language; XTTS loads/unloads through the Model Manager (`tts`, ~4-6GB) with NO download attempt (`HF_HUB_OFFLINE=1` holds) | ⬜ pending |
| DV-182 | 5.2 | **A cloned voice sounds like the ~6s reference** (real XTTS-v2 zero-shot cloning fidelity) — the sandbox proves the reference clip flows through and deterministically changes the output, but a tone is not a voice | Real mode: Clone Voice → record/upload a ~6s clean reference → **Save voice**; then Text→Speech with that saved voice; compare to the reference speaker (optionally in several of the 7 languages) | The synthesized speech is recognizably the reference speaker's timbre, and cross-language cloning carries the voice into other languages | ⬜ pending |
| DV-183 | 5.2 | **Long multi-page narration chunked at sentence boundaries + concatenated has no audible seams / natural pacing** at the real XTTS rate — the sandbox proves the chunk COUNT, concatenation LENGTH, and one-valid-WAV output; only real audio reveals seam/pacing quality | Real mode: synthesize a multi-paragraph page (hundreds of words) via Text→Speech and listen across the chunk joins | The narration flows naturally across chunk boundaries (the `AUDIO_STUDIO_TTS_CHUNK_GAP_S` gap reads as a natural pause, not a glitch or clipped word); total length matches the script | ⬜ pending |
| DV-184 | 5.2 | **Peak VRAM ~4-6GB while XTTS-v2 is resident, back to baseline on Release VRAM / leaving Audio Studio** (service policy) — the sandbox shows only the 5GB `MODEL_TABLE` estimate; real gigabytes need the card | Real mode: watch `nvidia-smi -l 1` (or the dashboard VRAM bar) while synthesizing, then click Release VRAM / leave the product | Peak VRAM ~4-6GB during synthesis with no CUDA OOM; drops to baseline within seconds of Release VRAM or product-leave; a second synth lazy-reloads it | ⬜ pending |
| DV-185 | 5.2 | **The optional Higgs Audio v2 pack loads and the Model Manager swaps XTTS out FIRST on the real card** — the two never co-reside (~14GB Higgs vs ~5GB XTTS would bust 16GB). The sandbox proves the swap ORDER + bookkeeping (`loaded_models` goes `['tts']`→`['tts_emotional']`→`['tts']`); real gigabytes + real Higgs audio need the box | Real mode with `OFFLINE_AI_AUDIO_STUDIO_HIGGS_ENABLED=1` and the `bosonai/higgs-audio-v2-*` weights present: synthesize with `engine="higgs"` while watching the server log + `nvidia-smi` | The log shows XTTS unloaded before Higgs loads; `nvidia-smi` shows XTTS's VRAM drop then a Higgs peak < 16GB; Higgs yields richer emotional narration; switching back to XTTS unloads Higgs first | ⬜ pending |
| DV-186 | 5.2 | **A browser-recorded reference clip (webm/opus, ogg, m4a) decodes for real cloning** — the sandbox mock hashes the clip's bytes (format-agnostic) and defers real audio decoding to XTTS's ffmpeg/torchaudio path | Real mode: Clone Voice → **Record** (a real `MediaRecorder` `audio/webm;codecs=opus` clip) → **Save voice** → Text→Speech with that voice; repeat with a `.wav` and an `.m4a` upload | XTTS loads each compressed reference without a decode error and clones from it; if a codec is unsupported the failure is a clean message, not a crash | ⬜ pending |
| DV-187 | 5.3 | **Done-when headline: a genuine ~10-minute spoken-word file transcribes via REAL faster-whisper large-v3 with ACCURATE content and correct timestamps** through the Audio Studio Transcribe tab (shares the same underlying model/registration as DV-021, which is scoped to Knowledge-Base ingestion; this row is the Transcribe tab's own user-facing proof, and specifically the 10-MINUTE-length claim) — the sandbox mock proves the timestamp/segment MATH is exactly right over a real 600s clip (via `scripts/demo_stt.py`), using fabricated placeholder text; only real weights produce real speech recognition | Real mode (`set OFFLINE_AI_EXECUTION_MODE=real`; whisper loads from the offline HF cache): on Audio Studio's Transcribe tab (or `POST /api/audio_studio/transcribe`), upload/record a genuine ~10-minute spoken-word audio or video file | The returned segments' text is a plausible transcription of the real spoken words (not placeholder text), with correct, monotonically increasing `{start,end}` timecodes spanning the whole ~10 minutes; whisper loads/unloads through the Model Manager (`stt`) with no download attempt | ⬜ pending |
| DV-188 | 5.3 | **Done-when headline: the exported `.srt`, from a REAL transcription, loads in a real video player and displays subtitles in sync with the actual spoken words** — the sandbox proves the export is syntactically valid SubRip (round-tripped through an independent parser in `scripts/demo_stt.py` / `tests/test_stt.py`), which is necessary but not sufficient; real playback/sync needs real content + a real player | Real mode: transcribe a real video (or a video + companion audio) via Transcribe, click **Download .srt**, then open the source video in VLC (or any subtitle-aware player) with the `.srt` loaded alongside it (same filename stem, or loaded manually) | Subtitles appear in sync with the real speech, phrase by phrase, at the correct times — confirms the SRT format is correctly consumed by real player software, not just syntactically well-formed | ⬜ pending |
| DV-189 | 5.3 | **Real language auto-detection accuracy** across multiple languages via faster-whisper — the sandbox mock "detects" via a deterministic hash of the clip's bytes cycling through a fixed 10-code list (`en/es/fr/de/ru/zh/ja/pt/it/ko`), proving the HINT-vs-AUTO-DETECT plumbing (a hint pins the result; omitting it varies with content; `language_probability` distinguishes the two) but not real acoustic language identification | Real mode: transcribe short clean speech samples in several of the 7 languages the hint picker offers, once with no hint (auto-detect) and once with the matching hint | Auto-detect correctly identifies each sample's actual spoken language with a high `language_probability`; the hinted runs match exactly (a hint always pins, regardless of content) | ⬜ pending |
| DV-190 | 5.3 | **A real video file's audio track transcribes correctly straight from the container** — real faster-whisper decodes audio via its bundled PyAV with NO separate extraction step (§5.2 "video — extract audio track"); the sandbox's synthetic `.mp4` (a bare `ftyp` box, no real moov/audio data) can only prove the upload is ACCEPTED and `probe_duration`'s ffprobe/OpenCV-less fallback kicks in cleanly (confirmed in the sandbox: `ffprobe`'s "moov atom not found" is caught and it falls back to the configured default duration) — not real decode | Real mode: upload a genuine `.mp4`/`.mov`/`.webm` video WITH a speech audio track via Transcribe | The video's spoken audio transcribes correctly with accurate timestamps, exactly as a bare audio file would — no separate extraction step, no decode error | ⬜ pending |
| DV-191 | 5.3 | **Peak VRAM ~2-3GB while whisper is resident via Transcribe, back to baseline on Release VRAM / leaving Audio Studio, AND the idle sweep frees REAL VRAM after the ~5-minute service window with no user action** — mirrors DV-184 (TTS) / DV-007 (the idle-sweep template); the sandbox proves the exact idle-unload MECHANISM with a fake clock (`tests/test_stt.py::test_stt_unloads_after_the_service_idle_window`, `scripts/demo_stt.py` §8) and the Model-Manager estimate; real gigabytes + real wall-clock timing need the card | Real mode: watch `nvidia-smi -l 1` (or the VRAM bar) while transcribing, then (a) click Release VRAM / leave Audio Studio, and (b) separately, transcribe once then leave the machine idle and watch the bar unattended | Peak VRAM ~2-3GB during transcription with no CUDA OOM; drops to baseline within seconds of (a); for (b), VRAM drops to baseline ~5 minutes after the last transcription with NO user action, server log shows `idle sweep: 'audio_studio' expired -- models unloaded` | ⬜ pending |
| DV-192 | 5.3 | **Design check, not just a hardware gap:** Transcribe and Text→Speech share the SAME Audio-Studio product id, so acquiring `stt` while `tts` is already resident does NOT trigger a swap (unlike XTTS↔Higgs, Task 5.3 does not force whisper and XTTS to be mutually exclusive) — confirm real, combined VRAM (~5-6GB XTTS + ~2-3GB whisper ≈ 7.5-9GB) genuinely stays comfortably under the 16GB budget when a user does Text→Speech then Transcribe (or vice versa) without leaving the product, and decide whether Phase 5's "one engine at a time" VRAM-budget note (`PHASE_5_AUDIO_STUDIO.md` header) requires an explicit swap once ACE-Step (Task 5.5, ~3.5GB) also lands (RVC, Task 5.4, was removed on 2026-12-12) | Real mode: watch `nvidia-smi -l 1`, use Text→Speech then Transcribe (both resident together), note peak combined VRAM; repeat once ACE-Step is real and check the three-way stacked worst case | Two-engine co-residence (TTS+whisper) measured comfortably under 16GB confirms today's design is safe; if the three-engine worst case (once 5.5 lands) is found to approach the ceiling, add a general one-audio-engine-at-a-time swap (generalizing `tts.acquire_engine`'s XTTS↔Higgs pattern) before Phase 9 acceptance | ⬜ pending |
| DV-193 | 5.3 | **faster-whisper's real `WhisperModel.transcribe(..., language=hint, word_timestamps=False)` call + `info.language`/`info.language_probability` attributes**, blind-authored from the documented API (`backend/knowledge_base/ingest.py`'s `WhisperTranscriber.transcribe`), reconciled against the actually-installed faster-whisper version — mirrors the "blind-authored … reconciled in Phase 8" pattern already applied to `RealXTTS`/`RealHiggs` | Real mode: `python -c "from faster_whisper import WhisperModel; m = WhisperModel('large-v3'); segs, info = m.transcribe('sample.wav', language='es'); print(info.language, info.language_probability, next(iter(segs)))"` and compare against a `language=None` (auto-detect) call on the same file | Both calls succeed with the exact attribute names assumed in `ingest.py` (`info.language`, `info.language_probability`, `seg.start`/`seg.end`/`seg.text`); the hinted call's `info.language == "es"`; adjust `ingest.py` if the installed version's API differs | ⬜ pending |
| DV-194 | 5.4 | **Done-when headline: a REAL RVC SPEECH conversion with a pretrained voice produces clean, intelligible output** (the source words in the target voice's timbre) — the sandbox proves the whole path (Speech profile → RMVPE + index rate, model resolution, the source clip flowing through, the ~4GB Model-Manager load) with a placeholder tone keyed on source/model/profile/transpose; only real weights produce real converted speech | Real mode (`set OFFLINE_AI_EXECUTION_MODE=real`, RVC installed per `docs/RVC_SETUP.md` with a pretrained voice `.pth`+`.index` in `voice_models/`): Convert Voice → Speech → record/upload a clip → pick the voice → Convert (or `POST /api/audio_studio/convert`) | The converted clip is intelligible and recognizably the target voice's timbre; RVC loads/unloads through the Model Manager (`voice_conversion`) with NO download attempt (`HF_HUB_OFFLINE=1` holds) | ➖ retired (2026-12-12: Convert Voice (RVC) removed) |
| DV-195 | 5.4 | **Done-when headline: a REAL RVC SINGING conversion (RMVPE + tuned index) produces clean sung output** with accurate pitch tracking through sustained/vibrato notes — the risk row "singing pitch (RMVPE + tuned index)". The sandbox proves the toggle switches the profile (singing = RMVPE, index 0.75 > speech 0.5, recorded in the result meta) but a tone is not singing | Real mode: Convert Voice → Singing → a sung clip → pick the voice → Convert; compare pitch/naturalness against the same clip converted in Speech mode | The sung output tracks the melody without the "muted"/off-pitch artefacts RMVPE exists to prevent; the tuned higher index rate audibly binds it closer to the target voice than Speech mode does; transpose shifts the octave cleanly for a voice whose range differs from the source | ➖ retired (2026-12-12: Convert Voice (RVC) removed) |
| DV-196 | 5.4 | **Peak VRAM ~4GB while RVC conversion is resident, back to baseline on Release VRAM / leaving Audio Studio** (service policy) — the sandbox shows only the 4GB `MODEL_TABLE` estimate; real gigabytes need the card | Real mode: watch `nvidia-smi -l 1` (or the dashboard VRAM bar) while converting, then click Release VRAM / leave the product | Peak VRAM ~4GB during conversion with no CUDA OOM; drops to baseline within seconds of Release VRAM or product-leave; a second conversion lazy-reloads it | ➖ retired (2026-12-12: Convert Voice (RVC) removed) |
| DV-197 | 5.4 | **Done-when headline: a (short) REAL RVC training run completes and its produced model converts** — the sandbox proves the FULL orchestration (dataset build, the multi-step subprocess pipeline, epoch/loss parsing, the exclusive lock, `.pth`+`.index` publish to the library, then converting with the trained model) via `scripts/mock_rvc_train.py`; only real training produces a usable voice | Real mode with a ~10-min clean dataset: Convert Voice → Train a voice → upload clips → Start training; when it completes, pick the new model and convert a clip | Training runs the RVC pipeline to completion, publishes a downloadable `.pth`+`.index` to `voice_models/`, and a conversion with that model reproduces the trained speaker's voice; the run holds the GPU exclusively (a concurrent submit elsewhere 503s) and releases it on completion | ➖ retired (2026-12-12: Convert Voice (RVC) removed) |
| DV-198 | 5.4 | **The blind-authored RVC TRAINING pipeline command shapes** (`voice_convert.build_real_commands`: `preprocess.py`, `extract/extract_f0_rmvpe.py`, `extract_feature_print.py`, `train.py` with `-e/-sr/-f0/-bs/-te/-se/-pg/-pd/-l/-c/-sw/-v`) reconcile against the pinned RVC checkout — arg names/positions have shifted across RVC versions (`01_SANDBOX_WORKFLOW.md` §5 blind-authoring) | Real mode: run `training_runs/rvc/<job-id>/train_command.txt` step-by-step by hand against the installed RVC, or run a real training and read `train.log` | Each step runs without an "unrecognized argument"/path error and produces its expected outputs (sliced dataset, f0/feature `.npy`s, the `.pth`); fix any arg drift in `build_real_commands` (all env-overridable, no other code touched) | ➖ retired (2026-12-12: Convert Voice (RVC) removed) |
| DV-199 | 5.4 | **The blind-authored RVC CONVERSION interface** (`RealRVC`: `configs.config.Config`, `infer.modules.vc.modules.VC`, `VC.get_vc(model)`, and `VC.vc_single(**_VC_SINGLE_PARAMS)` — the 12-arg keyword order pinned from the repo) reconciles against the installed RVC version — mirrors the "blind-authored … reconciled in Phase 8" pattern applied to `RealXTTS`/`RealHiggs`/whisper | Real mode: `engines/rvc/env/Scripts/python -c "from infer.modules.vc.modules import VC; from configs.config import Config; vc=VC(Config()); vc.get_vc('<model>.pth'); print(vc.vc_single(0,'in.wav',0,None,'rmvpe','<index>','',0.75,3,0,0.25,0.33)[0])"` | The imports resolve, `get_vc` swaps the model in, and `vc_single` returns `(info, (sr, int16_waveform))` with the exact keyword order in `_VC_SINGLE_PARAMS`; adjust `RealRVC._convert_to_wav` / `_VC_SINGLE_PARAMS` if the installed version's signature differs | ➖ retired (2026-12-12: Convert Voice (RVC) removed) |
| DV-200 | 5.4 | **The in-process FAISS `.index` build** (`voice_convert._build_index_real`: concatenate the step-3 HuBERT feature `.npy`s → `IVF{n},Flat` → train/add/write) produces a retrieval index RVC conversion actually uses — blind-authored from RVC's `train_index`, reconciled against the installed faiss + RVC feature layout (`3_feature768` for v2) | Real mode: after a real training run, confirm a `<id>.index` was written and that converting with `index_rate>0` measurably changes the timbre vs `index_rate=0` | A non-empty `.index` is built (or a clean "published without index" warning if faiss/features are absent — conversion still works index-free); with the index present, a higher index rate binds the output closer to the target voice | ➖ retired (2026-12-12: Convert Voice (RVC) removed) |
| DV-201 | 5.4 | **RVC installs + loads fully OFFLINE and the exclusive-lock abort frees REAL VRAM** — the sandbox proves the preflight (`_rvc_conversion_missing`/`_rvc_training_missing` list the exact missing assets) and the Release-VRAM→unloader→subprocess-abort chain with the mock trainer; real install + real GPU abort need the box | Real mode: with RVC + assets present, convert and train with the network disconnected; start a training run and click **Release VRAM** mid-run while watching `nvidia-smi` | No download attempt at conversion or training time (`HF_HUB_OFFLINE=1` holds); Release VRAM aborts the live training subprocess and drops VRAM to baseline within seconds; a missing asset yields the readable preflight 503 (not a mid-job crash) | ➖ retired (2026-12-12: Convert Voice (RVC) removed) |
| DV-202 | 5.5 | **Done-when headline: a REAL ACE-Step text→music INSTRUMENTAL produces a listenable track** — the sandbox proves the whole path (prompt validation, the ~3.5GB Model-Manager service load, duration control, the result registry) with a placeholder tone keyed on prompt/seed; only real weights make real music | Real mode (`set OFFLINE_AI_EXECUTION_MODE=real` or flip `COMPONENT_MODE["music"]="real"`, ACE-Step installed + weights in the HF cache via `scripts/download_all.py`): Make Music → prompt only → Generate (or `POST /api/audio_studio/music`) | The clip is coherent instrumental music matching the prompt's genre/mood; ACE-Step loads/unloads through the Model Manager (`music`) with NO download attempt (`HF_HUB_OFFLINE=1` holds) | ⬜ pending |
| DV-203 | 5.5 | **Done-when headline: REAL text+lyrics→SUNG vocals, with the structure tags respected** — the sandbox proves lyrics/tag parsing (`structure_tags`), the sung-vs-instrumental branch, and that the tags reach the engine; a tone is not singing | Real mode: Make Music → prompt + lyrics with `[verse]`/`[chorus]` tags → Generate | The output has intelligible sung vocals following the lyrics, and the `[verse]`/`[chorus]` structure is audible in the arrangement; instrumental-only (the `instrumental` flag) produces backing with no vocals | ⬜ pending |
| DV-204 | 5.5 | **The reference-audio "+reference voice (approximate)" path steers the output** — the sandbox proves the reference clip flows through to the engine (the mock's pitch shifts with it; `ref_audio_input`/`ref_audio_strength` are set), but real audio2audio conditioning needs the weights | Real mode: Make Music → prompt + a reference clip → Generate; compare against the same prompt with no reference | The generated audio audibly approximates the reference's style/voice/feel (not a copy — ACE-Step's audio2audio is approximate, per §5.3); raising `AUDIO_STUDIO_ACE_REF_AUDIO_STRENGTH` binds it closer | ⬜ pending |
| DV-205 | 5.5 | **Peak VRAM <4GB while ACE-Step is resident, back to baseline on Release VRAM / leaving Audio Studio** (service policy) — the sandbox shows only the 3.5GB `MODEL_TABLE` estimate; real gigabytes need the card | Real mode: watch `nvidia-smi -l 1` (or the dashboard VRAM bar) while generating, then click Release VRAM / leave the product | Peak VRAM <4GB during generation with no CUDA OOM; drops to baseline within seconds of Release VRAM or product-leave; a second generation lazy-reloads it | ⬜ pending |
| DV-206 | 5.5 | **Done-when headline: the iterative ops work on a REAL prior result** — retake (a new seed audibly differs), repaint (regenerate only the `[start,end)` range, the rest intact), extend (the track lengthens). The sandbox proves the FULL orchestration (the result registry, src-audio hand-off, range/duration handling) and that repaint changes ONLY its range / extend genuinely lengthens (real byte-level splicing in the mock); only real weights make the regenerated audio musical | Real mode: Generate a track, then use Retake, Repaint (pick a range), and Extend on it | Retake yields a plausibly different arrangement of the same brief; repaint changes only the selected seconds and blends at the seams; extend continues the piece coherently; each op's result chains (a further op runs on it) | ⬜ pending |
| DV-207 | 5.5 | **The blind-authored ACE-Step pipeline interface** (`RealACEStep`: `acestep.pipeline_ace_step.ACEStepPipeline(checkpoint_dir, device_id, dtype, torch_compile, cpu_offload)` construction, and the `__call__` kwargs pinned in `_ACE_CALL_PARAMS` — `task` ∈ {text2music, retake, repaint, extend}, `manual_seeds`/`retake_seeds`/`retake_variance`, `repaint_start`/`repaint_end`/`src_audio_path`, `ref_audio_input`/`ref_audio_strength`/`audio2audio_enable`) reconciles against the installed checkout — mirrors the "blind-authored … reconciled in Phase 8" pattern applied to `RealXTTS` | Real mode: run one of each op and read the ACE-Step call; or `python -c "from acestep.pipeline_ace_step import ACEStepPipeline"` then inspect `__call__`'s signature | The construction + `__call__` kwargs match the installed `acestep`; the output-path handling (`_first_output_path`) returns the produced WAV; fix any arg drift in `_build_kwargs`/`_ACE_CALL_PARAMS` (all env-overridable, no other code touched) | ⬜ pending |
| DV-208 | 5.5 | **The vocal MIX decodes a REAL compressed recorded vocal (webm/opus) via ffmpeg** — the sandbox proves the entire mix DSP (`audio_io.mix_wav_over_bed`: decode, resample, loudness-normalize, duck, sum at the offset) for real on WAV, and the pure-DSP-over-an-existing-track path loads no model; only decoding the browser's webm/opus recording needs ffmpeg+pydub (`music._decode_compressed_to_wav`) | Real mode with ffmpeg on PATH + `pydub` installed: Make Music → Add my vocal → **record** a vocal (webm) → Mix; also confirm a `.wav` upload mixes with neither installed | The recorded webm/opus vocal decodes and mixes (loudness-matched, at the chosen offset); with ffmpeg/pydub absent a `.wav` upload still mixes and a recording yields the clear "needs ffmpeg" 422 (not a crash) | ⬜ pending |
| DV-209 | 5.6 | **Done-when headline: `scripts/verify_phase5.py` passes in REAL mode with the network physically OUT** — the sandbox proves the whole journey (all 7 TTS languages, Clone Voice from a ~6s reference, Transcribe with timestamps+srt, all three Make Music flows, the engine-swap chain, idle unload, Release VRAM, session wipe) for real against the routing/Model-Manager/idle-policy/session code paths; only real weights + a real disconnected cable prove it end to end | On the production machine: physically disconnect the network, `set OFFLINE_AI_EXECUTION_MODE=real`, `python scripts\verify_phase5.py` | Prints `PHASE 5 OFFLINE VERIFY: PASS (13 passed, 0 failed / 13 checks)`; zero outbound network requests throughout; leaving Audio Studio (or a page exit) wipes the saved voice library, every job, and every tab's temp uploads/results (a later job poll 404s) | ⬜ pending |
| DV-210 | 5.6 | **DV-192's design gap is now FIXED in code by this task, confirmed with REAL engines/VRAM**: Text→Speech, Transcribe and Make Music share one product id, so before this task only the XTTS↔Higgs pair swapped correctly — Transcribe-after-TTS left `tts`+`stt` both resident (7.5GB, confirmed empirically). `config.AUDIO_STUDIO_ENGINE_KEYS` + each engine's `acquire*()` now swap out any OTHER resident Audio-Studio engine first (generalizing the XTTS↔Higgs pattern to STT/ACE-Step too); the sandbox proves the swap ORDER from the Model Manager's own log lines (`scripts/verify_phase5.py` P5-09 — "swapping engine -- unloading [...] before loading '...'", the excerpt committed in `docs/VERIFY_PHASE5.md` §8) with XTTS→whisper→ACE-Step never stacking; only the REAL nvidia-smi numbers during each transition remain hardware-only | Real mode: watch `nvidia-smi -l 1` while doing Text→Speech → Transcribe → Make Music in sequence WITHOUT leaving Audio Studio between them | Each transition's VRAM visibly drops to baseline then rises to the next engine's footprint (never stacking two engines), matching the mock's `loaded_models` sequence `['tts']`→`['stt']`→`['music']`; the server log shows the same swap lines with real engine names | ⬜ pending |

## Task 0.1 — Repository skeleton + config

No hardware-, model-, or GPU-dependent checks in this task. Everything in
its "Done when" (directory tree matches the design doc; `python -c
"import backend.config"` runs and prints the resolved paths) runs and is
verified directly in the sandbox. No rows added.

## Task 0.2 — FastAPI app + static dashboard shell

Everything in this task's sandbox-tier "Done when" is verified directly
in the sandbox: `uvicorn backend.main:app` served the dashboard on
`127.0.0.1:8000`; all six tiles render (confirmed with a headless
Chromium run via Playwright); clicking a tile POSTs `/api/products/{id}
/activate` then navigates to its stub page under `frontend/pages/`; the
Playwright network log showed only `127.0.0.1:8000` requests, i.e. zero
external network requests. `pytest tests/test_main.py` covers the API
contract (24/24 tests green, full suite).

The one deferred item is `start_offline_ai.bat` itself (row DV-001
above) — it is Windows batch calling `env\Scripts\activate.bat` and
`uvicorn`, which cannot run in this Linux sandbox and was authored blind
per `dev_phases/01_SANDBOX_WORKFLOW.md` §5.

## Task 0.3 — Resource monitor + live meters + Release VRAM button (frontend half)

Verified directly in the sandbox: `GET /api/resources` returns
`{vram: {used_gb, total_gb}, ram: {used_gb, total_gb}}`; RAM numbers are
real `psutil` readings (confirmed live and changing across two polls 2s
apart). This Linux sandbox has no NVIDIA driver, so `pynvml.nvmlInit()`
fails and `get_vram()` falls back gracefully to the documented dev/mock
path (`0.0` used against the production card's `16.0`GB capacity,
optionally sourced from the Model Manager's estimated usage once Task
0.4 exposes it) — exactly the "no-GPU case for dev" the task asks for,
and the mock-resource-monitor behavior specified in
`dev_phases/01_SANDBOX_WORKFLOW.md` §2. `pytest` covers both branches of
`get_vram()` (real-pynvml-reading and no-GPU-fallback) with a fake NVML
module standing in for the driver, plus byte→GB conversion, plus every
`_query_gpu_vram_via_pynvml()` failure mode (absent module, init
failure, no device). `POST /api/vram/release` is a stub returning
`{"status": "ok"}` per the task's own instructions — the real
`model_manager.release_all()` wiring is Task 0.4.

A headless-Chromium (Playwright) run against the live server confirmed:
the VRAM/RAM bars render and update on the dashboard *and* on every
product stub page (`text_hub.html`, `knowledge_base.html` checked
directly, same markup/scripts on all six); the Release VRAM button is
enabled (no longer the Task 0.2 disabled placeholder), POSTs on click,
and flashes "Released!" before reverting; zero external network
requests were made (dashboard load + button click both stayed on
`127.0.0.1:8000`). `pytest tests/test_resource_monitor.py` and the
Task-0.3 additions to `tests/test_main.py` cover the same contract
(38/38 tests green, full suite).

Deferred to Phase 8 (rows DV-002, DV-003 above): confirming the real
`pynvml` reading against `nvidia-smi` on the actual 16GB NVIDIA card, and
confirming Release VRAM drops the bar to baseline once Task 0.4 wires it
to a real `release_all()` — both require hardware this sandbox does not
have.

## Task 0.4 — Model Manager core

Verified directly in the sandbox (mock mode, per
`dev_phases/01_SANDBOX_WORKFLOW.md` §2 the Model Manager itself runs
**for real** here — only the engine touchpoints are mocks):
`pytest tests/test_model_manager.py` simulates two fake products over a
fake MODEL_TABLE covering all three serving kinds and asserts
one-product-at-a-time (every unload of product A strictly precedes any
load of product B in the recorded event log), idempotent re-acquire,
release-all in the task-spec order (in-process unloaders →
`torch.cuda.empty_cache()` → ComfyUI free-memory → llama-server stop),
the graceful-stop→hard-kill fallback, failure isolation (a raising
unloader never aborts the rest of a release), and thread-safety (8
threads × 25 alternating acquires replayed against the single-owner
invariant, plus an acquire/release_all interleaving stress). Route tests
in `tests/test_main.py` prove `POST /api/vram/release` →
`release_all()` end-to-end over HTTP, and that the no-GPU VRAM meter
(`/api/resources`, which reads the Model Manager's estimate) rises to
6.05GB when `text_hub` acquires the VLM and returns to 0.0 after Release
VRAM — the sandbox-tier version of "the VRAM meter returns to baseline".
Full suite green (58/58). `python scripts/demo_model_manager.py` is the
runnable mock-mode demo; its log lines show the
`one-product-at-a-time: 'image_studio' is switching in -- unloading
'text_hub' (vlm) first` ordering the task's "Done when" asks for.

Deferred to Phase 8 (rows DV-004, DV-005, DV-006 above, plus DV-003
which this task wired up as promised): everything that needs the real
16GB card, real weights, or real engine processes — real-engine
unload-ordering visible on `nvidia-smi`, the hard-kill fallback against
a genuinely wedged `llama-server.exe` on Windows, and the real
`torch.cuda.empty_cache()` call (torch is not installed in this
sandbox; the step logs a graceful skip). The real `LlamaServerBackend` /
`ComfyUIBackend` implementations are Task 0.6 and Phase 2 work by
design — this task ships the frozen protocols plus behavior mocks.

## Task 0.5 — Lazy-load + idle-unload policy

Verified directly in the sandbox (mock mode — per
`dev_phases/01_SANDBOX_WORKFLOW.md` §2 the policy layer, like the Model
Manager under it, runs **for real** here; only the engine touchpoints
are mocks): `pytest tests/test_idle_policy.py` drives both timeout paths
with an injected fake clock — chatbot-style resident at 9:59 idle and
unloaded at 10:01; service-style resident at 4:59 and unloaded at 5:01;
a result NOT unloading (services are iterative — five submissions
spanning 20 minutes keep models resident, each `touch()` restarting the
5-minute window); bare `touch(product_id)` refreshing the window;
`product_left()` unloading service-style immediately while chatbot-style
lingers until its own window; mixed-style products (Text Hub) expiring
on the longest remaining window with leave dropping only the service
window; expired-but-already-unloaded products never touching their
successor's models; and the asyncio background sweeper (`run_sweeper`)
actually unloading an expired product and surviving a raising sweep.
Route tests in `tests/test_main.py` prove over HTTP that
`POST /api/products/{id}/activate` loads NOTHING (models/status empty,
VRAM meter flat), that `/api/dev/submit` (the stand-in feature handler)
lazy-loads inside the handler, that `POST /api/session/wipe` with a
product id unloads service-style immediately and leaves chatbot-style
resident, and that the app lifespan starts/stops the sweeper task. Full
suite green (86/86). `python scripts/demo_idle_policy.py` is the
runnable demo (shortened windows: service 4s, chatbot 6s, sweep 1s); a
live-uvicorn manual check with `OFFLINE_AI_SERVICE_IDLE_UNLOAD_S=6`
additionally showed the meter flat after activate (0.0GB), rising to
14.0GB on a fake service submission, and back to 0.0GB ~6s later with
no request in flight — the sandbox-tier version of "VRAM flat / loads /
auto-unloads". Timeouts are config constants
(`CHATBOT_IDLE_UNLOAD_S=600`, `SERVICE_IDLE_UNLOAD_S=300`,
`IDLE_SWEEP_INTERVAL_S=30`), each overridable via an `OFFLINE_AI_*` env
var for hardware verification.

Deferred to Phase 8 (rows DV-007, DV-008 above): watching the sweeper
and the leave-product unload free *real* VRAM on `nvidia-smi` with real
engines — the estimated-VRAM meter proves the bookkeeping, not the
gigabytes.

## Task 0.6 — VLM serving via llama.cpp + memory guard

Verified directly in the sandbox (mock mode, per
`dev_phases/01_SANDBOX_WORKFLOW.md` §2): `pytest tests/test_vlm.py`
(48 tests) covers the three pieces of `backend/vlm.py`. **Memory
guard** (pure Python — it runs for REAL in mock mode): images
downscaled to the configured max long edge with aspect preserved
(4000×3000 → 1024×768), pass-through byte-identical when already
small, never upscaled, transparency preserved as PNG; images counted
across all messages of a prompt with `TooManyImagesError` past the cap
and an explicit `max_images` override for video-frame prompts; remote
(non-`data:`) image URLs refused (offline machine); video-frame
sampling capped and evenly spaced including first/last frame.
**LlamaServerManager** (against injected fake processes/health
checks/clocks — no binary in the sandbox): builds the pinned
launch command (`-m` backbone + `--mmproj` + host/port/ctx/ngl/
`--no-webui`), raises `VLMFilesMissingError` naming every missing file
and stating no download will be attempted, polls readiness, surfaces
the log tail when the process dies during startup, kills on startup
timeout, raises `BackendStopTimeout` on a wedged stop; wired as the
Model Manager's real `llama_server` backend
(`component_mode("vlm")=="real"` → `vlm.get_server_manager()`), with
`acquire()` starting and `release_all()` stopping it, including the
hard-kill fallback. **Async client:** the REAL `VLMClient` exercised
against an `httpx.MockTransport` standing in for llama-server's
OpenAI-compatible API — request shape, guard-before-send (the
transport sees the downscaled image), refusing over-cap prompts before
anything is sent, SSE streaming parse (`data:` lines → tokens →
`[DONE]`), and `VLMNotRunningError` pointing at the Model Manager
lazy-load contract on connection refusal. **MockVLMClient** (the
sandbox behavior mock): echoes the prompt topic, honors the
system-prompt persona marker, deterministic image captions carrying
the post-guard size + content hash, stream joins to the non-stream
answer. Full suite green (134/134). `python scripts/test_vlm.py`
(optionally `--stream`) is the runnable mock-mode demo: meter 0.00 →
6.05GB on acquire, text + image answers printed, back to 0.00GB after
`release_all()`.

Deferred to Phase 8 (rows DV-009–DV-013 above): everything needing the
real GGUFs, the real `llama-server.exe`, and the 16GB card — the
pinned-build check (>= b5332 with Qwen2.5-VL mmproj support), correct
real answers for the text and image prompts (`scripts/test_vlm.py` run
with `OFFLINE_AI_EXECUTION_MODE=real`), peak VRAM < 16GB under the
guard's defaults, and VRAM returning to baseline after the Model
Manager stops the server. The launch flags were authored blind from
llama.cpp documentation per §5 of the sandbox workflow — expect the
Phase 8 reconciliation pass.

## Task 0.7 — SSE token streaming end-to-end

Verified directly in the sandbox (mock mode, per
`dev_phases/01_SANDBOX_WORKFLOW.md` §2 — the SSE plumbing runs **for
real** here; only the token *source* is the behavior mock):
`pytest tests/test_vlm.py` (10 new tests) covers `vlm.sse_token_stream`:
each token becomes a `data: {"token": ...}` event and the stream ends
with `data: [DONE]`; tokens containing newlines are JSON-encoded so
they never break SSE's blank-line framing; a `VLMNotRunningError`
surfaces in-band as a `data: {"error": ...}` event (still terminated by
`[DONE]`); and — the task's key requirement — when `is_disconnected()`
reports the browser gone, the generator stops WITHOUT a `[DONE]` and
closes the underlying `chat_stream` (asserted via a recording client:
only 2 of 5 tokens were ever pulled, `closed == True`), so real
generation would be aborted rather than run into a dead socket.
`pytest tests/test_main.py` (5 new tests) drives `POST /api/dev/chat`
over HTTP: `Content-Type: text/event-stream`, `Cache-Control: no-cache`,
the body is `data:` token events ending in `data: [DONE]`, the mock
echoes the prompt topic and honors the system persona, the FIRST message
lazy-loads the VLM (models/status empty → `["vlm"]`, `/api/resources`
VRAM 0.0 → 6.05GB — the estimated-VRAM meter), and unknown-product /
empty-prompt requests are rejected (404 / 422) without loading anything.
Full suite green (147/147).

Runnable mock-mode demo (a live `uvicorn` on `127.0.0.1:8123`,
`OFFLINE_AI_MOCK_STREAM_DELAY_S=0.15` for a visible pace):

- **Live typing effect / wire format.** `curl -N -X POST .../api/dev/chat`
  streamed `data: {"token": ...}` events ~150 ms apart, honored the
  `system` persona, echoed the prompt topic, and ended with
  `data: [DONE]`. Driving the real page `frontend/pages/dev_chat.html`
  with headless Chromium (Playwright) showed the assistant bubble's text
  length grow 6 → 11 → 21 → 28 → … as tokens arrived (real
  `frontend/js/stream.js` parsing) and settle on the full reply.
- **Lazy-load on first message.** `/api/models/status` was empty before
  the first message and `["vlm"]` after; `/api/resources` VRAM rose 0.0
  → 6.05GB; server log: `loading 'vlm' via llama_server for product
  'text_hub'`.
- **Close-tab-mid-stream stops generation.** Cutting the stream mid-reply
  (both `curl --max-time 1` and closing the Chromium tab) logged
  `stream cancelled after 6 token(s) -- stopping VLM generation
  (text_hub)` — the generator's `finally` closed the source stream, so
  no further tokens were produced.

Deferred to Phase 8 (rows DV-014, DV-015 above): the same three checks
against the REAL VLM — real llama.cpp tokens streaming to the browser as
a genuine typing effect with the VRAM bar rising on first load
(DV-014), and closing the tab mid-reply actually aborting the
llama-server request so llama.cpp stops decoding (GPU utilisation drops
immediately) rather than the completion running to the end in the
background (DV-015). The mock token source proves the SSE plumbing and
the disconnect wiring; only the real token generator and real GPU are
deferred.

## Task 0.8 — Ephemeral sessions + wipe-on-exit + rolling summary

Verified directly in the sandbox (mock mode, per
`dev_phases/01_SANDBOX_WORKFLOW.md` §2 the store, the temp-file
lifecycle, the secure delete, the token estimator, and the rolling-summary
*trigger* are ALL pure Python and run for real here; only the VLM call
that produces the summary text is the mock): `pytest tests/test_session.py`
(41 tests) covers `backend/session.py` end to end. **SessionStore**
(memory only): open/idempotent lookup, append/read chat turns (returned as
copies), transient results, and the guarantee that a memory-only session
(turns + a result, no upload) never touches disk. **Temp uploads** (the
one on-disk foothold): the folder is created lazily inside `SESSION_TMP_DIR`,
file names keep their extension but are stripped of directory parts so a
crafted `../../etc/passwd` upload stays inside the session folder,
same-named files never clobber, and an unsafe product id is refused.
**Secure delete + wipe**: `wipe()` clears the in-memory turns/summary/
results AND securely deletes (random overwrite → unlink) the temp folder,
leaving the temp root empty; `wipe_all()` removes the root entirely so
nothing session-related remains on disk. **Rolling summary** (VLM mocked):
the trigger fires on the turn threshold OR the estimated-token threshold
(never before there are older turns to compress); a pass compresses the
oldest turns into the summary while keeping the most recent verbatim,
folds in the prior summary, is a no-op below threshold (the VLM is never
called), and keeps the verbatim history bounded across 30 turns; a
**wipe racing the summarization discards the summary** (ephemeral state
never resurrects). The real `vlm.MockVLMClient` drives one end-to-end
integration; `build_chat_messages()` proves the summary is actually fed
back to the model. **Wipe route + frontend**: `POST /api/session/wipe`
with a product id clears the session (memory + temp files) and unloads
service-style models immediately (Task 0.5 path intact); a
`navigator.sendBeacon`-style `application/json` body parses; a no-id call
wipes everything; the session-aware dev chat handler records the user +
completed-assistant turns and threads history into the next message; and
every product page + the dev chat page serve and call the `pagehide`
`sendBeacon` wipe hook (`frontend/js/session_wipe.js`). Full suite green
(188/188).

Runnable mock-mode demo — `python scripts/demo_session.py` walks the four
"Done when" checks (memory-only session touches no disk → an upload creates
the one temp folder → the rolling summary compresses the oldest turns via
the mock VLM → wipe clears memory and securely deletes the folder, leaving
the root empty). A live `uvicorn` (`OFFLINE_AI_SESSION_TMP_DIR` pointed at
a scratch dir) additionally showed, on the real page-leave path:

- **Leaving the dev chat page wipes its session (server log).** Three SSE
  chats grew the `image_studio` session to 3 user + 3 assistant turns
  (`+1 user turn (now 1 verbatim)` … `+1 assistant turn (now 6 verbatim)`),
  then a `navigator.sendBeacon`-shaped `POST /api/session/wipe`
  `{"product_id":"image_studio"}` logged
  `session 'image_studio': WIPED (dropped 6 turn(s), 0 result(s); temp
  folder none)`.
- **Nothing session-related on disk except the temp folder.** After a
  text-only chat the `SESSION_TMP_DIR` did not exist at all (session state
  is memory-only); the demo script shows an upload creating exactly one
  per-session folder and the folder being gone (root empty) after wipe.
- **Beacon body + content type.** The wipe accepted the
  `Content-Type: application/json` body a `sendBeacon(Blob)` sends and
  returned `{"status":"ok"}`.

Deferred to Phase 8 (row DV-016 above): confirming the summary produced by
the **real** VLM is a faithful précis that preserves facts stated only in
the summarized-out early turns (the mock returns a deterministic
placeholder, so it proves the trigger and the in-memory bookkeeping but not
summary quality). Row DV-008 already covers the service-style model unload
freeing *real* VRAM on the same page-leave wipe.

## Task 0.9 — Knowledge Base: store, lifecycle, retrieval core

Verified directly in the sandbox (mock mode — per
`dev_phases/01_SANDBOX_WORKFLOW.md` §2 the FAISS index, the metadata
sidecar + document manifest, the chunker, the path-traversal guard, the
file server, the store lifecycle wipe, and every `/api/kb/*` route run
**for real** here; only the bge-m3 embedder is the behavior mock).
`pytest tests/test_knowledge_base.py` (44 tests) covers all four modules:
**retrieve.py** — the `MockEmbedder` is deterministic, L2-normalized, and
carries a real lexical signal (shared vocabulary → higher cosine, so a
matching query retrieves the right chunk); the `Retriever` adds/queries
(right chunk first, scores sorted descending, k clamped to the index
size), removes a document's chunks by id, clears, and **persists to disk
and reloads** (`kb.faiss` + `kb_meta.json`); an empty index returns no
hits; `Chunk` objects carry media type + per-chunk metadata through to
query hits. **kb_service.py** — the pluggable ingest interface
(`PlainTextIngestor` claims only `.txt`; `register_ingestor()` plugs in a
new type end-to-end); the paragraph-aware chunker (budget respected,
oversized paragraph hard-split with overlap); the `KnowledgeBase` facade's
add→index+store-original, list, delete (index **and** original removed),
clear (index + all originals + manifest), manifest persistence across
reload, and stored-filename sanitisation (a crafted `../../evil.txt`
cannot escape the doc folder). **file_server.py** — `safe_resolve`
refuses six traversal shapes (`../../etc/passwd`, absolute paths, embedded
`..`) and admits legitimate in-store paths; a tampered manifest entry
pointing outside the store is refused at resolve time; the extension →
`(content-type, inline/attachment)` map (pdf/txt/png/jpg/mp4/mp3/wav →
inline, docx + unknown → download). **lifecycle.py** — `wipe_store`
removes all runtime data but keeps the committed `README.md`, recreates
the empty `index/`+`originals/` layout, and is safe on a missing store.
Route tests over HTTP (`TestClient`) drive `POST /api/kb/add` (multipart),
`GET /api/kb/list`, `POST /api/kb/query`, `GET /api/kb/file/{doc_id}`
(inline `text/plain`, bytes match, traversal ids → 403/404 and never
serve an out-of-store file), `DELETE /api/kb/{doc_id}` (404 on repeat),
`POST /api/kb/clear`, plus 415 for an unsupported type and 422 for an
empty query. **The startup+shutdown wipe** is proven end-to-end: a
document added in one `TestClient` lifespan is gone after exit + a fresh
"restart" (both the manifest AND the index empty), and a simulated
crash-leftover index is cleared by the startup wipe. A privacy test
asserts `kb_service` imports no session/chat module — conversation text
has no ingress to the KB. Full suite green (232/232).
`python scripts/demo_kb.py` is the runnable mock-mode demo: three `.txt`
files added → the France query returns the France chunk first (score
+0.606) with source refs → the original served inline as `text/plain`
from inside `store/` → a `../../../etc/passwd` traversal refused → delete
+ clear empty the index and remove the originals → the lifecycle wipe
leaves only `README.md`.

Deferred to Phase 8 (rows DV-017, DV-018 above): loading the **real**
`BAAI/bge-m3` weights on CPU offline (1024-dim unit-norm output; missing
model → clear `EmbeddingModelMissingError`), and confirming real retrieval
is **semantic** rather than the mock's lexical-overlap ranking (a query
retrieving a chunk it shares no words with). The FAISS plumbing,
persistence, ingest pipeline, file server, traversal guard, and lifecycle
wipe are all proven in the sandbox; only the embedding vectors themselves
need real weights.

## Task 0.10 — Knowledge Base: full multi-modal ingestion

Verified directly in the sandbox (mock mode — per
`dev_phases/01_SANDBOX_WORKFLOW.md` §2 the document parsing
(pypdf/pdfplumber/python-docx), the ~500-token chunker, the FAISS
indexing, the async background ingestion, the pollable progress registry,
the `/api/kb/status/{doc_id}` route, `resolve_media`, keyframe-image
storage, and the Model-Manager acquisition bookkeeping all run **for
real**; only the VLM captioner, whisper, and video keyframe *decode* are
mocked). `pytest tests/test_kb_ingest.py` (28 tests) covers the pipeline
end to end:

- **Documents.** A real 2-page PDF ingests with the **page number kept in
  each chunk's metadata** (page 1 = France, page 2 = Germany); a real DOCX
  (python-docx round-trip) and a TXT ingest; the shared
  `chunk_document_text` honours the ~500-token (× `KB_CHARS_PER_TOKEN`)
  budget. A corrupt PDF is marked `error`, never crashes the worker.
- **Images.** A PNG is captioned (mock VLM), indexed as `media_type=image`,
  and `resolve_media` resolves the hit back to the **stored original image
  bytes** (the pixels a caller attaches to the VLM at answer time).
- **Video.** A clip yields both `video_keyframe` chunks (each with a
  `timecode` + a stored `frame_path`) and `audio_segment` transcript chunks
  (each with `{start,end}`); `resolve_media` hands back a real keyframe JPEG;
  delete removes the keyframes folder and every chunk.
- **Audio.** A generated WAV transcribes to timestamped `audio_segment`
  chunks; `probe_duration` reads WAV length exactly via the stdlib.
- **Async + progress.** `POST /api/kb/add` returns a `queued` record and the
  background pool drives it to `complete`; `GET /api/kb/status/{doc_id}`
  reports `queued → processing → complete` with a rising 0–1 `progress` and
  the final chunk count; unknown ids → 404; the progress registry is wiped
  with the store (ephemeral).
- **Model Manager.** Ingesting a video acquires **both** the VLM (`vlm`) and
  whisper (`stt`) **co-resident** under `config.KB_INGEST_PRODUCT_ID`; audio
  acquires whisper. The estimated-VRAM meter reads ~8.55GB (6.05 VLM + 2.5
  whisper) during ingestion and returns to 0 after `release_all()`.

Full suite green (260/260). `python scripts/test_kb_ingest.py` is the
runnable mock-mode acceptance demo: all four media types ingest with
**visible per-stage progress** (parsing PDF → captioning keyframes
1/3…3/3 → transcribing audio → …), a query per type prints the top hit
with its page/timecode, and the grounded-image step resolves the original
pixels and asks the VLM (mock caption in the sandbox; the real red-circle
answer on the GPU box).

Deferred to Phase 8 (rows DV-019..DV-023 above): everything needing the
real VLM, real faster-whisper large-v3, a real video decoder, and the 16GB
card — descriptive real image captions (DV-019), the **grounded-on-the-
actual-image answer** the task's "Done when" names (DV-020), real
timestamped whisper transcripts (DV-021), real keyframe decode + the
two-track video pipeline (DV-022), and peak VRAM < 16GB with the VLM and
whisper co-resident (DV-023). The mock captioner/transcriber and synthetic
keyframer prove the plumbing (parse → caption/transcribe → index →
progress → resolve_media); only the model/engine outputs and real VRAM are
deferred.

## Task 0.11 — Knowledge Base frontend page

Verified directly in the sandbox (mock mode — per
`dev_phases/01_SANDBOX_WORKFLOW.md` §3 the entire static frontend runs **for
real** here; only the model/engine outputs behind the KB routes are mocked).
The page (`frontend/pages/knowledge_base.html` + `frontend/js/kb.js`, styled
in `frontend/css/style.css`) drives the existing `/api/kb/*` routes:
drag-and-drop / file-picker upload → `POST /api/kb/add`; a per-item
ingestion progress bar polled from `GET /api/kb/status/{doc_id}`; a managed
list (name / type / size / status) from `GET /api/kb/list` with per-item
Open (new tab via `/api/kb/file/{id}`) / Download (for docx and other
non-renderable types) and Delete; and a "Clear Knowledge Base" button with a
`confirm()` dialog.

`pytest tests/test_kb_frontend.py` (15 tests) covers both the served-asset
contract and the live `/api/kb/*` flow the page performs: `kb.js` and the
page are served locally with no external (`http(s)://` / `//`) asset
references; the page keeps the always-present resource meters + Release VRAM
button (the same cross-page invariant `tests/test_main.py` pins) and wires in
`kb.js`, the dropzone, the item list, and the Clear button; the `accept`
filter covers every ingestable extension. Over HTTP (`TestClient`): `POST
/api/kb/add` returns the exact `document` shape `kb.js` reads
(`doc_id`/`url`/`openable_in_tab`/`size_bytes`/`status`/…); the status poll
carries `state`/`stage`/`progress` and settles at `complete` with a real
chunk count; **a video upload advances through both "captioning keyframes"
and "transcribing audio" stages**; `GET /api/kb/file/{id}` serves a `.txt`
inline (byte-identical) and a `.docx` as an attachment (Download); an
unsupported type is refused 415; Delete removes one item (and tolerates a
repeat 404); Clear empties the list; and the list is **empty after Clear and
after a server restart** (the start/stop store wipe). Full suite green
(275/275, up from 260 — the 3 previously-red `test_kb_ingest.py` rows were a
sandbox-only missing `cffi` for `pdfminal`/`cryptography`, resolved by
installing `cffi`; no product code changed).

Runnable mock-mode demo — `python scripts/demo_kb_frontend.py` walks the
whole page flow against the live app (`TestClient`, temp store): empty list →
upload one of each media type (txt/png/mp4/wav/docx) with the per-stage
progress printed as an ASCII bar (`extracting keyframes` → `captioning
keyframes` → `transcribing audio` → complete for the video) → the managed
list with each item's Open/Download label → open an original inline → delete
one → clear the rest (empty) → a simulated restart leaving the list empty. A
headless-Chromium (Playwright) run against a live `uvicorn`
(`OFFLINE_AI_KB_MOCK_INGEST_STAGE_DELAY_S=0.25`) additionally confirmed on
the **real page**: the dropzone/meters/Release-VRAM render and the Clear
button is disabled while empty; a file-picker upload creates a row
(`Document · TXT · 67 B`) that polls to `Ready · 1 chunk` with an `Open`
(target=_blank) link; a video upload's bar advances through `queued` →
`extracting keyframes · 15%` → `captioning keyframes (frame 3/3 @ 10.0s) ·
45%`; a docx row shows a `Download` button; Delete and Clear each raise their
`confirm()` dialog and empty the row(s), re-disabling Clear; and **zero
external (non-`127.0.0.1`) network requests** were made.

Deferred to Phase 8 (row DV-024 above): watching the same per-item progress
bar advance through the **real** VLM captioning + faster-whisper
transcription stages (real pacing, real chunk counts) during a real `.mp4`
ingest on the production machine. The frontend polling/rendering plumbing and
every user action are proven in the sandbox against the mock backend; only
the real-engine stage timing/output behind the already-deferred
DV-019..DV-023 differs on hardware.

## Task 0.12 — Offline packaging pipeline + downloads

Verified directly in the sandbox (per `dev_phases/01_SANDBOX_WORKFLOW.md` §5,
download/packaging tasks are **authored and dry-run-tested** — the real
network fetch and the Windows `.bat`/venv steps are Phase 8). Everything that
runs WITHOUT the network runs for real here:

- **`scripts/download_all.py`** — `pytest tests/test_download_all.py` (38
  tests) covers the phase-accumulation manifest (`--phase 1` = exactly the
  three required models `vlm`/`embeddings`/`stt`; Phase 1 adds none over Phase
  0; the phase sets are monotonic; `--phase 2` extends with the **gated** Flux
  stack; a high phase never under-fetches), syntactic repo-id validation on
  every manifest entry, the **critical config linkage** (the VLM GGUF download
  targets are exactly `config.VLM_BACKBONE_PATH` / `VLM_MMPROJ_PATH`, so a
  fetch lands where `vlm.py` loads it — with the mmproj filename carrying
  fallback candidates for the blind-authored name), bge-m3 + whisper
  snapshotting into the shared `HF_HOME`, the gated flags + the login/license
  help text, dir overrides, and the **integrity check** (pure filesystem —
  pass/too-small/missing, HF-cache glob resolution, an all-missing e2e in the
  sandbox that reports honestly, and a fabricated-file e2e that goes green).
  The CLI `--dry-run` (returns 0, lists every repo, flags gated, and — asserted
  — never imports `huggingface_hub`, which isn't installed here) and
  `--check-only` (returns 1 in the sandbox: nothing downloaded) run for real.
  `enable_network()` (which undoes the offline switches) is proven to fire only
  when called, never at import — so importing the module in the suite never
  enables the network.
- **`scripts/verify_offline_install.py`** — the Python "verify imports" step
  `install_offline.bat` calls (kept in Python so it's testable, §3).
  `pytest tests/test_verify_offline_install.py` (8 tests) drives it: the
  offline-env tier, the import checker (with alternative-name support), and —
  for real — the whole **core tier ending in `import backend.main`** passes in
  the sandbox (the FastAPI app graph imports cleanly), while `--strict`
  (heavy KB wheels absent) and `--require-models` (no weights) fail honestly.
- **`build_wheelhouse.bat` / `install_offline.bat`** — authored, not executed
  (Linux sandbox → Windows target, §5). Kept thin: `build_wheelhouse.bat` is a
  guarded wrapper over `pip download -r requirements.txt -d wheelhouse`;
  `install_offline.bat` creates the venv, runs `pip install --no-index
  --find-links=.\wheelhouse`, sets the offline switches, and delegates the
  verify to the tested Python entry point above.
- **`docs/INSTALL_OFFLINE.md`** — the full dev-machine → encrypted 7-Zip
  (AES-256, `-mhe=on`, password by separate channel — Appendix B) →
  production-machine walkthrough, incl. the NVIDIA driver + Python installer
  steps and the final network-disconnected smoke test.

Runnable mock-mode demo — `python scripts/demo_packaging.py` walks the whole
pipeline in the sandbox: the `--phase 1` plan, the gated `--phase 2` extension
with its login/license notes, an integrity check that FAILs honestly with no
weights present AND (against a fabricated temp model tree) PASSes green, and
the offline-install verifier's core tier passing (`import backend.main`). Full
suite green (321/321, up from 275 — 46 new tests, no product code changed).

Deferred to Phase 8 (rows DV-025 … DV-030 above): the real network download of
the three Phase-1 models + integrity check with real sizes (DV-025); confirming
the exact bartowski GGUF/mmproj filenames match the candidates and land at the
config paths (DV-026); the gated Flux fetch with a real token + accepted
licenses (DV-027, a Phase-2 model set whose gated handling is authored now);
`build_wheelhouse.bat` producing a complete wheelhouse on a matching Windows
dev box (DV-028); `install_offline.bat` installing from the wheelhouse with the
network disabled and the verifier passing core+models (DV-029); and the
**Done-when headline** — a clean offline install that boots the app with the
cable out (DV-030). The plan/manifest/integrity/verify logic is all proven in
the sandbox; only the real fetch, the Windows venv/pip, and real hardware are
deferred.

## Task 0.13 — Optional visual packs: SigLIP-2 co-resident + ColQwen load-swap

Verified directly in the sandbox (mock mode — per
`dev_phases/01_SANDBOX_WORKFLOW.md` §2 the SECOND FAISS index
(`retrieve.VisualIndex`), the rank-fusion blend (`retrieve.blend_hits`,
Reciprocal Rank Fusion), the Model-Manager VLM-unload load-swap and its
ordering, PDF page rendering/storage, `resolve_media` grounding of `pdf_page`
hits, the delete/clear/lifecycle-wipe plumbing, and the `download_all.py
--packs` plan/integrity logic ALL run **for real**; only the embedding VECTORS
and the real GPU/model loads are mocked). Both packs are **feature-flagged OFF
by default** and the KB works fully without them.

`pytest tests/test_visual_packs.py` (26 tests) covers:

- **Flags OFF ⇒ nothing changes.** With both flags off (the default), ingesting
  an image creates NO second index file (`kb_siglip.faiss`/`kb_colqwen.faiss`
  absent) and `KnowledgeBase.query` returns EXACTLY `Retriever.query` (identical
  list, no `retrieval_sources` tag). The disabled visual stores are pure
  no-ops (`index_image` → 0, `query_text` → []), never touching disk.
- **SigLIP-2 the "Done when".** The `MockSiglipEmbedder` derives colour tokens
  from an image's ACTUAL pixels (Pillow) and feature-hashes them into the same
  space as query word tokens, so a red image genuinely out-scores a blue image
  for a "red round shape" query — a real appearance-based match on CPU with no
  weights. End-to-end (`test_kb_siglip_finds_image_by_look_not_by_caption`): a
  red image ingested alongside six unrelated text distractors is surfaced for
  the query *"a photo of a bright red round shape"* with `siglip` in its
  `metadata.retrieval_sources`, while its bge-m3 caption (the mock VLM
  placeholder) provably never contains "red"/"circle" — the image is found by
  how it LOOKS, not by its caption words.
- **ColQwen the swap ordering.** `test_colqwen_swap_ordering_and_reload_nothing`
  drives the swap with a recording llama backend + a recording ColQwen model
  and asserts the exact event sequence `["vlm.load", "vlm.unload",
  "colqwen.load", "colqwen.unload"]` — the VLM is unloaded BEFORE ColQwen loads
  (one-product-at-a-time, ColQwen acquired under the distinct
  `KB_COLQWEN_PRODUCT_ID`), ColQwen is unloaded after indexing, and NOTHING is
  reloaded (`status.loaded_models == []`); the VLM lazy-reloads on next use.
  Page hits return and `resolve_media` grounds a `pdf_page` hit on the stored
  rendered page image.
- **Degradation.** Real-mode-with-missing-weights degrades to a clean no-op
  (SigLIP: caught at first use → store marks itself unavailable; ColQwen: caught
  at the swap's acquire/load → `ingest_pdf` returns 0, ColQwen still unloaded in
  the `finally`), never a crash.
- **KB integration.** Delete removes a doc's visual/page vectors; Clear empties
  both indexes; `stats()` reports `siglip_vectors`/`colqwen_pages` when enabled;
  the lifecycle wipe removes the second-index files (README survives) and resets
  the visual singletons.
- **`download_all.py --packs`.** `build_packs_manifest()` carries both packs
  (repo ids tracking `config.KB_SIGLIP_MODEL`/`KB_COLQWEN_MODEL`, `pack=True`,
  valid `owner/name`), they are ABSENT from the phase manifest (so the normal
  per-phase set is unchanged), `--packs` adds exactly `{siglip, colqwen}` on top
  of `--phase 1`, and the integrity check reports them missing in the sandbox.

Full suite green (348/348, up from 322 — 26 new tests; the two `test_config.py`
rows for the MODEL_TABLE/COMPONENT_MODE counts were updated for the two new
optional entries). `python scripts/demo_visual_packs.py` is the runnable
mock-mode demo: (1) flags off — no second index, query unchanged; (2) SigLIP on
— the red image surfaced via the visual channel with a caption that never says
"red"; (3) ColQwen on — the full VLM-unload → ColQwen load → index → unload →
reload-nothing log sequence printed, then a page hit grounded on the stored
page image.

Deferred to Phase 8 (rows DV-031 … DV-035 above): the REAL `google/siglip2-*`
loading offline with genuinely SEMANTIC visual retrieval (DV-031) and staying
co-resident within 16GB (DV-032); the real `--packs` network download + exact
ColQwen file/base resolution (DV-033); the ColQwen swap freeing/reclaiming REAL
VRAM in order with the VLM lazy-reload (DV-034); and real ColQwen multi-vector
MaxSim page retrieval over real page rasters grounded on the actual chart
(DV-035). The second index, the blend, the swap ordering/bookkeeping, page
storage, `resolve_media`, and the packs download plan are all proven in the
sandbox; only the real model outputs and real gigabytes are deferred.

## Task 0.14 — Phase 0 offline verification

Verified directly in the sandbox (mock mode, per
`dev_phases/01_SANDBOX_WORKFLOW.md` §2 — the routing, KB, session,
Model-Manager, streaming, and lifecycle code paths all run **for real**
here; only the engine *outputs* and the VRAM *numbers* are mocked):
`python scripts/verify_phase0.py` boots the real app under `uvicorn
backend.main:app` (exactly as `start_offline_ai.bat` does, minus the
browser), drives every API-level check, and prints **`PHASE 0 OFFLINE
VERIFY: PASS (14/14 checks passed)`**, exit 0. The 14 checks are:

- **P0-01** offline env switches set + the whole app import graph loads
  (through `import backend.main`);
- **P0-02** the six-tile dashboard renders with every asset local (no CDN /
  external URL);
- **P0-03** live VRAM/RAM meters (`GET /api/resources`), which also captures
  the VRAM baseline for P0-13;
- **P0-04** the VLM answers a TEXT prompt, streamed token-by-token over SSE
  (`POST /api/dev/chat` → ≥2 `data:` token events then `data: [DONE]`),
  lazy-loading on the first message;
- **P0-05** the VLM lazy-loaded and its estimated footprint (6.05GB) sits
  within the 16GB budget, reflected on the meter;
- **P0-06** the VLM memory guard (pure Python — identical in mock/real)
  downscales a 2000px image to the 1024px cap and refuses >4 images/prompt;
- **P0-07** the KB ingests one document / image / video / audio each, every
  one reaching `complete` with ≥1 indexed chunk;
- **P0-08** a grounded KB query returns hits AND serves the ingested image's
  original back (`GET /api/kb/file/{id}` → `image/*`) for pixel-grounding;
- **P0-09** per-item delete removes exactly one doc; re-deleting 404s;
- **P0-10** Clear empties the store;
- **P0-11** the session-wipe endpoint accepts a product id and a bare call;
- **P0-12** session-wipe semantics against the real `SessionStore` (memory
  cleared, the temp upload securely deleted, the temp root removed);
- **P0-13** Release VRAM returns the meter to baseline (`POST
  /api/vram/release` → `loaded_models == []`, `estimated_vram_gb == 0`, meter
  back to the P0-03 baseline);
- **P0-14** a server restart empties the KB (add a doc → bounce the uvicorn
  subprocess → the fresh server's `GET /api/kb/list` is empty; the startup +
  shutdown wipes both fire).

`--base-url` runs the same checks against an already-running instance (e.g.
one launched by `start_offline_ai.bat`); there P0-14 proves the
`lifecycle.wipe_store` code the server runs on start/stop in-process (the
live restart is the manual checklist step). `pytest
tests/test_verify_phase0.py` covers all of this in CI: the in-process checks
(memory guard, session-wipe semantics, restart-wipe logic) run server-free,
and an integration test boots the real app under uvicorn and asserts all 14
checks pass (356/356 full suite green). `docs/VERIFY_PHASE0.md` is the human
checklist (offline install → boot → meters → VLM text+image → streaming → KB
ingest/query → delete/Clear → session wipe → Release VRAM → restart empties
the KB) walked with the cable out.

Deferred to Phase 8 (rows DV-036 … DV-039 above): the same
`verify_phase0.py` passing **in real mode** on the 16GB production machine
(DV-036 — the aggregate acceptance gate tying together the per-feature rows
DV-001/002/003/008/010-015/018-024/029/030); the whole verify + a manual
product round-trip running with the network **physically disconnected** and
making zero outbound requests (DV-037 — absence-of-network is not provable in
the sandbox); real peak VRAM staying < 16GB across the full run and returning
to baseline (DV-038); and the browser-observed UX the script cannot automate
— dashboard auto-open, meters visibly moving, the token-by-token typing
effect, the in-page Release VRAM button dropping the bar (DV-039). The
verification harness, every API-level check, and the checklist are all proven
in the sandbox; only the real engines, the real gigabytes, and the physical
cable-out run are deferred.

## Task 1.1 — Text Hub page + routing shell

No hardware-, model-, or GPU-dependent checks in this task — same as Task
0.1. `backend/products/text_hub/service.py` is a plain `APIRouter` with
four STUB endpoints (`/api/text_hub/{chat,translate,novel,essay}`) that
validate input and echo a deterministic placeholder; there is no Model
Manager, session, VLM, or Knowledge-Base touchpoint anywhere in this
task's code for Phase 8 to later flip from mock to real. Everything in
its "Done when" — the page renders with four working views, the VRAM
meter stays flat on open, the stubs respond — runs and is verified
directly in the sandbox. No rows added.

`pytest tests/test_text_hub.py` (22 tests) covers: each of the four stub
endpoints on the happy path (echoes the input, exact response-model keys)
and its validation (empty required fields → 422, matching the field
shapes `PHASE_1_TEXT_HUB.md` specifies for Tasks 1.2/1.4/1.5/1.6 so the
frontend built against them today does not need to change contract
later); that opening the product (`POST /api/products/text_hub/activate`)
and submitting all four stub forms leave `/api/models/status` and the
`/api/resources` VRAM reading at baseline throughout (the lazy-load rule,
proven both before AND after every card is used); and the page/script
contract — all four cards and views present, the Chatbot view's chat-log/
chat-form, the three service views' form/result/output elements,
`text_hub.js` served locally with the four route paths present in its
source, `OfflineAI.wipeOnExit("text_hub")` wired, and no CDN / external
(`http://`/`https://`) references on the page. Full suite green
(378/378, up from 356 — 22 new tests, no other product code changed
except mounting the new router in `backend/main.py`).

Runnable mock-mode demo — `python scripts/demo_text_hub.py` drives the
same `/api/text_hub/*` calls `text_hub.js` makes: activate → confirm
nothing loaded → submit each of the four cards (chat in general mode AND
with a persona label, translate EN→ES with a register, a novel premise,
an essay topic) printing each stub response → confirm all four reject
empty required input (422) → confirm nothing loaded even after every
card was used. (Cut down on 2026-12-12, KI-095: since Tasks 1.4–1.6 those
submits load the VLM, so the demo stops at the personas list, the 422
checks and the no-load check; the per-card demos cover the rest.)

Beyond pytest, this task's "Done when" is fundamentally a UI claim (page
renders, views switch, the meter stays flat) that a Python `TestClient`
cannot fully exercise — it can assert the served markup but not that
clicking a card actually swaps the visible view in a live DOM. Following
the same precedent as Tasks 0.2/0.3/0.7/0.11, a headless-Chromium
(Playwright) run against a live `uvicorn backend.main:app` additionally
confirmed on the **real, rendered page**: the four cards render with the
Chatbot view active by default; the VRAM meter reads exactly `0.0 / 16.0
GB` on open; clicking each card shows exactly one view at a time (all
four combinations checked); submitting the Chatbot form appends a user
bubble and a `[stub] ...` assistant bubble; submitting the Translation /
Novel Writer / Essay Writer forms each reveal a result panel containing
the expected stub text; the pre-existing Release VRAM button still works
unmodified on this page; and the browser made **zero** requests to any
host other than `127.0.0.1` (no CDN, no external assets) across the
whole run. This Playwright script is a throwaway verification aid (not
committed — no new project dependency; `playwright`'s Python package was
installed ad hoc into the local venv against the sandbox's pre-staged
Chromium binary and is not added to `requirements.txt`), matching how
earlier phases' equivalent runs are documented as evidence rather than
shipped as repository or CI artifacts.

## Task 1.2 — Chatbot with personas + session-aware streaming

Verified directly in the sandbox (mock mode — per
`dev_phases/01_SANDBOX_WORKFLOW.md` §2 the persona routing, the SSE
streaming plumbing, the SessionStore history + rolling-summary trigger,
the clear-on-switch invariant, the VLM memory guard, the Model-Manager
lazy-load, and the idle-policy timing all run **for real** here; only the
generated *text* and the *VRAM numbers* are the behavior mock). The
`POST /api/text_hub/chat` stub from Task 1.1 is now the real streamed
chatbot.

- **`personas.py`** — `pytest tests/test_personas.py` (55 tests) pins the
  fourteen personas the design doc names (`software_engineer`,
  `architectural_consultant`, `history`, `cooking`, `movie`, `politics`,
  `sports`, `finance`, `economy`, `health`, `mathgpt`,
  `virtual_ceo_assistant`, `idea_generator`, `hr_expert`) plus the general
  default, in design-doc order; every prompt follows the one consistent
  shape (role line → `Focus` → `When you help:` → ≥3 concrete behaviour
  bullets → style/limits), is 5–12 lines, ASCII, domain-specific (spot-
  checked: code / recipe / step-by-step / spoiler), and the sensitive
  personas (finance/health/HR) carry their responsible caveat; the
  `normalize_persona` / `get_persona` / `system_prompt_for` helpers map
  general aliases → None, accept ids case/space-insensitively, and reject
  unknown personas.
- **The chat route** — `pytest tests/test_text_hub.py` (37 tests) drives
  `POST /api/text_hub/chat` over HTTP: it streams `data: {"token": …}`
  events ending in `data: [DONE]` with the right `text/event-stream` +
  `Cache-Control` headers; the general and persona system prompts are the
  exact `personas.py` strings the VLM is sent; the **first message
  lazy-loads the VLM** (models/status empty → `["vlm"]`, VRAM 0 → 6.05GB —
  the estimated-VRAM meter) while listing personas / selecting a persona /
  activating the product load **nothing** (the lazy-load rule); the chat is
  **session-aware** (turn 3's prompt to the VLM provably carries turn 1's
  fact, and a shortened-threshold run proves the **rolling summary** is
  threaded into a later turn); the **persona rules** hold — one at a time,
  null/general == general, and **switching a persona CLEARS the session**
  (server turns gone + a "session cleared" affordance message), proven both
  via `POST /api/text_hub/chat/persona` and defensively inside `/chat` when
  a message arrives under a different persona (the prior fact is provably
  absent from the next prompt, no history leak); a **dropped image passes
  through the VLM memory guard** (a 2000×1500 PNG is downscaled to the
  1024px long edge before the vision model, stored in the securely-wiped
  session temp folder), >4 images are refused 422 before anything loads,
  and an image with no text is allowed; empty message → 422, unknown
  persona → 404. Two idle tests prove the chat feature is **chatbot-style**
  (the real policy tracks `text_hub` under the chatbot window and LEAVING
  keeps the VLM resident) and that a **fake-clock, shortened-window** run
  unloads it after the ~10-min window via the same product id + feature the
  handler registers.

Full suite green (448/448, up from 378 — 70 new tests: `test_personas.py`
(55) plus the rewritten `test_text_hub.py` (22 → 37, +15); the
translation/novel/essay stubs and the page/JS contract are still covered).
`python scripts/demo_text_hub_chat.py` is the runnable mock-mode demo: the
fourteen personas list with VRAM flat → a three-turn conversation whose
turn-3 prompt contains turn-1's fact (first message lazy-loads the VLM) →
a persona switch that clears an 8-turn session and provably drops the prior
`BANANA-77` fact from the next prompt → a 2000×1500 image downscaled to
1024×768 by the guard and stored in the temp folder → the VLM
**auto-unloading ~3–4s after the last message** with a shortened 3s chatbot
window and the real background sweeper (the ~10-min idle rule, sped up).

Deferred to Phase 8 (rows DV-040 … DV-043 above): everything needing the
real Qwen2.5-VL weights and the 16GB card — each persona visibly steering
the real model in character (DV-040), multi-turn recall (incl. through the
rolling summary) with the real VLM (DV-041, the chat-path companion to
DV-016), a dropped image answered from the real pixels through the guard
within budget (DV-042, the chat-path companion to DV-011), and the chatbot
idle window unloading REAL VRAM while a persona switch keeps the model
resident (DV-043, a Text-Hub specialization of DV-007). The persona
routing, the streaming + disconnect plumbing, the session recall/clear
bookkeeping, the memory guard, and the idle timing are all proven in the
sandbox; only the real model outputs and real gigabytes are deferred.

## Task 1.3 — KB grounding with automatic fallback

Verified directly in the sandbox (mock mode — per
`dev_phases/01_SANDBOX_WORKFLOW.md` §2/§3 the KB query, the relevance
threshold, the context assembly, `resolve_media` + the original-media
attachment, the memory guard, the SSE sources prelude, and the chat-flow
integration all run **for real** here; only the *quality* of retrieval
(real bge-m3 semantics) and of the grounded *answer* (real Qwen2.5-VL) are
mocked). `backend/products/text_hub/kb_client.py` is the new grounding
layer every Text Hub feature calls, and it is now wired into the Task-1.2
chat flow so **every user message is grounded before generation** — with
automatic model-only fallback and no toggle anywhere.

- **`kb_client.py`** — `pytest tests/test_kb_client.py` (26 tests) pins the
  contract `ground(query, budget_tokens) -> GroundingResult`. The three
  cases the task names are covered against a hermetic **`FakeKB`**
  (deterministic scores): **empty KB → model-only** (`grounded=False`, no
  context, no sources, `apply_to_messages` a byte-identical no-op);
  **relevant hits → context included** (the retrieved chunk text AND its
  source name land in the context block, with `source_payload` for the
  chips); **image hit → media attached** (`resolve_media` → a real
  `data:image/...` URL folded into the user turn as an `image_url` part,
  `has_media=True`, guard-safe). Plus: the relevance threshold drops
  weak/incidental matches (a KB with only unrelated content falls back to
  model-only), the token budget bounds the injected text (a second hit over
  budget is dropped; a long chunk is truncated with an ellipsis), the image
  budget caps attached media (`max_images`), source names dedupe for the
  chips, page/timecode locators format (`p.1`, `1:05`), a blank query
  grounds nothing, and a KB error is swallowed into the model-only fallback
  (grounding never breaks generation). The **same three cases** are then
  re-proven against a **real temp-backed `KnowledgeBase`** — the real FAISS
  index + real `resolve_media` path, only the embedder mocked.
- **The chat integration** — the route tests in the same file drive
  `POST /api/text_hub/chat` with the KB singleton swapped for an isolated
  temp store: an **empty KB streams no `sources` event and injects no
  context** (model-only, zero user-visible difference); a KB with the
  **relevant document streams a `{"sources": [...]}` prelude** (the
  "grounded on: X" chips) and the retrieved fact + source name reach the
  VLM prompt (the mock reply is visibly `[grounded on the Knowledge Base]`);
  a **KB image is attached to the VLM as the original pixels** and its chip
  is flagged `has_media`; a **grounded prompt plus a user-dropped image
  stays within the memory guard's per-prompt image cap**; an **unrelated
  question against a populated KB stays model-only** (relevance floor); a
  **KB blow-up still answers model-only**; and grounding is
  **persona-independent**. The UI contract is pinned too: `stream.js`
  handles the `sources` prelude, `text_hub.js` renders the chips
  (`renderGroundingChips`), the chips are styled, and there is **no
  grounding toggle (no checkbox/radio) anywhere on the page**.

Full suite green (474/474, up from 448 — 26 new tests in
`tests/test_kb_client.py`; no other product test changed. The Task-1.2
chat tests still pass unchanged: with an empty KB the new grounding step is
a transparent no-op, and the `MockVLMClient` reply is byte-identical for a
non-grounded prompt). `python scripts/demo_kb_grounding.py` is the runnable
mock-mode demo walking **both paths on the same question**: with an empty
KB the answer is model-only (no chips, no injected context); after adding
`planet_facts.txt` via `POST /api/kb/add` the same question is grounded and
attributed (the "grounded on: planet_facts.txt (score 0.75)" chip, the
retrieved "Mercury" fact folded into the VLM prompt, a visibly grounded
reply); an unrelated question stays model-only (the relevance floor rejects
it — no false grounding); an image in the KB is attached to the prompt as
the actual pixels with an `[image]` chip; and there is no toggle — every
answer grounded or fell back with zero user action.

Deferred to Phase 8 (rows DV-044 … DV-047 above): everything needing the
real Qwen2.5-VL weights, the real `BAAI/bge-m3` embedder, and the 16GB card
— real **semantic** grounding on a document sharing no words with the
question (DV-044, the chat companion to DV-018); the **wrong→right**
headline where the real model answers wrong model-only then right once the
correcting document is in the KB (DV-045); the real **grounded image
answer** from the retrieved pixels within budget (DV-046, the chat
companion to DV-020/DV-042); and confirming/retuning the relevance
threshold `TEXT_HUB_KB_MIN_SCORE` against the real bge-m3 cosine
distribution (DV-047 — the sandbox default 0.30 is tuned to the mock
feature-hash distribution). The grounding mechanism, the threshold
fallback, the context assembly, the media attachment, the source
attribution, the SSE chips, and the whole chat integration are all proven
in the sandbox; only the real retrieval/answer *quality* and the real
gigabytes are deferred.

## Task 1.4 — Translation service

Verified directly in the sandbox (mock mode — per `dev_phases/01_SANDBOX_
WORKFLOW.md` §2/§3 language/register validation, paragraph-boundary
chunking + reassembly, prompt construction, the real FAISS-backed KB
grounding for terminology, the Model-Manager lazy-load, and the idle policy
all run **for real** here; only the VLM is the sandbox behavior mock, so
only the generated *translation quality* is a deterministic placeholder).
`backend/products/text_hub/translate.py` is the new translation engine;
`POST /api/text_hub/translate` in `service.py` replaces the Task-1.1 stub
with real Model-Manager lazy-load + idle-policy wiring around it (the
request/response shape is unchanged, so the Task-1.1 frontend view needed
no contract changes — the source textarea, seven-language selectors,
register selector, and result panel with a Copy button were already wired;
this task only updated the copy and added a "grounded on: X" chips slot,
reusing the exact chip styling/markup Task 1.3 built for chat).

- **`translate.py`** — `pytest tests/test_translate.py` (67 tests) covers:
  the seven-language registry (canonical codes, display names, and common
  aliases/ISO codes all normalize correctly; unknown languages/registers
  raise clear errors); `source_lang="auto"`/blank/synonyms normalize to
  `None` (detect); paragraph-boundary chunking (`chunk_for_translation`) —
  short paragraphs pack into one chunk, a budget-exceeding set splits
  cleanly on paragraph boundaries with NOTHING split mid-paragraph, an
  oversized single paragraph falls back to sentence-level packing, and a
  giant unbroken run of characters (no sentence punctuation at all) hard-
  wraps as the last resort so the pipeline always makes progress; a
  **~6,000-word input reassembles LOSSLESSLY** (rejoining the chunks
  recovers the exact original text byte-for-byte) — the Done-when
  "5k-word input completes via chunking" proven at both the chunker and
  the full pipeline; the system prompt names the correct source/target
  language (or "auto-detecting…"), includes the register clause only when
  given, and forbids commentary ("output only the translated text…"); the
  `translate()` pipeline calls the VLM exactly once per chunk, **in
  order**, and reassembles correctly; a defensive `_clean_output()` strips
  one layer of wrapping quotes some models add despite the "no commentary"
  instruction. **Glossary-in-KB terminology steering** (the other Done-when
  headline) is proven against a real temp-backed `KnowledgeBase` (only the
  embedder mocked): a passage mentioning a glossary'd term is grounded on
  it and the glossary's mandated translation reaches the VLM prompt
  (`kb_client.ground()`, called per chunk with the chunk's own text as the
  query); an unrelated passage against the SAME KB stays ungrounded (the
  relevance floor holds); in a two-chunk document only the chunk that
  matches the glossary is grounded, proving grounding is applied
  **per chunk**, not once for the whole document; a dedicated test confirms
  the grounded prompt uses a **translation-appropriate instruction**
  ("reference terminology…, never mention/cite it in your output") instead
  of `kb_client.GROUNDING_INSTRUCTION`'s chat-oriented "cite the source(s)
  you draw on" — reusing that instruction verbatim would push a REAL model
  toward inserting source citations into the translated text, breaking the
  "translation only" contract; source attributions dedupe across chunks
  for the UI chips.
- **The route** — the same test file drives `POST /api/text_hub/translate`
  over HTTP: empty text / missing `target_lang` / unknown language / unknown
  register all reject with 422 **before** anything loads; the first
  submission **lazy-loads the VLM** (service policy — `loaded_models` empty
  → `["vlm"]`, VRAM 0 → 6.05GB) and registers as **service-style** in the
  idle policy (confirmed via `policy.snapshot()`); **leaving the product
  unloads the VLM immediately** (`product_left("text_hub")` → `True`),
  unlike the chatbot's ~10-minute linger; **all seven languages** translate
  successfully via a parametrized test (English, Spanish, French, German,
  Russian, Chinese, Japanese); a **~6,000-word input completes via
  chunking** at the route (more than one VLM call, non-empty result); a
  **glossary document added to the KB visibly steers terminology** at the
  route (the response's `sources` names the glossary and the mandated term
  reaches the prompt); and the **EN→DE→EN round trip** is proven precisely:
  each hop's VLM call is shown to carry the FULL text of the preceding
  call's entire output, verbatim, framed by a system prompt naming the
  correct (reversed, the second time) language direction — proving the
  round-trip *plumbing* carries arbitrarily-shaped text through two
  independent submissions without loss (the mock does not perform real
  translation; output quality is DV-048).
- **Frontend** — a live Playwright (headless Chromium) run against a real
  `uvicorn backend.main:app` confirmed, beyond pytest: clicking the
  Translation card shows its view (chatbot view hidden); submitting the
  form renders the finished (mock) translation in the result panel; the
  Copy button works; the VRAM meter rises to the VLM's footprint after
  submitting; after adding a glossary document via the real `POST
  /api/kb/add` (KB page path), a matching passage's result panel shows the
  **"grounded on: glossary.txt" chip**, and an unrelated follow-up
  translation correctly **hides** the chip again (the slot is cleared and
  repopulated per submission, not accumulated); no console errors beyond
  the browser's routine `/favicon.ico` 404 (present on every page in this
  app, unrelated to this task) and zero requests to any host other than
  the local server (no CDN). This Playwright run is a throwaway
  verification aid (not committed), matching the precedent set by Tasks
  0.2/0.3/0.7/0.11/1.1.

Full suite green (539/539, up from 474 — 65 net new: 67 new tests in
`tests/test_translate.py`, and `tests/test_text_hub.py` trimmed from 37 to
35 (its two Task-1.1 stub-echo translate tests are superseded by the real
coverage above; the input-validation smoke test and the "stubs never touch
the Model Manager" test — now scoped to Novel/Essay only — remain). No
other product's tests changed.

`python scripts/demo_translate.py` is the runnable mock-mode demo walking
every Task 1.4 "Done when" item end to end: **(1)** all seven languages
translate a test sentence, lazy-loading the VLM on the first call (VRAM 0
→ 6.05GB); **(2)** a ~9,200-word (~48,700-char) input chunks into 18 VLM
calls and reassembles into one finished result; **(3)** the SAME passage
about a fictional term translates ungrounded, then — after adding a
glossary document naming that term's mandated translation — grounded, with
the mandated term visibly reaching the prompt and the "grounded on:
glossary.txt" attribution returned, while an unrelated passage against the
same KB stays ungrounded (no false steering); **(4)** a test paragraph
round-trips EN→DE→EN, each hop's prompt proven to carry the full prior
output under the correct reversed direction; **(5)** leaving the product
unloads the VLM immediately (service-style), and — with a shortened 3s idle
window and the real background sweeper — an idle translation session also
auto-unloads a few seconds after the last submission with no further
activity (the ~5-min rule, sped up).

Deferred to Phase 8 (rows DV-048 … DV-053 above): everything needing the
real Qwen2.5-VL weights, the real `BAAI/bge-m3` embedder, and the 16GB
card — real translation QUALITY across all seven languages (DV-048, the
headline the "all seven languages translate" claim ultimately rests on);
whether the real model actually OBEYS a glossary's mandated terminology,
not just receives it in the prompt (DV-049, the headline behind
"glossary-in-KB visibly steers terminology"); real SEMANTIC (not lexical)
per-chunk terminology retrieval (DV-050, the translate-path companion to
DV-044/DV-018); cross-chunk terminology CONSISTENCY on a real book-length
translation, with and without a steering glossary — an open question that
also informs Task 1.6's long-book consistency design (DV-051); real peak
VRAM staying under 16GB across a long translation run (DV-052); and the
wall-clock feasibility of one synchronous HTTP response for a genuinely
book-length (hundreds-of-chunks) document, which may argue for a
job/progress pattern like Essay/Novel if real per-chunk generation time
makes it impractical (DV-053 — a design decision input, not a strict
pass/fail gate). The relevance-threshold tuning question (`TEXT_HUB_KB_MIN_
SCORE`) is shared with chat and already tracked as DV-047. The chunking,
the reassembly, the language/register validation, the prompt construction,
the per-chunk KB grounding mechanism, the Model-Manager lazy-load, and the
idle policy are all proven in the sandbox; only the real model's output
quality, real semantic retrieval, and real gigabytes/wall-clock are
deferred.

## Task 1.5 — Essay Writer

The Essay Writer (`backend/products/text_hub/writers.py` + the generic
async-job machinery in `backend/products/text_hub/jobs.py`, wired into
`POST /api/text_hub/essay`, `GET /api/text_hub/job/{id}`, and
`POST /api/text_hub/essay/{id}/revise`) is built and **fully exercised in the
sandbox in mock mode** by `tests/test_writers.py` (59 tests) and the runnable
demo `scripts/demo_essay.py`, plus a real-browser drive of the frontend
(`frontend/pages/text_hub.html` + `frontend/js/text_hub.js`).

What is PROVEN in the sandbox (no GPU, mock VLM): the whole pipeline shape —
essay-type normalization, the grounded outline step with its **deterministic
fallback** when the model reply is not parseable JSON (the mock never emits
JSON, so the fallback is what runs here), per-section generation **in order**
with rolling per-section summaries reaching each later section's prompt,
assembly into Markdown (`# title` / `## heading`) + a plain-text rendering for
the `.txt`/`.md` download, and single-section **revision** that re-runs only
the targeted section (the others stay byte-identical, and the input result is
not mutated). The **async-job** machinery runs for real: submit returns a job
immediately, a background worker THREAD drives generation, `GET /job/{id}`
reports live per-section progress (a gated-mock test deterministically catches
section 1 mid-write), and the job is stored in — and **wiped with** — the
ephemeral session (leaving the product 404s the job and unloads the VLM
immediately, service-style). KB grounding is real over the FAISS store: an
essay grounds on **two** KB documents and lists both as deduped sources; an
empty/irrelevant KB falls back to model-only. The Model-Manager lazy-load
(load on submit, stay resident for the revision, `~5`-min idle unload via the
real background sweeper) is all genuine code under test.

Deferred to Phase 8 (rows DV-054 … DV-059 above): everything that needs the
real Qwen2.5-VL weights, the real `BAAI/bge-m3` embedder, and the 16GB card —
real essay **quality** and hitting the ~1500-word target (DV-054, the headline
the "~1500-word essay" demonstration ultimately rests on); the real model's
**JSON outline** path + planning quality, versus the sandbox's deterministic
fallback template (DV-055); whether the rolling summaries preserve real
cross-section **coherence** (DV-056, the essay companion to Task 1.6's
long-book consistency question DV-051); whether a real revision produces a
genuine instruction-following **rewrite** of just that section (DV-057, since
the mock text may not visibly change); whether grounding actually **steers**
the prose and whether per-section retrieval is **semantic** not lexical
(DV-058, companions to DV-049 and DV-050/DV-018); and real peak **VRAM** < 16GB
across a full job + revision with the per-section wall-clock judged
UX-acceptable (DV-059). The relevance-threshold tuning question
(`TEXT_HUB_KB_MIN_SCORE`) is shared with chat/translate and already tracked as
DV-047. The pipeline, the job/progress framework, the assembly, the revision
mechanism, the KB-grounding mechanism, the Model-Manager lazy-load, and the
idle policy are all proven in the sandbox; only the real model's output
quality, real semantic retrieval, and real gigabytes/wall-clock are deferred.

## Task 1.6 — Novel Writer + long-book pipeline (200–300 pages)

Verified in the sandbox (`pytest tests/test_longform.py` — 43 tests — plus the
runnable `scripts/demo_novel.py`): the whole long-book MACHINERY runs for real
against the mock VLM + the mock feature-hash embedder. The **StoryBible** is
generated from the premise and **UPDATED after every chapter** (revision counter
== chapter count; timeline advances one event per chapter; threads scheduled and
resolved on schedule), rendered as a **token-budgeted** canon block. The
**hierarchical generation** (premise → book outline → chapter outline → scene
beats → scene prose) runs with the deterministic structural planners under the
VLM JSON path, threading one named cast through the whole book. **Rolling
summaries** (1..N−1) + the **full previous-chapter ending** reach chapter N's
prompt. **Draft retrieval** runs over a real FAISS index in a **session-local
`DraftIndex` that is provably SEPARATE from the shared Knowledge Base** (a full
run leaves the KB at zero chunks) and is wiped with the session. The
**checkpointed async job** republishes the draft-so-far after every chapter (a
mid-run poll can download it), progress shows chapter/scene, and cancellation
stops the worker. **Token budgeting** logs every call's prompt+output estimate
against the 16 384-token window and the run asserts **zero overflows** (peak
~2.8k tokens on the validation novella). The **5-chapter validation-run
consistency gate** (`check_consistency`: named cast, timeline advances in order,
every thread resolved with the central one at the finale, bible updated per
chapter, no empty chapter) passes, and the **full-length 200–300pp projection**
(chapters × calls × per-call seconds) is computed and documented in the module
README.

Deferred to Phase 8 (rows DV-060 … DV-066 above): everything that needs the
real Qwen2.5-VL weights, the real `BAAI/bge-m3` embedder, and the 16GB card —
real novel **prose quality** and whether the 5-chapter validation **reads**
consistently (DV-060, the headline the structural machinery ultimately serves);
the real model's **JSON bible** path + real per-chapter bible updates (DV-061)
and **book/chapter-outline** JSON paths (DV-062), versus the sandbox's
deterministic templates; **semantic** draft retrieval over the session-local
index (DV-063); the **risk-register go/no-go** on whether the 7B model + this
machinery hold long-range consistency well enough for the long path (DV-064, a
design-input decision mirroring DV-051); the real **full-length** 200–300pp run
with peak **VRAM** < 16GB and the checkpointed mid-run download (DV-065); and
the real per-call **wall-clock** measurement that feeds the projection (DV-066 —
the call COUNTS are already exact; only the per-call seconds were an estimate).
The StoryBible generate/update, the hierarchical planners + JSON parsing, the
rolling-summary + previous-tail assembly, the session-local FAISS retrieval and
its isolation from the shared KB, the token budgeting + overflow guard, the
checkpointed job/progress framework, the consistency gate, and the assembly/
download are all proven in the sandbox; only the real model's output quality,
real semantic retrieval, and real gigabytes/wall-clock are deferred.

## Task 1.7 — Phase 1 offline verification

Verified directly in the sandbox (mock mode, per
`dev_phases/01_SANDBOX_WORKFLOW.md` §2 — the persona routing, session/
idle-policy, KB-grounding, job/progress, and Model-Manager code paths all run
**for real** here; only the engine *outputs* and the VRAM *numbers* are
mocked): `python scripts/verify_phase1.py` boots the Text Hub app **in-process**
via `fastapi.testclient.TestClient` (not a separate `uvicorn` subprocess like
`verify_phase0.py` — see the script's own docstring for why: several checks
need to inspect exactly which `messages` reached the sandbox `MockVLMClient`,
which is only possible sharing a process with the app), drives every
API-level check, and prints **`PHASE 1 OFFLINE VERIFY: PASS (13/13 checks
passed)`**, exit 0. The 13 checks are:

- **P1-01** offline environment switches set (no outbound network access
  anywhere in the run);
- **P1-02** the fourteen personas + general are listed, and selecting each
  one routes a DISTINCT system prompt to the model (proven by inspecting the
  sandbox mock's recorded call — the mock's spoken reply never varies by
  persona, so this is the only way to prove ROUTING without real weights);
- **P1-03** the chatbot streams token-by-token over SSE and a later turn
  RECALLS a fact stated in an earlier one, within one session — proven the
  same way (the turn-3 prompt SENT to the model provably carries turn-1's
  fact; in real mode this same check reads the REPLY's own text instead,
  since a real model's reply *would* use it);
- **P1-04** selecting a different persona CLEARS the chat session, both by
  the public API contract (`turns_cleared`) and — in mock mode — provably in
  the next prompt (a switch with nothing to clear correctly reports
  `cleared=false`, not a hardcoded `true`);
- **P1-05** all seven languages translate, with three (French/Chinese/
  Japanese) additionally spot-checked against a longer, multi-paragraph
  passage that must chunk into several VLM calls;
- **P1-06** an Essay Writer job runs outline → per-section → assembly to a
  complete, well-formed result;
- **P1-07** a Novel Writer job generates a 2-chapter novel (a quick smoke
  test distinct from Task 1.6's own 5-chapter validation) whose STRUCTURAL
  consistency check (named cast, timeline, every thread resolved, zero
  token-budget overflows) passes;
- **P1-08** a KB-grounded answer works OFFLINE: model-only on an empty KB
  (no `sources` SSE event), then grounded + attributed once the correcting
  document is added (a `sources` event naming it) — the grounding
  *mechanism*, proven entirely with local FAISS + local files;
- **P1-09** the chatbot-style idle window (shortened for the run) unloads
  the VLM with no further activity;
- **P1-10** a service-style feature (translation) unloads immediately on
  leaving the product, and also on its own idle window with no further
  submissions;
- **P1-11** `POST /api/vram/release` frees every Text Hub model and returns
  the meter to baseline;
- **P1-12** leaving Text Hub wipes a dropped chat image's temp file and an
  in-flight job (a later poll 404s) while an unrelated document added to the
  shared Knowledge Base in the SAME run is left untouched (session wipe never
  touches shared state);
- **P1-13** the peak VRAM sampled at every check boundary (plus every
  idle-unload poll) across the whole run never exceeded the 16GB budget.

`pytest tests/test_verify_phase1.py` covers this: a side-effect-free syntax
check, and two integration tests that run the script **as a real subprocess**
(`python scripts/verify_phase1.py`) — deliberately, not by importing it
in-process like `tests/test_verify_phase0.py` does. The script shortens the
chatbot/service idle-unload windows via `os.environ.setdefault(...)` before
its own `from backend import config` line, so `backend/config.py`'s
module-level constants pick up the SHORTENED values only when read for the
FIRST time in a given process; merely importing the script into the shared
pytest process (which already imported `backend.config` with its un-shortened
defaults via dozens of other test modules) would either have no effect or —
depending on collection order — permanently mutate `os.environ` and freeze
`backend.config` on the shortened values for the rest of the test session,
breaking unrelated tests (`tests/test_idle_policy.py`, `tests/test_config.py`)
that assert the DEFAULT 600s/300s windows. (This exact failure mode was hit
and fixed while building this task — the first draft of the test file loaded
the script in-process for a few fast unit tests and broke `test_idle_policy.py`
depending on which test module pytest happened to collect first; the fix was
to test the script exclusively via subprocess, matching how the four Task
1.2–1.6 demo scripts are already treated — run, never imported piecemeal.)
Full suite green (644/644, up from 641 — 3 new tests in
`tests/test_verify_phase1.py`; no other test file changed).

`python scripts/verify_phase1.py` is the runnable mock-mode demo/acceptance
script itself: peak VRAM 6.05GB (the VLM alone — Text Hub never loads
anything heavier) over ~80 samples, all 13 checks green in under 10 seconds.
`docs/VERIFY_PHASE1.md` is the human checklist (chatbot streaming + recall →
all fourteen personas answering in character → persona-switch clearing →
seven-language translation → essay + a 2-chapter novel → a KB-grounded
answer offline → VRAM ≤ 16GB with idle unloads firing → Release VRAM →
session wipe) walked with the cable out.

Deferred to Phase 8 (rows DV-067 … DV-070 above, plus the per-feature rows
DV-040 … DV-066 each PASS line names): the same `verify_phase1.py` passing
**in real mode** on the 16GB production machine (DV-067 — the aggregate
acceptance gate tying together every Task 1.2–1.6 per-feature row); the whole
verify + a manual Text Hub round-trip running with the network **physically
disconnected** and making zero outbound requests (DV-068 — absence-of-network
is not provable in the sandbox); real peak VRAM staying < 16GB across the
full run and returning to baseline (DV-069); and the browser-observed UX the
script cannot automate — each persona chip visibly steering the real model in
character, the token-by-token typing effect, the "session cleared" banner,
the essay/novel live progress bars, the download buttons, and the in-page
Release VRAM button (DV-070). The verification harness, every API-level
check, and the checklist are all proven in the sandbox; only the real
engines, the real gigabytes, and the physical cable-out run are deferred.

## Task 2.1 — ComfyUI API driver

Verified directly in the sandbox (mock mode, per
`dev_phases/01_SANDBOX_WORKFLOW.md` §2 — the whole driver runs **for real**
here except the ComfyUI process/HTTP/WebSocket touchpoints, which are mocked):
`pytest tests/test_comfy_driver.py` (76 tests) covers all five pieces of
`backend/comfy_driver.py`. **Workflow loading + injection** (pure Python):
API-format load with the `{"prompt": …}` unwrap, the UI-graph export rejected
with a pointer to *Save (API Format)*, missing-file / bad-JSON / missing-
`class_type` errors; node addressing by id / `#id` / `title:` / `class:` /
bare-then-title with ambiguity + not-found errors naming the available
ids/titles; injection in list / `{selector: {field: value}}` / dotted /
`field`+`value` forms, a deep-copy that never mutates the caller's workflow,
and typo guards on unknown node/field. **Model-file manifest**: `MODEL_TABLE`
base ∪ `config.COMFY_AUX_MODEL_FILES`, loader-node reference collection, and
strict-in-mock validation that rejects an unknown filename (warns in real).
**MockComfyClient** (the sandbox behavior mock): a full round-trip returning a
valid Pillow placeholder PNG at the injected size + a sidecar, the ordered
progress event stream (`start`→`progress`×N→`executed`→`complete`), batch-size
honoured, injected params recorded, and the input-image upload+inject path.
**Robust error surfacing + OOM fallback**: the sentinel/`COMFY_MOCK_FORCE_OOM`
raise a typed `ComfyOutOfMemoryError` (a `ComfyExecutionError` subclass) with
node id/type; a node-error sentinel raises a non-OOM `ComfyExecutionError`;
`run_workflow_with_fallback` retries the lighter variant on OOM, fires the
`on_downgrade` hook, and does NOT swallow non-OOM errors. **The REAL
ComfyClient** is exercised against an `httpx.MockTransport` (submit `/prompt`
with `node_errors`→`ComfyPromptRejectedError`, HTTP 400, connect-error→
`ComfyNotRunningError`, `/view` bytes, `/free` posted + connect-error swallowed,
`/upload/image`, `/system_stats`, ws→wss URL derivation) **and a fake
WebSocket** (progress/executed/executing-null tracking, other-prompt-id
filtering, OOM vs generic `execution_error` classification, a deadline
`ComfyTimeoutError`, and a full submit→track→fetch→history-merge
`execute_workflow`). **ComfyUIManager** (against injected fake processes /
health checks / clocks — no ComfyUI binary): the pinned launch command
(`--listen`/`--port`/`--disable-auto-launch`), `ComfyFilesMissingError` naming
the missing portable files, readiness polling, process-exit-during-startup and
startup-timeout→kill, graceful `stop()` + `BackendStopTimeout` on a wedged
process, `kill()`, idempotent `start()`, lazy `load()`, and `free_memory()`
delegating to the client. **Model Manager integration**: a `ModelManager` over
a comfy MODEL_TABLE drives `ComfyUIManager` — `acquire` starts ComfyUI,
`release_all` calls `/free` while keeping the process warm, a separate `stop()`
kills it — plus the wiring assertions that `_default_comfy_backend()` resolves
to `ComfyUIManager` in real mode and `MockComfyUIBackend` in mock, and
`get_client()` returns the real client in real mode. **The poll router**
(`GET /api/comfy/job/{id}` + `/api/comfy/jobs`) returns a completed job and
404s a missing one. Full suite green (720/720).
`python scripts/test_comfy_driver.py` is the runnable mock-mode acceptance
demo (also the GPU smoke script): estimated VRAM 0.00 → 14.50GB on acquire, the
bundled `trivial.json` round-tripping with a printed 0→100% progress stream and
a saved placeholder PNG, the typed `ComfyOutOfMemoryError` + fallback to the
lighter variant, and back to 0.00GB after `release_all()`.

Deferred to Phase 8 (rows DV-071 … DV-076 above): everything needing the real
`engines/comfyui/` portable, the real HTTP+WebSocket wire protocol of this
ComfyUI build, and the 16GB card — the real headless start/stop via the Model
Manager (DV-071, launch flags blind-authored per §5), a real workflow
round-trip with live WebSocket progress + a fetched `/view` image (DV-072),
ComfyUI `/free` dropping real VRAM after a weighted Flux recipe loads (DV-073,
paired with Task 2.3), a real node error surfacing as a typed
`ComfyExecutionError` (DV-074), a genuine CUDA OOM classified as
`ComfyOutOfMemoryError` with the fallback retrying the Q5_K_S variant (DV-075),
and the custom-node bundle (ComfyUI-GGUF + a MultiGPU/DisTorch T5→RAM offload
node, controlnet_aux, x-flux-comfyui, MistoControlNet-Flux-dev, ReActor,
PuLID-Flux) installing into the portable and loading offline with ComfyUI-
Manager in offline mode (DV-076, `docs/COMFYUI_CUSTOM_NODES.md`). Every
interface, the injection/validation/progress/fallback plumbing, the job-poll
surface, and both the pytest suite and the acceptance script already exist —
Phase 8 is a config flip plus the blind-authored-artifact reconciliation the
workflow budgets for.

## Task 2.2 — Image Studio page + mode switcher

No hardware-, model-, or GPU-dependent checks in this task — it is
deliberately the same shape as Task 1.1 (the Text Hub routing shell): a
frontend mode switcher plus one **stub** endpoint per mode, with **no
Model Manager, ComfyUI, or Knowledge-Base involvement anywhere**. Every
item in its sandbox-tier "Done when" (all mode panes render and switch
cleanly; forms POST to stub endpoints; VRAM flat until submit) is verified
directly in the sandbox. No rows added.

Verified directly in the sandbox: `pytest tests/test_image_studio.py` covers
`frontend/pages/image_studio.html` (all eight modes present; the deferred
modes carry the "coming soon" badge — three at Phase 2, two once Phase 3
activated Virtual Staging; no CDN/external links, the JS/CSS are served
locally) and every route in
`backend/products/image_studio/service.py` — `generate` (t2i validates a
non-empty prompt; i2i/reference require ≥1 image and reject an undecodable
one; batch clamps to `IMAGE_STUDIO_MAX_BATCH`), `inpaint`/`outpaint`
(outpaint measurably widens the canvas in the chosen direction),
`removebg`/`replacebg` (replace requires a prompt), `upscale` (scales the
output dimensions by the requested factor; rejects an unsupported one),
`facerestore` (strength clamps into `[0, 1]`), `tryon` (both images
required), `subject/train` (enforces `IMAGE_STUDIO_MIN_SUBJECT_IMAGES`;
completes with **zero images** but an epoch/loss summary in `meta` — Custom
Subject training has no image output, by design), `subject/infer`,
`subject/loras` (starts empty), `faceswap`, and `childface` (age clamps to
`0-17`; `meta.novelty` is always `True`). Every job round-trips through the
shared `GET /api/image_studio/job/{id}` poll to `status: "complete"` with a
Pillow-rendered, base64-embedded PNG that decodes cleanly. A session wipe
(`POST /api/session/wipe {"product_id": "image_studio"}`) 404s a
previously-completed job — the exit-wipe hook §4.4 asks for ("Live
inputs/outputs are wiped on exit"), reusing the same `SessionStore` essay/
novel jobs already rely on. A sweep test and the Model-Manager/VRAM-meter
assertion inside every other test confirm `models/status` and
`/api/resources` stay at the exact baseline
(`{"active_product": null, "loaded_models": [], "estimated_vram_gb": 0.0}`,
`vram.used_gb == 0.0`) through **every** mode's submit — the stub never
calls `model_manager.acquire()` at all, so "VRAM flat until submit" holds
in the strongest form until Tasks 2.3-2.9 wire each mode's real recipe.
Full suite green (763/763 — see the note below on the two unrelated fixes
that got the pre-existing sandbox back to fully green, and the follow-up
review-findings pass after this task's PR merged).

`python scripts/demo_image_studio.py` is the runnable mock-mode acceptance
demo: opening the product and listing the (empty) LoRA picker load
nothing; one job per mode (all four Edit sub-tools, both Custom-Subject
actions, both Face-Swap actions) is submitted and polled to completion,
printing each result's decoded size (or, for training, the loss/epoch
summary); five validation rejections are shown; `models/status` and the
VRAM meter are asserted at baseline both before and after every
submission; and the exit-wipe hook is demonstrated (a job 200s, a wipe,
then the same job 404s).

A headless-Chromium (Playwright) run against a live uvicorn instance
additionally confirmed on the real rendered page: all eight mode buttons
render with the active ones switching cleanly between their form/
results panes and the "coming soon" ones (three at Phase 2; Virtual Staging
later went live in Phase 3) showing their placeholder text with no form at
all; the VRAM meter reads exactly 0.0/16.0 GB on
open and stays there through clicking every mode button, every sub-mode
pill, and uploading images into every dropzone; submitting Generate,
Edit (each sub-tool), Try-On, Custom Subject (train + infer), and Face
Swap (both sub-tools) all show the shared progress bar advance and then
populate the results grid with a real (placeholder) PNG that opens in the
lightbox on click, downloads via its Download link, and — where wired —
"Use as input" round-trips the result back into the mode's upload slot;
and the browser made zero non-127.0.0.1 network requests throughout.

**Unrelated environment fix bundled with this task's setup** (not a code
change — no repository files touched): this session's sandbox container
started with the `cryptography`/`cffi` system packages in a broken state
(`_cffi_backend` missing, causing a Rust/PyO3 panic on import), which made
`pdfminer.six`-backed PDF parsing crash and cascaded into 9 pre-existing,
unrelated test failures across `test_kb_ingest.py`, `test_verify_phase0.py`,
and `test_visual_packs.py` — reproduced first on a clean `main` checkout
(stashing every Task-2.2 change) to confirm they predate this work, then
fixed at the environment level with
`pip install --force-reinstall --no-deps --ignore-installed cffi
cryptography`. A tenth pre-existing failure
(`test_verify_offline_install.py::test_main_strict_fails_when_heavy_wheels_absent`)
was a side effect of this session's own `pip install -r requirements.txt`
having pulled in `sentence-transformers`/`faster-whisper` (both lazily
imported everywhere in `backend/`, never required for mock mode) — that
test asserts `--strict` fails **because** those heavy KB packages are
absent, so `pip uninstall sentence-transformers faster-whisper` restored
the intended lean-sandbox condition without touching any application code.
All 12 were confirmed pre-existing/environmental, not caused by this
task's diff, before being fixed; the full suite is green with both fixes
applied.

**Follow-up review-findings pass** (after this task's PR merged, mirroring
the `fix(phase2): comfy_driver review findings` precedent that followed
Task 2.1): four independent review agents (backend correctness, frontend
JS correctness, removed-behavior/reuse, and a fresh-eyes sweep) were run
against the merged diff. Six confirmed, worth-fixing findings, all applied:
(1) `_run_training_job` wrote `job.meta["epoch"]`/`["loss"]` directly
instead of through a locked mutator, unlike every other `ImageJob`
mutation — fixed by adding `ImageJob.update_meta()`; (2) `subject_infer`
ran its output size through `_clamp_size` (meant for echoing an
*uploaded* image's own dimensions in edit/try-on/face-swap) while
`generate`, the same "no input image, render at the requested size"
shape, did not — a 1024×1024 request silently rendered 768×768; fixed by
giving `subject_infer` the same direct-size handling as `generate`, with
a new regression test (`test_subject_infer_honors_the_requested_size_
like_generate_does`); (3) a second instance of the `.studio-form[hidden]`
CSS-cascade bug found during this task's own Playwright pass —
`.hub-field[hidden]` was also missing its `display: none` override, so
Edit's outpaint-direction and replace-background-prompt fields (toggled
by a checkbox, not a mode switch) never actually hid; (4) Face Swap's
Swap and Child-Face sub-forms shared one `pollJob` key, so submitting one
then switching sub-tabs and submitting the other before the first
finished silently orphaned the first form's submit button in its
disabled state — fixed with distinct `"faceswap-swap"`/`"faceswap-
childface"` poll keys; (5) Generate's "Input image" upload field was
shown (but never read) in reference-guided mode — narrowed its
`data-show-for` to `i2i` only, matching what the JS actually submits;
(6) `tests/test_image_studio.py`'s `studio_env` fixture didn't clear the
idle policy like Text Hub's analogous fixture does — harmless today (no
endpoint here registers with it yet) but added for parity before Tasks
2.3+ wire a real one. Findings (3)-(5) were re-verified live via a fresh
Playwright pass (checking the exact previously-broken scenarios); all
were reproducible before the fix and resolved after. Full suite green
(763/763) with all six fixes applied.

## Task 2.3 — Generate: T2I, img2img, reference-guided

Five deferred rows (**DV-077…DV-081**) — everything needing the real GPU,
Flux weights, or ComfyUI: the three sub-modes rendering correct images,
per-sub-mode peak VRAM < 16GB, the fp8→Q5_K_S OOM fallback firing on a
*genuine* CUDA OOM, the blind-authored recipe node/preprocessor names
reconciling on the real ComfyUI build (T5→RAM offload loader, XLabs
`ApplyFluxIPAdapter`, `SetUnionControlNetType`, `AIO_Preprocessor`), and the
depth/canny/pose ControlNet modes. Run the manual test matrix
`python scripts/test_generate.py {t2i,i2i,reference,oom-fallback,all}` in real
mode on the GPU machine (Phase 8) and paste the output.

Verified directly in the sandbox (mock mode — per
`dev_phases/01_SANDBOX_WORKFLOW.md` §2 the Model Manager, idle policy, driver
plumbing, job/progress, and the OOM→fallback control flow all run **for
real**; only the Flux render itself is a Pillow placeholder):
`pytest tests/test_image_studio.py` now covers the real Generate path —

- **Recipes are structurally sound.** All three recipes + their Q5_K_S
  fallbacks (`generate_{t2i,i2i,ref}.json`, `*_q5ks.json`) parse as API-format,
  validate every referenced model **filename** against the offline-bundle
  manifest (`known_model_files()`), and every parameter the service injects
  (addressed by node `_meta.title`) resolves to a real node/input —
  `test_every_generate_recipe_parses_validates_and_is_injectable`. The fp8
  variants reference `flux1-dev-fp8.safetensors`; the Q5_K_S variants reference
  `flux1-dev-Q5_K_S.gguf`; both carry the RAM-offloaded T5 GGUF encoder.
- **Generate lazy-loads the fp8 base through the Model Manager** (service
  policy): the VRAM meter (Model-Manager estimate) rises from 0 to 14.5GB on
  submit and stays warm across iterative generation; leaving the product
  (`product_left`) and Release VRAM both unload it back to baseline —
  `test_generate_loads_fp8_base_through_the_model_manager`,
  `test_generate_leaving_the_product_unloads_the_base`,
  `test_release_vram_frees_the_generate_base`.
- **The fp8→Q5_K_S OOM fallback runs for real.** Raising the resolution ≥1536px
  appends the OOM sentinel to the fp8 primary, so the mock raises a typed
  `ComfyOutOfMemoryError`; `run_workflow_with_fallback` retries once on the
  Q5_K_S variant, and the service swaps `image_primary`→`image_control`
  (freeing the fp8 first, so the estimate never stacks the two bases — peak
  stays < 16GB). The job completes with `meta.variant=="fallback"`,
  `base=="Q5_K_S"`, `downgraded==True` —
  `test_generate_reference_oom_falls_back_to_q5ks`.
- **img2img + reference wiring:** i2i honors the input image + `denoise`
  strength; reference carries 1–2 images (IP-Adapter + optional ControlNet
  structure) with the depth/canny/pose control modes injecting the matching
  Union type + `controlnet_aux` preprocessor, and `control="none"` disabling
  ControlNet (strength 0) —
  `test_generate_i2i_uses_the_input_image_and_denoise`,
  `test_generate_reference_with_control_mode_round_trips`,
  `test_generate_params_reference_*`. The frontend Generate pane wires the
  control selector, the denoise slider, and all five aspect presets —
  `test_generate_pane_wires_control_denoise_and_aspect_presets`.
- **Thread-safety:** the background worker's `job.meta` writes go through a
  lock-holding `ImageJob.update_meta` (a concurrent poll doing `dict(self.meta)`
  can no longer hit "dictionary changed size during iteration"); the 503
  load-failure contract, `denoise=0.0` identity, all three control modes
  (incl. `pose`→`openpose`), the reference 1–2 image cap, and the fp8/Q5_K_S
  recipe pair-equivalence are all covered.
- **Full suite green (782/782).**

`python scripts/test_generate.py all` is the runnable manual test matrix (one
command per sub-mode, mock-runnable here and real on the GPU box): it drives
the real `POST /api/image_studio/generate`, polls each job, and prints the
result size, the base format used (fp8 / Q5_K_S), and the per-sub-mode peak
VRAM (asserting < 16GB). `python scripts/demo_image_studio.py` shows the whole
Image Studio with Generate real end to end (VRAM rises on submit, the OOM
fallback downgrades to Q5_K_S, leaving the product unloads).

## Task 2.4 — Edit: inpaint/outpaint, background, upscale, face restore

Eight deferred rows (**DV-082…DV-089**) — everything needing the real GPU,
FLUX.1-Fill / BiRefNet / Real-ESRGAN / GFPGAN weights, or ComfyUI: inpaint
respecting the painted mask precisely, outpaint extending the canvas, BiRefNet
removal returning a clean transparent PNG **base-independent** (no Flux base on
the meter), background replacement chaining removal → Fill re-composition,
Real-ESRGAN 2×/4× and GFPGAN restore running **base-independent** (the "plain
upscale never pulls 11GB of fp8 into VRAM" guarantee), the blind-authored Edit
recipe nodes reconciling on the real ComfyUI build, and peak VRAM < 16GB per
sub-mode with a clean base swap on the meter. Run the manual test matrix
`python scripts/test_edit.py {inpaint,outpaint,removebg,replacebg,upscale,facerestore,all}`
in real mode on the GPU machine (Phase 8) and paste the output.

Verified directly in the sandbox (mock mode — per
`dev_phases/01_SANDBOX_WORKFLOW.md` §2 the Model Manager, idle policy, driver
plumbing, job/progress, and the exact-key acquisition all run **for real**;
only the Fill/BiRefNet/Real-ESRGAN/GFPGAN render itself is a Pillow placeholder):
`pytest tests/test_image_studio.py` (76/76) now covers the real Edit path —

- **Six recipes are structurally sound.** `inpaint`, `outpaint`, `removebg`,
  `replacebg`, `upscale`, `facerestore` parse as API-format, validate every
  referenced model **filename** against the offline-bundle manifest
  (`known_model_files()` now includes `flux1-fill-dev-fp8.safetensors`,
  `RealESRGAN_x2plus.pth`, and the pre-existing BiRefNet/GFPGAN/ESRGAN files),
  and every parameter the service injects resolves to a real node/input —
  `test_every_edit_recipe_parses_validates_and_is_injectable`.
- **Base-independence is enforced at the recipe AND the Model-Manager level.**
  `removebg`/`upscale`/`facerestore` reference NO `flux1-*` file
  (`test_base_independent_edit_recipes_load_no_flux_checkpoint`), and their
  endpoints load ONLY the small tool key (`image_removebg` ~1GB / `image_upscale`
  ~0.5GB / `image_facerestore` ~1GB) with the Flux/Fill base UNLOADED on the
  meter — `test_{removebg,upscale,facerestore}_runs_base_independent_*`. New
  `MODEL_TABLE` rows (`image_removebg`/`image_upscale`/`image_facerestore`)
  account for their footprints separately.
- **`_acquire_edit_models` keeps the resident set exact.** Switching from an
  inpaint (Fill base) to a base-independent tool unloads the Fill base first, so
  the meter drops to the tool's footprint instead of stacking —
  `test_switching_to_a_base_independent_tool_unloads_the_fill_base`; the same
  holds coming from a warm Generate fp8 base
  (`test_switching_from_generate_to_an_edit_tool_swaps_the_base`). This is the
  sandbox stand-in for the "plain upscale never pulls 11GB of fp8 into VRAM"
  meter check (real gigabytes → DV-086/DV-089).
- **Inpaint requires the painted mask.** The mask-brush canvas
  (`frontend/js/mask_brush.js`) exports a natural-resolution B/W PNG that the
  endpoint uploads + injects alongside the image (both resized together to stay
  aligned); a missing mask is a 422, not a silent full-image edit —
  `test_inpaint_requires_a_painted_mask`. Outpaint needs no mask
  (`ImagePadForOutpaint` generates it) and widens the canvas in the chosen
  direction — `test_outpaint_extends_the_canvas_in_the_chosen_direction`.
- **Fill-based sub-modes fit 16GB:** inpaint/outpaint load only `image_inpaint`
  (~11GB); replacebg co-loads BiRefNet + Fill (~12GB) — both < 16GB
  (`test_inpaint_round_trips_and_loads_the_fill_base`,
  `test_replacebg_chains_birefnet_and_the_fill_base`). Leaving the product and
  Release VRAM both unload Edit's models
  (`test_leaving_the_product_unloads_edit_models`,
  `test_release_vram_frees_edit_models`), and a real load failure surfaces as a
  503 before the job starts (`test_edit_returns_503_when_models_fail_to_load`).
- **Full suite green.**

`python scripts/test_edit.py all` is the runnable manual test matrix (one
command per sub-mode, mock-runnable here and real on the GPU box): it drives the
real `POST /api/image_studio/*` Edit endpoints, polls each job, prints the
result size + base + resident keys + peak VRAM (asserting < 16GB), and asserts
each base-independent sub-mode ran with the Flux/Fill base UNLOADED.
`python scripts/demo_image_studio.py` shows the whole Image Studio with Edit
real end to end (inpaint on the Fill base; removebg/upscale/facerestore
base-independent with the base unloaded on the meter).

## Task 2.5 — Control-heavy tasks on GGUF: sketch-to-image + style transfer

Rows **DV-090…DV-096**. The two Phase-2 tasks the format rule forces onto the
Flux GGUF **Q5_K_S** control base (`image_control`) rather than fp8, because fp8
+ a ControlNet busts 16GB (§4.3). Everything is built and sandbox-verified in
mock mode; what needs the GPU is the render quality, the *measured* peak VRAM,
and the real-ComfyUI node reconciliation.

**Sandbox-verified now (mock mode):** the two endpoints (`POST
/api/image_studio/{sketch,style}`), the four recipes (`sketch.json`,
`sketch_union.json`, `style_cn.json`, `style_cn_ip.json` — all parse, validate
against the offline-bundle manifest, and reference **Q5_K_S, never fp8**), the
sequential-pass orchestration (a style run WITH a reference splits into a
ControlNet structure pass + an IP-Adapter style pass with a ComfyUI `/free`
between them, so the two control models never co-reside), the Q5_K_S→Q4_K_M OOM
fallback (a `unet_name` swap, forced in the sandbox by raising the resolution
past `IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX`), the Model-Manager lazy-load /
service-policy unload / one-product-at-a-time swap, and the per-run VRAM
ESTIMATE logging (`est_stacked_vram_gb` ~14.6GB vs sequential `est_peak_vram_gb`
~13.0GB, both < 16GB — the design's "~13–15GB stacked" prediction). `tests/
test_image_studio.py` covers all of this; `python scripts/demo_sketch_style.py`
narrates it end to end in the sandbox.

**Deferred to Phase 8 (the GPU):** DV-090 sketch → a coherent render;
DV-091/DV-093 the *measured* peak VRAM (< 16GB, ~13GB sequential vs the ~13–15GB
stacked prediction); DV-092 style transfer visibly preserves the content's
structure; DV-093 the sequential-pass path is demonstrably used at 1024px (two
prompt submissions + a `/free` in `comfyui.log`); DV-094 the Q4_K_M fallback
fires on a *real* OOM; DV-095 the blind-authored control node/type/preprocessor
names resolve on the installed custom nodes (MistoLine apply graph,
`AIO_Preprocessor` names, `SetUnionControlNetType` type strings,
`ApplyFluxIPAdapter`); DV-096 switching control mode ↔ other products unloads
the Q5_K_S base cleanly.

**Update 2026-12-10 (KI-105):** Style with a reference no longer splits into
sequential passes. It runs `style_stacked.json`, the ControlNet and the
IP-Adapter in one pass (`style_cn_ip.json` is removed), because the
ControlNet-free second pass could not show the reference without losing the
photo's layout, and the stack measured 12.3–13.8GB at 1024². DV-093 was re-run
on that path. Union sketch jobs now run at strength 0.5 / end 0.6 (KI-107).

`python scripts/test_sketch_style.py {sketch-mistoline,sketch-union,style-cn,
style-stacked,style-oom,all}` is the runnable manual test matrix (one command
per case, mock-runnable here and real on the GPU box): it drives the real
endpoints, polls each job, prints the base quant + whether the sequential path
ran + peak VRAM (asserting < 16GB), and asserts the sequential peak is lighter
than the stacked estimate and that the Q4_K_M fallback fired for `style-oom`.

## Task 2.6 — Try-On (CatVTON-Flux on FLUX.1-Fill-dev)

Rows **DV-097…DV-102**. Virtual try-on (`01_PROJECT_DESIGN.md` §4.2b "Virtual
try-on"): **FLUX.1-Fill-dev fp8 + the CatVTON-Flux LoRA + mask/densepose prep**.
The risk register prefers **CatVTON over IDM-VTON on 16GB** — CatVTON is a small
LoRA on a base already in the bundle (`image_inpaint`, shared with Edit), while
full IDM-VTON weights need ~40GB — so the meter shows only the ~11GB Fill base.

CatVTON is an **inpainting** try-on: it regenerates the person's clothing region
(the agnostic mask) conditioned on the garment, which is concatenated beside the
person (`tryon.json`: Fill + `LoraLoaderModelOnly` + `ImageConcanate` +
`SolidMask`/`MaskComposite` inpaint + `ImageCrop`). The **mask/densepose prep**
(`tryon_prep.build_agnostic_mask`) is a contract with two implementations
(`config.component_mode("tryon_mask")`): **real** runs the SCHP+DensePose
`tryon_mask.json` recipe via the driver (loads no Fill base); **mock** builds a
deterministic geometric clothing mask (pure Pillow) so the whole flow — the
auto-mask preview, the manual mask-brush fallback (reusing the Task 2.4 canvas),
and the Fill inpaint — runs end to end in the sandbox and is assertable in tests.
The clothes-designer flow reuses the Generate T2I recipe (`POST /generate`) and
feeds the garment into try-on in one click (no new recipe).

**Verified in the sandbox (mock):** the routing + request/response shape, the
mask/densepose prep contract (the geometric mask lines up with the person, covers
the correct body band per category, and is binary), the auto/manual mask sources,
the Model-Manager lazy-load / service-policy unload / one-product-at-a-time swap
(try-on shares the `image_inpaint` Fill base with Edit; a generate→try-on submit
unloads the fp8 base first), the 503-on-load-failure contract, the `/tryon/mask`
preview loading NOTHING, the recipe JSONs parsing + validating (Fill + CatVTON
LoRA present, no plain Flux base; the mask recipe loads no Flux base), and the
per-run VRAM estimate (~11GB < 16GB). `tests/test_image_studio.py` +
`tests/test_tryon_prep.py` cover all of this; `python scripts/demo_tryon.py`
narrates it end to end (and writes the geometric agnostic mask + placeholder
results to `scripts/_demo_out/tryon/`).

**Deferred to Phase 8 (the GPU):** DV-097 try-on results are plausible on the
2×2 matrix (real CatVTON render quality); DV-098 automatic masking works on real
standing full/half-body photos (SCHP+DensePose, per category); DV-099 the manual
mask-brush fallback regenerates exactly the painted region; DV-100 the *measured*
peak VRAM < 16GB (Fill ~11GB + the small LoRA + the mask models); DV-101 the
blind-authored `tryon.json` / `tryon_mask.json` node/widget/filenames resolve on
the installed CatVTON-Flux + KJNodes + core nodes (`ImageConcanate`, `SolidMask`/
`MaskComposite`/`ImageCrop`, `LoraLoaderModelOnly`, `InpaintModelConditioning`,
`CatVTONAutoMasker` + `cloth_type` + the SCHP/DensePose files); DV-102 the
clothes-designer flow end to end on the GPU (T2I garment → try-on, base swap
clean).

`python scripts/test_tryon.py {p1g1,p1g2,p2g1,p2g2,manual,mask,designer,all}` is
the runnable manual test matrix (**2 people × 2 garments** + the manual-mask
fallback + the auto-mask preview + the designer flow; one command per case,
mock-runnable here and real on the GPU box): it drives the real endpoints, polls
each job, prints the mask source + garment category + peak VRAM (asserting the
Fill base is the only thing resident and peak < 16GB), and asserts the `/tryon/
mask` preview loads nothing. Use `--person PATH` / `--garment PATH` for real
photos.

## Task 2.7 — Custom Subject trainer (FluxGym + VLM captioning)

Rows **DV-103…DV-110**. The Person/Object LoRA trainer (`01_PROJECT_DESIGN.md`
§4.2 "Custom Subject", §4.2b "Custom Subject — training": Flux.1-dev **fp8**
required — GGUF cannot train; FluxGym; VLM captioning): upload 10–30 images →
`POST /subject/caption` VLM-auto-captions each one (memory-guarded, one image
per prompt) with a unique trigger token minted per run → the captions surface
in a **mandatory review table** (the train endpoint rejects caption sets that
don't pair 1:1 with the images or that lost the trigger token) →
`POST /subject/train` builds the kohya dataset (images + edited captions +
`dataset.toml` with `keep_tokens=1`, shuffle off), acquires the `lora_train`
row **exclusively** (`ModelManager.acquire(..., exclusive=True)` — every other
product's load raises `ExclusiveGpuLockError` → a readable 503), and launches
the FluxGym/kohya `flux_train_network.py` invocation headless in the **16GB
low-VRAM profile** (adafactor, `--fp8_base`, gradient checkpointing, latents +
text-encoder outputs cached to disk) with documented Person/Object presets
(dim 16/8, lr 8e-4, 16/12 epochs, 10/8 repeats @ 512 — the rationale in
`config.py` §15f + `docs/FLUXGYM_SETUP.md`) → kohya stdout is parsed
(`epoch N/M`, `steps: …| cur/total`, `avr_loss=X`) into the pollable job with
a bounded loss-history curve → the `.safetensors` moves into the shared
`loras/` store with a JSON sidecar and is offered as a download. Training jobs
live in a wipe-surviving registry (leaving the page never kills a run; the
pane re-attaches via `GET /subject/train/status`); Cancel and Release VRAM
(the row's unloader) abort the subprocess. `docs/FLUXGYM_SETUP.md` documents
the offline FluxGym install and the dev-machine train-and-import alternate
path.

**Verified in the sandbox (mock):** the full flow end to end against
`scripts/mock_fluxgym.py` — a REAL subprocess emitting FluxGym/kohya-shaped
log lines and writing a valid minimal `.safetensors` — so the subprocess
launch, line-by-line progress/loss parsing, cancellation, failure surfacing
(non-zero exit → tail excerpt on the job), LoRA publication + sidecar +
download, the caption endpoint (real memory guard; mock VLM captions), the
mandatory-review validation (422s), the exclusive lock (other products 503
during a run; released after complete/cancel/Release-VRAM), the
one-at-a-time 409, wipe-survival + re-attach, and the loss-history cap.
`tests/test_subject_train.py` + the updated `tests/test_image_studio.py` and
`tests/test_model_manager.py` cover all of it; `python
scripts/demo_subject_train.py` narrates it end to end.

**Deferred to Phase 8 (the GPU):** DV-103 the offline FluxGym install; DV-104
the **done-when headline** (a real small-epoch run whose trigger token
generates the subject via Task 2.8); DV-105 measured peak VRAM within 16GB
across all run phases (12G `--split_mode` fallback documented); DV-106 the
exclusive lock + Cancel/Release-VRAM abort on hardware; DV-107 the
blind-authored kohya flags + stdout-parsing reconciliation; DV-108 real-photo
VLM caption quality under the guard; DV-109 the dev-machine import path;
DV-110 overnight wipe-survival + re-attach on the real machine.

## Task 2.8 — Custom Subject inference (LoRA upload + generate)

Rows **DV-111…DV-116**. The infer half of Custom Subject
(`01_PROJECT_DESIGN.md` §4.2b row "Custom Subject — inference": Flux.1-dev
**fp8** + a trained/uploaded `.safetensors` LoRA), a deliberately small delta
on Task 2.3's Generate T2I plumbing (`backend/products/image_studio/
subject_infer.py`): `resolve_lora()` maps an optional `lora_id` onto the
shared store Task 2.7 writes to (`None` runs a plain T2I render — literally
`generate_t2i.json`, byte-identical to Generate's t2i sub-mode); picking a
LoRA instead targets `workflows/subject_infer.json` (the same recipe plus a
`LoraLoaderModelOnly` node, `Load Subject LoRA`) with `lora_name` +
`strength_model` injected from the request. `POST /subject/lora/upload`
(multipart) is the §4.4 "...or upload a LoRA and generate" slot: a REAL,
engine-independent structural check (the safetensors 8-byte header length +
JSON tensor-map parses and names at least one real tensor — no GPU/model
weights needed) plus a size cap, then the file is published into the SAME
shared store with a sidecar in the same shape, so it lists/downloads/selects
exactly like a trained LoRA with no separate code path. No separate
Model-Manager row for the LoRA — like Try-On's CatVTON LoRA it attaches
inside the workflow graph, so the meter shows only the ~11GB fp8 footprint
Generate already fits, and there is no documented Q5_K_S OOM fallback for
this row (a small LoRA rides comfortably inside that headroom). Because the
LoRA's filename is legitimately dynamic (trained/uploaded runtime state, not
a shipped bundle file), `backend/comfy_driver.py` gained a small generic hook
— `known_model_files(extra=...)` / `validate_workflow(...,
extra_known_models=...)` / `run_workflow(..., extra_known_models=...)` — so a
per-call dynamic filename passes mock-mode strict validation without
weakening it for every other (genuinely fixed) loader in the same recipe;
future dynamic-LoRA recipes (e.g. Storyforge's character/style LoRAs, §4.2b)
reuse the same hook.

**Verified in the sandbox (mock):** the LoRA-vs-no-LoRA routing (an unknown
`lora_id` 404s, mirroring the download endpoint; omitting it runs the exact
Generate T2I recipe); the safetensors header sniff (accepts the mock
trainer's own valid minimal file, rejects garbage/truncated/malformed-tensor/
metadata-only content); the upload endpoint (extension/size/content
rejection, successful publish + sidecar shape, immediate listing via the
SAME `list_loras()` Task 2.7 uses, immediate use in a subsequent Infer
submit); `build_plan`'s pure param-shaping (two different requested
strengths inject two different `strength_model` values into the identical
LoRA node — the plumbing-level proof behind "the strength slider visibly
changes influence"); the recipe parses/validates/injects (both with a LoRA,
using `extra_known_models`, and without one); the Model-Manager acquisition
(no separate row; swaps out a warm VLM left over from captioning; leaving the
product / Release VRAM frees it; a load failure surfaces as a 503); and the
`comfy_driver.extra_known_models` hook itself (known_model_files/
validate_workflow/run_workflow, end to end). `tests/test_subject_infer.py` +
the updated `tests/test_image_studio.py` and `tests/test_comfy_driver.py`
cover all of it; `python scripts/demo_subject_infer.py` narrates it end to
end (train a quick mock LoRA, infer with no LoRA / a low-strength store LoRA
/ a high-strength one / an uploaded external one, plus the 404 and
upload-rejection error paths).

**Deferred to Phase 8 (the GPU):** DV-111 the **done-when headline** (a real
LoRA's trigger token visibly generates its subject); DV-112 the strength
slider's measured perceptual effect on a real render; DV-113 measured peak
VRAM confirms no separate footprint for the LoRA; DV-114 the
`extra_model_paths.yaml` bridge actually resolves the store for ComfyUI's
real `LoraLoaderModelOnly`; DV-115 the upload slot accepts a real
third-party Flux LoRA, not just this project's own trainer output;
DV-116 base-swapping with real engines when Infer follows captioning or
another Image Studio mode.

`python scripts/test_subject_infer.py {none,lora,strengths,upload,404,all}`
is the runnable manual test matrix (mock-runnable here, real on the GPU box):
one command per case — a plain T2I render, a store-LoRA render, the same
prompt/seed at three strengths, the upload-then-infer round trip, and the
unknown-`lora_id` 404 — printing the resolved recipe (with/without the LoRA
node), the injected `strength_model`, and peak VRAM per run.

## Task 2.10 — Phase 2 offline verification

Rows **DV-124…DV-128**. The phase-closing gate (`02_DEVELOPMENT_PLAN.md`
"Phase 2 → Offline verify" + "Definition of Done";
`dev_phases/PHASE_2_IMAGE_STUDIO_CORE.md` Task 2.10): `docs/VERIFY_PHASE2.md`
(the human checklist) + `scripts/verify_phase2.py` (its 21-check automated
half) confirm, with the network disconnected, that every one of the fourteen
Flux/ComfyUI modes plus Custom-Subject inference runs one job successfully;
each mode's fp8-vs-Q5_K_S/base-independent selection matches
`01_PROJECT_DESIGN.md` §4.2b's per-task model map EXACTLY (checked three
ways per mode: the Model Manager's `loaded_models`, the job's own
`meta["base"]`/`meta["base_independent"]`, and the literal
`offline_ai.image_studio`/`offline_ai.model_manager` log line a Phase-8
operator would read — the task's own "(assert from logs)" wording); the four
base-independent tools (upscale, face restore, background removal, face
swap) never pull in a Flux checkpoint; switching Image Studio → Text Hub
unloads the image models before the VLM loads (a cross-PRODUCT
one-product-at-a-time swap, not just a swap between Image Studio's own
sub-modes); Release VRAM returns to baseline; and leaving Image Studio wipes
both an in-flight job's uploaded image/mask AND its rendered result. Per the
task's own instruction, Custom Subject **training** (Task 2.7) is
deliberately NOT one of the runnable modes here — it is "verified separately
by its own overnight run log" (rows DV-103…DV-110); P2-17 instead proves
Custom Subject *inference*'s real LoRA-loader-node path by uploading a tiny
external `.safetensors` (the same Task-2.8 "upload a LoRA and generate"
mechanism a real trained/downloaded LoRA would use), never touching the
FluxGym subprocess. The task's "the VRAM table is committed into the doc"
requirement is met by `docs/VERIFY_PHASE2.md` §11: all fifteen
Flux/ComfyUI-mode rows with their Model-Manager key(s), §4.2b format, and
sandbox-estimated peak VRAM (from `config.MODEL_TABLE`, summed exactly as
the Model Manager does), with a "Real peak VRAM (Phase 8)" column left for
DV-126 to fill in.

**Verified in the sandbox (mock):** all 21 checks green
(`scripts/verify_phase2.py`) — every mode's job completes with a decodable
placeholder image; the Model Manager's `loaded_models` matches §4.2b for
every mode (never stacking two bases, verified by leaving the product
between modes); the four base-independent tools' footprint stays ≤2GB
(never showing the ~11-14.5GB a Flux base would); the log-capture handler
confirms the literal log line each mode's real ComfyUI console would print;
the Image-Studio → Text-Hub product switch shows the Model Manager's own
`"one-product-at-a-time: 'text_hub' is switching in -- unloading
'image_studio' ... first"` line; Release VRAM and the session-wipe
uploads/results check both pass against the real `SessionStore`/
`ModelManager` code paths; and the whole run's peak sandbox-estimated VRAM
(14.50GB, the fp8 base) stays under the 16GB budget.
`tests/test_verify_phase2.py` runs the script as a subprocess (mirroring
`tests/test_verify_phase1.py`, since the script redirects
`OFFLINE_AI_IMAGE_STUDIO_LORAS_DIR` via `os.environ.setdefault(...)` before
importing `backend.config` and must not leak that redirect into the shared
pytest process) and also asserts it never writes into the real
`backend/products/image_studio/loras/` store.

**Deferred to Phase 8 (the GPU):** DV-124 the **done-when headline** — all
21 checks green in real mode with the network out; DV-125 the network
physically disconnected for the whole walkthrough; DV-126 the committed
VRAM table's real-GB column filled in from `nvidia-smi` for all fifteen
modes; DV-127 every hand-eyeball item in `docs/VERIFY_PHASE2.md` §2-§10;
DV-128 the Image-Studio → Text-Hub switch re-confirmed with BOTH real Flux
(ComfyUI) and real llama.cpp genuinely resident. Training's own gate
(DV-103…DV-110) is walked separately, per the task's own instruction, not as
part of this script.

## Task 6.1 — Atelier shell + sub-module picker

No hardware-, model-, or GPU-dependent checks in this task -- same as
Task 1.1. `backend/products/atelier/service.py` never calls
`model_manager.acquire()`: it is a plain `APIRouter` with the picker's
pure-data `GET /modules`, the introspection-only `GET /{module}/status`,
and the switch hook `POST /switch`, which only calls
`ModelManager.unload_product()` / `SessionStore.wipe()` / a bare
`IdlePolicy.touch()` -- all three already real, non-mocked code paths in
the sandbox (their own modules' docstrings explain why: acquisition
ordering/locking/bookkeeping, the ephemeral session store, and the
idle-window clock are pure Python with no engine underneath). There is no
new `MODEL_TABLE` row, no new engine touchpoint, and nothing for Phase 8
to flip from mock to real. Everything in this task's "Done when" --
the picker and empty views render, switching modules fires the unload
hook (log line), VRAM stays flat -- runs and is verified directly in the
sandbox. No rows added.

`pytest tests/test_atelier.py` (19 tests) covers: `GET /api/atelier/modules`
lists exactly the six expected sub-modules with non-empty name/description/
icon and loads nothing; `product_id_for()` scopes each sub-module to its
own `atelier_<module>` id, distinct from the umbrella `"atelier"` dashboard
tile; `GET /api/atelier/{module}/status` 404s on an unknown module, reports
`active=False`/`loaded_models=[]`/`estimated_vram_gb=0.0` for all six with
nothing resident, and -- after directly acquiring `vlm` under one
sub-module's product-scope (simulating what a Task 6.2+ submit will do) --
shows residency for ONLY that sub-module, never leaking into a sibling's
status; `POST /api/atelier/switch` 404s on an unknown `to_module`/
`from_module`, is a no-op when switching to the same module, and -- the
headline case -- fires `ModelManager.unload_product()` (captured via
`caplog` against the real `offline_ai.model_manager` logger) BOTH when
something was actually resident (real unload, session wiped, `unloaded`/
`wiped_turns`/`wiped_results` all reflect it, the Model Manager back to
`active_product=None`) and when nothing was (the "nothing to unload" line
still fires, proving the hook is observable before any sub-module has real
models to free); returning to the bare picker (`to_module=null`) fires the
same hooks for whatever was open. `tests/test_session.py` gained a
dedicated `test_atelier_page_wires_a_dynamic_pagehide_wipe` replacing
Atelier's entry in the generic fixed-string `wipeOnExit("<product_id>")`
parametrized check (Atelier hosts six product-scopes on one page, so its
page-exit wipe target is `OfflineAI.wipeOnExit(() =>
OfflineAI.atelierActiveModule())`, a function read at exit time -- the
`frontend/js/session_wipe.js` enhancement backing it is covered by the
existing `test_session_wipe_js_is_served_locally_no_cdn`, still green
against the extended file). Full suite green (see the commit's evidence).

Runnable mock-mode demo -- `python scripts/demo_atelier.py` drives the
exact `/api/atelier/*` calls `frontend/js/atelier.js` makes, with
`logging.basicConfig(level=logging.INFO, ...)` turned on (mirroring
`scripts/demo_model_manager.py`) so the unload hook's log line is visible
in the console exactly as a Phase-8 operator watching the real server
would see it: lists the six cards; opens Language Teacher from the bare
picker (status shows nothing loaded, VRAM meter `0.0 / 16.0 GB`);
simulates a future Task 6.2 submit by directly acquiring `vlm` under
`atelier_language_teacher`; switches to Wedding -- the console shows
`unload_product: unloading 'atelier_language_teacher' (vlm)` followed by
the session-wipe log line, `unloaded: true` in the response, and both
sub-modules' status back to nothing-loaded; switches again with nothing
resident -- the console shows the same hook logging
`unload_product('atelier_wedding'): nothing to unload`; returns to the
bare picker (hooks fire once more); and confirms `GET /api/models/status`
+ the VRAM meter are back to the exact baseline throughout.

Beyond pytest, this task's "Done when" is fundamentally a UI claim (the
picker and six views render and switch, the meter stays flat) that a
`TestClient` cannot fully exercise -- following the same precedent as
Task 1.1, a headless-Chromium (Playwright) run against a live `uvicorn
backend.main:app` additionally confirmed on the **real, rendered page**:
the six cards render with no view visible on load (the bare-picker state);
the VRAM meter reads exactly `0.0 / 16.0 GB`; clicking Language Teacher
shows only its view (the other five hidden) with its status line reading
"Loaded models: none -- nothing loads until this sub-module's own submit
button is used."; clicking Wedding hides Language Teacher and shows only
Wedding's view; the "← Back to sub-modules" link returns to the bare
picker (no view visible); the VRAM meter is still `0.0 / 16.0 GB` after
all of that clicking; and the browser raised zero uncaught JS errors, zero
unexpected 404s (favicon aside), and made zero requests to any host other
than the local server (no CDN, no external assets). This Playwright script
is a throwaway verification aid (not committed), matching how Task 1.1's
equivalent run is documented as evidence rather than shipped as a
repository or CI artifact.
| DV-211 | 6.2 | **The REAL Qwen2.5-VL authors a coherent, schema-valid course** — the sandbox uses `MockCourseAuthor` (a deterministic, human-written starter course per language) and exercises the real parse+validate+auto-retry loop (`VLMCourseAuthor`) with a stub client; only real authoring QUALITY (pedagogically sound units/lessons/vocab in the target language) needs real weights | On the GPU machine, real mode (`set OFFLINE_AI_EXECUTION_MODE=real`, flip `COMPONENT_MODE["vlm"]`): `POST /api/atelier/language_teacher/author {"language":"es","level":"A1","focus":"travel and greetings"}`, poll the job, read `result.course` | `result.meta.backend == "real"`; the course validates (`validate_course` returns `[]`); vocab terms/examples are genuinely Spanish and A1-appropriate; every vocab item carries a usable `flashcard_prompt`; units/lessons are coherent for the focus | ⬜ pending |
| DV-212 | 6.2 | **The auto-retry actually fires against the REAL VLM when it emits malformed/invalid JSON** — the sandbox proves the loop with a stub returning malformed-then-valid (`test_vlm_author_auto_retries_with_the_error_in_the_reprompt`); only whether the real model recovers within `LANGUAGE_TEACHER_AUTHOR_MAX_RETRIES` when it does drift is hardware-only | Real mode: author several courses and watch `offline_ai.atelier.language_teacher.author` logs for `authoring attempt N: … retrying`; optionally lower `OFFLINE_AI_LANGUAGE_TEACHER_AUTHOR_MAX_RETRIES=1` | When the real model returns invalid JSON it is re-prompted WITH the validation errors and usually returns a valid course on the next attempt; a persistently-broken model surfaces the clear `CourseAuthoringError` (a 500-free failed job), never a hang | ⬜ pending |
| DV-213 | 6.2 | **REAL Flux flashcard images are relevant, text-free illustrations of each vocab item** — the sandbox returns labelled placeholder PNGs from `MockComfyClient`; the batching, the shared `generate_t2i.json` recipe injection, and the session cache all run for real, but image QUALITY needs the GPU | Real mode (flip `COMPONENT_MODE["comfy"]`, ComfyUI + Flux weights present): author a course, `POST /lesson_media`, open the returned `flashcards[].data_url`s | Each flashcard is a clean illustration of its vocab subject (e.g. "a clear glass of water" for `agua`) at `LANGUAGE_TEACHER_FLASHCARD_EDGE`px, with no rendered text/letters; the batch completes without CUDA OOM | ⬜ pending |
| DV-214 | 6.2 | **REAL XTTS-v2 narration is intelligible for every foreign string in all 7 languages** — the sandbox writes valid placeholder-tone WAVs (`MockXTTS`) keyed on language; the chunking, per-string batch, and session cache run for real, only voice QUALITY is hardware | Real mode (flip `COMPONENT_MODE["tts"]`, XTTS weights present): `POST /lesson_media` for lessons in each of es/en/fr/de/ru/zh/ja and listen to `audio[].data_url`s | Every `foreign` string (vocab terms, vocab examples, example sentences) is spoken intelligibly in the correct language; durations are plausible; no engine error across the 7 languages | ⬜ pending |
| DV-215 | 6.2 | **Speaking practice gives sensible WORD-LEVEL feedback from a REAL faster-whisper transcript (language-pinned)** — the sandbox proves the normalized-token alignment for real (`test_speaking_*`: good match 100%, off match low, partial per-word, CJK per-character) and drives the endpoint with a `mock_spoken_text` override, since the mock whisper cannot hear; only the real transcript of a real recording is hardware | Real mode (flip `COMPONENT_MODE["whisper"]`): in the browser, open a lesson's Speaking practice, pick a target, RECORD it, and Check; also record a deliberately-wrong sentence | The spoken sentence is transcribed (pinned to the course language) and the per-word ✓/✗ reflects what was actually said — a faithful reading scores high, a wrong one scores low; the exact honest note ("Offline pronunciation scoring is approximate — feedback is word-level, not phoneme-level.") is shown with every result | ⬜ pending |
| DV-216 | 6.2 | **Peak VRAM stays <16GB across the lesson-media batch with REAL engines, and the Flux→release→XTTS swap frees VRAM between phases** — the sandbox proves the SEQUENCE from the Model Manager's own log lines (never Flux+XTTS co-resident; ends with only `tts` resident) and the ≤16GB `MODEL_TABLE` estimate; only the real nvidia-smi numbers are hardware-only | Real mode: watch `nvidia-smi -l 1` (or the VRAM bar) while `POST /lesson_media` runs; read `offline_ai.atelier.language_teacher.render` swap lines | VRAM rises to Flux's footprint during flashcards, drops to ~baseline at "released Flux before narration", then rises to XTTS's footprint during narration — never both at once, peak <16GB, no CUDA OOM; leaving the sub-module returns VRAM to baseline | ⬜ pending |
| DV-217 | 6.2 | **The VLM→Flux→XTTS→whisper engine hand-offs across a full lesson are clean with REAL engines** (author → flashcards → narrate → speak), each swapping through the Model Manager under the `atelier_language_teacher` product-scope — the sandbox proves the full chain of swaps in `scripts/demo_language_teacher.py` / `test_lesson_media_sequences_flux_then_release_then_xtts`; only real engine start/stop timing is hardware | Real mode: run the whole flow (author, lesson_media, speaking) and watch the server log + `nvidia-smi` | Each engine loads only when its phase starts and is unloaded before the next engine loads (`one engine at a time, §7.1` swap lines with real engine names); no two heavy engines ever co-resident; VRAM tracks the transitions and returns to baseline on Release VRAM / leaving the sub-module | ⬜ pending |
| DV-218 | 6.3 | **REAL VLM authors a coherent, schema-valid slide deck from `{topic, audience, slide_count, tone, source notes}`** — the sandbox proves the schema, validation, the auto-retry loop (`test_vlm_author_auto_retries_with_the_error_in_the_reprompt`, malformed→valid stub), and a deterministic mock deck for the whole pipeline; only real authoring QUALITY is hardware | Real mode (flip `COMPONENT_MODE["vlm"]`, Qwen2.5-VL GGUF present): `POST /api/atelier/ppt_maker/outline` with a real topic (e.g. "Retrieval-Augmented Generation", engineers, 10, professional) and inspect the returned deck | The deck has exactly the requested slide count in order (title, agenda, N content, closing); content slides carry concise, on-topic bullets + real speaker notes; the outline reads as a sensible presentation, not filler; no schema error after ≤2 retries | ➖ retired (2026-12-08: PPT Maker removed) |
| DV-219 | 6.3 | **The schema-retry path recovers a malformed REAL generation** — the sandbox exercises it with a stub client (`VLMDeckAuthor` retry), but a REAL model occasionally emitting non-schema JSON must be corrected by the error-in-reprompt loop | Real mode: author several decks (varying topics/sizes) and watch the `offline_ai.atelier.ppt_maker.outline` log for `deck authoring attempt N: … retrying with the errors in the reprompt` lines | When the real model's first reply violates the schema, the reprompt (carrying the exact validation errors) yields a valid deck within `PPT_MAKER_OUTLINE_MAX_RETRIES`; a persistently broken model surfaces a clear `OutlineError`, never a hang | ➖ retired (2026-12-08: PPT Maker removed) |
| DV-220 | 6.3 | **REAL Flux T2I renders the optional slide images at 1024×576, one batch under 16GB, then releases** — the sandbox proves the batch/plumbing/session-cache with `MockComfyClient` placeholder PNGs and the VLM→Flux swap + release from the Model Manager log (`test_slide_images_swaps_out_vlm_then_releases_flux`); only image QUALITY + real VRAM are hardware | Real mode (flip `COMPONENT_MODE["comfy"]`, Flux.1-dev fp8 present): `POST /api/atelier/ppt_maker/images` for a deck with image-prompt slides while watching `nvidia-smi` / the VRAM bar | Each image-prompt slide gets a clean, on-topic, text-free 1024×576 illustration; the batch peaks well under 16GB (no fp8 OOM at this size); Flux is unloaded after the batch (`released Flux after slide images`), VRAM returns to baseline | ➖ retired (2026-12-08: PPT Maker removed) |
| DV-221 | 6.3 | **The VLM→Flux hand-off across a full deck is clean with REAL engines** (author → images → render), swapping through the Model Manager under the `atelier_ppt_maker` product-scope — the sandbox proves the swap+release chain in `scripts/demo_ppt_maker.py`; only real engine start/stop timing is hardware | Real mode: run outline → images → render and watch the server log + `nvidia-smi` | The VLM loads for authoring, is unloaded before Flux loads for the image batch (`PPT Maker: swapping engine … one engine at a time, §7.1`), Flux is released after the batch; the two never co-reside; VRAM returns to baseline on Release VRAM / leaving the sub-module | ➖ retired (2026-12-08: PPT Maker removed) |
| DV-222 | 6.3 | **REAL LibreOffice-headless PDF export produces a faithful PDF of the rendered .pptx** — the sandbox proves the python-pptx render is a real, openable, editable deck (`test_render_deck_produces_openable_pptx_with_notes`) and the capability gate + documented pptx-only fallback (`test_pdf_export_unavailable_raises_documented_error`, `test_render_pdf_falls_back_cleanly_when_conversion_unavailable`); the sandbox's own `soffice` binary is non-functional (cannot load any source file), so real conversion is hardware | On the production machine with a working LibreOffice/`soffice` on PATH: `POST /api/atelier/ppt_maker/render` with `include_pdf: true`, or `python -c "from backend.products.atelier.ppt_maker import render_pptx; render_pptx.export_pdf(<a .pptx>)"` | A `<deck>.pdf` is produced beside the .pptx (PDF header `%PDF-`), page count == slide count, text/images/theme render faithfully; when LibreOffice is absent the response instead carries `pdf: null` + the honest `pdf_note` and the .pptx still downloads | ➖ retired (2026-12-08: PPT Maker removed) |
| DV-223 | 6.4 | **REAL Qwen2.5-VL writes a coherent, schema-valid story with a rich canonical character description** — the sandbox uses `MockStoryAuthor` (a deterministic 1-recurring-character story) and exercises the real parse+validate+auto-retry loop (`VLMStoryAuthor`) with a stub client; only real authoring QUALITY (age/mood-appropriate prose, a genuinely visual canonical description) needs real weights | On the GPU machine, real mode (`set OFFLINE_AI_EXECUTION_MODE=real`, flip `COMPONENT_MODE["vlm"]`): `POST /api/atelier/storyforge_studio/story {"premise":"a small fox who wants to see the ocean","page_count":8,"format":"childbook","audience_age":6,"mood":"adventurous"}`, poll the job, read `result.story` | `result.meta.backend == "real"`; the story validates (`validate_story` returns `[]`); 8 pages in a coherent arc; each recurring character's `canonical_description` is detailed and purely visual; per-page `scene` describes action only; every page's `illustration_prompt` contains the canonical block verbatim | ➖ retired (2026-12-12: Storyforge Studio removed). Before removal: 🐧 pass on Linux, machine 2 (2026-12-11): `scripts/test_storyforge_book.py` through the app (`POST /story` with the DV's premise, 8 pages, childbook, age 6, adventurous; vlm real). llama-server up in 5 s, the story in 15 s, valid on attempt 1 (`validate_story` → `[]`), `meta.backend == "real"`. "Fox's Ocean Adventure": wakes at sunrise, follows a smell, lost in the forest, hears the sea, reaches the beach, watches fish, spends the day, walks home at sunset with a shell; short sentences for a six-year-old. One character; its canonical description is purely visual ("a small fox with a fluffy coat, expressive eyes, and a curious nose ... a simple, brown tail-tied scarf and a tiny red collar ... fur a mix of brown and white, ears long and pointed"); each scene describes action; every page's `illustration_prompt` holds the canonical block verbatim |
| DV-224 | 6.4 | **The auto-retry fires against the REAL VLM when it emits malformed/invalid story JSON** — the sandbox proves the loop with a stub returning malformed-then-valid (`test_vlm_author_auto_retries_with_the_error_in_the_reprompt`); only whether the real model recovers within `STORYFORGE_AUTHOR_MAX_RETRIES` is hardware-only | Real mode: author several stories and watch `offline_ai.atelier.storyforge.story` logs for `story authoring attempt N: … retrying`; optionally lower `OFFLINE_AI_STORYFORGE_AUTHOR_MAX_RETRIES=1` | When the real model returns invalid JSON it is re-prompted WITH the validation errors and usually returns a valid story next attempt; a persistently-broken model surfaces a clear `StoryError` (a failed job, never a hang) | ➖ retired (2026-12-12: Storyforge Studio removed) |
| DV-225 | 6.4 | **⭐ The recurring character is recognizably the SAME across all 8 pages in BOTH styles with REAL Flux** (the named cross-page-consistency risk + the task's headline "Done when") — the sandbox proves the full consistency STACK plumbing (canonical block verbatim in every prompt, one fixed per-family seed, IP-Adapter on the first accepted image, style LoRA) but the mock returns placeholder PNGs, so visual identity needs the GPU | Real mode (flip `COMPONENT_MODE["comfy"]`, ComfyUI + Flux fp8/Q5_K_S + IP-Adapter + style LoRAs present): author an 8-page childbook, `POST /illustrate` in `pixar_3d`, then again in `anime`; open all 8 pages of each | In each style the recurring character is clearly the same individual across all 8 pages (same species/build, colors, clothing, distinguishing features) — recognizable, not drifting page to page; the two styles differ in look but keep the same character | ➖ retired (2026-12-12: Storyforge Studio removed). Before removal: 🐧 pass on Linux, machine 2 (2026-12-11): the VLM-authored 8-page book (DV-223, "Fox's Ocean Adventure") illustrated through the app (`POST /illustrate`, `test_storyforge_book.py --pages 8 --styles pixar_3d anime`). **In each style the fox is clearly the same individual on all 8 pages**: pixar_3d keeps the face, amber eyes, white chest, tail and the brown scarf with its red charm; anime the orange coat, white chest and tail tip, dark legs and the same scarf and charm. The two styles differ in look and keep the same design. Every page draws its scene (sunrise over hills, a path, the forest, the sea from a hill, the beach, a rock with fish, a blanket with a book, sunset); the fish on page 6 float in the air in both styles, the pixar fox wears a sweater on page 7 only, and neither page 8 shows the shell. The anime face varies a little (a frown on page 8). Before that, on the pod (2026-12-09): `scripts/test_storyforge_ip.py --style pixar_3d` (a scripted 3-page story about Pip the fox, the fixed per-character seed; page 1 on fp8 becomes the reference, pages 2–3 stack the IP-Adapter on Q5_K_S), swept over XLabs v1 and v2 × 1.0/0.85/0.75/0.6 (16 IP pages). **With v2 the fox is clearly the same across every page at every strength** (face, amber eyes, blue knitted scarf, white-tipped tail), and each page draws its own scene (an oak at night with a lantern; a boat on a lake at sunrise). v1 also keeps the fox, but it pulls page 1's stone village into every page until 0.6 and turns the scarf into a hood on page 2. Storyforge uses v2 at 0.75 since 2026-12-10 (KI-089). No variant drew page 2's picture book, and v2 reuses page 1's standing pose there. |
| DV-226 | 6.4 | **The fp8→Q5_K_S switch fires when the IP-Adapter stacks AND peak VRAM stays <16GB with REAL engines** (§4.2b; the task's "the fp8→Q5_K_S switch fires when IP-Adapter stacks (log)") — the sandbox proves the switch DETERMINISTICALLY from the log + job meta (`fp8_pages==1`, `q5ks_pages==N-1`) and that only one base is resident at a time, but real VRAM (fp8+IP-Adapter would bust 16GB; Q5_K_S+IP-Adapter fits ~13–15GB) needs nvidia-smi | Real mode: illustrate an 8-page book while watching `nvidia-smi -l 1` (or the VRAM bar) and the `offline_ai.atelier.storyforge.illustrate` log | Page 1 renders on fp8 (`image_primary`, ~14.5GB) and becomes the reference; pages 2..8 log "IP-Adapter stacked → dropping fp8 → Q5_K_S" and render on `image_control` (~13–15GB with the IP-Adapter) — never both bases co-resident, peak <16GB, no CUDA OOM at 1024px (else Q4_K_M fallback per §4.3) | ➖ retired (2026-12-12: Storyforge Studio removed). Before removal: 🐧 pass on Linux (2026-12-09): in the same Storyforge sweep (DV-225) page 1 rendered on fp8 (`image_primary`, no IP-Adapter) and became the reference. Before page 2 the log reads "IP-Adapter stacked -> dropping fp8 -> Q5_K_S", unloads `image_primary` and calls ComfyUI `/free` before loading `image_control`, so the two bases were never resident together. All 16 IP pages rendered on Q5_K_S (`storyforge_illustrate_ip_q5ks`, 8 runs of 2 pages in one ComfyUI session), with no OOM at 1024². **Measured peak VRAM 12.35 GB on the fp8 page and 10.42 GB on the IP-Adapter pages**, lower than the 14.5 / 14.0 GB estimates because ComfyUI 0.47 streams the weights (dynamic VRAM); peak RAM 11.4 GB. Pages take ~200–210 s each once loaded; the first IP page took 439 s with the model switch. Checked on a 3-page story run 8 times, not an 8-page book Seen again on machine 2 (2026-12-11), through the app in the 8-page book (DV-225) and in the four other styles (DV-228): in each style page 1 on fp8, then "IP-Adapter stacked -> dropping fp8 -> Q5_K_S", `image_primary` unloaded and ComfyUI `/free` before `image_control`, 7 of 8 pages on Q5_K_S (`q5ks_pages: 7, fp8_pages: 1`), no OOM at 1024². The VLM (7.4 GB while writing the story) was stopped before fp8 loaded. Peaks: fp8 page 12.3–12.9 GB, IP pages 10.1–11.9 GB; RAM 22.4 GB. Pages after an idle-sweep unload reloaded everything (KI-128, fixed). |
| DV-227 | 6.4 | **The consistency stack works with a REAL uploaded character LoRA (Phase-2 trainer) + IP-Adapter conditioned on the first accepted image** — the sandbox proves the LoRA resolution (shared `subject_infer` store), the recipe-variant selection (`illustrate_char_ip_q5ks.json`), and the `extra_known_models` plumbing, but the LoRA's effect on identity needs the GPU | Real mode: train/obtain a Flux character LoRA, `POST /character_lora` to upload it, then `POST /illustrate {character_lora_id: ...}`; compare pages with vs without the LoRA | With the character LoRA attached, the character's identity is even more stable across pages than with IP-Adapter alone; the `LoraLoaderModelOnly` node loads the uploaded file (no OOM added beyond the small LoRA tensor) | ➖ retired (2026-12-12: Storyforge Studio removed) |
| DV-228 | 6.4 | **The 5 Storyforge style LoRAs are the real downloaded files and produce their intended looks** — the sandbox references blind-authored filenames (`flux_realism_lora.safetensors`, `flux_cinematic_lora.safetensors`, `flux_pixar_3d_lora.safetensors`, `flux_anime_lora.safetensors`, `flux_vector_lora.safetensors`) added to `COMFY_AUX_MODEL_FILES`; the exact Civitai/XLabs-AI filenames + the look each produces need the GPU (a blind-authored-artifact reconciliation, §5 of the sandbox workflow) | Phase 8 download step: fetch the Storyforge style LoRAs (XLabs-AI/flux-RealismLora + Civitai Flux.1 D: cinematic, Pixar/Disney-3D, anime, vector), reconcile the filenames in `STORYFORGE_STYLES[*].lora_file` + `COMFY_AUX_MODEL_FILES`, then illustrate one page per style | Each style renders in its intended look (photoreal / cinematic film-look / Pixar-3D / anime / vector); every `illustrate*.json` recipe's `Load Style LoRA` node resolves its file; no missing-file error | ➖ retired (2026-12-12: Storyforge Studio removed). Before removal: 🐧 partial on Linux, machine 2 (2026-12-11): all five styles now rendered; every `Load Style LoRA` resolved its file (photoreal, cinematic, anime and vector in `illustrate.json` and `illustrate_ip_q5ks.json`, `test_storyforge_ip.py --style <s>`, Pip the fox on three pages), no missing-file error, no download. **cinematic**: film photographs (shallow depth of field, warm grading). **anime**: clean line art, cel shading. **vector**: flat shapes, solid colours. Each keeps the fox the same across pages. **photoreal** (XLabs realism LoRA at 0.9) keeps the fox too, but draws a glossy 3D-CGI cartoon close to pixar_3d, not a photo: KI-129, owner's call. 2026-12-12, machine 2: a sheet of photoreal on the cinematic film LoRA with photographic wording (`KI-129_photoreal_film.png`) gives a real-looking fox on all three pages, but daylight where the story asks for night and sunrise. A second sheet without "natural-light" in the wording (`KI-129_photoreal_film2.png`) is nearly identical; waiting for the owner to confirm. Before that, on the pod (2026-12-09): `pixar_3d` resolves `flux_pixar_3d_lora.safetensors` and renders a clear Pixar-style 3D look (17 pages, DV-225) |
| DV-229 | 6.4 | **REAL XTTS-v2 narrates the whole book intelligibly, and Higgs is used automatically when the optional pack is enabled** — the sandbox writes valid placeholder-tone WAVs (`MockXTTS`) and proves the per-page synth + book concat + engine auto-select (`select_engine`), only voice QUALITY is hardware | Real mode (flip `COMPONENT_MODE["tts"]`, XTTS weights present): `POST /narrate {language:"en"}` and listen to the per-page + book clips; then enable Higgs (`OFFLINE_AI_AUDIO_STUDIO_HIGGS_ENABLED=1` + weights) and narrate again | Every page is spoken intelligibly and the concatenated book clip plays end to end with natural page-gaps; with the Higgs pack enabled, `result.engine == "higgs"` and the read is more expressive; XTTS covers all 7 languages | ➖ retired (2026-12-12: Storyforge Studio removed) |
| DV-230 | 6.4 | **REAL MP3 export of the narration via ffmpeg** — the sandbox has no ffmpeg, so `mp3_available()` is False and narration downloads as WAV only (the honest note); the WAV path is fully real (stdlib `wave`), only the MP3 transcode is the ffmpeg touchpoint (same as the music mix, DV-208) | On a machine with ffmpeg on PATH: `POST /narrate`, confirm `result.book.mp3` is present and the downloaded `.mp3` plays | `nr.mp3_available()` is True; `result.book.mp3.data_url` is a valid, playable MP3 of the book narration; the WAV is still offered alongside | ➖ retired (2026-12-12: Storyforge Studio removed) |
| DV-231 | 6.4 | **The reportlab picture-book PDF opens correctly on the Windows target with the bundled built-in fonts** — the PDF build is REAL in the sandbox (a genuine multi-page `%PDF-` file with cover + title + image/text pages; `test_build_book_pdf_is_a_real_pdf`), so this only confirms it opens faithfully on the production OS with real illustrations embedded | On the Windows machine: illustrate a book, `POST /pdf`, open the downloaded PDF in a viewer | The PDF opens with a cover, a title page (title/premise/characters), and one image+text page per story page; text uses the bundled Helvetica/Times (no missing-font substitution warnings); real illustrations are embedded and legible | ➖ retired (2026-12-12: Storyforge Studio removed) |
| DV-232 | 6.4 | **The optional short Wan2.2 clip renders from a chosen illustration with the Flux↔Wan load-swap** — the sandbox proves the capability gate + the swap + a representative Pillow "Ken Burns" animation (`test_run_clip_produces_a_representative_animation`); the real Wan2.2 image-to-video render + mp4 output + node names are Phase-7/8 items (shared with the staging sweep, DV-1xx) | Real mode with Wan2.2 TI2V-5B installed under `WAN22_VIDEO_GGUF_DIR`: illustrate a page, `POST /video {page_index}` while watching `nvidia-smi` | `video_capability().available` is True; the Wan base loads only after the Flux base is unloaded (the load-swap, never co-resident); a short (~4s) mp4 clip renders from the chosen illustration with gentle motion, peak <16GB; when Wan is absent the button is cleanly gated with the honest "lands with Phase 7" reason | ➖ retired (2026-12-08: Storyforge short-clip output removed) |
| DV-233 | 6.5 | **⭐ REAL MuseTalk animates a portrait to the voice line (the task's "MuseTalk (if installed) animates a portrait")** — the sandbox proves the whole flow with `MockMuseTalk` (a genuinely-viewable mouth-motion WebP whose length tracks the voice line), the capability gate, and the exclusive XTTS→MuseTalk load-swap (`test_mock_talking_photo_animation_follows_the_voice_line`, `test_talking_photo_acquire_swaps_out_xtts_exclusively`); only real lip-sync FIDELITY + the mp4 output need the optional pack + a GPU. `RealMuseTalk._render_clip` is blind-authored and reconciled here | On the GPU machine with the MuseTalk pack installed under `WEDDING_MUSETALK_WEIGHTS_DIR`, real mode (`set OFFLINE_AI_EXECUTION_MODE=real`, flip `COMPONENT_MODE["lip_sync"]`): `POST /api/atelier/wedding/keepsake {"portrait": <data-url>, "text": "We are so happy you are here!", "language": "en"}`, poll the job, open `result.keepsake.data_url` | `result.backend == "real"`; a lip-synced clip plays where the portrait's mouth follows the spoken line; the clip length matches the voice; no engine error | ➖ retired (2026-12-08: Wedding Keepsakes removed) |
| DV-234 | 6.5 | **The XTTS→MuseTalk exclusive load-swap holds under REAL VRAM (<16GB), and the capability gate flips to available only with the pack present** — the sandbox proves the SEQUENCE from the Model Manager log (XTTS ~5GB loads, unloads, then MuseTalk ~7GB loads; never co-resident) and the gate logic (`test_musetalk_real_mode_gates_on_weights`); only the real nvidia-smi numbers + real weights-present detection are hardware | Real mode: install the pack, `GET /api/atelier/wedding/keepsake/capability` (expect `available:true, installed:true`), then run a keepsake while watching `nvidia-smi -l 1`; also confirm that with the pack ABSENT the capability is `available:false` and `POST /keepsake` returns 409 | `musetalk_weights_present()` is True only with the pack; XTTS loads for the voice line then is unloaded BEFORE MuseTalk loads (log: "swapping to MuseTalk — unloading [...]"); peak <16GB, no CUDA OOM; MuseTalk released after, VRAM to baseline | ➖ retired (2026-12-08: Wedding Keepsakes removed) |
| DV-235 | 6.5 | **REAL Flux renders clean, text-free, on-style invitation backgrounds at 768×1024** — the sandbox proves the shared-recipe reuse (`generate_t2i.json`), the per-style prompt injection, the deterministic seed, the Flux acquire→release, and the REAL Pillow text overlay (`test_render_invitation_produces_a_valid_png_with_overlay`); only the background IMAGE QUALITY needs the GPU | Real mode (flip `COMPONENT_MODE["comfy"]`, ComfyUI + Flux fp8 present): `POST /api/atelier/wedding/invitation` for each style (classic/floral/modern/rustic) and open the returned PNG | Each background is a clean, on-style decorative card with an open centre and NO rendered text (the wording is added by the Pillow overlay); the batch peaks well under 16GB; Flux is released after each render | ⬜ pending |
| DV-236 | 6.5 | **The bundled invitation fonts render correctly on the Windows target** — the overlay composition/wrapping/panel/palette are REAL in the sandbox (`test_render_invitation_...`), but the sandbox has no bundled TTFs so the overlay falls back to Pillow's built-in font (`test_invitation_font_loads_a_fallback_when_unbundled`); the real Great Vibes / EB Garamond files are a blind-authored-artifact reconciliation (`fonts/README.md`) | Phase 8: drop the OFL fonts named in `WEDDING_INVITE_TITLE_FONT`/`_BODY_FONT` into `backend/products/atelier/wedding/fonts/`, then `POST /invitation` and open the PNG on the Windows box | The couple's names render in the elegant script (Great Vibes) and the body lines in the serif (EB Garamond); no missing-font substitution; the layout stays centred and legible over the background | ⬜ pending |
| DV-237 | 6.5 | **REAL Image Studio recipe reuse produces quality wedding photo edits, base-independent tools never pull a Flux base, peak <16GB** — the sandbox proves the dispatch to the SAME recipes/keys, the two-pass restore with its within-tab GFPGAN→Real-ESRGAN swap, and the base-independent flags (`test_restore_chains_two_passes_...`, `test_single_pass_photo_presets_run`) with `MockComfyClient` placeholder PNGs; only the edit QUALITY + real VRAM are hardware | Real mode (flip `COMPONENT_MODE["comfy"]`, the Edit models present): `POST /api/atelier/wedding/photo` for each preset (restore/retouch/enhance/removebg/replacebg) while watching `nvidia-smi` | Each preset produces the expected wedding-photo edit (repaired/retouched/enlarged/cut-out/new-background); the base-independent presets (restore/retouch/enhance/removebg) load NO Flux base — only the small tool — verifiable on the meter; replacebg loads BiRefNet + Fill; peak <16GB, no OOM | ⬜ pending |
| DV-238 | 6.5 | **REAL Qwen2.5-VL authors coherent, on-brief checklists/timelines/budgets, KB-grounded on real vendor quotes, and the auto-retry recovers a malformed generation** — the sandbox uses `MockPlanAuthor` (a deterministic template-filled plan) and exercises the real parse+validate+auto-retry loop (`VLMPlanAuthor`) with a malformed-then-valid stub (`test_vlm_author_auto_retries_...`) plus KB grounding via `kb_client.ground`; only real authoring QUALITY needs the GPU | Real mode (flip `COMPONENT_MODE["vlm"]`, Qwen2.5-VL GGUF present): ingest a vendor quote PDF into the KB, then `POST /api/atelier/wedding/plan {"kind":"budget","couple":"Alex & Sam","notes":"outdoor, ~120 guests"}`; also author several plans and watch `offline_ai.atelier.wedding.planner` for `plan authoring attempt N: … retrying` | `result.meta.backend == "real"`; the plan validates (`validate_plan` returns `[]`); sections/items are coherent and on-brief; a budget grounded on the KB reflects the real quotes; when the model drifts, the reprompt (carrying the errors) yields a valid plan within `WEDDING_PLAN_MAX_RETRIES`, else a clean `PlannerError` (never a hang) | ⬜ pending |
| DV-239 | 6.6 | **⭐ REAL MediaPipe Pose tracks a recorded/uploaded HUMAN dance video into the 13-joint skeleton on CPU (~0 GPU)** — the sandbox proves the whole extraction pipeline with `MockPose` recovering the skeleton from the synthetic clips' coloured markers (real pixel reading; `test_mock_pose_recovers_the_planted_markers`), and the normalization/DTW/scoring math runs FOR REAL; only detecting a real human's joints needs the MediaPipe package. `RealMediaPipePose` is blind-authored (BlazePose 33→13 projection, `config.DANCE_MEDIAPIPE_INDICES`) and reconciled here | On the production machine, `pip install mediapipe`, flip `COMPONENT_MODE["dance_pose"]="real"`, then `POST /api/atelier/dance_coach/reference/upload {"clip": <a real dance video data-url>}` (webcam mp4/webm) and poll the job | `result.reference.summary.backend == "real"`; a plausible skeleton is tracked for the person across most frames (`tracked_fraction` high); pose runs on CPU with ~0 GPU VRAM added to the meter; no MediaPipe import/weights error | ➖ retired (2026-12-08: Dance Coach removed) |
| DV-240 | 6.6 | **The DTW match score + per-limb feedback are meaningful on REAL tracked poses of the same movement (the task's headline "the matching clip scores clearly higher than the off clip; per-limb feedback points at the planted differences")** — the sandbox proves the algorithm end to end on synthetic clips: a faithful attempt scores >80 and a planted-limb-off attempt scores >20 points lower with the planted limb ranked #1 (`test_matching_attempt_scores_higher_than_off`, `test_off_feedback_points_at_the_planted_limb`, `scripts/demo_dance_coach.py`: gap ≈ 53); only whether real MediaPipe tracking is stable enough for the same separation on genuine video needs the GPU-free-but-camera hardware | Real mode: record two clips of the SAME simple movement (one good match to a reference, one deliberately off on one limb), `POST /reference/upload` then `POST /attempt {reference_id, clip}` for each | The good clip scores clearly higher than the off clip; the off clip's top-ranked limb + guidance name the limb you actually danced wrong; the honest note is present on every result | ➖ retired (2026-12-08: Dance Coach removed) |
| DV-241 | 6.6 | **The skeleton overlay (user vs reference) renders on a REAL recorded video for playback** — the sandbox proves the overlay is a valid animated clip drawn over the retained user frames with the reference re-seated onto the user's torso (`test_overlay_is_a_valid_animated_gif`, `render_overlay`); only compositing over real video frames (vs the synthetic marker frames) is hardware | Real mode: run an attempt on a recorded video and open `result.overlay.data_url` | The overlay plays back the user's video with the user skeleton (cyan) and the reference skeleton (amber) drawn over it, frame-aligned via the DTW path, so the timing/position differences are visible | ➖ retired (2026-12-08: Dance Coach removed) |
| DV-242 | 6.6 | **REAL MimicMotion generates a reference clip from a pose sequence (the OPTIONAL capability-gated pack)** — the sandbox proves the capability gate + the whole generate→reference→score flow with `MockMimicMotion` (a representative marker clip the mock estimator recovers; `test_mimicmotion_capability_and_mock_generation`, `test_mimicmotion_reference_endpoint`); only real MimicMotion video fidelity + mp4 output need the pack + a GPU. `RealMimicMotion` is blind-authored and reconciled here | On the GPU machine with the MimicMotion pack installed under `DANCE_MIMICMOTION_WEIGHTS_DIR`, real mode: `GET /api/atelier/dance_coach/config` (expect `mimicmotion.available:true, installed:true`), then `POST /reference/mimicmotion {"movement":"side_step"}` and open the generated clip; also confirm that with the pack ABSENT the capability is `available:false` and `POST /reference/mimicmotion` returns 409 | `mimicmotion_weights_present()` is True only with the pack; a plausible reference dance clip renders from the pose sequence; peak <16GB; when absent the endpoint is cleanly gated with the honest "upload your own reference video" reason | ➖ retired (2026-12-08: Dance Coach removed) |
| DV-243 | 6.6 | **REAL ACE-Step practice music + REAL Qwen2.5-VL instruction chat, with the pose engine swapping cleanly and peak VRAM <16GB across the whole loop** — the sandbox proves the preset→`music.generate()` call, the SSE instruction chat with the dance system prompt + KB grounding, and the one-engine-at-a-time hand-offs (`test_practice_music_generates_a_wav`, `test_instruction_chat_streams`, `test_engines_load_one_at_a_time_and_wipe_on_switch`); only real audio/text QUALITY + nvidia-smi numbers are hardware (shared with the ACE-Step/VLM rows elsewhere) | Real mode (flip `COMPONENT_MODE["music"]` and `["vlm"]`, weights present): `POST /api/atelier/dance_coach/music {"preset":"practice_120"}` and listen; `POST /chat {"message":"teach me the basic step of salsa"}` and read; watch the Model Manager log while switching between reference tracking, music, and chat | The practice beat is a steady, countable instrumental at the preset tempo; the chat returns clear count-by-count TEXT step guidance; the pose engine (CPU) is unloaded before ACE-Step/VLM load (log: "Dance Coach: swapping engine — unloading …"); never two heavy engines co-resident; peak <16GB; VRAM returns to baseline on leaving the sub-module | ➖ retired (2026-12-08: Dance Coach removed) |
| DV-244 | 6.7 | **REAL wav2vec2 speech-emotion (`Dpngtm/wav2vec2-emotion-recognition`) classifies a recorded line's emotion** — the sandbox proves the whole detect→compare-to-intent→report pipeline with `MockSpeechEmotion` (a deterministic distribution over the 8 SER classes, `test_mock_ser_is_deterministic_and_hint_biases_top_class`, `test_analyze_line_runs_ser_fer_and_pacing_end_to_end`); only emotion ACCURACY needs the model. `RealSpeechEmotion` is blind-authored (transformers `AutoModelForAudioClassification` + soundfile 16kHz decode) and reconciled here — including confirming the model's `id2label` matches `config.ACTING_SER_LABELS` | On the production machine, `pip install torch transformers soundfile`, flip `COMPONENT_MODE["acting_ser"]="real"` (or `OFFLINE_AI_EXECUTION_MODE=real`), then run a scene: `POST /api/atelier/acting_coach/scene/{id}/say {"audio": <a real recording data-url>, "intended_emotion":"angry"}` and read `result.feedback.speech_emotion` | `speech_emotion.backend == "real"`; the detected top class is a plausible emotion for the delivery; the reported distribution matches the model's own `softmax`; a clearly angry vs calm read produces different top classes; the model's labels line up with `ACTING_SER_LABELS` (reconcile the tuple if the real `id2label` differs) | ➖ retired (2026-12-08: Acting Coach removed) |
| DV-245 | 6.7 | **REAL ViT facial-expression (`mo-thecreator/vit-Facial-Expression-Recognition`) classifies a webcam still** — the sandbox proves the plumbing with `MockFacialExpression` (deterministic over the 7 FER classes, `test_mock_fer_labels_and_hint`) and the camera-enabled/off gate (`test_say_transcribes_advances_and_reports_feedback`, camera-off note); only expression ACCURACY needs the model, and a real webcam FRAME may need a face crop before the ViT. `RealFacialExpression` is blind-authored (`AutoModelForImageClassification`) and reconciled here | Real mode (flip `COMPONENT_MODE["acting_fer"]="real"`, torch+transformers present): start a scene with `camera_enabled:true`, `POST /say` with a real `camera_frame` (a webcam still data-url) and read `result.feedback.facial_expression` | `facial_expression.backend == "real"`; the detected expression is plausible for the face in the frame; if accuracy is poor on full frames, add a face-detect crop step (note it here); labels line up with `ACTING_FER_LABELS` | ➖ retired (2026-12-08: Acting Coach removed) |
| DV-246 | 6.7 | **REAL faster-whisper transcribes the recording to advance the script + supplies real pacing timestamps** — the sandbox proves the fuzzy-match advance (`test_fuzzy_match_tolerates_paraphrase_but_rejects_wrong_line`, `test_say_transcribes_advances_and_reports_feedback`) and the pacing math (`test_compute_pacing_buckets_and_pauses`) with the mock whisper + a "what you said" demo transcript; only real transcription + real word/segment timestamps need the model (shared with the STT rows) | Real mode (flip `COMPONENT_MODE["whisper"]="real"`, faster-whisper weights present): run a scene, speaking the line naturally, `POST /say {"audio": <recording>}` with NO `mock_spoken_text` | Whisper transcribes the actual audio; the fuzzy match advances on a faithful/paraphrased delivery and holds on a wrong one; `feedback.pacing` (words/min, pauses) is computed from the real segment timestamps and reflects how fast you actually spoke | ➖ retired (2026-12-08: Acting Coach removed) |
| DV-247 | 6.7 | **REAL XTTS voices each character's cue line with a DISTINCT voice, and the small SER/FER classifiers swap cleanly with XTTS/whisper under 16GB (the task's "small models swap cleanly with XTTS/whisper" + VRAM)** — the sandbox proves the per-character voice map + placeholder-tone cues (`test_cue_voices_the_other_character_and_advances`) and the one-engine-at-a-time hand-offs generate→cue→say (`test_engines_load_one_at_a_time_and_wipe_on_switch`, `scripts/demo_acting_coach.py`); only voice QUALITY + real nvidia-smi numbers are hardware | Real mode (flip `COMPONENT_MODE["tts"]` and `["whisper"]`, XTTS/whisper weights present): run a two-hander assigning different voices to two partners; `POST /cue` for each and listen; then `POST /say` and watch the Model Manager log + `nvidia-smi` | Each character's cue is spoken in its assigned XTTS studio voice (audibly different partners); across cue→say, XTTS is unloaded before whisper loads and whisper before the `acting_emotion` classifiers (log: "Acting Coach: swapping engine — unloading …"); never two Acting engines co-resident; peak <16GB; VRAM returns to baseline on leaving the sub-module | ➖ retired (2026-12-08: Acting Coach removed) |
| DV-248 | 6.7 | **REAL Qwen2.5-VL authors a coherent scene as valid JSON, and the schema-retry recovers a malformed generation** — the sandbox uses `MockSceneAuthor` (a deterministic coherent two-hander) and exercises the real parse+validate+auto-retry loop (`VLMSceneAuthor`) with a malformed-then-valid stub (`test_vlm_author_auto_retries_with_the_error_in_the_reprompt`, `test_vlm_author_raises_after_exhausting_retries`); only authoring QUALITY needs the GPU | Real mode (flip `COMPONENT_MODE["vlm"]="real"`, Qwen2.5-VL GGUF present): `POST /api/atelier/acting_coach/script/generate {"premise":"a confession on a rooftop","user_character":"ALEX","other_character":"SAM","n_lines":6}`, poll the job; also author several scenes watching `offline_ai.atelier.acting_coach.scene` for `scene authoring attempt N: … retrying` | `result.meta.backend == "real"`; the scene validates (`validate_script` returns `[]`); ~6 performable lines alternating between the two characters with a clear arc; when the model drifts, the reprompt (carrying the errors) yields a valid scene within `ACTING_AUTHOR_MAX_RETRIES`, else a clean `SceneAuthoringError` (a failed job, never a hang) | ➖ retired (2026-12-08: Acting Coach removed) |
| DV-249 | 6.8 | The network is physically disconnected + zero outbound requests are made during the FULL Atelier journey (course+lesson+speaking → storybook → invitation+song; PPT Maker, Dance Coach and Acting Coach were removed on 2026-12-08, and Storyforge Studio's storybook step on 2026-12-12) on the production machine, and leaving Atelier at the end of that journey leaves nothing behind on disk (mirrors DV-209/DV-176/DV-159/DV-125/DV-068/DV-037, now walked end-to-end across all six sub-modules in one sitting; four since 2026-12-12: Language Teacher, Wedding, Brand Designer, Clothes Designer) | With the network cable OUT: run through all six sub-module scenarios exactly as `scripts/verify_phase6.py` drives them (or by hand in the browser), then leave Atelier (navigate back to the dashboard) and inspect `session_tmp/` | No outbound request is attempted anywhere in the journey (no DNS/connection errors in the server log); after leaving Atelier, `session_tmp/` holds nothing for any sub-module's product-scope (`atelier_language_teacher`, `atelier_wedding`, `atelier_brand_designer`, `atelier_clothes_designer`; `atelier_storyforge_studio` left with Storyforge Studio on 2026-12-12) | ⬜ pending |
| DV-250 | 6.8 | **The task's own headline: real peak VRAM per sub-module scenario stays ≤16GB on the production card** — the sandbox computes each scenario's peak from the Model Manager's own load-time log line (`"loading '%s' via %s for product '%s' (est %.2fGB)"`, the same estimate the real code path uses), giving a deterministic table (Language Teacher/PPT Maker/Storyforge/Wedding peaking at Flux's ~14.5GB fp8 footprint (PPT Maker removed 2026-12-08, Storyforge Studio 2026-12-12), Dance Coach ~0GB CPU-only, Acting Coach ~6.05GB VLM) — only confirming those estimates hold as REAL GPU memory is hardware | On the production machine, network out, real mode: run each of the six scenarios in turn while watching `nvidia-smi -l 1` (or `python scripts/verify_phase6.py` with `OFFLINE_AI_EXECUTION_MODE=real`), noting the peak reading during each | Every scenario's real peak stays ≤16GB and lands close to the sandbox's log-derived estimate (~14.5GB for the four Flux-illustrating sub-modules, ~6GB for Acting Coach's VLM, ~0GB for Dance Coach's CPU-only MediaPipe pose); no CUDA OOM anywhere in the six-sub-module run | ⬜ pending |
| DV-251 | 7.1 | **REAL Wan2.2 TI2V-5B TEXT-TO-VIDEO clip quality** — a prompt renders a short (~5s @ 24fps, ≤720p) watchable clip through `wan_t2v.json` on the real ComfyUI-GGUF build. The sandbox proves the flow + caps + job/ETA with a Pillow mock clip (`test_t2v_renders_clip`, `scripts/demo_video_studio.py`); only the real clip needs the GPU | Real mode (`set OFFLINE_AI_EXECUTION_MODE=real`, Wan pack installed under `WAN22_VIDEO_GGUF_DIR`): open `http://127.0.0.1:8000/pages/video_studio.html` → Text → Video, prompt a simple scene at the capped settings, watch the job + open the returned mp4; read `engines\comfyui\comfyui.log` | The clip is a coherent short T2V (smooth motion, no morphing/flicker), returned as `video/mp4`; the job showed real step progress + a counting-down ETA; no unknown-node error and NO download attempt | ➖ retired (2026-12-08: Video Studio Generate (T2V) removed) |
| DV-252 | 7.1 | **REAL Wan2.2 TI2V-5B IMAGE-TO-VIDEO clip quality** — an uploaded still + prompt renders a short clip via `wan_i2v.json` (the canonical Wan image-to-video the staging sweep + Storyforge clip also import). The sandbox proves it with a Ken-Burns Pillow mock (`test_i2v_renders_clip_from_image`); real animation needs the GPU | Real mode with Wan installed: Video Studio → Image → Video, upload a photo, prompt gentle motion at the capped settings, open the returned mp4 | The still comes to life with subtle natural motion holding the subject steady (~≤5s @ 24fps, ≤720p mp4); the `title:Source Image` upload + `WanImageToVideo` graph run offline with no unknown-node error | ➖ retired (2026-12-08: Video Studio Generate (I2V) removed; the I2V recipe still serves the staging sweep, DV-154) |
| DV-253 | 7.1 | **REAL Wan2.2 TI2V-5B VIDEO-TO-VIDEO restyle PRESERVES MOTION at a bounded denoise** — a short input clip + prompt restyles via `wan_v2v.json` (denoise clamped 0.2–0.7) while keeping the input's motion/composition. The sandbox proves the flow with the input clip's own frames restyled by a denoise-scaled tint (`test_v2v_renders_clip_from_clip`); real V2V needs the GPU | Real mode with Wan installed: Video Studio → Video → Video, upload a short clip, prompt a restyle at a mid strength, open the returned mp4; try low vs high strength | The output keeps the input's motion + composition (recognizable content) while the look shifts with the strength slider; the `VHS_LoadVideo`→`VAEEncode`→bounded-denoise `KSampler` graph runs offline; low denoise ≈ subtle, high ≈ strong (no runaway new clip) | ⬜ pending |
| DV-254 | 7.1 | **Wan acquires the GPU EXCLUSIVELY — acquiring it unloads EVERYTHING else first and BLOCKS other products (real engines/log/VRAM)** — the sandbox proves the ordering + the exclusive lock with the Model Manager + mock engines (`test_wan_unloads_everything_else_first`, `test_wan_holds_gpu_exclusively`, `test_exclusive_lock_maps_to_503_for_other_products`, `meta.model_swap`); real gigabytes + the log need the card | Real mode: load a product (e.g. a Text Hub chat → VLM, or an Image Studio generate → Flux), then start a Video Studio render while watching `nvidia-smi -l 1` + the server log; then try another product's action while Wan is resident | The log shows the other product's unload BEFORE `loading 'video'`; `nvidia-smi` drops to baseline then rises to Wan's ~13GB (never both stacked); a second product's submit returns the exclusive-lock 503 until Video Studio is left / Release VRAM; `meta.model_swap.unloaded_others` lists what was freed | ⬜ pending |
| DV-255 | 7.1 | The blind-authored Wan generation recipe nodes resolve on the real ComfyUI build: `UnetLoaderGGUF` (`wan2.2-ti2v-5b-Q8_0.gguf`), `CLIPLoaderGGUF` (`umt5-xxl-encoder-Q8_0.gguf`, `type=wan`), `VAELoader` (`wan2.2_vae.safetensors`), `WanImageToVideo` (i2v), `EmptyHunyuanLatentVideo` (t2v), `VHS_LoadVideo`+`VAEEncode` (v2v), and `VHS_VideoCombine` all load offline via `wan_{t2v,i2v,v2v}.json`. The sandbox validates parse + injection targets + manifest (`test_recipe_validates_strict`) | With ComfyUI + the GGUF / VideoHelperSuite nodes installed and the network OUT, run one render per mode and read `engines\comfyui\comfyui.log` | No unknown-node / unknown-widget error and NO download attempt; where a real class/widget name differs (most likely the Wan T2V empty-latent node + the V2V latent-encode node), reconcile it in the recipe JSON + the matching `recipes.py` `title:` selector | ⬜ pending |
| DV-256 | 7.1 | The umt5-xxl text encoder GGUF is OFFLOADED to system RAM (only the ~13GB Wan diffusion transformer sits in VRAM), so peak stays < 16GB — the "T5 always offloaded" pattern applied to Wan (the sandbox only estimates from the MODEL_TABLE row; real footprint needs the card) | Real mode: run a capped render and watch `nvidia-smi -l 1`; if VRAM is tight, switch the recipe's `CLIPLoaderGGUF` to the `CLIPLoaderGGUFMultiGPU` device-override variant (already known to the driver) and re-measure | Peak VRAM < 16GB with the umt5 encoder resident in system RAM (not VRAM); if the plain GGUF loader keeps the encoder on-GPU and busts the budget, the MultiGPU offload variant brings it back under 16GB | ⬜ pending |
| DV-257 | 7.1 | ffmpeg frame→mp4 assembly + the V2V input-clip upload path work on the production machine (used only if a build's `VHS_VideoCombine` emits frames instead of an mp4, and for uploading the V2V source clip into `VHS_LoadVideo`). The sandbox proves the ffmpeg-absent guard (`test_assemble_frames_requires_ffmpeg_when_absent`); the mock never needs ffmpeg | Real mode with ffmpeg on PATH (ships with the ComfyUI portable): run a V2V render; if a recipe emits frames, confirm `render.assemble_frames_to_mp4()` muxes them at the source fps; confirm the V2V input clip uploads and loads | The V2V input clip uploads and `VHS_LoadVideo` reads it; when frames (not an mp4) come back, ffmpeg assembles a playable H.264 mp4 at the source fps with no frame drops; the download route serves it | ⬜ pending |
| DV-258 | 7.1 | **Task-7.1 Done-when headline: all three sub-modes render watchable clips with peak VRAM ≤16GB (worst-case MARGIN recorded) on the production machine** — the sandbox records the per-mode estimate (~13GB, margin ~3GB) from the MODEL_TABLE `video` row via `meta.est_peak_vram_gb`/`vram_margin_gb` and the demo's peak-VRAM table; only the real peak + margin need the card | Real mode with Wan installed: run one T2V, one I2V, one V2V at the capped settings while watching `nvidia-smi -l 1`; note the worst-case peak; then Release VRAM | Each sub-mode renders a watchable clip; the worst-case real peak stays ≤16GB and lands near the ~13GB estimate — record the exact margin here and reconcile `MODEL_TABLE["video"].vram_gb` to the measured peak; Release VRAM returns the bar to baseline; no CUDA OOM in `comfyui.log` | ➖ retired (2026-12-08: Video Studio Generate removed; Style's own headline is DV-270) |
| DV-259 | 7.2 | **REAL per-frame ReActor video face swap HOLDS across frames without flicker** — a source face + a short clip → the face swapped onto the subject on every frame via `reactor_video_faceswap.json` on the real ComfyUI-ReActor build. The sandbox proves the flow + caps + per-frame job/ETA with a Pillow composite that is temporally stable by construction (`test_swap_holds_across_frames_without_flicker`, `test_mock_output_frames_show_stable_face_region`, `scripts/demo_video_faceswap.py`); only real swap quality + temporal smoothness need the GPU | Real mode (`set OFFLINE_AI_EXECUTION_MODE=real`, ReActor pack installed under `COMFY_INSIGHTFACE_DIR`): open `http://127.0.0.1:8000/pages/video_studio.html` → Face Swap, upload a face + a ~5s clip of a person, run it, open the returned mp4; read `engines\comfyui\comfyui.log` | The face is swapped on every frame and holds steadily across the clip (no per-frame flicker/jitter/identity drift), returned as `video/mp4`; the job showed real per-frame progress + a counting-down ETA; no unknown-node error and NO download attempt | ⬜ pending |
| DV-260 | 7.2 | **Face tracking: the swap follows the subject across frames (InsightFace per-frame detection)** — the sandbox composites at a fixed tracked region (representative), so real face-following across motion/pose changes needs the GPU + real InsightFace | Real mode with the ReActor pack: run a face swap on a clip where the subject MOVES (turns their head, walks across frame); open the mp4 | The swapped face tracks the subject as they move/turn (retinaface re-detects each frame); where a build's ReActor batched-swap or detector name differs, reconcile `reactor_video_faceswap.json` (`ReActorFaceSwap`/`facedetection`) + the `faceswap.py` `title:` selectors | ⬜ pending |
| DV-261 | 7.2 | **The ORIGINAL AUDIO track is preserved in the swapped clip** — the sandbox proves the audio-preservation plumbing (VHS_VideoCombine `audio` wiring) + the ffmpeg-absent remux guard (`test_mux_audio_requires_ffmpeg_when_absent`, `meta.audio_preserved`/`audio_note`); the sandbox webp carries no audio, so the REAL mux (`VHS_LoadVideo` output 2 → `VHS_VideoCombine`, or `faceswap.mux_audio` fallback) needs a real clip + ffmpeg | Real mode with ffmpeg on PATH (ships with the ComfyUI portable): run a face swap on a clip that HAS an audio track; open the returned mp4 and play it | The swapped mp4 carries the original audio in sync (`meta.audio_preserved == true`); if a build's `VHS_VideoCombine` emits frames, confirm `render.assemble_frames_to_mp4()` + `faceswap.mux_audio()` remux the source audio at the source fps; reconcile the `VHS_LoadVideo` audio output index if it differs from 2 | ⬜ pending |
| DV-262 | 7.2 | **The swap runs BASE-INDEPENDENT — NO Wan/Flux base loaded — with peak VRAM ≈2GB (real engines/log/VRAM)** — the sandbox proves the ordering + that only `video_faceswap` is resident after acquiring, even when a warm Flux base OR an exclusive Wan base was loaded first (`test_faceswap_is_base_independent_only_reactor_resident`, `test_faceswap_unloads_a_warm_exclusive_wan`, `test_generation_after_faceswap_runs_wan_alone`, `meta.model_swap`); real gigabytes + the log need the card | Real mode: load a diffusion base (a Text Hub chat → VLM, or an Image Studio generate → Flux, or a Video Studio render → Wan), then start a Video Studio face swap while watching `nvidia-smi -l 1` + the server log | The log shows the base's unload BEFORE `loading 'video_faceswap'`; `nvidia-smi` drops to baseline then rises only to ~2GB (ReActor/InsightFace, NOT ~11GB Flux or ~13GB Wan); `meta.model_swap.unloaded_others` lists what was freed; a subsequent Wan render frees the warm swap tool so Wan still runs alone | ⬜ pending |
| DV-263 | 7.2 | The blind-authored ReActor video face-swap recipe nodes resolve on the real ComfyUI build: `LoadImage` (Source Face), `VHS_LoadVideo` (target clip + audio, `frame_load_cap`/`custom_width`/`custom_height`), `ReActorFaceSwap` (`swap_model=inswapper_128.onnx`, `facedetection=retinaface_resnet50`, batched over frames), `ReActorRestoreFace` (`GFPGANv1.4.pth`), and `VHS_VideoCombine` (with the `audio` input wired) all load offline via `reactor_video_faceswap.json`. The sandbox validates parse + injection targets + manifest (`test_recipe_validates_strict`, `test_recipe_injection_targets_resolve`) | With ComfyUI + the ReActor / VideoHelperSuite nodes installed and the network OUT, run one face swap and read `engines\comfyui\comfyui.log` | No unknown-node / unknown-widget error and NO download attempt; where a real class/widget name differs (most likely `ReActorFaceSwap` batched-image behaviour + the `VHS_LoadVideo` audio output index + custom-resize widgets), reconcile the recipe JSON + the matching `faceswap.py` `title:` selectors and note it here | ⬜ pending |
| DV-264 | 7.3 | **REAL per-frame Real-ESRGAN upscale quality** — Task 2.4's `image_studio/workflows/upscale.json` recipe (reused verbatim) is submitted once per extracted frame on the real ComfyUI build. The sandbox proves the flow + caps + per-frame job/ETA + before/after pairing with a Pillow resize+sharpen that is genuinely larger/crisper by construction (`test_after_clip_is_genuinely_scale_x_the_before_clip`, `test_scale_4x_produces_a_4x_after_clip`, `scripts/demo_video_upscale.py`); only real Real-ESRGAN detail-recovery quality needs the GPU | Real mode (`set OFFLINE_AI_EXECUTION_MODE=real`, Real-ESRGAN `.pth` files installed under `COMFY_UPSCALE_MODELS_DIR`): open `http://127.0.0.1:8000/pages/video_studio.html` → Upscale, upload a ~3-4s clip, run at 2x then 4x, compare the before/after preview | Every frame is genuinely upscaled with visibly recovered detail (not just resized), returned as `video/mp4`; the job showed real per-frame progress + a counting-down ETA; no unknown-node error and NO download attempt | ⬜ pending |
| DV-265 | 7.3 | **Real ffmpeg frame extraction + reassembly round-trips cleanly** — `render.extract_frames()` / `render.assemble_frames_to_mp4()` are exercised in the sandbox only via the ffmpeg-absent guard (`test_extract_frames_requires_ffmpeg_when_absent`); the actual extract → per-frame upscale → reassemble round trip (frame count, ordering, fps) needs a real ffmpeg binary | Real mode with ffmpeg on PATH (ships with the ComfyUI portable): upload a clip with a known frame count/fps, run an upscale, `ffprobe` the returned mp4 | The returned mp4's frame count matches the (possibly capped) source, at the SAME fps as the source; frames are in the correct order (no swaps from the `frame_%06d.png` sequential naming); the extraction's `-vf scale=` filter (when the source exceeds `VIDEO_STUDIO_UPSCALE_MAX_EDGE`) produces the expected downscaled dimensions | ⬜ pending |
| DV-266 | 7.3 | **The ORIGINAL AUDIO track is preserved in the upscaled clip** — the sandbox proves the audio-preservation plumbing (`meta.audio_preserved`/`audio_note`) + the ffmpeg-absent remux guard (`test_mux_audio_requires_ffmpeg_when_absent`); the sandbox webp carries no audio, so the REAL mux (`render.mux_audio()`) needs a real clip + ffmpeg | Real mode with ffmpeg on PATH: run an upscale on a clip that HAS an audio track; open the returned mp4 and play it | The upscaled mp4 carries the original audio in sync (`meta.audio_preserved == true`); reconcile `render.mux_audio()`'s stream-mapping (`-map 0:v:0 -map 1:a:0?`) if the real ffmpeg build's stream indices differ | ⬜ pending |
| DV-267 | 7.3 | **The upscale runs BASE-INDEPENDENT — NO Wan/Flux base loaded — with peak VRAM ≈0.5GB (real engines/log/VRAM)** — the sandbox proves the ordering + that only `image_upscale` is resident after acquiring, even when a warm Flux base OR an exclusive Wan base was loaded first (`test_upscale_is_base_independent_only_realesrgan_resident`, `test_upscale_unloads_a_warm_exclusive_wan`, `test_generation_after_upscale_runs_wan_alone`, `meta.model_swap`); real gigabytes + the log need the card | Real mode: load a diffusion base (a Text Hub chat → VLM, an Image Studio generate → Flux, or a Video Studio render → Wan), then start a Video Studio upscale while watching `nvidia-smi -l 1` + the server log | The log shows the base's unload BEFORE `loading 'image_upscale'`; `nvidia-smi` drops to baseline then rises only to ~0.3-0.5GB (Real-ESRGAN, NOT ~11GB Flux or ~13GB Wan); `meta.model_swap.unloaded_others` lists what was freed; a subsequent Wan render frees the warm upscale tool so Wan still runs alone | ⬜ pending |
| DV-268 | 7.3 | **Per-frame submission cadence / throughput on the real ComfyUI build** — the sandbox submits one `run_workflow` call per extracted frame with NO further batching inside ComfyUI (blind design choice, `VIDEO_STUDIO_UPSCALE_BATCH_SIZE` only paces progress/idle-touch, not the actual submission); whether the real build keeps `UpscaleModelLoader` warm across sequential same-model submissions (cheap) or reloads the model file every frame (slow) is unknown without the GPU | Real mode: run an upscale on a ~48-frame clip while watching `engines\comfyui\comfyui.log` and per-frame timing in the job poll | `UpscaleModelLoader` loads the Real-ESRGAN weights ONCE and is reused across all per-frame submissions (ComfyUI's node-output cache keeping the model resident since its inputs are unchanged), not once per frame; if it reloads every frame, evaluate adding a batch-loader node (e.g. `VHS_LoadImagesPath` + a single `ImageUpscaleWithModel` call over the whole batch tensor) as a Phase-8 follow-up and note the throughput here | ⬜ pending |
| DV-269 | 7.3 | The blind-authored per-frame submission of Task 2.4's `upscale.json` recipe (`LoadImage` → `UpscaleModelLoader` → `ImageUpscaleWithModel` → `ImageScale` → `SaveImage`) resolves cleanly when called once per extracted frame in a tight loop on the real ComfyUI build (rather than once per user request, as Image Studio's own Edit "Upscale" calls it) | With ComfyUI installed and the network OUT, run one video upscale (a handful of frames) and read `engines\comfyui\comfyui.log` | No unknown-node / unknown-widget error and NO download attempt across the whole per-frame loop; where repeated submissions behave differently than a single Image Studio call (e.g. output filename collisions inside ComfyUI's own `output/` dir, or `SaveImage`'s `filename_prefix` counter growing unbounded across many frames), reconcile `upscale._real_upscale()`'s `save_dir`/`raw_dir` handling and note it here | ⬜ pending |
| DV-270 | 7.4 | **⭐ Task-7.4 headline: TWO style presets restyle the test clip with RECOGNIZABLE content/motion on REAL Wan V2V** — Style is a thin layer over `wan_v2v.json`: each preset's prompt fragment + tuned bounded denoise (clamped to the motion-preserving 0.2–0.7 window) drives the SAME exclusive-Wan V2V render. The sandbox proves the flow + preset→denoise mapping + the composed prompt + motion preservation with the Pillow mock (the input's own frames re-timed + tinted; `test_two_presets_restyle_the_clip_with_motion`, `scripts/demo_video_style.py`); only the real restyle look needs the GPU | Real mode (`set OFFLINE_AI_EXECUTION_MODE=real`, Wan pack installed under `WAN22_VIDEO_GGUF_DIR`): open `http://127.0.0.1:8000/pages/video_studio.html` → Style, upload a short clip, run it under TWO presets (e.g. Anime then Watercolor) at a mid strength; open both returned mp4s | Each preset visibly restyles the clip in its intended look while KEEPING the input's motion + composition (the subject/action is still recognizable, no runaway new clip), returned as `video/mp4`; the job showed real step progress + a counting-down ETA; no unknown-node error and NO download attempt | ⬜ pending |
| DV-271 | 7.4 | **The subtle↔strong strength slider visibly modulates the restyle at a bounded denoise** — the slider maps (0..1) onto the preset's tuned denoise window (`config.video_studio_style_denoise`, always inside 0.2–0.7). The sandbox proves the monotonic mapping + the clamp for every preset (`test_style_denoise_increases_with_strength`, `test_style_denoise_is_bounded_to_the_v2v_window_for_every_preset`, `test_strength_slider_maps_to_a_bounded_denoise_over_the_wire`); the real look at each end needs the GPU | Real mode with Wan installed: restyle the SAME clip under ONE preset at strength ≈0.0 (subtle) then ≈1.0 (strong); compare | Low strength = a subtle restyle that stays very close to the source; high strength = a stronger restyle; the input's motion/composition survive at BOTH ends (never a runaway generation), confirming the denoise clamp holds on real hardware | ⬜ pending |
| DV-272 | 7.4 | **Each preset's TUNED denoise window produces its intended look at its sweet spot — and the FALLBACK variant is chosen if the preservable-denoise quality disappoints** — the per-preset `denoise_lo`/`denoise_hi` (e.g. cinematic 0.25–0.45 subtle, claymation/pixar_3d/pixel_art 0.45–0.70 heavier) are blind-authored guesses. The sandbox can't judge the real look; if a heavy transform (anime/claymation) can't reach a convincing look while STILL preserving motion at ≤0.7 denoise, apply the documented fallback in `backend/products/video_studio/README.md` §"Fallback variant": **keyframe-restyle-with-Flux + V2V interpolation** — restyle a few keyframes with Image Studio's existing Flux style-transfer (Task 2.5, already in the bundle) then interpolate/propagate with Wan V2V. **This reuses ONLY already-bundled models (Flux GGUF + Wan) — NO new model download without owner sign-off** | Real mode with Wan installed: run each preset at strength ≈0.5 and inspect the look; where a preset needs it, re-tune its `VIDEO_STUDIO_STYLE_PRESETS[*].denoise_lo/_hi` in `config.py`; if motion-preserving denoise can't produce the look, wire the fallback and record which presets use it | Every preset lands its intended look at a denoise that still preserves motion; presets that couldn't are re-tuned or switched to the Flux-keyframe fallback (no heavier/ new model); record the final per-preset windows + any fallback presets here | ⬜ pending |
| DV-273 | 7.4 | **Style mode adds NO new model download — it reuses the Wan `video` row + `wan_v2v.json` verbatim** (the Task-7.4 "Done when: no unapproved new models"). The sandbox proves Style acquires the SAME exclusive `video` base as generation and renders through the V2V recipe (`test_style_unloads_everything_else_and_holds_wan_exclusively`, `meta.style`/`meta.model_swap`, `meta.clip.mode == "v2v"`); the real confirmation is that no extra weights are referenced on the GPU box | Real mode: run a Style restyle and read `engines\comfyui\comfyui.log` + `nvidia-smi`; diff the loaded models against a plain V2V render | Only the Wan `video` pack is loaded (same ~13GB footprint, EXCLUSIVE, margin ~3GB < 16GB); no new model file is fetched or referenced beyond the Wan pack (+ Flux, only if the DV-272 fallback is enabled); `meta.model_swap.loaded == "video"` | ⬜ pending |
| DV-274 | 7.5 | The network is physically disconnected + zero outbound requests are made during the FULL Phase-7 offline-verify journey (Face Swap → Upscale → Style → the exclusivity swaps → the Phase-3 sweep; Generate and the Storyforge clip were removed on 2026-12-08) on the production machine, and leaving Video Studio at the end leaves nothing behind on disk (mirrors DV-249/DV-209/...) | With the network cable OUT: run through all eight jobs exactly as `scripts/verify_phase7.py` drives them (or by hand in the browser), then leave Video Studio (navigate back to the dashboard) and inspect `session_tmp/` | No outbound request is attempted anywhere in the journey (no DNS/connection errors in the server log); after leaving Video Studio, `session_tmp/` holds nothing for the `video_studio` product-scope, and `model_manager.status().loaded_models == []` | 🐧 partial on Linux, machine 3 (2026-12-15): the whole journey ran as `scripts/verify_phase7.py` drives it, with `comfy`, `structure` and `vlm` real and the offline switches set: `PHASE 7 OFFLINE VERIFY: PASS (9 passed, 0 failed / 9 checks)`, 28 min. No network error anywhere in the server log. Leaving Video Studio (P7-08) logged "session 'video_studio': WIPED (dropped 0 turn(s), 9 result(s); temp folder securely deleted)" and left nothing loaded; the staging sweep's result, an Image Studio one, went with the stop wipe (KI-149). The network was connected (not cut), so the cable-out run is still owed (`BRINGUP_LOG.md` 2026-12-15, KI-148) |
| DV-275 | 7.5 | **The task's own headline: real peak VRAM per job stays ≤16GB on the production card, and the worst case is documented with its margin** — the sandbox computes each job's peak from the Model Manager's own load-time log line (`"loading '%s' via %s for product '%s' (est %.2fGB)"`, the same estimate the real code path uses), giving a deterministic table (T2V/I2V/V2V/Style peaking at Wan's ~13GB footprint, Face Swap ~2GB, Upscale ~0.5GB, and the Staging sweep's reload-on-return to the Flux control base at ~14GB — the actual worst case, not Wan itself) — only confirming those estimates hold as REAL GPU memory is hardware | On the production machine, network out, real mode: run each of the eight jobs in turn while watching `nvidia-smi -l 1` (or `python scripts/verify_phase7.py` with `OFFLINE_AI_EXECUTION_MODE=real`), noting the peak reading during each, and specifically confirm whether the Staging sweep's Flux-reload-on-return step is really the worst case | Every job's real peak stays ≤16GB and lands close to the sandbox's log-derived estimate (~13GB for the four Wan jobs, ~2GB for Face Swap, ~0.5GB for Upscale, ~14GB for the Staging sweep's reload); no CUDA OOM anywhere in the eight-job run; the worst-case margin (sandbox: ~2GB against the 16GB budget) is recorded here and in `docs/VERIFY_PHASE7.md` §10 | 🐧 partial on Linux, machine 3 (2026-12-15): the eight jobs of `verify_phase7.py` in real mode, one after another, with `nvidia-smi` every 2 s (`measure.sh`): the card's peak over the whole run was **14.54 GB**, no CUDA OOM, 19.4 GB RAM. The script's per-job table (the Model Manager's estimates): Face Swap 2.00, Upscale 0.87, Style 13.00, the Staging sweep 14.00 GB, the worst case (margin 2.00 GB); the card's 14.54 GB fits the sweep's Flux reload being the worst. But a lone Style job after KI-162's fix (704×400, 30 steps, the same clip) peaked at **14.95 GB** on the card against Style's 13.00 GB estimate (1.05 GB margin), so the per-job table needs the card's own readings. Per-job card peaks weren't sampled separately in the run, and the network was connected (`BRINGUP_LOG.md` 2026-12-15, KI-148) |
| DV-276 | scope 2026-12-08 | **The real VLM reads files attached to the Chatbot and the Essay Writer** — the sandbox proves parsing (PDF/DOCX/TXT/HTML/...), the session lists, the excerpt picker (whole when it fits, else the best-matching passages; CJK counted per character), the frame in the prompt, and the `{"attachments": [...]}` event; whether the real 7B model answers FROM the excerpt and an essay uses its facts needs weights | Real mode: attach a PDF or DOCX holding a fact the model cannot know (e.g. a made-up project name and date) to the chat and ask about it; attach a long document (well over 4000 tokens) and ask about a detail deep inside it; attach a short notes file to the Essay Writer and write an essay on its topic; repeat once with a Chinese or Japanese document while watching the llama-server log for context overflows | The chat answers with the attached fact (and says it came from the file); the long-document question is answered because the right passage was picked; the essay uses the notes' facts; no context-overflow error with the CJK document; the reply shows the "read:" chip | ⬜ pending |
| DV-277 | scope 2026-12-08 | **The Artist and Musician personas steer the real VLM in character** (the DV-040 check for the two personas added 2026-12-08) — the sandbox proves the prompts reach the model; only in-character behaviour needs weights | Real mode: select Artist, ask for a beginner exercise on perspective, then drop a photo of a drawing and ask for a critique; select Musician, ask what makes a ii–V–I progression work and for a 4-bar exercise in plain-text chord symbols | The Artist teaches step by step and gives a kind, specific critique of the dropped image (what works, then one or two changes); the Musician explains with note names/chord symbols and gives a usable exercise | ⬜ pending |
| DV-278 | scope 2026-12-08 | **The Musician is honest about lyric recall, and quotes attached lyrics exactly** — the owner asked for lyrics of existing songs; a 7B model's recall is unreliable, so the prompt requires a caveat after recalled lyrics and exact quoting from pasted/attached text | Real mode, Musician persona: ask for the lyrics of a well-known song; then attach a `.txt`/`.lrc` with that song's lyrics (or paste them) and ask for the second verse and chorus | The recalled answer ends with a line saying lyric memory is unreliable and that pasting/attaching gets them exactly; with the lyrics attached, the quoted verse/chorus match the file word for word | ⬜ pending |
| DV-279 | scope 2026-12-08 | **Image Studio Enhance on real engines** — the sandbox runs the CPU steps (exposure/colour, denoise, sharpen) for real and proves the chain plumbing (one model resident per step, final size = scale × original, EXIF upright, CPU-only path loads nothing) against the mock ComfyUI; how the model steps LOOK and their real VRAM/time need the GPU | Real mode: enhance (a) a dim, noisy phone photo with defaults (2×), (b) an old small portrait (~600 px) with face restore + AI detail 0.25 at 4×, (c) a well-exposed photo at 1× with only the CPU steps; watch `nvidia-smi -l 1` and time each; repeat (b) at AI detail 0.45 | (a) visibly brighter and cleaner, 2× the size, only Real-ESRGAN resident at the end; (b) sharper face and texture with the person still recognisable at 0.25 (record whether 0.45 changes the face; lower `IMAGE_STUDIO_ENHANCE_DETAIL_MAX` if it does), peak VRAM ≤ 16 GB with the Flux base and the small tools never resident together; (c) barely changed, no model loaded, done in seconds | ⬜ pending |
| DV-280 | scope 2026-12-08 | **Look-around from ONE photo looks like one room on real engines** — the sandbox proves the projection (photo in front, unmirrored, at its lens FOV), the masks, the seam roll, the paste-back and the model order (Fill, Fill, Real-ESRGAN, one at a time) against placeholders; whether FLUX.1-Fill paints believable walls/ceiling/floor on a 2:1 canvas, whether the seam disappears, and the real VRAM/time need weights | Real mode: build a 360 from (a) a staged living-room photo (use "Use the current staged result") and (b) a plain phone photo of a bedroom (EXIF lens read); view each in the tour viewer: look left, right, behind, straight up and straight down; time each job and watch `nvidia-smi -l 1` | The invented walls continue the photo's floor, walls and light without an obvious line at the photo's edges or behind the viewer (the seam); the photographed part is sharp (paste-back); straight up/down may stretch (record how badly, and whether limiting pitch to ±60° in the viewer would hide it); peak VRAM ≤ 16 GB with Fill and Real-ESRGAN never resident together; record the job time | ⬜ pending |
| DV-281 | scope 2026-12-08 | **Look-around from a phone PANORAMA, and staging a whole 360** — the sandbox proves the cylindrical mapping, the coverage guess from the aspect, and the model order including the staging pass; whether a real phone panorama lines up (horizon level, walls straight, ends meeting) and whether staging the whole 360 canvas gives usable furniture need a real panorama and weights | Real mode: take a full 360 and a ~180° phone panorama of a room; build each with "Auto (from its shape)", then the 180° one again with the coverage set by hand; build the 360 one once more with "Stage it: Furnish"; view all in the tour viewer | The horizon is level and walls look straight in the viewer; the 360 panorama's ends meet where the phone started (the seam pass hides the stitch); the guessed coverage is within ~30° (else adjust `IMAGE_STUDIO_LOOKAROUND_PANO_VFOV_DEG`); the staged 360 has plausible furniture near the horizon (record warping; if it is bad, say so in the page and prefer staging photos) | ⬜ pending |
| DV-282 | scope 2026-12-08 | **The tour viewer and the exported tour on the production machine and a phone** — the sandbox ran both in headless Chrome with SwiftShader (two rooms, an arrow each way, walking through, export opened from file:// with no network requests); a real GPU browser, a 4096×2048 texture, and other devices need hardware | On the production PC (Chrome or Edge): build three rooms, link them both ways, set a start view, walk the tour, export it; copy the HTML file to a phone (and another PC with the network off) and open it | Dragging is smooth at 4096×2048; arrows sit where they were placed and lead to the right rooms; the export opens offline on the PC and the phone, shows the room menu, and touch-drag looks around (no WebGL → the flat fallback with arrow buttons) | ⬜ pending |
| DV-283 | scope 2026-12-08 | **Video Upscale's Enhance option on real footage** — the sandbox runs the CPU steps for real (one exposure/colour correction measured over sample frames and applied to every frame, OpenCV multi-frame denoise with mirrored windows, sharpen; `tests/test_video_upscale.py` §8) and proves the model plumbing (GFPGAN loads beside Real-ESRGAN, still no Wan/Flux base); real flicker, the denoise speed on 1280-px frames, and the per-frame GFPGAN pass need real clips and the engine | Real mode: upscale a dim, noisy ~4 s phone clip at 2x with "Enhance too" (Light noise, sharpen 0.3), then again with "Strong"; then a ~4 s clip with a face, with "Restore faces" on; time each job and watch the after clips full screen | No brightness or colour flicker between frames; noise is lower without crawling or smearing on motion; "Strong" stays usable; faces are cleaner (record any flicker on small or turning faces, and say so in the page if it is common); the enhance steps add less than about 2 s per frame at 1280 px (record the time; if slower, lower `VIDEO_STUDIO_ENHANCE_TEMPORAL_WINDOW` to 1); peak VRAM ≈ Real-ESRGAN + GFPGAN, no base model | ⬜ pending |
| DV-284 | scope 2026-12-08 | **Brand Designer concepts from the real VLM** — the sandbox proves the brief, the schema check and retries, the name kept from the brief, the palette (5 hex colours with roles), the font id and the mock concept per mood; whether a real 7B model writes usable names, taglines, a fitting palette and logo ideas that Flux can draw needs weights | Real mode, Atelier → Brand Designer: run three briefs (cold brew coffee / premium; a children's toy / playful; a B2B data tool / technical), each once with a name given and once without | Every concept arrives without a schema error (or after one retry); the names and taglines fit the product and audience and are not existing big brands; the palette suits the moods and its "dark"/"light" roles really are dark/light; the logo ideas are drawable symbols, not words | 🐧 partial on Linux (2026-12-09): one brief (cold brew coffee, natural + premium) on the real Qwen2.5-VL in 42 s, no schema retry: name BrewBright, three name ideas and taglines that fit, a palette with a real dark and light, three drawable logo ideas. The other two briefs and the name-given runs are still owed |
| DV-285 | scope 2026-12-08 | **Real Flux logo marks are text-free and usable** — the sandbox proves the prompt (style, moods, up to three named colours, the no-text clause; monogram asks for one letter), the batch of 1–4 and the VLM → Flux swap against placeholders; whether Flux.1-dev actually leaves lettering out, keeps to the palette and draws a clean, simple mark needs weights | Real mode: draw 4 marks for each of the DV-284 concepts in the symbol, emblem, line and monogram styles; build the kit from the best one each time and look at the transparent `logo_mark.png` on a dark and a light background | No made-up lettering in symbol/emblem/line/mascot marks (record how often it appears; strengthen `BRAND_LOGO_NO_TEXT` if common); the monogram shows the right single letter in at least 1 of 4; marks are centred on a plain background so the cut-out has no halo; record the time for 4 marks and peak VRAM (Flux only) | 🐧 partial on Linux (2026-12-09): 2 symbol-style marks on real FLUX fp8 (1024², 24 steps, batch 2): both text-free, centred on an off-white background, in pastel versions of the palette. 406 s including ComfyUI's first start and the fp8 load (sampling ~4.4 s/step); polled peak VRAM 15.79 GB. The kit's cut-out of the mark is broken for pale fills (KI-097). Then 2026-12-10 (KI-102), 22 more symbol marks through the real `/logos` API (fp8, 1024², 24 steps; two briefs, five background wordings, seeds 20261210 and 7): **4 marks in 442 s** from a cold start (ComfyUI start and fp8 load included) and **287 s** warm, peak **14.98 GB** VRAM (15.75 GB in the 2-mark runs), RAM up to 18.1 GB. One mark of the 22 had a ring of tiny made-up lettering around its sun (seen at 1:1; the others were checked at reduced size). On plain white some briefs come out soft (8–13 px edges) and pale fills cut out blotchy; marks are now drawn on light grey, which on the same brief and seed gave ~2.4 px edges and clean cut-outs on dark and light, and the kit's trim ignores a faint background gradient. Emblem, line and monogram styles are still owed |
| DV-286 | scope 2026-12-08 | **The brand kit on the production machine (Windows fonts, printing)** — the sandbox built the kit for real with DejaVu/URW system fonts on Linux (lockups, icon, palette, business card, brand sheet, mockup, zip); the Windows font lookup (`C:\Windows\Fonts`, per-user fonts), bundled OFL fonts, and print size need the real machine | On the Windows PC: build a kit with each of the four font pairings, first with an empty `brand_designer/fonts/` and then after dropping in Inter, Playfair Display, Montserrat and JetBrains Mono; add a product photo; print the business card at 100% | Each pairing finds a real font (the kit's "fonts used" names files, never "built-in"); after adding the OFL fonts they are used first; long names shrink to fit without clipping; the card prints at 3.5 × 2 in; the mockup's logo sits where chosen; the zip opens in Explorer | ⬜ pending |
| DV-287 | scope 2026-12-08 | **Clothes Designer photo analysis from the real VLM: useful and neutral** — the sandbox proves the image message, the neutral-language rules in the prompt, the schema check, unknown choices dropped, and the mock analysis; whether the real model reads a full-body photo correctly and keeps to styling (no comments on weight, looks, age, ethnicity or gender) needs weights | Real mode, Atelier → Clothes Designer: upload five different full-body photos (different people, outfits, lighting; one half-body photo) and click "Suggest options from my photo"; apply the suggestions | Each analysis describes the current outfit and suggests options that exist in the form; the half-body photo is flagged as not full-body; no suggestion or summary judges the body or appearance (any such line is a failure: tighten the prompt); "Apply" fills the form without errors | ⬜ pending |
| DV-288 | scope 2026-12-08 | **Real Flux garment designs match the chosen options** — the sandbox proves one prompt per piece from its options, colour and details (neckline/sleeve phrasing, cut/occasion/style, the garment-on-plain-background suffix), 1–3 variants with seed + piece index, against placeholders; whether Flux draws ONE garment, flat or on an invisible mannequin, with the right neckline/sleeve/cut, needs weights | Real mode: design (a) a V-neck short-sleeve linen top + wide-leg navy trousers, (b) a square-neck puff-sleeve midi dress, (c) a camel wool trench coat; two variants each | Each variant shows the single requested piece on a plain background (no person, no second garment), with the chosen neckline, sleeve, cut and colour visible; record any option Flux ignores (and reword its phrase in `catalog.py`); record the time per piece | ⬜ pending |
| DV-289 | scope 2026-12-08 | **The real layered try-on with the outline mask** — the sandbox proves the chain (BiRefNet once → CatVTON on FLUX.1-Fill per piece, bottom/dress then top then outerwear, each output the next input → Real-ESRGAN 2×), one engine at a time, the outline bands (never above the band top) and the auto → outline fallback note (KI-049); whether the real try-on keeps the face, hands and background, fits each garment to the body, and how the layers look, needs weights | Real mode: try on the DV-288 designs on three full-body photos: (a) top + trousers, (b) the dress, (c) top + trousers + trench coat; once with Upscale off; watch `nvidia-smi -l 1` | The face, hair above the shoulders and background are unchanged; each garment follows the body and pose; the trousers are not overwritten by the top; the coat goes over the top (layering approximate; record artefacts at the hands and hem); no step fails; peak VRAM ≤ 16 GB with BiRefNet, FLUX.1-Fill and Real-ESRGAN never resident together; record the time per piece | ⬜ pending |
| DV-290 | fix 2026-12-12 (KI-134) | **The look-around tour's stage step renders on the Fill base with the VLM's floor phrase** — the sandbox proves the order (structure maps → VLM → `image_place` → Fill → Fill → Real-ESRGAN, one at a time), that the floor phrase reaches the staging prompt, and that a second tour of the same photo skips the VLM (cached); whether the real VLM's phrase keeps the photo's floor and what the meter shows need the engines | Real mode (`OFFLINE_AI_COMPONENT_MODES=comfy=real,structure=real,vlm=real`): in Virtual Staging's look-around, build a 360 from a photo of an empty room with "Stage it: Furnish"; watch the Model Manager panel, the server log and `nvidia-smi -l 1` | The log shows the floor read (`staging describe`), then `image_place` loading; the meter names the Fill base during the staging step, never `image_control`; the staged room keeps the photo's floor; the VLM is unloaded before the Fill base loads (peak ≤ 16 GB) | 🐧 pass on Linux (machine 3, 2026-12-15): a look-around room from `empty_room.png` with "Stage it: Furnish" (modern, living room, seed 20261210) through `POST /api/image_studio/staging/lookaround`, the meter (`/api/models/status`) polled every 0.5 s. Order in the log and on the meter: structure maps (`image_structure`), then the VLM, "staging describe furnish: floor='on the existing light oak board floor' … (vlm, 1.5s)", then llama-server stopped, then "loading 'image_place'"; the meter showed `image_place` for the whole staging step (2 min 40 s, `fill_band` on Q5_K_S, 11.17 GB) and never `image_control`; then the two Fill passes for the unseen walls and the seam (`image_inpaint`, 14.83 GB, the tour's peak) and Real-ESRGAN (4.35 GB). Done in 6 min 37 s, a 4096×2048 360° view. Looked at: the photo's window, radiator and walls kept, two armchairs, a sofa, an ottoman, a coffee table, a rug and a plant added on the light oak floor; inside the staged band the boards lost their seams (the same as machine 3's setup furnish). Peak RAM 18.5 GB. Windows pending |
| DV-291 | fix 2026-12-12 (KI-135) | **Wedding Music unloads the planner's VLM before ACE-Step loads** — the sandbox proves that nothing is resident when the music engine is asked for after a plan, and only ACE-Step afterwards; the real llama-server exit and the freed VRAM need the engines | Real mode (`vlm` and `music` real, ACE-Step installed): in Atelier → Wedding, make a checklist plan, then at once a 30 s song; watch the server log and `nvidia-smi -l 1` | The log shows "Wedding: swapping engine -- unloading ['vlm'] before loading 'music'" and llama-server stopping; VRAM drops to about baseline before ACE-Step loads; peak during the song is ACE-Step's alone (~3.5 GB estimate), never ~9.6 GB | ⬜ pending |
| DV-292 | fix 2026-12-12 (KI-142) | **Knowledge Base ingestion's models idle-unload** — the sandbox proves the policy (held while a document processes, the 5-minute window from the end of the last one, an immediate unload when the KB page is left idle, none while a document still processes) against the mock VLM and whisper; the real llama-server exit and whisper's freed VRAM need the engines | Real mode (`vlm`, `embeddings`, `whisper` real): add a short video to the KB, wait for it to finish, stay on the page; then add another and leave the page while it processes; watch the server log and `nvidia-smi -l 1` | First case: about 5 minutes after the video finishes the log shows "idle sweep: 'knowledge_base' expired -- models unloaded" and VRAM returns to about baseline. Second case: the log shows "background work still running", the document completes, and the unload follows about 5 minutes later | 🐧 pass on Linux (machine 3, 2026-12-15): (1) a 3.8 s video (`upscale_3s8.mp4`) added to the KB at 08:13:18 loaded the VLM and whisper large-v3 (8.55 GB estimate, card 10.4 GB) and completed at 08:13:37; with the page left open, the log showed "idle sweep: 'knowledge_base' expired -- models unloaded" at 08:18:48, 311 s after the document ended, with llama-server stopping gracefully and faster-whisper unloaded; the card fell to 104 MiB. (2) a 5.5 s video (`faceswap_5s5.mp4`) added, and the page left 4 s later while it was at "extracting keyframes": the wipe answered at once, the log said "product_left('knowledge_base'): background work still running -- models stay until it ends and the 300s service window expires", the VLM and whisper stayed, and the document completed 8 s later (3 chunks, both keyframes captioned and the audio transcribed); the unload followed 314 s after it ended (08:24:19), the card again at 104 MiB. Peaks 10.54 / 10.46 GB, RAM 4.6 / 6.4 GB. Windows pending |
| DV-293 | fix 2026-12-12 (KI-003) | **The app leaves none of its files in ComfyUI's `input/` and `output/`** — the sandbox proves the naming, the per-run delete (uploads and results, failed runs too), the sweep on start, stop and wipe, and that other files stay, against stand-in folders; that `COMFY_INPUT_DIR` / `COMFY_OUTPUT_DIR` are the portable's real folders, that real uploads keep the app's name, and VHS's real clip files need the engines | Real mode (`comfy=real`): note the files in `engines/comfyui/ComfyUI/input` and `output` (`ls -la`); start the app; run one Generate (i2i, with a photo), one Edit (upscale) and one Video Studio face swap; look again during and after each job; leave Image Studio; stop the app | At start the log says "sweep (app start) removed N of the app's own file(s)" and every `offline_ai_*` file is gone, while the plain-named files (`tryon_person.png`, `example.png`, …) are still there. During a job its `offline_ai_in_…` upload is in `input/`; within a second of the result showing, neither the upload nor the `offline_ai_…` result (for the clip: the `.mp4`, its `.png` and any `-audio.mp4`) is left. The results still show and download in the app | 🐧 pass on Linux (machine 3, 2026-12-15), after two fixes found here. Planted beforehand: two `offline_ai_*` stand-ins, plain-named copies and an `offline_ai_*` symlink to `input/example.png`. App start: "sweep (app start) removed 3": the two stand-ins, but also `example.png` through the link (KI-152: the sweep resolved the link; fixed, and at the next start and stop the same link and `example.png` both stayed, "removed 1" and "removed 0"). Then Generate i2i (`empty_room.png`, 1024×768, seed 20261210; a correct warm-light version of the room, 12.09 GB), Edit upscale 2× (clean 2048×1536, ≤ 11.7 GB), a Video Studio face swap (`faceswap_5s5.mp4`, 165 frames, the synthetic face from `make_inputs.sh`; a clean swap on every frame, audio kept, 1.88 GB, 24.6 min: ReActor on the CPU, KI-153) and a video upscale 2× (`upscale_3s8.mp4`, 93 frames → 1280×736, 1.01 GB). During each job its `offline_ai_in_<hash>` upload was in `input/` (the same photo kept one name for i2i and upscale; the video upscale's 93 frame uploads went one by one). The images' upload and `offline_ai_…` result were gone ~0.1 s before the job read complete. The face swap's `-audio.mp4` and uploads went too, but its `.mp4` and first-frame `.png` stayed (KI-155: VHS reports only the `-audio` copy; fixed: DV-295's face swap on the fixed code left nothing in either folder). Leaving Image Studio: "sweep (session wipe) removed 2" (those two). Ctrl+C: app gone in 1.4 s, ComfyUI stopped, "sweep (app stop) removed 1" (a stand-in planted just before), plain-named files kept, card at 2 MiB. The results showed and downloaded (`/result/…` 200). Windows pending |
| DV-294 | fix 2026-12-12 (KI-002) | **Leaving a product mid-job stops the job and frees the GPU** — the sandbox proves the cancel, the refused writes and loads, the stop at the next mock step, the cleanup of the temp folder and the queue-delete and `/interrupt` calls against a fake ComfyUI; that real ComfyUI drops the prompt and frees its VRAM, and how long the in-app engines and llama-server run on, need the engines | Real mode, watching `nvidia-smi`, the app log and ComfyUI's console: (1) Image Studio: start a Generate and leave the page after a few steps; (2) Video Studio: start a face swap and leave mid-render; (3) Audio Studio: start a 60 s Make Music and leave; (4) Text Hub: start a Novel and leave mid-chapter; (5) Atelier: start a Brand Designer logo and switch to Wedding mid-run, then submit a Wedding plan. Reopen each page afterwards | (1)(2) the log says "session wipe: cancelled the …" and ComfyUI logs that the prompt was interrupted within about a second; VRAM falls to the baseline within a few seconds. (3)(4) the song or the chapter runs to the end of its call, then the job stops without keeping anything; note how long that took (the VLM then lingers for its 10 minutes, as designed). (5) the logo job stops; Wedding's models load and stay loaded. In every case `session_tmp/<product>/` is gone after the job ends and no result shows when the page is reopened | 🐧 partial on Linux (machine 3, 2026-12-15): cases (1), (2), (4), (5) run through the HTTP API (the leave = `POST /api/session/wipe`, the Atelier switch = `POST /api/atelier/switch`); case (3) not run (ACE-Step is not installed). (1) Generate t2i 1024², left at step 4/25: at 07:29:18.66 the log shows "ComfyUI: interrupted prompt …" and "session wipe: cancelled the Image Studio generate job"; ComfyUI logs "Processing interrupted" 1.5 s later (it checks between steps, ~2 s a step); VRAM 11.9 GB → 0.24 GB 1.1 s after that. (2) Video face swap (165 frames), left 75 s in: cancel and interrupt logged, ComfyUI "Processing interrupted" 0.5 s later, both uploads deleted, the job "stopped: the session wipe cancelled it" 3 s later; the card was already at 146 MiB (ReActor runs on the CPU, KI-153); run twice, same result. (4) Novel, left in chapter 1 scene 1: not as the row expects, and better: Novel is service-style, so the leave unloaded the VLM at once and llama-server stopped within 0.4 s under the running scene request, which ended the job at once; no 10-minute linger (that is the chat's). The cancelled job was logged as "failed" with a traceback (KI-156, fixed). (5) Brand Designer's 4-logo job, switched to Wedding at step 3/24: cancel and interrupt at once, but ComfyUI stopped 5.4 s later (a step takes 9.4 s) and only then freed the card (13.4 → 0.23 GB); a Wedding plan sent 6 s after the switch loaded the VLM (7.35 GB) and kept it (checked for 2 min). Sent at once, the same plan failed: llama-server ran out of memory against the still-resident FLUX (KI-157, open, the owner's choice). In every case the job read 404 on reopening and `session_tmp/<product>/` was gone. Peaks: 12.13 GB (1), 0.98 GB (2), 7.35 GB (4), 13.45 GB (5); RAM ≤ 16.6 GB. Left: case (3) with ACE-Step; Windows |
| DV-295 | fix 2026-12-12 (KI-001) | **A running job keeps its models** — the sandbox proves the leases, the refusals and the 503 against the mock engines; that a real render goes on undisturbed and the VRAM meter stays right need the engines | Real mode: (1) Audio Studio: start a 60 s Make Music, then submit a Transcribe while it renders; (2) start a Video Studio face swap, then open Image Studio in another tab and submit a Generate; (3) add a photo to the Knowledge Base and send a Text Hub chat message while it is captioned; (4) during (1), press Release VRAM | (1)(2)(3) the second request is refused at once with "busy: wait for the … to finish" in the page; the running job ends normally with its result; `nvidia-smi` shows no second model loading; the request works after the job ends. (4) everything unloads and the music job fails or stops, as before | 🐧 partial on Linux (machine 3, 2026-12-15): cases (2) and (3) pass; (1) and (4) not run (they need Make Music, and ACE-Step is not installed). (2) A Video Studio face swap (`faceswap_2s.mp4`, 60 frames), then 60 s in an Image Studio Generate (the "second tab"): refused at once (503 in 0.10 s) with "busy: wait for the Video Studio faceswap job to finish (it is using video_faceswap, which loading for 'image_studio' would unload)"; the meter and the card (0.68 GB) didn't move; the swap ran on undisturbed and finished with a clean swapped clip, audio kept (8 min 13 s, peak 1.58 GB; ReActor on the CPU, KI-153); after it, the same Generate ran (a correct picture, 12.45 GB). (3) A photo added to the Knowledge Base, and a Text Hub chat sent while the VLM was loading for it: refused at once with "busy: wait for the Knowledge Base's processing of a document to finish (it is using vlm, which loading for 'text_hub' would unload)"; the document completed (1 chunk), and the same chat then answered "2 + 2 equals 4" (peak 7.69 GB). No traceback in the log. Left: (1) and (4) with ACE-Step; Windows |
| DV-296 | fix 2026-12-12 (KI-041) | **Two ComfyUI runs at once both finish** — the sandbox proves each run uses its own clientId against a fake ComfyUI that keeps one socket per id; that real ComfyUI routes each prompt's progress to its own socket needs the engine | Real mode: open Image Studio in two tabs; start a Generate in each within a second of each other (ComfyUI queues the second) | Both progress bars move while their own prompt runs (the second one's from when its turn comes), and both jobs finish with images; neither waits out the 600 s execution timeout. The ComfyUI console shows two different clientIds connecting | 🐧 pass on Linux (machine 3, 2026-12-15): two Image Studio Generates (t2i 1024², seeds 20261210 and 4242) posted 0.5 s apart from two threads (the "two tabs"). ComfyUI queued them; each job's progress moved only while its own prompt ran (one through steps 1–25 from 08:01:45 to 08:02:41, the other from 08:03:19 to 08:04:17, after showing "Sampling…" while it waited), and both finished with a correct, different picture, neither near the 600 s limit (2 min 16 s and 3 min 52 s after the submit). ComfyUI's console doesn't log socket connections; its `/history` shows the two prompts with two different `client_id`s, both `success`. Peak 14.43 GB (a short peak at the first decode, as in machine 3's setup t2i), RAM 13.2 GB. Windows pending |
| DV-297 | fix 2026-12-12 (KI-042) | **Cancel, Release VRAM and app stop end the whole trainer** — the sandbox proves the group stop against a stand-in launcher with a child, the app-stop cleanup and the start-time sweep; that `accelerate launch` and its real trainer both stop and the GPU frees needs FluxGym | Real mode (`fluxgym=real`): start a person training; once it reports steps, press Cancel; start another and press Release VRAM; start a third and stop the app with Ctrl+C. Each time run `nvidia-smi` and `ps -ef \| grep -E 'accelerate\|flux_train'` (Windows: Task Manager) and look in `training_runs/<job-id>/` | Within ~10 s each time: no accelerate or trainer process is left, `nvidia-smi` shows the VRAM back at the baseline, the job reads cancelled (the third: the app exits within ~10 s), and `training_runs/<job-id>/dataset` is gone while `train.log` stays | ⬜ pending |
| DV-298 | fix 2026-12-12 (KI-011) | **A chat message too long for the model says so, and the chat goes on** — the sandbox proves the error event, the dropped turn and the next reply against llama-server's documented error replies; that the installed llama-server answers an overflow that way needs the engine | Real mode (`vlm=real`): in Text Hub's chat paste ~100,000 characters of text and send; then send "What is 2+2?". Repeat once in the Wedding planner | The first reply bubble shows "This message is too long for the model (it needs about … tokens …; the model holds 16384). Send a shorter one." (if it shows "The model could not answer (HTTP 400: …)" instead, note llama-server's text: the overflow check needs it); the second message gets a normal answer, and the app log shows no traceback | 🐧 pass on Linux (machine 3, 2026-12-15): a 100,000-character message (made-up harbour prose) to Text Hub's chat, then "What is 2+2?"; the same in the Wedding planner. Each long message's reply stream carried one error event, "This message is too long for the model (it needs about 19809 tokens with the conversation so far; the model holds 16384). Send a shorter one." (Wedding: about 19734), then `[DONE]`, in 2.6 s and 4.1 s; the app logged a WARNING with the same text and no traceback. llama-server's own words: "request (19809 tokens) exceeds the available context size (16384 tokens), try increasing it" (`send_error`), which the overflow check reads. Each "What is 2+2?" then got a normal answer ("2 + 2 equals 4…"), so the dropped turn didn't stay in the history. Peak 7.20 GB. The size cap itself is still the owner's open item (KI-011). Windows pending |
