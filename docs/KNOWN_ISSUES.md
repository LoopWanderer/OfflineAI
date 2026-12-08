# Known Issues Register

Every known defect, with where it lives and its status. Sources: the full code review of
2026-12-07 (five area reviews plus a core review, key claims re-checked against the code) and the
Linux real-hardware bring-up (`docs/BRINGUP_LOG.md`).

**How to use this file**
- Before working on an area, read its rows. Before fixing a row, re-check it against the current
  code: line numbers drift.
- When you fix one, set **Status** to `fixed (<commit>)` and add a regression test.
- When you find a new issue, add a row with the next free ID. Don't renumber.
- **Severity:** `high` = breaks a feature, privacy or safety on real hardware;
  `medium` = wrong results or a risk in realistic use; `low` = edge case or polish.
- **Real-only** = invisible in mock mode / the sandbox test suite; it only appears with real engines.

The test suite currently has **6 known failures**, all caused by KI-020. Everything else passes.

## Cross-cutting

| ID | Sev | Real-only | Area / location | Issue | Status |
|----|-----|-----------|-----------------|-------|--------|
| KI-001 | high | yes | `backend/model_manager.py` `acquire()` | No lease or in-use count. Any other acquire (or `release_all()`) in the same product evicts models a running background job still uses. Examples: Transcribe during a Make-Music render unloads ACE-Step; any Video mode calls `release_all()` (`video_studio/faceswap.py`, `upscale.py`, `service.py`) and drops a running Wan render's exclusive lock. Engines then call `self.load()` "defensively" (`tts.py`, `voice_convert.py`, `music.py`, `stt.py`), reloading weights the manager doesn't track, so the VRAM meter under-reports. | open |
| KI-002 | high | no | `backend/session.py` `wipe()` + callers | A wipe doesn't cancel running jobs, and job threads recreate wiped temp folders (`comfy_driver.ComfyImage.save`, Text Hub `_run_novel_job`, Atelier `_results_dir`). Atelier `/switch` leaves old workers running; they write into the wiped session and evict the new sub-module's models. | open |
| KI-003 | high | yes | `backend/comfy_driver.py` (`upload_image`, recipes' `SaveImage` / `VHS_VideoCombine save_output`) | Privacy: every uploaded face/room/garment photo stays in `ComfyUI/input/`, and every result stays in `ComfyUI/output/`, indefinitely. Breaks the design's "wiped on exit". | open |
| KI-004 | medium | no | `backend/main.py` (whole API) | No Origin/CSRF check and no auth. Any web page open in the user's browser can POST to `127.0.0.1:8000` (e.g. multipart `/api/kb/add`, `/api/kb/clear`). Low risk while the machine is offline; never expose the port. | open |
| KI-005 | low | yes | `backend/vlm.py` `downscale_image_bytes` | Images already under the long-edge limit pass through byte-identical, so a small WebP/TIFF reaches llama-server unconverted. llama.cpp's stb_image can't decode WebP. EXIF orientation isn't applied either. | open |
| KI-006 | low | yes | `vlm.py` `_extract_frames_ffmpeg`, `video_studio/render.py`, `faceswap.py`, `upscale.py` | `subprocess.run` calls without timeouts: a stuck ffmpeg hangs the job forever. ffmpeg stderr goes to DEVNULL, and `CalledProcessError` isn't caught, so users see a raw exception. | open |
| KI-007 | low | yes | `backend/vlm.py` `LlamaServerManager`, `comfy_driver.ComfyUIManager` | If the backend dies uncleanly (window closed, crash), llama-server/ComfyUI can be orphaned holding VRAM. On restart the health check may "succeed" against the orphan, which the manager can't stop. | open |

## Text Hub

| ID | Sev | Real-only | Location | Issue | Status |
|----|-----|-----------|----------|-------|--------|
| KI-010 | high | no | `products/text_hub/service.py` `_clear_session` (persona switch) | Switching persona wipes the whole `text_hub` session, including running and finished essay/novel jobs (the poll then 404s, and the novel's draft index is deleted mid-write). It should clear only chat turns and summary. | open |
| KI-011 | high | yes | `backend/vlm.py` `sse_token_stream`; `text_hub/service.py` `ChatRequest` | Chat `message` has no size cap, and only `VLMNotRunningError` is reported in-band. A context overflow (llama-server 400), read timeout or memory-guard error cuts the stream silently. The oversized user turn stays in history, so every later message fails until the page is left. Reproduced. | open |
| KI-012 | medium | yes | `text_hub/longform.py` `StoryBible.render`, summaries budget | Long novels lose early chapters: chapter summaries beyond ~8 are dropped, `bible.synopsis` is never rendered, and the bible is truncated from the end (open threads go first). | open |
| KI-013 | medium | no | `text_hub/translate.py` (sentence split regex) | Oversized paragraphs are split after every period, even inside numbers (`3.14` becomes `3. 14`). Pieces are rejoined with spaces, losing single newlines. Reproduced. | open |
| KI-014 | low | no | `text_hub/service.py` essay/novel | No cancel; resubmitting starts a second worker that shares the GPU with the first. | open |
| KI-015 | low | no | `text_hub/service.py` `record_reply` | No session-identity check: an old persona's reply can land in the new persona's fresh session if the wipe races `on_complete`. | open |
| KI-016 | low | no | `text_hub/service.py` revise | A revise failure other than IndexError/EssaySpecError leaves the job stuck `running`. Revision grounds on the model's title instead of the user's topic. | open |
| KI-017 | low | no | `tests/test_longform.py` | The "no overflow" assertions can't fail (the accountant raises first). | open |

## Knowledge Base

| ID | Sev | Real-only | Location | Issue | Status |
|----|-----|-----------|----------|-------|--------|
| KI-030 | high | no | `knowledge_base/kb_service.py` `run_ingest` vs `delete`/`clear` | Clear/delete during an in-flight ingest: the ingest still adds its chunks afterwards, so "deleted" content stays retrievable and keeps grounding chats. Video keyframe folders are recreated. Reproduced. | open |
| KI-031 | high | no | `kb_service.py` `_safe_stored_name` | All-non-Latin filenames (`отчёт.pdf`, `日本語.txt`) lose their extension; the upload is accepted, then ingest always errors. Reproduced. | open |
| KI-032 | high | no | `kb_service.py` query + `text_hub/kb_client.py` `ground()` | With a visual pack (SigLIP/ColQwen) enabled, hits carry fused rank scores (at most ~0.05) that are compared against the 0.30 cosine floor, so grounding never fires. Verified. | open |
| KI-033 | medium | no | `kb_service.py` `kb_add` | No upload size cap; the whole file is read into RAM and written synchronously on the event loop. | open |
| KI-034 | medium | no | `main.py` lifespan, `kb_service.py` executor | Shutdown wipe can be undone: in-flight ingest workers aren't cancelled and rewrite index/manifest files after the wipe. | open |
| KI-035 | low | yes | `knowledge_base/lifecycle.py`, `delete`/`clear` | Wipe failures (Windows file locks) are only logged; `rmtree(ignore_errors=True)` hides leftovers. | open |
| KI-036 | low | no | `kb_service.py` `delete` | Record popped before index removal; a failure leaves chunks indexed with no way to retry. | open |

## Image Studio / Virtual Staging / ComfyUI driver

| ID | Sev | Real-only | Location | Issue | Status |
|----|-----|-----------|----------|-------|--------|
| KI-040 | high | yes | `backend/comfy_driver.py` (outputs read only from `"images"`) | Video outputs are never collected. Every video recipe (`wan_*.json`, `reactor_video_faceswap.json`, staging `sweep.json`) ends in `VHS_VideoCombine`, which reports its file under `"gifs"`, so every real Wan render fails with "recipe produced no clip". Verified. | open |
| KI-041 | high | yes | `comfy_driver.py` (one `client_id` per client) | Concurrent ComfyUI jobs share one WebSocket clientId. ComfyUI keeps one socket per id, so one job loses progress and times out after 600 s. | open |
| KI-042 | high | yes | `products/image_studio/subject_train.py`, `audio_studio/voice_convert.py` | Cancel / Release VRAM kills only the trainer's parent process (accelerate launcher, RVC multiprocessing). The child keeps the GPU, and stdout blocks the job. Trainers are also orphaned on app exit; training photos are left in `training_runs/`. | open |
| KI-043 | medium | yes | `comfy_driver.py` | Timeouts never send `/interrupt`; there's no queue delete and no user cancel. A timed-out prompt keeps rendering and the next job queues behind it. | open |
| KI-044 | medium | yes | `generate_ref*.json`, `style_cn_ip.json`, `staging_ref.json`, `place_furniture_ip.json` | IP-Adapter graphs wire cubiq's `IPAdapterModelLoader` (type `IPADAPTER`) into XLabs' `ApplyFluxIPAdapter` (expects `IP_ADAPTER_FLUX` from `LoadFluxIPAdapter`, strength `ip_scale`). Real `/prompt` validation will reject them. | fixed (9a756c1): rewired to XLabs `LoadFluxIPAdapter` (`ipadatper` + `clip_vision` + provider CPU) → `ApplyFluxIPAdapter` (`ip_adapter_flux`, `ip_scale`); services inject `ip_scale`. Verified against the real `/object_info`; a weighted reference run rendered on real FLUX on 2026-12-08 after KI-087/KI-088 |
| KI-045 | low | yes | `image_studio/service.py` reference + ControlNet | fp8 + ControlNet + IP-Adapter is tried first and relies on an OOM to downgrade; real ComfyUI tends to offload (very slow) instead of raising OOM. | open |
| KI-046 | low | no | `subject_train.py` `dataset.toml` | `trigger_word` is pasted unescaped into TOML (quotes, backslash, newline break it). | open |
| KI-047 | low | no | `virtual_staging/service.py` | AB-723 disclosure export was dropped (owner decision, `docs/VERIFY_PHASE3.md`), but the docstring still promises it. | open |
| KI-048 | low | no | `image_studio/service.py` `upload_lora` | Reads the whole upload into memory before checking the size cap. | open |
| KI-049 | high | yes | `image_studio/workflows/tryon_mask.json` | Uses node type `CatVTONAutoMasker`, which no installed node pack provides (checked against `/object_info` of the real ComfyUI 0.47.0 with all ten packs from `scripts/setup_comfyui_linux.sh`: 1,606 node types). The try-on auto-mask recipe can't run until a CatVTON wrapper pack is chosen and added, or the graph is rebuilt from core/available nodes. Every other node type the recipes use exists. | open |
| KI-070 | medium | yes | `docs/COMFYUI_CUSTOM_NODES.md`, staging + `sketch.json` recipes | The MistoLine ControlNet (`mistoline_flux.dev_v1.safetensors`) is loaded with core `ControlNetLoader`, but upstream ships it with its own node pack (`TheMistoAI/MistoControlNet-Flux-dev`), which isn't installed. Whether core ComfyUI loads this checkpoint is unverified. Check when `sketch.json` is first run (all its models, including MistoLine and `ae.safetensors`, are now on disk). | open — to verify |
| KI-071 | medium | yes | `ComfyUI-PuLID-Flux` (child-face recipe) | `PulidFluxEvaClipLoader` fetches EVA02-CLIP from Hugging Face on first use, and `PulidFluxInsightFaceLoader` needs the AntelopeV2 pack in `models/insightface/models/antelopev2/`. Neither is in any downloader. Offline (`HF_HUB_OFFLINE=1`) the first child-face run will fail until both are pre-fetched. | open |
| KI-072 | high | yes | `removebg.json`, `replacebg.json`, `scripts/download_comfy_models.py` | Background removal could never run: the recipes wired `RembgByBiRefNet` with inputs `birefnet`/`image` (real: `model`/`images`) and omitted the loader's required `device`. Also `ComfyUI_BiRefNet_ll` reads `models/BiRefNet/` (case matters on Linux), but the downloader wrote `models/birefnet/`. | fixed (9a756c1) |
| KI-073 | high | yes | `config.py` control maps, `sketch*.json`, `style_cn.json`, `structure_lines.json` | Blind-authored names that don't exist in the real nodes: preprocessor `MLSDPreprocessor` (real `M-LSDPreprocessor`); Union types `canny` / `canny/lineart/mlsd` (real `canny/lineart/anime_lineart/mlsd`) and `soft_edge` (real `hed/pidi/scribble/ted`). `/prompt` would reject every sketch, style and staging-lines job. | fixed (9a756c1) |
| KI-074 | medium | yes | ReActor (`faceswap.json`, `facerestore.json`, video face swap) | ReActor downloads two model sets on first use, which fails on an offline machine: the RetinaFace detector (`models/facedetection/detection_Resnet50_Final.pth`) and the face-parsing net (`models/facedetection/parsing_parsenet.pth`), both from GitHub, and InsightFace `buffalo_l` (`models/insightface/models/buffalo_l/`). `RealESRGAN_x2plus.pth` (2× upscale) wasn't in any downloader either. | fixed (9a756c1; `parsenet` entry added after the real facerestore run): all added to `download_comfy_models.py` |
| KI-087 | high | yes | `comfyui_controlnet_aux` (`AIO_Preprocessor` in every ControlNet recipe) | The pack downloads its preprocessor checkpoints (Depth-Anything-V2, HED, M-LSD, LineArt, OpenPose) from Hugging Face on first use, into `custom_nodes/comfyui_controlnet_aux/ckpts/<repo>/`. The app runs ComfyUI with `HF_HUB_OFFLINE=1`, so every ControlNet recipe failed with `LocalEntryNotFoundError` (seen on the real reference-guided run, 2026-12-08). | fixed (aa24fc9): new `preproc` group in `scripts/download_comfy_models.py` pre-fetches all eight files |
| KI-088 | high | yes | `x-flux-comfyui` `ApplyFluxIPAdapter` (every IP-Adapter recipe) | The pack swaps FLUX's double blocks for its own class, whose `forward(img, txt, vec, pe)` doesn't accept the `attn_mask` / `transformer_options` arguments ComfyUI 0.47 passes. Every IP-Adapter job failed in `KSampler` with `TypeError: DoubleStreamBlock.forward() got an unexpected keyword argument 'attn_mask'`. Upstream is unmaintained. Side note: the swap is done in place on the loaded model (`ModelPatcher.clone()` shares it), so later jobs on the same loaded fp8 model also run through x-flux's block code. | fixed (aa24fc9) by `scripts/patches/x-flux-comfyui-attn-mask.patch`, which `setup_comfyui_linux.sh` applies (on Windows apply it by hand, `docs/COMFYUI_CUSTOM_NODES.md`). The in-place swap is still there; watch for side effects |
| KI-089 | medium | yes | `config.IMAGE_STUDIO_GEN_DEFAULT_IP_WEIGHT` (0.85; also `..._STYLE_IP_WEIGHT`, Storyforge 0.75) | Reference-guided output at IP-Adapter strength 0.85 keeps the reference's subject and the ControlNet's structure, but colours wash out and a grainy texture covers the image (real run, 2026-12-08). Likely too strong for the XLabs adapter. | open: try lower strengths on real photos, then set the defaults |
| KI-090 | low | yes | `scripts/test_generate.py` (and the other smoke scripts) `jobs.join(timeout=600)` | On slow storage a job that loads a new model combination takes 5–7 min (model load from the network volume plus a ~50 s first-step init). `reference --control canny` hit the 600 s limit and the script stopped before `pose`. | open: make the timeout an option or raise it |
| KI-091 | low | yes | `config.IMAGE_STUDIO_GEN_FP8_OOM_EDGE_PX` (1536) / `oom-fallback` | At 1536×1536, fp8 + IP-Adapter + depth ControlNet did **not** run out of memory on the 16 GB card (real peak 15.7 GB), so the fp8 → Q5_K_S fallback never fired and the Q5_K_S recipes are still unverified (DV-079). 15.7 GB is also close enough to the limit that another GPU user could tip it over. | open: force the OOM another way (larger size or a VRAM cap) to exercise DV-079 |

## Audio Studio

| ID | Sev | Real-only | Location | Issue | Status |
|----|-----|-----------|----------|-------|--------|
| KI-050 | high | yes | `audio_studio/voice_convert.py` (RVC training) | Real RVC training runs with `cwd=run_dir`, but RVC's scripts import from and load assets relative to the RVC checkout. Nothing writes `logs/<name>/config.json` / `filelist.txt`, and `train.py` saves to `assets/weights/`, not `outputs/`. Expected to fail on the first step. Unverified (needs RVC installed). | open |
| KI-051 | medium | yes | `voice_convert.py` `RealRVC` load | RVC's `Config()` parses `sys.argv`; under uvicorn that raises `SystemExit(2)` inside `acquire()` (not caught by `except Exception`). Unverified. | open |
| KI-052 | medium | yes | `voice_convert.py` import + `get_vc` | Imported `.pth` voice models are unpickled by `torch.load` without `weights_only=True`, so a malicious community model can run code. Raw pickle streams are explicitly accepted. | open |
| KI-053 | medium | yes | `audio_studio/music.py` → `audio_io.py` | ACE-Step most likely writes 32-bit float WAV, which the stdlib `wave` reader rejects, so the vocal mix over a generated bed fails. 24-bit or float user uploads are rejected too. | open |
| KI-054 | low | no | `frontend/js/recorder.js` | "Cancel"/re-record still stages the clip (the `stop` listener fires `onChange`). | open |
| KI-055 | low | no | `audio_studio/service.py` `_store_cloned_voice` | Unlocked read-modify-write: two concurrent clones can lose one. | open |

## Video Studio

| ID | Sev | Real-only | Location | Issue | Status |
|----|-----|-----------|----------|-------|--------|
| KI-020 | medium | yes* | `video_studio/upscale.py` / `faceswap.py` `probe_clip` → `_ffprobe_clip` | When `ffprobe` is on PATH (the production machine), animated WebP clips, which the upload boxes accept, are probed as 1 frame (ffmpeg can't decode animated WebP). Causes the **6 failing tests** in `tests/test_video_upscale.py` / `test_video_faceswap.py` on any machine with ffmpeg. *The tests only ever passed in a sandbox without ffmpeg. | open |
| KI-021 | low | yes | `upscale.py`, `faceswap.py` | fps rounded to an integer (29.97 becomes 30), causing A/V drift; reassembly at constant fps after `-vsync 0` drifts on VFR phone clips. | open |
| KI-022 | low | yes | `config.video_studio_upscale_output_size` | Can produce odd dimensions, which libx264 `yuv420p` rejects (e.g. 950x535 at 4x gives 2560x1441). | open |
| KI-023 | low | yes | `upscale.py` | Concurrent upscale jobs upload frames under the same names with `overwrite=true`. | open |

## Atelier

| ID | Sev | Real-only | Location | Issue | Status |
|----|-----|-----------|----------|-------|--------|
| KI-060 | high | no | `atelier/dance_coach/compare.py` `_estimate_lag_s` | Lag converted with `dt = 1/user.fps` after resampling to `max(Tu, Tr)` samples: wrong whenever the clips' frame counts differ (true 0.5 s reads as 1.0 s). Fix: `dt = duration / n`. Verified. | open |
| KI-061 | medium | yes | `dance_coach/pose.py` | Browser MediaRecorder WebM has no fps metadata; OpenCV may report ~1000 fps, so timing feedback collapses to ~0 and the GIF frame time is 1 ms. Unverified. | open |
| KI-062 | medium | no | `dance_coach/pose.py`, `compare.py` | Pose x/y are normalised by width/height separately, so geometry is distorted when clips' aspect ratios differ (landscape reference vs portrait attempt). | open |
| KI-063 | medium | no | `acting_coach/scene_partner.py` `_LINE_RE` | Non-ASCII character names (`JOSÉ:`, Cyrillic, CJK) aren't recognised; lines merge into the previous speaker's. Reproduced. | open |
| KI-064 | low | no | Storyforge `layout.py`, Wedding `invitations.py`, PPT `render_pptx.py` | No text length caps or auto-fit: long text overflows the page/slide; CJK without spaces never wraps. | open |
| KI-065 | low | no | `storyforge_studio/layout.py` | Built-in Type-1 fonts render non-Latin scripts as boxes. | open |
| KI-066 | low | no | `wedding/service.py` keepsake | Fixed upload filenames: concurrent keepsake jobs overwrite each other's inputs. | open |
| KI-067 | low | no | `language_teacher/speaking.py` | zh/ja scoring compares characters exactly (no simplified/traditional or kana/kanji folding). | open |

## Packaging / tooling

| ID | Sev | Real-only | Location | Issue | Status |
|----|-----|-----------|----------|-------|--------|
| KI-080 | medium | yes | `requirements.txt` | `pydub` and `soundfile` are imported by real-mode code (music mix, Storyforge narration, Acting Coach) but aren't listed, not even commented. Real-mode engine packages (torch, coqui-tts, mediapipe, ...) are commented out pending Phase 8. Nothing is version-pinned. | open |
| KI-081 | high | yes | `backend/config.py` `COMPONENT_MODE` | `OFFLINE_AI_EXECUTION_MODE=real` did nothing: every component was hardcoded `"mock"`. | fixed (93b3e6e) — now also `OFFLINE_AI_COMPONENT_MODES` |
| KI-082 | high | yes | `scripts/download_all.py`, `config.py` | VLM download repo `bartowski/Qwen2.5-VL-7B-Instruct-GGUF` doesn't exist. | fixed (93b3e6e) — `ggml-org/Qwen2.5-VL-7B-Instruct-GGUF` |
| KI-083 | high | yes | `requirements.txt` | PyAV 19 breaks faster-whisper 1.2.x (`open() got an unexpected keyword argument 'metadata_errors'`), so all audio/video transcription failed. | fixed (93b3e6e) — `av<19` |
| KI-084 | medium | no | `tests/test_download_all.py`, `tests/test_verify_offline_install.py` | Tests assumed the real model caches are empty, so they failed once models were downloaded. | fixed (93b3e6e) |
| KI-085 | low | no | `scripts/download_all.py` | Only covers the VLM, bge-m3, whisper and (scaffold) FLUX entries; ComfyUI models are in `scripts/download_comfy_models.py`. XTTS, RVC, ACE-Step, Wan, TripoSR, MediaPipe, MuseTalk etc. have no downloader yet. | open |
| KI-092 | low | yes | `backend/config.py` `COMPONENT_MODE` vs `component_mode()` callers | Four engines call `component_mode()` with names that aren't keys of `COMPONENT_MODE`: `lip_sync` (MuseTalk, Wedding), `dance_pose` (MediaPipe Pose, Dance/Acting Coach), `acting_ser` and `acting_fer` (Acting Coach emotion classifiers). `component_mode()` falls back to `EXECUTION_MODE`, so they work with the global switch, but `OFFLINE_AI_COMPONENT_MODES=lip_sync=real` is rejected at startup as an unknown component. They can't be flipped one at a time as Task 8.2 asks. | open: add the four keys to `COMPONENT_MODE` (and to `tests/test_config.py`) |
| KI-086 | medium | yes | `config.COMFY_STARTUP_TIMEOUT_S` (default 180 s) | A cold ComfyUI start with the ten custom-node packs can take several minutes on slow disks. ReActor alone imports in 50–113 s and PuLID in 30–60 s on the RunPod network volume. With the default timeout the first image job fails with `ComfyServerStartupError`. `start_offline_ai.sh` now defaults it to 900 s (`OFFLINE_AI_COMFY_STARTUP_TIMEOUT_S`); Windows still uses 180 s. On network storage, `scripts/localize_comfyui_venv.sh` copies ComfyUI's venv to local disk; that cut the start from 626 s to 97 s on the bring-up pod. The first `release_all()` also spends ~70 s importing torch into the app process. | mitigated (Linux launcher + local-venv helper) |
