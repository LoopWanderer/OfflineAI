# Project Status — read this first

**Last updated:** 2026-12-18. **Branch:** `main`, the only one. **Repo:** <https://github.com/LoopWanderer/OfflineAI>
(**public**: never commit tokens; `hf_home/`, where the Hugging Face login token lives, is gitignored).

This page says where the project stands and how to pick up any task. It links to the detailed docs rather than
repeating them. **Keep it current and short:** when you start or finish a piece of work, correct the tables below in
place, and write the story as a dated entry in `BRINGUP_LOG.md`. Don't add history here. (The long version of this page,
with every step up to 2026-12-17, is `git show 5778d57:docs/PROJECT_STATUS.md`.)

**In one paragraph:** everything planned is built, and every engine but the optional packs has run for real on a Linux
machine with the target graphics card. All 13 groups of hardware checks that Linux allows are done. The eight fixes
from the last two groups are built and checked on the card. On 2026-12-18 the owner approved the next round: furnishing
a little looser, a "Keep this" brush for kitchens, a button "Add a line" for budgets and five small fixes; they are
built and passed on the card (§6, 1). Machine 3, the rented card, ran its last checks on 2026-12-18 and goes away;
its test files are in five archive parts on the owner's PC (§6, 2). **The target is Linux:** on 2026-12-17 the owner dropped the Windows PC, so a check that passes on
Linux has passed for good. The final machine is their own Ubuntu PC. Left for release 1.0: the install there, the owner's
answers CZ, EA and EB (§6, 3), the checks without a network, and the final acceptance (§2). Two weak points come from the language model itself and won't
be fixed by more work on the app: novels repeat events (KI-239), and language courses can contain wrong facts
(KI-220). Both pages say so.

## 1. What OFFLINE AI is (one paragraph)

A single-user, fully offline AI suite for one PC with a 16 GB NVIDIA GPU. A FastAPI backend
(`backend/`) serves a static web UI (`frontend/`) on `127.0.0.1:8000`. There are six products:
Text Hub, Image Studio (with a Virtual Staging mode), Audio Studio, Video Studio
(face swap, upscale, style), Atelier (Language Teacher, Wedding, Brand Designer, Clothes
Designer), and the shared
Knowledge Base. It is the owner's personal side project, used only by them. They run on local
engines:

- **llama.cpp** serves Qwen2.5-VL-7B (chat and vision);
- **ComfyUI** runs FLUX.1-dev, the face swap and the upscalers;
- **faster-whisper**, **bge-m3**, XTTS, ACE-Step and others run in-process or as
  subprocesses.

The **Model Manager** keeps only one product's models in VRAM at a time. Sessions are ephemeral:
nothing is remembered across restarts, except the LoRAs you train or upload. The full design is in
`01_PROJECT_DESIGN.md` and the plan in `02_DEVELOPMENT_PLAN.md`.

## 2. Roadmap and status

There is one release on the roadmap, **1.0**: the app installed on the owner's Ubuntu PC, every check passed without a
network, and the tag `v1.0-offline-accepted` set (Task 9.4). Nothing is planned after it. "Claude" below means a Claude
Code session; "Owner" means something only the owner can do or decide.

### Phases 0 to 7: build the app — done

Every task is built and tested in mock mode (4,031 tests, 2026-12-18) and has run on the card under Linux. The last two
columns count the hardware checks in `DEFERRED_VERIFICATION.md` by the phase they belong to (retired rows left out).

| Phase | Tasks | Passed / in part on Linux | Still pending |
|---|---|---|---|
| 0 Foundation | 0.1 skeleton and settings · 0.2 app and dashboard · 0.3 meters and Release VRAM · 0.4 Model Manager · 0.5 load on demand, unload when idle · 0.6 language model on llama.cpp · 0.7 streaming · 0.8 sessions and their wipe · 0.9 Knowledge Base store · 0.10 its ingestion · 0.11 its page · 0.12 offline packaging · 0.13 optional visual packs · 0.14 offline verification | 27 / 2 | 2: the app installed on the owner's PC (DV-030), no network |
| 1 Text Hub | 1.1 page · 1.2 chatbot with personas · 1.3 Knowledge Base grounding · 1.4 translation · 1.5 essays · 1.6 novels · 1.7 offline verification | 24 / 1, and **2 failed** (DV-060, DV-064: novels) | 1: no network |
| 2 Image Studio | 2.1 ComfyUI driver · 2.2 page · 2.3 generate · 2.4 edit · 2.5 sketch and style · 2.6 try-on · 2.7 train a LoRA · 2.8 use a LoRA · 2.9 face swap · 2.10 offline verification | 50 / 3 | 1: no network |
| 3 Virtual Staging | 3.1 structure maps · 3.2 furnish, restyle, exterior · 3.3 Place My Furniture · 3.4 extra angles and pan-and-zoom clip · 3.5 touch-up and upscale · ~~3.6 disclosure export~~ (out of scope) · 3.7 offline verification | 29 / 5 | 1: no network |
| ~~4 Image-to-3D, heart rate~~ | both removed by the owner (2026-12-08, 2026-12-12) | – | – |
| 5 Audio Studio | 5.1 page · 5.2 speech and voice cloning · 5.3 transcription · ~~5.4 voice conversion~~ (removed) · 5.5 music · 5.6 offline verification | 18 / 3 | 2: a real microphone, other browsers |
| 6 Atelier | 6.1 page · 6.2 Language Teacher · 6.5 Wedding · Brand Designer and Clothes Designer (added 2026-12-08) · 6.8 offline verification · ~~6.3, 6.4, 6.6, 6.7~~ (removed) | 11 / 1 | 1: no network |
| 7 Video Studio | ~~7.1 video generation~~ (removed) · 7.2 face swap · 7.3 upscale · 7.4 style · 7.5 offline verification | 11 / 2 | 0 |
| Later scope and fixes | the scope update of 2026-12-08 (DV-276 to DV-289) and the fixes since (DV-290 on) | 112 / 6 | 1: the size audit on the owner's PC (DV-438) |

In all: 396 rows; 282 pass (31 of them with a known limit the owner accepted), 23 partly pass, 2 failed (accepted as known limits), 9 pending, 9 not in 1.0, 71 retired. A pass on Linux is final.

### Phase 8: bring-up on real hardware — done on machine 3, except the runs without a network

The plan was written for a Windows PC; since 2026-12-17 the target is Linux.

| Task | What | Status | Who | Waits for |
|---|---|---|---|---|
| 8.1 | Install everything, download all models | done on machine 3 (§4). **Next: the owner's Ubuntu PC** | Claude; the owner provides the PC and the Hugging Face login | the PC: its card, driver, RAM and free disk have to be checked first |
| 8.2 | Switch each engine from mock to real, one at a time | done, but for the optional packs, which are not in 1.0 (§3) | Claude | – |
| 8.3 | Run every ComfyUI recipe for real and repair it | done: all but `tryon_mask.json`, dropped (KI-049) | Claude | – |
| 8.4 | Keep everything under 16 GB; try every fallback | done: the highest peak is 15.95 GB, and the fallbacks to smaller models have been forced. Every job measured on its own (2026-12-18): `docs/VRAM_MEASURED.md`; the highest job 15.94 GB, RAM at most 20.7 GB; the model estimates are more than 1 GB low for some jobs (KI-350, cosmetic) | Claude | nothing |
| 8.5 | The checklists `VERIFY_PHASE0` to `7` without a network; go through the 77 partly passed rows (pass, accept or fix); make real mode the default | the scripts pass with the network connected, and the runs sent nothing out. **The 77 partly passed rows (2026-12-18):** 28 settled without a new run, each citing the later check or the owner's answer that covers it; 18 accepted as known limits of 1.0 (CU, CW); the 12 that need a card have their steps in their rows (CV); 18 wait for the owner's PC (10 with the cable out, 8 with the owner), and DV-138 for the final machine (F). The rest isn't started | Claude; the owner for eyes and ears, and for the cable | the hardware session for the 12 card rows; 8.1 on the PC for the rest |

### Phase 9: final acceptance — not started

| Task | What | Status | Who | Waits for |
|---|---|---|---|---|
| 9.1 | One acceptance run over all products: `scripts/acceptance.py` and `docs/ACCEPTANCE.md` | built (2026-12-18); the whole run passes in mock mode in about a minute; on machine 3's card it passes (DV-436, 1 h 44 min). Its memory step now fails on an out-of-memory error and only warns near the card's total (KI-351, KI-401; on the card DV-437 passes) | Claude; the hardware session for DV-436 | nothing |
| 9.2 | Size audit and pruning: `scripts/size_audit.py`, `docs/SIZE_REPORT.md` | report built (2026-12-18), nothing deleted: machine 3's install is 132.4 GB. The lean core is 65.5 GB against 40–55 (§4 of the report brings it to 50.0); the full suite is 154.0 GB against 150–200. From §4 the owner chose C and E (CS): bge-m3's ONNX copy is no longer downloaded (KI-300, fixed 2026-12-18), and the install guide deletes the login after the downloads; the lean core stays at about 63 GB (accepted). DV-438 on the owner's PC | Claude | the owner's PC (DV-438) |
| 9.3 | The handover docs: `TROUBLESHOOTING.md`, `LICENSES.md`, `export_product.py`. No encrypted bundle (the owner's answer CC): the PC gets the code from GitHub | written and built (2026-12-18): `TROUBLESHOOTING.md`, `LICENSES.md`, `scripts/export_product.py` (one product as a plain zip with a `MANIFEST.md` of its routes, shared modules, models, licences and engines; Virtual Staging's checked by `tests/test_export_product.py`), and the product READMEs checked against the code (each now names the models it loads) | Claude | nothing |
| 9.4 | Sign-off: fresh start, no network, everything once more, then the tag | not started | Owner | 8.5, 9.1 to 9.3 |

The owner's open questions are in `OWNER_DECISIONS.md`: CZ (KI-352, German speech: more takes from 2× too long), EA (KI-354, a long or tall piece lost in Place My Furniture's blend) and EB (KI-353, words that name pieces for six restyle presets), from the card rows of 2026-12-18, asked 2026-12-18; and F, which waits for the final machine. The coordinator's questions go on at EA, since DA to DZ are the owner's PC session's. Answered on 2026-12-18, after the size report: CS (only bge-m3's ONNX copy and the login go), CT (the login deleted on machine 3; the owner revokes the token), CU (16 partly passed rows and DV-109 accepted as known limits), CV (the card rows run on machine 3), CW (KI-271's rest accepted; DV-432 leaves the card batch); after the first card batch, CX (KI-352, German speech: fix it and check it on machine 3) and CY (KI-107 accepted as a known limit; DV-090 passes with it). Answered on 2026-12-18, after the handover documents: CP (a recovered out-of-memory is a warning; built), CQ (no licence file), CR (the rest of 9.3, built; next 9.2, then the partly passed rows). Answered on 2026-12-18: CK (long
taglines on two lines, KI-400), CL (the acceptance suite next, then the handover documents), CM (machine 3 stays until the suite has
run on its card and the archives are on the owner's PC), CN (the suite's memory check: an out-of-memory error fails, a near-full card
only warns; KI-351; built), CO (machine 3 stays until that fix has had a short run on its card).

### What works, product by product (on the card, Linux)

| Product | Works | Weak or open |
|---|---|---|
| Text Hub | chat, attached files, essays, translation, image questions, Knowledge Base answers with sources; novels up to about 25 chapters as drafts | novels repeat events (KI-239), plans of long books repeat themselves (KI-237); some stray Chinese characters (KI-210) |
| Image Studio | every mode, highest peak 15.81 GB | a thin edge around a person on a new background (KI-232); sketches with MistoLine look like illustrations (DV-090) |
| Virtual Staging | furnish, restyle, place a piece, extra angles, pan-and-zoom clip, look-around tour; lawn and sky choices stay hidden (KI-109) | furniture can be see-through (KI-262; rarer at depth 0.65 since 2026-12-18, the page says what helps), the floor line can move (KI-266), a kitchen's fitted units are drawn anew unless brushed with "Keep this" (since 2026-12-18, KI-270), the tour's invented half (KI-229), a dark edge now and then and 9 to 14 minutes for the first set of extra angles, under 5 for the next of the same picture (KI-258, KI-263) |
| Audio Studio | seven languages, voice clones, transcription, songs, repaint, extend, retake, mix | a few transcriptions lose their last seconds (KI-236) |
| Video Studio | face swap on the GPU, upscale with Enhance, six filter looks, the Anime look | Anime is weak on close-ups (DV-305); a clip filmed with a real phone hasn't been tried (DV-283) |
| Language Teacher | courses in seven languages, flashcards, speaking practice | wrong facts (KI-220; the page says so); Japanese kanji against kana counts as a miss (KI-067) |
| Wedding | checklist, timeline, budget, invitations, photos, music | a budget can leave things out (the page names them, KI-265; a line can be added since 2026-12-18, KI-219); without a number of guests it plans for 100; lines per guest or per table, and more than one of anything else, ask (KI-271, DV-434); a per-table piece the model counts once doesn't |
| Brand Designer | concept, logo marks, brand kit | an invented name in a mark (KI-269); dark parts of a mark sink into a dark product photo (KI-215) |
| Clothes Designer | design, try-on in layers; shoes stay under trousers and dresses, long coats and tunics are long | a "maxi" dress draws the shoes anew, and so can boots under a dress (KI-257); "mini" and "maxi" come out much like "midi" (KI-275; the page says so) |

**Open issues:** 28 (2 high, 9 medium, 17 low) in `KNOWN_ISSUES.md`. High: KI-220, KI-239. Medium: KI-229, KI-232, KI-236,
KI-237, KI-258, KI-262, KI-266, KI-352, KI-354. Low: KI-045, KI-067, KI-100, KI-116, KI-161, KI-180, KI-202, KI-205, KI-210, KI-216,
KI-263, KI-264, KI-269, KI-271, KI-275, KI-350, KI-353.

## 3. Engine (component) status

Switch engines with `OFFLINE_AI_COMPONENT_MODES=name=real,...` or set everything at once with
`OFFLINE_AI_EXECUTION_MODE=real` (`docs/INSTALL_LINUX.md` §2). Names are the keys of
`COMPONENT_MODE` in `backend/config.py`. The evidence for each is in `BRINGUP_LOG.md`.

| Component | Engine | Real on Linux? | VRAM | Worth knowing |
|---|---|---|---|---|
| `vlm` | llama.cpp `llama-server` + Qwen2.5-VL-7B Q4_K_M + mmproj | ✅ | 7.2 to 7.5 GB | chat, vision and every text feature; context 16,384 tokens |
| `embeddings` | bge-m3 | ✅ | none (CPU) | a document is used from a score of 0.45 (KI-188) |
| `whisper` | faster-whisper large-v3 | ✅ | 3.5 to 3.8 GB | seven languages, 3 % word errors over ten minutes |
| `comfy` | ComfyUI 0.47.0 (one local patch, KI-159) + 9 node packs (x-flux patched, KI-088) | ✅ | up to 15.95 GB | every recipe but `tryon_mask.json`; Q5_K_S falls back to Q4_K_M when memory runs out; a stuck queue fails its job after 120 s and the app restarts its own ComfyUI (KI-160); reports to Microsoft are switched off (KI-191) |
| `structure` | controlnet_aux preprocessors in ComfyUI | ✅ | 2.3 GB | stays mock even with `comfy=real`: add `structure=real` (KI-108) |
| `tryon_mask` | ComfyUI recipe `tryon_mask.json` | ➖ won't fix (KI-049) | – | the Try-On page offers only the painted mask; the mock's plain mask stays, also when everything else is real (KI-217) |
| `fluxgym` | FluxGym `0667073` + sd-scripts `b8d1eb0`, own venv | ✅ | 13.97 GB | a LoRA from 12 photos in 21 min; `docs/FLUXGYM_SETUP.md` |
| `tts` | XTTS-v2 (coqui-tts from idiap's `7d547ee`, in `env/`) | ✅ | 2.2 GB | Japanese needs cutlet and its dictionary (`INSTALL_LINUX.md` §5a); the optional Higgs Audio v2 isn't installed |
| `music` | ACE-Step v1 3.5B (`2571b81`, in `env/`) | ✅ | 8.1 GB, 10.4 GB for a second | a 30 s song in 27 s |
| `siglip`, `colqwen` | optional Knowledge Base picture packs (off) | not tried | – | not in 1.0 (the owner's answer CA) |

Video Studio has no component of its own: its face swap and upscale run through `comfy`, and Style's filter looks and the
staging pan-and-zoom clip are plain image code on the CPU, the same in mock and real mode.

## 4. The bring-up machines

| Machine | GPU / driver | RAM limit | Disk | Status |
|---|---|---|---|---|
| **Machine 3** (Kasm container) | RTX 2000 Ada 16 GB, 595.112.13 / CUDA 13.2; Ubuntu 20.04 | 31.0 GB (cgroup v1) | 219 GB local disk, repo at `~/Documents/OfflineAI`; 87 GB free after the clean-up of 2026-12-17 | **current**, since 2026-12-15. Everything is installed, every model but the optional packs is there |
| Machine 2 (Kasm container) | the same card, 595.112.07 | 31.0 GB | 251 GB local | gone (2026-12-11 to 2026-12-13), and its `~/bringup_inputs/` with it |
| RunPod pod | the same card | 29.5 GB | a slow network volume | no longer used; every Linux result up to 2026-12-11. Its oddities are in `BRINGUP_LOG.md` |
| **The final machine** (Linux) | a 16 GB NVIDIA card with a driver for CUDA 13.2; 64 GB RAM planned | – | about 145 GB needed | **the owner's own Ubuntu PC** (2026-12-17). Not looked at yet; the install is the next step (§4a, `INSTALL_LINUX.md`) |

Machine 3 is a container on a rented machine (RunPod): when it goes, everything on it goes, and its network can't be cut
from inside. The container caps the RAM at 31 GB although `free` shows 251 GB. The three Linux machines have the same card, so their
peaks compare directly. **Never expose port 8000:** there is no login. Use an SSH tunnel.

Where things are on disk (all gitignored):

| Path | What |
|---|---|
| `env/` | app venv (Python 3.12), with coqui-tts and ACE-Step |
| `engines/llama_cpp/llama-server`, `engines/llama_cpp/lib/` | llama.cpp build 13063 + bundled CUDA runtime |
| `engines/comfyui/ComfyUI/`, `engines/comfyui/venv/` | ComfyUI checkout + its venv (torch 2.15.0+cu132) |
| `engines/comfyui/ComfyUI/models/` | ComfyUI model files (`scripts/download_comfy_models.py --list`) |
| `engines/comfyui/ComfyUI/custom_nodes/comfyui_controlnet_aux/ckpts/` | the preprocessor checkpoints (1.8 GiB) |
| `engines/fluxgym/` | FluxGym with its own venv, and its T5-XXL fp16 (9.2 GiB) |
| `models_gguf/` | Qwen2.5-VL GGUF + mmproj |
| `hf_home/` | Hugging Face cache (38 GiB): bge-m3, faster-whisper, XTTS, ACE-Step, Higgs, SigLIP, ColQwen and its base; the login token |
| `backend/products/image_studio/loras/` | the app's LoRA store: `interior_style` plus any uploaded or trained LoRA. It survives restarts |
| `training_runs/`, `session_tmp/` | runtime only; session files are wiped when the server starts and stops (KI-149) |

Outside the repo, `~/bringup_inputs/` holds the test inputs (`staging/inputs/`, `audio/`, `video/`, `people/`), the check
scripts that ledger rows name (`dv_checks/tools/`), and the pictures, texts and sounds of each check (`dv_checks/run_*`).
Copy it when you leave the machine: machine 2's was lost.

## 4a. Moving to another machine (next: from machine 3 to the owner's Ubuntu PC)

*Used for machine 3 on 2026-12-15, which downloaded every model rather than copying. On the owner's PC, do the same: step 1 first,
and stop there if something doesn't fit. Set this repository's `user.email` to GitHub's no-reply address there too
(`OWNER_DECISIONS.md`, 2026-12-17).*

GitHub holds all the code and docs; `main` is the only branch. Everything else is per machine: rebuilt
from the docs, or copied from machine 3. The owner's rules apply throughout (`OWNER_DECISIONS.md` "How to
work"): ask before installing packages and before any download or copy over ~40 GB; one GPU job at a
time; pictures of people stay synthetic and outside the repo; never commit the HF token.

1. **Survey** (nothing installed yet): `nvidia-smi` (driver; `CUDA Version` must read 13.2 or higher,
   or use the cu128 torch route in `INSTALL_LINUX.md` §0), `. /etc/os-release; echo $VERSION_ID`, RAM
   and any cgroup cap (`free -g`; `cat /sys/fs/cgroup/memory.max` or
   `/sys/fs/cgroup/memory/memory.limit_in_bytes`), `df -h` (~145 GB free without the optional packs, which are not in 1.0; ~110 GB is
   enough through Stage 2). Record it in §4 and in a dated `BRINGUP_LOG.md` entry.
2. **Clone and install** with `docs/INSTALL_LINUX.md` §0–§5, in order: the apt packages (on Ubuntu
   24.04 also `python3.12-venv`), uv, `env/` with pytest, llama.cpp at commit `8387d233a` (§3a; it needs
   the CUDA 12.8 packages, and its bundled `libcublas.so.12` is also what faster-whisper loads), then
   `scripts/setup_comfyui_linux.sh` (ComfyUI 0.47.0 and the nine packs at the tested commits). Don't copy
   `env/`, `engines/comfyui/venv/` or `engines/llama_cpp/` from machine 3: its venvs point at its uv Python
   (`~/.local/share/uv/python/…`) and its `llama-server` at its `/usr/local/cuda-12.8`.
3. **Models, ~110 GB without the optional packs: download or copy.**
   - *Download:* log in to Hugging Face first (`HF_HOME=$PWD/hf_home env/bin/hf auth login`, then
     `chmod 600 hf_home/token`; `hf_home/` is gitignored; the account's licence acceptances carry over).
     Then `download_all.py --phase 1`, the ComfyUI groups (`INSTALL_LINUX.md` §4b) and
     `download_all.py --phase 7` (no `--packs`).
   - *Copy from machine 3,* only after `setup_comfyui_linux.sh` has run (its `git clone` refuses a
     non-empty `engines/comfyui/ComfyUI/`). Use `rsync -a`, not `-L`: `hf_home/hub/` keeps its files
     behind relative symlinks, and `-L` would store each file up to three times. Copy `models_gguf/`
     (5.7 GiB), `hf_home/hub/` (17), `engines/comfyui/ComfyUI/models/` (64),
     `engines/comfyui/ComfyUI/custom_nodes/comfyui_controlnet_aux/ckpts/` (1.8), `engines/fluxgym/models/`
     (9.2) and `backend/products/image_studio/loras/interior_style.{safetensors,json}` (the app's own LoRA). Leave behind ComfyUI's `input/` and `output/`, `training_runs/` and
     `session_tmp/`. Machine 3 has no `model_store.local`; write one
     only if the project disk is short of room (`INSTALL_LINUX.md` §3b).
   - *Check either way:* `download_comfy_models.py --check` (all 34 entries OK, exit 0) and
     `download_all.py --phase 7 --check-only` (all PASS, 2 SKIP for the two FLUX placeholders;
     without `--phase` it checks only the Phase 1 set).
4. **Bring-up inputs** (not in git, in `~/bringup_inputs/`). **Copy them off before a machine goes away:** machine 2's
   (446 MB: the photos, people, masks, harnesses and the owner's sheets) were lost with it on 2026-12-15, and the
   prompts behind them were never written down. Machine 3 made a new staging set with
   `scripts/bringup/make_inputs.sh` (the prompts and seed 20261210 are in the script, so it makes the same set on
   any machine with the same models). On a new machine, unpack machine 3's five archive parts (§6 item 2), or run
   `make_inputs.sh` again (about 3 min a photo). It also makes the face-swap source face (`faceswap_source`,
   synthetic, into `~/bringup_inputs/people/`). The video clips come from `scripts/bringup/fetch_video_inputs.sh`
   (two CC BY-SA 4.0 Wikimedia Commons clips, cut to the face-swap and upscale limits, into
   `~/bringup_inputs/video/` with `CREDITS.txt`; real footage for video targets only, the owner's exception of
   2026-12-15 in `OWNER_DECISIONS.md` "How to work"; it needs the network). The try-on set (made people,
   garments, painted masks) hasn't been made again yet; make it when §6 next needs it, and add it to the script.
5. **Check the install**, in this order (the expected results are machine 2's; machine 3's, on the new photos, are in
   `BRINGUP_LOG.md` 2026-12-15 and its §4 row):
   - `env/bin/python scripts/verify_offline_install.py --require-models --phase 1` → "VERIFY: PASS";
   - the test suite (§5) → all pass (4,004 on 2026-12-17);
   - `scripts/check_workflows.py -q` against a ComfyUI started by hand (`INSTALL_LINUX.md` §4a, which
     also shows how to stop it) → "36/37 workflows pass against 1602 node types" (39/40 before Wan's four recipes went); only
     `tryon_mask.json` fails (KI-049). ComfyUI's log should show the nine packs importing with no failure;
   - `OFFLINE_AI_COMPONENT_MODES=comfy=real env/bin/python scripts/test_comfy_driver.py` → "OK: ComfyUI
     driver round-trip complete." (35 s);
   - `OFFLINE_AI_COMPONENT_MODES=comfy=real env/bin/python scripts/test_generate.py t2i` (179 s, peak
     11.94 GB);
   - the reference furnish: `OFFLINE_AI_COMPONENT_MODES=comfy=real,structure=real,vlm=real env/bin/python
     scripts/test_staging.py furnish --image ~/bringup_inputs/staging/inputs/empty_room.png --style modern
     --room living_room --seed 20261210 --timeout 3600 --out <dir>` (230 s, peak 10.90 GB; machine 2's
     matched the pod's within 0.5/255, so compare yours with machine 2's in `BRINGUP_LOG.md` 2026-12-11).
   Before each GPU step: the card idle (`nvidia-smi` ~2 MiB) and ports 8000, 8188 and 8080 free.
6. **Then the work in §6**, item 2 onwards.
7. **Record the machine** in a dated `BRINGUP_LOG.md` entry and in §4: GPU and VRAM, driver / CUDA,
   RAM (and any cgroup cap), Ubuntu release, disk. The peaks, timings and OOM holds in §6 and the ledger
   were measured on an RTX 2000 Ada 16 GB with a ~29 GB RAM cap. On different hardware, re-measure before
   comparing. If the card has more than 16 GB, compare every peak against the design's 16 GB ceiling: the
   card no longer enforces it. Name the machine in each new ledger note ("machine 3").
8. **Pod-only advice** in §4 ("The pod, for the record") and in older `BRINGUP_LOG.md` entries (the
   container-disk model store, `localize_comfyui_venv.sh`, copying the tree to `/tmp` for the tests, the
   `/workspace/.uv-python` route) doesn't apply on a local disk.

## 5. How to resume

**Run the app** with every engine that works on this machine:

```bash
cd OfflineAI          # ~/Documents/OfflineAI on machine 3
OFFLINE_AI_COMPONENT_MODES=vlm=real,embeddings=real,whisper=real,comfy=real,structure=real,tts=real,music=real,fluxgym=real ./start_offline_ai.sh
# then from your PC: ssh -L 8000:127.0.0.1:8000 <machine>   and open http://127.0.0.1:8000
```

Without `OFFLINE_AI_COMPONENT_MODES` everything is mock and needs no GPU. **While changing code**, add `--dev`: saving a
`.py` file under `backend/` restarts the backend by itself (~13 s here, KI-100), and open pages reload. ComfyUI keeps
running across those restarts. Stop with Ctrl+C. Details and limits: `docs/INSTALL_LINUX.md` §6.

**Adding a package to `env/`** (owner's OK first): `env/` has no pip; use uv:
`uv pip install --python env/bin/python <package>`.

**Run the tests** from the repo root (`pytest` must be in `env/`, `INSTALL_LINUX.md` §1). The suite runs in mock mode and in
its own temporary folders. Hide the card and move the port, so that no test sees a running job or a running ComfyUI:

```bash
CUDA_VISIBLE_DEVICES="" OFFLINE_AI_COMFY_PORT=18188 env/bin/python -m pytest -q
```

Expected: everything passes, in 8 to 15 minutes (`pytest-timeout` is not installed: don't pass `--timeout`). The
verify and demo scripts can't run beside the app. Last full run (2026-12-18, the branch `bugfix-ki352`): **4,106 passed, 4 skipped,
none failed**. P0-13 reads the real card and can fail while another job uses it.

**How the work is shared:** one session uses the card, works in the main folder and changes no app code; another fixes bugs
in a worktree (`~/Documents/OfflineAI-bugfix`) in mock mode on other ports. Both push to `main`, and remove the worktree
after. New issues get the next free KI number, new checks the next free DV number.

**For every check on the card:** one GPU job at a time; measure with `scripts/bringup/measure.sh`; change the ledger row, name
the machine; write a dated `BRINGUP_LOG.md` entry; correct this page.

**Bring-up scripts** (Linux):

| Script | What |
|---|---|
| `scripts/build_llama_cpp_linux.sh` | build `llama-server` with CUDA |
| `scripts/download_all.py --phase 1` | VLM, bge-m3 and whisper models |
| `scripts/setup_comfyui_linux.sh` | ComfyUI + venv + the 9 node packs, at the tested commits (`LATEST=1` for upstream) |
| `scripts/download_comfy_models.py --list` | every ComfyUI model file: status, and download by `--group` / `--only` |
| `scripts/check_workflows.py` | validate all recipes against the running ComfyUI (no execution; starting one by hand: `INSTALL_LINUX.md` §4a) |
| `scripts/localize_comfyui_venv.sh` | copy ComfyUI's venv to local disk for fast starts (slow network storage only) |
| `scripts/patches/` | local fixes for upstream node packs and (`core/`, KI-159) ComfyUI itself, applied by `setup_comfyui_linux.sh` |
| `scripts/test_comfy_driver.py`, `test_generate.py`, `test_edit.py`, `test_sketch_style.py`, `test_tryon.py`, `test_subject_infer.py`, `test_faceswap.py` | per-feature smoke matrices (set `OFFLINE_AI_COMPONENT_MODES=comfy=real`; options in `scripts/README.md`). There are none yet for Audio Studio, Video Studio or Atelier |
| `scripts/verify_phase0.py` … `verify_phase7.py` | the per-phase API checks, in-process. Phases 1, 2, 3, 5, 6 and 7 take `--timeout S` and `--out DIR`, most take real inputs, and they run in real mode with `OFFLINE_AI_COMPONENT_MODES` (KI-148; options in `scripts/README.md`); all seven have passed on the card (Linux) |
| `scripts/test_staging.py` | Virtual Staging (furnish / restyle / exterior / place / multiview) through the real endpoints; needs `OFFLINE_AI_COMPONENT_MODES=comfy=real,structure=real,vlm=real` (KI-108; the VLM for furnish/restyle); `--expect-q4km` asserts the OOM fallback |

## 6. Next tasks, in order

1. **The owner's answers of 2026-12-18: all five card checks done** (2026-12-18). Furnish at `depth` 0.65 (DV-430) passes: each
   picture is what DV-420 found at slider 0.6, 1 of 12 clearly broken. The business card (DV-431) passes: 300 dpi, 3.5 × 2 inches, a
   tile only where it helps; the printer is left (DV-286). Budgets: DV-432 partly, its follow-up DV-434 passes (table pieces in
   pieces ask now). The "Keep this" brush (DV-433) passes: the brushed kitchen units and the radiator stay the photo, the furniture
   beside them joins without a seam, Restyle sends no brush.
2. **`docs/VRAM_MEASURED.md` is written** (the rest of 8.4, 2026-12-18): every job from an empty card, the highest 15.94 GB (the
   Brand Designer's logos, a Clothes Designer design), RAM at most 20.7 GB; KI-350 lists the model estimates more than 1 GB off.
   **Copy of `~/bringup_inputs`:** archives for the owner to download through the browser desktop, in `~/Desktop/Downloads/`, each
   with a `.sha256` beside it (question CJ): `bringup_inputs_2026-12-18.tar` (1.9 GB, everything up to 00:26) and
   `bringup_inputs_2026-12-18_part2.tar` (100 MB, the 408 files new or changed since) and, after the acceptance run,
   `bringup_inputs_2026-12-18_part3.tar` (47 MB: the 99 files new since part 2, and the run's report, logs and outputs as
   `acceptance_runs/2026-12-18_032307/`) and `bringup_inputs_2026-12-18_part4.tar` (110 KB: DV-437's 6 files and its run,
   `acceptance_runs/2026-12-18_062356/`) and `bringup_inputs_2026-12-18_part5.tar` (218 MB: the 762 files new since part 4, the
   card rows of CV and DV-439, `run_g24_audio` to `run_g27_german_b`, and `training_runs/`, the 39 small files of the
   LoRA trainings, which no part had before). Unpack all five into `~` on the PC in that order, check each against its `.sha256` (`sha256sum -c`; part 1's names the file by its machine-3 path, so compare its number with
   `sha256sum bringup_inputs_2026-12-18.tar` by hand), then move
   `acceptance_runs/` and `training_runs/` into the repository folder. The suite has run on machine 3's card (DV-436); the fix of KI-351 and KI-401 has passed its short run there
   (DV-437, the tour and phase 6, CO). Machine 3 has run the 12 partly passed rows that need a card (CV, CW) and DV-439 (2026-12-18);
   it goes away on 2026-12-18 at the owner's word, once the five archive parts are on the owner's PC (CM, CO); everything
   else on it is in git or downloads again (the models, ~118 GB with the caches; the CJK font and the `interior_style` LoRA come with
   `scripts/download_all.py`). Every branch is merged and pushed; nothing was left uncommitted. Its Hugging Face login is deleted (CT);
   the owner revokes the token on huggingface.co.
3. **Being built now (the owner's answers CK and CL, 2026-12-18):** long taglines on two lines (KI-400; built, and on the card DV-435 passes), then the acceptance suite
   (9.1; built: `scripts/acceptance.py`, `docs/ACCEPTANCE.md`; on machine 3's card it passes, DV-436, 2026-12-18: 1 h 44 min, every step
   as in its last real run), then KI-401 and KI-351 (built: an out-of-memory error in a step's logs fails it when the step's checks fail and is a warning when they pass (CP), the card is counted in MiB ÷ 1,000, a near-full card only warns, and `--idle-card-gb` allows for a desktop on the card; on the card DV-437 passes), then `docs/TROUBLESHOOTING.md` and `docs/LICENSES.md` (part of 9.3; written 2026-12-18). **Next, in this order (the owner's answers CP and CR, 2026-12-18):**
   CP's follow-up (`scripts/acceptance.py`: an out-of-memory line in a step whose own checks pass is a warning, not a failure; `docs/ACCEPTANCE.md`,
   `docs/TROUBLESHOOTING.md` row 70; built 2026-12-18), then the rest of 9.3 (`scripts/export_product.py`, the product READMEs checked against the code; built 2026-12-18), then the
   size audit (9.2; built 2026-12-18 as a report, `docs/SIZE_REPORT.md`: nothing deleted; the owner chose C and E, CS), then the 77 partly passed
   rows (part of 8.5), as planned on 2026-12-18 (CU, CV, CW): the steps of the 12 card rows (DV-002, 085,
   090, 116, 133, 134, 139, 141, 147, 214, 362, 420) are in their rows ("What is left", written 2026-12-18); run on machine 3 on 2026-12-18: 9 pass (DV-002, 085, 090 with a known limit, 116, 133, 139, 147, 214,
   420), 3 partly (DV-134: KI-353, six restyle presets name no pieces; DV-141: KI-354, a long or tall piece lost in the blend;
   DV-362: KI-352); DV-439 partly (KI-352: 1 German clip in 45 with words nobody wrote, against 10 in 60 before). Done 2026-12-18 by the bug-fix session: 28 rows settled on paper (each citing the check or answer that covers it), and the 17 rows of CU
   and DV-432 (CW) marked as accepted (the ledger now: 273 pass, 31 partly). KI-300's fix is made too (CS: no ONNX download; the INSTALL guide deletes the login after the downloads; DV-438 on the owner's PC). Left for the
   owner's PC: 10 rows in one acceptance run without a network (DV-036, 067, 076, 124, 127, 131, 159, 209, 274, 275) and 8 with the
   owner (DV-039, 188, 204, 215, 281, 282, 283, 286); DV-138 waits with F. Also open from machine 3's last card rows, asked
   2026-12-18 and not answered before it went: CZ (KI-352, DV-439), EA (KI-354, DV-141) and EB (KI-353, DV-134). With option (a) the
   bug-fix session builds each in mock mode and the card check runs on the owner's PC (about 10, 15 and 20 min).
4. **The rest of Phase 8** (`docs/INSTALL_LINUX.md`, `dev_phases/PHASE_8_HARDWARE_BRINGUP.md`): the install on the owner's PC
   (§4a), then the checks without a network. 8 rows have never run:

   | What they need | Rows |
   |---|---|
   | No network | DV-037, DV-068, DV-125, DV-162, DV-249 |
   | The app installed on the owner's PC, then no network | DV-030 |
   | A microphone, and other browsers | DV-179, DV-180 |
   | A printer (the rest of a partly passed row, after KI-273) | DV-286 |

5. **Final acceptance** (Phase 9, `dev_phases/PHASE_9_FINAL_ACCEPTANCE.md`), then the tag `v1.0-offline-accepted`.

Not planned, by the owner's word or because nothing better is known: KI-045, KI-067, KI-100, KI-116 (depends on the final machine's RAM,
question F), KI-161, KI-180, KI-202, KI-205, KI-229, KI-264, KI-269.

**Practical notes for the next run** (measured on the pod and machine 2, both an RTX 2000 Ada 16 GB; on
other hardware, re-measure, §4a step 7).
Only one ComfyUI can run at a time (port 8188), so run the smoke scripts one after another.
`test_generate.py` and `test_edit.py` take `--timeout S` (default 1800 s); `test_generate.py` also
takes `--seed`, `--size`, `--image P [P ...]`, `--ip-weight W [W ...]` (a strength sweep with the
models kept loaded), `--out DIR` and `--verbose` (see `scripts/README.md`). To force a genuine CUDA
OOM, start ComfyUI with `OFFLINE_AI_COMFY_EXTRA_ARGS=--highvram`: with the default flags ComfyUI
0.47's dynamic VRAM streams weights instead of running out of memory. For the Q5_K_S jobs that is not
enough on its own (a sketch at 1536² needs only ~13.2 GB): also hold VRAM in a second process
(`torch.empty` on cuda, e.g. 3.5 GiB for that sketch) so that Q5_K_S no longer fits but Q4_K_M, 1.35
GB lighter, does (DV-094). For a staging furnish with a reference at 1024×768 the hold was **2.0 GiB**;
3.0 GiB made the Q4_K_M retry run out of memory too (DV-137). For a placement at 1024×768 it was **5.0 GiB**;
5.5 GiB hit KI-112 instead of a clean OOM (DV-145); with KI-112 fixed, the same 5.5 GiB on a `fill_band` furnish
falls back and finishes on Q4_K_M, and 7.0 GiB sinks both models (KI-110's message; 2026-12-11). For a 3-angle multi-view at 1024×768, also **5.0 GiB**
(DV-151). These holds fit the pod's 16 GB card; on any other card, size them from a run with nothing held: the
flat part of the sampling peak is the working set. Run `scripts/test_staging.py` with
`OFFLINE_AI_COMPONENT_MODES=comfy=real,structure=real,vlm=real` (KI-108; furnish and restyle call the VLM
first, ~35 s to start it, ~2 s a reply). With ComfyUI started by hand, the app uses it
(the log says "ComfyUI already answers on ... but this app did not start it") and leaves it running when the
app exits, so stop it yourself afterwards (KI-114, fixed 2026-12-10).

## 6a. The scope changes

| Date | Removed or changed by the owner | Added |
|---|---|---|
| 2026-12-08 (PR #1, merged 2026-12-09) | rPPG heart rate; Video Studio's Generate; PPT Maker, Dance Coach, Acting Coach; Wedding's Keepsakes; Storyforge's clip | a Knowledge Base switch and attached files in Chatbot and Essay Writer, two personas; Image Studio's Enhance; the look-around tour; Enhance for video; Brand Designer and Clothes Designer |
| 2026-12-12 | Image Studio's child face; Audio Studio's Convert Voice; Storyforge Studio; Image-to-3D | – |
| 2026-12-15 | Wan2.2 and all AI video generation; the automatic try-on mask (KI-049) | the pan-and-zoom clip; Style as six filter looks and an Anime look |

Rows about removed features stay in the ledgers, marked `retired`.

## 6b. Done so far

| When | What |
|---|---|
| until 2026-12-07 | Phases 0 to 7 built in mock mode |
| 2026-12-07 to 2026-12-13 | Linux bring-up on the pod and machine 2: Text Hub, Knowledge Base, Image Studio, Virtual Staging |
| 2026-12-15 | machine 3 set up; Audio Studio, Video Studio and the LoRA trainer real; session files wiped at start and stop (KI-149); Wan removed |
| 2026-12-16 to 2026-12-17 | the pending hardware checks, 13 groups, and the fixes of what they found |

The checks in short (`BRINGUP_LOG.md` 2026-12-16 and 2026-12-17, "group 1" to "group 13"):

| Group | Rows | Result |
|---|---|---|
| 1 Basics · 2 Text Hub · 3 Video Studio | 19 · 30 · 12 | 14 pass, 4 partial, 1 failed · 16, 11, 3 · 11, 1, 0 |
| 4 Audio Studio · 5 Atelier · 6 Image Studio | 17 · 16 · 7 | 12, 5, 0 · 8, 6, 2 · 2, 5, 0 |
| 7 to 13 The fixes of what the groups before had found | 27 · 13 · 8 · 8 · 6 · 7 · 5 | 18, 8, 1 · 4, 9, 0 · 3, 5, 0 · 5, 3, 0 · 2, 4, 0 · 6, 1, 0 · 3, 2, 0 |

Of the rows that failed at first, only DV-060 and DV-064 (novels) still do.

## 7. Where everything is documented

| Doc | Use it for |
|---|---|
| `README.md` (repo root) | entry point and quick start |
| `docs/PROJECT_STATUS.md` | this page: current state and next steps |
| `docs/BRINGUP_LOG.md` | dated history of real-hardware work, findings and fixes |
| `docs/KNOWN_ISSUES.md` | every known defect (KI-xxx), with severity and status |
| `docs/OWNER_DECISIONS.md` | the owner's approved decisions still to build, with their gates and steps |
| `docs/DEFERRED_VERIFICATION.md` | the ledger of checks that need real hardware (DV-xxx); 🐧 marks Linux passes |
| `docs/INSTALL_LINUX.md` | **the install guide**, stage by stage (a new machine: §0 first, and §4a of this page) |
| `docs/MODEL_SOURCES.md` | every model file: source repo, folder, size, license |
| `docs/COMFYUI_CUSTOM_NODES.md` | ComfyUI node packs and model layout |
| `docs/VERIFY_PHASE0..7.md` | per-phase acceptance checklists |
| `dev_phases/` | the task-by-task build plan, one file per phase |
| `01_PROJECT_DESIGN.md`, `02_DEVELOPMENT_PLAN.md` | design and roadmap |

## 8. Licensing reminder

FLUX.1-dev and everything built on it (fp8/GGUF conversions, Fill, the ControlNets, the
IP-Adapter) is under the **FLUX.1-dev Non-Commercial license**. InSwapper/`buffalo_l` are research-only;
Depth-Anything-V2-Large, the OpenPose weights, `parsing_parsenet.pth` and the CatVTON-Flux LoRA are non-commercial too,
and so is XTTS-v2 (CPML); the interior style LoRA states no license at all. Fine for a personal install; not for a commercial
product. Details: `docs/MODEL_SOURCES.md`.
