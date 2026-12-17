# FluxGym setup — Custom-Subject LoRA training (Task 2.7)

How the offline bundle installs and configures **FluxGym**
(`cocktailpeanut/fluxgym`), how `backend/products/image_studio/subject_train.py`
drives it headless in its **16GB low-VRAM profile** against the **fp8** base,
and the documented **alternate path**: train on the dev machine and import the
LoRA.

> Reference: `01_PROJECT_DESIGN.md` §4.2 "Custom Subject" + §4.2b row
> "Custom Subject — training" (Flux.1-dev **fp8 required — GGUF cannot
> train**); `02_DEVELOPMENT_PLAN.md` research note "LoRA training" + risk row
> "Flux LoRA training (GGUF can't train)". Installed and run
> for real on Linux (machine 3, 2026-12-15; ledger rows DV-103…DV-111 and DV-297).
> **The commands that work are in `docs/INSTALL_LINUX.md` §5c.** §2 below was written for Windows, which was dropped on
> 2026-12-17: its commands and its install from a wheelhouse have never been run.

---

## 1. What FluxGym is (and how we drive it)

FluxGym is a thin Gradio UI over **kohya-ss/sd-scripts** (the `sd3` branch's
`flux_train_network.py`) with proven 12/16/20GB VRAM profiles. The UI's only
real output is a generated `train.bat`/`train.sh` that runs
`accelerate launch sd-scripts/flux_train_network.py <flags>`.

**We never start the Gradio UI in production.** `subject_train.py` generates
the same invocation the UI would generate for the **16GB profile** and runs it
directly as a subprocess (FluxGym's own venv), parsing kohya's stdout
(`epoch N/M`, `steps: …| cur/total [.., avr_loss=X]`) into the pollable job.
The exact command used for any run is written to
`training_runs/<job-id>/train_command.txt` for debugging/manual re-runs.

## 2. Offline bundle install (written for Windows, never run)

All paths are the defaults from `backend/config.py` §15f — every one is
env-overridable (`OFFLINE_AI_FLUXGYM_*`) so nothing below requires a code
edit.

### 2.1 Get the two checkouts (on the dev machine, with internet)

```bat
cd engines
git clone https://github.com/cocktailpeanut/fluxgym
cd fluxgym
git clone -b sd3 https://github.com/kohya-ss/sd-scripts
```

If `scripts/download_all.py` already put `t5xxl_fp16.safetensors` in `engines/fluxgym/models/clip/`
(§2.3), `git clone` refuses the non-empty folder: clone into it in place with `git init`,
`git remote add origin <url>`, `git fetch --depth 1 origin <commit>`, `git checkout FETCH_HEAD`.

Pin both (record the exact commits in the bundle manifest) — FluxGym's
README pairs its requirements with the sd-scripts `sd3` branch. Verified on
Linux (machine 3, 2026-12-15): fluxgym `0667073462fc226f2bf09c7d20b9eb99401de188`
and sd-scripts `b8d1eb067eba32bb105984678b97f05b11452940`. The Linux commands are
in `docs/INSTALL_LINUX.md` §5c.

### 2.2 Build FluxGym's own venv (dev machine, then ship the wheelhouse)

FluxGym pins its own torch/transformers — do NOT reuse the app's `env/`.
Following the offline "venv + wheelhouse" pattern (`01_PROJECT_DESIGN.md`):

```bat
cd engines\fluxgym
python -m venv env
:: sd-scripts' list ends with "-e .", so pip must run inside that folder
cd sd-scripts
..\env\Scripts\pip wheel -r requirements.txt -w ..\..\..\wheelhouse\fluxgym
cd ..
env\Scripts\pip wheel -r requirements.txt -w ..\..\wheelhouse\fluxgym
:: torch with CUDA: 2.6.0 (cu124), the build sd-scripts documents
env\Scripts\pip download torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124 -d ..\..\wheelhouse\fluxgym
```

`pip wheel`, not `pip download`: five packages (controlnet-aux, lycoris-lora, schedulefree,
antlr4-python3-runtime, docopt) come only as source archives, and the offline machine can't build them.

Not the cu121 index FluxGym's README names: it stops at torch 2.5.1, and FluxGym's
own requirements (bitsandbytes 0.51, open-clip-torch, optimum-quanto) need torch
≥ 2.6. Install the three files in this order (sd-scripts', FluxGym's, torch): each
later step overrides the one before (FluxGym's diffusers 0.38.0 and transformers
4.49.0 replace sd-scripts'), as in FluxGym's README. Then `pip check` should find
nothing.

On the production machine (no internet). First change the `gradio_logsview@https://…` line in
FluxGym's `requirements.txt` to `gradio_logsview==0.0.17`: pip would go to that web address even
with `--no-index`.

```bat
cd engines\fluxgym
python -m venv env
cd sd-scripts
..\env\Scripts\pip install --no-index --find-links ..\..\..\wheelhouse\fluxgym -r requirements.txt
cd ..
env\Scripts\pip install --no-index --find-links ..\..\wheelhouse\fluxgym -r requirements.txt
env\Scripts\pip install --no-index --find-links ..\..\wheelhouse\fluxgym torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0
```

> The Gradio-serving deps in `requirements.txt` are unused headless but keep
> the install identical to a stock FluxGym, which is what its profiles were
> tuned on. `HF_HUB_OFFLINE=1` is already set app-wide (`backend/config.py`).
> kohya loads the models from the four local files below, but it loads the
> CLIP-L and T5 **tokenizers** by hub id (`openai/clip-vit-large-patch14`,
> `google/t5-v1_1-xxl`) from the shared HF cache the trainer inherits:
> `scripts/download_all.py --phase 2` fetches their files (~4 MB). Without
> them every run fails at start with "Can't load tokenizer" (KI-166).

### 2.3 Model files (reference the bundle's copies — don't duplicate 11GB)

kohya needs four files. FluxGym's stock layout:

| File | FluxGym default path | Config override |
|---|---|---|
| Flux.1-dev **fp8** base (11.9 GB, from `Kijai/flux-fp8`, not gated) | `engines/fluxgym/models/unet/flux1-dev-fp8.safetensors` | `OFFLINE_AI_FLUXGYM_BASE_MODEL` |
| CLIP-L text encoder | `engines/fluxgym/models/clip/clip_l.safetensors` | `OFFLINE_AI_FLUXGYM_CLIP_L` |
| T5-XXL fp16 text encoder (~9.8GB, loads to RAM for the one-off caching pass) | `engines/fluxgym/models/clip/t5xxl_fp16.safetensors` | `OFFLINE_AI_FLUXGYM_T5XXL` |
| Flux VAE | `engines/fluxgym/models/vae/ae.safetensors` | `OFFLINE_AI_FLUXGYM_VAE` |

The ComfyUI bundle already ships `flux1-dev-fp8.safetensors`, `clip_l` and `ae`.
It does **not** ship `t5xxl_fp16` (ComfyUI runs the Q5_K_M GGUF of T5): fetch it with
`python scripts/download_all.py --phase 2 --only fluxgym_t5`, which puts it at the default path
above (done on the Linux bring-up machine 2026-12-09). **Don't copy the other three** — either set
the env vars to the ComfyUI paths, or link them (`ln -s` on Linux; NTFS hardlink on Windows):

```bat
mklink /H engines\fluxgym\models\unet\flux1-dev-fp8.safetensors engines\comfyui\ComfyUI\models\unet\flux1-dev-fp8.safetensors
```

(Repeat for clip_l / ae. Hardlinks need same-volume; otherwise
use the env vars.)

### 2.4 Smoke test (Phase 8)

```bat
engines\fluxgym\env\Scripts\python -m accelerate.commands.launch --help
engines\fluxgym\env\Scripts\python engines\fluxgym\sd-scripts\flux_train_network.py --help
```

Then set `OFFLINE_AI_COMPONENT_MODES=fluxgym=real` (or
`OFFLINE_AI_EXECUTION_MODE=real`; editing `COMPONENT_MODE` in `config.py` has no
effect, `EXECUTION_MODE` overwrites it at import) and run the DV-104 small-epoch end-to-end
check from the ledger.

## 3. The 16GB low-VRAM profile (what we generate, and why)

`subject_train.build_train_command()` emits FluxGym's 16G profile:

```
<fluxgym-python> -m accelerate.commands.launch --mixed_precision bf16 --num_cpu_threads_per_process 1
  sd-scripts/flux_train_network.py
  --pretrained_model_name_or_path <fp8 base> --clip_l <clip_l> --t5xxl <t5xxl> --ae <vae>
  --fp8_base                             # load the transformer in fp8 — the 16GB enabler
  --optimizer_type adafactor --optimizer_args relative_step=False scale_parameter=False warmup_init=False
  --lr_scheduler constant_with_warmup --max_grad_norm 0.0
  --gradient_checkpointing --mixed_precision bf16 --save_precision bf16 --sdpa
  --cache_latents_to_disk --cache_text_encoder_outputs --cache_text_encoder_outputs_to_disk
                                         # T5 runs ONCE up front then leaves VRAM ("T5 offloaded")
  --network_module networks.lora_flux --network_dim <preset> --learning_rate <preset>
  --max_train_epochs <preset> --save_every_n_epochs <epochs — final only by default>
  --dataset_config <run>/dataset.toml --output_dir <run>/outputs --output_name <lora-id>
  --timestep_sampling shift --discrete_flow_shift 3.1582 --model_prediction_type raw --guidance_scale 1.0
  --seed 42 --loss_type l2 --save_model_as safetensors
  --persistent_data_loader_workers --max_data_loader_n_workers 2
```

**If 16GB still OOMs on the real card** (DV-105), drop to FluxGym's 12G
profile by adding two flags to `build_train_command()`:
`--split_mode --network_args train_blocks=single` (slower, same output
format). That is the documented Phase-8 fallback. The RTX 2000 Ada (16 GB) didn't need it: 13.9 GB
on the card while stepping.

### Person vs Object presets (`config.IMAGE_STUDIO_TRAIN_PRESETS`)

Sized for **10–30 images** at batch 1, resolution 512 (FluxGym's default
training resolution — Flux LoRAs trained at 512 generalize to 1024 inference,
at roughly half the VRAM/time of 1024):

| | rank (`network_dim`) | lr | epochs | repeats | total steps @ 10–30 imgs |
|---|---|---|---|---|---|
| **Person** | 16 | 8e-4 | 16 | 10 | 1600–4800 |
| **Object** | 8 | 8e-4 | 12 | 8 | 960–2880 |

Rationale: facial identity needs more LoRA capacity than FluxGym's dim-4
default (community consensus for Flux faces is 16–32; 16 keeps the file
~150MB; a 20-image set, 3,200 steps, takes about 4.5 hours at the 5.1 s a step
measured on the RTX 2000 Ada).
Objects carry less fine detail — rank 8 halves the file and resists
overfitting, and fewer epochs×repeats avoids "burning" the concept. lr 8e-4
is FluxGym's proven adafactor default for both. Override any of it without a
code edit: `OFFLINE_AI_IMAGE_STUDIO_TRAIN_PRESETS='{"person": {...}}'`.

### Captions

The VLM (Qwen2.5-VL — the design's one brain; FluxGym itself would use
Florence-2) writes one line per image, **trigger token first**; the user
reviews/edits every caption in the UI before training (mandatory).
`dataset.toml` sets `shuffle_caption = false` + `keep_tokens = 1` so the
trigger always survives as the first token, and `class_tokens = <trigger>` as
the fallback.

## 4. Training on the dev machine instead (the alternate path)

The design doc's own advice for slow runs: train where the fast GPU is, then
import the file.

1. On the dev machine, install FluxGym normally (`git clone` + its README
   install, or Pinokio) and start its UI: `python app.py`.
2. Recreate the subject there: trigger word = whatever the app generated (or
   pick your own rare token), upload the same 10–30 photos, caption (its
   Florence-2 button or by hand), pick the matching preset values from the
   table above (16G profile).
3. Train; take `outputs/<name>.safetensors`.
4. **Import**: copy the file into the shared store
   `backend/products/image_studio/loras/<lora-id>.safetensors` on the
   production machine (a stem of `[A-Za-z0-9._-]` that starts with a letter or
   digit). Optionally add
   `<lora-id>.json` beside it:

   ```json
   {"label": "Marco", "trigger_word": "marco_ab12", "kind": "person"}
   ```

   It immediately appears in `GET /api/image_studio/subject/loras`, the Infer
   picker (Task 2.8, which pre-fills the trigger from the sidecar), and the
   download endpoint. No restart needed — the store is scanned per request.

## 5. ComfyUI inference against the store (referenced, not duplicated)

Task 2.8 generates with these LoRAs through ComfyUI. Point ComfyUI at the
store once, in `engines/comfyui/ComfyUI/extra_model_paths.yaml`:

```yaml
offline_ai:
  loras: ../../../backend/products/image_studio/loras
```

(Relative to ComfyUI's base dir; an absolute path also works.) After that a
`LoraLoaderModelOnly` node resolves `<lora-id>.safetensors` directly from the
shared store.

**Uploading instead of copying by hand (Task 2.8):** the Infer pane's upload
slot (`POST /api/image_studio/subject/lora/upload`) does steps 4's file-drop
for you from the browser — pick any Flux LoRA `.safetensors` (this project's
own trainer output, or a LoRA trained/downloaded elsewhere), optionally name
its label and trigger word, and it lands in the same store with the same
sidecar shape, immediately selectable in the picker. The manual copy above is
still there for when you'd rather not go through the browser (or are
scripting an import).

## 6. Operational notes

- **Exclusive GPU**: while a run is live, the Model Manager refuses every
  other product's load (`ExclusiveGpuLockError` → HTTP 503 "Busy: the Custom
  Subject training is using the whole GPU. Try again when it finishes, or
  cancel it."). Starting a run while another Image Studio job is still running
  is refused too (409 "Busy: … is still running. …", KI-001). Cancel (the pane button / `POST
  /api/image_studio/subject/train/cancel`) or the dashboard's **Release
  VRAM** stops the trainer and every process it started (it runs in a
  process group of its own: `accelerate launch` starts the real trainer as a
  child, which holds the GPU; KI-042) and frees the lock.
- **Leaving the page does NOT stop training.** The run + its job live outside
  the session; reopening Image Studio re-attaches via
  `GET /api/image_studio/subject/train/status`.
- **Stopping the app stops the run** (Ctrl+C, or closing the launcher): the
  trainer is stopped the same way and the photos are deleted. Ctrl+C reaches
  only the app now, not the trainer; if the app is killed outright (a crash,
  `kill -9`), the trainer runs on until it finishes on its own.
- **Privacy**: the run's dataset folder (the uploaded photos + captions) is
  overwritten and deleted the moment the run ends, and at the next app start
  if the app died before that; `training_runs/<job-id>/` keeps
  `dataset.toml`, `train_command.txt`, `train.log` and `outputs/` for debugging.
- **Artifacts per run**: `training_runs/<job-id>/{dataset.toml,
  train_command.txt, train.log, outputs/}` — attach `train.log` to any
  Phase-8 bug report.
