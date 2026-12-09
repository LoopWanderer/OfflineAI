# RVC setup — Voice / singing conversion + train-a-voice (Task 5.4)

How the offline bundle installs and configures **RVC**
(`RVC-Project/Retrieval-based-Voice-Conversion-WebUI`), how
`backend/products/audio_studio/voice_convert.py` drives it headless for both
**conversion** (the Speech/Singing toggle) and **train-a-voice** (the
exclusive-GPU job), the **voice-model library**, and the documented **manual
import** path.

> Reference: `01_PROJECT_DESIGN.md` §5.2/§5.3/§5.4 (RVC; "Speech / Singing
> toggle; use-pretrained or train-a-voice (downloadable voice model)");
> `02_DEVELOPMENT_PLAN.md` risk row **"singing pitch (RMVPE + tuned index)"**.
> Everything here is blind-authored per `dev_phases/01_SANDBOX_WORKFLOW.md` §5
> and reconciled in Phase 8 (ledger rows DV-194…DV-201).

---

## 1. What RVC is (and how we drive it)

**RVC is a repository, not a pip package.** It ships as a Git checkout with a
Gradio WebUI (`infer-web.py`), a pipeline of training scripts under
`infer/modules/train/`, and an inference class `VC` under
`infer/modules/vc/modules.py`. We **never start the Gradio UI in production.**
`voice_convert.py`:

- **Conversion** imports RVC's `VC` class in-process (`get_vc(model)` swaps in
  the target `.pth`; `vc_single(...)` converts one clip). The exact
  `vc_single` keyword order is pinned in `voice_convert._VC_SINGLE_PARAMS` from
  the repo source.
- **Training** runs RVC's own pipeline scripts as headless subprocesses (RVC's
  own venv), parsing their stdout (`====> Epoch: N`, `loss_gen=…`) into the
  pollable job, then builds the FAISS `.index` in-process from the extracted
  features (RVC's own approach) — see §5.

Both paths are behind `config.component_mode("rvc")`: in the sandbox they run
against a mock converter + `scripts/mock_rvc_train.py`; on the production box
you flip the component to `real`.

## 2. Offline bundle install (production machine, Windows)

All paths are the defaults from `backend/config.py` §16d — every one is
env-overridable (`OFFLINE_AI_AUDIO_STUDIO_RVC_*`) so nothing below requires a
code edit.

### 2.1 Get the checkout (on the dev machine, with internet)

```bat
cd engines
git clone https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI rvc
```

If `scripts/download_all.py` already put the assets in `engines/rvc/assets/` (§2.3), the folder is
not empty and `git clone` refuses it. Clone into it in place instead (no tracked file collides with
the assets):

```bash
cd engines/rvc && git init && git remote add origin https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI \
  && git fetch --depth 1 origin <commit> && git checkout FETCH_HEAD
```

Pin the commit (record it in the bundle manifest) — RVC's pipeline script
arguments have shifted across versions, so the exact checkout is what the
blind-authored command shapes in §5 are reconciled against in Phase 8.

### 2.2 Build RVC's own venv (dev machine, then ship the wheelhouse)

RVC pins its own torch/fairseq/faiss — do NOT reuse the app's `env/`. Following
the offline "venv + wheelhouse" pattern (`01_PROJECT_DESIGN.md`):

```bat
cd engines\rvc
python -m venv env
env\Scripts\pip download -r requirements.txt -d ..\..\wheelhouse\rvc
:: torch with CUDA (RVC targets torch 2.x/cu118-121 class builds)
env\Scripts\pip download torch torchaudio --index-url https://download.pytorch.org/whl/cu121 -d ..\..\wheelhouse\rvc
```

On the production machine (no internet):

```bat
cd engines\rvc
python -m venv env
env\Scripts\pip install --no-index --find-links ..\..\wheelhouse\rvc -r requirements.txt
env\Scripts\pip install --no-index --find-links ..\..\wheelhouse\rvc torch torchaudio
```

> `HF_HUB_OFFLINE=1` is already set app-wide (`backend/config.py`); RVC loads
> everything from the local asset files below, so nothing phones home. The
> Gradio deps in `requirements.txt` are unused headless but keep the install
> identical to a stock RVC, which is what its pipeline was tuned on.

### 2.3 Asset files (HuBERT, RMVPE, pretrained base)

RVC needs three kinds of local assets. Defaults follow RVC's stock `assets/`
layout:

| File | Default path | Config override |
|---|---|---|
| HuBERT content encoder | `engines/rvc/assets/hubert/hubert_base.pt` | `OFFLINE_AI_AUDIO_STUDIO_RVC_HUBERT_PATH` |
| RMVPE pitch model | `engines/rvc/assets/rmvpe/rmvpe.pt` | `OFFLINE_AI_AUDIO_STUDIO_RVC_RMVPE_PATH` |
| Pretrained base (training) | `engines/rvc/assets/pretrained_v2/f0G40k.pth` + `f0D40k.pth` | `OFFLINE_AI_AUDIO_STUDIO_RVC_PRETRAINED_DIR` |

Fetch these on the dev machine with
`python scripts/download_all.py --phase 5 --only rvc_assets` (from the RVC HuggingFace mirror
`lj1995/VoiceConversionWebUI`, to the paths above; done on the Linux bring-up machine 2026-12-09),
or with RVC's own downloader (`python tools/download_models.py`), and ship them in the bundle. `hubert_base.pt`
+ `rmvpe.pt` are needed for **both** conversion and training; the pretrained
`f0G/f0D` pair is needed only for **training**.

The sample-rate tag (`40k` by default; `32k`/`48k` also valid) is
`OFFLINE_AI_AUDIO_STUDIO_RVC_SAMPLE_RATE_TAG` — it selects the
`f0G<tag>.pth`/`f0D<tag>.pth` filenames and the trained model's rate.

### 2.4 Smoke test (Phase 8)

```bat
engines\rvc\env\Scripts\python -c "from infer.modules.vc.modules import VC; print('VC import OK')"
engines\rvc\env\Scripts\python infer\modules\train\preprocess.py --help
```

Then flip `COMPONENT_MODE["rvc"]` to `"real"` (or
`OFFLINE_AI_EXECUTION_MODE=real`) and run the DV-194…DV-201 checks from the
ledger.

## 3. Conversion — the Speech/Singing toggle (RMVPE + tuned index)

`voice_convert.convert()` resolves the toggle to a `ConvertProfile`
(`config.AUDIO_STUDIO_CONVERT_PROFILES`) and calls `VC.vc_single(...)`:

| | f0 method | default index rate | protect | notes |
|---|---|---|---|---|
| **Singing** | `rmvpe` | **0.75** (tuned higher) | 0.33 | RMVPE tracks vibrato/sustained pitch — the risk row this task exists for |
| **Speech** | `rmvpe` | 0.5 | 0.33 | RMVPE is the accurate default for speech too; lighter index keeps consonants crisp |

RMVPE (InterSpeech-2023) is RVC's best-quality pitch method for **both** modes;
singing additionally uses a **tuned, higher index rate** ("RMVPE + tuned
index"). `f0_method` is a per-profile field, so a weak-hardware operator can
drop **speech** to a lighter method (`pm`/`harvest`) without a code edit:

```
set OFFLINE_AI_AUDIO_STUDIO_CONVERT_PROFILES={"speech": {"f0_method": "pm", "index_rate": 0.5, "protect": 0.33, "filter_radius": 3, "rms_mix_rate": 0.25, "resample_sr": 0}}
```

The Convert pane's **Transpose** slider is `f0_up_key` (semitones — shift the
whole voice up/down an octave when the source and target pitch ranges differ);
the **Index rate** slider overrides the profile default per call.

Conversion loads the `voice_conversion` Model-Manager row (~4GB, service
policy) — one engine at a time, unloaded on leaving Audio Studio, Release VRAM,
or the ~5-min idle sweep.

## 4. The voice-model library (`backend/products/audio_studio/voice_models/`)

Each model = `<id>.pth` (+ optional `<id>.index`) (+ `<id>.json` sidecar). See
that folder's `README.md`. Three sources: **trained** (§5), **imported**
(browser upload → `POST /api/audio_studio/voice_models/import`, validated + size
capped), and **bundled / dropped in** (copy an RVC `.pth`+`.index` straight into
the folder).

**Sourcing pretrained voices for the bundle:** RVC single-speaker `.pth`+`.index`
models are widely shared (e.g. the *weights.gg* / *AI Hub* community
collections). Download the ones you want on the dev machine, drop them into
`voice_models/` with a `<id>.json` (`{"label": "...", "mode": "singing"}`), and
they appear in the Convert picker immediately (the store is scanned per
request — no restart). Only ship voices you have the right to use (Appendix C:
personal use).

## 5. Training — the RVC pipeline (what we run, and why)

`voice_convert.build_real_commands()` emits RVC's headless training pipeline as
an ordered list of subprocess steps against the run dir as the experiment dir
(`training_runs/rvc/<job-id>/`):

```
# 1. preprocess (slice + resample the dataset to the model rate)
<rvc-python> infer/modules/train/preprocess.py <dataset> 40000 4 <exp> False 3.7

# 2. extract f0 (RMVPE pitch per slice)
<rvc-python> infer/modules/train/extract/extract_f0_rmvpe.py 1 0 0 <exp> <is_half>

# 3. extract features (HuBERT content per slice)
<rvc-python> infer/modules/train/extract_feature_print.py <device> 1 0 0 <exp> v2 <is_half>

# 4. train (fine-tune the pretrained f0 base)
<rvc-python> infer/modules/train/train.py -e <name> -sr 40k -f0 1 -bs 8 -te 20 -se 20 \
    -pg assets/pretrained_v2/f0G40k.pth -pd assets/pretrained_v2/f0D40k.pth -l 0 -c 0 -sw 1 -v v2
```

Then the FAISS `.index` is built **in-process** from the step-3 features
(`voice_convert._build_index_real`, an `IVF…,Flat` index — RVC's own approach,
not a CLI). The produced `<name>.pth` + `.index` are published to the library.
The exact per-run commands are written to
`training_runs/rvc/<job-id>/train_command.txt` for debugging / manual re-runs.

### Preset (`config.AUDIO_STUDIO_TRAIN_PRESET`)

Sized for the design's **10+ min of clean audio** on the 16GB card:

| epochs | batch size | sample rate | f0 method | version |
|---|---|---|---|---|
| 20 | 8 | 40k | rmvpe | v2 |

Override without a code edit:
`OFFLINE_AI_AUDIO_STUDIO_TRAIN_PRESET='{"total_epochs": 40, "batch_size": 4}'`.
RVC trains a good voice on ≤10 min far faster than a Flux LoRA, but it is still
a long **exclusive-GPU** job — the UI says "run it when you don't need the GPU".

### Training on the dev machine instead (the alternate path)

The design doc's advice for slow runs: train where the fast GPU is, then import
the file. Install RVC normally on the dev machine, run its WebUI (`python
infer-web.py`), train the voice, take `assets/weights/<name>.pth` +
`logs/<name>/added_*.index`, and **import** them (the Convert pane's import
control, or drop both into `voice_models/` with a sidecar). No restart needed.

## 6. Operational notes

- **Exclusive GPU:** while a run is live, the Model Manager acquires the
  `voice_train` row EXCLUSIVELY and refuses every other product's load
  (`ExclusiveGpuLockError` → HTTP 503 "training in progress"). Cancel (the pane
  button / `POST /api/audio_studio/convert/train/cancel`) or the dashboard's
  **Release VRAM** aborts the subprocess and frees the lock.
- **Leaving the page does NOT stop training.** The run + its job live outside
  the session; reopening Convert Voice re-attaches via
  `GET /api/audio_studio/convert/train/status`.
- **Privacy:** the run's dataset folder (the uploaded audio) is deleted the
  moment the run ends; `training_runs/rvc/<job-id>/` keeps only
  `train_command.txt` + `train.log` for debugging.
- **Artifacts per run:** `training_runs/rvc/<job-id>/{train_command.txt,
  train.log, outputs/}` — attach `train.log` to any Phase-8 bug report.
- **VRAM:** conversion peaks ~4GB (`voice_conversion` row); training a bit more
  (~5–7GB with the pretrained base + HuBERT + RMVPE, `voice_train` row). Both
  are one-engine-at-a-time under the Model Manager.
