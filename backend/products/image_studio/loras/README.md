# Shared LoRA store (`loras/`)

`01_PROJECT_DESIGN.md` §4.5: the Custom-Subject trainer's output lives here —
one `<lora_id>.safetensors` per trained subject plus a `<lora_id>.json`
sidecar (label, trigger word, person/object kind, the training preset, final
loss). Written by `subject_train.py` (Task 2.7), listed by
`GET /api/image_studio/subject/loras`, served by
`GET /api/image_studio/subject/lora/{id}/download`, and consumed by the Infer
pane (Task 2.8).

Unlike session results, the store **survives session wipes and restarts by
design** — a trained LoRA is a durable artifact the user paid hours of GPU
time for (the training *photos* are wiped: the run's dataset folder is
deleted the moment the run ends). Only the files are runtime state; git
tracks nothing here but this README.

**Manual import (the dev-machine alternate path):** drop any Flux LoRA
`.safetensors` straight into this folder — it lists and downloads fine
without a sidecar; add a matching `.json` with `{"label": ...,
"trigger_word": ...}` if you want the Infer pane to pre-fill the trigger.
See `docs/FLUXGYM_SETUP.md` § "Training on the dev machine instead".

**ComfyUI inference (referenced, not duplicated):** point ComfyUI at this
folder with an `extra_model_paths.yaml` `loras:` entry so Task 2.8's recipe
can name these files without copying them — exact snippet in
`docs/FLUXGYM_SETUP.md`.
