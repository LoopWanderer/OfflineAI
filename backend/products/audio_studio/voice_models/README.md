# Shared RVC voice-model library (`voice_models/`)

`01_PROJECT_DESIGN.md` §5.4: the Convert Voice tab's voice-model library lives
here — one `<model_id>.pth` per voice (the RVC generator weights) plus an
optional `<model_id>.index` (the FAISS retrieval index) and a
`<model_id>.json` sidecar (label, speech/singing mode, sample rate, source,
and for trained models the clip count / epochs / final loss). Written by
`voice_convert.py` (Task 5.4), listed by `GET /api/audio_studio/voice_models`,
served by `GET /api/audio_studio/voice_model/{id}/download` (+ `/index/download`),
and consumed by the Convert picker.

Three ways models land here:

1. **Trained** — the train-a-voice flow publishes its `.pth` + `.index` here
   when a run completes (`source: "trained"`).
2. **Imported (browser)** — `POST /api/audio_studio/voice_models/import` (the
   Convert pane's "Import a voice model" control) validates + writes a
   `.pth` (+ optional `.index`) you upload (`source: "imported"`).
3. **Bundled / dropped in (filesystem)** — copy any RVC `.pth` (+ its
   `.index`) straight into this folder; it lists and downloads fine, with a
   default label from the filename if there's no sidecar. This is how the
   bundle ships **pretrained** voices and how you add a model trained/downloaded
   elsewhere. Add a matching `<model_id>.json` (e.g.
   `{"label": "My Voice", "mode": "singing"}`) to control the display label.

Unlike session results, the store **survives session wipes and restarts by
design** — a voice model is a durable, downloadable artifact (the training
*audio* is wiped: the run's dataset folder is deleted the moment the run
ends). Only the files are runtime state; git tracks nothing here but this
README (see `.gitignore`).

See `docs/RVC_SETUP.md` for the offline RVC install, the pretrained-voice
sourcing notes, and the exact training pipeline the trainer drives.
