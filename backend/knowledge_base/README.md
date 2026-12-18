# Knowledge Base

A **shared, background RAG service** (not a product under `backend/products/`)
used by Text Hub's Chatbot and Essay Writer (when their "Use Knowledge Base"
switch is on; it is off by default) and by Atelier's Wedding planner (always).
Translation and the Novel Writer never query it. It lives only while the
server runs and is wiped both on server start and on server stop -- nothing
in it survives a restart. See `01_PROJECT_DESIGN.md` §8 for the full spec.

| File | Purpose | Built in |
|---|---|---|
| `kb_service.py` | add/list/query/delete/clear API routes + `KnowledgeBase` facade + pluggable ingest interface | Task 0.9 |
| `ingest.py` | caption-and-index pipeline (docs/images/video/audio) | Task 0.10 |
| `retrieve.py` | bge-m3 (real) / feature-hash (mock) embeddings + FAISS `Retriever` (+ optional SigLIP-2 visual) | Task 0.9 / 0.13 |
| `colqwen_index.py` | optional page-as-image visual-PDF indexing | Task 0.13 |
| `file_server.py` | serves originals only from inside `store/` (path-traversal safe; correct content types) | Task 0.9 |
| `lifecycle.py` | wipes `store/` on startup AND shutdown | Task 0.9 |
| `store/` | FAISS index + metadata/manifest sidecars + originals (cleared every start/stop) | Task 0.9 |

## Models (`config.MODEL_TABLE`)

The code loads `embeddings` (bge-m3) for the index, `vlm` (Qwen2.5-VL-7B) to caption pictures and video frames as they are added (the product that asks writes the answer), and `stt` (faster-whisper large-v3) for audio and the sound of a video. The optional packs, off in 1.0 (`docs/OWNER_DECISIONS.md` CA), add `siglip` (SigLIP-2, find by look) and `colqwen` (ColQwen2.5, pages as pictures). `python scripts/export_product.py knowledge_base` lists them with their VRAM, files and licences.

## Task 0.9 status — store, lifecycle, retrieval core (built)

The RAG core is implemented and sandbox-verified (mock embeddings; FAISS
and everything else run for real):

- **`retrieve.py`** — an `Embedder` behind `config.component_mode("embeddings")`
  (`BGEM3Embedder` on CPU in real mode; a deterministic feature-hashing
  `MockEmbedder` in the sandbox) plus a `Retriever` over a persisted FAISS
  `IndexIDMap2(IndexFlatIP)` (cosine similarity) with a JSON metadata
  sidecar. `add_chunks(doc_id, chunks)` / `query(text, k)` /
  `remove_doc(doc_id)` / `clear()`.
- **`kb_service.py`** — the `KnowledgeBase` facade (originals on disk + a
  document manifest + the pluggable `Ingestor` interface; Task 0.9 ships
  the `.txt` `PlainTextIngestor`, Task 0.10 plugs in the rest) and the
  `/api/kb/*` FastAPI router.
- **`file_server.py`** — `GET /api/kb/file/{doc_id}` serving an original
  strictly from inside `store/` (`safe_resolve` refuses any path that
  escapes the store), with content types so PDF/images/txt/mp4/mp3/wav
  open in a browser tab and docx downloads.
- **`lifecycle.py`** — `wipe_store()` empties the store on server startup
  AND shutdown (both hooks registered in `backend/main.py`'s lifespan).

Store layout (all runtime-only, wiped on every start/stop; `OFFLINE_AI_KB_STORE_DIR` moves
the whole folder, as the tests do, KI-151):

```
store/
├─ README.md                 (the only tracked file; preserved by the wipe)
├─ index/
│  ├─ kb.faiss               FAISS index
│  ├─ kb_meta.json           per-chunk metadata sidecar
│  ├─ kb_docs.json           per-document manifest
│  └─ kb_siglip.* / kb_colqwen.*   the optional visual packs' indexes (Task 0.13)
└─ originals/<doc_id>/
   ├─ <file>                 the original uploaded file
   ├─ keyframes/             a video's captioned keyframes
   └─ pages/                 a PDF's page renders (ColQwen pack only)
```

Run `python scripts/demo_kb.py` for the mock-mode walkthrough.

## Task 0.10 status — full multi-modal ingestion (built)

`ingest.py` implements the caption-and-index pipeline behind the Task 0.9
pluggable `Ingestor` interface (`01_PROJECT_DESIGN.md` §8.2):

- **Documents** — PDF (`pdfplumber`, falls back to `pypdf`) with **page
  numbers in metadata**, DOCX (`python-docx`), TXT direct; chunked at
  **~500 tokens with overlap** (`kb_service.chunk_document_text`).
- **Images** — **VLM-captioned** (memory-guarded, via `backend/vlm.py`);
  the caption is indexed and the original stored.
- **Video** — **keyframes** extracted (OpenCV/ffmpeg, one every 5
  seconds, at most 12: `KB_VIDEO_KEYFRAME_INTERVAL_S`, `KB_VIDEO_MAX_KEYFRAMES`)
  and **VLM-captioned**, plus the **audio track transcribed with
  faster-whisper** (timestamps). Captions + transcript segments are indexed
  with their timecodes; each keyframe image is stored next to the original.
- **Audio (mp3/wav/…)** — **transcribed with faster-whisper**, timestamped
  segments indexed. Whisper is shown a short, well-punctuated sentence first (not for
  Chinese, which it makes worse). If the recording seems to end in a piece of that
  sentence, its last part is read once more without it, and only what isn't heard
  again goes (KI-236); the same for any part that is nothing but its words (KI-252).
  The four `KB_WHISPER_*` settings behind this (skip silence, carry no text over, show the
  sentence, no part over 7 seconds; KI-183) are in `backend/config.py`.

**Async + pollable progress.** `POST /api/kb/add` stages the upload and
returns a `queued` record immediately; the heavy work runs in a background
pool and the frontend polls **`GET /api/kb/status/{doc_id}`** (state, stage,
0–1 progress, chunk count) — Task 0.11 renders it.

**Model Manager.** Whisper is the small in-process `stt` model (loader/
unloader registered) and the VLM is the `llama_server` brain; both are
acquired under one product id (`config.KB_INGEST_PRODUCT_ID`) so they
co-reside for a video instead of being swapped one-at-a-time. Ingestion
follows the service idle rule (feature `kb_ingest`, KI-142): the idle policy
holds the KB while a document processes, and the models unload once the
5-minute window has passed since the last document ended. Leaving the KB page
with nothing processing unloads them at once; leaving while a document still
processes keeps them until it ends, because ingestion is a background service
that goes on after the page is closed (the KB is registered as one,
`IdlePolicy.register_background`).

While a document processes, the models it loads are leased (KI-001,
2026-12-12): a chat or another product's request that would unload them gets a
503 "Busy: the Knowledge Base's document processing is still running. Try
again when it finishes." (the model keys go to the log only, B8 2026-12-15). A TXT, PDF or DOCX loads no model and blocks nothing. The other
way round, an image, video or audio added while another product's job holds the
GPU (e.g. a Text Hub essay or novel) fails at once with that job's busy message:
the row shows Failed, and hovering it gives the reason. The KB's own processing
is not cancelled by a page wipe (it is a background service), but the Cancel button in a
document's row stops that one, and Release VRAM stops them all. When the app stops, it ends
the documents still being processed first and then wipes the store (KI-034).

**Answer-time pixels.** `KnowledgeBase.resolve_media(hits)` /
`ingest.resolve_media(hits)` attach the **original file path** to image /
video-keyframe hits so a caller (Text Hub, Phase 1) can feed the actual
pixels — not just the caption — to the VLM.

**Sandbox mocks** (`dev_phases/01_SANDBOX_WORKFLOW.md`): the VLM captioner
(`vlm.MockVLMClient`), whisper (`MockTranscriber`, deterministic
timestamped segments), and keyframe decode (synthetic frames when no
OpenCV/ffmpeg) are mocked; parsing/chunking/indexing/progress/resolve_media
run for real. Real caption grounding, real whisper output, and real
keyframe decode: DV-019..DV-023 in docs/DEFERRED_VERIFICATION.md, passed on
Linux by 2026-12-16 (DV-022, a whole video, in part).

Run `python scripts/test_kb_ingest.py` for the mock-mode acceptance
walkthrough (one of each media type ingested with visible progress + a
query per type + a grounded image answer). The frontend page is Task 0.11:
`frontend/pages/knowledge_base.html` + `frontend/js/kb.js` (drag-and-drop or
picker upload of several files, per-item progress, Open in a new tab or
Download, Delete and "Clear Knowledge Base" behind confirm dialogs). Accepted
types: documents .txt .pdf .docx; images .png .jpg .jpeg .gif .webp .bmp;
video .mp4 .webm .mov .mkv .avi .m4v; audio .mp3 .wav .m4a .ogg .oga .flac
(anything else gets a 415). A file may have up to 4 GB (`KB_MAX_UPLOAD_MB`, KI-033); a bigger one
gets a 413, and a full disk a 507. Uploads go straight to disk (`backend/uploads.py`).

## Task 0.13 status — optional visual packs (built, both default OFF)

Two OPTIONAL KB upgrades from `01_PROJECT_DESIGN.md` §8.3, behind config
feature flags (`OFFLINE_AI_KB_SIGLIP_ENABLED` / `OFFLINE_AI_KB_COLQWEN_ENABLED`,
both **OFF by default**). The KB works fully without them, and each degrades
to a clean no-op when its flag is off or its weights are absent.

- **SigLIP-2 — co-resident visual image search (`retrieve.py`).** At ingest,
  each image/keyframe is also embedded VISUALLY into a **second FAISS index**
  (`store/index/kb_siglip.faiss`) by `SiglipVisualStore`. At query time
  `KnowledgeBase.query` **blends** those visual hits with the bge-m3 text hits
  via Reciprocal Rank Fusion (`retrieve.blend_hits`), so an image is findable
  by how it LOOKS, not only by its caption words. SigLIP is small (CPU by
  default) and runs alongside the VLM. Mock: `MockSiglipEmbedder` derives
  colour tokens from real pixels (a genuine appearance match on CPU); real:
  `google/siglip2-*` via transformers (Phase 8).
- **ColQwen2.5 — visual-PDF indexing via a VLM-unload load-swap
  (`colqwen_index.py`).** With the flag on, the first
  `KB_COLQWEN_MAX_PAGES` = 50 pages of every PDF go through `ColqwenPageStore.ingest_pdf`,
  which asks the Model Manager to **unload the VLM → load ColQwen (~16GB, acquired
  under `config.KB_COLQWEN_PRODUCT_ID` so one-product-at-a-time evicts the VLM)
  → index each page as an image → unload ColQwen → reload nothing** (the VLM
  lazy-reloads on next use). Page hits (`media_type="pdf_page"`) merge into KB
  queries and `resolve_media` grounds them on the stored page image. Query
  encoding is light (no swap). Mock: `MockColqwenEmbedder` + synthetic page
  rasters; real: `vidore/colqwen2.5-v0.2` via colpali-engine + PyMuPDF (Phase 8).

Weights are fetched by **`python scripts/download_all.py --packs`**. Run
`python scripts/demo_visual_packs.py` for the mock-mode walkthrough — flags
off (nothing changes) → SigLIP on (image found by look) → ColQwen on (the
printed VLM-unload → swap → reload-nothing Model-Manager sequence). Real
model quality and the real GPU swap have not been checked yet
(`docs/DEFERRED_VERIFICATION.md` DV-031..DV-035, pending).
