# Knowledge Base

A **shared, background RAG service** (not a product under `backend/products/`)
used by every text task across the whole project. It lives only while the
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

Store layout (all runtime-only, wiped on every start/stop):

```
store/
├─ README.md                 (the only tracked file; preserved by the wipe)
├─ index/
│  ├─ kb.faiss               FAISS index
│  ├─ kb_meta.json           per-chunk metadata sidecar
│  └─ kb_docs.json           per-document manifest
└─ originals/<doc_id>/<file> the original uploaded files
```

Run `python scripts/demo_kb.py` for the mock-mode walkthrough. Full
multi-modal ingestion (images/video/audio) is Task 0.10; the frontend page
is Task 0.11.
