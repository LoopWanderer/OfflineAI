# Knowledge Base

A **shared, background RAG service** (not a product under `backend/products/`)
used by every text task across the whole project. It lives only while the
server runs and is wiped both on server start and on server stop -- nothing
in it survives a restart. See `01_PROJECT_DESIGN.md` §8 for the full spec.

| File | Purpose | Built in |
|---|---|---|
| `kb_service.py` | add/list/open/download/delete/clear/query API routes | Task 0.9 |
| `ingest.py` | caption-and-index pipeline (docs/images/video/audio) | Task 0.10 |
| `retrieve.py` | bge-m3 retrieval (+ optional SigLIP-2 visual) | Task 0.9 / 0.13 |
| `colqwen_index.py` | optional page-as-image visual-PDF indexing | Task 0.13 |
| `file_server.py` | serves originals only from inside `store/` | Task 0.9 |
| `lifecycle.py` | wipes `store/` on startup AND shutdown | Task 0.9 |
| `store/` | FAISS index + originals (cleared every start/stop) | Task 0.9 |

This folder is currently a Task 0.1 repository-skeleton placeholder -- no
feature logic yet.
