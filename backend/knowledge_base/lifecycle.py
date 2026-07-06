"""lifecycle.py -- the Knowledge Base is ephemeral across restarts (Task 0.9).

`01_PROJECT_DESIGN.md` §8.2 / Appendix A: the KB "is kept on disk only
while the server runs ... wiped when the server stops and again when it
starts (the start-time wipe is a safety net after a crash). Nothing in the
KB survives a restart."

`wipe_store()` deletes everything under `store/` EXCEPT the committed
`store/README.md` (the FAISS index, its metadata sidecar, the per-document
manifest, and every original file), recreates the empty `index/` and
`originals/` subdirectories, and resets the in-memory singletons
(`retrieve.get_retriever()` / `kb_service.get_kb()`) so the next request
rebuilds them from the now-empty store.

`backend/main.py` calls `wipe_store()` from BOTH ends of the FastAPI
lifespan -- once on startup (the crash safety net) and once on shutdown --
so the two hooks the task asks for are both registered there.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Optional

from backend import config

log = logging.getLogger("offline_ai.kb.lifecycle")

# The one tracked file inside store/ -- explains the folder and is the only
# thing the wipe preserves. Everything else there is runtime-only.
_KEEP = {"README.md"}


def wipe_store(store_dir: Optional[Path] = None, *, reason: str = "") -> None:
    """Delete all runtime KB data under `store_dir` (default
    `config.KB_STORE_DIR`), preserving only the committed README, then
    recreate the empty index/ and originals/ subdirectories and reset the
    KB singletons. Safe to call when the store does not exist yet."""
    root = Path(store_dir) if store_dir is not None else config.KB_STORE_DIR
    tag = f" ({reason})" if reason else ""
    root.mkdir(parents=True, exist_ok=True)

    removed = 0
    for child in root.iterdir():
        if child.name in _KEEP:
            continue
        try:
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
            removed += 1
        except OSError:
            log.exception("KB wipe: could not remove %s (continuing)", child)

    # Recreate the empty layout so the first add/query has somewhere to write.
    (root / config.KB_INDEX_DIR.name).mkdir(parents=True, exist_ok=True)
    (root / config.KB_ORIGINALS_DIR.name).mkdir(parents=True, exist_ok=True)

    _reset_singletons()
    log.info("KB store wiped%s: removed %d item(s) under %s", tag, removed, root)


def _reset_singletons() -> None:
    """Drop the cached Retriever / KnowledgeBase so they rebuild from the
    freshly-wiped store. Imported lazily to keep this module free of the
    faiss/fastapi import chain (and any import cycle) until a wipe runs."""
    try:
        from backend.knowledge_base import retrieve
        retrieve.reset()
        # Task 0.13: the optional SigLIP-2 visual store singleton is ephemeral
        # too -- drop it so it rebuilds from the freshly-wiped store.
        retrieve.reset_siglip_store()
    except Exception:  # pragma: no cover - defensive; a reset must never crash boot
        log.exception("KB wipe: retriever reset failed (continuing)")
    try:
        from backend.knowledge_base import kb_service
        kb_service.reset()
    except Exception:  # pragma: no cover - defensive
        log.exception("KB wipe: kb_service reset failed (continuing)")
    try:
        # Task 0.13: the optional ColQwen page-store + model singletons are
        # ephemeral -- reset them so a restart starts with no visual-PDF state.
        from backend.knowledge_base import colqwen_index
        colqwen_index.reset_colqwen_store()
    except Exception:  # pragma: no cover - defensive
        log.exception("KB wipe: colqwen reset failed (continuing)")
    try:
        # Task 0.10: the pollable ingestion progress + the whisper
        # transcriber are ephemeral too -- clear them so a restart starts
        # with no in-flight/complete ingest state.
        from backend.knowledge_base import ingest
        ingest.reset_progress()
        ingest.reset_transcriber()
    except Exception:  # pragma: no cover - defensive
        log.exception("KB wipe: ingest reset failed (continuing)")


def on_startup() -> None:
    """FastAPI startup hook: the crash safety-net wipe."""
    wipe_store(reason="server startup -- crash safety net")


def on_shutdown() -> None:
    """FastAPI shutdown hook: leave nothing behind."""
    wipe_store(reason="server shutdown")
