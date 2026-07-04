"""file_server.py -- serve KB originals, strictly from inside store/ (Task 0.9).

`01_PROJECT_DESIGN.md` §8.2: each item can be "opened in a new browser tab
when the browser can render it (PDF, images, plain text, mp4, mp3/wav);
unsupported types (e.g. docx) download to the local machine instead. The
backend serves these files only from inside the KB store (never arbitrary
disk paths) so a malformed request can't read other files."

Two responsibilities:

1. **Path-traversal safety.** `safe_resolve(base, relative)` joins a
   store-relative path onto the store root, fully resolves it (following
   `..` and symlinks), and refuses -- `PathTraversalError` -- anything that
   lands outside the store root. `GET /api/kb/file/{doc_id}` looks the
   original up by doc id in the manifest (already a whitelist) AND passes
   its stored path back through `safe_resolve` as defence in depth, so no
   request can escape `store/` no matter how the path arose.

2. **Correct content types.** `content_type_and_disposition(filename)`
   maps the extension to a MIME type and `inline`/`attachment`, so PDF /
   images / txt / mp4 / mp3 / wav open in a browser tab and docx (and
   anything unknown) downloads.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

log = logging.getLogger("offline_ai.kb.file_server")


# ---------------------------------------------------------------------------
# Content types: extension -> (MIME type, Content-Disposition)
# ---------------------------------------------------------------------------
# "inline" => opens in a browser tab; "attachment" => downloads. Only a
# closed allowlist of browser-renderable types is ever served inline (never
# text/html or image/svg+xml -- those could execute script from a
# user-supplied file); everything else, including docx/doc and unknown
# extensions, downloads as an opaque attachment.

_INLINE = "inline"
_ATTACHMENT = "attachment"

_EXT_TABLE: dict = {
    # documents
    ".pdf": ("application/pdf", _INLINE),
    ".txt": ("text/plain; charset=utf-8", _INLINE),
    # images
    ".png": ("image/png", _INLINE),
    ".jpg": ("image/jpeg", _INLINE),
    ".jpeg": ("image/jpeg", _INLINE),
    ".gif": ("image/gif", _INLINE),
    ".webp": ("image/webp", _INLINE),
    ".bmp": ("image/bmp", _INLINE),
    # video
    ".mp4": ("video/mp4", _INLINE),
    ".webm": ("video/webm", _INLINE),
    ".mov": ("video/quicktime", _INLINE),
    # audio
    ".mp3": ("audio/mpeg", _INLINE),
    ".wav": ("audio/wav", _INLINE),
    ".m4a": ("audio/mp4", _INLINE),
    ".ogg": ("audio/ogg", _INLINE),
    ".oga": ("audio/ogg", _INLINE),
    ".flac": ("audio/flac", _INLINE),
    # downloads (browser can't usefully render these)
    ".docx": (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        _ATTACHMENT,
    ),
    ".doc": ("application/msword", _ATTACHMENT),
}

_DEFAULT = ("application/octet-stream", _ATTACHMENT)


def content_type_and_disposition(filename: str) -> Tuple[str, str]:
    """`(mime_type, 'inline'|'attachment')` for a filename's extension.
    Unknown extensions download as `application/octet-stream`."""
    return _EXT_TABLE.get(Path(filename).suffix.lower(), _DEFAULT)


def guess_content_type(filename: str) -> str:
    """Just the MIME type for a filename (manifest / list view helper)."""
    return content_type_and_disposition(filename)[0]


# ---------------------------------------------------------------------------
# Path-traversal guard
# ---------------------------------------------------------------------------


class PathTraversalError(ValueError):
    """A requested path resolved OUTSIDE the KB store root -- refused."""


def safe_resolve(base_dir, relative) -> Path:
    """Resolve `relative` under `base_dir` and guarantee the result stays
    inside `base_dir`.

    `base_dir/relative` is fully resolved (so `..` segments and symlinks are
    collapsed), then checked for containment. An absolute `relative`, a
    `../../` escape, or a symlink pointing out of the store all resolve
    outside `base_dir` and raise `PathTraversalError`.
    """
    base = Path(base_dir).resolve()
    candidate = (base / relative).resolve()
    if candidate != base and not candidate.is_relative_to(base):
        raise PathTraversalError(
            f"refused: resolved path {candidate} is outside the KB store "
            f"{base} (path-traversal attempt)"
        )
    return candidate


# ---------------------------------------------------------------------------
# The route: GET /api/kb/file/{doc_id}
# ---------------------------------------------------------------------------
# `{doc_id:path}` captures the whole tail so a crafted traversal id reaches
# the handler (and is cleanly rejected) rather than silently 404-ing at the
# router. The manifest lookup is the primary guard (only known doc ids
# resolve to a file); safe_resolve is defence in depth.

router = APIRouter()


@router.get("/file/{doc_id:path}")
def get_kb_file(doc_id: str) -> FileResponse:
    # Imported lazily to avoid an import cycle (kb_service imports this
    # module at load time to mount the router).
    from backend.knowledge_base import kb_service

    kb = kb_service.get_kb()
    try:
        path, record = kb.resolve_original(doc_id)
    except kb_service.DocumentNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PathTraversalError as exc:
        log.warning("KB file server refused a traversal attempt: %s", exc)
        raise HTTPException(status_code=403, detail="forbidden") from exc

    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"original file for document '{doc_id}' is missing on disk",
        )

    media_type, disposition = content_type_and_disposition(record.filename)
    return FileResponse(
        path,
        media_type=media_type,
        filename=record.original_filename,
        content_disposition_type=disposition,
    )
