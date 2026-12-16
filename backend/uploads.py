"""uploads.py -- file uploads that are capped and go straight to disk (KI-033, KI-048).

A multipart upload used to be read whole into memory, on the event loop, and only
then checked against a cap (or never). Two pieces fix that:

  CappedUploadRoute  an APIRoute class that refuses a request over its cap with a
                     413 and a plain message: at once when the browser declares the
                     size (they all do), else as soon as the body passes the cap.
                     FastAPI itself spools the body to a temp file as it arrives.
  save_stream        copies that temp file to its place in pieces, counting as it
                     goes. Call it in a worker thread.

Starlette deletes its temp file when the request ends.
"""

from __future__ import annotations

import errno
from pathlib import Path
from typing import BinaryIO, Callable, Optional

from fastapi import HTTPException, Request
from fastapi.routing import APIRoute

_PIECE = 1024 * 1024
# What a form adds around its one file: boundaries, headers, a few text fields.
_FORM_EXTRA = 1024 * 1024

DISK_FULL = "The disk is full: free some space and try again."


class UploadTooLargeError(ValueError):
    """The file is over its cap. The text is for the user."""


def size_text(limit: int) -> str:
    """`limit` bytes as the user would say it: "4 GB", "512 MB"."""
    for unit, name in ((1024 ** 3, "GB"), (1024 ** 2, "MB"), (1024, "KB")):
        if limit >= unit:
            return f"{limit / unit:.4g} {name}"
    return f"{limit} bytes"


def too_large(limit: int, name: str = "") -> str:
    who = f"'{name}'" if name else "This file"
    return f"{who} is too large: the limit is {size_text(limit)} per file."


def capped_route(limit: Callable[[], int]) -> type[APIRoute]:
    """The route class for an upload of at most `limit()` bytes (read per request,
    so a changed config value counts)."""

    class CappedUploadRoute(APIRoute):
        def get_route_handler(self):
            handle = super().get_route_handler()

            async def capped(request: Request):
                cap = limit()
                refusal = HTTPException(status_code=413, detail=too_large(cap))
                declared = request.headers.get("content-length", "")
                if declared.isdigit() and int(declared) > cap + _FORM_EXTRA:
                    raise refusal
                received = 0
                receive = request.receive

                async def counted():
                    nonlocal received
                    message = await receive()
                    received += len(message.get("body", b""))
                    if received > cap + _FORM_EXTRA:
                        raise refusal
                    return message

                try:
                    return await handle(Request(request.scope, counted, request._send))
                except OSError as exc:
                    if exc.errno == errno.ENOSPC:
                        raise HTTPException(status_code=507, detail=DISK_FULL) from exc
                    raise

            return capped

    return CappedUploadRoute


def save_stream(source: BinaryIO, dest: Path, *, limit: Optional[int] = None,
                name: str = "") -> int:
    """Copy `source` to `dest` in pieces; returns the size. Over `limit` it raises
    `UploadTooLargeError`. On any failure nothing stays at `dest`."""
    total = 0
    try:
        with open(dest, "wb") as out:
            while piece := source.read(_PIECE):
                total += len(piece)
                if limit is not None and total > limit:
                    raise UploadTooLargeError(too_large(limit, name))
                out.write(piece)
    except BaseException:
        Path(dest).unlink(missing_ok=True)
        raise
    return total
