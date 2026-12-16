"""host_memory.py -- give a model's RAM back to the system once it is unloaded.

KI-195: on Linux the C library keeps the memory that Python frees and takes new
memory for the next model. Going back and forth between speech (XTTS-v2) and
transcription (whisper) grew the app by 2 to 3.5 GB each time, until the system
ended it at 30 GB. `malloc_trim` hands the free part back: measured on machine 3,
14.7 GB became 2.5 GB.
"""

from __future__ import annotations

import ctypes
import gc
import logging
import sys

log = logging.getLogger("offline_ai.host_memory")


def _malloc_trim():
    """glibc's `malloc_trim`, or None where there is none (Windows, macOS, musl)."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        return ctypes.CDLL(None).malloc_trim
    except (OSError, AttributeError):
        return None


def give_back() -> bool:
    """Return freed memory to the system. Never raises; False where it can't be done."""
    trim = _malloc_trim()
    if trim is None:
        return False
    try:
        gc.collect()  # a model often hangs in a reference cycle
        trim(0)
        return True
    except Exception:  # noqa: BLE001 -- tidying up must never stop an unload
        log.debug("malloc_trim failed", exc_info=True)
        return False
