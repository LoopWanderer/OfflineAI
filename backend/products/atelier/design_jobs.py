"""design_jobs.py -- the background job shared by Brand Designer and Clothes
Designer (added 2026-12-08).

The same shape as `wedding/jobs.py`: one job per submission, mutated in place
under its own lock and stored in the ephemeral `SessionStore` under the
sub-module's product scope, so it is wiped when the user leaves the
sub-module. `result` is a free-form payload (concept JSON, image data URLs).
Pure Python; the model work happens in the worker the service passes in.
"""

from __future__ import annotations

import base64
import io
import logging
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple

from backend import idle_policy, job_context, job_names

log = logging.getLogger("offline_ai.atelier.design_jobs")

STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_COMPLETE = "complete"
STATUS_ERROR = "error"

TERMINAL_STATUSES = frozenset({STATUS_COMPLETE, STATUS_ERROR})


@dataclass
class DesignJob:
    """One submission's live state. All mutation holds `_lock`; `to_public()`
    is a coherent snapshot for the poll endpoint."""

    id: str
    kind: str
    status: str = STATUS_PENDING
    progress: float = 0.0
    phase: str = ""
    result: Optional[Dict[str, Any]] = None
    error: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def mark_running(self, *, phase: str = "") -> None:
        with self._lock:
            if self.status in TERMINAL_STATUSES:
                return  # a stopped job stays stopped
            self.status = STATUS_RUNNING
            if phase:
                self.phase = phase
            self.error = ""

    def update(self, *, progress: Optional[float] = None, phase: str = "") -> None:
        with self._lock:
            if self.status not in TERMINAL_STATUSES:
                self.status = STATUS_RUNNING
            if progress is not None:
                self.progress = max(0.0, min(1.0, float(progress)))
            if phase:
                self.phase = phase

    def update_meta(self, **values: Any) -> None:
        with self._lock:
            self.meta.update(values)

    def complete(self, result: Dict[str, Any], *, phase: str = "") -> None:
        with self._lock:
            if self.status in TERMINAL_STATUSES:
                return
            self.status = STATUS_COMPLETE
            self.progress = 1.0
            self.result = result
            self.phase = phase or "Done"

    def stop(self, why: str) -> None:
        """Cancelled: the page shows `why` at once, while the worker still winds down."""
        with self._lock:
            if self.status not in TERMINAL_STATUSES:
                self.status = STATUS_ERROR
                self.error = why
                self.phase = "Stopped"

    def fail(self, error: str) -> None:
        with self._lock:
            if self.status in TERMINAL_STATUSES:
                return
            self.status = STATUS_ERROR
            # A stopped job ends on whatever its models going away broke.
            self.error = job_context.why_stopped() or str(error)
            self.phase = "Failed"

    @property
    def is_terminal(self) -> bool:
        with self._lock:
            return self.status in TERMINAL_STATUSES

    def to_public(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "id": self.id,
                "kind": self.kind,
                "status": self.status,
                "progress": round(self.progress, 4),
                "phase": self.phase,
                "result": self.result,
                "error": self.error,
                "meta": dict(self.meta),
            }


def new_job(prefix: str, kind: str, *, meta: Optional[Dict[str, Any]] = None) -> DesignJob:
    return DesignJob(id=f"{prefix}-{uuid.uuid4().hex[:12]}", kind=kind, meta=dict(meta or {}))


_threads: Dict[str, threading.Thread] = {}
_threads_lock = threading.Lock()


def run_in_thread(job: DesignJob, worker: Callable[[], None], *, product_id: str,
                  cancel_on_wipe: bool = True) -> threading.Thread:
    """Run `worker()` in a daemon thread bound to `job`; an escaped exception
    fails the job instead of dying silently. `product_id` (Brand Designer or
    Clothes Designer) is held busy while the worker runs, so the idle sweeper
    leaves its models alone (KI-128)."""

    # KI-002: a session wipe of the product, or Release VRAM, cancels the job (`job_context`).
    ticket = job_context.open_ticket(
        product_id, job_id=job.id, cancel_job=lambda: job.stop(ticket.why),
        cancel_on_wipe=cancel_on_wipe, label=job_names.plain_name(product_id, job.kind),
    )

    def _run() -> None:
        try:
            with job_context.bound(ticket), idle_policy.get_policy().busy(product_id):
                worker()
        except job_context.JobCancelledError as exc:
            log.info("atelier design job %s (%s) ended: %s", job.id, job.kind, exc)
            if not job.is_terminal:
                job.fail(str(exc))
        except Exception as exc:  # noqa: BLE001 -- never let a worker die silently
            log.exception("atelier design job %s (%s) crashed", job.id, job.kind)
            if not job.is_terminal:
                job.fail(f"internal error: {exc}")
        finally:
            with _threads_lock:
                _threads.pop(job.id, None)

    thread = threading.Thread(target=_run, name=f"design-job-{job.id}", daemon=True)
    with _threads_lock:
        _threads[job.id] = thread
    thread.start()
    return thread


def join(job_id: str, timeout: Optional[float] = None) -> bool:
    """Wait for a job's worker thread (test helper). True if done."""
    with _threads_lock:
        thread = _threads.get(job_id)
    if thread is None:
        return True
    thread.join(timeout)
    return not thread.is_alive()


def acquire_only(manager, product_id: str, keys, engine_keys) -> dict:
    """Make exactly `keys` resident under `product_id`: if any OTHER engine of
    this sub-module is resident, unload the sub-module first (one engine at a
    time, §7.1). The Model Manager's one-product rule already unloads other
    products."""
    keys = list(keys)
    status = manager.status()
    resident_others = set(status["loaded_models"]) & (set(engine_keys) - set(keys))
    if status["active_product"] == product_id and resident_others:
        log.info("%s: swapping engine -- unloading %s before loading %s",
                 product_id, sorted(resident_others), keys)
        manager.unload_product(product_id)
    return manager.acquire(product_id, keys)


# ===========================================================================
# Uploaded images and downloads
# ===========================================================================

# A generous cap for one uploaded photo (decoded bytes).
MAX_IMAGE_BYTES = 30 * 1024 * 1024


class ImageInputError(ValueError):
    """A malformed or undecodable uploaded image (the service turns it into 422)."""


def decode_image(data_url: str, *, field: str = "image") -> Tuple[bytes, Tuple[int, int]]:
    """Decode a base64 `data:image/...` URL; returns (bytes, (w, h)). A phone photo
    that is stored on its side comes back upright, as a PNG: the callers open the
    bytes themselves and would take it lying down (KI-209). Raises
    ImageInputError for anything that is not a readable image."""
    from PIL import Image, ImageOps, UnidentifiedImageError

    from backend import vlm

    if not isinstance(data_url, str) or not data_url.strip():
        raise ImageInputError(f"{field}: an image is required")
    try:
        data, _mime = vlm.data_url_to_image_bytes(data_url.strip())
    except vlm.MemoryGuardError as exc:
        raise ImageInputError(f"{field}: {exc}") from exc
    if len(data) > MAX_IMAGE_BYTES:
        raise ImageInputError(f"{field}: the image is over {MAX_IMAGE_BYTES // (1024 * 1024)} MB")
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            size = img.size
            if vlm.is_turned(img):
                upright = ImageOps.exif_transpose(img)
                size = upright.size
                buffer = io.BytesIO()
                (upright.convert("RGB") if upright.mode == "CMYK" else upright).save(buffer, format="PNG")
                data = buffer.getvalue()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageInputError(f"{field}: could not decode the image ({exc})") from exc
    return data, size


def data_url(data: bytes, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


def download(data: bytes, filename: str, mime: str) -> Dict[str, Any]:
    return {"filename": filename, "mime": mime, "data_url": data_url(data, mime), "bytes": len(data)}


def safe_filename(name: str, fallback: str = "design") -> str:
    cleaned = "".join(c if c.isalnum() or c in "-_" else "_" for c in (name or "")).strip("_")
    return cleaned[:40] or fallback


# ===========================================================================
# Colour names (Flux understands names, not hex codes)
# ===========================================================================

_NAMED = {
    "black": (20, 20, 20), "charcoal": (54, 54, 60), "grey": (128, 128, 128),
    "silver": (192, 192, 192), "white": (245, 245, 245), "cream": (245, 236, 214),
    "beige": (214, 196, 160), "brown": (120, 72, 40), "tan": (196, 148, 96),
    "red": (210, 40, 40), "burgundy": (120, 24, 40), "coral": (250, 120, 100),
    "pink": (240, 150, 180), "orange": (240, 130, 30), "gold": (200, 160, 60),
    "yellow": (245, 210, 50), "olive": (110, 120, 50), "green": (50, 150, 70),
    "sage green": (160, 180, 140), "forest green": (34, 80, 50), "teal": (20, 128, 128),
    "turquoise": (60, 200, 190), "sky blue": (120, 180, 235), "blue": (40, 90, 220),
    "navy": (20, 34, 80), "purple": (120, 60, 170), "lavender": (190, 170, 230),
}


def _rgb(hex_value: str):
    hex_value = hex_value.strip().lstrip("#")
    return tuple(int(hex_value[i:i + 2], 16) for i in (0, 2, 4))


def colour_name(hex_value: str) -> str:
    """The nearest plain colour name for a hex code ('' if unparseable)."""
    try:
        r, g, b = _rgb(hex_value)
    except (ValueError, IndexError):
        return ""
    best, best_d = "", float("inf")
    for name, (nr, ng, nb) in _NAMED.items():
        # A weighted RGB distance -- good enough to name a swatch.
        d = 2 * (r - nr) ** 2 + 4 * (g - ng) ** 2 + 3 * (b - nb) ** 2
        if d < best_d:
            best, best_d = name, d
    return best
