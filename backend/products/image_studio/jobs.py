"""jobs.py -- Image Studio's stub async job (Task 2.2).

Every mode's form submits into a background job so the frontend's shared
progress bar has something real to poll (`01_PROJECT_DESIGN.md` §4.4: a mode
form pane + a results pane, with a progress bar between them). This module is
the small, generic machinery behind that -- deliberately mirroring the shape
of `backend/products/text_hub/jobs.py`'s `Job` (a thread-safe record the
request handler creates and returns immediately, a background worker that
fills it in, and a poll that reads its live progress) but carrying **images**
instead of essay/novel **sections**, since that is what every Image Studio
mode produces.

Kept standalone rather than sharing `text_hub.jobs` -- the two products'
job shapes differ (sections-with-headings vs. rendered images) and Image
Studio has no reason to import a sibling product's internals.

Design notes (same two hard constraints as `text_hub/jobs.py`):

1. **Background work runs in a dedicated worker THREAD**, not
   `asyncio.create_task` -- a request's event loop does not keep pumping
   task work after the response is returned, so a task-based job would
   stall until the next poll. A thread runs to completion independently.
2. **The Job object is the source of truth**, mutated in place under its own
   lock. `backend/products/image_studio/service.py` stores it in the
   ephemeral `SessionStore` (`record_result`), so it is **wiped when the
   user leaves Image Studio** (`POST /api/session/wipe`) exactly like every
   other transient result -- the "exit-wipe" rule (`01_PROJECT_DESIGN.md`
   §4.4 "Live inputs/outputs are wiped on exit").

Sandbox note (`dev_phases/01_SANDBOX_WORKFLOW.md` §2): every line here is
pure Python (threads, locks, dataclasses) and runs FOR REAL in the sandbox;
there is no engine/model touchpoint in this module at all -- the actual
Flux/ComfyUI render is Tasks 2.3-2.9's job, wired inside `service.py`'s job
*runner*, not here.
"""

from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from backend import idle_policy, job_context, job_names

log = logging.getLogger("offline_ai.image_studio.jobs")

# Job lifecycle: PENDING -> RUNNING -> (COMPLETE | ERROR | CANCELLED).
STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_COMPLETE = "complete"
STATUS_ERROR = "error"
STATUS_CANCELLED = "cancelled"

TERMINAL_STATUSES = frozenset({STATUS_COMPLETE, STATUS_ERROR, STATUS_CANCELLED})


@dataclass
class ImageResult:
    """One rendered output (a Pillow placeholder PNG in the sandbox; a real
    ComfyUI-fetched image from Task 2.3 on). `data_url` embeds the bytes
    directly (base64 `data:image/...`) -- everything Image Studio produces
    is ephemeral and in-memory, so there is no separate file-serving route
    or on-disk footprint to path-traversal-guard."""

    index: int
    filename: str
    mime: str
    data_url: str

    def to_public(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "filename": self.filename,
            "mime": self.mime,
            "data_url": self.data_url,
        }


@dataclass
class ImageJob:
    """One mode submission's live state. All mutating access goes through the
    methods below, which hold `_lock`; `to_public()` returns a consistent
    snapshot for the poll response. The worker thread and the polling request
    handler touch the same object from different threads."""

    id: str
    product_id: str
    mode: str  # e.g. "generate", "inpaint", "tryon", "subject_train", ...
    status: str = STATUS_PENDING
    progress: float = 0.0  # 0..1
    phase: str = ""  # human-readable label, e.g. "Rendering... step 3/6"
    images: List[ImageResult] = field(default_factory=list)
    error: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # -- mutators (thread-safe) ----------------------------------------------

    def mark_running(self, *, phase: str = "") -> None:
        with self._lock:
            if self.status == STATUS_CANCELLED:
                return  # a stopped job stays stopped
            self.status = STATUS_RUNNING
            if phase:
                self.phase = phase
            self.error = ""

    def update_meta(self, **values: Any) -> None:
        """Merge `values` into `meta` under the lock -- the locked counterpart
        to touching `job.meta[...]` directly, so a concurrent `to_public()`
        snapshot never observes a partial update (e.g. a new `loss` paired
        with a stale `epoch`)."""
        with self._lock:
            self.meta.update(values)

    def update(self, *, progress: Optional[float] = None, phase: str = "") -> None:
        with self._lock:
            if self.status not in TERMINAL_STATUSES:
                self.status = STATUS_RUNNING
            if progress is not None:
                self.progress = max(0.0, min(1.0, float(progress)))
            if phase:
                self.phase = phase

    def complete(self, images: List[ImageResult], *, phase: str = "") -> None:
        with self._lock:
            if self.status == STATUS_CANCELLED:
                return  # a stopped job stays stopped
            self.status = STATUS_COMPLETE
            self.progress = 1.0
            self.images = list(images)
            self.phase = phase or "Done"

    def fail(self, error: str) -> None:
        with self._lock:
            if self.status == STATUS_CANCELLED:
                return  # its models went away because it was stopped
            self.status = STATUS_ERROR
            self.error = str(error)
            self.phase = "Failed"

    def cancel(self, why: str = "") -> None:
        """`why`: what the page shows."""
        with self._lock:
            if self.status not in TERMINAL_STATUSES:
                self.status = STATUS_CANCELLED
                self.error = why
                self.phase = "Cancelled"

    # -- snapshot --------------------------------------------------------------

    def to_public(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "id": self.id,
                "product_id": self.product_id,
                "mode": self.mode,
                "status": self.status,
                "progress": round(self.progress, 4),
                "phase": self.phase,
                "images": [img.to_public() for img in self.images],
                "error": self.error,
                "meta": dict(self.meta),
            }

    @property
    def is_terminal(self) -> bool:
        with self._lock:
            return self.status in TERMINAL_STATUSES


def new_job(mode: str, *, product_id: str = "image_studio", meta: Optional[Dict[str, Any]] = None) -> ImageJob:
    """Create a fresh PENDING job with a unique id (`img-<uuid12>`)."""
    return ImageJob(
        id=f"img-{uuid.uuid4().hex[:12]}",
        product_id=product_id,
        mode=mode,
        meta=dict(meta or {}),
    )


# ---------------------------------------------------------------------------
# The worker-thread runner (mirrors text_hub/jobs.py's run_in_thread)
# ---------------------------------------------------------------------------

_threads: Dict[str, threading.Thread] = {}
_threads_lock = threading.Lock()


def run_in_thread(job: ImageJob, worker: Callable[[], None], *,
                  cancel_on_wipe: bool = True, uses_models: bool = True,
                  stop: Optional[Callable[[], Any]] = None) -> threading.Thread:
    """Run `worker()` in a daemon thread bound to `job`. Any exception it lets
    escape is caught and recorded on the job (defense in depth -- the worker
    should already do its own error handling). Deregisters itself on exit.

    `uses_models=False`: a job that runs on the CPU with no model (the
    pan-and-zoom clip). It takes no lease on what its product has loaded, so
    another product can still load while it runs (KI-001).

    `stop`: how to stop a job that runs a program of its own (LoRA training). It
    marks the job cancelled itself, once that program is gone."""

    # KI-002: a session wipe of the product, or Release VRAM, cancels the job (`job_context`).
    ticket = job_context.open_ticket(
        job.product_id, job_id=job.id, cancel_job=stop or (lambda: job.cancel(ticket.why)),
        cancel_on_wipe=cancel_on_wipe, label=job_names.plain_name(job.product_id, job.mode),
        lease_on_start=uses_models,
    )

    def _run() -> None:
        try:
            with job_context.bound(ticket), idle_policy.get_policy().busy(job.product_id):
                worker()
        except job_context.JobCancelledError as exc:
            log.info("image_studio job %s (%s) ended: %s", job.id, job.mode, exc)
            job.cancel(str(exc))
        except Exception as exc:  # noqa: BLE001 -- never let a worker thread die silently
            log.exception("image_studio job %s (%s) worker crashed", job.id, job.mode)
            if not job.is_terminal:
                job.fail(f"internal error: {exc}")
        finally:
            with _threads_lock:
                _threads.pop(job.id, None)

    thread = threading.Thread(target=_run, name=f"image-job-{job.id}", daemon=True)
    with _threads_lock:
        _threads[job.id] = thread
    thread.start()
    return thread


def join(job_id: str, timeout: Optional[float] = None) -> bool:
    """Wait for a job's worker thread (test/demo helper). True if done (or
    never tracked), False if still running after `timeout`."""
    with _threads_lock:
        thread = _threads.get(job_id)
    if thread is None:
        return True
    thread.join(timeout)
    return not thread.is_alive()


def active_job_ids() -> List[str]:
    """The ids of jobs whose worker thread is still running (introspection)."""
    with _threads_lock:
        return [jid for jid, t in _threads.items() if t.is_alive()]
