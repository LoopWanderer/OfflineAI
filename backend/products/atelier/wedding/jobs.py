"""jobs.py -- Wedding's async job (Task 6.5).

Plan authoring (a VLM call), invitation rendering (Flux + Pillow), photo tools (a
reused Image Studio recipe), and song generation (ACE-Step) each run in a
background worker thread so the frontend's progress bar has something real to
poll -- the same pattern as `language_teacher/jobs.py`, carrying a flexible
`result` payload (the authored plan, the invitation data URL, the retouched
photo, the song download).

The job object is the source of truth, mutated in place under its own lock; the
service stores it in the ephemeral `SessionStore` so it is wiped when the user
leaves the sub-module (the exit-wipe rule). Pure Python -- runs for real in the
sandbox; the model touchpoints live in the worker the service passes in.
"""

from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

from backend import config, idle_policy, job_context, job_names

log = logging.getLogger("offline_ai.atelier.wedding.jobs")

STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_COMPLETE = "complete"
STATUS_ERROR = "error"

TERMINAL_STATUSES = frozenset({STATUS_COMPLETE, STATUS_ERROR})


@dataclass
class WeddingJob:
    """One submission's live state (plan / invitation / photo / music). All
    mutating access holds `_lock`; `to_public()` is a coherent snapshot."""

    id: str
    kind: str  # "plan" | "invitation" | "photo" | "music"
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


def new_job(kind: str, *, meta: Optional[Dict[str, Any]] = None) -> WeddingJob:
    return WeddingJob(id=f"wed-{uuid.uuid4().hex[:12]}", kind=kind, meta=dict(meta or {}))


_threads: Dict[str, threading.Thread] = {}
_threads_lock = threading.Lock()


def run_in_thread(job: WeddingJob, worker: Callable[[], None], *,
                  cancel_on_wipe: bool = True) -> threading.Thread:
    """Run `worker()` in a daemon thread bound to `job`, recording any escaped
    exception on the job (defense in depth). Deregisters on exit."""

    # KI-002: a session wipe of the product, or Release VRAM, cancels the job (`job_context`).
    ticket = job_context.open_ticket(
        config.WEDDING_PRODUCT_ID, job_id=job.id, cancel_job=lambda: job.stop(ticket.why),
        cancel_on_wipe=cancel_on_wipe, label=job_names.plain_name(config.WEDDING_PRODUCT_ID, job.kind),
    )

    def _run() -> None:
        try:
            with job_context.bound(ticket), idle_policy.get_policy().busy(config.WEDDING_PRODUCT_ID):
                worker()
        except job_context.JobCancelledError as exc:
            log.info("wedding job %s (%s) ended: %s", job.id, job.kind, exc)
            if not job.is_terminal:
                job.fail(str(exc))
        except Exception as exc:  # noqa: BLE001 -- never let a worker die silently
            log.exception("wedding job %s (%s) crashed", job.id, job.kind)
            if not job.is_terminal:
                job.fail(f"internal error: {exc}")
        finally:
            with _threads_lock:
                _threads.pop(job.id, None)

    thread = threading.Thread(target=_run, name=f"wed-job-{job.id}", daemon=True)
    with _threads_lock:
        _threads[job.id] = thread
    thread.start()
    return thread


def join(job_id: str, timeout: Optional[float] = None) -> bool:
    """Wait for a job's worker thread (test/demo helper). True if done."""
    with _threads_lock:
        thread = _threads.get(job_id)
    if thread is None:
        return True
    thread.join(timeout)
    return not thread.is_alive()
