"""jobs.py -- Storyforge Studio's async job (Task 6.4).

Story authoring (a VLM call), illustration (a per-page Flux batch with base
swaps), narration (an XTTS batch), and PDF layout (reportlab) each run in a
background worker thread so the frontend's progress bar has something real to
poll, carrying a flexible `result` payload (the authored story, the page
illustrations, the narration clips, the PDF download URL). The short-clip
output was removed on 2026-12-08.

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

from backend import config, idle_policy

log = logging.getLogger("offline_ai.atelier.storyforge.jobs")

STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_COMPLETE = "complete"
STATUS_ERROR = "error"

TERMINAL_STATUSES = frozenset({STATUS_COMPLETE, STATUS_ERROR})


@dataclass
class StoryforgeJob:
    """One submission's live state (author / illustrate / narrate / pdf). All
    mutating access holds `_lock`; `to_public()` is a coherent snapshot."""

    id: str
    kind: str  # "author" | "illustrate" | "narrate" | "pdf"
    status: str = STATUS_PENDING
    progress: float = 0.0
    phase: str = ""
    result: Optional[Dict[str, Any]] = None
    error: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def mark_running(self, *, phase: str = "") -> None:
        with self._lock:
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
            self.status = STATUS_COMPLETE
            self.progress = 1.0
            self.result = result
            self.phase = phase or "Done"

    def fail(self, error: str) -> None:
        with self._lock:
            self.status = STATUS_ERROR
            self.error = str(error)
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


def new_job(kind: str, *, meta: Optional[Dict[str, Any]] = None) -> StoryforgeJob:
    return StoryforgeJob(id=f"sf-{uuid.uuid4().hex[:12]}", kind=kind, meta=dict(meta or {}))


_threads: Dict[str, threading.Thread] = {}
_threads_lock = threading.Lock()


def run_in_thread(job: StoryforgeJob, worker: Callable[[], None]) -> threading.Thread:
    """Run `worker()` in a daemon thread bound to `job`, recording any escaped
    exception on the job (defense in depth). Deregisters on exit."""

    def _run() -> None:
        try:
            with idle_policy.get_policy().busy(config.STORYFORGE_PRODUCT_ID):
                worker()
        except Exception as exc:  # noqa: BLE001 -- never let a worker die silently
            log.exception("storyforge job %s (%s) crashed", job.id, job.kind)
            if not job.is_terminal:
                job.fail(f"internal error: {exc}")
        finally:
            with _threads_lock:
                _threads.pop(job.id, None)

    thread = threading.Thread(target=_run, name=f"sf-job-{job.id}", daemon=True)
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
