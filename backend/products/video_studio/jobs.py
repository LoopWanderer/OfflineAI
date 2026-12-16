"""jobs.py -- Video Studio's pollable render job with step progress + ETA (Task 7.1).

A clip takes from seconds to several minutes (`01_PROJECT_DESIGN.md` §6.4), so every
Video Studio tool (Face Swap, Upscale, Style) returns immediately with a job id the
frontend polls for **step progress and an ETA**. This module is the thread-safe
job record behind that -- the same shape as `image_studio/jobs.py`'s `ImageJob`
(a record the request handler creates and returns, a background worker that fills
it in, a poll that reads its live state) but carrying a **video clip** result and
an **ETA** derived from the steps' cadence.

The ETA is honest and self-correcting: the job stamps `started_at` (monotonic
clock) when the first step lands, then on each step estimates the
remaining time from the observed per-step rate -- `eta_seconds = per_step *
(total_steps - step)`. Before the first step it is None (unknown). This needs no
model of an engine's speed; it measures the real cadence of whatever engine is running
(mock or real).

Sandbox note (`dev_phases/01_SANDBOX_WORKFLOW.md`): every line here is pure
Python (threads, locks, dataclasses, a monotonic clock) and runs FOR REAL in the
sandbox -- there is no engine touchpoint in this module. The clock is injectable
so tests assert the ETA math deterministically.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from backend import idle_policy, job_context, job_names

log = logging.getLogger("offline_ai.video_studio.jobs")

# Job lifecycle: PENDING -> RUNNING -> (COMPLETE | ERROR | CANCELLED).
STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_COMPLETE = "complete"
STATUS_ERROR = "error"
STATUS_CANCELLED = "cancelled"

TERMINAL_STATUSES = frozenset({STATUS_COMPLETE, STATUS_ERROR, STATUS_CANCELLED})


@dataclass
class ClipResult:
    """One rendered clip. `data_url` embeds the bytes (base64 `data:video/...`
    or `data:image/...`) for the inline player; `download_name` + `download_url`
    point at the on-disk copy the download route streams (mp4 on real hardware;
    an animated WebP/GIF from the sandbox mock). `mime` drives whether the
    frontend renders a `<video>` (video/*) or an `<img>` (animated image/*)."""

    filename: str
    mime: str
    data_url: str
    seconds: float
    fps: int
    frames: int
    download_url: str = ""
    download_name: str = ""

    def to_public(self) -> Dict[str, Any]:
        return {
            "filename": self.filename,
            "mime": self.mime,
            "data_url": self.data_url,
            "seconds": round(self.seconds, 3),
            "fps": self.fps,
            "frames": self.frames,
            "download_url": self.download_url,
            "download_name": self.download_name or self.filename,
        }


@dataclass
class VideoJob:
    """One generation submission's live state. All mutating access goes through
    the methods below (which hold `_lock`); `to_public()` returns a coherent
    snapshot for the poll. The worker thread and the polling request handler
    touch the same object from different threads."""

    id: str
    product_id: str
    mode: str  # "t2v" | "i2v" | "v2v"
    status: str = STATUS_PENDING
    progress: float = 0.0  # 0..1 across the sampler steps
    step: int = 0
    total_steps: int = 0
    phase: str = ""
    clips: List[ClipResult] = field(default_factory=list)
    error: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)
    _clock: Callable[[], float] = field(default=time.monotonic, repr=False)
    _started_at: Optional[float] = field(default=None, repr=False)
    # KI-154: a job that makes several passes over the frames (the video face
    # swap) times its ETA per pass, from the first step seen in the pass.
    _pass_started_at: Optional[float] = field(default=None, repr=False)
    _pass_first_step: int = field(default=0, repr=False)
    _eta_seconds: Optional[float] = field(default=None, repr=False)
    _elapsed_at_complete: Optional[float] = field(default=None, repr=False)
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
        with self._lock:
            self.meta.update(values)

    def set_total_steps(self, total: int) -> None:
        with self._lock:
            self.total_steps = int(total)

    def begin_timing(self) -> None:
        """Anchor the ETA clock at the START of sampling (the ComfyUI 'start'
        event / the mock's synthetic start), so step 1's ETA already reflects
        real elapsed compute -- NOT the earlier model-swap time. Idempotent."""
        with self._lock:
            if self._started_at is None:
                self._started_at = self._clock()

    def begin_pass(self, first_step: int) -> None:
        """A new pass over the frames begins at `first_step` (KI-154: the video
        face swap's passes). Its ETA restarts: it is measured on this pass's own
        cadence, from now and this step on. The elapsed time still counts from
        the job's start."""
        with self._lock:
            now = self._clock()
            self._pass_started_at = now
            self._pass_first_step = int(first_step)
            if self._started_at is None:
                self._started_at = now
            self._eta_seconds = None

    def step_progress(self, step: int, total: int, *, phase: str = "") -> None:
        """Advance the sampler step, recompute progress + ETA from the observed
        per-step cadence, and (on the first step) stamp the start time. Within a
        pass (`begin_pass`) the cadence is the pass's own."""
        with self._lock:
            if self.status not in TERMINAL_STATUSES:
                self.status = STATUS_RUNNING
            self.step = int(step)
            if total:
                self.total_steps = int(total)
            total = self.total_steps
            now = self._clock()
            if self._started_at is None and step >= 1:
                self._started_at = now
            if total > 0:
                self.progress = max(0.0, min(1.0, self.step / float(total)))
            # ETA from the measured cadence: time since the first step / steps
            # taken so far, scaled by the steps remaining.
            if self._pass_started_at is not None:
                done = self.step - self._pass_first_step
                if total and self.step >= total:
                    self._eta_seconds = 0.0
                elif done >= 1:
                    per_step = max(0.0, now - self._pass_started_at) / float(done)
                    self._eta_seconds = per_step * float(total - self.step)
            elif self._started_at is not None and self.step >= 1 and total > self.step:
                elapsed = max(0.0, now - self._started_at)
                per_step = elapsed / float(self.step)
                self._eta_seconds = per_step * float(total - self.step)
            elif total and self.step >= total:
                self._eta_seconds = 0.0
            if phase:
                self.phase = phase

    def update(self, *, phase: str = "") -> None:
        with self._lock:
            if self.status not in TERMINAL_STATUSES and phase:
                self.phase = phase

    def complete(self, clips: List[ClipResult], *, phase: str = "") -> None:
        with self._lock:
            if self.status == STATUS_CANCELLED:
                return  # a stopped job stays stopped
            self.status = STATUS_COMPLETE
            self.progress = 1.0
            self.clips = list(clips)
            self.phase = phase or "Done"
            self._eta_seconds = 0.0
            if self._started_at is not None:
                self._elapsed_at_complete = max(0.0, self._clock() - self._started_at)

    def fail(self, error: str) -> None:
        with self._lock:
            if self.status == STATUS_CANCELLED:
                return  # its models went away because it was stopped
            self.status = STATUS_ERROR
            self.error = str(error)
            self.phase = "Failed"
            self._eta_seconds = None

    def cancel(self, why: str = "") -> None:
        """`why`: what the page shows."""
        with self._lock:
            if self.status not in TERMINAL_STATUSES:
                self.status = STATUS_CANCELLED
                self.error = why
                self.phase = "Cancelled"
                self._eta_seconds = None

    # -- snapshot --------------------------------------------------------------

    def to_public(self) -> Dict[str, Any]:
        with self._lock:
            elapsed = None
            if self._elapsed_at_complete is not None:
                elapsed = self._elapsed_at_complete
            elif self._started_at is not None:
                elapsed = max(0.0, self._clock() - self._started_at)
            return {
                "id": self.id,
                "product_id": self.product_id,
                "mode": self.mode,
                "status": self.status,
                "progress": round(self.progress, 4),
                "step": self.step,
                "total_steps": self.total_steps,
                "phase": self.phase,
                "eta_seconds": None if self._eta_seconds is None else round(self._eta_seconds, 1),
                "elapsed_seconds": None if elapsed is None else round(elapsed, 1),
                "clips": [clip.to_public() for clip in self.clips],
                "error": self.error,
                "meta": dict(self.meta),
            }

    @property
    def is_terminal(self) -> bool:
        with self._lock:
            return self.status in TERMINAL_STATUSES


def new_job(
    mode: str,
    *,
    product_id: str = "video_studio",
    meta: Optional[Dict[str, Any]] = None,
    clock: Callable[[], float] = time.monotonic,
) -> VideoJob:
    """Create a fresh PENDING job with a unique id (`vid-<uuid12>`)."""
    return VideoJob(
        id=f"vid-{uuid.uuid4().hex[:12]}",
        product_id=product_id,
        mode=mode,
        meta=dict(meta or {}),
        _clock=clock,
    )


# ---------------------------------------------------------------------------
# The worker-thread runner (mirrors image_studio/jobs.py's run_in_thread)
# ---------------------------------------------------------------------------

_threads: Dict[str, threading.Thread] = {}
_threads_lock = threading.Lock()


def run_in_thread(job: VideoJob, worker: Callable[[], None], *,
                  cancel_on_wipe: bool = True, uses_models: bool = True) -> threading.Thread:
    """Run `worker()` in a daemon thread bound to `job`. Any exception it lets
    escape is caught and recorded on the job. Deregisters itself on exit.

    `uses_models=False`: a job that runs on the CPU with no model (Style's
    filters). It takes no lease on what its product has loaded, so another
    product can still load while it runs (KI-001)."""

    # KI-002: a session wipe of the product, or Release VRAM, cancels the job (`job_context`).
    ticket = job_context.open_ticket(
        job.product_id, job_id=job.id, cancel_job=lambda: job.cancel(ticket.why),
        cancel_on_wipe=cancel_on_wipe, label=job_names.plain_name(job.product_id, job.mode),
        lease_on_start=uses_models,
    )

    def _run() -> None:
        try:
            with job_context.bound(ticket), idle_policy.get_policy().busy(job.product_id):
                worker()
        except job_context.JobCancelledError as exc:
            log.info("video_studio job %s (%s) ended: %s", job.id, job.mode, exc)
            job.cancel(str(exc))
        except Exception as exc:  # noqa: BLE001 -- never let a worker thread die silently
            log.exception("video_studio job %s (%s) worker crashed", job.id, job.mode)
            if not job.is_terminal:
                job.fail(f"internal error: {exc}")
        finally:
            with _threads_lock:
                _threads.pop(job.id, None)

    thread = threading.Thread(target=_run, name=f"video-job-{job.id}", daemon=True)
    with _threads_lock:
        _threads[job.id] = thread
    thread.start()
    return thread


def join(job_id: str, timeout: Optional[float] = None) -> bool:
    """Wait for a job's worker thread (test/demo helper). True if done (or never
    tracked), False if still running after `timeout`."""
    with _threads_lock:
        thread = _threads.get(job_id)
    if thread is None:
        return True
    thread.join(timeout)
    return not thread.is_alive()


def active_job_ids() -> List[str]:
    with _threads_lock:
        return [jid for jid, t in _threads.items() if t.is_alive()]
