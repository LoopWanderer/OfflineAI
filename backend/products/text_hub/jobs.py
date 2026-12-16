"""jobs.py -- the Text Hub async-job framework (Task 1.5).

Service-style writers (Essay now, Novel in Task 1.6) don't finish in one HTTP
round-trip -- an essay is drafted section by section, and the frontend shows
"which section is being written" while it runs (`01_PROJECT_DESIGN.md` §3.4:
"a book builds chapter by chapter with a progress view"). This module is the
small, generic machinery behind that: a thread-safe **Job** record the request
handler creates and returns immediately, a background **worker** that fills it
in, and a `GET /api/text_hub/job/{id}` poll that reads its live progress.

Design (deliberately minimal, and shaped by two hard constraints):

1. **Background work runs in a dedicated worker THREAD**, each with its own
   `asyncio.run(...)` loop -- NOT `asyncio.create_task` on the request loop.
   Starlette's `TestClient` (and, more subtly, the way a returned
   `StreamingResponse`/JSON response ends the request scope) does not keep
   pumping tasks spawned with `create_task` after the handler returns, so the
   job would stall until the next request. A worker thread is independent of
   the request loop, runs to completion regardless, and is trivially
   joinable in tests. The essay pipeline itself is `async` (it awaits the VLM
   client), so the worker just does `asyncio.run(coro)`.

2. **The Job object itself is the source of truth**, mutated in place under
   its own lock. The route stores it in the ephemeral SessionStore
   (`record_result`, so it is WIPED on page exit with everything else -- the
   privacy rule), the poll reads `to_public()`, and the worker updates it as
   sections complete. Because the store hands back the SAME object reference,
   no copying or re-storing is needed between updates.

Cancellation is cooperative and tied to the session lifecycle WITHOUT any
new hook in `session.py`: the worker is handed a `should_continue()` predicate
(the route wires it to "is my Job still the one stored under my id?"), so when
the user leaves the product and the session is wiped, the Job is dropped from
the store, `should_continue()` goes False, and the worker stops at the next
section boundary. Nothing here ever touches disk -- jobs live and die in memory.

Sandbox note (`dev_phases/01_SANDBOX_WORKFLOW.md` §2): every line here is pure
Python (threads, locks, dataclasses) and runs FOR REAL in the sandbox; there
is no engine/model touchpoint in this module at all.
"""

from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from backend import idle_policy, job_context, job_names

log = logging.getLogger("offline_ai.text_hub.jobs")

# Job lifecycle states. A job goes PENDING -> RUNNING -> (COMPLETE | ERROR |
# CANCELLED). A revision moves a COMPLETE job back to RUNNING and then to
# COMPLETE again (the same job id -- the frontend keeps polling it).
STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_COMPLETE = "complete"
STATUS_ERROR = "error"
STATUS_CANCELLED = "cancelled"

TERMINAL_STATUSES = frozenset({STATUS_COMPLETE, STATUS_ERROR, STATUS_CANCELLED})

# Per-section progress states (what a "which section is being written" row
# shows). PENDING -> WRITING -> DONE for each planned section.
SECTION_PENDING = "pending"
SECTION_WRITING = "writing"
SECTION_DONE = "done"


@dataclass
class Job:
    """One background job's live state. All mutating access goes through the
    methods below, which hold `_lock`; `to_public()` returns a consistent
    snapshot for the poll response. The worker thread and the polling request
    handler touch the same object from different threads, so the lock is what
    makes the progress readout coherent."""

    id: str
    product_id: str
    kind: str  # "essay" (Novel reuses this framework in Task 1.6)
    status: str = STATUS_PENDING
    stage: str = ""  # "" | "outline" | "sections" | "assembling" | "complete" | "revising"
    phase: str = ""  # human-readable label, e.g. "Writing section 2 of 5: Causes"
    current: int = 0  # 1-based index of the section being written (0 = not yet)
    total: int = 0  # sections planned (0 until the outline is drafted)
    sections: List[Dict[str, Any]] = field(default_factory=list)
    result: Optional[Dict[str, Any]] = None
    error: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    # An opaque in-memory ARTIFACT the producer stashes for follow-up work
    # (Essay stows its internal `writers.EssayResult` here so a revision can
    # rebuild the same prompts). It is NEVER serialized into `to_public()` --
    # only the public `result` dict is. Because it rides on the Job (stored in
    # the session exactly once, at submit), it is dropped ATOMICALLY when the
    # session is wiped -- no second session key that a wipe could race.
    _artifact: Any = field(default=None, repr=False, compare=False)

    # -- mutators (thread-safe) ----------------------------------------------

    def mark_running(self, *, stage: str = "", phase: str = "") -> None:
        with self._lock:
            if self.status == STATUS_CANCELLED:
                return  # a stopped job stays stopped
            self.status = STATUS_RUNNING
            if stage:
                self.stage = stage
            if phase:
                self.phase = phase
            self.error = ""

    def reopen(self, *, stage: str = "", phase: str = "") -> bool:
        """Put a finished job back to running for follow-up work on its result
        (an essay revision). False, and nothing changes, while it is still at
        work: one piece of work at a time. The caller must end it with
        `complete()` on every way out."""
        with self._lock:
            if self.status not in TERMINAL_STATUSES:
                return False
            self.status = STATUS_RUNNING
            self.stage = stage
            self.phase = phase
            self.error = ""
            return True

    def set_plan(self, sections: List[Dict[str, Any]]) -> None:
        """Record the planned sections (from the outline). Each entry is
        `{index, heading, status}`; status starts PENDING."""
        with self._lock:
            self.sections = [
                {
                    "index": int(s["index"]),
                    "heading": str(s["heading"]),
                    "status": s.get("status", SECTION_PENDING),
                }
                for s in sections
            ]
            self.total = len(self.sections)

    def set_notes(self, notes: List[str]) -> None:
        """What the page tells the user about the result (`meta.notes`)."""
        with self._lock:
            self.meta = {**self.meta, "notes": list(notes)}

    def set_stage(self, stage: str, *, phase: str = "") -> None:
        with self._lock:
            self.stage = stage
            if phase:
                self.phase = phase

    def mark_section(self, index: int, status: str, *, phase: str = "") -> None:
        """Set section `index` (1-based) to `status` and, for WRITING, record
        it as the `current` section (drives the "writing section N" readout)."""
        with self._lock:
            if status == SECTION_WRITING:
                self.current = index
                self.stage = "sections"
            for section in self.sections:
                if section["index"] == index:
                    section["status"] = status
                    break
            if phase:
                self.phase = phase

    def checkpoint(self, result: Dict[str, Any], *, phase: str = "") -> None:
        """Publish a PARTIAL result WITHOUT ending the job (Task 1.6). A
        long-book novel writes incrementally -- each finished chapter updates
        `result` so a poll mid-run sees (and can download) the draft-so-far --
        while `status` stays RUNNING. `complete()` publishes the final result
        and flips the job terminal. Never touches per-section statuses (the
        worker drives those via `mark_section`)."""
        with self._lock:
            self.result = result
            if phase:
                self.phase = phase

    def complete(self, result: Dict[str, Any], *, phase: str = "") -> None:
        with self._lock:
            if self.status == STATUS_CANCELLED:
                return  # a stopped job stays stopped
            self.result = result
            self.status = STATUS_COMPLETE
            self.stage = "complete"
            self.phase = phase or "Done"
            # A finished essay: every planned section is written.
            for section in self.sections:
                section["status"] = SECTION_DONE

    def set_artifact(self, artifact: Any) -> None:
        """Stash the opaque in-memory artifact (see `_artifact`)."""
        with self._lock:
            self._artifact = artifact

    def get_artifact(self) -> Any:
        with self._lock:
            return self._artifact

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

    # -- snapshot ------------------------------------------------------------

    def to_public(self) -> Dict[str, Any]:
        """A consistent snapshot for the `GET /job/{id}` response."""
        with self._lock:
            return {
                "id": self.id,
                "kind": self.kind,
                "product_id": self.product_id,
                "status": self.status,
                "stage": self.stage,
                "phase": self.phase,
                "current": self.current,
                "total": self.total,
                "sections": [dict(s) for s in self.sections],
                "result": self.result,
                "error": self.error,
                "meta": dict(self.meta),
            }

    @property
    def is_terminal(self) -> bool:
        with self._lock:
            return self.status in TERMINAL_STATUSES


def new_job(product_id: str, kind: str, meta: Optional[Dict[str, Any]] = None) -> Job:
    """Create a fresh PENDING job with a unique id (`<kind>-<uuid12>`)."""
    return Job(
        id=f"{kind}-{uuid.uuid4().hex[:12]}",
        product_id=product_id,
        kind=kind,
        meta=dict(meta or {}),
    )


# ---------------------------------------------------------------------------
# The worker-thread runner
# ---------------------------------------------------------------------------
# A tiny registry of the LIVE job threads, so tests (and a demo) can join a
# job to a deterministic terminal state, and so the app can see how many are
# in flight. It holds Thread objects only -- never Job content -- and each
# thread removes itself on completion, so nothing accumulates.

_threads: Dict[str, threading.Thread] = {}
_threads_lock = threading.Lock()


def run_in_thread(job: Job, worker: Callable[[], None], *,
                  cancel_on_wipe: bool = True) -> threading.Thread:
    """Run `worker()` in a daemon thread bound to `job`. `worker` is expected
    to drive `job` to a terminal state; any exception it lets escape is caught
    and recorded on the job (defense in depth -- the worker should already do
    its own error handling). The thread deregisters itself on exit."""

    # KI-002: a session wipe of the product, or Release VRAM, cancels the job (`job_context`).
    ticket = job_context.open_ticket(
        job.product_id, job_id=job.id, cancel_job=lambda: job.cancel(ticket.why),
        cancel_on_wipe=cancel_on_wipe, label=job_names.plain_name(job.product_id, job.kind),
    )

    def _run() -> None:
        try:
            with job_context.bound(ticket), idle_policy.get_policy().busy(job.product_id):
                worker()
        except job_context.JobCancelledError as exc:
            log.info("job %s ended: %s", job.id, exc)
            job.cancel(str(exc))
        except Exception as exc:  # noqa: BLE001 -- never let a worker thread die silently
            log.exception("job %s worker crashed", job.id)
            if not job.is_terminal:
                job.fail(f"internal error: {exc}")
        finally:
            with _threads_lock:
                _threads.pop(job.id, None)

    thread = threading.Thread(target=_run, name=f"job-{job.id}", daemon=True)
    with _threads_lock:
        _threads[job.id] = thread
    thread.start()
    return thread


def join(job_id: str, timeout: Optional[float] = None) -> bool:
    """Wait for a job's worker thread to finish (test / demo helper). Returns
    True if the thread is done (or was never tracked), False if it is still
    running after `timeout`."""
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
