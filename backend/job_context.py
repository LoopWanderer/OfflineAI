"""job_context.py -- the running jobs a session wipe cancels (KI-002).

Every product runs its long jobs on worker threads (`jobs.run_in_thread` in
each product). Before this module a session wipe dropped the session's memory
and temp folder but left those threads running: they went on using the GPU,
wrote their results back into the wiped session (recreating its temp folder),
and a later step could evict the models of whatever the user opened next.

The owner's rule (2026-12-12): a session wipe cancels any running job of that
product at once, frees the GPU and discards everything the job produced.

How it works:

- A product's runner opens a `JobTicket` for each job (`open_ticket`) and runs
  the worker inside `bound(ticket)`, which ties the ticket to the worker
  thread. `SessionStore.wipe(product_id)` calls `cancel_product(product_id)`
  first, which marks every open ticket of that product cancelled and calls
  each job's own `cancel()`, so its status reads "cancelled" at once.
- A cancelled job stops at the next checkpoint: `check_cancelled()` raises
  `JobCancelledError` in the worker's thread. The session store calls it
  before any write (so a late result never lands in the next session), the
  Model Manager before any load (so a late step never evicts the next
  product's models), and the ComfyUI driver while it waits on a run (so the
  GPU work stops; in real mode it also interrupts ComfyUI's running prompt).
- When the worker ends, `bound()` deletes whatever the job left in its
  product's temp folder if no new session of that product has started.

LoRA training opts out (`cancel_on_wipe=False`): it is designed to run
overnight after the page is closed (Task 2.7). So does the Knowledge Base's
ingestion, which goes on after its page is left (KI-142); it opens a ticket
only so the Model Manager leases its models (KI-001).

The Model Manager also uses the tickets for its leases (KI-001): from a job's
start to its end, nothing else may unload the models it uses
(`add_job_hooks`).

The Release VRAM button stops jobs the same way (`cancel_all`, the owner's answer O,
2026-12-15), on every page at once and including the two kinds above: its
question is "Stop it and free the GPU?". The page stays open there, so a stopped
job says why (`JobTicket.why`). The app's own stop uses it too (KI-034).

The Cancel button beside a job's progress bar stops that job alone (`cancel_job`, the
owner's answer P, 2026-12-16). Its models stay loaded, so whatever waits on one has to
end by itself: a reply from the chat model is broken off (`vlm.py`), ComfyUI is
interrupted, and a call that can't be broken off runs inside `uninterruptible`.

This module imports nothing from the app, so the session store, the Model
Manager and the ComfyUI driver can all use it without an import cycle.
"""

from __future__ import annotations

import contextlib
import itertools
import logging
import threading
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional

log = logging.getLogger("offline_ai.job_context")


# What a job says once it was stopped.
WIPED = "Stopped: the page was left."
RELEASED = "Stopped: Release VRAM freed the GPU."
CLOSED = "Stopped: the app was closed."
CANCELLED = "Stopped: you cancelled it."


class JobCancelledError(BaseException):
    """Raised in a job's worker thread once it was cancelled (a session wipe, Release
    VRAM, or its Cancel button). Its text is for the user.

    Not an `Exception`, like asyncio's own: a step that goes on without what failed (a
    render without the room's description) must not go on when the job was stopped."""


@dataclass(eq=False)
class JobTicket:
    """One running job: its product, how to mark it cancelled, and whether a
    wipe has cancelled it."""

    product_id: str
    job_id: str = ""
    cancel_job: Optional[Callable[[], None]] = None
    cancel_on_wipe: bool = True
    # What the user would call it, from `job_names.plain_name()`: "the Video
    # Studio face swap". The busy message quotes it (B8, the owner 2026-12-15).
    label: str = ""
    # KI-001: lease what its product has resident when the job starts (a
    # product's request handler loads the models just before its job).
    lease_on_start: bool = True
    number: int = 0
    why: str = ""  # once cancelled: the reason, for the user
    cancelled: threading.Event = field(default_factory=threading.Event)
    on_cancel: List[Callable[[], None]] = field(default_factory=list)
    # Inside `uninterruptible`: what to tell the user about the wait. `finishing`: the
    # user cancelled it there, and the call is still running.
    cannot_stop: Optional[str] = None
    finishing: bool = False

    @property
    def is_cancelled(self) -> bool:
        return self.cancelled.is_set()

    @property
    def description(self) -> str:
        return self.label or "another job"  # never an internal id (B8)


_lock = threading.Lock()
_open: Dict[int, JobTicket] = {}
_counter = itertools.count(1)
_local = threading.local()
# Called after a cancelled job's worker ends, with its product id (the session
# store registers the temp-folder cleanup here).
_after_cancelled: List[Callable[[str], None]] = []
# Called with the ticket when a job's worker starts and when it ends (the
# Model Manager leases the job's models here, KI-001).
_on_start: List[Callable[[JobTicket], None]] = []
_on_end: List[Callable[[JobTicket], None]] = []


def open_ticket(
    product_id: str,
    *,
    job_id: str = "",
    cancel_job: Optional[Callable[[], None]] = None,
    cancel_on_wipe: bool = True,
    label: str = "",
    lease_on_start: bool = True,
) -> JobTicket:
    """Register a job that is about to start. Call it before the worker thread
    starts, so a wipe in between still finds it."""
    ticket = JobTicket(
        product_id=product_id, job_id=job_id, cancel_job=cancel_job,
        cancel_on_wipe=cancel_on_wipe, label=label, lease_on_start=lease_on_start,
        number=next(_counter),
    )
    with _lock:
        _open[ticket.number] = ticket
    return ticket


def close_ticket(ticket: JobTicket) -> None:
    with _lock:
        _open.pop(ticket.number, None)


def current() -> Optional[JobTicket]:
    """The ticket of the job this thread is running, if any."""
    return getattr(_local, "ticket", None)


def check_cancelled() -> None:
    """Raise `JobCancelledError` if this thread runs a job that was cancelled.
    A no-op anywhere else (request handlers, tests, scripts)."""
    ticket = current()
    if ticket is not None and ticket.is_cancelled:
        raise JobCancelledError(ticket.why)


def why_stopped() -> str:
    """Why this thread's job was cancelled; "" if it wasn't (or there is none). A
    cancelled job often ends on an error that is only its own models going away."""
    ticket = current()
    return ticket.why if ticket is not None and ticket.is_cancelled else ""


def on_cancel(callback: Callable[[], None]) -> Callable[[], None]:
    """Register `callback` to run if this thread's job is cancelled (the
    ComfyUI driver uses it to interrupt the prompt it is waiting on). Runs at
    once if the job is already cancelled. Returns a function that removes it.
    A no-op outside a job."""
    ticket = current()
    if ticket is None:
        return lambda: None
    with _lock:
        ticket.on_cancel.append(callback)
        already = ticket.is_cancelled
    if already:
        _call_quietly(callback)

    def remove() -> None:
        with _lock:
            if callback in ticket.on_cancel:
                ticket.on_cancel.remove(callback)

    return remove


_engines: Dict[str, threading.Lock] = {}


@contextlib.contextmanager
def uninterruptible(engine: str, tell_user: str = "") -> Iterator[None]:
    """Round a call into an in-process model that can't be broken off. A job cancelled
    during the call ends when it returns. Until then the next job with this engine waits
    here, so two never use it at once, and after the Cancel button the Model Manager
    keeps the model in place (`JobTicket.finishing`). `tell_user` is added to what the
    page says, for a call that takes long enough to notice."""
    with _lock:
        engine_lock = _engines.setdefault(engine, threading.Lock())
    while not engine_lock.acquire(timeout=0.25):
        check_cancelled()
    ticket = current()
    try:
        check_cancelled()
        if ticket is not None:
            with _lock:
                ticket.cannot_stop = tell_user
        yield
    finally:
        if ticket is not None:
            with _lock:
                ticket.cannot_stop, ticket.finishing = None, False
        engine_lock.release()
    check_cancelled()


def cancel_product(product_id: Optional[str]) -> List[JobTicket]:
    """Cancel every open job of `product_id` (every product's when None) that
    a wipe may cancel. Returns the tickets it cancelled."""
    return _cancel(lambda t: t.cancel_on_wipe and product_id in (None, t.product_id),
                   WIPED, "session wipe")


def cancel_all(why: str = RELEASED, by: str = "Release VRAM") -> List[JobTicket]:
    """Cancel every open job of every product, waiting ones included (the Release
    VRAM button, and the app's stop). Returns the tickets it cancelled."""
    return _cancel(lambda t: True, why, by)


def cancel_job(job_id: str) -> List[JobTicket]:
    """Cancel one job, running or waiting (its Cancel button). Returns its ticket, or
    nothing if it has ended or was cancelled before."""
    return _cancel(lambda t: bool(job_id) and t.job_id == job_id, CANCELLED, "Cancel",
                   one_job=True)


def _cancel(chosen: Callable[[JobTicket], bool], why: str, by: str, *,
            one_job: bool = False) -> List[JobTicket]:
    with _lock:
        asked = [t for t in _open.values() if chosen(t)]
        tickets = [t for t in asked if not t.is_cancelled]
        for ticket in tickets:
            ticket.why = why
            ticket.cancelled.set()
        for ticket in asked:
            # Release VRAM and a wipe free the GPU whatever still runs on it.
            ticket.finishing = one_job and ticket.cannot_stop is not None
            if ticket.finishing and ticket.cannot_stop:
                ticket.why = f"{why} {ticket.cannot_stop}"
        callbacks = [(t, list(t.on_cancel)) for t in tickets]
    for ticket, hooks in callbacks:
        if ticket.cancel_job is not None:
            _call_quietly(ticket.cancel_job)
        for hook in hooks:
            _call_quietly(hook)
        log.info("%s: cancelled %s ('%s' job %s)", by,
                 ticket.description, ticket.product_id, ticket.job_id or ticket.number)
    return [t for t, _ in callbacks]


def open_tickets(product_id: Optional[str] = None) -> List[JobTicket]:
    with _lock:
        return [t for t in _open.values()
                if product_id is None or t.product_id == product_id]


def running_job_names() -> List[str]:
    """The plain names of the jobs running now, oldest first (a job a wipe
    cancelled is stopping, so it doesn't count). The Release VRAM button asks
    before it frees the GPU while this is not empty (the owner's decision B6,
    2026-12-15)."""
    with _lock:
        tickets = sorted(_open.values(), key=lambda t: t.number)
        return [t.description for t in tickets if not t.is_cancelled]


def add_after_cancelled(callback: Callable[[str], None]) -> None:
    """Run `callback(product_id)` after a cancelled job's worker ends."""
    with _lock:
        if callback not in _after_cancelled:
            _after_cancelled.append(callback)


def add_job_hooks(
    on_start: Callable[[JobTicket], None], on_end: Callable[[JobTicket], None]
) -> None:
    """Run `on_start(ticket)` when a job's worker starts and `on_end(ticket)`
    when it ends."""
    with _lock:
        if on_start not in _on_start:
            _on_start.append(on_start)
        if on_end not in _on_end:
            _on_end.append(on_end)


@contextlib.contextmanager
def bound(ticket: JobTicket) -> Iterator[JobTicket]:
    """Run a job's worker inside this: ties `ticket` to the thread, and on the
    way out closes it and, if the job was cancelled, cleans up after it."""
    previous = current()
    _local.ticket = ticket
    with _lock:
        starts, ends = list(_on_start), list(_on_end)
    for hook in starts:
        _call_quietly(lambda: hook(ticket))
    try:
        yield ticket
    finally:
        for hook in ends:
            _call_quietly(lambda: hook(ticket))
        _local.ticket = previous
        close_ticket(ticket)
        if ticket.is_cancelled:
            with _lock:
                after = list(_after_cancelled)
            for callback in after:
                try:
                    callback(ticket.product_id)
                except Exception:  # noqa: BLE001 -- cleanup must not mask the job's end
                    log.exception("cleanup after a cancelled job of '%s' failed",
                                  ticket.product_id)


def _call_quietly(callback: Callable[[], None]) -> None:
    try:
        callback()
    except Exception:  # noqa: BLE001 -- one failing hook must not stop the rest
        log.exception("a job-cancel hook failed")
