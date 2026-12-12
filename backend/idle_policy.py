"""idle_policy.py -- the lazy-load / idle-unload policy (Task 0.5).

Implements the precise timing rules of 01_PROJECT_DESIGN.md "When models
load and unload" as a thin policy layer over the Model Manager
(`backend/model_manager.py`, Task 0.4):

- **Load (lazy -- nothing loads until the user acts).** Opening a product
  (`POST /api/products/{id}/activate`) never loads anything. Loading
  happens only inside feature handlers: a chatbot-style feature loads on
  the user's first chat message, a service-style feature on input
  submission. The handler pattern is::

      policy.register_feature(product_id, feature, style)   # once
      policy.touch(product_id, feature=feature)             # every action
      manager.acquire(product_id, model_keys)               # lazy load

- **Unload.** Chatbot-style features unload after ~10 minutes without
  activity (`config.CHATBOT_IDLE_UNLOAD_S`). Service-style features
  unload on leaving the product, or after ~5 minutes with no further
  submissions (`config.SERVICE_IDLE_UNLOAD_S`) -- **not** after every
  result: services are iterative (stage a room, then refine or request
  another angle), so models stay resident while the user keeps working
  and each `touch()` restarts the window. A background asyncio task
  (`run_sweeper`, started from `backend/main.py`'s lifespan) sweeps every
  `config.IDLE_SWEEP_INTERVAL_S` (30s) and unloads expired products via
  `ModelManager.unload_product()`.

A running job holds its product (`busy()`, entered by every product's
`jobs.run_in_thread`): the sweeper never unloads a product while one of its
jobs is still running, and the idle window restarts when the last one ends.
The window is counted from the submission, so without the hold a job longer
than the window -- a camera sweep, a novel, a staging furnish --
had its models unloaded halfway through (KI-128).

Mixed-style products (Text Hub hosts chat personas -- chatbot -- next to
translation/writers -- service): a product's models are one shared set,
so the policy tracks the last activity *per style* and a product expires
only when EVERY style it used has sat out its own window. Leaving the
product (`product_left`, wired to `POST /api/session/wipe`) drops the
service window immediately -- service work is done the moment the user
leaves -- and unloads on the spot unless chatbot-style activity is still
inside its 10-minute window.

Sandbox note (dev_phases/01_SANDBOX_WORKFLOW.md sec 2): like the Model
Manager, this policy runs **for real** in mock mode -- timestamps,
expiry math, and the sweeper are the true code paths; only the engine
touchpoints underneath `unload_product()` are mocks. The clock is
injectable (`clock=` parameter) so the pytest suite exercises both
timeout paths without sleeping.

Thread-safety: FastAPI runs the sync route handlers in a thread pool and
the sweeper calls `sweep()` via `asyncio.to_thread`, so all state sits
behind one `threading.Lock`. Manager calls are made *outside* that lock
(the manager has its own re-entrant lock; nothing ever calls back into
the policy, so lock order policy->manager is safe and never held across
a potentially slow real unload).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
import time
from typing import Callable, Dict, Iterator, List, Optional, Tuple

from backend import config, model_manager

log = logging.getLogger("offline_ai.idle_policy")

# The two feature styles from "When models load and unload". Every
# feature is one or the other; there is no third kind.
STYLE_CHATBOT = "chatbot"
STYLE_SERVICE = "service"
_STYLES = (STYLE_CHATBOT, STYLE_SERVICE)


class UnknownFeatureError(KeyError):
    """`touch(product, feature=...)` for a feature that never called
    `register_feature()` -- a programming error in the feature handler."""


class StyleConflictError(ValueError):
    """A feature tried to re-register with a *different* style."""


class IdlePolicy:
    """Per-product activity clock + expiry rules over the Model Manager.

    `manager`, timeouts, and `clock` are injectable for tests and for the
    shortened-window demo (`scripts/demo_idle_policy.py`); the defaults
    are the app-wide manager singleton, the config constants, and
    `time.monotonic` (immune to wall-clock changes).
    """

    def __init__(
        self,
        manager: Optional[model_manager.ModelManager] = None,
        *,
        chatbot_idle_s: Optional[float] = None,
        service_idle_s: Optional[float] = None,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self._manager_override = manager
        self.chatbot_idle_s = (
            config.CHATBOT_IDLE_UNLOAD_S if chatbot_idle_s is None
            else float(chatbot_idle_s)
        )
        self.service_idle_s = (
            config.SERVICE_IDLE_UNLOAD_S if service_idle_s is None
            else float(service_idle_s)
        )
        self._clock = clock if clock is not None else time.monotonic
        self._lock = threading.Lock()
        # (product_id, feature) -> style; registered once per feature.
        self._features: Dict[Tuple[str, str], str] = {}
        # product_id -> {style -> last-activity timestamp}. A product is
        # tracked from its first feature-touch until it expires / is left.
        self._activity: Dict[str, Dict[str, float]] = {}
        # product_id -> number of its jobs still running (busy()).
        self._busy: Dict[str, int] = {}
        # Background services (the Knowledge Base's ingestion, KI-142): their
        # work is not part of a page session, so leaving the page while it
        # runs defers the unload until the work ends (register_background()).
        self._background: set = set()

    @property
    def _manager(self) -> model_manager.ModelManager:
        if self._manager_override is not None:
            return self._manager_override
        return model_manager.get_manager()

    # -- registration ---------------------------------------------------------

    def register_feature(self, product_id: str, feature: str, style: str) -> None:
        """Declare a feature's style (chatbot | service). Products register
        their style *per feature* -- Text Hub's chat personas are chatbot
        while its translation/writers are service. Idempotent for the
        same style; a conflicting re-registration raises (config bug)."""
        if style not in _STYLES:
            raise ValueError(
                f"unknown style '{style}' for {product_id}/{feature} -- "
                f"must be one of {_STYLES}"
            )
        with self._lock:
            existing = self._features.get((product_id, feature))
            if existing is not None and existing != style:
                raise StyleConflictError(
                    f"feature '{feature}' of '{product_id}' is already "
                    f"registered as {existing}-style; cannot re-register as "
                    f"{style}"
                )
            self._features[(product_id, feature)] = style

    # -- activity -------------------------------------------------------------

    def touch(self, product_id: str, feature: Optional[str] = None) -> None:
        """Record activity on `product_id` -- every product action calls
        this. With `feature=`, the feature handler stamps its registered
        style's window (and starts tracking the product on first touch).
        Without it (a generic action, e.g. activate/navigation), every
        window the product already has is refreshed; a bare touch on an
        untracked product is a no-op -- nothing is loaded, so there is
        nothing to keep alive."""
        now = self._clock()
        with self._lock:
            if feature is not None:
                style = self._features.get((product_id, feature))
                if style is None:
                    raise UnknownFeatureError(
                        f"feature '{feature}' of product '{product_id}' has "
                        f"not registered its style -- call "
                        f"register_feature() first"
                    )
                self._activity.setdefault(product_id, {})[style] = now
            else:
                windows = self._activity.get(product_id)
                if not windows:
                    return
                for style in windows:
                    windows[style] = now

    @contextlib.contextmanager
    def busy(self, product_id: str) -> Iterator[None]:
        """Hold `product_id` while a job of it runs: the sweeper skips a held
        product, however old its last touch. On exit the product's idle
        windows restart (if it is still tracked), so the window counts from
        the end of the work, not from the submission. Nests and counts:
        several jobs of one product hold it until the last one ends. Leaving
        the product and Release VRAM still unload at once."""
        with self._lock:
            self._busy[product_id] = self._busy.get(product_id, 0) + 1
        try:
            yield
        finally:
            now = self._clock()
            with self._lock:
                left = self._busy.get(product_id, 0) - 1
                if left > 0:
                    self._busy[product_id] = left
                else:
                    self._busy.pop(product_id, None)
                windows = self._activity.get(product_id)
                if windows:
                    for style in windows:
                        windows[style] = now

    def register_background(self, product_id: str) -> None:
        """Mark `product_id` as a background service (KI-142: the Knowledge
        Base, whose ingestion goes on after the user leaves its page). Leaving
        it while one of its jobs runs (`busy()`) keeps its models and its
        service window: the window restarts when the work ends and the
        sweeper unloads after it. Leaving it with nothing running unloads at
        once, as for any service product. Idempotent."""
        with self._lock:
            self._background.add(product_id)

    def is_busy(self, product_id: str) -> bool:
        """True while at least one job of `product_id` is running."""
        with self._lock:
            return self._busy.get(product_id, 0) > 0

    def product_left(self, product_id: str) -> bool:
        """The user left the product (`POST /api/session/wipe` with a
        product id). Service-style models unload IMMEDIATELY -- leaving
        means the iterative service session is over. Chatbot-style
        activity keeps the models resident until its own idle window
        expires (the design gives chatbots only the 10-minute rule).
        Returns True iff models were unloaded right now. A background
        service (`register_background`) that is still busy keeps its models
        until its work ends and its window expires."""
        with self._lock:
            windows = self._activity.get(product_id)
            if (product_id in self._background and self._busy.get(product_id)
                    and windows):
                log.info(
                    "product_left('%s'): background work still running -- models "
                    "stay until it ends and the %.0fs service window expires",
                    product_id, self.service_idle_s,
                )
                return False
            had_service = bool(windows) and STYLE_SERVICE in windows
            if windows is not None:
                windows.pop(STYLE_SERVICE, None)
                chatbot_keeps = bool(windows)
                if not chatbot_keeps:
                    del self._activity[product_id]
            else:
                chatbot_keeps = False

        if had_service and not chatbot_keeps:
            try:
                unloaded = self._manager.unload_product(product_id)
            except model_manager.ModelBusyError as exc:
                # KI-001: another running job uses these models: keep them,
                # and let the sweeper unload them after another service window.
                log.info("product_left('%s'): models kept -- %s", product_id, exc)
                with self._lock:
                    self._activity.setdefault(product_id, {})[STYLE_SERVICE] = self._clock()
                return False
            log.info(
                "product_left('%s'): service-style -- immediate unload "
                "(%s)", product_id,
                "unloaded" if unloaded else "nothing was resident",
            )
            return unloaded
        if chatbot_keeps:
            log.info(
                "product_left('%s'): chatbot-style activity keeps models "
                "resident until its %.0fs idle window expires%s",
                product_id, self.chatbot_idle_s,
                " (service window dropped)" if had_service else "",
            )
        return False

    # -- expiry ---------------------------------------------------------------

    def _timeout_for(self, style: str) -> float:
        return (
            self.chatbot_idle_s if style == STYLE_CHATBOT
            else self.service_idle_s
        )

    def _deadline_locked(self, windows: Dict[str, float]) -> float:
        # A product expires only when EVERY style it used has sat out its
        # own window (conservative for mixed-style products).
        return max(ts + self._timeout_for(style) for style, ts in windows.items())

    def seconds_until_unload(self, product_id: str) -> Optional[float]:
        """Remaining idle window (>=0), or None if the product is not
        being tracked (nothing loaded through the policy)."""
        with self._lock:
            windows = self._activity.get(product_id)
            if not windows:
                return None
            return max(0.0, self._deadline_locked(windows) - self._clock())

    def snapshot(self) -> dict:
        """Introspection for logs/demos: per tracked product, the style
        windows and the seconds left until the sweeper may unload it."""
        with self._lock:
            now = self._clock()
            return {
                product_id: {
                    "styles": sorted(windows),
                    "seconds_until_unload": round(
                        max(0.0, self._deadline_locked(windows) - now), 3
                    ),
                }
                for product_id, windows in self._activity.items()
            }

    def sweep(self) -> List[str]:
        """Unload every tracked product whose idle window has fully
        expired and that has no job running (`busy()`). Called by the
        background sweeper every `config.IDLE_SWEEP_INTERVAL_S`; safe to
        call from anywhere. Returns the product ids whose models were
        actually unloaded."""
        now = self._clock()
        with self._lock:
            expired = [
                product_id
                for product_id, windows in self._activity.items()
                if windows and now >= self._deadline_locked(windows)
                and not self._busy.get(product_id)
            ]
            for product_id in expired:
                del self._activity[product_id]

        unloaded: List[str] = []
        for product_id in expired:
            try:
                done = self._manager.unload_product(product_id)
            except model_manager.ModelBusyError as exc:
                # KI-001: a running job uses these models: keep them and look
                # again after another service window.
                log.info("idle sweep: '%s' expired but kept -- %s", product_id, exc)
                with self._lock:
                    self._activity.setdefault(product_id, {})[STYLE_SERVICE] = self._clock()
                continue
            if done:
                log.info(
                    "idle sweep: '%s' expired -- models unloaded", product_id
                )
                unloaded.append(product_id)
            else:
                log.info(
                    "idle sweep: '%s' expired but held no models (already "
                    "unloaded by a product switch or Release VRAM) -- "
                    "tracking dropped", product_id,
                )
        return unloaded

    def clear(self) -> None:
        """Drop all activity tracking (unloads nothing). Used by tests and
        by the full session wipe (Task 0.8)."""
        with self._lock:
            self._activity.clear()


# ---------------------------------------------------------------------------
# The background sweeper (asyncio task, started from main.py's lifespan)
# ---------------------------------------------------------------------------


async def run_sweeper(policy: IdlePolicy, interval_s: Optional[float] = None) -> None:
    """Sweep `policy` every `interval_s` (default
    `config.IDLE_SWEEP_INTERVAL_S`) until cancelled. The sweep itself runs
    in a worker thread (`asyncio.to_thread`) because a real unload can
    take seconds (stopping llama-server) and must not stall the event
    loop. A failing sweep is logged and never kills the sweeper."""
    interval = (
        config.IDLE_SWEEP_INTERVAL_S if interval_s is None else float(interval_s)
    )
    log.info(
        "idle sweeper started: every %.0fs (chatbot window %.0fs, service "
        "window %.0fs)",
        interval, policy.chatbot_idle_s, policy.service_idle_s,
    )
    try:
        while True:
            await asyncio.sleep(interval)
            try:
                await asyncio.to_thread(policy.sweep)
            except Exception:
                log.exception("idle sweep failed (sweeper keeps running)")
    except asyncio.CancelledError:
        log.info("idle sweeper stopped (app shutdown)")
        raise


# ---------------------------------------------------------------------------
# Module-level singleton -- what main.py and the feature handlers talk to
# ---------------------------------------------------------------------------

_policy: Optional[IdlePolicy] = None
_policy_guard = threading.Lock()


def get_policy() -> IdlePolicy:
    """The app-wide IdlePolicy (created lazily, thread-safe), bound to the
    app-wide ModelManager and the config timeout constants."""
    global _policy
    with _policy_guard:
        if _policy is None:
            _policy = IdlePolicy()
        return _policy
