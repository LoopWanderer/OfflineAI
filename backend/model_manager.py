"""model_manager.py -- the Model Manager (Task 0.4).

The most important backend component (01_PROJECT_DESIGN.md "Backend (in
detail) -> The Model Manager"): it knows which models each product needs
and what they cost in VRAM (`config.MODEL_TABLE`), loads them lazily,
**unloads the previous product's models first** (one-product-at-a-time),
and exposes the "release all VRAM" command behind the dashboard button
(`POST /api/vram/release` in `backend/main.py`).

How each model is *served* (01_PROJECT_DESIGN.md "How models are served"):

- ``llama_server`` -- the VLM brain, an external llama.cpp
  ``llama-server.exe`` subprocess. Unloading means stopping that process
  (gracefully, with a hard-kill fallback). This module defines the
  `LlamaServerBackend` protocol; the real implementation is Task 0.6's
  `backend/vlm.py` `LlamaServerManager` (wired in via
  `_default_llama_backend()` when `component_mode("vlm") == "real"`).
- ``comfyui`` -- image/video models run inside ComfyUI (workflow engine).
  Unloading means calling its free-memory API. This module defines the
  `ComfyUIBackend` protocol; the real implementation is Task 2.1's
  `backend/comfy_driver.py` `ComfyUIManager` (wired in via
  `_default_comfy_backend()` when `component_mode("comfy") == "real"`).
- ``inprocess`` -- everything else (whisper, XTTS, ACE-Step,
  bge-m3, ...) loads directly in Python via a
  loader/unloader callable pair that each product task registers with
  `ModelManager.register_inprocess()`.

Sandbox note (`dev_phases/01_SANDBOX_WORKFLOW.md` sec 2): the Model
Manager itself runs **for real** in mock mode -- acquisition ordering,
locking, bookkeeping, and release-all are the true code paths under test.
Only the engine touchpoints are mocked: `MockLlamaServerBackend` /
`MockComfyUIBackend` stand in for the real processes (selected via
`config.component_mode()`), and in-process models without a registered
loader fall back to a logged mock load. `torch.cuda.empty_cache()` is
skipped gracefully when torch/CUDA is absent (this sandbox).

Thread-safety: one `threading.RLock` around all state. FastAPI runs these
sync handlers in a thread pool, so overlapping requests (the app is
single-user, but a chat request and the Release VRAM button can race) are
serialized here. Real loads can take tens of seconds; holding the lock
for the duration is intentional -- it is exactly the one-product-at-a-time
guarantee.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Protocol

from backend import config, host_memory, job_context, job_names
from backend.config import ModelSpec

log = logging.getLogger("offline_ai.model_manager")

# How long a graceful llama-server stop may take before the Model Manager
# falls back to a hard kill (release_all must never hang on a wedged
# subprocess -- the Release VRAM button has to work every time).
GRACEFUL_STOP_TIMEOUT_S: float = 10.0

# The three serving kinds. `config.MODEL_TABLE` names an *engine* per
# model (vlm / comfy / tts / whisper / inprocess / ...); the serving kind
# is how the Model Manager loads and -- more importantly -- unloads it.
SERVING_LLAMA_SERVER = "llama_server"
SERVING_COMFYUI = "comfyui"
SERVING_INPROCESS = "inprocess"

_ENGINE_TO_SERVING: Dict[str, str] = {
    "vlm": SERVING_LLAMA_SERVER,
    "comfy": SERVING_COMFYUI,
}


def serving_kind(spec: ModelSpec) -> str:
    """Map a MODEL_TABLE entry's engine to how it is served/unloaded."""
    return _ENGINE_TO_SERVING.get(spec.engine, SERVING_INPROCESS)


class UnknownModelKeyError(KeyError):
    """A model key that has no entry in the registry / MODEL_TABLE."""


class BackendStopTimeout(RuntimeError):
    """Raised by `LlamaServerBackend.stop()` when the process does not
    exit within the timeout. The Model Manager reacts by hard-killing."""


class ExclusiveGpuLockError(RuntimeError):
    """Another product tried to load models while an exclusive acquisition
    holds them all (Task 2.7's LoRA training needs the whole GPU). Raised by `acquire()`; `backend/main.py` maps it to a
    readable 503 that names what holds the lock, instead of a 500."""


class ModelBusyError(ExclusiveGpuLockError):
    """The request would unload a model a running job is using (KI-001).
    The owner's rule (2026-12-12): refuse it at once with a message that names
    what runs -- no queueing, and the running job is not cancelled. A subclass
    of `ExclusiveGpuLockError`, so `backend/main.py` maps it to the same
    readable 503."""


# ---------------------------------------------------------------------------
# Serving-backend protocols (real implementations land in later tasks)
# ---------------------------------------------------------------------------


class LlamaServerBackend(Protocol):
    """Contract for the external llama.cpp `llama-server` process.

    The real implementation (Task 0.6, `backend/vlm.py`) spawns
    `engines/llama_cpp/llama-server.exe` with the GGUF backbone + mmproj
    and waits for readiness. The Model Manager only ever drives it
    through these four methods.
    """

    def start(self, spec: ModelSpec) -> None:
        """Start the server for `spec`. No-op guard is the caller's job."""
        ...

    def stop(self, timeout_s: float) -> None:
        """Stop gracefully; raise `BackendStopTimeout` (or any exception)
        if the process is still alive after `timeout_s` seconds."""
        ...

    def kill(self) -> None:
        """Hard-kill the subprocess. Must be safe to call at any time."""
        ...

    def is_running(self) -> bool: ...


class ComfyUIBackend(Protocol):
    """Contract for the ComfyUI workflow engine (Phase 2 task).

    ComfyUI loads models itself when a workflow runs; `load()` exists so
    the real driver can pre-validate that the workflow's model files are
    present. `free_memory()` calls ComfyUI's free-memory API and must be
    safe to call when ComfyUI is not running (swallow connection errors
    -- release_all invokes it unconditionally as a safety net).
    """

    def load(self, spec: ModelSpec) -> None: ...

    def free_memory(self) -> None: ...

    def is_running(self) -> bool: ...

    # Optional (KI-157): `wait_until_freed(before=...) -> float`, called before a
    # load outside ComfyUI; the Model Manager skips it when a backend lacks it.


# ---------------------------------------------------------------------------
# Mock backends (sandbox / EXECUTION_MODE="mock")
# ---------------------------------------------------------------------------
# Behavior mocks per 01_SANDBOX_WORKFLOW.md sec 2: no subprocess/HTTP, but
# real running-state tracking and a call log so tests (and Phase 8 diffing)
# can assert the exact sequence the Model Manager drove.


class MockLlamaServerBackend:
    """Sandbox stand-in for the llama.cpp server process."""

    def __init__(self) -> None:
        self.calls: List[tuple] = []
        self._running = False

    def start(self, spec: ModelSpec) -> None:
        self.calls.append(("start", spec.key))
        self._running = True
        log.info("[mock llama-server] started for '%s' (no real subprocess in "
                 "mock mode)", spec.key)

    def stop(self, timeout_s: float) -> None:
        self.calls.append(("stop", timeout_s))
        self._running = False
        log.info("[mock llama-server] stopped gracefully")

    def kill(self) -> None:
        self.calls.append(("kill",))
        self._running = False
        log.info("[mock llama-server] hard-killed")

    def is_running(self) -> bool:
        return self._running


class MockComfyUIBackend:
    """Sandbox stand-in for the ComfyUI workflow engine."""

    def __init__(self) -> None:
        self.calls: List[tuple] = []
        self._loaded_keys: List[str] = []

    def load(self, spec: ModelSpec) -> None:
        self.calls.append(("load", spec.key))
        self._loaded_keys.append(spec.key)
        log.info("[mock comfyui] noted '%s' as resident (no real engine in "
                 "mock mode)", spec.key)

    def free_memory(self) -> None:
        self.calls.append(("free_memory",))
        self._loaded_keys.clear()
        log.info("[mock comfyui] free-memory API called")

    def wait_until_freed(self, *, before: str = "the next load",
                         limit_s: Optional[float] = None) -> float:
        """KI-157: mock mode never waits (no real card to free)."""
        return 0.0

    def is_running(self) -> bool:
        return bool(self._loaded_keys)


# ---------------------------------------------------------------------------
# Real backends -- thin interfaces, implemented in later tasks
# ---------------------------------------------------------------------------


def _default_llama_backend() -> LlamaServerBackend:
    if config.component_mode("vlm") == "real":
        # Imported lazily: backend.vlm imports this module for the
        # protocol's BackendStopTimeout, so a top-level import here would
        # be circular. Task 0.6's LlamaServerManager IS the real backend.
        from backend import vlm

        return vlm.get_server_manager()
    return MockLlamaServerBackend()


def _default_comfy_backend() -> ComfyUIBackend:
    if config.component_mode("comfy") == "real":
        # Imported lazily: backend.comfy_driver imports this module for the
        # BackendStopTimeout, so a top-level import here would be circular.
        # Task 2.1's ComfyUIManager IS the real backend (start/free/stop).
        from backend import comfy_driver

        return comfy_driver.get_manager()
    return MockComfyUIBackend()


def _clear_cuda_cache() -> bool:
    """`torch.cuda.empty_cache()` if torch + CUDA exist; graceful no-op
    otherwise (this sandbox has neither -- torch arrives in later phases)."""
    try:
        import torch
    except ImportError:
        log.info("torch not installed -- skipping torch.cuda.empty_cache() "
                 "(sandbox / CPU-only box)")
        return False
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            log.info("torch.cuda.empty_cache() done")
            return True
        log.info("CUDA not available -- skipping torch.cuda.empty_cache()")
        return False
    except Exception:
        log.exception("clearing the CUDA cache failed (continuing release)")
        return False


# ---------------------------------------------------------------------------
# The registry + the manager
# ---------------------------------------------------------------------------


@dataclass
class ManagedModel:
    """One registry entry: a MODEL_TABLE row + how it is served.

    For `inprocess` models, `loader`/`unloader` are the Python callable
    pair the owning product task registers (each takes the `ModelSpec`).
    They stay None until then; in mock mode a logged mock load stands in.
    """

    spec: ModelSpec
    serving: str
    loader: Optional[Callable[[ModelSpec], None]] = None
    unloader: Optional[Callable[[ModelSpec], None]] = None


class ModelManager:
    """Loads/unloads models, enforces one-product-at-a-time, tracks the
    estimated VRAM cost of whatever is resident, frees everything on
    demand. All public methods are thread-safe (single re-entrant lock)."""

    def __init__(
        self,
        model_table: Optional[Dict[str, ModelSpec]] = None,
        llama_server: Optional[LlamaServerBackend] = None,
        comfyui: Optional[ComfyUIBackend] = None,
        clear_cuda_cache: Optional[Callable[[], bool]] = None,
    ) -> None:
        table = config.MODEL_TABLE if model_table is None else model_table
        self.registry: Dict[str, ManagedModel] = {
            key: ManagedModel(spec=spec, serving=serving_kind(spec))
            for key, spec in table.items()
        }
        self._llama = llama_server if llama_server is not None else _default_llama_backend()
        self._comfy = comfyui if comfyui is not None else _default_comfy_backend()
        self._clear_cuda_cache = clear_cuda_cache or _clear_cuda_cache
        self._lock = threading.RLock()
        # KI-001: the models each running job uses, by job ticket number
        # (`backend/job_context.py`). Nothing may unload them until the job
        # ends; a job a session wipe cancelled no longer counts.
        self._leases: Dict[int, tuple] = {}
        self._active_product: Optional[str] = None
        self._loaded: Dict[str, ManagedModel] = {}  # insertion order = load order
        # The exclusive-GPU holder (Task 2.7 LoRA training). While set, only
        # this product may acquire; everyone else gets ExclusiveGpuLockError.
        # Cleared whenever the holder's models are unloaded (product switch-out
        # is impossible -- that IS the point -- so in practice: unload_product
        # by the holder, or release_all).
        self._exclusive_product: Optional[str] = None
        self._releases = 0  # how many times Release VRAM was pressed

    # -- registry -----------------------------------------------------------

    def register_inprocess(
        self,
        key: str,
        loader: Callable[[ModelSpec], None],
        unloader: Callable[[ModelSpec], None],
    ) -> None:
        """Attach the real (or mock) loader/unloader pair for an
        `inprocess` model. Called by the product/engine task that owns it
        (e.g. whisper in Task 0.10, XTTS in Phase 5)."""
        with self._lock:
            if key not in self.registry:
                raise UnknownModelKeyError(
                    f"'{key}' is not in MODEL_TABLE -- cannot register loaders"
                )
            entry = self.registry[key]
            if entry.serving != SERVING_INPROCESS:
                raise ValueError(
                    f"'{key}' is served via {entry.serving}, not in-process -- "
                    f"loader/unloader pairs only apply to in-process models"
                )
            entry.loader = loader
            entry.unloader = unloader

    # -- the three public operations ----------------------------------------

    def acquire(
        self, product_id: str, model_keys: Iterable[str], *, exclusive: bool = False
    ) -> dict:
        """Make `model_keys` resident for `product_id`.

        One-product-at-a-time: if a *different* product currently holds
        models, they are ALL unloaded first. Idempotent: keys already
        loaded are skipped; asking again for the same set is free.
        Returns the post-acquire `status()` dict.

        `exclusive=True` (Task 2.7 LoRA training -- "NOTHING else can load
        during training; it needs the whole GPU"): after loading, the manager
        refuses every OTHER product's acquire with `ExclusiveGpuLockError`
        until the holder's models are unloaded (`unload_product(holder)` or
        `release_all()` -- the panic button still works, and its unloader
        hook is what aborts the training subprocess).
        """
        # KI-002: a job a session wipe cancelled must not load (and so evict
        # the next product's models); it stops here.
        job_context.check_cancelled()
        keys = list(dict.fromkeys(model_keys))  # dedupe, keep caller's order
        releases = self._releases
        with self._lock:
            self._stop_if_released(releases)
            if self._exclusive_product is not None and product_id != self._exclusive_product:
                # B8 (the owner, 2026-12-15): a plain message for the user; the
                # internal detail (product ids, model keys) goes to the log only.
                log.info(
                    "refused loading %s for '%s': '%s' holds the GPU exclusively "
                    "(loaded=[%s])", keys, product_id, self._exclusive_product,
                    ", ".join(self._loaded),
                )
                raise ExclusiveGpuLockError(self._exclusive_refusal_locked())
            unknown = [k for k in keys if k not in self.registry]
            if unknown:
                raise UnknownModelKeyError(
                    f"unknown model key(s) {unknown} -- not in MODEL_TABLE "
                    f"(known: {sorted(self.registry)})"
                )

            if self._active_product not in (None, product_id) and self._loaded:
                # KI-001: the switch unloads everything resident -- refuse at
                # once if a running job is using any of it.
                self._refuse_if_in_use_locked(self._loaded, f"loading for '{product_id}'")
                log.info(
                    "one-product-at-a-time: '%s' is switching in -- unloading "
                    "'%s' (%s) first",
                    product_id, self._active_product, ", ".join(self._loaded),
                )
                self._unload_everything_locked(force=False)

            self._active_product = product_id
            for key in keys:
                if key in self._loaded:
                    log.info("'%s' already loaded for '%s' -- skipping "
                             "(idempotent acquire)", key, product_id)
                    continue
                self._load_locked(key)
                self._stop_if_released(releases)
            if exclusive:
                self._exclusive_product = product_id
                log.info(
                    "exclusive GPU lock taken by '%s' -- no other product can "
                    "load models until it releases", product_id,
                )
            me = job_context.current()
            if me is not None:
                self._lease_locked(me, keys)  # a job's own loads are its to use
            return self._status_locked()

    def _stop_if_released(self, releases: int) -> None:
        """Release VRAM pressed since `acquire` was called (it waits for a load to
        end): most requests load their model before their job starts, and the job
        must not start now and load it again."""
        if self._releases != releases:
            job_context.check_cancelled()
            raise ModelBusyError(job_context.RELEASED)

    def exclusive_product(self) -> Optional[str]:
        """The product currently holding the exclusive GPU lock (or None)."""
        with self._lock:
            return self._exclusive_product

    def unload_product(self, product_id: str) -> bool:
        """Unload `product_id`'s models — but only if it is the product
        currently holding models; a no-op otherwise (its models were
        already unloaded by a product switch or Release VRAM).

        This is the targeted unload the idle policy (Task 0.5,
        `backend/idle_policy.py`) drives when a product's idle window
        expires or a service-style product is left. It takes the same
        path as the one-product-at-a-time switch-out (`force=False`), not
        the release_all panic path. Returns True iff something was
        actually unloaded.
        """
        with self._lock:
            if self._active_product != product_id or not self._loaded:
                log.info(
                    "unload_product('%s'): nothing to unload (active_product=%s, "
                    "loaded=[%s])",
                    product_id, self._active_product, ", ".join(self._loaded),
                )
                return False
            self._refuse_if_in_use_locked(self._loaded, f"unloading '{product_id}'")
            log.info(
                "unload_product: unloading '%s' (%s)",
                product_id, ", ".join(self._loaded),
            )
            self._unload_everything_locked(force=False)
            return True

    def release_all(self, *, unless_busy: bool = False) -> None:
        """Free everything -- the Release VRAM button (POST /api/vram/release).

        Best-effort by design: calls every in-process unloader, clears the
        CUDA cache, tells ComfyUI to free memory, and stops the
        llama-server subprocess (hard-kill fallback if the graceful stop
        times out). The ComfyUI/llama-server steps run even when the
        bookkeeping says nothing is loaded, so the button also recovers
        from stray engine processes.

        The button frees even what a running job uses (it is the panic
        button). Product code that clears the GPU before a big load passes
        `unless_busy=True`: then a running job's models make it raise
        `ModelBusyError` instead (KI-001).
        """
        if not unless_busy:
            self._releases += 1
        with self._lock:
            if unless_busy:
                self._refuse_if_in_use_locked(self._loaded, "freeing the GPU")
            log.info(
                "release_all: releasing everything (active_product=%s, "
                "loaded=[%s])",
                self._active_product, ", ".join(self._loaded),
            )
            self._unload_everything_locked(force=True)
            log.info("release_all: done -- estimated VRAM now 0.00GB")

    def release_engine_processes(self) -> None:
        """Before a dev-mode reload ends this worker (backend/dev_mode.py):
        give back the VRAM held by the engine processes that outlive it.
        ComfyUI frees its models but keeps running (the next worker adopts
        it); llama-server stops. In-process models need nothing, since the
        worker's exit frees them, and skipping their unloaders and the CUDA
        cache clear avoids importing torch, which is slow on a network disk."""
        with self._lock:
            if self._comfy.is_running():
                try:
                    self._comfy.free_memory()
                    log.info("told ComfyUI to free memory (process kept)")
                except Exception:
                    log.exception("ComfyUI free-memory failed (continuing)")
            self._stop_llama_server_locked()
            self._loaded.clear()
            self._active_product = None
            self._exclusive_product = None

    def status(self) -> dict:
        """Introspection for the UI:
        `{active_product, loaded_models, estimated_vram_gb}`."""
        with self._lock:
            return self._status_locked()

    def estimated_vram_gb(self) -> float:
        """Estimated VRAM (GB) of everything resident, from MODEL_TABLE.
        Feeds the mock VRAM meter (resource_monitor no-GPU fallback)."""
        with self._lock:
            return self._status_locked()["estimated_vram_gb"]

    # -- leases (KI-001) -------------------------------------------------------

    def lease_resident(self, ticket) -> None:
        """A job starts: lease what its product has resident (the request
        handler usually loaded it just before the job)."""
        with self._lock:
            if self._active_product == ticket.product_id and self._loaded:
                self._lease_locked(ticket, list(self._loaded))

    def end_lease(self, ticket) -> None:
        """A job ended: its models may be unloaded again.

        KI-168: if an in-process model the job held was unloaded while it ran
        (Release VRAM, or a wipe, mid-job), the engine finished the call it was
        in with the weights still in use, so the unload's CUDA-cache clear
        could not return them; once the job is over they are garbage, but
        torch's cache keeps them on the card. Free them now."""
        with self._lock:
            entry = self._leases.pop(ticket.number, None)
            held = entry[1] if entry else set()
            unloaded_meanwhile = sorted(
                key for key in held
                if key not in self._loaded and key in config.MODEL_TABLE
                and serving_kind(config.MODEL_TABLE[key]) == SERVING_INPROCESS
            )
        if unloaded_meanwhile:
            import gc

            gc.collect()
            log.info("a job that used %s ended after they were unloaded: "
                     "returning their memory to the card", unloaded_meanwhile)
            _clear_cuda_cache()
            self._give_ram_back(unloaded_meanwhile)

    def in_use(self) -> Dict[str, List[str]]:
        """Introspection: each running job's description -> its leased keys."""
        with self._lock:
            return {
                ticket.description: sorted(keys)
                for ticket, keys in self._leases.values() if not ticket.is_cancelled
            }

    # -- internals (call with self._lock held) --------------------------------

    def _lease_locked(self, ticket, keys: Iterable[str]) -> None:
        if ticket.is_cancelled:
            return
        entry = self._leases.setdefault(ticket.number, (ticket, set()))
        entry[1].update(keys)

    def _refuse_if_in_use_locked(self, keys: Iterable[str], doing: str) -> None:
        """Raise `ModelBusyError` if a running job other than the caller's
        own uses any of `keys`."""
        me = job_context.current()
        doomed = set(keys)
        for ticket, held in self._leases.values():
            if ticket is me or (ticket.is_cancelled and not ticket.finishing):
                continue
            busy = sorted(held & doomed)
            if busy:
                # B8 (the owner, 2026-12-15): the user gets a plain message
                # ("Busy: the Video Studio face swap is still running. ..."); the
                # internal detail goes to the log only.
                log.info(
                    "refused %s: %s ('%s' job %s) is using %s, which it would unload",
                    doing, ticket.description, ticket.product_id,
                    ticket.job_id or ticket.number, busy,
                )
                raise ModelBusyError(job_names.busy_message(ticket.description))

    def _exclusive_refusal_locked(self) -> str:
        """The plain refusal while the exclusive lock is held: what holds it and
        what frees it, read from the holder's resident models (KI-133: it always
        said "training", whatever held the lock). No internal names (B8, the
        owner 2026-12-15)."""
        loaded = list(self._loaded)
        if config.IMAGE_STUDIO_TRAIN_KEY in loaded:
            return ("Busy: the Custom Subject training is using the whole GPU. "
                    "Try again when it finishes, or cancel it.")
        return ("Busy: another part of the app is using the whole GPU. "
                "Try again when it finishes, or press Release VRAM.")

    def _status_locked(self) -> dict:
        return {
            "active_product": self._active_product,
            "loaded_models": list(self._loaded.keys()),
            "estimated_vram_gb": round(
                sum(m.spec.vram_gb for m in self._loaded.values()), 2
            ),
        }

    def _load_locked(self, key: str) -> None:
        entry = self.registry[key]
        log.info(
            "loading '%s' via %s for product '%s' (est %.2fGB)",
            key, entry.serving, self._active_product, entry.spec.vram_gb,
        )
        if entry.serving == SERVING_LLAMA_SERVER:
            if self._llama.is_running():
                log.info("llama-server already running -- '%s' reuses it", key)
            else:
                self._wait_for_comfy_to_free_locked(key)
                self._llama.start(entry.spec)
        elif entry.serving == SERVING_COMFYUI:
            self._comfy.load(entry.spec)
        else:
            self._wait_for_comfy_to_free_locked(key)
            self._load_inprocess(entry)
        self._loaded[key] = entry
        log.info(
            "loaded '%s' -- resident now: [%s], est total %.2fGB",
            key, ", ".join(self._loaded),
            self._status_locked()["estimated_vram_gb"],
        )

    def _wait_for_comfy_to_free_locked(self, key: str) -> None:
        """KI-157 (the owner's decision G, 2026-12-15): before a load outside
        ComfyUI, give ComfyUI time to apply a `/free` sent while a prompt ran
        (up to `config.COMFY_FREE_WAIT_S`), so the load doesn't start on a full
        card. The backend decides whether to wait (never in mock mode or with
        ComfyUI not started) and logs how long; the load goes ahead after it."""
        wait = getattr(self._comfy, "wait_until_freed", None)
        if wait is None:
            return
        try:
            wait(before=f"loading '{key}'")
        except Exception:  # noqa: BLE001 -- the wait is a courtesy: load anyway
            log.exception("waiting for ComfyUI to free the card failed (loading '%s' anyway)", key)

    def _load_inprocess(self, entry: ManagedModel) -> None:
        if entry.loader is not None:
            entry.loader(entry.spec)
            return
        if config.component_mode(entry.spec.engine) == "mock":
            log.info("[mock] loaded '%s' in-process (no loader registered "
                     "yet -- its product task registers the real pair)",
                     entry.spec.key)
            return
        raise RuntimeError(
            f"no in-process loader registered for '{entry.spec.key}' and "
            f"component mode is 'real' -- the owning product task must call "
            f"register_inprocess() first"
        )

    def _unload_everything_locked(self, force: bool) -> None:
        """Unload all resident models. `force=True` (release_all) also
        pokes ComfyUI/llama-server when the bookkeeping is empty.

        Order per the task spec: in-process unloaders -> CUDA cache ->
        ComfyUI free-memory -> llama-server stop (kill fallback). Every
        step is isolated: one failure never aborts the rest of the
        release (this is the panic button; it must always finish).
        """
        loaded = list(self._loaded.values())
        had_comfy = any(m.serving == SERVING_COMFYUI for m in loaded)
        had_llama = any(m.serving == SERVING_LLAMA_SERVER for m in loaded)

        for entry in reversed(loaded):  # unload in reverse load order
            if entry.serving != SERVING_INPROCESS:
                continue
            try:
                self._unload_inprocess(entry)
            except Exception:
                log.exception("in-process unloader for '%s' failed "
                              "(continuing release)", entry.spec.key)

        try:
            self._clear_cuda_cache()
        except Exception:
            log.exception("CUDA cache clear failed (continuing release)")
        self._give_ram_back(entry.spec.key for entry in loaded)

        if force or had_comfy:
            try:
                self._comfy.free_memory()
                log.info("told ComfyUI to free memory")
            except Exception:
                log.exception("ComfyUI free-memory failed (continuing release)")

        if force or had_llama:
            self._stop_llama_server_locked()

        self._loaded.clear()
        self._active_product = None
        if self._exclusive_product is not None:
            log.info("exclusive GPU lock released (was '%s')", self._exclusive_product)
            self._exclusive_product = None

    def _give_ram_back(self, keys: Iterable[str]) -> None:
        """KI-195: after a real model left this process, return its RAM as well."""
        left = [self.registry[key].spec for key in keys if key in self.registry]
        if any(serving_kind(spec) == SERVING_INPROCESS
               and config.component_mode(spec.engine) == "real" for spec in left):
            host_memory.give_back()

    def _unload_inprocess(self, entry: ManagedModel) -> None:
        if entry.unloader is not None:
            entry.unloader(entry.spec)
            log.info("unloaded '%s' (in-process)", entry.spec.key)
            return
        if config.component_mode(entry.spec.engine) == "mock":
            log.info("[mock] unloaded '%s' in-process", entry.spec.key)
            return
        log.warning("no in-process unloader registered for '%s' in real "
                    "mode -- its VRAM may not be freed until process exit",
                    entry.spec.key)

    def _stop_llama_server_locked(self) -> None:
        if not self._llama.is_running():
            return
        try:
            self._llama.stop(timeout_s=GRACEFUL_STOP_TIMEOUT_S)
            log.info("llama-server stopped gracefully")
        except Exception:
            log.warning(
                "graceful llama-server stop failed/timed out (%.0fs) -- "
                "falling back to hard kill", GRACEFUL_STOP_TIMEOUT_S,
            )
            try:
                self._llama.kill()
                log.info("llama-server hard-killed")
            except Exception:
                log.exception("hard kill failed -- llama-server may still "
                              "be holding VRAM")


# ---------------------------------------------------------------------------
# Module-level singleton -- what main.py and resource_monitor.py talk to
# ---------------------------------------------------------------------------

_manager: Optional[ModelManager] = None
_manager_guard = threading.Lock()


def get_manager() -> ModelManager:
    """The app-wide ModelManager (created lazily, thread-safe)."""
    global _manager
    with _manager_guard:
        if _manager is None:
            _manager = ModelManager()
        return _manager


def _lease_for_job(ticket) -> None:
    if ticket.lease_on_start:
        get_manager().lease_resident(ticket)


def _end_lease_for_job(ticket) -> None:
    manager = _manager
    if manager is not None:
        manager.end_lease(ticket)


# KI-001: a job's models are leased from its start to its end.
job_context.add_job_hooks(_lease_for_job, _end_lease_for_job)


def estimated_vram_gb() -> float:
    """Module-level hook `backend.resource_monitor` looks up so the
    no-GPU VRAM meter reflects the Model Manager's estimate
    (01_SANDBOX_WORKFLOW.md sec 2, resource-monitor mock behavior)."""
    return get_manager().estimated_vram_gb()
