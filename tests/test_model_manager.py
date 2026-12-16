"""Tests for backend.model_manager (Task 0.4 -- Model Manager core).

Simulates two fake products over a small fake MODEL_TABLE with recording
mock loaders/backends, and asserts the two core guarantees:
one-product-at-a-time (acquiring product B unloads ALL of product A
first) and release-all (in-process unloaders + CUDA cache + ComfyUI
free-memory + llama-server stop with hard-kill fallback).
"""

import threading
import time

import pytest

from backend import config, job_context
from backend.model_manager import (
    GRACEFUL_STOP_TIMEOUT_S,
    ExclusiveGpuLockError,
    ModelBusyError,
    ModelManager,
    SERVING_COMFYUI,
    SERVING_INPROCESS,
    SERVING_LLAMA_SERVER,
    UnknownModelKeyError,
    estimated_vram_gb,
    get_manager,
    serving_kind,
)


# ---------------------------------------------------------------------------
# Fixtures: a small fake MODEL_TABLE + recording backends
# ---------------------------------------------------------------------------


def make_spec(key: str, engine: str, vram_gb: float) -> config.ModelSpec:
    return config.ModelSpec(
        key=key,
        job=f"fake job for {key}",
        model_id=f"fake/{key}",
        format="fake",
        engine=engine,
        vram_gb=vram_gb,
        vram_note="fake",
    )


# Two fake products with disjoint model sets covering all three serving
# kinds: product_a = llama_server + inprocess, product_b = comfyui + inprocess.
FAKE_TABLE = {
    "brain": make_spec("brain", "vlm", 6.0),        # -> llama_server
    "voice": make_spec("voice", "tts", 5.0),        # -> inprocess
    "image": make_spec("image", "comfy", 14.0),     # -> comfyui
    "pose": make_spec("pose", "inprocess", 0.5),    # -> inprocess
}
PRODUCT_A = ("product_a", ["brain", "voice"])
PRODUCT_B = ("product_b", ["image", "pose"])
KEY_TO_PRODUCT = {"brain": "product_a", "voice": "product_a",
                  "image": "product_b", "pose": "product_b"}


class RecordingLlama:
    """LlamaServerBackend fake that appends to a shared event list."""

    def __init__(self, events):
        self.events = events
        self.running = False
        self.stop_raises = False

    def start(self, spec):
        self.events.append(("load", spec.key))
        self.running = True

    def stop(self, timeout_s):
        self.events.append(("llama.stop_attempt", timeout_s))
        if self.stop_raises:
            raise TimeoutError("llama-server did not exit")
        self.running = False
        self.events.append(("unload", "brain"))

    def kill(self):
        self.events.append(("llama.kill",))
        self.running = False
        self.events.append(("unload", "brain"))

    def is_running(self):
        return self.running


class RecordingComfy:
    """ComfyUIBackend fake that appends to a shared event list."""

    def __init__(self, events):
        self.events = events
        self.resident = False

    def load(self, spec):
        self.events.append(("load", spec.key))
        self.resident = True

    def free_memory(self):
        self.events.append(("comfy.free_memory",))
        if self.resident:
            self.events.append(("unload", "image"))
        self.resident = False

    def is_running(self):
        return self.resident


@pytest.fixture()
def harness():
    """A ModelManager over FAKE_TABLE with every touchpoint recording
    into one shared, ordered event list."""
    events = []
    llama = RecordingLlama(events)
    comfy = RecordingComfy(events)
    manager = ModelManager(
        model_table=FAKE_TABLE,
        llama_server=llama,
        comfyui=comfy,
        clear_cuda_cache=lambda: events.append(("cuda.empty_cache",)) or True,
    )
    for key in ("voice", "pose"):
        manager.register_inprocess(
            key,
            loader=lambda spec: events.append(("load", spec.key)),
            unloader=lambda spec: events.append(("unload", spec.key)),
        )
    return manager, events, llama, comfy


# ---------------------------------------------------------------------------
# acquire()
# ---------------------------------------------------------------------------


def test_acquire_loads_requested_models_via_their_backends(harness):
    manager, events, llama, comfy = harness
    status = manager.acquire(*PRODUCT_A)

    assert [e for e in events if e[0] == "load"] == [
        ("load", "brain"), ("load", "voice"),
    ]
    assert llama.is_running()
    assert status == {
        "active_product": "product_a",
        "loaded_models": ["brain", "voice"],
        "estimated_vram_gb": 11.0,
    }


def test_acquire_is_idempotent_when_already_loaded(harness):
    manager, events, _, _ = harness
    first = manager.acquire(*PRODUCT_A)
    events_after_first = list(events)
    second = manager.acquire(*PRODUCT_A)

    assert events == events_after_first  # nothing loaded or unloaded again
    assert second == first


def test_acquire_same_product_loads_only_the_missing_models(harness):
    manager, events, _, _ = harness
    manager.acquire("product_a", ["brain"])
    status = manager.acquire("product_a", ["brain", "voice"])

    assert [e for e in events if e[0] == "load"] == [
        ("load", "brain"), ("load", "voice"),
    ]
    assert [e for e in events if e[0] == "unload"] == []  # no product switch
    assert status["loaded_models"] == ["brain", "voice"]


def test_switching_products_unloads_all_of_the_previous_product_first(harness):
    manager, events, llama, comfy = harness
    manager.acquire(*PRODUCT_A)
    status = manager.acquire(*PRODUCT_B)

    # One-product-at-a-time: every unload of product A's models must come
    # before any load of product B's models.
    unloads_a = [i for i, e in enumerate(events)
                 if e[0] == "unload" and KEY_TO_PRODUCT[e[1]] == "product_a"]
    loads_b = [i for i, e in enumerate(events)
               if e[0] == "load" and KEY_TO_PRODUCT[e[1]] == "product_b"]
    assert unloads_a, "product A was never unloaded"
    assert loads_b, "product B was never loaded"
    assert max(unloads_a) < min(loads_b)

    # Both of A's models were unloaded (llama-server stopped + in-process
    # unloader ran), and the CUDA cache was cleared during the switch.
    assert {events[i][1] for i in unloads_a} == {"brain", "voice"}
    assert not llama.is_running()
    assert ("cuda.empty_cache",) in events

    assert status == {
        "active_product": "product_b",
        "loaded_models": ["image", "pose"],
        "estimated_vram_gb": 14.5,
    }


def test_acquire_unknown_model_key_raises_and_loads_nothing(harness):
    manager, events, _, _ = harness
    with pytest.raises(UnknownModelKeyError):
        manager.acquire("product_a", ["brain", "nonsense"])
    assert events == []
    assert manager.status()["loaded_models"] == []


# ---------------------------------------------------------------------------
# The exclusive-GPU lock (Task 2.7 -- LoRA training needs the whole card)
# ---------------------------------------------------------------------------


def test_exclusive_acquire_blocks_every_other_product(harness):
    manager, _events, _llama, _comfy = harness
    manager.acquire("trainer", ["image"], exclusive=True)
    assert manager.exclusive_product() == "trainer"
    with pytest.raises(ExclusiveGpuLockError):
        manager.acquire(*PRODUCT_A)
    # The refused product loaded NOTHING and did not steal active_product.
    assert manager.status()["active_product"] == "trainer"
    assert manager.status()["loaded_models"] == ["image"]


def test_exclusive_refusal_names_what_holds_the_lock():
    """KI-133: the refusal always said "training in progress", whatever held the
    lock. It now names the holder from its resident models."""
    train, other = config.IMAGE_STUDIO_TRAIN_KEY, "image_primary"
    table = {
        train: make_spec(train, "inprocess", 14.0),
        other: make_spec(other, "comfy", 13.0),
        "brain": make_spec("brain", "vlm", 6.0),
    }

    def refusal(holder, key):
        events = []
        manager = ModelManager(model_table=table, llama_server=RecordingLlama(events),
                               comfyui=RecordingComfy(events), clear_cuda_cache=lambda: True)
        manager.register_inprocess(train, loader=lambda spec: None, unloader=lambda spec: None)
        manager.acquire(holder, [key], exclusive=True)
        with pytest.raises(ExclusiveGpuLockError) as err:
            manager.acquire("text_hub", ["brain"])
        return str(err.value)

    # B8 (the owner, 2026-12-15): plain words, no product ids or model keys.
    blocked_by_other = refusal("image_studio", other)
    assert blocked_by_other == ("Busy: another part of the app is using the whole GPU. "
                                "Try again when it finishes, or press Release VRAM.")
    assert "training" not in blocked_by_other
    blocked_by_training = refusal("image_studio_training", train)
    assert blocked_by_training == ("Busy: the Custom Subject training is using the whole GPU. "
                                   "Try again when it finishes, or cancel it.")
    for message in (blocked_by_other, blocked_by_training):  # no product ids or model keys
        assert "_" not in message and "'" not in message
        assert train not in message and "brain" not in message


def test_exclusive_holder_may_keep_acquiring(harness):
    manager, _events, _llama, _comfy = harness
    manager.acquire("trainer", ["image"], exclusive=True)
    status = manager.acquire("trainer", ["pose"])  # same product: allowed
    assert status["loaded_models"] == ["image", "pose"]
    assert manager.exclusive_product() == "trainer"


def test_exclusive_acquire_switches_out_the_previous_product_first(harness):
    """Taking the lock rides the normal one-product-at-a-time path: whatever
    was resident (e.g. the VLM from the captioning step) unloads FIRST."""
    manager, events, _llama, _comfy = harness
    manager.acquire(*PRODUCT_A)
    events.clear()
    manager.acquire("trainer", ["image"], exclusive=True)
    unloads = [e for e in events if e[0] == "unload"]
    loads = [e for e in events if e[0] == "load"]
    assert ("unload", "brain") in unloads and ("unload", "voice") in unloads
    assert loads == [("load", "image")]
    assert manager.exclusive_product() == "trainer"


def test_unload_product_by_the_holder_releases_the_lock(harness):
    manager, _events, _llama, _comfy = harness
    manager.acquire("trainer", ["image"], exclusive=True)
    assert manager.unload_product("trainer") is True
    assert manager.exclusive_product() is None
    manager.acquire(*PRODUCT_A)  # no longer refused
    assert manager.status()["active_product"] == "product_a"


def test_unload_of_a_non_holder_leaves_the_lock_alone(harness):
    manager, _events, _llama, _comfy = harness
    manager.acquire("trainer", ["image"], exclusive=True)
    assert manager.unload_product("product_a") is False
    assert manager.exclusive_product() == "trainer"


def test_release_all_breaks_the_exclusive_lock(harness):
    """The panic button is never refused: it frees everything AND clears the
    lock (its in-process unloader hook is what aborts the trainer)."""
    manager, _events, _llama, _comfy = harness
    manager.acquire("trainer", ["pose"], exclusive=True)
    manager.release_all()
    assert manager.exclusive_product() is None
    manager.acquire(*PRODUCT_A)
    assert manager.status()["active_product"] == "product_a"


# ---------------------------------------------------------------------------
# release_all()
# ---------------------------------------------------------------------------


def test_release_all_unloads_everything_and_resets_state(harness):
    manager, events, llama, comfy = harness
    manager.acquire(*PRODUCT_A)
    events.clear()

    manager.release_all()

    # Everything freed: in-process unloader ran, CUDA cache cleared,
    # ComfyUI told to free memory (unconditionally -- panic button), and
    # the llama-server stopped.
    assert ("unload", "voice") in events
    assert ("cuda.empty_cache",) in events
    assert ("comfy.free_memory",) in events
    assert ("llama.stop_attempt", GRACEFUL_STOP_TIMEOUT_S) in events
    assert not llama.is_running()

    # Task-spec order: in-process unloaders -> CUDA cache -> ComfyUI
    # free-memory -> llama-server stop.
    order = [e[0] for e in events]
    assert (
        order.index("unload")
        < order.index("cuda.empty_cache")
        < order.index("comfy.free_memory")
        < order.index("llama.stop_attempt")
    )

    assert manager.status() == {
        "active_product": None,
        "loaded_models": [],
        "estimated_vram_gb": 0.0,
    }


def test_release_all_hard_kills_llama_server_when_graceful_stop_times_out(harness):
    manager, events, llama, _ = harness
    manager.acquire(*PRODUCT_A)
    llama.stop_raises = True

    manager.release_all()

    stop_i = events.index(("llama.stop_attempt", GRACEFUL_STOP_TIMEOUT_S))
    kill_i = events.index(("llama.kill",))
    assert stop_i < kill_i, "hard kill must be the fallback, after the stop attempt"
    assert not llama.is_running()
    assert manager.status()["loaded_models"] == []


def test_release_all_with_nothing_loaded_is_safe_and_still_pokes_the_engines(harness):
    manager, events, _, _ = harness
    manager.release_all()

    # Safety net: even with empty bookkeeping the button clears the CUDA
    # cache and tells ComfyUI to free memory (stray-process recovery).
    assert ("cuda.empty_cache",) in events
    assert ("comfy.free_memory",) in events
    assert manager.status() == {
        "active_product": None,
        "loaded_models": [],
        "estimated_vram_gb": 0.0,
    }


def test_release_all_survives_a_failing_inprocess_unloader(harness):
    manager, events, llama, _ = harness

    def bad_unloader(spec):
        raise RuntimeError("boom")

    manager.register_inprocess(
        "voice", loader=lambda spec: events.append(("load", spec.key)),
        unloader=bad_unloader,
    )
    manager.acquire(*PRODUCT_A)

    manager.release_all()  # must not raise

    # The failure was isolated: the rest of the release still happened.
    assert ("comfy.free_memory",) in events
    assert not llama.is_running()
    assert manager.status()["loaded_models"] == []


# ---------------------------------------------------------------------------
# Registry / serving kinds
# ---------------------------------------------------------------------------


def test_registry_knows_how_each_model_is_served(harness):
    manager, _, _, _ = harness
    assert manager.registry["brain"].serving == SERVING_LLAMA_SERVER
    assert manager.registry["image"].serving == SERVING_COMFYUI
    assert manager.registry["voice"].serving == SERVING_INPROCESS
    assert manager.registry["pose"].serving == SERVING_INPROCESS


def test_default_registry_is_built_from_config_model_table():
    manager = ModelManager()  # real MODEL_TABLE, mock backends (sandbox mode)
    assert set(manager.registry) == set(config.MODEL_TABLE)
    assert manager.registry["vlm"].serving == SERVING_LLAMA_SERVER
    assert manager.registry["image_primary"].serving == SERVING_COMFYUI
    assert manager.registry["stt"].serving == SERVING_INPROCESS
    assert serving_kind(config.MODEL_TABLE["video_faceswap"]) == SERVING_COMFYUI


def test_register_inprocess_rejects_unknown_and_non_inprocess_models(harness):
    manager, _, _, _ = harness
    noop = lambda spec: None  # noqa: E731
    with pytest.raises(UnknownModelKeyError):
        manager.register_inprocess("nonsense", noop, noop)
    with pytest.raises(ValueError):
        manager.register_inprocess("brain", noop, noop)  # llama-served


def test_estimated_vram_matches_the_model_table_estimates():
    events = []
    manager = ModelManager(
        model_table=config.MODEL_TABLE,
        llama_server=RecordingLlama(events),
        comfyui=RecordingComfy(events),
        clear_cuda_cache=lambda: True,
    )
    manager.acquire("text_hub", ["vlm"])
    assert manager.estimated_vram_gb() == pytest.approx(6.05)
    manager.release_all()
    assert manager.estimated_vram_gb() == 0.0


# ---------------------------------------------------------------------------
# Thread-safety (requests overlap; the app is single-user)
# ---------------------------------------------------------------------------


def test_concurrent_acquires_never_mix_two_products_models(harness):
    manager, events, _, _ = harness
    errors = []

    def hammer(product_id, keys, rounds):
        try:
            for _ in range(rounds):
                manager.acquire(product_id, keys)
        except Exception as exc:  # pragma: no cover - only on failure
            errors.append(exc)

    threads = [
        threading.Thread(target=hammer, args=(*(PRODUCT_A if i % 2 else PRODUCT_B), 25))
        for i in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []

    # Replay the (lock-serialized) event log: at every instant the set of
    # loaded models must belong to a single product.
    resident = set()
    for event in events:
        if event[0] == "load":
            resident.add(event[1])
        elif event[0] == "unload":
            resident.discard(event[1])
        owners = {KEY_TO_PRODUCT[k] for k in resident}
        assert len(owners) <= 1, f"models from two products resident: {resident}"

    # Final state is exactly one product's full set.
    status = manager.status()
    expected = dict([PRODUCT_A, PRODUCT_B])[status["active_product"]]
    assert status["loaded_models"] == expected


def test_release_all_can_interleave_with_acquires_without_corrupting_state(harness):
    manager, _, _, _ = harness
    errors = []
    stop = threading.Event()

    def acquirer():
        while not stop.is_set():
            for product in (PRODUCT_A, PRODUCT_B):
                try:
                    manager.acquire(*product)
                except ModelBusyError as exc:  # released while it waited or loaded
                    if str(exc) != job_context.RELEASED:
                        errors.append(exc)
                except Exception as exc:  # pragma: no cover - only on failure
                    errors.append(exc)

    def releaser():
        try:
            while not stop.is_set():
                manager.release_all()
        except Exception as exc:  # pragma: no cover - only on failure
            errors.append(exc)

    threads = [threading.Thread(target=acquirer) for _ in range(3)] + [
        threading.Thread(target=releaser) for _ in range(2)
    ]
    for t in threads:
        t.start()
    time.sleep(0.3)
    stop.set()
    for t in threads:
        t.join()

    assert errors == []
    manager.release_all()
    assert manager.status() == {
        "active_product": None,
        "loaded_models": [],
        "estimated_vram_gb": 0.0,
    }


# ---------------------------------------------------------------------------
# Module-level singleton (what main.py / resource_monitor.py use)
# ---------------------------------------------------------------------------


def test_get_manager_returns_a_singleton_and_estimated_vram_gb_tracks_it():
    manager = get_manager()
    assert get_manager() is manager
    try:
        manager.acquire("text_hub", ["vlm"])
        assert estimated_vram_gb() == pytest.approx(6.05)
    finally:
        manager.release_all()
    assert estimated_vram_gb() == 0.0


def test_resource_monitor_meter_reflects_the_model_manager_estimate(monkeypatch):
    # The sandbox "VRAM meter": with no GPU, resource_monitor falls back
    # to the Model Manager's estimate -- so loading moves the meter and
    # release_all returns it to baseline (01_SANDBOX_WORKFLOW.md sec 2).
    from backend import resource_monitor

    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    manager = get_manager()
    try:
        manager.acquire("image_studio", ["image_primary"])
        assert resource_monitor.get_vram()["used_gb"] == pytest.approx(14.5)
    finally:
        manager.release_all()
    assert resource_monitor.get_vram()["used_gb"] == 0.0


def test_release_engine_processes_frees_comfy_stops_llama_and_skips_inprocess(harness):
    # A dev-mode reload: the engine processes give their VRAM back, but no
    # in-process unloader or CUDA cache clear runs (the worker's exit frees
    # those, and the clear would import torch).
    manager, events, llama, comfy = harness
    manager.acquire("product_a", ["brain", "voice"])
    comfy.resident = True
    events.clear()
    manager.release_engine_processes()
    assert ("comfy.free_memory",) in events
    assert ("llama.stop_attempt", GRACEFUL_STOP_TIMEOUT_S) in events
    assert ("unload", "voice") not in events and ("cuda.empty_cache",) not in events
    assert manager.status()["loaded_models"] == [] and not llama.running


def test_release_engine_processes_leaves_a_stopped_comfyui_alone(harness):
    manager, events, llama, comfy = harness
    manager.release_engine_processes()
    assert events == []
