"""A load outside ComfyUI waits for ComfyUI to free the card (KI-157).

The owner's decision G (2026-12-15): "before a load outside ComfyUI (llama-server,
faster-whisper, XTTS, ACE-Step), wait until ComfyUI is idle (its queue is empty and
nothing is running) and its VRAM has dropped, up to 30 s. Make the 30 s a config
value with an OFFLINE_AI_* env override. After the wait, go ahead whatever happened
and let the existing OOM handling deal with the rest. Log how long it waited. In
mock mode, or with ComfyUI not started, don't wait at all."

Why it is needed: ComfyUI only sets a flag on `/free` and applies it once the
prompt it is running ends, so a page leave mid-FLUX-job marked the card free a
whole sampler step before it was (machine 3: a Wedding plan sent 0.03 s after
leaving Brand Designer ran llama-server out of memory).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from backend import comfy_driver as cd
from backend import config, model_manager

GB = 1_000_000_000


class FakeComfyUI:
    """ComfyUI's `/queue`, `/system_stats` and `/free`, as a script of states:
    each `/queue` read moves on to the next (running, waiting, torch VRAM) state
    once the current one has been read `polls` times."""

    def __init__(self, states):
        self.states = list(states)  # [(running, waiting, vram_bytes)]
        self.index = 0
        self.frees = 0
        self.queue_reads = 0

    @property
    def state(self):
        return self.states[min(self.index, len(self.states) - 1)]

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/queue":
            running, waiting, _ = self.state
            self.queue_reads += 1
            body = {"queue_running": [[0, f"p{i}"] for i in range(running)],
                    "queue_pending": [[1, f"q{i}"] for i in range(waiting)]}
            return httpx.Response(200, json=body)
        if request.url.path == "/system_stats":
            _, _, vram = self.state
            stats = {"devices": [{"name": "cuda:0", "torch_vram_total": vram}]}
            self.index += 1  # the next poll sees the next state
            return httpx.Response(200, json=stats)
        if request.url.path == "/free":
            self.frees += 1
            return httpx.Response(200)
        if request.url.path == "/prompt":  # the tiny one that follows each /free (KI-176)
            return httpx.Response(200, json={"prompt_id": "tiny", "node_errors": {}})
        return httpx.Response(404)


class FakeProc:
    pid = 4242

    def __init__(self):
        self._poll = None

    def poll(self):
        return self._poll

    def terminate(self):
        self._poll = 0

    def wait(self, timeout=None):
        return self._poll

    def kill(self):
        self._poll = -9


@pytest.fixture
def portable_files(tmp_path):
    py, main = tmp_path / "python.exe", tmp_path / "main.py"
    py.write_text("")
    main.write_text("")
    return py, main


def make_comfy(portable_files, comfy: FakeComfyUI, *, started=True):
    """The real ComfyUIManager on a fake ComfyUI and a fake clock that only
    moves when it sleeps."""
    py, main = portable_files
    clock = {"t": 0.0, "sleeps": 0}

    def sleep(seconds):
        clock["t"] += seconds
        clock["sleeps"] += 1

    holder = {}
    mgr = cd.ComfyUIManager(
        python_exe=py, main_script=main, host="127.0.0.1", port=8188,
        log_path=py.parent / "comfyui.log", pid_file=py.parent / "comfyui.pid",
        popen_factory=lambda *a, **k: FakeProc(),
        health_check=lambda url: holder["mgr"]._process is not None,
        http_transport=httpx.MockTransport(comfy.handler),
        sleep=sleep, clock=lambda: clock["t"],
    )
    holder["mgr"] = mgr
    if started:
        mgr.load()
    return mgr, clock


def test_the_limit_is_30_seconds_with_an_env_override():
    assert config.COMFY_FREE_WAIT_S == 30.0
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, OFFLINE_AI_COMFY_FREE_WAIT_S="7.5")
    out = subprocess.run(
        [sys.executable, "-c", "from backend import config; print('LIMIT', config.COMFY_FREE_WAIT_S)"],
        cwd=root, env=env, capture_output=True, text=True, timeout=60, check=True,
    ).stdout
    assert "LIMIT 7.5" in out


def test_an_idle_comfyui_still_needs_time_to_unload(portable_files):
    """KI-178, machine 3: a second Anime clip started right after the first. ComfyUI was
    idle but still unloading FLUX when the vision model started on a full card."""
    comfy = FakeComfyUI([(0, 0, 8 * GB), (0, 0, 8 * GB), (0, 0, 8 * GB), (0, 0, 70_000_000)])
    mgr, _ = make_comfy(portable_files, comfy)
    mgr.free_memory()
    assert mgr.wait_until_freed(before="loading 'vlm'") == pytest.approx(0.5)


def test_a_newer_comfyui_job_ends_the_wait(portable_files):
    """What ComfyUI holds then is that job's own, not what `/free` was about."""
    comfy = FakeComfyUI([(0, 0, 8 * GB)])
    mgr, clock = make_comfy(portable_files, comfy)
    mgr.free_memory()
    mgr.client.submit_prompt({"1": {"class_type": "EmptyImage", "inputs": {}}})
    assert mgr.wait_until_freed() == 0.0 and clock["sleeps"] == 0


def test_no_wait_when_comfy_was_idle_and_empty_at_free(portable_files):
    comfy = FakeComfyUI([(0, 0, 70_000_000)])
    mgr, clock = make_comfy(portable_files, comfy)
    mgr.free_memory()
    assert comfy.frees == 1
    reads = comfy.queue_reads
    assert mgr.wait_until_freed(before="loading 'vlm'") == 0.0
    assert clock["sleeps"] == 0 and comfy.queue_reads == reads  # not even asked again


def test_no_wait_when_comfy_is_not_started(portable_files):
    comfy = FakeComfyUI([(1, 0, 12 * GB)])
    mgr, clock = make_comfy(portable_files, comfy, started=False)
    mgr.free_memory()
    assert mgr.wait_until_freed(before="loading 'vlm'") == 0.0
    assert clock["sleeps"] == 0 and comfy.queue_reads == 0


def test_waits_until_the_prompt_ends_and_its_vram_drops(portable_files, caplog):
    comfy = FakeComfyUI([
        (1, 0, 13_400_000_000),  # at /free: the interrupted step still runs
        (1, 0, 13_400_000_000),
        (0, 0, 13_400_000_000),  # the queue is empty, the unload not done yet
        (0, 0, 104_000_000),     # unloaded
    ])
    mgr, clock = make_comfy(portable_files, comfy)
    mgr.free_memory()
    with caplog.at_level("INFO", logger="offline_ai.comfy_driver"):
        waited = mgr.wait_until_freed(before="loading 'vlm'")
    assert waited == pytest.approx(0.5)  # running, then idle with the VRAM still held
    assert clock["sleeps"] == 2
    assert any("waited 0.5 s for ComfyUI to free the card before loading 'vlm'"
               in r.getMessage() for r in caplog.records)
    assert mgr.wait_until_freed() == 0.0  # waited once; nothing pending now


def test_a_shrinking_cache_is_not_the_card_being_freed(portable_files):
    """KI-176, machine 3: 8.56 GB at /free, then 8.36 GB with FLUX still loaded; the vision
    model was started on a full card and failed."""
    comfy = FakeComfyUI([(1, 0, 8_560_000_000), (0, 0, 8_360_000_000), (0, 0, 100_000_000)])
    mgr, _ = make_comfy(portable_files, comfy)
    mgr.free_memory()
    assert mgr.wait_until_freed(before="loading 'vlm'") == pytest.approx(0.25)


def test_gives_up_at_the_limit_and_goes_ahead(portable_files, monkeypatch, caplog):
    monkeypatch.setattr(config, "COMFY_FREE_WAIT_S", 2.0)
    comfy = FakeComfyUI([(1, 0, 13 * GB)])  # never finishes
    mgr, clock = make_comfy(portable_files, comfy)
    mgr.free_memory()
    with caplog.at_level("WARNING", logger="offline_ai.comfy_driver"):
        waited = mgr.wait_until_freed(before="loading 'stt'")
    assert waited == pytest.approx(2.0)
    assert clock["sleeps"] == 8
    assert any("the limit" in r.getMessage() and "going ahead" in r.getMessage()
               for r in caplog.records)


def test_goes_ahead_at_once_if_comfy_stops_answering(portable_files):
    comfy = FakeComfyUI([(1, 0, 13 * GB)])
    mgr, clock = make_comfy(portable_files, comfy)
    mgr.free_memory()

    def gone(request):
        raise httpx.ConnectError("refused", request=request)

    mgr.client._transport = httpx.MockTransport(gone)
    assert mgr.wait_until_freed() == 0.0
    assert clock["sleeps"] == 0


# -- the Model Manager -----------------------------------------------------


class RecordingLlama:
    def __init__(self, events, comfy: FakeComfyUI | None = None):
        self.events, self.comfy, self.running = events, comfy, False

    def start(self, spec):
        state = self.comfy.state if self.comfy else None
        self.events.append(("llama.start", spec.key, state))
        self.running = True

    def stop(self, timeout_s):
        self.running = False

    def kill(self):
        self.running = False

    def is_running(self):
        return self.running


class RecordingComfy:
    def __init__(self, events):
        self.events, self.running = events, False

    def load(self, spec):
        self.events.append(("comfy.load", spec.key))
        self.running = True

    def free_memory(self):
        self.events.append(("comfy.free_memory",))

    def wait_until_freed(self, *, before="", limit_s=None):
        self.events.append(("comfy.wait", before))
        return 0.0

    def is_running(self):
        return self.running


def _table():
    def spec(key, engine, vram):
        return config.ModelSpec(key=key, job=key, model_id=key, format="x", engine=engine,
                                vram_gb=vram, vram_note="")
    return {"img": spec("img", "comfy", 12.0), "brain": spec("brain", "vlm", 6.0),
            "ears": spec("ears", "whisper", 2.5)}


def test_the_manager_waits_before_a_load_outside_comfy_only():
    events = []
    manager = model_manager.ModelManager(
        model_table=_table(), llama_server=RecordingLlama(events),
        comfyui=RecordingComfy(events), clear_cuda_cache=lambda: True)
    manager.register_inprocess("ears", loader=lambda s: events.append(("ears.load",)),
                               unloader=lambda s: None)
    manager.acquire("image_studio", ["img"])
    assert not any(e[0] == "comfy.wait" for e in events)  # a ComfyUI load: no wait
    manager.acquire("text_hub", ["brain", "ears"])
    names = [e[0] for e in events]
    assert names.index("comfy.free_memory") < names.index("comfy.wait") < names.index("llama.start")
    assert ("comfy.wait", "loading 'brain'") in events and ("comfy.wait", "loading 'ears'") in events
    assert names.index("comfy.wait", names.index("llama.start")) < names.index("ears.load")
    events.clear()
    manager.acquire("text_hub", ["brain"])  # llama-server already up: nothing loads, no wait
    assert events == []


def test_a_page_leave_mid_job_then_a_chat_loads_after_comfy_frees(portable_files):
    """Machine 3's case: Brand Designer's FLUX job is interrupted by the switch to
    Wedding, and the Wedding plan's llama-server starts only once ComfyUI is idle
    and its VRAM has dropped."""
    comfy = FakeComfyUI([
        (1, 0, 13_400_000_000), (1, 0, 13_400_000_000), (1, 0, 13_400_000_000),
        (0, 0, 13_400_000_000), (0, 0, 200_000_000),
    ])
    backend, clock = make_comfy(portable_files, comfy, started=False)
    events = []
    manager = model_manager.ModelManager(
        model_table=_table(), llama_server=RecordingLlama(events, comfy),
        comfyui=backend, clear_cuda_cache=lambda: True)
    manager.acquire("atelier_brand_designer", ["img"])  # starts ComfyUI; the job runs
    manager.acquire("atelier_wedding", ["brain"])  # the switch: /free, then the plan's load
    assert comfy.frees == 1
    (start,) = [e for e in events if e[0] == "llama.start"]
    assert start[2] == (0, 0, 200_000_000)  # idle and freed when llama-server started
    assert clock["t"] == pytest.approx(0.75)


def test_mock_mode_never_waits():
    manager = model_manager.ModelManager(model_table=_table(), clear_cuda_cache=lambda: True)  # mock backends
    assert isinstance(manager._comfy, model_manager.MockComfyUIBackend)
    manager.acquire("image_studio", ["img"])
    manager.acquire("text_hub", ["brain"])
    assert manager._comfy.wait_until_freed() == 0.0
    assert manager.status()["loaded_models"] == ["brain"]
