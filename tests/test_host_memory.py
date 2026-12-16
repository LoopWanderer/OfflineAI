"""The RAM of an unloaded model goes back to the system (KI-195): going back and forth
between speech and transcription grew the app until the system ended it."""

import platform
import subprocess
import sys
from types import SimpleNamespace

import pytest

from backend import config, host_memory, job_context
from backend.model_manager import ModelManager
from tests.test_model_manager import FAKE_TABLE, RecordingComfy, RecordingLlama

on_glibc = pytest.mark.skipif(
    platform.libc_ver()[0] != "glibc", reason="only glibc keeps freed memory and can return it")


@on_glibc
def test_memory_that_python_freed_goes_back_to_the_system():
    code = """
from backend import host_memory
def rss():
    return int(next(l for l in open("/proc/self/status") if l.startswith("VmRSS")).split()[1]) / 1024
blocks = [bytes(2000) for _ in range(150_000)]
last = bytes(2000)                 # keeps the heap from shrinking by itself
del blocks
before = rss(); done = host_memory.give_back(); print(done, before - rss())
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=config.BASE_DIR, check=True).stdout.split()
    assert out[-2] == "True"
    assert float(out[-1]) > 200  # of about 290 MB


@pytest.mark.parametrize("system", ["win32", "darwin"])
def test_elsewhere_nothing_is_touched(monkeypatch, system):
    monkeypatch.setattr(host_memory.sys, "platform", system)
    monkeypatch.setattr(host_memory.ctypes, "CDLL", lambda *_: pytest.fail("no C library here"))
    assert host_memory.give_back() is False


def test_a_linux_without_glibc_is_left_alone(monkeypatch):
    monkeypatch.setattr(host_memory.sys, "platform", "linux")
    monkeypatch.setattr(host_memory.ctypes, "CDLL", lambda *_: SimpleNamespace())
    assert host_memory.give_back() is False


@pytest.fixture()
def manager(monkeypatch):
    events = []
    made = ModelManager(model_table={**FAKE_TABLE, "tts": config.MODEL_TABLE["tts"]}, llama_server=RecordingLlama(events),
                        comfyui=RecordingComfy(events), clear_cuda_cache=lambda: True)
    made.register_inprocess("tts", loader=lambda spec: None,
                            unloader=lambda spec: events.append("unloaded"))
    monkeypatch.setattr(host_memory, "give_back", lambda: events.append("given back") or True)
    monkeypatch.setitem(config.COMPONENT_MODE, "tts", "real")
    return made, events


@pytest.mark.parametrize("how", ["switch", "unload", "release"])
def test_every_unload_of_a_model_in_the_app_gives_its_ram_back(manager, how):
    made, events = manager
    made.acquire("audio_studio", ["tts"])
    if how == "switch":
        made.acquire("text_hub", ["brain"])
    elif how == "unload":
        made.unload_product("audio_studio")
    else:
        made.release_all()
    assert [e for e in events if isinstance(e, str)] == ["unloaded", "given back"]


def test_a_model_unloaded_under_a_running_job_gives_its_ram_back_when_the_job_ends(manager):
    made, events = manager
    ticket = job_context.open_ticket("audio_studio", job_id="x")
    with job_context.bound(ticket):
        made.acquire("audio_studio", ["tts"])
        made.release_all()
        events.clear()
    made.end_lease(ticket)
    assert events == ["given back"]


def test_engines_outside_the_app_and_mock_ones_cost_no_time(manager, monkeypatch):
    made, events = manager
    made.acquire("text_hub", ["brain"])
    made.release_all()
    monkeypatch.setitem(config.COMPONENT_MODE, "tts", "mock")
    made.acquire("audio_studio", ["tts"])
    made.release_all()
    assert "given back" not in events
