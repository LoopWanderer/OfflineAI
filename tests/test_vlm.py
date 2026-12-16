"""Tests for backend/vlm.py (Task 0.6).

Everything here runs for real in the sandbox: the memory guard is pure
Python + Pillow; the LlamaServerManager is exercised against injected
fake processes / health checks / clocks (no binary, no GPU); the real
VLMClient is exercised against an httpx.MockTransport standing in for
llama-server's OpenAI-compatible API; the MockVLMClient is the sandbox
behavior mock itself. Real-engine behavior is deferred to Phase 8
(docs/DEFERRED_VERIFICATION.md rows DV-009..DV-013).
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import subprocess
import time

import httpx
import pytest
from PIL import Image

from backend import config, model_manager, vlm


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def make_image_bytes(width: int, height: int, color="red", mode="RGB",
                     fmt="PNG") -> bytes:
    image = Image.new(mode, (width, height), color)
    out = io.BytesIO()
    image.save(out, format=fmt)
    return out.getvalue()


def make_data_url(width: int, height: int, **kwargs) -> str:
    fmt = kwargs.get("fmt", "PNG")
    mime = "image/jpeg" if fmt.upper() == "JPEG" else f"image/{fmt.lower()}"
    return vlm.image_bytes_to_data_url(make_image_bytes(width, height, **kwargs), mime)


def image_size_of_data_url(url: str) -> tuple:
    data, _ = vlm.data_url_to_image_bytes(url)
    with Image.open(io.BytesIO(data)) as img:
        return img.size


def run(coro):
    return asyncio.run(coro)


async def collect(aiter):
    return [item async for item in aiter]


# ---------------------------------------------------------------------------
# memory guard: downscaling
# ---------------------------------------------------------------------------


def test_downscale_large_image_to_max_long_edge():
    data = make_image_bytes(4000, 3000)
    small, mime = vlm.downscale_image_bytes(data, max_long_edge=1024)
    with Image.open(io.BytesIO(small)) as img:
        assert max(img.size) == 1024
        assert img.size == (1024, 768)  # aspect ratio preserved
    assert mime == "image/jpeg"


def test_downscale_portrait_image_uses_long_edge():
    data = make_image_bytes(1000, 2000)
    small, _ = vlm.downscale_image_bytes(data, max_long_edge=500)
    with Image.open(io.BytesIO(small)) as img:
        assert img.size == (250, 500)


def test_small_image_passes_through_byte_identical():
    data = make_image_bytes(640, 480)
    same, mime = vlm.downscale_image_bytes(data, max_long_edge=1024)
    assert same == data  # transparent when nothing needs guarding
    assert mime == "image/png"


def test_never_upscales():
    data = make_image_bytes(100, 50)
    same, _ = vlm.downscale_image_bytes(data, max_long_edge=1024)
    assert same == data


def test_downscale_preserves_transparency_as_png():
    data = make_image_bytes(3000, 3000, color=(255, 0, 0, 128), mode="RGBA")
    small, mime = vlm.downscale_image_bytes(data, max_long_edge=512)
    assert mime == "image/png"
    with Image.open(io.BytesIO(small)) as img:
        assert img.mode == "RGBA"
        assert max(img.size) == 512


# Red on the left half, blue on the right, so a turn shows.
def _two_colours(width: int, height: int, mode: str = "RGB") -> Image.Image:
    image = Image.new("RGB", (width, height), "blue")
    image.paste("red", (0, 0, width // 2, height))
    return image.convert(mode)


def _encode(image: Image.Image, fmt: str, orientation: int = 1) -> bytes:
    exif = Image.Exif()
    if orientation != 1:
        exif[0x0112] = orientation
    out = io.BytesIO()
    image.save(out, format=fmt, exif=exif)
    return out.getvalue()


@pytest.mark.parametrize("fmt", ["WEBP", "TIFF", "BMP", "GIF"])
def test_a_small_image_llama_server_cannot_read_is_converted(fmt):
    """KI-005: llama.cpp's decoder knows no WebP and no TIFF."""
    buffer = io.BytesIO()
    _two_colours(64, 48).save(buffer, format=fmt)
    small, mime = vlm.downscale_image_bytes(buffer.getvalue(), max_long_edge=1024)
    with Image.open(io.BytesIO(small)) as img:
        assert img.format in ("JPEG", "PNG")
        assert mime == f"image/{img.format.lower()}"
        assert img.size == (64, 48)  # never made smaller or larger
        red, _, blue = img.convert("RGB").getpixel((8, 24))
        assert red > 200 and blue < 60


def test_a_small_transparent_webp_stays_transparent():
    buffer = io.BytesIO()
    Image.new("RGBA", (40, 30), (255, 0, 0, 0)).save(buffer, format="WEBP", lossless=True)
    small, mime = vlm.downscale_image_bytes(buffer.getvalue(), max_long_edge=1024)
    assert mime == "image/png"
    with Image.open(io.BytesIO(small)) as img:
        assert img.convert("RGBA").getpixel((5, 5))[3] == 0


@pytest.mark.parametrize("fmt", ["JPEG", "WEBP", "PNG", "TIFF"])
@pytest.mark.parametrize("size", [(64, 48), (1600, 1200)], ids=["small", "large"])
def test_a_photo_taken_sideways_is_turned_upright(fmt, size):
    """KI-005: orientation 6 means "turn it a quarter clockwise to view it"."""
    data = _encode(_two_colours(*size), fmt, orientation=6)
    small, _ = vlm.downscale_image_bytes(data, max_long_edge=400)
    with Image.open(io.BytesIO(small)) as img:
        assert img.height > img.width
        assert img.getexif().get(0x0112, 1) == 1  # nothing turns it a second time
        pixels = img.convert("RGB")
        top, bottom = (pixels.getpixel((img.width // 2, img.height * n // 10)) for n in (1, 9))
    assert top[0] > 200 and top[2] < 60  # the left half is now at the top
    assert bottom[2] > 200 and bottom[0] < 60


def test_a_sixteen_bit_scan_keeps_its_greys():
    import numpy as np

    grey = np.full((48, 64), 30000, dtype=np.uint16)  # a bit darker than middle grey
    buffer = io.BytesIO()
    Image.fromarray(grey).save(buffer, format="TIFF")
    small, _ = vlm.downscale_image_bytes(buffer.getvalue(), max_long_edge=1024)
    with Image.open(io.BytesIO(small)) as img:
        assert abs(img.convert("L").getpixel((10, 10)) - 117) < 4


def test_default_long_edge_comes_from_config(monkeypatch):
    monkeypatch.setattr(config, "VLM_IMAGE_MAX_LONG_EDGE", 256)
    small, _ = vlm.downscale_image_bytes(make_image_bytes(1000, 1000))
    with Image.open(io.BytesIO(small)) as img:
        assert max(img.size) == 256


# ---------------------------------------------------------------------------
# memory guard: data URLs
# ---------------------------------------------------------------------------


def test_data_url_roundtrip():
    data = make_image_bytes(10, 10)
    url = vlm.image_bytes_to_data_url(data, "image/png")
    assert url.startswith("data:image/png;base64,")
    back, mime = vlm.data_url_to_image_bytes(url)
    assert back == data
    assert mime == "image/png"


def test_remote_url_rejected_offline():
    with pytest.raises(vlm.MemoryGuardError, match="offline"):
        vlm.data_url_to_image_bytes("https://example.com/cat.png")


def test_image_file_to_data_url(tmp_path):
    path = tmp_path / "img.png"
    path.write_bytes(make_image_bytes(20, 20))
    url = vlm.image_file_to_data_url(path)
    assert image_size_of_data_url(url) == (20, 20)


def test_image_file_to_data_url_missing_file():
    with pytest.raises(vlm.VLMFilesMissingError):
        vlm.image_file_to_data_url("/nowhere/nothing.png")


# ---------------------------------------------------------------------------
# memory guard: apply_memory_guard
# ---------------------------------------------------------------------------


def test_guard_downscales_images_inside_messages():
    messages = [vlm.make_image_message("what is this?", make_data_url(2000, 1000))]
    guarded = vlm.apply_memory_guard(messages, max_long_edge=1024)
    url = guarded[0]["content"][1]["image_url"]["url"]
    assert image_size_of_data_url(url) == (1024, 512)
    # the caller's messages are untouched
    original_url = messages[0]["content"][1]["image_url"]["url"]
    assert image_size_of_data_url(original_url) == (2000, 1000)


def test_guard_counts_images_across_all_messages(monkeypatch):
    monkeypatch.setattr(config, "VLM_MAX_IMAGES_PER_PROMPT", 2)
    url = make_data_url(10, 10)
    messages = [
        vlm.make_image_message("first", url),
        vlm.make_image_message("second", url, url),
    ]
    with pytest.raises(vlm.TooManyImagesError, match="more than 2"):
        vlm.apply_memory_guard(messages)


def test_guard_allows_exactly_the_cap(monkeypatch):
    monkeypatch.setattr(config, "VLM_MAX_IMAGES_PER_PROMPT", 2)
    url = make_data_url(10, 10)
    guarded = vlm.apply_memory_guard([vlm.make_image_message("two", url, url)])
    assert len([p for p in guarded[0]["content"] if p["type"] == "image_url"]) == 2


def test_guard_max_images_override_for_video_frames(monkeypatch):
    # a video prompt (frames capped at VLM_MAX_VIDEO_FRAMES) may carry
    # more image parts than the user-image cap
    monkeypatch.setattr(config, "VLM_MAX_IMAGES_PER_PROMPT", 2)
    urls = [make_data_url(10, 10)] * 6
    messages = [vlm.make_image_message("what happens in this video?", *urls)]
    with pytest.raises(vlm.TooManyImagesError):
        vlm.apply_memory_guard(messages)
    guarded = vlm.apply_memory_guard(messages, max_images=8)
    assert len(guarded[0]["content"]) == 7  # 1 text + 6 frames


def test_guard_leaves_text_only_messages_untouched():
    messages = [
        vlm.make_text_message("system", "You are a helpful assistant."),
        vlm.make_text_message("user", "hello"),
    ]
    assert vlm.apply_memory_guard(messages) == messages


def test_guard_rejects_remote_image_url():
    messages = [
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "http://x.test/a.png"}},
        ]}
    ]
    with pytest.raises(vlm.MemoryGuardError):
        vlm.apply_memory_guard(messages)


def test_guard_rejects_malformed_image_part():
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": "x"}]}]
    with pytest.raises(vlm.MemoryGuardError, match="malformed"):
        vlm.apply_memory_guard(messages)


# ---------------------------------------------------------------------------
# memory guard: video frame capping
# ---------------------------------------------------------------------------


def test_evenly_spaced_indices_caps_and_covers():
    indices = vlm.evenly_spaced_indices(100, 8)
    assert len(indices) == 8
    assert indices[0] == 0 and indices[-1] == 99
    assert indices == sorted(set(indices))


def test_evenly_spaced_indices_short_video_keeps_all_frames():
    assert vlm.evenly_spaced_indices(3, 8) == [0, 1, 2]


def test_evenly_spaced_indices_edge_cases():
    assert vlm.evenly_spaced_indices(0, 8) == []
    assert vlm.evenly_spaced_indices(10, 0) == []
    assert vlm.evenly_spaced_indices(10, 1) == [0]


def test_extract_video_frames_missing_file():
    with pytest.raises(vlm.VLMFilesMissingError):
        vlm.extract_video_frames("/nowhere/clip.mp4")


# ---------------------------------------------------------------------------
# LlamaServerManager -- against fake processes (no binary in the sandbox)
# ---------------------------------------------------------------------------


class FakeProcess:
    """Stands in for subprocess.Popen's return value."""

    def __init__(self, *, exit_immediately=False, ignore_terminate=False):
        self.pid = 4242
        self.terminated = False
        self.killed = False
        self._returncode = 1 if exit_immediately else None
        self._ignore_terminate = ignore_terminate

    def poll(self):
        return self._returncode

    def terminate(self):
        self.terminated = True
        if not self._ignore_terminate:
            self._returncode = 0

    def kill(self):
        self.killed = True
        self._returncode = -9

    def wait(self, timeout=None):
        if self._returncode is None:
            raise subprocess.TimeoutExpired(cmd="llama-server", timeout=timeout)
        return self._returncode


@pytest.fixture
def model_files(tmp_path):
    """A fake engine + the two fake GGUFs, so ensure_files passes."""
    exe = tmp_path / "llama-server.exe"
    backbone = tmp_path / "backbone.gguf"
    mmproj = tmp_path / "mmproj.gguf"
    for f in (exe, backbone, mmproj):
        f.write_bytes(b"fake")
    return exe, backbone, mmproj


def make_manager(model_files, tmp_path, *, process=None, health=None, **kwargs):
    exe, backbone, mmproj = model_files
    process = process if process is not None else FakeProcess()
    health_calls = {"n": 0}

    def default_health(base_url):
        health_calls["n"] += 1
        return health_calls["n"] >= 3  # ready on the third poll

    manager = vlm.LlamaServerManager(
        exe=exe, backbone=backbone, mmproj=mmproj,
        host="127.0.0.1", port=9999, ctx_size=16384, gpu_layers=99,
        startup_timeout_s=kwargs.pop("startup_timeout_s", 10.0),
        log_path=tmp_path / "llama-server.log",
        popen_factory=lambda cmd, **kw: process,
        health_check=health if health is not None else default_health,
        sleep=lambda s: None,
        **kwargs,
    )
    return manager, process


def test_build_command_pins_the_required_flags(model_files, tmp_path):
    manager, _ = make_manager(model_files, tmp_path)
    exe, backbone, mmproj = model_files
    cmd = manager.build_command()
    assert cmd[0] == str(exe)
    assert cmd[cmd.index("-m") + 1] == str(backbone)
    assert cmd[cmd.index("--mmproj") + 1] == str(mmproj)
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert cmd[cmd.index("--port") + 1] == "9999"
    assert cmd[cmd.index("--ctx-size") + 1] == "16384"
    assert cmd[cmd.index("--n-gpu-layers") + 1] == "99"
    assert "--no-webui" in cmd


def test_build_command_uses_spec_files_when_paths_not_overridden(tmp_path):
    manager = vlm.LlamaServerManager(exe=tmp_path / "llama-server.exe",
                                     log_path=tmp_path / "log")
    spec = config.MODEL_TABLE["vlm"]
    cmd = manager.build_command(spec)
    assert cmd[cmd.index("-m") + 1] == str(config.MODELS_GGUF_DIR / spec.files[0])
    assert cmd[cmd.index("--mmproj") + 1] == str(config.MODELS_GGUF_DIR / spec.files[1])


def test_explicit_paths_beat_spec_files(model_files, tmp_path):
    manager, _ = make_manager(model_files, tmp_path)
    _, backbone, mmproj = model_files
    cmd = manager.build_command(config.MODEL_TABLE["vlm"])
    assert cmd[cmd.index("-m") + 1] == str(backbone)
    assert cmd[cmd.index("--mmproj") + 1] == str(mmproj)


def test_missing_files_raise_clearly_and_never_download(tmp_path):
    manager = vlm.LlamaServerManager(
        exe=tmp_path / "llama-server.exe",
        backbone=tmp_path / "missing-backbone.gguf",
        mmproj=tmp_path / "missing-mmproj.gguf",
        log_path=tmp_path / "log",
    )
    with pytest.raises(vlm.VLMFilesMissingError) as excinfo:
        manager.start()
    message = str(excinfo.value)
    assert "missing-backbone.gguf" in message
    assert "missing-mmproj.gguf" in message
    assert "llama-server.exe" in message
    assert "No download will be attempted" in message
    assert vlm.LLAMA_CPP_MIN_BUILD in message  # the pinned build travels with the error


def test_start_waits_for_readiness(model_files, tmp_path):
    manager, process = make_manager(model_files, tmp_path)
    manager.start()
    assert manager.is_running()
    assert process.poll() is None
    manager.stop(timeout_s=5.0)
    assert not manager.is_running()
    assert process.terminated


def test_start_is_idempotent_while_running(model_files, tmp_path):
    spawned = []

    def factory(cmd, **kw):
        spawned.append(cmd)
        return FakeProcess()

    exe, backbone, mmproj = model_files
    manager = vlm.LlamaServerManager(
        exe=exe, backbone=backbone, mmproj=mmproj,
        log_path=tmp_path / "log", popen_factory=factory, port=9999,
        health_check=lambda url: True, sleep=lambda s: None,
    )
    manager.start()
    manager.start()
    assert len(spawned) == 1


def _failing_start(model_files, tmp_path, writes: bytes):
    """A manager whose llama-server writes `writes` to its log, then exits 1."""
    exe, backbone, mmproj = model_files

    def factory(cmd, **kw):
        kw["stdout"].write(writes)
        kw["stdout"].flush()
        return FakeProcess(exit_immediately=True)

    return vlm.LlamaServerManager(
        exe=exe, backbone=backbone, mmproj=mmproj, host="127.0.0.1", port=9999,
        log_path=tmp_path / "llama-server.log", popen_factory=factory,
        health_check=lambda url: False, sleep=lambda s: None,
    )


def test_start_fails_when_process_exits_early(model_files, tmp_path):
    manager = _failing_start(model_files, tmp_path, b"mmproj load failed: bad magic\n")
    with pytest.raises(vlm.VLMServerStartupError) as excinfo:
        manager.start()
    assert "exited with code 1" in str(excinfo.value)
    assert "bad magic" in str(excinfo.value)  # log tail surfaces in the error
    assert not manager.is_running()


def test_a_failed_start_quotes_its_own_log_lines_not_the_previous_runs(model_files, tmp_path):
    """KI-157: the error quoted llama-server.log's last lines whoever wrote them, so a
    failed start showed the previous run's lines instead of its own."""
    (tmp_path / "llama-server.log").write_text("previous run: server is listening\n" * 30)
    manager = _failing_start(
        model_files, tmp_path,
        b"ggml_backend_cuda_buffer_type_alloc_buffer: allocating 4168.00 MiB on device 0: "
        b"cudaMalloc failed: out of memory\n")
    with pytest.raises(vlm.VLMServerStartupError) as excinfo:
        manager.start()
    assert "cudaMalloc failed: out of memory" in str(excinfo.value)
    assert "previous run" not in str(excinfo.value)


def test_a_failed_start_that_wrote_nothing_says_so(model_files, tmp_path):
    (tmp_path / "llama-server.log").write_text("previous run: server is listening\n")
    manager = _failing_start(model_files, tmp_path, b"")
    with pytest.raises(vlm.VLMServerStartupError) as excinfo:
        manager.start()
    assert "(llama-server wrote nothing to its log)" in str(excinfo.value)
    assert "previous run" not in str(excinfo.value)


def test_startup_timeout_kills_and_raises(model_files, tmp_path):
    clock = {"t": 0.0}

    def fake_clock():
        return clock["t"]

    def fake_sleep(seconds):
        clock["t"] += seconds

    process = FakeProcess()
    manager, _ = make_manager(
        model_files, tmp_path, process=process,
        health=lambda url: False, startup_timeout_s=3.0, clock=fake_clock,
    )
    manager._sleep = fake_sleep
    with pytest.raises(vlm.VLMServerStartupError, match="did not become ready"):
        manager.start()
    assert process.killed  # no zombie llama-server left behind
    assert not manager.is_running()


def test_stop_timeout_raises_backend_stop_timeout(model_files, tmp_path):
    process = FakeProcess(ignore_terminate=True)
    manager, _ = make_manager(model_files, tmp_path, process=process)
    manager.start()
    with pytest.raises(model_manager.BackendStopTimeout):
        manager.stop(timeout_s=0.01)
    # the Model Manager's documented fallback:
    manager.kill()
    assert process.killed
    assert not manager.is_running()


def test_stop_and_kill_are_safe_when_nothing_runs(model_files, tmp_path):
    manager, _ = make_manager(model_files, tmp_path)
    manager.stop(timeout_s=1.0)  # no-op
    manager.kill()  # no-op
    assert not manager.is_running()


# ---------------------------------------------------------------------------
# Model Manager integration: vlm is the real llama_server backend
# ---------------------------------------------------------------------------


def test_default_backend_is_mock_in_mock_mode():
    backend = model_manager._default_llama_backend()
    assert isinstance(backend, model_manager.MockLlamaServerBackend)


def test_default_backend_is_llama_server_manager_in_real_mode(monkeypatch):
    monkeypatch.setitem(config.COMPONENT_MODE, "vlm", "real")
    backend = model_manager._default_llama_backend()
    assert isinstance(backend, vlm.LlamaServerManager)
    assert backend is vlm.get_server_manager()  # the app-wide singleton


def test_model_manager_drives_real_manager_lifecycle(model_files, tmp_path):
    """acquire() starts llama-server via the manager; release_all()
    stops it -- lazy-load / release-all apply to the real backend."""
    server, process = make_manager(model_files, tmp_path)
    manager = model_manager.ModelManager(
        llama_server=server, comfyui=model_manager.MockComfyUIBackend(),
        clear_cuda_cache=lambda: False,
    )
    status = manager.acquire("text_hub", ["vlm"])
    assert status["loaded_models"] == ["vlm"]
    assert server.is_running()

    manager.release_all()
    assert not server.is_running()
    assert process.terminated
    assert manager.status()["loaded_models"] == []


def test_model_manager_hard_kills_wedged_real_manager(model_files, tmp_path):
    process = FakeProcess(ignore_terminate=True)
    server, _ = make_manager(model_files, tmp_path, process=process)
    manager = model_manager.ModelManager(
        llama_server=server, comfyui=model_manager.MockComfyUIBackend(),
        clear_cuda_cache=lambda: False,
    )
    manager.acquire("text_hub", ["vlm"])
    manager.release_all()  # graceful stop times out -> hard kill
    assert process.killed
    assert not server.is_running()


# ---------------------------------------------------------------------------
# VLMClient (real) -- against httpx.MockTransport
# ---------------------------------------------------------------------------


def make_client(handler) -> vlm.VLMClient:
    return vlm.VLMClient(
        base_url="http://127.0.0.1:9999",
        transport=httpx.MockTransport(handler),
    )


def test_client_chat_non_streaming_parses_openai_response():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["payload"] = json.loads(request.content)
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": "Paris."}}]
        })

    client = make_client(handler)
    answer = run(client.chat([vlm.make_text_message("user", "Capital of France?")]))
    assert answer == "Paris."
    assert seen["url"].endswith("/v1/chat/completions")
    assert seen["payload"]["stream"] is False
    assert seen["payload"]["messages"][0]["content"] == "Capital of France?"


def test_client_applies_memory_guard_before_sending():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["payload"] = json.loads(request.content)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "a red image"}}]
        })

    client = make_client(handler)
    run(client.chat([vlm.make_image_message("describe", make_data_url(4000, 2000))]))
    sent_url = seen["payload"]["messages"][0]["content"][1]["image_url"]["url"]
    assert image_size_of_data_url(sent_url) == (
        config.VLM_IMAGE_MAX_LONG_EDGE,
        config.VLM_IMAGE_MAX_LONG_EDGE // 2,
    )


def test_client_rejects_too_many_images_without_sending(monkeypatch):
    monkeypatch.setattr(config, "VLM_MAX_IMAGES_PER_PROMPT", 1)
    called = {"n": 0}

    def handler(request):
        called["n"] += 1
        return httpx.Response(200, json={"choices": []})

    client = make_client(handler)
    url = make_data_url(10, 10)
    with pytest.raises(vlm.TooManyImagesError):
        run(client.chat([vlm.make_image_message("two", url, url)]))
    assert called["n"] == 0  # refused BEFORE anything reached the server


def test_client_chat_stream_parses_sse_tokens():
    sse = (
        'data: {"choices": [{"delta": {"role": "assistant"}}]}\n\n'
        'data: {"choices": [{"delta": {"content": "Hel"}}]}\n\n'
        'data: {"choices": [{"delta": {"content": "lo"}}]}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(
            200, content=sse.encode(),
            headers={"content-type": "text/event-stream"},
        )

    client = make_client(handler)
    tokens = run(collect(client.chat_stream([vlm.make_text_message("user", "hi")])))
    assert tokens == ["Hel", "lo"]


def test_client_connect_error_names_the_lazy_load_contract():
    def handler(request):
        raise httpx.ConnectError("connection refused")

    client = make_client(handler)
    with pytest.raises(vlm.VLMNotRunningError, match="Model Manager"):
        run(client.chat([vlm.make_text_message("user", "hi")]))
    with pytest.raises(vlm.VLMNotRunningError):
        run(collect(client.chat_stream([vlm.make_text_message("user", "hi")])))


# ---------------------------------------------------------------------------
# MockVLMClient -- the sandbox behavior mock
# ---------------------------------------------------------------------------


def test_mock_client_echoes_the_prompt_topic():
    client = vlm.MockVLMClient()
    answer = run(client.chat([vlm.make_text_message("user", "the French Revolution")]))
    assert "the French Revolution" in answer
    assert "[mock vlm]" in answer


def test_mock_client_honors_the_persona_marker():
    client = vlm.MockVLMClient()
    answer = run(client.chat([
        vlm.make_text_message("system", "You are MathGPT, a math tutor."),
        vlm.make_text_message("user", "what is 2+2?"),
    ]))
    assert "persona: You are MathGPT" in answer


def test_mock_client_image_caption_is_deterministic():
    client = vlm.MockVLMClient()
    messages = [vlm.make_image_message("what is this?", make_data_url(64, 48))]
    first = run(client.chat(messages))
    second = run(client.chat(messages))
    assert first == second
    assert "64x48px" in first
    assert "sha256:" in first


def test_mock_client_caption_reflects_the_guarded_image():
    # the caption reports the DOWNSCALED size -> proof the guard ran
    client = vlm.MockVLMClient()
    answer = run(client.chat(
        [vlm.make_image_message("look", make_data_url(4096, 2048))]
    ))
    expected = config.VLM_IMAGE_MAX_LONG_EDGE
    assert f"{expected}x{expected // 2}px" in answer


def test_mock_client_enforces_the_image_cap(monkeypatch):
    monkeypatch.setattr(config, "VLM_MAX_IMAGES_PER_PROMPT", 1)
    client = vlm.MockVLMClient()
    url = make_data_url(10, 10)
    with pytest.raises(vlm.TooManyImagesError):
        run(client.chat([vlm.make_image_message("two", url, url)]))


def test_mock_client_stream_joins_to_the_full_answer():
    client = vlm.MockVLMClient()
    messages = [vlm.make_text_message("user", "hello there")]
    full = run(client.chat(messages))
    tokens = run(collect(client.chat_stream(messages)))
    assert len(tokens) > 1
    assert "".join(tokens) == full


def test_get_client_returns_mock_in_mock_mode(monkeypatch):
    monkeypatch.setattr(vlm, "_client", None)
    client = vlm.get_client()
    assert isinstance(client, vlm.MockVLMClient)
    assert vlm.get_client() is client  # singleton
    monkeypatch.setattr(vlm, "_client", None)  # don't leak into other tests


def test_get_client_returns_real_client_in_real_mode(monkeypatch):
    monkeypatch.setattr(vlm, "_client", None)
    monkeypatch.setitem(config.COMPONENT_MODE, "vlm", "real")
    client = vlm.get_client()
    assert isinstance(client, vlm.VLMClient)
    assert client.base_url == config.VLM_BASE_URL
    monkeypatch.setattr(vlm, "_client", None)


def test_mock_client_token_delay_defaults_to_config(monkeypatch):
    monkeypatch.setattr(config, "MOCK_STREAM_TOKEN_DELAY_S", 0.5)
    assert vlm.MockVLMClient().token_delay_s == 0.5
    assert vlm.MockVLMClient(token_delay_s=0).token_delay_s == 0.0


# ---------------------------------------------------------------------------
# SSE token streaming (Task 0.7) -- sse_token_stream / format_sse
# ---------------------------------------------------------------------------


class RecordingStreamClient:
    """A ChatClient whose chat_stream yields a fixed token list and records
    when it was closed -- so a test can prove disconnect stopped it."""

    def __init__(self, tokens):
        self._tokens = list(tokens)
        self.closed = False
        self.yielded = 0

    async def chat(self, messages, **kwargs):
        return "".join(self._tokens)

    async def chat_stream(self, messages, **kwargs):
        try:
            for token in self._tokens:
                self.yielded += 1
                yield token
        finally:
            # Closing the async generator (aclose / GC) runs this -- the
            # real VLMClient exits its httpx `async with` here, aborting
            # the llama-server request.
            self.closed = True


class NotRunningStreamClient:
    """chat_stream raises VLMNotRunningError (VLM never lazy-loaded)."""

    async def chat(self, messages, **kwargs):
        raise vlm.VLMNotRunningError("not running")

    async def chat_stream(self, messages, **kwargs):
        raise vlm.VLMNotRunningError("not running")
        yield  # pragma: no cover -- makes this an async generator


USER_MSG = [vlm.make_text_message("user", "hi")]


def token_event(token: str) -> str:
    return vlm.format_sse(json.dumps({"token": token}))


def test_format_sse_frames_one_event_with_a_blank_line():
    assert vlm.format_sse("hello") == "data: hello\n\n"


def test_sse_stream_emits_each_token_then_done():
    client = RecordingStreamClient(["Hel", "lo", "!"])
    events = run(collect(vlm.sse_token_stream(client, USER_MSG)))
    assert events == [
        token_event("Hel"),
        token_event("lo"),
        token_event("!"),
        vlm.format_sse(vlm.SSE_DONE),
    ]
    assert client.closed  # source stream cleaned up


def test_sse_stream_json_encodes_tokens_with_newlines():
    # a token containing a newline must not break SSE's blank-line framing
    client = RecordingStreamClient(["line1\nline2"])
    events = run(collect(vlm.sse_token_stream(client, USER_MSG)))
    assert events[0] == 'data: {"token": "line1\\nline2"}\n\n'
    # exactly two events (token + DONE): the embedded \n did not split it
    assert len(events) == 2
    assert json.loads(events[0][len("data: "):].strip())["token"] == "line1\nline2"


def test_sse_stream_stops_on_disconnect_without_done():
    client = RecordingStreamClient(["a", "b", "c", "d", "e"])
    calls = {"n": 0}

    async def is_disconnected():
        calls["n"] += 1
        return calls["n"] >= 3  # disconnect detected before the 3rd token

    events = run(collect(
        vlm.sse_token_stream(client, USER_MSG, is_disconnected=is_disconnected)
    ))
    # two tokens streamed, then disconnect -> NO [DONE] (nobody is listening)
    assert events == [token_event("a"), token_event("b")]
    assert all("[DONE]" not in e for e in events)
    # generation stopped server-side: the source stream was closed and did
    # not run to exhaustion (only 3 of 5 tokens were ever pulled)
    assert client.closed
    assert client.yielded < 5


def test_sse_stream_stays_open_while_connected():
    client = RecordingStreamClient(["x", "y"])

    async def never_disconnected():
        return False

    events = run(collect(
        vlm.sse_token_stream(client, USER_MSG, is_disconnected=never_disconnected)
    ))
    assert events == [token_event("x"), token_event("y"), vlm.format_sse(vlm.SSE_DONE)]


def test_sse_stream_surfaces_vlm_not_running_as_error_event():
    events = run(collect(vlm.sse_token_stream(NotRunningStreamClient(), USER_MSG)))
    assert len(events) == 2
    payload = json.loads(events[0][len("data: "):].strip())
    assert "not running" in payload["error"]
    assert events[-1] == vlm.format_sse(vlm.SSE_DONE)  # still terminated cleanly


def test_sse_stream_over_the_real_mock_client_reconstructs_the_reply():
    # end-to-end with the sandbox behavior mock (delay 0 to keep it fast):
    # concatenating the streamed tokens == the non-streamed answer.
    client = vlm.MockVLMClient(token_delay_s=0)
    messages = [vlm.make_text_message("user", "the French Revolution")]
    full = run(client.chat(messages))
    events = run(collect(vlm.sse_token_stream(client, messages)))
    assert events[-1] == vlm.format_sse(vlm.SSE_DONE)
    tokens = [
        json.loads(e[len("data: "):].strip())["token"]
        for e in events
        if e != vlm.format_sse(vlm.SSE_DONE)
    ]
    assert "".join(tokens) == full
    assert "the French Revolution" in "".join(tokens)


def test_a_stuck_ffmpeg_does_not_hold_a_video_question_forever(tmp_path, monkeypatch):
    # KI-006: neither call had a time limit.
    folder = tmp_path / "bin"
    folder.mkdir()
    for name in ("ffmpeg", "ffprobe"):
        (folder / name).write_text("#!/bin/sh\nexec sleep 20\n")
        (folder / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(config, "FFMPEG_FRAME_TIMEOUT_S", 0.3, raising=False)
    start = time.monotonic()
    with pytest.raises(vlm.VLMError, match="took too long"):
        vlm._extract_frames_ffmpeg(tmp_path / "clip.mp4", 4, None)
    (folder / "ffprobe").write_text("#!/bin/sh\necho 10.0\n")
    with pytest.raises(vlm.VLMError, match="took too long"):
        vlm._extract_frames_ffmpeg(tmp_path / "clip.mp4", 4, None)
    assert time.monotonic() - start < 10
