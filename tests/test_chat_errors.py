"""A chat reply that fails says why, and its message leaves the history (KI-011).

Before: only `VLMNotRunningError` reached the chat bubble. A context overflow
(llama-server's 400), a read timeout or a memory-guard error cut the stream
silently, and the unanswered user turn stayed in the history, so every later
message failed too until the page was left.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import idle_policy, model_manager, resource_monitor, session, vlm
from backend.main import app

client = TestClient(app)

OVERFLOW_BODY = {"error": {
    "code": 400, "message": "the request exceeds the available context size, try increasing it",
    "type": "exceed_context_size_error", "n_prompt_tokens": 21000, "n_ctx": 16384,
}}


def _run(coro):
    return asyncio.run(coro)


async def _collect(agen):
    return [item async for item in agen]


def _real_client(handler) -> vlm.VLMClient:
    return vlm.VLMClient(base_url="http://127.0.0.1:9999", transport=httpx.MockTransport(handler))


def _events(body: str) -> list:
    out = []
    for line in body.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            out.append(json.loads(line[len("data: "):]))
    return out


# ---------------------------------------------------------------------------
# The real client names what went wrong
# ---------------------------------------------------------------------------


def test_a_context_overflow_becomes_a_readable_error():
    stream = _real_client(lambda request: httpx.Response(400, json=OVERFLOW_BODY)).chat_stream(
        [vlm.make_text_message("user", "x")])
    with pytest.raises(vlm.VLMContextOverflowError) as raised:
        _run(_collect(stream))
    assert "too long for the model" in str(raised.value)
    assert "21000" in str(raised.value) and "16384" in str(raised.value)


def test_an_older_llama_servers_overflow_text_is_recognised_too():
    body = {"error": {"code": 400, "type": "invalid_request_error", "message":
                      "the request exceeds the available context size. try increasing the "
                      "context size or enable context shift"}}
    stream = _real_client(lambda request: httpx.Response(400, json=body)).chat_stream(
        [vlm.make_text_message("user", "x")])
    with pytest.raises(vlm.VLMContextOverflowError):
        _run(_collect(stream))


def test_an_error_inside_the_stream_and_a_timeout_are_reported():
    sse = ('data: {"choices": [{"delta": {"content": "Hel"}}]}\n\n'
           'data: {"error": {"code": 500, "message": "out of memory", "type": "server_error"}}\n\n')

    def mid_stream(request):
        return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream"})

    with pytest.raises(vlm.VLMRequestError, match="out of memory"):
        _run(_collect(_real_client(mid_stream).chat_stream([vlm.make_text_message("user", "x")])))

    def slow(request):
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(vlm.VLMRequestError, match="stopped answering"):
        _run(_collect(_real_client(slow).chat_stream([vlm.make_text_message("user", "x")])))


# ---------------------------------------------------------------------------
# The SSE relay puts every failure in the bubble
# ---------------------------------------------------------------------------


class _FailingClient:
    def __init__(self, exc):
        self.exc = exc

    async def chat_stream(self, messages, **kwargs):
        yield "Partial "
        raise self.exc


@pytest.mark.parametrize("exc", [
    vlm.VLMContextOverflowError("This message is too long for the model."),
    vlm.MemoryGuardError("image too large"),
    RuntimeError("something odd"),
])
def test_every_failure_reaches_the_bubble_and_calls_on_error(exc):
    seen = {}

    async def on_error(message):
        seen["error"] = message

    async def on_complete(reply):
        seen["complete"] = reply

    events = _run(_collect(vlm.sse_token_stream(
        _FailingClient(exc), [vlm.make_text_message("user", "x")],
        on_complete=on_complete, on_error=on_error)))
    assert json.loads(events[0][len("data: "):]) == {"token": "Partial "}
    error = json.loads(events[1][len("data: "):])["error"]
    assert str(exc) in error
    assert events[-1] == vlm.format_sse(vlm.SSE_DONE)
    assert seen == {"error": error}  # on_complete never ran


# ---------------------------------------------------------------------------
# The chats drop the unanswered message, so the next one works
# ---------------------------------------------------------------------------


class _FailOnce:
    """The app-wide chat client: the first reply overflows, later ones are
    the mock's."""

    def __init__(self):
        self.mock = vlm.MockVLMClient(token_delay_s=0)
        self.failed = False
        self.sent = []

    async def chat(self, messages, **kwargs):
        return await self.mock.chat(messages, **kwargs)

    async def chat_stream(self, messages, **kwargs):
        self.sent.append([m.get("content") for m in messages])
        if not self.failed:
            self.failed = True
            raise vlm.VLMContextOverflowError("This message is too long for the model.")
        async for token in self.mock.chat_stream(messages, **kwargs):
            yield token


@pytest.fixture()
def env(monkeypatch, tmp_path):
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    store = session.get_store()
    monkeypatch.setattr(store, "tmp_root", tmp_path / "session_tmp")
    fake = _FailOnce()
    monkeypatch.setattr(vlm, "_client", fake)
    manager = model_manager.get_manager()
    policy = idle_policy.get_policy()
    manager.release_all()
    policy.clear()
    store.wipe_all()
    yield fake, store
    manager.release_all()
    policy.clear()
    store.wipe_all()


@pytest.mark.parametrize("url, body, product_id", [
    ("/api/text_hub/chat", lambda text: {"message": text}, "text_hub"),
    ("/api/atelier/wedding/chat", lambda text: {"message": text}, "atelier_wedding"),
    ("/api/dev/chat", lambda text: {"product_id": "text_hub", "prompt": text}, "text_hub"),
])
def test_a_failed_reply_leaves_no_turn_and_the_next_message_works(env, url, body, product_id):
    fake, store = env
    huge = "word " * 5000
    first = client.post(url, json=body(huge))
    assert first.status_code == 200
    assert _events(first.text)[-1] == {"error": "This message is too long for the model."}
    assert [t.role for t in store.get_turns(product_id)] == []  # the huge one is gone

    second = client.post(url, json=body("a short question"))
    assert second.status_code == 200
    assert not any("error" in e for e in _events(second.text))
    assert [t.role for t in store.get_turns(product_id)] == ["user", "assistant"]
    assert store.get_turns(product_id)[0].content.startswith("a short question")
    assert not any(huge.strip() in str(part) for part in fake.sent[-1])  # not sent again


def test_a_refused_load_leaves_no_turn_either(env, monkeypatch):
    _, store = env

    def refuse(*args, **kwargs):
        raise model_manager.ModelBusyError(
            "Busy: the Audio Studio music generation is still running. Try again when it finishes.")

    monkeypatch.setattr(model_manager.get_manager(), "acquire", refuse)
    response = client.post("/api/text_hub/chat", json={"message": "hello"})
    assert response.status_code == 503
    assert response.json()["detail"].startswith("Busy: the Audio Studio music generation")
    assert store.get_turns("text_hub") == []
