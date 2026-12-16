"""Tests for the Text Hub (Task 1.1 shell + Task 1.2 chatbot).

Task 1.2 turns `POST /api/text_hub/chat` into the real streamed chatbot:
personas (a system prompt per domain), session-aware answers (verbatim
history + rolling summary), the persona rules (one at a time; none ==
general; SWITCHING CLEARS THE SESSION), lazy VLM load on the first
message with the chatbot idle-unload policy, and image drop through the
VLM memory guard. Translation (Task 1.4), Essay (Task 1.5), and Novel (Task
1.6) are real too -- their dedicated test modules are tests/test_translate.py,
tests/test_writers.py, and tests/test_longform.py; only their router
validation/wiring contract is (re)checked here.

See `dev_phases/PHASE_1_TEXT_HUB.md` Tasks 1.1/1.2 and
`01_PROJECT_DESIGN.md` §3.2 / §3.4. The VLM is the sandbox behavior mock
(`vlm.MockVLMClient`), so streaming, persona routing, session recall, and
the clear-on-switch invariant are all exercised for real here; only the
generated *text* is a deterministic placeholder.
"""

from __future__ import annotations

import base64
import io
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import idle_policy, model_manager, resource_monitor, session, vlm
from backend.idle_policy import STYLE_CHATBOT, IdlePolicy
from backend.main import PRODUCTS, app
from backend.model_manager import ModelManager
from backend.products.text_hub import jobs, personas, service

client = TestClient(app)

TEXT_HUB_PRODUCT = next(p for p in PRODUCTS if p.id == "text_hub")


# ---------------------------------------------------------------------------
# Helpers + fixtures
# ---------------------------------------------------------------------------


def _sse_tokens(body: str) -> list[str]:
    """Pull the streamed token strings out of an SSE response body."""
    tokens: list[str] = []
    for block in body.split("\n\n"):
        line = block.strip()
        if not line.startswith("data:"):
            continue
        data = line[len("data:"):].strip()
        if not data or data == "[DONE]":
            continue
        payload = json.loads(data)
        if "token" in payload:
            tokens.append(payload["token"])
    return tokens


def _sse_reply(body: str) -> str:
    return "".join(_sse_tokens(body))


def _text_of(messages: list[dict]) -> str:
    """Flatten the text of every message the VLM was sent (system + turns),
    across plain-string and multimodal (list) content."""
    parts: list[str] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    parts.append(part["text"])
    return "\n".join(parts)


def _png_data_url(width: int, height: int, colour: str = "red") -> str:
    image = Image.new("RGB", (width, height), colour)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


@pytest.fixture()
def chat_env(monkeypatch, tmp_path):
    """Fresh app-wide manager/policy/session, the no-GPU VRAM fallback, a
    throwaway session temp root, and a zero-delay mock VLM installed as the
    app-wide client (so streams are instant and every call is recorded for
    inspection). Everything cleaned up after."""
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    store = session.get_store()
    monkeypatch.setattr(store, "tmp_root", tmp_path / "session_tmp")
    mock = vlm.MockVLMClient(token_delay_s=0)
    monkeypatch.setattr(vlm, "_client", mock)
    manager = model_manager.get_manager()
    policy = idle_policy.get_policy()
    manager.release_all()
    policy.clear()
    store.wipe_all()
    yield SimpleNamespace(mock=mock, manager=manager, policy=policy, store=store)
    manager.release_all()
    policy.clear()
    store.wipe_all()


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


# ---------------------------------------------------------------------------
# GET /api/text_hub/personas -- the sixteen selector chips (loads nothing)
# ---------------------------------------------------------------------------


def test_personas_endpoint_lists_the_sixteen(chat_env):
    response = client.get("/api/text_hub/personas")
    assert response.status_code == 200
    body = response.json()
    assert len(body) == 16
    assert [p["id"] for p in body] == [p.id for p in personas.list_personas()]
    for item in body:
        assert set(item.keys()) == {"id", "label", "description"}
        assert item["label"] and item["description"]
    # Loading the chips loads no model.
    assert chat_env.manager.status()["loaded_models"] == []


# ---------------------------------------------------------------------------
# POST /api/text_hub/chat -- SSE streaming, general + persona, lazy-load
# ---------------------------------------------------------------------------


def test_chat_streams_sse_and_lazy_loads_the_vlm_on_first_message(chat_env):
    assert chat_env.manager.status()["loaded_models"] == []  # lazy: nothing yet

    response = client.post(
        "/api/text_hub/chat", json={"message": "tell me about the Roman Empire"}
    )
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert response.headers.get("cache-control") == "no-cache"

    body = response.text
    assert body.rstrip().endswith("data: [DONE]")
    reply = _sse_reply(body)
    assert reply and "Roman Empire" in reply and "[mock vlm]" in reply

    # First message lazy-loaded the VLM (chatbot-style) -- visible on the meter.
    assert chat_env.manager.status()["loaded_models"] == ["vlm"]
    assert chat_env.manager.status()["active_product"] == "text_hub"
    assert client.get("/api/resources").json()["vram"]["used_gb"] == 6.05


def test_chat_general_mode_uses_the_general_system_prompt(chat_env):
    chat_env.mock.calls.clear()
    client.post("/api/text_hub/chat", json={"message": "hello", "persona": None})
    sent = chat_env.mock.calls[-1]["messages"]
    assert sent[0]["role"] == "system"
    assert sent[0]["content"] == personas.GENERAL.system_prompt


def test_chat_persona_reframes_the_system_prompt(chat_env):
    chat_env.mock.calls.clear()
    response = client.post(
        "/api/text_hub/chat",
        json={"message": "review my function", "persona": "software_engineer"},
    )
    assert response.status_code == 200
    sent = chat_env.mock.calls[-1]["messages"]
    assert sent[0]["content"] == personas.PERSONAS["software_engineer"].system_prompt
    # The mock echoes the system-prompt marker into the reply.
    assert "persona: You are a senior software engineer" in _sse_reply(response.text)


def test_chat_rejects_empty_message_and_loads_nothing(chat_env):
    assert client.post("/api/text_hub/chat", json={"message": "   "}).status_code == 422
    assert client.post("/api/text_hub/chat", json={}).status_code == 422
    assert chat_env.manager.status()["loaded_models"] == []


def test_chat_rejects_unknown_persona_with_404(chat_env):
    response = client.post(
        "/api/text_hub/chat", json={"message": "hi", "persona": "wizard"}
    )
    assert response.status_code == 404
    assert chat_env.manager.status()["loaded_models"] == []


# ---------------------------------------------------------------------------
# Session-aware answers: turn 3 references turn 1 (the demo's headline)
# ---------------------------------------------------------------------------


def test_chat_is_session_aware_turn_three_sees_turn_one(chat_env):
    # Turn 1 states a fact.
    client.post(
        "/api/text_hub/chat",
        json={"message": "My name is Marco and my favourite number is 42."},
    )
    # Turn 2, unrelated.
    client.post("/api/text_hub/chat", json={"message": "I live in Zurich."})
    # Turn 3 asks about turn 1 -- the messages sent to the VLM must carry it.
    chat_env.mock.calls.clear()
    client.post("/api/text_hub/chat", json={"message": "What is my favourite number?"})
    context = _text_of(chat_env.mock.calls[-1]["messages"])
    assert "favourite number is 42" in context
    assert "I live in Zurich." in context
    # Six turns accumulated (3 user + 3 assistant), all under one session.
    assert len(chat_env.store.get_turns("text_hub")) == 6


def test_chat_threads_the_rolling_summary_into_later_turns(chat_env, monkeypatch):
    # Shorten the rolling-summary trigger so a few turns compress the oldest
    # into the summary; then a later turn's prompt must carry that summary
    # (session recall THROUGH the rolling summary, not just verbatim turns).
    monkeypatch.setattr(chat_env.store, "max_turns", 4)
    monkeypatch.setattr(chat_env.store, "keep_recent_turns", 2)
    for i in range(4):
        client.post("/api/text_hub/chat", json={"message": f"fact {i}: value-{i}"})
    assert chat_env.store.get_summary("text_hub")  # a summary formed
    chat_env.mock.calls.clear()
    client.post("/api/text_hub/chat", json={"message": "recall please"})
    # The first call answers the message; the last one rolls the summary again.
    context = _text_of(chat_env.mock.calls[0]["messages"])
    assert "Summary of earlier conversation:" in context
    assert "fact 0: value-0" in context  # the user's own words (KI-182)


# ---------------------------------------------------------------------------
# The persona rules: switching CLEARS the session (server + provably)
# ---------------------------------------------------------------------------


def test_select_persona_clears_the_session_and_returns_the_affordance(chat_env):
    # Build up some general-mode history.
    client.post("/api/text_hub/chat", json={"message": "remember: the code is 1234"})
    assert chat_env.store.get_turns("text_hub")  # history exists

    response = client.post("/api/text_hub/chat/persona", json={"persona": "history"})
    assert response.status_code == 200
    body = response.json()
    assert body["persona"] == "history"
    assert body["label"] == "Historian"
    assert body["cleared"] is True
    assert body["turns_cleared"] == 2  # 1 user + 1 assistant
    assert "cleared" in body["message"].lower()
    # Server session is gone.
    assert chat_env.store.get_turns("text_hub") == []


def test_selecting_a_persona_loads_no_model(chat_env):
    response = client.post("/api/text_hub/chat/persona", json={"persona": "cooking"})
    assert response.status_code == 200
    assert chat_env.manager.status()["loaded_models"] == []


def test_unselecting_a_persona_returns_to_general_and_clears(chat_env):
    client.post("/api/text_hub/chat/persona", json={"persona": "finance"})
    client.post("/api/text_hub/chat", json={"message": "hi", "persona": "finance"})
    response = client.post("/api/text_hub/chat/persona", json={"persona": None})
    assert response.status_code == 200
    body = response.json()
    assert body["persona"] is None
    assert body["label"] == "General"
    assert "General" in body["message"]
    assert chat_env.store.get_turns("text_hub") == []


def test_select_persona_rejects_unknown_with_404(chat_env):
    assert (
        client.post("/api/text_hub/chat/persona", json={"persona": "wizard"}).status_code
        == 404
    )


def test_switching_persona_provably_clears_history_no_leak(chat_env):
    # A conversation in general mode carrying a distinctive fact.
    client.post(
        "/api/text_hub/chat",
        json={"message": "The secret passphrase is BANANA-77."},
    )
    client.post("/api/text_hub/chat", json={"message": "Got it?"})

    # Switch persona (the UI action), then send the first message as History.
    client.post("/api/text_hub/chat/persona", json={"persona": "history"})
    chat_env.mock.calls.clear()
    client.post(
        "/api/text_hub/chat",
        json={"message": "Tell me about Rome.", "persona": "history"},
    )
    context = _text_of(chat_env.mock.calls[-1]["messages"])
    # The prior persona's history is provably gone from the model's context.
    assert "BANANA-77" not in context
    # And the History system prompt is in force.
    assert context.startswith(personas.PERSONAS["history"].system_prompt.split("\n")[0])


def test_chat_defensively_clears_when_persona_changes_without_the_persona_route(chat_env):
    # Even if a client skips /chat/persona, sending a message under a
    # different persona clears the mismatched history first (the invariant
    # holds regardless of the client).
    client.post(
        "/api/text_hub/chat",
        json={"message": "codeword ORCHID", "persona": None},
    )
    chat_env.mock.calls.clear()
    client.post(
        "/api/text_hub/chat",
        json={"message": "hola", "persona": "cooking"},
    )
    context = _text_of(chat_env.mock.calls[-1]["messages"])
    assert "ORCHID" not in context
    assert context.startswith(personas.PERSONAS["cooking"].system_prompt.split("\n")[0])
    # Same-persona follow-ups are NOT cleared -- history builds normally.
    client.post("/api/text_hub/chat", json={"message": "tacos?", "persona": "cooking"})
    assert len(chat_env.store.get_turns("text_hub")) == 4  # hola + reply + tacos + reply


# ---------------------------------------------------------------------------
# Image drop -> the VLM memory guard (Qwen2.5-VL is a vision model)
# ---------------------------------------------------------------------------


def test_chat_passes_a_dropped_image_through_the_memory_guard(chat_env):
    # A 2000x1500 image must be downscaled to the 1024px long edge BEFORE the
    # VLM sees it (the mock caption reports the post-guard size, proving the
    # guard ran).
    response = client.post(
        "/api/text_hub/chat",
        json={"message": "what is this?", "images": [_png_data_url(2000, 1500)]},
    )
    assert response.status_code == 200
    reply = _sse_reply(response.text)
    assert "1024x768" in reply  # downscaled long edge
    assert "1 image" in reply


def test_chat_allows_an_image_with_no_text(chat_env):
    response = client.post(
        "/api/text_hub/chat", json={"message": "", "images": [_png_data_url(64, 64)]}
    )
    assert response.status_code == 200
    assert "image" in _sse_reply(response.text).lower()


def test_chat_saves_dropped_images_to_the_session_temp_folder(chat_env):
    client.post(
        "/api/text_hub/chat",
        json={"message": "hi", "images": [_png_data_url(64, 64)]},
    )
    temp_dir = chat_env.store.temp_dir("text_hub")
    saved = list(temp_dir.iterdir())
    assert saved and any("chat_image" in p.name for p in saved)


def test_chat_refuses_more_images_than_the_guard_allows(chat_env):
    from backend import config

    too_many = [_png_data_url(32, 32) for _ in range(config.VLM_MAX_IMAGES_PER_PROMPT + 1)]
    response = client.post(
        "/api/text_hub/chat", json={"message": "look", "images": too_many}
    )
    assert response.status_code == 422
    assert "too many images" in response.json()["detail"].lower()
    # Refused before anything loaded or any turn was recorded.
    assert chat_env.manager.status()["loaded_models"] == []
    assert chat_env.store.get_turns("text_hub") == []


def test_chat_records_that_an_image_was_attached_in_history(chat_env):
    client.post(
        "/api/text_hub/chat",
        json={"message": "describe", "images": [_png_data_url(48, 48)]},
    )
    turns = chat_env.store.get_turns("text_hub")
    user_turn = turns[0]
    assert "[attached 1 image(s)]" in user_turn.content


# ---------------------------------------------------------------------------
# Idle-unload: the chat feature is chatbot-style (~10-min window)
# ---------------------------------------------------------------------------


def test_chat_registers_chatbot_style_and_lingers_on_leave(chat_env):
    # Drive the real handler, then confirm the real policy tracks text_hub
    # under the chatbot style, and that LEAVING keeps the model resident
    # (service-style would unload immediately; chatbot lingers for its window).
    client.post("/api/text_hub/chat", json={"message": "hi"})
    assert chat_env.manager.status()["loaded_models"] == ["vlm"]
    snapshot = chat_env.policy.snapshot()["text_hub"]
    assert snapshot["styles"] == ["chatbot"]

    unloaded_now = chat_env.policy.product_left("text_hub")
    assert unloaded_now is False  # chatbot-style does not unload on leave
    assert chat_env.manager.status()["loaded_models"] == ["vlm"]


def test_text_hub_chat_idle_unloads_after_a_shortened_window():
    # A deterministic, fake-clock proof that the Text Hub chat feature's
    # ~10-min chatbot idle window fires (shortened here). Uses the SAME
    # product id + feature the handler registers, on an isolated policy +
    # manager so the singletons are untouched.
    clock = FakeClock()
    manager = ModelManager()  # mock backends in the sandbox
    policy = IdlePolicy(
        manager=manager, chatbot_idle_s=600.0, service_idle_s=300.0, clock=clock
    )
    policy.register_feature(service.PRODUCT_ID, service.CHAT_FEATURE, STYLE_CHATBOT)
    policy.touch(service.PRODUCT_ID, feature=service.CHAT_FEATURE)
    manager.acquire(service.PRODUCT_ID, ["vlm"])
    assert manager.status()["loaded_models"] == ["vlm"]

    # 9:59 idle -> still resident.
    clock.t = 599.0
    assert policy.sweep() == []
    assert manager.status()["loaded_models"] == ["vlm"]
    # 10:01 idle -> the sweeper unloads it.
    clock.t = 601.0
    assert policy.sweep() == [service.PRODUCT_ID]
    assert manager.status()["loaded_models"] == []


# ---------------------------------------------------------------------------
# The lazy-load rule: only an actual chat message loads a model.
# ---------------------------------------------------------------------------


def test_activate_and_persona_actions_load_nothing(chat_env):
    assert client.post("/api/products/text_hub/activate").status_code == 200
    client.get("/api/text_hub/personas")
    client.post("/api/text_hub/chat/persona", json={"persona": "movie"})
    assert chat_env.manager.status() == {
        "active_product": None,
        "loaded_models": [],
        "estimated_vram_gb": 0.0,
    }
    assert client.get("/api/resources").json()["vram"]["used_gb"] == 0.0


# ---------------------------------------------------------------------------
# POST /api/text_hub/translate -- real service-style translation (Task 1.4).
# Full coverage (language/register validation, chunking, KB-grounded
# terminology, the lazy-load + idle-policy wiring, all seven languages, an
# EN->DE->EN round trip) lives in tests/test_translate.py; this file keeps
# only the input-validation smoke test alongside the sibling stub checks.
# ---------------------------------------------------------------------------


def test_translate_rejects_empty_text_and_missing_target():
    assert (
        client.post(
            "/api/text_hub/translate", json={"text": "  ", "target_lang": "spanish"}
        ).status_code
        == 422
    )
    assert client.post("/api/text_hub/translate", json={"text": "hello"}).status_code == 422


# ---------------------------------------------------------------------------
# POST /api/text_hub/novel -- now the REAL Task-1.6 longform pipeline (an
# async job, like essay). Its full engine + async-job coverage lives in
# tests/test_longform.py; here the router owns the validation + wiring
# contract (empty-premise 422, a job is returned, the VLM lazy-loads on
# submit). Essay's empty-topic 422 is kept alongside for the same reason.
# ---------------------------------------------------------------------------


def test_novel_returns_a_job_and_completes(chat_env):
    # Submit returns a job immediately (novel is drafted chapter by chapter);
    # the premise rides in meta, and the background job finishes with a draft.
    response = client.post(
        "/api/text_hub/novel",
        json={"premise": "a robot learns to paint", "target_chapters": 1,
              "words_per_chapter": 300},
    )
    assert response.status_code == 200, response.text
    job = response.json()
    assert job["kind"] == "novel"
    assert job["status"] in ("pending", "running", "complete")
    assert job["meta"]["premise"] == "a robot learns to paint"
    assert jobs.join(job["id"], timeout=20), "novel job did not finish"
    final = client.get(f"/api/text_hub/job/{job['id']}").json()
    assert final["status"] == "complete"
    assert final["result"]["chapter_count"] == 1
    assert final["result"]["draft_markdown"]


def test_switching_persona_keeps_a_running_novel_job_and_its_draft(chat_env, monkeypatch):
    """KI-010: a persona switch clears the chat turns and the rolling summary
    only. A novel job that is mid-write keeps running, stays pollable, keeps
    its session-local draft index, and completes."""
    import asyncio
    import threading

    from backend import config
    from backend.products.text_hub import longform

    started, release = threading.Event(), threading.Event()
    real_run_novel = longform.run_novel

    async def gated_run_novel(spec, **kwargs):
        started.set()
        await asyncio.to_thread(release.wait, 20)
        return await real_run_novel(spec, **kwargs)

    monkeypatch.setattr(longform, "run_novel", gated_run_novel)

    client.post("/api/text_hub/chat", json={"message": "remember: the code is 1234"})
    response = client.post(
        "/api/text_hub/novel",
        json={"premise": "a robot learns to paint", "target_chapters": 1,
              "words_per_chapter": 300},
    )
    assert response.status_code == 200, response.text
    job_id = response.json()["id"]
    try:
        assert started.wait(10), "novel worker never started"
        draft_dir = (
            chat_env.store.temp_dir("text_hub") / config.NOVEL_DRAFT_INDEX_DIRNAME / job_id
        )
        assert draft_dir.is_dir()

        switched = client.post("/api/text_hub/chat/persona", json={"persona": "history"})
        assert switched.status_code == 200
        assert switched.json()["turns_cleared"] == 2
        assert chat_env.store.get_turns("text_hub") == []
        assert chat_env.store.get_summary("text_hub") == ""

        # The job survived the switch: still pollable, still running, and its
        # draft index was not deleted mid-write.
        polled = client.get(f"/api/text_hub/job/{job_id}")
        assert polled.status_code == 200
        assert polled.json()["status"] == "running"
        assert draft_dir.is_dir()
    finally:
        release.set()
    assert jobs.join(job_id, timeout=20), "novel job did not finish"
    final = client.get(f"/api/text_hub/job/{job_id}")
    assert final.status_code == 200
    assert final.json()["status"] == "complete"
    assert final.json()["result"]["chapter_count"] == 1


def test_novel_rejects_empty_premise():
    assert client.post("/api/text_hub/novel", json={"premise": "  "}).status_code == 422
    assert client.post("/api/text_hub/novel", json={}).status_code == 422


def test_essay_rejects_empty_topic():
    assert client.post("/api/text_hub/essay", json={"topic": " "}).status_code == 422
    assert client.post("/api/text_hub/essay", json={}).status_code == 422


def test_novel_lazy_loads_the_vlm_on_submit(chat_env):
    # Novel is service-style (Task 1.6): submitting lazy-loads the VLM through
    # the Model Manager (like Translate/Essay). Opening the page loads nothing;
    # only a submission does.
    response = client.post(
        "/api/text_hub/novel",
        json={"premise": "a premise", "target_chapters": 1, "words_per_chapter": 300},
    )
    assert response.status_code == 200
    assert "vlm" in chat_env.manager.status()["loaded_models"]
    jobs.join(response.json()["id"], timeout=20)


# ---------------------------------------------------------------------------
# The page: cards, chat view with personas + image drop, meters, no CDN.
# ---------------------------------------------------------------------------

CARD_VIEWS = ("chatbot", "translate", "novel", "essay")


def test_text_hub_page_renders_with_title_and_meters():
    response = client.get("/pages/text_hub.html")
    assert response.status_code == 200
    html = response.text
    assert TEXT_HUB_PRODUCT.name in html
    assert 'id="vram-fill"' in html and 'id="ram-fill"' in html
    assert 'id="release-vram-btn"' in html


def test_text_hub_page_has_all_four_cards_and_views():
    html = client.get("/pages/text_hub.html").text
    for view in CARD_VIEWS:
        assert f'class="hub-card" data-view="{view}"' in html, view
        assert f'id="view-{view}"' in html, view
    for name in ("Chatbot", "Translation", "Novel Writer", "Essay Writer"):
        assert name in html


def test_text_hub_chat_view_has_personas_streaming_and_image_drop():
    html = client.get("/pages/text_hub.html").text
    # Chat layout + persona selector + image attach UI (Task 1.2).
    assert 'id="chat-log"' in html and 'id="chat-form"' in html
    assert 'id="persona-chips"' in html
    assert 'id="chat-attachments"' in html
    assert 'id="chat-image-input"' in html
    assert 'accept="image/*"' in html
    # The service views keep their form/result layout.
    for prefix in ("translate", "novel", "essay"):
        assert f'id="{prefix}-form"' in html, prefix
        assert f'id="{prefix}-result"' in html, prefix


def test_text_hub_page_loads_stream_js_and_wires_session_wipe():
    html = client.get("/pages/text_hub.html").text
    assert "/js/stream.js" in html  # SSE reader (Phase-0 plumbing)
    assert "/js/text_hub.js" in html
    assert 'OfflineAI.wipeOnExit("text_hub")' in html


def test_text_hub_page_has_no_cdn_or_external_assets():
    html = client.get("/pages/text_hub.html").text
    assert "cdn." not in html.lower()
    assert "http://" not in html and "https://" not in html


def test_text_hub_js_uses_the_chat_persona_and_service_routes():
    js = client.get("/js/text_hub.js").text
    for path in (
        "/api/text_hub/personas",
        "/api/text_hub/chat/persona",
        "/api/text_hub/chat",
        "/api/text_hub/translate",
        "/api/text_hub/novel",
        "/api/text_hub/essay",
    ):
        assert path in js, path
    # It streams via the Phase-0 SSE reader.
    assert "streamChat" in js


def test_stream_js_supports_an_explicit_body_for_reuse():
    # Task 1.2 extends stream.js with a `body` passthrough so Text Hub's
    # {message, persona, images} shape reuses the one SSE reader.
    js = client.get("/js/stream.js").text
    assert "opts.body" in js


# ---------------------------------------------------------------------------
# A reply lands only in the chat it belongs to (KI-015)
# ---------------------------------------------------------------------------


class _ChatEndsFirst(vlm.MockVLMClient):
    """Runs `then()` after the last word of the reply and before the app stores it."""

    def __init__(self, then):
        super().__init__(token_delay_s=0)
        self.then = then

    async def chat_stream(self, messages, **kwargs):
        async for token in super().chat_stream(messages, **kwargs):
            yield token
        self.then()


def test_a_reply_does_not_land_in_the_chat_of_the_next_persona(chat_env, monkeypatch):
    def switch():
        chat_env.store.clear_chat("text_hub")  # what POST /chat/persona does
        chat_env.store.add_turn("text_hub", "user", "first words to the new persona")

    monkeypatch.setattr(vlm, "_client", _ChatEndsFirst(switch))
    response = client.post("/api/text_hub/chat", json={"message": "hello"})
    assert _sse_reply(response.text)
    turns = [(t.role, t.content) for t in chat_env.store.get_turns("text_hub")]
    assert turns == [("user", "first words to the new persona")]


@pytest.mark.parametrize("path, body", [
    ("/api/text_hub/chat", {"message": "hello"}),
    ("/api/atelier/wedding/chat", {"message": "hello"}),
    ("/api/dev/chat", {"prompt": "hello"}),
], ids=["text_hub", "wedding", "dev_chat"])
def test_a_reply_does_not_open_a_session_after_the_wipe(chat_env, monkeypatch, path, body):
    wiped = []

    def leave():
        product_id = next(p for p in chat_env.store.product_ids() if chat_env.store.get_turns(p))
        chat_env.store.wipe(product_id)
        wiped.append(product_id)

    monkeypatch.setattr(vlm, "_client", _ChatEndsFirst(leave))
    response = client.post(path, json=body)
    assert response.status_code == 200, response.text
    assert wiped
    assert not chat_env.store.has_session(wiped[0])


def test_a_chat_number_is_never_used_twice(chat_env):
    store = chat_env.store
    first = store.add_turn("text_hub", "user", "a")
    assert store.add_reply("text_hub", first, "b").role == "assistant"
    store.wipe("text_hub")
    second = store.add_turn("text_hub", "user", "c")
    assert store.add_reply("text_hub", first, "late") is None
    store.clear_chat("text_hub")
    assert store.add_reply("text_hub", second, "late") is None
    assert store.get_turns("text_hub") == []
