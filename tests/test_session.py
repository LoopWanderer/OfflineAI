"""Tests for backend.session (Task 0.8 -- ephemeral sessions, rolling
summary, wipe-on-exit).

Everything here runs FOR REAL in the sandbox (dev_phases/01_SANDBOX_WORKFLOW.md
sec 2): the in-memory store, the temp-upload file lifecycle, the secure
delete, the token estimator, and the rolling-summary trigger are all pure
Python. Only the VLM call underneath `maybe_roll_summary()` is the mock --
here a tiny fake client (and, in one integration test, the real
`vlm.MockVLMClient`), so the trigger and plumbing are proven end-to-end and
only summary *quality* is deferred to Phase 8.
"""

import asyncio
import json
import os
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import config, session, vlm
from backend import session as session_module
from backend.main import app
from backend.session import (
    ChatTurn,
    SessionStore,
    UnsafeProductIdError,
    estimate_tokens,
    maybe_roll_summary,
    secure_delete_tree,
)

client = TestClient(app)


def run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture()
def store(tmp_path):
    """A fresh store with a throwaway temp root and tiny thresholds so the
    rolling-summary trigger fires without a long conversation."""
    return SessionStore(
        tmp_root=tmp_path / "session_tmp",
        max_turns=6,
        keep_recent_turns=2,
        max_tokens=1_000_000,  # keep the token path out of the way by default
        summary_max_tokens=64,
    )


class FakeSummaryClient:
    """A stand-in VLM chat client that records the messages it was asked to
    summarize and returns a deterministic summary. Matches the async
    `ChatClient.chat` contract."""

    def __init__(self, reply="SUMMARY: earlier conversation compressed."):
        self.reply = reply
        self.calls = []

    async def chat(self, messages, *, max_tokens=1024, temperature=0.7,
                   max_images=None):
        self.calls.append(
            {"messages": messages, "max_tokens": max_tokens,
             "temperature": temperature}
        )
        return self.reply


def fill_turns(store, product_id, n, *, prefix="msg"):
    for i in range(n):
        role = "user" if i % 2 == 0 else "assistant"
        store.add_turn(product_id, role, f"{prefix} {i}")


# ---------------------------------------------------------------------------
# Token estimator
# ---------------------------------------------------------------------------


def test_estimate_tokens_is_zero_for_empty_and_monotonic():
    assert estimate_tokens("") == 0
    assert estimate_tokens("a") >= 1
    assert estimate_tokens("a" * 100) > estimate_tokens("a" * 10)


def test_estimate_tokens_uses_configured_chars_per_token(monkeypatch):
    monkeypatch.setattr(config, "SESSION_CHARS_PER_TOKEN", 4)
    assert estimate_tokens("x" * 8) == 2
    monkeypatch.setattr(config, "SESSION_CHARS_PER_TOKEN", 2)
    assert estimate_tokens("x" * 8) == 4


# ---------------------------------------------------------------------------
# Store basics -- memory only
# ---------------------------------------------------------------------------


def test_get_or_create_is_idempotent_and_lazy(store):
    assert not store.has_session("text_hub")
    s1 = store.get_or_create("text_hub")
    s2 = store.get_or_create("text_hub")
    assert s1 is s2
    assert store.has_session("text_hub")
    assert store.product_ids() == ["text_hub"]


def test_add_turn_and_get_turns_returns_a_copy(store):
    store.add_turn("text_hub", "user", "hello")
    store.add_turn("text_hub", "assistant", "hi there")
    turns = store.get_turns("text_hub")
    assert [t.role for t in turns] == ["user", "assistant"]
    assert [t.content for t in turns] == ["hello", "hi there"]
    # mutating the returned list must not affect the store
    turns.append(ChatTurn("user", "leak?"))
    assert len(store.get_turns("text_hub")) == 2


def test_transient_results_are_stored_and_retrieved(store):
    store.record_result("image_studio", "last_render", {"w": 512, "h": 512})
    assert store.get_result("image_studio", "last_render") == {"w": 512, "h": 512}
    assert store.get_result("image_studio", "missing", default=7) == 7


def test_get_turns_and_summary_default_empty_for_unknown_product(store):
    assert store.get_turns("nope") == []
    assert store.get_summary("nope") == ""


# ---------------------------------------------------------------------------
# Temp uploads -- the only on-disk foothold
# ---------------------------------------------------------------------------


def test_memory_only_session_never_touches_disk(store):
    # Chat turns + a result but NO upload: nothing is written to disk.
    store.add_turn("text_hub", "user", "a secret message")
    store.record_result("text_hub", "k", "v")
    assert not store.tmp_root.exists()


def test_temp_dir_is_created_lazily_inside_the_root(store):
    assert not store.tmp_root.exists()
    folder = store.temp_dir("text_hub")
    assert folder.exists() and folder.is_dir()
    assert folder.parent == store.tmp_root
    assert folder.name == "text_hub"


def test_save_upload_writes_into_the_session_folder(store):
    path = store.save_upload("text_hub", "photo.png", b"\x89PNG data")
    assert path.exists()
    assert path.read_bytes() == b"\x89PNG data"
    assert path.parent == store.temp_dir("text_hub")
    assert path.suffix == ".png"  # extension preserved (content-type later)


def test_save_upload_sanitizes_names_and_resists_traversal(store):
    # A crafted filename can never escape the session's temp folder.
    path = store.save_upload("text_hub", "../../etc/passwd", b"x")
    folder = store.temp_dir("text_hub")
    assert path.parent == folder
    assert path.resolve().parent == folder.resolve()


def test_save_upload_does_not_clobber_same_named_files(store):
    p1 = store.save_upload("text_hub", "a.txt", b"one")
    p2 = store.save_upload("text_hub", "a.txt", b"two")
    assert p1 != p2
    assert p1.read_bytes() == b"one"
    assert p2.read_bytes() == b"two"


def test_unsafe_product_id_for_temp_folder_raises(store):
    with pytest.raises(UnsafeProductIdError):
        store.temp_dir("///")


# ---------------------------------------------------------------------------
# Secure delete + wipe
# ---------------------------------------------------------------------------


def test_secure_delete_tree_removes_files_and_dirs(tmp_path):
    root = tmp_path / "tree"
    (root / "sub").mkdir(parents=True)
    (root / "a.bin").write_bytes(b"secret")
    (root / "sub" / "b.bin").write_bytes(b"more secret")
    secure_delete_tree(root)
    assert not root.exists()


def _watched(monkeypatch, root):
    """Every flush and every delete, in order, and what the files held at the first one."""
    seen, held, lock, real_fsync, real_unlink = [], {}, threading.Lock(), os.fsync, Path.unlink

    def note(step, name):
        with lock:  # the others wait here, so nothing is deleted while the first one looks
            if not seen:
                held.update({p.name: p.read_bytes() for p in root.rglob("*") if p.is_file()})
            seen.append((step, name))

    def fsync(fd):
        note("flush", Path(os.readlink(f"/proc/self/fd/{fd}")).name)
        real_fsync(fd)

    def unlink(path, *args, **kwargs):
        note("delete", path.name)
        real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(Path, "unlink", unlink)
    return seen, held


@pytest.mark.parametrize("threads", [True, False])
def test_all_files_are_overwritten_before_the_first_wait_and_the_first_delete(tmp_path, monkeypatch, threads):
    """KI-235: one after the other, 315 files took four and a half minutes."""
    root = tmp_path / "tree"
    (root / "sub").mkdir(parents=True)
    secrets = {f"{n}.wav": bytes([n]) * (1000 + n) for n in range(40)}
    for n, (name, secret) in enumerate(secrets.items()):
        (root / ("sub" if n % 2 else "") / name).write_bytes(secret)
    monkeypatch.setattr(session_module, "_OVERWRITE_CHUNK", 300)  # in pieces, to the last byte
    if not threads:  # the interpreter is shutting down
        monkeypatch.setattr(session_module, "ThreadPoolExecutor", lambda *a, **k: (_ for _ in ()).throw(RuntimeError()))
    seen, at_first_wait = _watched(monkeypatch, root)
    secure_delete_tree(root)
    assert not root.exists()
    assert seen[0][0] == "flush" and set(at_first_wait) == set(secrets)
    for name, secret in secrets.items():
        # Same length, and nothing of it left: not a run of eight bytes.
        assert len(at_first_wait[name]) == len(secret) and secret[:8] not in at_first_wait[name]
        steps = [step for step, of in seen if of == name]
        assert steps == ["flush", "delete"]  # each was on the disk before it was deleted


def test_a_file_that_cannot_be_overwritten_is_deleted_all_the_same(tmp_path, monkeypatch):
    root = tmp_path / "tree"
    root.mkdir()
    (root / "a.bin").write_bytes(b"secret")
    monkeypatch.setattr(os, "urandom", lambda n: (_ for _ in ()).throw(OSError("no")))
    monkeypatch.setattr(os, "fsync", lambda fd: (_ for _ in ()).throw(OSError("no")))
    secure_delete_tree(root)
    assert not root.exists()


def test_a_link_in_the_temp_folder_is_removed_and_what_it_points_to_stays(tmp_path):
    outside = tmp_path / "mine.txt"
    outside.write_bytes(b"mine")
    root = tmp_path / "tree"
    root.mkdir()
    (root / "link.txt").symlink_to(outside)
    (root / "gone.txt").symlink_to(tmp_path / "nowhere")
    secure_delete_tree(root)
    assert not root.exists() and outside.read_bytes() == b"mine"


def test_secure_delete_tree_is_a_noop_on_missing_path(tmp_path):
    secure_delete_tree(tmp_path / "does_not_exist")  # must not raise


def test_wipe_clears_memory_and_securely_deletes_temp_folder(store):
    store.add_turn("text_hub", "user", "hi")
    store.record_result("text_hub", "k", "v")
    upload = store.save_upload("text_hub", "drop.txt", b"payload")
    folder = store.temp_dir("text_hub")
    assert upload.exists() and folder.exists()

    stats = store.wipe("text_hub")

    assert stats["turns"] == 1
    assert stats["results"] == 1
    assert stats["had_temp_dir"] == 1
    # memory gone
    assert not store.has_session("text_hub")
    assert store.get_turns("text_hub") == []
    # disk gone -- the session folder is removed and the root is left empty
    assert not upload.exists()
    assert not folder.exists()
    assert list(store.tmp_root.iterdir()) == []


def test_wipe_is_idempotent_on_a_missing_session(store):
    stats = store.wipe("never_opened")
    assert stats == {"turns": 0, "results": 0, "had_temp_dir": 0}


def test_wipe_all_removes_every_session_and_the_root(store):
    store.save_upload("text_hub", "x.txt", b"1")
    store.save_upload("image_studio", "y.txt", b"2")
    store.add_turn("audio_studio", "user", "hello")
    assert store.tmp_root.exists()

    n = store.wipe_all()

    assert n == 3
    assert store.product_ids() == []
    assert not store.tmp_root.exists()  # nothing session-related left on disk


def test_wipe_hooks_run_with_the_product_id_and_with_none_for_wipe_all(store):
    # KI-137: per-product state kept outside the store goes with the wipe.
    calls = []
    session.add_wipe_hook("test.recorder", calls.append)

    def broken(_product_id):
        raise RuntimeError("hook failed")

    session.add_wipe_hook("test.broken", broken)
    try:
        store.add_turn("image_studio", "user", "hi")
        store.wipe("image_studio")          # a failing hook doesn't stop the wipe
        assert not store.has_session("image_studio")
        store.wipe("never_opened")          # hooks run even with nothing in the store
        store.wipe_all()
    finally:
        session.remove_wipe_hook("test.recorder")
        session.remove_wipe_hook("test.broken")
    assert calls == ["image_studio", "never_opened", None]


# ---------------------------------------------------------------------------
# Rolling summary -- trigger + application (VLM mocked)
# ---------------------------------------------------------------------------


def test_needs_summary_false_until_over_threshold(store):
    # keep_recent=2, max_turns=6 -> a summary is only due past 6 turns.
    fill_turns(store, "text_hub", 6)
    assert store.needs_summary("text_hub") is False
    store.add_turn("text_hub", "user", "one more")  # 7 turns
    assert store.needs_summary("text_hub") is True


def test_needs_summary_triggers_on_the_token_threshold(tmp_path):
    # High turn cap, tiny token cap: the token path fires first.
    s = SessionStore(
        tmp_root=tmp_path / "t", max_turns=1000, keep_recent_turns=2,
        max_tokens=5,
    )
    s.add_turn("text_hub", "user", "x")
    s.add_turn("text_hub", "assistant", "y")
    assert s.needs_summary("text_hub") is False  # <= keep_recent
    s.add_turn("text_hub", "user", "a much longer message that blows the cap")
    assert s.needs_summary("text_hub") is True


def test_maybe_roll_summary_compresses_oldest_keeps_recent_verbatim(store):
    fill_turns(store, "text_hub", 7)  # over the cap of 6, keep_recent=2
    fake = FakeSummaryClient()

    rolled = run(maybe_roll_summary("text_hub", store=store, client=fake))

    assert rolled is True
    # exactly one VLM summarization call happened
    assert len(fake.calls) == 1
    # the two most recent turns stay verbatim; the rest were folded in
    turns = store.get_turns("text_hub")
    assert [t.content for t in turns] == ["msg 5", "msg 6"]
    assert store.get_summary("text_hub") == "SUMMARY: earlier conversation compressed."
    # the summarized excerpt the VLM saw contained the OLD turns, not the kept ones
    user_prompt = fake.calls[0]["messages"][-1]["content"]
    assert "msg 0" in user_prompt and "msg 4" in user_prompt
    assert "msg 6" not in user_prompt
    assert fake.calls[0]["max_tokens"] == store.summary_max_tokens


def test_maybe_roll_summary_folds_in_the_prior_summary(store):
    store.get_or_create("text_hub").summary = "PRIOR SUMMARY."
    fill_turns(store, "text_hub", 7)
    fake = FakeSummaryClient(reply="SECOND SUMMARY.")

    run(maybe_roll_summary("text_hub", store=store, client=fake))

    user_prompt = fake.calls[0]["messages"][-1]["content"]
    assert "PRIOR SUMMARY." in user_prompt
    assert store.get_summary("text_hub") == "SECOND SUMMARY."


def test_maybe_roll_summary_is_a_noop_below_threshold(store):
    fill_turns(store, "text_hub", 3)
    fake = FakeSummaryClient()
    rolled = run(maybe_roll_summary("text_hub", store=store, client=fake))
    assert rolled is False
    assert fake.calls == []  # the VLM was never called
    assert store.get_summary("text_hub") == ""


def test_maybe_roll_summary_end_to_end_with_the_real_mock_vlm(store):
    # Integration through the established vlm.MockVLMClient interface.
    fill_turns(store, "text_hub", 8)
    rolled = run(
        maybe_roll_summary(
            "text_hub", store=store, client=vlm.MockVLMClient(token_delay_s=0)
        )
    )
    assert rolled is True
    assert store.get_summary("text_hub")  # a non-empty summary landed
    assert len(store.get_turns("text_hub")) == store.keep_recent_turns


def test_repeated_summarization_keeps_context_bounded(store):
    fake = FakeSummaryClient()
    # Drive many turns with a summarization pass after each add -- the
    # verbatim history must never grow past the turn cap.
    for i in range(30):
        store.add_turn("text_hub", "user" if i % 2 == 0 else "assistant", f"m{i}")
        run(maybe_roll_summary("text_hub", store=store, client=fake))
        assert len(store.get_turns("text_hub")) <= store.max_turns


# ---------------------------------------------------------------------------
# Ephemeral guarantee: a wipe mid-summarization discards the summary
# ---------------------------------------------------------------------------


def test_apply_summary_discarded_when_session_wiped_during_the_call(store):
    fill_turns(store, "text_hub", 7)
    plan = store.plan_summary("text_hub")
    assert plan is not None
    # The user leaves (wipe) while the VLM is still summarizing.
    store.wipe("text_hub")
    applied = store.apply_summary("text_hub", plan, "late summary")
    assert applied is False
    assert not store.has_session("text_hub")  # the wipe wins -- no resurrection


def test_clear_chat_keeps_results_and_temp_files(store):
    """KI-010: clearing a chat (e.g. a persona switch) drops the turns and the
    rolling summary only; transient results (jobs) and temp files stay."""
    fill_turns(store, "text_hub", 4)
    store.get_or_create("text_hub").summary = "old summary"
    store.record_result("text_hub", "job", {"id": "novel-1"})
    upload = store.save_upload("text_hub", "draft.txt", b"chapter one")
    assert store.clear_chat("text_hub") == 4
    assert store.get_turns("text_hub") == []
    assert store.get_summary("text_hub") == ""
    assert store.get_result("text_hub", "job") == {"id": "novel-1"}
    assert upload.read_bytes() == b"chapter one"
    assert store.clear_chat("no_such_product") == 0


def test_apply_summary_discarded_when_chat_cleared_during_the_call(store):
    # A summary of the OLD chat must not land in the chat that replaced it,
    # even when enough new turns arrived meanwhile to satisfy the plan.
    fill_turns(store, "text_hub", 7)
    plan = store.plan_summary("text_hub")
    assert plan is not None
    store.clear_chat("text_hub")
    fill_turns(store, "text_hub", 7)
    assert store.apply_summary("text_hub", plan, "summary of the old chat") is False
    assert store.get_summary("text_hub") == ""
    assert len(store.get_turns("text_hub")) == 7


def test_maybe_roll_summary_discards_result_if_wiped_mid_call(store):
    fill_turns(store, "text_hub", 7)

    class WipingClient:
        async def chat(self, messages, **kwargs):
            # Simulate a page-leave wipe racing the summary call.
            store.wipe("text_hub")
            return "summary that must be dropped"

    rolled = run(maybe_roll_summary("text_hub", store=store, client=WipingClient()))
    assert rolled is False
    assert not store.has_session("text_hub")


# ---------------------------------------------------------------------------
# build_chat_messages -- proves the rolling summary is actually used
# ---------------------------------------------------------------------------


def test_build_chat_messages_injects_summary_and_turns(store):
    store.get_or_create("text_hub").summary = "We discussed the Roman Empire."
    store.add_turn("text_hub", "user", "and its fall?")
    store.add_turn("text_hub", "assistant", "476 AD in the West.")

    messages = store.build_chat_messages("text_hub", system="You are a historian.")

    assert messages[0] == {"role": "system", "content": "You are a historian."}
    assert messages[1]["role"] == "system"
    assert "Roman Empire" in messages[1]["content"]
    assert messages[2] == {"role": "user", "content": "and its fall?"}
    assert messages[3] == {"role": "assistant", "content": "476 AD in the West."}


def test_build_chat_messages_omits_summary_when_empty(store):
    store.add_turn("text_hub", "user", "hi")
    messages = store.build_chat_messages("text_hub")
    assert messages == [{"role": "user", "content": "hi"}]


# ---------------------------------------------------------------------------
# The wipe ROUTE -- session memory + temp files + service-model unload
# ---------------------------------------------------------------------------


@pytest.fixture()
def clean_env(monkeypatch, tmp_path):
    """Fresh app-wide store/policy/manager with the store's temp root in a
    throwaway dir; VRAM meter on the no-GPU (Model Manager estimate)
    fallback; cleanup guaranteed."""
    from backend import idle_policy, model_manager, resource_monitor

    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    store = session.get_store()
    monkeypatch.setattr(store, "tmp_root", tmp_path / "session_tmp")
    manager = model_manager.get_manager()
    policy = idle_policy.get_policy()
    store.wipe_all()
    manager.release_all()
    policy.clear()
    yield store, policy, manager
    store.wipe_all()
    manager.release_all()
    policy.clear()


def test_wipe_route_clears_session_memory_and_temp_files(clean_env):
    store, _, _ = clean_env
    # A live service session: models loaded + chat state + a temp upload.
    client.post(
        "/api/dev/submit",
        json={"product_id": "image_studio", "style": "service",
              "model_keys": ["image_control"]},
    )
    store.add_turn("image_studio", "user", "stage this room")
    upload = store.save_upload("image_studio", "room.jpg", b"jpegbytes")
    assert store.has_session("image_studio")
    assert upload.exists()
    assert client.get("/api/models/status").json()["loaded_models"] == [
        "image_control"
    ]

    response = client.post(
        "/api/session/wipe", json={"product_id": "image_studio"}
    )
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

    # session memory gone
    assert not store.has_session("image_studio")
    # temp file securely deleted
    assert not upload.exists()
    # service-style models unloaded immediately (Task 0.5 path still wired)
    assert client.get("/api/models/status").json() == {
        "active_product": None,
        "loaded_models": [],
        "estimated_vram_gb": 0.0,
    }


def test_wipe_route_accepts_a_sendbeacon_style_json_body(clean_env):
    store, _, _ = clean_env
    store.add_turn("text_hub", "user", "remember me?")
    assert store.has_session("text_hub")

    # navigator.sendBeacon posts the Blob with Content-Type application/json.
    response = client.post(
        "/api/session/wipe",
        content=json.dumps({"product_id": "text_hub"}),
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 200
    assert not store.has_session("text_hub")


def test_wipe_route_without_a_product_id_wipes_all_sessions(clean_env):
    store, _, _ = clean_env
    store.add_turn("text_hub", "user", "a")
    store.save_upload("image_studio", "b.txt", b"b")
    assert store.product_ids()

    response = client.post("/api/session/wipe")
    assert response.status_code == 200
    assert store.product_ids() == []
    assert not store.tmp_root.exists()


# ---------------------------------------------------------------------------
# End-to-end: the session-aware dev chat handler records turns, keeps chat
# memory across messages, and a page-leave wipe drops it all.
# ---------------------------------------------------------------------------


@pytest.fixture()
def fast_mock_vlm(monkeypatch):
    monkeypatch.setattr(vlm, "_client", vlm.MockVLMClient(token_delay_s=0))
    yield vlm._client
    monkeypatch.setattr(vlm, "_client", None)


def test_dev_chat_records_turns_and_leaving_wipes_the_session(clean_env, fast_mock_vlm):
    store, _, manager = clean_env
    assert not store.has_session("text_hub")

    r = client.post("/api/dev/chat", json={"prompt": "hello there"})
    assert r.status_code == 200
    _ = r.text  # drain the SSE stream so the on_complete hook records the reply

    # the user turn AND the completed assistant turn are now in the session
    turns = store.get_turns("text_hub")
    assert [t.role for t in turns] == ["user", "assistant"]
    assert turns[0].content == "hello there"
    assert turns[1].content  # the mock reply was recorded

    # leaving the page wipes the session and unloads the (chatbot) VLM only
    # via its idle window -- the wipe itself clears the memory immediately
    client.post("/api/session/wipe", json={"product_id": "text_hub"})
    assert not store.has_session("text_hub")


def test_dev_chat_carries_history_into_the_next_message(clean_env, fast_mock_vlm):
    store, _, _ = clean_env
    assert client.post(
        "/api/dev/chat", json={"prompt": "first question"}
    ).status_code == 200
    assert client.post(
        "/api/dev/chat", json={"prompt": "second question"}
    ).status_code == 200

    # 2 user + 2 assistant turns accumulated in memory
    assert len(store.get_turns("text_hub")) == 4

    # the VLM's most recent call saw the growing history (both user turns +
    # the first assistant reply + the second user turn), proving the session
    # context is actually threaded through.
    last_messages = fast_mock_vlm.calls[-1]["messages"]
    user_contents = [
        m["content"] for m in last_messages if m.get("role") == "user"
    ]
    assert "first question" in user_contents
    assert "second question" in user_contents


# ---------------------------------------------------------------------------
# Frontend wiring -- the sendBeacon page-leave hook is served + referenced
# ---------------------------------------------------------------------------


def test_session_wipe_js_is_served_locally_no_cdn():
    js = client.get("/js/session_wipe.js")
    assert js.status_code == 200
    assert "sendBeacon" in js.text
    assert "pagehide" in js.text
    assert "wipeOnExit" in js.text
    assert "/api/session/wipe" in js.text
    # self-contained: no external asset URLs (its own comment mentions "no CDN")
    assert "http://" not in js.text and "https://" not in js.text


def test_dev_chat_page_wires_the_pagehide_wipe():
    page = client.get("/pages/dev_chat.html")
    assert page.status_code == 200
    assert "/js/session_wipe.js" in page.text
    assert 'wipeOnExit("text_hub")' in page.text


@pytest.mark.parametrize(
    "product_id",
    ["text_hub", "image_studio", "audio_studio", "video_studio",
     "knowledge_base"],
)
def test_every_product_page_wires_the_pagehide_wipe(product_id):
    page = client.get(f"/pages/{product_id}.html")
    assert page.status_code == 200
    assert "/js/session_wipe.js" in page.text
    assert f'wipeOnExit("{product_id}")' in page.text


def test_atelier_page_wires_a_dynamic_pagehide_wipe():
    # Task 6.1: Atelier hosts SIX sub-module product-scopes on one page, so
    # it cannot name a single fixed product id like every other page above
    # -- it passes wipeOnExit a function that reads whichever sub-module is
    # active at exit time (see tests/test_atelier.py for the full picker/
    # switch-hook coverage).
    page = client.get("/pages/atelier.html")
    assert page.status_code == 200
    assert "/js/session_wipe.js" in page.text
    assert "/js/atelier.js" in page.text
    # KI-130: it sends the backend session id ("atelier_<module>"), not the card id.
    assert "OfflineAI.wipeOnExit(() => OfflineAI.atelierActiveProductId())" in page.text
