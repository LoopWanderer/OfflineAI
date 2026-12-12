"""Tests for backend.idle_policy (Task 0.5 -- lazy-load + idle-unload).

Time-mocked: the policy takes an injectable clock, so both timeout paths
(chatbot ~10 min, service ~5 min) run without sleeping. The manager under
the policy is the REAL ModelManager over a small fake table (engine
touchpoints are the sandbox mocks), so "unloaded" in these tests means
the real acquire/unload bookkeeping actually emptied.
"""

import asyncio

import pytest

from backend import config
from backend.idle_policy import (
    STYLE_CHATBOT,
    STYLE_SERVICE,
    IdlePolicy,
    StyleConflictError,
    UnknownFeatureError,
    get_policy,
    run_sweeper,
)
from backend.model_manager import ModelManager

CHATBOT_S = config.CHATBOT_IDLE_UNLOAD_S  # 600 by default
SERVICE_S = config.SERVICE_IDLE_UNLOAD_S  # 300 by default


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


FAKE_TABLE = {
    "brain": make_spec("brain", "vlm", 6.0),     # -> llama_server (mock)
    "image": make_spec("image", "comfy", 14.0),  # -> comfyui (mock)
}


class FakeClock:
    """Injectable monotonic clock."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture()
def harness():
    clock = FakeClock()
    manager = ModelManager(model_table=FAKE_TABLE)  # sandbox mock backends
    policy = IdlePolicy(manager=manager, clock=clock)
    return policy, manager, clock


def loaded(manager) -> list:
    return manager.status()["loaded_models"]


def chat_message(policy, manager, clock=None):
    """A chatbot-style feature handler: first message lazy-loads."""
    policy.register_feature("text_hub", "chat", STYLE_CHATBOT)
    policy.touch("text_hub", feature="chat")
    manager.acquire("text_hub", ["brain"])


def service_submission(policy, manager):
    """A service-style feature handler: submission lazy-loads."""
    policy.register_feature("image_studio", "staging", STYLE_SERVICE)
    policy.touch("image_studio", feature="staging")
    manager.acquire("image_studio", ["image"])


# ---------------------------------------------------------------------------
# The two timeout paths (time-mocked)
# ---------------------------------------------------------------------------


def test_chatbot_unloads_only_after_ten_minutes_without_activity(harness):
    policy, manager, clock = harness
    chat_message(policy, manager)
    assert loaded(manager) == ["brain"]

    clock.advance(CHATBOT_S - 1)  # 9:59 idle -- still inside the window
    assert policy.sweep() == []
    assert loaded(manager) == ["brain"]

    clock.advance(2)  # 10:01 idle -- expired
    assert policy.sweep() == ["text_hub"]
    assert loaded(manager) == []
    assert manager.status()["active_product"] is None
    assert policy.seconds_until_unload("text_hub") is None


def test_service_unloads_after_five_minutes_with_no_further_submissions(harness):
    policy, manager, clock = harness
    service_submission(policy, manager)
    assert loaded(manager) == ["image"]

    clock.advance(SERVICE_S - 1)  # 4:59 -- still inside the window
    assert policy.sweep() == []
    assert loaded(manager) == ["image"]

    clock.advance(2)  # 5:01 -- expired
    assert policy.sweep() == ["image_studio"]
    assert loaded(manager) == []


def test_a_service_result_does_not_unload_the_models(harness):
    # Services are iterative -- unload must NOT happen after every result.
    policy, manager, clock = harness
    service_submission(policy, manager)
    # The result comes back moments later; sweeps right after it change
    # nothing.
    clock.advance(5)
    assert policy.sweep() == []
    assert loaded(manager) == ["image"]


def test_iterative_service_submissions_keep_models_resident(harness):
    policy, manager, clock = harness
    service_submission(policy, manager)
    # Five follow-up submissions, each within the window but totalling
    # 20 minutes -- far beyond one 5-minute window.
    for _ in range(5):
        clock.advance(SERVICE_S - 60)
        policy.touch("image_studio", feature="staging")
        assert policy.sweep() == []
        assert loaded(manager) == ["image"]

    # The user is clearly done: one full window with no submissions.
    clock.advance(SERVICE_S + 1)
    assert policy.sweep() == ["image_studio"]
    assert loaded(manager) == []


def test_bare_touch_refreshes_the_idle_window(harness):
    # Every product action calls touch(product_id) -- a bare touch (no
    # feature) restarts the window of whatever the product has resident.
    policy, manager, clock = harness
    chat_message(policy, manager)
    clock.advance(CHATBOT_S - 10)
    policy.touch("text_hub")  # any product action, 9:50 in
    clock.advance(CHATBOT_S - 10)
    assert policy.sweep() == []  # window restarted -- still resident
    assert loaded(manager) == ["brain"]
    clock.advance(11)
    assert policy.sweep() == ["text_hub"]


def test_bare_touch_on_an_untracked_product_is_a_noop(harness):
    policy, manager, clock = harness
    policy.touch("text_hub")  # opening a product loads/tracks nothing
    assert policy.seconds_until_unload("text_hub") is None
    clock.advance(CHATBOT_S * 2)
    assert policy.sweep() == []
    assert loaded(manager) == []


# ---------------------------------------------------------------------------
# Leaving the product (POST /api/session/wipe with a product id)
# ---------------------------------------------------------------------------


def test_leaving_a_service_product_unloads_immediately(harness):
    policy, manager, clock = harness
    service_submission(policy, manager)
    clock.advance(10)  # nowhere near the 5-minute window

    assert policy.product_left("image_studio") is True
    assert loaded(manager) == []
    assert policy.seconds_until_unload("image_studio") is None


def test_leaving_a_chatbot_product_keeps_models_until_the_idle_window(harness):
    policy, manager, clock = harness
    chat_message(policy, manager)

    assert policy.product_left("text_hub") is False
    assert loaded(manager) == ["brain"]  # chatbot lingers per the design

    clock.advance(CHATBOT_S + 1)  # ...but the 10-minute rule still applies
    assert policy.sweep() == ["text_hub"]
    assert loaded(manager) == []


def test_leaving_a_never_touched_product_is_a_safe_noop(harness):
    policy, manager, clock = harness
    assert policy.product_left("video_studio") is False
    assert loaded(manager) == []


# ---------------------------------------------------------------------------
# Mixed-style products (Text Hub: chat = chatbot, translation = service)
# ---------------------------------------------------------------------------


def test_mixed_styles_expire_on_the_longest_remaining_window(harness):
    policy, manager, clock = harness
    policy.register_feature("text_hub", "chat", STYLE_CHATBOT)
    policy.register_feature("text_hub", "translation", STYLE_SERVICE)
    policy.touch("text_hub", feature="chat")
    policy.touch("text_hub", feature="translation")
    manager.acquire("text_hub", ["brain"])

    clock.advance(SERVICE_S + 1)  # service window passed, chatbot's has not
    assert policy.sweep() == []
    assert loaded(manager) == ["brain"]

    clock.advance(CHATBOT_S - SERVICE_S)  # now the chatbot window passed too
    assert policy.sweep() == ["text_hub"]
    assert loaded(manager) == []


def test_leaving_a_mixed_style_product_drops_only_the_service_window(harness):
    policy, manager, clock = harness
    policy.register_feature("text_hub", "chat", STYLE_CHATBOT)
    policy.register_feature("text_hub", "translation", STYLE_SERVICE)
    policy.touch("text_hub", feature="chat")  # chat at t=0
    clock.advance(400)
    policy.touch("text_hub", feature="translation")  # translation at t=400
    manager.acquire("text_hub", ["brain"])
    # Deadline while both windows live: max(0+600, 400+300) = t=700.

    assert policy.product_left("text_hub") is False  # chatbot keeps models
    assert loaded(manager) == ["brain"]

    # With the service window dropped, the chatbot window governs: expiry
    # at t=600, not t=700.
    clock.advance(199)  # t=599
    assert policy.sweep() == []
    clock.advance(2)  # t=601
    assert policy.sweep() == ["text_hub"]
    assert loaded(manager) == []


# ---------------------------------------------------------------------------
# Registration / touch contracts
# ---------------------------------------------------------------------------


def test_register_feature_rejects_unknown_styles(harness):
    policy, _, _ = harness
    with pytest.raises(ValueError):
        policy.register_feature("text_hub", "chat", "background")


def test_register_feature_is_idempotent_but_rejects_style_conflicts(harness):
    policy, _, _ = harness
    policy.register_feature("text_hub", "chat", STYLE_CHATBOT)
    policy.register_feature("text_hub", "chat", STYLE_CHATBOT)  # same: fine
    with pytest.raises(StyleConflictError):
        policy.register_feature("text_hub", "chat", STYLE_SERVICE)


def test_touch_with_an_unregistered_feature_raises(harness):
    policy, _, _ = harness
    with pytest.raises(UnknownFeatureError):
        policy.touch("text_hub", feature="never_registered")


def test_seconds_until_unload_reports_the_remaining_window(harness):
    policy, manager, clock = harness
    chat_message(policy, manager)
    assert policy.seconds_until_unload("text_hub") == pytest.approx(CHATBOT_S)
    clock.advance(100)
    assert policy.seconds_until_unload("text_hub") == pytest.approx(CHATBOT_S - 100)


# ---------------------------------------------------------------------------
# Interplay with the Model Manager (switches, Release VRAM)
# ---------------------------------------------------------------------------


def test_sweep_drops_tracking_when_models_are_already_gone(harness):
    # Release VRAM (or a product switch) can empty the manager before the
    # window expires; the sweep must clean up tracking without touching
    # anything else.
    policy, manager, clock = harness
    service_submission(policy, manager)
    manager.release_all()  # the dashboard button

    clock.advance(SERVICE_S + 1)
    assert policy.sweep() == []  # nothing was unloaded BY the sweep
    assert policy.seconds_until_unload("image_studio") is None


def test_an_expired_product_never_unloads_its_successor(harness):
    # Product A expires after the manager already switched to product B:
    # the sweep must not unload B's models.
    policy, manager, clock = harness
    service_submission(policy, manager)  # A = image_studio at t=0
    clock.advance(100)
    chat_message(policy, manager)  # B = text_hub; switch unloads A's models

    clock.advance(SERVICE_S)  # A's window expired; B's has not
    assert policy.sweep() == []
    assert loaded(manager) == ["brain"]
    assert manager.status()["active_product"] == "text_hub"


def test_unload_product_is_a_noop_for_a_non_active_product(harness):
    _, manager, _ = harness
    manager.acquire("text_hub", ["brain"])
    assert manager.unload_product("image_studio") is False
    assert loaded(manager) == ["brain"]
    assert manager.unload_product("text_hub") is True
    assert loaded(manager) == []
    assert manager.unload_product("text_hub") is False  # already empty


# ---------------------------------------------------------------------------
# A running job holds its product (KI-128)
# ---------------------------------------------------------------------------


def test_a_running_job_keeps_its_models_past_the_service_window(harness):
    # KI-128: the window counts from the submission, so a job longer than it
    # (an 8-page book, a camera sweep) had its models unloaded mid-render.
    policy, manager, clock = harness
    service_submission(policy, manager)
    with policy.busy("image_studio"):
        assert policy.is_busy("image_studio")
        clock.advance(SERVICE_S * 3)  # a 15-minute job
        assert policy.sweep() == []
        assert loaded(manager) == ["image"]
    assert not policy.is_busy("image_studio")
    # The window restarts when the job ends, not at the submission.
    clock.advance(SERVICE_S - 1)
    assert policy.sweep() == []
    assert loaded(manager) == ["image"]
    clock.advance(2)
    assert policy.sweep() == ["image_studio"]
    assert loaded(manager) == []


def test_busy_counts_overlapping_jobs(harness):
    policy, manager, clock = harness
    service_submission(policy, manager)
    first = policy.busy("image_studio")
    second = policy.busy("image_studio")
    first.__enter__()
    second.__enter__()
    first.__exit__(None, None, None)
    clock.advance(SERVICE_S * 2)
    assert policy.is_busy("image_studio")
    assert policy.sweep() == []  # the second job still holds it
    second.__exit__(None, None, None)
    assert not policy.is_busy("image_studio")
    clock.advance(SERVICE_S + 1)
    assert policy.sweep() == ["image_studio"]


def test_busy_releases_its_hold_when_the_job_raises(harness):
    policy, manager, clock = harness
    service_submission(policy, manager)
    with pytest.raises(RuntimeError):
        with policy.busy("image_studio"):
            raise RuntimeError("worker failed")
    assert not policy.is_busy("image_studio")
    clock.advance(SERVICE_S + 1)
    assert policy.sweep() == ["image_studio"]


def test_leaving_a_background_service_mid_work_defers_the_unload(harness):
    # KI-142: Knowledge Base ingestion goes on after the user leaves the KB
    # page, so leaving while a document processes keeps its models; the
    # service window then counts from the end of the work.
    policy, manager, clock = harness
    policy.register_feature("knowledge_base", "kb_ingest", STYLE_SERVICE)
    policy.register_background("knowledge_base")
    policy.touch("knowledge_base", feature="kb_ingest")
    manager.acquire("knowledge_base", ["brain"])
    with policy.busy("knowledge_base"):
        assert policy.product_left("knowledge_base") is False
        assert loaded(manager) == ["brain"]
        clock.advance(SERVICE_S * 2)
        assert policy.sweep() == []
    clock.advance(SERVICE_S - 1)
    assert policy.sweep() == []
    clock.advance(2)
    assert policy.sweep() == ["knowledge_base"]
    assert loaded(manager) == []


def test_leaving_an_idle_background_service_unloads_at_once(harness):
    policy, manager, clock = harness
    policy.register_feature("knowledge_base", "kb_ingest", STYLE_SERVICE)
    policy.register_background("knowledge_base")
    policy.touch("knowledge_base", feature="kb_ingest")
    manager.acquire("knowledge_base", ["brain"])
    assert policy.product_left("knowledge_base") is True
    assert loaded(manager) == []


def test_leaving_a_busy_product_still_unloads_at_once(harness):
    # The hold only stops the idle sweeper; leaving the product (and Release
    # VRAM) still free everything on the spot.
    policy, manager, _ = harness
    service_submission(policy, manager)
    with policy.busy("image_studio"):
        assert policy.product_left("image_studio") is True
        assert loaded(manager) == []
    # Ending the job doesn't start tracking a product the user left.
    assert policy.seconds_until_unload("image_studio") is None


def _job_runners():
    """(id, start) per product job runner: start(worker) runs `worker` the way
    the product's handlers do and returns (thread, the product id held)."""
    from backend.products.atelier import design_jobs
    from backend.products.atelier.language_teacher import jobs as lt_jobs
    from backend.products.atelier.wedding import jobs as wed_jobs
    from backend.products.audio_studio import jobs as audio_jobs
    from backend.products.image_studio import jobs as image_jobs
    from backend.products.text_hub import jobs as text_jobs
    from backend.products.video_studio import jobs as video_jobs

    return [
        ("image_studio", lambda w: (image_jobs.run_in_thread(image_jobs.new_job("t"), w),
                                    "image_studio")),
        ("audio_studio", lambda w: (audio_jobs.run_in_thread(audio_jobs.new_job("t"), w),
                                    "audio_studio")),
        ("video_studio", lambda w: (video_jobs.run_in_thread(video_jobs.new_job("t"), w),
                                    "video_studio")),
        ("text_hub", lambda w: (text_jobs.run_in_thread(text_jobs.new_job("text_hub", "t"), w),
                                "text_hub")),
        ("wedding", lambda w: (wed_jobs.run_in_thread(wed_jobs.new_job("t"), w),
                               config.WEDDING_PRODUCT_ID)),
        ("language_teacher", lambda w: (lt_jobs.run_in_thread(lt_jobs.new_job("t"), w),
                                        config.LANGUAGE_TEACHER_PRODUCT_ID)),
        ("design", lambda w: (design_jobs.run_in_thread(design_jobs.new_job("d", "t"), w,
                                                        product_id=config.BRAND_PRODUCT_ID),
                              config.BRAND_PRODUCT_ID)),
    ]


@pytest.mark.parametrize("name", [n for n, _ in _job_runners()])
def test_every_job_runner_holds_its_product_while_the_worker_runs(name):
    import threading

    start = dict(_job_runners())[name]
    policy = get_policy()
    seen = {}
    go = threading.Event()

    def worker():
        go.wait(5)
        seen["busy"] = {pid: policy.is_busy(pid) for pid in seen["ids"]}

    seen["ids"] = []
    thread, product_id = start(worker)
    seen["ids"].append(product_id)
    go.set()
    thread.join(5)
    assert not thread.is_alive()
    assert seen["busy"] == {product_id: True}
    assert not policy.is_busy(product_id)


# ---------------------------------------------------------------------------
# The background sweeper (asyncio task)
# ---------------------------------------------------------------------------


def test_background_sweeper_unloads_expired_products():
    async def scenario():
        clock = FakeClock()
        manager = ModelManager(model_table=FAKE_TABLE)
        policy = IdlePolicy(manager=manager, clock=clock)
        service_submission(policy, manager)

        sweeper = asyncio.create_task(run_sweeper(policy, interval_s=0.005))
        try:
            await asyncio.sleep(0.03)  # several sweeps inside the window
            assert loaded(manager) == ["image"]

            clock.advance(SERVICE_S + 1)  # expire -- next sweep unloads
            for _ in range(200):
                await asyncio.sleep(0.005)
                if loaded(manager) == []:
                    break
            assert loaded(manager) == []
        finally:
            sweeper.cancel()
            with pytest.raises(asyncio.CancelledError):
                await sweeper

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


def test_background_sweeper_survives_a_failing_sweep():
    class FlakyPolicy:
        chatbot_idle_s = 1.0
        service_idle_s = 1.0

        def __init__(self):
            self.calls = 0

        def sweep(self):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("boom")

    async def scenario():
        policy = FlakyPolicy()
        sweeper = asyncio.create_task(run_sweeper(policy, interval_s=0.005))
        try:
            while policy.calls < 3:  # kept sweeping after the failure
                await asyncio.sleep(0.005)
        finally:
            sweeper.cancel()
            with pytest.raises(asyncio.CancelledError):
                await sweeper

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------


def test_get_policy_returns_a_singleton_with_the_config_timeouts():
    policy = get_policy()
    assert get_policy() is policy
    assert policy.chatbot_idle_s == config.CHATBOT_IDLE_UNLOAD_S
    assert policy.service_idle_s == config.SERVICE_IDLE_UNLOAD_S
