"""Tests for Atelier -> Acting Coach (Task 6.7).

Sandbox tier (`dev_phases/01_SANDBOX_WORKFLOW.md`): everything here runs against
the behavior mocks (`component_mode('vlm'|'whisper'|'tts'|'acting_ser'|'acting_fer')
== 'mock'`) with the pure logic (fuzzy match, pacing, report assembly, the schema
+ parse) running FOR REAL. It exercises:

  * scene_partner.py -- parsing a pasted script (stage directions stripped,
    continuation lines, error paths), schema validation, the mock scene author,
    the REAL VLM author's malformed-then-valid retry loop, and the paraphrase-
    tolerant fuzzy-match advance.
  * delivery_feedback.py -- the deterministic mock SER/FER classifiers (same
    bytes -> same signal; the demo hint biases the top class), pacing metrics
    (wpm buckets, pauses from segment gaps), the objective-signals report
    (match/mismatch/no-intent/camera-off), and the Model-Manager registration +
    sibling swap.
  * service.py -- config (honest note present), parse/generate, scene start
    (validation), the cue (voiced, advances) + say (transcribe advance + SER/FER
    + pacing) run-through, skip/reset, a full 6-line two-hander run-through, and
    the clean one-engine-at-a-time hand-offs + wipe-on-switch.

Real wav2vec2 SER + ViT FER accuracy, real faster-whisper transcription, and
VRAM are Phase-8 ledger rows (docs/DEFERRED_VERIFICATION.md, DV-244..DV-248).
"""

from __future__ import annotations

import asyncio
import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import config, idle_policy, model_manager, resource_monitor, session
from backend.main import app
from backend.products.atelier.acting_coach import (
    delivery_feedback as df,
    jobs,
    scene_partner as sp,
)
from backend.products.audio_studio import audio_io

client = TestClient(app)

BASE = "/api/atelier/acting_coach"
ACTING_PRODUCT = config.ACTING_PRODUCT_ID


@pytest.fixture()
def acting_env(monkeypatch):
    """Fresh app-wide Model Manager / idle policy / session store per test, and a
    clean classifier singleton set."""
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    manager = model_manager.get_manager()
    policy = idle_policy.get_policy()
    store = session.get_store()
    manager.release_all()
    policy.clear()
    store.wipe_all()
    df.reset_classifiers()
    yield
    manager.release_all()
    policy.clear()
    store.wipe_all()
    df.reset_classifiers()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _wait(job_id: str, timeout: float = 30.0) -> dict:
    assert jobs.join(job_id, timeout=timeout), "job did not finish in time"
    return client.get(f"{BASE}/job/{job_id}").json()


def _wav_data_url(duration_s: float) -> str:
    data = audio_io.write_tone_wav_bytes(duration_s, silent=True)
    return "data:audio/wav;base64," + base64.b64encode(data).decode()


def _png_data_url(color=(120, 90, 200)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (48, 48), color).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


PASTED = (
    "ROMEO: But soft, what light through yonder window breaks?\n"
    "JULIET: (aside) O Romeo, Romeo, wherefore art thou Romeo?\n"
    "ROMEO: [climbing] Shall I hear more, or shall I speak at this?\n"
)


# ===========================================================================
# scene_partner.py -- parse / schema / authors / fuzzy match (pure)
# ===========================================================================


def test_parse_pasted_script_strips_directions_and_orders_characters():
    script = sp.parse_script(PASTED, title="Balcony")
    assert script["characters"] == ["ROMEO", "JULIET"]
    assert len(script["lines"]) == 3
    # stage directions "(aside)" / "[climbing]" removed from the spoken text
    assert "aside" not in script["lines"][1]["text"].lower()
    assert "climbing" not in script["lines"][2]["text"].lower()
    assert script["lines"][0]["index"] == 0 and script["source"] == "pasted"
    assert sp.validate_script(script) == []


def test_parse_folds_wrapped_continuation_lines():
    text = "ALEX: This is a long line\nthat wrapped across two rows.\nSAM: Understood."
    script = sp.parse_script(text)
    assert len(script["lines"]) == 2
    assert "wrapped across two rows" in script["lines"][0]["text"]


def test_parse_empty_and_no_cue_scripts_raise():
    with pytest.raises(sp.ScriptParseError):
        sp.parse_script("   ")
    with pytest.raises(sp.ScriptParseError):
        sp.parse_script("just some prose with no character cue lines at all")


def test_validate_script_flags_unknown_character_and_empty_text():
    bad = {
        "characters": ["ALEX", "SAM"],
        "lines": [{"character": "ALEX", "text": "hi"}, {"character": "NOBODY", "text": ""}],
    }
    errors = sp.validate_script(bad)
    assert any("not one of the declared characters" in e for e in errors)
    assert any("must be a non-empty spoken line" in e for e in errors)


def test_mock_scene_author_builds_coherent_two_hander():
    scene = asyncio.run(
        sp.MockSceneAuthor().author(
            sp.SceneSpec(premise="a breakup at a train station", user_character="ALEX",
                         other_character="SAM", n_lines=6)
        )
    )
    assert sp.validate_script(scene) == []
    assert scene["characters"] == ["SAM", "ALEX"]
    assert len(scene["lines"]) == 6
    # alternates, starting with the OTHER character (so the user has a cue first)
    assert scene["lines"][0]["character"] == "SAM"
    assert scene["lines"][1]["character"] == "ALEX"
    # the premise topic is woven in
    assert "train station" in scene["lines"][0]["text"].lower()


def test_vlm_author_auto_retries_with_the_error_in_the_reprompt():
    """The REAL author's parse+validate+retry loop, driven by a stub client that
    returns malformed JSON first, then a valid scene (mirrors course_author)."""

    class StubClient:
        def __init__(self):
            self.calls = 0

        async def chat(self, messages, *, max_tokens=1024, temperature=0.7, max_images=None):
            self.calls += 1
            if self.calls == 1:
                return "here is your scene, not json at all"
            return (
                '{"title":"Row","characters":["SAM","ALEX"],'
                '"lines":[{"character":"SAM","text":"You lied to me."},'
                '{"character":"ALEX","text":"I can explain."}]}'
            )

    stub = StubClient()
    author = sp.VLMSceneAuthor(stub, max_retries=2)
    scene = asyncio.run(author.author(sp.SceneSpec(premise="an argument", user_character="ALEX", other_character="SAM")))
    assert stub.calls == 2  # one malformed + one valid
    assert sp.validate_script(scene) == []
    assert scene["characters"] == ["SAM", "ALEX"]


def test_vlm_author_raises_after_exhausting_retries():
    class AlwaysBad:
        async def chat(self, messages, *, max_tokens=1024, temperature=0.7, max_images=None):
            return "never json"

    with pytest.raises(sp.SceneAuthoringError):
        asyncio.run(sp.VLMSceneAuthor(AlwaysBad(), max_retries=1).author(sp.SceneSpec(premise="x")))


def test_fuzzy_match_tolerates_paraphrase_but_rejects_wrong_line():
    expected = "We need to talk about the money."
    faithful = sp.fuzzy_match(expected, "We need to talk about the money.")
    paraphrase = sp.fuzzy_match(expected, "we really need to talk about the money now")
    wrong = sp.fuzzy_match(expected, "the weather is lovely today")
    assert faithful.matched and faithful.ratio > 0.9
    assert paraphrase.matched  # paraphrase + filler still advances
    assert not wrong.matched and wrong.ratio < config.ACTING_ADVANCE_MIN_RATIO


# ===========================================================================
# delivery_feedback.py -- classifiers / pacing / report (pure + registration)
# ===========================================================================


def test_mock_ser_is_deterministic_and_hint_biases_top_class():
    a = df.get_ser().classify(b"same-bytes")
    b = df.get_ser().classify(b"same-bytes")
    assert a.top == b.top and a.scores == b.scores  # deterministic
    assert abs(sum(a.scores.values()) - 1.0) < 1e-6  # a real distribution
    assert set(a.scores) == set(config.ACTING_SER_LABELS)
    hinted = df.get_ser().classify(b"other-bytes", hint="angry")
    assert hinted.top == "angry"  # the demo aid forces the top class


def test_mock_fer_labels_and_hint():
    res = df.get_fer().classify(b"frame-bytes", hint="happy")
    assert res.top == "happy"
    assert set(res.scores) == set(config.ACTING_FER_LABELS)


def test_compute_pacing_buckets_and_pauses():
    # 30 words over 10s -> 180 wpm -> fast; gap 2.0->3.0 (1.0s) is a pause
    pac = df.compute_pacing(30, 10.0, [(0.0, 2.0), (3.0, 6.0), (6.1, 10.0)])
    assert pac.wpm == pytest.approx(180.0, abs=0.1)
    assert pac.pace_label == "fast"
    assert pac.pauses == 1 and pac.longest_pause_s == pytest.approx(1.0, abs=0.01)
    # slow: 20 words over 20s -> 60 wpm
    assert df.compute_pacing(20, 20.0, []).pace_label == "slow"
    # medium
    assert df.compute_pacing(24, 10.0, []).pace_label == "medium"


def test_build_report_reports_match_mismatch_and_camera_off():
    ser = df.EmotionResult(top="angry", scores={"angry": 0.5}, backend="mock", model="m")
    pac = df.compute_pacing(24, 10.0, [])
    rep = df.build_report(
        line_index=2, transcript="x", intended_emotion="angry", intended_pace="medium",
        speech_emotion=ser, facial_expression=None, pacing=pac, camera_enabled=False,
    )
    assert rep.emotion_match is True and rep.pace_match is True
    assert rep.expression_match is None  # camera off
    assert any("detected: mostly angry" in s for s in rep.signals)
    assert any(config.ACTING_CAMERA_OFF_NOTE == s for s in rep.signals)
    assert rep.note == config.ACTING_HONEST_NOTE
    # a mismatch is reported honestly
    ser2 = df.EmotionResult(top="neutral", scores={"neutral": 0.4}, backend="mock", model="m")
    rep2 = df.build_report(
        line_index=0, transcript="x", intended_emotion="angry", intended_pace=None,
        speech_emotion=ser2, facial_expression=None, pacing=pac, camera_enabled=False,
    )
    assert rep2.emotion_match is False
    assert any("intended: Angry -> differs" in s for s in rep2.signals)


def test_analyze_line_runs_ser_fer_and_pacing_end_to_end():
    rep = df.analyze_line(
        line_index=1, transcript="one two three four five", duration_s=3.0,
        segments=[(0.0, 3.0)], audio=b"audio-bytes", frame=b"frame-bytes",
        intended_emotion="happy", intended_pace="fast", camera_enabled=True,
        ser_hint="happy", fer_hint="happy",
    )
    pub = rep.to_public()
    assert pub["speech_emotion"]["top"] == "happy"
    assert pub["facial_expression"]["top"] == "happy"
    assert pub["camera_enabled"] is True
    assert pub["matches"]["emotion"] is True and pub["matches"]["expression"] is True
    assert pub["note"] == config.ACTING_HONEST_NOTE


def test_classifier_registration_and_swap(acting_env):
    manager = model_manager.get_manager()
    # Pretend the VLM sibling is resident under the Acting product scope.
    manager.acquire(ACTING_PRODUCT, [config.ACTING_VLM_KEY])
    assert config.ACTING_VLM_KEY in manager.status()["loaded_models"]
    df.acquire(manager=manager, product_id=ACTING_PRODUCT)
    loaded = manager.status()["loaded_models"]
    assert loaded == [config.ACTING_CLASSIFIER_KEY]  # sibling swapped out
    assert manager.estimated_vram_gb() == pytest.approx(
        config.MODEL_TABLE[config.ACTING_CLASSIFIER_KEY].vram_gb, abs=0.01
    )


# ===========================================================================
# service.py -- endpoints + run-through
# ===========================================================================


def test_config_endpoint_exposes_catalogs_and_honest_note(acting_env):
    cfg = client.get(f"{BASE}/config").json()
    assert cfg["honest_note"] == config.ACTING_HONEST_NOTE
    assert {v["id"] for v in cfg["voices"]} == set(config.ACTING_VOICE_LIBRARY)
    assert {e["id"] for e in cfg["intent_emotions"]} == set(config.ACTING_INTENT_EMOTIONS)
    assert {p["id"] for p in cfg["intent_paces"]} == set(config.ACTING_INTENT_PACES)


def test_parse_endpoint_stores_script(acting_env):
    r = client.post(f"{BASE}/script/parse", json={"text": PASTED, "title": "Balcony"})
    assert r.status_code == 200
    script = r.json()["script"]
    assert script["characters"] == ["ROMEO", "JULIET"]
    # it is in the library
    listed = client.get(f"{BASE}/scripts").json()["scripts"]
    assert any(s["id"] == script["id"] for s in listed)


def test_parse_endpoint_rejects_bad_script(acting_env):
    r = client.post(f"{BASE}/script/parse", json={"text": "no cues here"})
    assert r.status_code == 422


def test_generate_endpoint_authors_a_scene(acting_env):
    j = client.post(f"{BASE}/script/generate", json={
        "premise": "a heist gone wrong", "user_character": "ALEX",
        "other_character": "SAM", "n_lines": 6,
    }).json()
    done = _wait(j["id"])
    assert done["status"] == "complete"
    script = done["result"]["script"]
    assert len(script["lines"]) == 6
    assert done["meta"]["backend"] == "mock"


def test_scene_start_validates_character(acting_env):
    script = client.post(f"{BASE}/script/parse", json={"text": PASTED}).json()["script"]
    bad = client.post(f"{BASE}/scene/start", json={"script_id": script["id"], "user_character": "MERCUTIO"})
    assert bad.status_code == 422
    ok = client.post(f"{BASE}/scene/start", json={
        "script_id": script["id"], "user_character": "ROMEO", "voices": {"JULIET": "warm_female"},
    })
    assert ok.status_code == 200
    scene = ok.json()["scene"]
    # ROMEO speaks first here -> the opening line is the USER's turn
    assert scene["current"]["kind"] == "user"
    assert scene["current"]["character"] == "ROMEO"


def test_cue_voices_the_other_character_and_advances(acting_env):
    # A scene where the OTHER character (SAM) opens -> the first turn is a cue.
    j = client.post(f"{BASE}/script/generate", json={
        "premise": "a quiet reunion", "user_character": "ALEX", "other_character": "SAM", "n_lines": 6,
    }).json()
    script = _wait(j["id"])["result"]["script"]
    scene = client.post(f"{BASE}/scene/start", json={
        "script_id": script["id"], "user_character": "ALEX", "voices": {"SAM": "deep_male"},
    }).json()["scene"]
    assert scene["current"]["kind"] == "cue"
    cue = _wait(client.post(f"{BASE}/scene/{scene['id']}/cue").json()["id"])
    assert cue["status"] == "complete"
    res = cue["result"]
    assert res["voice"]["id"] == "deep_male"
    assert res["audio"]["data_url"].startswith("data:audio/wav;base64,")
    assert res["scene"]["cursor"] == 1  # advanced past the cue
    # asking for a cue on the user's line is rejected
    bad = client.post(f"{BASE}/scene/{scene['id']}/cue")
    assert bad.status_code == 422


def test_say_transcribes_advances_and_reports_feedback(acting_env):
    script = client.post(f"{BASE}/script/parse", json={"text": PASTED}).json()["script"]
    scene = client.post(f"{BASE}/scene/start", json={
        "script_id": script["id"], "user_character": "ROMEO", "voices": {"JULIET": "warm_female"},
        "intents": {"0": {"emotion": "calm", "pace": "slow"}}, "camera_enabled": True,
    }).json()["scene"]
    expected = scene["current"]["text"]
    j = client.post(f"{BASE}/scene/{scene['id']}/say", json={
        "audio": _wav_data_url(4.0), "mock_spoken_text": expected,
        "camera_frame": _png_data_url(), "ser_hint": "calm", "fer_hint": "neutral",
    }).json()
    done = _wait(j["id"])
    res = done["result"]
    assert res["match"]["matched"] is True and res["advanced"] is True
    fb = res["feedback"]
    assert fb["speech_emotion"]["top"] == "calm"
    assert fb["facial_expression"]["top"] == "neutral" and fb["camera_enabled"] is True
    assert fb["pacing"]["pace_label"] in ("slow", "medium", "fast")
    assert fb["note"] == config.ACTING_HONEST_NOTE
    assert res["scene"]["cursor"] == 1
    # the feedback is retained on the scene
    got = client.get(f"{BASE}/scene/{scene['id']}").json()["scene"]
    assert "0" in got["feedback"]


def test_say_without_match_does_not_advance_unless_forced(acting_env):
    script = client.post(f"{BASE}/script/parse", json={"text": PASTED}).json()["script"]
    scene = client.post(f"{BASE}/scene/start", json={
        "script_id": script["id"], "user_character": "ROMEO",
    }).json()["scene"]
    sid = scene["id"]
    # a wrong line -> no advance
    j = client.post(f"{BASE}/scene/{sid}/say", json={
        "audio": _wav_data_url(3.0), "mock_spoken_text": "completely unrelated words here",
    }).json()
    res = _wait(j["id"])["result"]
    assert res["match"]["matched"] is False and res["advanced"] is False
    assert res["scene"]["cursor"] == 0
    # force advances anyway
    j2 = client.post(f"{BASE}/scene/{sid}/say", json={
        "audio": _wav_data_url(3.0), "mock_spoken_text": "still wrong", "force": True,
    }).json()
    assert _wait(j2["id"])["result"]["advanced"] is True


def test_skip_and_reset(acting_env):
    script = client.post(f"{BASE}/script/parse", json={"text": PASTED}).json()["script"]
    scene = client.post(f"{BASE}/scene/start", json={"script_id": script["id"], "user_character": "ROMEO"}).json()["scene"]
    sid = scene["id"]
    after_skip = client.post(f"{BASE}/scene/{sid}/skip").json()["scene"]
    assert after_skip["cursor"] == 1
    after_reset = client.post(f"{BASE}/scene/{sid}/reset").json()["scene"]
    assert after_reset["cursor"] == 0 and after_reset["feedback"] == {}


def test_full_run_through_of_a_six_line_two_hander(acting_env):
    """The Task-6.7 manual test: a full scene run-through with voiced cues and
    per-line feedback, end to end."""
    j = client.post(f"{BASE}/script/generate", json={
        "premise": "a confession on a rooftop", "user_character": "ALEX",
        "other_character": "SAM", "n_lines": 6,
    }).json()
    script = _wait(j["id"])["result"]["script"]
    scene = client.post(f"{BASE}/scene/start", json={
        "script_id": script["id"], "user_character": "ALEX", "voices": {"SAM": "deep_male"},
        "intents": {"1": {"emotion": "angry", "pace": "fast"},
                    "3": {"emotion": "sad", "pace": "slow"}},
    }).json()["scene"]
    sid = scene["id"]

    cues = 0
    says = 0
    for _ in range(20):
        st = client.get(f"{BASE}/scene/{sid}").json()["scene"]
        if st["done"]:
            break
        cur = st["current"]
        if cur["kind"] == "cue":
            res = _wait(client.post(f"{BASE}/scene/{sid}/cue").json()["id"])["result"]
            assert res["audio"]["bytes"] > 0
            cues += 1
        else:
            res = _wait(client.post(f"{BASE}/scene/{sid}/say", json={
                "audio": _wav_data_url(3.0), "mock_spoken_text": cur["text"], "ser_hint": "angry",
            }).json()["id"])["result"]
            assert res["advanced"] is True
            assert "signals" in res["feedback"] and res["feedback"]["signals"]
            says += 1
    final = client.get(f"{BASE}/scene/{sid}").json()["scene"]
    assert final["done"] is True
    assert cues == 3 and says == 3  # a two-hander alternates 3/3 over 6 lines
    assert len(final["feedback"]) == 3  # one report per recorded user line


def test_engines_load_one_at_a_time_and_wipe_on_switch(acting_env):
    """Only one Acting engine is resident at a time across generate -> cue ->
    say, and leaving the sub-module (the picker switch) unloads + wipes it."""
    manager = model_manager.get_manager()
    j = client.post(f"{BASE}/script/generate", json={
        "premise": "a standoff", "user_character": "ALEX", "other_character": "SAM", "n_lines": 6,
    }).json()
    script = _wait(j["id"])["result"]["script"]
    # after authoring, at most the VLM is resident
    assert set(manager.status()["loaded_models"]) <= {config.ACTING_VLM_KEY}
    scene = client.post(f"{BASE}/scene/start", json={
        "script_id": script["id"], "user_character": "ALEX", "voices": {"SAM": "deep_male"},
    }).json()["scene"]
    _wait(client.post(f"{BASE}/scene/{scene['id']}/cue").json()["id"])
    # after a cue, only XTTS is resident (VLM swapped out)
    assert set(manager.status()["loaded_models"]) <= {config.ACTING_TTS_KEY}
    _wait(client.post(f"{BASE}/scene/{scene['id']}/say", json={
        "audio": _wav_data_url(3.0), "mock_spoken_text": scene["current"]["text"], "ser_hint": "angry",
    }).json()["id"]) if scene["current"]["kind"] == "user" else None

    # leave Acting Coach via the picker switch -> unload + wipe
    resp = client.post("/api/atelier/switch", json={"from_module": "acting_coach", "to_module": "dance_coach"})
    assert resp.status_code == 200
    assert manager.status()["active_product"] != ACTING_PRODUCT or not manager.status()["loaded_models"]
    # the scene/script session state is wiped
    assert client.get(f"{BASE}/scene/{scene['id']}").status_code == 404


def test_unknown_job_and_scene_return_404(acting_env):
    assert client.get(f"{BASE}/job/nope").status_code == 404
    assert client.get(f"{BASE}/scene/nope").status_code == 404
    assert client.get(f"{BASE}/script/nope").status_code == 404
