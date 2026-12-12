"""Tests for Atelier -> Storyforge Studio (Task 6.4).

Sandbox tier (`dev_phases/01_SANDBOX_WORKFLOW.md`): everything here runs against
the behavior mocks (`component_mode == "mock"`). It exercises for real:

  * story.py -- the schema + validation, the CANONICAL-BLOCK verbatim injection
    (the prompt-level half of the character-consistency answer), the
    parse/validate/auto-retry loop (a malformed-then-valid stub client), and
    export/import round-tripping.
  * illustrate.py -- the fp8 -> Q5_K_S switch when the IP-Adapter stacks (the
    task headline), the fixed per-character-family seed, the recipe-variant
    selection, the batch's reference auto-capture, and the base swaps (logs).
  * layout.py / narrate.py -- a real openable PDF and a real narration WAV
    (+ per-page clips).
  * service.py -- the module-view flow end to end (author -> illustrate ->
    accept reference -> narrate -> PDF), with the session-scoped story library,
    edit/revalidate, export/import, and the character-LoRA upload. The optional
    Wan2.2 short clip was removed on 2026-12-08; one test pins that it is gone.

Real Flux/Qwen/XTTS QUALITY + cross-page identity + VRAM are Phase-8 ledger
rows (docs/DEFERRED_VERIFICATION.md, DV-223..).
"""

from __future__ import annotations

import asyncio
import io
import struct
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import config, idle_policy, model_manager, resource_monitor, session
from backend.main import app
from backend.products.atelier.storyforge_studio import (
    illustrate as il,
    layout as lo,
    narrate as nr,
    story as st,
)

client = TestClient(app)

BASE = "/api/atelier/storyforge_studio"
SF_PRODUCT = config.STORYFORGE_PRODUCT_ID


# The app's own LoRA store, as configured before any test redirects it.
APP_LORAS_DIR = Path(config.IMAGE_STUDIO_LORAS_DIR)


@pytest.fixture()
def sf_env(monkeypatch, tmp_path):
    """Fresh app-wide Model Manager / idle policy / session store per test, and a
    scratch LoRA store: a character-LoRA upload must never land in the app's real
    store, where the pickers would list it (it did until 2026-12-11)."""
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    monkeypatch.setattr(config, "IMAGE_STUDIO_LORAS_DIR", tmp_path / "loras")
    manager = model_manager.get_manager()
    policy = idle_policy.get_policy()
    store = session.get_store()
    manager.release_all()
    policy.clear()
    store.wipe_all()
    yield
    manager.release_all()
    policy.clear()
    store.wipe_all()


# ---------------------------------------------------------------------------
# A stub ChatClient for the REAL author's parse/validate/retry loop
# ---------------------------------------------------------------------------


class StubClient:
    """A `vlm.ChatClient`-shaped stub returning a scripted sequence of replies,
    so `VLMStoryAuthor`'s real loop runs for real in the sandbox."""

    def __init__(self, replies):
        self._replies = list(replies)
        self.calls = []

    async def chat(self, messages, *, max_tokens=1024, temperature=0.7, max_images=None):
        self.calls.append(messages)
        if self._replies:
            return self._replies.pop(0)
        return "not json"

    async def chat_stream(self, messages, **kwargs):  # pragma: no cover - unused
        yield await self.chat(messages, **kwargs)


def _valid_story_json(premise="a fox and the ocean", n=8):
    return st.story_to_json(
        st.build_mock_story(st.StorySpec(premise=premise, page_count=n).normalized())
    )


# ===========================================================================
# story.py -- schema + validation
# ===========================================================================


def test_mock_story_is_schema_valid_across_sizes_and_formats():
    for fmt in config.STORYFORGE_FORMATS:
        for n in (config.STORYFORGE_MIN_PAGES, 8, config.STORYFORGE_MAX_PAGES):
            spec = st.StorySpec(premise="a brave little robot", page_count=n, format=fmt).normalized()
            story = st.build_mock_story(spec)
            assert st.validate_story(story) == []
            assert len(story["pages"]) == n
            assert story["format"] == fmt


def test_canonical_block_is_injected_verbatim_into_every_page_prompt():
    story = st.normalize_story(
        st.build_mock_story(st.StorySpec(premise="ocean fox", page_count=8).normalized())
    )
    canon = story["characters"][0]["canonical_description"]
    assert canon  # non-empty
    # The block appears byte-for-byte in EVERY page prompt (the consistency
    # mechanism), because compose_page_prompt injects it from the single source.
    for page in story["pages"]:
        assert canon in page["illustration_prompt"]


def test_editing_canonical_description_repropagates_to_all_pages():
    story = st.normalize_story(
        st.build_mock_story(st.StorySpec(premise="ocean fox", page_count=6).normalized())
    )
    story["characters"][0]["canonical_description"] = "a tiny green dragon with golden eyes"
    st.recompose_prompts(story)
    for page in story["pages"]:
        if story["characters"][0]["id"] in page["character_ids"]:
            assert "a tiny green dragon with golden eyes" in page["illustration_prompt"]


def test_validate_story_flags_structural_errors():
    errors = st.validate_story({"title": "", "pages": []})
    joined = " ".join(errors)
    assert "title" in joined
    assert "characters" in joined
    assert "pages" in joined


def test_validate_story_flags_undefined_character_reference():
    story = st.build_mock_story(st.StorySpec(premise="x", page_count=4).normalized())
    story["pages"][0]["character_ids"] = ["ghost"]
    errors = st.validate_story(story)
    assert any("not a defined character" in e for e in errors)


def test_validate_story_requires_a_character_to_appear():
    story = st.build_mock_story(st.StorySpec(premise="x", page_count=4).normalized())
    for p in story["pages"]:
        p["character_ids"] = []
    errors = st.validate_story(story)
    assert any("must feature a defined character" in e for e in errors)


def test_spec_normalization_clamps_and_rejects():
    # page count + age clamp to bounds
    spec = st.StorySpec(premise="x", page_count=999, audience_age=999).normalized()
    assert spec.page_count == config.STORYFORGE_MAX_PAGES
    assert spec.audience_age == config.STORYFORGE_MAX_AGE
    with pytest.raises(st.StoryError):
        st.StorySpec(premise="  ").normalized()
    with pytest.raises(st.UnsupportedFormatError):
        st.StorySpec(premise="x", format="graphic-novel").normalized()


# ===========================================================================
# story.py -- authoring (mock + real parse/validate/retry)
# ===========================================================================


def test_parse_story_json_handles_fenced_and_chatty_replies():
    body = _valid_story_json()
    assert st.parse_story_json(body)["title"]
    assert st.parse_story_json(f"```json\n{body}\n```")["title"]
    assert st.parse_story_json(f"Sure! Here is your story:\n{body}\nEnjoy.")["title"]
    with pytest.raises(st.StoryParseError):
        st.parse_story_json("no json here")


def test_vlm_author_succeeds_on_first_valid_reply():
    stub = StubClient([_valid_story_json(n=5)])
    author = st.VLMStoryAuthor(stub)
    story = asyncio.run(author.author(st.StorySpec(premise="a fox", page_count=5)))
    assert st.validate_story(story) == []
    assert len(stub.calls) == 1
    assert author.backend == "real"


def test_vlm_author_auto_retries_with_the_error_in_the_reprompt():
    stub = StubClient(['{"title": "broken", "pages": []}', _valid_story_json(n=5)])
    author = st.VLMStoryAuthor(stub, max_retries=2)
    story = asyncio.run(author.author(st.StorySpec(premise="a fox", page_count=5)))
    assert st.validate_story(story) == []
    assert len(stub.calls) == 2
    # The retry prompt carries the validation errors verbatim (text messages
    # use a plain-string `content`, per vlm.make_text_message).
    retry_text = stub.calls[1][-1]["content"]
    assert "did NOT satisfy the schema" in retry_text


def test_vlm_author_raises_after_exhausting_retries():
    stub = StubClient(["not json", "still not json", "nope"])
    author = st.VLMStoryAuthor(stub, max_retries=2)
    with pytest.raises(st.StoryError):
        asyncio.run(author.author(st.StorySpec(premise="a fox")))
    assert len(stub.calls) == 3


def test_get_author_picks_mock_in_mock_mode_and_real_with_explicit_client():
    assert isinstance(st.get_author(), st.MockStoryAuthor)
    assert isinstance(st.get_author(StubClient([])), st.VLMStoryAuthor)


def test_story_export_import_roundtrip_and_rekeys_id():
    story = st.normalize_story(
        st.build_mock_story(st.StorySpec(premise="ocean fox", page_count=6).normalized())
    )
    reimported = st.story_from_json(st.story_to_json(story))
    assert st.validate_story(reimported) == []
    assert reimported["id"] != story["id"]


def test_story_from_json_rejects_invalid():
    with pytest.raises(st.StoryValidationError):
        st.story_from_json('{"title": "x", "pages": []}')


# ===========================================================================
# illustrate.py -- styles, seed, base switch, plan
# ===========================================================================


def test_resolve_style_and_unknown_style():
    assert il.resolve_style(None)["id"] == config.STORYFORGE_DEFAULT_STYLE
    assert il.resolve_style("anime")["id"] == "anime"
    with pytest.raises(il.UnknownStyleError):
        il.resolve_style("crayon")


def test_page_family_seed_is_fixed_per_family_and_perturbed_by_variation():
    a = il.page_family_seed("s1", ["hero"])
    b = il.page_family_seed("s1", ["hero"])
    assert a == b  # same family -> same seed (cross-page consistency)
    assert il.page_family_seed("s1", ["hero", "friend"]) != a  # different family
    assert il.page_family_seed("s1", ["hero"], variation=1) != a  # regenerate = new take
    assert il.page_family_seed("s2", ["hero"]) != a  # different story


def test_select_base_switches_to_q5ks_when_ip_stacks(caplog):
    import logging

    fp8 = il.select_base(has_ip_adapter=False)
    assert fp8.tag == "fp8" and fp8.model_key == config.STORYFORGE_IMAGE_PRIMARY_KEY
    with caplog.at_level(logging.INFO, logger="offline_ai.atelier.storyforge.illustrate"):
        q5 = il.select_base(has_ip_adapter=True)
    assert q5.tag == "q5ks" and q5.model_key == config.STORYFORGE_IMAGE_CONTROL_KEY
    assert any("fp8 -> Q5_K_S" in r.message for r in caplog.records)


def test_build_page_plan_selects_recipe_variant_by_stack(tmp_path):
    story = st.normalize_story(
        st.build_mock_story(st.StorySpec(premise="x", page_count=4).normalized())
    )
    page = story["pages"][0]
    style = il.resolve_style("pixar_3d")
    # no char lora, no reference -> fp8 base, plain recipe
    plan = il.build_page_plan(page, story_id=story["id"], style=style,
                              character_lora=None, reference_image_path=None)
    assert plan.workflow_path.name == "illustrate.json"
    assert plan.base.tag == "fp8" and not plan.has_ip_adapter
    # a reference exists -> IP-Adapter stacked -> Q5_K_S recipe
    ref = tmp_path / "ref.png"
    ref.write_bytes(b"\x89PNG\r\n")
    plan2 = il.build_page_plan(page, story_id=story["id"], style=style,
                               character_lora=None, reference_image_path=ref)
    assert plan2.workflow_path.name == "illustrate_ip_q5ks.json"
    assert plan2.base.tag == "q5ks" and plan2.has_ip_adapter
    # a character LoRA + reference -> the char+ip recipe, lora filename injected
    lora = il.CharacterLora(id="c1", filename="my-char.safetensors")
    plan3 = il.build_page_plan(page, story_id=story["id"], style=style,
                               character_lora=lora, reference_image_path=ref)
    assert plan3.workflow_path.name == "illustrate_char_ip_q5ks.json"
    assert "my-char.safetensors" in plan3.extra_known_models


def test_ip_pages_load_the_configured_adapter(tmp_path, monkeypatch):
    # KI-089: character-locked pages load config.STORYFORGE_IP_ADAPTER (v2 by
    # default since 2026-12-10, read per page) at
    # config.STORYFORGE_IP_ADAPTER_WEIGHT; pages without the IP-Adapter inject
    # neither.
    import json
    import os

    if "OFFLINE_AI_STORYFORGE_IP_ADAPTER" not in os.environ:
        assert config.STORYFORGE_IP_ADAPTER == "flux-ip-adapter-v2.safetensors"
    assert config.STORYFORGE_IP_ADAPTER in config.COMFY_AUX_MODEL_FILES

    story = st.normalize_story(
        st.build_mock_story(st.StorySpec(premise="x", page_count=4).normalized())
    )
    page = story["pages"][0]
    style = il.resolve_style("pixar_3d")
    ref = tmp_path / "ref.png"
    ref.write_bytes(b"\x89PNG\r\n")
    # A non-default value reaches the node too (the env var / the sweep script).
    monkeypatch.setattr(config, "STORYFORGE_IP_ADAPTER", "flux-ip-adapter.safetensors")
    monkeypatch.setattr(config, "STORYFORGE_IP_ADAPTER_WEIGHT", 0.6)
    plan = il.build_page_plan(page, story_id=story["id"], style=style,
                              character_lora=None, reference_image_path=ref)
    assert plan.params["title:Load IP-Adapter"] == {"ipadatper": "flux-ip-adapter.safetensors"}
    assert plan.params["title:IP-Adapter Apply"] == {"ip_scale": 0.6}
    no_ip = il.build_page_plan(page, story_id=story["id"], style=style,
                               character_lora=None, reference_image_path=None)
    assert "title:Load IP-Adapter" not in no_ip.params
    for name in ("illustrate_ip_q5ks.json", "illustrate_char_ip_q5ks.json"):
        nodes = json.loads((il.WORKFLOWS_DIR / name).read_text(encoding="utf-8")).values()
        titles = [n.get("_meta", {}).get("title") for n in nodes if isinstance(n, dict)]
        assert titles.count("Load IP-Adapter") == 1, name
        loaders = [n for n in nodes if isinstance(n, dict) and n.get("class_type") == "LoadFluxIPAdapter"]
        assert [n["inputs"]["ipadatper"] for n in loaders] == ["flux-ip-adapter-v2.safetensors"], name
    assert config.STORYFORGE_IP_ADAPTER in config.COMFY_AUX_MODEL_FILES


def test_all_illustration_workflows_validate():
    from backend import comfy_driver as cd

    for f in il.WORKFLOWS_DIR.glob("illustrate*.json"):
        wf = cd.load_workflow(f)
        extra = ["placeholder.safetensors"] if "char" in f.name else None
        report = cd.validate_workflow(wf, extra_known_models=extra)
        assert not report.unknown_models, f"{f.name}: {report.unknown_models}"


# ===========================================================================
# illustrate.py -- the batch (the switch fires, reference auto-captured)
# ===========================================================================


def test_illustrate_story_batch_switches_to_q5ks_after_first_page(sf_env, caplog, tmp_path):
    import logging

    story = asyncio.run(
        st.MockStoryAuthor().author(st.StorySpec(premise="ocean fox", page_count=8))
    )
    with caplog.at_level(logging.INFO, logger="offline_ai.atelier.storyforge.illustrate"):
        results = il.illustrate_story(story, style_id="pixar_3d", save_dir=tmp_path)
    assert len(results) == 8
    fp8 = [r for r in results if r["base"] == "fp8"]
    q5 = [r for r in results if r["base"] == "q5ks"]
    # First character page on fp8 (becomes the reference); the rest on Q5_K_S.
    assert len(fp8) == 1 and len(q5) == 7
    assert results[0]["base"] == "fp8" and not results[0]["ip_adapter"]
    assert all(r["ip_adapter"] for r in q5)
    # The switch was logged, and the reference capture was logged.
    assert any("IP-Adapter stacked -> dropping fp8 -> Q5_K_S" in r.message for r in caplog.records)
    assert any("captured page" in r.message for r in caplog.records)


def test_illustrate_story_uses_one_family_seed_for_one_character(sf_env, tmp_path):
    story = asyncio.run(
        st.MockStoryAuthor().author(st.StorySpec(premise="ocean fox", page_count=8))
    )
    results = il.illustrate_story(story, style_id="anime", save_dir=tmp_path)
    assert len({r["seed"] for r in results}) == 1  # one recurring character -> one family


def test_illustrate_story_only_indices_subset(sf_env, tmp_path):
    story = asyncio.run(
        st.MockStoryAuthor().author(st.StorySpec(premise="ocean fox", page_count=8))
    )
    results = il.illustrate_story(story, style_id="vector", save_dir=tmp_path, only_indices=[2, 5])
    assert {r["page_index"] for r in results} == {2, 5}


def test_illustrate_leaves_only_one_base_resident(sf_env, tmp_path):
    manager = model_manager.get_manager()
    story = asyncio.run(
        st.MockStoryAuthor().author(st.StorySpec(premise="ocean fox", page_count=5))
    )
    il.illustrate_story(story, style_id="pixar_3d", save_dir=tmp_path, release=False)
    loaded = manager.status()["loaded_models"]
    # Never both bases at once; the batch ends on the Q5_K_S control base.
    assert config.STORYFORGE_IMAGE_PRIMARY_KEY not in loaded
    assert loaded == [config.STORYFORGE_IMAGE_CONTROL_KEY]


# ===========================================================================
# layout.py -- the reportlab PDF
# ===========================================================================


def _story_with_images(tmp_path, n=8):
    from backend import vlm

    story = asyncio.run(st.MockStoryAuthor().author(st.StorySpec(premise="ocean fox", page_count=n)))
    results = il.illustrate_story(story, style_id="pixar_3d", save_dir=tmp_path)
    images = {}
    for r in results:
        raw, _ = vlm.data_url_to_image_bytes(r["data_url"])
        images[r["page_index"]] = raw
    return story, images


def test_build_book_pdf_is_a_real_pdf(sf_env, tmp_path):
    story, images = _story_with_images(tmp_path)
    out = lo.build_book_pdf(story, images, out_path=tmp_path / "book.pdf")
    data = out.read_bytes()
    assert data[:5] == b"%PDF-"
    assert out.stat().st_size > 1000


def test_build_book_pdf_handles_missing_images(sf_env, tmp_path):
    story = asyncio.run(st.MockStoryAuthor().author(st.StorySpec(premise="x", page_count=6)))
    out = lo.build_book_pdf(story, {}, out_path=tmp_path / "book.pdf")  # no images
    assert out.read_bytes()[:5] == b"%PDF-"


def test_build_book_pdf_rejects_invalid_story(tmp_path):
    with pytest.raises(lo.LayoutError):
        lo.build_book_pdf({"title": "x", "pages": []}, {}, out_path=tmp_path / "x.pdf")


# ===========================================================================
# narrate.py -- XTTS narration
# ===========================================================================


def test_narrate_book_returns_pages_and_book_clip(sf_env, tmp_path):
    story = asyncio.run(st.MockStoryAuthor().author(st.StorySpec(premise="ocean fox", page_count=6)))
    result = nr.narrate_book(story, "en", save_dir=tmp_path)
    assert len(result.pages) == 6
    assert result.book_wav_bytes[:4] == b"RIFF"
    assert result.book_duration_s > 0
    assert result.backend == "mock"
    assert result.engine == "xtts"


def test_select_engine_prefers_higgs_when_available(monkeypatch):
    from backend.products.audio_studio import tts as tts_engine

    monkeypatch.setattr(tts_engine, "higgs_available", lambda: False)
    assert nr.select_engine() == config.AUDIO_STUDIO_TTS_ENGINE_XTTS
    monkeypatch.setattr(tts_engine, "higgs_available", lambda: True)
    assert nr.select_engine() == config.AUDIO_STUDIO_TTS_ENGINE_HIGGS


def test_narrate_rejects_unsupported_language(sf_env, tmp_path):
    story = asyncio.run(st.MockStoryAuthor().author(st.StorySpec(premise="x", page_count=4)))
    with pytest.raises(nr.NarrateError):
        nr.narrate_book(story, "xx", save_dir=tmp_path)


def test_mp3_unavailable_in_sandbox_has_no_ffmpeg():
    # The sandbox has no ffmpeg; WAV is always the guaranteed download.
    assert nr.mp3_available() in (False, True)
    if not nr.mp3_available():
        assert nr.wav_to_mp3(b"RIFF....") is None


# ===========================================================================
# service.py -- the module-view flow (TestClient)
# ===========================================================================


def _poll(job_id, timeout_s=20.0):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        job = client.get(f"{BASE}/job/{job_id}").json()
        if job["status"] in ("complete", "error"):
            return job
        time.sleep(0.02)
    raise AssertionError("job did not finish in time")


def _author(premise="a fox and the ocean", n=8, fmt="childbook"):
    resp = client.post(
        f"{BASE}/story",
        json={"premise": premise, "page_count": n, "format": fmt, "audience_age": 6, "mood": "adventurous"},
    )
    assert resp.status_code == 200, resp.text
    job = _poll(resp.json()["id"])
    assert job["status"] == "complete", job
    return job["result"]["story"]


def test_config_endpoint_exposes_form_data(sf_env):
    body = client.get(f"{BASE}/config").json()
    assert [s["id"] for s in body["styles"]] == list(config.STORYFORGE_STYLES)
    assert [f["id"] for f in body["formats"]] == list(config.STORYFORGE_FORMATS)
    assert "video" not in body  # the short-clip option was removed
    assert "mp3_available" in body


def test_author_then_list_and_fetch_story(sf_env):
    story = _author()
    listing = client.get(f"{BASE}/stories").json()["stories"]
    assert any(s["id"] == story["id"] for s in listing)
    fetched = client.get(f"{BASE}/story/{story['id']}").json()
    assert fetched["story"]["id"] == story["id"]
    assert len(fetched["story"]["pages"]) == 8


def test_author_rejects_bad_input(sf_env):
    assert client.post(f"{BASE}/story", json={"premise": " "}).status_code == 422
    assert client.post(f"{BASE}/story", json={"premise": "x", "format": "novel"}).status_code == 422


def test_illustrate_endpoint_switches_and_hides_image_path(sf_env):
    story = _author()
    resp = client.post(f"{BASE}/illustrate", json={"story_id": story["id"], "style": "pixar_3d"})
    job = _poll(resp.json()["id"])
    assert job["status"] == "complete", job
    assert job["meta"]["fp8_pages"] == 1
    assert job["meta"]["q5ks_pages"] == 7  # the fp8->Q5_K_S switch fired for pages 2..8
    detail = client.get(f"{BASE}/story/{story['id']}").json()
    assert len(detail["images"]) == 8
    assert all("_image_path" not in im for im in detail["images"])  # never leaked
    assert detail["reference"] is not None  # auto-captured


def test_two_styles_each_internally_consistent(sf_env):
    """The manual test: one recurring character rendered in two styles; each
    style render re-establishes its own reference (1 fp8 + 7 Q5_K_S)."""
    story = _author()
    for style in ("pixar_3d", "anime"):
        job = _poll(client.post(f"{BASE}/illustrate", json={"story_id": story["id"], "style": style}).json()["id"])
        assert job["meta"]["fp8_pages"] == 1
        assert job["meta"]["q5ks_pages"] == 7


def test_regenerate_single_page_uses_reference(sf_env):
    story = _author()
    _poll(client.post(f"{BASE}/illustrate", json={"story_id": story["id"], "style": "anime"}).json()["id"])
    job = _poll(
        client.post(
            f"{BASE}/illustrate",
            json={"story_id": story["id"], "style": "anime", "page_indices": [3], "variation": 7},
        ).json()["id"]
    )
    imgs = job["result"]["images"]
    assert len(imgs) == 1 and imgs[0]["page_index"] == 3
    assert imgs[0]["base"] == "q5ks" and imgs[0]["ip_adapter"] is True


def test_regenerate_variation_reaches_the_seed(sf_env):
    """KI-131: POST /illustrate stored `variation` in the job params but never
    passed it to the page plan, so "Regenerate" redrew the same picture."""
    story = _author()
    first = _poll(client.post(f"{BASE}/illustrate", json={
        "story_id": story["id"], "style": "anime", "page_indices": [3]}).json()["id"])
    again = _poll(client.post(f"{BASE}/illustrate", json={
        "story_id": story["id"], "style": "anime", "page_indices": [3],
        "variation": 7}).json()["id"])
    family = list(story["pages"][3].get("character_ids") or [])
    seed0 = first["result"]["images"][0]["seed"]
    seed7 = again["result"]["images"][0]["seed"]
    assert seed0 == il.page_family_seed(story["id"], family)
    assert seed7 == il.page_family_seed(story["id"], family, variation=7)
    assert seed7 != seed0


def test_accept_reference_moves_the_reference(sf_env):
    story = _author()
    _poll(client.post(f"{BASE}/illustrate", json={"story_id": story["id"], "style": "pixar_3d"}).json()["id"])
    resp = client.post(f"{BASE}/story/{story['id']}/reference", json={"page_index": 2})
    assert resp.status_code == 200
    assert resp.json()["reference"]["page_index"] == 2


def test_edit_story_persists_and_revalidates(sf_env):
    story = _author()
    story["pages"][0]["text"] = "Once upon a tide, a little fox dreamed of the sea."
    resp = client.put(f"{BASE}/story/{story['id']}", json={"story": story})
    assert resp.status_code == 200
    assert resp.json()["story"]["pages"][0]["text"].startswith("Once upon a tide")
    # An invalid edit is rejected.
    story["pages"] = []
    assert client.put(f"{BASE}/story/{story['id']}", json={"story": story}).status_code == 422


def test_export_import_roundtrip_endpoints(sf_env):
    story = _author()
    export = client.get(f"{BASE}/story/{story['id']}/export").json()
    assert export["data_url"].startswith("data:application/json;base64,")
    import base64

    text = base64.b64decode(export["data_url"].split(",", 1)[1]).decode("utf-8")
    imported = client.post(f"{BASE}/import", json={"story": __import__("json").loads(text)})
    assert imported.status_code == 200
    assert imported.json()["summary"]["id"] != story["id"]  # re-keyed


def test_narrate_endpoint_returns_downloadable_wav(sf_env):
    story = _author(n=5)
    job = _poll(client.post(f"{BASE}/narrate", json={"story_id": story["id"], "language": "en"}).json()["id"])
    assert job["status"] == "complete", job
    result = job["result"]
    assert len(result["pages"]) == 5
    assert result["book"]["wav"]["data_url"].startswith("data:audio/wav;base64,")
    assert result["engine"] == "xtts"


def test_pdf_endpoint_returns_downloadable_pdf(sf_env):
    story = _author(n=6)
    _poll(client.post(f"{BASE}/illustrate", json={"story_id": story["id"], "style": "pixar_3d"}).json()["id"])
    job = _poll(client.post(f"{BASE}/pdf", json={"story_id": story["id"]}).json()["id"])
    assert job["status"] == "complete", job
    assert job["result"]["pdf"]["data_url"].startswith("data:application/pdf;base64,")
    assert job["result"]["illustrated_pages"] == 6


def test_video_endpoint_is_gone(sf_env):
    story = _author(n=4)
    resp = client.post(f"{BASE}/video", json={"story_id": story["id"], "page_index": 0})
    assert resp.status_code in (404, 405)


def test_character_lora_upload_and_list(sf_env):
    # A minimal-but-valid safetensors blob (the exact shape the sniff accepts).
    header = b'{"lora.weight":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}'
    blob = struct.pack("<Q", len(header)) + header + b"\x00\x00"
    resp = client.post(
        f"{BASE}/character_lora",
        files={"file": ("hero.safetensors", io.BytesIO(blob), "application/octet-stream")},
        data={"label": "Hero"},
    )
    assert resp.status_code == 200, resp.text
    lora_id = resp.json()["lora"]["id"]
    listing = client.get(f"{BASE}/character_loras").json()["loras"]
    assert any(l["id"] == lora_id for l in listing)


def test_character_lora_upload_lands_in_the_scratch_store_not_the_apps(sf_env, tmp_path):
    # Every suite run used to leave a 74-byte "Hero" LoRA (hero, hero-ff0f9c, ...) in
    # backend/products/image_studio/loras/, listed in the app's LoRA pickers.
    before = sorted(p.name for p in APP_LORAS_DIR.glob("*")) if APP_LORAS_DIR.is_dir() else []
    header = b'{"lora.weight":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}'
    blob = struct.pack("<Q", len(header)) + header + b"\x00\x00"
    resp = client.post(
        f"{BASE}/character_lora",
        files={"file": ("hero.safetensors", io.BytesIO(blob), "application/octet-stream")},
        data={"label": "Hero"},
    )
    assert resp.status_code == 200, resp.text
    lora_id = resp.json()["lora"]["id"]
    assert (tmp_path / "loras" / f"{lora_id}.safetensors").is_file()
    after = sorted(p.name for p in APP_LORAS_DIR.glob("*")) if APP_LORAS_DIR.is_dir() else []
    assert after == before


def test_character_lora_upload_rejects_non_safetensors(sf_env):
    resp = client.post(
        f"{BASE}/character_lora",
        files={"file": ("hero.txt", io.BytesIO(b"not a lora"), "text/plain")},
    )
    assert resp.status_code == 422


def test_unknown_story_and_job_404(sf_env):
    assert client.get(f"{BASE}/story/nope").status_code == 404
    assert client.get(f"{BASE}/job/nope").status_code == 404
    assert client.post(f"{BASE}/illustrate", json={"story_id": "nope"}).status_code == 404
