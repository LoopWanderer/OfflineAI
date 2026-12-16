"""Tests for the Text Hub Essay Writer (Task 1.5).

`dev_phases/PHASE_1_TEXT_HUB.md` Task 1.5 and `01_PROJECT_DESIGN.md` §3.2/§3.3.
`backend/products/text_hub/writers.py` is the essay ENGINE behind
`POST /api/text_hub/essay`: essay-type normalization, outline drafting (VLM
JSON with a deterministic fallback), grounded on the shared Knowledge Base,
per-section generation with rolling summaries, assembly with a title and
headings, and single-section revision. `backend/products/text_hub/jobs.py` is
the generic async-job machinery the route runs it under (background worker
thread + progress the frontend polls).

Everything here runs FOR REAL in the sandbox (dev_phases/01_SANDBOX_
WORKFLOW.md §2): outline planning + fallback, section ordering, the rolling
summaries, assembly, budgeting, KB grounding, revision, the job lifecycle, and
the Model-Manager lazy-load are all genuine code paths under test; only the
VLM is the behavior mock (`vlm.MockVLMClient`), so only the generated *prose
quality* / real length adherence is a deterministic placeholder deferred to
Phase 8 (`docs/DEFERRED_VERIFICATION.md`).
"""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend import config, idle_policy, model_manager, resource_monitor, session, vlm
from backend.knowledge_base import kb_service, retrieve
from backend.main import app
from backend.products.text_hub import jobs, kb_client, length_wish, writers

client = TestClient(app)


def run(coro):
    return asyncio.run(coro)


def _mock_client() -> vlm.MockVLMClient:
    return vlm.MockVLMClient(token_delay_s=0)


def _flatten_text(messages: list[dict]) -> str:
    """Flatten the text of every message (system + user), across plain-string
    and multimodal (list) content -- mirrors test_translate.py's helper."""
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


# Two KB documents whose vocabulary deliberately overlaps the "remote work"
# essay topics below (the mock embedder is a lexical bag-of-words hash --
# cosine similarity tracks word overlap, not semantics; see
# backend/knowledge_base/retrieve.py). Grounding on BOTH is the task's
# "~1500-word essay grounded on two KB documents" demonstration.
KB_DOC_PRODUCTIVITY = (
    b"Remote work productivity study. Remote work raises measured "
    b"productivity for focused knowledge tasks, while remote collaboration "
    b"and remote onboarding suffer without deliberate remote-first practices "
    b"and asynchronous remote communication."
)
KB_DOC_COSTS = (
    b"Office real estate cost report. Remote work cuts office real estate "
    b"cost and commuting cost substantially, shifting remote overhead onto "
    b"home offices, remote equipment stipends, and distributed remote teams."
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def kb_env(monkeypatch, tmp_path):
    """An isolated, EMPTY temp-backed KnowledgeBase swapped in as the app-wide
    singleton, so `kb_client.ground()` (called with no explicit `kb=`, exactly
    as writers.py calls it) retrieves against a store THIS test controls."""
    kb = kb_service.KnowledgeBase(
        store_dir=tmp_path / "kb",
        retriever=retrieve.Retriever(index_dir=tmp_path / "kb" / "index"),
    )
    monkeypatch.setattr(kb_service, "_kb", kb)
    return kb


@pytest.fixture()
def essay_env(monkeypatch, tmp_path):
    """Route-level isolation: the no-GPU VRAM fallback, an isolated temp KB, a
    throwaway session temp root, a zero-delay mock VLM, and fresh
    Model-Manager/idle-policy/session state (mirrors test_translate.py's
    `translate_env`)."""
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    kb = kb_service.KnowledgeBase(
        store_dir=tmp_path / "kb",
        retriever=retrieve.Retriever(index_dir=tmp_path / "kb" / "index"),
    )
    monkeypatch.setattr(kb_service, "_kb", kb)
    store = session.get_store()
    monkeypatch.setattr(store, "tmp_root", tmp_path / "session_tmp")
    mock = _mock_client()
    monkeypatch.setattr(vlm, "_client", mock)
    manager = model_manager.get_manager()
    policy = idle_policy.get_policy()
    manager.release_all()
    policy.clear()
    store.wipe_all()
    yield SimpleNamespace(kb=kb, mock=mock, manager=manager, policy=policy, store=store)
    manager.release_all()
    policy.clear()
    store.wipe_all()


def _submit_and_finish(payload: dict, *, timeout: float = 15.0) -> dict:
    """POST an essay, wait for its background job to finish, return the final
    job snapshot (via GET /job/{id})."""
    response = client.post("/api/text_hub/essay", json=payload)
    assert response.status_code == 200, response.text
    job_id = response.json()["id"]
    assert jobs.join(job_id, timeout=timeout), "essay job did not finish in time"
    poll = client.get(f"/api/text_hub/job/{job_id}")
    assert poll.status_code == 200
    return poll.json()


# ===========================================================================
# Essay-type normalization
# ===========================================================================

ESSAY_TYPE_ALIASES = {
    "argumentative": ["argumentative", "Argumentative", " argument ", "argue"],
    "expository": ["expository", "explain", "informative"],
    "persuasive": ["persuasive", "persuade"],
    "narrative": ["narrative", "story", "personal"],
    "descriptive": ["descriptive", "describe", "description"],
    "compare_contrast": ["compare_contrast", "compare", "comparison", "compare/contrast", "contrast"],
    "analytical": ["analytical", "analysis", "analyze"],
}


@pytest.mark.parametrize("code", sorted(ESSAY_TYPE_ALIASES))
def test_normalize_essay_type_accepts_code_and_aliases(code):
    for alias in ESSAY_TYPE_ALIASES[code]:
        assert writers.normalize_essay_type(alias).code == code


def test_normalize_essay_type_blank_and_unknown_default_to_expository():
    assert writers.normalize_essay_type(None).code == "expository"
    assert writers.normalize_essay_type("").code == "expository"
    assert writers.normalize_essay_type("   ").code == "expository"
    # Unknown is a SOFT default (unlike a translation target language) -- it
    # must not raise, it defaults.
    assert writers.normalize_essay_type("interpretive-dance").code == "expository"


def test_list_essay_types_covers_the_documented_kinds():
    codes = {t.code for t in writers.list_essay_types()}
    assert {"argumentative", "expository", "narrative", "descriptive",
            "compare_contrast"} <= codes


# ===========================================================================
# Word / section budgeting
# ===========================================================================


def test_clamp_target_words_defaults_and_clamps():
    assert writers.clamp_target_words(None) == config.ESSAY_DEFAULT_TARGET_WORDS
    assert writers.clamp_target_words(1) == config.ESSAY_MIN_TARGET_WORDS
    assert writers.clamp_target_words(10_000_000) == config.ESSAY_MAX_TARGET_WORDS
    assert writers.clamp_target_words(1500) == 1500
    assert writers.clamp_target_words("not a number") == config.ESSAY_DEFAULT_TARGET_WORDS


def test_plan_section_count_scales_and_clamps():
    assert writers.plan_section_count(1500) == 4  # ~350 words/section
    assert writers.plan_section_count(100) == config.ESSAY_MIN_SECTIONS
    assert writers.plan_section_count(1_000_000) == config.ESSAY_MAX_SECTIONS


def test_words_per_section_even_split():
    assert writers.words_per_section(1500, 5) == 300
    assert writers.words_per_section(100, 10) == 50  # floored at 50


def test_section_max_output_tokens_is_clamped():
    assert writers.section_max_output_tokens(1) == config.ESSAY_SECTION_MIN_OUTPUT_TOKENS
    assert writers.section_max_output_tokens(100_000) == config.ESSAY_SECTION_MAX_OUTPUT_TOKENS


# ===========================================================================
# EssaySpec
# ===========================================================================


def test_essay_spec_build_normalizes_and_validates():
    spec = writers.EssaySpec.build(
        topic="  The Economics of Remote Work  ",
        essay_type="argument",
        target_words=1500,
        tone="  formal ",
        extra_instructions="  cover taxes  ",
    )
    assert spec.topic == "The Economics of Remote Work"
    assert spec.essay_type.code == "argumentative"
    assert spec.target_words == 1500
    assert spec.tone == "formal"
    assert spec.extra_instructions == "cover taxes"


def test_essay_spec_build_rejects_empty_topic():
    with pytest.raises(writers.EssaySpecError):
        writers.EssaySpec.build(topic="   ")


def test_essay_spec_blank_optionals_become_none():
    spec = writers.EssaySpec.build(topic="x", tone="  ", extra_instructions="")
    assert spec.tone is None and spec.extra_instructions is None


# ===========================================================================
# Outline: fallback template, JSON parsing, generation
# ===========================================================================


def _spec(topic="the economics of remote work", **kw) -> writers.EssaySpec:
    return writers.EssaySpec.build(topic=topic, **kw)


def test_fallback_outline_intro_first_conclusion_last_typed_body():
    spec = _spec(essay_type="argumentative", target_words=1500)
    outline = writers.build_fallback_outline(spec)
    headings = [s.heading for s in outline.sections]
    assert headings[0] == "Introduction"
    assert headings[-1] == "Conclusion"
    assert len(outline.sections) == writers.plan_section_count(1500)
    # Body headings come from the essay type's pool.
    assert "The Central Argument" in headings
    assert outline.model_authored is False
    assert outline.title and outline.thesis


def test_fallback_outline_scales_body_headings_beyond_the_pool():
    spec = _spec(target_words=config.ESSAY_MAX_TARGET_WORDS)  # forces many sections
    outline = writers.build_fallback_outline(spec)
    assert len(outline.sections) == config.ESSAY_MAX_SECTIONS
    # No duplicate/blank headings even past the fixed pool.
    headings = [s.heading for s in outline.sections]
    assert all(headings) and len(headings) == len(set(headings))


def test_extract_json_object_variants():
    assert writers._extract_json_object('{"a": 1}') == {"a": 1}
    # Embedded in chatter (a real model that adds prose around the JSON).
    assert writers._extract_json_object('Sure!\n{"a": {"b": 2}}\nDone.') == {"a": {"b": 2}}
    # The mock reply has no JSON object at all.
    assert writers._extract_json_object("[mock vlm] you asked about ...") is None
    assert writers._extract_json_object("no braces here") is None


def test_parse_outline_accepts_valid_json():
    spec = _spec()
    reply = (
        '{"title": "Remote Work Economics", "thesis": "It pays off.", '
        '"sections": [{"heading": "Introduction", "focus": "set up"}, '
        '{"heading": "Costs", "focus": "cost side"}, '
        '{"heading": "Conclusion", "focus": "wrap"}]}'
    )
    outline = writers.parse_outline(reply, spec)
    assert outline is not None
    assert outline.model_authored is True
    assert outline.title == "Remote Work Economics"
    assert [s.heading for s in outline.sections] == ["Introduction", "Costs", "Conclusion"]


def test_parse_outline_rejects_missing_or_thin_sections():
    spec = _spec()
    assert writers.parse_outline("not json", spec) is None
    assert writers.parse_outline('{"title": "x"}', spec) is None
    assert writers.parse_outline('{"sections": [{"heading": "only one"}]}', spec) is None


def test_generate_outline_falls_back_on_mock_and_carries_grounding(kb_env, monkeypatch):
    monkeypatch.setattr(config, "TEXT_HUB_KB_MIN_SCORE", 0.30)  # the mock embedder scores lower
    kb_env.add(filename="prod.txt", content_type="text/plain", data=KB_DOC_PRODUCTIVITY)
    spec = _spec(essay_type="argumentative", target_words=1500, use_kb=True)
    outline = run(writers.generate_outline(spec, client=_mock_client()))
    # The mock emits no JSON -> the deterministic fallback is used...
    assert outline.model_authored is False
    assert outline.sections[0].heading == "Introduction"
    # ...but grounding still happened and its sources ride on the outline.
    assert outline.grounded is True
    assert any(s.name == "prod.txt" for s in outline.sources)


def test_generate_outline_ungrounded_on_empty_kb(kb_env):
    outline = run(writers.generate_outline(_spec(use_kb=True), client=_mock_client()))
    assert outline.grounded is False
    assert outline.sources == []


def test_kb_switch_is_off_by_default_and_then_the_kb_is_not_consulted(kb_env, monkeypatch):
    # Owner decision 2026-12-08: the Essay Writer grounds on the KB ONLY when
    # the user switches it on; a matching document is ignored otherwise.
    kb_env.add(filename="prod.txt", content_type="text/plain", data=KB_DOC_PRODUCTIVITY)
    spec = _spec(target_words=1200)
    assert spec.use_kb is False

    def _boom(*_args, **_kwargs):
        raise AssertionError("the KB must not be consulted with the switch off")

    monkeypatch.setattr(kb_client, "ground", _boom)
    mock = _mock_client()
    result = run(writers.run_essay(spec, client=mock))
    assert result.source_payload == []
    assert result.use_kb is False
    assert result.to_public()["use_kb"] is False
    for call in mock.calls:
        assert config.KB_GROUNDING_PROMPT_MARKER not in _flatten_text(call["messages"])


def test_kb_switch_default_follows_config(monkeypatch):
    monkeypatch.setattr(config, "TEXT_HUB_KB_DEFAULT_ON", True)
    assert _spec().use_kb is True
    assert _spec(use_kb=False).use_kb is False


# ===========================================================================
# Section cleaning + summary
# ===========================================================================


def test_clean_section_text_strips_leading_heading_and_quotes():
    assert writers._clean_section_text("## Introduction\n\nReal text.", "Introduction") == "Real text."
    assert writers._clean_section_text("Introduction:\nReal text.", "Introduction") == "Real text."
    assert writers._clean_section_text('"Just quoted."', "H") == "Just quoted."
    assert writers._clean_section_text("Plain body.", "H") == "Plain body."


def test_summarize_section_truncates_with_ellipsis():
    text = " ".join(f"w{i}" for i in range(100))
    summary = writers.summarize_section(text, max_words=10)
    assert summary.endswith("…")
    # 10 words kept; the ellipsis is attached to the last word (no extra token).
    assert summary.split() == [f"w{i}" for i in range(9)] + ["w9…"]
    assert writers.summarize_section("short one", max_words=10) == "short one"
    assert writers.summarize_section("") == ""


# ===========================================================================
# run_essay pipeline
# ===========================================================================


def test_run_essay_produces_ordered_sections_and_assembly(kb_env):
    spec = _spec(essay_type="argumentative", target_words=1500)
    mock = _mock_client()
    result = run(writers.run_essay(spec, client=mock))
    # Outline call + one call per section.
    assert len(result.sections) == writers.plan_section_count(1500)
    assert len(mock.calls) == 1 + len(result.sections)
    # Assembly: a single H1 title and one H2 per section, in order.
    md = result.essay_markdown
    assert md.startswith(f"# {result.title}\n")
    assert md.count("\n## ") == len(result.sections)
    for section in result.sections:
        assert f"## {section.heading}" in md
    # A plain-text rendering exists too (for the .txt download).
    assert result.title in result.essay_text
    assert "##" not in result.essay_text  # markers stripped in plain text
    assert result.word_count > 0


def test_run_essay_fires_progress_events_in_order(kb_env):
    spec = _spec(target_words=1200)
    events: list[tuple] = []
    run(writers.run_essay(
        spec, client=_mock_client(),
        on_event=lambda e: events.append((e.stage, e.index)),
    ))
    stages = [e[0] for e in events]
    assert stages[0] == "outline"
    assert stages[-1] == "assembling"
    # Each section fires start then done, in ascending index order.
    starts = [e[1] for e in events if e[0] == "section_start"]
    dones = [e[1] for e in events if e[0] == "section_done"]
    assert starts == dones == sorted(starts)
    assert starts[0] == 1


def test_run_essay_rolling_summaries_reach_later_sections(kb_env):
    # The 2nd section's prompt must carry a summary of the 1st ("what has been
    # written so far") -- the rolling-summary continuity requirement.
    spec = _spec(target_words=1200)
    mock = _mock_client()
    run(writers.run_essay(spec, client=mock))
    # calls[0] = outline, calls[1] = section 1 (no prior summary), calls[2] = section 2.
    second_section_prompt = _flatten_text(mock.calls[2]["messages"])
    assert "What has been written so far" in second_section_prompt


def test_run_essay_grounds_on_two_kb_documents_and_lists_sources(kb_env):
    # Done-when demonstration: an essay grounded on TWO KB documents, sources
    # listed.
    kb_env.add(filename="productivity.txt", content_type="text/plain", data=KB_DOC_PRODUCTIVITY)
    kb_env.add(filename="office_costs.txt", content_type="text/plain", data=KB_DOC_COSTS)
    spec = _spec(topic="remote work productivity and office cost", target_words=1500, use_kb=True)
    result = run(writers.run_essay(spec, client=_mock_client()))
    names = {s["name"] for s in result.source_payload}
    assert {"productivity.txt", "office_costs.txt"} <= names
    assert result.outline_grounded is True


def test_run_essay_source_payload_dedupes_repeated_passages(kb_env):
    kb_env.add(filename="productivity.txt", content_type="text/plain", data=KB_DOC_PRODUCTIVITY)
    spec = _spec(topic="remote work productivity", target_words=1500, use_kb=True)
    result = run(writers.run_essay(spec, client=_mock_client()))
    # The same KB passage grounds the outline and several sections; the chip
    # list shows each source once.
    names = [s["name"] for s in result.source_payload]
    assert names.count("productivity.txt") == 1


def test_run_essay_honors_cancellation(kb_env):
    spec = _spec(target_words=1500)
    with pytest.raises(writers.EssayCancelled):
        run(writers.run_essay(spec, client=_mock_client(), is_cancelled=lambda: True))


# ===========================================================================
# EssayResult rendering
# ===========================================================================


def test_essay_result_markdown_and_plaintext_shapes():
    result = writers.EssayResult(
        title="My Title", thesis="t", essay_type="expository",
        essay_type_display="expository", target_words=800, tone=None,
        extra_instructions=None,
        sections=[
            writers.EssaySection(heading="Introduction", focus="", text="Para one.\n\nPara two."),
            writers.EssaySection(heading="Conclusion", focus="", text="The end."),
        ],
    )
    md = result.essay_markdown
    assert md.startswith("# My Title\n\n## Introduction\n\nPara one.\n\nPara two.\n\n## Conclusion")
    txt = result.essay_text
    assert txt.startswith("My Title\n========")
    assert "Introduction\n------------" in txt
    assert result.word_count == writers.count_words("My Title") + writers.count_words(
        "Para one.\n\nPara two."
    ) + writers.count_words("The end.")


# ===========================================================================
# Single-section revision
# ===========================================================================


def test_revise_section_replaces_only_that_section(kb_env):
    spec = _spec(target_words=1200)
    result = run(writers.run_essay(spec, client=_mock_client()))
    original_texts = [s.text for s in result.sections]
    revised = run(writers.revise_section(result, 2, "make it punchier", client=_mock_client()))
    # ONLY section 2 was regenerated: every other section is byte-identical.
    # (The mock echoes the prompt, so section 2's mock text may match the
    # original; the mechanism -- only section 2 re-run -- is proven by the
    # others being untouched, and by the prompt-carries-instruction test.)
    for i, section in enumerate(revised.sections):
        if i == 1:
            continue
        assert section.text == original_texts[i]
    # The input result was not mutated (revision returns a new object).
    assert [s.text for s in result.sections] == original_texts


def test_revise_section_prompt_carries_the_instruction_and_current_text(kb_env):
    spec = _spec(target_words=1200)
    result = run(writers.run_essay(spec, client=_mock_client()))
    mock = _mock_client()
    run(writers.revise_section(result, 2, "ADD-A-STATISTIC", client=mock))
    prompt = _flatten_text(mock.calls[-1]["messages"])
    assert "ADD-A-STATISTIC" in prompt
    assert "Revise this section" in prompt


# --- a wish about the length (KI-240) ---


@pytest.mark.parametrize("instruction, words", [
    ("make it twice as long", 868), ("Add concrete figures, and shorten it to about half.", 217),  # DV-322, DV-057
    ("double the length", 868), ("three times as long, with examples", 1302), ("half as long again", 651),
    ("cut this section in half", 217), ("make it 25% shorter", 326), ("expand by a quarter", 542), ("cut it to a third", 145),
    ("to 300 words", 300), ("a 600-word version", 600), ("at most 250 words", 250), ("add 100 words", 534), ("100 words shorter", 334),
    ("make it longer", 651), ("a bit longer", 542), ("Make it clearer and shorter", 291), ("shorten it", 291), ("much shorter!", 217),
    ("mach es doppelt so lang", 868), ("halb so lang", 217), ("plus court", 291), ("el doble de largo", 868), ("вдвое короче", 217),
    ("两倍长", 868), ("短くして", 291), ("300字", 300),
    # Nothing about the length of the section, or only that it should stay.
    ("make it punchier", None), ("Add an example without making it longer", None), ("don't make it longer", None),
    ("at most 500 words", None), ("quote Dickens in about 20 words", None), ("cut the second example", None),
    ("Make the second paragraph shorter", None), ("Explain why ships took longer routes", None), ("double-check the figures", None),
    ("say that half the fleet was lost", None), ("expand the abbreviations", None),
])
def test_a_wish_about_the_length(instruction, words):
    assert length_wish.wished_length(instruction, 434) == words


class _Words:
    """Writes as many words as it is told to by `lengths`, one reply after the other."""

    def __init__(self, *lengths):
        self.lengths, self.calls = list(lengths), []

    async def chat(self, messages, *, max_tokens=1024, temperature=0.7, **settings):
        self.calls.append((messages, max_tokens))
        return vlm.Reply(" ".join(f"word{i}" for i in range(self.lengths.pop(0))), finish_reason="stop")


def _revised(instruction, *lengths, now=434):
    result = run(writers.run_essay(_spec(target_words=1200), client=_mock_client()))
    result.sections[1].text = " ".join(["tide"] * now)
    model = _Words(*lengths)
    revised = run(writers.revise_section(result, 2, instruction, client=model))
    return writers.count_words(revised.sections[1].text), model.calls


def test_a_wish_about_the_length_becomes_a_number():
    length, calls = _revised("make it twice as long", 850)
    asked, room = calls[0][0][-1]["content"], calls[0][1]
    assert length == 850 and len(calls) == 1
    assert "has 434 words now. Write about 868 words, in 7 paragraphs of about 124 words each" in asked
    assert asked.count("Write about") == 1 and "Aim for about" not in asked  # it was told the usual length as well
    assert room >= 868 * 1.7


def test_a_length_that_is_missed_is_asked_for_once_more():
    length, calls = _revised("make it twice as long", 457, 780)
    again = calls[1][0]
    assert length == 780 and again[-2]["role"] == "assistant"
    assert "too short. The section has 457 words now. Write about 868 words" in again[-1]["content"]
    # Once, and the nearer of the two is kept.
    length, calls = _revised("shorten to about half", 533, 600)
    assert length == 533 and len(calls) == 2 and "too long" in calls[1][0][-1]["content"]


def test_a_revision_without_such_a_wish_keeps_the_length():
    length, calls = _revised("make it punchier", 200)
    assert length == 200 and len(calls) == 1
    assert "has about 434 words now. Keep it about that long" in calls[0][0][-1]["content"]


def test_revise_section_out_of_range_and_empty_instruction(kb_env):
    spec = _spec(target_words=1200)
    result = run(writers.run_essay(spec, client=_mock_client()))
    with pytest.raises(IndexError):
        run(writers.revise_section(result, 99, "x", client=_mock_client()))
    with pytest.raises(writers.EssaySpecError):
        run(writers.revise_section(result, 1, "   ", client=_mock_client()))


def test_revise_section_merges_new_grounding_sources(kb_env):
    # A section revised toward a KB topic picks up that source into the list.
    kb_env.add(filename="costs.txt", content_type="text/plain", data=KB_DOC_COSTS)
    spec = _spec(topic="the future of teams", target_words=1200, use_kb=True)  # unrelated to the doc
    result = run(writers.run_essay(spec, client=_mock_client()))
    assert not any(s["name"] == "costs.txt" for s in result.source_payload)
    revised = run(writers.revise_section(
        result, 2,
        "rewrite around office real estate cost and commuting cost and remote overhead",
        client=_mock_client(),
    ))
    assert any(s["name"] == "costs.txt" for s in revised.source_payload)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("revise section 3: shorten it", (3, "shorten it")),
        ("Revise Section 1 - make it formal", (1, "make it formal")),
        ("  revise  section  12 :  x ", (12, "x")),
        ("not a command", None),
        ("revise the whole thing", None),
    ],
)
def test_parse_revise_command(text, expected):
    assert writers.parse_revise_command(text) == expected


# ===========================================================================
# jobs.py -- the async-job machinery
# ===========================================================================


def test_new_job_has_unique_id_and_pending_status():
    a = jobs.new_job("text_hub", "essay", meta={"topic": "x"})
    b = jobs.new_job("text_hub", "essay")
    assert a.id != b.id
    assert a.id.startswith("essay-")
    assert a.status == jobs.STATUS_PENDING
    assert a.meta["topic"] == "x"


def test_job_progress_mutators_and_snapshot():
    job = jobs.new_job("text_hub", "essay")
    job.mark_running(stage="outline", phase="Planning")
    job.set_plan([{"index": 1, "heading": "Intro"}, {"index": 2, "heading": "Body"}])
    job.mark_section(1, jobs.SECTION_WRITING, phase="Writing 1")
    snap = job.to_public()
    assert snap["status"] == jobs.STATUS_RUNNING
    assert snap["total"] == 2 and snap["current"] == 1
    assert snap["sections"][0]["status"] == jobs.SECTION_WRITING
    job.complete({"ok": True}, phase="Done")
    done = job.to_public()
    assert done["status"] == jobs.STATUS_COMPLETE
    assert done["result"] == {"ok": True}
    # complete() marks every planned section done.
    assert all(s["status"] == jobs.SECTION_DONE for s in done["sections"])


def test_job_artifact_is_stashed_but_never_serialized():
    job = jobs.new_job("text_hub", "essay")
    assert job.get_artifact() is None
    sentinel = object()
    job.set_artifact(sentinel)
    assert job.get_artifact() is sentinel
    # The opaque artifact must NOT ride out over the wire (only the public
    # `result` dict does).
    snap = job.to_public()
    assert "_artifact" not in snap
    assert sentinel not in snap.values()


def test_job_fail_and_cancel_states():
    job = jobs.new_job("text_hub", "essay")
    job.fail("boom")
    assert job.to_public()["status"] == jobs.STATUS_ERROR
    assert job.to_public()["error"] == "boom"
    # cancel() does not override a terminal state.
    job.cancel()
    assert job.to_public()["status"] == jobs.STATUS_ERROR


def test_run_in_thread_runs_to_completion_and_join():
    job = jobs.new_job("text_hub", "essay")

    def worker():
        job.mark_running()
        job.complete({"value": 42})

    jobs.run_in_thread(job, worker)
    assert jobs.join(job.id, timeout=5)
    assert job.to_public()["result"] == {"value": 42}
    # Unknown / already-finished ids join trivially.
    assert jobs.join("nope", timeout=1) is True


def test_run_in_thread_records_a_worker_crash_on_the_job():
    job = jobs.new_job("text_hub", "essay")

    def boom():
        raise RuntimeError("kaboom")

    jobs.run_in_thread(job, boom)
    assert jobs.join(job.id, timeout=5)
    assert job.to_public()["status"] == jobs.STATUS_ERROR
    assert "kaboom" in job.to_public()["error"]


# ===========================================================================
# Routes: POST /essay, GET /job/{id}, POST /essay/{id}/revise
# ===========================================================================


def test_essay_route_rejects_empty_topic_before_loading_anything(essay_env):
    response = client.post("/api/text_hub/essay", json={"topic": "   "})
    assert response.status_code == 422
    assert client.post("/api/text_hub/essay", json={}).status_code == 422
    assert essay_env.manager.status()["loaded_models"] == []


def test_essay_route_lazy_loads_vlm_and_registers_service_style(essay_env, either_order):
    either_order(jobs)  # KI-158
    assert essay_env.manager.status()["loaded_models"] == []
    response = client.post(
        "/api/text_hub/essay",
        json={"topic": "the economics of remote work", "essay_type": "argumentative"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["kind"] == "essay"
    assert body["status"] in ("pending", "running", "complete")  # KI-158
    # Submitting loaded the VLM (service policy) and registered service style.
    assert essay_env.manager.status()["loaded_models"] == ["vlm"]
    assert client.get("/api/resources").json()["vram"]["used_gb"] == 6.05
    assert essay_env.policy.snapshot()["text_hub"]["styles"] == ["service"]
    jobs.join(body["id"], timeout=15)


def test_essay_route_job_completes_with_assembled_essay(essay_env):
    # Done-when: essays generate (with a per-section plan) and assemble.
    job = _submit_and_finish(
        {"topic": "the economics of remote work", "essay_type": "argumentative",
         "target_words": 1500}
    )
    assert job["status"] == "complete"
    assert job["total"] == writers.plan_section_count(1500)
    # Every planned section finished.
    assert job["sections"] and all(s["status"] == "done" for s in job["sections"])
    result = job["result"]
    assert result["essay_markdown"].startswith("# ")
    assert result["essay_text"]
    assert result["word_count"] > 0
    assert len(result["sections"]) == job["total"]


def test_essay_route_reports_live_per_section_progress(essay_env, monkeypatch):
    # Done-when: "live per-section progress". A gated mock blocks the FIRST
    # section's VLM call so the poll deterministically catches section 1 mid-
    # write, then releases it and observes completion.
    class GatedMock(vlm.MockVLMClient):
        def __init__(self):
            super().__init__(token_delay_s=0)
            self.reached = threading.Event()
            self.release = threading.Event()
            self._calls = 0

        async def chat(self, messages, **kw):
            self._calls += 1
            if self._calls == 2:  # call 1 = outline, call 2 = first section
                self.reached.set()
                self.release.wait(timeout=10)
            return await super().chat(messages, **kw)

    gated = GatedMock()
    monkeypatch.setattr(vlm, "_client", gated)

    response = client.post(
        "/api/text_hub/essay",
        json={"topic": "remote work", "target_words": 1500},
    )
    job_id = response.json()["id"]
    assert gated.reached.wait(timeout=10), "worker never reached the first section"

    mid = client.get(f"/api/text_hub/job/{job_id}").json()
    assert mid["status"] == "running"
    assert mid["total"] >= 3  # outline done -> section plan is known
    writing = [s for s in mid["sections"] if s["status"] == "writing"]
    assert len(writing) == 1 and writing[0]["index"] == 1
    assert mid["current"] == 1
    assert "Writing section 1" in mid["phase"]

    gated.release.set()
    assert jobs.join(job_id, timeout=15)
    done = client.get(f"/api/text_hub/job/{job_id}").json()
    assert done["status"] == "complete"
    assert all(s["status"] == "done" for s in done["sections"])


def test_essay_route_grounds_on_two_kb_documents(essay_env):
    # Done-when: "grounding sources are listed" -- a ~1500-word essay grounded
    # on TWO KB documents, at the HTTP route.
    essay_env.kb.add(filename="productivity.txt", content_type="text/plain", data=KB_DOC_PRODUCTIVITY)
    essay_env.kb.add(filename="office_costs.txt", content_type="text/plain", data=KB_DOC_COSTS)
    job = _submit_and_finish(
        {"topic": "remote work productivity and office cost", "target_words": 1500,
         "use_kb": True}
    )
    assert job["status"] == "complete"
    assert job["result"]["use_kb"] is True
    names = {s["name"] for s in job["result"]["sources"]}
    assert {"productivity.txt", "office_costs.txt"} <= names
    assert job["result"]["outline_grounded"] is True


def test_essay_route_without_kb_lists_no_sources(essay_env):
    job = _submit_and_finish({"topic": "a topic nothing in the kb matches", "use_kb": True})
    assert job["result"]["sources"] == []


def test_essay_route_ignores_the_kb_unless_switched_on(essay_env):
    essay_env.kb.add(filename="productivity.txt", content_type="text/plain", data=KB_DOC_PRODUCTIVITY)
    job = _submit_and_finish({"topic": "remote work productivity", "target_words": 1000})
    assert job["status"] == "complete"
    assert job["result"]["use_kb"] is False
    assert job["result"]["sources"] == []
    assert job["meta"]["use_kb"] is False


def test_get_job_unknown_id_is_404(essay_env):
    assert client.get("/api/text_hub/job/does-not-exist").status_code == 404


def test_essay_route_revise_single_section_via_fields(essay_env):
    # Done-when: "revision of a single section works".
    job = _submit_and_finish({"topic": "the economics of remote work", "target_words": 1200})
    job_id = job["id"]
    before = [s["text"] for s in job["result"]["sections"]]

    response = client.post(
        f"/api/text_hub/essay/{job_id}/revise",
        json={"section_index": 2, "instruction": "add concrete numbers"},
    )
    assert response.status_code == 200
    revised = response.json()
    assert revised["status"] == "complete"
    after = [s["text"] for s in revised["result"]["sections"]]
    # Only section 2's surroundings differ; the others are unchanged.
    assert after[0] == before[0]
    assert after[2:] == before[2:]
    # The job now serves the revised essay on a fresh poll.
    polled = client.get(f"/api/text_hub/job/{job_id}").json()
    assert polled["result"]["sections"][1]["text"] == after[1]


def test_essay_route_revise_via_command_string(essay_env):
    job = _submit_and_finish({"topic": "the economics of remote work", "target_words": 1200})
    response = client.post(
        f"/api/text_hub/essay/{job['id']}/revise",
        json={"command": "revise section 1: open with a hook"},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "complete"


def test_essay_route_revise_validation_errors(essay_env):
    job = _submit_and_finish({"topic": "the economics of remote work", "target_words": 1000})
    job_id = job["id"]
    # Out-of-range section.
    r1 = client.post(f"/api/text_hub/essay/{job_id}/revise",
                     json={"section_index": 999, "instruction": "x"})
    assert r1.status_code == 422
    # Missing instruction.
    r2 = client.post(f"/api/text_hub/essay/{job_id}/revise",
                     json={"section_index": 1})
    assert r2.status_code == 422
    # Unparseable command with no explicit fields.
    r3 = client.post(f"/api/text_hub/essay/{job_id}/revise",
                     json={"command": "please fix it"})
    assert r3.status_code == 422
    # Unknown job.
    r4 = client.post("/api/text_hub/essay/nope/revise",
                     json={"section_index": 1, "instruction": "x"})
    assert r4.status_code == 404


def test_essay_route_revise_before_complete_is_409(essay_env, monkeypatch):
    # A job whose result is not yet stored cannot be revised.
    class SlowMock(vlm.MockVLMClient):
        def __init__(self):
            super().__init__(token_delay_s=0)
            self.release = threading.Event()

        async def chat(self, messages, **kw):
            self.release.wait(timeout=10)  # never released within the test
            return await super().chat(messages, **kw)

    slow = SlowMock()
    monkeypatch.setattr(vlm, "_client", slow)
    response = client.post("/api/text_hub/essay", json={"topic": "x", "target_words": 1000})
    job_id = response.json()["id"]
    revise = client.post(f"/api/text_hub/essay/{job_id}/revise",
                         json={"section_index": 1, "instruction": "x"})
    assert revise.status_code == 409
    slow.release.set()  # let the worker finish so it doesn't linger
    jobs.join(job_id, timeout=15)


def test_essay_route_unloads_immediately_on_leaving_the_product(essay_env):
    # Service-style: leaving the product unloads the VLM NOW, and the job is
    # wiped with the session (privacy).
    job = _submit_and_finish({"topic": "the economics of remote work", "target_words": 1000})
    job_id = job["id"]
    assert essay_env.manager.status()["loaded_models"] == ["vlm"]
    client.post("/api/session/wipe", json={"product_id": "text_hub"})
    assert essay_env.manager.status()["loaded_models"] == []
    assert client.get(f"/api/text_hub/job/{job_id}").status_code == 404


def test_essay_route_unknown_essay_type_defaults_not_422(essay_env):
    # A soft type hint: an unknown essay_type defaults to expository rather
    # than 422-ing the request.
    job = _submit_and_finish({"topic": "x", "essay_type": "interpretive-dance",
                              "target_words": 800})
    assert job["status"] == "complete"
    assert job["meta"]["essay_type"] == "expository"


# ---------------------------------------------------------------------------
# One essay or novel at a time (KI-014)
# ---------------------------------------------------------------------------


class _Waiting(vlm.MockVLMClient):
    """Holds every model call until `release` is set."""

    def __init__(self):
        super().__init__(token_delay_s=0)
        self.reached = threading.Event()
        self.release = threading.Event()

    async def chat(self, messages, **kw):
        self.reached.set()
        await asyncio.to_thread(self.release.wait, 20)
        return await super().chat(messages, **kw)


ESSAY = ("/api/text_hub/essay", {"topic": "remote work", "target_words": 600})
NOVEL = ("/api/text_hub/novel", {"premise": "a robot learns to paint", "target_chapters": 1,
                                 "words_per_chapter": 300})


def _text_hub_jobs(store) -> list:
    return [j for j in store.get_or_create("text_hub").results.values() if isinstance(j, jobs.Job)]


@pytest.mark.parametrize("second", [ESSAY, NOVEL], ids=["then_essay", "then_novel"])
@pytest.mark.parametrize("first", [ESSAY, NOVEL], ids=["essay", "novel"])
def test_a_second_essay_or_novel_is_refused_while_one_is_written(essay_env, monkeypatch, first, second):
    waiting = _Waiting()
    monkeypatch.setattr(vlm, "_client", waiting)
    running = client.post(first[0], json=first[1])
    assert running.status_code == 200, running.text
    try:
        refused = client.post(second[0], json=second[1])
        assert refused.status_code == 409, refused.text
        name = "An essay" if first is ESSAY else "A novel"
        assert refused.json()["detail"].startswith(f"{name} is still being written")
        assert [j.id for j in _text_hub_jobs(essay_env.store)] == [running.json()["id"]]
    finally:
        waiting.release.set()
        for job in _text_hub_jobs(essay_env.store):
            assert jobs.join(job.id, timeout=30)
    # Once it is done, the next one starts.
    again = client.post(second[0], json=second[1])
    assert again.status_code == 200, again.text
    assert jobs.join(again.json()["id"], timeout=30)


def test_two_submits_at_once_start_one_job(essay_env, monkeypatch):
    """Both get past the first check while the model loads; the second check decides."""
    waiting = _Waiting()
    monkeypatch.setattr(vlm, "_client", waiting)
    loading, loaded = threading.Barrier(2), essay_env.manager.acquire

    def slow_acquire(*args, **kwargs):
        loading.wait(10)
        return loaded(*args, **kwargs)

    monkeypatch.setattr(essay_env.manager, "acquire", slow_acquire)

    async def both():
        import httpx

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as browser:
            return await asyncio.gather(*(browser.post(ESSAY[0], json=ESSAY[1]) for _ in range(2)))

    try:
        replies = run(both())
        assert sorted(r.status_code for r in replies) == [200, 409]
        assert len(_text_hub_jobs(essay_env.store)) == 1
    finally:
        waiting.release.set()
        for job in _text_hub_jobs(essay_env.store):
            jobs.join(job.id, timeout=30)


def test_the_page_shows_a_refusal_as_it_is_and_keeps_the_last_result():
    js = client.get("/js/text_hub.js").text
    for name in ("essay", "novel"):
        assert f'showError("{name}", plainMessage(err));' in js
    assert js.count("renderResult(previous);") == 2


# ---------------------------------------------------------------------------
# A failed revision leaves a finished, unchanged essay (KI-016)
# ---------------------------------------------------------------------------


class _Failing(vlm.MockVLMClient):
    def __init__(self, error):
        super().__init__(token_delay_s=0)
        self.error = error

    async def chat(self, messages, **kw):
        raise self.error


def _revise(job_id, **body):
    return client.post(f"/api/text_hub/essay/{job_id}/revise",
                       json={"section_index": 2, "instruction": "shorten it", **body})


@pytest.mark.parametrize("error, status", [
    (vlm.VLMRequestError("The model stopped answering."), 503),
    (RuntimeError("list index out of range"), 500),
], ids=["model", "bug"])
def test_a_failed_revision_puts_the_essay_back(essay_env, monkeypatch, error, status):
    job = _submit_and_finish(dict(ESSAY[1]))
    monkeypatch.setattr(vlm, "_client", _Failing(error))
    reply = TestClient(app, raise_server_exceptions=False).post(
        f"/api/text_hub/essay/{job['id']}/revise", json={"section_index": 2, "instruction": "shorten it"})
    assert reply.status_code == status
    detail = reply.json()["detail"]
    assert "the essay is unchanged" in detail
    assert ("The model stopped answering." in detail) is (status == 503)
    assert "list index" not in detail

    after = client.get(f"/api/text_hub/job/{job['id']}").json()
    assert after["status"] == "complete"
    assert after["result"] == job["result"]
    assert all(s["status"] == "done" for s in after["sections"])

    # And it can be revised once the model answers again.
    monkeypatch.setattr(vlm, "_client", _mock_client())
    assert _revise(job["id"]).json()["status"] == "complete"


def test_a_cancelled_revision_request_puts_the_essay_back(essay_env, monkeypatch):
    from backend.products.text_hub import service

    job = _submit_and_finish(dict(ESSAY[1]))
    monkeypatch.setattr(vlm, "_client", _Failing(asyncio.CancelledError()))
    with pytest.raises(asyncio.CancelledError):
        run(service.revise_essay(job["id"], writers.ReviseRequest(section_index=2, instruction="x")))
    assert client.get(f"/api/text_hub/job/{job['id']}").json()["status"] == "complete"


def test_a_second_revision_of_the_same_essay_waits_for_the_first(essay_env, monkeypatch):
    job = _submit_and_finish(dict(ESSAY[1]))
    waiting = _Waiting()
    monkeypatch.setattr(vlm, "_client", waiting)
    replies = []
    first = threading.Thread(target=lambda: replies.append(_revise(job["id"])))
    first.start()
    try:
        assert waiting.reached.wait(10)
        second = _revise(job["id"], section_index=1)
        assert second.status_code == 409
        assert "already being revised" in second.json()["detail"]
        assert client.post(ESSAY[0], json=ESSAY[1]).status_code == 409  # KI-014 counts it too
    finally:
        waiting.release.set()
        first.join(20)
    assert replies[0].status_code == 200
    assert replies[0].json()["status"] == "complete"


def test_a_revision_looks_up_the_users_topic_not_the_models_title(essay_env, monkeypatch):
    queries = []
    real = kb_client.ground

    def spy(query, *args, **kwargs):
        queries.append(query)
        return real(query, *args, **kwargs)

    monkeypatch.setattr(kb_client, "ground", spy)
    job = _submit_and_finish({"topic": "zeppelin maintenance in 1931", "target_words": 600, "use_kb": True})
    store_job = _text_hub_jobs(essay_env.store)[0]
    store_job.get_artifact().title = "Giants Of The Sky"  # a title the model made up
    queries.clear()
    essay_env.mock.calls.clear()
    assert _revise(job["id"], use_kb=True).status_code == 200
    assert queries and all(q.startswith("zeppelin maintenance in 1931.") for q in queries)
    assert "zeppelin maintenance in 1931" in str(essay_env.mock.calls[-1]["messages"])
    # A second revision still knows it.
    queries.clear()
    assert _revise(job["id"], use_kb=True).status_code == 200
    assert all(q.startswith("zeppelin maintenance in 1931.") for q in queries)
