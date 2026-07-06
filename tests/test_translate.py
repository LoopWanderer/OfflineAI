"""Tests for the Text Hub Translation service (Task 1.4).

`dev_phases/PHASE_1_TEXT_HUB.md` Task 1.4 and `01_PROJECT_DESIGN.md` §3.2
"Service-style" / §7.2 (the seven languages). `backend/products/text_hub/
translate.py` is the translation engine `POST /api/text_hub/translate`
calls into: language/register validation, paragraph-boundary chunking (so
book-length text works), a translation-only prompt (no chat-style "cite
your sources" instruction), per-chunk KB grounding for terminology via
`kb_client.ground()` (e.g. a user-provided glossary document), and
reassembly.

Everything here runs FOR REAL in the sandbox (dev_phases/01_SANDBOX_
WORKFLOW.md §2): chunking, language/register validation, prompt
construction, the real FAISS-backed KB grounding, the Model-Manager
lazy-load, and the idle policy are all genuine code paths under test; only
the VLM is the sandbox behavior mock (`vlm.MockVLMClient`), so only the
generated *translation quality* is a deterministic placeholder (deferred to
Phase 8, `docs/DEFERRED_VERIFICATION.md`).
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend import config, idle_policy, model_manager, resource_monitor, session, vlm
from backend.knowledge_base import kb_service, retrieve
from backend.main import app
from backend.products.text_hub import kb_client, translate

client = TestClient(app)


def run(coro):
    return asyncio.run(coro)


def _mock_client() -> vlm.MockVLMClient:
    return vlm.MockVLMClient(token_delay_s=0)


def _flatten_text(messages: list[dict]) -> str:
    """Flatten the text of every message (system + user), across plain-
    string and multimodal (list) content -- mirrors test_text_hub.py's
    `_text_of` / test_kb_client.py's `context_text` helpers."""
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


# A glossary document whose vocabulary deliberately overlaps heavily with
# the translation inputs below that are ABOUT "Fenwick Prime" (the mock
# embedder is a lexical bag-of-words hash -- cosine similarity tracks word
# overlap, not real semantics; see backend/knowledge_base/retrieve.py).
GLOSSARY_TEXT = (
    b"Project glossary. The proper noun Fenwick Prime is a special reserved "
    b"term used throughout this project. Always translate Fenwick Prime as "
    b'"Fenwix Primus" -- never translate it literally, word for word.'
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def kb_env(monkeypatch, tmp_path):
    """An isolated, EMPTY temp-backed KnowledgeBase swapped in as the
    app-wide singleton, so `kb_client.ground()` (called with no explicit
    `kb=`, exactly as `translate.py` calls it) retrieves against a store
    THIS TEST controls -- never the real default store, and never leaks
    across tests (monkeypatch restores it on teardown)."""
    kb = kb_service.KnowledgeBase(
        store_dir=tmp_path / "kb",
        retriever=retrieve.Retriever(index_dir=tmp_path / "kb" / "index"),
    )
    monkeypatch.setattr(kb_service, "_kb", kb)
    return kb


@pytest.fixture()
def translate_env(monkeypatch, tmp_path):
    """Route-level isolation: the no-GPU VRAM fallback, an isolated temp KB,
    a throwaway session temp root, a zero-delay mock VLM, and fresh
    Model-Manager/idle-policy/session state (mirrors test_text_hub.py's
    `chat_env` / test_kb_client.py's `grounded_chat_env`)."""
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


# ===========================================================================
# Language / register normalization
# ===========================================================================

LANGUAGE_ALIASES = {
    "english": ["english", "English", " EN ", "eng"],
    "spanish": ["spanish", "es", "Castilian", "SPA"],
    "french": ["french", "fr", "FRA", "fre"],
    "german": ["german", "de", "GER", "deu"],
    "russian": ["russian", "ru", "RUS"],
    "chinese": ["chinese", "zh", "Mandarin", "ZHO"],
    "japanese": ["japanese", "ja", "JPN"],
}


@pytest.mark.parametrize("code", sorted(LANGUAGE_ALIASES))
def test_normalize_language_accepts_canonical_name_and_aliases(code):
    for alias in LANGUAGE_ALIASES[code]:
        assert translate.normalize_language(alias).code == code


def test_normalize_language_rejects_unknown():
    with pytest.raises(translate.UnknownLanguageError):
        translate.normalize_language("klingon")


def test_list_languages_returns_the_seven_in_design_doc_order():
    assert [lang.code for lang in translate.list_languages()] == [
        "english", "spanish", "french", "german", "russian", "chinese", "japanese",
    ]


@pytest.mark.parametrize("value", ["auto", "Auto-Detect", "AUTO", "detect", "", "   "])
def test_normalize_source_language_treats_auto_aliases_as_none(value):
    assert translate.normalize_source_language(value) is None


def test_normalize_source_language_accepts_a_real_language():
    assert translate.normalize_source_language("FR").code == "french"


def test_normalize_source_language_rejects_unknown():
    with pytest.raises(translate.UnknownLanguageError):
        translate.normalize_source_language("klingon")


def test_normalize_register_accepts_formal_informal_and_blank():
    assert translate.normalize_register("formal") == "formal"
    assert translate.normalize_register("INFORMAL") == "informal"
    assert translate.normalize_register(None) is None
    assert translate.normalize_register("") is None
    assert translate.normalize_register("   ") is None


def test_normalize_register_rejects_unknown():
    with pytest.raises(translate.UnknownRegisterError):
        translate.normalize_register("sarcastic")


def test_translate_request_register_alias_populates_formality():
    payload = translate.TranslateRequest.model_validate(
        {"text": "hi", "target_lang": "french", "register": "informal"}
    )
    assert payload.formality == "informal"


# ===========================================================================
# Chunking at paragraph boundaries
# ===========================================================================


def test_split_paragraphs_splits_on_blank_lines_and_drops_empties():
    text = "Para one.\n\nPara two.\n\n\n   \n\nPara three.  "
    assert translate.split_paragraphs(text) == ["Para one.", "Para two.", "Para three."]


def test_chunk_for_translation_empty_text_returns_no_chunks():
    assert translate.chunk_for_translation("") == []
    assert translate.chunk_for_translation("   \n\n  ") == []


def test_chunk_for_translation_packs_short_paragraphs_into_one_chunk():
    text = "One.\n\nTwo.\n\nThree."
    assert translate.chunk_for_translation(text, max_chars=100) == [text]


def test_chunk_for_translation_never_splits_a_paragraph_that_fits():
    text = "Paragraph one is short.\n\nParagraph two is also reasonably short."
    chunks = translate.chunk_for_translation(text, max_chars=40)
    assert len(chunks) == 2
    assert chunks[0] == "Paragraph one is short."
    assert chunks[1] == "Paragraph two is also reasonably short."


def test_chunk_for_translation_splits_when_budget_exceeded():
    text = "A" * 40 + "\n\n" + "B" * 40 + "\n\n" + "C" * 40
    assert translate.chunk_for_translation(text, max_chars=50) == (
        ["A" * 40, "B" * 40, "C" * 40]
    )


def test_chunk_for_translation_splits_an_oversized_paragraph_by_sentence():
    paragraph = "This is one sentence. " * 20  # ~460 chars, no blank lines at all
    chunks = translate.chunk_for_translation(paragraph, max_chars=100)
    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)
    assert "".join(chunks).count("This is one sentence.") == 20


def test_chunk_for_translation_hard_wraps_a_giant_unbroken_word():
    chunks = translate.chunk_for_translation("x" * 250, max_chars=100)
    assert chunks == ["x" * 100, "x" * 100, "x" * 50]


def test_chunk_for_translation_reassembles_losslessly_for_a_5000_word_input():
    # Done-when: "a 5k-word input completes via chunking."
    paragraphs = [
        f"This is sentence number {i} in a very long translation test document."
        for i in range(1, 501)
    ]
    text = "\n\n".join(paragraphs)
    assert len(text.split()) >= 5000
    chunks = translate.chunk_for_translation(text)
    assert len(chunks) > 1  # genuinely chunked, not a single blob
    assert all(len(c) <= config.TRANSLATE_CHUNK_MAX_TOKENS * config.KB_CHARS_PER_TOKEN
               for c in chunks)
    # Lossless reassembly: rejoining the chunks recovers the exact input.
    assert "\n\n".join(chunks) == text


# ===========================================================================
# Prompt building
# ===========================================================================


def test_build_system_prompt_names_source_and_target_language():
    system = translate.build_system_prompt(
        translate.LANGUAGES["english"], translate.LANGUAGES["german"], None
    )
    assert "from English" in system
    assert "into German" in system


def test_build_system_prompt_handles_auto_source():
    system = translate.build_system_prompt(None, translate.LANGUAGES["german"], None)
    assert "auto-detecting the source language" in system
    assert "into German" in system


def test_build_system_prompt_includes_register_clause_only_when_given():
    target = translate.LANGUAGES["french"]
    formal = translate.build_system_prompt(None, target, "formal")
    informal = translate.build_system_prompt(None, target, "informal")
    neutral = translate.build_system_prompt(None, target, None)
    assert "formal" in formal.lower() and "informal" not in formal.lower()
    assert "informal" in informal.lower()
    assert "formal" not in neutral.lower() and "informal" not in neutral.lower()


def test_build_system_prompt_forbids_commentary():
    system = translate.build_system_prompt(None, translate.LANGUAGES["spanish"], None)
    assert "output only the translated text" in system.lower()


def test_max_output_tokens_scales_with_chunk_size_and_is_clamped():
    assert translate._max_output_tokens("hi") == config.TRANSLATE_MIN_OUTPUT_TOKENS
    huge = "word " * 5000
    assert translate._max_output_tokens(huge) == config.TRANSLATE_MAX_OUTPUT_TOKENS


def test_clean_output_strips_one_layer_of_wrapping_quotes():
    assert translate._clean_output('"Bonjour le monde."') == "Bonjour le monde."
    assert translate._clean_output("'Bonjour.'") == "Bonjour."
    assert translate._clean_output("  Bonjour.  ") == "Bonjour."
    assert translate._clean_output("No quotes here.") == "No quotes here."
    # A quote character that is not a matching wrapping PAIR is left alone.
    assert translate._clean_output('Say "hello" to them') == 'Say "hello" to them'


def test_build_chunk_messages_ungrounded_is_a_plain_two_message_prompt():
    grounding = kb_client.GroundingResult(grounded=False)
    messages = translate._build_chunk_messages(
        "Bonjour.", system="SYSTEM", grounding=grounding
    )
    assert messages == [
        {"role": "system", "content": "SYSTEM"},
        {"role": "user", "content": "Bonjour."},
    ]


# ===========================================================================
# The translate() pipeline (mock VLM, isolated empty KB)
# ===========================================================================


def test_translate_single_short_chunk_calls_the_vlm_once(kb_env):
    mock = _mock_client()
    result = run(translate.translate(
        "Hello world.", source_lang="english", target_lang="german", client=mock,
    ))
    assert result.chunk_count == 1
    assert len(mock.calls) == 1
    assert result.source_lang == "english"
    assert result.target_lang == "german"
    assert result.translated_text
    assert result.sources == []
    assert result.source_payload == []


def test_translate_auto_source_is_reported_back_as_auto(kb_env):
    result = run(translate.translate(
        "Hello.", target_lang="japanese", client=_mock_client(),
    ))
    assert result.source_lang == "auto"
    assert result.target_lang == "japanese"


def test_translate_rejects_unknown_target_language(kb_env):
    with pytest.raises(translate.UnknownLanguageError):
        run(translate.translate("hi", target_lang="klingon", client=_mock_client()))


def test_translate_rejects_unknown_register(kb_env):
    with pytest.raises(translate.UnknownRegisterError):
        run(translate.translate(
            "hi", target_lang="english", register="sarcastic", client=_mock_client(),
        ))


def test_translate_empty_text_short_circuits_with_no_vlm_call(kb_env):
    mock = _mock_client()
    result = run(translate.translate("   ", target_lang="german", client=mock))
    assert result.chunk_count == 0
    assert result.translated_text == ""
    assert mock.calls == []


def test_translate_calls_the_vlm_once_per_chunk_in_order_and_reassembles(kb_env, monkeypatch):
    # A tiny chunk budget forces each one-line "paragraph" into its own chunk.
    monkeypatch.setattr(config, "TRANSLATE_CHUNK_MAX_TOKENS", 2)  # ~8 chars/chunk
    text = "\n\n".join(f"MARK-{i}" for i in range(1, 6))
    mock = _mock_client()
    result = run(translate.translate(text, target_lang="german", client=mock))
    assert result.chunk_count == 5
    assert len(mock.calls) == 5
    positions = [result.translated_text.index(f"MARK-{i}") for i in range(1, 6)]
    assert positions == sorted(positions)  # reassembled IN ORDER


def test_translate_invokes_on_chunk_done_after_every_chunk(kb_env, monkeypatch):
    monkeypatch.setattr(config, "TRANSLATE_CHUNK_MAX_TOKENS", 2)
    text = "\n\n".join(f"MARK-{i}" for i in range(1, 4))
    progress: list[tuple[int, int]] = []
    run(translate.translate(
        text, target_lang="german", client=_mock_client(),
        on_chunk_done=lambda done, total: progress.append((done, total)),
    ))
    assert progress == [(1, 3), (2, 3), (3, 3)]


def test_translate_5000_word_input_completes_via_chunking(kb_env):
    # Done-when: "a 5k-word input completes via chunking" -- the full
    # pipeline (not just chunk_for_translation in isolation).
    paragraphs = [
        f"This is sentence number {i} in a very long translation test document."
        for i in range(1, 501)
    ]
    text = "\n\n".join(paragraphs)
    assert len(text.split()) >= 5000
    mock = _mock_client()
    result = run(translate.translate(
        text, source_lang="english", target_lang="german", client=mock,
    ))
    assert result.chunk_count > 1
    assert len(mock.calls) == result.chunk_count
    assert result.translated_text


# ===========================================================================
# KB grounding for terminology (glossary-in-KB steers translation)
# ===========================================================================


def test_glossary_document_in_kb_steers_translation_terminology(kb_env):
    kb_env.add(filename="glossary.txt", content_type="text/plain", data=GLOSSARY_TEXT)
    mock = _mock_client()
    paragraph = (
        "The engineers at Fenwick Prime finished the reactor ahead of "
        "schedule. Fenwick Prime is a proper noun and a special reserved "
        "term throughout this document."
    )
    result = run(translate.translate(
        paragraph, source_lang="english", target_lang="german", client=mock,
    ))
    assert result.source_payload
    assert result.source_payload[0]["name"] == "glossary.txt"
    sent = _flatten_text(mock.calls[-1]["messages"])
    assert "Fenwix Primus" in sent  # the mandated translation reached the prompt
    assert config.KB_GROUNDING_PROMPT_MARKER in sent
    # The reply is visibly grounded (the shared MockVLMClient tag) -- proves
    # the SAME wire convention as chat grounding is in force here too.
    assert "grounded on the Knowledge Base" in result.translated_text


def test_grounded_prompt_uses_translation_wording_not_the_chat_cite_sources_instruction(kb_env):
    kb_env.add(filename="glossary.txt", content_type="text/plain", data=GLOSSARY_TEXT)
    mock = _mock_client()
    run(translate.translate(
        "Fenwick Prime is a proper noun and a special reserved term.",
        target_lang="german", client=mock,
    ))
    sent = _flatten_text(mock.calls[-1]["messages"])
    assert translate._GLOSSARY_INSTRUCTION in sent
    assert kb_client.GROUNDING_INSTRUCTION not in sent
    assert "cite the source" not in sent.lower()


def test_unrelated_text_is_not_steered_by_the_glossary(kb_env):
    kb_env.add(filename="glossary.txt", content_type="text/plain", data=GLOSSARY_TEXT)
    mock = _mock_client()
    result = run(translate.translate(
        "The weather today is sunny with a light breeze from the coast.",
        target_lang="german", client=mock,
    ))
    assert result.source_payload == []
    assert "Fenwix Primus" not in _flatten_text(mock.calls[-1]["messages"])


def test_translate_without_any_kb_content_is_ungrounded(kb_env):
    result = run(translate.translate("Hello there.", target_lang="german", client=_mock_client()))
    assert result.sources == []
    assert result.source_payload == []


def test_translate_grounds_only_the_chunks_that_match_the_glossary(kb_env, monkeypatch):
    kb_env.add(filename="glossary.txt", content_type="text/plain", data=GLOSSARY_TEXT)
    monkeypatch.setattr(config, "TRANSLATE_CHUNK_MAX_TOKENS", 40)  # force 2 separate chunks
    text = (
        "Fenwick Prime is a proper noun and a special reserved term, always "
        "translate Fenwick Prime with care and precision throughout."
        "\n\n"
        "The weather today is sunny with a light breeze from the coast."
    )
    mock = _mock_client()
    result = run(translate.translate(text, target_lang="german", client=mock))
    assert result.chunk_count == 2
    assert len(mock.calls) == 2
    assert result.source_payload  # at least the Fenwick chunk grounded
    first_call = _flatten_text(mock.calls[0]["messages"])
    second_call = _flatten_text(mock.calls[1]["messages"])
    assert "Fenwix Primus" in first_call
    assert "Fenwix Primus" not in second_call


def test_source_payload_dedupes_the_same_passage_across_chunks(kb_env, monkeypatch):
    kb_env.add(filename="glossary.txt", content_type="text/plain", data=GLOSSARY_TEXT)
    monkeypatch.setattr(config, "TRANSLATE_CHUNK_MAX_TOKENS", 30)
    # Two SEPARATE chunks that both mention the glossary term -- the same
    # glossary chunk should ground both, but the UI chip list is deduped.
    text = (
        "Fenwick Prime finished its reactor ahead of schedule this quarter."
        "\n\n"
        "Fenwick Prime is a proper noun and a special reserved term overall."
    )
    result = run(translate.translate(text, target_lang="german", client=_mock_client()))
    assert result.chunk_count == 2
    names = [s["name"] for s in result.source_payload]
    assert names.count("glossary.txt") <= 1


# ===========================================================================
# Route-level integration: POST /api/text_hub/translate
# ===========================================================================


def test_translate_route_rejects_empty_text_before_loading_anything(translate_env):
    response = client.post(
        "/api/text_hub/translate", json={"text": "   ", "target_lang": "spanish"}
    )
    assert response.status_code == 422
    assert translate_env.manager.status()["loaded_models"] == []


def test_translate_route_missing_target_lang_is_422(translate_env):
    assert client.post("/api/text_hub/translate", json={"text": "hello"}).status_code == 422


def test_translate_route_rejects_unknown_target_language_before_loading(translate_env):
    response = client.post(
        "/api/text_hub/translate", json={"text": "hi", "target_lang": "klingon"}
    )
    assert response.status_code == 422
    assert translate_env.manager.status()["loaded_models"] == []


def test_translate_route_rejects_unknown_source_language(translate_env):
    response = client.post(
        "/api/text_hub/translate",
        json={"text": "hi", "source_lang": "klingon", "target_lang": "english"},
    )
    assert response.status_code == 422


def test_translate_route_rejects_unknown_register(translate_env):
    response = client.post(
        "/api/text_hub/translate",
        json={"text": "hi", "target_lang": "english", "register": "sarcastic"},
    )
    assert response.status_code == 422


def test_translate_route_lazy_loads_the_vlm_and_registers_service_style(translate_env):
    assert translate_env.manager.status()["loaded_models"] == []
    response = client.post(
        "/api/text_hub/translate",
        json={"text": "Good morning, everyone.", "target_lang": "spanish"},
    )
    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {"translated_text", "source_lang", "target_lang", "sources"}
    assert translate_env.manager.status()["loaded_models"] == ["vlm"]
    assert client.get("/api/resources").json()["vram"]["used_gb"] == 6.05
    assert translate_env.policy.snapshot()["text_hub"]["styles"] == ["service"]


def test_translate_route_unloads_immediately_on_leaving_the_product(translate_env):
    # Service-style: leaving the product unloads NOW (unlike the chatbot,
    # which lingers for its ~10-min window) -- backend/idle_policy.py.
    client.post("/api/text_hub/translate", json={"text": "Hello.", "target_lang": "french"})
    assert translate_env.manager.status()["loaded_models"] == ["vlm"]
    assert translate_env.policy.product_left("text_hub") is True
    assert translate_env.manager.status()["loaded_models"] == []


@pytest.mark.parametrize(
    "target", ["english", "spanish", "french", "german", "russian", "chinese", "japanese"]
)
def test_translate_route_all_seven_languages(translate_env, target):
    # Done-when: "all seven languages translate."
    response = client.post(
        "/api/text_hub/translate",
        json={
            "text": "The quick brown fox jumps over the lazy dog.",
            "source_lang": "english",
            "target_lang": target,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["target_lang"] == target
    assert body["source_lang"] == "english"
    assert body["translated_text"]


def test_translate_route_5000_word_input_completes_via_chunking(translate_env):
    # Done-when: "a 5k-word input completes via chunking" -- at the HTTP route.
    paragraphs = [
        f"This is sentence number {i} of a very long translation test document."
        for i in range(1, 501)
    ]
    text = "\n\n".join(paragraphs)
    assert len(text.split()) >= 5000
    response = client.post(
        "/api/text_hub/translate",
        json={"text": text, "source_lang": "english", "target_lang": "german"},
    )
    assert response.status_code == 200
    assert response.json()["translated_text"]
    assert len(translate_env.mock.calls) > 1  # genuinely chunked into several VLM calls


def test_translate_route_round_trip_en_de_en(translate_env):
    # Done-when: "Demonstrate a round-trip EN->DE->EN on a test paragraph."
    # The mock does not perform real translation (Phase 8 defers output
    # quality) -- what's provable here is the PLUMBING: each hop is sent the
    # PRECEDING call's entire output, verbatim, framed by a system prompt
    # naming the correct (reversed, the second time) language direction.
    paragraph = "The old lighthouse keeper watched the storm roll in from the sea."

    to_de = client.post(
        "/api/text_hub/translate",
        json={"text": paragraph, "source_lang": "english", "target_lang": "german"},
    )
    assert to_de.status_code == 200
    de_body = to_de.json()
    assert de_body["source_lang"] == "english" and de_body["target_lang"] == "german"
    de_text = de_body["translated_text"]
    assert de_text
    sent_1 = translate_env.mock.calls[-1]["messages"]
    assert sent_1[0]["content"].startswith("You are a professional, faithful translator.")
    assert "from English" in sent_1[0]["content"] and "into German" in sent_1[0]["content"]
    assert _flatten_text(sent_1).rstrip().endswith(paragraph)

    back_to_en = client.post(
        "/api/text_hub/translate",
        json={"text": de_text, "source_lang": "german", "target_lang": "english"},
    )
    assert back_to_en.status_code == 200
    en_body = back_to_en.json()
    assert en_body["source_lang"] == "german" and en_body["target_lang"] == "english"
    assert en_body["translated_text"]
    sent_2 = translate_env.mock.calls[-1]["messages"]
    assert "from German" in sent_2[0]["content"] and "into English" in sent_2[0]["content"]
    assert _flatten_text(sent_2).rstrip().endswith(de_text)


def test_translate_route_glossary_in_kb_steers_terminology(translate_env):
    # Done-when: "glossary-in-KB visibly steers terminology" -- at the route.
    translate_env.kb.add(
        filename="glossary.txt", content_type="text/plain", data=GLOSSARY_TEXT
    )
    response = client.post(
        "/api/text_hub/translate",
        json={
            "text": (
                "The engineers at Fenwick Prime finished the reactor ahead "
                "of schedule. Fenwick Prime is a proper noun and a special "
                "reserved term throughout this document."
            ),
            "source_lang": "english",
            "target_lang": "german",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["sources"] and body["sources"][0]["name"] == "glossary.txt"
    sent = _flatten_text(translate_env.mock.calls[-1]["messages"])
    assert "Fenwix Primus" in sent


def test_translate_route_without_glossary_stays_unsteered(translate_env):
    response = client.post(
        "/api/text_hub/translate",
        json={"text": "Fenwick Prime finished the reactor.", "target_lang": "german"},
    )
    assert response.status_code == 200
    assert response.json()["sources"] == []
