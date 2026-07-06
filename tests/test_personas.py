"""Tests for the Text Hub chatbot personas (Task 1.2).

Covers `backend/products/text_hub/personas.py`: the fourteen persona
system prompts named in `01_PROJECT_DESIGN.md` §3.2 "Chatbot" plus the
general default, their consistent shape, and the lookup/normalization
helpers the chat handler relies on. Pure data + pure functions -- no app,
no model, no I/O.
"""

from __future__ import annotations

import pytest

from backend.products.text_hub import personas

# The exact fourteen personas the design doc names, in order.
EXPECTED_IDS = [
    "software_engineer",
    "architectural_consultant",
    "history",
    "cooking",
    "movie",
    "politics",
    "sports",
    "finance",
    "economy",
    "health",
    "mathgpt",
    "virtual_ceo_assistant",
    "idea_generator",
    "hr_expert",
]


# ---------------------------------------------------------------------------
# The roster: all fourteen + general, in the right order.
# ---------------------------------------------------------------------------


def test_exactly_fourteen_selectable_personas_in_design_doc_order():
    ids = [p.id for p in personas.list_personas()]
    assert ids == EXPECTED_IDS
    assert len(ids) == 14


def test_general_is_the_default_and_not_a_selectable_chip():
    # General exists and is reachable, but is NOT one of the fourteen chips
    # (none selected == general).
    assert personas.GENERAL.id == personas.GENERAL_ID == "general"
    assert "general" not in {p.id for p in personas.list_personas()}
    # ALL_PERSONAS carries general + the fourteen for lookups.
    assert set(personas.ALL_PERSONAS) == {"general", *EXPECTED_IDS}
    assert len(personas.ALL_PERSONAS) == 15


def test_persona_ids_are_stable_snake_case_slugs():
    for persona in [personas.GENERAL, *personas.list_personas()]:
        assert persona.id == persona.id.lower()
        assert " " not in persona.id
        assert persona.id.replace("_", "").isalnum()


# ---------------------------------------------------------------------------
# Every prompt: genuinely useful, consistent shape, 5-10 lines.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "persona", [personas.GENERAL, *personas.list_personas()], ids=lambda p: p.id
)
def test_every_persona_has_label_description_and_prompt(persona):
    assert persona.label and persona.label.strip()
    assert persona.description and persona.description.strip()
    assert persona.system_prompt and persona.system_prompt.strip()


@pytest.mark.parametrize(
    "persona", [personas.GENERAL, *personas.list_personas()], ids=lambda p: p.id
)
def test_every_prompt_follows_the_consistent_shape(persona):
    prompt = persona.system_prompt
    lines = prompt.split("\n")
    # 5-10 lines "with a consistent format" (the shared skeleton is
    # role line -> Focus -> "When you help:" -> bullets -> style/limits;
    # allow a little slack for the bulleted middle).
    assert 5 <= len(lines) <= 12, f"{persona.id}: {len(lines)} lines"
    # Consistent opener + a focus/help scaffold shared by all.
    assert prompt.startswith("You are "), persona.id
    assert "Focus" in prompt, persona.id
    assert "When you help:" in prompt, persona.id
    # At least three concrete behaviour bullets.
    assert prompt.count("\n  - ") >= 3, persona.id


@pytest.mark.parametrize(
    "persona", [personas.GENERAL, *personas.list_personas()], ids=lambda p: p.id
)
def test_every_prompt_is_ascii_and_reasonably_sized(persona):
    # ASCII keeps the prompts portable and free of stray glyphs.
    assert persona.system_prompt.isascii(), persona.id
    assert 200 <= len(persona.system_prompt) <= 1200, persona.id


def test_sensitive_personas_carry_a_responsible_caveat():
    # Finance / health / HR are written to be useful AND to stay in their
    # lane (not advice / see a professional) -- part of "genuinely useful".
    assert "not" in personas.PERSONAS["finance"].system_prompt.lower()
    assert "advice" in personas.PERSONAS["finance"].system_prompt.lower()
    health = personas.PERSONAS["health"].system_prompt.lower()
    assert "diagnos" in health and "professional" in health
    assert "legal advice" in personas.PERSONAS["hr_expert"].system_prompt.lower()


def test_prompts_are_domain_specific_not_boilerplate():
    # A couple of spot-checks that each prompt actually reflects its domain.
    assert "code" in personas.PERSONAS["software_engineer"].system_prompt.lower()
    assert "recipe" in personas.PERSONAS["cooking"].system_prompt.lower()
    assert "step by step" in personas.PERSONAS["mathgpt"].system_prompt.lower()
    assert "spoiler" in personas.PERSONAS["movie"].system_prompt.lower()


# ---------------------------------------------------------------------------
# Lookup + normalization helpers (what the chat routes call).
# ---------------------------------------------------------------------------


def test_normalize_maps_general_aliases_to_none():
    for value in (None, "", "  ", "general", "General", "GENERAL", "none", "default"):
        assert personas.normalize_persona(value) is None


def test_normalize_accepts_valid_ids_case_and_space_insensitively():
    assert personas.normalize_persona("mathgpt") == "mathgpt"
    assert personas.normalize_persona("  MathGPT  ") == "mathgpt"
    assert personas.normalize_persona("HR_Expert") == "hr_expert"


def test_normalize_rejects_unknown_personas():
    with pytest.raises(personas.UnknownPersonaError):
        personas.normalize_persona("wizard")
    with pytest.raises(personas.UnknownPersonaError):
        personas.normalize_persona("softwareengineer")  # missing underscore


def test_get_persona_and_system_prompt_default_to_general():
    assert personas.get_persona(None) is personas.GENERAL
    assert personas.get_persona("general") is personas.GENERAL
    assert personas.system_prompt_for(None) == personas.GENERAL.system_prompt
    assert personas.get_persona("history").id == "history"
    assert personas.system_prompt_for("history") == personas.PERSONAS["history"].system_prompt


def test_get_persona_raises_on_unknown():
    with pytest.raises(personas.UnknownPersonaError):
        personas.get_persona("wizard")
