"""What the user said survives a long chat (KI-182, `backend/chat_memory.py`).

The stand-in chat model below writes the summaries the real one wrote on the card
(DV-016): the assistant's own advice, and nothing of what the user said."""

from __future__ import annotations

import asyncio

import pytest

from backend import chat_memory, config
from backend.session import ChatTurn, SessionStore, estimate_tokens, maybe_roll_summary

TRIP = [
    "Hi. I'm planning a trip. My sister Odalys lives in Tromsø and I fly there on 14 March with exactly 3 suitcases.",
    "The hotel is called the Grey Heron and the booking number is 58217.",
    "My budget for the whole trip is 1,850 euros.",
]
SMALL_TALK = [
    "What should I wear in the north? Answer in two sentences.", "Name one dish, in one sentence.",
    "How do the northern lights work?", "Is a sledge ride worth it?", "Tell me a joke.", "And another one?",
]
FACTS = ["Odalys", "Tromsø", "14 March", "3 suitcases", "Grey Heron", "58217", "1,850 euros"]
ADVICE = "Dress in layers with a waterproof jacket. Try reindeer stew. Check forecasts for the northern lights."


class ForgetfulModel:
    def __init__(self, reply=ADVICE):
        self.reply, self.prompts = reply, []

    async def chat(self, messages, *, max_tokens=0, temperature=0.0, max_images=None):
        self.prompts.append("\n".join(m["content"] for m in messages))
        return self.reply


def _chat(store, messages, model, answer="Good question! " + "Here is some long advice. " * 40):
    for message in messages:
        store.add_turn("text_hub", "user", message)
        store.add_turn("text_hub", "assistant", answer)
        asyncio.run(maybe_roll_summary("text_hub", store=store, client=model))


def _earlier(store) -> str:
    """What the next message is sent with, besides the last turns."""
    return "\n".join(m["content"] for m in store.build_chat_messages("text_hub") if m["role"] == "system")


@pytest.fixture()
def new_store(tmp_path):
    return lambda **limits: SessionStore(tmp_root=tmp_path / "tmp", **limits)


@pytest.mark.parametrize("max_turns", [6, 16], ids=["six_turns", "the_default"])
def test_the_users_facts_survive_every_summary(new_store, max_turns):
    store, model = new_store(max_turns=max_turns), ForgetfulModel()
    _chat(store, TRIP + SMALL_TALK * 5, model)
    assert len(model.prompts) > 3  # each summary replaced the one before it
    earlier = _earlier(store)
    assert [fact for fact in FACTS if fact not in earlier] == []
    assert ADVICE in earlier


def test_questions_and_orders_are_not_kept(new_store):
    store = new_store(max_turns=6)
    _chat(store, TRIP + SMALL_TALK * 2, ForgetfulModel())
    lines = chat_memory.lines(store.get_or_create("text_hub").user_facts)
    assert lines == [
        "- I'm planning a trip. My sister Odalys lives in Tromsø and I fly there on 14 March with exactly 3 suitcases.",
        "- The hotel is called the Grey Heron and the booking number is 58217.",
        "- My budget for the whole trip is 1,850 euros.",
    ]


def _remember(*messages, **kwargs):
    """`messages`: the user's, or (the assistant's message before it, the user's)."""
    turns = []
    for message in messages:
        before, said = message if isinstance(message, tuple) else ("Fine.", message)
        turns += [ChatTurn("assistant", before), ChatTurn("user", said)]
    return chat_memory.remember([], turns, **kwargs)


@pytest.mark.parametrize("message", [
    "Ich heiße Jörg und vertrage keine Nüsse.", "J'ai deux enfants.", "Soy vegetariana.", "Sono allergica al latte.",
    "Tenho um gato.", "У меня двое детей.", "我叫王小明。", "私はベジタリアンです。", "저는 채식주의자입니다.",
    "The wedding is in June.",
])
def test_statements_are_kept_in_every_language(message):
    kept, _ = _remember(message)
    assert chat_memory.lines(kept) == [f"- {message}"]


@pytest.mark.parametrize("message", ["Hi.", "Thank you!", "Why?", "这是什么？", "Write a short poem about the sea."])
def test_small_talk_is_not_kept(message):
    assert _remember(message) == ([], [])


def test_a_short_answer_keeps_its_question():
    kept, _ = _remember(("There are two ways. Would you rather take the train or the ferry?", "The second one."))
    assert chat_memory.lines(kept) == [
        "- (Asked: Would you rather take the train or the ferry?) The second one."]


def test_a_correction_comes_after_what_it_corrects():
    kept, _ = _remember("I take 3 suitcases.", "I was wrong, I take 4 suitcases.", "I take 3 suitcases.")
    assert chat_memory.lines(kept) == ["- I was wrong, I take 4 suitcases.", "- I take 3 suitcases."]
    assert "the later one is right" in chat_memory.render(kept)


def test_the_list_stays_within_its_budget_and_the_rest_goes_to_the_model(new_store):
    store, model = new_store(max_turns=6), ForgetfulModel()
    chatter = [f"The weather was rather pleasant in the garden, said neighbour number {n}." for n in range(200)]
    _chat(store, TRIP + chatter, model, answer="I see.")
    facts = store.get_or_create("text_hub").user_facts
    assert estimate_tokens(chat_memory.render(facts)) <= config.SESSION_USER_FACTS_MAX_TOKENS + 60  # the heading
    assert [fact for fact in FACTS if fact not in _earlier(store)] == []  # what says most stays
    assert any("The user also said earlier" in prompt for prompt in model.prompts)


def test_a_pasted_text_does_not_push_the_users_facts_out():
    article = " ".join(f"In {1900 + n} the city of Bergen built {n} new bridges for Norway." for n in range(150))
    kept, _ = _remember(*TRIP, "Please summarise this text for me. " + article)
    text = chat_memory.render(kept)
    assert [fact for fact in FACTS if fact not in text] == []
    assert len(text) < config.SESSION_USER_FACTS_MAX_TOKENS * config.SESSION_CHARS_PER_TOKEN


def test_the_summary_prompt_is_not_filled_by_long_texts(new_store):
    store, model = new_store(max_turns=6), ForgetfulModel()
    _chat(store, ["word " * 20_000] + TRIP, model, answer="advice " * 5_000)
    assert max(estimate_tokens(prompt) for prompt in model.prompts) < 6_000


def test_an_empty_summary_changes_nothing(new_store):
    store = new_store(max_turns=6)
    _chat(store, TRIP, ForgetfulModel())
    store.get_or_create("text_hub").summary = "They talked about the trip."
    before = len(store.get_turns("text_hub"))
    _chat(store, ["One more thing."], ForgetfulModel(reply="  "))
    assert store.get_summary("text_hub") == "They talked about the trip."
    assert len(store.get_turns("text_hub")) == before + 2


@pytest.mark.parametrize("end", ["clear_chat", "wipe"])
def test_the_facts_go_with_the_chat(new_store, end):
    store = new_store(max_turns=6)
    _chat(store, TRIP + SMALL_TALK, ForgetfulModel())
    assert "Odalys" in _earlier(store)
    getattr(store, end)("text_hub")
    store.add_turn("text_hub", "user", "hello")
    assert _earlier(store) == ""
