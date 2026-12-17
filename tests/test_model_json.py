"""Reading a model's JSON with small slips in it (KI-245, `backend/model_json.py`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend import model_json, vlm
from backend.model_json import NoJsonError, read_object

BROKEN = json.loads((Path(__file__).parent / "data" / "broken_model_answers.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("reply, data", [
    ('{"a": 1}', {"a": 1}),
    ('Here you are:\n```json\n{"a": {"b": [1, 2]}}\n```\nEnjoy!', {"a": {"b": [1, 2]}}),
    ('{"a": "two\nlines"}', {"a": "two\nlines"}),
    # a comma missing: before a key, between objects, texts and numbers
    ('{"a": "x"\n "b": 2}', {"a": "x", "b": 2}),
    ('{"a": [{"b": 1} {"b": 2}], "c": ["x" "y"] "d": true}', {"a": [{"b": 1}, {"b": 2}], "c": ["x", "y"], "d": True}),
    # one too many
    ('{"a": [1, 2,], "b": 3,}', {"a": [1, 2], "b": 3}), ('{"a": [1,, 2]}', {"a": [1, 2]}),
    # brackets: open at the end, also in a fence; closed in the wrong order; one too many
    ('{"a": {"b": [1, 2', {"a": {"b": [1, 2]}}), ('```json\n{"a": ["x"], "b": {"c": 1}\n```', {"a": ["x"], "b": {"c": 1}}),
    ('{"a": [{"b": 1], "c": 2}', {"a": [{"b": 1}], "c": 2}), ('{"a": 1]}', {"a": 1}),
    ('{"a": 1} }', {"a": 1}), ('{"a": 1}} and {"b": 2}', {"a": 1}),
    # copied from an example
    ('{"a": {...}, "b": [...], "c": ["x", ...], "d": 1}', {"a": {}, "b": [], "c": ["x"], "d": 1}),
    ('{"a": {…}, ...}', {"a": {}}), ('{"a": "...", "b": {...}}', {"a": "...", "b": {}}),
    # what a text holds is never touched
    ('{"a": "x, {...} \\"y\\" ]" "b": None}', {"a": 'x, {...} "y" ]', "b": None}),
])
def test_small_slips_are_mended(reply, data):
    assert read_object(reply) == data


@pytest.mark.parametrize("reply", [
    "", "no json here", "[1, 2]", '{"a": "a text without an end', '{"a": red}', '{"a": "he said "hi" to me"}',
    '{"a": }', '{"a" "b"}', '{"a":', "{'a': 1}", None,
])
def test_what_would_be_a_guess_stays_an_error(reply):
    with pytest.raises(NoJsonError):
        read_object(reply)


def test_half_an_answer_is_not_passed_off_as_a_whole_one():
    cut = '{"units": [{"title": "One"}'
    assert read_object(vlm.Reply(cut, "stop")) == {"units": [{"title": "One"}]}
    with pytest.raises(NoJsonError, match="stops before its end"):
        read_object(vlm.Reply(cut, "length"))
    assert read_object(vlm.Reply('{"a": 1} and then', "length")) == {"a": 1}  # whole all the same


@pytest.mark.parametrize("reply, data", [
    ('{"now": ["Ella and Lila": "in the hut", "The map": "lost"], "b": 1}',
     {"now": [{"Ella and Lila": "in the hut"}, {"The map": "lost"}], "b": 1}),
    ('{"now": ["Ella: at home", "Lila" : "in the hut"]}', {"now": ["Ella: at home", {"Lila": "in the hut"}]}),
    ('{"now": ["Ella": {"where": "hut"}, "Lila": ["tired", "wet"] "Tom"]}',
     {"now": [{"Ella": {"where": "hut"}}, {"Lila": ["tired", "wet"]}, "Tom"]}),
    ('{"now": ["Ella": "in the hut"', {"now": [{"Ella": "in the hut"}]}),
])
def test_a_list_written_like_an_object_is_read_where_it_is_asked_for(reply, data):
    """KI-250: 34 of 38 unreadable notes on a chapter of a novel."""
    assert read_object(reply, names_in_lists=True) == data
    with pytest.raises(NoJsonError):  # everywhere else it stays an error
        read_object(reply)


@pytest.mark.parametrize("reply", [
    '{"a": ["x": ]}', '{"a": [: "x"]}', '{"a": ["x": "y": "z"]}', '{"a": [1: "x"]}', '{"a": ["x": y]}', '{"a": "b": "c"}',
])
def test_a_name_without_its_value_stays_an_error(reply):
    with pytest.raises(NoJsonError):
        read_object(reply, names_in_lists=True)


def test_the_error_shows_the_place():
    with pytest.raises(NoJsonError) as error:
        read_object('{"a": "fine", "b": "he said "go" to me"}')
    assert 'he said "go" to me' in error.value.near and len(error.value.near) <= 90


@pytest.mark.parametrize("name", [n for n in BROKEN if n != "_about"])
def test_the_real_models_answers_can_be_read(name):
    data = read_object(BROKEN[name])
    assert {"palette", "logo_ideas", "voice"} <= set(data) or {"summary", "suggestions", "tips"} <= set(data)


def test_what_parses_is_read_as_it_is(monkeypatch):
    monkeypatch.setattr(model_json, "_mend", lambda text: pytest.fail("nothing to mend"))
    assert read_object('{"a": {"b": "…"}}') == {"a": {"b": "…"}}
