"""The words a try-on says about the garment (KI-248, `garment_words.py`)."""

from __future__ import annotations

import io

import pytest
from PIL import Image

from backend import config, vlm
from backend.products.image_studio import garment_words
from backend.products.image_studio.virtual_staging import describe


@pytest.fixture(autouse=True)
def _forget():
    describe.clear_cache()
    yield
    describe.clear_cache()


class Reader:
    """Answers like the photo reader."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.asked = []

    async def chat(self, messages, **_kwargs):
        self.asked.append(messages)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture()
def reader(monkeypatch):
    def use(*replies):
        fake = Reader(*replies)
        monkeypatch.setitem(config.COMPONENT_MODE, "vlm", "real")
        monkeypatch.setattr(vlm, "get_client", lambda: fake)
        return fake

    return use


def _picture(tmp_path, colour="red"):
    path = tmp_path / f"{colour}.png"
    Image.new("RGB", (60, 80), colour).save(path)
    return path


@pytest.mark.parametrize("reply, words", [
    ('{"garment": "red cotton shirt with a V-neck, long sleeves and thin white stripes"}',
     "red cotton shirt with a V-neck, long sleeves and thin white stripes"),
    ('```json\n{"garment": "A navy wool jumper."}\n```', "navy wool jumper"),
    ('{"garment": "beige wool trousers, high waist, no pattern, without pockets"}', "beige wool trousers, high waist"),
    ("The image shows a camel coat with a belt.", "camel coat with a belt"),
    ("This is a red striped top", "red striped top"),
    # Nothing that could be used:
    ('{"garment": "none"}', ""), ('{"garment": "not visible"}', ""), ('{"garment": ["red"]}', ""),
    ('{"garment": "shirt"}', ""), ('{"garment": "<ten to twenty-five words: the colour first>"}', ""),
    ("I'm sorry, I can't see a garment in this picture.", ""), ('{"garment": "red cot', ""), ("", ""),
    ("word " * 200, ""),
])
def test_the_garment_in_the_readers_answer(reply, words):
    assert garment_words.from_answer(reply) == words


def test_one_picture_is_read_once_for_each_kind_of_garment(tmp_path, reader):
    fake = reader('{"garment": "red cotton shirt"}', '{"garment": "red linen trousers"}')
    path = _picture(tmp_path)
    assert garment_words.known(path, "upper") is None
    assert garment_words.read(path, "upper") == garment_words.read(path, "upper") == "red cotton shirt"
    assert garment_words.known(path, "upper") == "red cotton shirt"
    assert garment_words.known(path, "lower") is None
    assert garment_words.read(path, "lower") == "red linen trousers"
    assert len(fake.asked) == 2
    question = str(fake.asked[0])
    assert "shirt" in question and "{part}" not in question and "trousers" in str(fake.asked[1])


def test_an_answer_that_cannot_be_used_is_asked_again_next_time(tmp_path, reader):
    fake = reader("Sorry, I cannot help with that.", '{"garment": "blue denim jacket"}')
    path = _picture(tmp_path, "blue")
    assert garment_words.read(path, "upper") == ""
    assert garment_words.read(path, "upper") == "blue denim jacket"
    assert len(fake.asked) == 2


def test_the_words_go_when_the_session_does(tmp_path, reader):
    reader('{"garment": "red cotton shirt"}')
    path = _picture(tmp_path)
    garment_words.read(path, "upper")
    from backend import session

    session.get_store().wipe("image_studio")
    assert garment_words.known(path, "upper") is None


def test_the_stand_in_names_the_colour_but_never_for_the_real_picture_engine(tmp_path, monkeypatch):
    path = _picture(tmp_path)
    assert garment_words.read(path, "upper") == "red upper-body garment"
    describe.clear_cache()
    monkeypatch.setitem(config.COMPONENT_MODE, "comfy", "real")
    assert garment_words.read(path, "upper") == ""


def test_a_jpeg_is_read_too(tmp_path, reader):
    reader('{"garment": "green silk scarf top"}')
    path = tmp_path / "g.jpg"
    buffer = io.BytesIO()
    Image.new("RGB", (60, 80), "green").save(buffer, "JPEG")
    path.write_bytes(buffer.getvalue())
    assert garment_words.read(path, "upper") == "green silk scarf top"
