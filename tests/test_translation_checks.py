"""A translation is checked before it is shown (KI-185) and long ones run as a job with
progress (KI-190). The bad answers below are what the real model gave on machine 3."""

import asyncio
import json
import threading

import pytest

from backend import config, job_context, model_manager, session, vlm
from backend.products.text_hub import jobs, text_checks, translate
from tests.test_translate import client, translate_env  # noqa: F401 -- the route's fixture

LETTER = ("Dear Ms Hansen,\n\nThank you for your letter of 3 October. The roof of the old boathouse was repaired last "
          "week, at a cost of 2,450 euros. Unfortunately it began to rain before the last tiles were laid, so the "
          "north wall is still damp.\n\nYours sincerely,\nThe boathouse committee")
LETTER_IN_CHINESE = ("亲爱的汉森女士，\n\n感谢您10月3日的来信。上周屋顶的旧船屋进行了修复，费用为2,450欧元。不幸的是，在最后铺设的瓷砖之前就开始下雨，"
                     "所以北墙仍然潮湿。\n\n此致，\n船屋委员会")
LETTER_IN_JAPANESE = ("ハンセン様、\n\n10月3日のお手紙をありがとうございます。古いボートハウスの屋根は先週、2,450ユーロの費用で修理されました。"
                      "残念ながら、最後の瓦が敷かれる前に雨が降り始めたため、北側の壁はまだ湿っています。\n\n敬具\nボートハウス委員会")
STUCK = "「ああ！」アリスは自分に言った。「この" + "ような落ちる" * 60
STUCK_ON_PARAGRAPHS = "彼女はマウスを見つめた。\n\n" + "「猫が嫌いだとは！」猫は尾の先まで震えていた。「猫が嫌いだとは！」\n\n" * 30
GERMAN = "Das ist der Absatz mit dem alten Haus, und er ist nicht sehr lang, aber er steht auf Deutsch da."
ENGLISH = "This is the paragraph with the old house, and it is not very long, but it is written in English."
VERSE = "Twinkle, twinkle, little bat! How I wonder what you're at!"
SHORT_LINES = ["It was the end of it.", "And she was not there.", "The door of the house was open."]
PLAIN = "This is the paragraph with the old house, and it is not very long, but it is all there."  # without a name

JA, ZH, DE, EN = (translate.LANGUAGES[c] for c in ("japanese", "chinese", "german", "english"))


def _german(paragraphs):
    return [f"{GERMAN} Nummer {i}." for i in range(paragraphs)]


# --- what the checks see ------------------------------------------------------------------


@pytest.mark.parametrize("text, language", [
    (LETTER, "english"), (LETTER_IN_CHINESE, "chinese"), (LETTER_IN_JAPANESE, "japanese"), (GERMAN, "german"),
    ("El viejo guardián del faro miraba la tormenta que se acercaba desde el mar.", "spanish"),
    ("Le vieux gardien du phare regardait la tempête qui s'approchait de la mer.", "french"),
    ("Старый смотритель маяка смотрел на бурю, идущую с моря.", "russian"),
    ("'Dann solltest du sagen, was du meinst,' fuhr der Märzhase fort.", "german"),  # KI-238: this was French
    ("Ich habe dir doch gesagt, dass wir dich mit ihr gesehen haben.", "german"),
    ("早上好，你好吗？", "chinese"), ("おはよう", "japanese"),
    ("東京大学", None), ("Guten Morgen", None), ("https://example.com/a/b/c?d=1", None), ("", None), ("3.14 + 2 = 5.14", None),
])
def test_the_language_of_a_text(text, language):
    assert text_checks.language_of(text) == language


@pytest.mark.parametrize("text, stuck", [
    (STUCK, True), (STUCK_ON_PARAGRAPHS, True), ("the same sentence again, with a comma in it and then some more words, " * 5, True),
    (LETTER, False), ("-" * 80, False), ("* * * * * * * * * * * *", False), ("No, no, no, no! he said.", False),
])
def test_a_text_that_says_the_same_over_and_over(text, stuck):
    assert text_checks.is_stuck(text) is stuck
    assert text_checks.is_stuck(text_checks.unstick(text)) is False
    if not stuck:
        assert text_checks.unstick(text) == text


@pytest.mark.parametrize("chunk, translated, target, cut_off, says", [
    (LETTER, LETTER_IN_JAPANESE, JA, False, ""),
    (LETTER, LETTER_IN_CHINESE, ZH, False, ""),
    (LETTER, LETTER_IN_CHINESE, JA, False, "came back in Chinese"),
    (LETTER, LETTER, DE, False, "was left in English"),
    (f"{ENGLISH}\n\n{ENGLISH}", f"{GERMAN}\n\n{ENGLISH}", DE, False, "was left in English"),
    (LETTER, STUCK, JA, False, "repeats a phrase over and over"),
    (LETTER, STUCK_ON_PARAGRAPHS, JA, False, "repeats a phrase over and over"),
    (LETTER, LETTER_IN_JAPANESE[:30], JA, False, "is much shorter than the original"),
    (LETTER, LETTER_IN_JAPANESE, JA, True, "stops before its end"),
    (LETTER, "  ", JA, False, "came back empty"),
    # Left as it is on purpose: a quotation in a third language, and a name.
    (f"{ENGLISH}\n\n“El viejo guardián del faro miraba la tormenta desde el mar.”",
     f"{GERMAN}\n\n“El viejo guardián del faro miraba la tormenta desde el mar.”", DE, False, ""),
    ("Anna Berg", "Anna Berg", DE, False, ""),
    # KI-238: a verse left in English is no reason to translate a long part again; a paragraph is.
    (f"{LETTER}\n\n{VERSE}", "\n\n".join([*_german(14), VERSE]), DE, False, ""),
    (f"{LETTER}\n\n{ENGLISH}", "\n\n".join([*_german(5), ENGLISH]), DE, False, "was left in English"),
    # Lines that are too short each to tell, and the whole of them in English.
    ("\n\n".join(SHORT_LINES), "\n\n".join(SHORT_LINES), DE, False, "was left in English"),
])
def test_what_is_wrong_with_a_translation(chunk, translated, target, cut_off, says):
    assert translate.what_is_wrong(chunk, translated, source=EN, target=target, cut_off=cut_off) == says


# --- asking again ---------------------------------------------------------------------------


class Model:
    """Answers with `answers(request, call)`; remembers every call."""

    def __init__(self, answers):
        self.answers, self.calls = answers, []

    async def chat(self, messages, *, max_tokens=1024, temperature=0.7, max_images=None, repeat_penalty=None):
        self.calls.append({"system": messages[0]["content"], "user": messages[-1]["content"], "max_tokens": max_tokens,
                           "temperature": temperature, "repeat_penalty": repeat_penalty})
        answer = self.answers(messages[-1]["content"], len(self.calls))
        return answer if isinstance(answer, str) else vlm.Reply(*answer)


def _translate(model, text=LETTER, target="japanese", **kwargs):
    return asyncio.run(translate.translate(text, source_lang=kwargs.pop("source_lang", "english"),
                                           target_lang=target, client=model, **kwargs))


def test_a_good_translation_takes_one_call():
    model = Model(lambda request, call: LETTER_IN_JAPANESE)
    result = _translate(model)
    assert (result.translated_text, result.notes, len(model.calls)) == (LETTER_IN_JAPANESE, [], 1)
    assert "日本語" in model.calls[0]["system"]
    assert model.calls[0]["repeat_penalty"] is None  # the usual settings stay as they were


def test_chinese_for_japanese_is_asked_for_again_in_firmer_words():
    model = Model(lambda request, call: LETTER_IN_CHINESE if call == 1 else LETTER_IN_JAPANESE)
    result = _translate(model)
    assert (result.translated_text, result.notes, len(model.calls)) == (LETTER_IN_JAPANESE, [], 2)
    again = model.calls[1]["user"]
    assert again != model.calls[0]["user"] and again.endswith(LETTER) and "hiragana" in again


def test_a_stuck_model_gets_a_repeat_penalty():
    model = Model(lambda request, call: STUCK if call == 1 else LETTER_IN_JAPANESE)
    assert _translate(model).translated_text == LETTER_IN_JAPANESE
    assert model.calls[1]["repeat_penalty"] > 1


def test_a_cut_off_translation_is_asked_for_with_more_room():
    model = Model(lambda request, call: (LETTER_IN_JAPANESE[:100], "length") if call == 1 else (LETTER_IN_JAPANESE, "stop"))
    assert _translate(model).translated_text == LETTER_IN_JAPANESE
    assert model.calls[1]["max_tokens"] == 2 * model.calls[0]["max_tokens"]


def test_what_fails_twice_is_translated_in_smaller_pieces():
    paragraphs = [f"{ENGLISH} Number {i}." for i in range(1, 7)]

    def answers(request, call):
        asked = [i for i in range(1, 7) if f"Number {i}." in request]
        return "\n\n".join(f"{GERMAN} Nummer {i}." for i in asked) if len(asked) < 4 else request

    model = Model(answers)
    result = _translate(model, "\n\n".join(paragraphs), target="german")
    assert result.translated_text == "\n\n".join(f"{GERMAN} Nummer {i}." for i in range(1, 7))
    assert result.notes == [] and len(model.calls) <= 6


def test_what_stays_wrong_is_told_to_the_user():
    result = _translate(Model(lambda request, call: LETTER_IN_CHINESE))
    assert len(result.notes) == 1
    assert result.notes[0].startswith("This translation came back in Chinese") and "check" in result.notes[0]


def test_the_note_says_which_part(monkeypatch):
    monkeypatch.setattr(config, "TRANSLATE_CHUNK_MAX_TOKENS", 30)
    bad = f"The second part. {ENGLISH}"
    model = Model(lambda request, call: request if "second part" in request or "below" in request else GERMAN)
    result = _translate(model, f"{ENGLISH}\n\n{bad}\n\n{ENGLISH}", target="german")
    assert result.chunk_count == 3
    assert [note[:33] for note in result.notes] == ["Part 2 of 3 was left in English, "]
    assert "“The second part. This is" in result.notes[0]


def test_a_phrase_said_hundreds_of_times_is_shown_once():
    result = _translate(Model(lambda request, call: STUCK))
    assert result.translated_text.count("ような落ちる") < 8 and "repeats a phrase" in result.notes[0]


def test_the_number_of_calls_for_a_bad_part_is_limited():
    model = Model(lambda request, call: LETTER_IN_CHINESE)
    _translate(model, "\n\n".join([LETTER] * 6)[:2700])
    assert len(model.calls) <= 12


def test_the_sandbox_model_is_not_checked():
    mock = vlm.MockVLMClient(token_delay_s=0)
    assert _translate(mock).notes == [] and len(mock.calls) == 1


# --- names ----------------------------------------------------------------------------------

RABBIT = ("Alice saw the White Rabbit run past. Then the Caterpillar spoke to Alice, who was tired of rabbits. "
          "“And what of it?” said the White Rabbit. The house was VERY quiet, and the dog slept.")


def test_names_are_found_by_their_capitals():
    assert translate.find_names([RABBIT, RABBIT.replace("dog", "cat")], "english") == ["Alice", "Caterpillar", "White Rabbit"]
    assert translate.find_names([RABBIT, "Nobody here."], "english") == []  # only those that come back
    haus = "Dann kam der Hase mit Mary Ann in das Haus."
    assert translate.find_names([haus, haus], "german") == ["Mary Ann"]  # every German noun has a capital
    assert translate.find_names(["我們結婚了。", "我們結婚了。"], "chinese") == []


def test_every_part_is_told_the_same_names(monkeypatch):
    monkeypatch.setattr(config, "TRANSLATE_CHUNK_MAX_TOKENS", 60)

    def answers(request, call):
        return "White Rabbit = Weißes Kaninchen\n- Caterpillar = Raupe\nAlice = Alice\nQueen = Königin" if call == 1 else GERMAN * 3

    model = Model(answers)
    result = _translate(model, f"{RABBIT}\n\n{RABBIT}\n\n{ENGLISH * 2}", target="german", source_lang="auto")
    assert result.chunk_count == 3 and len(model.calls) == 4  # one call more for the whole text
    for call in model.calls[1:3]:
        assert "White Rabbit = Weißes Kaninchen" in call["system"] and "Caterpillar = Raupe" in call["system"]
        assert "Queen" not in call["system"]  # not asked for
    assert " = " not in model.calls[3]["system"]  # names it doesn't have


# --- sizes ----------------------------------------------------------------------------------


def test_chinese_is_cut_into_parts_that_leave_room_for_the_translation():
    """2,800 Chinese characters were one part, with room for about half of their English."""
    text = "我们的房子在河边，每天早上都能看到船只经过。" * 200
    parts = translate.chunk_for_translation(text)
    assert max(map(len, parts)) <= config.TRANSLATE_CHUNK_MAX_TOKENS
    assert "".join(parts) == text
    assert all(translate._max_output_tokens(part) >= len(part) for part in parts)
    assert max(map(len, translate.chunk_for_translation(ENGLISH * 200))) > 2000  # English as before


# --- the model's stop reason and the repeat penalty, as sent and received ---------------------


def test_the_reply_says_why_the_model_stopped():
    import httpx

    sent = []

    def server(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "Guten Tag"}, "finish_reason": "length"}]})

    model = vlm.VLMClient("http://127.0.0.1:1", transport=httpx.MockTransport(server))
    message = [vlm.make_text_message("user", "Hello")]
    reply = asyncio.run(model.chat(message))
    assert reply == "Guten Tag" and isinstance(reply, str) and vlm.ran_out_of_room(reply)
    asyncio.run(model.chat(message, repeat_penalty=1.15))
    assert "repeat_penalty" not in sent[0] and sent[1]["repeat_penalty"] == 1.15
    assert not vlm.ran_out_of_room("plain text")


# --- the job (KI-190) -----------------------------------------------------------------------


def _start(**payload):
    return client.post("/api/text_hub/translate/start", json=payload)


def _poll(job_id):
    return client.get(f"/api/text_hub/job/{job_id}").json()


def test_a_long_translation_is_a_job_with_progress(translate_env, monkeypatch):  # noqa: F811
    monkeypatch.setattr(config, "TRANSLATE_CHUNK_MAX_TOKENS", 30)
    go, asked = threading.Semaphore(0), threading.Semaphore(0)

    class Slow(Model):
        async def chat(self, messages, **kwargs):
            asked.release()
            await asyncio.to_thread(go.acquire, timeout=30)
            return await super().chat(messages, **kwargs)

    model = Slow(lambda request, call: LETTER_IN_CHINESE if "third" in request else f"{GERMAN} {call}")
    monkeypatch.setattr(vlm, "get_client", lambda: model)
    parts = [PLAIN, f"The other one. {PLAIN}", f"The third one. {PLAIN}"]
    job = _start(text="\n\n".join(parts), source_lang="english", target_lang="german").json()
    assert job["kind"] == "translate" and job["status"] == "running"
    assert asked.acquire(timeout=20)
    seen = _poll(job["id"])
    assert (seen["total"], seen["current"], seen["phase"], seen["result"]) == (3, 1, "Translating part 1 of 3", None)
    go.release()
    assert asked.acquire(timeout=20)
    seen = _poll(job["id"])
    assert seen["phase"] == "Translating part 2 of 3"
    assert [s["status"] for s in seen["sections"]] == ["done", "writing", "pending"]
    assert seen["result"]["translated_text"] == f"{GERMAN} 1"  # the translation so far
    for _ in range(20):
        go.release()
    assert jobs.join(job["id"], 20)
    seen = _poll(job["id"])
    assert seen["status"] == "complete" and len(seen["result"]["notes"]) == 1
    assert seen["result"]["notes"][0].startswith("Part 3 of 3 came back in Chinese")


def test_a_cancelled_translation_keeps_what_was_done(translate_env, monkeypatch):  # noqa: F811
    monkeypatch.setattr(config, "TRANSLATE_CHUNK_MAX_TOKENS", 30)
    waiting, go = threading.Event(), threading.Event()

    class Stops(Model):
        async def chat(self, messages, **kwargs):
            if self.calls:
                waiting.set()
                await asyncio.to_thread(go.wait, 30)
                job_context.check_cancelled()  # as the real client does
            return await super().chat(messages, **kwargs)

    monkeypatch.setattr(vlm, "get_client", lambda: Stops(lambda request, call: GERMAN))
    job = _start(text=f"{PLAIN}\n\n{PLAIN} Again.", source_lang="english", target_lang="german").json()
    assert waiting.wait(20)
    assert client.post(f"/api/jobs/{job['id']}/cancel").json()["stopped"]
    go.set()
    assert jobs.join(job["id"], 20)
    seen = _poll(job["id"])
    assert (seen["status"], seen["error"]) == ("cancelled", "Stopped: you cancelled it.")
    assert seen["result"]["translated_text"] == GERMAN
    assert model_manager.get_manager().status()["loaded_models"]  # the model stays


def test_a_failed_translation_says_why(translate_env, monkeypatch):  # noqa: F811
    def fails(request, call):
        raise vlm.VLMRequestError("The model could not answer (no details).")

    monkeypatch.setattr(vlm, "get_client", lambda: Model(fails))
    job = _start(text="Hello", target_lang="german").json()
    assert jobs.join(job["id"], 20)
    assert (_poll(job["id"])["status"], _poll(job["id"])["error"]) == ("error", "The model could not answer (no details).")


@pytest.mark.parametrize("payload", [{"text": " ", "target_lang": "german"}, {"text": "Hi", "target_lang": "klingon"}])
def test_the_job_refuses_what_the_old_route_refuses(translate_env, payload):  # noqa: F811
    assert _start(**payload).status_code == 422
    assert session.get_store().list_results("text_hub") == []


# --- the page --------------------------------------------------------------------------------


def test_the_page_shows_progress_the_text_so_far_and_the_notes(open_page):
    answers = """
      let polls = 0;
      const job = (done, status, notes) => ({ id: 'job1', status, phase: `Translating part ${done + 1} of 4`, total: 4, meta: {},
        error: '', sections: [1, 2, 3, 4].map((i) => ({ index: i, status: i <= done ? 'done' : 'pending' })),
        result: done ? { translated_text: 'Teil 1'.repeat(done), notes } : null });
      const answer = (method, path, body) => {
        if (path.endsWith('/translate/start')) return job(0, 'running', []);
        if (path.endsWith('/job/job1')) return ++polls < 4 ? job(1, 'running', []) : job(4, 'complete', ['Part 2 of 4 came back in Chinese.', 'Part 3 of 4 is odd.']);
        return {};
      };"""
    seen = open_page("pages/text_hub.html", """
        document.querySelector('[data-view=translate]').click();
        byId('translate-text').value = 'A long text';
        byId('translate-form').requestSubmit();
        await later(900);
        const during = [shown(byId('translate-progress')), byId('translate-phase').textContent,
                        byId('translate-progress-fill').style.width, byId('translate-output').textContent,
                        byId('translate-submit').disabled, shown(byId('translate-notes'))];
        await later(3000);
        return { during, after: [shown(byId('translate-progress')), byId('translate-output').textContent,
                 byId('translate-submit').disabled, byId('translate-notes').innerText.trim().split('\\n')] };
    """, answers=answers)
    assert seen["during"] == [True, "Translating part 2 of 4", "25%", "Teil 1", True, False]
    assert seen["after"] == [False, "Teil 1" * 4, False, ["Part 2 of 4 came back in Chinese.", "Part 3 of 4 is odd."]]
