"""prose.py -- asking the model for text and getting all of it (KI-186, KI-187).

The essay and the novel writer ask through these: a reply that ran out of room gets its
ending, one that repeats earlier text or slips into Chinese characters is asked for once
more, and a plan in JSON that can't be read is asked for a second time.
"""

from __future__ import annotations

import logging
from typing import Callable, List, Optional, Sequence, Set, TypeVar

from backend import vlm
from backend.products.text_hub import text_checks

log = logging.getLogger("offline_ai.text_hub.prose")

T = TypeVar("T")

# Called before every request with what it is for, its messages and its `max_tokens`.
Account = Callable[[str, Sequence[dict], int], object]

_ENDING_TOKENS = 350
_ASK_FOR_THE_ENDING = (
    "That was cut off. Write only the rest of it, from right after your last sentence, and bring it to "
    "an end within about 150 words. Don't repeat anything and don't explain anything."
)
# More than this much of a text in sentences used before, and it is written again.
MOST_REPEATED = 0.05


def _no_account(label: str, messages: Sequence[dict], max_tokens: int) -> None:
    return None


async def write(
    client: vlm.ChatClient, messages: List[dict], *, max_tokens: int, temperature: float,
    label: str = "", account: Account = _no_account, **settings,
) -> str:
    """The model's text, to its end. One call, and a second one only when the first ran
    out of room in mid-sentence."""
    account(label, messages, max_tokens)
    reply = await client.chat(messages, max_tokens=max_tokens, temperature=temperature, **settings)
    if not vlm.ran_out_of_room(reply):
        return reply
    text = text_checks.to_last_sentence(reply.rstrip())
    paragraph_over = reply[len(text):].lstrip(" ").startswith("\n")
    more = [*messages, vlm.make_text_message("assistant", text),
            vlm.make_text_message("user", _ASK_FOR_THE_ENDING)]
    account(f"{label}:ending", more, _ENDING_TOKENS)
    ending = await client.chat(more, max_tokens=_ENDING_TOKENS, temperature=temperature, **settings)
    log.info("%s ran out of room after %d characters; asked for its ending", label or "a text", len(reply))
    if vlm.ran_out_of_room(ending):
        ending = text_checks.to_last_sentence(ending.rstrip())
    ending = text_checks.drop_repeated_paragraphs(ending.strip(), text_checks.known_sentences(text))
    return f"{text}{chr(10) * 2 if paragraph_over else ' '}{ending}".rstrip()


async def write_anew(
    client: vlm.ChatClient, messages: List[dict], *, earlier: Set[str], clean: Callable[[str], str],
    max_tokens: int, temperature: float, label: str = "", account: Account = _no_account,
    book: Optional[str] = None,
) -> str:
    """Like `write`, for a text that mustn't repeat `earlier` (from `known_sentences`).
    When it does, it is written once more, with those sentences forbidden, and the better
    of the two is kept, without the paragraphs that are repeated whole. With `book`, what
    the user wrote about the book, likewise when Chinese characters slipped in (KI-210);
    an essay may well quote some."""
    asked = "".join(_text_of(message) for message in messages)

    def faults(text: str) -> tuple:
        strays = text_checks.stray_characters(text, asked, book) if book is not None else ""
        share = text_checks.Repeats(text, earlier).share
        return bool(strays) + (share > MOST_REPEATED), len(strays), share

    text = clean(await write(client, messages, max_tokens=max_tokens, temperature=temperature,
                             label=label, account=account))
    found, strays, share = faults(text)
    if found and not vlm.is_canned(client):
        wishes, settings = [], {}
        if share > MOST_REPEATED:
            log.info("%s: %.0f%% of it was used before; writing it again", label or "a text", 100 * share)
            used = "\n".join(f"- {sentence[:200]}" for sentence in text_checks.Repeats(text, earlier).sentences[:8])
            settings["repeat_penalty"] = 1.1
            wishes.append("Your last try repeated sentences that the reader has already read. Write it in new words, "
                          f"and with something new happening or being said. Don't use these again:\n{used}")
        if strays:
            log.info("%s: %d Chinese character(s) slipped in; writing it again", label or "a text", strays)
            wishes.append("Your last try went over into Chinese. Write every word of it in the language of the "
                          "rest of the book.")
        again = [*messages[:-1], _with_more_text(messages[-1], "\n\n".join(wishes))]
        second = clean(await write(client, again, max_tokens=max_tokens, temperature=temperature,
                                   label=f"{label}:again", account=account, **settings))
        if second and faults(second) < (found, strays, share):
            text = second
    return text_checks.drop_repeated_paragraphs(text, earlier) or text


def _text_of(message: dict) -> str:
    content = message["content"]
    return content if isinstance(content, str) else " ".join(
        part.get("text", "") for part in content if isinstance(part, dict))


def _with_more_text(message: dict, more: str) -> dict:
    content = message["content"]
    if isinstance(content, str):
        return {**message, "content": f"{content}\n\n{more}"}
    return {**message, "content": [*content, {"type": "text", "text": more}]}


async def ask_for_json(
    client: vlm.ChatClient, messages: List[dict], *, parse: Callable[[str], Optional[T]],
    max_tokens: int, temperature: float, label: str = "", account: Account = _no_account,
    what_was_wrong: Optional[Callable[[str], str]] = None,
) -> Optional[T]:
    """`parse` of the model's reply, or None. A reply it can't read is asked for once
    more, with twice the room when the first was cut off. `what_was_wrong` says of such a
    reply what the model has to do better: asked for in the same words, it makes the same
    slip again (KI-250)."""
    for attempt in (1, 2):
        account(label if attempt == 1 else f"{label}:again", messages, max_tokens)
        reply = await client.chat(messages, max_tokens=max_tokens, temperature=temperature)
        parsed = parse(reply)
        if parsed is not None or vlm.is_canned(client):
            return parsed
        cut_off = vlm.ran_out_of_room(reply)
        wish = what_was_wrong(reply) if what_was_wrong is not None else ""
        log.info("%s: the reply can't be read%s%s", label or "a plan", " (it was cut off)" if cut_off else "",
                 f": {wish}" if wish else "")
        max_tokens = 2 * max_tokens if cut_off else max_tokens
        if wish and attempt == 1:
            messages = [*messages[:-1], _with_more_text(messages[-1], wish)]
    return None
