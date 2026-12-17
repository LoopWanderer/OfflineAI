"""prose.py -- asking the model for text and getting all of it (KI-186, KI-187).

The essay and the novel writer ask through these: a reply that ran out of room gets its
ending, one that repeats earlier text, slips into Chinese characters or is in the wrong
language is asked for once more, and a plan in JSON that can't be read is asked for a
second time.
"""

from __future__ import annotations

import logging
from typing import Callable, FrozenSet, List, NamedTuple, Optional, Sequence, Set, TypeVar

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


class _Faults(NamedTuple):
    """What is wrong with a text. Of two texts the one with the smaller faults is better:
    one in the wrong language is worse than anything else (KI-251)."""

    foreign: str    # the wrong language it is in, or ""
    others: int     # how many of the next two are too much
    strays: int     # Chinese characters that slipped in
    repeated: float  # how much of it was used before


async def write_anew(
    client: vlm.ChatClient, messages: List[dict], *, earlier: Set[str], clean: Callable[[str], str],
    max_tokens: int, temperature: float, label: str = "", account: Account = _no_account,
    book: Optional[str] = None, languages: FrozenSet[str] = frozenset(),
) -> str:
    """Like `write`, for a text that mustn't repeat `earlier` (from `known_sentences`).
    When it does, it is written once more, with those sentences forbidden, and the better
    of the two is kept, without the paragraphs that are repeated whole. With `book`, what
    the user wrote about the book, likewise when Chinese characters slipped in (KI-210);
    an essay may well quote some. Likewise when it is in none of `languages`, the ones it
    may be in (KI-251). A second try in the wrong language gets a third."""
    def faults(text: str) -> _Faults:
        # Only what the user wrote can ask for Chinese: the request also holds the text so
        # far, where a word that slipped in once would be allowed from then on.
        strays = text_checks.stray_characters(text, book, book) if book is not None else ""
        share = text_checks.Repeats(text, earlier).share
        return _Faults(text_checks.foreign_language(text, languages) or "",
                       bool(strays) + (share > MOST_REPEATED), len(strays), share)

    text = clean(await write(client, messages, max_tokens=max_tokens, temperature=temperature,
                             label=label, account=account))
    kept = latest = faults(text)
    last_try = text
    wanted = f"in {next(iter(languages)).capitalize()}" if len(languages) == 1 else "in the language of the rest of the book"
    for attempt in ("again", "again2"):
        if vlm.is_canned(client) or not (latest.foreign or latest.others) or (attempt == "again2" and not latest.foreign):
            break
        wishes, settings = [], {}
        if latest.repeated > MOST_REPEATED:
            log.info("%s: %.0f%% of it was used before; writing it again", label or "a text", 100 * latest.repeated)
            used = "\n".join(f"- {sentence[:200]}"
                             for sentence in text_checks.Repeats(last_try, earlier).sentences[:8])
            settings["repeat_penalty"] = 1.1
            wishes.append("Your last try repeated sentences that the reader has already read. Write it in new words, "
                          f"and with something new happening or being said. Don't use these again:\n{used}")
        if latest.foreign or latest.strays:
            went_over = latest.foreign.capitalize() or "Chinese"
            log.info("%s: %s; writing it again", label or "a text", f"it is in {went_over}" if latest.foreign else
                     f"{latest.strays} Chinese character(s) slipped in")
            wishes.append(f"Your last try went over into {went_over}. Write every word of it {wanted}.")
        again = [*messages[:-1], _with_more_text(messages[-1], "\n\n".join(wishes))]
        last_try = clean(await write(client, again, max_tokens=max_tokens, temperature=temperature,
                                     label=f"{label}:{attempt}", account=account, **settings))
        latest = faults(last_try)
        if last_try and latest < kept:
            text, kept = last_try, latest
    if kept.foreign:
        log.warning("%s: still in %s after being asked for again", label or "a text", kept.foreign.capitalize())
    return text_checks.drop_repeated_paragraphs(text, earlier) or text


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
