"""Mock-mode demo for Task 0.8 -- ephemeral sessions + rolling summary + wipe.

Run from the repo root:

    python scripts/demo_session.py

Walks the "Done when" checks against the REAL SessionStore + rolling
summary + secure wipe (only the VLM summarizer underneath is the sandbox
mock, per dev_phases/01_SANDBOX_WORKFLOW.md sec 2):

  1. a memory-only session (chat turns + a transient result) touches NO
     disk -- the temp root does not even exist yet;
  2. dropping a file into the chat creates the ONE on-disk foothold: a
     per-session temp-uploads folder holding that file;
  3. the rolling summary fires once the history crosses the (here
     shortened) turn threshold -- the oldest turns are compressed into a
     summary string by the VLM while the most recent turns stay verbatim,
     all in memory;
  4. wiping the session clears memory AND securely deletes the temp folder
     -- afterwards NOTHING session-related remains on disk except the (now
     empty) temp root.

To watch the browser page-leave beacon hit the server log instead, run the
app and leave a product page (or curl the wipe route):

    uvicorn backend.main:app
    # open http://127.0.0.1:8000/pages/dev_chat.html, chat, then close the
    # tab -- the server logs: session 'text_hub': WIPED (...)
    curl -X POST http://127.0.0.1:8000/api/session/wipe \
         -H 'Content-Type: application/json' -d '{"product_id": "text_hub"}'
"""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)-7s %(name)s: %(message)s",
)

from backend import vlm  # noqa: E402  (after logging setup)
from backend.session import SessionStore, maybe_roll_summary  # noqa: E402

PID = "text_hub"


def list_disk(root: Path) -> list[str]:
    if not root.exists():
        return []
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


async def main() -> None:
    # A demo store with a scratch temp root and small thresholds so the
    # rolling summary fires after a handful of turns (production defaults:
    # 16 turns / 3000 tokens, keep 6 recent).
    scratch = Path(__file__).resolve().parent.parent / "session_tmp_demo"
    store = SessionStore(
        tmp_root=scratch, max_turns=6, keep_recent_turns=2, summary_max_tokens=64
    )
    store.wipe_all()  # start clean

    print("\n>>> 1. memory-only session -- chat turns + a transient result\n")
    store.add_turn(PID, "user", "Plan a trip to Rome.")
    store.add_turn(PID, "assistant", "Sure -- how many days?")
    store.record_result(PID, "draft_itinerary", {"days": 3})
    print(f"    turns in memory : {len(store.get_turns(PID))}")
    print(f"    temp root exists: {store.tmp_root.exists()}  "
          f"(nothing on disk -- session state is memory-only)")
    print(f"    disk under root : {list_disk(store.tmp_root)}")

    print("\n>>> 2. drop a file into the chat -- the ONE on-disk foothold\n")
    upload = store.save_upload(PID, "colosseum.jpg", b"\xff\xd8\xff pretend jpeg")
    print(f"    saved upload    : {upload.relative_to(store.tmp_root)}")
    print(f"    disk under root : {list_disk(store.tmp_root)}")

    print("\n>>> 3. rolling summary -- compress oldest turns via the (mock) VLM\n")
    # Grow the history past the (shortened) 6-turn cap.
    for i in range(6):
        store.add_turn(PID, "user" if i % 2 == 0 else "assistant", f"detail {i}")
    print(f"    turns before    : {len(store.get_turns(PID))} (over the cap)")
    rolled = await maybe_roll_summary(
        PID, store=store, client=vlm.MockVLMClient(token_delay_s=0)
    )
    print(f"    summary fired   : {rolled}")
    print(f"    turns after     : {len(store.get_turns(PID))} "
          f"(most recent kept verbatim)")
    print(f"    rolling summary : {store.get_summary(PID)[:96]}...")
    msgs = store.build_chat_messages(PID, system="You are a travel agent.")
    print(f"    context sent to VLM = {len(msgs)} messages "
          f"(system persona + summary + recent turns)")

    print("\n>>> 4. wipe -- clear memory AND securely delete the temp folder\n")
    stats = store.wipe(PID)
    print(f"    wipe stats      : {stats}")
    print(f"    session gone    : {not store.has_session(PID)}")
    print(f"    upload gone     : {not upload.exists()}")
    print(f"    disk under root : {list_disk(store.tmp_root)}  "
          f"(temp folder empty after wipe)")

    # Full teardown removes the temp root itself.
    store.wipe_all()
    print(f"\n    after wipe_all, temp root exists: {store.tmp_root.exists()}  "
          f"(nothing session-related left on disk)\n")


if __name__ == "__main__":
    asyncio.run(main())
