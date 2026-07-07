"""caption.py -- VLM auto-captioning for Custom-Subject training (Task 2.7).

`01_PROJECT_DESIGN.md` §4.2 "Custom Subject" and §4.2b row "Custom Subject --
training": every uploaded training image is auto-captioned by the design's
single brain -- the Qwen2.5-VL VLM (MODEL_TABLE "vlm") -- and the captions
surface in the UI for review/edit BEFORE training (a mandatory step; §4.4
"upload images -> VLM auto-captions -> review -> train"). FluxGym's own UI
uses Florence-2 for this; using the VLM instead keeps the offline bundle at
one captioning model and one code path (the same client + memory guard the
Knowledge Base ingester uses).

Caption shape (FluxGym convention): ONE line per image, the unique **trigger
token first**, then the description --

    tr1gger_ab12 a man standing in a kitchen, smiling, warm light, waist-up

The trigger token is what the trained LoRA answers to at inference (Task
2.8). `make_trigger_token()` derives it from the subject's name plus a random
suffix so it is (a) unique per training run and (b) a RARE token the base
model has no prior meaning for -- a common word like "marco" would tug on
everything the base already associates with it. The dataset writer
(`subject_train.py`) sets `keep_tokens = 1` with caption shuffling off, so
the trigger always survives as the first token.

Sandbox seam (`dev_phases/01_SANDBOX_WORKFLOW.md` §2): the VLM touchpoint is
`vlm.get_client()` -- already mock/real per `config.component_mode("vlm")` --
and the memory guard (image-count cap + downscale to
`VLM_IMAGE_MAX_LONG_EDGE`) is pure Python that runs FOR REAL inside both
clients, so "memory-guarded" is true in the sandbox too. The mock client
returns a deterministic caption (image size + content hash), which is enough
for the review-table plumbing and every test to run end to end.
"""

from __future__ import annotations

import asyncio
import logging
import re
import threading
import uuid
from typing import Callable, Dict, List, Optional

from backend import config, vlm

log = logging.getLogger("offline_ai.image_studio.caption")

# The two Person/Object caption prompts (config section 15f).
_PROMPTS: Dict[str, str] = {
    "person": config.IMAGE_STUDIO_CAPTION_PROMPT_PERSON,
    "object": config.IMAGE_STUDIO_CAPTION_PROMPT_OBJECT,
}


def caption_prompt(kind: str) -> str:
    """The VLM prompt for a subject kind ('person' | 'object'); person is the
    fallback for anything unrecognised (the service validates kind upstream)."""
    return _PROMPTS.get(kind, _PROMPTS["person"])


# ---------------------------------------------------------------------------
# Trigger token
# ---------------------------------------------------------------------------

_TRIGGER_SAFE = re.compile(r"[^a-z0-9]+")


def make_trigger_token(name: str) -> str:
    """A unique, rare trigger token from the subject's display name: the name
    lowercased/underscored (max 12 chars) + a 4-hex random suffix, e.g.
    'marco_3f9a'. Rare-by-construction so the base model has no prior for it,
    unique-per-run so two subjects named alike never collide in the store."""
    stem = _TRIGGER_SAFE.sub("_", (name or "").strip().lower()).strip("_")[:12]
    if not stem:
        stem = "subject"
    return f"{stem}_{uuid.uuid4().hex[:4]}"


def compose_caption(trigger_word: str, raw_caption: str) -> str:
    """Fold a raw VLM reply into the one-line FluxGym caption: whitespace/
    newlines collapsed, surrounding quotes dropped, trigger token prefixed."""
    text = " ".join((raw_caption or "").split()).strip().strip('"').strip()
    if not text:
        text = "a photo"
    return f"{trigger_word} {text}"


# ---------------------------------------------------------------------------
# Captioning (through the mock/real VLM client; guard runs inside)
# ---------------------------------------------------------------------------


def _run_async(coro):
    """Run a coroutine from a synchronous worker-thread context (the caption
    job runs in a plain thread with no event loop, so `asyncio.run` is
    correct; the fallback covers being called from inside a running loop --
    same helper shape as `backend/knowledge_base/ingest.py`)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    box: Dict[str, object] = {}

    def _runner() -> None:
        box["value"] = asyncio.run(coro)

    thread = threading.Thread(target=_runner)
    thread.start()
    thread.join()
    return box["value"]


def caption_image_data_url(data_url: str, *, kind: str) -> str:
    """Caption ONE training image (a base64 `data:image/...` URL) with the
    VLM. The memory guard runs inside `client.chat`: the image is downscaled
    to `VLM_IMAGE_MAX_LONG_EDGE` and the prompt is capped at one image
    (`max_images=1`), so a 30-image training set is 30 small sequential
    prompts, never one huge multimodal prompt."""
    message = vlm.make_image_message(caption_prompt(kind), data_url)
    client = vlm.get_client()
    raw = _run_async(
        client.chat(
            [message],
            max_tokens=config.IMAGE_STUDIO_CAPTION_MAX_TOKENS,
            max_images=1,
        )
    )
    return (raw or "").strip()


def caption_images(
    data_urls: List[str],
    *,
    kind: str,
    trigger_word: str,
    on_progress: Optional[Callable[[int, int], None]] = None,
) -> List[str]:
    """Caption every training image, composing each result into the one-line
    trigger-first FluxGym form. `on_progress(done, total)` fires after each
    image so the caption job's bar advances per image."""
    captions: List[str] = []
    total = len(data_urls)
    for index, url in enumerate(data_urls):
        raw = caption_image_data_url(url, kind=kind)
        captions.append(compose_caption(trigger_word, raw))
        if on_progress is not None:
            on_progress(index + 1, total)
    log.info(
        "captioned %d training image(s) (kind=%s, trigger=%s, vlm mode=%s)",
        total, kind, trigger_word, config.component_mode("vlm"),
    )
    return captions
