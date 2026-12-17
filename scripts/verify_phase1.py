"""Task 1.7 -- Phase 1 offline verification, automated at the API level.

The runnable half of the phase-closing offline test. `docs/VERIFY_PHASE1.md`
is the human checklist walked with the network cable OUT; THIS script
automates the API-level checks in that checklist and prints PASS/FAIL per
item.

    python scripts/verify_phase1.py

Unlike `scripts/verify_phase0.py` (which spawns a SEPARATE `uvicorn`
subprocess so it can also target an already-running instance via
`--base-url`), this script boots the FastAPI app IN-PROCESS via
`fastapi.testclient.TestClient` -- exactly like Task 1.2-1.6's own
mock-mode demos (`scripts/demo_text_hub_chat.py`, `demo_translate.py`,
`demo_essay.py`, `demo_novel.py`). That choice is deliberate, not an
oversight: several checks below need EITHER to inspect exactly which
`messages` reached the VLM (session-recall content threading, persona
routing, clear-on-switch -- the sandbox `MockVLMClient`'s spoken REPLY only
ever echoes the CURRENT turn, so those behaviours are only observable in
mock mode by inspecting what was actually SENT, never by reading the reply
text -- see `_mock_client()`) OR to run with shortened chatbot/service
idle-unload windows (env vars read once, at first import, by
`backend/config.py`) -- both require sharing a process with the app. In
real mode (`OFFLINE_AI_EXECUTION_MODE=real`, Phase 8) the introspection
branch is skipped automatically in favour of a content-based assertion on
the model's actual reply -- the same proof `docs/DEFERRED_VERIFICATION.md`
rows DV-040/DV-041 describe for the real-hardware run.
`python scripts/verify_phase1.py` is still the exact command run on the
production machine; only what happens *inside* differs by `EXECUTION_MODE`.

What it checks (each prints PASS/FAIL), mapping to Task 1.7's checklist:

    P1-01  offline environment switches (no outbound network access)
    P1-02  the sixteen personas + general list, and each ROUTES to its own
           system prompt (persona quality/"in character" is DV-040)
    P1-03  the chatbot streams token-by-token (SSE) and RECALLS a fact
           stated in an earlier turn, within one session
    P1-04  selecting a different persona CLEARS the chat session
    P1-05  translation works for all seven languages (three spot-checked
           more deeply, incl. chunking on a longer passage)
    P1-06  the Essay Writer generates a complete, assembled essay
    P1-07  the Novel Writer generates a 2-chapter novel whose STRUCTURAL
           consistency check (names/timeline/threads) passes
    P1-08  a KB-grounded answer works OFFLINE: model-only on an empty KB,
           grounded + attributed once the correcting document is added
    P1-09  the chatbot-style idle window unloads the VLM with no activity
    P1-10  a service-style feature (translation) unloads on leaving the
           product immediately, and also on its own idle window
    P1-11  Release VRAM returns the meter to baseline
    P1-12  leaving Text Hub wipes everything (a dropped chat image's temp
           file, an in-flight job) while the unrelated shared KB is untouched
    P1-13  peak VRAM (sampled throughout the run) never exceeded 16GB

Sandbox vs. hardware (`dev_phases/01_SANDBOX_WORKFLOW.md`). In mock mode
(the sandbox default) every check above runs for real against the real
routing/session/idle-policy/KB/Model-Manager code paths -- only the engine
*outputs* (the VLM's reply text, translation quality, essay/novel prose)
and the VRAM *numbers* (the Model Manager's estimates, not a `pynvml`
reading) are mocked. A green run here proves the plumbing, not model
quality or real gigabytes. Everything that needs the real Qwen2.5-VL
weights, real bge-m3 semantics, or the 16GB card is registered in
`docs/DEFERRED_VERIFICATION.md` (rows DV-040 ... DV-070) and confirmed in
Phase 8 by re-running this exact script with `OFFLINE_AI_EXECUTION_MODE=real`
on the production machine with the network unplugged.

Idle-unload timing: the chatbot/service idle windows are shortened via
`OFFLINE_AI_CHATBOT_IDLE_UNLOAD_S` / `OFFLINE_AI_SERVICE_IDLE_UNLOAD_S` /
`OFFLINE_AI_IDLE_SWEEP_INTERVAL_S` (`os.environ.setdefault` -- never
clobbers a value the caller already exported). On the production machine,
where a single real generation call can itself take longer than this
script's 3s sandbox default, export more generous values first (matching
`docs/DEFERRED_VERIFICATION.md` row DV-043's own guidance, e.g. `set
OFFLINE_AI_CHATBOT_IDLE_UNLOAD_S=30`) -- this script's own wait budget
(`IDLE_WAIT_TIMEOUT_S`) scales with whatever window ends up configured.

Real mode (the `vlm` component real) gives each job `--timeout` seconds
(default 1800), compares the meter with the run's starting reading instead of
0.0 (NVML counts memory the driver reserves), samples the card every half
second for the peak, and prints no follow-up notes. `--out DIR` saves the
replies, translations, essay and novel, to read.

Exit code: 0 iff every check passed, else 1.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

# Shorten the chatbot/service idle windows + sweep interval BEFORE importing
# the backend so the config singletons pick them up (same knob
# scripts/demo_text_hub_chat.py / demo_translate.py use for their idle-unload
# demonstrations). setdefault() never clobbers a value the caller already
# exported.
os.environ.setdefault("OFFLINE_AI_CHATBOT_IDLE_UNLOAD_S", "3")
os.environ.setdefault("OFFLINE_AI_SERVICE_IDLE_UNLOAD_S", "3")
os.environ.setdefault("OFFLINE_AI_IDLE_SWEEP_INTERVAL_S", "1")

# Allow `python scripts/verify_phase1.py` from the repo root without install.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from backend import config, model_manager, resource_monitor, session, vlm  # noqa: E402
from backend.products.text_hub import personas  # noqa: E402
from scripts import verify_common as vc  # noqa: E402 -- imports nothing from backend

REAL = config.component_mode("vlm") == "real"
RUN = vc.RunMode(real=REAL, timeout_s=vc.REAL_DEFAULT_TIMEOUT_S if REAL else 45.0)

# Peak VRAM budget for the production 16GB card (the whole point of Phase 1).
VRAM_BUDGET_GB = 16.0

# How long a check may wait for the idle sweeper to unload a product, scaled
# to whatever idle window ends up configured (3x margin, floored at 20s) so
# a real-hardware operator's longer override (DV-043's `=30`) still gets a
# fair wait.
IDLE_WAIT_TIMEOUT_S = max(
    20.0, 3.0 * max(config.CHATBOT_IDLE_UNLOAD_S, config.SERVICE_IDLE_UNLOAD_S)
)

# The seven languages Task 1.4 supports; three spot-checked more deeply
# (Latin + CJK scripts) with a longer, multi-paragraph passage so chunking
# is also exercised -- per the task's own "(spot-check 3)" wording.
_LANGUAGES = [
    "english", "spanish", "french", "german", "russian", "chinese", "japanese",
]
_SPOT_CHECK_LANGUAGES = ["french", "chinese", "japanese"]


# ---------------------------------------------------------------------------
# Check result + a tiny registry
# ---------------------------------------------------------------------------


@dataclass
class CheckResult:
    """One checklist line's outcome."""

    check_id: str
    name: str
    passed: bool
    detail: str = ""
    # A short reminder of what real hardware still has to confirm for this
    # item (printed under a PASS in mock mode -- never used to fake a pass).
    hardware_note: str = ""


@dataclass
class Context:
    """State threaded across checks: the VRAM baseline + a running peak.

    `note()` is called at every check's start/end (see `_run_one`) plus at a
    few meaningful interior points (right after a lazy-load, right after a
    job completes, inside the idle-unload wait loops) -- "poll /api/resources
    during runs and record the peak" per the task. In mock mode the meter is
    the Model Manager's ESTIMATE for whatever is "loaded": a step function
    that only changes when a model is acquired/released, so checkpoint
    sampling catches every level it takes exactly as well as continuous
    polling would. Only real hardware needs a human continuously watching
    `nvidia-smi -l 1` for a true, continuously-fluctuating activation-memory
    peak -- DV-069 records that as the real-hardware confirmation.
    """

    baseline_vram_gb: Optional[float] = None
    peak_vram_gb: float = 0.0
    vram_samples: int = 0

    def note(self, used_gb: float) -> None:
        self.vram_samples += 1
        if used_gb > self.peak_vram_gb:
            self.peak_vram_gb = used_gb


# ---------------------------------------------------------------------------
# SSE parsing + the in-process API wrapper
# ---------------------------------------------------------------------------


@dataclass
class ChatReply:
    """A parsed `POST /api/text_hub/chat` SSE response. `sources` is `None`
    when no `{"sources": [...]}` prelude event was ever sent (ungrounded --
    distinct from an empty list, which never happens on the wire)."""

    tokens: List[str]
    saw_done: bool
    answer: str
    sources: Optional[List[dict]]

    @classmethod
    def parse(cls, body: str) -> "ChatReply":
        tokens: List[str] = []
        sources: Optional[List[dict]] = None
        saw_done = False
        for block in body.split("\n\n"):
            line = block.strip()
            if not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if not data:
                continue
            if data == "[DONE]":
                saw_done = True
                continue
            event = json.loads(data)
            if "token" in event:
                tokens.append(event["token"])
            elif "sources" in event:
                sources = event["sources"]
            elif "error" in event:
                raise RuntimeError(f"stream error event: {event['error']}")
        return cls(tokens=tokens, saw_done=saw_done, answer="".join(tokens),
                    sources=sources)


class Api:
    """Thin convenience wrapper over a `TestClient` bound to the in-process
    app -- the same access pattern `scripts/demo_text_hub_chat.py` and its
    Task 1.2-1.6 siblings use (see the module docstring for why)."""

    def __init__(self, client: TestClient) -> None:
        self.client = client

    def vram_used_gb(self) -> float:
        return float(self.client.get("/api/resources").json()["vram"]["used_gb"])

    def models_status(self) -> dict:
        return self.client.get("/api/models/status").json()

    def release_vram(self) -> dict:
        response = self.client.post("/api/vram/release")
        response.raise_for_status()
        return response.json()

    def personas(self) -> List[dict]:
        response = self.client.get("/api/text_hub/personas")
        response.raise_for_status()
        return response.json()

    def select_persona(self, persona: Optional[str]) -> dict:
        response = self.client.post(
            "/api/text_hub/chat/persona", json={"persona": persona}
        )
        response.raise_for_status()
        return response.json()

    def chat(
        self, message: str, *, persona: Optional[str] = None,
        images: Optional[List[str]] = None, use_kb: Optional[bool] = None,
    ) -> ChatReply:
        payload: dict = {"message": message, "persona": persona}
        if images:
            payload["images"] = images
        if use_kb is not None:
            payload["use_kb"] = use_kb
        response = self.client.post("/api/text_hub/chat", json=payload)
        response.raise_for_status()
        return ChatReply.parse(response.text)

    def translate(
        self, text: str, target_lang: str, *,
        source_lang: str = "auto", register: Optional[str] = None,
    ) -> dict:
        payload = {"text": text, "target_lang": target_lang,
                   "source_lang": source_lang}
        if register:
            payload["register"] = register
        response = self.client.post("/api/text_hub/translate", json=payload)
        response.raise_for_status()
        return response.json()

    def submit_essay(self, **payload) -> dict:
        response = self.client.post("/api/text_hub/essay", json=payload)
        response.raise_for_status()
        return response.json()

    def submit_novel(self, **payload) -> dict:
        response = self.client.post("/api/text_hub/novel", json=payload)
        response.raise_for_status()
        return response.json()

    def poll_job(self, job_id: str, *, timeout_s: Optional[float] = None) -> dict:
        deadline = time.monotonic() + (timeout_s or RUN.timeout_s)
        job: dict = {}
        while time.monotonic() < deadline:
            response = self.client.get(f"/api/text_hub/job/{job_id}")
            response.raise_for_status()
            job = response.json()
            if job.get("status") in ("complete", "error", "cancelled"):
                return job
            time.sleep(0.02)
        return job

    def kb_add(self, filename: str, content_type: str, data: bytes) -> str:
        response = self.client.post(
            "/api/kb/add", files={"file": (filename, data, content_type)}
        )
        response.raise_for_status()
        return response.json()["document"]["doc_id"]

    def kb_wait(self, doc_id: str, timeout_s: Optional[float] = None) -> dict:
        deadline = time.monotonic() + (timeout_s or RUN.timeout_s)
        status: dict = {}
        while time.monotonic() < deadline:
            status = self.client.get(f"/api/kb/status/{doc_id}").json()
            if status["state"] in ("complete", "error"):
                return status
            time.sleep(0.02)
        return status

    def kb_list(self) -> List[dict]:
        return self.client.get("/api/kb/list").json()["documents"]

    def kb_clear(self) -> None:
        self.client.post("/api/kb/clear")

    def wipe(self, product_id: Optional[str] = None) -> dict:
        payload = {"product_id": product_id} if product_id else None
        response = self.client.post("/api/session/wipe", json=payload)
        response.raise_for_status()
        return response.json()


def _png_data_url(width: int, height: int, colour: str = "red") -> str:
    image = Image.new("RGB", (width, height), colour)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _mock_client() -> Optional[vlm.MockVLMClient]:
    """The sandbox VLM mock, if this run is in mock mode (an `isinstance`
    check -- never assumed): lets a check inspect exactly which `messages`
    reached the model. The mock's SPOKEN reply only ever echoes the CURRENT
    turn (never earlier ones -- see `backend/vlm.py::MockVLMClient._reply`),
    so session recall / persona routing / clear-on-switch are only
    observable in mock mode by inspecting what was actually SENT -- exactly
    how Task 1.2's own demo (`scripts/demo_text_hub_chat.py`) proves them.
    In real mode this returns `None` and the caller falls back to a
    content-based assertion on the model's actual reply (DV-040/DV-041's
    real-hardware equivalent)."""
    client = vlm.get_client()
    return client if isinstance(client, vlm.MockVLMClient) else None


def _messages_text(messages: List[dict]) -> str:
    parts: List[str] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    parts.append(part["text"])
    return "\n".join(parts)


def _save(name: str, text: str) -> None:
    """With --out, keep what the engines wrote: a job that completes can still
    be wrong, so someone has to read it."""
    if RUN.out is not None:
        RUN.out.mkdir(parents=True, exist_ok=True)
        (RUN.out / name).write_text(text, encoding="utf-8")


def _idle(used_gb: float, ctx: Context) -> bool:
    return vc.vram_idle(used_gb, ctx.baseline_vram_gb, real=REAL)


def _wait_for_unload(api: Api, ctx: Context, timeout_s: float) -> Tuple[bool, float]:
    """Poll `/api/resources` until the VRAM meter shows nothing resident or `timeout_s` elapses. Every poll also feeds `ctx.note()`."""
    start = time.monotonic()
    deadline = start + timeout_s
    while True:
        used = api.vram_used_gb()
        ctx.note(used)
        if _idle(used, ctx):
            return True, time.monotonic() - start
        if time.monotonic() >= deadline:
            return False, time.monotonic() - start
        time.sleep(0.2)


# ---------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------
# Each returns a CheckResult. They run in a fixed order and share `ctx`; a
# check that needs a clean slate (nothing loaded, no session) makes it so
# itself rather than assuming a prior check left one.


def check_offline_environment(api: Api, ctx: Context) -> CheckResult:
    """P1-01 -- the offline switches are set (Phase 0 already proved the
    whole app boots under them); every check below runs purely against the
    in-process app + the sandbox engine mocks -- nothing here ever makes an
    outbound network call."""
    problems: List[str] = []
    for name, want in (("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1")):
        got = os.environ.get(name)
        if got != want:
            problems.append(f"{name}={got!r} (want {want!r})")
    if not os.environ.get("HF_HOME"):
        problems.append("HF_HOME unset")
    passed = not problems
    detail = (
        f"offline switches set; EXECUTION_MODE={config.EXECUTION_MODE}, "
        f"vlm mode={config.component_mode('vlm')}, embeddings mode="
        f"{config.component_mode('embeddings')}"
        if passed else "; ".join(problems)
    )
    return CheckResult(
        "P1-01", "Offline environment", passed, detail,
        hardware_note="the network cable physically OUT + zero outbound "
        "requests on the production machine is DV-068 (mirrors DV-037).",
    )


def check_personas_and_routing(api: Api, ctx: Context) -> CheckResult:
    """P1-02 -- the sixteen personas (+ general) are listed, and selecting
    each one routes a DISTINCT system prompt to the model. In mock mode this
    is proven by inspecting the mock's recorded call; in real mode it falls
    back to confirming every persona still answers. The IN-CHARACTER quality
    judgement itself needs the real VLM -- DV-040."""
    chips = api.personas()
    ids = {c["id"] for c in chips}
    expected_ids = set(personas.PERSONAS)
    if ids != expected_ids or len(expected_ids) != 16:
        return CheckResult(
            "P1-02", "Personas + routing (all 16 + general)", False,
            f"persona ids mismatch or count != 16: {sorted(ids)}",
        )

    mock = _mock_client()
    api.wipe("text_hub")
    mismatches: List[str] = []
    said: List[str] = []
    for persona_id in [None, *sorted(expected_ids)]:
        selection = api.select_persona(persona_id)
        expected = personas.get_persona(persona_id)
        if selection["label"] != expected.label:
            mismatches.append(f"{persona_id or 'general'}: label mismatch")
            continue
        if mock is not None:
            mock.calls.clear()
        reply = api.chat("Say hello and one sentence about your specialty.",
                          persona=persona_id)
        if not (len(reply.tokens) >= 2 and reply.saw_done and reply.answer.strip()):
            mismatches.append(f"{persona_id or 'general'}: no proper reply")
            continue
        said.append(f"## {expected.label}\n{reply.answer.strip()}\n")
        if mock is not None:
            sent = _messages_text(mock.calls[-1]["messages"])
            first_line = expected.system_prompt.split("\n")[0]
            if first_line not in sent:
                mismatches.append(
                    f"{persona_id or 'general'}: its system prompt did not "
                    f"reach the model"
                )
    _save("personas.md", "\n".join(said))
    passed = not mismatches
    n = len(expected_ids) + 1
    detail = (
        f"{n} personas (16 + general) each routed to their OWN system prompt"
        if passed and mock is not None else
        f"{n} personas each answered" if passed else
        "; ".join(mismatches)
    )
    return CheckResult(
        "P1-02", "Personas + routing (all 16 + general)", passed, detail,
        hardware_note="each persona visibly steering the REAL VLM IN "
        "CHARACTER (MathGPT shows working, the Chef substitutes, etc.) is "
        "DV-040.",
    )


def check_chat_streaming_and_recall(api: Api, ctx: Context) -> CheckResult:
    """P1-03 -- the chatbot streams token-by-token over SSE and a later turn
    recalls an earlier one WITHIN THE SAME SESSION. See `_mock_client()` for
    why mock/real mode use different proofs."""
    api.wipe("text_hub")
    api.select_persona(None)
    mock = _mock_client()

    r1 = api.chat("My name is Marco and my favourite number is 42.")
    lazy_loaded = api.models_status().get("loaded_models") == ["vlm"]
    ctx.note(api.vram_used_gb())
    api.chat("I live in Zurich.")

    if mock is not None:
        mock.calls.clear()
    r3 = api.chat("What is my favourite number? Answer with just the number.")

    streaming_ok = len(r3.tokens) >= 2 and r3.saw_done and bool(r3.answer.strip())
    if mock is not None:
        sent = _messages_text(mock.calls[-1]["messages"])
        recall_ok = "favourite number is 42" in sent
        recall_detail = "turn-3 prompt SENT to the model contains turn-1's fact"
    else:
        recall_ok = "42" in r3.answer
        recall_detail = "turn-3 REPLY named the turn-1 fact"

    passed = (len(r1.tokens) >= 2 and r1.saw_done and streaming_ok
              and lazy_loaded and recall_ok)
    detail = (
        f"3-turn chat; lazy-loaded on turn 1 ({api.vram_used_gb():.2f}GB); "
        f"turn 3 streamed {len(r3.tokens)} token(s) + [DONE]; {recall_detail}"
        if passed else
        f"r1.tokens={len(r1.tokens)} lazy_loaded={lazy_loaded} "
        f"streaming_ok={streaming_ok} recall_ok={recall_ok}"
    )
    return CheckResult(
        "P1-03", "Chatbot streams + recalls within a session", passed, detail,
        hardware_note="a REAL model's reply correctly using an early "
        "(eventually summarized-out) fact is DV-041 / DV-016.",
    )


def check_persona_switch_clears_session(api: Api, ctx: Context) -> CheckResult:
    """P1-04 -- selecting a different persona clears the chat session
    server-side: by the public API contract (`turns_cleared`), and -- in
    mock mode -- provably in the next prompt actually sent to the model."""
    api.wipe("text_hub")
    api.select_persona(None)
    mock = _mock_client()

    api.chat("The secret passphrase is BANANA-77.")
    switch = api.select_persona("history")
    turns_cleared_ok = switch["cleared"] is True and switch["turns_cleared"] >= 1

    if mock is not None:
        mock.calls.clear()
    api.chat("Tell me one fact about ancient Rome.", persona="history")
    context_clean = True
    if mock is not None:
        sent = _messages_text(mock.calls[-1]["messages"])
        context_clean = "BANANA-77" not in sent

    api.wipe("text_hub")
    no_history_switch = api.select_persona("mathgpt")
    no_op_ok = (no_history_switch["cleared"] is False
                and no_history_switch["turns_cleared"] == 0)

    passed = turns_cleared_ok and context_clean and no_op_ok
    detail = (
        f"switch cleared {switch['turns_cleared']} turn(s) "
        f"('{switch['message']}'); the next prompt carried none of the "
        f"pre-switch secret; a switch with nothing to clear correctly "
        f"reports cleared=False"
        if passed else
        f"turns_cleared_ok={turns_cleared_ok} context_clean={context_clean} "
        f"no_op_ok={no_op_ok}"
    )
    api.select_persona(None)
    return CheckResult(
        "P1-04", "Persona switch clears the session", passed, detail,
    )


def _paragraphs_left_in_english(text: str) -> List[int]:
    """Which paragraphs (from 1) of a translation are still the English source:
    the real model sometimes returns a whole chunk as it got it (KI-185)."""
    left = []
    for number, paragraph in enumerate(text.split("\n\n"), start=1):
        words = re.findall(r"[a-z]+", paragraph.lower())
        common = sum(w in ("the", "of", "with", "so", "and", "this") for w in words)
        if len(words) >= 8 and common / len(words) > 0.15:
            left.append(number)
    return left


def check_translation_seven_languages(api: Api, ctx: Context) -> CheckResult:
    """P1-05 -- all seven languages translate; three are additionally
    spot-checked with a longer, multi-paragraph input so chunking is also
    exercised. Translation QUALITY across all seven is DV-048."""
    sentence = "The old lighthouse keeper watched the storm roll in from the sea."
    failed: List[str] = []
    told: List[str] = []
    for lang in _LANGUAGES:
        try:
            body = api.translate(sentence, lang, source_lang="english")
        except Exception as exc:  # noqa: BLE001
            failed.append(f"{lang}: {type(exc).__name__}: {exc}")
            continue
        ctx.note(api.vram_used_gb())
        if (body.get("target_lang") != lang
                or not body.get("translated_text", "").strip()):
            failed.append(f"{lang}: malformed response {body}")
        told.append(f"## {lang}\n{body.get('translated_text', '')}\n")

    paragraphs = [
        f"This is paragraph {i} of the spot-check passage, with enough "
        f"words in it so the total adds up across several paragraphs and "
        f"chunking triggers reliably during this check."
        for i in range(1, 61)
    ]
    long_text = "\n\n".join(paragraphs)
    mock = _mock_client()
    spot_detail: List[str] = []
    for lang in _SPOT_CHECK_LANGUAGES:
        if mock is not None:
            mock.calls.clear()
        body = api.translate(long_text, lang, source_lang="english")
        chunk_calls = len(mock.calls) if mock is not None else None
        told.append(f"## {lang}, 60 paragraphs\n{body.get('translated_text', '')}\n")
        ok = bool(body.get("translated_text", "").strip())
        if chunk_calls is not None and chunk_calls < 2:
            ok = False
        if not ok:
            failed.append(f"spot-check {lang}: chunk_calls={chunk_calls}")
        left = _paragraphs_left_in_english(body.get("translated_text", "")) if REAL else []
        if left:
            failed.append(f"spot-check {lang}: {len(left)} of {len(paragraphs)} "
                          f"paragraphs came back in English ({left[0]}-{left[-1]})")
        spot_detail.append(
            f"{lang}" + (f" ({chunk_calls} chunk calls)" if chunk_calls else "")
        )

    _save("translations.md", "\n".join(told))
    passed = not failed
    detail = (
        f"all seven languages translated; spot-checked with chunking: "
        f"{', '.join(spot_detail)}"
        if passed else "; ".join(failed)
    )
    return CheckResult(
        "P1-05", "Translation: all seven languages (spot-check 3)", passed,
        detail,
        hardware_note="translation QUALITY across all seven (fluency, "
        "faithfulness) is DV-048 -- on the production machine spot-check at "
        "least 3 by a fluent speaker / back-translation.",
    )


def check_essay_generates(api: Api, ctx: Context) -> CheckResult:
    """P1-06 -- an essay job runs outline -> per-section -> assembly to
    completion. Prose QUALITY / hitting the target length is DV-054."""
    submit = api.submit_essay(
        topic="the benefits of offline-first software", essay_type="argumentative",
        target_words=600,
    )
    job = api.poll_job(submit["id"])
    ctx.note(api.vram_used_gb())
    result = job.get("result") or {}
    _save("essay.md", result.get("essay_markdown") or str(job.get("error")))
    ok = (
        job.get("status") == "complete"
        and result.get("essay_markdown", "").startswith("# ")
        and result.get("word_count", 0) > 0
        and len(result.get("sections", [])) >= 1
    )
    passed = bool(ok)
    detail = (
        f"job {submit['id']} complete: \"{result.get('title')}\" "
        f"({result.get('word_count')} words, "
        f"{len(result.get('sections', []))} section(s))"
        if passed else f"job ended {job.get('status')}: {job.get('error')}"
    )
    return CheckResult(
        "P1-06", "Essay Writer generates", passed, detail,
        hardware_note="a coherent ~1500-word essay reaching the target "
        "length from the real model is DV-054.",
    )


def check_novel_two_chapters(api: Api, ctx: Context) -> CheckResult:
    """P1-07 -- a 2-chapter novel job runs the full pipeline (story bible ->
    book outline -> per-chapter scenes -> bible update -> assembly) and its
    STRUCTURAL consistency check passes. A real model may leave the plot's
    question open in so short a book; the app says so (`consistency`), and here
    it is a note, not a failure. A book that repeats itself still fails
    (KI-187). Real PROSE consistency across chapters is DV-060/DV-064."""
    submit = api.submit_novel(
        premise="A locksmith in a floating city discovers a door that "
                "should not exist.",
        genre="fantasy", target_chapters=2, words_per_chapter=500,
    )
    job = api.poll_job(submit["id"])
    ctx.note(api.vram_used_gb())
    result = job.get("result") or {}
    consistency = result.get("consistency") or {}
    token_summary = result.get("token_summary") or {}
    checks = consistency.get("checks") or {}
    of_the_story = ("threads_resolved", "central_thread_resolved")
    structure_ok = bool(checks) and all(v for k, v in checks.items() if k not in of_the_story)
    _save("novel.json", json.dumps(result, indent=1, ensure_ascii=False))
    ok = (
        job.get("status") == "complete"
        and result.get("chapter_count") == 2
        and (structure_ok if REAL else consistency.get("ok") is True)
        and token_summary.get("overflows", 1) == 0
    )
    passed = bool(ok)
    detail = (
        f"job {submit['id']} complete: {result.get('chapter_count')} "
        f"chapter(s), {result.get('word_count')} words, "
        f"{'consistency OK' if consistency.get('ok') else 'structure OK, the story: ' + '; '.join(consistency.get('issues') or [])}, "
        f"{token_summary.get('calls')} generation call(s), 0 context "
        f"overflows"
        if passed else
        f"job ended {job.get('status')}: {job.get('error') or consistency}"
    )
    return CheckResult(
        "P1-07", "Novel Writer: 2-chapter novel generates", passed, detail,
        hardware_note="cross-chapter PROSE consistency from the real model "
        "is DV-060; the risk-register go/no-go for the 200-300pp path is "
        "DV-064.",
    )


def check_kb_grounded_answer(api: Api, ctx: Context) -> CheckResult:
    """P1-08 -- a KB-grounded answer works with the network down: model-only
    with an empty KB, then grounded + attributed once the correcting
    document is added -- with zero network access either way (the KB is
    entirely local FAISS + local files). Since 2026-12-08 grounding needs the
    chat's "Use Knowledge Base" switch: with it off (the default) the same
    question stays model-only even though the document is there. Real ANSWER
    QUALITY changing wrong -> right is DV-045."""
    api.kb_clear()
    api.wipe("text_hub")
    api.select_persona(None)
    question = "What is the smallest planet in the Solar System?"

    before = api.chat(question, use_kb=True)
    before_grounded = before.sources is not None

    doc_id = api.kb_add(
        "planet_facts.txt", "text/plain",
        b"Fact sheet. The smallest planet in our Solar System is Mercury. "
        b"Mercury is also the planet closest to the Sun.",
    )
    api.kb_wait(doc_id)
    ctx.note(api.vram_used_gb())

    api.select_persona(None)  # a fresh turn, not a follow-up
    switch_off = api.chat(question)  # the switch defaults to off
    off_grounded = switch_off.sources is not None

    api.select_persona(None)
    after = api.chat(question, use_kb=True)
    after_sources = after.sources or []
    after_grounded = bool(after_sources) and any(
        "planet_facts" in s["name"] for s in after_sources
    )

    passed = (not before_grounded) and (not off_grounded) and after_grounded
    detail = (
        "empty KB -> model-only (no 'grounded on' chip); after adding the "
        "correcting document the SAME question stays model-only with the "
        "switch off, and grounds + attributes to planet_facts.txt with it on"
        if passed else
        f"before_grounded={before_grounded} off_grounded={off_grounded} "
        f"after_sources={after_sources}"
    )
    api.kb_clear()
    return CheckResult(
        "P1-08", "KB-grounded answer works offline", passed, detail,
        hardware_note="the real model answering WRONG model-only then "
        "RIGHT and attributed once grounded is DV-045.",
    )


def check_chatbot_idle_unload(api: Api, ctx: Context) -> CheckResult:
    """P1-09 -- with no further chat activity the chatbot-style idle window
    (shortened here) unloads the VLM with no user action."""
    api.wipe("text_hub")
    model_manager.get_manager().release_all()
    api.chat("one last question before going idle")
    loaded_after_chat = not _idle(api.vram_used_gb(), ctx)

    unloaded, waited = _wait_for_unload(api, ctx, IDLE_WAIT_TIMEOUT_S)

    passed = loaded_after_chat and unloaded
    detail = (
        f"VLM resident after the message; auto-unloaded ~{waited:.1f}s "
        f"later with no activity (window={config.CHATBOT_IDLE_UNLOAD_S:.0f}s)"
        if passed else
        f"loaded_after_chat={loaded_after_chat} unloaded={unloaded} "
        f"waited={waited:.1f}s"
    )
    return CheckResult(
        "P1-09", "Chatbot idle unload fires", passed, detail,
        hardware_note="the REAL ~10-min window freeing REAL VRAM (a persona "
        "switch keeping it resident instead) is DV-043.",
    )


def check_service_idle_unload(api: Api, ctx: Context) -> CheckResult:
    """P1-10 -- a service-style feature (translation) unloads on LEAVING the
    product immediately, and also auto-unloads after its own idle window
    (shortened here) with no further submissions."""
    api.wipe("text_hub")
    model_manager.get_manager().release_all()

    api.translate("Leaving the product should free this immediately.", "spanish")
    api.wipe("text_hub")
    freed_on_leave = _idle(vc.wait_vram_idle(api.vram_used_gb, ctx.baseline_vram_gb,
                                             real=REAL), ctx)
    ctx.note(api.vram_used_gb())

    api.translate("one more sentence to translate", "spanish")
    loaded = not _idle(api.vram_used_gb(), ctx)
    unloaded, waited = _wait_for_unload(api, ctx, IDLE_WAIT_TIMEOUT_S)

    passed = freed_on_leave and loaded and unloaded
    detail = (
        f"leaving the product freed the VLM immediately; a later "
        f"translation auto-unloaded ~{waited:.1f}s after with no activity "
        f"(window={config.SERVICE_IDLE_UNLOAD_S:.0f}s)"
        if passed else
        f"freed_on_leave={freed_on_leave} loaded={loaded} unloaded={unloaded}"
    )
    return CheckResult(
        "P1-10", "Service idle unload fires (translate)", passed, detail,
        hardware_note="the REAL ~5-min window / immediate on-leave freeing "
        "REAL VRAM is DV-052 (translate), DV-059 (essay), DV-065 (novel).",
    )


def check_release_vram(api: Api, ctx: Context) -> CheckResult:
    """P1-11 -- Release VRAM frees every Text Hub model and returns the
    meter to baseline."""
    api.chat("load the VLM please")
    loaded_before = api.models_status().get("loaded_models", [])
    api.release_vram()
    status_after = api.models_status()
    vram_after = api.vram_used_gb()
    ctx.note(vram_after)
    baseline = ctx.baseline_vram_gb if ctx.baseline_vram_gb is not None else 0.0

    passed = (
        bool(loaded_before) and status_after.get("loaded_models") == []
        and status_after.get("estimated_vram_gb", 1.0) == 0.0
        and vram_after <= baseline + 0.5
    )
    detail = (
        f"loaded {loaded_before} -> POST /api/vram/release -> nothing "
        f"resident, meter back to {vram_after:.2f}GB (baseline "
        f"{baseline:.2f}GB)"
        if passed else
        f"loaded_before={loaded_before} after={status_after} "
        f"vram={vram_after:.2f}"
    )
    return CheckResult(
        "P1-11", "Release VRAM returns to baseline", passed, detail,
        hardware_note="Release VRAM dropping REAL GPU memory to baseline is "
        "DV-003/DV-013.",
    )


def check_session_wipe_leaves_nothing(api: Api, ctx: Context) -> CheckResult:
    """P1-12 -- leaving Text Hub leaves NOTHING behind: a dropped chat
    image's temp file is securely deleted and an in-flight essay job is
    dropped (a later poll 404s) -- all while the shared Knowledge Base
    (unrelated state) is left untouched."""
    store = session.get_store()
    api.wipe("text_hub")
    api.kb_clear()

    doc_id = api.kb_add("unrelated.txt", "text/plain", b"Shared KB content.")
    api.kb_wait(doc_id)

    api.chat("what is in this image?", images=[_png_data_url(64, 64)])
    temp_dir = store.temp_dir("text_hub")
    had_temp_file = any(temp_dir.iterdir())

    essay_job = api.submit_essay(topic="a quick note", target_words=300)

    api.wipe("text_hub")
    ctx.note(api.vram_used_gb())
    temp_gone = not temp_dir.exists()
    job_gone = (
        api.client.get(f"/api/text_hub/job/{essay_job['id']}").status_code == 404
    )
    kb_untouched = doc_id in {d["doc_id"] for d in api.kb_list()}

    passed = had_temp_file and temp_gone and job_gone and kb_untouched
    detail = (
        "a dropped chat image + a live essay job both existed pre-wipe; "
        "after leaving the product the temp-uploads folder is gone, the "
        "job 404s, and the unrelated shared-KB document is UNTOUCHED"
        if passed else
        f"had_temp_file={had_temp_file} temp_gone={temp_gone} "
        f"job_gone={job_gone} kb_untouched={kb_untouched}"
    )
    api.kb_clear()
    return CheckResult(
        "P1-12", "Session wipe leaves nothing on disk", passed, detail,
    )


def check_peak_vram_budget(api: Api, ctx: Context) -> CheckResult:
    """P1-13 -- across every check above, the peak VRAM observed (sampled at
    each check's boundaries, plus every idle-unload poll) never exceeded the
    16GB production budget."""
    peak = ctx.peak_vram_gb
    passed = peak <= VRAM_BUDGET_GB
    detail = (
        f"peak observed across the run: {peak:.2f}GB over "
        f"{ctx.vram_samples} sample(s) (budget {VRAM_BUDGET_GB:.0f}GB)"
    )
    return CheckResult(
        "P1-13", "Peak VRAM stayed within the 16GB budget", passed, detail,
        hardware_note="the sandbox meter is an ESTIMATE, not a pynvml "
        "reading; real peak VRAM < 16GB across the whole Phase-1 run "
        "(watched continuously on nvidia-smi -l 1) is DV-069, mirroring "
        "DV-038.",
    )


# The pipeline, in the order Task 1.7's checklist names them.
CHECKS: List[Callable[[Api, Context], CheckResult]] = [
    check_offline_environment,
    check_personas_and_routing,
    check_chat_streaming_and_recall,
    check_persona_switch_clears_session,
    check_translation_seven_languages,
    check_essay_generates,
    check_novel_two_chapters,
    check_kb_grounded_answer,
    check_chatbot_idle_unload,
    check_service_idle_unload,
    check_release_vram,
    check_session_wipe_leaves_nothing,
    check_peak_vram_budget,
]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def _run_one(check: Callable[[Api, Context], CheckResult], api: Api,
             ctx: Context) -> CheckResult:
    try:
        ctx.note(api.vram_used_gb())
        result = check(api, ctx)
        ctx.note(api.vram_used_gb())
        return result
    except Exception as exc:  # noqa: BLE001 -- a crashed check is a FAIL, not a stop
        name = check.__name__.replace("check_", "").replace("_", " ")
        return CheckResult("P1-??", name, False,
                           f"check raised {type(exc).__name__}: {exc}")


def run_checks(api: Api, ctx: Context) -> List[CheckResult]:
    model_manager.get_manager().release_all()
    session.get_store().wipe_all()
    ctx.baseline_vram_gb = api.vram_used_gb()
    ctx.note(ctx.baseline_vram_gb)
    stop = threading.Event()
    if REAL:  # the peak between the checkpoints, too
        def sample() -> None:
            while not stop.wait(0.5):
                ctx.note(resource_monitor.get_resources()["vram"]["used_gb"])
        threading.Thread(target=sample, daemon=True).start()
    try:
        return [_run_one(check, api, ctx) for check in CHECKS]
    finally:
        stop.set()


def print_report(results: List[CheckResult], ctx: Context) -> bool:
    print()
    print("=" * 72)
    print("  OFFLINE AI -- Phase 1 offline verification (scripts/verify_phase1.py)")
    print(f"  EXECUTION_MODE={config.EXECUTION_MODE}  "
          f"vlm={config.component_mode('vlm')}")
    print("=" * 72)
    for r in results:
        mark = "PASS" if r.passed else "FAIL"
        print(f"  [{mark}] {r.check_id}  {r.name}")
        if r.detail:
            print(f"         {r.detail}")
        if r.passed and r.hardware_note and not REAL:
            print(f"         (real-hardware follow-up: {r.hardware_note})")
    passed = sum(1 for r in results if r.passed)
    total = len(results)
    print("-" * 72)
    all_ok = passed == total
    verdict = "PASS" if all_ok else "FAIL"
    print(f"  PHASE 1 OFFLINE VERIFY: {verdict}  ({passed}/{total} checks passed)")
    print(f"  Peak VRAM observed: {ctx.peak_vram_gb:.2f}GB / "
          f"{VRAM_BUDGET_GB:.0f}GB budget ({ctx.vram_samples} samples)")
    if not REAL:
        print("  NOTE: mock mode -- plumbing verified. Re-run with "
              "OFFLINE_AI_EXECUTION_MODE=real on the 16GB machine (network")
        print("        cable OUT) to confirm the deferred rows DV-040..DV-070 "
              "named above.")
    if not all_ok:
        print("  See the FAIL line(s) above.")
    print("=" * 72)
    return all_ok


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--timeout", type=float, default=RUN.timeout_s, metavar="S",
                        help=f"seconds to wait for each job (default {RUN.timeout_s:.0f}; "
                        f"{vc.REAL_DEFAULT_TIMEOUT_S:.0f} when the VLM is real)")
    parser.add_argument("--out", type=Path, default=None, metavar="DIR",
                        help="save the replies, translations, essay and novel there, to read")
    args = parser.parse_args(argv)
    RUN.timeout_s, RUN.out = args.timeout, args.out

    # Force the fast, deterministic sandbox mock ONLY when the VLM component
    # isn't real (leaves a real per-component override untouched); same for
    # the no-GPU resource-monitor fallback, gated on the overall execution
    # mode. Neither patch applies anything once running for real.
    if config.component_mode("vlm") != "real":
        vlm._client = vlm.MockVLMClient(token_delay_s=0)  # noqa: SLF001
    if config.EXECUTION_MODE != "real" and not REAL:
        resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001

    from backend.main import app  # imported late, after the mode patches above

    model_manager.get_manager().release_all()
    session.get_store().wipe_all()

    print(f"[verify_phase1] booting the app in-process (TestClient) -- "
          f"EXECUTION_MODE={config.EXECUTION_MODE}")
    with TestClient(app) as client:
        api = Api(client)
        ctx = Context()
        results = run_checks(api, ctx)
        all_ok = print_report(results, ctx)
    # The app's shutdown stops llama-server too (KI-101); this makes sure that
    # nothing is left on the card.
    model_manager.get_manager().release_all()
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
