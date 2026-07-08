"""Task 5.6 -- Phase 5 (Audio Studio) offline verification, automated at the
API level.

The runnable half of the phase-closing offline test. `docs/VERIFY_PHASE5.md`
is the human checklist walked with the network cable OUT; THIS script
automates the API-level checks in that checklist and prints PASS / FAIL per
item.

    python scripts/verify_phase5.py

Boots the FastAPI app IN-PROCESS via `fastapi.testclient.TestClient` --
exactly like `scripts/verify_phase1.py` .. `verify_phase4.py` -- so it needs
no separate server process.

Per `02_DEVELOPMENT_PLAN.md` "Phase 5 -> Offline verify" +
`dev_phases/PHASE_5_AUDIO_STUDIO.md` Task 5.6's own "Done when": network
disconnected -- TTS in all 7 languages; clone from a ~6s reference and
synthesize; transcribe with timestamps + srt; speech AND singing conversion;
music (instrumental, sung, vocal mix); engines load on submit and swap
ONE-AT-A-TIME (verified from the Model Manager's own logs that
XTTS->whisper->RVC->ACE-Step transitions unload their predecessor); idle
unloads; Release VRAM -> baseline; session wipe clears recordings/results.

The check ids (P5-xx) map 1:1 to `docs/VERIFY_PHASE5.md`:

    P5-01   offline environment switches
    P5-02   opening Audio Studio loads no model (all 5 tabs)
    P5-03   Text->Speech: all 7 languages synthesize (XTTS alone, ~5GB)
    P5-04   Clone Voice: save a ~6s reference, then synthesize with it
            (the cloned voice audibly differs from the default -- proves
            the reference clip flows through)
    P5-05   Transcribe: segments with timestamps + .txt + .srt export
    P5-06   Convert Voice: SPEECH conversion (RVC, ~4GB)
    P5-07   Convert Voice: SINGING conversion (RMVPE + the tuned higher
            index rate -- a different profile + pitch than Speech)
    P5-08   Make Music: instrumental (prompt only, no lyrics)
    P5-09   Make Music: sung (lyrics + structure tags)
    P5-10   Make Music: vocal mix (generate an instrumental, then mix a
            user vocal over it)
    P5-11   Engines load on submit and swap ONE-AT-A-TIME across the whole
            chain (TTS->Transcribe->Convert->Music), confirmed from the
            Model Manager's own log lines -- never two engines resident
            at once
    P5-12   Idle unload: a resident engine frees with no further activity
            after its (shortened, for the test) service idle window
    P5-13   Release VRAM returns to baseline
    P5-14   Session wipe clears the voice library, every job, and every
            tab's temp uploads/results
    P5-15   Peak VRAM stayed within the Phase-5 budget (~2-8GB, never
            stacked -- one engine at a time)

Sandbox vs. hardware (`dev_phases/01_SANDBOX_WORKFLOW.md`). In mock mode
(the sandbox default) every check runs for real against the real routing /
Model-Manager / idle-policy / session code paths -- the engine SWAP
ORDERING, the service-policy lazy-load/unload, the idle sweep, and the VRAM
accounting are all genuine. Only the engines' own OUTPUT is mocked: XTTS/
Higgs/RVC/ACE-Step each write a deterministic placeholder WAV keyed on their
real inputs (language/voice/text, source+model+mode+transpose,
prompt+lyrics+seed) so a test can tell two different requests apart by
pitch, and whisper fabricates timestamped segments from the real probed
clip duration. So a green run here proves the plumbing, the one-engine-at-
a-time swap ORDER, the idle-unload MECHANISM, and the VRAM ACCOUNTING -- not
real speech/singing/music quality or real gigabytes. Everything that needs
the real XTTS-v2/whisper/RVC/ACE-Step weights, real audio quality, or
`nvidia-smi` is registered in `docs/DEFERRED_VERIFICATION.md` (Phase-5 rows
DV-180..DV-208 from Tasks 5.1-5.5, plus this task's DV-209+) and confirmed
by re-running this exact script with `OFFLINE_AI_EXECUTION_MODE=real` on the
production machine with the network unplugged.

Exit code: 0 iff nothing FAILED, else 1.
"""

from __future__ import annotations

import base64
import io
import logging
import struct
import sys
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Tuple

# Shorten the service idle window + sweep interval BEFORE importing the
# backend so the config singletons pick them up (same knob
# scripts/verify_phase1.py uses for its own idle-unload check). setdefault()
# never clobbers a value the caller already exported.
import os  # noqa: E402

os.environ.setdefault("OFFLINE_AI_SERVICE_IDLE_UNLOAD_S", "3")
os.environ.setdefault("OFFLINE_AI_IDLE_SWEEP_INTERVAL_S", "1")

# Allow `python scripts/verify_phase5.py` from the repo root without install.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from backend import config, model_manager, resource_monitor, session  # noqa: E402
from backend.products.audio_studio import audio_io, jobs  # noqa: E402

# Peak VRAM budget for the production card, per this phase's own header
# ("VRAM budget: ~2-8GB", `dev_phases/PHASE_5_AUDIO_STUDIO.md`).
VRAM_BUDGET_GB = 8.0
# How long a single Audio Studio job may take to reach a terminal status.
JOB_TIMEOUT_S = 30.0
AUDIO_STUDIO_PRODUCT_ID = config.AUDIO_STUDIO_PRODUCT_ID
PREFIX = "/api/audio_studio"

# How long a check may wait for the idle sweeper to unload an engine, scaled
# to whatever idle window ends up configured (3x margin, floored at 20s) so
# a real-hardware operator's longer override still gets a fair wait.
IDLE_WAIT_TIMEOUT_S = max(20.0, 3.0 * config.SERVICE_IDLE_UNLOAD_S)


# ---------------------------------------------------------------------------
# Check result + the running context
# ---------------------------------------------------------------------------


@dataclass
class CheckResult:
    check_id: str
    name: str
    status: str  # "pass" | "fail"
    detail: str = ""
    hardware_note: str = ""

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    @property
    def failed(self) -> bool:
        return self.status == "fail"


def ok(check_id: str, name: str, detail: str = "", *, hardware_note: str = "") -> CheckResult:
    return CheckResult(check_id, name, "pass", detail, hardware_note)


def bad(check_id: str, name: str, detail: str = "") -> CheckResult:
    return CheckResult(check_id, name, "fail", detail)


@dataclass
class Context:
    baseline_vram_gb: Optional[float] = None
    peak_vram_gb: float = 0.0
    vram_samples: int = 0
    voice_model_id: Optional[str] = None        # for P5-06/P5-07's convert

    def note(self, used_gb: float) -> None:
        self.vram_samples += 1
        if used_gb > self.peak_vram_gb:
            self.peak_vram_gb = used_gb


class _LogCapture(logging.Handler):
    """Captures every `offline_ai.*` log record emitted while attached, so
    the engine-swap claims (P5-11) can be asserted straight from the log
    lines a real Phase-8 operator would read in the server console -- and so
    the exact excerpt can be committed into `docs/VERIFY_PHASE5.md`."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.records: List[str] = []

    def emit(self, record: logging.LogRecord) -> None:  # pragma: no cover - trivial
        try:
            self.records.append(record.getMessage())
        except Exception:  # noqa: BLE001 -- a bad record must never crash the run
            pass

    def clear(self) -> None:
        self.records.clear()

    def has(self, *needles: str) -> bool:
        return any(all(n in line for n in needles) for line in self.records)

    def matching(self, *needles: str) -> List[str]:
        return [line for line in self.records if all(n in line for n in needles)]


def _install_log_capture() -> Tuple[_LogCapture, Callable[[], None]]:
    logger = logging.getLogger("offline_ai")
    previous_level = logger.level
    handler = _LogCapture()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

    def _uninstall() -> None:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)

    return handler, _uninstall


# ---------------------------------------------------------------------------
# Sample data builders (all generated in-process; work offline)
# ---------------------------------------------------------------------------


def _wav_data_url(seconds: float = 1.0, *, freq_hz: float = 220.0, sample_rate: int = 16000) -> str:
    wav = audio_io.write_tone_wav_bytes(seconds, freq_hz=freq_hz, sample_rate=sample_rate)
    return audio_io.audio_bytes_to_data_url(wav, "audio/wav")


def _data_url_bytes(data_url: str) -> bytes:
    return base64.b64decode(data_url.split(",", 1)[1])


def _tone_freq(wav_bytes: bytes) -> float:
    """Estimate a mono-PCM16 sine tone's frequency by counting zero
    crossings -- enough to tell two mock renders apart by pitch (mirrors
    `tests/test_voice_convert.py::_tone_freq`)."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        rate = w.getframerate()
        frames = w.readframes(w.getnframes())
    samples = struct.unpack("<%dh" % (len(frames) // 2), frames)
    crossings = sum(1 for i in range(1, len(samples)) if samples[i - 1] < 0 <= samples[i])
    seconds = len(samples) / rate
    return crossings / seconds if seconds else 0.0


# A minimal byte string that passes `voice_convert._looks_like_torch_pth`'s
# format sniff (a ZIP local-file-header magic, what a real torch.save()
# checkpoint starts with) without needing torch/a real checkpoint.
_FAKE_PTH_BYTES = b"PK\x03\x04" + b"\x00" * 256


# ---------------------------------------------------------------------------
# The in-process API wrapper
# ---------------------------------------------------------------------------


class Api:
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

    def wipe(self, product_id: Optional[str] = None) -> dict:
        payload = {"product_id": product_id} if product_id else None
        response = self.client.post("/api/session/wipe", json=payload)
        response.raise_for_status()
        return response.json()

    def activate(self, product_id: str) -> dict:
        response = self.client.post(f"/api/products/{product_id}/activate")
        response.raise_for_status()
        return response.json()

    def submit(self, endpoint: str, payload: dict, *, timeout_s: float = JOB_TIMEOUT_S) -> dict:
        response = self.client.post(endpoint, json=payload)
        response.raise_for_status()
        submitted = response.json()
        return self.poll_job(submitted["id"], timeout_s=timeout_s)

    def poll_job(self, job_id: str, *, timeout_s: float = JOB_TIMEOUT_S) -> dict:
        finished = jobs.join(job_id, timeout=timeout_s)
        response = self.client.get(f"{PREFIX}/job/{job_id}")
        response.raise_for_status()
        body = response.json()
        if not finished:
            body.setdefault("status", "timeout")
        return body


def _wait_for_unload(api: Api, ctx: Context, timeout_s: float) -> Tuple[bool, float]:
    """Poll `/api/resources` until the VRAM meter reads 0.0 (nothing
    resident) or `timeout_s` elapses. Every poll also feeds `ctx.note()`."""
    start = time.monotonic()
    deadline = start + timeout_s
    while True:
        used = api.vram_used_gb()
        ctx.note(used)
        if used == 0.0:
            return True, time.monotonic() - start
        if time.monotonic() >= deadline:
            return False, time.monotonic() - start
        time.sleep(0.2)


# ===========================================================================
# The checks (P5-xx), in journey order
# ===========================================================================


def check_offline_environment(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P5-01 -- the offline switches are set; every check here runs purely
    against the in-process app -- nothing makes an outbound network call."""
    problems: List[str] = []
    for name, want in (("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1")):
        got = os.environ.get(name)
        if got != want:
            problems.append(f"{name}={got!r} (want {want!r})")
    if not os.environ.get("HF_HOME"):
        problems.append("HF_HOME unset")
    if problems:
        return bad("P5-01", "Offline environment", "; ".join(problems))
    return ok(
        "P5-01", "Offline environment",
        f"offline switches set; EXECUTION_MODE={config.EXECUTION_MODE}, "
        f"tts={config.component_mode('tts')}, whisper={config.component_mode('whisper')}, "
        f"rvc={config.component_mode('rvc')}, music={config.component_mode('music')}",
        hardware_note="the network cable physically OUT + zero outbound requests on "
        "the production machine is DV-209 (mirrors DV-176/DV-159/DV-125/DV-068/DV-037).",
    )


def check_pane_open_loads_nothing(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P5-02 -- opening Audio Studio loads no model; all five tabs are
    lazy-load (nothing resident until a tab's form is submitted)."""
    api.activate(AUDIO_STUDIO_PRODUCT_ID)
    status = api.models_status()
    vram = api.vram_used_gb()
    ctx.note(vram)
    ok_flags = status.get("loaded_models") == [] and status.get("estimated_vram_gb", 1.0) == 0.0 and vram == 0.0
    if not ok_flags:
        return bad("P5-02", "Opening Audio Studio loads no model", f"status={status} vram={vram}")
    return ok(
        "P5-02", "Opening Audio Studio loads no model",
        f"activating Audio Studio loaded nothing (loaded_models={status['loaded_models']}, "
        f"vram={vram:.2f}GB)",
    )


def check_tts_all_languages(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P5-03 -- Text->Speech synthesizes in all 7 languages (§5.3 "all 7
    languages"), with ONLY XTTS (`tts`, ~5GB) resident, nothing else."""
    problems: List[str] = []
    for lang in sorted(config.AUDIO_STUDIO_LANGUAGES):
        job = api.submit(f"{PREFIX}/tts", {"text": f"This is a test sentence.", "language": lang})
        ctx.note(api.vram_used_gb())
        if job.get("status") != "complete" or not job.get("audio"):
            problems.append(f"[{lang}] status={job.get('status')} audio={bool(job.get('audio'))}")
            continue
        meta = job.get("meta") or {}
        if meta.get("language") != lang:
            problems.append(f"[{lang}] meta.language={meta.get('language')!r}")
        if meta.get("loaded_models") != [config.AUDIO_STUDIO_TTS_KEY]:
            problems.append(f"[{lang}] loaded_models={meta.get('loaded_models')}, expected only "
                            f"[{config.AUDIO_STUDIO_TTS_KEY!r}]")
    if problems:
        return bad("P5-03", "Text->Speech: all 7 languages synthesize", "; ".join(problems))
    return ok(
        "P5-03", "Text->Speech: all 7 languages synthesize",
        f"{len(config.AUDIO_STUDIO_LANGUAGES)}/{len(config.AUDIO_STUDIO_LANGUAGES)} languages "
        f"({sorted(config.AUDIO_STUDIO_LANGUAGES)}) synthesized a decodable WAV; only "
        f"{config.AUDIO_STUDIO_TTS_KEY!r} (~{config.MODEL_TABLE[config.AUDIO_STUDIO_TTS_KEY].vram_gb:.0f}GB) "
        f"resident throughout",
        hardware_note="real XTTS-v2 producing natural, intelligible speech in each language "
        "is DV-181.",
    )


def check_clone_voice_and_synthesize(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P5-04 -- Clone Voice: save a ~6s reference clip, then Text->Speech
    with that voice produces AUDIBLY DIFFERENT output than the default
    voice (the mock keys pitch on the reference clip's bytes -- proving the
    clip flows through end to end, per Task 5.2's manual test)."""
    reference = _wav_data_url(config.AUDIO_STUDIO_CLONE_RECOMMENDED_SECONDS, freq_hz=300.0)
    clone_resp = api.client.post(f"{PREFIX}/clone", json={"name": "verify-phase5 voice", "audio": reference})
    clone_resp.raise_for_status()
    voice = clone_resp.json()
    ctx.cloned_voice_id = voice["id"]

    default_job = api.submit(f"{PREFIX}/tts", {"text": "Hello there.", "language": "en"})
    cloned_job = api.submit(
        f"{PREFIX}/tts", {"text": "Hello there.", "language": "en", "speaker": voice["id"]}
    )
    problems: List[str] = []
    if voice.get("kind") != "cloned" or not voice.get("duration_s"):
        problems.append(f"clone response looks wrong: {voice}")
    if default_job.get("status") != "complete" or cloned_job.get("status") != "complete":
        problems.append(f"default status={default_job.get('status')} cloned status={cloned_job.get('status')}")
    cloned_meta = cloned_job.get("meta") or {}
    if cloned_meta.get("cloned") is not True:
        problems.append(f"expected meta.cloned=True on the cloned-voice job, got {cloned_meta.get('cloned')}")
    default_freq = _tone_freq(_data_url_bytes(default_job["audio"]["data_url"])) if default_job.get("audio") else -1
    cloned_freq = _tone_freq(_data_url_bytes(cloned_job["audio"]["data_url"])) if cloned_job.get("audio") else -1
    if default_freq == cloned_freq:
        problems.append(
            f"expected the cloned voice to sound different from the default "
            f"(both measured {default_freq:.1f}Hz) -- the reference clip isn't flowing through"
        )
    if problems:
        return bad("P5-04", "Clone Voice: save a ~6s reference + synthesize with it", "; ".join(problems))
    return ok(
        "P5-04", "Clone Voice: save a ~6s reference + synthesize with it",
        f"saved a {voice['duration_s']:.1f}s reference as voice '{voice['id']}'; TTS with it carries "
        f"meta.cloned=True and measures {cloned_freq:.1f}Hz vs the default voice's {default_freq:.1f}Hz "
        f"-- the reference clip demonstrably shapes the output",
        hardware_note="a REAL cloned voice recognizably sounding like the reference speaker "
        "(not just a different placeholder pitch) is DV-182; cross-language cloning is also DV-182.",
    )


def check_transcribe(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P5-05 -- Transcribe produces timestamped segments + .txt/.srt export,
    with ONLY whisper (`stt`, ~2.5GB) resident."""
    job = api.submit(f"{PREFIX}/transcribe", {"audio": _wav_data_url(6.0, freq_hz=180.0)})
    problems: List[str] = []
    if job.get("status") != "complete":
        problems.append(f"status={job.get('status')}")
    transcript = job.get("transcript") or {}
    segments = transcript.get("segments") or []
    if not segments or any(s["end"] <= s["start"] for s in segments):
        problems.append(f"expected >=1 segment with end>start, got {segments}")
    if not transcript.get("txt"):
        problems.append("empty .txt export")
    if "-->" not in (transcript.get("srt") or ""):
        problems.append(f"srt export missing the '-->' timestamp arrow: {transcript.get('srt')!r}")
    meta = job.get("meta") or {}
    if meta.get("loaded_models") != [config.KB_STT_KEY]:
        problems.append(f"loaded_models={meta.get('loaded_models')}, expected only [{config.KB_STT_KEY!r}]")
    if problems:
        return bad("P5-05", "Transcribe: timestamps + srt export", "; ".join(problems))
    return ok(
        "P5-05", "Transcribe: timestamps + srt export",
        f"{len(segments)} segment(s) with monotonic timestamps; .srt has '-->' timecodes; "
        f".txt non-empty; only {config.KB_STT_KEY!r} resident (~"
        f"{config.MODEL_TABLE[config.KB_STT_KEY].vram_gb:.1f}GB)",
        hardware_note="a real ~10-minute file transcribing with accurate content + timestamps "
        "is DV-187; the .srt loading in sync in a real video player is DV-188.",
    )


def _import_fake_voice_model(api: Api) -> str:
    resp = api.client.post(
        f"{PREFIX}/voice_models/import",
        json={
            "name": "verify-phase5 voice model",
            "pth": "data:application/octet-stream;base64," + base64.b64encode(_FAKE_PTH_BYTES).decode("ascii"),
        },
    )
    resp.raise_for_status()
    return resp.json()["id"]


def check_convert_speech(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P5-06 -- Convert Voice, SPEECH mode: RVC conversion (~4GB) with the
    Speech pitch-extraction profile."""
    ctx.voice_model_id = _import_fake_voice_model(api)
    job = api.submit(
        f"{PREFIX}/convert",
        {"mode": "speech", "audio": _wav_data_url(2.0, freq_hz=200.0), "voice_model_id": ctx.voice_model_id},
    )
    meta = job.get("meta") or {}
    problems: List[str] = []
    if job.get("status") != "complete" or not job.get("audio"):
        problems.append(f"status={job.get('status')} audio={bool(job.get('audio'))}")
    if meta.get("sub_mode") != "speech":
        problems.append(f"sub_mode={meta.get('sub_mode')!r}, expected 'speech'")
    expected_rate = config.AUDIO_STUDIO_CONVERT_PROFILES["speech"]["index_rate"]
    if meta.get("index_rate") != expected_rate:
        problems.append(f"index_rate={meta.get('index_rate')}, expected the speech profile's {expected_rate}")
    if meta.get("loaded_models") != [config.AUDIO_STUDIO_CONVERT_KEY]:
        problems.append(f"loaded_models={meta.get('loaded_models')}, expected only "
                        f"[{config.AUDIO_STUDIO_CONVERT_KEY!r}]")
    if problems:
        return bad("P5-06", "Convert Voice: SPEECH conversion", "; ".join(problems))
    ctx.note(api.vram_used_gb())
    return ok(
        "P5-06", "Convert Voice: SPEECH conversion",
        f"speech profile (f0={meta.get('f0_method')}, index_rate={meta.get('index_rate')}) produced a "
        f"decodable WAV; only {config.AUDIO_STUDIO_CONVERT_KEY!r} resident (~"
        f"{config.MODEL_TABLE[config.AUDIO_STUDIO_CONVERT_KEY].vram_gb:.0f}GB)",
        hardware_note="a REAL speech conversion producing clean, intelligible output in the "
        "target voice's timbre is DV-194.",
    )


def check_convert_singing(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P5-07 -- Convert Voice, SINGING mode: RMVPE + the tuned higher index
    rate (the risk register row) -- a different profile AND a different
    output pitch than Speech mode on the same source+model."""
    if ctx.voice_model_id is None:
        return bad("P5-07", "Convert Voice: SINGING conversion", "no voice model imported (P5-06 must run first)")
    source = _wav_data_url(2.0, freq_hz=200.0)
    speech_job = api.submit(
        f"{PREFIX}/convert", {"mode": "speech", "audio": source, "voice_model_id": ctx.voice_model_id}
    )
    singing_job = api.submit(
        f"{PREFIX}/convert", {"mode": "singing", "audio": source, "voice_model_id": ctx.voice_model_id}
    )
    meta = singing_job.get("meta") or {}
    problems: List[str] = []
    if singing_job.get("status") != "complete" or not singing_job.get("audio"):
        problems.append(f"status={singing_job.get('status')} audio={bool(singing_job.get('audio'))}")
    if meta.get("sub_mode") != "singing":
        problems.append(f"sub_mode={meta.get('sub_mode')!r}, expected 'singing'")
    expected_rate = config.AUDIO_STUDIO_CONVERT_PROFILES["singing"]["index_rate"]
    if meta.get("index_rate") != expected_rate:
        problems.append(f"index_rate={meta.get('index_rate')}, expected the singing profile's {expected_rate}")
    speech_rate = (speech_job.get("meta") or {}).get("index_rate")
    if speech_rate is not None and speech_rate >= (meta.get("index_rate") or 0):
        problems.append(
            f"expected singing's tuned index_rate ({meta.get('index_rate')}) > speech's "
            f"({speech_rate}) -- the risk register's 'RMVPE + tuned index'"
        )
    speech_freq = _tone_freq(_data_url_bytes(speech_job["audio"]["data_url"])) if speech_job.get("audio") else -1
    singing_freq = _tone_freq(_data_url_bytes(singing_job["audio"]["data_url"])) if singing_job.get("audio") else -2
    if speech_freq == singing_freq:
        problems.append("expected Speech and Singing to produce audibly different output on the same input")
    if problems:
        return bad("P5-07", "Convert Voice: SINGING conversion", "; ".join(problems))
    return ok(
        "P5-07", "Convert Voice: SINGING conversion",
        f"singing profile (f0={meta.get('f0_method')}, index_rate={meta.get('index_rate')} > speech's "
        f"{speech_rate}) produced a decodable WAV measurably different from the same source converted "
        f"in Speech mode ({singing_freq:.1f}Hz vs {speech_freq:.1f}Hz)",
        hardware_note="a REAL singing conversion tracking pitch cleanly through sustained/vibrato "
        "notes (the risk register's top Task-5.4 concern) is DV-195.",
    )


def check_music_instrumental(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P5-08 -- Make Music: text->music instrumental (prompt only, no
    lyrics), with ONLY ACE-Step (`music`, <4GB) resident."""
    job = api.submit(f"{PREFIX}/music", {"prompt": "an upbeat acoustic guitar folk tune", "duration": 6.0})
    meta = job.get("meta") or {}
    problems: List[str] = []
    if job.get("status") != "complete" or not job.get("audio"):
        problems.append(f"status={job.get('status')} audio={bool(job.get('audio'))}")
    if meta.get("has_lyrics"):
        problems.append("expected an instrumental (has_lyrics=False) for a prompt-only request")
    if meta.get("loaded_models") != [config.AUDIO_STUDIO_MUSIC_KEY]:
        problems.append(f"loaded_models={meta.get('loaded_models')}, expected only "
                        f"[{config.AUDIO_STUDIO_MUSIC_KEY!r}]")
    if problems:
        return bad("P5-08", "Make Music: instrumental", "; ".join(problems))
    ctx.note(api.vram_used_gb())
    return ok(
        "P5-08", "Make Music: instrumental",
        f"a prompt-only request produced a {job['audio']['duration_s']:.1f}s instrumental track "
        f"(has_lyrics=False); only {config.AUDIO_STUDIO_MUSIC_KEY!r} resident (~"
        f"{config.MODEL_TABLE[config.AUDIO_STUDIO_MUSIC_KEY].vram_gb:.1f}GB)",
        hardware_note="a REAL ACE-Step instrumental that is coherent, listenable music matching "
        "the prompt's genre/mood is DV-202.",
    )


def check_music_sung(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P5-09 -- Make Music: text+lyrics->sung vocals, with structure tags
    ([verse]/[chorus]) shaping the arrangement."""
    lyrics = "[verse]\nSandbox skies are turning gold\n[chorus]\nOffline and unstoppable"
    job = api.submit(
        f"{PREFIX}/music",
        {"prompt": "a warm indie-pop song", "lyrics": lyrics, "duration": 6.0},
    )
    meta = job.get("meta") or {}
    problems: List[str] = []
    if job.get("status") != "complete" or not job.get("audio"):
        problems.append(f"status={job.get('status')} audio={bool(job.get('audio'))}")
    if not meta.get("has_lyrics"):
        problems.append("expected has_lyrics=True for a prompt+lyrics request")
    tags = meta.get("structure_tags") or []
    if not ("[verse]" in tags and "[chorus]" in tags):
        problems.append(f"expected [verse]/[chorus] in structure_tags, got {tags}")
    if problems:
        return bad("P5-09", "Make Music: sung (lyrics + structure tags)", "; ".join(problems))
    return ok(
        "P5-09", "Make Music: sung (lyrics + structure tags)",
        f"a prompt+lyrics request produced a {job['audio']['duration_s']:.1f}s sung track "
        f"(has_lyrics=True, structure_tags={tags})",
        hardware_note="REAL intelligible sung vocals following the lyrics, with the "
        "[verse]/[chorus] structure audible in the arrangement, is DV-203.",
    )


def check_music_vocal_mix(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P5-10 -- Make Music: the "your own singing + generated backing" flow
    -- generate a fresh instrumental, then mix a user vocal over it."""
    vocal = _wav_data_url(4.0, freq_hz=260.0)
    job = api.submit(
        f"{PREFIX}/music/mix",
        {"prompt": "a mellow lo-fi backing beat", "duration": 6.0, "vocal": vocal, "offset_s": 0.5},
    )
    meta = job.get("meta") or {}
    problems: List[str] = []
    if job.get("status") != "complete" or not job.get("audio"):
        problems.append(f"status={job.get('status')} audio={bool(job.get('audio'))}")
    if meta.get("bed_source") != "generated":
        problems.append(f"bed_source={meta.get('bed_source')!r}, expected 'generated' (fresh instrumental)")
    if meta.get("op") != "mix":
        problems.append(f"op={meta.get('op')!r}, expected 'mix'")
    if problems:
        return bad("P5-10", "Make Music: vocal mix (instrumental + your vocal)", "; ".join(problems))
    return ok(
        "P5-10", "Make Music: vocal mix (instrumental + your vocal)",
        f"generated a fresh instrumental then mixed the vocal over it (offset={meta.get('offset_s')}s) "
        f"into a {job['audio']['duration_s']:.1f}s track",
        hardware_note="a REAL generated backing + a REAL recorded vocal mixing to a natural, "
        "loudness-balanced result is part of DV-202/DV-206; decoding a compressed (webm/opus) "
        "recorded vocal via ffmpeg is DV-208.",
    )


def check_engine_swap_one_at_a_time(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P5-11 -- "engines load on submit and swap one-at-a-time": drive the
    whole chain TTS -> Transcribe -> Convert -> Make Music WITHOUT leaving
    Audio Studio between them, and confirm from the Model Manager's OWN log
    lines that each transition unloads its predecessor FIRST -- never two
    engines resident at once (`config.AUDIO_STUDIO_ENGINE_KEYS`, Task 5.6)."""
    api.wipe(AUDIO_STUDIO_PRODUCT_ID)
    model_manager.get_manager().release_all()
    problems: List[str] = []
    sequence: List[Tuple[str, str, dict]] = [
        ("XTTS (tts)", config.AUDIO_STUDIO_TTS_KEY,
         (f"{PREFIX}/tts", {"text": "swap check", "language": "en"})),
        ("whisper (stt)", config.KB_STT_KEY,
         (f"{PREFIX}/transcribe", {"audio": _wav_data_url(1.0)})),
        ("RVC (voice_conversion)", config.AUDIO_STUDIO_CONVERT_KEY,
         (f"{PREFIX}/convert", {"mode": "speech", "audio": _wav_data_url(1.0),
                                 "voice_model_id": ctx.voice_model_id})),
        ("ACE-Step (music)", config.AUDIO_STUDIO_MUSIC_KEY,
         (f"{PREFIX}/music", {"prompt": "swap check tune", "duration": 5.0})),
    ]
    excerpt: List[str] = []
    previous_key: Optional[str] = None
    for label, key, (endpoint, payload) in sequence:
        log.clear()
        job = api.submit(endpoint, payload)
        if job.get("status") != "complete":
            problems.append(f"[{label}] status={job.get('status')}")
            continue
        status = api.models_status()
        ctx.note(api.vram_used_gb())
        if status.get("loaded_models") != [key]:
            problems.append(
                f"[{label}] loaded_models={status.get('loaded_models')}, expected exactly [{key!r}] "
                f"(no stacking with the predecessor)"
            )
        if previous_key is not None and not log.has("swapping engine", "unloading", f"'{key}'"):
            problems.append(f"[{label}] no 'swapping engine ... unloading ... before loading {key!r}' "
                            f"log line -- the predecessor unload is not evidenced in the logs")
        excerpt.extend(log.matching("swapping engine") or (["(no swap needed -- first engine)"] if previous_key is None else []))
        previous_key = key
    if problems:
        return bad("P5-11", "Engines swap ONE-AT-A-TIME (log-verified)", "; ".join(problems))
    ctx.note(api.vram_used_gb())
    return ok(
        "P5-11", "Engines swap ONE-AT-A-TIME (log-verified)",
        "XTTS -> whisper -> RVC -> ACE-Step, each transition's own Model-Manager log line "
        "confirms the predecessor was unloaded before the next engine loaded; loaded_models "
        "never held more than one key at a time. Log excerpt:\n    " + "\n    ".join(excerpt),
        hardware_note="the real VRAM meter visibly dipping to baseline between each swap "
        "(not just the bookkeeping) is DV-221.",
    )


def check_idle_unload(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P5-12 -- with no further activity, a resident service-style engine
    (TTS) unloads on its own after the (shortened, for this run) service
    idle window -- no user action needed."""
    api.wipe(AUDIO_STUDIO_PRODUCT_ID)
    model_manager.get_manager().release_all()
    job = api.submit(f"{PREFIX}/tts", {"text": "idle check", "language": "en"})
    loaded_after_submit = job.get("status") == "complete" and api.vram_used_gb() > 0.0

    log.clear()
    unloaded, waited = _wait_for_unload(api, ctx, IDLE_WAIT_TIMEOUT_S)

    passed = loaded_after_submit and unloaded and log.has("idle sweep", AUDIO_STUDIO_PRODUCT_ID, "expired")
    detail = (
        f"XTTS resident after submit; auto-unloaded ~{waited:.1f}s later with no activity "
        f"(window={config.SERVICE_IDLE_UNLOAD_S:.0f}s), confirmed by the "
        f"'idle sweep: {AUDIO_STUDIO_PRODUCT_ID!r} expired -- models unloaded' log line"
        if passed else
        f"loaded_after_submit={loaded_after_submit} unloaded={unloaded} waited={waited:.1f}s"
    )
    if not passed:
        return bad("P5-12", "Idle unload (service window)", detail)
    return ok(
        "P5-12", "Idle unload (service window)", detail,
        hardware_note="the REAL ~5-min window freeing REAL VRAM with no user action is DV-191 "
        "(mirrors DV-007/DV-043/DV-052).",
    )


def check_release_vram(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P5-13 -- Release VRAM frees every Audio Studio model and returns the
    meter to baseline, from a warm state (an engine resident)."""
    api.wipe(AUDIO_STUDIO_PRODUCT_ID)
    model_manager.get_manager().release_all()
    baseline = api.vram_used_gb()

    job = api.submit(f"{PREFIX}/tts", {"text": "release check", "language": "en"})
    loaded_before = api.models_status().get("loaded_models", [])
    api.release_vram()
    status_after = api.models_status()
    vram_after = api.vram_used_gb()
    ctx.note(vram_after)

    ok_flags = (
        bool(loaded_before) and status_after.get("loaded_models") == []
        and status_after.get("estimated_vram_gb", 1.0) == 0.0
        and vram_after <= baseline + 0.5
    )
    if not ok_flags:
        return bad("P5-13", "Release VRAM returns to baseline",
                   f"loaded_before={loaded_before} after={status_after} vram={vram_after:.2f} "
                   f"baseline={baseline:.2f} job_status={job.get('status')}")
    return ok(
        "P5-13", "Release VRAM returns to baseline",
        f"synthesized with {loaded_before} loaded -> POST /api/vram/release -> nothing resident, "
        f"meter back to {vram_after:.2f}GB (baseline {baseline:.2f}GB)",
        hardware_note="Release VRAM dropping the REAL ~5GB XTTS footprint (or whichever engine "
        "is resident) to baseline is DV-184/DV-191/DV-196/DV-205.",
    )


def check_session_wipe(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P5-14 -- leaving Audio Studio wipes the voice library, every job
    (tts/transcribe/convert/music), and every tab's temp uploads/results: a
    later poll of any job id 404s, the saved voice is gone, and nothing
    survives on disk."""
    api.wipe(AUDIO_STUDIO_PRODUCT_ID)
    model_manager.get_manager().release_all()
    store = session.get_store()

    # A fresh clone: earlier checks' own wipes (P5-06..P5-13, each resetting
    # state) already dropped P5-04's cloned voice, so this check clones its
    # own to prove wiping drops the SAVED VOICE LIBRARY too, not just jobs.
    clone_resp = api.client.post(
        f"{PREFIX}/clone", json={"name": "wipe-check voice", "audio": _wav_data_url(6.0, freq_hz=310.0)}
    )
    clone_resp.raise_for_status()
    wipe_check_voice_id = clone_resp.json()["id"]

    tts_job = api.submit(f"{PREFIX}/tts", {"text": "wipe check", "language": "en"})
    stt_job = api.submit(f"{PREFIX}/transcribe", {"audio": _wav_data_url(1.0)})
    music_job = api.submit(f"{PREFIX}/music", {"prompt": "wipe check tune", "duration": 5.0})
    ctx.note(api.vram_used_gb())

    voices_before = api.client.get(f"{PREFIX}/voices").json()["voices"]
    had_cloned_voice = any(v["id"] == wipe_check_voice_id for v in voices_before)
    temp_dir = store.temp_dir(AUDIO_STUDIO_PRODUCT_ID)
    had_uploads = temp_dir.exists() and any(temp_dir.rglob("*"))
    before_codes = [
        api.client.get(f"{PREFIX}/job/{j['id']}").status_code for j in (tts_job, stt_job, music_job)
    ]

    api.wipe(AUDIO_STUDIO_PRODUCT_ID)
    ctx.note(api.vram_used_gb())

    temp_gone = not temp_dir.exists()
    after_codes = [
        api.client.get(f"{PREFIX}/job/{j['id']}").status_code for j in (tts_job, stt_job, music_job)
    ]
    voices_after = api.client.get(f"{PREFIX}/voices").json()["voices"]
    voice_gone = not any(v["id"] == wipe_check_voice_id for v in voices_after)

    ok_flags = (
        had_cloned_voice and had_uploads and all(c == 200 for c in before_codes) and temp_gone
        and all(c == 404 for c in after_codes) and voice_gone
    )
    if not ok_flags:
        return bad("P5-14", "Session wipe clears recordings/results",
                   f"had_cloned_voice={had_cloned_voice} had_uploads={had_uploads} "
                   f"before_codes={before_codes} temp_gone={temp_gone} after_codes={after_codes} "
                   f"voice_gone={voice_gone}")
    return ok(
        "P5-14", "Session wipe clears recordings/results",
        "a TTS job, a Transcribe job, and a Music job all existed pre-wipe (all pollable, temp "
        "uploads on disk, the cloned voice listed); after leaving Audio Studio the temp folder is "
        "gone, every job poll 404s, and the cloned voice is gone from the library",
        hardware_note="the same wipe on the production machine (nothing survives a page exit) "
        "is DV-209 (mirrors DV-176).",
    )


def check_peak_budget(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P5-15 -- across the whole run, peak VRAM never exceeded this phase's
    own ~2-8GB budget (`dev_phases/PHASE_5_AUDIO_STUDIO.md` header) -- the
    four engines never stack (one at a time, Task 5.6)."""
    peak = ctx.peak_vram_gb
    if peak > VRAM_BUDGET_GB:
        return bad("P5-15", "Peak VRAM stayed within the Phase-5 budget (~2-8GB)",
                   f"peak {peak:.2f}GB exceeded the {VRAM_BUDGET_GB:.0f}GB budget")
    return ok(
        "P5-15", "Peak VRAM stayed within the Phase-5 budget (~2-8GB)",
        f"peak observed across the run: {peak:.2f}GB over {ctx.vram_samples} sample(s) "
        f"(budget {VRAM_BUDGET_GB:.0f}GB) -- XTTS/whisper/RVC/ACE-Step never co-resident",
        hardware_note="real peak VRAM per engine (~4-6GB XTTS, ~2-3GB whisper, ~4GB RVC, <4GB "
        "ACE-Step), confirmed one-at-a-time on nvidia-smi, is DV-184/DV-191/DV-196/DV-205.",
    )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def _build_checks() -> List[Callable]:
    return [
        check_offline_environment,             # P5-01
        check_pane_open_loads_nothing,          # P5-02
        check_tts_all_languages,                # P5-03
        check_clone_voice_and_synthesize,       # P5-04
        check_transcribe,                       # P5-05
        check_convert_speech,                   # P5-06
        check_convert_singing,                  # P5-07
        check_music_instrumental,               # P5-08
        check_music_sung,                       # P5-09
        check_music_vocal_mix,                  # P5-10
        check_engine_swap_one_at_a_time,        # P5-11
        check_idle_unload,                      # P5-12
        check_release_vram,                     # P5-13
        check_session_wipe,                     # P5-14
        check_peak_budget,                      # P5-15
    ]


def _run_one(check: Callable, api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    try:
        return check(api, ctx, log)
    except Exception as exc:  # noqa: BLE001 -- a crashed check is a FAIL, not a stop
        name = check.__name__.replace("check_", "").replace("_", " ")
        return bad("P5-??", name, f"check raised {type(exc).__name__}: {exc}")


def run_checks(api: Api, ctx: Context, log: _LogCapture) -> List[CheckResult]:
    model_manager.get_manager().release_all()
    session.get_store().wipe_all()
    ctx.baseline_vram_gb = api.vram_used_gb()
    ctx.note(ctx.baseline_vram_gb)
    return [_run_one(check, api, ctx, log) for check in _build_checks()]


def print_report(results: List[CheckResult], ctx: Context) -> bool:
    print()
    print("=" * 78)
    print("  OFFLINE AI -- Phase 5 (Audio Studio) offline verification")
    print("  scripts/verify_phase5.py")
    print(f"  EXECUTION_MODE={config.EXECUTION_MODE}  tts={config.component_mode('tts')}  "
          f"whisper={config.component_mode('whisper')}  rvc={config.component_mode('rvc')}  "
          f"music={config.component_mode('music')}")
    print("=" * 78)
    for r in results:
        mark = {"pass": "PASS", "fail": "FAIL"}[r.status]
        print(f"  [{mark}] {r.check_id}  {r.name}")
        if r.detail:
            for line in r.detail.split("\n"):
                print(f"         {line}")
        if r.passed and r.hardware_note:
            print(f"         (real-hardware follow-up: {r.hardware_note})")
    passed = sum(1 for r in results if r.passed)
    failed = sum(1 for r in results if r.failed)
    total = len(results)
    print("-" * 78)
    all_ok = failed == 0
    verdict = "PASS" if all_ok else "FAIL"
    print(f"  PHASE 5 OFFLINE VERIFY: {verdict}  ({passed} passed, {failed} failed / {total} checks)")
    print(f"  Peak VRAM observed: {ctx.peak_vram_gb:.2f}GB / {VRAM_BUDGET_GB:.0f}GB budget "
          f"({ctx.vram_samples} samples)")
    print()
    if config.EXECUTION_MODE != "real":
        print("  NOTE: mock mode -- plumbing + the one-engine-at-a-time swap ORDER + the")
        print("        idle-unload MECHANISM + VRAM ACCOUNTING verified. Re-run with")
        print("        OFFLINE_AI_EXECUTION_MODE=real on the machine (network cable OUT) to")
        print("        confirm DV-180..DV-221.")
    if not all_ok:
        print("  See the FAIL line(s) above.")
    print("=" * 78)
    return all_ok


def main() -> int:
    if config.EXECUTION_MODE != "real":
        resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001

    from backend.main import app  # imported late, after the mode patch above

    model_manager.get_manager().release_all()
    session.get_store().wipe_all()

    print(f"[verify_phase5] booting the app in-process (TestClient) -- "
          f"EXECUTION_MODE={config.EXECUTION_MODE}")
    log_capture, uninstall_log_capture = _install_log_capture()
    try:
        with TestClient(app) as client:
            api = Api(client)
            ctx = Context()
            results = run_checks(api, ctx, log_capture)
            all_ok = print_report(results, ctx)
    finally:
        uninstall_log_capture()
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
