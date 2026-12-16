"""Task 6.8 -- Phase 6 (Atelier) offline verification, automated at the API
level.

The runnable half of the phase-closing offline test. `docs/VERIFY_PHASE6.md`
is the human checklist walked with the network cable OUT; THIS script
automates the API-level checks in that checklist and prints PASS / FAIL per
item.

    python scripts/verify_phase6.py

Boots the FastAPI app IN-PROCESS via `fastapi.testclient.TestClient` --
exactly like `scripts/verify_phase0.py` .. `verify_phase5.py` -- so it needs
no separate server process.

Per `02_DEVELOPMENT_PLAN.md` "Phase 6 -> VRAM: each sub-module sequential,
<=16GB; Offline verify each" + `dev_phases/PHASE_6_ATELIER.md` Task 6.8's own
"Done when": network disconnected -- one end-to-end scenario per sub-module
(course lesson w/ speaking practice; wedding invitation + song; brand concept -> logo marks -> brand kit; clothes
design -> try-on); per-scenario peak VRAM recorded <=16GB; sub-module
switching unloads the predecessor (logs); the honest pronunciation notice
present; Release VRAM -> baseline; wipes clean.

PPT Maker, Dance Coach and Acting Coach were removed on 2026-12-08 (owner
decision), and their scenarios with them. Brand Designer and Clothes
Designer were added the same day (P6-09, P6-10). They run after P6-07
(entering again from the bare picker) and before the P6-08 budget check,
so the original journey and its ids are unchanged. Storyforge Studio was
removed on 2026-12-12 (owner decision) with its scenario, P6-04; the ids
keep their meaning, so P6-04 is retired and P6-05 now switches straight from
Language Teacher to Wedding.

The check ids (P6-xx) map 1:1 to `docs/VERIFY_PHASE6.md`:

    P6-01   Offline environment switches
    P6-02   Atelier picker: every module listed; opening each loads no model
    P6-03   Language Teacher: course + lesson (flashcards + audio) +
            speaking practice, word-level feedback, honest pronunciation
            note present
    P6-05   Switch Language Teacher -> Wedding (log-verified unload +
            session wipe); Wedding: invitation + ~60s song
    P6-06   Release VRAM -> baseline from a warm state
    P6-07   Leaving Atelier (switch to the bare picker) wipes the last
            sub-module's session clean too; every earlier sub-module's
            data and jobs are already gone (progressively wiped by each
            switch above); the whole run is clean at the end
    P6-09   Picker -> Brand Designer: concept (VLM) -> logo marks (Flux,
            the VLM swapped out) -> brand kit (no model) with a zip
    P6-10   Switch Brand Designer -> Clothes Designer (log-verified unload
            + session wipe); photo analysis -> two pieces designed ->
            layered try-on (outline mask, one engine at a time); then
            leaving to the picker wipes it clean too
    P6-08   Peak VRAM stayed <=16GB in EVERY scenario (the per-scenario
            table this doc commits) -- run LAST

Sandbox vs. hardware (`dev_phases/01_SANDBOX_WORKFLOW.md`). In mock mode
(the sandbox default) every check runs for real against the real routing /
Model-Manager / idle-policy / session code paths for every sub-module --
the engine ONE-AT-A-TIME swaps (within a sub-module), the sub-module SWITCH
(unload + wipe hook), the VRAM accounting, and the honest-limit notices are
all genuine. Only each engine's own OUTPUT is mocked: the VLM authors
deterministic-but-schema-valid JSON, Flux/ComfyUI returns placeholder PNGs,
XTTS writes placeholder-tone WAVs, and whisper fabricates a transcript from
`mock_spoken_text`/probed duration. So a green run here proves the plumbing,
the per-scenario orchestration, the switch-triggered unload/wipe, and the
VRAM accounting -- not real course/story/invitation/song QUALITY or real
gigabytes.
Everything that needs the real engines, real weights, real audio/image/
video quality, or `nvidia-smi` is registered in `docs/DEFERRED_VERIFICATION.md`
(Phase-6 rows DV-211..DV-248 from Tasks 6.1-6.7, this task's DV-249+, and
DV-284..DV-289 for Brand Designer and Clothes Designer)
and confirmed by re-running this exact script with
`OFFLINE_AI_EXECUTION_MODE=real` on the production machine with the network
unplugged.

**Real mode** (KI-148; first run on the card 2026-12-16). With an engine real (`OFFLINE_AI_COMPONENT_MODES=vlm=real,...`):

  * each job waits up to `--timeout S` (default 1800 s; 60 s in mock mode), and
    ComfyUI's per-prompt limit is raised to match;
  * the VRAM meter reads the card (NVML), so "nothing loaded" (P6-02, P6-06,
    P6-07, P6-10) is the run's starting reading plus
    `verify_common.IDLE_SLACK_GB` instead of exactly 0.0, and "loaded" is above
    that;
  * P6-03's speaking practice posts `--speech-clip` (a recording of someone
    saying "Hola, ¿cómo estás?") when whisper is real: `mock_spoken_text` is
    honoured only by the mock whisper. Without a clip the speaking step isn't
    run and P6-03 is a SKIP (the course and the lesson media still checked);
  * P6-10's try-on needs a person to dress: with ComfyUI real it uses
    `--person-photo` (a full-body photo, head to feet). Without one the photo is
    a plain coloured picture, in which the real BiRefNet finds nobody, so the
    try-on isn't run and P6-10 is a SKIP (the rest of it still checked);
  * `--out DIR` is accepted for symmetry with the other verify scripts.

Exit code: 0 iff nothing FAILED (a SKIP is not a failure), else 1.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# Allow `python scripts/verify_phase6.py` from the repo root without install.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from backend import config, model_manager, resource_monitor, session  # noqa: E402
from backend.products.atelier import design_jobs  # noqa: E402
from backend.products.atelier import service as atelier_service  # noqa: E402
from backend.products.atelier.language_teacher import jobs as lt_jobs  # noqa: E402
from backend.products.atelier.wedding import jobs as wed_jobs  # noqa: E402
from scripts import verify_common  # noqa: E402

# Peak VRAM budget -- the production card, per Phase 6's own header ("VRAM:
# each sub-module sequential, <=16GB at any moment", `02_DEVELOPMENT_PLAN.md`
# + `dev_phases/PHASE_6_ATELIER.md`).
VRAM_BUDGET_GB = 16.0
JOB_TIMEOUT_S = 60.0  # mock mode; `--timeout` overrides it, real mode defaults to 1800 s
# The engines this script drives, and what this run decided (set by main()).
ENGINES = ("vlm", "comfy", "tts", "whisper", "music")
RUN = verify_common.RunMode(timeout_s=JOB_TIMEOUT_S)

LT_BASE = f"/api/atelier/{config.LANGUAGE_TEACHER_MODULE_ID}"
WED_BASE = f"/api/atelier/{config.WEDDING_MODULE_ID}"
BRAND_BASE = f"/api/atelier/{config.BRAND_MODULE_ID}"
CLOTHES_BASE = f"/api/atelier/{config.CLOTHES_MODULE_ID}"


# ---------------------------------------------------------------------------
# Check result + the running context
# ---------------------------------------------------------------------------


@dataclass
class CheckResult:
    check_id: str
    name: str
    status: str  # "pass" | "fail" | "skip" (real mode only; never a pass)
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


def skip(check_id: str, name: str, detail: str = "") -> CheckResult:
    return CheckResult(check_id, name, "skip", detail)


@dataclass
class Context:
    baseline_vram_gb: Optional[float] = None
    peak_vram_gb: float = 0.0
    vram_samples: int = 0
    scenario_peaks: Dict[str, float] = field(default_factory=dict)
    # ids threaded between checks so the final "wipes clean" pass can
    # confirm every earlier sub-module's resources are really gone.
    course_id: Optional[str] = None
    lt_job_id: Optional[str] = None
    wed_job_id: Optional[str] = None
    plan_id: Optional[str] = None
    brand_job_id: Optional[str] = None
    clothes_job_id: Optional[str] = None
    # The sub-module the journey is currently in (the Release-VRAM and
    # leave-Atelier checks act on whichever one came last).
    current_module: Optional[str] = None

    def note(self, used_gb: float) -> None:
        self.vram_samples += 1
        if used_gb > self.peak_vram_gb:
            self.peak_vram_gb = used_gb


class _LogCapture(logging.Handler):
    """Captures every `offline_ai.*` log record emitted while attached --
    the switch-unload claims (P6-05, P6-07, P6-10) are asserted straight
    from the log lines a real Phase-8 operator would read in the server
    console."""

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


_LOAD_ESTIMATE_RE = re.compile(r"loading '[^']+' via \S+ for product '[^']+' \(est ([\d.]+)GB\)")


def _log_peak_vram_gb(log: _LogCapture) -> float:
    """The TRUE peak for a scenario, read straight from the Model Manager's
    own `_load_locked()` log line -- `"loading '%s' via %s for product '%s'
    (est %.2fGB)"` -- rather than polling `/api/resources` after a job
    completes. A burst-load engine (Flux/ComfyUI) is acquired, used, and
    RELEASED again within a single background-thread job (e.g. "Wedding:
    released Flux after the invitation background"), so a post-completion poll can miss
    its footprint entirely; the load-time log line never can, because the
    Model Manager writes it the instant it decides to load that model --
    exactly what a real Phase-8 operator would read off the server console
    (and would corroborate with `nvidia-smi` at that same moment)."""
    estimates = [float(m.group(1)) for line in log.records for m in [_LOAD_ESTIMATE_RE.search(line)] if m]
    return max(estimates) if estimates else 0.0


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

    def switch(self, *, to_module: Optional[str], from_module: Optional[str]) -> dict:
        response = self.client.post(
            "/api/atelier/switch", json={"to_module": to_module, "from_module": from_module}
        )
        response.raise_for_status()
        return response.json()

    def module_status(self, module_id: str) -> dict:
        response = self.client.get(f"/api/atelier/{module_id}/status")
        response.raise_for_status()
        return response.json()

    def submit(self, jobs_mod, base: str, path: str, payload: dict, *,
               timeout_s: Optional[float] = None) -> dict:
        response = self.client.post(f"{base}{path}", json=payload)
        response.raise_for_status()
        job_id = response.json()["id"]
        finished = jobs_mod.join(job_id, timeout=RUN.timeout_s if timeout_s is None else timeout_s)
        body = self.client.get(f"{base}/job/{job_id}").json()
        if not finished:
            body.setdefault("status", "timeout")
        return body


# ===========================================================================
# The checks (P6-xx), in journey order
# ===========================================================================


def check_offline_environment(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P6-01 -- the offline switches are set; every check here runs purely
    against the in-process app -- nothing makes an outbound network call."""
    import os

    problems: List[str] = []
    for name, want in (("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1")):
        got = os.environ.get(name)
        if got != want:
            problems.append(f"{name}={got!r} (want {want!r})")
    if not os.environ.get("HF_HOME"):
        problems.append("HF_HOME unset")
    if problems:
        return bad("P6-01", "Offline environment", "; ".join(problems))
    return ok(
        "P6-01", "Offline environment",
        f"offline switches set; EXECUTION_MODE={config.EXECUTION_MODE}, "
        f"vlm={config.component_mode('vlm')}, comfy={config.component_mode('comfy')}, "
        f"tts={config.component_mode('tts')}, whisper={config.component_mode('whisper')}, "
        f"music={config.component_mode('music')}",
        hardware_note="the network cable physically OUT + zero outbound requests on "
        "the production machine is DV-249 (mirrors DV-209/DV-176/DV-159/DV-125/DV-068/DV-037).",
    )


def check_picker_loads_nothing(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P6-02 -- the picker lists every sub-module and opening any of them
    loads no model (Task 6.1's own headline check, re-proven here as the
    phase's own entry point)."""
    modules_resp = api.client.get("/api/atelier/modules")
    modules_resp.raise_for_status()
    module_ids = [m["id"] for m in modules_resp.json()]
    problems: List[str] = []
    expected = {m.id for m in atelier_service.SUB_MODULES}
    if set(module_ids) != expected:
        problems.append(f"module ids={module_ids}, expected {sorted(expected)}")
    for module_id in module_ids:
        status = api.module_status(module_id)
        vram = api.vram_used_gb()
        ctx.note(vram)
        if (status["active"] or status["loaded_models"] or status["estimated_vram_gb"] != 0.0
                or not verify_common.vram_idle(vram, ctx.baseline_vram_gb, real=RUN.real)):
            problems.append(f"[{module_id}] status={status} vram={vram}")
    if problems:
        return bad("P6-02", "Atelier picker: every module listed, opening loads nothing", "; ".join(problems))
    return ok(
        "P6-02", "Atelier picker: every module listed, opening loads nothing",
        f"all {len(module_ids)} sub-modules ({sorted(module_ids)}) listed; each reports inactive with nothing "
        f"resident and the VRAM meter at 0.00GB",
    )


def check_language_teacher(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P6-03 -- Language Teacher: author a Spanish A1 course, render one
    lesson (flashcard image + audio), complete one speaking-practice
    exercise with word-level feedback, and confirm the exact honest
    pronunciation note is present."""
    module_id = config.LANGUAGE_TEACHER_MODULE_ID
    log.clear()
    api.switch(to_module=module_id, from_module=None)
    ctx.current_module = module_id
    peak = api.vram_used_gb()
    problems: List[str] = []

    author = api.submit(lt_jobs, LT_BASE, "/author", {"language": "es", "level": "A1", "focus": "travel and greetings"})
    peak = max(peak, api.vram_used_gb())
    if author.get("status") != "complete":
        problems.append(f"author status={author.get('status')} error={author.get('error')}")
    course = (author.get("result") or {}).get("course") or {}
    ctx.course_id = course.get("id")
    ctx.lt_job_id = author.get("id")
    if not ctx.course_id:
        problems.append(f"author result missing course.id: {author.get('result')}")

    media = {}
    if ctx.course_id:
        media_job = api.submit(
            lt_jobs, LT_BASE, "/lesson_media",
            {"course_id": ctx.course_id, "unit_index": 0, "lesson_index": 0},
        )
        peak = max(peak, api.vram_used_gb())
        if media_job.get("status") != "complete":
            problems.append(f"lesson_media status={media_job.get('status')} error={media_job.get('error')}")
        media = media_job.get("result") or {}
        flashcards = media.get("flashcards") or []
        audio = media.get("audio") or []
        if not flashcards or not str(flashcards[0].get("data_url", "")).startswith("data:image/"):
            problems.append(f"expected a flashcard image data_url, got {flashcards[:1]}")
        if not audio or not str(audio[0].get("data_url", "")).startswith("data:audio/"):
            problems.append(f"expected a lesson audio data_url, got {audio[:1]}")
        if media.get("sound_missing"):
            problems.append(f"lesson sound: {media['sound_missing']}")

    # The mock whisper "hears" `mock_spoken_text`; the real one transcribes a
    # recording, so real mode needs --speech-clip or skips the step (KI-148).
    speaking_payload = {"target": "Hola cómo estás", "language": "es"}
    speaking_skipped = ""
    if config.component_mode("whisper") == "real":
        clip = RUN.inputs.get("speech_clip")
        if clip is None:
            speaking_skipped = ("speaking practice not run: real whisper needs a recording "
                                "(--speech-clip, someone saying 'Hola, ¿cómo estás?')")
        else:
            speaking_payload["audio"] = verify_common.audio_data_url(clip)
    else:
        speaking_payload["mock_spoken_text"] = "hola como estas"
    speak_body: dict = {}
    words: list = []
    if not speaking_skipped:
        speaking = api.client.post(f"{LT_BASE}/speaking", json=speaking_payload)
        speaking.raise_for_status()
        speak_body = speaking.json()
        peak = max(peak, api.vram_used_gb())
        words = speak_body.get("words") or []
        if not words or not all("ok" in w for w in words):
            problems.append(f"expected word-level ok flags, got {words}")
        if speak_body.get("note") != config.LANGUAGE_TEACHER_PRONUNCIATION_NOTE:
            problems.append(f"pronunciation note={speak_body.get('note')!r}")

    cfg = api.client.get(f"{LT_BASE}/config").json()
    if cfg.get("pronunciation_note") != config.LANGUAGE_TEACHER_PRONUNCIATION_NOTE:
        problems.append(f"GET /config pronunciation_note={cfg.get('pronunciation_note')!r}")

    peak = max(peak, _log_peak_vram_gb(log))
    ctx.note(peak)
    ctx.scenario_peaks["Language Teacher"] = peak
    if problems:
        return bad("P6-03", "Language Teacher: course + lesson + speaking practice", "; ".join(problems))
    if speaking_skipped:
        return skip(
            "P6-03", "Language Teacher: course + lesson + speaking practice",
            f"authored a Spanish A1 course and rendered its lesson media "
            f"({len(media.get('flashcards') or [])} flashcard(s), "
            f"{len(media.get('audio') or [])} audio clip(s)); {speaking_skipped}; peak VRAM "
            f"{peak:.2f}GB")
    return ok(
        "P6-03", "Language Teacher: course + lesson + speaking practice",
        f"authored a Spanish A1 course ({len(course.get('units') or [])} unit(s)); rendered lesson "
        f"media ({len(media.get('flashcards') or [])} flashcard(s), {len(media.get('audio') or [])} "
        f"audio clip(s)); one speaking-practice attempt scored {speak_body.get('score')} with "
        f"{sum(1 for w in words if w.get('ok'))}/{len(words)} word(s) matched; the honest note is "
        f"present verbatim on both /speaking and /config: {config.LANGUAGE_TEACHER_PRONUNCIATION_NOTE!r}; "
        f"peak VRAM {peak:.2f}GB",
        hardware_note="REAL course-authoring coherence, REAL flashcard art, REAL XTTS narration, and "
        "REAL faster-whisper word-level accuracy are DV-211..DV-218 (Task 6.2).",
    )


def check_wedding(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P6-05 -- switch Language Teacher -> Wedding (log-verified unload +
    session wipe of the predecessor), then one wedding invitation and one ~60s
    first-dance song."""
    prev_module = config.LANGUAGE_TEACHER_MODULE_ID
    module_id = config.WEDDING_MODULE_ID
    log.clear()
    api.switch(to_module=module_id, from_module=prev_module)
    ctx.current_module = module_id
    problems: List[str] = []
    if not log.has("atelier: left", f"'{prev_module}'", f"'{module_id}'", "unload hook fired"):
        problems.append("no atelier switch log line for Language Teacher -> Wedding")
    # The predecessor's session is wiped IMMEDIATELY on switch -- confirm its
    # course is really gone (not just deferred to a later product_left).
    lt_courses = api.client.get(f"{LT_BASE}/courses").json().get("courses", [])
    lt_course_404 = api.client.get(f"{LT_BASE}/course/{ctx.course_id}").status_code if ctx.course_id else None
    lt_job_404 = api.client.get(f"{LT_BASE}/job/{ctx.lt_job_id}").status_code if ctx.lt_job_id else None
    if lt_courses or lt_course_404 != 404 or lt_job_404 != 404:
        problems.append(
            f"Language Teacher session not wiped on switch-out: courses={lt_courses} "
            f"course_get={lt_course_404} job_get={lt_job_404}"
        )

    peak = api.vram_used_gb()
    invitation_job = api.submit(
        wed_jobs, WED_BASE, "/invitation",
        {"couple_names": "Alex & Sam", "date": "June 6, 2026", "venue": "The Garden", "style": "classic"},
    )
    peak = max(peak, api.vram_used_gb())
    if invitation_job.get("status") != "complete":
        problems.append(f"invitation status={invitation_job.get('status')} error={invitation_job.get('error')}")
    invitation = ((invitation_job.get("result") or {}).get("invitation") or {})
    if not str(invitation.get("data_url", "")).startswith("data:image/"):
        problems.append(f"expected an invitation image data_url, got {invitation}")

    song_job = api.submit(wed_jobs, WED_BASE, "/music", {"preset": "first_dance", "duration_s": 60})
    ctx.wed_job_id = song_job.get("id")
    peak = max(peak, api.vram_used_gb())
    if song_job.get("status") != "complete":
        problems.append(f"music status={song_job.get('status')} error={song_job.get('error')}")
    song_result = song_job.get("result") or {}
    song = song_result.get("song") or {}
    duration_s = song_result.get("duration_s")
    if not str(song.get("data_url", "")).startswith("data:audio/"):
        problems.append(f"expected a song audio data_url, got {song}")
    if duration_s is None or not (50.0 <= float(duration_s) <= 70.0):
        problems.append(f"expected a ~60s song, got duration_s={duration_s}")

    peak = max(peak, _log_peak_vram_gb(log))
    ctx.note(peak)
    ctx.scenario_peaks["Wedding"] = peak
    if problems:
        return bad("P6-05", "Switch -> Wedding: invitation + song", "; ".join(problems))
    return ok(
        "P6-05", "Switch -> Wedding: invitation + song", (
            "switch log confirms Language Teacher's unload + session wipe; one 'classic' invitation "
            "rendered (Flux background + Pillow text overlay) and one "
            f"{duration_s:.1f}s first-dance song generated; peak VRAM {peak:.2f}GB"
        ),
        hardware_note="REAL Flux invitation backgrounds, REAL bundled fonts, REAL Image Studio photo "
        "tool reuse, and REAL ACE-Step song quality are DV-233..DV-237 (Task 6.5).",
    )


def check_release_vram(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P6-06 -- Release VRAM frees the resident engine and returns the meter
    to baseline, from a warm state. The Wedding Planner's VLM stays resident
    after a plan job (it is not burst-load), so one plan warms the GPU."""
    baseline_before = api.vram_used_gb()
    warm_job = api.submit(
        wed_jobs, WED_BASE, "/plan",
        {"kind": "checklist", "couple": "Alex & Sam", "date": "June 6, 2026", "notes": "release-vram check"},
    )
    ctx.plan_id = ((warm_job.get("result") or {}).get("plan") or {}).get("id")
    loaded_before = api.models_status().get("loaded_models", [])
    warmed = warm_job.get("status") == "complete" and verify_common.vram_loaded(
        api.vram_used_gb(), ctx.baseline_vram_gb, real=RUN.real)

    api.release_vram()
    status_after = api.models_status()
    # Real mode: wait for the card to drop, and compare with the run's
    # starting reading (KI-148).
    vram_after = verify_common.wait_vram_idle(api.vram_used_gb, ctx.baseline_vram_gb,
                                              real=RUN.real, note=ctx.note)

    ok_flags = (
        warmed and bool(loaded_before) and status_after.get("loaded_models") == []
        and status_after.get("estimated_vram_gb", 1.0) == 0.0
        and verify_common.vram_idle(vram_after,
                                    ctx.baseline_vram_gb if RUN.real else baseline_before,
                                    real=RUN.real, mock_slack_gb=0.5)
    )
    if not ok_flags:
        return bad(
            "P6-06", "Release VRAM returns to baseline",
            f"warmed={warmed} loaded_before={loaded_before} after={status_after} "
            f"vram={vram_after:.2f} baseline_before={baseline_before:.2f} job={warm_job.get('status')} "
            f"error={warm_job.get('error')}",
        )
    return ok(
        "P6-06", "Release VRAM returns to baseline",
        f"authored a wedding checklist with {loaded_before} loaded -> POST /api/vram/release -> nothing "
        f"resident, meter back to {vram_after:.2f}GB (baseline "
        f"{ctx.baseline_vram_gb if RUN.real else baseline_before:.2f}GB)",
        hardware_note="Release VRAM dropping the REAL VLM/Flux/XTTS/whisper footprint to "
        "baseline for each sub-module is part of DV-211..DV-237.",
    )


def check_session_wipe(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P6-07 -- leaving Atelier entirely (switch to the bare picker) wipes
    the LAST sub-module's session too, on top of the progressive wipe
    P6-05 already proved for the earlier one -- so by this point
    the whole journey's data is clean."""
    last = ctx.current_module or config.WEDDING_MODULE_ID
    log.clear()
    api.switch(to_module=None, from_module=last)
    ctx.current_module = None
    problems: List[str] = []
    if not log.has("atelier: left", f"'{last}'", "unload hook fired"):
        problems.append(f"no atelier switch log line for {last} -> (picker)")

    wed_plans = api.client.get(f"{WED_BASE}/plans").json().get("plans", [])
    wed_plan_404 = api.client.get(f"{WED_BASE}/plan/{ctx.plan_id}").status_code if ctx.plan_id else None
    wed_job_404 = api.client.get(f"{WED_BASE}/job/{ctx.wed_job_id}").status_code if ctx.wed_job_id else None
    if wed_plans or (ctx.plan_id and wed_plan_404 != 404) or (ctx.wed_job_id and wed_job_404 != 404):
        problems.append(
            f"Wedding session not wiped: plans={wed_plans} plan_get={wed_plan_404} job_get={wed_job_404}"
        )

    # Every earlier sub-module was already confirmed wiped at its own
    # switch-out point (P6-05); re-confirm it here as the single "wipes
    # clean" closing statement the task's Done-when asks for.
    lt_courses = api.client.get(f"{LT_BASE}/courses").json().get("courses", [])
    if lt_courses:
        problems.append(f"an earlier sub-module still has data: lt_courses={lt_courses}")

    status = model_manager.get_manager().status()
    vram = verify_common.wait_vram_idle(api.vram_used_gb, ctx.baseline_vram_gb,
                                        real=RUN.real, note=ctx.note)
    if (status.get("loaded_models") != []
            or not verify_common.vram_idle(vram, ctx.baseline_vram_gb, real=RUN.real)):
        problems.append(f"expected a clean baseline after the full journey: status={status} vram={vram}")

    if problems:
        return bad("P6-07", "Leaving Atelier wipes clean (every sub-module)", "; ".join(problems))
    return ok(
        "P6-07", "Leaving Atelier wipes clean (every sub-module)",
        f"the last sub-module ({last}) is wiped on switch-out to the bare picker, and every "
        "earlier sub-module's data/jobs (Language Teacher) remains empty from its own "
        "progressive wipe -- nothing survives across the whole journey; nothing resident, VRAM "
        f"meter at {vram:.2f}GB",
        hardware_note="the same wipe on the production machine (nothing survives a page exit) is "
        "DV-249 (mirrors DV-209).",
    )


def _png_data_url(width: int, height: int, colour: Tuple[int, int, int]) -> str:
    """A plain PNG data URL -- the sandbox stand-in for an uploaded photo."""
    import base64
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def check_brand_designer(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P6-09 -- enter Brand Designer from the bare picker, author a brand
    concept (VLM), draw logo marks from its first idea (Flux, with the VLM
    swapped out first: one engine at a time), and build the brand kit from
    the first mark (Pillow only, no model)."""
    module_id = config.BRAND_MODULE_ID
    log.clear()
    api.switch(to_module=module_id, from_module=None)
    ctx.current_module = module_id
    peak = api.vram_used_gb()
    problems: List[str] = []

    concept_job = api.submit(
        design_jobs, BRAND_BASE, "/concept",
        {"product": "small-batch cold brew coffee", "name": "Brewly", "audience": "commuters",
         "moods": ["natural", "premium"], "style": "symbol"},
    )
    ctx.brand_job_id = concept_job.get("id")
    peak = max(peak, api.vram_used_gb())
    if concept_job.get("status") != "complete":
        problems.append(f"concept status={concept_job.get('status')} error={concept_job.get('error')}")
    concept = (concept_job.get("result") or {}).get("concept") or {}
    palette = concept.get("palette") or []
    ideas = concept.get("logo_ideas") or []
    if concept.get("name") != "Brewly":
        problems.append(f"the concept did not keep the brief's name: {concept.get('name')!r}")
    if len(palette) < 2 or not ideas:
        problems.append(f"expected a palette and logo ideas, got palette={palette} ideas={ideas}")
    loaded_after_concept = api.models_status().get("loaded_models", [])
    if loaded_after_concept != [config.BRAND_VLM_KEY]:
        problems.append(f"after the concept expected only the VLM resident, got {loaded_after_concept}")

    candidates: List[dict] = []
    if ideas:
        logos_job = api.submit(
            design_jobs, BRAND_BASE, "/logos",
            {"idea": ideas[0].get("prompt") or ideas[0].get("description") or "a coffee bean",
             "name": "Brewly", "style": "symbol", "moods": ["natural", "premium"],
             "palette": [c["hex"] for c in palette[:3]], "count": 4, "seed": 7},
        )
        peak = max(peak, api.vram_used_gb())
        if logos_job.get("status") != "complete":
            problems.append(f"logos status={logos_job.get('status')} error={logos_job.get('error')}")
        candidates = (logos_job.get("result") or {}).get("candidates") or []
        if len(candidates) != 4 or not all(str(c.get("data_url", "")).startswith("data:image/png")
                                           for c in candidates):
            problems.append(f"expected 4 PNG logo candidates, got {len(candidates)}")
        loaded_after_logos = api.models_status().get("loaded_models", [])
        if loaded_after_logos != [config.BRAND_IMAGE_KEY]:
            problems.append(f"after the logos expected only Flux resident (VLM swapped out), "
                            f"got {loaded_after_logos}")

    kit_files: List[str] = []
    if candidates:
        kit_resp = api.client.post(f"{BRAND_BASE}/kit", json={
            "logo": candidates[0]["data_url"], "name": "Brewly",
            "tagline": concept.get("tagline") or "", "palette": palette,
            "font": concept.get("font") or config.BRAND_DEFAULT_FONT, "voice": concept.get("voice") or "",
            "product_photo": _png_data_url(800, 600, (205, 190, 170)),
        })
        if kit_resp.status_code != 200:
            problems.append(f"kit HTTP {kit_resp.status_code}: {kit_resp.text[:200]}")
        else:
            kit = kit_resp.json()
            kit_files = [f["filename"] for f in kit.get("files") or []]
            want = {"logo_mark.png", "logo_horizontal.png", "app_icon.png", "palette.png",
                    "business_card.png", "brand_sheet.png", "product_mockup.jpg", "brand.json"}
            if not want <= set(kit_files):
                problems.append(f"kit is missing {sorted(want - set(kit_files))}")
            if not str((kit.get("zip") or {}).get("data_url", "")).startswith("data:application/zip"):
                problems.append("kit has no zip download")

    peak = max(peak, _log_peak_vram_gb(log))
    ctx.note(peak)
    ctx.scenario_peaks["Brand Designer"] = peak
    if problems:
        return bad("P6-09", "Brand Designer: concept + logo marks + brand kit", "; ".join(problems))
    return ok(
        "P6-09", "Brand Designer: concept + logo marks + brand kit", (
            f"a brand concept for 'Brewly' with {len(palette)} colour(s) and {len(ideas)} logo idea(s) "
            "(VLM only resident); 4 logo marks drawn with the VLM swapped out for Flux; a brand kit of "
            f"{len(kit_files)} file(s) plus a zip built with no model loaded; peak VRAM {peak:.2f}GB"
        ),
        hardware_note="REAL concept quality, REAL text-free Flux marks and the kit's fonts on the "
        "production machine are DV-284..DV-286.",
    )


def check_clothes_designer(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P6-10 -- switch Brand Designer -> Clothes Designer (log-verified
    unload + session wipe), read a full-body photo (VLM), design a top and
    a bottom (Flux), try both on the photo (body outline -> CatVTON per
    piece -> 2x upscale, one engine at a time), then leave to the picker
    and confirm this sub-module is wiped too."""
    prev_module = config.BRAND_MODULE_ID
    module_id = config.CLOTHES_MODULE_ID
    log.clear()
    api.switch(to_module=module_id, from_module=prev_module)
    ctx.current_module = module_id
    problems: List[str] = []
    if not log.has("atelier: left", f"'{prev_module}'", f"'{module_id}'", "unload hook fired"):
        problems.append("no atelier switch log line for Brand Designer -> Clothes Designer")
    if ctx.brand_job_id and api.client.get(f"{BRAND_BASE}/job/{ctx.brand_job_id}").status_code != 404:
        problems.append("Brand Designer session not wiped on switch-out (its concept job is still there)")

    # The mock engines accept any picture as the person; the real BiRefNet needs
    # somebody in it, so real mode needs --person-photo or skips the try-on.
    person = RUN.inputs.get("person_photo")
    photo = (verify_common.file_data_url(person) if person is not None
             else _png_data_url(240, 480, (150, 110, 90)))
    tryon_skipped = ("" if person is not None or config.component_mode("comfy") != "real" else
                     "try-on not run: real engines need a person in the photo (--person-photo, "
                     "a full-body photo)")
    peak = api.vram_used_gb()
    analyze_job = api.submit(design_jobs, CLOTHES_BASE, "/analyze", {"photo": photo})
    peak = max(peak, api.vram_used_gb())
    if analyze_job.get("status") != "complete":
        problems.append(f"analyze status={analyze_job.get('status')} error={analyze_job.get('error')}")
    analysis = (analyze_job.get("result") or {}).get("analysis") or {}
    if not analysis.get("suggestions"):
        problems.append(f"expected styling suggestions from the photo analysis, got {analysis}")

    design_job = api.submit(design_jobs, CLOTHES_BASE, "/design", {
        "pieces": [{"piece": "top", "options": {"neckline": "v-neck", "sleeve": "short sleeves"},
                    "colour": "sage green"},
                   {"piece": "bottom", "options": {"type": "trousers", "cut": "wide-leg"}, "colour": "navy"}],
        "cut": "unisex", "occasion": "everyday", "style": "classic", "variants": 2, "seed": 5,
    })
    ctx.clothes_job_id = design_job.get("id")
    peak = max(peak, api.vram_used_gb())
    if design_job.get("status") != "complete":
        problems.append(f"design status={design_job.get('status')} error={design_job.get('error')}")
    pieces = (design_job.get("result") or {}).get("pieces") or []
    if [p.get("piece") for p in pieces] != ["top", "bottom"] or not all(len(p.get("variants") or []) == 2
                                                                     for p in pieces):
        problems.append(f"expected a top and a bottom with 2 variants each, got "
                        f"{[(p.get('piece'), len(p.get('variants') or [])) for p in pieces]}")

    steps: List[dict] = []
    tryon_meta: dict = {}
    if len(pieces) == 2 and not tryon_skipped:
        tryon_job = api.submit(design_jobs, CLOTHES_BASE, "/tryon", {
            "photo": photo, "mask_mode": "outline", "upscale": True,
            "garments": [{"piece": p["piece"], "image": p["variants"][0]["data_url"],
                          "description": p.get("description", "")} for p in pieces],
        })
        peak = max(peak, api.vram_used_gb())
        if tryon_job.get("status") != "complete":
            problems.append(f"tryon status={tryon_job.get('status')} error={tryon_job.get('error')}")
        result = tryon_job.get("result") or {}
        tryon_meta = tryon_job.get("meta") or {}
        steps = result.get("steps") or []
        if [s.get("piece") for s in steps] != ["bottom", "top"]:
            problems.append(f"expected the bottom tried on before the top, got {[s.get('piece') for s in steps]}")
        if not all(s.get("mask_source") == "outline" for s in steps):
            problems.append(f"expected outline masks (KI-049), got {[s.get('mask_source') for s in steps]}")
        want_order = [config.CLOTHES_OUTLINE_KEY, config.CLOTHES_TRYON_KEY, config.CLOTHES_UPSCALE_KEY]
        if tryon_meta.get("model_order") != want_order:
            problems.append(f"expected model order {want_order}, got {tryon_meta.get('model_order')}")
        if not str((result.get("image") or {}).get("data_url", "")).startswith("data:image/png"):
            problems.append("the try-on returned no final image")

    peak = max(peak, _log_peak_vram_gb(log))
    ctx.note(peak)
    ctx.scenario_peaks["Clothes Designer"] = peak

    # Leave Atelier again: this sub-module's session goes too.
    log.clear()
    api.switch(to_module=None, from_module=module_id)
    ctx.current_module = None
    if not log.has("atelier: left", f"'{module_id}'", "unload hook fired"):
        problems.append(f"no atelier switch log line for {module_id} -> (picker)")
    if ctx.clothes_job_id and api.client.get(f"{CLOTHES_BASE}/job/{ctx.clothes_job_id}").status_code != 404:
        problems.append("Clothes Designer session not wiped on leaving Atelier")
    status = model_manager.get_manager().status()
    vram = verify_common.wait_vram_idle(api.vram_used_gb, ctx.baseline_vram_gb,
                                        real=RUN.real, note=ctx.note)
    if (status.get("loaded_models") != []
            or not verify_common.vram_idle(vram, ctx.baseline_vram_gb, real=RUN.real)):
        problems.append(f"expected a clean baseline after leaving: status={status} vram={vram}")

    if problems:
        return bad("P6-10", "Switch -> Clothes Designer: design + try-on", "; ".join(problems))
    if tryon_skipped:
        return skip(
            "P6-10", "Switch -> Clothes Designer: design + try-on",
            f"photo analysis and two designed pieces checked, the session wiped on leaving; "
            f"{tryon_skipped}; peak VRAM {peak:.2f}GB")
    return ok(
        "P6-10", "Switch -> Clothes Designer: design + try-on", (
            "switch log confirms Brand Designer's unload + session wipe; the photo read by the VLM "
            f"({len(analysis.get('suggestions') or [])} suggestion(s)); a top and a bottom designed with "
            f"2 variants each; both tried on in order {[s.get('piece') for s in steps]} with outline masks, "
            f"engines {tryon_meta.get('model_order')} one at a time; leaving to the picker wipes it, "
            f"VRAM back to {vram:.2f}GB; peak VRAM {peak:.2f}GB"
        ),
        hardware_note="REAL photo-analysis quality and neutrality, REAL garment designs and the REAL "
        "layered CatVTON try-on with the outline mask are DV-287..DV-289.",
    )


def check_peak_budget(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P6-08 -- EVERY scenario's own peak VRAM stayed within the 16GB
    budget, and the run's overall peak did too (Task 6.8's "per-scenario
    peak VRAM recorded <=16GB")."""
    problems: List[str] = []
    lines = []
    for name, peak in ctx.scenario_peaks.items():
        lines.append(f"{name}: {peak:.2f}GB")
        if peak > VRAM_BUDGET_GB:
            problems.append(f"{name} peaked at {peak:.2f}GB > {VRAM_BUDGET_GB:.0f}GB budget")
    if ctx.peak_vram_gb > VRAM_BUDGET_GB:
        problems.append(f"overall run peaked at {ctx.peak_vram_gb:.2f}GB > {VRAM_BUDGET_GB:.0f}GB budget")
    expected = {"Language Teacher", "Wedding", "Brand Designer", "Clothes Designer"}
    missing = expected - set(ctx.scenario_peaks)
    if missing:
        problems.append(f"missing recorded scenario peak(s) for: {sorted(missing)}")
    if problems:
        return bad("P6-08", "Peak VRAM stayed <=16GB in EVERY scenario", "; ".join(problems))
    return ok(
        "P6-08", "Peak VRAM stayed <=16GB in EVERY scenario",
        "per-scenario peak VRAM: " + "; ".join(lines) + f"; overall run peak {ctx.peak_vram_gb:.2f}GB "
        f"over {ctx.vram_samples} sample(s) (budget {VRAM_BUDGET_GB:.0f}GB) -- no two sub-modules' "
        "engines ever co-resident",
        hardware_note="the real per-scenario peak VRAM on the production card, confirmed via "
        "nvidia-smi against this exact table, is DV-250.",
    )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def _build_checks() -> List[Callable]:
    return [
        check_offline_environment,      # P6-01
        check_picker_loads_nothing,     # P6-02
        check_language_teacher,         # P6-03
        check_wedding,                  # P6-05
        check_release_vram,             # P6-06
        check_session_wipe,             # P6-07
        check_brand_designer,           # P6-09
        check_clothes_designer,         # P6-10
        check_peak_budget,              # P6-08 (last: it reads every scenario's peak)
    ]


def _run_one(check: Callable, api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    try:
        return check(api, ctx, log)
    except Exception as exc:  # noqa: BLE001 -- a crashed check is a FAIL, not a stop
        name = check.__name__.replace("check_", "").replace("_", " ")
        return bad("P6-??", name, f"check raised {type(exc).__name__}: {exc}")


def run_checks(api: Api, ctx: Context, log: _LogCapture) -> List[CheckResult]:
    model_manager.get_manager().release_all()
    session.get_store().wipe_all()
    ctx.baseline_vram_gb = api.vram_used_gb()
    ctx.note(ctx.baseline_vram_gb)
    return [_run_one(check, api, ctx, log) for check in _build_checks()]


def print_report(results: List[CheckResult], ctx: Context) -> bool:
    print()
    print("=" * 78)
    print("  OFFLINE AI -- Phase 6 (Atelier) offline verification")
    print("  scripts/verify_phase6.py")
    print(f"  EXECUTION_MODE={config.EXECUTION_MODE}  vlm={config.component_mode('vlm')}  "
          f"comfy={config.component_mode('comfy')}  tts={config.component_mode('tts')}  "
          f"whisper={config.component_mode('whisper')}  music={config.component_mode('music')}  "
          f"run={RUN.label()}")
    print("=" * 78)
    for r in results:
        mark = {"pass": "PASS", "fail": "FAIL", "skip": "SKIP"}[r.status]
        print(f"  [{mark}] {r.check_id}  {r.name}")
        if r.detail:
            for line in r.detail.split("\n"):
                print(f"         {line}")
        if r.passed and r.hardware_note:
            print(f"         (real-hardware follow-up: {r.hardware_note})")
    passed = sum(1 for r in results if r.passed)
    failed = sum(1 for r in results if r.failed)
    skipped = sum(1 for r in results if r.status == "skip")
    total = len(results)
    print("-" * 78)
    all_ok = failed == 0
    verdict = "PASS" if all_ok else "FAIL"
    print(f"  PHASE 6 OFFLINE VERIFY: {verdict}  ({passed} passed, "
          f"{f'{skipped} skipped, ' if skipped else ''}{failed} failed / {total} checks)")
    print(f"  Peak VRAM observed: {ctx.peak_vram_gb:.2f}GB / {VRAM_BUDGET_GB:.0f}GB budget "
          f"({ctx.vram_samples} samples)")
    if ctx.scenario_peaks:
        print("  Per-scenario peak VRAM:")
        for name, peak in ctx.scenario_peaks.items():
            print(f"    - {name}: {peak:.2f}GB")
    print()
    if not RUN.real:
        print("  NOTE: mock mode -- plumbing + the per-sub-module scenarios + the")
        print("        switch-triggered unload/wipe MECHANISM + VRAM ACCOUNTING verified.")
        print("        Re-run with OFFLINE_AI_EXECUTION_MODE=real on the machine (network")
        print("        cable OUT) to confirm DV-211..DV-250 and DV-284..DV-289.")
    if not all_ok:
        print("  See the FAIL line(s) above.")
    print("=" * 78)
    return all_ok


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    verify_common.add_arguments(parser, mock_timeout_s=JOB_TIMEOUT_S)
    parser.add_argument("--speech-clip", type=Path, default=None, metavar="P",
                        help="P6-03 with whisper real: a recording of someone saying "
                        "'Hola, ¿cómo estás?' (wav, mp3, ...)")
    parser.add_argument("--person-photo", type=Path, default=None, metavar="P",
                        help="P6-10 with ComfyUI real: a full-body photo of one person, head to feet")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    global RUN
    args = parse_args(argv)
    RUN = verify_common.run_mode(args, engines=ENGINES, mock_timeout_s=JOB_TIMEOUT_S,
                                 inputs={"speech_clip": args.speech_clip,
                                         "person_photo": args.person_photo})
    verify_common.raise_comfy_execution_timeout(config, RUN.timeout_s)
    # The no-GPU meter (the Model Manager's estimate) only when every engine
    # here is a mock; with one real, the meter reads the card (KI-148).
    if not RUN.real:
        resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001

    from backend.main import app  # imported late, after the mode patch above

    model_manager.get_manager().release_all()
    session.get_store().wipe_all()

    print(f"[verify_phase6] booting the app in-process (TestClient) -- "
          f"EXECUTION_MODE={config.EXECUTION_MODE}, run {RUN.label()}, "
          f"job limit {RUN.timeout_s:.0f}s", flush=True)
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
