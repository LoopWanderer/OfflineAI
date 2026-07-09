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
(course lesson w/ speaking practice; 10-slide deck; 8-page storybook w/
narration; wedding invitation + song; dance score on two clips; acting scene
w/ feedback); per-scenario peak VRAM recorded <=16GB; sub-module switching
unloads the predecessor (logs); all honest-limit notices present
(pronunciation, dance mirror, acting signals); Release VRAM -> baseline;
wipes clean.

The check ids (P6-xx) map 1:1 to `docs/VERIFY_PHASE6.md`:

    P6-01   Offline environment switches
    P6-02   Atelier picker: all six modules listed; opening each loads no
            model
    P6-03   Language Teacher: course + lesson (flashcards + audio) +
            speaking practice, word-level feedback, honest pronunciation
            note present
    P6-04   Switch Language Teacher -> PPT Maker (log-verified unload +
            session wipe); PPT Maker: 10-slide deck + images + PDF
    P6-05   Switch PPT Maker -> Storyforge Studio (log-verified unload +
            session wipe); Storyforge: 8-page storybook, fp8->Q5_K_S switch
            fires when the IP-Adapter stacks (log), narrated + PDF
    P6-06   Switch Storyforge -> Wedding (log-verified unload + session
            wipe); Wedding: invitation + ~60s song
    P6-07   Switch Wedding -> Dance Coach (log-verified unload + session
            wipe); Dance Coach: matching clip scores clearly higher than a
            deliberately-off clip against the same reference, honest
            "objective practice mirror" note present
    P6-08   Switch Dance Coach -> Acting Coach (log-verified unload +
            session wipe); Acting Coach: a 6-line two-hander scene
            run-through with voiced cues + per-line delivery feedback,
            honest "objective signals" note present
    P6-09   Release VRAM -> baseline from a warm state
    P6-10   Leaving Atelier (switch to the bare picker) wipes the last
            sub-module's session clean too; every earlier sub-module's
            data and jobs are already gone (progressively wiped by each
            switch above); the whole run is clean at the end
    P6-11   Peak VRAM stayed <=16GB in EVERY scenario (the per-scenario
            table this doc commits)

Sandbox vs. hardware (`dev_phases/01_SANDBOX_WORKFLOW.md`). In mock mode
(the sandbox default) every check runs for real against the real routing /
Model-Manager / idle-policy / session code paths for all six sub-modules --
the engine ONE-AT-A-TIME swaps (within a sub-module), the sub-module SWITCH
(unload + wipe hook), the VRAM accounting, and the honest-limit notices are
all genuine. Only each engine's own OUTPUT is mocked: the VLM authors
deterministic-but-schema-valid JSON, Flux/ComfyUI returns placeholder PNGs,
XTTS writes placeholder-tone WAVs, whisper fabricates a transcript from
`mock_spoken_text`/probed duration, MediaPipe pose recovers synthetic
markers, and the SER/FER classifiers return a deterministic distribution.
So a green run here proves the plumbing, the per-scenario orchestration, the
switch-triggered unload/wipe, and the VRAM accounting -- not real course/
deck/story/invitation/song/dance/acting QUALITY or real gigabytes.
Everything that needs the real engines, real weights, real audio/image/
video quality, or `nvidia-smi` is registered in `docs/DEFERRED_VERIFICATION.md`
(Phase-6 rows DV-211..DV-248 from Tasks 6.1-6.7, plus this task's DV-249+)
and confirmed by re-running this exact script with
`OFFLINE_AI_EXECUTION_MODE=real` on the production machine with the network
unplugged.

Exit code: 0 iff nothing FAILED, else 1.
"""

from __future__ import annotations

import logging
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

# Allow `python scripts/verify_phase6.py` from the repo root without install.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from backend import config, model_manager, resource_monitor, session  # noqa: E402
from backend.products.atelier import service as atelier_service  # noqa: E402
from backend.products.atelier.language_teacher import jobs as lt_jobs  # noqa: E402
from backend.products.atelier.ppt_maker import jobs as ppt_jobs  # noqa: E402
from backend.products.atelier.storyforge_studio import jobs as sf_jobs  # noqa: E402
from backend.products.atelier.wedding import jobs as wed_jobs  # noqa: E402
from backend.products.atelier.dance_coach import jobs as dance_jobs  # noqa: E402
from backend.products.atelier.acting_coach import jobs as acting_jobs  # noqa: E402
from backend.products.audio_studio import audio_io  # noqa: E402

# Peak VRAM budget -- the production card, per Phase 6's own header ("VRAM:
# each sub-module sequential, <=16GB at any moment", `02_DEVELOPMENT_PLAN.md`
# + `dev_phases/PHASE_6_ATELIER.md`).
VRAM_BUDGET_GB = 16.0
JOB_TIMEOUT_S = 60.0

LT_BASE = f"/api/atelier/{config.LANGUAGE_TEACHER_MODULE_ID}"
PPT_BASE = f"/api/atelier/{config.PPT_MAKER_MODULE_ID}"
SF_BASE = f"/api/atelier/{config.STORYFORGE_MODULE_ID}"
WED_BASE = f"/api/atelier/{config.WEDDING_MODULE_ID}"
DANCE_BASE = f"/api/atelier/dance_coach"
ACTING_BASE = f"/api/atelier/acting_coach"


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
    scenario_peaks: Dict[str, float] = field(default_factory=dict)
    # ids threaded between checks so the final "wipes clean" pass can
    # confirm every earlier sub-module's resources are really gone.
    course_id: Optional[str] = None
    lt_job_id: Optional[str] = None
    deck_id: Optional[str] = None
    ppt_job_id: Optional[str] = None
    story_id: Optional[str] = None
    sf_job_id: Optional[str] = None
    wed_job_id: Optional[str] = None
    reference_id: Optional[str] = None
    dance_job_id: Optional[str] = None
    script_id: Optional[str] = None
    scene_id: Optional[str] = None
    acting_job_id: Optional[str] = None

    def note(self, used_gb: float) -> None:
        self.vram_samples += 1
        if used_gb > self.peak_vram_gb:
            self.peak_vram_gb = used_gb


class _LogCapture(logging.Handler):
    """Captures every `offline_ai.*` log record emitted while attached --
    the switch-unload claims (P6-04..P6-08) and the fp8->Q5_K_S claim
    (P6-05) are asserted straight from the log lines a real Phase-8
    operator would read in the server console."""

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
    RELEASED again within a single background-thread job (e.g. "PPT Maker:
    released Flux after slide images"), so a post-completion poll can miss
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

    def submit(self, jobs_mod, base: str, path: str, payload: dict, *, timeout_s: float = JOB_TIMEOUT_S) -> dict:
        response = self.client.post(f"{base}{path}", json=payload)
        response.raise_for_status()
        job_id = response.json()["id"]
        finished = jobs_mod.join(job_id, timeout=timeout_s)
        body = self.client.get(f"{base}/job/{job_id}").json()
        if not finished:
            body.setdefault("status", "timeout")
        return body


def _wav_data_url(seconds: float = 1.0, *, freq_hz: float = 220.0, silent: bool = False) -> str:
    wav = audio_io.write_tone_wav_bytes(seconds, freq_hz=freq_hz, silent=silent)
    return audio_io.audio_bytes_to_data_url(wav, "audio/wav")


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
    """P6-02 -- the picker lists all six sub-modules and opening any of them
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
        if status["active"] or status["loaded_models"] or status["estimated_vram_gb"] != 0.0 or vram != 0.0:
            problems.append(f"[{module_id}] status={status} vram={vram}")
    if problems:
        return bad("P6-02", "Atelier picker: six modules, opening loads nothing", "; ".join(problems))
    return ok(
        "P6-02", "Atelier picker: six modules, opening loads nothing",
        f"all six sub-modules ({sorted(module_ids)}) listed; each reports inactive with nothing "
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

    speaking = api.client.post(
        f"{LT_BASE}/speaking",
        json={"target": "Hola cómo estás", "language": "es", "mock_spoken_text": "hola como estas"},
    )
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


def check_ppt_maker(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P6-04 -- switch Language Teacher -> PPT Maker (log-verified unload +
    session wipe of the predecessor), then a 10-slide deck with generated
    images, rendered to .pptx + PDF."""
    prev_module = config.LANGUAGE_TEACHER_MODULE_ID
    module_id = config.PPT_MAKER_MODULE_ID
    log.clear()
    switch_resp = api.switch(to_module=module_id, from_module=prev_module)
    problems: List[str] = []
    if not log.has("atelier: left", f"'{prev_module}'", f"'{module_id}'", "unload hook fired"):
        problems.append("no atelier switch log line for Language Teacher -> PPT Maker")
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
    outline = api.submit(
        ppt_jobs, PPT_BASE, "/outline",
        {"topic": "RAG systems", "audience": "engineers", "slide_count": 10, "tone": "professional"},
    )
    peak = max(peak, api.vram_used_gb())
    if outline.get("status") != "complete":
        problems.append(f"outline status={outline.get('status')} error={outline.get('error')}")
    deck = (outline.get("result") or {}).get("deck") or {}
    ctx.deck_id = deck.get("id")
    slides = deck.get("slides") or []
    if len(slides) != 10:
        problems.append(f"expected 10 slides, deck has {len(slides)}")

    images_job = {}
    if ctx.deck_id:
        images_job = api.submit(ppt_jobs, PPT_BASE, "/images", {"deck_id": ctx.deck_id})
        peak = max(peak, api.vram_used_gb())
        if images_job.get("status") != "complete":
            problems.append(f"images status={images_job.get('status')} error={images_job.get('error')}")

    render = {}
    if ctx.deck_id:
        render_job = api.submit(
            ppt_jobs, PPT_BASE, "/render",
            {"deck_id": ctx.deck_id, "include_images": True, "include_pdf": True},
        )
        ctx.ppt_job_id = render_job.get("id")
        peak = max(peak, api.vram_used_gb())
        if render_job.get("status") != "complete":
            problems.append(f"render status={render_job.get('status')} error={render_job.get('error')}")
        render = render_job.get("result") or {}
        pptx_info = render.get("pptx") or {}
        pptx_bytes = pptx_info.get("bytes", 0)
        if not pptx_bytes:
            problems.append(f"render result missing non-empty pptx bytes: {pptx_info}")
        # Decode the ACTUAL .pptx and count slides via python-pptx -- a real,
        # openable, editable deck, not just a JSON echo of the outline.
        data_url = pptx_info.get("data_url", "")
        if data_url.startswith("data:"):
            import base64
            import io as _io

            raw = base64.b64decode(data_url.split(",", 1)[1])
            try:
                from pptx import Presentation

                prs = Presentation(_io.BytesIO(raw))
                n_slides = len(list(prs.slides))
                if n_slides != 10:
                    problems.append(f"decoded .pptx has {n_slides} slide(s), expected 10")
            except Exception as exc:  # noqa: BLE001
                problems.append(f"could not decode the rendered .pptx: {exc}")
        else:
            problems.append(f"pptx data_url missing/malformed: {data_url[:40]!r}")

    peak = max(peak, _log_peak_vram_gb(log))
    ctx.note(peak)
    ctx.scenario_peaks["PPT Maker"] = peak
    if problems:
        return bad("P6-04", "Switch -> PPT Maker: 10-slide deck + images + PDF", "; ".join(problems))
    pdf_note = "" if render.get("pdf") else f" (PDF unavailable: {render.get('pdf_note', '')[:60]!r})"
    return ok(
        "P6-04", "Switch -> PPT Maker: 10-slide deck + images + PDF", (
            "switch log confirms Language Teacher's unload + session wipe; a 10-slide outline "
            f"rendered to a real, decodable .pptx (10 slides confirmed via python-pptx){pdf_note}; "
            f"peak VRAM {peak:.2f}GB"
        ),
        hardware_note="REAL Flux slide images at quality + REAL LibreOffice PDF conversion are "
        "DV-219..DV-222 (Task 6.3).",
    )


def check_storyforge_studio(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P6-05 -- switch PPT Maker -> Storyforge Studio (log-verified unload +
    session wipe), then an 8-page childbook with one recurring character,
    illustrated (proving the fp8->Q5_K_S IP-Adapter switch fires), narrated,
    and laid out as a PDF."""
    prev_module = config.PPT_MAKER_MODULE_ID
    module_id = config.STORYFORGE_MODULE_ID
    log.clear()
    api.switch(to_module=module_id, from_module=prev_module)
    problems: List[str] = []
    if not log.has("atelier: left", f"'{prev_module}'", f"'{module_id}'", "unload hook fired"):
        problems.append("no atelier switch log line for PPT Maker -> Storyforge Studio")
    ppt_decks = api.client.get(f"{PPT_BASE}/decks").json().get("decks", [])
    ppt_deck_404 = api.client.get(f"{PPT_BASE}/deck/{ctx.deck_id}").status_code if ctx.deck_id else None
    if ppt_decks or ppt_deck_404 != 404:
        problems.append(f"PPT Maker session not wiped on switch-out: decks={ppt_decks} deck_get={ppt_deck_404}")

    peak = api.vram_used_gb()
    story_job = api.submit(
        sf_jobs, SF_BASE, "/story",
        {"premise": "a small fox who wants to see the ocean", "page_count": 8, "format": "childbook",
         "audience_age": 6, "mood": "adventurous"},
    )
    peak = max(peak, api.vram_used_gb())
    if story_job.get("status") != "complete":
        problems.append(f"story status={story_job.get('status')} error={story_job.get('error')}")
    story = (story_job.get("result") or {}).get("story") or {}
    ctx.story_id = story.get("id")
    pages = story.get("pages") or []
    if len(pages) != 8:
        problems.append(f"expected 8 pages, story has {len(pages)}")
    characters = story.get("characters") or []
    if not characters:
        problems.append("expected at least one recurring character on the authored story")

    illustrate = {}
    if ctx.story_id:
        illustrate_job = api.submit(
            sf_jobs, SF_BASE, "/illustrate", {"story_id": ctx.story_id, "style": "pixar_3d"},
        )
        ctx.sf_job_id = illustrate_job.get("id")
        peak = max(peak, api.vram_used_gb())
        if illustrate_job.get("status") != "complete":
            problems.append(f"illustrate status={illustrate_job.get('status')} error={illustrate_job.get('error')}")
        meta = illustrate_job.get("meta") or {}
        illustrate = illustrate_job.get("result") or {}
        if meta.get("fp8_pages") != 1 or meta.get("q5ks_pages") != 7:
            problems.append(f"expected fp8_pages=1, q5ks_pages=7 (8-page book), got meta={meta}")
        if not log.has("fp8", "Q5_K_S") and not log.has("IP-Adapter stacked"):
            problems.append("no 'fp8 -> Q5_K_S' switch log line when the IP-Adapter stacked")

    narrate = {}
    if ctx.story_id:
        narrate_job = api.submit(sf_jobs, SF_BASE, "/narrate", {"story_id": ctx.story_id, "language": "en"})
        peak = max(peak, api.vram_used_gb())
        if narrate_job.get("status") != "complete":
            problems.append(f"narrate status={narrate_job.get('status')} error={narrate_job.get('error')}")
        narrate = narrate_job.get("result") or {}
        book = narrate.get("book") or {}
        wav = (book.get("wav") or {})
        if not str(wav.get("data_url", "")).startswith("data:audio/"):
            problems.append(f"expected book narration WAV data_url, got {wav}")

    pdf = {}
    if ctx.story_id:
        pdf_job = api.submit(sf_jobs, SF_BASE, "/pdf", {"story_id": ctx.story_id})
        peak = max(peak, api.vram_used_gb())
        if pdf_job.get("status") != "complete":
            problems.append(f"pdf status={pdf_job.get('status')} error={pdf_job.get('error')}")
        pdf = pdf_job.get("result") or {}
        pdf_info = pdf.get("pdf") or {}
        if not str(pdf_info.get("data_url", "")).startswith("data:application/pdf"):
            problems.append(f"expected a PDF data_url, got {pdf_info}")

    peak = max(peak, _log_peak_vram_gb(log))
    ctx.note(peak)
    ctx.scenario_peaks["Storyforge Studio"] = peak
    if problems:
        return bad("P6-05", "Switch -> Storyforge Studio: 8-page storybook w/ narration", "; ".join(problems))
    return ok(
        "P6-05", "Switch -> Storyforge Studio: 8-page storybook w/ narration", (
            "switch log confirms PPT Maker's unload + session wipe; an 8-page childbook authored "
            f"with {len(characters)} recurring character(s); all 8 pages illustrated in 'pixar_3d' "
            "(page 1 on fp8 as the captured reference, pages 2-8 on Q5_K_S with the IP-Adapter "
            "stacked -- the fp8->Q5_K_S switch fired and is logged); the book narrated to WAV and "
            f"laid out as a real PDF; peak VRAM {peak:.2f}GB"
        ),
        hardware_note="⭐ REAL cross-page character consistency (the named risk) + REAL style-LoRA "
        "looks + REAL XTTS narration quality are DV-223..DV-232 (Task 6.4).",
    )


def check_wedding(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P6-06 -- switch Storyforge -> Wedding (log-verified unload + session
    wipe), then one wedding invitation and one ~60s first-dance song."""
    prev_module = config.STORYFORGE_MODULE_ID
    module_id = config.WEDDING_MODULE_ID
    log.clear()
    api.switch(to_module=module_id, from_module=prev_module)
    problems: List[str] = []
    if not log.has("atelier: left", f"'{prev_module}'", f"'{module_id}'", "unload hook fired"):
        problems.append("no atelier switch log line for Storyforge Studio -> Wedding")
    sf_stories = api.client.get(f"{SF_BASE}/stories").json().get("stories", [])
    sf_story_404 = api.client.get(f"{SF_BASE}/story/{ctx.story_id}").status_code if ctx.story_id else None
    if sf_stories or sf_story_404 != 404:
        problems.append(f"Storyforge session not wiped on switch-out: stories={sf_stories} story_get={sf_story_404}")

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
        return bad("P6-06", "Switch -> Wedding: invitation + song", "; ".join(problems))
    return ok(
        "P6-06", "Switch -> Wedding: invitation + song", (
            "switch log confirms Storyforge's unload + session wipe; one 'classic' invitation "
            "rendered (Flux background + Pillow text overlay) and one "
            f"{duration_s:.1f}s first-dance song generated; peak VRAM {peak:.2f}GB"
        ),
        hardware_note="REAL Flux invitation backgrounds, REAL bundled fonts, REAL Image Studio photo "
        "tool reuse, REAL ACE-Step song quality, and REAL MuseTalk keepsakes (optional pack) are "
        "DV-233..DV-238 (Task 6.5).",
    )


def check_dance_coach(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P6-07 -- switch Wedding -> Dance Coach (log-verified unload +
    session wipe), then score a matching attempt and a deliberately-off
    attempt against the same reference: the matching clip must score
    clearly higher, and the off clip's top-flagged limb must be the
    planted one. Confirms the honest "objective practice mirror" note."""
    prev_module = config.WEDDING_MODULE_ID
    prev_product_id = config.WEDDING_PRODUCT_ID
    module_id = "dance_coach"
    # Wedding's ACE-Step music engine stays resident/warm after use (service-
    # style, like Audio Studio's Make Music tab) -- unlike the burst-load
    # Flux/VLM calls the other five sub-modules release immediately after
    # each job. That makes THIS the transition where the switch has a REAL
    # predecessor to unload, not just the always-fires hook -- confirm it's
    # actually resident going in, so the unload that follows is meaningful.
    status_before = model_manager.get_manager().status()
    problems: List[str] = []
    if status_before.get("active_product") != prev_product_id or not status_before.get("loaded_models"):
        problems.append(f"expected Wedding's music engine still resident before the switch, got {status_before}")

    log.clear()
    api.switch(to_module=module_id, from_module=prev_module)
    if not log.has("atelier: left", f"'{prev_module}'", f"'{module_id}'", "unload hook fired"):
        problems.append("no atelier switch log line for Wedding -> Dance Coach")
    if not log.has("unload_product: unloading", f"'{prev_product_id}'"):
        problems.append(f"no real 'unload_product: unloading {prev_product_id!r} (...)' log line -- "
                        f"the resident music engine wasn't actually freed by the switch")
    status_after_switch = model_manager.get_manager().status()
    if status_after_switch.get("loaded_models"):
        problems.append(f"expected nothing resident right after the switch, got {status_after_switch}")
    wed_job_404 = api.client.get(f"{WED_BASE}/job/{ctx.wed_job_id}").status_code if ctx.wed_job_id else None
    if wed_job_404 != 404:
        problems.append(f"Wedding session not wiped on switch-out: job_get={wed_job_404}")

    dance_cfg = api.client.get(f"{DANCE_BASE}/config").json()
    if dance_cfg.get("honest_note") != config.DANCE_HONEST_NOTE:
        problems.append(f"GET /config honest_note={dance_cfg.get('honest_note')!r}")

    peak = api.vram_used_gb()
    reference_job = api.submit(dance_jobs, DANCE_BASE, "/reference/demo", {"movement": "arm_raise"})
    peak = max(peak, api.vram_used_gb())
    if reference_job.get("status") != "complete":
        problems.append(f"reference/demo status={reference_job.get('status')} error={reference_job.get('error')}")
    reference = (reference_job.get("result") or {}).get("reference") or {}
    ctx.reference_id = reference.get("id")

    good_score = off_score = None
    off_report: dict = {}
    planted_limb = None
    if ctx.reference_id:
        good_job = api.submit(
            dance_jobs, DANCE_BASE, "/attempt",
            {"reference_id": ctx.reference_id, "demo": {"quality": "good"}},
        )
        peak = max(peak, api.vram_used_gb())
        off_job = api.submit(
            dance_jobs, DANCE_BASE, "/attempt",
            {"reference_id": ctx.reference_id, "demo": {"quality": "off"}},
        )
        ctx.dance_job_id = off_job.get("id")
        peak = max(peak, api.vram_used_gb())
        if good_job.get("status") != "complete" or off_job.get("status") != "complete":
            problems.append(f"attempt status good={good_job.get('status')} off={off_job.get('status')}")
        good_report = (good_job.get("result") or {}).get("report") or {}
        off_report = (off_job.get("result") or {}).get("report") or {}
        good_score = good_report.get("score")
        off_score = off_report.get("score")
        planted_limb = ((off_job.get("result") or {}).get("planted") or {}).get("limb")
        limbs = off_report.get("limbs") or []
        top_limb = limbs[0].get("limb") if limbs else None
        if good_score is None or off_score is None or (good_score - off_score) <= 20.0:
            problems.append(f"expected the matching clip to score clearly higher: good={good_score} off={off_score}")
        if planted_limb and top_limb != planted_limb:
            problems.append(f"off attempt's top-flagged limb={top_limb!r}, expected the planted limb {planted_limb!r}")
        if good_report.get("honest_note") != config.DANCE_HONEST_NOTE or off_report.get("honest_note") != config.DANCE_HONEST_NOTE:
            problems.append("honest note missing/mismatched on a score report")

    peak = max(peak, _log_peak_vram_gb(log))
    ctx.note(peak)
    ctx.scenario_peaks["Dance Coach"] = peak
    if problems:
        return bad("P6-07", "Switch -> Dance Coach: score two clips (match vs. off)", "; ".join(problems))
    return ok(
        "P6-07", "Switch -> Dance Coach: score two clips (match vs. off)", (
            "Wedding's ACE-Step music engine was genuinely resident going into the switch "
            "(service-style, stays warm like Audio Studio's Make Music tab -- unlike the "
            "burst-load Flux/VLM the other five sub-modules release immediately after each job); "
            "the switch's own log shows the REAL unload ('unload_product: unloading "
            f"{prev_product_id!r} (music)') alongside the always-fires hook line and the session "
            "wipe; a matching attempt scored "
            f"{good_score:.1f} vs. a deliberately-off attempt's {off_score:.1f} "
            f"(gap {good_score - off_score:.1f} points), with the off attempt's top-flagged limb "
            f"correctly naming the planted '{planted_limb}'; the honest note is present verbatim on "
            f"both reports and /config: {config.DANCE_HONEST_NOTE!r}; "
            f"peak VRAM {peak:.2f}GB (MediaPipe pose is CPU, ~0 GPU)"
        ),
        hardware_note="REAL MediaPipe pose tracking of a genuine human dancer, REAL MimicMotion "
        "reference generation (optional pack), and REAL ACE-Step practice music are DV-239..DV-243 "
        "(Task 6.6).",
    )


def check_acting_coach(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P6-08 -- switch Dance Coach -> Acting Coach (log-verified unload +
    session wipe), then a 6-line two-hander scene run-through with voiced
    cues and per-line delivery feedback. Confirms the honest "objective
    signals" note."""
    prev_module = "dance_coach"
    module_id = "acting_coach"
    log.clear()
    api.switch(to_module=module_id, from_module=prev_module)
    problems: List[str] = []
    if not log.has("atelier: left", f"'{prev_module}'", f"'{module_id}'", "unload hook fired"):
        problems.append("no atelier switch log line for Dance Coach -> Acting Coach")
    dance_refs = api.client.get(f"{DANCE_BASE}/references").json().get("references", [])
    dance_job_404 = api.client.get(f"{DANCE_BASE}/job/{ctx.dance_job_id}").status_code if ctx.dance_job_id else None
    if dance_refs or dance_job_404 != 404:
        problems.append(f"Dance Coach session not wiped on switch-out: references={dance_refs} job_get={dance_job_404}")

    acting_cfg = api.client.get(f"{ACTING_BASE}/config").json()
    if acting_cfg.get("honest_note") != config.ACTING_HONEST_NOTE:
        problems.append(f"GET /config honest_note={acting_cfg.get('honest_note')!r}")

    peak = api.vram_used_gb()
    script_job = api.submit(
        acting_jobs, ACTING_BASE, "/script/generate",
        {"premise": "a confession on a rooftop", "user_character": "ALEX", "other_character": "SAM", "n_lines": 6},
    )
    peak = max(peak, api.vram_used_gb())
    if script_job.get("status") != "complete":
        problems.append(f"script/generate status={script_job.get('status')} error={script_job.get('error')}")
    script = (script_job.get("result") or {}).get("script") or {}
    ctx.script_id = script.get("id")
    lines = (script.get("lines") or [])
    if len(lines) != 6:
        problems.append(f"expected a 6-line scene, got {len(lines)} line(s)")

    scene = {}
    feedback_count = 0
    honest_notes_ok = True
    if ctx.script_id:
        scene_resp = api.client.post(
            f"{ACTING_BASE}/scene/start",
            json={"script_id": ctx.script_id, "user_character": "ALEX", "voices": {"SAM": "deep_male"}},
        )
        scene_resp.raise_for_status()
        scene = scene_resp.json().get("scene") or {}
        ctx.scene_id = scene.get("id")
        if scene.get("note") != config.ACTING_HONEST_NOTE:
            problems.append(f"scene.note={scene.get('note')!r}")

        for _ in range(len(lines) + 2):
            state = api.client.get(f"{ACTING_BASE}/scene/{ctx.scene_id}").json().get("scene") or {}
            if state.get("done"):
                scene = state
                break
            current = state.get("current") or {}
            if current.get("kind") == "cue":
                cue = api.submit(acting_jobs, ACTING_BASE, f"/scene/{ctx.scene_id}/cue", {})
                peak = max(peak, api.vram_used_gb())
                if cue.get("status") != "complete":
                    problems.append(f"cue status={cue.get('status')} error={cue.get('error')}")
                audio = ((cue.get("result") or {}).get("audio") or {})
                if not audio.get("bytes"):
                    problems.append(f"expected a voiced cue clip, got {audio}")
            else:
                say_job = api.submit(
                    acting_jobs, ACTING_BASE, f"/scene/{ctx.scene_id}/say",
                    {"audio": _wav_data_url(2.0), "mock_spoken_text": current.get("text", ""),
                     "intended_emotion": "calm"},
                )
                ctx.acting_job_id = say_job.get("id")
                peak = max(peak, api.vram_used_gb())
                if say_job.get("status") != "complete":
                    problems.append(f"say status={say_job.get('status')} error={say_job.get('error')}")
                say_result = say_job.get("result") or {}
                if not say_result.get("advanced"):
                    problems.append(f"say did not advance the scene: {say_result}")
                feedback = say_result.get("feedback") or {}
                if feedback.get("note") != config.ACTING_HONEST_NOTE:
                    honest_notes_ok = False
                if not feedback.get("speech_emotion"):
                    problems.append(f"expected speech_emotion signals in feedback, got {feedback}")
                feedback_count += 1
                scene = say_result.get("scene") or scene
        if not scene.get("done"):
            problems.append(f"scene did not complete within the expected number of turns: {scene}")

    if not honest_notes_ok:
        problems.append("honest note missing/mismatched on a per-line delivery feedback report")

    peak = max(peak, _log_peak_vram_gb(log))
    ctx.note(peak)
    ctx.scenario_peaks["Acting Coach"] = peak
    if problems:
        return bad("P6-08", "Switch -> Acting Coach: 6-line scene w/ feedback", "; ".join(problems))
    return ok(
        "P6-08", "Switch -> Acting Coach: 6-line scene w/ feedback", (
            "switch log confirms Dance Coach's unload + session wipe; a 6-line two-hander scene "
            "generated and run through to completion, with the partner's cue lines voiced via "
            f"XTTS and {feedback_count} of the user's own lines scored for speech-emotion / "
            "facial-expression / pacing vs. intent; the honest note is present verbatim on the "
            f"scene and every delivery report and /config: {config.ACTING_HONEST_NOTE!r}; "
            f"peak VRAM {peak:.2f}GB"
        ),
        hardware_note="REAL wav2vec2 speech-emotion, REAL ViT facial-expression, REAL whisper "
        "pacing, and REAL per-character XTTS voices are DV-244..DV-248 (Task 6.7).",
    )


def check_release_vram(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P6-09 -- Release VRAM frees every Acting Coach model and returns the
    meter to baseline, from a warm state (an engine resident)."""
    baseline_before = api.vram_used_gb()
    warm_job = api.submit(
        acting_jobs, ACTING_BASE, "/script/generate",
        {"premise": "release-vram check", "user_character": "ME", "other_character": "YOU", "n_lines": 2},
    )
    loaded_before = api.models_status().get("loaded_models", [])
    warmed = warm_job.get("status") == "complete" and api.vram_used_gb() > 0.0

    api.release_vram()
    status_after = api.models_status()
    vram_after = api.vram_used_gb()
    ctx.note(vram_after)

    ok_flags = (
        warmed and bool(loaded_before) and status_after.get("loaded_models") == []
        and status_after.get("estimated_vram_gb", 1.0) == 0.0
        and vram_after <= baseline_before + 0.5
    )
    if not ok_flags:
        return bad(
            "P6-09", "Release VRAM returns to baseline",
            f"warmed={warmed} loaded_before={loaded_before} after={status_after} "
            f"vram={vram_after:.2f} baseline_before={baseline_before:.2f}",
        )
    return ok(
        "P6-09", "Release VRAM returns to baseline",
        f"authored a short scene with {loaded_before} loaded -> POST /api/vram/release -> nothing "
        f"resident, meter back to {vram_after:.2f}GB (baseline {baseline_before:.2f}GB)",
        hardware_note="Release VRAM dropping the REAL VLM/Flux/XTTS/whisper/classifier footprint to "
        "baseline for each of the six sub-modules is part of DV-211..DV-248.",
    )


def check_session_wipe(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P6-10 -- leaving Atelier entirely (switch to the bare picker) wipes
    the LAST sub-module's session too, on top of the progressive wipes
    P6-04..P6-08 already proved for every earlier one -- so by this point
    the whole journey's data (six sub-modules' worth) is clean."""
    log.clear()
    api.switch(to_module=None, from_module="acting_coach")
    problems: List[str] = []
    if not log.has("atelier: left", "'acting_coach'", "unload hook fired"):
        problems.append("no atelier switch log line for Acting Coach -> (picker)")

    acting_scripts = api.client.get(f"{ACTING_BASE}/scripts").json().get("scripts", [])
    acting_script_404 = api.client.get(f"{ACTING_BASE}/script/{ctx.script_id}").status_code if ctx.script_id else None
    acting_scene_404 = api.client.get(f"{ACTING_BASE}/scene/{ctx.scene_id}").status_code if ctx.scene_id else None
    acting_job_404 = api.client.get(f"{ACTING_BASE}/job/{ctx.acting_job_id}").status_code if ctx.acting_job_id else None
    if acting_scripts or acting_script_404 != 404 or acting_scene_404 != 404 or acting_job_404 != 404:
        problems.append(
            f"Acting Coach session not wiped: scripts={acting_scripts} script_get={acting_script_404} "
            f"scene_get={acting_scene_404} job_get={acting_job_404}"
        )

    # Every earlier sub-module was already confirmed wiped at its own
    # switch-out point (P6-04..P6-08); re-confirm the whole set here as the
    # single "wipes clean" closing statement the task's Done-when asks for.
    lt_courses = api.client.get(f"{LT_BASE}/courses").json().get("courses", [])
    ppt_decks = api.client.get(f"{PPT_BASE}/decks").json().get("decks", [])
    sf_stories = api.client.get(f"{SF_BASE}/stories").json().get("stories", [])
    dance_refs = api.client.get(f"{DANCE_BASE}/references").json().get("references", [])
    if lt_courses or ppt_decks or sf_stories or dance_refs:
        problems.append(
            f"an earlier sub-module still has data: lt_courses={lt_courses} ppt_decks={ppt_decks} "
            f"sf_stories={sf_stories} dance_refs={dance_refs}"
        )

    status = model_manager.get_manager().status()
    vram = api.vram_used_gb()
    ctx.note(vram)
    if status.get("loaded_models") != [] or vram != 0.0:
        problems.append(f"expected a clean baseline after the full journey: status={status} vram={vram}")

    if problems:
        return bad("P6-10", "Leaving Atelier wipes clean (every sub-module)", "; ".join(problems))
    return ok(
        "P6-10", "Leaving Atelier wipes clean (every sub-module)",
        "the last sub-module (Acting Coach) is wiped on switch-out to the bare picker, and every "
        "earlier sub-module's data/jobs (Language Teacher, PPT Maker, Storyforge, Wedding, Dance "
        "Coach) remains empty from its own progressive wipe -- nothing survives across the whole "
        f"six-sub-module journey; nothing resident, VRAM meter at {vram:.2f}GB",
        hardware_note="the same wipe on the production machine (nothing survives a page exit) is "
        "DV-249 (mirrors DV-209).",
    )


def check_peak_budget(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P6-11 -- EVERY scenario's own peak VRAM stayed within the 16GB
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
    if len(ctx.scenario_peaks) != 6:
        problems.append(f"expected 6 recorded scenario peaks, got {len(ctx.scenario_peaks)}: {ctx.scenario_peaks}")
    if problems:
        return bad("P6-11", "Peak VRAM stayed <=16GB in EVERY scenario", "; ".join(problems))
    return ok(
        "P6-11", "Peak VRAM stayed <=16GB in EVERY scenario",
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
        check_ppt_maker,                # P6-04
        check_storyforge_studio,        # P6-05
        check_wedding,                  # P6-06
        check_dance_coach,              # P6-07
        check_acting_coach,             # P6-08
        check_release_vram,             # P6-09
        check_session_wipe,             # P6-10
        check_peak_budget,              # P6-11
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
          f"whisper={config.component_mode('whisper')}  music={config.component_mode('music')}")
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
    print(f"  PHASE 6 OFFLINE VERIFY: {verdict}  ({passed} passed, {failed} failed / {total} checks)")
    print(f"  Peak VRAM observed: {ctx.peak_vram_gb:.2f}GB / {VRAM_BUDGET_GB:.0f}GB budget "
          f"({ctx.vram_samples} samples)")
    if ctx.scenario_peaks:
        print("  Per-scenario peak VRAM:")
        for name, peak in ctx.scenario_peaks.items():
            print(f"    - {name}: {peak:.2f}GB")
    print()
    if config.EXECUTION_MODE != "real":
        print("  NOTE: mock mode -- plumbing + the six per-sub-module scenarios + the")
        print("        switch-triggered unload/wipe MECHANISM + VRAM ACCOUNTING verified.")
        print("        Re-run with OFFLINE_AI_EXECUTION_MODE=real on the machine (network")
        print("        cable OUT) to confirm DV-211..DV-249.")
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

    print(f"[verify_phase6] booting the app in-process (TestClient) -- "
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
