"""Task 7.5 -- Phase 7 (Video Studio) offline verification, automated at the API
level, + the two Phase-3/Phase-6 gated-feature flips.

The runnable half of the phase-closing offline test. `docs/VERIFY_PHASE7.md` is
the human checklist walked with the network cable OUT; THIS script automates
the API-level checks in that checklist and prints PASS / FAIL per item.

    python scripts/verify_phase7.py

Boots the FastAPI app IN-PROCESS via `fastapi.testclient.TestClient` -- exactly
like `scripts/verify_phase0.py` .. `verify_phase6.py` -- so it needs no
separate server process.

Per `02_DEVELOPMENT_PLAN.md` "Phase 7 -> Offline verify" + `dev_phases/
PHASE_7_VIDEO_STUDIO.md` Task 7.5's own "Done when": network disconnected --
T2V, I2V, V2V, face swap, upscale, and style each render one capped job; peak
VRAM per job recorded (expect 12-16GB for Wan jobs -- record the worst case);
Wan exclusivity verified (acquiring it unloads the VLM/Flux, logs); the
Phase-3 staging sweep and Phase-6 Storyforge clip buttons are now live and
produce clips; expectation copy visible in every mode; Release VRAM ->
baseline; wipes clean.

The check ids (P7-xx) map 1:1 to `docs/VERIFY_PHASE7.md`:

    P7-01   Offline environment
    P7-02   T2V: one capped job renders; expectation copy present; peak VRAM
            logged
    P7-03   I2V: one capped job renders from an image; expectation copy
            present; peak VRAM logged
    P7-04   V2V: one capped job renders from a clip; expectation copy
            present; peak VRAM logged
    P7-05   Face Swap: one capped job renders, base-independent (no Wan/Flux
            resident); expectation copy present; peak VRAM logged
    P7-06   Upscale: one capped job renders, base-independent (no Wan/Flux
            resident); expectation copy present; peak VRAM logged
    P7-07   Style: one capped job renders (a preset over the V2V recipe);
            expectation copy present; peak VRAM logged
    P7-08   Wan exclusivity: acquiring Wan unloads a resident VLM, and
            separately a resident Flux base, first (logged); Wan then holds
            the GPU exclusively
    P7-09   Phase-3 staging sweep is live: produces a clip via the Flux<->Wan
            swap
    P7-10   Phase-6 Storyforge clip button is live: produces a clip via the
            Flux<->Wan swap
    P7-11   Release VRAM -> baseline from a warm state
    P7-12   Leaving Video Studio wipes every sub-mode's jobs + unloads
            whatever was resident
    P7-13   Peak VRAM stayed <=16GB in EVERY job; the worst-case margin is
            recorded

Sandbox vs. hardware (`dev_phases/01_SANDBOX_WORKFLOW.md`). In mock mode (the
sandbox default) every check runs for real against the real routing /
Model-Manager / idle-policy / session code paths -- the exclusive Wan
acquire/unload ordering, the base-independent face-swap/upscale acquires, the
Flux<->Wan load-swaps for the sweep + Storyforge clip, the VRAM accounting,
and the expectation copy are all genuine. Only each engine's own OUTPUT is
mocked: Wan renders a representative Pillow clip (T2V/I2V/V2V/Style), ReActor
composites a stable-region face swap, Real-ESRGAN resizes+sharpens frames, and
the sweep/Storyforge clip render a Ken-Burns pan/zoom of the real input image.
So a green run here proves the plumbing, the per-mode job pipeline, the
exclusivity + base-independence guarantees, the two gated-feature flips, and
the VRAM accounting -- not real Wan/ReActor/Real-ESRGAN render QUALITY or real
gigabytes. Everything that needs the real engines, real weights, real render
quality, or `nvidia-smi` is registered in `docs/DEFERRED_VERIFICATION.md`
(Phase-7 rows DV-251..DV-273 from Tasks 7.1-7.4, plus this task's DV-274+) and
confirmed by re-running this exact script with `OFFLINE_AI_EXECUTION_MODE=real`
on the production machine with the network unplugged.

Exit code: 0 iff nothing FAILED, else 1.
"""

from __future__ import annotations

import base64
import io
import logging
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

# Allow `python scripts/verify_phase7.py` from the repo root without install.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from backend import config, model_manager, resource_monitor, session  # noqa: E402
from backend.products.video_studio import jobs as vs_jobs  # noqa: E402
from backend.products.video_studio import faceswap, upscale  # noqa: E402

VRAM_BUDGET_GB = 16.0
JOB_TIMEOUT_S = 60.0

VS_BASE = "/api/video_studio"
SWEEP_BASE = "/api/image_studio/staging"
SF_BASE = f"/api/atelier/{config.STORYFORGE_MODULE_ID}"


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
    story_id: Optional[str] = None

    def note(self, used_gb: float) -> None:
        self.vram_samples += 1
        if used_gb > self.peak_vram_gb:
            self.peak_vram_gb = used_gb


class _LogCapture(logging.Handler):
    """Captures every `offline_ai.*` log record emitted while attached -- the
    exclusivity claims (P7-08) and the Flux<->Wan swap claims (P7-09/P7-10)
    are asserted straight from the log lines a real Phase-8 operator would
    read in the server console (mirrors verify_phase6.py's `_LogCapture`)."""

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


def _install_log_capture() -> "tuple[_LogCapture, Callable[[], None]]":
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
    """The TRUE peak, read straight from the Model Manager's own `_load_locked()`
    log line -- `"loading '%s' via %s for product '%s' (est %.2fGB)"` -- rather
    than polling `/api/resources` after a job completes (see verify_phase6.py's
    own note on why a post-hoc poll can understate a burst-load engine)."""
    estimates = [float(m.group(1)) for line in log.records for m in [_LOAD_ESTIMATE_RE.search(line)] if m]
    return max(estimates) if estimates else 0.0


# ---------------------------------------------------------------------------
# Test-data helpers (mirrors tests/test_video_studio.py's own fixtures)
# ---------------------------------------------------------------------------


def _img_data_url(w: int = 640, h: int = 480) -> str:
    im = Image.new("RGB", (w, h), (0, 0, 0))
    for x in range(w):
        for y in range(0, h, 30):
            im.putpixel((x, y), (x % 255, 120, 200))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _clip_data_url(frames: int = 6) -> str:
    imgs = [Image.new("RGB", (320, 240), (i * 30 % 255, 60, 180)) for i in range(frames)]
    buf = io.BytesIO()
    imgs[0].save(buf, "WEBP", save_all=True, append_images=imgs[1:], duration=100, loop=0)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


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

    def submit(self, jobs_mod, base: str, path: str, payload: dict, *, timeout_s: float = JOB_TIMEOUT_S) -> dict:
        response = self.client.post(f"{base}{path}", json=payload)
        response.raise_for_status()
        job_id = response.json()["id"]
        finished = jobs_mod.join(job_id, timeout=timeout_s)
        body = self.client.get(f"{base}/job/{job_id}").json()
        if not finished:
            body.setdefault("status", "timeout")
        return body


# ===========================================================================
# The checks (P7-xx), in journey order
# ===========================================================================


def check_offline_environment(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P7-01 -- the offline switches are set; every check here runs purely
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
        return bad("P7-01", "Offline environment", "; ".join(problems))
    return ok(
        "P7-01", "Offline environment",
        f"offline switches set; EXECUTION_MODE={config.EXECUTION_MODE}, "
        f"comfy={config.component_mode('comfy')}",
        hardware_note="the network cable physically OUT + zero outbound requests on "
        "the production machine is DV-274 (mirrors DV-249/DV-209/...).",
    )


def check_t2v(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P7-02 -- Text -> Video renders one capped clip; the caps endpoint shows
    the honest render-time expectation copy; peak VRAM is recorded."""
    log.clear()
    caps_body = api.client.get(f"{VS_BASE}/caps").json()
    caps = caps_body["caps"]
    problems: List[str] = []
    if "several minutes" not in caps.get("expectation", ""):
        problems.append(f"expectation copy missing/unexpected: {caps.get('expectation')!r}")

    job = api.submit(vs_jobs, VS_BASE, "/generate",
                      {"mode": "t2v", "prompt": "a red balloon drifting over rooftops", "steps": 8})
    if job.get("status") != "complete":
        problems.append(f"t2v status={job.get('status')} error={job.get('error')}")
    clips = job.get("clips") or []
    if not clips or not clips[0].get("data_url", "").startswith("data:"):
        problems.append(f"expected a rendered clip, got {clips[:1]}")

    peak = max(api.vram_used_gb(), _log_peak_vram_gb(log))
    ctx.note(peak)
    ctx.scenario_peaks["T2V"] = peak
    if problems:
        return bad("P7-02", "T2V: one capped job renders", "; ".join(problems))
    return ok(
        "P7-02", "T2V: one capped job renders", (
            f"caps expose the hard limits + expectation copy ({caps['expectation']!r}); one t2v job "
            f"rendered a {clips[0]['seconds']:.1f}s/{clips[0]['frames']}-frame clip; peak VRAM {peak:.2f}GB"
        ),
        hardware_note="REAL Wan2.2 T2V clip quality is DV-251 (Task 7.1).",
    )


def check_i2v(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P7-03 -- Image -> Video renders one capped clip from an uploaded image."""
    log.clear()
    caps = api.client.get(f"{VS_BASE}/caps").json()["caps"]
    problems: List[str] = []
    job = api.submit(vs_jobs, VS_BASE, "/generate",
                      {"mode": "i2v", "prompt": "bring it gently to life", "image": _img_data_url()})
    if job.get("status") != "complete":
        problems.append(f"i2v status={job.get('status')} error={job.get('error')}")
    clips = job.get("clips") or []
    if not clips or not clips[0].get("data_url", "").startswith("data:"):
        problems.append(f"expected a rendered clip, got {clips[:1]}")

    peak = max(api.vram_used_gb(), _log_peak_vram_gb(log))
    ctx.note(peak)
    ctx.scenario_peaks["I2V"] = peak
    if problems:
        return bad("P7-03", "I2V: one capped job renders from an image", "; ".join(problems))
    return ok(
        "P7-03", "I2V: one capped job renders from an image", (
            f"expectation copy present ({caps['expectation']!r}); one i2v job rendered a "
            f"{clips[0]['seconds']:.1f}s/{clips[0]['frames']}-frame clip from the uploaded still; "
            f"peak VRAM {peak:.2f}GB"
        ),
        hardware_note="REAL Wan2.2 I2V clip quality is DV-252 (Task 7.1).",
    )


def check_v2v(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P7-04 -- Video -> Video renders one capped clip from an uploaded clip."""
    log.clear()
    caps = api.client.get(f"{VS_BASE}/caps").json()["caps"]
    problems: List[str] = []
    job = api.submit(vs_jobs, VS_BASE, "/generate",
                      {"mode": "v2v", "prompt": "watercolor restyle", "clip": _clip_data_url(),
                       "denoise": 0.5})
    if job.get("status") != "complete":
        problems.append(f"v2v status={job.get('status')} error={job.get('error')}")
    clips = job.get("clips") or []
    if not clips or not clips[0].get("data_url", "").startswith("data:"):
        problems.append(f"expected a rendered clip, got {clips[:1]}")

    peak = max(api.vram_used_gb(), _log_peak_vram_gb(log))
    ctx.note(peak)
    ctx.scenario_peaks["V2V"] = peak
    if problems:
        return bad("P7-04", "V2V: one capped job renders from a clip", "; ".join(problems))
    return ok(
        "P7-04", "V2V: one capped job renders from a clip", (
            f"expectation copy present ({caps['expectation']!r}); one v2v job restyled the uploaded "
            f"clip into a {clips[0]['seconds']:.1f}s/{clips[0]['frames']}-frame clip at denoise 0.5; "
            f"peak VRAM {peak:.2f}GB"
        ),
        hardware_note="REAL Wan2.2 V2V motion-preservation quality is DV-253 (Task 7.1).",
    )


def check_faceswap(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P7-05 -- Face Swap renders one capped job, base-independent (only the
    small ReActor tool resident, no Wan/Flux base)."""
    log.clear()
    caps = api.client.get(f"{VS_BASE}/faceswap/caps").json()["caps"]
    problems: List[str] = []
    if "every frame" not in caps.get("expectation", ""):
        problems.append(f"expectation copy missing/unexpected: {caps.get('expectation')!r}")
    if caps.get("base_independent") is not True:
        problems.append(f"expected base_independent=True, got {caps.get('base_independent')}")

    job = api.submit(vs_jobs, f"{VS_BASE}/faceswap", "", {
        "source_image": _img_data_url(256, 256), "clip": _clip_data_url(), "restore": True,
    })
    if job.get("status") != "complete":
        problems.append(f"faceswap status={job.get('status')} error={job.get('error')}")
    if job.get("meta", {}).get("base_independent") is not True:
        problems.append(f"job meta base_independent={job.get('meta', {}).get('base_independent')}")
    loaded = model_manager.get_manager().status()["loaded_models"]
    if loaded != [config.VIDEO_STUDIO_FACESWAP_KEY]:
        problems.append(f"expected only '{config.VIDEO_STUDIO_FACESWAP_KEY}' resident, got {loaded}")

    peak = max(api.vram_used_gb(), _log_peak_vram_gb(log))
    ctx.note(peak)
    ctx.scenario_peaks["Face Swap"] = peak
    if problems:
        return bad("P7-05", "Face Swap: one capped job renders (base-independent)", "; ".join(problems))
    return ok(
        "P7-05", "Face Swap: one capped job renders (base-independent)", (
            f"expectation copy present ({caps['expectation']!r}); one swap job completed with ONLY "
            f"'{config.VIDEO_STUDIO_FACESWAP_KEY}' resident (no Wan/Flux); peak VRAM {peak:.2f}GB"
        ),
        hardware_note="REAL per-frame ReActor swap quality + temporal stability is DV-259/DV-260 (Task 7.2).",
    )


def check_upscale(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P7-06 -- Upscale renders one capped job, base-independent (only the
    small Real-ESRGAN tool resident, no Wan/Flux base)."""
    log.clear()
    caps = api.client.get(f"{VS_BASE}/upscale/caps").json()["caps"]
    problems: List[str] = []
    if "slow" not in caps.get("expectation", "").lower():
        problems.append(f"expectation copy missing/unexpected: {caps.get('expectation')!r}")
    if caps.get("base_independent") is not True:
        problems.append(f"expected base_independent=True, got {caps.get('base_independent')}")

    job = api.submit(vs_jobs, f"{VS_BASE}/upscale", "", {"clip": _clip_data_url(), "scale": 2})
    if job.get("status") != "complete":
        problems.append(f"upscale status={job.get('status')} error={job.get('error')}")
    if job.get("meta", {}).get("base_independent") is not True:
        problems.append(f"job meta base_independent={job.get('meta', {}).get('base_independent')}")
    loaded = model_manager.get_manager().status()["loaded_models"]
    if loaded != [config.VIDEO_STUDIO_UPSCALE_KEY]:
        problems.append(f"expected only '{config.VIDEO_STUDIO_UPSCALE_KEY}' resident, got {loaded}")

    peak = max(api.vram_used_gb(), _log_peak_vram_gb(log))
    ctx.note(peak)
    ctx.scenario_peaks["Upscale"] = peak
    if problems:
        return bad("P7-06", "Upscale: one capped job renders (base-independent)", "; ".join(problems))
    return ok(
        "P7-06", "Upscale: one capped job renders (base-independent)", (
            f"expectation copy present ({caps['expectation']!r}); one 2x upscale job completed with "
            f"ONLY '{config.VIDEO_STUDIO_UPSCALE_KEY}' resident (no Wan/Flux); peak VRAM {peak:.2f}GB"
        ),
        hardware_note="REAL per-frame Real-ESRGAN detail-recovery quality is DV-264 (Task 7.3).",
    )


def check_style(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P7-07 -- Style renders one capped job (a preset over the Task-7.1 V2V
    recipe), the same exclusive Wan base as generation."""
    log.clear()
    caps = api.client.get(f"{VS_BASE}/style/presets").json()["caps"]
    problems: List[str] = []
    if "several minutes" not in caps.get("expectation", ""):
        problems.append(f"expectation copy missing/unexpected: {caps.get('expectation')!r}")
    preset_ids = [p["id"] for p in caps.get("presets", [])]
    if not preset_ids:
        problems.append("no style presets exposed")

    job = api.submit(vs_jobs, VS_BASE, "/style", {
        "clip": _clip_data_url(), "preset": caps.get("default_preset", preset_ids[0] if preset_ids else ""),
        "strength": 0.5,
    })
    if job.get("status") != "complete":
        problems.append(f"style status={job.get('status')} error={job.get('error')}")
    clips = job.get("clips") or []
    if not clips or not clips[0].get("data_url", "").startswith("data:"):
        problems.append(f"expected a restyled clip, got {clips[:1]}")

    peak = max(api.vram_used_gb(), _log_peak_vram_gb(log))
    ctx.note(peak)
    ctx.scenario_peaks["Style"] = peak
    if problems:
        return bad("P7-07", "Style: one capped job renders", "; ".join(problems))
    return ok(
        "P7-07", "Style: one capped job renders", (
            f"expectation copy present ({caps['expectation']!r}); one style job restyled the clip "
            f"under '{job['meta'].get('style', {}).get('preset')}' at strength 0.5; peak VRAM {peak:.2f}GB"
        ),
        hardware_note="REAL restyle look at two presets is DV-270/DV-271/DV-272 (Task 7.4).",
    )


def check_wan_exclusivity(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P7-08 -- Wan acquires the GPU EXCLUSIVELY: acquiring it unloads a
    resident VLM first (logged), and separately unloads a resident Flux base
    first (logged); Wan then holds the exclusive lock so no other product can
    load until it releases."""
    mgr = model_manager.get_manager()
    problems: List[str] = []

    # -- VLM resident -> Wan acquire unloads it first ------------------------
    mgr.release_all()
    mgr.acquire("text_hub", ["vlm"])
    if "vlm" not in mgr.status()["loaded_models"]:
        problems.append("setup: could not get the VLM resident before the Wan acquire")
    log.clear()
    job1 = api.submit(vs_jobs, VS_BASE, "/generate", {"mode": "t2v", "prompt": "x", "steps": 4})
    if job1.get("status") != "complete":
        problems.append(f"t2v (post-VLM) status={job1.get('status')} error={job1.get('error')}")
    swap1 = job1.get("meta", {}).get("model_swap", {})
    if "vlm" not in (swap1.get("unloaded_others") or []):
        problems.append(f"expected the VLM in unloaded_others, got {swap1.get('unloaded_others')}")
    if not log.has("acquiring Wan", "EXCLUSIVELY"):
        problems.append("no 'acquiring Wan ... EXCLUSIVELY' log line for the VLM->Wan swap")
    if mgr.exclusive_product() != config.VIDEO_STUDIO_PRODUCT_ID:
        problems.append(f"expected Wan to hold the exclusive lock, got {mgr.exclusive_product()!r}")
    with_lock_blocked = False
    try:
        mgr.acquire("text_hub", ["vlm"])
    except model_manager.ExclusiveGpuLockError:
        with_lock_blocked = True
    if not with_lock_blocked:
        problems.append("expected ExclusiveGpuLockError while Wan holds the exclusive lock")

    # -- Flux resident -> Wan acquire unloads it first -----------------------
    mgr.release_all()
    mgr.acquire("image_studio", ["image_primary"])
    if "image_primary" not in mgr.status()["loaded_models"]:
        problems.append("setup: could not get the Flux base resident before the second Wan acquire")
    log.clear()
    job2 = api.submit(vs_jobs, VS_BASE, "/generate", {"mode": "t2v", "prompt": "x", "steps": 4})
    if job2.get("status") != "complete":
        problems.append(f"t2v (post-Flux) status={job2.get('status')} error={job2.get('error')}")
    swap2 = job2.get("meta", {}).get("model_swap", {})
    if "image_primary" not in (swap2.get("unloaded_others") or []):
        problems.append(f"expected 'image_primary' in unloaded_others, got {swap2.get('unloaded_others')}")
    if not log.has("acquiring Wan", "EXCLUSIVELY"):
        problems.append("no 'acquiring Wan ... EXCLUSIVELY' log line for the Flux->Wan swap")
    if mgr.status()["loaded_models"] != [config.VIDEO_STUDIO_MODEL_KEY]:
        problems.append(f"expected ONLY Wan resident after the swap, got {mgr.status()['loaded_models']}")

    mgr.release_all()  # the panic button clears the exclusive lock for later checks
    peak = max(job1.get("meta", {}).get("est_peak_vram_gb", 0.0), job2.get("meta", {}).get("est_peak_vram_gb", 0.0))
    ctx.note(peak)
    if problems:
        return bad("P7-08", "Wan exclusivity: unloads VLM/Flux first, holds the GPU alone", "; ".join(problems))
    return ok(
        "P7-08", "Wan exclusivity: unloads VLM/Flux first, holds the GPU alone", (
            "acquiring Wan unloaded a resident VLM (swap 1: "
            f"unloaded_others={swap1.get('unloaded_others')}) and, separately, a resident Flux base "
            f"(swap 2: unloaded_others={swap2.get('unloaded_others')}), both logged "
            "('video_studio: acquiring Wan ... EXCLUSIVELY -- unloading everything else first'); "
            "while resident, Wan held the exclusive GPU lock and refused another product's acquire "
            "(ExclusiveGpuLockError); after either swap only Wan was resident"
        ),
        hardware_note="REAL exclusivity ordering + measured VRAM on the production card is DV-254 (Task 7.1).",
    )


def check_staging_sweep_live(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P7-09 -- the Phase-3 staging sweep (previously capability-gated on Wan)
    is now live: it produces a clip via the same Flux<->Wan load-swap."""
    mgr = model_manager.get_manager()
    mgr.release_all()
    problems: List[str] = []

    cap = api.client.get(f"{SWEEP_BASE}/sweep/capability").json()
    if not cap.get("available"):
        problems.append(f"sweep capability not available: {cap}")

    log.clear()
    r = api.client.post(f"{SWEEP_BASE}/sweep", json={"image": _img_data_url(512, 384)})
    if r.status_code != 200:
        problems.append(f"POST /sweep -> {r.status_code}: {r.text}")
    else:
        job_id = r.json()["id"]
        # The staging job poll route lives on the parent Image Studio router
        # (`/api/image_studio/job/{id}`), not under the `/staging` prefix.
        body = _poll(api.client, f"/api/image_studio/job/{job_id}")
        if body.get("status") != "complete":
            problems.append(f"sweep job status={body.get('status')} error={body.get('error')}")
        images = body.get("images") or []
        if not images or not str(images[0].get("data_url", "")).startswith("data:"):
            problems.append(f"expected a rendered sweep clip, got {images[:1]}")
        if not log.has("staging sweep", "Flux stack unloaded", "Wan resident"):
            problems.append("no 'staging sweep ... Flux stack unloaded, Wan resident' swap log line")

    peak = max(api.vram_used_gb(), _log_peak_vram_gb(log))
    ctx.note(peak)
    ctx.scenario_peaks["Staging sweep (Phase 3)"] = peak
    mgr.release_all()
    if problems:
        return bad("P7-09", "Phase-3 staging sweep is now live", "; ".join(problems))
    return ok(
        "P7-09", "Phase-3 staging sweep is now live", (
            f"sweep_capability().available == True; POST /sweep produced a real clip via the logged "
            f"Flux<->Wan load-swap; peak VRAM {peak:.2f}GB"
        ),
        hardware_note="REAL Wan2.2 camera-sweep clip quality on the production card is DV-154 (Task 3.4).",
    )


def check_storyforge_clip_live(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P7-10 -- the Phase-6 Storyforge clip button (previously
    capability-gated on Wan) is now live: it produces a clip via the same
    Flux<->Wan load-swap."""
    mgr = model_manager.get_manager()
    mgr.release_all()
    problems: List[str] = []

    cap = api.client.get(f"{SF_BASE}/config").json().get("video", {})
    if not cap.get("available"):
        problems.append(f"storyforge video capability not available: {cap}")

    author = api.client.post(f"{SF_BASE}/story", json={
        "premise": "a small fox who wants to see the ocean", "page_count": 4,
        "format": "childbook", "audience_age": 6, "mood": "adventurous",
    })
    author.raise_for_status()
    author_job = _poll(api.client, f"{SF_BASE}/job/{author.json()['id']}")
    if author_job.get("status") != "complete":
        problems.append(f"story author status={author_job.get('status')}")
    story = (author_job.get("result") or {}).get("story") or {}
    ctx.story_id = story.get("id")

    if ctx.story_id:
        illustrate = api.client.post(f"{SF_BASE}/illustrate", json={"story_id": ctx.story_id, "style": "pixar_3d"})
        illustrate.raise_for_status()
        illustrate_job = _poll(api.client, f"{SF_BASE}/job/{illustrate.json()['id']}")
        if illustrate_job.get("status") != "complete":
            problems.append(f"illustrate status={illustrate_job.get('status')}")

        # Storyforge's Flux/VLM calls are burst-load -- they release immediately
        # after each job (the same finding verify_phase6.py documents for four of
        # Atelier's six sub-modules), so by now nothing is resident under
        # 'atelier_storyforge_studio' to swap away. Prime a resident sibling
        # (mirrors a real user requesting the clip while a Storyforge engine is
        # still warm) so the Flux<->Wan swap has something real to prove against.
        mgr.acquire(config.STORYFORGE_PRODUCT_ID, ["image_primary"])
        log.clear()
        video = api.client.post(f"{SF_BASE}/video", json={"story_id": ctx.story_id, "page_index": 0})
        if video.status_code != 200:
            problems.append(f"POST /video -> {video.status_code}: {video.text}")
        else:
            video_job = _poll(api.client, f"{SF_BASE}/job/{video.json()['id']}")
            if video_job.get("status") != "complete":
                problems.append(f"video job status={video_job.get('status')} error={video_job.get('error')}")
            clip = (video_job.get("result") or {}).get("clip") or {}
            if not str(clip.get("data_url", "")).startswith("data:"):
                problems.append(f"expected a rendered clip, got {clip}")
            if not log.has("Storyforge: swapping to Wan"):
                problems.append("no 'Storyforge: swapping to Wan' load-swap log line")

    peak = max(api.vram_used_gb(), _log_peak_vram_gb(log))
    ctx.note(peak)
    ctx.scenario_peaks["Storyforge clip (Phase 6)"] = peak
    mgr.release_all()
    if problems:
        return bad("P7-10", "Phase-6 Storyforge clip button is now live", "; ".join(problems))
    return ok(
        "P7-10", "Phase-6 Storyforge clip button is now live", (
            f"video_capability().available == True; illustrated page 0 animated into a real clip via "
            f"the logged Flux<->Wan load-swap ('Storyforge: swapping to Wan'); peak VRAM {peak:.2f}GB"
        ),
        hardware_note="REAL Wan2.2 image-to-video clip quality from a Storyforge page on the "
        "production card is DV-232 (Task 6.4).",
    )


def _poll(client: TestClient, url: str, *, timeout_s: float = JOB_TIMEOUT_S) -> dict:
    deadline = time.time() + timeout_s
    body = client.get(url).json()
    while body.get("status") not in ("complete", "error", "cancelled") and time.time() < deadline:
        time.sleep(0.02)
        body = client.get(url).json()
    return body


def check_release_vram(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P7-11 -- Release VRAM frees Wan (or whatever is resident) and returns
    the meter to baseline, from a warm state."""
    baseline_before = api.vram_used_gb()
    warm_job = api.submit(vs_jobs, VS_BASE, "/generate", {"mode": "t2v", "prompt": "release-vram check", "steps": 4})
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
        and model_manager.get_manager().exclusive_product() is None
    )
    if not ok_flags:
        return bad(
            "P7-11", "Release VRAM returns to baseline",
            f"warmed={warmed} loaded_before={loaded_before} after={status_after} "
            f"vram={vram_after:.2f} baseline_before={baseline_before:.2f} "
            f"exclusive={model_manager.get_manager().exclusive_product()!r}",
        )
    return ok(
        "P7-11", "Release VRAM returns to baseline",
        f"warmed Wan ({loaded_before} resident, exclusive lock held) -> POST /api/vram/release -> "
        f"nothing resident, exclusive lock cleared, meter back to {vram_after:.2f}GB "
        f"(baseline {baseline_before:.2f}GB)",
        hardware_note="Release VRAM dropping the REAL Wan/ReActor/Real-ESRGAN footprint to baseline "
        "is part of DV-251..DV-273.",
    )


def check_wipe_clean(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P7-12 -- leaving Video Studio wipes every sub-mode's jobs and unloads
    whatever engine is resident (Wan, or a warm base-independent tool)."""
    problems: List[str] = []

    t2v_job = api.submit(vs_jobs, VS_BASE, "/generate", {"mode": "t2v", "prompt": "wipe check", "steps": 4})
    fs_job = api.submit(vs_jobs, f"{VS_BASE}/faceswap", "", {
        "source_image": _img_data_url(128, 128), "clip": _clip_data_url(4),
    })
    if t2v_job.get("status") != "complete" or fs_job.get("status") != "complete":
        problems.append(f"setup jobs failed: t2v={t2v_job.get('status')} faceswap={fs_job.get('status')}")

    api.wipe(config.VIDEO_STUDIO_PRODUCT_ID)

    t2v_404 = api.client.get(f"{VS_BASE}/job/{t2v_job.get('id')}").status_code
    fs_404 = api.client.get(f"{VS_BASE}/faceswap/job/{fs_job.get('id')}").status_code
    if t2v_404 != 404 or fs_404 != 404:
        problems.append(f"Video Studio session not wiped: t2v_get={t2v_404} faceswap_get={fs_404}")

    status = model_manager.get_manager().status()
    vram = api.vram_used_gb()
    ctx.note(vram)
    if status.get("loaded_models") != [] or vram != 0.0:
        problems.append(f"expected a clean baseline after leaving Video Studio: status={status} vram={vram}")

    if problems:
        return bad("P7-12", "Leaving Video Studio wipes clean", "; ".join(problems))
    return ok(
        "P7-12", "Leaving Video Studio wipes clean",
        "with a t2v job AND a base-independent face-swap job both recorded, wiping the "
        f"'{config.VIDEO_STUDIO_PRODUCT_ID}' session 404s both job polls and unloads whatever engine "
        f"was resident -- nothing left, VRAM meter at {vram:.2f}GB",
        hardware_note="the same wipe on the production machine (nothing survives a page exit) is DV-274.",
    )


def check_peak_budget(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P7-13 -- EVERY job's own peak VRAM stayed within the 16GB budget, and
    the run's overall (worst-case) peak did too."""
    problems: List[str] = []
    lines = []
    for name, peak in ctx.scenario_peaks.items():
        lines.append(f"{name}: {peak:.2f}GB")
        if peak > VRAM_BUDGET_GB:
            problems.append(f"{name} peaked at {peak:.2f}GB > {VRAM_BUDGET_GB:.0f}GB budget")
    if ctx.peak_vram_gb > VRAM_BUDGET_GB:
        problems.append(f"overall run peaked at {ctx.peak_vram_gb:.2f}GB > {VRAM_BUDGET_GB:.0f}GB budget")
    expected = {"T2V", "I2V", "V2V", "Face Swap", "Upscale", "Style",
                "Staging sweep (Phase 3)", "Storyforge clip (Phase 6)"}
    missing = expected - set(ctx.scenario_peaks)
    if missing:
        problems.append(f"missing recorded peak(s) for: {sorted(missing)}")
    if problems:
        return bad("P7-13", "Peak VRAM stayed <=16GB in EVERY job", "; ".join(problems))
    worst_name = max(ctx.scenario_peaks, key=lambda k: ctx.scenario_peaks[k])
    worst = ctx.scenario_peaks[worst_name]
    return ok(
        "P7-13", "Peak VRAM stayed <=16GB in EVERY job",
        "per-job peak VRAM: " + "; ".join(lines) + f"; WORST CASE: {worst_name} at {worst:.2f}GB "
        f"(margin {VRAM_BUDGET_GB - worst:.2f}GB < {VRAM_BUDGET_GB:.0f}GB budget); overall run peak "
        f"{ctx.peak_vram_gb:.2f}GB over {ctx.vram_samples} sample(s)",
        hardware_note="the real worst-case peak VRAM on the production card, confirmed via nvidia-smi "
        "against this exact table, is DV-275.",
    )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def _build_checks() -> List[Callable]:
    return [
        check_offline_environment,   # P7-01
        check_t2v,                  # P7-02
        check_i2v,                  # P7-03
        check_v2v,                  # P7-04
        check_faceswap,              # P7-05
        check_upscale,               # P7-06
        check_style,                 # P7-07
        check_wan_exclusivity,       # P7-08
        check_staging_sweep_live,    # P7-09
        check_storyforge_clip_live,  # P7-10
        check_release_vram,          # P7-11
        check_wipe_clean,            # P7-12
        check_peak_budget,           # P7-13
    ]


def _run_one(check: Callable, api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    try:
        return check(api, ctx, log)
    except Exception as exc:  # noqa: BLE001 -- a crashed check is a FAIL, not a stop
        name = check.__name__.replace("check_", "").replace("_", " ")
        return bad("P7-??", name, f"check raised {type(exc).__name__}: {exc}")


def run_checks(api: Api, ctx: Context, log: _LogCapture) -> List[CheckResult]:
    model_manager.get_manager().release_all()
    session.get_store().wipe_all()
    ctx.baseline_vram_gb = api.vram_used_gb()
    ctx.note(ctx.baseline_vram_gb)
    return [_run_one(check, api, ctx, log) for check in _build_checks()]


def print_report(results: List[CheckResult], ctx: Context) -> bool:
    print()
    print("=" * 78)
    print("  OFFLINE AI -- Phase 7 (Video Studio) offline verification")
    print("  scripts/verify_phase7.py")
    print(f"  EXECUTION_MODE={config.EXECUTION_MODE}  comfy={config.component_mode('comfy')}")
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
    print(f"  PHASE 7 OFFLINE VERIFY: {verdict}  ({passed} passed, {failed} failed / {total} checks)")
    print(f"  Peak VRAM observed: {ctx.peak_vram_gb:.2f}GB / {VRAM_BUDGET_GB:.0f}GB budget "
          f"({ctx.vram_samples} samples)")
    if ctx.scenario_peaks:
        print("  Per-job peak VRAM:")
        for name, peak in ctx.scenario_peaks.items():
            print(f"    - {name}: {peak:.2f}GB")
        worst_name = max(ctx.scenario_peaks, key=lambda k: ctx.scenario_peaks[k])
        worst = ctx.scenario_peaks[worst_name]
        print(f"  WORST CASE: {worst_name} at {worst:.2f}GB "
              f"(margin {VRAM_BUDGET_GB - worst:.2f}GB / {VRAM_BUDGET_GB:.0f}GB budget)")
    print()
    if config.EXECUTION_MODE != "real":
        print("  NOTE: mock mode -- plumbing + the eight per-job scenarios + the")
        print("        exclusivity/base-independence ordering + VRAM ACCOUNTING verified.")
        print("        Re-run with OFFLINE_AI_EXECUTION_MODE=real on the machine (network")
        print("        cable OUT) to confirm DV-251..DV-275.")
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

    print(f"[verify_phase7] booting the app in-process (TestClient) -- "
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
