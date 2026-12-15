"""Task 7.5 -- Phase 7 (Video Studio) offline verification, automated at the API
level.

The runnable half of the phase-closing offline test. `docs/VERIFY_PHASE7.md` is
the human checklist walked with the network cable OUT; THIS script automates
the API-level checks in that checklist and prints PASS / FAIL per item.

    python scripts/verify_phase7.py

Boots the FastAPI app IN-PROCESS via `fastapi.testclient.TestClient` -- exactly
like `scripts/verify_phase0.py` .. `verify_phase6.py` -- so it needs no
separate server process.

The check ids (P7-xx) map 1:1 to `docs/VERIFY_PHASE7.md`:

    P7-01   Offline environment
    P7-02   Face Swap: one capped job renders, base-independent (no diffusion
            base resident); expectation copy present; peak VRAM logged
    P7-03   Upscale: one capped job renders, base-independent, with and without
            the Enhance option; expectation copy present; peak VRAM logged
    P7-04   Style: each of the six filter looks renders a clip of the source's
            size, length and sound
    P7-05   Style and the staging clip need no GPU: a loaded VLM, and separately a
            loaded Flux base, stay loaded at the same VRAM through a Style job
    P7-06   Phase-3 staging clip: the pan-and-zoom renders with no model, and
            the Flux base Staging has loaded stays loaded
    P7-07   Release VRAM -> baseline from a warm state (the face-swap tool)
    P7-08   Leaving Video Studio wipes every sub-mode's jobs + unloads
            whatever was resident
    P7-09   Peak VRAM stayed <=16GB in EVERY job; the worst-case margin is
            recorded
    P7-10   Style: each look FLUX redraws renders a clip of the source's size,
            length and sound, and says it was redrawn; peak VRAM logged

P7-04 and P7-05 were about Wan2.2 (Style's video-to-video and its exclusive GPU
lock) until the owner replaced it with filters on 2026-12-15 (item N).

Mock vs. real (`dev_phases/01_SANDBOX_WORKFLOW.md`). In mock mode every check runs
against the real routing / Model-Manager / idle-policy / session code. Only the
engines' own OUTPUT is mocked: ReActor composites a stable-region face swap and
Real-ESRGAN resizes+sharpens frames. Style and the staging clip have no mock: their
real renderer runs in every mode; of a redrawn look, FLUX and the VLM are mocked and the
rest (scenes, optical flow) is real. What needs the real engines, or an eye, is
registered in `docs/DEFERRED_VERIFICATION.md`.

**Real mode** (KI-148). With ComfyUI real, e.g.

    OFFLINE_AI_COMPONENT_MODES=comfy=real,vlm=real \\
        python scripts/verify_phase7.py --clip CLIP --face-source FACE --out DIR

each job waits up to `--timeout S` (default 1800 s; 60 s in mock mode) and
ComfyUI's per-prompt limit is raised to match; the VRAM meter reads the card
(NVML), so "nothing loaded" (P7-07, P7-08) is the run's starting reading plus
`verify_common.IDLE_SLACK_GB` instead of exactly 0.0, and "loaded" is above it;
`--clip` (an mp4: the drawn animated WebP can't reach VHS_LoadVideo, KI-093),
`--face-source` (a synthetic face) and `--staged-image` replace the drawn
stand-ins; `--out DIR` saves every clip, to look at.

Exit code: 0 iff nothing FAILED, else 1.
"""

from __future__ import annotations

import argparse
import base64
import io
import logging
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

# Allow `python scripts/verify_phase7.py` from the repo root without install.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from backend import clip_io, config, model_manager, resource_monitor, session  # noqa: E402
from backend.products.video_studio import jobs as vs_jobs  # noqa: E402
from backend.products.video_studio import faceswap, upscale  # noqa: E402
from scripts import verify_common  # noqa: E402

VRAM_BUDGET_GB = 16.0
JOB_TIMEOUT_S = 60.0  # mock mode; `--timeout` overrides it, real mode defaults to 1800 s
# The engines this script drives (the VLM for P7-05 and P7-10), and what this run
# decided (set by main()).
ENGINES = ("comfy", "vlm")
RUN = verify_common.RunMode(timeout_s=JOB_TIMEOUT_S)

VS_BASE = "/api/video_studio"
STAGING_BASE = "/api/image_studio/staging"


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

    def note(self, used_gb: float) -> None:
        self.vram_samples += 1
        if used_gb > self.peak_vram_gb:
            self.peak_vram_gb = used_gb


class _LogCapture(logging.Handler):
    """Captures every `offline_ai.*` log record emitted while attached -- the
    "no model loaded, no ComfyUI run" claims (P7-04..P7-06)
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


def _clip() -> str:
    """The `--clip` video when given (real mode needs one: an animated WebP
    can't reach VHS_LoadVideo, KI-093), else the drawn 6-frame WebP."""
    path = RUN.inputs.get("clip")
    return verify_common.file_data_url(path, "video/mp4") if path is not None else _clip_data_url()


def _face_source() -> str:
    """The `--face-source` photo when given (ReActor finds no face in the
    drawn stand-in), else the drawn one."""
    path = RUN.inputs.get("face_source")
    return verify_common.file_data_url(path) if path is not None else _img_data_url(256, 256)


def _style_payload(**extra) -> dict:
    payload = {"clip": _clip(), "preset": "watercolor", "strength": 0.5}
    payload.update(extra)
    return payload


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

    def submit(self, jobs_mod, base: str, path: str, payload: dict, *,
               timeout_s: Optional[float] = None, label: str = "") -> dict:
        response = self.client.post(f"{base}{path}", json=payload)
        response.raise_for_status()
        job_id = response.json()["id"]
        finished = jobs_mod.join(job_id, timeout=RUN.timeout_s if timeout_s is None else timeout_s)
        body = self.client.get(f"{base}/job/{job_id}").json()
        if not finished and body.get("status") in (None, "pending", "running"):
            body["status"] = "timeout"  # still running at the limit: say so
        verify_common.save_job_images(RUN, label or job_id, body)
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


def check_faceswap(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P7-02 -- Face Swap renders one capped job, base-independent (only the
    small ReActor tool resident, no diffusion base)."""
    log.clear()
    caps = api.client.get(f"{VS_BASE}/faceswap/caps").json()["caps"]
    problems: List[str] = []
    if "every frame" not in caps.get("expectation", ""):
        problems.append(f"expectation copy missing/unexpected: {caps.get('expectation')!r}")
    if caps.get("base_independent") is not True:
        problems.append(f"expected base_independent=True, got {caps.get('base_independent')}")

    job = api.submit(vs_jobs, f"{VS_BASE}/faceswap", "", {
        "source_image": _face_source(), "clip": _clip(), "restore": True,
    }, label="P7-02_faceswap")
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
        return bad("P7-02", "Face Swap: one capped job renders (base-independent)", "; ".join(problems))
    return ok(
        "P7-02", "Face Swap: one capped job renders (base-independent)", (
            f"expectation copy present ({caps['expectation']!r}); one swap job completed with ONLY "
            f"'{config.VIDEO_STUDIO_FACESWAP_KEY}' resident (no diffusion base); peak VRAM {peak:.2f}GB"
        ),
        hardware_note="REAL per-frame ReActor swap quality + temporal stability is DV-259/DV-260 (Task 7.2).",
    )


def check_upscale(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P7-03 -- Upscale renders one capped job, base-independent (only the
    small Real-ESRGAN tool resident, no diffusion base)."""
    log.clear()
    caps = api.client.get(f"{VS_BASE}/upscale/caps").json()["caps"]
    problems: List[str] = []
    if "slow" not in caps.get("expectation", "").lower():
        problems.append(f"expectation copy missing/unexpected: {caps.get('expectation')!r}")
    if caps.get("base_independent") is not True:
        problems.append(f"expected base_independent=True, got {caps.get('base_independent')}")

    job = api.submit(vs_jobs, f"{VS_BASE}/upscale", "", {"clip": _clip(), "scale": 2},
                     label="P7-03_upscale")
    if job.get("status") != "complete":
        problems.append(f"upscale status={job.get('status')} error={job.get('error')}")
    if job.get("meta", {}).get("base_independent") is not True:
        problems.append(f"job meta base_independent={job.get('meta', {}).get('base_independent')}")
    # The Enhance option (2026-12-08): the CPU steps run before the upscale and
    # load nothing extra (face restore off).
    enhanced = api.submit(vs_jobs, f"{VS_BASE}/upscale", "", {
        "clip": _clip(), "scale": 2,
        "enhance": {"auto_fix": True, "denoise": "light", "sharpen": 0.3},
    }, label="P7-03_upscale_enhance")
    applied = enhanced.get("meta", {}).get("enhance_applied") or []
    if enhanced.get("status") != "complete":
        problems.append(f"enhanced upscale status={enhanced.get('status')} error={enhanced.get('error')}")
    elif len(applied) != 3:
        problems.append(f"enhanced upscale applied {applied}, expected exposure/denoise/sharpen")
    loaded = model_manager.get_manager().status()["loaded_models"]
    if loaded != [config.VIDEO_STUDIO_UPSCALE_KEY]:
        problems.append(f"expected only '{config.VIDEO_STUDIO_UPSCALE_KEY}' resident, got {loaded}")

    peak = max(api.vram_used_gb(), _log_peak_vram_gb(log))
    ctx.note(peak)
    ctx.scenario_peaks["Upscale"] = peak
    if problems:
        return bad("P7-03", "Upscale: one capped job renders (base-independent)", "; ".join(problems))
    return ok(
        "P7-03", "Upscale: one capped job renders (base-independent)", (
            f"expectation copy present ({caps['expectation']!r}); one 2x upscale job completed, and "
            f"one Enhance + 2x job ({len(applied)} enhance steps), with ONLY "
            f"'{config.VIDEO_STUDIO_UPSCALE_KEY}' resident (no diffusion base); peak VRAM {peak:.2f}GB"
        ),
        hardware_note=("REAL per-frame Real-ESRGAN detail-recovery quality is DV-264 (Task 7.3); "
                       "the Enhance option on real footage (flicker, denoise, GFPGAN per frame) is DV-283."),
    )


def _engine_used(log: _LogCapture) -> bool:
    """True if a model was loaded or a ComfyUI workflow ran since `log.clear()`."""
    return log.has("running ComfyUI workflow") or _log_peak_vram_gb(log) > 0


def check_style(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P7-04 -- each of the six filter looks makes a clip with the source's size,
    length and sound, without a model."""
    name = "Style: the six filter looks render (no model)"
    log.clear()
    caps = api.client.get(f"{VS_BASE}/style/presets").json()["caps"]
    problems: List[str] = []
    if "nothing is invented" not in caps.get("expectation", ""):
        problems.append(f"expectation copy missing/unexpected: {caps.get('expectation')!r}")
    looks = [p["id"] for p in caps.get("presets", []) if not p["redrawn"]]
    if len(looks) != 6:
        problems.append(f"expected six filter looks, got {looks}")
    wanted = "video/mp4" if clip_io.ffmpeg_path() else "image/webp"
    lines: List[str] = []
    for look in looks:
        started = time.time()
        job = api.submit(vs_jobs, VS_BASE, "/style", _style_payload(preset=look),
                         label=f"P7-04_{look}")
        took = time.time() - started
        if job.get("status") != "complete":
            problems.append(f"{look}: status={job.get('status')} error={job.get('error')}")
            continue
        meta, out = job["meta"], job["clips"][0]
        clip = meta["clip"]
        if out["mime"] != wanted or not out["data_url"].startswith(f"data:{wanted}"):
            problems.append(f"{look}: expected {wanted}, got {out['mime']}")
        if clip["frames"] != min(meta["source_frames"], caps["max_frames"]):
            problems.append(f"{look}: {clip['frames']} frames from {meta['source_frames']}")
        if meta["audio_preserved"] != meta["source_has_audio"]:
            problems.append(f"{look}: the sound was lost")
        lines.append(f"{look} {clip['width']}x{clip['height']} {clip['frames']} frames {took:.1f}s")
    if _engine_used(log):
        problems.append("a model loaded or a ComfyUI workflow ran for a Style job")
    ctx.note(api.vram_used_gb())
    if problems:
        return bad("P7-04", name, "; ".join(problems))
    return ok(
        "P7-04", name,
        f"expectation copy present ({caps['expectation']!r}); {'; '.join(lines)}; no model loaded",
        hardware_note="each look reading as itself, with no shimmer, is DV-304 (look at the clips).",
    )


def check_style_needs_no_gpu(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P7-05 -- what another product has loaded stays loaded through a Style job: the
    VLM, then a Flux base. (Until 2026-12-15 this slot checked that Wan2.2 unloaded
    both and held the GPU alone.)"""
    name = "Style needs no GPU: what is loaded stays loaded"
    mgr = model_manager.get_manager()
    problems: List[str] = []
    lines: List[str] = []
    for product, key in (("text_hub", "vlm"), ("image_studio", "image_primary")):
        mgr.release_all()
        mgr.acquire(product, [key])
        before = api.vram_used_gb()
        log.clear()
        job = api.submit(vs_jobs, VS_BASE, "/style", _style_payload(), label=f"P7-05_with_{key}")
        after = api.vram_used_gb()
        if job.get("status") != "complete":
            problems.append(f"style with '{key}' loaded: status={job.get('status')} "
                            f"error={job.get('error')}")
        if mgr.status()["loaded_models"] != [key]:
            problems.append(f"expected '{key}' still loaded, got {mgr.status()['loaded_models']}")
        if abs(after - before) > verify_common.IDLE_SLACK_GB:
            problems.append(f"VRAM moved from {before:.2f} to {after:.2f}GB with '{key}' loaded")
        if _engine_used(log):
            problems.append(f"a model loaded or ComfyUI ran with '{key}' loaded")
        if mgr.exclusive_product() is not None:
            problems.append(f"the GPU is held by {mgr.exclusive_product()!r}")
        lines.append(f"'{key}' stayed loaded at {before:.2f} -> {after:.2f}GB")
        ctx.note(after)
    mgr.release_all()
    if problems:
        return bad("P7-05", name, "; ".join(problems))
    return ok("P7-05", name, "; ".join(lines) + "; no GPU lock was taken")


def check_style_redrawn(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P7-10 -- each look FLUX redraws: the clip keeps its size, length and sound, the
    page and the result say it was redrawn, and the two models never load together."""
    name = "Style: the looks redrawn by FLUX render"
    caps = api.client.get(f"{VS_BASE}/style/presets").json()["caps"]
    problems: List[str] = []
    lines: List[str] = []
    for look in (p for p in caps["presets"] if p["redrawn"]):
        log.clear()
        started = time.time()
        job = api.submit(vs_jobs, VS_BASE, "/style", _style_payload(preset=look["id"]),
                         label=f"P7-10_{look['id']}")
        took = time.time() - started
        if job.get("status") != "complete":
            problems.append(f"{look['id']}: status={job.get('status')} error={job.get('error')}")
            continue
        meta = job["meta"]
        clip = meta["clip"]
        if clip["frames"] != min(meta["source_frames"], caps["max_frames"]):
            problems.append(f"{look['id']}: {clip['frames']} frames from {meta['source_frames']}")
        if meta["audio_preserved"] != meta["source_has_audio"]:
            problems.append(f"{look['id']}: the sound was lost")
        if look["warning"] not in meta["note"]:
            problems.append(f"{look['id']}: the result doesn't say it was redrawn")
        loaded = model_manager.get_manager().status()["loaded_models"]
        if loaded != [config.VIDEO_STUDIO_REDRAW_KEY]:
            problems.append(f"{look['id']}: expected only FLUX still loaded, got {loaded}")
        peak = max(_log_peak_vram_gb(log), api.vram_used_gb())
        ctx.note(peak)
        ctx.scenario_peaks[f"Style ({look['label']})"] = peak
        lines.append(f"{look['id']} {clip['width']}x{clip['height']} {clip['frames']} frames, "
                     f"{meta['scenes']} scene(s), {meta['keyframes']} keyframes, {took:.1f}s, "
                     f"peak {peak:.2f}GB")
    if not lines and not problems:
        problems.append("no redrawn look is offered")
    if problems:
        return bad("P7-10", name, "; ".join(problems))
    return ok("P7-10", name, "; ".join(lines),
              hardware_note="the look itself, and no ghosting between keyframes, is DV-305.")


def check_staging_pan_zoom(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P7-06 -- the Phase-3 staging clip. Until 2026-12-15 this was the Wan2.2
    camera sweep, with a Flux<->Wan load-swap; now the staged photo is panned and
    zoomed in code. So the Flux base multi-view leaves loaded must still be there."""
    name = "Phase-3 staging clip (pan and zoom, no model)"
    mgr = model_manager.get_manager()
    mgr.release_all()
    mgr.acquire("image_studio", [config.IMAGE_STUDIO_MULTIVIEW_KEY])
    before = mgr.status()["loaded_models"]
    problems: List[str] = []
    clip: dict = {}

    log.clear()
    staged = RUN.inputs.get("staged_image")
    r = api.client.post(f"{STAGING_BASE}/sweep", json={
        "image": verify_common.file_data_url(staged) if staged else _img_data_url(512, 384)})
    if r.status_code != 200:
        problems.append(f"POST /sweep -> {r.status_code}: {r.text}")
    else:
        # The staging job poll route lives on the parent Image Studio router
        # (`/api/image_studio/job/{id}`), not under the `/staging` prefix.
        body = _poll(api.client, f"/api/image_studio/job/{r.json()['id']}")
        verify_common.save_job_images(RUN, "P7-06_staging_clip", body)
        clip = (body.get("meta") or {}).get("pan_zoom") or {}
        if body.get("status") != "complete":
            problems.append(f"clip job status={body.get('status')} error={body.get('error')}")
        images = body.get("images") or []
        if not images or not str(images[0].get("data_url", "")).startswith("data:"):
            problems.append(f"expected a rendered clip, got {images[:1]}")
        if mgr.status()["loaded_models"] != before:
            problems.append(f"the loaded models changed from {before} to "
                            f"{mgr.status()['loaded_models']}")
        if _engine_used(log):
            problems.append("a model loaded or a ComfyUI workflow ran for the clip")

    ctx.note(api.vram_used_gb())
    mgr.release_all()
    if problems:
        return bad("P7-06", name, "; ".join(problems))
    return ok(
        "P7-06", name, (
            f"POST /sweep made a {clip.get('seconds')} s clip ({clip.get('width')}x"
            f"{clip.get('height')}, {clip.get('frames')} frames) with no ComfyUI run; "
            f"{before} stayed loaded"
        ),
        hardware_note="the clip looking smooth, with no border and nothing invented, is DV-303.",
    )


def _poll(client: TestClient, url: str, *, timeout_s: Optional[float] = None) -> dict:
    deadline = time.time() + (RUN.timeout_s if timeout_s is None else timeout_s)
    body = client.get(url).json()
    while body.get("status") not in ("complete", "error", "cancelled") and time.time() < deadline:
        time.sleep(0.02)
        body = client.get(url).json()
    return body


def check_release_vram(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P7-07 -- Release VRAM frees what is resident (here the face-swap tool) and
    returns the meter to baseline."""
    baseline_before = api.vram_used_gb()
    warm_job = api.submit(vs_jobs, f"{VS_BASE}/faceswap", "", {
        "source_image": _face_source(), "clip": _clip()}, label="P7-07_faceswap_warm")
    loaded_before = api.models_status().get("loaded_models", [])
    warmed = warm_job.get("status") == "complete" and verify_common.vram_loaded(
        api.vram_used_gb(), ctx.baseline_vram_gb, real=RUN.real)

    api.release_vram()
    status_after = api.models_status()
    # Real mode: wait for the card to drop, and compare with the run's
    # starting reading (KI-148).
    vram_after = verify_common.wait_vram_idle(api.vram_used_gb, ctx.baseline_vram_gb,
                                              real=RUN.real, note=ctx.note)

    # The reading compared with: in real mode the run's starting one (KI-148);
    # `baseline_before` can still hold the previous job's models on the card.
    reference = ctx.baseline_vram_gb if RUN.real else baseline_before
    ok_flags = (
        warmed and bool(loaded_before) and status_after.get("loaded_models") == []
        and status_after.get("estimated_vram_gb", 1.0) == 0.0
        and verify_common.vram_idle(vram_after, reference, real=RUN.real, mock_slack_gb=0.5)
        and model_manager.get_manager().exclusive_product() is None
    )
    if not ok_flags:
        return bad(
            "P7-07", "Release VRAM returns to baseline",
            f"warmed={warmed} loaded_before={loaded_before} after={status_after} "
            f"vram={vram_after:.2f} baseline={reference:.2f} "
            f"exclusive={model_manager.get_manager().exclusive_product()!r}",
        )
    return ok(
        "P7-07", "Release VRAM returns to baseline",
        f"warmed by a face swap ({loaded_before} resident) -> POST /api/vram/release -> "
        f"nothing resident, meter back to {vram_after:.2f}GB (baseline {reference:.2f}GB)",
        hardware_note="Release VRAM dropping the REAL ReActor/Real-ESRGAN footprint to baseline "
        "is part of DV-259..DV-269.",
    )


def check_wipe_clean(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P7-08 -- leaving Video Studio wipes every sub-mode's jobs and unloads
    whatever engine is resident (here the face-swap tool)."""
    problems: List[str] = []

    style_job = api.submit(vs_jobs, VS_BASE, "/style", _style_payload(), label="P7-08_style")
    fs_job = api.submit(vs_jobs, f"{VS_BASE}/faceswap", "", {
        "source_image": _face_source() if RUN.real else _img_data_url(128, 128),
        "clip": _clip() if RUN.real else _clip_data_url(4),
    }, label="P7-08_faceswap")
    if style_job.get("status") != "complete" or fs_job.get("status") != "complete":
        problems.append(f"setup jobs failed: style={style_job.get('status')} faceswap={fs_job.get('status')}")

    api.wipe(config.VIDEO_STUDIO_PRODUCT_ID)

    style_404 = api.client.get(f"{VS_BASE}/job/{style_job.get('id')}").status_code
    fs_404 = api.client.get(f"{VS_BASE}/faceswap/job/{fs_job.get('id')}").status_code
    if style_404 != 404 or fs_404 != 404:
        problems.append(f"Video Studio session not wiped: style_get={style_404} faceswap_get={fs_404}")

    status = model_manager.get_manager().status()
    vram = verify_common.wait_vram_idle(api.vram_used_gb, ctx.baseline_vram_gb,
                                        real=RUN.real, note=ctx.note)
    if (status.get("loaded_models") != []
            or not verify_common.vram_idle(vram, ctx.baseline_vram_gb, real=RUN.real)):
        problems.append(f"expected a clean baseline after leaving Video Studio: status={status} vram={vram}")

    if problems:
        return bad("P7-08", "Leaving Video Studio wipes clean", "; ".join(problems))
    return ok(
        "P7-08", "Leaving Video Studio wipes clean",
        "with a style job AND a face-swap job both recorded, wiping the "
        f"'{config.VIDEO_STUDIO_PRODUCT_ID}' session 404s both job polls and unloads whatever engine "
        f"was resident -- nothing left, VRAM meter at {vram:.2f}GB",
        hardware_note="the same wipe on the production machine (nothing survives a page exit) is DV-274.",
    )


def check_peak_budget(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P7-09 -- EVERY job's own peak VRAM stayed within the 16GB budget, and
    the run's overall (worst-case) peak did too."""
    problems: List[str] = []
    lines = []
    for name, peak in ctx.scenario_peaks.items():
        lines.append(f"{name}: {peak:.2f}GB")
        if peak > VRAM_BUDGET_GB:
            problems.append(f"{name} peaked at {peak:.2f}GB > {VRAM_BUDGET_GB:.0f}GB budget")
    if ctx.peak_vram_gb > VRAM_BUDGET_GB:
        problems.append(f"overall run peaked at {ctx.peak_vram_gb:.2f}GB > {VRAM_BUDGET_GB:.0f}GB budget")
    # The filter looks and the staging clip use no VRAM.
    expected = {"Face Swap", "Upscale"} | {
        f"Style ({look['label']})" for look in config.VIDEO_STUDIO_REDRAW_LOOKS.values()}
    missing = expected - set(ctx.scenario_peaks)
    if missing:
        problems.append(f"missing recorded peak(s) for: {sorted(missing)}")
    if problems:
        return bad("P7-09", "Peak VRAM stayed <=16GB in EVERY job", "; ".join(problems))
    worst_name = max(ctx.scenario_peaks, key=lambda k: ctx.scenario_peaks[k])
    worst = ctx.scenario_peaks[worst_name]
    return ok(
        "P7-09", "Peak VRAM stayed <=16GB in EVERY job",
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
        check_faceswap,              # P7-02
        check_upscale,               # P7-03
        check_style,                 # P7-04
        check_style_needs_no_gpu,    # P7-05
        check_style_redrawn,         # P7-10 (here so that P7-09 counts its peak)
        check_staging_pan_zoom,      # P7-06
        check_release_vram,          # P7-07
        check_wipe_clean,            # P7-08
        check_peak_budget,           # P7-09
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
    print(f"  EXECUTION_MODE={config.EXECUTION_MODE}  comfy={config.component_mode('comfy')}  "
          f"vlm={config.component_mode('vlm')}  run={RUN.label()}  timeout={RUN.timeout_s:.0f}s")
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
    if RUN.real:
        print(f"  NOTE: real mode ({', '.join(RUN.engines)}) -- per-job peaks fold the card's meter")
        print("        (read after each job) into the Model Manager's load estimates; look at")
        print("        every saved clip (--out): a job can complete and still be wrong.")
    else:
        print("  NOTE: mock mode -- plumbing + the per-job scenarios + base-independence +")
        print("        VRAM ACCOUNTING verified. Style and the staging clip ran for real: they")
        print("        have no mock. Re-run with ComfyUI real to confirm face swap and upscale.")
    if not all_ok:
        print("  See the FAIL line(s) above.")
    print("=" * 78)
    return all_ok


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    verify_common.add_arguments(parser, mock_timeout_s=JOB_TIMEOUT_S)
    parser.add_argument("--clip", type=Path, default=None, metavar="P",
                        help="the clip for face swap, upscale and style (an mp4; real mode "
                        "needs one: an animated WebP can't reach VHS_LoadVideo, KI-093)")
    parser.add_argument("--face-source", type=Path, default=None, metavar="P",
                        help="P7-02, P7-08: the face to swap onto the clip (a synthetic photo)")
    parser.add_argument("--staged-image", type=Path, default=None, metavar="P",
                        help="P7-06: the staged room the pan-and-zoom clip moves across")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    global RUN
    args = parse_args(argv)
    RUN = verify_common.run_mode(args, engines=ENGINES, mock_timeout_s=JOB_TIMEOUT_S,
                                 inputs={"clip": args.clip, "face_source": args.face_source,
                                         "staged_image": args.staged_image})
    if config.component_mode("comfy") == "real" and "clip" not in RUN.inputs:
        print("[verify_phase7] warning: ComfyUI is real but no --clip was given; the drawn "
              "animated WebP can't reach VHS_LoadVideo (KI-093)", flush=True)
    verify_common.raise_comfy_execution_timeout(config, RUN.timeout_s)
    # The no-GPU meter (the Model Manager's estimate) only when every engine
    # here is a mock; with one real, the meter reads the card (KI-148).
    if not RUN.real:
        resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001

    from backend.main import app  # imported late, after the mode patch above

    model_manager.get_manager().release_all()
    session.get_store().wipe_all()

    print(f"[verify_phase7] booting the app in-process (TestClient) -- "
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
