"""Task 4.3 -- Phase 4 (Image-to-3D + rPPG) offline verification, automated at
the API level.

The runnable half of the phase-closing offline test. `docs/VERIFY_PHASE4.md` is
the human checklist walked with the network cable OUT; THIS script automates the
API-level checks in that checklist and prints PASS / FAIL per item.

    python scripts/verify_phase4.py

Boots the FastAPI app IN-PROCESS via `fastapi.testclient.TestClient` -- exactly
like `scripts/demo_image_3d.py` / `scripts/demo_rppg.py` and
`scripts/verify_phase2.py` / `scripts/verify_phase3.py` -- so it needs no
separate server process.

Phase 4 is "a good breather after Phase 3" (`dev_phases/PHASE_4_IMAGE3D_RPPG.md`)
-- two small, INDEPENDENT additions to Image Studio, never co-resident:

    Image-to-3D (TripoSR, ~6GB, service policy):
        3 single-object photos -> BiRefNet removal -> TripoSR reconstruction ->
        downloadable .glb/.obj mesh + a rendered turntable poster, with the
        single-object note visible and the offline three.js turntable bundled
        locally (no CDN).

    rPPG heart-rate (POS on CPU, 0GB):
        one STEADY clip -> a plausible BPM + waveform; one deliberately MOVING
        clip -> the honest "unreliable" result path (never a bogus number);
        both mandatory notices ("wellness/novelty, NOT medical" + the
        lighting/motion/skin-tone sensitivity caveat) ride on every job; the
        VRAM meter stays flat at 0 throughout (CPU only).

Then: TripoSR unloads on leaving Image Studio, Release VRAM returns to
baseline, and the session wipe clears both modes' uploads/results.

The check ids (P4-xx) map 1:1 to `docs/VERIFY_PHASE4.md`:

    P4-01   offline environment switches
    P4-02   opening Image Studio loads no model
    P4-03   Image-to-3D: 3 object photos -> valid mesh + turntable poster,
            ~6GB during (ONLY image_to_3d resident), single-object note visible
    P4-04   offline turntable: three.js loads from the LOCAL bundle (no CDN),
            the viewer parses the GLB in-memory (zero network requests)
    P4-05   TripoSR unloads on leaving Image Studio -> baseline (from logs)
    P4-06   opening rPPG loads nothing (CPU-only, meter flat)
    P4-07   rPPG: a STEADY clip yields a plausible BPM + waveform
    P4-08   rPPG: a deliberately MOVING clip triggers the unreliable path
    P4-09   both mandatory disclaimers present on every rPPG job
    P4-10   rPPG: zero VRAM throughout (CPU only, meter flat on both clips)
    P4-11   Release VRAM returns to baseline
    P4-12   session wipe clears image_3d + rppg uploads/results
    P4-13   peak VRAM stayed within the Phase-4 budget (~0-6GB, never stacked)

Sandbox vs. hardware (`dev_phases/01_SANDBOX_WORKFLOW.md`). In mock mode (the
sandbox default) every check runs for real against the real routing /
Model-Manager / idle-policy / session code paths -- video decode, the ROI trace,
the POS algorithm, the signal-quality gate, and the matplotlib waveform are ALL
genuine numpy/opencv/scipy on real pixels; only TripoSR's mesh RECONSTRUCTION
(a placeholder UV-sphere instead of the real network) and the VRAM *numbers*
(the Model Manager's MODEL_TABLE estimates, not a `pynvml` reading) are mocked.
So a green run here proves the plumbing, the lazy-load/unload/service-policy
orchestration, the quality-gate logic, and the VRAM accounting -- not mesh
quality or real gigabytes. Everything that needs the real TripoSR weights,
MediaPipe landmarks, a browser's Network panel, or `nvidia-smi` is registered in
`docs/DEFERRED_VERIFICATION.md` (Phase-4 rows DV-166..DV-175, plus this task's
DV-176..DV-178) and confirmed by re-running this exact script with
`OFFLINE_AI_EXECUTION_MODE=real` on the production machine with the network
unplugged.

Exit code: 0 iff nothing FAILED, else 1.
"""

from __future__ import annotations

import base64
import io
import logging
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Tuple

# Allow `python scripts/verify_phase4.py` from the repo root without install.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

import os  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from backend import config, model_manager, resource_monitor, session  # noqa: E402
from backend.products.image_studio import jobs  # noqa: E402
from backend.products.image_studio.image_3d import mesh_export  # noqa: E402

# Peak VRAM budget for the production card, per this phase's own "VRAM ~0-6GB"
# (`02_DEVELOPMENT_PLAN.md` "Phase 4"), well under the 16GB production budget.
VRAM_BUDGET_GB = 6.0
# How long a single Image Studio job may take to reach a terminal status.
JOB_TIMEOUT_S = 30.0
IMAGE_STUDIO_PRODUCT_ID = "image_studio"
IMAGE_3D_PREFIX = "/api/image_studio/image_3d"
RPPG_PREFIX = "/api/image_studio/rppg"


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
    mesh_jobs: List[dict] = field(default_factory=list)  # kept for P4-05/P4-12's checks
    rppg_jobs: List[dict] = field(default_factory=list)  # kept for P4-09's disclaimer check

    def note(self, used_gb: float) -> None:
        self.vram_samples += 1
        if used_gb > self.peak_vram_gb:
            self.peak_vram_gb = used_gb


class _LogCapture(logging.Handler):
    """Captures every `offline_ai.*` log record emitted while attached, so the
    TripoSR-unload / service-policy claims can be asserted straight from the log
    line a real Phase-8 operator would read in the server console."""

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


def _to_data_url(image: Image.Image, mime: str = "image/png") -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return f"data:{mime};base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _object_photo(kind: str) -> str:
    """A synthetic single-object photo (a coloured shape on a plain field) --
    mirrors `scripts/demo_image_3d.py`'s "3 object photos" manual test."""
    img = Image.new("RGB", (600, 800), (238, 236, 230))
    d = ImageDraw.Draw(img)
    if kind == "mug":
        d.ellipse([180, 300, 420, 560], fill=(190, 70, 60))
        d.ellipse([400, 360, 480, 500], outline=(150, 55, 48), width=22)
    elif kind == "vase":
        d.polygon([(300, 250), (380, 560), (220, 560)], fill=(70, 120, 170))
        d.ellipse([250, 230, 350, 290], fill=(90, 145, 195))
    else:  # "toy"
        d.rectangle([230, 320, 370, 540], fill=(90, 170, 90))
        d.ellipse([250, 250, 350, 350], fill=(120, 200, 120))
    return _to_data_url(img)


def _synth_face(w: int, h: int, seed: int = 7):
    """A textured head-on synthetic "face" -- mirrors `scripts/demo_rppg.py`."""
    import cv2
    import numpy as np

    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.float64)
    yy, xx = np.mgrid[0:h, 0:w]
    img[:, :, 0] = 150 + 20 * np.sin(xx / 9.0)
    img[:, :, 1] = 120 + 16 * np.cos(yy / 8.0)
    img[:, :, 2] = 110 + 12 * np.sin((xx + yy) / 15.0)
    img += rng.normal(0, 48, (h, w, 1))
    cv2.circle(img, (int(w * 0.40), int(h * 0.36)), max(2, w // 22), (30, 30, 30), -1)
    cv2.circle(img, (int(w * 0.60), int(h * 0.36)), max(2, w // 22), (30, 30, 30), -1)
    return np.clip(img, 0, 255)


def _write_clip(path: Path, *, fps: int = 30, seconds: float = 20, bpm: float = 72,
                amp: float = 6.0, motion_px: int = 0, w: int = 192, h: int = 144) -> Path:
    """A synthetic face clip with an embedded green-channel pulse (mirrors
    `scripts/demo_rppg.py`): STEADY when `motion_px=0`, deliberately MOVING
    (jittered frame-to-frame) when `motion_px>0`."""
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError("opencv could not open an mp4 writer (need ffmpeg support)")
    base = _synth_face(w, h)
    rng = np.random.default_rng(1)
    for i in range(int(fps * seconds)):
        frame = base.copy()
        frame[:, :, 1] += amp * math.sin(2 * math.pi * bpm / 60.0 * i / fps)
        frame = np.clip(frame, 0, 255).astype(np.uint8)
        if motion_px:
            sx = int(rng.integers(-motion_px, motion_px + 1))
            sy = int(rng.integers(-motion_px, motion_px + 1))
            frame = np.roll(frame, (sy, sx), axis=(0, 1))
        writer.write(frame)
    writer.release()
    return path


def _clip_data_url(path: Path) -> str:
    return "data:video/mp4;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _data_url_bytes(data_url: str) -> bytes:
    return base64.b64decode(data_url.split(",", 1)[1])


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
        response = self.client.get(f"/api/image_studio/job/{job_id}")
        response.raise_for_status()
        body = response.json()
        if not finished:
            body.setdefault("status", "timeout")
        return body


# ===========================================================================
# The checks (P4-xx), in journey order
# ===========================================================================


def check_offline_environment(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P4-01 -- the offline switches are set (Phase 0 already proved the whole
    app boots under them); every check here runs purely against the in-process
    app -- nothing makes an outbound network call."""
    problems: List[str] = []
    for name, want in (("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1")):
        got = os.environ.get(name)
        if got != want:
            problems.append(f"{name}={got!r} (want {want!r})")
    if not os.environ.get("HF_HOME"):
        problems.append("HF_HOME unset")
    if problems:
        return bad("P4-01", "Offline environment", "; ".join(problems))
    return ok(
        "P4-01", "Offline environment",
        f"offline switches set; EXECUTION_MODE={config.EXECUTION_MODE}, "
        f"triposr mode={config.component_mode('triposr')}, "
        f"rppg mode={config.component_mode('rppg')}",
        hardware_note="the network cable physically OUT + zero outbound requests on "
        "the production machine is DV-176 (mirrors DV-159/DV-125/DV-068/DV-037).",
    )


def check_pane_open_loads_nothing(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P4-02 -- opening Image Studio loads no model; both Phase-4 modes are
    lazy-load (nothing resident until a photo/clip is submitted)."""
    api.activate(IMAGE_STUDIO_PRODUCT_ID)
    status = api.models_status()
    vram = api.vram_used_gb()
    ctx.note(vram)
    ok_flags = status.get("loaded_models") == [] and status.get("estimated_vram_gb", 1.0) == 0.0 and vram == 0.0
    if not ok_flags:
        return bad("P4-02", "Opening Image Studio loads no model", f"status={status} vram={vram}")
    return ok(
        "P4-02", "Opening Image Studio loads no model",
        f"activating Image Studio loaded nothing (loaded_models={status['loaded_models']}, "
        f"vram={vram:.2f}GB)",
    )


def check_image_3d_reconstruct(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P4-03 -- Image-to-3D on 3 single-object photos (the task's "manual test
    with 3 object photos"): each yields a downloadable, structurally-valid
    `.glb`/`.obj` mesh + a turntable poster, with ONLY `image_to_3d` (~6GB)
    resident during reconstruction -- nothing else co-resident (service
    policy) -- and the visible single-object note."""
    photos = [("mug", "a red mug"), ("vase", "a blue vase"), ("toy", "a green toy")]
    problems: List[str] = []
    for kind, label in photos:
        log.clear()
        job = api.submit(f"{IMAGE_3D_PREFIX}/reconstruct", {"image": _object_photo(kind), "mc_resolution": 256})
        meta = job.get("meta") or {}
        mesh = meta.get("mesh") or {}
        during_loaded = meta.get("loaded_models")
        during_vram = meta.get("est_vram_gb")
        ctx.note(api.vram_used_gb())

        if job.get("status") != "complete" or not job.get("images"):
            problems.append(f"[{label}] status={job.get('status')} images={len(job.get('images') or [])}")
            continue
        glb_url = (mesh.get("glb") or {}).get("data_url")
        obj_url = (mesh.get("obj") or {}).get("data_url")
        if not glb_url or not obj_url:
            problems.append(f"[{label}] missing glb/obj data_url on the job meta")
            continue
        try:
            parsed = mesh_export.parse_glb(_data_url_bytes(glb_url))
        except Exception as exc:  # noqa: BLE001
            problems.append(f"[{label}] .glb did not parse as valid glTF: {exc}")
            continue
        if "asset" not in parsed.get("json", {}):
            problems.append(f"[{label}] parsed glTF missing 'asset'")
        if during_loaded != [config.IMAGE_STUDIO_3D_KEY]:
            problems.append(f"[{label}] loaded_models={during_loaded}, expected exactly "
                            f"[{config.IMAGE_STUDIO_3D_KEY!r}] (nothing else co-resident)")
        if during_vram != config.MODEL_TABLE[config.IMAGE_STUDIO_3D_KEY].vram_gb:
            problems.append(f"[{label}] est_vram_gb={during_vram}, expected "
                            f"{config.MODEL_TABLE[config.IMAGE_STUDIO_3D_KEY].vram_gb}")
        if meta.get("note") != config.IMAGE_STUDIO_3D_SINGLE_OBJECT_NOTE:
            problems.append(f"[{label}] single-object note missing/mismatched on the job meta")
        if not log.has("TripoSR resident", "service policy", "nothing else co-resident"):
            problems.append(f"[{label}] assert-from-logs: the TripoSR-resident/service-policy "
                            f"line was not emitted")
        ctx.mesh_jobs.append(job)
    if problems:
        return bad("P4-03", "Image-to-3D: 3 object photos -> mesh + turntable poster", "; ".join(problems))
    return ok(
        "P4-03", "Image-to-3D: 3 object photos -> mesh + turntable poster",
        f"{len(photos)}/{len(photos)} photos -> valid downloadable .glb/.obj + a poster; "
        f"during reconstruction ONLY {config.IMAGE_STUDIO_3D_KEY!r} resident at "
        f"{config.MODEL_TABLE[config.IMAGE_STUDIO_3D_KEY].vram_gb:.1f}GB (nothing else); "
        f"single-object note visible on every job",
        hardware_note="real TripoSR mesh quality (not a placeholder UV-sphere) is DV-166; "
        "the real BiRefNet-cutout -> isolated-object hand-off is DV-168.",
    )


def check_turntable_offline_bundle(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P4-04 -- the interactive turntable loads from the LOCALLY BUNDLED
    three.js (no CDN) and parses the mesh from an in-memory ArrayBuffer, never
    fetching it -- the structural half of "zero network requests"; the actual
    browser Network-panel observation is a Phase-8 row (DV-169)."""
    three_dir = config.IMAGE_STUDIO_3D_THREEJS_BUNDLE_DIR
    bundle_files = ("three.min.js", "GLTFLoader.js", "OrbitControls.js")
    bundle = {n: (three_dir / n).exists() and (three_dir / n).stat().st_size > 1000 for n in bundle_files}
    html_path = config.FRONTEND_PAGES_DIR / "image_studio.html"
    html = html_path.read_text(encoding="utf-8")
    references_local = all(f"/js/vendor/three/{n}" in html for n in bundle_files) and "/js/image3d_viewer.js" in html
    lowered = html.lower()
    no_cdn = not any(c in lowered for c in ("unpkg.com", "cdn.jsdelivr", "cdnjs.", "//threejs.org"))
    viewer_path = config.FRONTEND_JS_DIR / "image3d_viewer.js"
    viewer_src = viewer_path.read_text(encoding="utf-8") if viewer_path.exists() else ""

    problems: List[str] = []
    if not all(bundle.values()):
        problems.append(f"missing/truncated bundle file(s): {bundle}")
    if not references_local:
        problems.append("the page does not reference all local bundle files + the viewer script")
    if not no_cdn:
        problems.append("the page references a CDN for three.js")
    if "GLTFLoader" not in viewer_src or ".parse(" not in viewer_src:
        problems.append("the viewer does not parse the GLB via GLTFLoader.parse(...)")
    if "base64ToArrayBuffer" not in viewer_src and "ArrayBuffer" not in viewer_src:
        problems.append("the viewer does not decode the mesh to an in-memory ArrayBuffer")
    if problems:
        return bad("P4-04", "Turntable: local three.js bundle, zero network requests", "; ".join(problems))
    return ok(
        "P4-04", "Turntable: local three.js bundle, zero network requests",
        f"bundle present at {three_dir} ({', '.join(bundle_files)}); the page references "
        f"only /js/vendor/three/* (no CDN); the viewer parses the GLB from an in-memory "
        f"ArrayBuffer via GLTFLoader.parse(), never a URL fetch",
        hardware_note="the actual zero-request observation in the browser DevTools Network "
        "panel with the cable OUT is DV-169.",
    )


def check_triposr_unloads_on_exit(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P4-05 -- leaving Image Studio unloads TripoSR (service policy) and the
    meter returns to baseline, confirmed from the literal unload log line."""
    if not ctx.mesh_jobs:
        return bad("P4-05", "TripoSR unloads on leaving Image Studio", "no prior reconstruction to unload from")
    loaded_before = api.models_status().get("loaded_models", [])
    log.clear()
    api.wipe(IMAGE_STUDIO_PRODUCT_ID)
    status_after = api.models_status()
    vram_after = api.vram_used_gb()
    ctx.note(vram_after)
    problems: List[str] = []
    if config.IMAGE_STUDIO_3D_KEY not in loaded_before:
        problems.append(f"expected TripoSR resident before leaving, loaded_before={loaded_before}")
    if status_after.get("loaded_models") != []:
        problems.append(f"expected nothing loaded after leaving, got {status_after.get('loaded_models')}")
    if status_after.get("estimated_vram_gb", 1.0) != 0.0 or vram_after != 0.0:
        problems.append(f"expected VRAM at baseline (0.0), got est={status_after.get('estimated_vram_gb')} "
                        f"vram={vram_after}")
    if not log.has("unloaded", "TripoSR"):
        problems.append("assert-from-logs: the TripoSR-unload line was not emitted")
    if problems:
        return bad("P4-05", "TripoSR unloads on leaving Image Studio", "; ".join(problems))
    return ok(
        "P4-05", "TripoSR unloads on leaving Image Studio",
        f"leaving Image Studio (loaded_before={loaded_before}) unloaded TripoSR -> "
        f"loaded_models=[], VRAM back to {vram_after:.2f}GB",
        hardware_note="real TripoSR (torch CUDA weights) releasing real GPU memory on unload is DV-167.",
    )


def check_rppg_pane_open_loads_nothing(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P4-06 -- opening rPPG loads nothing; rPPG is CPU-only (MODEL_TABLE key
    `rppg`, 0GB) so the meter stays flat even once it IS acquired -- checked
    here before any clip is submitted."""
    api.activate(IMAGE_STUDIO_PRODUCT_ID)
    status = api.models_status()
    vram = api.vram_used_gb()
    ctx.note(vram)
    ok_flags = status.get("loaded_models") == [] and status.get("estimated_vram_gb", 1.0) == 0.0 and vram == 0.0
    if not ok_flags:
        return bad("P4-06", "Opening rPPG loads nothing", f"status={status} vram={vram}")
    return ok(
        "P4-06", "Opening rPPG loads nothing",
        f"activating Image Studio (fresh) loaded nothing (loaded_models={status['loaded_models']}, "
        f"vram={vram:.2f}GB)",
    )


def _rppg_estimate(api: Api, ctx: Context, clip_dir: Path, *, name: str, motion_px: int) -> dict:
    clip_path = _write_clip(clip_dir / f"{name}.mp4", seconds=20, bpm=72, motion_px=motion_px)
    job = api.submit(f"{RPPG_PREFIX}/estimate", {"clip": _clip_data_url(clip_path)})
    ctx.note(api.vram_used_gb())
    ctx.rppg_jobs.append(job)
    return job


def check_rppg_steady_clip(api: Api, ctx: Context, log: _LogCapture, clip_dir: Path) -> CheckResult:
    """P4-07 -- a steady, well-lit clip yields a plausible BPM + a real
    waveform PNG (not the unreliable path)."""
    job = _rppg_estimate(api, ctx, clip_dir, name="steady", motion_px=0)
    meta = job.get("meta") or {}
    problems: List[str] = []
    if job.get("status") != "complete" or not job.get("images"):
        problems.append(f"status={job.get('status')} images={len(job.get('images') or [])}")
    if meta.get("reliable") is not True:
        problems.append(f"expected reliable=True on a steady clip, got {meta.get('reliable')} "
                        f"(reason={meta.get('reason')!r})")
    bpm = meta.get("bpm")
    plausible = isinstance(bpm, (int, float)) and config.RPPG_MIN_BPM <= bpm <= config.RPPG_MAX_BPM
    if not plausible:
        problems.append(f"expected a plausible BPM in [{config.RPPG_MIN_BPM}, {config.RPPG_MAX_BPM}], got {bpm}")
    png = _data_url_bytes((job.get("images") or [{}])[0].get("data_url", "data:,")) if job.get("images") else b""
    if len(png) < 500:  # a real matplotlib PNG is comfortably larger than this
        problems.append(f"waveform PNG looks truncated/empty ({len(png)} bytes)")
    if problems:
        return bad("P4-07", "rPPG: a steady clip yields a plausible BPM + waveform", "; ".join(problems))
    return ok(
        "P4-07", "rPPG: a steady clip yields a plausible BPM + waveform",
        f"reliable=True, BPM={bpm}, waveform PNG {len(png)} bytes",
        hardware_note="a real webcam-recorded steady clip's BPM landing within a few BPM of a "
        "reference pulse-oximeter reading is DV-174.",
    )


def check_rppg_bad_clip(api: Api, ctx: Context, log: _LogCapture, clip_dir: Path) -> CheckResult:
    """P4-08 -- a deliberately MOVING clip triggers the honest "unreliable"
    result path instead of a bogus BPM number."""
    job = _rppg_estimate(api, ctx, clip_dir, name="moving", motion_px=20)
    meta = job.get("meta") or {}
    problems: List[str] = []
    if job.get("status") != "complete":
        problems.append(f"expected the job to COMPLETE with an honest result, got status={job.get('status')}")
    if meta.get("reliable") is not False:
        problems.append(f"expected reliable=False on a deliberately moving clip, got {meta.get('reliable')}")
    if meta.get("bpm") is not None:
        problems.append(f"expected bpm=None (no bogus number) on the unreliable path, got {meta.get('bpm')}")
    reason = meta.get("reason") or ""
    if "retry" not in reason.lower() or "steady" not in reason.lower():
        problems.append(f"expected the 'retry with steady lighting and stillness' guidance in the "
                        f"reason, got {reason!r}")
    if problems:
        return bad("P4-08", "rPPG: a moving clip triggers the unreliable-result path", "; ".join(problems))
    return ok(
        "P4-08", "rPPG: a moving clip triggers the unreliable-result path",
        f"reliable=False, bpm=None, reason={reason!r}",
        hardware_note="the gate thresholds tuned against real motion/lighting variation is DV-174.",
    )


def check_rppg_disclaimers(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P4-09 -- both mandatory notices ride on every rPPG job, reliable or not
    -- checked directly on the P4-07 (reliable) and P4-08 (unreliable) jobs'
    own `meta.notices`, not just the config defaults."""
    if len(ctx.rppg_jobs) < 2:
        return bad("P4-09", "rPPG: both mandatory disclaimers present",
                   "no prior rPPG jobs to inspect (P4-07/P4-08 must run first)")
    not_medical = config.RPPG_NOTICE_NOT_MEDICAL
    sensitivity = config.RPPG_NOTICE_SENSITIVITY
    problems: List[str] = []
    if "NOT a medical device" not in not_medical:
        problems.append(f"RPPG_NOTICE_NOT_MEDICAL missing the 'NOT a medical device' wording: {not_medical!r}")
    if "skin tone" not in sensitivity.lower():
        problems.append(f"RPPG_NOTICE_SENSITIVITY missing the skin-tone caveat: {sensitivity!r}")
    for job in ctx.rppg_jobs:
        notices = (job.get("meta") or {}).get("notices") or {}
        if notices.get("not_medical") != not_medical or notices.get("sensitivity") != sensitivity:
            problems.append(f"job {job.get('id')} meta.notices={notices} does not match config")
    if problems:
        return bad("P4-09", "rPPG: both mandatory disclaimers present", "; ".join(problems))
    return ok(
        "P4-09", "rPPG: both mandatory disclaimers present",
        f"not_medical={not_medical!r}; sensitivity={sensitivity!r}; both carried verbatim on "
        f"every rPPG job's meta.notices (confirmed on {len(ctx.rppg_jobs)} jobs, reliable and not)",
    )


def check_rppg_zero_vram(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P4-10 -- rPPG never moves the VRAM meter: CPU-only, 0GB in MODEL_TABLE,
    confirmed across both the steady and moving clips already run."""
    status = api.models_status()
    vram = api.vram_used_gb()
    ctx.note(vram)
    ok_flags = status.get("loaded_models") == [config.RPPG_KEY] and status.get("estimated_vram_gb") == 0.0 and vram == 0.0
    if not ok_flags:
        return bad("P4-10", "rPPG: zero VRAM throughout (CPU only)", f"status={status} vram={vram}")
    return ok(
        "P4-10", "rPPG: zero VRAM throughout (CPU only)",
        f"after 2 estimates, loaded_models={status['loaded_models']}, estimated_vram_gb=0.0, "
        f"meter reads {vram:.2f}GB -- flat throughout",
        hardware_note="the real nvidia-smi meter never moving during a real estimate is DV-175.",
    )


def check_release_vram(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P4-11 -- Release VRAM frees every Phase-4 model and returns to
    baseline, from a warm state (TripoSR resident)."""
    api.wipe(IMAGE_STUDIO_PRODUCT_ID)
    model_manager.get_manager().release_all()
    baseline = api.vram_used_gb()

    job = api.submit(f"{IMAGE_3D_PREFIX}/reconstruct", {"image": _object_photo("mug"), "mc_resolution": 256})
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
        return bad("P4-11", "Release VRAM returns to baseline",
                   f"loaded_before={loaded_before} after={status_after} "
                   f"vram={vram_after:.2f} baseline={baseline:.2f} job_status={job.get('status')}")
    return ok(
        "P4-11", "Release VRAM returns to baseline",
        f"reconstructed with {loaded_before} loaded -> POST /api/vram/release -> nothing "
        f"resident, meter back to {vram_after:.2f}GB (baseline {baseline:.2f}GB)",
        hardware_note="Release VRAM dropping the REAL ~6GB TripoSR footprint to baseline is "
        "DV-167 (mirrors DV-003/DV-013/DV-159).",
    )


def check_session_wipe(api: Api, ctx: Context, log: _LogCapture, clip_dir: Path) -> CheckResult:
    """P4-12 -- leaving Image Studio wipes both modes' uploads/results: a
    later poll of either job id 404s and nothing survives on disk."""
    api.wipe(IMAGE_STUDIO_PRODUCT_ID)
    model_manager.get_manager().release_all()
    store = session.get_store()

    mesh_job = api.submit(f"{IMAGE_3D_PREFIX}/reconstruct", {"image": _object_photo("toy"), "mc_resolution": 256})
    clip_path = _write_clip(clip_dir / "wipe_check.mp4", seconds=6, motion_px=0)
    rppg_job = api.submit(f"{RPPG_PREFIX}/estimate", {"clip": _clip_data_url(clip_path)})
    ctx.note(api.vram_used_gb())

    temp_dir = store.temp_dir(IMAGE_STUDIO_PRODUCT_ID)
    had_uploads = temp_dir.exists() and any(temp_dir.rglob("*"))
    mesh_before = api.client.get(f"/api/image_studio/job/{mesh_job['id']}").status_code
    rppg_before = api.client.get(f"/api/image_studio/job/{rppg_job['id']}").status_code

    api.wipe(IMAGE_STUDIO_PRODUCT_ID)
    ctx.note(api.vram_used_gb())

    temp_gone = not temp_dir.exists()
    mesh_after = api.client.get(f"/api/image_studio/job/{mesh_job['id']}").status_code
    rppg_after = api.client.get(f"/api/image_studio/job/{rppg_job['id']}").status_code

    ok_flags = (
        had_uploads and mesh_before == 200 and rppg_before == 200 and temp_gone
        and mesh_after == 404 and rppg_after == 404
    )
    if not ok_flags:
        return bad("P4-12", "Session wipe clears image_3d + rppg uploads/results",
                   f"had_uploads={had_uploads} mesh_before={mesh_before} rppg_before={rppg_before} "
                   f"temp_gone={temp_gone} mesh_after={mesh_after} rppg_after={rppg_after}")
    return ok(
        "P4-12", "Session wipe clears image_3d + rppg uploads/results",
        "a reconstruction and an estimate both existed pre-wipe; after leaving Image Studio "
        "the temp folder is gone and both job polls 404",
        hardware_note="the same wipe on the production machine (nothing survives a page exit) "
        "is DV-176.",
    )


def check_peak_budget(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P4-13 -- across the whole run, peak VRAM never exceeded this phase's own
    ~0-6GB budget (`02_DEVELOPMENT_PLAN.md` "Phase 4" VRAM row) -- the two
    modes never stack (TripoSR ~6GB alone; rPPG 0GB alone)."""
    peak = ctx.peak_vram_gb
    if peak > VRAM_BUDGET_GB:
        return bad("P4-13", "Peak VRAM stayed within the Phase-4 budget (~0-6GB)",
                   f"peak {peak:.2f}GB exceeded the {VRAM_BUDGET_GB:.0f}GB budget")
    return ok(
        "P4-13", "Peak VRAM stayed within the Phase-4 budget (~0-6GB)",
        f"peak observed across the run: {peak:.2f}GB over {ctx.vram_samples} sample(s) "
        f"(budget {VRAM_BUDGET_GB:.0f}GB) -- TripoSR (~6GB) and rPPG (0GB) never co-resident",
        hardware_note="real peak VRAM staying ~6GB during TripoSR and flat-0 during rPPG "
        "(nvidia-smi -l 1) is DV-167/DV-175.",
    )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def _build_checks() -> List[Tuple[str, Callable]]:
    return [
        ("basic", check_offline_environment),         # P4-01
        ("basic", check_pane_open_loads_nothing),      # P4-02
        ("basic", check_image_3d_reconstruct),         # P4-03
        ("basic", check_turntable_offline_bundle),     # P4-04
        ("basic", check_triposr_unloads_on_exit),      # P4-05
        ("basic", check_rppg_pane_open_loads_nothing),  # P4-06
        ("clip", check_rppg_steady_clip),              # P4-07
        ("clip", check_rppg_bad_clip),                 # P4-08
        ("basic", check_rppg_disclaimers),             # P4-09
        ("basic", check_rppg_zero_vram),                # P4-10
        ("basic", check_release_vram),                  # P4-11
        ("clip", check_session_wipe),                   # P4-12
        ("basic", check_peak_budget),                     # P4-13
    ]


def _run_one(kind: str, check: Callable, api: Api, ctx: Context, log: _LogCapture,
            clip_dir: Path) -> CheckResult:
    try:
        if kind == "clip":
            return check(api, ctx, log, clip_dir)
        return check(api, ctx, log)
    except Exception as exc:  # noqa: BLE001 -- a crashed check is a FAIL, not a stop
        name = check.__name__.replace("check_", "").replace("_", " ")
        return bad("P4-??", name, f"check raised {type(exc).__name__}: {exc}")


def run_checks(api: Api, ctx: Context, log: _LogCapture, clip_dir: Path) -> List[CheckResult]:
    model_manager.get_manager().release_all()
    session.get_store().wipe_all()
    ctx.baseline_vram_gb = api.vram_used_gb()
    ctx.note(ctx.baseline_vram_gb)
    return [_run_one(kind, check, api, ctx, log, clip_dir) for kind, check in _build_checks()]


def print_report(results: List[CheckResult], ctx: Context) -> bool:
    print()
    print("=" * 78)
    print("  OFFLINE AI -- Phase 4 (Image-to-3D + rPPG) offline verification")
    print("  scripts/verify_phase4.py")
    print(f"  EXECUTION_MODE={config.EXECUTION_MODE}  triposr={config.component_mode('triposr')}  "
          f"rppg={config.component_mode('rppg')}")
    print("=" * 78)
    for r in results:
        mark = {"pass": "PASS", "fail": "FAIL"}[r.status]
        print(f"  [{mark}] {r.check_id}  {r.name}")
        if r.detail:
            print(f"         {r.detail}")
        if r.passed and r.hardware_note:
            print(f"         (real-hardware follow-up: {r.hardware_note})")
    passed = sum(1 for r in results if r.passed)
    failed = sum(1 for r in results if r.failed)
    total = len(results)
    print("-" * 78)
    all_ok = failed == 0
    verdict = "PASS" if all_ok else "FAIL"
    print(f"  PHASE 4 OFFLINE VERIFY: {verdict}  ({passed} passed, {failed} failed / {total} checks)")
    print(f"  Peak VRAM observed: {ctx.peak_vram_gb:.2f}GB / {VRAM_BUDGET_GB:.0f}GB budget "
          f"({ctx.vram_samples} samples)")
    print()
    if config.EXECUTION_MODE != "real":
        print("  NOTE: mock mode -- plumbing + lazy-load/unload/service-policy ORCHESTRATION +")
        print("        the quality-gate LOGIC + VRAM ACCOUNTING verified. Re-run with")
        print("        OFFLINE_AI_EXECUTION_MODE=real on the machine (network cable OUT) to")
        print("        confirm DV-166..DV-178.")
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

    print(f"[verify_phase4] booting the app in-process (TestClient) -- "
          f"EXECUTION_MODE={config.EXECUTION_MODE}")
    log_capture, uninstall_log_capture = _install_log_capture()
    import tempfile
    clip_dir = Path(tempfile.mkdtemp(prefix="offline_ai_verify_phase4_clips_"))
    try:
        with TestClient(app) as client:
            api = Api(client)
            ctx = Context()
            results = run_checks(api, ctx, log_capture, clip_dir)
            all_ok = print_report(results, ctx)
    finally:
        uninstall_log_capture()
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
