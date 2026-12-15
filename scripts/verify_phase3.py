"""Task 3.7 -- Phase 3 (Virtual Staging) offline verification, automated at the
API level.

The runnable half of the phase-closing offline test for the #1-priority
workflow. `docs/VERIFY_PHASE3.md` is the human checklist walked with the
network cable OUT; THIS script automates the API-level checks in that
checklist and prints PASS / FAIL / SKIP per item.

    python scripts/verify_phase3.py

Boots the FastAPI app IN-PROCESS via `fastapi.testclient.TestClient` -- exactly
like Tasks 3.1-3.5's own mock-mode demos (`scripts/staging_structure_demo.py`,
`staging_demo.py`, `place_furniture_demo.py`, `multiview_demo.py`,
`finishing_demo.py`) and `scripts/verify_phase2.py` -- so it needs no separate
server process.

What it drives is the WHOLE staging journey on ONE room photo, in order, WITHOUT
wiping between steps (so the per-upload structure cache is reused and the control
base stays resident for "refine again", exactly as an operator would experience
it):

    upload -> structure -> furnish -> restyle(+reference) ->
    exterior -> [Q4_K_M fallback] -> place furniture -> multi-view ->
    camera sweep (the Flux<->Wan load-swap) -> touch-up -> upscale ->
    geometry-fidelity spot check (lineart overlay) -> export -> Release VRAM
    -> session wipe.

The check ids (P3-xx) map 1:1 to `docs/VERIFY_PHASE3.md`:

    P3-01   offline environment switches
    P3-02   opening the staging pane loads no model
    P3-03   structure extraction (base-independent preprocessors, no Flux base)
    P3-04   structure cache reuse (a second op skips preprocessing)
    P3-05   furnish (empty room -> furnished)         Fill band, VLM floor phrase
    P3-06   restyle WITH a reference image            <- the VLM reads the reference
    P3-07   exterior staging                          the control recipe
    P3-08   Q4_K_M OOM fallback path                  <- forced-OOM downgrade
    P3-09   Place My Furniture (masked placement)     paste + one blend pass
    P3-10   multi-view (3 consistent angles, seed locked)
    P3-11   the Flux<->Wan swap ordering (camera sweep)   <- verified from logs
    P3-12   touch-up (Fill Q5_K_S finishing inpaint)
    P3-13   upscale (base-independent, Flux unloaded first)
    P3-14   geometry-fidelity spot check (lineart overlay)
    P3-15   export with disclosure + retained original    <- SKIPPED, see below
    P3-16   Release VRAM returns to baseline
    P3-17   session wipe clears staging uploads / results / structure cache
    P3-18   per-step peak VRAM stayed <16GB (the ~13-15GB stacked cases flagged)

**P3-15 is intentionally SKIPPED.** Task 3.6 (the AB-723 disclosure export +
retained original) was deliberately NOT implemented -- the project owner scoped
it out as unnecessary for this project. This script does not fake a pass on it:
it confirms the export endpoint is genuinely absent (a POST 404s) and reports
the item as SKIP with that reason, so the run is honest about what is and is not
covered (`dev_phases/01_SANDBOX_WORKFLOW.md` rule 5: "never fake a pass"). A
SKIP does not count as a failure; the run's verdict is PASS iff nothing FAILED.

Two things this script asserts throughout, per the task's own wording:

  * **The stacked-control VRAM envelope.** Every staging step records its
    Model-Manager VRAM estimate + the module's finer per-pass estimate
    (`est_peak_vram_gb`; `est_stacked_vram_gb` equals it now that every staging
    job is one pass). The per-step VRAM table is printed (and committed into
    `docs/VERIFY_PHASE3.md`), with the ~13-15GB cases -- the exterior geometry
    pass (~15.5GB, two co-resident ControlNets) and the furnish/restyle Fill
    band (~13.5GB, Fill + one ControlNet) -- flagged. (Since 2026-12-11 Place
    My Furniture is one Fill + IP-Adapter pass, ~12.6GB, KI-113.)
  * **Swap ordering from logs.** The VLM -> Fill base swap, the Q5_K_S->Q4_K_M
    OOM fallback, and the Flux<->Wan load-swap are each asserted from the literal
    `offline_ai.*` log line a Phase-8 operator would read in the server console
    (a `logging.Handler` attached for the run and grepped) -- the task's
    "verified from logs" wording -- as well as from the job `meta`.

Sandbox vs. hardware (`dev_phases/01_SANDBOX_WORKFLOW.md`). In mock mode (the
sandbox default) every check runs for real against the real routing /
Model-Manager / idle-policy / session / structure-cache code paths -- only the
engine *outputs* (the rendered pixels / clip) and the VRAM *numbers* (the Model
Manager's MODEL_TABLE estimates, not a `pynvml` reading) are mocked. So a green
run here proves the plumbing, the sequential/fallback/swap ORCHESTRATION, and
the VRAM ACCOUNTING -- not render quality or real gigabytes. Everything that
needs the real Flux/ComfyUI/Wan weights, the 16GB card, or `nvidia-smi` is
registered in `docs/DEFERRED_VERIFICATION.md` (Phase-3 rows DV-129..DV-158, plus
this task's DV-159..DV-165) and confirmed by re-running this exact script with
`OFFLINE_AI_EXECUTION_MODE=real` on the production machine with the network
unplugged.

**Real mode** (KI-148). With the staging engines real, e.g.

    OFFLINE_AI_COMPONENT_MODES=comfy=real,structure=real,vlm=real \\
        python scripts/verify_phase3.py --room ROOM --exterior HOUSE \\
        --reference REF --furniture PIECE --out DIR

the same journey runs on the card, with these differences:

  * each job waits up to `--timeout S` (default 1800 s with an engine real, 30 s
    in mock mode), and ComfyUI's per-prompt limit is raised to match;
  * the VRAM meter reads the card (NVML), so "nothing loaded" (P3-02, P3-16) is
    the run's starting reading plus `verify_common.IDLE_SLACK_GB`, after waiting
    for the card to drop, instead of exactly 0.0;
  * `--room`, `--exterior`, `--reference` and `--furniture` replace the drawn
    stand-ins with photos (`scripts/bringup/make_inputs.sh` makes a set);
  * P3-08 is a SKIP: the mock forces its OOM by lowering a size threshold, which
    a real card ignores. A genuine OOM needs ComfyUI started with `--highvram` and
    VRAM held by a second process (`scripts/test_staging.py --expect-q4km`,
    DV-137, DV-145, DV-151, DV-157);
  * P3-11 is a SKIP when Wan2.2 isn't installed (the sweep's capability says so);
  * staging reads the app's real LoRA store, as the app does (mock mode points
    it at an empty scratch folder); this script never writes to it;
  * `--out DIR` saves every job's pictures (and the sweep's clip), to look at.

Exit code: 0 iff nothing FAILED (SKIPs are allowed), else 1.
"""

from __future__ import annotations

import argparse
import base64
import io
import logging
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# Allow `python scripts/verify_phase3.py` from the repo root without install.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from scripts import verify_common  # noqa: E402 -- imports nothing from backend

# The engines the staging journey drives.
ENGINES = ("comfy", "structure", "vlm")

# In mock mode, redirect the shared interior-style-LoRA store to a scratch temp
# dir BEFORE importing backend.config, so staging's optional style-LoRA lookup
# never reads (or is confused by) the real backend/products/image_studio/loras/
# tree -- the sandbox has no interior LoRAs, so every preset renders
# prompt-only. With ComfyUI real the real store is read, as the app does
# (ComfyUI sees only that store). setdefault() never clobbers a value the
# caller already exported.
_SCRATCH_DIR = Path(tempfile.mkdtemp(prefix="offline_ai_verify_phase3_"))
if not verify_common.engines_real(("comfy",)):
    os.environ.setdefault("OFFLINE_AI_IMAGE_STUDIO_LORAS_DIR", str(_SCRATCH_DIR / "loras"))

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image, ImageChops, ImageDraw, ImageOps  # noqa: E402

from backend import config, model_manager, resource_monitor, session  # noqa: E402
from backend.products.image_studio import jobs  # noqa: E402

# Peak VRAM budget for the production 16GB card (the whole point of Phase 3).
VRAM_BUDGET_GB = 16.0
# The band the design doc calls the "~13-15GB stacked case" -- the control-heavy
# staging stacks that are exactly why the Q5_K_S format + sequential passes exist.
STACKED_BAND_GB = (13.0, 15.999)
# How long a single staging job may take to reach a terminal status in mock mode
# (the sweep + place-furniture jobs do the most mock work). `--timeout`
# overrides it; real mode defaults to verify_common's 1800 s.
JOB_TIMEOUT_S = 30.0
# What this run decided (set by main(); the default is a mock run).
RUN = verify_common.RunMode(timeout_s=JOB_TIMEOUT_S)
# backend/products/image_studio/service.py PRODUCT_ID (a plain string constant,
# not imported to avoid pulling the whole service import graph for one value).
IMAGE_STUDIO_PRODUCT_ID = "image_studio"
STAGING_PREFIX = "/api/image_studio/staging"


# ---------------------------------------------------------------------------
# Check result + the running context
# ---------------------------------------------------------------------------


@dataclass
class CheckResult:
    """One checklist line's outcome. `status` is "pass" | "fail" | "skip" --
    SKIP is a first-class, honest outcome for a step whose feature was
    intentionally left out of scope (Task 3.6); it is never used to disguise a
    failure and does not count against the verdict."""

    check_id: str
    name: str
    status: str  # "pass" | "fail" | "skip"
    detail: str = ""
    # What real hardware still has to confirm for this item (printed under a
    # PASS in mock mode -- never used to fake a pass).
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
class VramRow:
    """One row of the committed per-step VRAM table (the task's "Done when": the
    committed doc contains the final VRAM table)."""

    step: str
    base: str
    model_keys: Tuple[str, ...]
    est_vram_gb: float  # the Model Manager's resident estimate after the step
    est_peak_vram_gb: float  # the module's finer per-pass peak (0 if n/a)
    est_stacked_vram_gb: float  # the would-be non-sequential stacked peak (0 if n/a)
    sequential: bool
    note: str = ""

    @property
    def is_stacked_case(self) -> bool:
        """A ~13-15GB stacked-CONTROL case (the design doc's "Stacked ControlNet
        + IP-Adapter ~13-15GB at Q5_K_S"): the step recorded a stacked figure AND
        its peak lands in the band. This flags the exterior geometry pass (~15.5GB)
        and the furnish/restyle Fill band (~13.5GB) -- and excludes the downgraded
        Q4_K_M fallback, Place My Furniture's blend pass (~12.6GB) and the steps
        that record no stacked figure (multi-view, sweep)."""
        lo, hi = STACKED_BAND_GB
        return self.est_stacked_vram_gb > 0 and lo <= self.est_peak_vram_gb <= hi


@dataclass
class Context:
    """State threaded across checks: the VRAM baseline + a running peak + the
    per-step VRAM table rows (in journey order) + the journey's carried images."""

    baseline_vram_gb: Optional[float] = None
    peak_vram_gb: float = 0.0
    vram_samples: int = 0
    vram_table: List[VramRow] = field(default_factory=list)
    # The journey's carried state (threaded step to step).
    room_photo: Optional[str] = None  # the uploaded room photo (data URL)
    upload_key: Optional[str] = None  # its structure-cache id (for the overlay)
    working_size: Optional[Tuple[int, int]] = None  # the structure working size
    furnished: Optional[str] = None  # the furnish result (a staged still)
    staged: Optional[str] = None  # the current staged/placed result
    touched: Optional[str] = None  # the touched-up result

    def note(self, used_gb: float) -> None:
        self.vram_samples += 1
        if used_gb > self.peak_vram_gb:
            self.peak_vram_gb = used_gb


class _LogCapture(logging.Handler):
    """Captures every `offline_ai.*` log record emitted while attached, so a
    step's sequential-pass split / Q4_K_M downgrade / Flux<->Wan swap ordering
    can be asserted straight from the log line a real Phase-8 operator would read
    in the server console -- the task's "verified from logs" wording. Attached to
    the `offline_ai` PARENT logger so every module's logger propagates in."""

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

    def text(self) -> str:
        return "\n".join(self.records)

    def has(self, *needles: str) -> bool:
        """True iff SOME captured line contains every needle (an AND across one
        line's text -- so multi-part log assertions can't be satisfied by two
        unrelated lines)."""
        return any(all(n in line for n in needles) for line in self.records)


def _install_log_capture() -> Tuple[_LogCapture, Callable[[], None]]:
    logger = logging.getLogger("offline_ai")
    previous_level = logger.level
    handler = _LogCapture()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)  # log.info(...) calls are no-ops below this

    def _uninstall() -> None:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)

    return handler, _uninstall


# ---------------------------------------------------------------------------
# Sample image builders (all generated in-process; work offline). These mirror
# tests/test_virtual_staging.py's helpers so the payloads exercise the same
# real code paths (a room with straight architectural lines for the MLSD line
# map; a white-backed furniture cutout for the corner-key mock; a brushed mask).
# ---------------------------------------------------------------------------


def _to_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _room_png(width: int = 1600, height: int = 1000, colour=(205, 200, 190)) -> str:
    """A synthetic room with straight architectural lines (walls, a window, a
    doorway, a floor line) so the extracted line map has real structure to lock."""
    img = Image.new("RGB", (width, height), colour)
    d = ImageDraw.Draw(img)
    d.rectangle([width // 40, height // 40, width - width // 40, height - height // 40],
                outline=(90, 84, 74), width=max(3, width // 260))
    d.line([0, int(height * 0.78), width, int(height * 0.80)], fill=(70, 66, 58),
           width=max(3, width // 320))
    d.rectangle([int(width * 0.12), int(height * 0.22), int(width * 0.34), int(height * 0.6)],
                outline=(55, 55, 60), width=max(4, width // 200))  # window
    d.rectangle([int(width * 0.68), int(height * 0.34), int(width * 0.84), int(height * 0.9)],
                outline=(45, 42, 38), width=max(5, width // 170))  # doorway
    return _to_data_url(img)


def _exterior_png() -> str:
    """A synthetic house exterior (facade box + roofline + a lawn band + sky)."""
    img = Image.new("RGB", (1600, 1000), (150, 180, 210))  # sky
    d = ImageDraw.Draw(img)
    d.rectangle([0, 760, 1600, 1000], fill=(120, 150, 90))  # lawn
    d.rectangle([420, 360, 1180, 780], outline=(70, 62, 55), width=8)  # facade
    d.polygon([(400, 360), (800, 190), (1200, 360)], outline=(60, 50, 44))  # roofline
    d.rectangle([560, 560, 700, 780], outline=(45, 42, 38), width=6)  # door
    return _to_data_url(img)


def _mask_png(width: int = 1600, height: int = 1000, box=(0.55, 0.45, 0.9, 0.85)) -> str:
    """A brushed placement mask (white region = where the furniture goes)."""
    mask = Image.new("L", (width, height), 0)
    l, t, r, b = box
    ImageDraw.Draw(mask).rectangle(
        [int(width * l), int(height * t), int(width * r), int(height * b)], fill=255
    )
    return _to_data_url(mask.convert("RGB"))


def _furniture_png(colour=(120, 80, 50)) -> str:
    """A synthetic furniture product photo: a coloured object on a white backdrop
    (so the corner-key mock cutout drops the background cleanly)."""
    img = Image.new("RGB", (400, 400), (255, 255, 255))
    ImageDraw.Draw(img).rectangle([100, 110, 300, 340], fill=colour)
    return _to_data_url(img)


def _reference_png() -> str:
    """A small style-reference image for the IP-Adapter sequential pass."""
    img = Image.new("RGB", (256, 256), (64, 96, 128))
    ImageDraw.Draw(img).rectangle([40, 40, 216, 216], fill=(196, 168, 120))
    return _to_data_url(img)


def _input(key: str, drawn: Callable[[], str]) -> str:
    """The photo given for `key` (`--room`, `--exterior`, `--reference`,
    `--furniture`), else the drawn stand-in."""
    path = RUN.inputs.get(key)
    return verify_common.file_data_url(path) if path is not None else drawn()


def _decode_data_url(data_url: str) -> Image.Image:
    raw = base64.b64decode(data_url.split(",", 1)[1])
    return Image.open(io.BytesIO(raw)).convert("RGB")


# ---------------------------------------------------------------------------
# The in-process API wrapper
# ---------------------------------------------------------------------------


class Api:
    """Thin convenience wrapper over a `TestClient` bound to the in-process app
    -- the same access pattern every Task 3.x demo script + verify_phase2 use."""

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

    def submit(self, endpoint: str, payload: dict) -> dict:
        response = self.client.post(endpoint, json=payload)
        response.raise_for_status()
        return response.json()

    def run_staging(self, sub: str, payload: dict, *, timeout_s: Optional[float] = None,
                    label: str = "") -> dict:
        """POST a staging endpoint and poll its job to completion; return the
        final job JSON. Raises on a non-2xx submit (a 4xx/5xx is a real bug)."""
        submitted = self.submit(f"{STAGING_PREFIX}/{sub}", payload)
        return self.poll_job(submitted["id"], timeout_s=timeout_s, label=label or sub)

    def poll_job(self, job_id: str, *, timeout_s: Optional[float] = None, label: str = "") -> dict:
        finished = jobs.join(job_id, timeout=RUN.timeout_s if timeout_s is None else timeout_s)
        response = self.client.get(f"/api/image_studio/job/{job_id}")
        response.raise_for_status()
        body = response.json()
        if not finished and body.get("status") in (None, "pending", "running"):
            body["status"] = "timeout"  # still running at the limit: say so
        verify_common.save_job_images(RUN, label or job_id, body)
        return body

    def settled_vram_gb(self, ctx: "Context") -> float:
        """The meter once the card has dropped after an unload (real mode waits
        for it, up to verify_common.SETTLE_S; mock reads once)."""
        return verify_common.wait_vram_idle(self.vram_used_gb, ctx.baseline_vram_gb,
                                            real=RUN.real, note=ctx.note)

    def structure_map_status(self, upload_key: str, which: str) -> Tuple[int, bytes]:
        response = self.client.get(f"{STAGING_PREFIX}/structure/{upload_key}/map/{which}")
        return response.status_code, response.content


def _first_image(job: dict) -> Optional[str]:
    images = job.get("images") or []
    return images[0]["data_url"] if images else None


# ---------------------------------------------------------------------------
# Shared per-step assembly: run a staging job, sample VRAM, record a table row,
# and return (job, problems) so each check adds only its own extra assertions.
# ---------------------------------------------------------------------------


def _assess_job(
    ctx: Context,
    api: Api,
    job: dict,
    *,
    step: str,
    expect_keys: Tuple[str, ...],
    expect_base_independent: bool,
    record: bool = True,
) -> Tuple[dict, float, Tuple[str, ...], List[str]]:
    """The checks EVERY staging step shares: it completed with an image, the
    Model Manager holds EXACTLY the expected key(s) (proving one-base-at-a-time
    and the fp8-free Q5_K_S / base-independent selection), VRAM is in (0, 16], and
    a base-independent step didn't leak a Flux base. Returns
    `(meta, est_vram, loaded_keys, problems)` and appends a VRAM-table row."""
    status = api.models_status()
    vram = api.vram_used_gb()
    ctx.note(vram)
    est = float(status.get("estimated_vram_gb", 0.0))
    keys = tuple(sorted(status.get("loaded_models", [])))
    meta = job.get("meta") or {}

    problems: List[str] = []
    if job.get("status") != "complete":
        problems.append(f"status={job.get('status')} error={job.get('error')!r}")
    if not job.get("images"):
        problems.append("job completed with no images")
    if keys != tuple(sorted(expect_keys)):
        problems.append(f"loaded_models={list(keys)} expected={list(sorted(expect_keys))}")
    if not (0.0 <= est <= VRAM_BUDGET_GB):
        problems.append(f"estimated_vram_gb={est} outside [0, {VRAM_BUDGET_GB}] budget")
    if expect_base_independent and est > 3.0:
        problems.append(f"expected a base-independent footprint, got {est:.2f}GB "
                        f"(a Flux base looks like it leaked in)")
    # The finer per-pass estimates the module recorded (0.0 when n/a).
    est_peak = float(meta.get("est_peak_vram_gb", 0.0) or 0.0)
    est_stacked = float(meta.get("est_stacked_vram_gb", 0.0) or 0.0)
    for label, value in (("est_peak_vram_gb", est_peak), ("est_stacked_vram_gb", est_stacked)):
        if value and value > VRAM_BUDGET_GB and label == "est_peak_vram_gb":
            problems.append(f"{label}={value} exceeds the {VRAM_BUDGET_GB}GB budget")

    if record:
        ctx.vram_table.append(VramRow(
            step=step, base=str(meta.get("base", "-")), model_keys=keys,
            est_vram_gb=est, est_peak_vram_gb=est_peak, est_stacked_vram_gb=est_stacked,
            sequential=bool(meta.get("sequential_passes", False)),
        ))
    return meta, est, keys, problems


# ===========================================================================
# The checks (P3-xx), in journey order
# ===========================================================================


def check_offline_environment(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P3-01 -- the offline switches are set (Phase 0 already proved the whole
    app boots under them); every check here runs purely against the in-process
    app + the sandbox ComfyUI mock -- nothing makes an outbound network call."""
    problems: List[str] = []
    for name, want in (("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1")):
        got = os.environ.get(name)
        if got != want:
            problems.append(f"{name}={got!r} (want {want!r})")
    if not os.environ.get("HF_HOME"):
        problems.append("HF_HOME unset")
    if problems:
        return bad("P3-01", "Offline environment", "; ".join(problems))
    return ok(
        "P3-01", "Offline environment",
        f"offline switches set; EXECUTION_MODE={config.EXECUTION_MODE}, "
        f"comfy mode={config.component_mode('comfy')}, "
        f"structure mode={config.component_mode('structure')}",
        hardware_note="the network cable physically OUT + zero outbound requests on "
        "the production machine is DV-159 (mirrors DV-037/DV-068/DV-125).",
    )


def check_pane_open_loads_nothing(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P3-02 -- opening Image Studio and its staging pane (GET /presets) loads no
    model (`01_PROJECT_DESIGN.md` §4.4: the page opens with no model loaded)."""
    api.activate(IMAGE_STUDIO_PRODUCT_ID)
    presets = api.client.get(f"{STAGING_PREFIX}/presets").json()
    status = api.models_status()
    vram = api.vram_used_gb()
    ctx.note(vram)
    # Mock: the meter is the estimate, exactly 0.0. Real: the card's reading
    # stays at the run's starting one (KI-148).
    ok_flags = (
        status.get("loaded_models") == [] and status.get("estimated_vram_gb", 1.0) == 0.0
        and verify_common.vram_idle(vram, ctx.baseline_vram_gb, real=RUN.real)
        and "styles" in presets and "multiview" in presets
    )
    if not ok_flags:
        return bad("P3-02", "Opening the staging pane loads no model",
                   f"status={status} vram={vram} baseline={ctx.baseline_vram_gb} "
                   f"presets_keys={list(presets)[:6]}")
    return ok("P3-02", "Opening the staging pane loads no model",
              f"activating Image Studio + GET /staging/presets loaded nothing "
              f"(status={status['loaded_models']}, vram={vram:.2f}GB); the pane's "
              f"style/room/palette/multiview pickers + the honest-limit copy are served")


def check_structure_extraction(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P3-03 -- upload -> structure: the entry step lazy-loads EXACTLY the small
    base-independent `image_structure` preprocessors (NEVER the ~8GB Flux base),
    produces the line + depth maps, and the run is a cache MISS the first time."""
    log.clear()
    ctx.room_photo = _input("room", _room_png)
    job = api.run_staging("structure", {"image": ctx.room_photo, "line_preprocessor": "mlsd"},
                          label="P3-03_structure")
    meta, est, keys, problems = _assess_job(
        ctx, api, job, step="structure (upload -> line + depth)",
        expect_keys=(config.IMAGE_STUDIO_STRUCTURE_KEY,), expect_base_independent=True,
    )
    if len(job.get("images") or []) != 2:
        problems.append(f"expected 2 maps (line + depth), got {len(job.get('images') or [])}")
    struct = meta.get("structure") or {}
    if struct.get("from_cache") is not False:
        problems.append(f"first extraction should be a cache MISS, meta.from_cache={struct.get('from_cache')}")
    ctx.upload_key = struct.get("upload_key") or meta.get("upload_key")
    if ctx.upload_key:
        ctx.working_size = (int(struct.get("working_width", 0)), int(struct.get("working_height", 0)))
    else:
        problems.append("no upload_key in the structure meta (needed for the overlay + cache checks)")
    if not log.has("base-independent preprocessors", config.IMAGE_STUDIO_STRUCTURE_KEY):
        problems.append("assert-from-logs: the base-independent-preprocessors log line was not emitted")
    if problems:
        return bad("P3-03", "Structure extraction (base-independent)", "; ".join(problems))
    return ok(
        "P3-03", "Structure extraction (base-independent)",
        f"line + depth maps at {ctx.working_size[0]}x{ctx.working_size[1]} via "
        f"{list(keys)} (est {est:.2f}GB, no Flux base); upload_key={ctx.upload_key}",
        hardware_note="real MLSD + Depth-Anything-V2 map quality on the card is DV-129/"
        "DV-130; base-independence with real gigabytes is DV-132.",
    )


def check_structure_cache_reuse(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P3-04 -- a SECOND structure op on the SAME photo skips preprocessing: it
    returns an already-complete job served from the per-upload cache, loading no
    model (the Task-3.1 "second op skips preprocessing, log line" guarantee)."""
    if not ctx.room_photo:
        return bad("P3-04", "Structure cache reuse", "no room photo carried from P3-03")
    log.clear()
    job = api.run_staging("structure", {"image": ctx.room_photo, "line_preprocessor": "mlsd"},
                          label="P3-04_structure_cached")
    meta = job.get("meta") or {}
    struct = meta.get("structure") or {}
    problems: List[str] = []
    if job.get("status") != "complete" or not job.get("images"):
        problems.append(f"status={job.get('status')} images={len(job.get('images') or [])}")
    if meta.get("from_cache") is not True and struct.get("from_cache") is not True:
        problems.append(f"expected from_cache=True, meta.from_cache={meta.get('from_cache')} "
                        f"structure.from_cache={struct.get('from_cache')}")
    if not log.has("CACHE HIT", "WITHOUT loading models"):
        problems.append("assert-from-logs: the 'CACHE HIT ... WITHOUT loading models' line was not emitted")
    ctx.note(api.vram_used_gb())
    if problems:
        return bad("P3-04", "Structure cache reuse (second op skips preprocessing)", "; ".join(problems))
    return ok(
        "P3-04", "Structure cache reuse (second op skips preprocessing)",
        f"re-POSTing the same photo returned the cached maps with from_cache=True and "
        f"loaded no model (upload_key={struct.get('upload_key')})",
        hardware_note="the cache-hit path skipping REAL preprocessing on the card is DV-132.",
    )


def check_furnish(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P3-05 -- furnish an empty room: the VLM names the photo's floor (KI-109),
    then FLUX.1 Fill re-draws the floor band with the Union depth ControlNet on
    the Fill base (`image_place`, ~13.5GB). Reuses the cached structure maps
    from P3-03; the VLM is swapped out before the Fill base loads."""
    log.clear()
    job = api.run_staging("furnish", {"image": ctx.room_photo, "style": "modern",
                                      "room": "living_room", "palette": "neutral", "seed": 12321},
                          label="P3-05_furnish")
    meta, est, keys, problems = _assess_job(
        ctx, api, job, step="furnish (empty room -> furnished)",
        expect_keys=(config.IMAGE_STUDIO_PLACE_KEY,), expect_base_independent=False,
    )
    staged = meta.get("staging") or {}
    if meta.get("base") != "Q5_K_S":
        problems.append(f"meta.base={meta.get('base')!r} expected 'Q5_K_S'")
    if meta.get("downgraded") is not False:
        problems.append(f"a normal furnish should NOT downgrade, meta.downgraded={meta.get('downgraded')}")
    if meta.get("from_cache") is not True:
        problems.append(f"furnish should reuse the P3-03 structure cache, from_cache={meta.get('from_cache')}")
    if [p.get("name") for p in meta.get("passes") or []] != ["fill_band"]:
        problems.append(f"expected one fill_band pass, got {meta.get('passes')}")
    if not (staged.get("floor") and staged["floor"] in staged.get("prompt", "")):
        problems.append(f"expected the VLM's floor phrase in the prompt, floor={staged.get('floor')!r}")
    if not log.has("staging describe furnish", "floor="):
        problems.append("assert-from-logs: the 'staging describe furnish: floor=...' line was not emitted")
    ctx.furnished = _first_image(job)
    ctx.staged = ctx.furnished
    if problems:
        return bad("P3-05", "Furnish (empty room -> furnished)", "; ".join(problems))
    return ok(
        "P3-05", "Furnish (empty room -> furnished)",
        f"Q5_K_S Fill band from {staged.get('band_top')} down at depth "
        f"{staged.get('depth_strength')} via {list(keys)}; floor phrase "
        f"{staged.get('floor')!r}; est peak {meta.get('est_peak_vram_gb')}GB, "
        f"est resident {est:.2f}GB",
        hardware_note="walls/windows/doors and the floor kept (the real VLM's floor phrase) "
        "are DV-133; furniture actually drawn in the style is DV-134.",
    )


def check_restyle_reference(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P3-06 -- restyle the furnished room WITH a style reference: the VLM
    describes the reference's style, colours, materials and light, the
    description takes the palette's place in the prompt, and ONE Fill band pass
    renders it (KI-111: the old IP-Adapter pass never carried the reference)."""
    if not ctx.furnished:
        return bad("P3-06", "Restyle WITH reference", "no furnished image carried from P3-05")
    log.clear()
    job = api.run_staging("restyle", {"image": ctx.furnished, "style": "scandinavian",
                                      "room": "living_room",
                                      "reference": _input("reference", _reference_png),
                                      "seed": 4242}, label="P3-06_restyle_reference")
    meta, est, keys, problems = _assess_job(
        ctx, api, job, step="restyle (+reference)",
        expect_keys=(config.IMAGE_STUDIO_PLACE_KEY,), expect_base_independent=False,
    )
    staged = meta.get("staging") or {}
    passes = meta.get("passes") or []
    if [p.get("name") for p in passes] != ["fill_band"]:
        problems.append(f"expected one fill_band pass, got {[p.get('name') for p in passes]}")
    reference = staged.get("reference") or ""
    if not reference.startswith("in the style of the reference:"):
        problems.append(f"expected the reference's description, got {reference!r}")
    elif reference not in staged.get("prompt", ""):
        problems.append("the reference description is not in the prompt")
    if not log.has("staging restyle", "1 pass (fill_band)"):
        problems.append("assert-from-logs: the 'staging restyle: done ... 1 pass (fill_band)' "
                        "line was not emitted")
    ctx.staged = _first_image(job) or ctx.staged
    if problems:
        return bad("P3-06", "Restyle WITH reference", "; ".join(problems))
    return ok(
        "P3-06", "Restyle WITH reference",
        f"one Fill band pass with the reference read as {reference!r}; "
        f"est peak {meta.get('est_peak_vram_gb')}GB; base={meta.get('base')}",
        hardware_note="the reference's look showing in a real render is DV-134 (KI-111).",
    )


def check_exterior(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P3-07 -- exterior staging: the same geometry lock, dressing the lawn /
    facade / sky. A fresh photo (its own structure cache entry)."""
    log.clear()
    job = api.run_staging("exterior", {"image": _input("exterior", _exterior_png),
                                       "style": "farmhouse",
                                       "exterior_aspects": ["lawn", "facade", "sky"], "seed": 999},
                          label="P3-07_exterior")
    meta, est, keys, problems = _assess_job(
        ctx, api, job, step="exterior (lawn/facade/sky)",
        expect_keys=(config.IMAGE_STUDIO_STAGING_KEY,), expect_base_independent=False,
    )
    if meta.get("base") != "Q5_K_S":
        problems.append(f"meta.base={meta.get('base')!r} expected 'Q5_K_S'")
    if problems:
        return bad("P3-07", "Exterior staging", "; ".join(problems))
    return ok(
        "P3-07", "Exterior staging",
        f"Q5_K_S geometry pass on an exterior photo via {list(keys)}, est peak "
        f"{meta.get('est_peak_vram_gb')}GB, est resident {est:.2f}GB",
        hardware_note="convincing lawn/facade/sky dressing with the house structure held is DV-140.",
    )


def check_q4km_fallback(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P3-08 -- the Q5_K_S -> Q4_K_M OOM fallback path, exercised once. In the
    sandbox the mock ComfyUI is forced to OOM by temporarily lowering the Q5_K_S
    OOM edge below the 1024px working size (the same lever the unit tests pull);
    on real hardware a genuine CUDA OOM triggers the identical recovery. The
    service frees ComfyUI's VRAM and retries on the lighter Q4_K_M quant.

    Real mode: a SKIP. The lowered threshold is a mock lever (a real card ignores
    it), and a genuine OOM needs ComfyUI started with `--highvram` plus VRAM held
    by a second process, which `scripts/test_staging.py --expect-q4km` does
    (DV-137, DV-145, DV-151, DV-157; KI-148)."""
    if config.component_mode("comfy") == "real":
        return skip(
            "P3-08", "Q4_K_M OOM fallback path",
            "real ComfyUI: the forced OOM is a mock lever (a lowered size threshold the "
            "card ignores). A genuine OOM needs ComfyUI started with --highvram and VRAM "
            "held by a second process: scripts/test_staging.py --expect-q4km (DV-137, "
            "DV-145, DV-151, DV-157)")
    log.clear()
    saved_edge = config.IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX
    try:
        config.IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX = 256  # below the ~1024 working size -> force OOM
        job = api.run_staging("furnish", {"image": ctx.room_photo, "style": "luxury",
                                          "room": "bedroom", "seed": 7},
                              label="P3-08_furnish_q4km_fallback")
    finally:
        config.IMAGE_STUDIO_CN_Q5KS_OOM_EDGE_PX = saved_edge
    meta, est, keys, problems = _assess_job(
        ctx, api, job, step="furnish [Q4_K_M OOM fallback]",
        expect_keys=(config.IMAGE_STUDIO_PLACE_KEY,), expect_base_independent=False,
    )
    if meta.get("base") != "Q4_K_M":
        problems.append(f"expected the fallback base 'Q4_K_M', got meta.base={meta.get('base')!r}")
    if meta.get("downgraded") is not True:
        problems.append(f"expected meta.downgraded=True, got {meta.get('downgraded')}")
    passes = meta.get("passes") or []
    if passes and not all(p.get("base") == "Q4_K_M" for p in passes):
        problems.append(f"once downgraded, every pass should be Q4_K_M: {[p.get('base') for p in passes]}")
    if not log.has("Q5_K_S OOM", "Q4_K_M"):
        problems.append("assert-from-logs: the 'Q5_K_S OOM ... retrying on Q4_K_M' line was not emitted")
    if problems:
        return bad("P3-08", "Q4_K_M OOM fallback path", "; ".join(problems))
    return ok(
        "P3-08", "Q4_K_M OOM fallback path",
        f"forced Q5_K_S OOM -> freed ComfyUI VRAM -> completed on Q4_K_M "
        f"(est peak {meta.get('est_peak_vram_gb')}GB, downgraded=True)",
        hardware_note="recovery on a REAL CUDA OOM (not the simulated one) is DV-137/DV-145/"
        "DV-151/DV-157 -- confirm the same downgrade log + completion on the card.",
    )


def check_place_furniture(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P3-09 -- Place My Furniture (masked placement): the BiRefNet cutout is
    pasted into the mask, then ONE Fill Q5_K_S + IP-Adapter pass blends it in
    (~12.6GB; KI-113), and the result is composited back through the mask."""
    if not ctx.staged:
        return bad("P3-09", "Place My Furniture", "no staged image carried from P3-05/06")
    log.clear()
    job = api.run_staging("place_furniture", {
        "image": ctx.staged, "mask": _mask_png(), "furniture": _input("furniture", _furniture_png),
        "object": "sofa", "placement": "floor_wall", "seed": 55,
    }, label="P3-09_place_furniture")
    meta, est, keys, problems = _assess_job(
        ctx, api, job, step="place furniture (paste + blend)",
        expect_keys=(config.IMAGE_STUDIO_PLACE_KEY,), expect_base_independent=False,
    )
    if meta.get("base") != "Q5_K_S":
        problems.append(f"meta.base={meta.get('base')!r} expected 'Q5_K_S'")
    passes = meta.get("passes") or []
    if [p.get("name") for p in passes] != ["paste_blend"]:
        problems.append(f"expected one paste_blend pass, got {[p.get('name') for p in passes]}")
    if meta.get("composited") is not True:
        problems.append(f"expected the result composited back through the mask, "
                        f"composited={meta.get('composited')}")
    est_peak = float(meta.get("est_peak_vram_gb", 0.0) or 0.0)
    if not 0 < est_peak < VRAM_BUDGET_GB:
        problems.append(f"expected a peak under {VRAM_BUDGET_GB}GB, got {est_peak}")
    ctx.staged = _first_image(job) or ctx.staged
    if problems:
        return bad("P3-09", "Place My Furniture (masked placement, paste + blend)", "; ".join(problems))
    return ok(
        "P3-09", "Place My Furniture (masked placement, paste + blend)",
        f"Fill Q5_K_S via {list(keys)}, one paste + blend pass, composited=True; "
        f"peak {est_peak}GB (< 16GB)",
        hardware_note="the placed item reading as THE uploaded piece + plausible perspective/"
        "shadow are DV-141/DV-142; real peak VRAM for this pass is DV-143.",
    )


def check_multiview(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P3-10 -- multi-view: 3 consistent angles of the staged room, the SAME
    seed / style / LoRA / ControlNet locked so they read as one room (not a 3D
    walkthrough). Reuses the shared Q5_K_S control base."""
    if not ctx.staged:
        return bad("P3-10", "Multi-view", "no staged image carried from P3-09")
    log.clear()
    job = api.run_staging("multiview", {"image": ctx.staged, "angles": 3, "style": "modern",
                                        "room": "living_room", "seed": 8888},
                          label="P3-10_multiview")
    meta, est, keys, problems = _assess_job(
        ctx, api, job, step="multi-view (3 angles, seed locked)",
        expect_keys=(config.IMAGE_STUDIO_MULTIVIEW_KEY,), expect_base_independent=False,
    )
    if len(job.get("images") or []) != 3:
        problems.append(f"expected 3 angle stills, got {len(job.get('images') or [])}")
    if meta.get("seed_locked") is not True or meta.get("seed") != 8888:
        problems.append(f"expected seed_locked=True at seed 8888, got "
                        f"seed_locked={meta.get('seed_locked')} seed={meta.get('seed')}")
    if not (meta.get("honest_limit") or "").strip():
        problems.append("expected the honest-limit notice in the meta (no 3D-walkthrough copy)")
    if problems:
        return bad("P3-10", "Multi-view (3 consistent angles, seed locked)", "; ".join(problems))
    return ok(
        "P3-10", "Multi-view (3 consistent angles, seed locked)",
        f"3 angles via {list(keys)}, seed 8888 locked across all, est peak "
        f"{meta.get('est_peak_vram_gb')}GB; honest-limit copy present",
        hardware_note="the 3 angles reading as the SAME room + the plausible viewpoint range "
        "are DV-148/DV-149; per-angle real VRAM is DV-150.",
    )


def check_flux_wan_swap(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P3-11 -- the Flux<->Wan LOAD-SWAP ordering (the camera sweep), verified
    from logs + the job's `model_swap` meta. The Flux control base unloads FIRST,
    Wan2.2 loads (~13GB, so the two never co-reside), the clip renders, and the
    base loaded before it RELOADS on return (KI-127). In mock mode the sweep is a representative
    clip -- the ORDERING + bookkeeping are real."""
    if not ctx.staged:
        return bad("P3-11", "Flux<->Wan swap ordering", "no staged image carried from P3-10")
    log.clear()
    cap = api.client.get(f"{STAGING_PREFIX}/sweep/capability").json()
    if not cap.get("available"):
        if config.component_mode("comfy") == "real":
            return skip("P3-11", "Flux<->Wan swap ordering (camera sweep)",
                        f"the camera sweep is unavailable on this machine: {cap.get('reason')}")
        return bad("P3-11", "Flux<->Wan swap ordering",
                   f"the sweep should be AVAILABLE in mock mode, capability={cap}")
    job = api.run_staging("sweep", {"image": ctx.staged}, label="P3-11_sweep")
    meta = job.get("meta") or {}
    swap = meta.get("model_swap") or {}
    status = api.models_status()
    est = float(status.get("estimated_vram_gb", 0.0))
    keys = tuple(sorted(status.get("loaded_models", [])))
    ctx.note(api.vram_used_gb())

    problems: List[str] = []
    if job.get("status") != "complete" or not job.get("images"):
        problems.append(f"status={job.get('status')} images={len(job.get('images') or [])}")
    # Ordering evidence, straight off the recorded swap.
    if config.IMAGE_STUDIO_STAGING_KEY not in (swap.get("unloaded_flux") or []):
        problems.append(f"expected the Flux control base in unloaded_flux, got {swap.get('unloaded_flux')}")
    if swap.get("loaded_for_sweep") != config.IMAGE_STUDIO_SWEEP_KEY:
        problems.append(f"expected loaded_for_sweep={config.IMAGE_STUDIO_SWEEP_KEY!r}, "
                        f"got {swap.get('loaded_for_sweep')!r}")
    # Reload on return: the Flux base loaded before the sweep (KI-127; P3-10's
    # multi-view leaves the control base), unless the env override names one.
    expected_reload = (config.IMAGE_STUDIO_SWEEP_RELOAD_KEY
                       if config.IMAGE_STUDIO_SWEEP_RELOAD_KEY is not None
                       else config.IMAGE_STUDIO_MULTIVIEW_KEY) or None
    if swap.get("reloaded_on_return") != expected_reload:
        problems.append(f"expected reloaded_on_return={expected_reload!r}, "
                        f"got {swap.get('reloaded_on_return')!r}")
    # No co-residence: the VRAM sampled WITH Wan loaded is Wan ALONE (~13GB), not
    # Flux (~14GB) + Wan (~13GB) ~= 27GB.
    sweep_vram = float(swap.get("sweep_vram_gb", 0.0) or 0.0)
    if not (0.0 < sweep_vram <= VRAM_BUDGET_GB):
        problems.append(f"sweep_vram_gb={sweep_vram} outside (0, {VRAM_BUDGET_GB}] -- the two "
                        f"bases must not co-reside")
    # After the swap the control base is reloaded on return (the session stays warm).
    if keys != ((expected_reload,) if expected_reload else ()):
        problems.append(f"after the sweep the base loaded before it should be reloaded, "
                        f"loaded_models={list(keys)}")
    # Assert-from-logs: the Model Manager's unload-then-load ordering + the sweep worker's line.
    if not log.has("Flux stack unloaded, Wan resident"):
        problems.append("assert-from-logs: the 'Flux stack unloaded, Wan resident' line was not emitted")
    if expected_reload and not log.has("reloaded the Flux base"):
        problems.append("assert-from-logs: the 'reloaded the Flux base ... on return' line was not emitted")

    ctx.vram_table.append(VramRow(
        step="camera sweep (Flux<->Wan swap)", base=str(meta.get("base", "Wan2.2-TI2V-5B")),
        model_keys=keys, est_vram_gb=est, est_peak_vram_gb=sweep_vram,
        est_stacked_vram_gb=0.0, sequential=False, note="Wan alone -- Flux unloaded first",
    ))
    if problems:
        return bad("P3-11", "Flux<->Wan swap ordering (camera sweep)", "; ".join(problems))
    return ok(
        "P3-11", "Flux<->Wan swap ordering (camera sweep)",
        f"unload {swap.get('unloaded_flux')} -> load {swap.get('loaded_for_sweep')!r} "
        f"(~{sweep_vram:.1f}GB, no co-residence) -> reload {swap.get('reloaded_on_return')!r}; "
        f"honest-limit clip, not a walkthrough",
        hardware_note="the swap freeing + reclaiming REAL VRAM in this order (never both bases "
        "resident) is DV-153; real Wan clip quality is DV-154.",
    )


def check_touch_up(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P3-12 -- touch-up: the Task-2.4 mask-brush inpaint reopened on the current
    staged result, on the Fill GGUF Q5_K_S base (a single plain pass, no
    ControlNet/IP-Adapter -- ~11GB, lighter than the stacked cases)."""
    if not ctx.staged:
        return bad("P3-12", "Touch-up", "no staged image carried from P3-11")
    log.clear()
    job = api.run_staging("touch_up", {"image": ctx.staged, "mask": _mask_png(),
                                       "prompt": "remove the artifact, match the room lighting"},
                          label="P3-12_touch_up")
    meta, est, keys, problems = _assess_job(
        ctx, api, job, step="touch-up (Fill Q5_K_S inpaint)",
        expect_keys=(config.IMAGE_STUDIO_TOUCHUP_KEY,), expect_base_independent=False,
    )
    if meta.get("base") not in ("Q5_K_S", "Q4_K_M"):
        problems.append(f"meta.base={meta.get('base')!r} expected 'Q5_K_S' (or the Q4_K_M fallback)")
    ctx.touched = _first_image(job) or ctx.staged
    if problems:
        return bad("P3-12", "Touch-up (Fill Q5_K_S finishing inpaint)", "; ".join(problems))
    return ok(
        "P3-12", "Touch-up (Fill Q5_K_S finishing inpaint)",
        f"Fill {meta.get('base')} single-pass inpaint via {list(keys)}, est peak "
        f"{meta.get('est_peak_vram_gb')}GB, est resident {est:.2f}GB",
        hardware_note="real Fill-GGUF touch-up quality is DV-155; real peak VRAM + the OOM "
        "fallback are DV-157.",
    )


def check_upscale(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P3-13 -- upscale: Task 2.4's base-independent Real-ESRGAN recipe, composed
    verbatim. The Model Manager's pre-unload drops the resident Fill/Flux base
    FIRST, so upscale runs with NO Flux base loaded (verifiable on the meter -- the
    footprint is the ~0.5GB tool alone, never an ~11-14GB base)."""
    image = ctx.touched or ctx.staged
    if not image:
        return bad("P3-13", "Upscale", "no image carried from P3-12")
    log.clear()
    job = api.run_staging("upscale", {"image": image, "scale": 2}, label="P3-13_upscale")
    meta, est, keys, problems = _assess_job(
        ctx, api, job, step="upscale (base-independent, Flux unloaded)",
        expect_keys=(config.IMAGE_STUDIO_EDIT_UPSCALE_KEY,), expect_base_independent=True,
    )
    if meta.get("base_independent") is not True:
        problems.append(f"expected meta.base_independent=True, got {meta.get('base_independent')}")
    if problems:
        return bad("P3-13", "Upscale (base-independent, Flux unloaded first)", "; ".join(problems))
    return ok(
        "P3-13", "Upscale (base-independent, Flux unloaded first)",
        f"Real-ESRGAN via {list(keys)} at est {est:.2f}GB -- the Flux/Fill base was "
        f"unloaded first (no ~11-14GB base resident)",
        hardware_note="the ~13-15GB base dropping to baseline BEFORE Real-ESRGAN rises, from a "
        "warm staging session, is DV-158.",
    )


def check_geometry_overlay(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P3-14 -- the geometry-fidelity spot check (lineart overlay). The REAL
    "walls stay put" judgement is perceptual (Phase 8, DV-133); what the sandbox
    proves -- and what makes that overlay meaningful -- is that the staged render
    is sized to the structure line map (same working resolution / aspect), so
    overlaying the line map on the staged output is pixel-aligned. This builds the
    actual overlay artifact (the line edges over the furnish render) and asserts
    the alignment precondition."""
    if not (ctx.upload_key and ctx.furnished):
        return bad("P3-14", "Geometry overlay", "missing the structure upload_key or a staged render")
    code, line_bytes = api.structure_map_status(ctx.upload_key, "line")
    if code != 200 or not line_bytes:
        return bad("P3-14", "Geometry overlay", f"could not fetch the line map (HTTP {code})")

    line_map = Image.open(io.BytesIO(line_bytes)).convert("L")
    staged = _decode_data_url(ctx.furnished)
    problems: List[str] = []

    def _aspect(size: Tuple[int, int]) -> float:
        return size[0] / size[1] if size[1] else 0.0

    if abs(_aspect(staged.size) - _aspect(line_map.size)) > 0.02:
        problems.append(f"staged render aspect {staged.size} != line-map aspect {line_map.size} "
                        f"-- an overlay would not line up")
    exact = staged.size == line_map.size

    # Build the overlay a Phase-8 operator would eyeball: the line-map edges tinted
    # red and alpha-composited onto the staged render (line map resized to the
    # staged size if the mock differed, so the artifact is always produced).
    line_on_staged = line_map if line_map.size == staged.size else line_map.resize(staged.size)
    edges = line_on_staged.point(lambda p: 255 if p > 40 else 0)  # crisp line mask
    tint = ImageOps.colorize(edges, black=(0, 0, 0), white=(220, 30, 30))
    overlay = ImageChops.screen(staged, tint)
    overlay_path = _SCRATCH_DIR / "geometry_overlay.png"
    overlay.save(overlay_path)
    if RUN.out is not None:  # --out: kept with the run's other pictures, to look at
        RUN.out.mkdir(parents=True, exist_ok=True)
        RUN.saved += 1
        overlay_path = RUN.out / f"{RUN.saved:02d}_P3-14_geometry_overlay.png"
        overlay.save(overlay_path)
    # Sanity: the overlay actually changed the staged pixels where lines are (the
    # line map wasn't blank), so the check is meaningful, not vacuous.
    if ImageChops.difference(overlay, staged).getbbox() is None:
        problems.append("the line map was blank -- the overlay added no architectural lines")

    if problems:
        return bad("P3-14", "Geometry-fidelity spot check (lineart overlay)", "; ".join(problems))
    return ok(
        "P3-14", "Geometry-fidelity spot check (lineart overlay)",
        f"the furnish render {staged.size} is sized to the line map {line_map.size} "
        f"(exact match={exact}); overlay written to {overlay_path}",
        hardware_note="the actual geometry-DRIFT judgement (walls/windows/doors sit ON the "
        "line-map edges on a REAL render) is DV-133 -- overlay the committed maps at ~50% opacity.",
    )


def check_export_disclosure(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P3-15 -- export with the AB-723 disclosure + retained original.

    SKIPPED: Task 3.6 (the disclosure export) was intentionally NOT implemented --
    the project owner scoped it out as unnecessary for this project. This is NOT a
    silent pass: the check introspects the app's OpenAPI schema and confirms NO
    staging route mentions export/disclosure (and that a POST to the would-be
    export path is not served -- the app's static-frontend catch-all answers GET
    with 405/404 for POST, i.e. there is no export handler). The item is recorded
    as SKIP, not PASS, so the run never claims a capability that does not exist
    (`dev_phases/01_SANDBOX_WORKFLOW.md` rule 5: "never fake a pass")."""
    schema = api.client.get("/openapi.json").json()
    staging_paths = [p for p in schema.get("paths", {}) if p.startswith(STAGING_PREFIX)]
    export_like = sorted(p for p in staging_paths
                         if "export" in p.lower() or "disclosure" in p.lower())
    post_status = api.client.post(f"{STAGING_PREFIX}/export", json={}).status_code
    served = post_status < 400  # a real POST handler would answer 2xx/3xx

    if export_like or served:
        # If an export route somehow DID exist, this is no longer a clean skip --
        # surface it rather than pretending the scoping decision still holds.
        return bad(
            "P3-15", "Export with disclosure + retained original",
            f"expected NO export endpoint (Task 3.6 out of scope), but found "
            f"staging export/disclosure route(s)={export_like} and POST "
            f"{STAGING_PREFIX}/export -> HTTP {post_status} -- reconcile the scope "
            f"decision with the code",
        )
    return skip(
        "P3-15", "Export with disclosure + retained original",
        f"Task 3.6 (AB-723 disclosure export + retained original) was intentionally NOT "
        f"implemented (owner decision: out of scope for this project). Confirmed absent: "
        f"no staging route mentions export/disclosure in the OpenAPI schema "
        f"({len(staging_paths)} staging routes, 0 export), and POST {STAGING_PREFIX}/export "
        f"is unserved (HTTP {post_status}). Not exercised; not faked. If it is ever built, "
        f"the visible label + retained original + the no-bypass unit test would be verified "
        f"here and on the card (see docs/VERIFY_PHASE3.md).",
    )


def check_release_vram(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P3-16 -- Release VRAM frees every staging model and returns the meter to
    baseline (the Definition of Done #3, from inside the staging journey)."""
    api.wipe(IMAGE_STUDIO_PRODUCT_ID)
    model_manager.get_manager().release_all()
    baseline = api.settled_vram_gb(ctx)

    job = api.run_staging("furnish", {"image": _input("room", _room_png), "style": "minimalist",
                                      "seed": 3}, label="P3-16_furnish_before_release")
    loaded_before = api.models_status().get("loaded_models", [])
    api.release_vram()
    status_after = api.models_status()
    # Real mode: ComfyUI frees the card a moment after the release, and the
    # reading is compared with the run's starting one (KI-148).
    vram_after = api.settled_vram_gb(ctx)

    # The reading compared with: in real mode the run's starting one (KI-148).
    reference = ctx.baseline_vram_gb if RUN.real else baseline
    ok_flags = (
        bool(loaded_before) and status_after.get("loaded_models") == []
        and status_after.get("estimated_vram_gb", 1.0) == 0.0
        and verify_common.vram_idle(vram_after, reference, real=RUN.real, mock_slack_gb=0.5)
    )
    if not ok_flags:
        return bad("P3-16", "Release VRAM returns to baseline",
                   f"loaded_before={loaded_before} after={status_after} "
                   f"vram={vram_after:.2f} baseline={reference:.2f}")
    return ok(
        "P3-16", "Release VRAM returns to baseline",
        f"staged with {loaded_before} loaded -> POST /api/vram/release -> nothing "
        f"resident, meter back to {vram_after:.2f}GB (baseline {reference:.2f}GB)",
        hardware_note="Release VRAM dropping the REAL ~13-15GB staging footprint to baseline "
        "is DV-159 (mirrors DV-003/DV-013).",
    )


def check_session_wipe(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P3-17 -- leaving Image Studio wipes the staging session: the temp uploads/
    results folder, the in-memory job (a later poll 404s), AND the per-upload
    structure cache (the debug map endpoint 404s) -- `01_PROJECT_DESIGN.md` §4.4
    "Live inputs/outputs are wiped on exit"."""
    api.wipe(IMAGE_STUDIO_PRODUCT_ID)
    model_manager.get_manager().release_all()
    store = session.get_store()

    photo = _input("room", _room_png)
    struct = api.run_staging("structure", {"image": photo}, label="P3-17_structure_before_wipe")
    upload_key = (struct.get("meta") or {}).get("upload_key") \
        or ((struct.get("meta") or {}).get("structure") or {}).get("upload_key")
    furnish = api.run_staging("furnish", {"image": photo, "style": "modern", "seed": 2},
                              label="P3-17_furnish_before_wipe")
    ctx.note(api.vram_used_gb())

    temp_dir = store.temp_dir(IMAGE_STUDIO_PRODUCT_ID)
    had_uploads = temp_dir.exists() and any(temp_dir.rglob("*"))
    had_result = bool(furnish.get("images"))
    job_before = api.client.get(f"/api/image_studio/job/{furnish['id']}").status_code
    map_before, _ = api.structure_map_status(upload_key, "line") if upload_key else (0, b"")

    api.wipe(IMAGE_STUDIO_PRODUCT_ID)
    ctx.note(api.vram_used_gb())

    temp_gone = not temp_dir.exists()
    job_after = api.client.get(f"/api/image_studio/job/{furnish['id']}").status_code
    map_after, _ = api.structure_map_status(upload_key, "line") if upload_key else (404, b"")

    ok_flags = (
        had_uploads and had_result and job_before == 200 and temp_gone
        and job_after == 404 and map_before == 200 and map_after == 404
    )
    if not ok_flags:
        return bad("P3-17", "Session wipe clears staging uploads/results/structure cache",
                   f"had_uploads={had_uploads} had_result={had_result} job_before={job_before} "
                   f"temp_gone={temp_gone} job_after={job_after} map_before={map_before} "
                   f"map_after={map_after}")
    return ok(
        "P3-17", "Session wipe clears staging uploads/results/structure cache",
        "a structure + furnish job's uploads, rendered result, and cached line map all "
        "existed pre-wipe; after leaving Image Studio the temp folder is gone, the job "
        "poll 404s, and the structure debug map 404s",
        hardware_note="the same wipe on the production machine (nothing survives a page exit) "
        "is DV-160.",
    )


def check_peak_budget(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P3-18 -- across every step above, the peak VRAM observed never exceeded the
    16GB production budget, and the ~13-15GB stacked cases are identified. The peak
    folds in the finer per-PASS estimates (`est_peak_vram_gb`) the modules compute
    -- e.g. the exterior geometry pass's ~15.5GB (base + two co-resident ControlNets)
    -- not just the Model Manager's rolled-up resident meter, so the reported peak
    is the conservative (higher) per-step figure the task asks to record."""
    pass_peaks = [r.est_peak_vram_gb for r in ctx.vram_table if r.est_peak_vram_gb]
    resident = [r.est_vram_gb for r in ctx.vram_table]
    peak = max([ctx.peak_vram_gb] + pass_peaks + resident)
    ctx.peak_vram_gb = peak  # so the report headline reflects the true per-pass peak
    stacked = [r for r in ctx.vram_table if r.is_stacked_case]
    if peak > VRAM_BUDGET_GB:
        return bad("P3-18", "Peak VRAM stayed within the 16GB budget",
                   f"peak {peak:.2f}GB exceeded the {VRAM_BUDGET_GB:.0f}GB budget")
    flagged = "; ".join(f"{r.step} (peak {r.est_peak_vram_gb}GB / stacked {r.est_stacked_vram_gb}GB)"
                        for r in stacked) or "none"
    return ok(
        "P3-18", "Peak VRAM stayed within the 16GB budget",
        f"peak observed across the run: {peak:.2f}GB over {ctx.vram_samples} sample(s) "
        f"(budget {VRAM_BUDGET_GB:.0f}GB); ~13-15GB stacked cases flagged: {flagged}",
        hardware_note="the sandbox meter is an ESTIMATE, not a pynvml reading; real peak VRAM "
        "< 16GB across the whole Phase-3 journey (nvidia-smi -l 1) is DV-161.",
    )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def _build_checks() -> List[Callable[[Api, Context, _LogCapture], CheckResult]]:
    return [
        check_offline_environment,        # P3-01
        check_pane_open_loads_nothing,    # P3-02
        check_structure_extraction,       # P3-03
        check_structure_cache_reuse,      # P3-04
        check_furnish,                    # P3-05
        check_restyle_reference,  # P3-06
        check_exterior,                   # P3-07
        check_q4km_fallback,              # P3-08
        check_place_furniture,            # P3-09
        check_multiview,                  # P3-10
        check_flux_wan_swap,              # P3-11
        check_touch_up,                   # P3-12
        check_upscale,                    # P3-13
        check_geometry_overlay,           # P3-14
        check_export_disclosure,          # P3-15 (SKIP)
        check_release_vram,               # P3-16
        check_session_wipe,               # P3-17
        check_peak_budget,                # P3-18
    ]


def _run_one(
    check: Callable[[Api, Context, _LogCapture], CheckResult],
    api: Api, ctx: Context, log: _LogCapture,
) -> CheckResult:
    try:
        return check(api, ctx, log)
    except Exception as exc:  # noqa: BLE001 -- a crashed check is a FAIL, not a stop
        name = check.__name__.replace("check_", "").replace("_", " ")
        return bad("P3-??", name, f"check raised {type(exc).__name__}: {exc}")


def run_checks(api: Api, ctx: Context, log: _LogCapture) -> List[CheckResult]:
    model_manager.get_manager().release_all()
    session.get_store().wipe_all()
    ctx.baseline_vram_gb = api.vram_used_gb()
    ctx.note(ctx.baseline_vram_gb)
    return [_run_one(check, api, ctx, log) for check in _build_checks()]


def _render_vram_table(ctx: Context) -> str:
    header = f"  {'Journey step':<40} {'Base':<14} {'Resident':>9} {'Pass peak':>10} {'Stacked':>9}  Flag"
    lines = [header, "  " + "-" * (len(header) - 2)]
    for row in ctx.vram_table:
        peak = f"{row.est_peak_vram_gb:.1f}GB" if row.est_peak_vram_gb else "-"
        stack = f"{row.est_stacked_vram_gb:.1f}GB" if row.est_stacked_vram_gb else "-"
        flag = "<~13-15GB" if row.is_stacked_case else ("seq" if row.sequential else "")
        lines.append(
            f"  {row.step:<40} {row.base:<14} {row.est_vram_gb:>6.2f}GB {peak:>10} {stack:>9}  {flag}"
        )
    return "\n".join(lines)


def print_report(results: List[CheckResult], ctx: Context) -> bool:
    print()
    print("=" * 78)
    print("  OFFLINE AI -- Phase 3 (Virtual Staging) offline verification")
    print("  scripts/verify_phase3.py")
    print(f"  EXECUTION_MODE={config.EXECUTION_MODE}  comfy={config.component_mode('comfy')}  "
          f"structure={config.component_mode('structure')}  vlm={config.component_mode('vlm')}  "
          f"run={RUN.label()}  timeout={RUN.timeout_s:.0f}s")
    print("=" * 78)
    for r in results:
        mark = {"pass": "PASS", "fail": "FAIL", "skip": "SKIP"}[r.status]
        print(f"  [{mark}] {r.check_id}  {r.name}")
        if r.detail:
            print(f"         {r.detail}")
        if r.passed and r.hardware_note and not RUN.real:
            print(f"         (real-hardware follow-up: {r.hardware_note})")
    passed = sum(1 for r in results if r.passed)
    failed = sum(1 for r in results if r.failed)
    skipped = sum(1 for r in results if r.status == "skip")
    total = len(results)
    print("-" * 78)
    all_ok = failed == 0
    verdict = "PASS" if all_ok else "FAIL"
    print(f"  PHASE 3 OFFLINE VERIFY: {verdict}  "
          f"({passed} passed, {skipped} skipped, {failed} failed / {total} checks)")
    for r in results:
        if r.status != "skip":
            continue
        if r.check_id == "P3-15":
            print("  SKIPPED: P3-15 export+disclosure -- Task 3.6 intentionally out of scope "
                  "(owner decision); confirmed absent, not faked.")
        else:
            print(f"  SKIPPED: {r.check_id} {r.name} -- see its line above.")
    print(f"  Peak VRAM observed: {ctx.peak_vram_gb:.2f}GB / {VRAM_BUDGET_GB:.0f}GB budget "
          f"({ctx.vram_samples} samples)")
    print()
    print("  Per-step VRAM table (the Model Manager's estimate -- see docs/VERIFY_PHASE3.md")
    print("  for the committed table + the Phase-8 real-GB column):")
    print(_render_vram_table(ctx))
    print()
    if RUN.real:
        print(f"  NOTE: real mode ({', '.join(RUN.engines)}) -- the peak above folds the card's")
        print("        meter (read between jobs, not sampled: scripts/bringup/measure.sh does")
        print("        that) into the modules' estimates; look at every saved picture (--out):")
        print("        a job can complete and still be wrong.")
    else:
        print("  NOTE: mock mode -- plumbing + sequential/fallback/swap ORCHESTRATION + VRAM")
        print("        ACCOUNTING verified. Re-run with the staging engines real")
        print("        (OFFLINE_AI_COMPONENT_MODES=comfy=real,structure=real,vlm=real) on the")
        print("        16GB machine to confirm DV-129..DV-165.")
    if not all_ok:
        print("  See the FAIL line(s) above.")
    print("=" * 78)
    return all_ok


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    verify_common.add_arguments(parser, mock_timeout_s=JOB_TIMEOUT_S)
    parser.add_argument("--room", type=Path, default=None, metavar="P",
                        help="the room photo the journey stages (default: a drawn room)")
    parser.add_argument("--exterior", type=Path, default=None, metavar="P",
                        help="P3-07: a house front (default: a drawn one)")
    parser.add_argument("--reference", type=Path, default=None, metavar="P",
                        help="P3-06: the restyle's style reference (default: a drawn one)")
    parser.add_argument("--furniture", type=Path, default=None, metavar="P",
                        help="P3-09: the piece to place (default: a drawn one)")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    global RUN
    args = parse_args(argv)
    RUN = verify_common.run_mode(
        args, engines=ENGINES, mock_timeout_s=JOB_TIMEOUT_S,
        inputs={"room": args.room, "exterior": args.exterior,
                "reference": args.reference, "furniture": args.furniture},
    )
    verify_common.raise_comfy_execution_timeout(config, RUN.timeout_s)
    # The no-GPU meter (the Model Manager's estimate) only when every engine
    # here is a mock; with one real, the meter reads the card (KI-148).
    if not RUN.real:
        resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001

    from backend.main import app  # imported late, after the mode patch above

    model_manager.get_manager().release_all()
    session.get_store().wipe_all()

    print(f"[verify_phase3] booting the app in-process (TestClient) -- "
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
