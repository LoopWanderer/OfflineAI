"""Task 2.10 -- Phase 2 offline verification, automated at the API level.

The runnable half of the phase-closing offline test. `docs/VERIFY_PHASE2.md`
is the human checklist walked with the network cable OUT; THIS script
automates the API-level checks in that checklist and prints PASS/FAIL per
item.

    python scripts/verify_phase2.py

Boots the FastAPI app IN-PROCESS via `fastapi.testclient.TestClient` --
exactly like Tasks 2.1-2.9's own mock-mode demos (`scripts/demo_image_studio
.py`, `demo_sketch_style.py`, `demo_tryon.py`, `demo_subject_infer.py`,
`demo_faceswap.py`) -- so it needs no separate server process.

What it checks (each prints PASS/FAIL), mapping to Task 2.10's checklist:

    P2-01       offline environment switches
    P2-02       opening Image Studio (+ listing LoRAs) loads no model
    P2-03..15   the thirteen Flux/ComfyUI modes run one job successfully:
                T2I, img2img, reference, inpaint, outpaint, bg removal,
                bg replace, upscale, face restore, sketch, style transfer,
                try-on, face swap
    P2-16       Custom Subject inference (upload a LoRA, generate through it)
    P2-17       Image Studio -> Text Hub unloads image models before the
                VLM loads (one-product-at-a-time across products)
    P2-18       Release VRAM returns the meter to baseline
    P2-19       session wipe clears Image Studio's uploads AND results
    P2-20       peak VRAM (sampled across the whole run) stayed <16GB

Per Task 2.10 ("Training (2.7) is verified separately by its own overnight
run log"), Custom Subject *training* (FluxGym) is intentionally NOT one of
the modes run here -- P2-16 (inference) instead uploads a tiny external
`.safetensors` (`scripts/mock_fluxgym.write_minimal_safetensors`, the same
helper `scripts/demo_subject_infer.py` uses for its "upload an EXTERNAL
LoRA" step) so the real LoRA-loader-node code path is exercised without
depending on the training subprocess. Training's own gate is Task 2.7's
`docs/DEFERRED_VERIFICATION.md` rows DV-103..DV-110.

Two things this script asserts for EVERY Flux/ComfyUI mode, per the task's
own wording:

  * **fp8-vs-Q5_K_S selection matches `01_PROJECT_DESIGN.md` §4.2b** -- for
    each mode this is checked three independent ways: (a) the Model
    Manager's `loaded_models` is EXACTLY the MODEL_TABLE key(s) §4.2b names
    for that task (never more, never the wrong one); (b) the job's own
    `meta["base"]` / `meta["base_independent"]` fields (what a Phase-8
    operator would read in the job JSON) match; (c) **"assert from logs"**
    -- the literal `offline_ai.image_studio` log line the real ComfyUI
    console would show (e.g. "fp8 primary (image_primary)", "Q5_K_S +
    mistoline ControlNet", "base_independent=True") is captured via a
    `logging.Handler` attached for the run and grepped.
  * **base-independent tools run with NO Flux base loaded** -- upscale,
    face restore, background removal, and face swap each assert their
    Model-Manager footprint is the tool alone (1-4.9GB), never the ~11GB
    fp8 base or the ~14GB Q5_K_S base.

Sandbox vs. hardware (`dev_phases/01_SANDBOX_WORKFLOW.md`). In mock mode
(the sandbox default) every check above runs for real against the real
routing/Model-Manager/idle-policy/session code paths -- only the engine
*outputs* (the rendered pixels) and the VRAM *numbers* (the Model Manager's
MODEL_TABLE estimates, not a `pynvml` reading) are mocked. So a green run
here proves the plumbing and the fp8-vs-Q5_K_S SELECTION LOGIC, not render
quality or real gigabytes. Everything that needs the real Flux/ComfyUI
weights, the 16GB card, or `nvidia-smi` is registered in
`docs/DEFERRED_VERIFICATION.md` (rows DV-124..DV-128, plus the per-task
rows DV-078..DV-123 from Tasks 2.3-2.9) and confirmed by re-running this
exact script with `OFFLINE_AI_EXECUTION_MODE=real` on the production
machine with the network unplugged.

**Real mode** (KI-148). With ComfyUI real, e.g.

    OFFLINE_AI_COMPONENT_MODES=comfy=real,structure=real,vlm=real \\
        python scripts/verify_phase2.py --face-source FACE --face-target PHOTO --out DIR

the same checks run on the card, with these differences:

  * each job waits up to `--timeout S` (default 1800 s with an engine real, 60 s
    in mock mode), and ComfyUI's per-prompt limit is raised to match;
  * the VRAM meter reads the card (NVML), so "nothing loaded" (P2-02, P2-18) is
    the run's starting reading plus `verify_common.IDLE_SLACK_GB`, after waiting
    for the card to drop, instead of exactly 0.0;
  * P2-15 swaps `--face-source` onto `--face-target` (synthetic faces, the
    owner's rule); the drawn stand-ins have no face for ReActor to find;
  * P2-16 renders through a LoRA already in the app's store (`--lora-id`, or
    the first one listed) and uploads nothing: ComfyUI sees only the real store
    (`extra_model_paths.yaml`), and this script never writes to it. With no
    LoRA in the store, P2-16 is a SKIP;
  * `--out DIR` saves every job's pictures, to look at.

Exit code: 0 iff no check failed (a SKIP is not a failure), else 1.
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
from typing import Callable, List, Optional, Sequence, Tuple

# Allow `python scripts/verify_phase2.py` from the repo root without install.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from scripts import verify_common  # noqa: E402 -- imports nothing from backend

# The engines this script drives (the VLM for P2-17's Text Hub chat).
ENGINES = ("comfy", "vlm")
# Real ComfyUI sees only the app's real LoRA store (extra_model_paths.yaml).
_COMFY_REAL = bool(verify_common.engines_real(("comfy",)))

# Redirect the training-run store, and in mock mode the LoRA store, to a
# scratch temp dir BEFORE importing backend.config, so this script never writes
# into the real backend/products/image_studio/ trees (mirrors
# scripts/demo_subject_train.py / demo_subject_infer.py's own setdefault
# pattern). setdefault() never clobbers a value the caller already exported.
# With ComfyUI real, P2-16 reads the real LoRA store and uploads nothing.
_SCRATCH_DIR = Path(tempfile.mkdtemp(prefix="offline_ai_verify_phase2_"))
if not _COMFY_REAL:
    os.environ.setdefault("OFFLINE_AI_IMAGE_STUDIO_LORAS_DIR", str(_SCRATCH_DIR / "loras"))
os.environ.setdefault("OFFLINE_AI_IMAGE_STUDIO_TRAIN_RUNS_DIR", str(_SCRATCH_DIR / "training_runs"))

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from backend import config, model_manager, resource_monitor, session  # noqa: E402
from backend.products.image_studio import jobs  # noqa: E402
from scripts.mock_fluxgym import write_minimal_safetensors  # noqa: E402

# Peak VRAM budget for the production 16GB card (the whole point of Phase 2).
VRAM_BUDGET_GB = 16.0
# How long a single mode's job may take to reach a terminal status in mock mode
# (`--timeout` overrides it; real mode defaults to verify_common's 1800 s).
JOB_TIMEOUT_S = 60.0
# What this run decided (set by main(); the default is a mock run).
RUN = verify_common.RunMode(timeout_s=JOB_TIMEOUT_S)
# backend/products/image_studio/service.py PRODUCT_ID -- not imported
# directly to avoid pulling the whole service module's import graph in
# just for a string constant.
IMAGE_STUDIO_PRODUCT_ID = "image_studio"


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
    # Not run, for the reason in `detail` (real mode only; never a pass).
    skipped: bool = False


@dataclass
class ModeVramRow:
    """One row of the committed per-mode VRAM table (the task's "Done when":
    "the VRAM table is committed into the doc")."""

    mode: str
    design_ref: str
    base: str
    model_keys: Tuple[str, ...]
    base_independent: bool
    est_vram_gb: float


@dataclass
class Context:
    """State threaded across checks: the VRAM baseline + a running peak +
    the per-mode VRAM table rows, in run order."""

    baseline_vram_gb: Optional[float] = None
    peak_vram_gb: float = 0.0
    vram_samples: int = 0
    vram_table: List[ModeVramRow] = field(default_factory=list)

    def note(self, used_gb: float) -> None:
        self.vram_samples += 1
        if used_gb > self.peak_vram_gb:
            self.peak_vram_gb = used_gb


class _LogCapture(logging.Handler):
    """Captures every `offline_ai.*` log record emitted while attached, so a
    mode's fp8/Q5_K_S/base-independent selection can be asserted straight
    from the log line a real Phase-8 operator would read in the server
    console -- the task's own "(assert from logs)" wording. Attached to the
    `offline_ai` PARENT logger (not a specific child) so every module's
    logger (`offline_ai.image_studio`, `offline_ai.model_manager`, ...)
    propagates into it without this script needing to know every name.
    """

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
# Sample image builders (all generated in-process; work offline)
# ---------------------------------------------------------------------------


def _to_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _png_data_url(width: int = 64, height: int = 64, colour: str = "red") -> str:
    return _to_data_url(Image.new("RGB", (width, height), colour))


def _room_sketch_png() -> str:
    """A crude 'room sketch' -- straight lines for the MLSD preprocessor."""
    image = Image.new("RGB", (256, 192), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle([10, 10, 246, 182], outline="black", width=3)
    draw.line([10, 110, 246, 110], fill="black", width=2)
    draw.rectangle([150, 40, 220, 110], outline="black", width=2)
    return _to_data_url(image)


def _standing_person_png() -> str:
    image = Image.new("RGB", (128, 220), "#dfe6ee")
    draw = ImageDraw.Draw(image)
    draw.ellipse([44, 8, 84, 48], fill="#e2b48c")
    draw.rectangle([30, 52, 98, 150], fill="#4a6fa5")
    draw.rectangle([36, 150, 62, 210], fill="#33384a")
    draw.rectangle([66, 150, 92, 210], fill="#33384a")
    return _to_data_url(image)


def _portrait_png(skin: str = "#e2b48c", bg: str = "#dfe6ee") -> str:
    image = Image.new("RGB", (128, 160), bg)
    draw = ImageDraw.Draw(image)
    draw.ellipse([24, 10, 104, 90], fill=skin)
    draw.rectangle([14, 90, 114, 160], fill="#4a6fa5")
    return _to_data_url(image)


def _face(key: str, **colours) -> str:
    """The `--face-source` / `--face-target` photo when given, else the drawn
    stand-in (enough for the mock; ReActor finds no face in it)."""
    path = RUN.inputs.get(key)
    return verify_common.file_data_url(path) if path is not None else _portrait_png(**colours)


# ---------------------------------------------------------------------------
# The in-process API wrapper
# ---------------------------------------------------------------------------


class Api:
    """Thin convenience wrapper over a `TestClient` bound to the in-process
    app -- the same access pattern every Task 2.x demo script uses."""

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

    def upload_lora(self, data: bytes, *, label: str, trigger_word: str) -> dict:
        response = self.client.post(
            "/api/image_studio/subject/lora/upload",
            files={"file": ("verify_phase2_subject.safetensors", data,
                             "application/octet-stream")},
            data={"label": label, "trigger_word": trigger_word},
        )
        response.raise_for_status()
        return response.json()

    def chat(self, message: str) -> int:
        """POST /api/text_hub/chat and return just the status code -- this
        script only needs to prove the cross-product Model-Manager swap, not
        drive a real conversation (that is Task 1.7's job)."""
        response = self.client.post(
            "/api/text_hub/chat", json={"message": message, "persona": None}
        )
        return response.status_code


# ---------------------------------------------------------------------------
# Mode specs -- the thirteen data-driven Flux/ComfyUI modes (Custom-Subject
# inference is handled separately, P2-16, since it needs a just-uploaded
# LoRA id threaded through its payload).
# ---------------------------------------------------------------------------


@dataclass
class ModeSpec:
    id: str
    label: str
    design_ref: str
    endpoint: str
    payload: Callable[[], dict]
    expected_keys: Tuple[str, ...]
    expected_base_independent: bool
    expected_base_label: str
    log_substring: str


def _mode_specs() -> List[ModeSpec]:
    return [
        ModeSpec(
            id="t2i", label="Generate: text-to-image (T2I)",
            design_ref="§4.2b Text-to-image",
            endpoint="/api/image_studio/generate",
            payload=lambda: {
                "mode": "t2i", "width": 768, "height": 512,
                "prompt": "a red fox in a snowy forest, offline phase-2 verify",
            },
            expected_keys=(config.IMAGE_STUDIO_GEN_PRIMARY_KEY,),
            expected_base_independent=False,
            expected_base_label="fp8",
            log_substring="fp8 primary (image_primary)",
        ),
        ModeSpec(
            id="i2i", label="Generate: image-to-image",
            design_ref="§4.2b Image-to-image",
            endpoint="/api/image_studio/generate",
            payload=lambda: {
                "mode": "i2i", "prompt": "make it a wintery sunset",
                "images": [_png_data_url(colour="blue")], "denoise": 0.5,
            },
            expected_keys=(config.IMAGE_STUDIO_GEN_PRIMARY_KEY,),
            expected_base_independent=False,
            expected_base_label="fp8",
            log_substring="fp8 primary (image_primary)",
        ),
        ModeSpec(
            id="reference", label="Generate: reference-guided (IP-Adapter + ControlNet depth)",
            design_ref="§4.2b Reference-guided gen",
            endpoint="/api/image_studio/generate",
            payload=lambda: {
                "mode": "reference", "prompt": "in this exact style, a mountain village",
                "images": [_png_data_url(colour="green")], "control": "depth",
                "width": 1024, "height": 1024,
            },
            expected_keys=(config.IMAGE_STUDIO_GEN_PRIMARY_KEY,),
            expected_base_independent=False,
            expected_base_label="fp8",
            log_substring="fp8 primary (image_primary)",
        ),
        ModeSpec(
            id="inpaint", label="Edit: inpaint (painted mask)",
            design_ref="§4.2b Inpaint / outpaint",
            endpoint="/api/image_studio/inpaint",
            payload=lambda: {
                "image": _png_data_url(128, 128), "mask": _png_data_url(128, 128, "white"),
                "prompt": "add a small hat",
            },
            expected_keys=(config.IMAGE_STUDIO_EDIT_INPAINT_KEY,),
            expected_base_independent=False,
            expected_base_label="FLUX.1-Fill-dev fp8",
            log_substring="FLUX.1-Fill-dev fp8",
        ),
        ModeSpec(
            id="outpaint", label="Edit: outpaint (canvas extend)",
            design_ref="§4.2b Inpaint / outpaint",
            endpoint="/api/image_studio/inpaint",
            payload=lambda: {
                "image": _png_data_url(200, 160), "outpaint": True, "direction": "right",
            },
            expected_keys=(config.IMAGE_STUDIO_EDIT_INPAINT_KEY,),
            expected_base_independent=False,
            expected_base_label="FLUX.1-Fill-dev fp8",
            log_substring="FLUX.1-Fill-dev fp8",
        ),
        ModeSpec(
            id="removebg", label="Edit: background removal (BiRefNet)",
            design_ref="§4.2b Background replacement (removal half); base-independent",
            endpoint="/api/image_studio/removebg",
            payload=lambda: {"image": _png_data_url()},
            expected_keys=(config.IMAGE_STUDIO_EDIT_REMOVEBG_KEY,),
            expected_base_independent=True,
            expected_base_label="BiRefNet (base-independent)",
            log_substring="base_independent=True",
        ),
        ModeSpec(
            id="replacebg", label="Edit: background replacement (BiRefNet + Fill)",
            design_ref="§4.2b Background replacement",
            endpoint="/api/image_studio/removebg",
            payload=lambda: {
                "image": _png_data_url(), "replace": True,
                "prompt": "a sunlit studio backdrop",
            },
            expected_keys=(config.IMAGE_STUDIO_EDIT_REMOVEBG_KEY, config.IMAGE_STUDIO_EDIT_INPAINT_KEY),
            expected_base_independent=False,
            expected_base_label="BiRefNet + FLUX.1-Fill-dev fp8",
            log_substring="BiRefNet + FLUX.1-Fill-dev fp8",
        ),
        ModeSpec(
            id="upscale", label="Edit: upscale 4x (Real-ESRGAN)",
            design_ref="§4.2b base-independent (upscale)",
            endpoint="/api/image_studio/upscale",
            payload=lambda: {"image": _png_data_url(64, 64), "scale": 4},
            expected_keys=(config.IMAGE_STUDIO_EDIT_UPSCALE_KEY,),
            expected_base_independent=True,
            expected_base_label="Real-ESRGAN (base-independent)",
            log_substring="base_independent=True",
        ),
        ModeSpec(
            id="facerestore", label="Edit: face restore (GFPGAN)",
            design_ref="§4.2b base-independent (face restore)",
            endpoint="/api/image_studio/facerestore",
            payload=lambda: {"image": _png_data_url(), "strength": 0.8},
            expected_keys=(config.IMAGE_STUDIO_EDIT_FACERESTORE_KEY,),
            expected_base_independent=True,
            expected_base_label="GFPGAN (base-independent)",
            log_substring="base_independent=True",
        ),
        ModeSpec(
            id="sketch", label="Sketch-to-image (Q5_K_S + MistoLine/MLSD)",
            design_ref="§4.2b Sketch-to-image",
            endpoint="/api/image_studio/sketch",
            payload=lambda: {
                "image": _room_sketch_png(), "prompt": "a warm sunlit modern living room",
                "control": "mistoline", "preprocessor": "mlsd",
            },
            expected_keys=(config.IMAGE_STUDIO_CONTROL_KEY,),
            expected_base_independent=False,
            expected_base_label="Q5_K_S",
            log_substring="Q5_K_S +",
        ),
        ModeSpec(
            id="style", label="Style transfer (Q5_K_S + ControlNet + IP-Adapter in one pass)",
            design_ref="§4.2b Style transfer (ControlNet)",
            endpoint="/api/image_studio/style",
            payload=lambda: {
                "image": _room_sketch_png(), "prompt": "a watercolour painting",
                "structure": "depth", "style_reference": _png_data_url(colour="midnightblue"),
                "width": 1024, "height": 1024,
            },
            expected_keys=(config.IMAGE_STUDIO_CONTROL_KEY,),
            expected_base_independent=False,
            expected_base_label="Q5_K_S",
            log_substring="Q5_K_S",
        ),
        ModeSpec(
            id="tryon", label="Try-On (CatVTON-Flux on FLUX.1-Fill)",
            design_ref="§4.2b Virtual try-on",
            endpoint="/api/image_studio/tryon",
            payload=lambda: {
                "person_image": _standing_person_png(),
                "garment_image": _png_data_url(colour="green"), "category": "upper",
            },
            expected_keys=(config.IMAGE_STUDIO_TRYON_KEY,),
            expected_base_independent=False,
            expected_base_label="FLUX.1-Fill-dev fp8 + CatVTON LoRA",
            log_substring="FLUX.1-Fill-dev fp8 + CatVTON",
        ),
        ModeSpec(
            id="faceswap", label="Face swap (ReActor, base-independent)",
            design_ref="§4.2b base-independent (face swap)",
            endpoint="/api/image_studio/faceswap",
            payload=lambda: {
                "source_image": _face("face_source"),
                "target_image": _face("face_target", skin="#c98d63"),
                "restore": True,
            },
            expected_keys=(config.IMAGE_STUDIO_FACESWAP_KEY,),
            expected_base_independent=True,
            expected_base_label="ReActor (base-independent)",
            log_substring="ReActor + InsightFace (base-independent)",
        ),
    ]


# ---------------------------------------------------------------------------
# The generic per-mode check + the non-mode checks
# ---------------------------------------------------------------------------


def _run_mode_check(
    check_id: str, spec: ModeSpec, api: Api, ctx: Context, log: _LogCapture
) -> CheckResult:
    """Submit one mode's job, wait for completion, and assert (1) it
    produced at least one image, (2) the Model Manager holds EXACTLY the
    §4.2b-prescribed key(s) -- proving fp8-vs-Q5_K_S / base-independent
    selection, (3) the job's own meta agrees, (4) the real log line a
    Phase-8 operator would read is present, and (5) VRAM stayed <16GB."""
    log.clear()
    try:
        submitted = api.submit(spec.endpoint, spec.payload())
        job = api.poll_job(submitted["id"], label=f"{check_id}_{spec.id}")
    except Exception as exc:  # noqa: BLE001 -- a crashed mode is a FAIL, not a stop
        return CheckResult(check_id, spec.label, False, f"{type(exc).__name__}: {exc}")

    status = api.models_status()
    vram = api.vram_used_gb()
    ctx.note(vram)
    est = float(status.get("estimated_vram_gb", 0.0))
    got_keys = tuple(sorted(status.get("loaded_models", [])))
    want_keys = tuple(sorted(spec.expected_keys))
    meta = job.get("meta") or {}
    got_base = meta.get("base")
    meta_bi = meta.get("base_independent")
    log_text = log.text()

    problems: List[str] = []
    if job.get("status") != "complete":
        problems.append(f"status={job.get('status')} error={job.get('error')!r}")
    if not job.get("images"):
        problems.append("job completed with no images")
    if got_keys != want_keys:
        problems.append(f"loaded_models={list(got_keys)} expected={list(want_keys)}")
    if not (0.0 < est <= VRAM_BUDGET_GB):
        problems.append(f"estimated_vram_gb={est} outside (0, {VRAM_BUDGET_GB}] budget")
    if spec.expected_base_independent and est > 6.0:  # the tools take up to 4.9 GB, the smallest FLUX base 11
        problems.append(
            f"expected a small base-independent footprint, got {est:.2f}GB "
            f"(looks like a Flux base leaked in)"
        )
    if got_base != spec.expected_base_label:
        problems.append(f"meta.base={got_base!r} expected {spec.expected_base_label!r}")
    if meta_bi is not None and bool(meta_bi) != spec.expected_base_independent:
        problems.append(f"meta.base_independent={meta_bi} expected {spec.expected_base_independent}")
    if spec.log_substring not in log_text:
        problems.append(f"log substring {spec.log_substring!r} not found (assert-from-logs)")

    ctx.vram_table.append(ModeVramRow(
        mode=spec.label, design_ref=spec.design_ref, base=str(got_base),
        model_keys=got_keys, base_independent=spec.expected_base_independent,
        est_vram_gb=est,
    ))

    passed = not problems
    detail = (
        f"base={got_base!r} keys={list(got_keys)} est_vram={est:.2f}GB "
        f"base_independent={spec.expected_base_independent} log✓"
        if passed else "; ".join(problems)
    )
    return CheckResult(
        check_id, spec.label, passed, detail,
        hardware_note=f"real render quality + measured peak VRAM for this mode is a "
        f"Phase-8 confirmation ({spec.design_ref}; see docs/DEFERRED_VERIFICATION.md "
        f"DV-078..DV-123 for the per-task rows).",
    )


def check_offline_environment(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P2-01 -- the offline switches are set (Phase 0 already proved the
    whole app boots under them); every check below runs purely against the
    in-process app + the sandbox ComfyUI/VLM mocks -- nothing here ever
    makes an outbound network call."""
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
        f"comfy mode={config.component_mode('comfy')}, vlm mode={config.component_mode('vlm')}"
        if passed else "; ".join(problems)
    )
    return CheckResult(
        "P2-01", "Offline environment", passed, detail,
        hardware_note="the network cable physically OUT + zero outbound requests "
        "on the production machine is DV-125 (mirrors DV-037/DV-068).",
    )


def check_page_open_loads_nothing(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P2-02 -- opening Image Studio and listing the LoRA picker loads no
    model (`01_PROJECT_DESIGN.md` §4.4: "The page opens with no model
    loaded; submitting the mode's input lazy-loads that mode's models")."""
    api.activate(IMAGE_STUDIO_PRODUCT_ID)
    loras = api.client.get("/api/image_studio/subject/loras").json()
    status = api.models_status()
    vram = api.vram_used_gb()
    ctx.note(vram)
    # Mock: the meter is the estimate, exactly 0.0. Real: the card's reading
    # stays at the run's starting one (KI-148).
    idle = verify_common.vram_idle(vram, ctx.baseline_vram_gb, real=RUN.real)
    passed = (
        status.get("loaded_models") == [] and status.get("estimated_vram_gb", 1.0) == 0.0
        and idle and "loras" in loras
    )
    detail = (
        f"opening Image Studio + GET /subject/loras loaded nothing "
        f"(status={status}, vram={vram:.2f}GB, baseline {ctx.baseline_vram_gb or 0.0:.2f}GB)"
        if passed else f"status={status} vram={vram} baseline={ctx.baseline_vram_gb} loras={loras}"
    )
    return CheckResult("P2-02", "Opening Image Studio loads no model", passed, detail)


def check_subject_infer(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P2-16 -- Custom Subject inference: upload a tiny EXTERNAL `.safetensors`
    (standing in for "any downloaded Flux LoRA" per §4.2b -- deliberately NOT
    Task 2.7's training subprocess, which Task 2.10 verifies separately) and
    generate through it on the fp8 base, exactly like Generate's T2I."""
    check_id = "P2-16"
    label = "Custom Subject inference (LoRA + Flux fp8)"
    try:
        if _COMFY_REAL:
            # Real ComfyUI sees only the app's real store: render through a
            # LoRA already there, and write nothing to it (KI-148, KI-146).
            listed = api.client.get("/api/image_studio/subject/loras").json().get("loras") or []
            wanted = RUN.inputs.get("lora_id")
            chosen = next((e for e in listed if wanted is None or e.get("id") == str(wanted)), None)
            if chosen is None:
                return CheckResult(
                    check_id, label, False, skipped=True,
                    detail=(f"no LoRA {str(wanted)!r} in the app's store" if wanted else
                            "the app's LoRA store is empty") + " -- real ComfyUI sees only that "
                    "store, and this script uploads nothing to it; train or upload one, or pass "
                    "--lora-id")
            uploaded = {"id": chosen["id"]}
            prompt = f"{chosen.get('trigger_word') or ''} a sunlit living room".strip()
        else:
            with tempfile.TemporaryDirectory() as scratch:
                lora_path = Path(scratch) / "verify_phase2_subject.safetensors"
                write_minimal_safetensors(lora_path, "verify_phase2_subject", 16)
                uploaded = api.upload_lora(
                    lora_path.read_bytes(), label="Phase 2 Verify LoRA",
                    trigger_word="vp2subject",
                )
            prompt = "vp2subject hiking in the mountains"
        log.clear()
        submitted = api.submit("/api/image_studio/subject/infer", {
            "prompt": prompt, "lora_id": uploaded["id"], "strength": 0.9,
        })
        job = api.poll_job(submitted["id"], label=f"{check_id}_subject_infer")
    except Exception as exc:  # noqa: BLE001
        return CheckResult(check_id, label, False, f"{type(exc).__name__}: {exc}")

    status = api.models_status()
    vram = api.vram_used_gb()
    ctx.note(vram)
    est = float(status.get("estimated_vram_gb", 0.0))
    got_keys = tuple(sorted(status.get("loaded_models", [])))
    want_keys = (config.IMAGE_STUDIO_GEN_PRIMARY_KEY,)
    meta = job.get("meta") or {}
    log_text = log.text()

    problems: List[str] = []
    if job.get("status") != "complete":
        problems.append(f"status={job.get('status')} error={job.get('error')!r}")
    if not job.get("images"):
        problems.append("job completed with no images")
    if got_keys != want_keys:
        problems.append(f"loaded_models={list(got_keys)} expected={list(want_keys)}")
    if not (0.0 < est <= VRAM_BUDGET_GB):
        problems.append(f"estimated_vram_gb={est} outside (0, {VRAM_BUDGET_GB}] budget")
    if meta.get("base") != "fp8":
        problems.append(f"meta.base={meta.get('base')!r} expected 'fp8'")
    if meta.get("lora_id") != uploaded["id"]:
        problems.append(f"meta.lora_id={meta.get('lora_id')!r} expected {uploaded['id']!r}")
    if "fp8 base" not in log_text:
        problems.append("log substring 'fp8 base' not found (assert-from-logs)")

    ctx.vram_table.append(ModeVramRow(
        mode=label, design_ref="§4.2b Custom Subject -- inference", base=str(meta.get("base")),
        model_keys=got_keys, base_independent=False, est_vram_gb=est,
    ))

    passed = not problems
    detail = (
        f"{'store' if _COMFY_REAL else 'uploaded'} LoRA '{uploaded['id']}' -> infer rendered with it; "
        f"base={meta.get('base')!r} keys={list(got_keys)} est_vram={est:.2f}GB"
        if passed else "; ".join(problems)
    )
    api.wipe(IMAGE_STUDIO_PRODUCT_ID)
    return CheckResult(
        check_id, label, passed, detail,
        hardware_note="a REAL trained/downloaded LoRA visibly steering the render "
        "(and the strength slider's perceptual effect) is DV-111/DV-112; training's "
        "own overnight run log is DV-103..DV-110 (verified separately per the task).",
    )


def check_switch_to_text_hub_unloads_image_models(
    api: Api, ctx: Context, log: _LogCapture
) -> CheckResult:
    """P2-17 -- switching from Image Studio to Text Hub unloads image models
    BEFORE the VLM loads (one-product-at-a-time across products, not just
    across Image Studio's own sub-modes)."""
    api.wipe(IMAGE_STUDIO_PRODUCT_ID)
    api.wipe("text_hub")
    model_manager.get_manager().release_all()

    gen = api.submit("/api/image_studio/generate", {"prompt": "a lighthouse at dusk"})
    api.poll_job(gen["id"], label="P2-17_generate_before_text_hub")
    before = api.models_status()
    before_ok = (
        before.get("loaded_models") == [config.IMAGE_STUDIO_GEN_PRIMARY_KEY]
        and before.get("active_product") == IMAGE_STUDIO_PRODUCT_ID
    )

    log.clear()
    status_code = api.chat("hello from text hub")
    after = api.models_status()
    ctx.note(api.vram_used_gb())
    after_ok = (
        after.get("loaded_models") == ["vlm"]
        and after.get("active_product") == "text_hub"
        and status_code == 200
    )
    log_text = log.text()
    # The exact model_manager.py log line: "one-product-at-a-time: '%s' is
    # switching in -- unloading '%s' (%s) first" with product_id="text_hub"
    # and the OLD self._active_product="image_studio" (still unreassigned
    # when the line is logged).
    saw_switch_log = (
        "one-product-at-a-time" in log_text
        and "'text_hub' is switching in" in log_text
        and f"unloading '{IMAGE_STUDIO_PRODUCT_ID}'" in log_text
    )

    passed = before_ok and after_ok and saw_switch_log
    detail = (
        f"Image Studio held {before.get('loaded_models')}; a Text Hub chat swapped the "
        f"Model Manager to {after.get('loaded_models')} (active_product="
        f"{after.get('active_product')!r}); the one-product-at-a-time log line "
        f"named both products"
        if passed else
        f"before={before} after={after} status_code={status_code} "
        f"saw_switch_log={saw_switch_log}"
    )
    api.wipe("text_hub")
    return CheckResult(
        "P2-17", "Image Studio -> Text Hub unloads image models before the VLM loads",
        passed, detail,
        hardware_note="the same swap with REAL Flux weights AND real llama.cpp both "
        "genuinely resident (not just Model-Manager bookkeeping) is DV-128 (mirrors "
        "the generic DV-004 from Phase 0, re-confirmed here with both real products).",
    )


def check_release_vram_returns_to_baseline(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P2-18 -- Release VRAM frees every Image Studio model and returns the
    meter to baseline (re-confirms DV-003/DV-013 from inside Image Studio,
    same as Phase 1's P1-11)."""
    api.wipe(IMAGE_STUDIO_PRODUCT_ID)
    model_manager.get_manager().release_all()
    baseline = api.settled_vram_gb(ctx)

    submitted = api.submit("/api/image_studio/sketch", {
        "image": _room_sketch_png(), "prompt": "a cozy reading nook",
    })
    api.poll_job(submitted["id"], label="P2-18_sketch_before_release")
    loaded_before = api.models_status().get("loaded_models", [])

    api.release_vram()
    status_after = api.models_status()
    # Real mode: ComfyUI frees the card a moment after the release, and the
    # reading is compared with the run's starting one (KI-148).
    vram_after = api.settled_vram_gb(ctx)

    # The reading compared with: in real mode the run's starting one (KI-148).
    reference = ctx.baseline_vram_gb if RUN.real else baseline
    passed = (
        bool(loaded_before) and status_after.get("loaded_models") == []
        and status_after.get("estimated_vram_gb", 1.0) == 0.0
        and verify_common.vram_idle(vram_after, reference, real=RUN.real, mock_slack_gb=0.5)
    )
    detail = (
        f"loaded {loaded_before} -> POST /api/vram/release -> nothing resident, "
        f"meter back to {vram_after:.2f}GB (baseline {reference:.2f}GB)"
        if passed else
        f"loaded_before={loaded_before} after={status_after} "
        f"vram={vram_after:.2f} baseline={reference:.2f}"
    )
    return CheckResult(
        "P2-18", "Release VRAM returns to baseline", passed, detail,
        hardware_note="Release VRAM dropping REAL GPU memory to baseline is "
        "DV-003/DV-013, re-confirmed here from inside Image Studio's Q5_K_S "
        "control base.",
    )


def check_session_wipe_clears_uploads_and_results(
    api: Api, ctx: Context, log: _LogCapture
) -> CheckResult:
    """P2-19 -- leaving Image Studio wipes BOTH the session temp-uploads
    folder (the painted input + mask an inpaint submit persisted) AND the
    in-memory job result (a later poll 404s) -- `01_PROJECT_DESIGN.md` §4.4
    "Live inputs/outputs are wiped on exit", mirrors Phase 1's P1-12."""
    api.wipe(IMAGE_STUDIO_PRODUCT_ID)
    store = session.get_store()

    submitted = api.submit("/api/image_studio/inpaint", {
        "image": _png_data_url(96, 96), "mask": _png_data_url(96, 96, "white"),
        "prompt": "add a small lamp",
    })
    job = api.poll_job(submitted["id"], label="P2-19_inpaint_before_wipe")
    ctx.note(api.vram_used_gb())

    temp_dir = store.temp_dir(IMAGE_STUDIO_PRODUCT_ID)
    had_uploads = temp_dir.exists() and any(temp_dir.rglob("*"))
    had_results = bool(job.get("images"))
    job_visible_before = (
        api.client.get(f"/api/image_studio/job/{submitted['id']}").status_code == 200
    )

    api.wipe(IMAGE_STUDIO_PRODUCT_ID)
    ctx.note(api.vram_used_gb())

    temp_gone = not temp_dir.exists()
    job_gone = (
        api.client.get(f"/api/image_studio/job/{submitted['id']}").status_code == 404
    )

    passed = had_uploads and had_results and job_visible_before and temp_gone and job_gone
    detail = (
        "an inpaint job's uploaded image+mask and its rendered result both existed "
        "pre-wipe; after leaving Image Studio the temp-uploads folder is gone and "
        "the job poll 404s"
        if passed else
        f"had_uploads={had_uploads} had_results={had_results} "
        f"job_visible_before={job_visible_before} temp_gone={temp_gone} "
        f"job_gone={job_gone}"
    )
    return CheckResult("P2-19", "Session wipe clears uploads/results", passed, detail)


def check_peak_vram_budget(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
    """P2-20 -- across every check above, the peak VRAM observed never
    exceeded the 16GB production budget."""
    peak = ctx.peak_vram_gb
    passed = peak <= VRAM_BUDGET_GB
    detail = (
        f"peak observed across the run: {peak:.2f}GB over {ctx.vram_samples} "
        f"sample(s) (budget {VRAM_BUDGET_GB:.0f}GB)"
    )
    return CheckResult(
        "P2-20", "Peak VRAM stayed within the 16GB budget", passed, detail,
        hardware_note="the sandbox meter is an ESTIMATE, not a pynvml reading; real "
        "peak VRAM < 16GB across the whole Phase-2 run (nvidia-smi -l 1) is DV-126.",
    )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def _make_mode_check(check_id: str, spec: ModeSpec) -> Callable[[Api, Context, _LogCapture], CheckResult]:
    def _check(api: Api, ctx: Context, log: _LogCapture) -> CheckResult:
        result = _run_mode_check(check_id, spec, api, ctx, log)
        # Leave the product between modes so the NEXT mode's acquire() always
        # starts from a clean slate (mirrors an operator navigating between
        # mode panes) -- the safe, always-correct way to guarantee the meter
        # never stacks two modes' bases regardless of which acquire() path
        # (the defensive _acquire_edit_models vs. a plain acquire()) a given
        # mode happens to use internally.
        api.wipe(IMAGE_STUDIO_PRODUCT_ID)
        return result

    _check.__name__ = f"check_mode_{spec.id}"
    return _check


def _build_checks() -> List[Callable[[Api, Context, _LogCapture], CheckResult]]:
    mode_specs = _mode_specs()
    assert len(mode_specs) == 13, (
        f"expected 13 data-driven modes (T2I, img2img, reference, inpaint, "
        f"outpaint, bg removal, bg replace, upscale, face restore, sketch, "
        f"style, try-on, face swap); got {len(mode_specs)}"
    )
    mode_checks = [
        _make_mode_check(f"P2-{index:02d}", spec)
        for index, spec in enumerate(mode_specs, start=3)
    ]
    return (
        [check_offline_environment, check_page_open_loads_nothing]
        + mode_checks
        + [
            check_subject_infer,
            check_switch_to_text_hub_unloads_image_models,
            check_release_vram_returns_to_baseline,
            check_session_wipe_clears_uploads_and_results,
            check_peak_vram_budget,
        ]
    )


def _run_one(
    check: Callable[[Api, Context, _LogCapture], CheckResult],
    api: Api, ctx: Context, log: _LogCapture,
) -> CheckResult:
    try:
        return check(api, ctx, log)
    except Exception as exc:  # noqa: BLE001 -- a crashed check is a FAIL, not a stop
        name = check.__name__.replace("check_", "").replace("_", " ")
        return CheckResult("P2-??", name, False, f"check raised {type(exc).__name__}: {exc}")


def run_checks(api: Api, ctx: Context, log: _LogCapture) -> List[CheckResult]:
    model_manager.get_manager().release_all()
    session.get_store().wipe_all()
    ctx.baseline_vram_gb = api.vram_used_gb()
    ctx.note(ctx.baseline_vram_gb)
    return [_run_one(check, api, ctx, log) for check in _build_checks()]


def _render_vram_table(ctx: Context) -> str:
    header = (
        f"  {'Mode':<48} {'Base / format':<24} {'Model key(s)':<28} {'Est. VRAM':>10}"
    )
    lines = [header, "  " + "-" * (len(header) - 2)]
    for row in ctx.vram_table:
        keys = ",".join(row.model_keys) or "-"
        lines.append(
            f"  {row.mode:<48} {row.base:<24} {keys:<28} {row.est_vram_gb:>7.2f}GB"
        )
    return "\n".join(lines)


def print_report(results: List[CheckResult], ctx: Context) -> bool:
    print()
    print("=" * 76)
    print("  OFFLINE AI -- Phase 2 offline verification (scripts/verify_phase2.py)")
    print(f"  EXECUTION_MODE={config.EXECUTION_MODE}  comfy={config.component_mode('comfy')}  "
          f"vlm={config.component_mode('vlm')}  run={RUN.label()}  timeout={RUN.timeout_s:.0f}s")
    print("=" * 76)
    for r in results:
        mark = "SKIP" if r.skipped else ("PASS" if r.passed else "FAIL")
        print(f"  [{mark}] {r.check_id}  {r.name}")
        if r.detail:
            print(f"         {r.detail}")
        if r.passed and r.hardware_note and not RUN.real:
            print(f"         (real-hardware follow-up: {r.hardware_note})")
    passed = sum(1 for r in results if r.passed and not r.skipped)
    skipped = sum(1 for r in results if r.skipped)
    total = len(results)
    print("-" * 76)
    all_ok = passed + skipped == total
    verdict = "PASS" if all_ok else "FAIL"
    print(f"  PHASE 2 OFFLINE VERIFY: {verdict}  ({passed}/{total} checks passed"
          f"{f', {skipped} skipped' if skipped else ''})")
    print(f"  Peak VRAM observed: {ctx.peak_vram_gb:.2f}GB / {VRAM_BUDGET_GB:.0f}GB budget "
          f"({ctx.vram_samples} samples)")
    print()
    print("  Per-mode VRAM table (the Model Manager's estimate -- see docs/VERIFY_PHASE2.md")
    print("  for the committed table + the Phase-8 real-GB column):")
    print(_render_vram_table(ctx))
    print()
    if RUN.real:
        print(f"  NOTE: real mode ({', '.join(RUN.engines)}) -- the peak above is the card's")
        print("        meter read between jobs, not a sampled peak (scripts/bringup/measure.sh")
        print("        samples it); look at every saved picture (--out): a job can complete")
        print("        and still be wrong.")
    else:
        print("  NOTE: mock mode -- plumbing + fp8-vs-Q5_K_S SELECTION LOGIC verified.")
        print("        Re-run with ComfyUI real (OFFLINE_AI_COMPONENT_MODES=comfy=real,...)")
        print("        on the 16GB machine to confirm DV-124..DV-128 + DV-078..DV-123.")
    if not all_ok:
        print("  See the FAIL line(s) above.")
    print("=" * 76)
    return all_ok


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    verify_common.add_arguments(parser, mock_timeout_s=JOB_TIMEOUT_S)
    parser.add_argument("--face-source", type=Path, default=None, metavar="P",
                        help="P2-15: the face to swap from (a synthetic photo)")
    parser.add_argument("--face-target", type=Path, default=None, metavar="P",
                        help="P2-15: the photo to swap it onto (a synthetic photo)")
    parser.add_argument("--lora-id", default=None,
                        help="P2-16 with ComfyUI real: the store LoRA to render through "
                        "(default: the first one listed)")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    global RUN
    args = parse_args(argv)
    RUN = verify_common.run_mode(
        args, engines=ENGINES, mock_timeout_s=JOB_TIMEOUT_S,
        inputs={"face_source": args.face_source, "face_target": args.face_target},
    )
    if args.lora_id:
        RUN.inputs["lora_id"] = args.lora_id
    verify_common.raise_comfy_execution_timeout(config, RUN.timeout_s)
    # Force the fast, deterministic sandbox mocks ONLY when the relevant
    # component isn't real (leaves a real per-component override untouched).
    if config.component_mode("vlm") != "real":
        from backend import vlm

        vlm._client = vlm.MockVLMClient(token_delay_s=0)  # noqa: SLF001
    # The no-GPU meter (the Model Manager's estimate) only when every engine
    # here is a mock; with one real, the meter reads the card (KI-148).
    if not RUN.real:
        resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # noqa: SLF001

    from backend.main import app  # imported late, after the mode patches above

    model_manager.get_manager().release_all()
    session.get_store().wipe_all()

    print(f"[verify_phase2] booting the app in-process (TestClient) -- "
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
