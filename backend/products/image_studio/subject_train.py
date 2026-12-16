"""subject_train.py -- the Custom-Subject (person/object) LoRA trainer (Task 2.7).

`01_PROJECT_DESIGN.md` §4.2 "Custom Subject", §4.2b row "Custom Subject --
training" (Flux.1-dev **fp8** required -- GGUF cannot train; FluxGym; VLM
captioning), §4.4's journey (upload -> auto-caption -> review -> train ->
download the LoRA), and `02_DEVELOPMENT_PLAN.md`'s "LoRA training" research
note + "Flux LoRA training (GGUF can't train)" risk row.

What this module owns:

1. **Dataset build** -- the FluxGym/kohya layout: one folder holding the
   training images plus a same-stem `.txt` caption per image (the captions
   arrive here ALREADY reviewed/edited by the user -- the mandatory step),
   and a `dataset.toml` with `keep_tokens = 1` + shuffle off so the unique
   trigger token always survives as the first caption token.
2. **The training command** -- we do NOT drive FluxGym's Gradio UI. FluxGym
   is a wrapper that generates an `accelerate launch sd-scripts/
   flux_train_network.py ...` invocation; `build_train_command()` generates
   the SAME invocation for its low-VRAM **16GB profile** (adafactor with
   relative_step off, `--fp8_base`, gradient checkpointing, bf16 mixed
   precision, text-encoder + latent caching to disk) against the **fp8
   safetensors base**, and launches it headless as a subprocess using
   FluxGym's own venv. Person/Object preset choices (epochs/rank/lr for
   10-30 images) live in `config.IMAGE_STUDIO_TRAIN_PRESETS` with the
   rationale documented there and in `docs/FLUXGYM_SETUP.md`.
3. **Progress parsing** -- kohya's stdout (`epoch N/M` lines and tqdm
   `steps: P%|...| cur/total [.., avr_loss=X]` bars) is parsed line-by-line
   into the pollable job: progress fraction, epoch/step counters, the live
   loss, and a bounded `loss_history` the frontend draws as a curve.
4. **The exclusive-GPU lock** -- training acquires MODEL_TABLE's
   `lora_train` row via `ModelManager.acquire(..., exclusive=True)` under
   its own product id, so NOTHING else can load for the hours a run takes
   (`model_manager.ExclusiveGpuLockError` for everyone else, surfaced as a
   readable 503). The registered in-process unloader aborts the trainer,
   which makes **Release VRAM a real abort switch** (KI-042: the trainer
   runs in a process group of its own and the whole group is stopped, since
   `accelerate launch` starts the real trainer as a child that holds the GPU;
   app stop stops a run the same way); the run is deliberately
   NOT under the idle policy, so the ~5-min service sweep can never kill an
   overnight job.
5. **The shared LoRA store** -- on success the newest `.safetensors` moves
   into `config.IMAGE_STUDIO_LORAS_DIR` with a JSON sidecar (trigger word,
   kind, preset, final loss); `list_loras()` / `lora_path()` feed the Infer
   picker (Task 2.8) and the download endpoint. The dataset folder (the
   user's photos) is securely DELETED when the run reaches a terminal state
   -- privacy -- and, at app start, any a crash left behind (KI-042); the
   generated config + full trainer log stay in the run folder for Phase-8
   debugging.

Sandbox seam (`dev_phases/01_SANDBOX_WORKFLOW.md` §5 "Training tasks"): the
engine touchpoint is the subprocess command. `component_mode("fluxgym")`
picks it: **real** -> the FluxGym/kohya invocation above (first executed in
Phase 8); **mock** -> `scripts/mock_fluxgym.py` run with THIS interpreter --
a real subprocess emitting FluxGym/kohya-shaped log lines and writing a
valid minimal .safetensors -- so launch, parsing, cancellation, the
exclusive lock, and store plumbing run for real here. Jobs live in a
module-level registry AS WELL AS the ephemeral session store, so a session
wipe (leaving the page) never orphans an overnight run: the poll endpoint
falls back to this registry, and the run itself keeps going.

OS-agnostic: pathlib everywhere, `Popen` text mode with explicit utf-8, no
shell=True, TOML paths written with forward slashes (valid on Windows too).
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

from backend import config, job_context, model_manager, session
from backend.products.image_studio import jobs

log = logging.getLogger("offline_ai.image_studio.subject_train")


class TrainingError(RuntimeError):
    """A trainer-orchestration failure (missing FluxGym files in real mode,
    no output produced, ...) -- surfaced on the job / as a readable HTTP error."""


class TrainingBusyError(TrainingError):
    """A second training run was requested while one is active. One run at a
    time -- it holds the whole GPU (surfaced by the service as 409)."""


class UnknownLoraError(KeyError):
    """A LoRA id that does not resolve to a file inside the shared store."""


# Extensions kohya accepts; the service decodes uploads with Pillow first, so
# by the time bytes reach the dataset builder the mime is one of these.
_EXT_FOR_MIME: Dict[str, str] = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "image/bmp": ".bmp",
}

_SLUG_SAFE = re.compile(r"[^a-z0-9]+")
_LORA_ID_SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def slugify(name: str) -> str:
    """A filesystem/ComfyUI-safe stem from the subject's display name."""
    slug = _SLUG_SAFE.sub("-", (name or "").strip().lower()).strip("-")[:24]
    return slug or "subject"


def resolve_preset(kind: str) -> Dict[str, Any]:
    """The Person/Object training preset (config section 15f documents the
    epoch/rank/lr choices for 10-30 images)."""
    presets = config.IMAGE_STUDIO_TRAIN_PRESETS
    return dict(presets.get(kind, presets["person"]))


# ---------------------------------------------------------------------------
# Dataset build (images + reviewed captions + dataset.toml)
# ---------------------------------------------------------------------------


def build_dataset(
    dataset_dir: Path, images: List[Tuple[bytes, str]], captions: List[str]
) -> int:
    """Write the FluxGym/kohya dataset folder: `img_NNN.<ext>` plus the
    same-stem `.txt` caption (the USER-REVIEWED caption -- the mandatory
    review step happened before this call). Returns the image count."""
    if len(images) != len(captions):
        raise TrainingError(
            f"images ({len(images)}) and captions ({len(captions)}) must pair up 1:1"
        )
    dataset_dir.mkdir(parents=True, exist_ok=True)
    for index, ((data, mime), caption) in enumerate(zip(images, captions)):
        ext = _EXT_FOR_MIME.get(mime, ".png")
        stem = f"img_{index:03d}"
        (dataset_dir / f"{stem}{ext}").write_bytes(data)
        (dataset_dir / f"{stem}.txt").write_text(caption.strip() + "\n", encoding="utf-8")
    return len(images)


def _toml_string(value: str) -> str:
    """`value` as a quoted TOML string (KI-046): a quote, a backslash or a line
    break in it must not end the string. JSON's escapes are all valid TOML;
    TOML also wants DEL escaped, which JSON leaves as it is."""
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")


def write_dataset_toml(
    run_dir: Path, dataset_dir: Path, preset: Dict[str, Any], trigger_word: str
) -> Path:
    """The kohya `--dataset_config` file, FluxGym-shaped: shuffle OFF and
    `keep_tokens = 1` so the trigger token (always the first caption token)
    is never shuffled away; `class_tokens` is the fallback caption for any
    image whose .txt were missing (ours never are). Paths are written with
    forward slashes -- valid TOML on Windows, no backslash-escape pitfalls."""
    toml_text = (
        "[general]\n"
        "shuffle_caption = false\n"
        "caption_extension = \".txt\"\n"
        "keep_tokens = 1\n"
        "\n"
        "[[datasets]]\n"
        f"resolution = {int(preset['resolution'])}\n"
        "batch_size = 1\n"
        "keep_tokens = 1\n"
        "\n"
        "  [[datasets.subsets]]\n"
        f"  image_dir = {_toml_string(dataset_dir.resolve().as_posix())}\n"
        f"  class_tokens = {_toml_string(trigger_word)}\n"
        f"  num_repeats = {int(preset['num_repeats'])}\n"
    )
    path = run_dir / "dataset.toml"
    path.write_text(toml_text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# The training command (real FluxGym/kohya 16GB profile vs the sandbox mock)
# ---------------------------------------------------------------------------


def build_train_command(run_dir: Path, preset: Dict[str, Any], output_name: str) -> List[str]:
    """The REAL invocation -- exactly what FluxGym's UI generates for its
    **16GB low-VRAM profile**, run headless with FluxGym's own venv:

      * base = the **fp8 safetensors** file (GGUF cannot train -- the risk
        row this task exists for); clip_l + t5xxl + ae alongside;
      * `--fp8_base` (load the transformer fp8 -- the 16GB enabler),
        adafactor with relative_step/scale_parameter/warmup_init off +
        `constant_with_warmup` + `--max_grad_norm 0.0` (FluxGym's 16G
        optimizer block), `--gradient_checkpointing`, bf16 mixed precision;
      * latents + text-encoder outputs cached TO DISK (the T5 pass runs
        once up front, then T5 never occupies VRAM during stepping --
        the design's "T5 offloaded" for training);
      * `--timestep_sampling shift --discrete_flow_shift 3.1582
        --model_prediction_type raw --guidance_scale 1.0` (Flux-dev flow
        matching, FluxGym defaults).

    Blind-authored (01_SANDBOX_WORKFLOW.md §5) -- reconciled against the
    pinned FluxGym/sd-scripts checkout in Phase 8 (DV row). The 12GB rescue
    profile (`--split_mode --network_args train_blocks=single`) is
    documented in docs/FLUXGYM_SETUP.md as the fallback if 16GB still OOMs.
    """
    epochs = int(preset["max_train_epochs"])
    save_every = int(config.IMAGE_STUDIO_TRAIN_SAVE_EVERY_N_EPOCHS) or epochs
    return [
        str(config.FLUXGYM_PYTHON_EXE),
        "-m", "accelerate.commands.launch",
        "--mixed_precision", "bf16",
        "--num_cpu_threads_per_process", "1",
        str(config.FLUXGYM_SDSCRIPTS_DIR / "flux_train_network.py"),
        "--pretrained_model_name_or_path", str(config.FLUXGYM_BASE_MODEL),
        "--clip_l", str(config.FLUXGYM_CLIP_L),
        "--t5xxl", str(config.FLUXGYM_T5XXL),
        "--ae", str(config.FLUXGYM_VAE),
        "--cache_latents_to_disk",
        "--save_model_as", "safetensors",
        "--sdpa",
        "--persistent_data_loader_workers",
        "--max_data_loader_n_workers", "2",
        "--seed", str(config.IMAGE_STUDIO_TRAIN_SEED),
        "--gradient_checkpointing",
        "--mixed_precision", "bf16",
        "--save_precision", "bf16",
        "--network_module", "networks.lora_flux",
        "--network_dim", str(int(preset["network_dim"])),
        "--optimizer_type", "adafactor",
        "--optimizer_args", "relative_step=False", "scale_parameter=False", "warmup_init=False",
        "--lr_scheduler", "constant_with_warmup",
        "--max_grad_norm", "0.0",
        "--learning_rate", str(preset["learning_rate"]),
        "--cache_text_encoder_outputs",
        "--cache_text_encoder_outputs_to_disk",
        "--fp8_base",
        "--max_train_epochs", str(epochs),
        "--save_every_n_epochs", str(save_every),
        "--dataset_config", str(run_dir / "dataset.toml"),
        "--output_dir", str(run_dir / "outputs"),
        "--output_name", output_name,
        "--timestep_sampling", "shift",
        "--discrete_flow_shift", "3.1582",
        "--model_prediction_type", "raw",
        "--guidance_scale", "1.0",
        "--loss_type", "l2",
    ]


def build_mock_command(run_dir: Path, preset: Dict[str, Any], output_name: str) -> List[str]:
    """The sandbox invocation: `scripts/mock_fluxgym.py` with THIS
    interpreter -- a real subprocess whose output shape matches kohya's, so
    the launch/parse/cancel/collect machinery is the true code path."""
    return [
        sys.executable,
        str(config.FLUXGYM_MOCK_SCRIPT),
        "--output", str(run_dir / "outputs" / f"{output_name}.safetensors"),
        "--output-name", output_name,
        "--epochs", str(int(preset["max_train_epochs"])),
        "--steps-per-epoch", str(config.FLUXGYM_MOCK_STEPS_PER_EPOCH),
        "--network-dim", str(int(preset["network_dim"])),
        "--step-delay", str(config.FLUXGYM_MOCK_STEP_DELAY_S),
    ]


def build_command(run_dir: Path, preset: Dict[str, Any], output_name: str) -> List[str]:
    if config.component_mode("fluxgym") == "real":
        return build_train_command(run_dir, preset, output_name)
    return build_mock_command(run_dir, preset, output_name)


# ---------------------------------------------------------------------------
# kohya stdout parsing (pure functions -- unit-tested directly)
# ---------------------------------------------------------------------------

# tqdm step bar:  steps:  12%|#2        | 60/512 [01:23<10:32, 1.40s/it, avr_loss=0.312]
_STEPS_RE = re.compile(r"steps:\s*\d+%\|.*?\|\s*(\d+)/(\d+)")
_LOSS_RE = re.compile(r"avr_loss=([0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)")
# kohya epoch marker:  epoch 3/16
_EPOCH_RE = re.compile(r"\bepoch\s+(\d+)/(\d+)\b")

# Setup-phase markers -> the human phase label shown while nothing steps yet.
_PHASE_MARKERS: Tuple[Tuple[str, str], ...] = (
    ("caching latents", "Caching latents…"),
    ("cache text encoder", "Caching text-encoder outputs…"),
    ("caching text encoder", "Caching text-encoder outputs…"),
    ("prepare optimizer", "Preparing optimizer…"),
    ("running training", "Training…"),
    ("saving checkpoint", "Saving the LoRA…"),
)


def parse_progress_line(line: str) -> Dict[str, Any]:
    """Parse one trainer stdout line into progress facts. Returns any of:
    `step`/`total_steps` (+ optional `loss`), `epoch`/`epochs`, or `phase` --
    empty dict for a line carrying none. Pure (no state), so the exact
    regexes the real kohya output must satisfy are pinned by unit tests."""
    facts: Dict[str, Any] = {}
    steps = _STEPS_RE.search(line)
    if steps:
        facts["step"] = int(steps.group(1))
        facts["total_steps"] = int(steps.group(2))
        loss = _LOSS_RE.search(line)
        if loss:
            facts["loss"] = float(loss.group(1))
        return facts
    epoch = _EPOCH_RE.search(line)
    if epoch:
        facts["epoch"] = int(epoch.group(1))
        facts["epochs"] = int(epoch.group(2))
        return facts
    lowered = line.lower()
    for marker, label in _PHASE_MARKERS:
        if marker in lowered:
            facts["phase"] = label
            break
    return facts


def append_loss(history: List[List[float]], step: int, loss: float) -> List[List[float]]:
    """Append one [step, loss] sample, thinning (every 2nd point dropped)
    past `IMAGE_STUDIO_TRAIN_LOSS_POINTS` so an overnight run's poll payload
    stays bounded while the curve keeps its shape."""
    history.append([float(step), float(loss)])
    cap = max(16, int(config.IMAGE_STUDIO_TRAIN_LOSS_POINTS))
    if len(history) > cap:
        del history[::2]
    return history


# ---------------------------------------------------------------------------
# The shared LoRA store
# ---------------------------------------------------------------------------


def loras_dir() -> Path:
    return Path(config.IMAGE_STUDIO_LORAS_DIR)


def lora_path(lora_id: str) -> Path:
    """Resolve a LoRA id to its file STRICTLY inside the store (no traversal:
    the id must be a plain basename stem and the resolved path must stay
    under the store). Raises `UnknownLoraError` otherwise."""
    if not lora_id or not _LORA_ID_SAFE.match(lora_id) or ".." in lora_id:
        raise UnknownLoraError(f"invalid LoRA id {lora_id!r}")
    # The id pattern allows no separators, so the path is always a direct child
    # of the store. The file itself may be a symlink (scripts/model_store.py
    # keeps big downloads on another disk), so the check does not resolve it.
    store = loras_dir().resolve()
    path = store / f"{lora_id}.safetensors"
    if not path.is_file():
        raise UnknownLoraError(f"no LoRA named {lora_id!r} in the store")
    return path


def lora_sidecar(lora_id: str) -> Dict[str, Any]:
    """The JSON sidecar for a stored LoRA ({} when absent -- e.g. a file the
    user dropped in manually via the dev-machine import path)."""
    sidecar = loras_dir() / f"{lora_id}.json"
    if not sidecar.is_file():
        return {}
    try:
        return json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        log.warning("unreadable LoRA sidecar %s (ignored)", sidecar.name)
        return {}


def list_loras() -> List[Dict[str, Any]]:
    """Every `.safetensors` in the shared store (newest first) with its
    sidecar metadata folded in -- the Infer picker's data (Task 2.8) and the
    download listing. Files without a sidecar (manual imports from the
    dev-machine path, docs/FLUXGYM_SETUP.md) list fine with defaults."""
    store = loras_dir()
    if not store.is_dir():
        return []
    stats = []
    for path in store.glob("*.safetensors"):
        try:
            stats.append((path, path.stat()))
        except OSError:
            # A symlink whose target is gone (a model store on a wiped disk).
            log.warning("LoRA store: %s points to a missing file (skipped)", path.name)
    entries: List[Dict[str, Any]] = []
    for path, st in sorted(stats, key=lambda item: item[1].st_mtime, reverse=True):
        lora_id = path.stem
        if not _LORA_ID_SAFE.match(lora_id):
            continue
        meta = lora_sidecar(lora_id)
        entries.append(
            {
                "id": lora_id,
                "label": meta.get("label") or lora_id,
                "trigger_word": meta.get("trigger_word"),
                "kind": meta.get("kind"),
                "filename": path.name,
                "size_bytes": st.st_size,
            }
        )
    return entries


def _publish_lora(src: Path, lora_id: str, sidecar: Dict[str, Any]) -> Path:
    """Move a finished .safetensors into the shared store + write its JSON
    sidecar. Returns the stored path."""
    store = loras_dir()
    store.mkdir(parents=True, exist_ok=True)
    target = store / f"{lora_id}.safetensors"
    shutil.move(str(src), str(target))
    (store / f"{lora_id}.json").write_text(
        json.dumps(sidecar, indent=2), encoding="utf-8"
    )
    return target


# ---------------------------------------------------------------------------
# The run registry (survives session wipes; feeds cancel/status/poll-fallback)
# ---------------------------------------------------------------------------


@dataclass
class TrainingRun:
    """One training run's live state: the pollable job plus everything the
    worker/cancel/unloader need. Lives in the module registry, NOT (only) the
    ephemeral session -- leaving the page must not orphan an overnight run."""

    job: jobs.ImageJob
    kind: str
    name: str
    trigger_word: str
    images: List[Tuple[bytes, str]]
    captions: List[str]
    preset: Dict[str, Any]
    lora_id: str
    run_dir: Path
    proc: Optional[subprocess.Popen] = None
    cancel_requested: threading.Event = field(default_factory=threading.Event)
    log_tail: Deque[str] = field(default_factory=lambda: deque(maxlen=60))


_runs: "OrderedDict[str, TrainingRun]" = OrderedDict()
_runs_lock = threading.Lock()
_MAX_REMEMBERED_RUNS = 5


def create_run(
    job: jobs.ImageJob,
    *,
    kind: str,
    name: str,
    trigger_word: str,
    images: List[Tuple[bytes, str]],
    captions: List[str],
) -> TrainingRun:
    """Register a new run (atomically enforcing one-at-a-time -- a second
    concurrent request gets `TrainingBusyError` before anything is acquired
    or written). The heavy work happens later in `run_training`."""
    preset = resolve_preset(kind)
    lora_id = f"{slugify(name)}-{job.id.split('-')[-1][:6]}"
    run = TrainingRun(
        job=job,
        kind=kind,
        name=name,
        trigger_word=trigger_word,
        images=images,
        captions=captions,
        preset=preset,
        lora_id=lora_id,
        run_dir=Path(config.IMAGE_STUDIO_TRAIN_RUNS_DIR) / job.id,
    )
    with _runs_lock:
        active = next((r for r in _runs.values() if not r.job.is_terminal), None)
        if active is not None:
            raise TrainingBusyError(
                f"a training run ({active.job.id}, '{active.name}') is already "
                f"in progress -- it holds the whole GPU; wait for it to finish "
                f"or cancel it first"
            )
        _runs[job.id] = run
        while len(_runs) > _MAX_REMEMBERED_RUNS:
            oldest = next(iter(_runs))
            if oldest == job.id:
                break
            del _runs[oldest]
    return run


def get_training_job(job_id: str) -> Optional[jobs.ImageJob]:
    """Registry lookup for the shared poll's fallback: training jobs stay
    pollable even after a session wipe dropped them from the session store."""
    with _runs_lock:
        run = _runs.get(job_id)
        return run.job if run else None


def current_run() -> Optional[TrainingRun]:
    """The active run if any, else the most recent remembered one (feeds
    `GET /subject/train/status` so a reopened page can re-attach)."""
    with _runs_lock:
        runs = list(_runs.values())
    for run in runs:
        if not run.job.is_terminal:
            return run
    return runs[-1] if runs else None


def is_training_active() -> bool:
    run = current_run()
    return run is not None and not run.job.is_terminal


def cancel_training(job_id: Optional[str] = None, *, reason: str = "cancelled") -> bool:
    """Abort the active run (the Cancel button, and the Model-Manager
    unloader behind Release VRAM). Terminates the subprocess; the worker
    thread notices and finishes the bookkeeping. True iff a live run was
    signalled."""
    with _runs_lock:
        run = _runs.get(job_id) if job_id else None
        if run is None:
            run = next((r for r in _runs.values() if not r.job.is_terminal), None)
    if run is None or run.job.is_terminal:
        return False
    run.cancel_requested.set()
    proc = run.proc
    if proc is not None and proc.poll() is None:
        stop_trainer_tree(proc, job_id=run.job.id, reason=reason)
    return True


def stop_for_app_exit(*, timeout_s: float = 30.0) -> bool:
    """App stop (KI-042): stop a running training and wait for its worker
    to delete the dataset. Its trainer runs in a process group of its own,
    so it would otherwise outlive the app and keep the GPU. True iff a run
    was stopped."""
    run = current_run()
    if run is None or run.job.is_terminal:
        return False
    cancel_training(run.job.id, reason="app stop")
    if not jobs.join(run.job.id, timeout_s):
        log.warning("training %s: its worker did not finish within %.0f s of the app stop",
                    run.job.id, timeout_s)
    return True


def sweep_leftover_datasets() -> int:
    """App start (KI-042): securely delete the dataset folders (the user's
    photos) of runs that ended without their cleanup -- a crash, a power
    cut, a killed app. The config and log beside them stay. A running run's
    dataset is left alone. Returns how many folders it deleted."""
    root = Path(config.IMAGE_STUDIO_TRAIN_RUNS_DIR)
    if not root.is_dir():
        return 0
    with _runs_lock:
        live = {r.run_dir.resolve() for r in _runs.values() if not r.job.is_terminal}
    removed = 0
    for dataset in sorted(root.glob("*/dataset")):
        if dataset.is_symlink() or not dataset.is_dir() or dataset.parent.resolve() in live:
            continue
        session.secure_delete_tree(dataset)
        removed += 1
    if removed:
        log.info("training: deleted %d dataset folder(s) left by runs that never "
                 "finished their cleanup", removed)
    return removed


# ---------------------------------------------------------------------------
# The trainer's process tree (KI-042)
# ---------------------------------------------------------------------------
# `accelerate launch` starts the real trainer as a child process, and that
# child holds the GPU and the stdout pipe. Stopping only the launcher left it
# running: the GPU stayed busy and the job hung on the open pipe. So the
# trainer starts in a process group of its own (a new session on POSIX, a new
# process group on Windows), and stopping it stops the whole group.

_IS_WINDOWS = os.name == "nt"
_STOP_GRACE_S = 10.0  # as before: SIGTERM, then a kill after 10 s


def _trainer_env() -> Dict[str, str]:
    """The app's environment plus PYTHONUNBUFFERED=1 (KI-167). kohya announces
    each epoch with accelerate's print() on stdout, which Python block-buffers
    when stdout is a pipe, while the steps bar (tqdm, stderr) is unbuffered: the
    page would read "epoch 1/N" for most of a run. accelerate passes the
    variable on to the trainer it starts."""
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _popen_group_kwargs() -> Dict[str, Any]:
    if _IS_WINDOWS:
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)}
    return {"start_new_session": True}


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _signal_group(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass


def stop_trainer_tree(proc: subprocess.Popen, *, job_id: str, reason: str,
                      grace_s: float = _STOP_GRACE_S) -> None:
    """Stop the trainer and every process it started. POSIX: SIGTERM to
    its process group, SIGKILL to whatever is left after `grace_s`.
    Windows: `taskkill /T /F` on its process tree."""
    log.info("training %s: stopping the trainer and its child processes (%s)", job_id, reason)
    if _IS_WINDOWS:
        try:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           capture_output=True, timeout=30, check=False)
        except (OSError, subprocess.SubprocessError) as exc:
            log.warning("training %s: taskkill failed (%s) -- killing the launcher only",
                        job_id, exc)
            proc.kill()
        try:
            proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            proc.kill()
        return
    pgid = proc.pid  # start_new_session: the launcher leads its own group
    _signal_group(pgid, signal.SIGTERM)
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        proc.poll()  # reap the launcher, so a dead one doesn't keep the group alive
        if not _group_alive(pgid):
            return
        time.sleep(0.05)
    log.warning("training %s: the trainer ignored SIGTERM -- killing its process group", job_id)
    _signal_group(pgid, signal.SIGKILL)
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


# ---------------------------------------------------------------------------
# Model-Manager registration (the exclusive `lora_train` row's loader pair)
# ---------------------------------------------------------------------------


def _loader(spec) -> None:
    """Preflight for the `lora_train` row. Real mode: fail the acquire with a
    readable error listing every missing FluxGym piece BEFORE a job starts;
    mock mode: only the mock script must exist."""
    if config.component_mode("fluxgym") == "real":
        required = {
            "FluxGym python (FLUXGYM_PYTHON_EXE)": config.FLUXGYM_PYTHON_EXE,
            "sd-scripts flux_train_network.py": config.FLUXGYM_SDSCRIPTS_DIR / "flux_train_network.py",
            "fp8 base (FLUXGYM_BASE_MODEL)": config.FLUXGYM_BASE_MODEL,
            "clip_l (FLUXGYM_CLIP_L)": config.FLUXGYM_CLIP_L,
            "t5xxl (FLUXGYM_T5XXL)": config.FLUXGYM_T5XXL,
            "vae (FLUXGYM_VAE)": config.FLUXGYM_VAE,
        }
        missing = [label for label, path in required.items() if not Path(path).exists()]
        if missing:
            raise TrainingError(
                "FluxGym is not installed/complete -- missing: "
                + "; ".join(missing)
                + ". See docs/FLUXGYM_SETUP.md for the offline install steps."
            )
        log.info("lora_train loader: FluxGym preflight OK (%s)", config.FLUXGYM_DIR)
        return
    if not Path(config.FLUXGYM_MOCK_SCRIPT).is_file():
        raise TrainingError(f"mock trainer script missing: {config.FLUXGYM_MOCK_SCRIPT}")
    log.info("[mock fluxgym] lora_train loader: using %s", config.FLUXGYM_MOCK_SCRIPT)


def _unloader(spec) -> None:
    """Unloading `lora_train` (product switch is impossible under the
    exclusive lock, so in practice: Release VRAM, or the post-run cleanup)
    aborts any live trainer subprocess -- the panic button genuinely stops
    an overnight run and frees the GPU."""
    if cancel_training(reason="model manager unload / Release VRAM"):
        log.info("lora_train unloader: aborted the live training subprocess")


def register_with_manager(manager: model_manager.ModelManager) -> None:
    """Attach the loader/unloader pair for the `lora_train` row (idempotent).
    Called by the service before every training acquire."""
    manager.register_inprocess(config.IMAGE_STUDIO_TRAIN_KEY, _loader, _unloader)


# ---------------------------------------------------------------------------
# The training worker
# ---------------------------------------------------------------------------


def _consume_output(run: TrainingRun, proc: subprocess.Popen, log_file) -> None:
    """Line-by-line stdout reader: mirror to the run log, keep a tail for
    error surfacing, and fold parsed facts into the pollable job (progress
    fraction from steps, epoch/loss meta, the bounded loss curve)."""
    job = run.job
    loss_history: List[List[float]] = list(job.to_public()["meta"].get("loss_history", []))
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip("\r\n")
        if not line:
            continue
        log_file.write(line + "\n")
        run.log_tail.append(line)
        facts = parse_progress_line(line)
        if not facts:
            continue
        if "phase" in facts:
            job.update(phase=facts["phase"])
            continue
        if "epoch" in facts:
            job.update_meta(epoch=facts["epoch"], epochs=facts["epochs"])
            job.update(phase=f"Training — epoch {facts['epoch']}/{facts['epochs']}")
            continue
        step, total = facts["step"], facts["total_steps"]
        meta: Dict[str, Any] = {"step": step, "total_steps": total}
        if "loss" in facts:
            meta["loss"] = facts["loss"]
            append_loss(loss_history, step, facts["loss"])
            meta["loss_history"] = list(loss_history)
        job.update_meta(**meta)
        snapshot = job.to_public()["meta"]
        epoch_bit = (
            f"epoch {snapshot['epoch']}/{snapshot['epochs']}, "
            if "epoch" in snapshot else ""
        )
        loss_bit = f" — loss {meta['loss']:.3f}" if "loss" in meta else ""
        job.update(
            progress=step / total if total else None,
            phase=f"Training — {epoch_bit}step {step}/{total}{loss_bit}",
        )


def _tail_excerpt(run: TrainingRun, lines: int = 12) -> str:
    return "\n".join(list(run.log_tail)[-lines:])


def run_training(run: TrainingRun) -> None:
    """The worker body (executes on the job's background thread; the service
    acquired the exclusive `lora_train` row BEFORE starting it). Builds the
    dataset, launches the trainer subprocess, streams progress into the job,
    publishes the LoRA, and ALWAYS releases the exclusive lock + deletes the
    dataset (the user's photos) on the way out."""
    job = run.job
    manager = model_manager.get_manager()
    dataset_dir = run.run_dir / "dataset"
    outputs_dir = run.run_dir / "outputs"
    mode = config.component_mode("fluxgym")
    try:
        job.mark_running(phase="Preparing the training dataset…")
        run.run_dir.mkdir(parents=True, exist_ok=True)
        outputs_dir.mkdir(parents=True, exist_ok=True)
        count = build_dataset(dataset_dir, run.images, run.captions)
        write_dataset_toml(run.run_dir, dataset_dir, run.preset, run.trigger_word)
        command = build_command(run.run_dir, run.preset, run.lora_id)
        # The exact invocation, kept for Phase-8 debugging / manual re-runs.
        (run.run_dir / "train_command.txt").write_text(
            "\n".join(command) + "\n", encoding="utf-8"
        )
        log.info(
            "training %s: %d image(s), preset=%s (dim=%s lr=%s epochs=%s repeats=%s), "
            "mode=%s, run dir %s",
            job.id, count, run.kind, run.preset["network_dim"], run.preset["learning_rate"],
            run.preset["max_train_epochs"], run.preset["num_repeats"], mode, run.run_dir,
        )

        if run.cancel_requested.is_set():
            job.cancel(job_context.why_stopped())
            return

        job.update(phase="Launching the FluxGym trainer…" if mode == "real"
                   else "Launching the mock FluxGym trainer…")
        # Line-buffered, so train.log is current while the run goes on (KI-167).
        with (run.run_dir / "train.log").open("w", encoding="utf-8", buffering=1) as log_file:
            proc = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                cwd=str(run.run_dir),
                env=_trainer_env(),
                **_popen_group_kwargs(),  # KI-042: a group of its own
            )
            run.proc = proc
            if run.cancel_requested.is_set():  # cancelled during launch
                stop_trainer_tree(proc, job_id=job.id, reason="cancelled during launch")
            _consume_output(run, proc, log_file)
            returncode = proc.wait()

        if run.cancel_requested.is_set():
            job.cancel(job_context.why_stopped())
            log.info("training %s: cancelled (trainer exit code %s)", job.id, returncode)
            return
        if returncode != 0:
            job.fail(
                f"the trainer exited with code {returncode}. Last output:\n"
                f"{_tail_excerpt(run)}\n(full log: {run.run_dir / 'train.log'})"
            )
            return

        produced = sorted(outputs_dir.glob("*.safetensors"), key=lambda p: p.stat().st_mtime)
        if not produced:
            job.fail(
                f"the trainer finished but produced no .safetensors in "
                f"{outputs_dir} — see {run.run_dir / 'train.log'}"
            )
            return

        meta_snapshot = job.to_public()["meta"]
        final_loss = meta_snapshot.get("loss")
        stored = _publish_lora(
            produced[-1],
            run.lora_id,
            {
                "id": run.lora_id,
                "label": run.name,
                "trigger_word": run.trigger_word,
                "kind": run.kind,
                "preset": run.preset,
                "image_count": count,
                "final_loss": final_loss,
                "trained_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "trainer_mode": mode,
                "job_id": job.id,
            },
        )
        job.update_meta(
            lora_id=run.lora_id,
            lora_filename=stored.name,
            download_url=f"/api/image_studio/subject/lora/{run.lora_id}/download",
            final_loss=final_loss,
        )
        job.complete(
            [],
            phase=(
                f"Training complete — LoRA '{run.lora_id}' is in the shared store"
                + (f" (final loss {final_loss:.3f})" if isinstance(final_loss, float) else "")
            ),
        )
        log.info("training %s: published %s (%d bytes)", job.id, stored.name, stored.stat().st_size)
    except TrainingError as exc:
        job.fail(str(exc))
    finally:
        # Privacy: the uploaded photos never outlive the run -- overwritten,
        # then deleted (KI-042). The generated config + trainer log stay for
        # Phase-8 debugging.
        try:
            session.secure_delete_tree(dataset_dir)
        except Exception:  # noqa: BLE001 -- fall back to a plain delete
            log.exception("training %s: secure delete of the dataset failed", job.id)
            shutil.rmtree(dataset_dir, ignore_errors=True)
        run.images = []
        # Release the exclusive GPU lock (no-op if Release VRAM already did).
        try:
            manager.unload_product(config.IMAGE_STUDIO_TRAIN_PRODUCT_ID)
        except Exception:  # noqa: BLE001 -- releasing must never mask the run's outcome
            log.exception("training %s: releasing the exclusive lock failed", job.id)
