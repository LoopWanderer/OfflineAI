"""What the per-phase verify scripts share to run against the real engines (KI-148).

`verify_phase2.py`, `verify_phase3.py`, `verify_phase5.py`, `verify_phase6.py` and
`verify_phase7.py` were written for mock mode and could not pass in real mode:
every job had 30-60 s, several checks wanted the VRAM meter to read exactly 0.0,
and a few leaned on levers only the mocks have. This module holds the parts they
share:

* `engines_real()` -- which of a script's engines run for real, read from
  `OFFLINE_AI_EXECUTION_MODE` / `OFFLINE_AI_COMPONENT_MODES` the way
  `backend/config.py` resolves them. It needs no backend import, because the
  scripts decide some redirects before `backend.config` is first imported.
* `add_arguments()` / `RunMode` -- `--timeout S` (each job's limit; it also raises
  ComfyUI's per-prompt limit, `COMFY_EXECUTION_TIMEOUT_S`, as the smoke scripts
  do) and `--out DIR` (every job's pictures, saved to look at: a job that
  completes can still be wrong).
* `vram_idle()`, `vram_loaded()`, `wait_vram_idle()` -- the VRAM checks against
  the run's starting reading. In mock mode the meter is the Model Manager's
  estimate, so "nothing loaded" is exactly 0.0, as before. In real mode the meter
  reads the card through NVML, as nvidia-smi does (with an older driver the memory
  the driver reserves counts too, KI-184) and, once ComfyUI has started, it sees
  the CUDA context of the ComfyUI it keeps warm after `/free`. So in
  real mode "nothing loaded" is the starting reading plus `IDLE_SLACK_GB`.

The scripts read the meter for real whenever one of their engines is real (not
only with `OFFLINE_AI_EXECUTION_MODE=real`), so a per-component run such as
`OFFLINE_AI_COMPONENT_MODES=comfy=real,structure=real,vlm=real` measures the card.
"""

from __future__ import annotations

import argparse
import base64
import mimetypes
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional

# Each job's limit in a real-mode run when --timeout isn't given: the smoke
# scripts' default (KI-090: a cold FLUX load can pass 900 s).
REAL_DEFAULT_TIMEOUT_S = 1800.0
# How far above the run's starting reading the card may read and still count as
# holding no model, in real mode. Measured on machine 3 (2026-12-15, the real
# `verify_phase2.py`, `verify_phase3.py` and `verify_phase7.py` runs, when the meter
# still counted the driver's own 0.42 GB, KI-184): 0.42 GB before anything started
# and 0.59-0.84 GB with ComfyUI kept warm after `/free`.
# The models `vram_loaded()` looks for are several GB.
IDLE_SLACK_GB = 1.0
# How long to wait, in real mode, for the card to drop after an unload: ComfyUI
# and llama-server free their memory a moment after the Model Manager records
# the unload (KI-157).
SETTLE_S = 30.0


def engines_real(names: Iterable[str], environ: Optional[Mapping[str, str]] = None) -> List[str]:
    """The names in `names` that run for real: `OFFLINE_AI_EXECUTION_MODE`
    (default mock) unless `OFFLINE_AI_COMPONENT_MODES` names the component.
    Malformed entries are left to `backend.config`, which refuses them."""
    env = os.environ if environ is None else environ
    default = (env.get("OFFLINE_AI_EXECUTION_MODE") or "mock").strip()
    overrides: Dict[str, str] = {}
    for item in (env.get("OFFLINE_AI_COMPONENT_MODES") or "").split(","):
        name, sep, mode = (part.strip() for part in item.partition("="))
        if sep and name:
            overrides[name] = mode
    return [name for name in names if overrides.get(name, default) == "real"]


@dataclass
class RunMode:
    """What a run decided: real or mock, each job's limit, where pictures go,
    and the input files given for the real-mode checks."""

    real: bool = False
    engines: List[str] = field(default_factory=list)
    timeout_s: float = 60.0
    out: Optional[Path] = None
    inputs: Dict[str, Path] = field(default_factory=dict)
    saved: int = 0

    def label(self) -> str:
        if not self.real:
            return "mock"
        return "real (" + ", ".join(self.engines) + ")"


def add_arguments(parser: argparse.ArgumentParser, *, mock_timeout_s: float) -> None:
    parser.add_argument(
        "--timeout", type=float, default=None, metavar="S",
        help=f"seconds to wait for each job (default {mock_timeout_s:.0f} in mock mode, "
        f"{REAL_DEFAULT_TIMEOUT_S:.0f} when an engine is real); also raises ComfyUI's "
        "per-prompt limit (COMFY_EXECUTION_TIMEOUT_S) to match, in this process only")
    parser.add_argument(
        "--out", type=Path, default=None, metavar="DIR",
        help="save every job's pictures there, to look at")


def run_mode(args: argparse.Namespace, *, engines: Iterable[str], mock_timeout_s: float,
             inputs: Optional[Dict[str, Optional[Path]]] = None,
             environ: Optional[Mapping[str, str]] = None) -> RunMode:
    real = engines_real(engines, environ)
    timeout = args.timeout
    if timeout is None:
        timeout = REAL_DEFAULT_TIMEOUT_S if real else mock_timeout_s
    given = {key: path for key, path in (inputs or {}).items() if path is not None}
    for key, path in given.items():
        if not Path(path).is_file():
            raise SystemExit(f"--{key.replace('_', '-')}: no such file: {path}")
    return RunMode(real=bool(real), engines=real, timeout_s=float(timeout),
                   out=args.out, inputs=given)


def raise_comfy_execution_timeout(config_module, timeout_s: float) -> float:
    """Raise `COMFY_EXECUTION_TIMEOUT_S` to `timeout_s` for this process, never
    lower it, and return the value in force (as the smoke scripts do)."""
    if timeout_s > config_module.COMFY_EXECUTION_TIMEOUT_S:
        config_module.COMFY_EXECUTION_TIMEOUT_S = timeout_s
    return config_module.COMFY_EXECUTION_TIMEOUT_S


def vram_idle(used_gb: float, baseline_gb: Optional[float], *, real: bool,
              mock_slack_gb: float = 0.0) -> bool:
    """True when the meter shows no model resident: at most the baseline, plus
    `IDLE_SLACK_GB` in real mode (or `mock_slack_gb` in mock mode)."""
    slack = IDLE_SLACK_GB if real else mock_slack_gb
    return used_gb <= (baseline_gb or 0.0) + slack + 1e-9


def vram_loaded(used_gb: float, baseline_gb: Optional[float], *, real: bool) -> bool:
    """True when the meter shows a model resident (the opposite of `vram_idle`)."""
    return not vram_idle(used_gb, baseline_gb, real=real)


def wait_vram_idle(read: Callable[[], float], baseline_gb: Optional[float], *, real: bool,
                   timeout_s: float = SETTLE_S, poll_s: float = 0.5,
                   note: Optional[Callable[[float], None]] = None,
                   sleep: Callable[[float], None] = time.sleep,
                   clock: Callable[[], float] = time.monotonic) -> float:
    """Read the meter; in real mode keep reading until it is idle (see
    `vram_idle`) or `timeout_s` passes. Returns the last reading. Every reading
    goes to `note` (the scripts' peak tracker)."""
    deadline = clock() + timeout_s
    while True:
        used = read()
        if note is not None:
            note(used)
        if not real or vram_idle(used, baseline_gb, real=True) or clock() >= deadline:
            return used
        sleep(poll_s)


def file_data_url(path: Path, default_mime: str = "image/png") -> str:
    """A file as a base64 data URL, its type from its extension (a picture,
    a clip or a recording)."""
    mime = mimetypes.guess_type(str(path))[0] or default_mime
    return f"data:{mime};base64," + base64.b64encode(Path(path).read_bytes()).decode("ascii")


def audio_data_url(path: Path) -> str:
    return file_data_url(path, default_mime="audio/wav")


_DATA_URL_RE = re.compile(r"^data:([\w.+-]+)/([\w.+-]+);base64,")


def save_job_images(run: RunMode, label: str, job: dict) -> List[Path]:
    """With `--out`, write each picture or clip a job returned (its `images`,
    or Video Studio's `clips`) there, named `<nn>_<label>[_<i>].<ext>`.
    Returns the paths written."""
    if run.out is None:
        return []
    run.out.mkdir(parents=True, exist_ok=True)
    run.saved += 1
    stem = f"{run.saved:02d}_" + (re.sub(r"[^A-Za-z0-9.-]+", "_", label).strip("_") or "job")
    written: List[Path] = []
    for index, image in enumerate((job.get("images") or []) + (job.get("clips") or [])):
        url = image.get("data_url", "") if isinstance(image, dict) else str(image)
        match = _DATA_URL_RE.match(url)
        if not match:
            continue
        ext = {"jpeg": "jpg", "quicktime": "mov"}.get(match.group(2), match.group(2))
        path = run.out / (f"{stem}.{ext}" if index == 0 else f"{stem}_{index}.{ext}")
        path.write_bytes(base64.b64decode(url[match.end():]))
        written.append(path)
    return written
