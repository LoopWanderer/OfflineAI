"""resource_monitor.py -- feeds the live VRAM/RAM meters.

Reports GPU VRAM via `pynvml` and system RAM via `psutil`, exposed by
`backend.main` as `GET /api/resources` ->
`{vram: {used_gb, total_gb}, ram: {used_gb, total_gb}}`.

Built in Task 0.3 (`dev_phases/PHASE_0_FOUNDATION.md`). See
`01_PROJECT_DESIGN.md` "Backend (in detail)" ("Feeds the meters --
resource_monitor.py reports live VRAM (via pynvml) and RAM.").

Sandbox note (`dev_phases/01_SANDBOX_WORKFLOW.md` sec 2 -- resource
monitor mock behavior): this Linux sandbox has no NVIDIA driver, so
`pynvml` never finds a real GPU here. `get_vram()` handles that
gracefully -- exactly the "no-GPU case for dev" the task asks for -- by
falling back to the Model Manager's estimated VRAM for whatever is
currently "loaded" (Task 0.4), against the production card's 16GB
capacity. On the real Windows production machine `pynvml.nvmlInit()`
succeeds and the real reading is used instead; no code change needed to
flip that over.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import psutil

try:
    import pynvml
except ImportError:  # pragma: no cover - exercised only if pynvml is absent
    pynvml = None  # type: ignore[assignment]

BYTES_PER_GB: float = 1024 ** 3

# Reported as the VRAM total when no real NVIDIA GPU is present (this
# sandbox, or any non-NVIDIA dev machine) -- the production spec's 16GB
# card (01_PROJECT_DESIGN.md "Production Computer Spec & OS / Driver /
# Required Running Environment"), so the meter still has a meaningful
# denominator to render a percentage against.
FALLBACK_VRAM_TOTAL_GB: float = 16.0


@dataclass(frozen=True)
class ResourceReading:
    """One meter's worth of used/total, in GB."""

    used_gb: float
    total_gb: float

    def as_dict(self) -> dict:
        return {"used_gb": round(self.used_gb, 2), "total_gb": round(self.total_gb, 2)}


def _memory_info(handle):
    """The card's memory as `nvidia-smi` shows it. The first version of this call counts
    the memory the driver keeps for itself as used: 0.4 GB on an idle card (KI-184). An
    older driver or pynvml has only that one."""
    try:
        return pynvml.nvmlDeviceGetMemoryInfo(handle, version=pynvml.nvmlMemory_v2)
    except Exception:  # noqa: BLE001 - whatever an older one raises
        return pynvml.nvmlDeviceGetMemoryInfo(handle)


def _query_gpu_vram_via_pynvml() -> Optional[ResourceReading]:
    """Return a real VRAM reading from the first NVIDIA GPU, or None.

    None covers every failure mode -- pynvml not installed, no NVIDIA
    driver on this machine, no device present, a transient NVML error --
    so callers can fall back cleanly instead of the meter crashing the
    page. This is the code path exercised for real on the Windows
    production machine; nothing about it is mocked.
    """
    if pynvml is None:
        return None
    try:
        pynvml.nvmlInit()
    except Exception:
        return None
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem = _memory_info(handle)
        return ResourceReading(
            used_gb=mem.used / BYTES_PER_GB,
            total_gb=mem.total / BYTES_PER_GB,
        )
    except Exception:
        return None
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def _estimated_vram_from_model_manager() -> Optional[float]:
    """Best-effort: ask the Model Manager (Task 0.4) for its estimated
    VRAM usage of whatever is currently loaded.

    Returns None if `backend.model_manager` doesn't expose this yet (it
    is still a Task 0.1 placeholder as of this task, built in a parallel
    session) so `resource_monitor.py` has no hard dependency on it.
    """
    try:
        from backend import model_manager
    except ImportError:
        return None
    getter = getattr(model_manager, "estimated_vram_gb", None)
    if getter is None:
        return None
    try:
        return float(getter())
    except Exception:
        return None


def get_vram() -> dict:
    """`{used_gb, total_gb}` for the GPU, real if present else a graceful
    dev/mock fallback (see module docstring)."""
    reading = _query_gpu_vram_via_pynvml()
    if reading is not None:
        return reading.as_dict()

    used_gb = _estimated_vram_from_model_manager() or 0.0
    return ResourceReading(used_gb=used_gb, total_gb=FALLBACK_VRAM_TOTAL_GB).as_dict()


def get_ram() -> dict:
    """`{used_gb, total_gb}` for system RAM, via `psutil` (real on every
    platform -- no mocking needed)."""
    vm = psutil.virtual_memory()
    return ResourceReading(
        used_gb=vm.used / BYTES_PER_GB,
        total_gb=vm.total / BYTES_PER_GB,
    ).as_dict()


def get_resources() -> dict:
    """The full payload for `GET /api/resources`."""
    return {"vram": get_vram(), "ram": get_ram()}
