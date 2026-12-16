"""Tests for backend.resource_monitor (Task 0.3 -- resource monitor + live meters)."""

from backend import resource_monitor


def test_get_ram_reports_real_psutil_numbers():
    ram = resource_monitor.get_ram()
    assert set(ram.keys()) == {"used_gb", "total_gb"}
    assert ram["total_gb"] > 0
    # A little rounding/measurement slack, but used must be in the same
    # ballpark as total -- this is a real psutil reading, not a mock.
    assert 0 <= ram["used_gb"] <= ram["total_gb"] * 1.05


def test_get_vram_falls_back_gracefully_with_no_gpu_and_no_model_manager_estimate(
    monkeypatch,
):
    # This sandbox has no NVIDIA driver -- get_vram() must never raise, and
    # falls back to 0 used against the production card's 16GB capacity
    # (dev_phases/01_SANDBOX_WORKFLOW.md sec 2).
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    monkeypatch.setattr(
        resource_monitor, "_estimated_vram_from_model_manager", lambda: None
    )
    assert resource_monitor.get_vram() == {
        "used_gb": 0.0,
        "total_gb": resource_monitor.FALLBACK_VRAM_TOTAL_GB,
    }


def test_get_vram_uses_model_manager_estimate_when_no_gpu_is_present(monkeypatch):
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: None)
    monkeypatch.setattr(
        resource_monitor, "_estimated_vram_from_model_manager", lambda: 6.05
    )
    assert resource_monitor.get_vram() == {
        "used_gb": 6.05,
        "total_gb": resource_monitor.FALLBACK_VRAM_TOTAL_GB,
    }


def test_get_vram_prefers_a_real_pynvml_reading_when_present(monkeypatch):
    reading = resource_monitor.ResourceReading(used_gb=3.5, total_gb=16.0)
    monkeypatch.setattr(resource_monitor, "_query_gpu_vram_via_pynvml", lambda: reading)
    assert resource_monitor.get_vram() == {"used_gb": 3.5, "total_gb": 16.0}


def test_query_gpu_vram_via_pynvml_returns_none_when_pynvml_is_absent(monkeypatch):
    monkeypatch.setattr(resource_monitor, "pynvml", None)
    assert resource_monitor._query_gpu_vram_via_pynvml() is None


def test_query_gpu_vram_via_pynvml_returns_none_when_nvml_init_fails(monkeypatch):
    # Exactly what happens on this sandbox (and any non-NVIDIA dev
    # machine): pynvml is importable but there is no driver to talk to.
    class FakePynvmlNoDriver:
        def nvmlInit(self):
            raise RuntimeError("NVML Shared Library Not Found")

    monkeypatch.setattr(resource_monitor, "pynvml", FakePynvmlNoDriver())
    assert resource_monitor._query_gpu_vram_via_pynvml() is None


def test_query_gpu_vram_via_pynvml_returns_none_when_no_device_is_present(monkeypatch):
    class FakePynvmlNoDevice:
        def nvmlInit(self):
            pass

        def nvmlDeviceGetHandleByIndex(self, index):
            raise RuntimeError("NVML: No such device")

        def nvmlShutdown(self):
            pass

    monkeypatch.setattr(resource_monitor, "pynvml", FakePynvmlNoDevice())
    assert resource_monitor._query_gpu_vram_via_pynvml() is None


def test_query_gpu_vram_via_pynvml_converts_bytes_to_gb_when_a_gpu_is_present(
    monkeypatch,
):
    # Simulates the real Windows/NVIDIA path this code takes on the
    # production machine -- ledgered for a real-hardware cross-check
    # against nvidia-smi in docs/DEFERRED_VERIFICATION.md.
    class FakeMemInfo:
        used = 4 * resource_monitor.BYTES_PER_GB
        total = 16 * resource_monitor.BYTES_PER_GB

    class FakePynvmlWithGpu:
        def nvmlInit(self):
            pass

        def nvmlDeviceGetHandleByIndex(self, index):
            assert index == 0
            return "fake-handle"

        def nvmlDeviceGetMemoryInfo(self, handle):
            assert handle == "fake-handle"
            return FakeMemInfo()

        def nvmlShutdown(self):
            pass

    monkeypatch.setattr(resource_monitor, "pynvml", FakePynvmlWithGpu())
    reading = resource_monitor._query_gpu_vram_via_pynvml()
    assert reading == resource_monitor.ResourceReading(used_gb=4.0, total_gb=16.0)


def test_estimated_vram_from_model_manager_reads_the_task_04_getter():
    # Task 0.4 built backend.model_manager.estimated_vram_gb() -- the
    # no-GPU meter now reflects the Model Manager's estimate (0.0 at
    # baseline, with nothing loaded).
    assert resource_monitor._estimated_vram_from_model_manager() == 0.0


def test_estimated_vram_from_model_manager_returns_none_without_a_getter(monkeypatch):
    # Graceful-degradation path from Task 0.3: if model_manager exposes no
    # estimated_vram_gb() (as was true before Task 0.4), resource_monitor
    # must degrade to None rather than hard-depend on it.
    from backend import model_manager

    monkeypatch.delattr(model_manager, "estimated_vram_gb")
    assert resource_monitor._estimated_vram_from_model_manager() is None


def test_get_resources_returns_the_documented_shape():
    resources = resource_monitor.get_resources()
    assert set(resources.keys()) == {"vram", "ram"}
    for reading in resources.values():
        assert set(reading.keys()) == {"used_gb", "total_gb"}
        assert isinstance(reading["used_gb"], float)
        assert isinstance(reading["total_gb"], float)


class _Card:
    """An idle 16 GB card whose driver keeps 431 MiB for itself, as measured (KI-184)."""

    nvmlMemory_v2 = 2
    MIB = 1024 * 1024

    def __init__(self, knows_v2=True):
        self.knows_v2 = knows_v2

    def nvmlInit(self):
        pass

    nvmlShutdown = nvmlInit

    def nvmlDeviceGetHandleByIndex(self, index):
        return index

    def nvmlDeviceGetMemoryInfo(self, handle, version=None):
        if version and not self.knows_v2:
            raise RuntimeError("Function Not Found")
        used = 1 if version == 2 else 432
        return type("Memory", (), {"used": used * self.MIB, "total": 16384 * self.MIB})


def test_the_meter_leaves_out_what_the_driver_reserves(monkeypatch):
    monkeypatch.setattr(resource_monitor, "pynvml", _Card())
    assert resource_monitor.get_vram() == {"used_gb": 0.0, "total_gb": 16.0}


def test_the_meter_still_works_with_an_older_driver(monkeypatch):
    monkeypatch.setattr(resource_monitor, "pynvml", _Card(knows_v2=False))
    assert resource_monitor.get_vram() == {"used_gb": 0.42, "total_gb": 16.0}
