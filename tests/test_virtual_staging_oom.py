"""test_virtual_staging_oom.py -- what Virtual Staging's jobs do when the GPU runs
out of memory: the plain message once the Q4_K_M retry also runs out (KI-110), and
ComfyUI's device-mismatch error that is an out-of-memory in disguise (KI-112).

Mock mode, like `test_virtual_staging.py`, whose helpers and fixture this reuses.
`comfy_driver.run_workflow` is replaced per test so each Flux pass fails exactly
as chosen; the structure maps and the furniture cutout are pure-Pillow mocks and
never reach it.
"""

from __future__ import annotations

import logging

from backend import comfy_driver, config
from backend.products.image_studio.virtual_staging import service as vs_service
from tests.test_virtual_staging import (  # noqa: F401 -- staging_env is a fixture
    _mv,
    _place,
    _stage,
    _touch_up,
    staging_env,
)

# What ComfyUI sent in the DV-145 run B (2026-12-10, `--highvram`, 5.5 GiB held):
# its own VAE-encode OOM, a tiled retry with the VAE weights left on the CPU.
KI112_PAYLOAD = {
    "exception_type": "RuntimeError",
    "exception_message": (
        "Input type (CUDABFloat16Type) and weight type (CPUBFloat16Type) should be the same"
    ),
    "node_id": "3",
    "node_type": "KSampler",
    "traceback": [
        '  File "comfy/sd.py", line 1577, in encode\n'
        "    samples = self.encode_tiled_(pixel_samples)\n",
    ],
}

RAW_TORCH_OOM = (
    "torch.OutOfMemoryError: Allocation on device 0 would exceed allowed memory. "
    "(out of memory)\nCurrently allocated: 12.03 GiB\nRequested: 90.00 MiB"
)


def _unet_names(workflow: dict) -> list:
    return [
        node["inputs"]["unet_name"]
        for node in workflow.values()
        if isinstance(node, dict) and "unet_name" in node.get("inputs", {})
    ]


def _always_oom(calls: list):
    """A run_workflow that records the UNet of every attempt and always runs out."""

    def fake(workflow, *_args, **_kwargs):
        calls.append(_unet_names(workflow))
        raise comfy_driver.ComfyClient._classify_execution_error({
            "exception_type": "torch.OutOfMemoryError",
            "exception_message": RAW_TORCH_OOM,
            "node_id": "3",
            "node_type": "KSampler",
        })

    return fake


def _assert_retried_then_plain_message(job: dict, calls: list, q5ks: str, q4km: str) -> None:
    assert job["status"] == "error"
    assert job["error"] == vs_service.OOM_AFTER_FALLBACK_MESSAGE
    # The torch text is not what the user reads.
    assert "torch" not in job["error"] and "GiB" not in job["error"]
    # It did try the smaller model first: Q5_K_S ran out, then Q4_K_M ran out.
    assert calls == [[q5ks], [q4km]]


# ---------------------------------------------------------------------------
# KI-110: out of memory even on Q4_K_M -> one plain sentence
# ---------------------------------------------------------------------------


def test_staging_out_of_memory_on_both_models_reads_plainly(staging_env, monkeypatch, caplog):
    # furnish renders on the Fill base (fill_band), exterior on the dev control
    # base: each falls back to its own Q4_K_M file.
    for mode, q5ks, q4km in (
        ("furnish", config.IMAGE_STUDIO_PLACE_Q5KS_UNET, config.IMAGE_STUDIO_PLACE_Q4KM_UNET),
        ("exterior", config.IMAGE_STUDIO_CN_Q5KS_UNET, config.IMAGE_STUDIO_CN_Q4KM_UNET),
    ):
        calls: list = []
        monkeypatch.setattr(comfy_driver, "run_workflow", _always_oom(calls))
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="offline_ai.image_studio.virtual_staging"):
            job = _stage(mode, style="modern")
        _assert_retried_then_plain_message(job, calls, q5ks, q4km)
        # The full torch text still goes to the log for whoever debugs it.
        assert any("Currently allocated: 12.03 GiB" in r.getMessage() for r in caplog.records)


def test_place_furniture_out_of_memory_on_both_models_reads_plainly(staging_env, monkeypatch):
    calls: list = []
    monkeypatch.setattr(comfy_driver, "run_workflow", _always_oom(calls))
    job = _place(object="cabinet")
    _assert_retried_then_plain_message(
        job, calls, config.IMAGE_STUDIO_PLACE_Q5KS_UNET, config.IMAGE_STUDIO_PLACE_Q4KM_UNET
    )


def test_multiview_out_of_memory_on_both_models_reads_plainly(staging_env, monkeypatch):
    calls: list = []
    monkeypatch.setattr(comfy_driver, "run_workflow", _always_oom(calls))
    job = _mv()
    # Painting the picture wider runs out on both models, which the job survives (KI-258).
    assert calls[:2] == [[config.IMAGE_STUDIO_PLACE_Q5KS_UNET], [config.IMAGE_STUDIO_PLACE_Q4KM_UNET]]
    # Angle 1 runs out on both models; the job stops there.
    _assert_retried_then_plain_message(
        job, calls[2:], config.IMAGE_STUDIO_CN_Q5KS_UNET, config.IMAGE_STUDIO_CN_Q4KM_UNET
    )


def test_touch_up_out_of_memory_on_both_models_reads_plainly(staging_env, monkeypatch):
    calls: list = []
    monkeypatch.setattr(comfy_driver, "run_workflow", _always_oom(calls))
    job = _touch_up()
    assert job["status"] == "error"
    assert job["error"] == vs_service.OOM_AFTER_FALLBACK_MESSAGE
    assert len(calls) == 2
    assert "Q5_K_S" in calls[0][0] and "Q4_K_M" in calls[1][0]


def test_a_failure_that_is_not_out_of_memory_keeps_comfyuis_text(staging_env, monkeypatch):
    text = "ComfyUI node 'VAEDecode' (id 8) failed: ValueError: bad shape"

    def fake(*_args, **_kwargs):
        raise comfy_driver.ComfyExecutionError(text, node_id="8", node_type="VAEDecode")

    monkeypatch.setattr(comfy_driver, "run_workflow", fake)
    job = _stage("furnish", style="modern")
    assert job["status"] == "error"
    assert job["error"] == text


# ---------------------------------------------------------------------------
# KI-112: the device mismatch now reaches the Q4_K_M fallback
# ---------------------------------------------------------------------------


def test_ki112_device_mismatch_now_falls_back_to_q4km(staging_env, monkeypatch):
    real_run = comfy_driver.run_workflow
    calls: list = []

    def fake(workflow, *args, **kwargs):
        calls.append(_unet_names(workflow))
        if len(calls) == 1:  # the placement pass on Fill Q5_K_S, as in DV-145 run B
            raise comfy_driver.ComfyClient._classify_execution_error(KI112_PAYLOAD)
        return real_run(workflow, *args, **kwargs)

    monkeypatch.setattr(comfy_driver, "run_workflow", fake)
    job = _place(object="armchair")
    assert job["status"] == "complete", job.get("error")
    meta = job["meta"]
    assert meta["base"] == "Q4_K_M" and meta["downgraded"] is True
    assert all(p["base"] == "Q4_K_M" for p in meta["passes"])
    assert calls[0] == [config.IMAGE_STUDIO_PLACE_Q5KS_UNET]
    assert calls[1] == [config.IMAGE_STUDIO_PLACE_Q4KM_UNET]
