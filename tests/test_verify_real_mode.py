"""KI-148: the per-phase verify scripts in real mode.

`verify_phase2.py`, `verify_phase3.py`, `verify_phase5.py`, `verify_phase6.py`
and `verify_phase7.py` were written for mock mode and could not pass on the
card: fixed 30-60 s job limits with no option, VRAM checks that wanted the meter
at exactly 0.0 (NVML reads 0.42 GB on machine 3's idle card), P2-16's upload
into a scratch LoRA store real ComfyUI can't see, P3-08's mock-only forced OOM,
and P6-03's mock-only transcript. The suite can't run the real engines, so the
real-mode checks run here against a stub API: each script is imported in a
subprocess (importing one redirects stores in os.environ, which must not leak
into this process), its `RUN` set to a real run, and one check called.
`scripts/verify_common.py`, which holds the shared rules, is tested in-process.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from scripts import verify_common  # noqa: E402

_SCRIPTS = ["verify_phase2.py", "verify_phase3.py", "verify_phase5.py",
            "verify_phase6.py", "verify_phase7.py"]

# Loads the script, gives the check stubs to call, and prints `out` as JSON.
_PRELUDE = textwrap.dedent('''
    import importlib.util, json, os, sys
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location("vp", sys.argv[1])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["vp"] = mod
    spec.loader.exec_module(mod)
    from scripts import verify_common

    class Resp:
        def __init__(self, data):
            self._data, self.status_code = data, 200
        def json(self):
            return self._data
        def raise_for_status(self):
            pass

    class Client:
        def __init__(self, gets=None, posts=None):
            self.gets, self.posts, self.posted = gets or {}, posts or {}, []
        def get(self, url):
            return Resp(self.gets[url])
        def post(self, url, json=None):
            self.posted.append((url, json))
            return Resp(self.posts[url])

    class Log:
        def __init__(self, text=""):
            self._text, self.records = text, text.splitlines()
        def clear(self):
            pass
        def text(self):
            return self._text
        def has(self, *needles):
            return all(n in self._text for n in needles)

    def readings(*values):
        """vram_used_gb() returning `values` in turn, then the last one."""
        values = list(values)
        return lambda: values.pop(0) if len(values) > 1 else values[0]

    out = {}
''')


def _run_check(tmp_path: Path, script: str, body: str, *, modes: str = "") -> dict:
    code = tmp_path / "check.py"
    code.write_text(_PRELUDE + textwrap.dedent(body) + '\nprint("OUT=" + json.dumps(out))\n',
                    encoding="utf-8")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("OFFLINE_AI_") or k == "OFFLINE_AI_COMFY_PORT"}
    env.update(CUDA_VISIBLE_DEVICES="", OFFLINE_AI_COMFY_PORT="18188",
               OFFLINE_AI_IMAGE_STUDIO_TRAIN_RUNS_DIR=str(tmp_path / "training_runs"),
               PYTHONPATH=str(_REPO_ROOT))
    if modes:
        env["OFFLINE_AI_COMPONENT_MODES"] = modes
    result = subprocess.run(
        [sys.executable, str(code), str(_REPO_ROOT / "scripts" / script)],
        cwd=str(_REPO_ROOT), capture_output=True, text=True, timeout=180, env=env,
    )
    lines = [line for line in result.stdout.splitlines() if line.startswith("OUT=")]
    assert result.returncode == 0 and lines, result.stdout[-3000:] + result.stderr[-3000:]
    return json.loads(lines[-1][4:])


# ---------------------------------------------------------------------------
# Every script takes --timeout and --out
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("script", _SCRIPTS)
def test_every_verify_script_takes_a_timeout_and_an_out_folder(script):
    result = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "scripts" / script), "--help"],
        cwd=str(_REPO_ROOT), capture_output=True, text=True, timeout=180,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OFFLINE_AI_COMFY_PORT": "18188"},
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    assert "--timeout S" in result.stdout and "--out DIR" in result.stdout, result.stdout[-2000:]


# ---------------------------------------------------------------------------
# The real-mode checks, against a stub API
# ---------------------------------------------------------------------------


def test_p2_02_reads_the_idle_card_against_the_starting_reading(tmp_path):
    out = _run_check(tmp_path, "verify_phase2.py", '''
        mod.RUN = verify_common.RunMode(real=True, engines=["comfy"], timeout_s=5.0)
        def check(vram):
            api = SimpleNamespace(
                activate=lambda pid: {},
                client=Client(gets={"/api/image_studio/subject/loras": {"loras": []}}),
                models_status=lambda: {"loaded_models": [], "estimated_vram_gb": 0.0},
                vram_used_gb=lambda: vram)
            ctx = mod.Context()
            ctx.baseline_vram_gb = 0.42  # NVML on machine 3's idle card
            return mod.check_page_open_loads_nothing(api, ctx, Log()).passed
        out["idle"] = check(0.42)
        out["model_resident"] = check(11.5)
    ''')
    assert out == {"idle": True, "model_resident": False}


def test_p2_16_with_comfyui_real_renders_through_a_store_lora_and_uploads_nothing(tmp_path):
    out = _run_check(tmp_path, "verify_phase2.py", '''
        out["redirected_lora_store"] = "OFFLINE_AI_IMAGE_STUDIO_LORAS_DIR" in os.environ
        mod.RUN = verify_common.RunMode(real=True, engines=["comfy"], timeout_s=5.0)
        submitted = []
        def refuse_upload(*a, **k):
            raise AssertionError("P2-16 uploaded a LoRA in real mode")
        def run(loras):
            api = SimpleNamespace(
                client=Client(gets={"/api/image_studio/subject/loras": {"loras": loras}}),
                upload_lora=refuse_upload,
                submit=lambda endpoint, payload: submitted.append(payload) or {"id": "j1"},
                poll_job=lambda job_id, **k: {
                    "status": "complete", "images": [{"data_url": "data:image/png;base64,AA=="}],
                    "meta": {"base": "fp8", "lora_id": "interior_style"}},
                models_status=lambda: {"loaded_models": ["image_primary"],
                                       "estimated_vram_gb": 14.5},
                vram_used_gb=lambda: 12.0, wipe=lambda pid=None: {})
            return mod.check_subject_infer(api, mod.Context(), Log("fp8 base"))
        r = run([{"id": "interior_style", "trigger_word": "interior"}])
        out.update(passed=r.passed, skipped=r.skipped, payloads=submitted)
        r = run([])
        out.update(empty_store_skipped=r.skipped)
    ''', modes="comfy=real")
    assert out["redirected_lora_store"] is False  # real mode reads the real store
    assert out["passed"] is True and out["skipped"] is False
    assert out["payloads"][0]["lora_id"] == "interior_style"
    assert out["payloads"][0]["prompt"].startswith("interior ")
    assert out["empty_store_skipped"] is True


def test_p2_18_waits_for_the_card_to_drop_after_the_release(tmp_path):
    out = _run_check(tmp_path, "verify_phase2.py", '''
        mod.RUN = verify_common.RunMode(real=True, engines=["comfy"], timeout_s=5.0)
        statuses = [{"loaded_models": ["image_control"]},
                    {"loaded_models": [], "estimated_vram_gb": 0.0}]
        api = SimpleNamespace(
            wipe=lambda pid=None: {}, submit=lambda e, p: {"id": "j1"},
            poll_job=lambda job_id, **k: {"status": "complete"},
            models_status=lambda: statuses.pop(0), release_vram=lambda: {},
            # baseline, then ComfyUI still freeing the card, then its warm context
            vram_used_gb=readings(0.62, 9.8, 0.62))
        api.settled_vram_gb = lambda ctx: mod.Api.settled_vram_gb(api, ctx)
        ctx = mod.Context()
        ctx.baseline_vram_gb = 0.42
        out["passed"] = mod.check_release_vram_returns_to_baseline(api, ctx, Log()).passed
    ''')
    assert out == {"passed": True}


def test_p3_02_reads_the_idle_card_against_the_starting_reading(tmp_path):
    out = _run_check(tmp_path, "verify_phase3.py", '''
        mod.RUN = verify_common.RunMode(real=True, engines=["comfy"], timeout_s=5.0)
        api = SimpleNamespace(
            activate=lambda pid: {},
            client=Client(gets={"/api/image_studio/staging/presets":
                                {"styles": [], "multiview": {}}}),
            models_status=lambda: {"loaded_models": [], "estimated_vram_gb": 0.0},
            vram_used_gb=lambda: 0.42)
        ctx = mod.Context()
        ctx.baseline_vram_gb = 0.42
        out["status"] = mod.check_pane_open_loads_nothing(api, ctx, Log()).status
    ''')
    assert out == {"status": "pass"}


def test_p3_08_is_a_skip_not_a_fake_with_comfyui_real(tmp_path):
    # The mock forces the OOM by lowering a size threshold the real card ignores.
    out = _run_check(tmp_path, "verify_phase3.py", '''
        mod.RUN = verify_common.RunMode(real=True, engines=["comfy"], timeout_s=5.0)
        r = mod.check_q4km_fallback(None, mod.Context(), Log())
        out.update(status=r.status, detail=r.detail)
    ''', modes="comfy=real")
    assert out["status"] == "skip"
    assert "--expect-q4km" in out["detail"]


@pytest.mark.parametrize("clip", [False, True])
def test_p6_03_posts_a_recording_to_real_whisper_or_skips(tmp_path, clip):
    if clip:
        (tmp_path / "hola.wav").write_bytes(b"RIFF....WAVEfmt ")
    out = _run_check(tmp_path, "verify_phase6.py", f'''
        inputs = {{"speech_clip": __import__("pathlib").Path({str(tmp_path / "hola.wav")!r})}}
        mod.RUN = verify_common.RunMode(real=True, engines=["whisper"], timeout_s=5.0,
                                        inputs=inputs if {clip!r} else {{}})
        note = mod.config.LANGUAGE_TEACHER_PRONUNCIATION_NOTE
        lt = mod.LT_BASE
        client = Client(gets={{lt + "/config": {{"pronunciation_note": note}}}},
                        posts={{lt + "/speaking": {{"words": [{{"ok": True}}], "note": note,
                                                    "score": 1.0}}}})
        results = {{"/author": {{"status": "complete", "id": "a1",
                                 "result": {{"course": {{"id": "c1", "units": [1]}}}}}},
                    "/lesson_media": {{"status": "complete", "result": {{
                        "flashcards": [{{"data_url": "data:image/png;base64,AA"}}],
                        "audio": [{{"data_url": "data:audio/wav;base64,AA"}}]}}}}}}
        api = SimpleNamespace(client=client, switch=lambda **k: {{}}, vram_used_gb=lambda: 0.5,
                              submit=lambda jobs_mod, base, path, payload, **k: results[path])
        r = mod.check_language_teacher(api, mod.Context(), Log())
        out.update(status=r.status, posted=client.posted)
    ''', modes="whisper=real")
    if clip:
        assert out["status"] == "pass"
        (url, payload), = out["posted"]
        assert payload["audio"].startswith("data:audio/")
        assert "mock_spoken_text" not in payload
    else:
        assert out["status"] == "skip"
        assert out["posted"] == []


def test_p7_08_reads_the_idle_card_against_the_starting_reading(tmp_path):
    out = _run_check(tmp_path, "verify_phase7.py", '''
        mod.RUN = verify_common.RunMode(real=True, engines=["comfy"], timeout_s=5.0)
        gets = {mod.VS_BASE + "/job/s1": None, mod.VS_BASE + "/faceswap/job/f1": None}
        class Gone(Client):
            def get(self, url):
                r = Resp({}); r.status_code = 404; return r
        jobs = iter([{"status": "complete", "id": "s1"}, {"status": "complete", "id": "f1"}])
        api = SimpleNamespace(client=Gone(), wipe=lambda pid=None: {},
                              submit=lambda *a, **k: next(jobs),
                              vram_used_gb=readings(6.0, 0.6))
        mod.model_manager.get_manager().release_all()
        ctx = mod.Context()
        ctx.baseline_vram_gb = 0.42
        r = mod.check_wipe_clean(api, ctx, Log())
        out.update(status=r.status, detail=r.detail)
    ''')
    assert out["status"] == "pass", out["detail"]


# ---------------------------------------------------------------------------
# scripts/verify_common.py
# ---------------------------------------------------------------------------


def test_engines_real_reads_the_modes_the_way_config_does():
    env = {"OFFLINE_AI_COMPONENT_MODES": " comfy=real, vlm = real ,tts=mock"}
    assert verify_common.engines_real(("comfy", "structure", "vlm", "tts"), env) == ["comfy", "vlm"]
    env = {"OFFLINE_AI_EXECUTION_MODE": "real", "OFFLINE_AI_COMPONENT_MODES": "music=mock"}
    assert verify_common.engines_real(("tts", "music"), env) == ["tts"]
    assert verify_common.engines_real(("comfy",), {}) == []


def test_the_job_limit_defaults_by_mode_and_never_lowers_comfyuis():
    import argparse

    parser = argparse.ArgumentParser()
    verify_common.add_arguments(parser, mock_timeout_s=30.0)
    mock = verify_common.run_mode(parser.parse_args([]), engines=("comfy",), mock_timeout_s=30.0,
                                  environ={})
    real = verify_common.run_mode(parser.parse_args([]), engines=("comfy",), mock_timeout_s=30.0,
                                  environ={"OFFLINE_AI_COMPONENT_MODES": "comfy=real"})
    given = verify_common.run_mode(parser.parse_args(["--timeout", "4000"]), engines=("comfy",),
                                   mock_timeout_s=30.0, environ={})
    assert (mock.real, mock.timeout_s) == (False, 30.0)
    assert (real.real, real.engines, real.timeout_s) == (True, ["comfy"], 1800.0)
    assert given.timeout_s == 4000.0

    config = type("Config", (), {"COMFY_EXECUTION_TIMEOUT_S": 1800.0})
    assert verify_common.raise_comfy_execution_timeout(config, 600.0) == 1800.0
    assert verify_common.raise_comfy_execution_timeout(config, 4000.0) == 4000.0


def test_a_missing_input_file_is_refused_before_the_run(tmp_path):
    import argparse

    with pytest.raises(SystemExit, match="--face-source"):
        verify_common.run_mode(argparse.Namespace(timeout=None, out=None), engines=(),
                               mock_timeout_s=60.0,
                               inputs={"face_source": tmp_path / "missing.png"}, environ={})


def test_idle_and_loaded_are_exact_in_mock_mode_and_against_the_baseline_in_real_mode():
    slack = verify_common.IDLE_SLACK_GB
    assert verify_common.vram_idle(0.0, 0.0, real=False)
    assert not verify_common.vram_idle(0.01, 0.0, real=False)
    assert verify_common.vram_idle(0.4, 0.0, real=False, mock_slack_gb=0.5)
    assert verify_common.vram_idle(0.42 + slack, 0.42, real=True)
    assert not verify_common.vram_idle(0.43 + slack, 0.42, real=True)
    assert verify_common.vram_loaded(0.5, 0.0, real=False)
    assert not verify_common.vram_loaded(0.62, 0.42, real=True)  # a warm ComfyUI, no model
    assert verify_common.vram_loaded(6.0, 0.42, real=True)


def test_wait_vram_idle_polls_only_in_real_mode():
    def meter(*values):
        values = list(values)
        return lambda: values.pop(0) if len(values) > 1 else values[0]

    now = [0.0]
    sleep = lambda s: now.__setitem__(0, now[0] + s)  # noqa: E731
    clock = lambda: now[0]  # noqa: E731
    noted = []
    got = verify_common.wait_vram_idle(meter(9.0, 4.0, 0.5), 0.42, real=True,
                                       note=noted.append, sleep=sleep, clock=clock)
    assert got == 0.5 and noted == [9.0, 4.0, 0.5]
    assert verify_common.wait_vram_idle(meter(9.0, 0.5), 0.0, real=False) == 9.0
    now[0] = 0.0
    stuck = verify_common.wait_vram_idle(meter(9.0), 0.42, real=True, timeout_s=3.0,
                                         sleep=sleep, clock=clock)
    assert stuck == 9.0 and now[0] >= 3.0


def test_out_saves_every_picture_and_clip_a_job_returned(tmp_path):
    run = verify_common.RunMode(out=tmp_path / "out")
    job = {"images": [{"data_url": "data:image/png;base64,iVBORw=="},
                      {"data_url": "data:image/jpeg;base64,/9j/"}],
           "clips": [{"data_url": "data:video/mp4;base64,AAAA"}]}
    paths = verify_common.save_job_images(run, "P2-03 t2i", job)
    assert [p.name for p in paths] == ["01_P2-03_t2i.png", "01_P2-03_t2i_1.jpg",
                                       "01_P2-03_t2i_2.mp4"]
    assert verify_common.save_job_images(verify_common.RunMode(), "x", job) == []
