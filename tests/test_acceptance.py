"""Task 9.1 -- scripts/acceptance.py, the master acceptance suite (mock mode)."""
from __future__ import annotations

import importlib.util
import json
import re
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

# scripts/ is not a package -- load acceptance by path.
_SPEC = importlib.util.spec_from_file_location("acceptance", _REPO_ROOT / "scripts" / "acceptance.py")
acceptance = importlib.util.module_from_spec(_SPEC)
sys.modules["acceptance"] = acceptance
_SPEC.loader.exec_module(acceptance)  # type: ignore[union-attr]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


# ---------------------------------------------------------------------------
# A-01: offline, read from the routing table
# ---------------------------------------------------------------------------


_ROUTE_HEAD = "Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT\n"


def _ipv6_default(iface: str) -> str:
    return " ".join(["0" * 32, "00", "0" * 32, "00", "fe80" + "0" * 28, "00000400", "00000001",
                     "00000000", "00000003", iface]) + "\n"


def test_a_default_route_means_a_network(tmp_path):
    route, route6 = tmp_path / "route", tmp_path / "ipv6_route"
    route.write_text(_ROUTE_HEAD + "eth0\t00000000\t0100A8C0\t0003\t0\t0\t100\t00000000\t0\t0\t0\n"
                     "eth0\t0000A8C0\t00000000\t0001\t0\t0\t100\t00FFFFFF\t0\t0\t0\n")
    route6.write_text(_ipv6_default("wlan0") + _ipv6_default("lo"))
    assert acceptance.default_routes(route, route6) == ["eth0", "wlan0"]


def test_no_default_route_means_no_network(tmp_path):
    route, route6 = tmp_path / "route", tmp_path / "ipv6_route"
    route.write_text(_ROUTE_HEAD + "eth0\t0000A8C0\t00000000\t0001\t0\t0\t100\t00FFFFFF\t0\t0\t0\n")
    route6.write_text(_ipv6_default("lo"))
    assert acceptance.default_routes(route, route6) == []
    assert acceptance.default_routes(tmp_path / "none", tmp_path / "none6") is None


def test_a_network_stops_the_sign_off_run_but_not_a_rehearsal():
    assert acceptance.check_offline(False, []).result == "PASS"
    strict = acceptance.check_offline(False, ["eth0"])
    assert strict.result == "FAIL" and "--allow-network" in strict.detail[0]
    rehearsal = acceptance.check_offline(True, ["eth0"])
    assert rehearsal.result == "SKIP" and "network present" in rehearsal.detail[0]
    assert acceptance.check_offline(False, None).result == "SKIP"


# ---------------------------------------------------------------------------
# A-02: one job on the card
# ---------------------------------------------------------------------------


def test_a_busy_port_or_a_used_card_stops_the_run():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        busy = sock.getsockname()[1]
        step = acceptance.check_free({"the app": busy}, real=False, used_gb=None, processes=[])
        assert step.result == "FAIL" and str(busy) in step.detail[0]
    free = {"the tour": _free_port()}
    assert acceptance.check_free(free, real=False, used_gb=9.0, processes=["1, x, 9000"]).result == "PASS"
    assert acceptance.check_free(free, real=True, used_gb=0.3, processes=[]).result == "PASS"
    assert acceptance.check_free(free, real=True, used_gb=7.1, processes=[]).result == "FAIL"
    held = acceptance.check_free(free, real=True, used_gb=0.3, processes=["4242, python, 300"])
    assert held.result == "FAIL" and "4242" in held.detail[0]
    assert acceptance.check_free(free, real=True, used_gb=None, processes=[]).result == "FAIL"


def test_the_card_sampler_keeps_each_steps_peak():
    readings = iter([1.0, 5.5, 3.0, 2.0])
    sampler = acceptance.CardSampler(read=lambda: next(readings, None))
    sampler.sample()                       # outside a step: not kept
    with sampler.during("P2"):
        sampler.sample()
        sampler.sample()
    assert sampler.peaks == {"P2": 5.5}


def test_a_desktop_on_the_card_can_be_allowed_for():
    """KI-401: a desktop on the same card holds 0.3 to 1.5 GB before the run."""
    free = {"the tour": _free_port()}
    refused = acceptance.check_free(free, real=True, used_gb=1.4, processes=[])
    assert refused.result == "FAIL" and "--idle-card-gb" in refused.detail[0]
    allowed = acceptance.check_free(free, real=True, used_gb=1.4, processes=[], idle_gb=2.0)
    assert allowed.result == "PASS" and "the limit is 2.00 GB" in allowed.detail[0]
    assert acceptance.parse_args([]).idle_card_gb == 1.0
    assert acceptance.parse_args(["--idle-card-gb", "2"]).idle_card_gb == 2.0


# ---------------------------------------------------------------------------
# E-03: out-of-memory errors, the documents' GB (KI-351, question CN)
# ---------------------------------------------------------------------------


def test_the_card_is_counted_as_the_documents_count_it(monkeypatch):
    """MiB / 1,000, as docs/VRAM_MEASURED.md: DV-436's highest, 15,933 MiB, is 15.93 GB."""
    answers = {"--query-gpu=memory.used": ["15933"], "--query-gpu=memory.total": ["16380"],
               "--query-gpu=name,driver_version,memory.total": ["NVIDIA RTX 2000 Ada Generation, 580.95.05, 16380"]}
    monkeypatch.setattr(acceptance, "nvidia_smi", lambda *query: answers[query[0]])
    assert acceptance.card_used_gb() == pytest.approx(15.933)
    assert acceptance.card_total_gb() == pytest.approx(16.38)
    assert acceptance.card_name() == "NVIDIA RTX 2000 Ada Generation, driver 580.95.05, 16,380 MiB (16.38 GB)"
    assert acceptance.mib(15.933) == "15,933 MiB"


def test_out_of_memory_errors_are_found_in_a_log():
    log = "\n".join([
        "Requested to load Flux",
        "loaded partially 9120.0 MiB; 312 MiB free",
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB",
        "ggml_backend_cuda_buffer_type_alloc_buffer: allocating 9120.00 MiB on device 0: cudaMalloc failed: out of memory",
        "Got an OOM, unloading all loaded models.",
        "RuntimeError: CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`",
        "ComfyOutOfMemoryError: CUDA out of memory (SIMULATED in EXECUTION_MODE='mock')",
        "the memory guard kept the prompt within its limit",
    ])
    found = acceptance.oom_lines(log)
    assert len(found) == 4
    assert found[0].startswith("torch.OutOfMemoryError") and found[3].startswith("RuntimeError")


def test_a_step_reads_only_what_it_added_to_a_log(tmp_path):
    old = tmp_path / "comfyui.log"
    old.write_text("yesterday: CUDA out of memory\n")
    replaced = tmp_path / "llama-server.log"
    replaced.write_text("x" * 500)
    watch = acceptance.LogWatch([old, replaced, tmp_path / "not_there.log"])
    assert watch.oom() == []
    with open(old, "a") as log:
        log.write("Got an OOM, unloading all loaded models.\n")
    replaced.write_text("cudaMalloc failed: out of memory\n")   # a new, shorter file: read from its start
    assert watch.oom() == ["comfyui.log: Got an OOM, unloading all loaded models.",
                           "llama-server.log: cudaMalloc failed: out of memory"]


def test_a_tour_step_that_ran_out_of_memory_fails_or_warns(tmp_path):
    """It fails when its job failed or it crashed, and warns when it recovered (question CP)."""
    server_log = tmp_path / "tour_server.log"
    server_log.write_text("before the step: CUDA out of memory\n")
    comfy_log = tmp_path / "comfyui.log"
    server = SimpleNamespace(base_url="http://127.0.0.1:9", log_path=server_log)
    tour = acceptance.Tour(server, real=True, timeout_s=1.0, session_dir=tmp_path, kb_dir=tmp_path, sampler=None,
                           baseline_gb=0.0, brand_module="brand", picture_key="image_primary", engine_logs=[comfy_log])

    def job_runs_out(step):
        comfy_log.write_text("Got an OOM, unloading all loaded models.\n")
        step.fail("/api/image_studio/generate: error: CUDA out of memory. Tried to allocate 1.00 GiB")

    step = tour._timed(acceptance.Step("T-03", "Image Studio: a picture"), job_runs_out)
    assert step.result == "FAIL" and len(step.oom) == 2
    assert step.oom[0] == "comfyui.log: Got an OOM, unloading all loaded models."
    assert step.oom[1].startswith("the step: /api/image_studio/generate")
    assert step.detail[-1].startswith("out of memory (2 line(s))")
    clean = tour._timed(acceptance.Step("T-04", "Video Studio: a video look"), lambda s: None)
    assert clean.result == "PASS" and clean.oom == []

    def comfyui_recovers(step):  # question CP: the job finished, so the lines are a warning
        with open(comfy_log, "a") as log:
            log.write("Warning: Ran out of memory when regular VAE decoding, retrying with tiled VAE decoding.\n")

    recovered = tour._timed(acceptance.Step("T-05", "Atelier: a brand concept"), comfyui_recovers)
    assert recovered.result == "PASS" and len(recovered.oom) == 1 and len(recovered.warnings) == 1

    def crashes(step):
        with open(comfy_log, "a") as log:
            log.write("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB\n")
        raise RuntimeError("the server dropped the connection")

    crashed = tour._timed(acceptance.Step("T-06", "Knowledge Base"), crashes)
    assert crashed.result == "FAIL" and crashed.warnings == [] and len(crashed.oom) == 1
    tour.http.close()


def _verify_script_writing(engine_log, report: bytes, code: int):
    def the_script(cmd, **kwargs):
        kwargs["stdout"].write(report)
        with open(engine_log, "a") as log:
            log.write("Warning: Ran out of memory when regular VAE decoding, retrying with tiled VAE decoding.\n")
        return SimpleNamespace(returncode=code)
    return the_script


def test_a_verify_script_that_recovered_from_out_of_memory_passes_with_a_warning(tmp_path, monkeypatch):
    """Question CP: its own checks all passed, so ComfyUI recovered; the lines are a warning."""
    engine_log = tmp_path / "comfyui.log"
    engine_log.write_text("an earlier run: CUDA out of memory\n")
    monkeypatch.setattr(acceptance.subprocess, "run", _verify_script_writing(
        engine_log, b"  [PASS] P2-01  Generate\n\nPHASE 2 OFFLINE VERIFY: PASS\n", 0))
    step = acceptance.run_phase("2", env={}, args=[], log_path=tmp_path / "verify_phase2.log", sampler=None,
                                timeout_s=60.0, logs=[engine_log])
    assert step.result == "PASS" and len(step.oom) == 1 and step.oom[0].startswith("comfyui.log: Warning: Ran out")
    assert len(step.warnings) == 1 and "the step's checks passed" in step.warnings[0]


def test_a_verify_script_whose_checks_failed_with_out_of_memory_fails(tmp_path, monkeypatch):
    engine_log = tmp_path / "comfyui.log"
    monkeypatch.setattr(acceptance.subprocess, "run", _verify_script_writing(
        engine_log, b"  [FAIL] P2-01  Generate\n         error: CUDA out of memory\n\nPHASE 2 OFFLINE VERIFY: FAIL\n", 1))
    step = acceptance.run_phase("2", env={}, args=[], log_path=tmp_path / "verify_phase2.log", sampler=None,
                                timeout_s=60.0, logs=[engine_log])
    assert step.result == "FAIL" and step.warnings == [] and len(step.oom) == 2
    assert step.detail[-1].startswith("out of memory (2 line(s))")


def test_the_card_memory_step_reports_and_warns_as_the_owner_chose():
    """Question CN: an out-of-memory error fails; a reading near the card's total only warns."""
    steps = [acceptance.Step("T-03", "a picture"), acceptance.Step("P3", "verify_phase3.py")]
    ok = acceptance.judge_memory(steps, peaks={"T-03": 9.2, "P3": 15.933}, baseline_gb=0.002, total_gb=16.38)
    assert ok.result == "PASS" and ok.warnings == [] and ok.peak_gb == pytest.approx(15.933)
    text = " ".join(ok.detail)
    assert "15.93 GB (15,933 MiB), in P3" in text and "447 MiB were left" in text
    assert "no out-of-memory error" in text

    near = acceptance.judge_memory(steps, peaks={"P3": 16.2}, baseline_gb=0.002, total_gb=16.38)
    assert near.result == "PASS" and "within 180 MiB of full" in near.warnings[0]

    desktop = acceptance.judge_memory(steps, peaks={"P3": 15.9}, baseline_gb=1.2, total_gb=16.38)
    assert "14.70 GB above the 1.20 GB in use when it started" in " ".join(desktop.detail)

    # Question CP: P3 recovered (its checks passed), T-03 failed.
    steps[1].oom = ["comfyui.log: Got an OOM, unloading all loaded models."]
    recovered = acceptance.judge_memory(steps, peaks={"P3": 15.0}, baseline_gb=0.0, total_gb=16.38)
    assert recovered.result == "PASS" and "out of memory in P3, whose checks passed" in recovered.warnings[0]
    steps[0].oom, steps[0].result = ["the step: CUDA out of memory"], "FAIL"
    both = acceptance.judge_memory(steps, peaks={"P3": 15.0}, baseline_gb=0.0, total_gb=16.38)
    assert both.result == "FAIL" and both.detail[0].startswith("out of memory in T-03, which failed")
    assert "out of memory in P3, whose checks passed" in both.warnings[0]
    assert acceptance.judge_memory(steps, peaks=None, baseline_gb=None, total_gb=None).result == "FAIL"

    steps[0].oom, steps[0].result = [], "PASS"
    steps[1].oom = []
    assert acceptance.judge_memory(steps, peaks=None, baseline_gb=None, total_gb=None).result == "SKIP"
    silent = acceptance.judge_memory(steps, peaks={}, baseline_gb=0.0, total_gb=16.38)
    assert silent.result == "PASS" and "no reading" in silent.warnings[0]


# ---------------------------------------------------------------------------
# The run's own folders; only its own files are deleted
# ---------------------------------------------------------------------------


def test_every_process_gets_the_runs_own_data_folders(tmp_path):
    base = {"PATH": "/usr/bin", "OFFLINE_AI_KB_STORE_DIR": "/owner/kb"}
    env = acceptance.run_env(base, tmp_path / "data", comfy_real=False)
    for key in ("OFFLINE_AI_KB_STORE_DIR", "OFFLINE_AI_SESSION_TMP_DIR", "OFFLINE_AI_COMFY_RESULTS_DIR",
                "OFFLINE_AI_IMAGE_STUDIO_TRAIN_RUNS_DIR", "OFFLINE_AI_IMAGE_STUDIO_LORAS_DIR", "TMPDIR"):
        assert Path(env[key]).is_relative_to(tmp_path / "data"), key
        assert Path(env[key]).is_dir()
    assert base["OFFLINE_AI_KB_STORE_DIR"] == "/owner/kb"
    # Real ComfyUI reads only the real LoRA store: it stays, and E-01 checks it.
    real = acceptance.run_env({"PATH": "/usr/bin"}, tmp_path / "data2", comfy_real=True)
    assert "OFFLINE_AI_IMAGE_STUDIO_LORAS_DIR" not in real


def test_only_the_files_the_run_made_are_deleted(tmp_path):
    root = tmp_path / "output"
    (root / "owner").mkdir(parents=True)
    (root / "owner" / "keep.png").write_bytes(b"1")
    (root / "top.png").write_bytes(b"2")
    before = acceptance.snapshot(root)
    (root / "owner" / "new.png").write_bytes(b"3")
    (root / "run" / "deep").mkdir(parents=True)
    (root / "run" / "deep" / "new.png").write_bytes(b"4")
    removed = acceptance.remove_new_files(root, before)
    assert removed == ["owner/new.png", "run/deep/new.png"]
    assert acceptance.snapshot(root) == before
    assert (root / "owner").is_dir() and not (root / "run").exists()


# ---------------------------------------------------------------------------
# The verify scripts: arguments and their reports
# ---------------------------------------------------------------------------


_SAMPLE = """\
==============================================================================
  OFFLINE AI -- Phase 6 (Atelier) offline verification
==============================================================================
  [PASS] P6-01  Offline environment switches
         HF_HUB_OFFLINE=1
  [FAIL] P6-03  Language Teacher: course + lesson
         the lesson has no cards
         (real-hardware follow-up: DV-211)

  [SKIP] P6-08  Peak budget
------------------------------------------------------------------------------
  PHASE 6 OFFLINE VERIFY: FAIL  (1 passed, 1 failed / 3 checks)
  Peak VRAM observed: 14.50GB / 16GB budget
"""


def test_the_verify_reports_are_read_line_by_line():
    checks, verdict, peak = acceptance.parse_verify_output(_SAMPLE)
    assert [(c.check_id, c.mark) for c in checks] == [("P6-01", "PASS"), ("P6-03", "FAIL"), ("P6-08", "SKIP")]
    assert checks[1].name == "Language Teacher: course + lesson"
    assert checks[1].detail == ["the lesson has no cards", "(real-hardware follow-up: DV-211)"]
    assert verdict == "FAIL" and peak == 14.5


@pytest.mark.parametrize("phase", acceptance.PHASES)
def test_each_verify_script_prints_the_lines_that_are_read(phase):
    source = (_REPO_ROOT / "scripts" / f"verify_phase{phase}.py").read_text()
    assert f'PHASE {phase} OFFLINE VERIFY: {{verdict}}' in source
    assert 'print(f"  [{mark}] {r.check_id}  {r.name}")' in source


def test_the_input_files_go_to_their_script(tmp_path):
    inputs = {"verify_phase7": {"clip": "~/in/clip.mp4", "face_source": "/in/face.jpg"}}
    assert acceptance.phase_args("0", inputs, port=8123, outputs=tmp_path) == ["--port", "8123"]
    args = acceptance.phase_args("7", inputs, port=8123, outputs=tmp_path)
    assert args[:2] == ["--out", str(tmp_path / "phase7")]
    assert args[2:] == ["--clip", str(Path("~/in/clip.mp4").expanduser()), "--face-source", "/in/face.jpg"]


def test_phase_1_gets_longer_idle_windows_in_real_mode_only():
    base = {"OFFLINE_AI_SERVICE_IDLE_UNLOAD_S": "60"}
    real = acceptance.phase_env("1", base, real=True)
    assert real["OFFLINE_AI_CHATBOT_IDLE_UNLOAD_S"] == "30" and real["OFFLINE_AI_IDLE_SWEEP_INTERVAL_S"] == "5"
    assert real["OFFLINE_AI_SERVICE_IDLE_UNLOAD_S"] == "60"          # an exported value stays
    assert acceptance.phase_env("1", base, real=False) == base
    assert acceptance.phase_env("2", base, real=True) == base


def test_the_example_inputs_name_only_options_the_scripts_have(tmp_path):
    example = _REPO_ROOT / "scripts" / "acceptance_inputs.example.json"
    inputs = acceptance.load_inputs(example)
    assert inputs
    for script, options in inputs.items():
        source = (_REPO_ROOT / "scripts" / f"{script}.py").read_text()
        for option in options:
            assert f'"--{option.replace("_", "-")}"' in source, (script, option)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"verify_phase4": {}}))
    with pytest.raises(SystemExit):
        acceptance.load_inputs(bad)


def test_the_steps_are_chosen_by_name():
    assert acceptance.parse_steps("7, tour,0") == ["tour", "0", "7"]
    with pytest.raises(SystemExit):
        acceptance.parse_steps("tour,4")


def test_the_report_names_what_failed(tmp_path):
    ok = acceptance.Step("T-01", "The dashboard", seconds=1.2, estimate_gb=0.0, detail=["6 products"])
    bad = acceptance.Step("P6", "verify_phase6.py", seconds=1208.0, peak_gb=15.94, log="verify_phase6.log",
                          checks=[acceptance.Check("P6-03", "Lesson", "FAIL", ["no cards"])])
    bad.fail("exit code 1")
    path = tmp_path / "report.md"
    assert acceptance.write_report(path, header=[("Mode", "mock")], steps=[ok, bad]) == "FAIL"
    text = path.read_text()
    assert "## Verdict: **FAIL** (1 step(s) failed: P6)" in text
    assert "| P6 | verify_phase6.py | FAIL | 1,208 s | 15.94 | – |" in text
    assert "P6-03 failed:" in text and "no cards" in text and "`verify_phase6.log`" in text


def test_the_report_gives_warnings_and_its_unit_without_failing(tmp_path):
    near = acceptance.Step("E-03", "No job ran out of the card's memory", peak_gb=16.2, detail=["the highest"])
    near.warn("the card came within 180 MiB of full")
    path = tmp_path / "report.md"
    assert acceptance.write_report(path, header=[("Mode", "real")], steps=[near]) == "PASS"
    text = path.read_text()
    assert "## Verdict: **PASS**, with 1 warning(s): E-03" in text
    assert "| E-03 | No job ran out of the card's memory | PASS (warning) | 0 s | 16.20 | – |" in text
    assert "- **warning:** the card came within 180 MiB of full" in text
    assert "GB is MiB / 1,000" in text


def test_a_step_that_recovered_from_out_of_memory_shows_its_lines_and_passes(tmp_path):
    step = acceptance.Step("P3", "verify_phase3.py", log="verify_phase3.log")
    acceptance.note_oom(step, ["comfyui.log: Warning: Ran out of memory when regular VAE decoding, retrying with "
                               "tiled VAE decoding."])
    path = tmp_path / "report.md"
    assert acceptance.write_report(path, header=[("Mode", "real")], steps=[step]) == "PASS"
    text = path.read_text()
    assert "## Verdict: **PASS**, with 1 warning(s): P3" in text
    assert "| P3 | verify_phase3.py | PASS (warning) |" in text
    assert "- **warning:** out of memory (1 line(s)): comfyui.log: Warning: Ran out of memory" in text
    assert "Out of memory:" in text


def test_the_report_shows_no_home_folder(tmp_path):
    """The report may be committed to the public repository (Task 9.4)."""
    assert acceptance.shown(_REPO_ROOT / "acceptance_runs" / "x") == "acceptance_runs/x"
    assert acceptance.shown(Path.home() / "inputs" / "a.wav") == "~/inputs/a.wav"


def test_the_suite_talks_only_to_this_machine():
    """Condition 3 of the plan: nothing downloads or contacts the internet."""
    source = (_REPO_ROOT / "scripts" / "acceptance.py").read_text()
    urls = re.findall(r"https?://[^\s\"'`)]+", source)
    assert urls and all(url.startswith("http://127.0.0.1") for url in urls), urls
    assert "--host\", \"127.0.0.1\"" in source


# ---------------------------------------------------------------------------
# A run in mock mode
# ---------------------------------------------------------------------------


def test_a_network_stops_the_strict_run_before_anything_starts(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(acceptance, "default_routes", lambda: ["eth0"])
    code = acceptance.main(["--only", "tour", "--port", str(_free_port()), "--out-root", str(tmp_path)])
    assert code == 2
    (report,) = tmp_path.glob("*/acceptance_report.md")
    text = report.read_text()
    assert "| A-01 | Offline: no network route | FAIL |" in text and "T-01" not in text


def test_the_tour_and_phase_0_pass_in_mock_mode(tmp_path, monkeypatch):
    """The tour in one real server, then verify_phase0.py, each with the run's own folders."""
    monkeypatch.setenv("OFFLINE_AI_EXECUTION_MODE", "mock")
    monkeypatch.delenv("OFFLINE_AI_COMPONENT_MODES", raising=False)
    code = acceptance.main(["--only", "tour,0", "--allow-network", "--port", str(_free_port()),
                            "--out-root", str(tmp_path)])
    (run,) = [p for p in tmp_path.iterdir() if p.is_dir()]
    text = (run / "acceptance_report.md").read_text()
    assert code == 0, text
    assert "## Verdict: **PASS**" in text
    for step in ("T-01", "T-02", "T-03", "T-04", "T-05", "T-06", "T-07", "T-08", "T-09", "P0", "E-01"):
        assert re.search(rf"^\| {step} \| .* \| PASS \|", text, re.M), step
    assert "before: 1 document(s)" in text
    assert (run / "verify_phase0.log").is_file() and (run / "tour_server.log").is_file()
    assert not (run / "data" / "tmp").exists()
    assert str(Path.home()) not in text
