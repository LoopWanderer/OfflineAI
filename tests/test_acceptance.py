"""Task 9.1 -- scripts/acceptance.py, the master acceptance suite (mock mode)."""
from __future__ import annotations

import importlib.util
import json
import re
import socket
import sys
from pathlib import Path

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
