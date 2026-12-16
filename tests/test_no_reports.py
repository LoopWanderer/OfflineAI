"""KI-191: libraries that report to their makers are told not to, in every way the app,
its engines and its scripts are started."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from backend import comfy_driver, config
from backend.products.image_studio import subject_train
from scripts import verify_offline_install

ROOT = Path(__file__).resolve().parent.parent
SWITCHES = {"ORT_DISABLE_TELEMETRY": "1", "YOLO_OFFLINE": "true", "NO_ALBUMENTATIONS_UPDATE": "1",
            "ALBUMENTATIONS_NO_TELEMETRY": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


def without_switches():
    return {name: value for name, value in os.environ.items() if name not in SWITCHES}


def test_the_app_switches_the_reports_off_before_anything_can_load_onnxruntime():
    code = ("import os, sys, backend.main\n"
            "from backend import config\n"
            f"print('SET', all(os.environ.get(k) == v for k, v in {SWITCHES!r}.items()), 'onnxruntime' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=without_switches(), capture_output=True, text=True,
                         timeout=120).stdout
    assert "SET True False" in out


def test_a_value_set_outside_does_not_switch_them_on_again(monkeypatch):
    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", "0")
    config.set_offline_env()
    assert os.environ["ORT_DISABLE_TELEMETRY"] == "1"


@pytest.mark.parametrize("script", ["start_offline_ai.sh", "start_offline_ai.bat", "scripts/install_offline.sh",
                                    "scripts/install_offline.bat"])
def test_the_start_and_install_scripts_set_them_before_they_run_python(script):
    text = (ROOT / script).read_text(encoding="utf-8")
    found = dict(re.findall(r"^(?:export |set \")(\w+)=([^\"\n]*)\"?$", text, re.MULTILINE))
    assert {name: found.get(name) for name in SWITCHES} == SWITCHES
    first_use = re.search(r"^(?:uvicorn|exec uvicorn|python -m pip|if ! python -m pip|.*\$\(python -).*$", text, re.MULTILINE)
    assert first_use and text.index("ORT_DISABLE_TELEMETRY") < first_use.start()


@pytest.mark.parametrize("cuda_folders", [[], ["/venv/nvidia/cublas/lib"]], ids=["plain", "with_cuda_folders"])
def test_comfyui_is_started_with_them(monkeypatch, tmp_path, cuda_folders):
    """ReActor loads onnxruntime and ultralytics at every start of ComfyUI."""
    monkeypatch.setattr(comfy_driver, "venv_cuda_lib_dirs", lambda python: cuda_folders)
    (tmp_path / "python").write_text("")
    (tmp_path / "main.py").write_text("")
    started = []

    def popen(command, **kwargs):
        started.append(kwargs.get("env") or dict(os.environ))  # None: it inherits the app's
        raise OSError("not really started")

    server = comfy_driver.ComfyUIManager(python_exe=tmp_path / "python", main_script=tmp_path / "main.py",
                                         popen_factory=popen)
    with pytest.raises(comfy_driver.ComfyServerStartupError):
        server.start()
    assert {name: started[0].get(name) for name in SWITCHES} == SWITCHES


def test_the_trainer_is_started_with_them():
    env = subject_train._trainer_env()
    assert {name: env.get(name) for name in SWITCHES} == SWITCHES


def test_a_script_that_loads_the_apps_engines_gets_them_from_the_app():
    """Scripts run on their own get the switches by importing the app's config."""
    for script in (ROOT / "scripts").glob("*.py"):
        text = script.read_text(encoding="utf-8")
        if re.search(r"^\s*(?:import|from) (?:onnxruntime|faster_whisper|ultralytics|albumentations|insightface)\b", text,
                     re.MULTILINE):
            assert re.search(r"^\s*(?:import|from) backend\b", text, re.MULTILINE), script.name


def test_the_install_check_looks_for_them(monkeypatch):
    monkeypatch.delenv("ORT_DISABLE_TELEMETRY")
    failed = [line.label for line in verify_offline_install.check_offline_env() if not line.ok]
    assert failed == ["env ORT_DISABLE_TELEMETRY=1"]
