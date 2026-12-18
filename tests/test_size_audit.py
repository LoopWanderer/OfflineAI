"""Task 9.2: scripts/size_audit.py reports what the install takes, and deletes nothing.

The audit runs here on a small made-up install in a temporary folder; big
files are sparse, so they take no room.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

_SPEC = importlib.util.spec_from_file_location("size_audit", _REPO_ROOT / "scripts" / "size_audit.py")
size_audit = importlib.util.module_from_spec(_SPEC)
sys.modules["size_audit"] = size_audit
_SPEC.loader.exec_module(size_audit)  # type: ignore[union-attr]

MB = 1_000_000
SITE = "lib/python3.12/site-packages"
COMFY = size_audit.COMFY_MODELS


def _file(root: Path, rel: str, size: int, fill: bytes = b"") -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        if fill:
            fh.write(fill)
        fh.truncate(size)  # sparse past what was written
    return path


def _link(root: Path, rel: str, target: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(target, path)


@pytest.fixture()
def install(tmp_path):
    root = tmp_path / "OfflineAI"
    _file(root, "backend/config.py", 10)
    # ComfyUI: a downloader's file, one nobody lists, and the same LoRA twice
    _file(root, f"{COMFY}/unet/flux1-dev-fp8.safetensors", 12 * MB)
    _file(root, f"{COMFY}/unet/old_base.safetensors", 11 * MB)
    _file(root, f"{COMFY}/loras/a_copy.safetensors", 60 * MB, b"same")
    _file(root, f"{COMFY}/loras/b_copy.safetensors", 60 * MB, b"same")
    # the Hugging Face cache: bge-m3 with an ONNX copy, and a blob nothing points to
    hub = "hf_home/hub/models--BAAI--bge-m3"
    _file(root, f"{hub}/blobs/aaa", 70 * MB, b"pt")
    _file(root, f"{hub}/blobs/bbb", 65 * MB, b"onnx")
    _file(root, f"{hub}/blobs/ccc", 3 * MB, b"old")
    _link(root, f"{hub}/snapshots/rev1/pytorch_model.bin", "../../blobs/aaa")
    _link(root, f"{hub}/snapshots/rev1/onnx/model.onnx_data", "../../../blobs/bbb")
    _file(root, "hf_home/token", 37, b"not to be read").chmod(0)
    # two Python environments with the same library
    for env in ("env", "engines/comfyui/venv"):
        _file(root, f"{env}/{SITE}/torch/version.py", 0).write_text("cuda: Optional[str] = '13.2'\n")
        _file(root, f"{env}/{SITE}/nvidia/cublas/lib/libcublas.so", 20 * MB, b"cublas")
        _file(root, f"{env}/{SITE}/somepkg/tests/test_big.py", 11 * MB)
    # a source tree only a build uses, and a training run
    _file(root, "engines/llama_cpp/src/build/ggml.o", 5 * MB)
    _file(root, "engines/llama_cpp/llama-server", 1 * MB)
    _file(root, "training_runs/run1/lora.safetensors", 12 * MB)
    return root


def _snapshot(root: Path):
    return sorted((p.relative_to(root).as_posix(), p.lstat().st_size) for p in root.rglob("*"))


@pytest.fixture()
def report(install):
    before = _snapshot(install)
    r = size_audit.audit(install, None)
    assert _snapshot(install) == before  # nothing deleted or changed
    return r


# ---------------------------------------------------------------------------
# What it finds
# ---------------------------------------------------------------------------


def test_each_file_is_counted_once_and_blobs_count_under_their_model(report, install):
    parts = {c["component"]: c["bytes"] for c in report["components"]}
    assert parts["Hugging Face cache (hf_home)"] == 70 * MB + 65 * MB + 3 * MB + 37
    assert report["total_bytes"] == sum(parts.values())
    bge = next(m for m in report["models"] if m["key"] == "embeddings")
    assert bge["present"] and bge["on_disk_bytes"] == 70 * MB + 65 * MB
    assert bge["jobs"] == ["embeddings"]


def test_a_downloader_s_file_is_matched_and_given_its_job(report):
    fp8 = next(m for m in report["models"] if m["key"] == "flux_fp8")
    assert fp8["present"] and fp8["on_disk_bytes"] == 12 * MB
    assert fp8["jobs"] == ["image_primary"] and "MODEL_TABLE" in fp8["named_by"]
    assert any(j["job"] == "image_primary" and "flux1-dev-fp8.safetensors" in j["files"] for j in report["jobs"])


def test_files_no_downloader_lists_and_copies_are_flagged(report):
    listed = {x["path"] for x in report["not_listed"]}
    assert f"{COMFY}/unet/old_base.safetensors" in listed
    assert report["copies"] == [{"paths": [f"{COMFY}/loras/a_copy.safetensors", f"{COMFY}/loras/b_copy.safetensors"],
                                 "bytes": 60 * MB}]


def test_the_cache_s_onnx_copy_and_its_loose_blob_are_flagged(report):
    onnx = [x for x in report["second_formats"] if "ONNX" in x["why"]]
    assert onnx and onnx[0]["entry"] == "embeddings" and onnx[0]["bytes"] == 65 * MB
    assert report["orphan_blobs"] == [{"path": "hf_home/hub/models--BAAI--bge-m3/blobs/ccc", "bytes": 3 * MB}]


def test_the_python_environments_their_shared_libraries_and_test_folders(report):
    envs = {e["env"]: e for e in report["envs"]}
    assert envs["the app"]["torch_cuda"] == "13.2" and envs["the app"]["nvidia_bytes"] == 20 * MB
    assert envs["ComfyUI"]["tests_bytes"] == 11 * MB
    assert report["shared_envs"] == [{"envs": ["the app", "ComfyUI"], "bytes": 20 * MB + 11 * MB,
                                      "packages": ["nvidia", "somepkg"]}]


def test_a_build_only_folder_runtime_data_and_the_login_are_reported(report):
    assert [x["path"] for x in report["build_only"]] == ["engines/llama_cpp/src"]
    assert {"path": "training_runs", "bytes": 12 * MB} in report["runtime"]
    assert report["secrets"] == ["hf_home/token"]  # named, never opened (it can't be read here)


def test_what_could_go_lists_each_candidate_once_largest_first(report):
    found = size_audit.candidates(report)
    sizes = [c["bytes"] for c in found]
    assert sizes == sorted(sizes, reverse=True)
    whats = " | ".join(c["what"] for c in found)
    for part in ("old_base.safetensors", "a_copy.safetensors", "onnx/model.onnx_data", "blobs/ccc",
                 "engines/llama_cpp/src", "training_runs", "the app and ComfyUI"):
        assert part in whats, part
    assert not [c for c in found if "token" in c["what"]]


def test_the_report_reads_on_its_own_and_names_no_absolute_path(report, install):
    text = size_audit.markdown(report)
    for heading in ("## Totals", "## By part", "## By job", "## Model files", "## Flagged",
                    "## What could go: for the owner to decide"):
        assert heading in text, heading
    assert "nothing was deleted" in text.lower()
    assert str(install) not in text and str(install.parent) not in text
    assert f"# Size audit of `{install.name}`" in text


# ---------------------------------------------------------------------------
# The real downloaders and MODEL_TABLE
# ---------------------------------------------------------------------------


def test_every_downloader_entry_gets_a_job():
    config = size_audit.load_config()
    entries = size_audit.comfy_entries(config) + size_audit.hub_entries(config)
    size_audit.assign_jobs(entries, config)
    no_job = [e.key for e in entries if not e.jobs and e.key not in size_audit.HUB_JOBS]
    assert no_job == []
    assert {j for e in entries for j in e.jobs} <= set(config.MODEL_TABLE)
    # every ComfyUI file is named by MODEL_TABLE, a recipe, the code, or the node pack that loads it
    assert [e.key for e in entries if e.source == "comfy" and not e.named_by] == []


def test_the_lean_core_and_full_suite_follow_their_definition(report):
    parts = {x["part"] for x in report["lean_parts"]}
    assert "The app's Python (env)" in parts and "embeddings: `models--BAAI--bge-m3`" in parts
    assert any("flux1-dev-fp8.safetensors" in p for p in parts)
    assert report["lean_core_bytes"] == sum(x["bytes"] for x in report["lean_parts"])
    # the full suite leaves out runtime data and adds the optional packs' estimates
    assert report["full_suite_bytes"] == report["total_bytes"] - report["runtime_bytes"] \
        + report["packs_not_installed_bytes"]
    assert report["packs_not_installed_bytes"] > 10 * 1_000_000_000


# ---------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------


def test_the_command_writes_the_report_and_its_figures(install, tmp_path, capsys):
    out, js = tmp_path / "size.md", tmp_path / "size.json"
    assert size_audit.main(["--root", str(install), "--out", str(out), "--json", str(js), "--no-home"]) == 0
    assert out.read_text(encoding="utf-8").startswith("# Size audit of `OfflineAI`")
    assert json.loads(js.read_text(encoding="utf-8"))["root"] == "OfflineAI"
    assert "the whole install:" in capsys.readouterr().out


def test_a_folder_that_isn_t_an_install_exits_2(tmp_path, capsys):
    assert size_audit.main(["--root", str(tmp_path), "--no-home"]) == 2
    assert "is not an install of the app" in capsys.readouterr().out


def test_a_report_that_can_t_be_written_exits_2(install, tmp_path, capsys):
    blocker = tmp_path / "a_file"
    blocker.write_text("x", encoding="utf-8")
    assert size_audit.main(["--root", str(install), "--out", str(blocker / "r.md"), "--no-home"]) == 2
    assert "can't write the report" in capsys.readouterr().out
