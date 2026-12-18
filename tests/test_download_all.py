"""Tests for scripts/download_all.py (Task 0.12 — offline model downloader).

Per dev_phases/01_SANDBOX_WORKFLOW.md §5, download/packaging scripts are
"authored and dry-run-tested" in the sandbox — the real network fetch is
Phase 8. So these tests exercise everything that runs WITHOUT the network:
the phase-accumulation manifest, repo-id validation, the config-path linkage
(downloads must land where the app loads them), and the on-disk integrity
check. The huggingface_hub download path itself is deferred (ledger DV-025).
"""

from __future__ import annotations

import fnmatch
import sys
from pathlib import Path

import pytest

# scripts/ is not a package; put it on the path the same way the scripts do.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import download_all  # noqa: E402

from backend import config  # noqa: E402


# ---------------------------------------------------------------------------
# repo-id validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "repo_id",
    [
        "ggml-org/Qwen2.5-VL-7B-Instruct-GGUF",
        "BAAI/bge-m3",
        "Systran/faster-whisper-large-v3",
        "black-forest-labs/FLUX.1-dev",
    ],
)
def test_valid_repo_ids(repo_id):
    assert download_all.validate_repo_id(repo_id) is True


@pytest.mark.parametrize(
    "repo_id",
    ["no-slash", "/leading", "trailing/", "a/b/c", "spa ce/x", ""],
)
def test_invalid_repo_ids(repo_id):
    assert download_all.validate_repo_id(repo_id) is False


def test_every_manifest_repo_id_is_syntactically_valid():
    for model in download_all.build_manifest():
        assert download_all.validate_repo_id(model.repo_id), model.repo_id


# ---------------------------------------------------------------------------
# phase accumulation
# ---------------------------------------------------------------------------


def test_phase1_has_exactly_the_three_required_models():
    models = download_all.models_for_phase(1)
    keys = {m.key for m in models}
    assert keys == {"vlm", "embeddings", "stt"}
    by_key = {m.key: m for m in models}
    assert by_key["vlm"].repo_id == "ggml-org/Qwen2.5-VL-7B-Instruct-GGUF"
    assert by_key["embeddings"].repo_id == "BAAI/bge-m3"
    assert by_key["stt"].repo_id == "Systran/faster-whisper-large-v3"


def test_phase0_equals_phase1_set_phase1_adds_no_new_models():
    # Phase 1 (Text Hub) rides on the same three Phase-0 models.
    assert {m.key for m in download_all.models_for_phase(0)} == {
        m.key for m in download_all.models_for_phase(1)
    }


def test_phase_sets_are_monotonic():
    prev: set[str] = set()
    for phase in range(0, download_all.MAX_KNOWN_PHASE + 1):
        cur = {m.key for m in download_all.models_for_phase(phase)}
        assert prev <= cur, f"phase {phase} is not a superset of {phase - 1}"
        prev = cur


def test_phase2_extends_with_the_gated_flux_stack():
    p1 = {m.key for m in download_all.models_for_phase(1)}
    p2 = {m.key for m in download_all.models_for_phase(2)}
    assert p1 < p2
    added = p2 - p1
    assert {"image_primary", "image_inpaint"} <= added


def test_negative_phase_rejected():
    with pytest.raises(ValueError):
        download_all.models_for_phase(-1)


def test_high_phase_never_underfetches():
    # A phase beyond the known scaffold still returns the full known set.
    everything = {m.key for m in download_all.build_manifest()}
    assert {m.key for m in download_all.models_for_phase(99)} == everything


# ---------------------------------------------------------------------------
# gated flags + the login/license notes
# ---------------------------------------------------------------------------


def test_phase1_models_are_not_gated():
    # None of the three Phase-1 models need an HF login/license acceptance.
    assert all(not m.gated for m in download_all.models_for_phase(1))


def test_flux_models_are_gated():
    by_key = {m.key: m for m in download_all.build_manifest()}
    assert by_key["image_primary"].gated is True
    assert by_key["image_inpaint"].gated is True


def test_gated_help_text_names_login_and_license_steps():
    text = download_all._gated_help_text()
    assert "login" in text.lower()
    assert "license" in text.lower() or "Agree" in text
    assert "huggingface.co/settings/tokens" in text


# ---------------------------------------------------------------------------
# the critical linkage: downloads land where the app loads them
# ---------------------------------------------------------------------------


def test_vlm_gguf_targets_match_config_paths():
    vlm = {m.key: m for m in download_all.build_manifest()}["vlm"]
    assert vlm.kind == "gguf_files"
    assert vlm.dest_dir == config.MODELS_GGUF_DIR
    targets = {vlm.dest_dir / gf.local_name for gf in vlm.gguf_files}
    # Exactly the two paths vlm.py loads (config.VLM_BACKBONE_PATH / MMPROJ).
    assert targets == {config.VLM_BACKBONE_PATH, config.VLM_MMPROJ_PATH}


def test_mmproj_has_filename_fallback_candidates():
    vlm = {m.key: m for m in download_all.build_manifest()}["vlm"]
    mmproj = next(gf for gf in vlm.gguf_files if "mmproj" in gf.local_name)
    # The published mmproj name is uncertain — the fetch tries several.
    assert len(mmproj.repo_candidates) >= 2
    assert config.VLM_MMPROJ_PATH.name in mmproj.repo_candidates


def test_bge_and_whisper_snapshot_into_the_shared_hf_home():
    by_key = {m.key: m for m in download_all.build_manifest()}
    for key in ("embeddings", "stt"):
        model = by_key[key]
        assert model.kind == "hf_snapshot"
        assert model.hf_home == config.HF_HOME_DIR


def test_bge_m3_leaves_its_unused_onnx_copy_out(tmp_path, monkeypatch):
    """KI-300 (the owner's answer CS): the Knowledge Base loads bge-m3's PyTorch
    weights with sentence-transformers; the repo's ONNX copy (onnx/, 2.27 GB)
    is never read, so the snapshot leaves it out."""
    model = {m.key: m for m in download_all.build_manifest(hf_home_dir=tmp_path / "hf")}["embeddings"]
    assert model.ignore_patterns == ("onnx/*",)

    calls = []

    class FakeHub:
        def snapshot_download(self, **kwargs):
            calls.append(kwargs)
            return str(tmp_path / "snapshot")

    monkeypatch.setattr(download_all.model_store, "place", lambda path, is_dir=False: path)
    download_all._download_snapshot(FakeHub(), model)
    assert calls[0]["repo_id"] == "BAAI/bge-m3"
    assert calls[0]["ignore_patterns"] == ["onnx/*"]

    # huggingface_hub filters the repo's paths with fnmatch, as here.
    def ignored(name):
        return any(fnmatch.fnmatch(name, p) for p in calls[0]["ignore_patterns"])

    for left_out in ("onnx/model.onnx", "onnx/model.onnx_data", "onnx/tokenizer.json"):
        assert ignored(left_out)
    for kept in ("pytorch_model.bin", "config.json", "modules.json", "tokenizer.json",
                 "sentencepiece.bpe.model", "1_Pooling/config.json"):
        assert not ignored(kept)


def test_no_ignore_pattern_leaves_out_a_file_the_check_needs():
    """An ignore pattern must never drop a file that `--check-only` looks for."""
    for model in download_all.build_manifest():
        for sentinel in model.sentinels or ():
            for name in sentinel.names:
                assert not any(fnmatch.fnmatch(name, p) for p in model.ignore_patterns or ()), (model.key, name)


def test_dir_overrides_flow_into_targets(tmp_path):
    gguf = tmp_path / "gg"
    hf = tmp_path / "hf"
    manifest = download_all.build_manifest(models_gguf_dir=gguf, hf_home_dir=hf)
    by_key = {m.key: m for m in manifest}
    assert by_key["vlm"].dest_dir == gguf
    assert by_key["embeddings"].hf_home == hf


# ---------------------------------------------------------------------------
# integrity check core (pure filesystem — runs for real in the sandbox)
# ---------------------------------------------------------------------------


def _write(path: Path, size: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\0" * size)
    return path


def test_check_expectation_pass_fail_missing(tmp_path):
    present = _write(tmp_path / "a.bin", 100)
    exps = [
        download_all.FileExpectation("present-ok", 100, 100, path=present),
        download_all.FileExpectation("present-too-small", 200, 200, path=present),
        download_all.FileExpectation("absent", 100, 100, path=tmp_path / "missing.bin"),
    ]
    results = {r.label: r for r in download_all.check_expectations(exps)}
    assert results["present-ok"].ok is True
    assert results["present-ok"].actual_bytes == 100
    assert results["present-too-small"].ok is False
    assert "too small" in results["present-too-small"].detail
    assert results["absent"].ok is False
    assert results["absent"].actual_bytes is None
    assert results["absent"].detail == "missing"


def test_check_expectation_glob_matches_snapshot_layout(tmp_path):
    repo_dir = download_all.hf_cache_repo_dir(tmp_path, "BAAI/bge-m3")
    _write(repo_dir / "snapshots" / "deadbeef" / "pytorch_model.bin", 50)
    exp = download_all.FileExpectation(
        "bge-sentinel", 50, 50,
        glob_root=repo_dir,
        glob_patterns=("snapshots/*/model.safetensors", "snapshots/*/pytorch_model.bin"),
    )
    (result,) = download_all.check_expectations([exp])
    assert result.ok is True  # falls through to the second (matching) pattern


def test_hf_cache_repo_dir_layout(tmp_path):
    assert download_all.hf_cache_repo_dir(tmp_path, "BAAI/bge-m3") == (
        tmp_path / "hub" / "models--BAAI--bge-m3"
    )


def test_expectations_for_gguf_uses_config_paths():
    vlm = {m.key: m for m in download_all.build_manifest()}["vlm"]
    exps = download_all.expectations_for(vlm)
    paths = {e.path for e in exps}
    assert paths == {config.VLM_BACKBONE_PATH, config.VLM_MMPROJ_PATH}


def test_expectations_for_snapshot_globs_the_cache():
    stt = {m.key: m for m in download_all.build_manifest()}["stt"]
    (exp,) = download_all.expectations_for(stt)
    assert exp.glob_root == download_all.hf_cache_repo_dir(
        config.HF_HOME_DIR, "Systran/faster-whisper-large-v3"
    )
    assert any("model.bin" in p for p in exp.glob_patterns)


def test_run_integrity_check_all_missing_in_sandbox(tmp_path, monkeypatch):
    # With no weights on disk the check must report that honestly (not a fake
    # pass), and never raise. Point the caches at empty temp dirs so the test
    # stays hermetic on a machine where the real models ARE downloaded.
    monkeypatch.setattr(download_all.config, "MODELS_GGUF_DIR", tmp_path / "models_gguf")
    monkeypatch.setattr(download_all.config, "HF_HOME_DIR", tmp_path / "hf_home")
    ok, results = download_all.run_integrity_check(download_all.models_for_phase(1))
    assert ok is False
    assert results and all(not r.ok for r in results)


def test_run_integrity_check_passes_with_fabricated_files(tmp_path, monkeypatch):
    # Build the manifest against temp dirs and fabricate correctly-sized files
    # so the whole check goes green end-to-end (sizes shrunk via a patched
    # manifest so we don't write multi-GB fixtures).
    gguf = tmp_path / "models_gguf"
    hf = tmp_path / "hf_home"

    vlm = download_all.ModelDownload(
        key="vlm", title="t", repo_id="ggml-org/Qwen2.5-VL-7B-Instruct-GGUF",
        kind="gguf_files", phase_introduced=0, license="x", dest_dir=gguf,
        gguf_files=(
            download_all.GgufFile("backbone.gguf", ("backbone.gguf",), 10, 10),
            download_all.GgufFile("mmproj.gguf", ("mmproj.gguf",), 5, 5),
        ),
    )
    emb = download_all.ModelDownload(
        key="embeddings", title="t", repo_id="BAAI/bge-m3", kind="hf_snapshot",
        phase_introduced=0, license="x", hf_home=hf,
        sentinels=(download_all.SnapshotSentinel(("pytorch_model.bin",), 8, 8),),
    )
    _write(gguf / "backbone.gguf", 10)
    _write(gguf / "mmproj.gguf", 5)
    _write(
        download_all.hf_cache_repo_dir(hf, "BAAI/bge-m3")
        / "snapshots" / "rev" / "pytorch_model.bin",
        8,
    )
    ok, results = download_all.run_integrity_check([vlm, emb])
    assert ok is True
    assert len(results) == 3 and all(r.ok for r in results)


# ---------------------------------------------------------------------------
# Stage 3-5 engines (KI-085): repo_files entries + their app paths
# ---------------------------------------------------------------------------


def test_repo_files_expectations_check_each_exact_path(tmp_path):
    a, b = tmp_path / "x" / "a.pt", tmp_path / "y" / "b.pt"
    model = download_all.ModelDownload(
        key="k", title="t", repo_id="org/repo", kind="repo_files", phase_introduced=5,
        license="x", files=(download_all.RepoFile("a.pt", a, 10, 10),
                            download_all.RepoFile("sub/b.pt", b, 4, 4)),
    )
    _write(a, 10)
    ok, results = download_all.run_integrity_check([model])
    assert ok is False and [r.ok for r in results] == [True, False]
    _write(b, 4)
    assert download_all.run_integrity_check([model])[0] is True
    plan = download_all.format_plan(5, [model])
    assert "sub/b.pt" in plan and str(b) in plan


def test_engine_models_land_where_the_app_loads_them():
    by_key = {m.key: m for m in download_all.build_manifest()}
    assert "rvc_assets" not in by_key  # Convert Voice (RVC) was removed on 2026-12-12
    # Image-to-3D (TripoSR) was removed on 2026-12-12: its files left the manifest,
    # and Phase 4 adds nothing.
    assert not set(by_key) & {"triposr", "triposr_dino"}
    assert not any(m.phase_introduced == 4 for m in by_key.values())
    assert by_key["fluxgym_t5"].files[0].dest == config.FLUXGYM_T5XXL
    assert by_key["music"].repo_id == config.AUDIO_STUDIO_ACE_MODEL_ID
    assert by_key["xtts"].ignore_patterns == ("samples/*", "dvae.pth")  # coqui-tts' own list
    # ACE-Step reads <checkpoint dir>/models--org--name; the default dir is HF_HOME/hub
    assert Path(config.AUDIO_STUDIO_ACE_CHECKPOINT_DIR) == by_key["music"].hf_home / "hub"
    assert {by_key[k].phase_introduced for k in ("xtts", "music")} == {5}


def test_real_run_skips_scaffold_entries(monkeypatch, capsys):
    # The Phase-2 Flux placeholders would fetch whole bf16 repos; the real
    # ComfyUI files come from download_comfy_models.py.
    fetched = []
    monkeypatch.setattr(download_all, "enable_network", lambda: None)
    monkeypatch.setattr(download_all, "download_model", lambda m: fetched.append(m.key))
    monkeypatch.setattr(download_all, "run_integrity_check", lambda models: (True, []))
    rc = download_all.main(["--phase", "2", "--only", "image_primary", "--only", "fluxgym_t5"])
    assert rc == 0 and fetched == ["fluxgym_t5"]
    assert "skipping (image_primary)" in capsys.readouterr().out


def test_check_only_does_not_fail_on_scaffold_entries(capsys):
    # Nothing would ever fetch the placeholders, so --check-only must not
    # report them as missing (it did, while the real run skipped them).
    rc = download_all.main(["--phase", "2", "--check-only", "--only", "image_primary",
                            "--only", "image_inpaint"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "[SKIP] image_primary" in out and "[SKIP] image_inpaint" in out
    assert "[FAIL]" not in out
    assert [m.key for m in download_all.checked_models(download_all.models_for_phase(2))] \
        == [m.key for m in download_all.models_for_phase(2) if not m.scaffold]


# ---------------------------------------------------------------------------
# CLI behavior
# ---------------------------------------------------------------------------


def test_dry_run_returns_zero_and_lists_all_repos(capsys):
    rc = download_all.main(["--phase", "2", "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    for repo in (
        "ggml-org/Qwen2.5-VL-7B-Instruct-GGUF",
        "BAAI/bge-m3",
        "Systran/faster-whisper-large-v3",
        "black-forest-labs/FLUX.1-dev",
    ):
        assert repo in out
    assert "GATED" in out
    assert "huggingface.co/settings/tokens" in out  # the gated help block


def test_dry_run_does_not_import_huggingface_hub(capsys, monkeypatch):
    # The sandbox-safe path must never touch huggingface_hub (not installed).
    # KI-143: start from a sys.modules without it, so the check holds whatever
    # ran before (a test that imports transformers pulls it in).
    for name in [m for m in sys.modules if m == "huggingface_hub" or m.startswith("huggingface_hub.")]:
        monkeypatch.delitem(sys.modules, name)
    download_all.main(["--phase", "1", "--dry-run"])
    assert "huggingface_hub" not in sys.modules


def test_check_only_reports_failure_in_sandbox(capsys, tmp_path):
    # Empty folders, not the repo's own: on a machine that has downloaded the
    # models, the real models_gguf/ and hf_home/ pass the check (KI-117).
    rc = download_all.main([
        "--phase", "1", "--check-only",
        "--models-dir", str(tmp_path / "models_gguf"),
        "--hf-home", str(tmp_path / "hf_home"),
    ])
    assert rc == 1  # nothing downloaded in these folders
    assert "Integrity check" in capsys.readouterr().out


def test_only_filter_restricts_to_named_keys():
    parser = download_all.build_arg_parser()
    args = parser.parse_args(["--phase", "1", "--only", "vlm"])
    models = download_all.select_models(args)
    assert [m.key for m in models] == ["vlm"]


def test_only_unknown_key_raises_systemexit():
    parser = download_all.build_arg_parser()
    args = parser.parse_args(["--phase", "1", "--only", "does_not_exist"])
    with pytest.raises(SystemExit):
        download_all.select_models(args)


def test_enable_network_flips_switches_only_when_called(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    download_all.enable_network()
    import os
    assert os.environ["HF_HUB_OFFLINE"] == "0"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "0"
    assert os.environ["HF_HOME"] == str(config.HF_HOME_DIR)


def test_human_readable_sizes():
    assert download_all.human(0) == "0B"
    assert download_all.human(1500).endswith("KB")
    assert download_all.human(5_000_000_000).endswith("GB")
    assert download_all.human(None) == "?"


def test_phase_2_fetches_the_tokenizers_kohya_loads_by_hub_id():
    """KI-166: kohya's FLUX trainer loads the CLIP-L and T5 tokenizers by hub id
    (sd-scripts library/strategy_flux.py), with the app's HF_HOME and offline
    mode. Without them in the shared cache every training run fails at start."""
    by_key = {m.key: m for m in download_all.models_for_phase(2)}
    clip, t5 = by_key["fluxgym_clip_tokenizer"], by_key["fluxgym_t5_tokenizer"]
    assert clip.repo_id == "openai/clip-vit-large-patch14"
    assert t5.repo_id == "google/t5-v1_1-xxl"
    for entry, needed in ((clip, {"vocab.json", "merges.txt", "tokenizer_config.json"}),
                          (t5, {"spiece.model", "tokenizer_config.json"})):
        assert entry.kind == "hf_snapshot" and not entry.gated and not entry.scaffold
        assert entry.hf_home == config.HF_HOME_DIR  # the cache the trainer inherits
        # tokenizer files only: never the multi-GB weights next to them
        assert needed <= set(entry.allow_patterns)
        assert not any(p.endswith((".bin", ".safetensors", ".msgpack", ".h5")) for p in entry.allow_patterns)


# --- the invitations' font, which isn't on Hugging Face (KI-203) -------------


def _invitation_font(tmp_path, content: bytes):
    import dataclasses
    import hashlib

    entry = next(m for m in download_all.build_manifest() if m.key == "invitation_fonts")
    assert entry.phase_introduced == 6 and "Open Font License" in entry.license
    assert entry.files[0].url.startswith("https://raw.githubusercontent.com/notofonts/noto-cjk/")
    file = dataclasses.replace(entry.files[0], dest=tmp_path / "fonts" / "Noto.ttc", min_bytes=1,
                               sha256=hashlib.sha256(content).hexdigest())
    return dataclasses.replace(entry, files=(file,)), file.dest


def test_the_invitation_font_is_fetched_without_hugging_face(tmp_path, monkeypatch):
    import io
    import urllib.request

    entry, dest = _invitation_font(tmp_path, b"the font")
    monkeypatch.setattr(download_all, "_require_huggingface_hub", lambda: pytest.fail("not needed"))
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b"the font"))
    download_all.download_model(entry)
    assert dest.read_bytes() == b"the font"
    assert [p.name for p in dest.parent.iterdir()] == ["Noto.ttc"]


def test_a_changed_font_file_is_not_installed(tmp_path, monkeypatch):
    import io
    import urllib.request

    entry, dest = _invitation_font(tmp_path, b"the font")
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b"something else"))
    with pytest.raises(SystemExit, match="isn't the expected file"):
        download_all.download_model(entry)
    assert not dest.exists()
