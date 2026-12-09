"""scripts/model_store.py -- the optional machine-local model store.

Off by default (production and other machines keep models in place); with a
store configured, a download lands under the store and a symlink stands at the
path the app reads. Pure filesystem: runs for real in the sandbox.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import model_store


@pytest.fixture()
def repo(tmp_path, monkeypatch):
    """A fake repo root with no store configured."""
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr(model_store, "REPO_ROOT", root)
    monkeypatch.setattr(model_store, "LOCAL_FILE", root / "model_store.local")
    monkeypatch.delenv(model_store.ENV_VAR, raising=False)
    return root


def test_off_by_default_writes_in_place(repo):
    dest = repo / "models" / "a.bin"
    assert model_store.store_root() is None
    assert model_store.place(dest) == dest
    assert dest.parent.is_dir() and not dest.is_symlink()
    assert "off" in model_store.describe()


def test_env_var_redirects_a_file_and_links_it(repo, tmp_path, monkeypatch):
    store = tmp_path / "store"
    monkeypatch.setenv(model_store.ENV_VAR, str(store))
    dest = repo / "engines" / "x" / "w.pt"
    target = model_store.place(dest)
    assert target == store / "engines" / "x" / "w.pt"
    assert dest.is_symlink() and not dest.exists()  # dangling until written
    target.write_bytes(b"abc")
    assert dest.is_file() and dest.read_bytes() == b"abc"
    # placing again is idempotent and returns the same target
    assert model_store.place(dest) == target


def test_local_file_configures_the_store(repo, tmp_path):
    store = tmp_path / "store2"
    (repo / "model_store.local").write_text(f"# comment\n\n{store}\n", encoding="utf-8")
    assert model_store.store_root() == store
    dest = repo / "hf_home" / "hub" / "models--a--b"
    target = model_store.place(dest, is_dir=True)
    assert target == store / "hf_home" / "hub" / "models--a--b" and target.is_dir()
    assert dest.is_symlink() and dest.is_dir()


def test_env_var_wins_over_the_local_file(repo, tmp_path, monkeypatch):
    (repo / "model_store.local").write_text(str(tmp_path / "from-file"), encoding="utf-8")
    monkeypatch.setenv(model_store.ENV_VAR, str(tmp_path / "from-env"))
    assert model_store.store_root() == tmp_path / "from-env"


def test_existing_real_files_and_outside_paths_stay_put(repo, tmp_path, monkeypatch):
    monkeypatch.setenv(model_store.ENV_VAR, str(tmp_path / "store"))
    real = repo / "models" / "old.bin"
    real.parent.mkdir(parents=True)
    real.write_bytes(b"x")
    assert model_store.place(real) == real and not real.is_symlink()
    outside = tmp_path / "elsewhere" / "f.bin"
    assert model_store.place(outside) == outside and not outside.is_symlink()


def test_a_dangling_link_is_missing_and_reused_after_a_wipe(repo, tmp_path, monkeypatch):
    store = tmp_path / "store"
    monkeypatch.setenv(model_store.ENV_VAR, str(store))
    dest = repo / "models" / "w.bin"
    model_store.place(dest).write_bytes(b"x")
    import shutil

    shutil.rmtree(store)  # the container disk was wiped
    assert dest.is_symlink() and not dest.is_file()
    target = model_store.place(dest)  # re-creates the store-side folder
    assert target == store / "models" / "w.bin" and target.parent.is_dir()
    target.write_bytes(b"y")
    assert dest.read_bytes() == b"y"


def test_staging_goes_to_the_store_when_configured(repo, tmp_path, monkeypatch):
    default = repo / "models" / ".download" / "key1"
    assert model_store.staging_dir(default) == default
    monkeypatch.setenv(model_store.ENV_VAR, str(tmp_path / "store"))
    assert model_store.staging_dir(default) == tmp_path / "store" / ".download" / "key1"


def test_the_local_store_file_is_gitignored():
    # model_store.local names a disk on ONE machine; it must never be committed,
    # or every other machine would start redirecting its downloads.
    gitignore = Path(model_store.REPO_ROOT) / ".gitignore"
    lines = [ln.strip() for ln in gitignore.read_text(encoding="utf-8").splitlines()]
    assert "model_store.local" in lines
