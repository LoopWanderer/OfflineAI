"""model_store.py -- an optional, machine-local place for downloaded model files.

The downloaders (scripts/download_all.py, scripts/download_comfy_models.py)
always write a model to the path the app and its engines read. On most machines
that is the end of it. On a machine whose project disk is short of space, a
*model store* on another disk can hold the bytes instead: the file (or a whole
Hugging Face cache folder) is written under the store, and a symlink at the
usual path points to it. The folder layout the app sees never changes.

The store is OFF unless this machine configures it, so the production PC and
any other dev/test machine keep every model in place. Configure it with either

    OFFLINE_AI_MODEL_STORE=/path/on/the/other/disk          (environment), or
    one line with that path in <repo>/model_store.local      (gitignored)

The environment variable wins. Inside the store a model keeps its path relative
to the repo, e.g. <store>/engines/comfyui/ComfyUI/models/loras/x.safetensors.

Rules:
- A file or folder that already exists for real at the usual path stays where it
  is (nothing is moved).
- A path outside the repo is never redirected.
- A symlink left dangling (the store's disk was wiped, e.g. a RunPod container
  disk after a pod restart) reads as missing, so re-running the downloader
  fetches the file again into the store.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ENV_VAR = "OFFLINE_AI_MODEL_STORE"
LOCAL_FILE = REPO_ROOT / "model_store.local"


def store_root() -> Path | None:
    """The configured store folder, or None when downloads stay in place."""
    value = os.environ.get(ENV_VAR, "").strip()
    if not value and LOCAL_FILE.is_file():
        for line in LOCAL_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                value = line
                break
    if not value:
        return None
    return Path(os.path.abspath(os.path.expanduser(value)))


def _absolute(path: Path) -> Path:
    # abspath, not resolve(): a symlink at `path` must stay visible as one.
    return Path(os.path.abspath(path))


def _link_target(link: Path) -> Path:
    target = Path(os.readlink(link))
    return target if target.is_absolute() else _absolute(link.parent / target)


def target_for(path: Path) -> Path:
    """Where the bytes for `path` live: `path` itself, or its place in the store."""
    path = _absolute(path)
    if path.is_symlink():
        return _link_target(path)
    root = store_root()
    if root is None or path.exists():
        return path
    try:
        rel = path.relative_to(REPO_ROOT)
    except ValueError:
        return path
    return root / rel


def place(path: Path, *, is_dir: bool = False) -> Path:
    """Prepare `path` for a download and return where to write it.

    Without a store (or for a path that already exists for real) this returns
    `path`. With a store it creates the store-side parent folders (and the
    folder itself when `is_dir`), puts a symlink at `path` pointing there, and
    returns the store-side path. Write the file to the returned path, not
    through the symlink: renaming onto a symlink replaces the link itself.
    """
    path = _absolute(path)
    target = target_for(path)
    if target == path:
        if is_dir:
            path.mkdir(parents=True, exist_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
        return path
    target.parent.mkdir(parents=True, exist_ok=True)
    if is_dir:
        target.mkdir(parents=True, exist_ok=True)
    if not path.is_symlink():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(target, target_is_directory=is_dir)
    return target


def staging_dir(default: Path) -> Path:
    """A scratch folder for a download in progress: inside the store when one is
    configured (so big files never pass through the project disk), else
    `default`."""
    root = store_root()
    return root / ".download" / default.name if root is not None else default


def describe() -> str:
    root = store_root()
    if root is None:
        return "model store: off (files download into the project folders)"
    return f"model store: {root} (symlinks at the usual paths)"
