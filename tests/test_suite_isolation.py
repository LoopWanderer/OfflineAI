"""KI-151: the suite never works in the app's real runtime folders."""

from __future__ import annotations

import os
import subprocess
import sys

from backend import config, session

REAL_FOLDERS = (
    config.BASE_DIR / "session_tmp",
    config.KNOWLEDGE_BASE_DIR / "store",
    config.BASE_DIR / "training_runs",
    config.PRODUCTS_DIR / "image_studio" / "loras",
    config.BASE_DIR / "engines",
)


def _inside_a_real_folder(path):
    return any(path == real or real in path.parents for real in REAL_FOLDERS)


def test_every_runtime_folder_is_a_throwaway_one():
    for path in (
        config.SESSION_TMP_DIR,
        config.COMFY_RESULTS_DIR,
        session.get_store().tmp_root,
        config.KB_STORE_DIR,
        config.KB_INDEX_DIR,
        config.KB_ORIGINALS_DIR,
        config.KB_SIGLIP_FAISS_PATH,
        config.IMAGE_STUDIO_TRAIN_RUNS_DIR,
        config.IMAGE_STUDIO_LORAS_DIR,
        config.COMFY_LOG,
    ):
        assert not _inside_a_real_folder(path), path


def test_without_the_redirect_the_folders_default_to_the_repo():
    """The defaults the app itself runs with didn't move."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("OFFLINE_AI_")}
    code = ("from backend import config as c; "
            "print(c.SESSION_TMP_DIR, c.KB_STORE_DIR, c.KB_INDEX_DIR, sep='\\n')")
    out = subprocess.run([sys.executable, "-c", code], cwd=str(config.BASE_DIR), env=env,
                         capture_output=True, text=True, check=True).stdout.splitlines()
    store = config.KNOWLEDGE_BASE_DIR / "store"
    assert out[-3:] == [str(config.BASE_DIR / "session_tmp"), str(store), str(store / "index")]
