"""test_video_studio.py -- the Video Studio page's modes, the shared clip helpers, and
that Wan2.2 is gone.

The Generate mode was removed on 2026-12-08. Wan2.2 left on 2026-12-15 (the owner's
decisions M and N): Virtual Staging's clip is a pan and zoom (test_panzoom.py) and
Style is image filters (test_video_style.py).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import clip_io, config
from backend.products.video_studio import render
from scripts import download_comfy_models

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture()
def client():
    import backend.main as m

    with TestClient(m.app) as c:
        yield c


def test_generate_route_is_gone(client):
    r = client.post("/api/video_studio/generate", json={"mode": "t2v", "prompt": "x"})
    assert r.status_code in (404, 405)


def test_page_has_no_generate_mode(client):
    page = client.get("/pages/video_studio.html").text
    for gone in ('data-mode="t2v"', 'data-mode="i2v"', 'data-mode="v2v"', "vs-generate-panel"):
        assert gone not in page, gone
    for kept in ('data-mode="faceswap"', 'data-mode="upscale"', 'data-mode="style"'):
        assert kept in page, kept


def test_wan_is_out_of_the_app():
    """No model row, no download, no bundle file and no recipe names Wan2.2's files."""
    def is_wan(name: str) -> bool:
        return name.lower().startswith(("wan2", "umt5"))

    assert "video" not in config.MODEL_TABLE
    table_files = [name for spec in config.MODEL_TABLE.values() for name in spec.files]
    assert not [name for name in (*table_files, *config.COMFY_AUX_MODEL_FILES) if is_wan(name)]
    assert not [m.key for m in download_comfy_models.MANIFEST if is_wan(m.name)]
    recipes = list((REPO / "backend" / "products").glob("**/workflows/*.json"))
    assert len(recipes) > 20
    assert not [path.name for path in recipes
                if "wan2" in path.read_text(encoding="utf-8").lower()]


def test_assemble_frames_requires_ffmpeg_when_absent(tmp_path, monkeypatch):
    monkeypatch.setattr(clip_io.shutil, "which", lambda name: None)
    f = tmp_path / "f0.png"
    Image.new("RGB", (16, 16)).save(f)
    with pytest.raises(render.FfmpegMissingError):
        render.assemble_frames_to_mp4([f], fps=24, out_path=tmp_path / "out.mp4")
