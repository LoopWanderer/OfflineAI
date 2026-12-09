"""Task 7.3 mock-mode demo: Video Studio upscale (per-frame Real-ESRGAN).

Run from the repo root:

    python scripts/demo_video_upscale.py

Reproduces the Task-7.3 manual test in the sandbox (`EXECUTION_MODE="mock"`): a
short clip -> every frame upscaled 2x (then 4x), with a genuinely-viewable
before/after pair, capped duration/resolution, honest audio flags, and NO
diffusion base loaded. It drives the exact `/api/video_studio/upscale/*` calls
`frontend/js/video_upscale.js` makes, against the real FastAPI app via
`TestClient` (no server process, no network):

  1. GET  /upscale/caps               print the HARD caps + the expectation line.
  2. Prove BASE-INDEPENDENCE: load an ~11GB Flux base first, then start an
     upscale -- it unloads the Flux base first and runs with ONLY the ~0.5GB
     Real-ESRGAN tool resident (no Wan, no Flux).
  3. POST /upscale                     start the pollable per-frame job.
     poll /upscale/job/{id}            watch per-frame progress + the ETA.
     GET  /upscale/result/{id}/{name}  download the before AND after clips.
  4. Show 2x vs 4x, and the audio + length-truncation honesty flags.

Only the REAL per-frame Real-ESRGAN pass + real ffmpeg extraction/mux +
VRAM/quality are Phase-8 ledger rows (docs/DEFERRED_VERIFICATION.md, DV-264..).
Here every line of plumbing runs for real; the upscaled clip itself is the
Pillow mock (a REAL resize + sharpen of every frame -- not a labelled
placeholder).

Writes each clip to a temp dir and prints the paths.
"""

from __future__ import annotations

import base64
import io
import logging
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(name)s: %(message)s")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from backend import config, idle_policy, model_manager, resource_monitor, session  # noqa: E402

BASE = "/api/video_studio/upscale"


def _clip_data_url(frames: int = 10, w: int = 240, h: int = 160) -> str:
    """A short moving animated WebP -- a drifting diagonal stripe so the
    genuine per-frame resize is easy to see in the before/after pair."""
    imgs = []
    for i in range(frames):
        im = Image.new("RGB", (w, h), (24, 28, 44))
        for x in range(w):
            im.putpixel((x, (i * 14 + x) % h), (240, 150, 60))
        imgs.append(im)
    buf = io.BytesIO()
    imgs[0].save(buf, "WEBP", save_all=True, append_images=imgs[1:], duration=90, loop=0)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


def _wait(client: TestClient, job_id: str, *, timeout: float = 60.0) -> dict:
    deadline = time.time() + timeout
    body = client.get(f"{BASE}/job/{job_id}").json()
    while body["status"] not in ("complete", "error", "cancelled") and time.time() < deadline:
        eta = body.get("eta_seconds")
        print(f"    …{body['phase']} — frame {body['step']}/{body['total_steps']} "
              f"({body['progress'] * 100:4.0f}%)" + (f", ETA ~{eta:.0f}s" if eta else ""))
        time.sleep(0.3)
        body = client.get(f"{BASE}/job/{job_id}").json()
    return body


def _save_clip(client: TestClient, clip: dict, out_dir: Path, tag: str) -> Path:
    dl = client.get(clip["download_url"])
    path = out_dir / f"{tag}_{clip['download_name']}"
    path.write_bytes(dl.content)
    return path


def _run_upscale(client: TestClient, out_dir: Path, tag: str, *, scale: int) -> dict:
    print(f"--- POST /upscale (scale={scale}x) ---")
    r = client.post(BASE, json={"clip": _clip_data_url(), "scale": scale})
    assert r.status_code == 200, (r.status_code, r.text)
    done = _wait(client, r.json()["id"])
    assert done["status"] == "complete", done.get("error")
    before, after = done["clips"][0], done["clips"][1]
    meta = done["meta"]
    before_path = _save_clip(client, before, out_dir, f"{tag}_before")
    after_path = _save_clip(client, after, out_dir, f"{tag}_after")
    swap = meta["model_swap"]
    dims = meta.get("clip", {})
    print(f"  ✓ upscaled clip: {after['mime']}, {meta['processed_frames']}/{meta['source_frames']} "
          f"frames @ {after['fps']}fps, -> {dims.get('width')}x{dims.get('height')} "
          f"({scale}x) -> {after_path.name} ({after_path.stat().st_size} bytes)")
    print(f"    before -> {before_path.name} ({before_path.stat().st_size} bytes)")
    print(f"    base-independent: loaded = {model_manager.get_manager().status()['loaded_models']} "
          f"(unloaded first: {swap['unloaded_others'] or 'nothing'}); est peak "
          f"{meta['est_peak_vram_gb']}GB (margin {meta['vram_margin_gb']}GB < 16GB)")
    print(f"    audio: {meta['audio_note']}"
          + (f"; {meta['truncate_note']}" if meta.get("truncate_note") else "") + "\n")
    return meta



def _wan_warmup_clip() -> str:
    """A tiny animated-WebP clip for the Style render that warms Wan (the
    user-facing Generate mode was removed on 2026-12-08)."""
    import base64 as _b64
    import io as _io

    from PIL import Image as _Image

    frames = [_Image.new("RGB", (160, 120), (i * 40 % 255, 80, 160)) for i in range(4)]
    buf = _io.BytesIO()
    frames[0].save(buf, "WEBP", save_all=True, append_images=frames[1:], duration=100, loop=0)
    return "data:image/webp;base64," + _b64.b64encode(buf.getvalue()).decode()

def main() -> int:
    config.VIDEO_STUDIO_UPSCALE_MOCK_STEP_DELAY_S = 0.05  # visible per-frame ETA

    if getattr(resource_monitor, "_query_gpu_vram_via_pynvml", None) is not None:
        resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # type: ignore
    manager = model_manager.get_manager()
    manager.release_all()
    idle_policy.get_policy().clear()
    session.get_store().wipe_all()

    import backend.main as m

    out_dir = Path(tempfile.mkdtemp(prefix="video_upscale_demo_"))

    with TestClient(m.app) as client:
        print("\n=== Video Studio — per-frame upscale (Real-ESRGAN, mock mode) ===\n")

        caps_body = client.get(f"{BASE}/caps").json()
        caps = caps_body["caps"]
        print("HARD CAPS:")
        print(f"  duration ≤ {caps['max_seconds']}s (≤ {caps['max_frames']} frames)   "
              f"source long edge ≤ {caps['max_edge']}px   scales = {caps['scales']}")
        print(f"  {caps['base']}")
        print(f"  base-independent = {caps['base_independent']}, audio preserved = "
              f"{caps['audio_preserved']}, est peak ≈ {caps['est_peak_vram_gb']}GB "
              f"(margin {caps['vram_margin_gb']}GB < 16GB)")
        print(f"  expectation: \"{caps['expectation']}\"")
        print(f"  capability : {caps_body['capability']['reason']}\n")

        # -- base-independence: a warm Flux base must be gone during the upscale --
        print("--- base-independence: load an ~11GB Flux base, then upscale ---")
        manager.acquire("image_studio", ["image_primary"])
        print(f"  before: loaded = {manager.status()['loaded_models']} "
              f"(est {manager.status()['estimated_vram_gb']}GB)")
        meta = _run_upscale(client, out_dir, "2x", scale=2)
        assert "image_primary" in meta["model_swap"]["unloaded_others"]
        assert manager.status()["loaded_models"] == [config.VIDEO_STUDIO_UPSCALE_KEY]
        assert config.VIDEO_STUDIO_MODEL_KEY not in manager.status()["loaded_models"]
        print("  ✓ the Flux base was unloaded; ONLY the Real-ESRGAN tool is resident "
              "(no Wan, no Flux).\n")

        # -- 4x for comparison ------------------------------------------------
        _run_upscale(client, out_dir, "4x", scale=4)

        # -- also prove it frees a warm EXCLUSIVE Wan base -----------------------
        print("--- also frees a warm EXCLUSIVE Wan base (from a prior render) ---")
        gen = client.post("/api/video_studio/style",
                          json={"clip": _wan_warmup_clip(), "preset": "watercolor", "steps": 3})
        gjid = gen.json()["id"]
        gb = client.get(f"/api/video_studio/job/{gjid}").json()
        while gb["status"] not in ("complete", "error", "cancelled"):
            time.sleep(0.2)
            gb = client.get(f"/api/video_studio/job/{gjid}").json()
        print(f"  Wan resident + exclusive: {manager.exclusive_product()} "
              f"(loaded {manager.status()['loaded_models']})")
        meta = _run_upscale(client, out_dir, "after_wan", scale=2)
        assert config.VIDEO_STUDIO_MODEL_KEY in meta["model_swap"]["unloaded_others"]
        assert manager.exclusive_product() is None
        print("  ✓ the exclusive Wan base was freed; the upscale ran base-independent.\n")

        manager.release_all()
        print(f"Clips written to: {out_dir}")
        print("(mock = a REAL Pillow resize + sharpen of every frame -- not a labelled "
              "placeholder; on the production machine these are real per-frame "
              "Real-ESRGAN mp4s with audio preserved.)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
