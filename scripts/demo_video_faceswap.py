"""Task 7.2 mock-mode demo: Video Studio face swap (per-frame ReActor).

Run from the repo root:

    python scripts/demo_video_faceswap.py

Reproduces the Task-7.2 manual test in the sandbox (`EXECUTION_MODE="mock"`): a
source face + a short clip -> the face swapped onto the subject on every frame,
holding across frames without flicker, with the original audio preserved and
NO diffusion base loaded. It drives the exact `/api/video_studio/faceswap/*`
calls `frontend/js/video_faceswap.js` makes, against the real FastAPI app via
`TestClient` (no server process, no network):

  1. GET  /faceswap/caps               print the HARD caps + the expectation line.
  2. Prove BASE-INDEPENDENCE: load an ~11GB Flux base first, then start a swap —
     it unloads the Flux base first and runs with ONLY the ~2GB ReActor tool
     resident (no Wan, no Flux).
  3. POST /faceswap                     start the pollable per-frame job.
     poll /faceswap/job/{id}            watch per-frame progress + the ETA.
     GET  /faceswap/result/{id}/{name}  download the swapped clip.
  4. Show restore ON vs OFF, and the audio + resolution honesty flags.

Only the REAL ReActor per-frame swap + real audio remux + VRAM/quality are
Phase-8 ledger rows (docs/DEFERRED_VERIFICATION.md, DV-259..). Here every line of
plumbing runs for real; the swapped clip itself is the Pillow mock (the source
face composited onto a consistent tracked region of every frame).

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

BASE = "/api/video_studio/faceswap"


def _face_data_url(w: int = 320, h: int = 320) -> str:
    """A little synthetic 'face' so the mock composite is recognisable."""
    im = Image.new("RGB", (w, h), (60, 40, 40))
    for x in range(w):
        for y in range(h):
            if (x - w // 2) ** 2 + (y - h // 2) ** 2 < (w // 3) ** 2:
                im.putpixel((x, y), (235, 200, 170))
            if (x - w // 2) ** 2 + (y - int(h * 0.42)) ** 2 < (w // 12) ** 2:
                im.putpixel((x, y), (40, 40, 60))  # eyes-ish
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _clip_data_url(frames: int = 12, w: int = 480, h: int = 320) -> str:
    """A short moving animated WebP so the swapped face clearly holds while the
    background pans (the no-flicker demo)."""
    imgs = []
    for i in range(frames):
        im = Image.new("RGB", (w, h), (24, 28, 44))
        for x in range(w):
            im.putpixel((x, (i * 20 + x) % h), (240, 120, 60))  # a drifting diagonal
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


def _run_swap(client: TestClient, out_dir: Path, tag: str, *, restore: bool) -> dict:
    print(f"--- POST /faceswap (restore={restore}) ---")
    r = client.post(BASE, json={
        "source_image": _face_data_url(), "clip": _clip_data_url(), "restore": restore,
    })
    assert r.status_code == 200, (r.status_code, r.text)
    done = _wait(client, r.json()["id"])
    assert done["status"] == "complete", done.get("error")
    clip = done["clips"][0]
    meta = done["meta"]
    path = _save_clip(client, clip, out_dir, tag)
    swap = meta["model_swap"]
    dims = meta.get("clip", {})
    print(f"  ✓ swapped clip: {clip['mime']}, {meta['processed_frames']}/{meta['source_frames']} "
          f"frames @ {clip['fps']}fps, {dims.get('width')}x{dims.get('height')} -> {path.name} "
          f"({path.stat().st_size} bytes)")
    print(f"    base-independent: loaded = {model_manager.get_manager().status()['loaded_models']} "
          f"(unloaded first: {swap['unloaded_others'] or 'nothing'}); est peak "
          f"{meta['est_peak_vram_gb']}GB (margin {meta['vram_margin_gb']}GB < 16GB)")
    print(f"    audio: {meta['audio_note']}; restore={meta['restored']}"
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
    config.VIDEO_STUDIO_FACESWAP_MOCK_STEP_DELAY_S = 0.06  # visible per-frame ETA

    if getattr(resource_monitor, "_query_gpu_vram_via_pynvml", None) is not None:
        resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # type: ignore
    manager = model_manager.get_manager()
    manager.release_all()
    idle_policy.get_policy().clear()
    session.get_store().wipe_all()

    import backend.main as m

    out_dir = Path(tempfile.mkdtemp(prefix="video_faceswap_demo_"))

    with TestClient(m.app) as client:
        print("\n=== Video Studio — per-frame face swap (ReActor, mock mode) ===\n")

        caps_body = client.get(f"{BASE}/caps").json()
        caps = caps_body["caps"]
        print("HARD CAPS:")
        print(f"  duration ≤ {caps['max_seconds']}s (≤ {caps['max_frames']} frames)   "
              f"long edge ≤ {caps['max_edge']}px")
        print(f"  {caps['base']}")
        print(f"  base-independent = {caps['base_independent']}, audio preserved = "
              f"{caps['audio_preserved']}, est peak ≈ {caps['est_peak_vram_gb']}GB "
              f"(margin {caps['vram_margin_gb']}GB < 16GB)")
        print(f"  expectation: \"{caps['expectation']}\"")
        print(f"  capability : {caps_body['capability']['reason']}\n")

        # -- base-independence: a warm Flux base must be gone during the swap ------
        print("--- base-independence: load an ~11GB Flux base, then swap ---")
        manager.acquire("image_studio", ["image_primary"])
        print(f"  before: loaded = {manager.status()['loaded_models']} "
              f"(est {manager.status()['estimated_vram_gb']}GB)")
        meta = _run_swap(client, out_dir, "restore_on", restore=True)
        assert "image_primary" in meta["model_swap"]["unloaded_others"]
        assert manager.status()["loaded_models"] == [config.VIDEO_STUDIO_FACESWAP_KEY]
        assert config.VIDEO_STUDIO_MODEL_KEY not in manager.status()["loaded_models"]
        print("  ✓ the Flux base was unloaded; ONLY the ReActor tool is resident "
              "(no Wan, no Flux).\n")

        # -- restore OFF for comparison ------------------------------------------
        _run_swap(client, out_dir, "restore_off", restore=False)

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
        meta = _run_swap(client, out_dir, "after_wan", restore=True)
        assert config.VIDEO_STUDIO_MODEL_KEY in meta["model_swap"]["unloaded_others"]
        assert manager.exclusive_product() is None
        print("  ✓ the exclusive Wan base was freed; the swap ran base-independent.\n")

        manager.release_all()
        print(f"Clips written to: {out_dir}")
        print("(mock = animated WebP with the face composited onto every frame; on the "
              "production machine these are real ReActor mp4s with audio preserved.)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
