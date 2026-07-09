"""Task 7.1 mock-mode demo: Video Studio generation (Wan2.2 T2V / I2V / V2V).

Run from the repo root:

    python scripts/demo_video_studio.py

Reproduces the Task-7.1 manual test in the sandbox (`EXECUTION_MODE="mock"`):
"one clip per sub-mode at the capped settings, with peak-VRAM logging". It drives
the exact `/api/video_studio/*` calls `frontend/js/video_studio.js` makes, against
the real FastAPI app via `TestClient` (no server process, no network):

  1. GET  /caps                 print the HARD caps + the honest expectation line.
  2. For each sub-mode (T2V / I2V / V2V) at the capped settings:
       POST /generate           start the pollable job — Wan acquires the GPU
                                EXCLUSIVELY (everything else unloads first).
       poll /job/{id}           watch step progress + the ETA count down.
       GET  /result/{id}/{name} download the rendered clip (mp4 on hardware; a
                                genuinely-viewable animated WebP in the sandbox).
  3. Prove EXCLUSIVITY: while Wan is resident, another product's load is refused
     with ExclusiveGpuLockError; Release VRAM clears it.

Logging is turned up so the Model Manager's EXCLUSIVE acquire + the "unloading
everything else first" ordering are visible in the server log, and each job's
est peak VRAM + the margin under 16GB are printed.

Only the REAL Wan render + real VRAM measurement + clip quality are Phase-8 ledger
rows (docs/DEFERRED_VERIFICATION.md, DV-251..DV-258). Here every line of plumbing
runs for real; the clip itself is the Pillow mock.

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

BASE = "/api/video_studio"


def _img_data_url(w: int = 768, h: int = 512) -> str:
    """A little gradient scene so the i2v Ken-Burns clip is watchable."""
    im = Image.new("RGB", (w, h), (20, 24, 40))
    for x in range(w):
        for y in range(h):
            im.putpixel((x, y), ((x * 255) // w, (y * 200) // h, 160))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _clip_data_url(frames: int = 8) -> str:
    """A tiny moving animated WebP so the v2v mock has real MOTION to preserve."""
    imgs = []
    for i in range(frames):
        im = Image.new("RGB", (384, 256), (30, 30, 50))
        for x in range(384):
            im.putpixel((x, (i * 24 + x) % 256), (240, 120, 60))
        imgs.append(im)
    buf = io.BytesIO()
    imgs[0].save(buf, "WEBP", save_all=True, append_images=imgs[1:], duration=100, loop=0)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


def _wait(client: TestClient, job_id: str, *, timeout: float = 60.0) -> dict:
    deadline = time.time() + timeout
    body = client.get(f"{BASE}/job/{job_id}").json()
    while body["status"] not in ("complete", "error", "cancelled") and time.time() < deadline:
        eta = body.get("eta_seconds")
        print(f"    …{body['phase']} — step {body['step']}/{body['total_steps']} "
              f"({body['progress'] * 100:4.0f}%)" + (f", ETA ~{eta:.0f}s" if eta else ""))
        time.sleep(0.4)
        body = client.get(f"{BASE}/job/{job_id}").json()
    return body


def _save_clip(client: TestClient, clip: dict, out_dir: Path) -> Path:
    dl = client.get(clip["download_url"])
    path = out_dir / clip["download_name"]
    path.write_bytes(dl.content)
    return path


def main() -> int:
    # Make the ETA visibly count down in the sandbox mock.
    config.VIDEO_STUDIO_MOCK_STEP_DELAY_S = 0.15

    # Clean app-wide singletons so the demo is reproducible.
    if getattr(resource_monitor, "_query_gpu_vram_via_pynvml", None) is not None:
        resource_monitor._query_gpu_vram_via_pynvml = lambda: None  # type: ignore
    manager = model_manager.get_manager()
    manager.release_all()
    idle_policy.get_policy().clear()
    session.get_store().wipe_all()

    import backend.main as m

    out_dir = Path(tempfile.mkdtemp(prefix="video_studio_demo_"))

    with TestClient(m.app) as client:
        print("\n=== Video Studio — Wan2.2 TI2V-5B generation (mock mode) ===\n")

        caps_body = client.get(f"{BASE}/caps").json()
        caps = caps_body["caps"]
        print("HARD CAPS:")
        print(f"  duration    ≤ {caps['max_seconds']}s   fps {caps['fps']}   "
              f"long edge ≤ {caps['max_edge']}px (default {caps['default_edge']}px)")
        print(f"  Wan2.2 TI2V-5B GGUF Q8, EXCLUSIVE={caps['exclusive']}, "
              f"est peak ≈ {caps['est_peak_vram_gb']}GB (margin {caps['vram_margin_gb']}GB < 16GB)")
        print(f"  expectation: \"{caps['expectation']}\"")
        print(f"  capability : {caps_body['capability']['reason']}\n")

        scenarios = [
            ("t2v", {"mode": "t2v", "prompt": "a paper boat drifting down a rain gutter, "
                     "cinematic, shallow depth of field", "seconds": caps["max_seconds"],
                     "edge": caps["max_edge"], "steps": 12}),
            ("i2v", {"mode": "i2v", "prompt": "gently bring this scene to life",
                     "image": _img_data_url(), "seconds": 4, "edge": 704, "steps": 12}),
            ("v2v", {"mode": "v2v", "prompt": "restyle as a watercolor painting",
                     "clip": _clip_data_url(), "denoise": 0.5, "seconds": 4,
                     "edge": 704, "steps": 12}),
        ]

        peak_rows = []
        for name, payload in scenarios:
            print(f"--- {name.upper()} — POST /generate (capped: "
                  f"{payload.get('seconds')}s, edge {payload.get('edge')}) ---")
            r = client.post(f"{BASE}/generate", json=payload)
            assert r.status_code == 200, (name, r.status_code, r.text)
            done = _wait(client, r.json()["id"])
            assert done["status"] == "complete", (name, done.get("error"))
            clip = done["clips"][0]
            meta = done["meta"]
            path = _save_clip(client, clip, out_dir)
            swap = meta["model_swap"]
            print(f"  ✓ {name.upper()} clip: {clip['mime']}, ~{clip['seconds']:.0f}s @ "
                  f"{clip['fps']}fps, {clip['frames']} frames -> {path.name} "
                  f"({path.stat().st_size} bytes)")
            print(f"    exclusive holder = {meta['exclusive_holder']}, unloaded first "
                  f"= {swap['unloaded_others'] or 'nothing'}, est peak VRAM "
                  f"{meta['est_peak_vram_gb']}GB (margin {meta['vram_margin_gb']}GB < 16GB)\n")
            peak_rows.append((name, meta["est_peak_vram_gb"], meta["vram_margin_gb"]))

        # -- exclusivity: another product is blocked while Wan is resident --------
        print("--- exclusivity: Wan holds the GPU EXCLUSIVELY ---")
        print(f"  exclusive holder now: {manager.exclusive_product()}")
        try:
            manager.acquire("image_studio", ["image_primary"])
            print("  ✗ ERROR: expected ExclusiveGpuLockError")
        except model_manager.ExclusiveGpuLockError as exc:
            print(f"  ✓ image_studio blocked: {exc}")
        manager.release_all()
        print(f"  ✓ after Release VRAM: exclusive holder = {manager.exclusive_product()}, "
              f"loaded = {manager.status()['loaded_models']}\n")

        print("=== PEAK-VRAM TABLE (est; real numbers are Phase-8 DV-251..258) ===")
        for name, peak, margin in peak_rows:
            print(f"  {name.upper():4s}  est peak {peak:>5.1f}GB   margin {margin:>4.1f}GB under 16GB")
        print(f"\nClips written to: {out_dir}")
        print("(mock = animated WebP; on the production GPU these are real Wan2.2 mp4s.)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
